//! Cross-crate MVP integration tests covering:
//! 1. Full decoupled pipeline (`V1 -> V2` migration, dual-source `Me` + `Remote` capture,
//!    `EnergyVad` onset + `1.5 s` pre-speech replay, `Remote 1` & `Remote 2 [Overlap]` utterances,
//!    live 4-line `WarpOverlayPresenter` PNG, direct `YYYYMMDDHHMM <summary>.txt` per-sentence
//!    flush, `30 s` silence session end, `60 s` worker idle shutdown, zero raw audio files).
//! 2. Real `audex.exe --inference-worker` child process round-trip via [`ChildWorkerBackend`]
//!    (`AUDEX_SYNTHETIC_WORKER=1`).
//! 3. Zero-network offline model import -> install verification -> deletion.
//! 4. Startup auto-listening, staged offline import model-ready auto-start, and
//!    manual `Stop Listening` worker release + manual-pause protection.

use std::collections::VecDeque;
use std::f32::consts::TAU;
use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use audex_audio::{
    AEC3_SAMPLE_RATE_HZ, DualAecProcessor, DualStubAudioCapture, MicNoiseFilter, MonoResampler,
    VAD_FRAME_DURATION_MS, VAD_FRAME_SAMPLES, compute_rms_dbfs,
};
use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::catalog::{
    ExecutionProvider, InstalledModelManifest, MANIFEST_FILE_NAME, ModelArtifactSpec,
    ModelFileSpec, ModelProfileSpec, REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID,
    WHISPER_FP32_PROFILE_ID, find_profile, required_profiles_for_mode,
};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode, ModelTier};
use audex_core::hardware::{
    CUDA_RUNTIME_LICENSE_NOTICE, CUDA_RUNTIME_MANIFEST_FILE_NAME, CudaRuntimeArchiveSpec,
    CudaRuntimeDllSpec, CudaRuntimeState, GpuAdapterInfo, GpuVendor,
};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{
    AUTO_START_LISTENING_NOTE, AutoStartPolicy, ListeningState, MAX_GPU_FALLBACK_BODY_CHARS,
    SessionCoordinator, SessionPaths, VAD_ONSET_CONSECUTIVE_FRAMES, VAD_ONSET_PROB_THRESHOLD,
    append_auto_start_note, is_non_speech_or_degenerate_repetition,
};
use audex_core::ports::{
    AudioSource, DualAudioFrame, InferenceBackend, NotificationLevel, PortError, SpeakerLabel,
    TrayNotification, TrayNotifier, TrayState, UtteranceEvent, VadFrameDecision,
    VoiceActivityDetector,
};
use audex_core::storage::summarize_for_filename;
use audex_inference::ipc::read_parent_message;
use audex_inference::{
    ChildWorkerBackend, CudaRuntimeError, CudaRuntimeInstaller, CudaRuntimePackSpec, DownloadError,
    ENV_SYNTHETIC_WORKER, EnergyVad, IpcAudioChunk, ParentMessage, SyntheticWorkerFactory,
    WorkerEngineFactory, WorkerInitConfig, WorkerLaunchSpec, WorkerSession, cuda_runtime_dir,
    delete_cuda_runtime, delete_installed_profile, import_offline_profile,
    inspect_cuda_runtime_state_with_spec, is_profile_installed, is_profile_spec_installed,
    probe_hardware_from_parts, resolve_whisper_fp32_ep_plan, resolve_worker_ort_runtime_path,
    resolve_worker_ort_runtime_path_with_spec, sanitize_ort_error_summary,
    verify_installed_profile, write_audio_samples,
};
use audex_ui::{PNG_MAGIC, SettingsFormState, WarpOverlayPresenter};
use jiff::ZonedDateTime;
use sha2::{Digest, Sha256};
use zip::CompressionMethod;
use zip::write::{SimpleFileOptions, ZipWriter};

const FIXED_UTC: &str = "2026-12-25T20:31:00+00:00[UTC]";
const SYNTHETIC_TOKENS_BYTES: &[u8] = b"offline-streaming-en-tokens";
const SYNTHETIC_TOKENS_SHA256: &str =
    "525f44fbc9441aa95c633a2f2078faed8fd84673bca6803257d336693601e554";
const SYNTHETIC_MODEL_BYTES: &[u8] = b"offline-streaming-en-model";
const SYNTHETIC_MODEL_SHA256: &str =
    "9fb93c3909ba6e327328f58f9d0c28fa02a4767bc4cb18e910dddfde4ee91a79";

const MIGRATED_V2_ASR_PROFILE_ID: &str = "parakeet-tdt-0.6b-v3-int8";

const SYNTHETIC_VAD_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "silero_vad_16k_op15.onnx",
    download_path: "silero_vad_16k_op15.onnx",
    sha256: SYNTHETIC_MODEL_SHA256,
    size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
}];

const SYNTHETIC_PARAKEET_ASR_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder-model.int8.onnx",
        download_path: "encoder-model.int8.onnx",
        sha256: SYNTHETIC_MODEL_SHA256,
        size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
    },
    ModelFileSpec {
        relative_path: "decoder_joint-model.int8.onnx",
        download_path: "decoder_joint-model.int8.onnx",
        sha256: SYNTHETIC_MODEL_SHA256,
        size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
    },
    ModelFileSpec {
        relative_path: "nemo128.onnx",
        download_path: "nemo128.onnx",
        sha256: SYNTHETIC_MODEL_SHA256,
        size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
    },
    ModelFileSpec {
        relative_path: "vocab.txt",
        download_path: "vocab.txt",
        sha256: SYNTHETIC_TOKENS_SHA256,
        size_bytes: SYNTHETIC_TOKENS_BYTES.len() as u64,
    },
];

fn are_required_models_installed(cache_dir: &Path, config: &AppConfig) -> bool {
    let required = required_profiles_for_mode(config);
    !required.is_empty()
        && required
            .iter()
            .all(|profile_id| is_profile_installed(cache_dir, profile_id))
}

fn import_offline_and_register_catalog_manifest(
    source_dir: &Path,
    cache_dir: &Path,
    profile_id: &str,
    synthetic_files: &'static [ModelFileSpec],
) {
    let pinned = find_profile(profile_id).expect("catalog profile exists");
    assert_eq!(
        pinned.files.len(),
        synthetic_files.len(),
        "synthetic spec must match pinned file count for {profile_id}"
    );
    for (pinned_file, synth_file) in pinned.files.iter().zip(synthetic_files.iter()) {
        assert_eq!(pinned_file.relative_path, synth_file.relative_path);
    }

    fs::create_dir_all(source_dir).expect("create offline source dir");
    for file in synthetic_files {
        let bytes = if file.sha256 == SYNTHETIC_TOKENS_SHA256 {
            SYNTHETIC_TOKENS_BYTES
        } else {
            SYNTHETIC_MODEL_BYTES
        };
        fs::write(source_dir.join(file.relative_path), bytes).expect("write offline artifact");
    }

    let synthetic_spec = ModelProfileSpec {
        files: synthetic_files,
        ..*pinned
    };
    let imported = import_offline_profile(&synthetic_spec, source_dir, cache_dir)
        .expect("zero-network offline import");
    assert_eq!(imported.profile_id, profile_id);
    assert_eq!(imported.files.len(), synthetic_files.len());
    assert!(is_profile_spec_installed(cache_dir, &synthetic_spec));
    verify_installed_profile(cache_dir, &synthetic_spec)
        .expect("verify on-disk SHA-256 of imported offline files");

    // Record the pinned catalog manifest so production `is_profile_installed` recognizes the
    // imported profile without committing multi-hundred-MB real ONNX weights to the repository.
    let pinned_manifest = InstalledModelManifest {
        profile_id: pinned.id.to_owned(),
        hf_revision: pinned.hf_revision.to_owned(),
        files: pinned
            .files
            .iter()
            .map(|file| ModelArtifactSpec {
                relative_path: file.relative_path.to_owned(),
                sha256: file.sha256.to_owned(),
                size_bytes: file.size_bytes,
            })
            .collect(),
    };
    pinned_manifest
        .save_to_file(&cache_dir.join(pinned.id).join(MANIFEST_FILE_NAME))
        .expect("persist pinned catalog manifest");
    assert!(
        is_profile_installed(cache_dir, profile_id),
        "profile {profile_id} must be recognized as installed"
    );
}

fn fixed_clock() -> ZonedDateTime {
    FIXED_UTC.parse().expect("parse fixed zoned datetime")
}

fn contains_raw_audio_files(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if contains_raw_audio_files(&path) {
                return true;
            }
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext.to_ascii_lowercase().as_str(), "wav" | "pcm" | "raw")
        {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct RecordingInferenceBackend {
    running: bool,
    start_count: usize,
    shutdown_count: usize,
    seen_frames: Vec<(AudioSource, u64)>,
}

impl InferenceBackend for RecordingInferenceBackend {
    fn ensure_started(&mut self, _config: &AppConfig) -> Result<(), PortError> {
        if !self.running {
            self.running = true;
            self.start_count += 1;
        }
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        _vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        if !self.running {
            return Err(PortError::Inference("worker not running".to_owned()));
        }
        self.seen_frames.push((frame.source, frame.timestamp_ms));

        let events = match (frame.source, frame.timestamp_ms) {
            (AudioSource::Mic, 1_500) => vec![UtteranceEvent {
                source: AudioSource::Mic,
                speaker: SpeakerLabel::Mic,
                text: "Let's confirm the Q4 release checklist before wrapping up.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: 1_500,
            }],
            (AudioSource::System, 1_532) => vec![UtteranceEvent {
                source: AudioSource::System,
                speaker: SpeakerLabel::Speaker(1),
                text: "DirectML idle VRAM stays at 0 MB after worker shutdown.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: 1_532,
            }],
            (AudioSource::System, 1_564) => vec![
                UtteranceEvent {
                    source: AudioSource::System,
                    speaker: SpeakerLabel::Speaker(2),
                    text: "Windows installer upgrade verification is complete.".to_owned(),
                    is_final: true,
                    overlap: true,
                    timestamp_ms: 1_564,
                },
                UtteranceEvent {
                    source: AudioSource::Mic,
                    speaker: SpeakerLabel::Mic,
                    text: "Shipping the build tonight".to_owned(),
                    is_final: false,
                    overlap: false,
                    timestamp_ms: 1_564,
                },
            ],
            _ => Vec::new(),
        };
        Ok(events)
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        Ok(vec![UtteranceEvent {
            source: AudioSource::Mic,
            speaker: SpeakerLabel::Mic,
            text: "Shipping the build tonight.".to_owned(),
            is_final: true,
            overlap: false,
            timestamp_ms: 1_600,
        }])
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        if self.running {
            self.running = false;
            self.shutdown_count += 1;
        }
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.running
    }
}

#[derive(Default)]
struct RecordingTrayNotifier {
    states: Vec<(TrayState, String)>,
    notifications: Vec<TrayNotification>,
}

impl TrayNotifier for RecordingTrayNotifier {
    fn set_state(&mut self, state: TrayState, tooltip: &str) -> Result<(), PortError> {
        self.states.push((state, tooltip.to_owned()));
        Ok(())
    }

    fn notify(&mut self, notification: &TrayNotification) -> Result<(), PortError> {
        self.notifications.push(notification.clone());
        Ok(())
    }
}

fn assert_mvp_replay_and_artifacts(
    backend: &RecordingInferenceBackend,
    overlay: &WarpOverlayPresenter,
    tray: &RecordingTrayNotifier,
    file_name: &str,
    temp_root: &Path,
) {
    assert!(!backend.is_worker_running());
    assert_eq!(backend.start_count, 1);
    assert_eq!(backend.shutdown_count, 1);

    // Confirm 1.5 s pre-speech frames were replayed chronologically ahead of the confirmed onset frame.
    assert!(backend.seen_frames.len() >= 9);
    assert_eq!(
        &backend.seen_frames[..7],
        &[
            (AudioSource::Mic, 100),
            (AudioSource::System, 200),
            (AudioSource::Mic, 900),
            (AudioSource::Mic, 1_404),
            (AudioSource::Mic, 1_436),
            (AudioSource::Mic, 1_468),
            (AudioSource::Mic, 1_500),
        ]
    );

    let png = overlay.last_png().expect("WARP overlay PNG rendered");
    assert!(png.starts_with(&PNG_MAGIC));
    assert!(
        tray.notifications
            .iter()
            .any(|n| n.title == "Transcript Saved" && n.body.contains(file_name)),
        "expected Transcript Saved tray notification, got: {:?}",
        tray.notifications
    );
    assert!(!contains_raw_audio_files(temp_root));
}

#[test]
fn full_mvp_cross_crate_pipeline_migrates_replays_renders_saves_and_releases_worker() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");

    // Step 1: Migrate V1 first, then upgrade V1 -> V2 to exercise real sequential migrations.
    let v1_report = MigrationRunner::default()
        .migrate_to(&config_dir, 1)
        .expect("migrate V1");
    assert_eq!(v1_report.current_version, 1);

    let v2_report = MigrationRunner::default()
        .migrate_up(&config_dir)
        .expect("migrate V1 -> V2");
    assert_eq!(v2_report.current_version, 2);
    assert_eq!(v2_report.newly_applied, vec![2]);

    let loaded_config =
        AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME)).expect("load V2 config");
    assert_eq!(loaded_config.version, 2);

    let config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(output_dir.clone()),
        session_silence_timeout_secs: 30,
        worker_idle_timeout_secs: 60,
        ..loaded_config
    };
    let paths = SessionPaths::from_app_dirs(temp.path().join("Documents"), &config_dir);

    // Step 2: Queue 1.5 s pre-speech silent frames followed by 4-frame Mic + System speech onset.
    let capture = DualStubAudioCapture::with_defaults();
    capture.push_silence(AudioSource::Mic, 1, 100);
    capture.push_silence(AudioSource::System, 1, 200);
    capture.push_silence(AudioSource::Mic, 1, 900);
    capture.push_tone(AudioSource::Mic, 440.0, 0.5, 4, 1_404);
    capture.push_tone(AudioSource::System, 520.0, 0.5, 2, 1_532);

    let vad = EnergyVad::default();
    let backend = RecordingInferenceBackend::default();
    let overlay = WarpOverlayPresenter::new(720, 220, 96.0);
    let tray = RecordingTrayNotifier::default();

    let mut coordinator =
        SessionCoordinator::new(config, paths, vad, backend, overlay, tray).with_clock(fixed_clock);
    coordinator
        .start_listening(true)
        .expect("start Auto-listen");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    // Feed pre-speech silent frames and first 3 onset frames: stays Monitoring, buffers in 1.5 s ring buffer.
    for _ in 0..6 {
        let frame = capture.frames_receiver().try_recv().expect("pre-speech");
        coordinator.on_audio_frame(frame).expect("buffer frame");
    }
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(coordinator.current_transcript_path().is_none());

    // 4th consecutive speech onset frame (`Mic` at 1_500 ms): confirms EnergyVad onset, starts
    // worker, replays pre-speech, and writes direct final `YYYYMMDDHHMM <summary>.txt`.
    let onset_frame = capture.frames_receiver().try_recv().expect("onset frame");
    coordinator
        .on_audio_frame(onset_frame)
        .expect("speech onset");
    assert_eq!(coordinator.state(), &ListeningState::Transcribing);

    let transcript_path = coordinator
        .current_transcript_path()
        .expect("direct transcript file created immediately on first final utterance")
        .to_path_buf();
    let file_name = transcript_path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("utf-8 transcript filename");
    let has_txt_ext = transcript_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
    assert!(
        file_name.starts_with("202612252031 ") && has_txt_ext,
        "expected YYYYMMDDHHMM <summary>.txt, got {file_name}"
    );
    let after_first = fs::read_to_string(&transcript_path).expect("read after first sentence");
    assert!(after_first.contains("[20:31] Mic: Let's confirm the Q4 release checklist"));

    // Feed remaining Remote frames producing Remote 1, Remote 2 [Overlap], and a live partial
    // (totaling 4 live subtitle lines).
    while let Ok(frame) = capture.frames_receiver().try_recv() {
        coordinator.on_audio_frame(frame).expect("remote frame");
    }

    let snapshot = coordinator.subtitle_snapshot();
    assert!(snapshot.visible);
    assert_eq!(snapshot.lines.len(), 4);
    assert_eq!(snapshot.lines[0].speaker, SpeakerLabel::Mic);
    assert_eq!(snapshot.lines[1].speaker, SpeakerLabel::Speaker(1));
    assert_eq!(snapshot.lines[2].speaker, SpeakerLabel::Speaker(2));
    assert!(snapshot.lines[2].overlap);
    assert!(!snapshot.lines[3].is_final);

    // Verify per-sentence flush persisted Remote 1 and Remote 2 [Overlap] already.
    let mid_session = fs::read_to_string(&transcript_path).expect("read mid-session");
    assert!(mid_session.contains("[20:31] Speaker 1: DirectML idle VRAM stays at 0 MB"));
    assert!(mid_session.contains(
        "[20:31] Speaker 2 [Overlap]: Windows installer upgrade verification is complete."
    ));

    // Step 3: Advance 30 s silence -> session ends, flushes partial, hides overlay, worker stays warm.
    let silence_actions = coordinator
        .on_tick(1_564 + 30_000)
        .expect("30 s silence tick");
    assert!(silence_actions.close_session);
    assert!(silence_actions.hide_overlay);
    assert!(!silence_actions.shutdown_worker);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(!coordinator.subtitle_snapshot().visible);

    let final_body = fs::read_to_string(&transcript_path).expect("read final transcript");
    assert!(final_body.contains("# Audex Transcript"));
    assert!(final_body.contains("[20:31] Mic: Shipping the build tonight."));

    // Step 4: Advance 60 s idle -> worker shuts down cleanly to release VRAM to 0 MB.
    let idle_actions = coordinator.on_tick(1_564 + 60_000).expect("60 s idle tick");
    assert!(idle_actions.shutdown_worker);

    let (_vad, backend, overlay, tray) = coordinator.into_parts();
    assert_mvp_replay_and_artifacts(&backend, &overlay, &tray, file_name, temp.path());
}

#[test]
fn real_inference_worker_subprocess_round_trips_via_child_worker_backend() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&cache_dir).expect("create cache dir");

    let audex_bin = env!("CARGO_BIN_EXE_audex");
    let spec =
        WorkerLaunchSpec::custom(audex_bin, vec!["--inference-worker".to_owned()], &cache_dir)
            .with_env(ENV_SYNTHETIC_WORKER, "1")
            .with_startup_timeout(Duration::from_secs(10))
            .with_shutdown_timeout(Duration::from_secs(5))
            .with_flush_timeout(Duration::from_millis(500));

    let mut backend = ChildWorkerBackend::new(spec);
    let config = AppConfig::default();

    backend
        .ensure_started(&config)
        .expect("spawn real audex.exe --inference-worker and complete Init -> Ready");
    assert!(backend.is_worker_running());

    let info = backend
        .active_info()
        .expect("active worker info populated from Ready");
    assert_eq!(info.profile_id, config.active_model_profile);
    assert_eq!(info.active_ep, ExecutionProvider::Cpu);

    let stub = DualStubAudioCapture::with_defaults();
    stub.push_tone(AudioSource::Mic, 440.0, 0.35, 3, 100);
    stub.push_tone(AudioSource::System, 520.0, 0.35, 3, 200);

    let mut all_events = Vec::new();
    let speech_vad = VadFrameDecision::new(0.90, true);
    while let Ok(frame) = stub.frames_receiver().try_recv() {
        let events = backend
            .process_frame(&frame, speech_vad)
            .expect("send PCM chunk to real worker subprocess");
        all_events.extend(events);
    }

    let flushed = backend
        .flush_session()
        .expect("flush real worker subprocess");
    all_events.extend(flushed);

    assert!(
        all_events
            .iter()
            .any(|e| e.source == AudioSource::Mic && e.is_final && !e.text.is_empty()),
        "expected finalized Me utterance from real worker, got: {all_events:?}"
    );
    assert!(
        all_events
            .iter()
            .any(|e| e.source == AudioSource::System && e.is_final && !e.text.is_empty()),
        "expected finalized Remote utterance from real worker, got: {all_events:?}"
    );

    backend
        .shutdown_worker()
        .expect("graceful Shutdown -> ShutdownAck -> process exit");
    assert!(!backend.is_worker_running());
}

#[test]
fn offline_model_import_installs_verifies_and_deletes_with_zero_network() {
    const SYNTHETIC_FILES: &[ModelFileSpec] = &[
        ModelFileSpec {
            relative_path: "tokens.txt",
            download_path: "tokens.txt",
            sha256: SYNTHETIC_TOKENS_SHA256,
            size_bytes: SYNTHETIC_TOKENS_BYTES.len() as u64,
        },
        ModelFileSpec {
            relative_path: "encoder.int8.onnx",
            download_path: "encoder.int8.onnx",
            sha256: SYNTHETIC_MODEL_SHA256,
            size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
        },
    ];

    let temp = tempfile::tempdir().expect("tempdir");
    let source_dir = temp.path().join("offline-bundle");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&source_dir).expect("create offline source dir");

    let pinned_profile = find_profile("streaming-en").expect("streaming-en in catalog");
    for file_spec in pinned_profile.files {
        fs::write(
            source_dir.join(file_spec.relative_path),
            SYNTHETIC_TOKENS_BYTES,
        )
        .expect("write synthetic file for pinned check");
    }
    fs::write(source_dir.join("encoder.int8.onnx"), SYNTHETIC_MODEL_BYTES).expect("write model");

    // Pinned catalog profile rejects unverified synthetic bytes via SHA-256 verification.
    assert!(matches!(
        import_offline_profile(pinned_profile, &source_dir, &cache_dir),
        Err(DownloadError::ChecksumMismatch { .. })
    ));

    let profile = ModelProfileSpec {
        files: SYNTHETIC_FILES,
        ..*pinned_profile
    };
    assert!(!is_profile_spec_installed(&cache_dir, &profile));

    let manifest =
        import_offline_profile(&profile, &source_dir, &cache_dir).expect("import offline profile");
    assert_eq!(manifest.profile_id, profile.id);
    assert_eq!(manifest.files.len(), profile.files.len());
    assert!(is_profile_spec_installed(&cache_dir, &profile));
    verify_installed_profile(&cache_dir, &profile).expect("verified on-disk sha256");
    // Pinned catalog check rejects synthetic digests that don't match the real catalog pins.
    assert!(!is_profile_installed(&cache_dir, profile.id));

    delete_installed_profile(&cache_dir, profile.id).expect("delete installed profile");
    assert!(!is_profile_spec_installed(&cache_dir, &profile));
}

fn migrate_and_load_v2_config(config_dir: &Path) -> AppConfig {
    let report = MigrationRunner::default()
        .migrate_up(config_dir)
        .expect("run startup migrations");
    assert_eq!(report.current_version, 2);
    let loaded =
        AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME)).expect("load V2 config");
    assert_eq!(loaded.version, 2);
    loaded
}

fn build_test_coordinator(
    config: AppConfig,
    temp_root: &Path,
    config_dir: &Path,
) -> SessionCoordinator<
    EnergyVad,
    RecordingInferenceBackend,
    WarpOverlayPresenter,
    RecordingTrayNotifier,
> {
    let paths = SessionPaths::from_app_dirs(temp_root.join("Documents"), config_dir);
    SessionCoordinator::new(
        config,
        paths,
        EnergyVad::default(),
        RecordingInferenceBackend::default(),
        WarpOverlayPresenter::new(720, 220, 96.0),
        RecordingTrayNotifier::default(),
    )
    .with_clock(fixed_clock)
}

fn assert_persisted_transcript(transcript_path: &Path, output_dir: &Path) {
    let expected_dir = fs::canonicalize(output_dir).expect("canonicalize output_dir");
    let actual_parent = fs::canonicalize(
        transcript_path
            .parent()
            .expect("transcript path must have parent directory"),
    )
    .expect("canonicalize transcript parent");
    assert_eq!(
        actual_parent, expected_dir,
        "transcript must be saved inside configured output_dir"
    );
    let file_name = transcript_path
        .file_name()
        .and_then(|n| n.to_str())
        .expect("utf-8 transcript filename");
    let has_txt_ext = transcript_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
    assert!(
        file_name.starts_with("202612252031 ") && has_txt_ext,
        "expected YYYYMMDDHHMM <summary>.txt, got {file_name}"
    );
    let persisted = fs::read_to_string(transcript_path).expect("read persisted transcript");
    assert!(persisted.contains("# Audex Transcript"));
    assert!(persisted.contains("[20:31] Mic: Let's confirm the Q4 release checklist"));
    assert!(persisted.contains("[20:31] Speaker 1: DirectML idle VRAM stays at 0 MB"));
}

#[test]
fn missing_models_startup_offline_import_auto_starts_and_persists_transcript() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let cache_dir = temp.path().join("models");
    let output_dir = temp.path().join("transcripts");

    let loaded = migrate_and_load_v2_config(&config_dir);
    assert_eq!(loaded.listening_mode, ListeningMode::VoiceActivated);

    let config = AppConfig {
        output_dir: Some(output_dir.clone()),
        ..loaded
    };
    let mut coordinator = build_test_coordinator(config.clone(), temp.path(), &config_dir);
    let mut policy = AutoStartPolicy::new();

    // Startup readiness check finds Silero VAD and active ASR missing (zero network).
    assert_eq!(
        required_profiles_for_mode(&config),
        vec![SILERO_VAD_PROFILE_ID, MIGRATED_V2_ASR_PROFILE_ID]
    );
    assert!(!are_required_models_installed(&cache_dir, &config));

    coordinator
        .start_listening(false)
        .expect("transition to Error when required models are missing");
    policy.on_missing_models_blocked();
    assert!(matches!(
        coordinator.state(),
        ListeningState::Error { reason } if reason.contains("Settings -> Models")
    ));
    assert_eq!(coordinator.state().tray_state(), TrayState::Error);
    assert!(policy.is_waiting_for_models());
    assert!(!policy.is_manually_paused());
    assert!(!coordinator.inference_mut().is_worker_running());

    // Stage 1 offline import: install Silero VAD only -> partial readiness must NOT auto-start.
    import_offline_and_register_catalog_manifest(
        &temp.path().join("offline-vad"),
        &cache_dir,
        SILERO_VAD_PROFILE_ID,
        SYNTHETIC_VAD_FILES,
    );
    assert!(is_profile_installed(&cache_dir, SILERO_VAD_PROFILE_ID));
    assert!(!is_profile_installed(
        &cache_dir,
        MIGRATED_V2_ASR_PROFILE_ID
    ));
    assert!(!are_required_models_installed(&cache_dir, &config));
    assert_eq!(
        append_auto_start_note("Imported: Silero VAD v6.3 (VAD).", false),
        "Imported: Silero VAD v6.3 (VAD)."
    );
    assert!(matches!(coordinator.state(), ListeningState::Error { .. }));

    // Stage 2 offline import: install the active ASR profile -> all required models ready.
    import_offline_and_register_catalog_manifest(
        &temp.path().join("offline-asr"),
        &cache_dir,
        MIGRATED_V2_ASR_PROFILE_ID,
        SYNTHETIC_PARAKEET_ASR_FILES,
    );
    assert!(are_required_models_installed(&cache_dir, &config));
    assert!(policy.should_auto_start_when_models_ready(coordinator.state().is_active()));

    coordinator
        .start_listening(true)
        .expect("auto-start listening once required models are installed");
    policy.on_listening_started();
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert_eq!(coordinator.state().tray_state(), TrayState::Monitoring);
    assert!(!policy.is_waiting_for_models());
    assert!(!policy.is_manually_paused());

    let import_note = append_auto_start_note("Imported: EU + EN High-Precision.", true);
    assert!(import_note.contains(AUTO_START_LISTENING_NOTE));

    // Feed dual-source Mic + System speech through EnergyVad + SessionCoordinator.
    let capture = DualStubAudioCapture::with_defaults();
    capture.push_silence(AudioSource::Mic, 1, 100);
    capture.push_silence(AudioSource::System, 1, 200);
    capture.push_tone(AudioSource::Mic, 440.0, 0.5, 4, 1_404);
    capture.push_tone(AudioSource::System, 520.0, 0.5, 2, 1_532);
    while let Ok(frame) = capture.frames_receiver().try_recv() {
        coordinator
            .on_audio_frame(frame)
            .expect("process dual-source audio frame");
    }

    assert_eq!(coordinator.state(), &ListeningState::Transcribing);
    let snapshot = coordinator.subtitle_snapshot();
    assert!(snapshot.visible);
    assert_eq!(snapshot.lines.len(), 4);

    let transcript_path = coordinator
        .current_transcript_path()
        .expect("direct transcript persisted on first finalized utterance")
        .to_path_buf();
    assert_persisted_transcript(&transcript_path, &output_dir);

    let (_vad, backend, overlay, tray) = coordinator.into_parts();
    assert!(backend.is_worker_running());
    assert_eq!(backend.start_count, 1);
    assert!(
        overlay
            .last_png()
            .expect("WARP overlay PNG rendered")
            .starts_with(&PNG_MAGIC)
    );

    let tray_states: Vec<TrayState> = tray.states.iter().map(|(state, _)| *state).collect();
    assert_eq!(
        tray_states,
        vec![
            TrayState::Error,
            TrayState::Monitoring,
            TrayState::Transcribing
        ]
    );
    assert!(
        tray.notifications
            .iter()
            .any(|n| n.title == "Models Required" && n.body.contains("Settings -> Models")),
        "expected missing-models notification pointing to Settings -> Models, got: {:?}",
        tray.notifications
    );
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn manual_stop_listening_releases_worker_and_blocks_auto_start_after_model_import() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let cache_dir = temp.path().join("models");
    let output_dir = temp.path().join("transcripts");

    let loaded = migrate_and_load_v2_config(&config_dir);
    let config = AppConfig {
        listening_mode: ListeningMode::AlwaysOn,
        output_dir: Some(output_dir),
        ..loaded
    };
    assert_eq!(
        required_profiles_for_mode(&config),
        vec![MIGRATED_V2_ASR_PROFILE_ID]
    );

    import_offline_and_register_catalog_manifest(
        &temp.path().join("offline-asr"),
        &cache_dir,
        MIGRATED_V2_ASR_PROFILE_ID,
        SYNTHETIC_PARAKEET_ASR_FILES,
    );
    assert!(are_required_models_installed(&cache_dir, &config));

    let mut coordinator = build_test_coordinator(config.clone(), temp.path(), &config_dir);
    let mut policy = AutoStartPolicy::new();

    // Startup auto-listening in Always-on mode warms the inference worker immediately.
    coordinator
        .start_listening(true)
        .expect("auto-start Always-on listening");
    policy.on_listening_started();
    assert_eq!(coordinator.state(), &ListeningState::Listening);
    assert_eq!(coordinator.state().tray_state(), TrayState::Listening);
    assert!(coordinator.inference_mut().is_worker_running());
    assert_eq!(coordinator.inference_mut().start_count, 1);
    assert_eq!(coordinator.inference_mut().shutdown_count, 0);

    // Explicit user click on Stop Listening pauses listening and releases worker VRAM (0 MB).
    policy.on_manual_stop();
    coordinator.stop_listening().expect("manual stop listening");
    assert!(policy.is_manually_paused());
    assert!(!policy.is_waiting_for_models());
    assert_eq!(coordinator.state(), &ListeningState::Idle);
    assert_eq!(coordinator.state().tray_state(), TrayState::Idle);
    assert!(!coordinator.inference_mut().is_worker_running());
    assert_eq!(coordinator.inference_mut().shutdown_count, 1);

    // Background offline model import completing while manually paused must NOT auto-start.
    import_offline_and_register_catalog_manifest(
        &temp.path().join("offline-vad"),
        &cache_dir,
        SILERO_VAD_PROFILE_ID,
        SYNTHETIC_VAD_FILES,
    );
    assert!(are_required_models_installed(&cache_dir, &config));
    assert!(!policy.should_auto_start_when_models_ready(coordinator.state().is_active()));
    assert_eq!(coordinator.state(), &ListeningState::Idle);
    assert!(!coordinator.inference_mut().is_worker_running());
    assert_eq!(coordinator.inference_mut().start_count, 1);

    // Explicit user click on Start Listening clears manual pause and restarts the worker.
    policy.on_manual_start_attempt();
    assert!(!policy.is_manually_paused());
    coordinator
        .start_listening(true)
        .expect("manual start listening");
    policy.on_listening_started();
    assert_eq!(coordinator.state(), &ListeningState::Listening);
    assert_eq!(coordinator.state().tray_state(), TrayState::Listening);
    assert!(coordinator.inference_mut().is_worker_running());
    assert_eq!(coordinator.inference_mut().start_count, 2);

    let (_vad, backend, _overlay, tray) = coordinator.into_parts();
    assert!(backend.is_worker_running());
    assert_eq!(backend.start_count, 2);
    assert_eq!(backend.shutdown_count, 1);

    let tray_states: Vec<TrayState> = tray.states.iter().map(|(state, _)| *state).collect();
    assert_eq!(
        tray_states,
        vec![TrayState::Listening, TrayState::Idle, TrayState::Listening]
    );
    assert!(!contains_raw_audio_files(temp.path()));
}

const SYNTHETIC_DIARIZATION_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "model.int8.onnx",
        download_path: "model.int8.onnx",
        sha256: SYNTHETIC_MODEL_SHA256,
        size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
    },
    ModelFileSpec {
        relative_path: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        download_path: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        sha256: SYNTHETIC_MODEL_SHA256,
        size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
    },
];

/// Deterministic speech-band broadband signal (`~250 Hz..2.8 kHz` shaped PRNG noise with
/// syllable-rate amplitude modulation) for realistic WebRTC AEC3 convergence and double-talk tests.
fn generate_speech_like_signal(num_samples: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut state = seed.max(1);
    let mut lp_state = 0.0_f32;
    let mut hp_prev_in = 0.0_f32;
    let mut hp_prev_out = 0.0_f32;
    let mut out = Vec::with_capacity(num_samples);
    #[allow(clippy::cast_precision_loss)]
    let sample_rate = AEC3_SAMPLE_RATE_HZ as f32;

    for idx in 0..num_samples {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        #[allow(clippy::cast_precision_loss)]
        let white = ((raw >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;

        lp_state += 0.55 * (white - lp_state);
        let hp_out = 0.90 * (hp_prev_out + lp_state - hp_prev_in);
        hp_prev_in = lp_state;
        hp_prev_out = hp_out;

        #[allow(clippy::cast_precision_loss)]
        let t = (idx as f32) / sample_rate;
        let env = 0.65 + 0.25 * (TAU * 3.5 * t).sin() + 0.10 * (TAU * 7.2 * t).cos();
        out.push((hp_out * env * amplitude).clamp(-0.95, 0.95));
    }
    out
}

fn make_audio_frame(source: AudioSource, samples: Vec<f32>, timestamp_ms: u64) -> DualAudioFrame {
    let rms_dbfs = compute_rms_dbfs(&samples);
    DualAudioFrame {
        source,
        samples,
        sample_rate_hz: AEC3_SAMPLE_RATE_HZ,
        rms_dbfs,
        timestamp_ms,
    }
}

/// Synchronous in-process [`InferenceBackend`] wrapping [`SyntheticWorkerFactory`] so cross-crate
/// AEC3 + `SessionCoordinator` tests observe exact per-frame partial and final behavior with zero
/// pipe-scheduling nondeterminism.
struct SyntheticSessionBackend {
    diarization_dir: Option<PathBuf>,
    session: Option<Box<dyn WorkerSession>>,
    emitted_events: Vec<UtteranceEvent>,
}

impl SyntheticSessionBackend {
    fn new(diarization_dir: Option<PathBuf>) -> Self {
        Self {
            diarization_dir,
            session: None,
            emitted_events: Vec::new(),
        }
    }
}

impl InferenceBackend for SyntheticSessionBackend {
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError> {
        if self.session.is_some() {
            return Ok(());
        }
        let init = WorkerInitConfig {
            profile_id: config.active_model_profile.clone(),
            model_dir: PathBuf::from("synthetic-model"),
            execution_provider: config.execution_provider,
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
            diarization_dir: if config.enable_remote_diarization {
                self.diarization_dir.clone()
            } else {
                None
            },
            separation_dir: None,
            runtimes_dir: None,
        };
        let session = SyntheticWorkerFactory
            .create_session(&init)
            .map_err(PortError::from)?;
        self.session = Some(session);
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        let Some(session) = self.session.as_mut() else {
            return Err(PortError::Inference(
                "synthetic worker session not running".to_owned(),
            ));
        };
        let chunk = IpcAudioChunk {
            source: frame.source,
            timestamp_ms: frame.timestamp_ms,
            vad_probability: vad.probability,
            vad_speech: vad.is_speech,
            samples: frame.samples.clone(),
        };
        let responses = session.process_audio(&chunk).map_err(PortError::from)?;
        let events: Vec<UtteranceEvent> = responses
            .into_iter()
            .filter_map(audex_inference::WorkerResponse::into_utterance_event)
            .collect();
        self.emitted_events.extend(events.iter().cloned());
        Ok(events)
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        let Some(session) = self.session.as_mut() else {
            return Ok(Vec::new());
        };
        let responses = session.flush().map_err(PortError::from)?;
        let events: Vec<UtteranceEvent> = responses
            .into_iter()
            .filter_map(audex_inference::WorkerResponse::into_utterance_event)
            .collect();
        self.emitted_events.extend(events.iter().cloned());
        Ok(events)
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        self.session = None;
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.session.is_some()
    }
}

fn build_delayed_echo_signal(system_signal: &[f32], delay_samples: usize, gain: f32) -> Vec<f32> {
    let mut mic_signal = vec![0.0_f32; system_signal.len()];
    for i in delay_samples..system_signal.len() {
        mic_signal[i] = gain * system_signal[i - delay_samples];
    }
    mic_signal
}

type AecStepFrames = (usize, Vec<DualAudioFrame>, Vec<DualAudioFrame>);

fn run_dual_aec_stream(
    system_signal: &[f32],
    mic_signal: &[f32],
    converge_frame: usize,
) -> (Vec<AecStepFrames>, Vec<f32>) {
    assert_eq!(system_signal.len(), mic_signal.len());
    let total_frames = system_signal.len() / VAD_FRAME_SAMPLES;
    let mut aec = DualAecProcessor::new().expect("construct DualAecProcessor");
    let mut steps = Vec::with_capacity(total_frames.saturating_sub(converge_frame));
    let mut cleaned_mic_samples = Vec::with_capacity(system_signal.len());

    for frame_idx in 0..total_frames {
        let start = frame_idx * VAD_FRAME_SAMPLES;
        let end = start + VAD_FRAME_SAMPLES;
        let ts = (frame_idx as u64) * VAD_FRAME_DURATION_MS;

        let sys_out = aec.process_frame(make_audio_frame(
            AudioSource::System,
            system_signal[start..end].to_vec(),
            ts,
        ));
        let mic_out = aec.process_frame(make_audio_frame(
            AudioSource::Mic,
            mic_signal[start..end].to_vec(),
            ts,
        ));
        for emitted in &mic_out {
            cleaned_mic_samples.extend_from_slice(&emitted.samples);
        }
        if frame_idx >= converge_frame {
            steps.push((frame_idx, sys_out, mic_out));
        }
    }
    (steps, cleaned_mic_samples)
}

fn build_synthetic_coordinator(
    temp_root: &Path,
    config_dir: &Path,
    output_dir: PathBuf,
    enable_remote_diarization: bool,
    diarization_dir: Option<PathBuf>,
) -> SessionCoordinator<
    EnergyVad,
    SyntheticSessionBackend,
    WarpOverlayPresenter,
    RecordingTrayNotifier,
> {
    let config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(output_dir),
        enable_remote_diarization,
        session_silence_timeout_secs: 30,
        ..AppConfig::default()
    };
    let paths = SessionPaths::from_app_dirs(temp_root.join("Documents"), config_dir);
    SessionCoordinator::new(
        config,
        paths,
        EnergyVad::default(),
        SyntheticSessionBackend::new(diarization_dir),
        WarpOverlayPresenter::new(420, 132, 96.0),
        RecordingTrayNotifier::default(),
    )
    .with_clock(fixed_clock)
}

fn has_live_partial_for(
    snapshot: &audex_core::ports::SubtitleSnapshot,
    speaker: SpeakerLabel,
) -> bool {
    snapshot
        .lines
        .iter()
        .any(|line| !line.is_final && line.speaker == speaker)
}

fn run_real_worker_attribution_session(
    temp_root: &Path,
    label: &str,
    install_diarization_pack: bool,
    enable_remote_diarization: bool,
) -> (bool, String) {
    let config_dir = temp_root.join(format!("config-{label}"));
    let cache_dir = temp_root.join(format!("models-{label}"));
    let output_dir = temp_root.join(format!("transcripts-{label}"));
    fs::create_dir_all(&cache_dir).expect("create cache dir");

    if install_diarization_pack {
        import_offline_and_register_catalog_manifest(
            &temp_root.join(format!("offline-diar-{label}")),
            &cache_dir,
            REMOTE_DIARIZATION_PROFILE_ID,
            SYNTHETIC_DIARIZATION_FILES,
        );
    }

    let spec = WorkerLaunchSpec::custom(
        env!("CARGO_BIN_EXE_audex"),
        vec!["--inference-worker".to_owned()],
        &cache_dir,
    )
    .with_env(ENV_SYNTHETIC_WORKER, "1")
    .with_startup_timeout(Duration::from_secs(10))
    .with_shutdown_timeout(Duration::from_secs(5))
    .with_flush_timeout(Duration::from_secs(2));

    let config = AppConfig {
        listening_mode: ListeningMode::AlwaysOn,
        output_dir: Some(output_dir.clone()),
        enable_remote_diarization,
        session_silence_timeout_secs: 30,
        ..AppConfig::default()
    };
    let paths = SessionPaths::from_app_dirs(temp_root.join("Documents"), &config_dir);
    let mut coordinator = SessionCoordinator::new(
        config,
        paths,
        EnergyVad::default(),
        ChildWorkerBackend::new(spec),
        WarpOverlayPresenter::new(420, 132, 96.0),
        RecordingTrayNotifier::default(),
    )
    .with_clock(fixed_clock);

    coordinator
        .start_listening(true)
        .expect("start Always-on session");
    let diarization_active = coordinator
        .inference_mut()
        .active_info()
        .expect("active worker info")
        .diarization_active;

    let stub = DualStubAudioCapture::with_defaults();
    stub.push_tone(AudioSource::Mic, 440.0, 0.35, 4, 1_000);
    stub.push_tone(AudioSource::System, 520.0, 0.35, 4, 1_200);
    while let Ok(frame) = stub.frames_receiver().try_recv() {
        coordinator.on_audio_frame(frame).expect("process frame");
    }
    coordinator
        .stop_listening()
        .expect("flush and shut down worker");

    let saved = fs::read_dir(&output_dir)
        .expect("read transcript output dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        })
        .expect(".txt transcript must be persisted");
    let body = fs::read_to_string(&saved).expect("read saved transcript");
    (diarization_active, body)
}

#[test]
fn synthetic_speaker_to_mic_acoustic_bleed_is_suppressed_end_to_end() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");

    let total_frames = 125_usize; // 4.0 s at 16 kHz (512 samples/frame)
    let converge_frames = 62_usize; // ~2.0 s warm-up for AEC3 convergence
    let total_samples = total_frames * VAD_FRAME_SAMPLES;

    let system_signal = generate_speech_like_signal(total_samples, 0xA0DE_2001, 0.45);
    let mic_bleed_signal = build_delayed_echo_signal(&system_signal, 480, 0.5);

    // Prove raw un-cancelled Mic echo bleed WOULD trigger EnergyVad without AEC3.
    let mut raw_vad = EnergyVad::default();
    let raw_mic_triggers = (converge_frames..total_frames)
        .filter(|&frame_idx| {
            let start = frame_idx * VAD_FRAME_SAMPLES;
            raw_vad
                .speech_probability_for(
                    AudioSource::Mic,
                    &mic_bleed_signal[start..start + VAD_FRAME_SAMPLES],
                )
                .expect("raw mic vad")
                >= 0.5
        })
        .count();
    assert!(
        raw_mic_triggers > 20,
        "raw un-cancelled Mic echo bleed must trigger VAD, got {raw_mic_triggers} frames"
    );

    let (post_aec_steps, cleaned_mic_samples) =
        run_dual_aec_stream(&system_signal, &mic_bleed_signal, converge_frames);
    let half = cleaned_mic_samples.len() / 2;
    let raw_echo_db = compute_rms_dbfs(&mic_bleed_signal[half..cleaned_mic_samples.len()]);
    let post_aec_db = compute_rms_dbfs(&cleaned_mic_samples[half..]);
    let erle_db = raw_echo_db - post_aec_db;
    assert!(
        erle_db >= 12.0,
        "expected >= 12 dB converged ERLE, raw={raw_echo_db:.2} dBFS, post={post_aec_db:.2} dBFS, ERLE={erle_db:.2} dB"
    );

    let mut coordinator =
        build_synthetic_coordinator(temp.path(), &config_dir, output_dir, false, None);
    coordinator
        .start_listening(true)
        .expect("start Auto-listen");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    let mut last_ts = 0_u64;
    for (_idx, sys_frames, mic_frames) in post_aec_steps {
        for frame in sys_frames.into_iter().chain(mic_frames) {
            last_ts = last_ts.max(frame.timestamp_ms);
            coordinator
                .on_audio_frame(frame)
                .expect("process converged post-AEC frame");
        }
    }
    for i in 1..=3_u64 {
        let ts = last_ts + i * VAD_FRAME_DURATION_MS;
        coordinator
            .on_audio_frame(make_audio_frame(
                AudioSource::System,
                vec![0.0_f32; VAD_FRAME_SAMPLES],
                ts,
            ))
            .expect("trailing System silence");
        coordinator
            .on_audio_frame(make_audio_frame(
                AudioSource::Mic,
                vec![0.0_f32; VAD_FRAME_SAMPLES],
                ts + 1,
            ))
            .expect("trailing Mic silence");
    }

    let transcript_path = coordinator
        .current_transcript_path()
        .expect("System playback utterance must create transcript file")
        .to_path_buf();
    assert!(
        coordinator
            .on_tick(last_ts + 35_000)
            .expect("session silence timeout")
            .close_session
    );

    let body = fs::read_to_string(&transcript_path).expect("read persisted transcript");
    assert!(
        body.contains("[20:31] System: Synthetic system utterance 1"),
        "expected System playback utterance persisted in transcript, got:\n{body}"
    );
    assert!(
        !body.contains("] Mic:") && !body.contains("Synthetic mic"),
        "post-AEC converged Mic echo bleed must NOT trigger Mic utterances, got:\n{body}"
    );

    let (_vad, backend, overlay, _tray) = coordinator.into_parts();
    assert!(
        backend
            .emitted_events
            .iter()
            .any(|e| e.source == AudioSource::System && e.is_final)
    );
    assert!(
        backend
            .emitted_events
            .iter()
            .all(|e| e.source != AudioSource::Mic),
        "post-AEC converged Mic echo bleed must produce zero Mic events, got: {:?}",
        backend.emitted_events
    );
    assert!(
        overlay
            .last_png()
            .expect("WARP overlay PNG rendered")
            .starts_with(&PNG_MAGIC)
    );
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn synthetic_double_talk_preserves_near_end_mic_and_shows_simultaneous_non_flickering_partials() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");

    let total_samples = 140 * VAD_FRAME_SAMPLES; // 4.48 s at 16 kHz
    let burst_start = 40_000_usize; // 2.5 s (frame 78)
    let burst_end = 59_200_usize; // 3.7 s (frame 116)

    let system_signal = generate_speech_like_signal(total_samples, 0xCAFE_2020, 0.45);
    let near_end_burst = generate_speech_like_signal(burst_end - burst_start, 0xBEEF_3030, 0.65);
    let mut mic_signal = build_delayed_echo_signal(&system_signal, 480, 0.5);
    for (offset, &sample) in near_end_burst.iter().enumerate() {
        mic_signal[burst_start + offset] += sample;
    }

    let (frames_by_step, _cleaned) = run_dual_aec_stream(&system_signal, &mic_signal, 48);
    let mut coordinator = build_synthetic_coordinator(
        temp.path(),
        &config_dir,
        output_dir,
        true,
        Some(temp.path().join("diarization")),
    );
    coordinator
        .start_listening(true)
        .expect("start Auto-listen");

    let mut echo_only_mic_events = 0_usize;
    let mut simultaneous_dual_partial_steps = 0_usize;
    let mut saw_mic_final_while_system_partial_active = false;
    let mut last_ts = 0_u64;

    for (frame_idx, sys_frames, mic_frames) in frames_by_step {
        for frame in sys_frames {
            let had_mic =
                has_live_partial_for(&coordinator.subtitle_snapshot(), SpeakerLabel::Speaker(1));
            last_ts = last_ts.max(frame.timestamp_ms);
            coordinator.on_audio_frame(frame).expect("System frame");
            if had_mic {
                assert!(
                    has_live_partial_for(
                        &coordinator.subtitle_snapshot(),
                        SpeakerLabel::Speaker(1)
                    ),
                    "System frame update must never overwrite an active Mic partial (frame {frame_idx})"
                );
            }
        }
        for frame in mic_frames {
            let had_sys =
                has_live_partial_for(&coordinator.subtitle_snapshot(), SpeakerLabel::Speaker(2));
            last_ts = last_ts.max(frame.timestamp_ms);
            coordinator.on_audio_frame(frame).expect("Mic frame");
            if had_sys {
                assert!(
                    has_live_partial_for(
                        &coordinator.subtitle_snapshot(),
                        SpeakerLabel::Speaker(2)
                    ),
                    "Mic frame update/finalization must preserve an active System partial (frame {frame_idx})"
                );
            }
        }

        let snapshot = coordinator.subtitle_snapshot();
        let active_partials: Vec<_> = snapshot.lines.iter().filter(|l| !l.is_final).collect();
        let has_final_mic = snapshot
            .lines
            .iter()
            .any(|l| l.is_final && l.speaker == SpeakerLabel::Speaker(1));

        if frame_idx < 75
            && snapshot
                .lines
                .iter()
                .any(|l| l.speaker == SpeakerLabel::Speaker(1))
        {
            echo_only_mic_events += 1;
        }
        if (78..116).contains(&frame_idx)
            && active_partials.len() == 2
            && has_live_partial_for(&snapshot, SpeakerLabel::Speaker(1))
            && has_live_partial_for(&snapshot, SpeakerLabel::Speaker(2))
        {
            simultaneous_dual_partial_steps += 1;
        }
        if frame_idx >= 118
            && has_final_mic
            && active_partials.len() == 1
            && active_partials[0].speaker == SpeakerLabel::Speaker(2)
        {
            saw_mic_final_while_system_partial_active = true;
        }
    }

    assert_eq!(echo_only_mic_events, 0);
    assert!(
        simultaneous_dual_partial_steps >= 20,
        "expected >= 20 double-talk steps with simultaneous partials, got {simultaneous_dual_partial_steps}"
    );
    assert!(saw_mic_final_while_system_partial_active);

    let transcript_path = coordinator
        .current_transcript_path()
        .expect("transcript file created when Mic finalized")
        .to_path_buf();
    assert!(
        coordinator
            .on_tick(last_ts + 35_000)
            .expect("session close tick")
            .close_session
    );
    assert!(!coordinator.subtitle_snapshot().visible);

    let body = fs::read_to_string(&transcript_path).expect("read double-talk transcript");
    assert!(body.contains("[20:31] Speaker 1: Synthetic mic utterance 1"));
    assert!(body.contains("[20:31] Speaker 2: Synthetic system utterance 1"));
    assert!(!body.contains("] Me:") && !body.contains("] Remote:"));
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn dual_channel_neutral_speaker_attribution_diarization_on_vs_off_and_summarizer() {
    let temp = tempfile::tempdir().expect("tempdir");

    // Case 1: Diarization enabled (`remote-diarization-pack` installed) -> Speaker 1 / Speaker 2.
    let (diar_on_active, body_on) =
        run_real_worker_attribution_session(temp.path(), "diar-on", true, true);
    assert!(diar_on_active);
    assert!(body_on.contains("[20:31] Speaker 1: Synthetic mic utterance 1"));
    assert!(body_on.contains("[20:31] Speaker 2: Synthetic system utterance 1"));
    assert!(!body_on.contains("] Me:") && !body_on.contains("] Remote:"));

    let diarized_summary = summarize_for_filename(&body_on);
    assert!(
        !diarized_summary.contains("Me") && !diarized_summary.contains("Speaker"),
        "summarizer must strip neutral Speaker N prefixes cleanly, got: {diarized_summary}"
    );

    // Case 2: Diarization disabled -> neutral Mic / System channel labels.
    let (diar_off_active, body_off) =
        run_real_worker_attribution_session(temp.path(), "diar-off", false, false);
    assert!(!diar_off_active);
    assert!(body_off.contains("[20:31] Mic: Synthetic mic utterance 1"));
    assert!(body_off.contains("[20:31] System: Synthetic system utterance 1"));
    assert!(!body_off.contains("] Me:") && !body_off.contains("] Remote:"));

    // Filename summarizer strips Mic:/System: prefixes while preserving "System" in topic phrases.
    let topic_summary = summarize_for_filename(
        "[20:31] System: System architecture latency budget\n\
         [20:31] Mic: Confirming system deployment plan",
    );
    assert!(
        topic_summary.to_ascii_lowercase().contains("system"),
        "summarizer must preserve 'System' in genuine topic phrases, got: {topic_summary}"
    );
    assert!(
        !topic_summary.to_ascii_lowercase().contains("mic"),
        "summarizer must strip 'Mic:' speaker prefix, got: {topic_summary}"
    );

    let prefix_only_summary = summarize_for_filename(
        "[20:31] System: Q4 release checklist\n[20:31] Mic: Q4 release checklist",
    );
    assert!(
        !prefix_only_summary.to_ascii_lowercase().contains("system")
            && !prefix_only_summary.to_ascii_lowercase().contains("mic"),
        "summarizer must strip standalone Mic:/System: prefixes, got: {prefix_only_summary}"
    );
    assert!(!contains_raw_audio_files(temp.path()));
}

fn list_txt_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
        })
        .collect()
}

/// Cross-crate test backend combining worker hysteresis RMS gating (`>= 0.008` for 3 onset frames)
/// with [`is_non_speech_or_degenerate_repetition`] from `audex-core`.
struct WhisperFilteredHysteresisBackend {
    running: bool,
    start_count: usize,
    shutdown_count: usize,
    onset_frames: usize,
    filtered_hallucinations: usize,
    scripted_decodes: std::collections::VecDeque<String>,
}

impl WhisperFilteredHysteresisBackend {
    fn new(decodes: &[&str]) -> Self {
        Self {
            running: false,
            start_count: 0,
            shutdown_count: 0,
            onset_frames: 0,
            filtered_hallucinations: 0,
            scripted_decodes: decodes.iter().map(|s| (*s).to_owned()).collect(),
        }
    }
}

impl InferenceBackend for WhisperFilteredHysteresisBackend {
    fn ensure_started(&mut self, _config: &AppConfig) -> Result<(), PortError> {
        if !self.running {
            self.running = true;
            self.start_count += 1;
            self.onset_frames = 0;
        }
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        _vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        if !self.running {
            return Err(PortError::Inference("worker not running".to_owned()));
        }
        let rms = if frame.samples.is_empty() {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let mean_sq =
                frame.samples.iter().map(|&s| s * s).sum::<f32>() / (frame.samples.len() as f32);
            mean_sq.sqrt()
        };
        if rms < 0.008 {
            self.onset_frames = 0;
            return Ok(Vec::new());
        }
        self.onset_frames += 1;
        if self.onset_frames < 3 {
            return Ok(Vec::new());
        }
        self.onset_frames = 0;

        let Some(raw_text) = self.scripted_decodes.pop_front() else {
            return Ok(Vec::new());
        };
        if is_non_speech_or_degenerate_repetition(&raw_text) {
            self.filtered_hallucinations += 1;
            return Ok(Vec::new());
        }
        Ok(vec![UtteranceEvent {
            source: frame.source,
            speaker: frame.source.default_speaker(),
            text: raw_text,
            is_final: true,
            overlap: false,
            timestamp_ms: frame.timestamp_ms,
        }])
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        self.onset_frames = 0;
        Ok(Vec::new())
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        if self.running {
            self.running = false;
            self.shutdown_count += 1;
            self.onset_frames = 0;
        }
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.running
    }
}

fn feed_constant_mic_frames<I: InferenceBackend>(
    coordinator: &mut SessionCoordinator<EnergyVad, I, WarpOverlayPresenter, RecordingTrayNotifier>,
    amplitude: f32,
    count: usize,
    ts: &mut u64,
) {
    for _ in 0..count {
        let frame = make_audio_frame(AudioSource::Mic, vec![amplitude; VAD_FRAME_SAMPLES], *ts);
        coordinator.on_audio_frame(frame).expect("process frame");
        *ts += VAD_FRAME_DURATION_MS;
    }
}

#[test]
fn auto_listen_ambient_noise_and_filtered_whisper_hallucinations_emit_zero_files_and_toasts() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");
    fs::create_dir_all(&output_dir).expect("create primary output dir");
    let paths = SessionPaths::from_app_dirs(temp.path().join("Documents"), &config_dir);
    let fallback_dir = paths.fallback_output_dir.clone();

    let mut config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(output_dir.clone()),
        session_silence_timeout_secs: 30,
        worker_idle_timeout_secs: 60,
        ..AppConfig::default()
    };
    config
        .set_active_model_profile("whisper-base-fp32-gpu")
        .expect("select Whisper FP32");

    let backend = WhisperFilteredHysteresisBackend::new(&[
        "[MUSIC]",
        "(gentle music)",
        "[BLANK_AUDIO]",
        "Let's review the Whisper multilingual test plan.",
    ]);
    let mut coordinator = SessionCoordinator::new(
        config,
        paths,
        EnergyVad::default(),
        backend,
        WarpOverlayPresenter::new(420, 132, 96.0),
        RecordingTrayNotifier::default(),
    )
    .with_clock(fixed_clock);

    coordinator
        .start_listening(true)
        .expect("start Auto-listen");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    // 1. Ambient -54 dBFS noise floor (amplitude ~0.002) stays Monitoring with 0 worker starts.
    let ambient_dbfs = compute_rms_dbfs(&vec![0.002_f32; VAD_FRAME_SAMPLES]);
    assert!((-55.0..=-53.0).contains(&ambient_dbfs));
    let mut ts = 100_u64;
    feed_constant_mic_frames(&mut coordinator, 0.002, 20, &mut ts);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert_eq!(coordinator.inference_mut().start_count, 0);

    // 2. Speech onset starts worker; 3 Whisper hallucinations + ambient frames produce zero finals.
    feed_constant_mic_frames(&mut coordinator, 0.12, 9, &mut ts);
    assert_eq!(coordinator.state(), &ListeningState::Transcribing);
    assert_eq!(coordinator.inference_mut().start_count, 1);
    assert_eq!(coordinator.inference_mut().filtered_hallucinations, 3);
    assert!(coordinator.current_transcript_path().is_none());
    feed_constant_mic_frames(&mut coordinator, 0.002, 10, &mut ts);

    // 3. Session silence timeout closes empty session with zero files/toasts; idle timeout stops worker.
    let close_empty = coordinator.on_tick(ts + 30_000).expect("empty close");
    assert!(close_empty.close_session && close_empty.hide_overlay);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(!coordinator.subtitle_snapshot().visible);
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    assert!(
        coordinator
            .on_tick(ts + 60_000)
            .expect("empty idle")
            .shutdown_worker
    );
    assert!(!coordinator.inference_mut().is_worker_running());
    assert_eq!(coordinator.inference_mut().shutdown_count, 1);

    // 4. Subsequent real session respawns worker, creates 1 .txt file, and emits 1 Transcript Saved toast.
    let mut ts2 = ts + 70_000;
    feed_constant_mic_frames(&mut coordinator, 0.15, 4, &mut ts2);
    assert_eq!(coordinator.inference_mut().start_count, 2);
    assert!(coordinator.subtitle_snapshot().visible);
    let saved_path = coordinator
        .current_transcript_path()
        .expect("real utterance must create transcript file")
        .to_path_buf();

    let close_real = coordinator.on_tick(ts2 + 30_000).expect("real close");
    assert!(close_real.close_session && close_real.hide_overlay);
    assert!(!coordinator.subtitle_snapshot().visible);

    assert_eq!(list_txt_files(&output_dir).len(), 1);
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());
    let persisted = fs::read_to_string(&saved_path).expect("read persisted transcript");
    assert!(persisted.contains("Let's review the Whisper multilingual test plan."));
    assert!(
        !persisted.contains("[MUSIC]")
            && !persisted.contains("gentle music")
            && !persisted.contains("[BLANK_AUDIO]")
    );

    let (_vad, backend, overlay, tray) = coordinator.into_parts();
    assert_eq!(backend.filtered_hallucinations, 3);
    assert!(
        overlay
            .last_png()
            .expect("WARP overlay PNG")
            .starts_with(&PNG_MAGIC)
    );
    let saved_toasts: Vec<_> = tray
        .notifications
        .iter()
        .filter(|n| n.title == "Transcript Saved")
        .collect();
    assert_eq!(saved_toasts.len(), 1);
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn explicit_cuda_whisper_fp32_fallback_notice_is_concise_and_deduplicated_across_idle_respawns() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");

    // 1. Auto mode with missing CUDA and DirectML available must select Hybrid DirectML+CPU silently.
    let auto_plan = resolve_whisper_fp32_ep_plan(
        WHISPER_FP32_PROFILE_ID,
        ExecutionProvider::Auto,
        Err("CUDA provider requires missing runtime libraries: cudnn64_9.dll"),
        true,
    );
    assert_eq!(auto_plan.encoder.primary_ep, ExecutionProvider::DirectMl);
    assert_eq!(auto_plan.decoder.primary_ep, ExecutionProvider::Cpu);
    assert!(
        auto_plan.preflight_notice.is_none(),
        "Auto mode must not emit a spurious CUDA-missing toast on DirectML installs"
    );

    // 2. Explicit CUDA mode with missing cudnn64_9.dll falls back to Hybrid DirectML+CPU with a notice.
    let cuda_plan = resolve_whisper_fp32_ep_plan(
        WHISPER_FP32_PROFILE_ID,
        ExecutionProvider::Cuda,
        Err("CUDA provider requires missing runtime libraries: cudnn64_9.dll"),
        true,
    );
    assert_eq!(cuda_plan.encoder.primary_ep, ExecutionProvider::DirectMl);
    assert_eq!(cuda_plan.decoder.primary_ep, ExecutionProvider::Cpu);
    let preflight_notice = cuda_plan
        .preflight_notice
        .expect("explicit CUDA pre-flight failure must produce fallback notice");

    let mut config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        execution_provider: ExecutionProvider::Cuda,
        output_dir: Some(output_dir),
        session_silence_timeout_secs: 30,
        worker_idle_timeout_secs: 60,
        ..AppConfig::default()
    };
    config
        .set_active_model_profile("whisper-base-fp32-gpu")
        .expect("select Whisper FP32");

    let mut coordinator = build_test_coordinator(config.clone(), temp.path(), &config_dir);
    coordinator
        .start_listening(true)
        .expect("start Auto-listen");

    // Session 1 onset (4 consecutive frames) spawns worker and reports the explicit CUDA fallback once.
    let mut ts1 = 1_000_u64;
    feed_constant_mic_frames(&mut coordinator, 0.35, 4, &mut ts1);
    coordinator
        .report_worker_fallback(&preflight_notice)
        .expect("report explicit CUDA fallback");

    // 30 s silence closes session; 60 s idle shuts down worker.
    assert!(
        coordinator
            .on_tick(32_000)
            .expect("close session 1")
            .close_session
    );
    assert!(
        coordinator
            .on_tick(65_000)
            .expect("idle worker shutdown")
            .shutdown_worker
    );
    assert!(!coordinator.inference_mut().is_worker_running());

    // Session 2 onset (4 consecutive frames) respawns worker -> identical (model, EP) fallback must deduplicate.
    let mut ts2 = 70_000_u64;
    feed_constant_mic_frames(&mut coordinator, 0.35, 4, &mut ts2);
    assert_eq!(coordinator.inference_mut().start_count, 2);
    coordinator
        .report_worker_fallback(&preflight_notice)
        .expect("duplicate explicit CUDA fallback after respawn");

    // Switching execution_provider to DirectML resets deduplication; a raw ORT C++ failure
    // sanitized via `audex_inference::sanitize_ort_error_summary` emits 1 concise CPU notice.
    let updated_config = AppConfig {
        execution_provider: ExecutionProvider::DirectMl,
        ..config
    };
    coordinator
        .apply_config_update(updated_config)
        .expect("switch execution provider to DirectML");

    let raw_ort_err = r#"E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548 onnxruntime::ProviderLibrary::Get [ONNXRuntimeError] : 1 : FAIL : LoadLibrary failed with error 126 "" when trying to load "DirectML.dll""#;
    let sanitized = sanitize_ort_error_summary(raw_ort_err);
    assert!(!sanitized.contains("provider_bridge_ort"));
    assert!(!sanitized.contains(r"E:\_work"));
    coordinator
        .report_worker_fallback(&format!(
            "DirectML unavailable ({sanitized}); fell back to CPU"
        ))
        .expect("report DirectML fallback after EP change");

    let (_vad, _backend, _overlay, tray) = coordinator.into_parts();
    let warnings: Vec<_> = tray
        .notifications
        .iter()
        .filter(|n| n.level == NotificationLevel::Warning)
        .collect();
    assert_eq!(
        warnings.len(),
        2,
        "expected 1 deduplicated CUDA->DirectML warning + 1 post-EP-change DirectML->CPU warning, got: {warnings:?}"
    );

    // Warning 1: concise CUDA -> Hybrid DirectML + CPU notice.
    assert!(warnings[0].body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS);
    assert!(warnings[0].body.contains("cudnn64_9.dll"));
    assert!(
        warnings[0]
            .body
            .ends_with("Continuing with DirectML encoder + CPU decoder."),
        "unexpected CUDA fallback notice: {}",
        warnings[0].body
    );
    assert!(!warnings[0].body.contains("provider_bridge_ort"));

    // Warning 2: concise sanitized DirectML -> CPU notice.
    assert!(warnings[1].body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS);
    assert!(
        warnings[1].body.ends_with("Continuing on CPU."),
        "unexpected DirectML fallback notice: {}",
        warnings[1].body
    );
    assert!(!warnings[1].body.contains("provider_bridge_ort"));
    assert!(!warnings[1].body.contains(r"E:\_work"));
}

#[test]
fn repro_brief_chime_and_repetitive_hallucination_emit_no_transcript() {
    let temp = tempfile::tempdir().expect("tempdir");
    let scripted = [
        (false, "I don't know. I don't know. I don't know."),
        (true, "I don't know. I don't know. I don't know."),
        (false, "你好好好好好好"),
        (true, "你好好好好好好"),
    ];
    let (mut coordinator, output_dir, fallback_dir) =
        start_ipc_auto_listen_coordinator(temp.path(), IpcRoundTripBackend::scripted(&scripted));

    // (a) Brief 3-frame chime (96 ms) followed by silence must stay in Monitoring without
    // spawning or starting the inference backend.
    let mut ts = 1_000_u64;
    feed_constant_mic_frames(&mut coordinator, 0.35, 3, &mut ts);
    feed_constant_mic_frames(&mut coordinator, 0.0, 3, &mut ts);
    assert_eq!(
        coordinator.state(),
        &ListeningState::Monitoring,
        "brief 3-frame chime must not wake transcription"
    );
    assert_eq!(
        coordinator.inference_mut().start_count,
        0,
        "brief 3-frame chime must not start the inference backend"
    );

    // (b) Sustained speech frames wake a session that receives only degenerate repetitive
    // hallucinations; ending on silence timeout must create zero .txt files and zero toasts.
    let mut session_ts = 2_000_u64;
    feed_constant_mic_frames(&mut coordinator, 0.35, 8, &mut session_ts);
    assert_eq!(coordinator.state(), &ListeningState::Transcribing);
    assert_eq!(coordinator.inference_mut().start_count, 1);

    let close = coordinator
        .on_tick(session_ts + 30_000)
        .expect("close session on silence timeout");
    assert!(close.close_session && close.hide_overlay);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(!coordinator.subtitle_snapshot().visible);
    assert!(coordinator.current_transcript_path().is_none());
    assert_eq!(
        list_txt_files(&output_dir),
        Vec::<PathBuf>::new(),
        "repetitive hallucinations must not create .txt files in output_dir"
    );
    assert_eq!(
        list_txt_files(&fallback_dir),
        Vec::<PathBuf>::new(),
        "repetitive hallucinations must not create .txt files in fallback_dir"
    );

    let (_vad, backend, _overlay, tray) = coordinator.into_parts();
    assert_eq!(
        backend.scripted.as_ref().map(VecDeque::len),
        Some(0),
        "all 4 scripted degenerate hallucinations must have been emitted and filtered"
    );
    assert_eq!(
        count_transcript_saved_toasts(&tray),
        0,
        "repetitive hallucinations must not post Transcript Saved notification, got: {:?}",
        tray.notifications
    );
}

/// Generates stationary synthetic fan noise combining `60 Hz` mains/motor rumble with steady
/// broadband fan hiss at an arbitrary sample rate.
fn generate_fan_rumble_and_hiss_at_rate(
    num_samples: usize,
    sample_rate_hz: u32,
    seed: u64,
    rumble_amp: f32,
    hiss_amp: f32,
) -> Vec<f32> {
    let mut prng = seed | 1;
    let (mut p0, mut p1) = (0.0_f32, 0.0_f32);
    #[allow(clippy::cast_precision_loss)]
    let sr = sample_rate_hz as f32;

    (0..num_samples)
        .map(|idx| {
            prng = prng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let white = ((prng >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
            p0 = 0.96 * p0 + 0.04 * white;
            p1 = 0.85 * p1 + 0.15 * white;
            #[allow(clippy::cast_precision_loss)]
            let t = (idx as f32) / sr;
            let rumble = rumble_amp * (TAU * 60.0 * t).sin();
            let hiss = hiss_amp * (p0 * 1.4 + p1 * 0.9 + white * 0.35);
            (rumble + hiss).clamp(-0.95, 0.95)
        })
        .collect()
}

/// Generates stationary synthetic fan noise combining `60 Hz` mains/motor rumble with steady
/// broadband fan hiss at `16 kHz`.
fn generate_fan_rumble_and_hiss(
    num_samples: usize,
    seed: u64,
    rumble_amp: f32,
    hiss_amp: f32,
) -> Vec<f32> {
    generate_fan_rumble_and_hiss_at_rate(
        num_samples,
        AEC3_SAMPLE_RATE_HZ,
        seed,
        rumble_amp,
        hiss_amp,
    )
}

/// Binary `0x02` IPC round-trip [`InferenceBackend`] that encodes every frame with
/// [`write_audio_samples`], decodes it back via [`read_parent_message`], records the decoded
/// [`IpcAudioChunk`] metadata, and forwards to either [`SyntheticWorkerFactory`] or scripted
/// utterance events triggered on VAD-confirmed frames.
struct IpcRoundTripBackend {
    running: bool,
    start_count: usize,
    shutdown_count: usize,
    session: Option<Box<dyn WorkerSession>>,
    scripted: Option<VecDeque<(bool, String)>>,
    received_chunks: Vec<(AudioSource, u64, f32, bool)>,
}

impl IpcRoundTripBackend {
    fn synthetic() -> Self {
        Self {
            running: false,
            start_count: 0,
            shutdown_count: 0,
            session: None,
            scripted: None,
            received_chunks: Vec::new(),
        }
    }

    fn scripted(events: &[(bool, &str)]) -> Self {
        Self {
            running: false,
            start_count: 0,
            shutdown_count: 0,
            session: None,
            scripted: Some(
                events
                    .iter()
                    .map(|&(is_final, text)| (is_final, text.to_owned()))
                    .collect(),
            ),
            received_chunks: Vec::new(),
        }
    }
}

impl InferenceBackend for IpcRoundTripBackend {
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError> {
        if self.running {
            return Ok(());
        }
        if self.scripted.is_none() {
            let init = WorkerInitConfig {
                profile_id: config.active_model_profile.clone(),
                model_dir: PathBuf::from("synthetic-model"),
                execution_provider: config.execution_provider,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            };
            let session = SyntheticWorkerFactory
                .create_session(&init)
                .map_err(PortError::from)?;
            self.session = Some(session);
        }
        self.running = true;
        self.start_count += 1;
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        if !self.running {
            return Err(PortError::Inference("IPC worker not running".to_owned()));
        }

        // Round-trip through the real binary `0x02` wire protocol.
        let mut wire = Vec::new();
        write_audio_samples(
            &mut wire,
            frame.source,
            frame.timestamp_ms,
            vad,
            &frame.samples,
        )
        .map_err(|err| PortError::Inference(err.to_string()))?;

        let mut cursor = Cursor::new(wire);
        let decoded = match read_parent_message(&mut cursor)
            .map_err(|err| PortError::Inference(err.to_string()))?
        {
            Some(ParentMessage::Audio(chunk)) => chunk,
            other => {
                return Err(PortError::Inference(format!(
                    "expected binary 0x02 Audio frame, got {other:?}"
                )));
            }
        };
        assert_eq!(decoded.source, frame.source);
        assert_eq!(decoded.timestamp_ms, frame.timestamp_ms);
        assert_eq!(decoded.vad_speech, vad.is_speech);
        assert_eq!(decoded.samples.len(), frame.samples.len());
        self.received_chunks.push((
            decoded.source,
            decoded.timestamp_ms,
            decoded.vad_probability,
            decoded.vad_speech,
        ));

        if let Some(scripted) = self.scripted.as_mut() {
            if !decoded.vad_speech {
                return Ok(Vec::new());
            }
            let Some((is_final, text)) = scripted.pop_front() else {
                return Ok(Vec::new());
            };
            return Ok(vec![UtteranceEvent {
                source: decoded.source,
                speaker: decoded.source.default_speaker(),
                text,
                is_final,
                overlap: false,
                timestamp_ms: decoded.timestamp_ms,
            }]);
        }

        let session = self
            .session
            .as_mut()
            .ok_or_else(|| PortError::Inference("synthetic session missing".to_owned()))?;
        let responses = session.process_audio(&decoded).map_err(PortError::from)?;
        Ok(responses
            .into_iter()
            .filter_map(audex_inference::WorkerResponse::into_utterance_event)
            .collect())
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        let Some(session) = self.session.as_mut() else {
            return Ok(Vec::new());
        };
        let responses = session.flush().map_err(PortError::from)?;
        Ok(responses
            .into_iter()
            .filter_map(audex_inference::WorkerResponse::into_utterance_event)
            .collect())
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        if self.running {
            self.running = false;
            self.session = None;
            self.shutdown_count += 1;
        }
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.running
    }
}

type IpcTestCoordinator =
    SessionCoordinator<EnergyVad, IpcRoundTripBackend, WarpOverlayPresenter, RecordingTrayNotifier>;

fn start_ipc_auto_listen_coordinator(
    temp_root: &Path,
    backend: IpcRoundTripBackend,
) -> (IpcTestCoordinator, PathBuf, PathBuf) {
    let config_dir = temp_root.join("config");
    let output_dir = temp_root.join("transcripts");
    fs::create_dir_all(&output_dir).expect("create output dir");
    let paths = SessionPaths::from_app_dirs(temp_root.join("Documents"), &config_dir);
    let fallback_dir = paths.fallback_output_dir.clone();
    let config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(output_dir.clone()),
        session_silence_timeout_secs: 30,
        worker_idle_timeout_secs: 60,
        ..AppConfig::default()
    };
    let mut coordinator = SessionCoordinator::new(
        config,
        paths,
        EnergyVad::default(),
        backend,
        WarpOverlayPresenter::new(420, 132, 96.0),
        RecordingTrayNotifier::default(),
    )
    .with_clock(fixed_clock);
    coordinator
        .start_listening(true)
        .expect("start Auto-listen coordinator");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    (coordinator, output_dir, fallback_dir)
}

fn filter_mic_and_system_pair(
    aec: &mut DualAecProcessor,
    noise_filter: &mut MicNoiseFilter,
    sys_samples: Vec<f32>,
    mic_samples: Vec<f32>,
    timestamp_ms: u64,
) -> (Vec<DualAudioFrame>, Vec<DualAudioFrame>) {
    let mut sys_out = aec.process_frame(make_audio_frame(
        AudioSource::System,
        sys_samples,
        timestamp_ms,
    ));
    let mut mic_out = aec.process_frame(make_audio_frame(
        AudioSource::Mic,
        mic_samples,
        timestamp_ms,
    ));
    for frame in &mut sys_out {
        noise_filter.process_frame(frame);
    }
    for frame in &mut mic_out {
        noise_filter.process_frame(frame);
    }
    (sys_out, mic_out)
}

fn count_transcript_saved_toasts(tray: &RecordingTrayNotifier) -> usize {
    tray.notifications
        .iter()
        .filter(|note| note.title == "Transcript Saved")
        .count()
}

#[test]
fn stationary_fan_noise_through_aec_and_mic_noise_filter_never_wakes_coordinator() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (mut coordinator, output_dir, fallback_dir) =
        start_ipc_auto_listen_coordinator(temp.path(), IpcRoundTripBackend::synthetic());

    // 3.2 s (100 frames) of continuous stationary fan noise (60 Hz rumble + steady broadband hiss).
    let total_frames = 100_usize;
    let total_samples = total_frames * VAD_FRAME_SAMPLES;
    let raw_fan = generate_fan_rumble_and_hiss(total_samples, 0xFA00_2901, 0.06, 0.045);

    // Prove raw un-filtered fan noise WOULD trigger EnergyVad without MicNoiseFilter.
    let mut raw_vad = EnergyVad::default();
    let raw_triggers = (0..total_frames)
        .filter(|&idx| {
            let start = idx * VAD_FRAME_SAMPLES;
            raw_vad
                .speech_probability_for(
                    AudioSource::Mic,
                    &raw_fan[start..start + VAD_FRAME_SAMPLES],
                )
                .expect("raw fan vad")
                >= VAD_ONSET_PROB_THRESHOLD
        })
        .count();
    assert!(
        raw_triggers >= 50,
        "raw un-filtered fan noise must exceed VAD threshold, got {raw_triggers} frames"
    );

    let mut aec = DualAecProcessor::new().expect("construct DualAecProcessor");
    let mut noise_filter = MicNoiseFilter::new();
    let mut filtered_mic_all = Vec::with_capacity(total_samples);
    let mut post_filter_frames = Vec::with_capacity(total_frames);
    let mut last_ts = 0_u64;

    for frame_idx in 0..total_frames {
        let start = frame_idx * VAD_FRAME_SAMPLES;
        let ts = (frame_idx as u64) * VAD_FRAME_DURATION_MS;
        last_ts = ts;

        let (sys_frames, mic_frames) = filter_mic_and_system_pair(
            &mut aec,
            &mut noise_filter,
            vec![0.0_f32; VAD_FRAME_SAMPLES],
            raw_fan[start..start + VAD_FRAME_SAMPLES].to_vec(),
            ts,
        );
        assert!(
            !aec.is_aec_active(),
            "silent System loopback must keep AEC3 idle-bypassed (frame {frame_idx})"
        );

        for frame in sys_frames {
            coordinator.on_audio_frame(frame).expect("system frame");
        }
        for frame in mic_frames {
            filtered_mic_all.extend_from_slice(&frame.samples);
            post_filter_frames.push(frame.clone());
            coordinator.on_audio_frame(frame).expect("mic fan frame");
        }

        assert_eq!(
            coordinator.state(),
            &ListeningState::Monitoring,
            "continuous fan noise must stay Monitoring (frame {frame_idx})"
        );
    }

    // Verify >= 12 dB steady-state attenuation over the final 1.28 s after adaptation.
    let steady_start = 60 * VAD_FRAME_SAMPLES;
    let raw_steady_db = compute_rms_dbfs(&raw_fan[steady_start..]);
    let post_steady_db = compute_rms_dbfs(&filtered_mic_all[steady_start..]);
    let attenuation_db = raw_steady_db - post_steady_db;
    assert!(
        attenuation_db >= 12.0,
        "expected >= 12 dB steady-state fan attenuation; raw={raw_steady_db:.2} dBFS, post={post_steady_db:.2} dBFS, atten={attenuation_db:.2} dB"
    );

    // Also verify binary `0x02` IPC + SyntheticWorkerSession emits zero events when fed the
    // steady-state fan frames directly with non-speech VAD decisions.
    let mut direct_ipc = IpcRoundTripBackend::synthetic();
    direct_ipc
        .ensure_started(&AppConfig::default())
        .expect("start direct synthetic IPC backend");
    let non_speech = VadFrameDecision::new(0.05, false);
    for frame in &post_filter_frames[60..] {
        let events = direct_ipc
            .process_frame(frame, non_speech)
            .expect("binary 0x02 IPC round-trip");
        assert!(
            events.is_empty(),
            "non-speech fan frames over binary 0x02 IPC must emit zero events, got {events:?}"
        );
    }
    assert_eq!(direct_ipc.flush_session().expect("flush"), Vec::new());
    assert_eq!(direct_ipc.received_chunks.len(), total_frames - 60);

    let _ = coordinator.on_tick(last_ts + 35_000).expect("silence tick");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(coordinator.current_transcript_path().is_none());
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    let (_vad, backend, _overlay, tray) = coordinator.into_parts();
    assert_eq!(backend.start_count, 0);
    assert_eq!(backend.received_chunks, Vec::new());
    assert_eq!(count_transcript_saved_toasts(&tray), 0);
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn brief_system_notification_chime_stays_monitoring_with_zero_worker_writes() {
    let temp = tempfile::tempdir().expect("tempdir");
    let (mut coordinator, output_dir, fallback_dir) =
        start_ipc_auto_listen_coordinator(temp.path(), IpcRoundTripBackend::synthetic());
    let mut noise_filter = MicNoiseFilter::new();

    #[allow(clippy::cast_precision_loss)]
    let sr = AEC3_SAMPLE_RATE_HZ as f32;
    let build_chime_frame = |idx: usize, ts: u64| -> DualAudioFrame {
        let samples: Vec<f32> = (0..VAD_FRAME_SAMPLES)
            .map(|s| {
                #[allow(clippy::cast_precision_loss)]
                let t = ((idx * VAD_FRAME_SAMPLES + s) as f32) / sr;
                0.30 * (TAU * 880.0 * t).sin() + 0.25 * (TAU * 1_320.0 * t).sin()
            })
            .collect();
        make_audio_frame(AudioSource::System, samples, ts)
    };

    // Two brief Windows notification chimes (3 frames = 96 ms, then 2 frames = 64 ms) on System
    // separated and followed by silence.
    let mut ts = 500_u64;
    for chime_frames in [3_usize, 2_usize] {
        for idx in 0..chime_frames {
            let mut chime = build_chime_frame(idx, ts);
            let before = chime.clone();
            noise_filter.process_frame(&mut chime);
            assert_eq!(
                chime, before,
                "System frames must bypass MicNoiseFilter untouched"
            );
            coordinator.on_audio_frame(chime).expect("chime frame");
            ts += VAD_FRAME_DURATION_MS;
            assert_eq!(coordinator.state(), &ListeningState::Monitoring);
            assert!(!coordinator.subtitle_snapshot().visible);
            assert_eq!(coordinator.subtitle_snapshot().lines, Vec::new());
        }
        for _ in 0..8 {
            coordinator
                .on_audio_frame(make_audio_frame(
                    AudioSource::System,
                    vec![0.0_f32; VAD_FRAME_SAMPLES],
                    ts,
                ))
                .expect("post-chime silence");
            ts += VAD_FRAME_DURATION_MS;
            assert_eq!(coordinator.state(), &ListeningState::Monitoring);
        }
    }

    let _ = coordinator.on_tick(ts + 35_000).expect("silence tick");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(coordinator.current_transcript_path().is_none());
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    let (_vad, backend, _overlay, tray) = coordinator.into_parts();
    assert_eq!(backend.start_count, 0);
    assert_eq!(backend.received_chunks, Vec::new());
    assert_eq!(count_transcript_saved_toasts(&tray), 0);
}

fn assert_replayed_fan_and_onset_vad_decisions(
    received_chunks: &[(AudioSource, u64, f32, bool)],
    speech_start_ts: u64,
    confirm_ts: u64,
) {
    let replayed_fan_mic: Vec<_> = received_chunks
        .iter()
        .filter(|&&(src, ts, _, _)| src == AudioSource::Mic && ts < speech_start_ts)
        .collect();
    assert!(
        !replayed_fan_mic.is_empty(),
        "pre-speech fan frames must be replayed over binary 0x02 IPC"
    );
    assert!(
        replayed_fan_mic
            .iter()
            .all(|&&(_, _, prob, is_speech)| !is_speech && prob < VAD_ONSET_PROB_THRESHOLD),
        "prior fan frames must replay with is_speech == false and low probability, got: {replayed_fan_mic:?}"
    );

    let onset_mic_frames: Vec<_> = received_chunks
        .iter()
        .filter(|&&(src, ts, _, _)| {
            src == AudioSource::Mic && ts >= speech_start_ts && ts <= confirm_ts
        })
        .collect();
    assert_eq!(onset_mic_frames.len(), VAD_ONSET_CONSECUTIVE_FRAMES);
    assert!(
        onset_mic_frames
            .iter()
            .all(|&&(_, _, prob, _)| prob >= VAD_ONSET_PROB_THRESHOLD),
        "all 4 onset frames must carry probability >= {VAD_ONSET_PROB_THRESHOLD}, got: {onset_mic_frames:?}"
    );
    assert!(
        onset_mic_frames[..VAD_ONSET_CONSECUTIVE_FRAMES - 1]
            .iter()
            .all(|&&(_, _, _, is_speech)| !is_speech),
        "pre-confirmation onset frames keep is_speech == false when buffered"
    );
    assert!(onset_mic_frames[VAD_ONSET_CONSECUTIVE_FRAMES - 1].3);
}

#[test]
fn speech_over_adapted_fan_noise_confirms_in_four_frames_replays_vad_and_saves_multilingual_speech()
{
    let temp = tempfile::tempdir().expect("tempdir");
    let utterances = [
        (false, "Yes"),
        (true, "Yes."),
        (false, "No, no, wait a second"),
        (true, "No, no, wait a second."),
        (false, "好的，谢谢"),
        (true, "好的，谢谢。"),
        (false, "今天我们一起 review the Q4 release"),
        (true, "今天我们一起 review the Q4 release checklist."),
    ];
    let (mut coordinator, output_dir, fallback_dir) =
        start_ipc_auto_listen_coordinator(temp.path(), IpcRoundTripBackend::scripted(&utterances));

    // 1.664 s (52 frames) of steady fan noise followed by 12 frames of speech over the same fan.
    let fan_frames = 52_usize;
    let speech_frames = 12_usize;
    let total_frames = fan_frames + speech_frames;
    let total_samples = total_frames * VAD_FRAME_SAMPLES;

    let fan = generate_fan_rumble_and_hiss(total_samples, 0xFA00_2903, 0.06, 0.045);
    let speech = generate_speech_like_signal(speech_frames * VAD_FRAME_SAMPLES, 0x5EE0_2903, 0.55);
    let mut mic_signal = fan;
    let speech_start_sample = fan_frames * VAD_FRAME_SAMPLES;
    for (offset, &sample) in speech.iter().enumerate() {
        mic_signal[speech_start_sample + offset] =
            (mic_signal[speech_start_sample + offset] + sample).clamp(-0.95, 0.95);
    }

    let mut aec = DualAecProcessor::new().expect("construct DualAecProcessor");
    let mut noise_filter = MicNoiseFilter::new();
    let mut last_ts = 0_u64;
    let mut onset_frame_offset: Option<usize> = None;

    for frame_idx in 0..total_frames {
        let start = frame_idx * VAD_FRAME_SAMPLES;
        let ts = (frame_idx as u64) * VAD_FRAME_DURATION_MS;
        last_ts = ts;

        let (sys_frames, mic_frames) = filter_mic_and_system_pair(
            &mut aec,
            &mut noise_filter,
            vec![0.0_f32; VAD_FRAME_SAMPLES],
            mic_signal[start..start + VAD_FRAME_SAMPLES].to_vec(),
            ts,
        );
        assert!(!aec.is_aec_active());

        for frame in sys_frames.into_iter().chain(mic_frames) {
            coordinator.on_audio_frame(frame).expect("process frame");
        }

        if frame_idx < fan_frames {
            assert_eq!(
                coordinator.state(),
                &ListeningState::Monitoring,
                "fan adaptation frame {frame_idx} must stay Monitoring"
            );
        } else if onset_frame_offset.is_none()
            && coordinator.state() == &ListeningState::Transcribing
        {
            onset_frame_offset = Some(frame_idx - fan_frames + 1);
        }
    }

    // Confirm exact 4-frame (128 ms <= 300 ms) VAD onset confirmation over adapted fan noise.
    assert_eq!(
        onset_frame_offset,
        Some(VAD_ONSET_CONSECUTIVE_FRAMES),
        "speech over adapted fan noise must confirm onset in exactly {VAD_ONSET_CONSECUTIVE_FRAMES} frames (128 ms <= 300 ms)"
    );
    let onset_latency_ms = (VAD_ONSET_CONSECUTIVE_FRAMES as u64) * VAD_FRAME_DURATION_MS;
    assert!(onset_latency_ms <= 300);

    let expected_finals = [
        "Yes.",
        "No, no, wait a second.",
        "好的，谢谢。",
        "今天我们一起 review the Q4 release checklist.",
    ];

    // Live subtitles must show all 4 finalized genuine utterances cleanly while Transcribing.
    let live_snapshot = coordinator.subtitle_snapshot();
    assert!(live_snapshot.visible);
    let live_texts: Vec<&str> = live_snapshot
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect();
    assert_eq!(live_texts, expected_finals);

    let transcript_path = coordinator
        .current_transcript_path()
        .expect("multilingual speech must create transcript file")
        .to_path_buf();

    let close = coordinator
        .on_tick(last_ts + 35_000)
        .expect("session silence close");
    assert!(close.close_session && close.hide_overlay);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(!coordinator.subtitle_snapshot().visible);

    assert_eq!(list_txt_files(&output_dir).len(), 1);
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    let persisted = fs::read_to_string(&transcript_path).expect("read persisted transcript");
    for expected in expected_finals {
        assert!(
            persisted.contains(expected),
            "expected saved transcript to contain {expected:?}, got:\n{persisted}"
        );
    }

    // Verify pre-speech replay over binary `0x02` IPC carried each frame's real VadFrameDecision.
    let speech_start_ts = (fan_frames as u64) * VAD_FRAME_DURATION_MS;
    let confirm_ts =
        ((fan_frames + VAD_ONSET_CONSECUTIVE_FRAMES - 1) as u64) * VAD_FRAME_DURATION_MS;
    let (_vad, backend, overlay, tray) = coordinator.into_parts();
    assert_eq!(backend.start_count, 1);
    assert_replayed_fan_and_onset_vad_decisions(
        &backend.received_chunks,
        speech_start_ts,
        confirm_ts,
    );

    assert_eq!(count_transcript_saved_toasts(&tray), 1);
    assert!(
        overlay
            .last_png()
            .expect("WARP overlay PNG rendered")
            .starts_with(&PNG_MAGIC)
    );
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn degenerate_partial_and_final_hallucinations_clear_stale_partials_and_emit_zero_files() {
    let temp = tempfile::tempdir().expect("tempdir");
    // Session 1: exclusively degenerate Partial + Final loops and non-speech tags.
    // Session 2: valid Partial followed by degenerate Final, then valid Partial followed by empty Final.
    let scripted = [
        // Session 1 (8 speech frames)
        (false, "Thank you. Thank you. Thank you."),
        (true, "Thank you. Thank you. Thank you."),
        (false, "the the the the"),
        (true, "the the the the"),
        (false, "谢谢观看谢谢观看谢谢观看"),
        (true, "你好好好好好好"),
        (false, "[MUSIC]"),
        (true, "（笑声） ♪ ♫ <|nospeech|>"),
        // Session 2 (4 speech frames)
        (false, "Checking microphone input"),
        (true, "I don't know. I don't know. I don't know."),
        (false, "Testing second phrase"),
        (true, ""),
    ];
    let (mut coordinator, output_dir, fallback_dir) =
        start_ipc_auto_listen_coordinator(temp.path(), IpcRoundTripBackend::scripted(&scripted));

    // Session 1: wake with 4 speech frames (1st scripted event emitted on frame 4), then 7 more.
    let mut ts = 1_000_u64;
    feed_constant_mic_frames(&mut coordinator, 0.35, 3, &mut ts);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    for step in 0..8 {
        feed_constant_mic_frames(&mut coordinator, 0.35, 1, &mut ts);
        assert_eq!(coordinator.state(), &ListeningState::Transcribing);
        assert!(
            !coordinator.subtitle_snapshot().visible,
            "degenerate Partial/Final at step {step} must never display subtitles"
        );
        assert!(coordinator.current_transcript_path().is_none());
    }

    let close1 = coordinator.on_tick(ts + 35_000).expect("close session 1");
    assert!(close1.close_session && close1.hide_overlay);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    // Session 2: valid Partial shows live subtitle, then degenerate Final clears it cleanly;
    // second valid Partial shows live subtitle, then empty Final (worker-suppressed) clears it.
    let mut ts2 = ts + 70_000;
    // Reset channel hysteresis with one silent frame, then wake in 4 speech frames.
    feed_constant_mic_frames(&mut coordinator, 0.0, 2, &mut ts2);
    feed_constant_mic_frames(&mut coordinator, 0.35, 4, &mut ts2);
    assert_eq!(coordinator.state(), &ListeningState::Transcribing);
    let snap_partial_1 = coordinator.subtitle_snapshot();
    assert!(snap_partial_1.visible);
    assert_eq!(snap_partial_1.lines.len(), 1);
    assert_eq!(snap_partial_1.lines[0].text, "Checking microphone input");
    assert!(!snap_partial_1.lines[0].is_final);

    // Degenerate Final must clear the prior valid Partial and keep zero files on disk.
    feed_constant_mic_frames(&mut coordinator, 0.35, 1, &mut ts2);
    assert!(!coordinator.subtitle_snapshot().visible);
    assert_eq!(coordinator.subtitle_snapshot().lines, Vec::new());
    assert!(coordinator.current_transcript_path().is_none());

    // Second valid Partial followed by empty Final (as emitted when worker suppresses Final).
    feed_constant_mic_frames(&mut coordinator, 0.35, 1, &mut ts2);
    let snap_partial_2 = coordinator.subtitle_snapshot();
    assert!(snap_partial_2.visible);
    assert_eq!(snap_partial_2.lines[0].text, "Testing second phrase");

    feed_constant_mic_frames(&mut coordinator, 0.35, 1, &mut ts2);
    assert!(!coordinator.subtitle_snapshot().visible);
    assert_eq!(coordinator.subtitle_snapshot().lines, Vec::new());
    assert!(coordinator.current_transcript_path().is_none());

    let close2 = coordinator.on_tick(ts2 + 35_000).expect("close session 2");
    assert!(close2.close_session && close2.hide_overlay);
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    let (_vad, _backend, _overlay, tray) = coordinator.into_parts();
    assert_eq!(count_transcript_saved_toasts(&tray), 0);
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn auto_listen_standby_quiet_and_stationary_fan_noise_stays_low_cpu_without_worker_wake() {
    const NATIVE_RATE_HZ: u32 = 48_000;
    const CHUNK_SAMPLES_48K: usize =
        VAD_FRAME_SAMPLES * (NATIVE_RATE_HZ as usize / AEC3_SAMPLE_RATE_HZ as usize);
    const PHASE_FRAMES: usize = 156; // ~5 s per phase (312 frames = 9.984 s total)
    const TOTAL_FRAMES: usize = PHASE_FRAMES * 2;
    #[cfg(debug_assertions)]
    const MAX_STANDBY_ELAPSED: Duration = Duration::from_secs(4);
    #[cfg(not(debug_assertions))]
    const MAX_STANDBY_ELAPSED: Duration = Duration::from_millis(200);

    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");
    fs::create_dir_all(&output_dir).expect("create output dir");
    let paths = SessionPaths::from_app_dirs(temp.path().join("Documents"), &config_dir);
    let fallback_dir = paths.fallback_output_dir.clone();

    let config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(output_dir.clone()),
        session_silence_timeout_secs: 30,
        worker_idle_timeout_secs: 60,
        ..AppConfig::default()
    };

    let mut coordinator = build_test_coordinator(config, temp.path(), &config_dir);
    coordinator
        .start_listening(true)
        .expect("start Auto-listen coordinator");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    // Pre-generate 10 s of 48 kHz standby audio before starting the wall-clock timer:
    // Phase A (0..5 s): pure digital silence; Phase B (5..10 s): stationary fan noise (~0.08..0.12 peak).
    let quiet_48k = vec![0.0_f32; PHASE_FRAMES * CHUNK_SAMPLES_48K];
    let fan_48k = generate_fan_rumble_and_hiss_at_rate(
        PHASE_FRAMES * CHUNK_SAMPLES_48K,
        NATIVE_RATE_HZ,
        0xFA00_3004,
        0.06,
        0.045,
    );

    let mut mic_resampler = MonoResampler::new(NATIVE_RATE_HZ).expect("48 kHz -> 16 kHz resampler");
    let mut aec = DualAecProcessor::new().expect("construct DualAecProcessor");
    let mut noise_filter = MicNoiseFilter::new();
    let mut resampled_frames: Vec<Vec<f32>> = Vec::with_capacity(2);
    let mut processed_mic_frames = 0_usize;
    let mut timestamp_ms = 0_u64;

    let started = Instant::now();
    for frame_idx in 0..TOTAL_FRAMES {
        let chunk_48k = if frame_idx < PHASE_FRAMES {
            let start = frame_idx * CHUNK_SAMPLES_48K;
            &quiet_48k[start..start + CHUNK_SAMPLES_48K]
        } else {
            let start = (frame_idx - PHASE_FRAMES) * CHUNK_SAMPLES_48K;
            &fan_48k[start..start + CHUNK_SAMPLES_48K]
        };

        // Occasional quiet System loopback silence tail (keeps AEC3 idle-bypassed).
        if frame_idx % 4 == 0 {
            let mut sys_out = aec.process_frame(make_audio_frame(
                AudioSource::System,
                vec![0.0_f32; VAD_FRAME_SAMPLES],
                timestamp_ms,
            ));
            for mut sys_frame in sys_out.drain(..) {
                noise_filter.process_frame(&mut sys_frame);
                coordinator
                    .on_audio_frame(sys_frame)
                    .expect("process quiet System standby frame");
            }
        }

        resampled_frames.clear();
        mic_resampler
            .push_mono_into(chunk_48k, &mut resampled_frames)
            .expect("resample 48 kHz Mic frame to 16 kHz");

        for mic_16k in resampled_frames.drain(..) {
            let mic_out =
                aec.process_frame(make_audio_frame(AudioSource::Mic, mic_16k, timestamp_ms));
            assert!(
                !aec.is_aec_active(),
                "quiet System loopback must keep AEC3 idle-bypassed (frame {frame_idx})"
            );
            for mut mic_frame in mic_out {
                noise_filter.process_frame(&mut mic_frame);
                coordinator
                    .on_audio_frame(mic_frame)
                    .expect("process Mic standby frame");
                processed_mic_frames += 1;
                assert_eq!(
                    coordinator.state(),
                    &ListeningState::Monitoring,
                    "Auto-listen standby must stay Monitoring throughout quiet and fan phases (frame {frame_idx})"
                );
            }
            timestamp_ms += VAD_FRAME_DURATION_MS;
        }
    }
    let elapsed = started.elapsed();

    println!(
        "auto_listen_standby_10s_48khz: processed_mic_frames={processed_mic_frames}, elapsed={elapsed:?}"
    );
    assert!(
        processed_mic_frames >= TOTAL_FRAMES - 2,
        "expected ~{TOTAL_FRAMES} resampled 16 kHz Mic frames, got {processed_mic_frames}"
    );
    assert!(
        elapsed < MAX_STANDBY_ELAPSED,
        "10 s of simulated 48 kHz Auto-listen standby took {elapsed:?} (budget < {MAX_STANDBY_ELAPSED:?})"
    );

    let _ = coordinator
        .on_tick(timestamp_ms + 35_000)
        .expect("standby silence tick");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(coordinator.current_transcript_path().is_none());
    assert_eq!(list_txt_files(&output_dir), Vec::<PathBuf>::new());
    assert_eq!(list_txt_files(&fallback_dir), Vec::<PathBuf>::new());

    let (_vad, backend, _overlay, tray) = coordinator.into_parts();
    assert_eq!(
        backend.start_count, 0,
        "inference worker must never spawn during quiet or stationary fan standby"
    );
    assert!(!backend.is_worker_running());
    assert_eq!(backend.seen_frames, Vec::new());
    assert_eq!(count_transcript_saved_toasts(&tray), 0);
    assert!(!contains_raw_audio_files(temp.path()));
}

#[test]
fn synthetic_pipeline_with_large_gpu_and_canary_writes_display_name_header_and_releases_worker() {
    let cases = [
        (
            "distil-whisper-large-v3.5-fp32-gpu",
            ModelTier::LargeGpu,
            "Distil-Whisper Large v3.5",
            ExecutionProvider::DirectMl,
        ),
        (
            "canary-1b-v2-int8",
            ModelTier::HighAccuracy,
            "NVIDIA Canary 1B v2",
            ExecutionProvider::Cpu,
        ),
    ];

    for (profile_id, expected_tier, expected_display_name, expected_ep) in cases {
        let temp = tempfile::tempdir().expect("tempdir");
        let config_dir = temp.path().join("config");
        let cache_dir = temp.path().join("models");
        let output_dir = temp.path().join("transcripts");
        fs::create_dir_all(&cache_dir).expect("create cache dir");

        let mut config = AppConfig {
            listening_mode: ListeningMode::VoiceActivated,
            output_dir: Some(output_dir.clone()),
            session_silence_timeout_secs: 30,
            worker_idle_timeout_secs: 60,
            ..AppConfig::default()
        };
        config
            .set_active_model_profile(profile_id)
            .expect("select catalog profile");
        assert_eq!(config.model_tier, expected_tier);

        let audex_bin = env!("CARGO_BIN_EXE_audex");
        let spec =
            WorkerLaunchSpec::custom(audex_bin, vec!["--inference-worker".to_owned()], &cache_dir)
                .with_env(ENV_SYNTHETIC_WORKER, "1")
                .with_startup_timeout(Duration::from_secs(10))
                .with_shutdown_timeout(Duration::from_secs(5))
                .with_flush_timeout(Duration::from_millis(500));
        let backend = ChildWorkerBackend::new(spec);
        let paths = SessionPaths::from_app_dirs(temp.path().join("Documents"), &config_dir);

        let mut coordinator = SessionCoordinator::new(
            config,
            paths,
            EnergyVad::default(),
            backend,
            WarpOverlayPresenter::new(720, 220, 96.0),
            RecordingTrayNotifier::default(),
        )
        .with_clock(fixed_clock);
        coordinator
            .start_listening(true)
            .expect("start Auto-listen coordinator");

        let capture = DualStubAudioCapture::with_defaults();
        capture.push_silence(AudioSource::Mic, 2, 100);
        capture.push_tone(AudioSource::Mic, 440.0, 0.45, 5, 1_000);
        capture.push_tone(AudioSource::System, 520.0, 0.45, 3, 1_200);
        capture.push_silence(AudioSource::Mic, 3, 1_400);
        capture.push_silence(AudioSource::System, 3, 1_500);
        while let Ok(frame) = capture.frames_receiver().try_recv() {
            coordinator.on_audio_frame(frame).expect("process frame");
        }
        assert_eq!(coordinator.state(), &ListeningState::Transcribing);

        let worker_info = coordinator
            .inference_mut()
            .active_info()
            .expect("worker active info populated");
        assert_eq!(worker_info.profile_id, profile_id);
        assert_eq!(worker_info.active_ep, expected_ep);

        let close_actions = coordinator
            .on_tick(1_500 + 30_000)
            .expect("30 s silence tick closes session");
        assert!(close_actions.close_session);
        assert!(close_actions.hide_overlay);
        assert!(!close_actions.shutdown_worker);

        let txt_files = list_txt_files(&output_dir);
        assert_eq!(
            txt_files.len(),
            1,
            "expected one UTF-8 transcript file for {profile_id}, got {txt_files:?}"
        );
        let body = fs::read_to_string(&txt_files[0]).expect("read UTF-8 transcript");
        assert!(body.contains("# Audex Transcript"));
        assert!(
            body.contains(&format!("Model: {expected_display_name}\n")),
            "expected 'Model: {expected_display_name}' header for {profile_id}, got:\n{body}"
        );
        assert!(body.contains("Synthetic mic utterance"));
        assert!(body.contains("Synthetic system utterance"));

        let idle_actions = coordinator
            .on_tick(1_500 + 60_000)
            .expect("60 s idle tick releases worker");
        assert!(idle_actions.shutdown_worker);

        let (_vad, backend, _overlay, tray) = coordinator.into_parts();
        assert!(!backend.is_worker_running());
        assert_eq!(count_transcript_saved_toasts(&tray), 1);
        assert!(!contains_raw_audio_files(temp.path()));
    }
}

#[test]
fn offline_import_external_onnx_data_weights_verifies_flat_layout_and_fails_closed_on_corruption() {
    const SYNTHETIC_DISTIL_EXTERNAL_FILES: &[ModelFileSpec] = &[
        ModelFileSpec {
            relative_path: "encoder_model.onnx",
            download_path: "onnx/encoder_model.onnx",
            sha256: SYNTHETIC_MODEL_SHA256,
            size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
        },
        ModelFileSpec {
            relative_path: "encoder_model.onnx_data",
            download_path: "onnx/encoder_model.onnx_data",
            sha256: SYNTHETIC_MODEL_SHA256,
            size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
        },
        ModelFileSpec {
            relative_path: "decoder_model_merged.onnx",
            download_path: "onnx/decoder_model_merged.onnx",
            sha256: SYNTHETIC_MODEL_SHA256,
            size_bytes: SYNTHETIC_MODEL_BYTES.len() as u64,
        },
        ModelFileSpec {
            relative_path: "tokenizer.json",
            download_path: "tokenizer.json",
            sha256: SYNTHETIC_TOKENS_SHA256,
            size_bytes: SYNTHETIC_TOKENS_BYTES.len() as u64,
        },
        ModelFileSpec {
            relative_path: "config.json",
            download_path: "config.json",
            sha256: SYNTHETIC_TOKENS_SHA256,
            size_bytes: SYNTHETIC_TOKENS_BYTES.len() as u64,
        },
    ];

    let temp = tempfile::tempdir().expect("tempdir");
    let source_dir = temp.path().join("offline-large-gpu");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&source_dir).expect("create offline source dir");

    let pinned = find_profile("distil-whisper-large-v3.5-fp32-gpu")
        .expect("distil-whisper-large-v3.5-fp32-gpu in catalog");
    assert_eq!(pinned.files.len(), SYNTHETIC_DISTIL_EXTERNAL_FILES.len());
    for (pinned_file, synth_file) in pinned
        .files
        .iter()
        .zip(SYNTHETIC_DISTIL_EXTERNAL_FILES.iter())
    {
        assert_eq!(pinned_file.relative_path, synth_file.relative_path);
        let bytes = if synth_file.sha256 == SYNTHETIC_TOKENS_SHA256 {
            SYNTHETIC_TOKENS_BYTES
        } else {
            SYNTHETIC_MODEL_BYTES
        };
        fs::write(source_dir.join(synth_file.relative_path), bytes)
            .expect("write synthetic artifact");
    }

    let synthetic_profile = ModelProfileSpec {
        files: SYNTHETIC_DISTIL_EXTERNAL_FILES,
        ..*pinned
    };

    // 1. Valid multi-file .onnx + .onnx_data offline import succeeds in flat profile directory.
    let manifest = import_offline_profile(&synthetic_profile, &source_dir, &cache_dir)
        .expect("valid external-weights offline import succeeds");
    assert_eq!(manifest.profile_id, pinned.id);
    assert_eq!(manifest.files.len(), 5);
    assert!(is_profile_spec_installed(&cache_dir, &synthetic_profile));
    verify_installed_profile(&cache_dir, &synthetic_profile)
        .expect("SHA-256 verification of flat .onnx + .onnx_data layout passes");

    let profile_dir = cache_dir.join(pinned.id);
    for entry in fs::read_dir(&profile_dir).expect("read installed profile dir") {
        let entry = entry.expect("dir entry");
        assert!(
            entry.path().is_file(),
            "external-weights profile directory must stay flat without subdirectories: {:?}",
            entry.path()
        );
    }
    assert!(profile_dir.join("encoder_model.onnx").is_file());
    assert!(profile_dir.join("encoder_model.onnx_data").is_file());

    delete_installed_profile(&cache_dir, pinned.id).expect("delete installed profile");
    assert!(!profile_dir.exists());

    // 2. Corrupted .onnx_data external weights file (same byte length, wrong SHA-256) fails closed
    //    leaving zero partial files.
    let mut corrupted = SYNTHETIC_MODEL_BYTES.to_vec();
    corrupted[0] ^= 0xff;
    fs::write(source_dir.join("encoder_model.onnx_data"), &corrupted)
        .expect("corrupt external weights");
    let err = import_offline_profile(&synthetic_profile, &source_dir, &cache_dir)
        .expect_err("corrupted .onnx_data must fail SHA-256 verification");
    assert!(
        matches!(err, DownloadError::ChecksumMismatch { .. }),
        "expected ChecksumMismatch on corrupted .onnx_data, got: {err:?}"
    );
    assert!(!is_profile_spec_installed(&cache_dir, &synthetic_profile));
    assert!(
        !profile_dir.exists()
            || fs::read_dir(&profile_dir)
                .expect("read profile dir after failure")
                .next()
                .is_none(),
        "failed offline import must leave zero partial or stale files in {}",
        profile_dir.display()
    );
}

fn sha256_hex_str(bytes: &[u8]) -> &'static str {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Box::leak(hex.into_boxed_str())
}

fn make_zip_archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zip = ZipWriter::new(&mut buf);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        for (entry_name, payload) in entries {
            zip.start_file(*entry_name, opts).expect("start zip entry");
            zip.write_all(payload).expect("write zip payload");
        }
        zip.finish().expect("finish zip archive");
    }
    buf.into_inner()
}

struct IntegrationCudaFixture {
    ort_dll: Vec<u8>,
    shared_dll: Vec<u8>,
    cuda_provider_dll: Vec<u8>,
    cudnn_dll: Vec<u8>,
    ort_nupkg: Vec<u8>,
    cudnn_zip: Vec<u8>,
    archives: Vec<CudaRuntimeArchiveSpec>,
    dlls: Vec<CudaRuntimeDllSpec>,
}

impl IntegrationCudaFixture {
    fn build(ort_url: &'static str, cudnn_url: &'static str) -> Self {
        let ort_dll = b"integration-ort-gpu-1.24.4-dll".to_vec();
        let shared_dll = b"integration-ort-providers-shared-dll".to_vec();
        let cuda_provider_dll = b"integration-ort-providers-cuda-dll".to_vec();
        let cudnn_dll = b"integration-cudnn-9.10-ops-dll".to_vec();

        let ort_nupkg = make_zip_archive(&[
            ("runtimes/win-x64/native/onnxruntime.dll", &ort_dll),
            (
                "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
                &shared_dll,
            ),
            (
                "runtimes/win-x64/native/onnxruntime_providers_cuda.dll",
                &cuda_provider_dll,
            ),
        ]);
        let cudnn_zip = make_zip_archive(&[
            ("cudnn-archive/bin/12.8/cudnn_ops64_9.dll", &cudnn_dll),
            (
                "cudnn-archive/bin/12.8/cudnn_adv64_9.dll",
                b"unused-269mib-adv-dll",
            ),
        ]);

        let archives = vec![
            CudaRuntimeArchiveSpec {
                id: "ort-gpu",
                display_name: "ONNX Runtime GPU",
                version: "1.24.4",
                file_name: "ort-gpu-1.24.4.nupkg",
                url: ort_url,
                size_bytes: ort_nupkg.len() as u64,
                sha256: sha256_hex_str(&ort_nupkg),
            },
            CudaRuntimeArchiveSpec {
                id: "cudnn",
                display_name: "NVIDIA cuDNN",
                version: "9.10.2.21",
                file_name: "cudnn-9.10.zip",
                url: cudnn_url,
                size_bytes: cudnn_zip.len() as u64,
                sha256: sha256_hex_str(&cudnn_zip),
            },
        ];
        let dlls = vec![
            CudaRuntimeDllSpec {
                file_name: "onnxruntime.dll",
                archive_id: "ort-gpu",
                size_bytes: ort_dll.len() as u64,
                sha256: sha256_hex_str(&ort_dll),
            },
            CudaRuntimeDllSpec {
                file_name: "onnxruntime_providers_shared.dll",
                archive_id: "ort-gpu",
                size_bytes: shared_dll.len() as u64,
                sha256: sha256_hex_str(&shared_dll),
            },
            CudaRuntimeDllSpec {
                file_name: "onnxruntime_providers_cuda.dll",
                archive_id: "ort-gpu",
                size_bytes: cuda_provider_dll.len() as u64,
                sha256: sha256_hex_str(&cuda_provider_dll),
            },
            CudaRuntimeDllSpec {
                file_name: "cudnn_ops64_9.dll",
                archive_id: "cudnn",
                size_bytes: cudnn_dll.len() as u64,
                sha256: sha256_hex_str(&cudnn_dll),
            },
        ];

        Self {
            ort_dll,
            shared_dll,
            cuda_provider_dll,
            cudnn_dll,
            ort_nupkg,
            cudnn_zip,
            archives,
            dlls,
        }
    }

    fn spec(&self) -> CudaRuntimePackSpec<'_> {
        CudaRuntimePackSpec {
            version: "integration-cuda-pack-1.24.4",
            archives: &self.archives,
            dlls: &self.dlls,
        }
    }

    fn write_layout_a(&self, dir: &Path) {
        fs::create_dir_all(dir).expect("create layout A dir");
        fs::write(dir.join("onnxruntime.dll"), &self.ort_dll).expect("write ort dll");
        fs::write(
            dir.join("onnxruntime_providers_shared.dll"),
            &self.shared_dll,
        )
        .expect("write shared dll");
        fs::write(
            dir.join("onnxruntime_providers_cuda.dll"),
            &self.cuda_provider_dll,
        )
        .expect("write cuda provider dll");
        fs::write(dir.join("cudnn_ops64_9.dll"), &self.cudnn_dll).expect("write cudnn dll");
    }

    fn write_layout_b(&self, dir: &Path) {
        fs::create_dir_all(dir).expect("create layout B dir");
        fs::write(dir.join("ort-gpu-1.24.4.nupkg"), &self.ort_nupkg).expect("write ort nupkg");
        fs::write(dir.join("cudnn-9.10.zip"), &self.cudnn_zip).expect("write cudnn zip");
    }
}

fn assert_worker_ort_selection(
    runtimes_dir: &Path,
    exe_dir: &Path,
    spec: CudaRuntimePackSpec<'_>,
    expect_isolated_for_auto_cuda: bool,
) {
    let bundled = exe_dir.join("onnxruntime.dll");
    let isolated = cuda_runtime_dir(runtimes_dir).join("onnxruntime.dll");

    for ep in [ExecutionProvider::Auto, ExecutionProvider::Cuda] {
        let info = resolve_worker_ort_runtime_path_with_spec(ep, Some(runtimes_dir), exe_dir, spec);
        assert_eq!(
            info.isolated_cuda_runtime, expect_isolated_for_auto_cuda,
            "unexpected isolated_cuda_runtime for {ep:?}"
        );
        assert_eq!(
            info.dll_path,
            if expect_isolated_for_auto_cuda {
                isolated.clone()
            } else {
                bundled.clone()
            }
        );
    }

    // DirectML and CPU ALWAYS stay on bundled ORT even when isolated CUDA is installed.
    for ep in [ExecutionProvider::DirectMl, ExecutionProvider::Cpu] {
        let info = resolve_worker_ort_runtime_path_with_spec(ep, Some(runtimes_dir), exe_dir, spec);
        assert!(
            !info.isolated_cuda_runtime,
            "{ep:?} must always use bundled ONNX Runtime"
        );
        assert_eq!(info.dll_path, bundled);
    }
}

struct CudaLifecycleEnv<'a> {
    installer: &'a CudaRuntimeInstaller<'a>,
    runtimes_dir: &'a Path,
    exe_dir: &'a Path,
    model_sentinel: &'a Path,
    nvidia_adapters: &'a [GpuAdapterInfo],
}

fn assert_cuda_import_and_delete_roundtrip(
    env: &CudaLifecycleEnv<'_>,
    label: &str,
    offline_dir: &Path,
    form: &mut SettingsFormState,
    check_no_adv: bool,
) {
    let cancel = AtomicBool::new(false);
    let spec = env.installer.spec();
    let manifest = env
        .installer
        .import_offline_folder(offline_dir, env.runtimes_dir, &cancel, |_| {})
        .unwrap_or_else(|err| panic!("{label} offline import failed: {err}"));
    assert_eq!(manifest.files.len(), 4);
    assert!(
        cuda_runtime_dir(env.runtimes_dir)
            .join(CUDA_RUNTIME_MANIFEST_FILE_NAME)
            .is_file()
    );
    if check_no_adv {
        assert!(
            !cuda_runtime_dir(env.runtimes_dir)
                .join("cudnn_adv64_9.dll")
                .exists(),
            "unused cudnn_adv64_9.dll must never be extracted"
        );
    }

    let state_ready = inspect_cuda_runtime_state_with_spec(env.runtimes_dir, spec);
    assert!(state_ready.is_ready(), "{label} must inspect as Ready");
    form.set_hardware_status(probe_hardware_from_parts(
        env.nvidia_adapters.to_vec(),
        true,
        true,
        state_ready,
    ));
    let options = form.provider_options();
    assert_eq!(options[0].label, "Auto (CUDA + CPU)");
    assert_eq!(options[2].label, "CUDA (Ready)");
    assert!(options[2].selectable);
    assert!(
        form.try_select_execution_provider(ExecutionProvider::Cuda)
            .is_ok()
    );
    let saved_cfg = form.to_app_config().expect("valid config with Ready CUDA");
    assert_eq!(saved_cfg.execution_provider, ExecutionProvider::Cuda);
    assert!(form.cuda_pack_row_view().show_delete);

    assert_worker_ort_selection(env.runtimes_dir, env.exe_dir, spec, true);

    // Delete isolated CUDA pack and verify clean fallback + untouched sibling models/.
    delete_cuda_runtime(env.runtimes_dir).expect("delete CUDA runtime pack");
    assert!(!cuda_runtime_dir(env.runtimes_dir).exists());
    assert!(
        env.model_sentinel.is_file(),
        "deleting CUDA runtime pack must leave sibling models/ intact"
    );

    let state_after = inspect_cuda_runtime_state_with_spec(env.runtimes_dir, spec);
    assert_eq!(state_after, CudaRuntimeState::NotInstalled);
    form.set_hardware_status(probe_hardware_from_parts(
        env.nvidia_adapters.to_vec(),
        true,
        true,
        state_after,
    ));
    assert_eq!(
        form.display_selected_execution_provider(),
        ExecutionProvider::Auto
    );
    assert!(
        form.try_select_execution_provider(ExecutionProvider::Cuda)
            .is_err()
    );
    assert_eq!(
        form.to_app_config()
            .expect("fallback config after delete")
            .execution_provider,
        ExecutionProvider::Auto
    );
    assert_worker_ort_selection(env.runtimes_dir, env.exe_dir, spec, false);
}

#[test]
fn cuda_runtime_offline_import_settings_worker_selection_and_delete_fallback_lifecycle() {
    let temp = tempfile::tempdir().expect("tempdir");
    let exe_dir = temp.path().join("bin");
    let runtimes_dir = temp.path().join("runtimes");
    let models_dir = temp.path().join("models");
    let dlls_source_dir = temp.path().join("offline-dlls");
    let archives_source_dir = temp.path().join("offline-archives");

    fs::create_dir_all(&exe_dir).expect("create exe dir");
    fs::write(exe_dir.join("onnxruntime.dll"), b"bundled-directml-ort").expect("write bundled ort");
    fs::write(exe_dir.join("DirectML.dll"), b"bundled-directml").expect("write directml");
    fs::create_dir_all(models_dir.join("streaming-bilingual-zh-en")).expect("create models dir");
    fs::write(models_dir.join(CACHE_MARKER_FILE), b"cache_version = 1\n").expect("write marker");
    let model_sentinel = models_dir
        .join("streaming-bilingual-zh-en")
        .join(MANIFEST_FILE_NAME);
    fs::write(
        &model_sentinel,
        b"{\"profile_id\":\"streaming-bilingual-zh-en\"}",
    )
    .expect("write model sentinel");

    let fixture = IntegrationCudaFixture::build(
        "https://api.nuget.org/synthetic/ort-gpu.nupkg",
        "https://developer.download.nvidia.com/synthetic/cudnn.zip",
    );
    fixture.write_layout_a(&dlls_source_dir);
    fixture.write_layout_b(&archives_source_dir);

    let nvidia_adapters = vec![GpuAdapterInfo {
        name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
        vendor: GpuVendor::Nvidia,
        dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
    }];
    let mut form = SettingsFormState::from_config(
        &AppConfig::default(),
        temp.path().join("Documents").join("Audex Transcripts"),
    );
    let installer = CudaRuntimeInstaller::with_spec(fixture.spec());

    // 1. Before import: NotInstalled, CUDA blocked in Settings, worker selects bundled ORT.
    let state_before = inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec());
    assert_eq!(state_before, CudaRuntimeState::NotInstalled);
    form.set_hardware_status(probe_hardware_from_parts(
        nvidia_adapters.clone(),
        true,
        true,
        state_before,
    ));
    assert!(
        form.try_select_execution_provider(ExecutionProvider::Cuda)
            .is_err()
    );
    assert_eq!(form.execution_provider, ExecutionProvider::Auto);
    let row_before = form.cuda_pack_row_view();
    assert!(
        row_before
            .pack_status_line
            .contains("~1.50 GB download / 1.94 GB disk")
    );
    assert_eq!(row_before.license_or_hint_line, CUDA_RUNTIME_LICENSE_NOTICE);
    assert!(row_before.show_install && row_before.install_enabled && !row_before.show_delete);
    assert_worker_ort_selection(&runtimes_dir, &exe_dir, fixture.spec(), false);
    assert!(
        !resolve_worker_ort_runtime_path(ExecutionProvider::Auto, Some(&runtimes_dir), &exe_dir)
            .isolated_cuda_runtime
    );

    // 2. Run both Layout A (extracted DLLs) and Layout B (ZIP archives) offline import ->
    //    Settings Ready/selectable -> worker isolated CUDA -> Delete -> clean DirectML fallback.
    let lifecycle_env = CudaLifecycleEnv {
        installer: &installer,
        runtimes_dir: &runtimes_dir,
        exe_dir: &exe_dir,
        model_sentinel: &model_sentinel,
        nvidia_adapters: &nvidia_adapters,
    };
    for (label, offline_dir, check_no_adv) in [
        ("Layout A (extracted DLLs)", &dlls_source_dir, false),
        ("Layout B (ZIP archives)", &archives_source_dir, true),
    ] {
        assert_cuda_import_and_delete_roundtrip(
            &lifecycle_env,
            label,
            offline_dir,
            &mut form,
            check_no_adv,
        );
    }
}

#[test]
fn non_nvidia_hardware_detection_and_copied_cuda_config_fallback_preserves_config_file() {
    let cases = [
        (
            "AMD discrete GPU",
            vec![GpuAdapterInfo {
                name: "AMD Radeon RX 7800 XT".to_owned(),
                vendor: GpuVendor::Amd,
                dedicated_vram_bytes: 16 * 1024 * 1024 * 1024,
            }],
            true,
            "Auto (DirectML + CPU)",
        ),
        (
            "Intel Arc GPU",
            vec![GpuAdapterInfo {
                name: "Intel Arc A770 Graphics".to_owned(),
                vendor: GpuVendor::Intel,
                dedicated_vram_bytes: 16 * 1024 * 1024 * 1024,
            }],
            true,
            "Auto (DirectML + CPU)",
        ),
        ("CPU-only headless", Vec::new(), false, "Auto (CPU only)"),
    ];

    for (label, adapters, directml_available, expected_auto_label) in cases {
        let temp = tempfile::tempdir().expect("tempdir");
        let config_dir = temp.path().join("config");
        let exe_dir = temp.path().join("bin");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&config_dir).expect("create config dir");
        fs::create_dir_all(&exe_dir).expect("create exe dir");
        fs::write(exe_dir.join("onnxruntime.dll"), b"bundled-ort").expect("write bundled ort");

        // Persist a copied V2 config.toml specifying execution_provider = "cuda".
        let copied_cfg = AppConfig {
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };
        let config_path = config_dir.join(CONFIG_FILE_NAME);
        copied_cfg
            .save_to_file(&config_path)
            .expect("save copied cuda config");
        let original_raw = fs::read_to_string(&config_path).expect("read original config.toml");

        let loaded = AppConfig::load_from_file(&config_path).expect("load copied cuda config");
        assert_eq!(loaded.execution_provider, ExecutionProvider::Cuda);

        let probe = probe_hardware_from_parts(
            adapters,
            false,
            directml_available,
            CudaRuntimeState::NotInstalled,
        );
        assert!(!probe.has_nvidia_gpu, "{label} must not report NVIDIA GPU");
        assert!(!probe.is_cuda_ready(), "{label} must not report CUDA ready");

        let opts = probe.provider_options();
        assert_eq!(opts[0].label, expected_auto_label);
        assert!(opts[0].selectable && opts[1].selectable && opts[3].selectable);
        assert_eq!(opts[2].label, "CUDA (Requires NVIDIA GPU)");
        assert!(!opts[2].selectable);

        let effective_ep = probe.effective_runtime_provider(loaded.execution_provider);
        assert_eq!(effective_ep, ExecutionProvider::Auto);

        let mut form = SettingsFormState::from_config(
            &loaded,
            temp.path().join("Documents").join("Audex Transcripts"),
        );
        form.set_hardware_status(probe);
        assert_eq!(
            form.display_selected_execution_provider(),
            ExecutionProvider::Auto
        );
        assert!(
            form.try_select_execution_provider(ExecutionProvider::Cuda)
                .is_err()
        );
        assert!(
            form.try_select_execution_provider(ExecutionProvider::DirectMl)
                .is_ok()
        );
        assert!(
            form.try_select_execution_provider(ExecutionProvider::Cpu)
                .is_ok()
        );
        assert!(
            form.try_select_execution_provider(ExecutionProvider::Auto)
                .is_ok()
        );

        let pack_row = form.cuda_pack_row_view();
        assert!(
            pack_row
                .pack_status_line
                .contains("Unavailable on non-NVIDIA GPU")
        );
        assert!(!pack_row.show_install && !pack_row.show_import_offline && !pack_row.show_delete);

        let ort_info = resolve_worker_ort_runtime_path(effective_ep, Some(&runtimes_dir), &exe_dir);
        assert!(!ort_info.isolated_cuda_runtime);
        assert_eq!(ort_info.dll_path, exe_dir.join("onnxruntime.dll"));

        // Copied config.toml must remain byte-for-byte untouched on disk.
        let after_raw = fs::read_to_string(&config_path).expect("re-read config.toml");
        assert_eq!(
            after_raw, original_raw,
            "{label} fallback must not mutate copied config.toml on disk"
        );
    }
}

#[test]
fn cuda_runtime_installer_enforces_zip_slip_sha256_https_and_path_security() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtimes_dir = temp.path().join("runtimes");
    let cancel = AtomicBool::new(false);

    // 1. Zip-slip rejection (archive SHA-256 matches, malicious traversal entry rejected).
    let evil_zip = make_zip_archive(&[
        ("../escaped-onnxruntime.dll", b"evil-payload"),
        ("runtimes/win-x64/native/onnxruntime.dll", b"good-ort"),
    ]);
    let evil_archives = [CudaRuntimeArchiveSpec {
        id: "evil-ort",
        display_name: "Evil ZIP",
        version: "1.0",
        file_name: "evil-ort.zip",
        url: "https://example.invalid/evil-ort.zip",
        size_bytes: evil_zip.len() as u64,
        sha256: sha256_hex_str(&evil_zip),
    }];
    let evil_dlls = [CudaRuntimeDllSpec {
        file_name: "onnxruntime.dll",
        archive_id: "evil-ort",
        size_bytes: b"good-ort".len() as u64,
        sha256: sha256_hex_str(b"good-ort"),
    }];
    let evil_spec = CudaRuntimePackSpec {
        version: "evil-test",
        archives: &evil_archives,
        dlls: &evil_dlls,
    };
    let zip_slip_src = temp.path().join("zip-slip-src");
    fs::create_dir_all(&zip_slip_src).expect("create zip-slip src");
    fs::write(zip_slip_src.join("evil-ort.zip"), &evil_zip).expect("write evil zip");
    let zip_slip_err = CudaRuntimeInstaller::with_spec(evil_spec)
        .import_offline_folder(&zip_slip_src, &runtimes_dir, &cancel, |_| {})
        .expect_err("zip-slip traversal archive must be rejected");
    assert!(
        matches!(zip_slip_err, CudaRuntimeError::UnsafeArchiveEntry { .. }),
        "expected UnsafeArchiveEntry, got: {zip_slip_err:?}"
    );
    assert!(!temp.path().join("escaped-onnxruntime.dll").exists());
    assert!(!cuda_runtime_dir(&runtimes_dir).exists());

    // 2. SHA-256 mismatch rejection (both Layout A DLL and Layout B archive).
    let fixture = IntegrationCudaFixture::build(
        "http://insecure.example.invalid/ort-gpu.nupkg",
        "https://developer.download.nvidia.com/synthetic/cudnn.zip",
    );
    let bad_dll_dir = temp.path().join("bad-dlls");
    fixture.write_layout_a(&bad_dll_dir);
    let mut tampered_dll = fixture.ort_dll.clone();
    tampered_dll[0] ^= 0xff;
    fs::write(bad_dll_dir.join("onnxruntime.dll"), &tampered_dll).expect("tamper dll");
    let sha_dll_err = CudaRuntimeInstaller::with_spec(fixture.spec())
        .import_offline_folder(&bad_dll_dir, &runtimes_dir, &cancel, |_| {})
        .expect_err("tampered DLL must fail SHA-256 verification");
    assert!(matches!(
        sha_dll_err,
        CudaRuntimeError::ChecksumMismatch { .. }
    ));

    let bad_zip_dir = temp.path().join("bad-zips");
    fixture.write_layout_b(&bad_zip_dir);
    let mut tampered_zip = fixture.ort_nupkg.clone();
    tampered_zip[0] ^= 0xff;
    fs::write(bad_zip_dir.join("ort-gpu-1.24.4.nupkg"), &tampered_zip).expect("tamper zip");
    let sha_zip_err = CudaRuntimeInstaller::with_spec(fixture.spec())
        .import_offline_folder(&bad_zip_dir, &runtimes_dir, &cancel, |_| {})
        .expect_err("tampered ZIP archive must fail SHA-256 verification");
    assert!(matches!(
        sha_zip_err,
        CudaRuntimeError::ChecksumMismatch { .. }
    ));
    assert!(!cuda_runtime_dir(&runtimes_dir).exists());

    // 3. Non-HTTPS URL rejection without opening any network connection.
    let http_err = CudaRuntimeInstaller::with_spec(fixture.spec())
        .install(&runtimes_dir, &cancel, |_| {})
        .expect_err("non-HTTPS archive URL must be rejected before network access");
    assert!(matches!(http_err, CudaRuntimeError::UnsafeUrl { .. }));
    assert!(!cuda_runtime_dir(&runtimes_dir).exists());

    // 4. Unsafe runtimes_dir path rejection (UNC, device prefix, parent traversal).
    let valid_src = temp.path().join("valid-dlls");
    fixture.write_layout_a(&valid_src);
    for unsafe_path in [
        r"\\server\share\runtimes",
        r"\\.\PhysicalDrive0",
        r"C:\Audex\..\runtimes",
    ] {
        let path = Path::new(unsafe_path);
        assert!(matches!(
            CudaRuntimeInstaller::with_spec(fixture.spec()).install(path, &cancel, |_| {}),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        assert!(matches!(
            CudaRuntimeInstaller::with_spec(fixture.spec()).import_offline_folder(
                &valid_src,
                path,
                &cancel,
                |_| {}
            ),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        assert!(matches!(
            delete_cuda_runtime(path),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
    }
}
