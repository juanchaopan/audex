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

use std::fs;
use std::path::Path;
use std::time::Duration;

use audex_audio::DualStubAudioCapture;
use audex_core::catalog::{
    ExecutionProvider, InstalledModelManifest, MANIFEST_FILE_NAME, ModelArtifactSpec,
    ModelFileSpec, ModelProfileSpec, SILERO_VAD_PROFILE_ID, find_profile,
    required_profiles_for_mode,
};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{
    AUTO_START_LISTENING_NOTE, AutoStartPolicy, ListeningState, SessionCoordinator, SessionPaths,
    append_auto_start_note,
};
use audex_core::ports::{
    AudioSource, DualAudioFrame, InferenceBackend, PortError, SpeakerLabel, TrayNotification,
    TrayNotifier, TrayState, UtteranceEvent,
};
use audex_inference::{
    ChildWorkerBackend, DownloadError, ENV_SYNTHETIC_WORKER, EnergyVad, WorkerLaunchSpec,
    delete_installed_profile, import_offline_profile, is_profile_installed,
    is_profile_spec_installed, verify_installed_profile,
};
use audex_ui::{PNG_MAGIC, WarpOverlayPresenter};
use jiff::ZonedDateTime;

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

    fn process_frame(&mut self, frame: &DualAudioFrame) -> Result<Vec<UtteranceEvent>, PortError> {
        if !self.running {
            return Err(PortError::Inference("worker not running".to_owned()));
        }
        self.seen_frames.push((frame.source, frame.timestamp_ms));

        let events = match (frame.source, frame.timestamp_ms) {
            (AudioSource::Me, 1_500) => vec![UtteranceEvent {
                source: AudioSource::Me,
                speaker: SpeakerLabel::Me,
                text: "Let's confirm the Q4 release checklist before wrapping up.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: 1_500,
            }],
            (AudioSource::Remote, 1_532) => vec![UtteranceEvent {
                source: AudioSource::Remote,
                speaker: SpeakerLabel::RemoteSpeaker(1),
                text: "DirectML idle VRAM stays at 0 MB after worker shutdown.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: 1_532,
            }],
            (AudioSource::Remote, 1_564) => vec![
                UtteranceEvent {
                    source: AudioSource::Remote,
                    speaker: SpeakerLabel::RemoteSpeaker(2),
                    text: "Windows installer upgrade verification is complete.".to_owned(),
                    is_final: true,
                    overlap: true,
                    timestamp_ms: 1_564,
                },
                UtteranceEvent {
                    source: AudioSource::Me,
                    speaker: SpeakerLabel::Me,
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
            source: AudioSource::Me,
            speaker: SpeakerLabel::Me,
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

    // Step 2: Queue 1.5 s pre-speech silent frames followed by Me + Remote speech onset.
    let capture = DualStubAudioCapture::with_defaults();
    capture.push_silence(AudioSource::Me, 1, 100);
    capture.push_silence(AudioSource::Remote, 1, 200);
    capture.push_silence(AudioSource::Me, 1, 900);
    capture.push_tone(AudioSource::Me, 440.0, 0.5, 1, 1_500);
    capture.push_tone(AudioSource::Remote, 520.0, 0.5, 2, 1_532);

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

    // Feed pre-speech silent frames: stays Monitoring, buffers in 1.5 s ring buffer.
    for _ in 0..3 {
        let frame = capture.frames_receiver().try_recv().expect("pre-speech");
        coordinator.on_audio_frame(frame).expect("buffer frame");
    }
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
    assert!(coordinator.current_transcript_path().is_none());

    // Speech onset frame (`Me` at 1_500 ms): triggers EnergyVad, starts worker, replays pre-speech,
    // and writes direct final `YYYYMMDDHHMM <summary>.txt` on the very first finalized utterance.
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
    assert!(after_first.contains("[20:31] Me: Let's confirm the Q4 release checklist"));

    // Feed remaining Remote frames producing Remote 1, Remote 2 [Overlap], and a live partial
    // (totaling 4 live subtitle lines).
    while let Ok(frame) = capture.frames_receiver().try_recv() {
        coordinator.on_audio_frame(frame).expect("remote frame");
    }

    let snapshot = coordinator.subtitle_snapshot();
    assert!(snapshot.visible);
    assert_eq!(snapshot.lines.len(), 4);
    assert_eq!(snapshot.lines[0].speaker, SpeakerLabel::Me);
    assert_eq!(snapshot.lines[1].speaker, SpeakerLabel::RemoteSpeaker(1));
    assert_eq!(snapshot.lines[2].speaker, SpeakerLabel::RemoteSpeaker(2));
    assert!(snapshot.lines[2].overlap);
    assert!(!snapshot.lines[3].is_final);

    // Verify per-sentence flush persisted Remote 1 and Remote 2 [Overlap] already.
    let mid_session = fs::read_to_string(&transcript_path).expect("read mid-session");
    assert!(mid_session.contains("[20:31] Remote 1: DirectML idle VRAM stays at 0 MB"));
    assert!(mid_session.contains(
        "[20:31] Remote 2 [Overlap]: Windows installer upgrade verification is complete."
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
    assert!(final_body.contains("[20:31] Me: Shipping the build tonight."));

    // Step 4: Advance 60 s idle -> worker shuts down cleanly to release VRAM to 0 MB.
    let idle_actions = coordinator.on_tick(1_564 + 60_000).expect("60 s idle tick");
    assert!(idle_actions.shutdown_worker);

    let (_vad, backend, overlay, tray) = coordinator.into_parts();
    assert!(!backend.is_worker_running());
    assert_eq!(backend.start_count, 1);
    assert_eq!(backend.shutdown_count, 1);

    // Confirm 1.5 s pre-speech frames were replayed chronologically ahead of the onset frame.
    assert!(backend.seen_frames.len() >= 6);
    assert_eq!(
        &backend.seen_frames[..4],
        &[
            (AudioSource::Me, 100),
            (AudioSource::Remote, 200),
            (AudioSource::Me, 900),
            (AudioSource::Me, 1_500),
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

    // Strict privacy invariant: zero raw audio files anywhere on disk.
    assert!(!contains_raw_audio_files(temp.path()));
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
    stub.push_tone(AudioSource::Me, 440.0, 0.35, 3, 100);
    stub.push_tone(AudioSource::Remote, 520.0, 0.35, 3, 200);

    let mut all_events = Vec::new();
    while let Ok(frame) = stub.frames_receiver().try_recv() {
        let events = backend
            .process_frame(&frame)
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
            .any(|e| e.source == AudioSource::Me && e.is_final && !e.text.is_empty()),
        "expected finalized Me utterance from real worker, got: {all_events:?}"
    );
    assert!(
        all_events
            .iter()
            .any(|e| e.source == AudioSource::Remote && e.is_final && !e.text.is_empty()),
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
    assert!(persisted.contains("[20:31] Me: Let's confirm the Q4 release checklist"));
    assert!(persisted.contains("[20:31] Remote 1: DirectML idle VRAM stays at 0 MB"));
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

    // Feed dual-source Me + Remote speech through EnergyVad + SessionCoordinator.
    let capture = DualStubAudioCapture::with_defaults();
    capture.push_silence(AudioSource::Me, 1, 100);
    capture.push_silence(AudioSource::Remote, 1, 200);
    capture.push_tone(AudioSource::Me, 440.0, 0.5, 1, 1_500);
    capture.push_tone(AudioSource::Remote, 520.0, 0.5, 2, 1_532);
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
