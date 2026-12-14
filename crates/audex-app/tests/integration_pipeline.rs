//! Cross-crate MVP integration tests covering:
//! 1. Full decoupled pipeline (`V1 -> V2` migration, dual-source `Me` + `Remote` capture,
//!    `EnergyVad` onset + `1.5 s` pre-speech replay, `Remote 1` & `Remote 2 [Overlap]` utterances,
//!    live 4-line `WarpOverlayPresenter` PNG, direct `YYYYMMDDHHMM <summary>.txt` per-sentence
//!    flush, `30 s` silence session end, `60 s` worker idle shutdown, zero raw audio files).
//! 2. Real `audex.exe --inference-worker` child process round-trip via [`ChildWorkerBackend`]
//!    (`AUDEX_SYNTHETIC_WORKER=1`).
//! 3. Zero-network offline model import -> install verification -> deletion.

use std::fs;
use std::path::Path;
use std::time::Duration;

use audex_audio::DualStubAudioCapture;
use audex_core::catalog::{ExecutionProvider, ModelFileSpec, ModelProfileSpec, find_profile};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{ListeningState, SessionCoordinator, SessionPaths};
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
    const TOKENS_BYTES: &[u8] = b"offline-streaming-en-tokens";
    const MODEL_BYTES: &[u8] = b"offline-streaming-en-model";
    const SYNTHETIC_FILES: &[ModelFileSpec] = &[
        ModelFileSpec {
            relative_path: "tokens.txt",
            download_path: "tokens.txt",
            sha256: "525f44fbc9441aa95c633a2f2078faed8fd84673bca6803257d336693601e554",
            size_bytes: 27,
        },
        ModelFileSpec {
            relative_path: "encoder.int8.onnx",
            download_path: "encoder.int8.onnx",
            sha256: "9fb93c3909ba6e327328f58f9d0c28fa02a4767bc4cb18e910dddfde4ee91a79",
            size_bytes: 26,
        },
    ];

    let temp = tempfile::tempdir().expect("tempdir");
    let source_dir = temp.path().join("offline-bundle");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&source_dir).expect("create offline source dir");

    let pinned_profile = find_profile("streaming-en").expect("streaming-en in catalog");
    for file_spec in pinned_profile.files {
        fs::write(source_dir.join(file_spec.relative_path), TOKENS_BYTES)
            .expect("write synthetic file for pinned check");
    }
    fs::write(source_dir.join("encoder.int8.onnx"), MODEL_BYTES).expect("write model");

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
