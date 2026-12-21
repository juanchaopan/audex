//! Criterion micro-benchmarks for core sanitization, filename summarization,
//! configuration parsing, and `Auto-listen` standby frame processing.

use std::hint::black_box;

use audex_core::config::{AppConfig, ListeningMode};
use audex_core::pipeline::{ListeningState, SAMPLE_RATE_16K_HZ, SessionCoordinator, SessionPaths};
use audex_core::ports::{
    AudioSource, DualAudioFrame, InferenceBackend, OverlayPresenter, PortError, SubtitleSnapshot,
    TrayNotification, TrayNotifier, TrayState, UtteranceEvent, VadFrameDecision,
    VoiceActivityDetector,
};
use audex_core::storage::{sanitize_filename_segment, summarize_for_filename};
use criterion::{Criterion, criterion_group, criterion_main};

struct BenchSilentVad;

impl VoiceActivityDetector for BenchSilentVad {
    fn speech_probability(&mut self, _samples_16k: &[f32]) -> Result<f32, PortError> {
        Ok(0.0)
    }

    fn reset(&mut self) {}
}

struct BenchNoopBackend;

impl InferenceBackend for BenchNoopBackend {
    fn ensure_started(&mut self, _config: &AppConfig) -> Result<(), PortError> {
        Ok(())
    }

    fn process_frame(
        &mut self,
        _frame: &DualAudioFrame,
        _vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        Ok(Vec::new())
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        Ok(Vec::new())
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        false
    }
}

struct BenchNoopOverlay;

impl OverlayPresenter for BenchNoopOverlay {
    fn present(&mut self, _snapshot: &SubtitleSnapshot) -> Result<(), PortError> {
        Ok(())
    }
}

struct BenchNoopTray;

impl TrayNotifier for BenchNoopTray {
    fn set_state(&mut self, _state: TrayState, _tooltip: &str) -> Result<(), PortError> {
        Ok(())
    }

    fn notify(&mut self, _notification: &TrayNotification) -> Result<(), PortError> {
        Ok(())
    }
}

fn bench_sanitize_filename(c: &mut Criterion) {
    let raw = "2026/12/14: Q4 Planning <All-Hands> | Team Sync? ...";
    c.bench_function("sanitize_filename_segment", |b| {
        b.iter(|| sanitize_filename_segment(black_box(raw)));
    });
}

fn bench_summarize_for_filename(c: &mut Criterion) {
    let transcript = "\
[10:00] Remote: 今天我们讨论一下移动端视频渲染性能优化和内存泄漏的问题。\n\
[10:01] Me: 我用 profiler 看了一下，Direct2D 纹理缓存没有及时释放，导致长时间会议后显存缓慢增长。\n\
[10:02] Remote: 好的，那这周先把显存释放和纹理回收机制修好，下周再测端到端延迟。";
    c.bench_function("summarize_for_filename", |b| {
        b.iter(|| summarize_for_filename(black_box(transcript)));
    });
}

fn bench_config_parse_and_validate(c: &mut Criterion) {
    let raw = r#"
version = 2
listening_mode = "voice_activated"
model_tier = "ultra_light"
active_model_profile = "streaming-bilingual-zh-en"
execution_provider = "auto"
subtitle_font_size = 18
launch_at_signin = false
session_silence_timeout_secs = 30
worker_idle_timeout_secs = 60
enable_remote_diarization = true
enable_overlap_separation = true
output_dir = "C:/Users/example/Documents/Audex"
"#;
    c.bench_function("config_parse_and_validate", |b| {
        b.iter(|| AppConfig::parse_toml(black_box(raw)).expect("valid config"));
    });
}

fn bench_auto_listen_standby_frame_processing(c: &mut Criterion) {
    let temp = tempfile::tempdir().expect("create benchmark temp dir");
    let config_dir = temp.path().join("config");
    let paths = SessionPaths::from_app_dirs(temp.path().join("Documents"), &config_dir);
    let config = AppConfig {
        listening_mode: ListeningMode::VoiceActivated,
        output_dir: Some(temp.path().join("transcripts")),
        ..AppConfig::default()
    };

    let mut coordinator = SessionCoordinator::new(
        config,
        paths,
        BenchSilentVad,
        BenchNoopBackend,
        BenchNoopOverlay,
        BenchNoopTray,
    );
    coordinator
        .start_listening(true)
        .expect("enter Auto-listen Monitoring standby");
    assert_eq!(coordinator.state(), &ListeningState::Monitoring);

    let template = DualAudioFrame {
        source: AudioSource::Mic,
        samples: vec![0.0_f32; 512],
        sample_rate_hz: SAMPLE_RATE_16K_HZ,
        rms_dbfs: -96.0,
        timestamp_ms: 0,
    };
    let mut timestamp_ms = 0_u64;

    c.bench_function("auto_listen_standby_frame_processing", |b| {
        b.iter(|| {
            timestamp_ms = timestamp_ms.wrapping_add(32);
            let mut frame = template.clone();
            frame.timestamp_ms = timestamp_ms;
            coordinator
                .on_audio_frame(black_box(frame))
                .expect("process standby frame");
        });
    });

    assert_eq!(coordinator.state(), &ListeningState::Monitoring);
}

criterion_group!(
    core_benches,
    bench_sanitize_filename,
    bench_summarize_for_filename,
    bench_config_parse_and_validate,
    bench_auto_listen_standby_frame_processing
);
criterion_main!(core_benches);
