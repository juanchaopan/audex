//! Criterion micro-benchmarks for core sanitization, filename summarization, and configuration parsing.

use std::hint::black_box;

use audex_core::config::AppConfig;
use audex_core::storage::{sanitize_filename_segment, summarize_for_filename};
use criterion::{Criterion, criterion_group, criterion_main};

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

criterion_group!(
    core_benches,
    bench_sanitize_filename,
    bench_summarize_for_filename,
    bench_config_parse_and_validate
);
criterion_main!(core_benches);
