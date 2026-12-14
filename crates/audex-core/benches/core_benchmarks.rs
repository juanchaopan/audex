//! Criterion micro-benchmarks for core sanitization and configuration parsing.

use std::hint::black_box;

use audex_core::config::AppConfig;
use audex_core::storage::sanitize_filename_segment;
use criterion::{Criterion, criterion_group, criterion_main};

fn bench_sanitize_filename(c: &mut Criterion) {
    let raw = "2026/12/14: Q4 Planning <All-Hands> | Team Sync? ...";
    c.bench_function("sanitize_filename_segment", |b| {
        b.iter(|| sanitize_filename_segment(black_box(raw)));
    });
}

fn bench_config_parse_and_validate(c: &mut Criterion) {
    let raw = r#"
version = 1
listening_mode = "voice_activated"
model_tier = "balanced"
output_dir = "C:/Users/example/Documents/Audex"
"#;
    c.bench_function("config_parse_and_validate", |b| {
        b.iter(|| AppConfig::parse_toml(black_box(raw)).expect("valid config"));
    });
}

criterion_group!(
    core_benches,
    bench_sanitize_filename,
    bench_config_parse_and_validate
);
criterion_main!(core_benches);
