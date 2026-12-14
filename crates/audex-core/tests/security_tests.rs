//! Security test cases verifying path traversal defense, reserved Windows name
//! neutralization, malformed config resilience, and zero raw audio persistence.

use std::fs;
use std::path::Path;

use audex_core::config::{AppConfig, ConfigError};
use audex_core::migrations::MigrationRunner;
use audex_core::storage::{
    StorageError, is_windows_reserved_name, sanitize_filename_segment, write_transcript_atomic,
};
use rstest::rstest;

#[rstest]
#[case("../evil.txt")]
#[case("..\\evil.txt")]
#[case("sub/file.txt")]
#[case("sub\\file.txt")]
#[case("C:\\evil.txt")]
#[case("C:/evil.txt")]
#[case("..")]
#[case(".")]
#[case("")]
#[case("bad\0name.txt")]
#[case("trailing_dot.")]
#[case("trailing_space ")]
fn write_transcript_rejects_traversal_and_unsafe_paths(#[case] filename: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let err = write_transcript_atomic(dir.path(), filename, "secret transcript")
        .expect_err("unsafe filename must be rejected");
    assert!(matches!(err, StorageError::UnsafeFilename { .. }));
}

#[rstest]
#[case("CON")]
#[case("CON.txt")]
#[case("prn.txt")]
#[case("AUX")]
#[case("nul.log")]
#[case("COM1")]
#[case("com9.txt")]
#[case("LPT1")]
#[case("lpt9.txt")]
fn reserved_windows_names_are_rejected_and_neutralized(#[case] reserved: &str) {
    let dir = tempfile::tempdir().expect("tempdir");

    let err = write_transcript_atomic(dir.path(), reserved, "text")
        .expect_err("reserved name must be rejected directly");
    assert!(matches!(err, StorageError::UnsafeFilename { .. }));

    let sanitized = sanitize_filename_segment(reserved);
    assert!(!is_windows_reserved_name(&sanitized));
    let safe_filename = format!("{sanitized}.txt");
    let written = write_transcript_atomic(dir.path(), &safe_filename, "safe text")
        .expect("sanitized name must succeed");
    assert!(written.exists());
    assert_eq!(fs::read_to_string(&written).expect("read"), "safe text");
}

#[rstest]
#[case("this is not valid toml = = =")]
#[case("version = 999\nlistening_mode = \"voice_activated\"\nmodel_tier = \"balanced\"\n")]
#[case("version = 1\nlistening_mode = \"unknown_mode\"\nmodel_tier = \"balanced\"\n")]
#[case(
    "version = 1\nlistening_mode = \"voice_activated\"\nmodel_tier = \"balanced\"\noutput_dir = \"../escape\"\n"
)]
#[case(
    "version = 1\nlistening_mode = \"voice_activated\"\nmodel_tier = \"balanced\"\noutput_dir = \"\\\\\\\\server\\\\share\\\\transcripts\"\n"
)]
#[case(
    "version = 1\nlistening_mode = \"voice_activated\"\nmodel_tier = \"balanced\"\noutput_dir = \"\\\\\\\\?\\\\UNC\\\\server\\\\share\\\\transcripts\"\n"
)]
#[case(
    "version = 1\nlistening_mode = \"voice_activated\"\nmodel_tier = \"balanced\"\noutput_dir = \"\\\\\\\\.\\\\PhysicalDrive0\"\n"
)]
fn malformed_config_returns_typed_error_without_panicking(#[case] raw_toml: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("config.toml");
    fs::write(&path, raw_toml).expect("write malformed config");

    let err = AppConfig::load_from_file(&path).expect_err("malformed config must fail");
    assert!(matches!(
        err,
        ConfigError::Parse(_)
            | ConfigError::UnsupportedVersion { .. }
            | ConfigError::InvalidOutputDir { .. }
    ));
}

#[test]
fn storage_and_migrations_never_persist_raw_audio_files() {
    let root = tempfile::tempdir().expect("tempdir");
    let config_dir = root.path().join("config");
    let output_dir = root.path().join("transcripts");

    MigrationRunner::default()
        .migrate_up(&config_dir)
        .expect("migrate_up");

    let summary = sanitize_filename_segment("Q4 planning... next steps");
    assert!(!summary.contains(".."));
    let filename = format!("2026-12-14 09-00 {summary}.txt");
    let written = write_transcript_atomic(&output_dir, &filename, "Hello from Audex\n")
        .expect("write transcript");
    assert!(written.exists());

    // Overwriting an existing transcript file must succeed atomically with no leftover temp files.
    let overwritten = write_transcript_atomic(&output_dir, &filename, "Updated transcript\n")
        .expect("overwrite transcript");
    assert_eq!(
        fs::read_to_string(&overwritten).expect("read"),
        "Updated transcript\n"
    );

    assert_no_audio_or_temp_files(&config_dir);
    assert_no_audio_or_temp_files(&output_dir);
}

fn assert_no_audio_or_temp_files(dir: &Path) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            assert_no_audio_or_temp_files(&path);
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        assert!(
            !matches!(ext.as_deref(), Some("wav" | "pcm" | "raw" | "tmp")),
            "unexpected audio or leftover temp file found: {}",
            path.display()
        );
    }
}
