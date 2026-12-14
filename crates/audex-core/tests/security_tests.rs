//! Security test cases verifying path traversal defense, reserved Windows name
//! neutralization, malformed V2 config resilience, fallback containment,
//! and zero raw audio persistence.

use std::fs;
use std::path::Path;

use audex_core::config::{AppConfig, ConfigError};
use audex_core::migrations::MigrationRunner;
use audex_core::storage::{
    FALLBACK_SUMMARY, StorageError, TranscriptMetadata, TranscriptSessionWriter, WriteOutcome,
    build_transcript_filename, is_windows_reserved_name, sanitize_filename_segment,
    summarize_for_filename, write_transcript_atomic,
};
use rstest::rstest;

const VALID_V2_PREFIX: &str = "\
version = 2
listening_mode = \"voice_activated\"
model_tier = \"ultra_light\"
active_model_profile = \"streaming-bilingual-zh-en\"
execution_provider = \"auto\"
subtitle_font_size = 18
launch_at_signin = false
session_silence_timeout_secs = 30
worker_idle_timeout_secs = 60
enable_remote_diarization = true
enable_overlap_separation = true
";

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
#[case("[17:00] Remote: CON")]
#[case("[17:00] Me: NUL")]
#[case("PRN")]
#[case("AUX")]
#[case("COM1")]
#[case("LPT9")]
#[case("../../../etc/passwd")]
#[case("..\\..\\Windows\\System32\\cmd.exe")]
#[case("<>:\"/\\|?*\0")]
fn summarizer_neutralizes_reserved_names_and_traversal_payloads(#[case] malicious_text: &str) {
    let summary = summarize_for_filename(malicious_text);
    assert_ne!(summary, "");
    assert!(!summary.contains(".."));
    assert!(!summary.contains('/'));
    assert!(!summary.contains('\\'));
    assert!(!summary.contains('\0'));
    assert!(!is_windows_reserved_name(&summary));

    let dt: jiff::ZonedDateTime = "2026-12-25T20:31:00+00:00[UTC]".parse().expect("dt");
    let filename = build_transcript_filename(&dt, &summary, 1);
    let dir = tempfile::tempdir().expect("tempdir");
    let written = write_transcript_atomic(dir.path(), &filename, "safe payload")
        .expect("summarized filename must write safely");
    assert_eq!(
        written.parent(),
        Some(fs::canonicalize(dir.path()).expect("canonical").as_path())
    );

    if matches!(
        malicious_text,
        "[17:00] Remote: CON"
            | "[17:00] Me: NUL"
            | "PRN"
            | "AUX"
            | "COM1"
            | "LPT9"
            | "<>:\"/\\|?*\0"
    ) {
        assert_eq!(summary, FALLBACK_SUMMARY);
    }
}

#[rstest]
#[case("this is not valid toml = = =")]
#[case(
    "version = 999\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"unknown_mode\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"malicious-unpinned-model\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"silero-vad-v6.3\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"vulkan\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 8\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 5\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"ultra_light\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 9999\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(&format!("{VALID_V2_PREFIX}output_dir = \"../escape\"\n"))]
#[case(&format!("{VALID_V2_PREFIX}output_dir = \"\\\\\\\\server\\\\share\\\\transcripts\"\n"))]
#[case(&format!("{VALID_V2_PREFIX}output_dir = \"\\\\\\\\?\\\\UNC\\\\server\\\\share\\\\transcripts\"\n"))]
#[case(&format!("{VALID_V2_PREFIX}output_dir = \"\\\\\\\\.\\\\PhysicalDrive0\"\n"))]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"high_accuracy\"\nactive_model_profile = \"streaming-bilingual-zh-en\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
fn malformed_v2_config_returns_typed_error_without_panicking(#[case] raw_toml: &str) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("config.toml");
    fs::write(&path, raw_toml).expect("write malformed config");

    let err = AppConfig::load_from_file(&path).expect_err("malformed config must fail");
    assert!(matches!(
        err,
        ConfigError::Parse(_)
            | ConfigError::UnsupportedVersion { .. }
            | ConfigError::InvalidOutputDir { .. }
            | ConfigError::UnknownModelProfile { .. }
            | ConfigError::InvalidModelTier { .. }
            | ConfigError::InvalidSubtitleFontSize { .. }
            | ConfigError::InvalidSessionSilenceTimeout { .. }
            | ConfigError::InvalidWorkerIdleTimeout { .. }
    ));
}

#[test]
fn storage_fallback_stays_contained_and_never_persists_raw_audio_files() {
    let root = tempfile::tempdir().expect("tempdir");
    let config_dir = root.path().join("config");
    let output_dir = root.path().join("transcripts");
    let blocked_primary = root.path().join("blocked-output");
    let fallback_dir = root.path().join("unsaved-transcripts");
    fs::write(&blocked_primary, b"blocker").expect("create blocker");

    MigrationRunner::default()
        .migrate_up(&config_dir)
        .expect("migrate_up");

    let dt: jiff::ZonedDateTime = "2026-12-25T20:31:00+00:00[UTC]".parse().expect("dt");
    let summary = summarize_for_filename("Q4 planning... ../../../escape CON next steps");
    assert!(!summary.contains(".."));
    let filename = build_transcript_filename(&dt, &summary, 1);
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

    // Fallback session writer must stay strictly contained inside fallback_dir and leave zero audio/tmp files.
    let metadata = TranscriptMetadata {
        started_at: dt.clone(),
        mode_label: "Auto-listen".to_owned(),
        model_name: "Streaming Bilingual EN/ZH".to_owned(),
    };
    let mut writer =
        TranscriptSessionWriter::new(blocked_primary, Some(fallback_dir.clone()), metadata);
    let outcome = writer
        .append_utterance(&dt, "Remote 1", "..\\..\\CON security check", true)
        .expect("fallback write succeeds");
    let fallback_path = match outcome {
        WriteOutcome::Fallback { path, .. } => path,
        WriteOutcome::Primary(_) => panic!("expected fallback outcome"),
    };
    let canonical_fallback = fs::canonicalize(&fallback_dir).expect("canonical fallback");
    assert_eq!(fallback_path.parent(), Some(canonical_fallback.as_path()));

    assert_no_audio_or_temp_files(&config_dir);
    assert_no_audio_or_temp_files(&output_dir);
    assert_no_audio_or_temp_files(&fallback_dir);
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
