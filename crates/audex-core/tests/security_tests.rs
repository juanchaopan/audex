//! Security test cases verifying path traversal defense, reserved Windows name
//! neutralization, malformed V2 config resilience, fallback containment,
//! and zero raw audio persistence.

use std::fs;
use std::path::Path;

use audex_core::catalog::{
    ModelKind, OVERLAP_SEPARATION_PROFILE_ID, REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID,
    asr_profiles, default_catalog, find_profile, is_auto_download_allowed, is_valid_commit_sha,
    is_valid_sha256_hex,
};
use audex_core::config::{AppConfig, ConfigError};
use audex_core::hardware::{
    CUDA_RUNTIME_ARCHIVES, CUDA_RUNTIME_DLLS, CUDA_RUNTIME_LICENSE_NOTICE,
    CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES,
    CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, InstalledCudaDllRecord, InstalledCudaRuntimeManifest,
    extract_allowlisted_dll_name, parse_safe_zip_entry_basename, validate_cuda_offline_source_dir,
    validate_cuda_runtime_dir,
};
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
#[case("[17:00] Mic: CON")]
#[case("[17:00] System: NUL")]
#[case("[17:00] Speaker 1: PRN")]
#[case("[17:00] Speaker 2 [Overlap]: AUX")]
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
            | "[17:00] Mic: CON"
            | "[17:00] System: NUL"
            | "[17:00] Speaker 1: PRN"
            | "[17:00] Speaker 2 [Overlap]: AUX"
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
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"high_accuracy\"\nactive_model_profile = \"distil-whisper-large-v3.5-fp32-gpu\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
)]
#[case(
    "version = 2\nlistening_mode = \"voice_activated\"\nmodel_tier = \"large_gpu\"\nactive_model_profile = \"canary-1b-v2-int8\"\nexecution_provider = \"auto\"\nsubtitle_font_size = 18\nlaunch_at_signin = false\nsession_silence_timeout_secs = 30\nworker_idle_timeout_secs = 60\nenable_remote_diarization = true\nenable_overlap_separation = true\n"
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

#[test]
fn scoped_auto_download_permits_only_pinned_verified_silero_vad() {
    assert!(is_auto_download_allowed(SILERO_VAD_PROFILE_ID));

    let vad = find_profile(SILERO_VAD_PROFILE_ID).expect("pinned Silero VAD profile must exist");
    assert_eq!(vad.kind, ModelKind::Vad);
    assert!(
        is_valid_commit_sha(vad.hf_revision),
        "Silero VAD revision must be an immutable 40-char commit SHA"
    );
    assert!(
        !vad.files.is_empty(),
        "Silero VAD profile must list at least one pinned artifact"
    );
    for file in vad.files {
        let url = file.download_url(vad);
        assert!(
            url.starts_with("https://"),
            "Silero VAD artifact URL must use HTTPS: {url}"
        );
        assert!(
            !url.contains("/resolve/main/"),
            "Silero VAD artifact URL must not reference mutable 'main': {url}"
        );
        assert!(
            is_valid_sha256_hex(file.sha256),
            "Silero VAD artifact '{}' must have a pinned 64-char lowercase hex SHA-256 digest",
            file.relative_path
        );
        assert!(file.size_bytes > 0);
    }

    // Across the entire catalog, only Silero VAD v6.3 may auto-download.
    let allowed: Vec<&str> = default_catalog()
        .iter()
        .filter(|profile| is_auto_download_allowed(profile.id))
        .map(|profile| profile.id)
        .collect();
    assert_eq!(allowed, vec![SILERO_VAD_PROFILE_ID]);

    for asr in asr_profiles() {
        assert!(
            !is_auto_download_allowed(asr.id),
            "ASR profile '{}' must never auto-download",
            asr.id
        );
    }
    assert!(!is_auto_download_allowed(REMOTE_DIARIZATION_PROFILE_ID));
    assert!(!is_auto_download_allowed(OVERLAP_SEPARATION_PROFILE_ID));
}

#[rstest]
#[case("parakeet-tdt-0.6b-v2-int8")]
#[case("canary-1b-v2-int8")]
#[case("distil-whisper-large-v3.5-fp32-gpu")]
#[case("whisper-large-v3-fp32-gpu")]
fn new_asr_profiles_pin_immutable_https_artifacts_with_flat_safe_filenames(
    #[case] profile_id: &str,
) {
    let profile = find_profile(profile_id).expect("pinned ASR profile must exist");
    assert_eq!(profile.kind, ModelKind::Asr);
    assert!(
        !is_auto_download_allowed(profile.id),
        "ASR profile '{}' must never auto-download",
        profile.id
    );
    assert!(
        is_valid_commit_sha(profile.hf_revision),
        "profile '{}' must pin an immutable 40-char commit SHA",
        profile.id
    );
    assert_ne!(profile.files, []);

    for file in profile.files {
        assert!(!file.relative_path.contains('/'));
        assert!(!file.relative_path.contains('\\'));
        assert!(!file.relative_path.contains(".."));
        assert!(!is_windows_reserved_name(file.relative_path));
        assert!(
            is_valid_sha256_hex(file.sha256),
            "artifact '{}' in '{}' must have a valid 64-char SHA-256 hex digest",
            file.relative_path,
            profile.id
        );
        assert!(file.size_bytes > 0);
        let url = file.download_url(profile);
        assert!(
            url.starts_with("https://huggingface.co/"),
            "artifact URL must use pinned HTTPS Hugging Face host: {url}"
        );
        assert!(
            !url.contains("/resolve/main/"),
            "artifact URL must never reference mutable 'main': {url}"
        );
    }
}

#[rstest]
#[case("")]
#[case(" ")]
#[case("silero-vad-v6.3 ")]
#[case(" silero-vad-v6.3")]
#[case("SILERO-VAD-V6.3")]
#[case("../silero-vad-v6.3")]
#[case("..\\silero-vad-v6.3")]
#[case("silero-vad-v6.3\0")]
#[case("streaming-bilingual-zh-en")]
#[case("parakeet-tdt-0.6b-v2-int8")]
#[case("canary-1b-v2-int8")]
#[case("distil-whisper-large-v3.5-fp32-gpu")]
#[case("whisper-large-v3-fp32-gpu")]
#[case("remote-diarization-pack")]
#[case("overlap-convtasnet")]
#[case("all")]
#[case("*")]
#[case("https://example.com/evil.onnx")]
fn scoped_auto_download_denies_non_vad_and_malicious_profile_ids(#[case] profile_id: &str) {
    assert!(
        !is_auto_download_allowed(profile_id),
        "profile_id '{profile_id}' must be denied by scoped auto-download policy"
    );
}

#[test]
fn neutral_speaker_transcript_session_stays_contained_with_zero_raw_audio_files() {
    let root = tempfile::tempdir().expect("tempdir");
    let output_dir = root.path().join("transcripts");
    let dt: jiff::ZonedDateTime = "2026-12-25T20:31:00+00:00[UTC]".parse().expect("dt");

    let metadata = TranscriptMetadata {
        started_at: dt.clone(),
        mode_label: "Auto-listen".to_owned(),
        model_name: "Streaming Bilingual EN/ZH".to_owned(),
    };
    let mut writer = TranscriptSessionWriter::new(output_dir.clone(), None, metadata);
    let outcome = writer
        .append_utterance(
            &dt,
            "System",
            "System architecture ..\\..\\CON review with zero network",
            false,
        )
        .expect("append System utterance");
    let transcript_path = match outcome {
        WriteOutcome::Primary(path) => path,
        WriteOutcome::Fallback { .. } => panic!("expected primary output dir write"),
    };
    writer
        .append_utterance(&dt, "Mic", "Confirmed local-only audio path.", false)
        .expect("append Mic utterance");
    writer
        .append_utterance(&dt, "Speaker 1", "Diarized speaker line.", false)
        .expect("append Speaker 1 utterance");
    writer
        .append_utterance(&dt, "Speaker 2", "Concurrent speaker line.", true)
        .expect("append Speaker 2 overlap utterance");

    let canonical_output = fs::canonicalize(&output_dir).expect("canonical output_dir");
    assert_eq!(transcript_path.parent(), Some(canonical_output.as_path()));
    let body = fs::read_to_string(&transcript_path).expect("read saved transcript");
    assert!(body.contains("[20:31] System: "));
    assert!(body.contains("[20:31] Mic: "));
    assert!(body.contains("[20:31] Speaker 1: "));
    assert!(body.contains("[20:31] Speaker 2 [Overlap]: "));
    assert!(!body.contains("] Me:"));
    assert!(!body.contains("] Remote:"));

    assert_no_audio_or_temp_files(root.path());
}

#[test]
fn cuda_runtime_pack_manifest_pins_only_official_https_archives_and_14_allowlisted_dlls() {
    assert_eq!(CUDA_RUNTIME_ARCHIVES.len(), 5);
    assert_eq!(CUDA_RUNTIME_DLLS.len(), 14);
    assert_eq!(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES, 1_613_020_677);
    assert_eq!(CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, 2_079_903_056);

    for archive in CUDA_RUNTIME_ARCHIVES {
        assert!(
            archive.url.starts_with("https://api.nuget.org/")
                || archive
                    .url
                    .starts_with("https://developer.download.nvidia.com/"),
            "CUDA archive URL must come from official NuGet or NVIDIA Redist HTTPS host: {}",
            archive.url
        );
        assert!(
            is_valid_sha256_hex(archive.sha256),
            "archive '{}' must pin a valid 64-char lowercase hex SHA-256",
            archive.id
        );
        assert!(!archive.file_name.contains(['/', '\\', '\0']));
        assert!(!archive.file_name.contains(".."));
        assert!(archive.size_bytes > 0);
    }

    for dll in CUDA_RUNTIME_DLLS {
        assert!(!dll.file_name.contains(['/', '\\', '\0']));
        assert!(!dll.file_name.contains(".."));
        assert!(!is_windows_reserved_name(dll.file_name));
        assert!(
            !dll.file_name.eq_ignore_ascii_case("cudnn_adv64_9.dll"),
            "unused cudnn_adv64_9.dll must never be allowlisted"
        );
        assert!(
            is_valid_sha256_hex(dll.sha256),
            "DLL '{}' must pin a valid 64-char lowercase hex SHA-256",
            dll.file_name
        );
        assert!(dll.size_bytes > 0);
    }
}

#[rstest]
#[case("../cudart64_12.dll")]
#[case("..\\cudart64_12.dll")]
#[case("bin/../cudart64_12.dll")]
#[case("bin\\..\\cudart64_12.dll")]
#[case("C:\\cudart64_12.dll")]
#[case("C:/cudart64_12.dll")]
#[case("c:cudart64_12.dll")]
#[case("/bin/cudart64_12.dll")]
#[case("\\bin\\cudart64_12.dll")]
#[case("bin/cudart64_12.dll\0.txt")]
#[case("bin/cudart64_12.dll:ads")]
#[case("bin/cudart64_12.dll/")]
#[case("bin/cudnn_adv64_9.dll")]
#[case("cudnn-windows-x86_64-9.10.2.21_cuda12-archive/bin/12.8/cudnn_adv64_9.dll")]
#[case("include/cuda_runtime.h")]
#[case("LICENSE")]
fn cuda_zip_allowlist_rejects_zip_slip_and_unallowlisted_entries(#[case] zip_entry: &str) {
    assert!(
        extract_allowlisted_dll_name(zip_entry).is_none(),
        "ZIP entry '{zip_entry}' must be rejected"
    );
}

#[rstest]
#[case("runtimes/win-x64/native/onnxruntime.dll", "onnxruntime.dll")]
#[case(
    "cuda_cudart-windows-x86_64-12.8.90-archive/bin/cudart64_12.dll",
    "cudart64_12.dll"
)]
#[case(
    "cudnn-windows-x86_64-9.10.2.21_cuda12-archive/bin/12.8/cudnn64_9.dll",
    "cudnn64_9.dll"
)]
fn cuda_zip_allowlist_accepts_valid_nested_archive_entries(
    #[case] zip_entry: &str,
    #[case] expected_file_name: &str,
) {
    let matched = extract_allowlisted_dll_name(zip_entry).expect("valid nested DLL entry");
    assert_eq!(matched.file_name, expected_file_name);
}

#[rstest]
#[case("")]
#[case(" ")]
#[case(".")]
#[case("..")]
#[case("runtimes/cuda")]
#[case("C:\\")]
#[case("C:")]
#[case("\\runtimes\\cuda")]
#[case("C:\\Audex\\..\\runtimes\\cuda")]
#[case("C:\\Audex\\.\\runtimes\\cuda")]
#[case("\\\\server\\share\\runtimes\\cuda")]
#[case("\\\\?\\UNC\\server\\share\\runtimes\\cuda")]
#[case("\\\\?\\C:\\Audex\\runtimes\\cuda")]
#[case("\\\\.\\PhysicalDrive0")]
#[case("//server/share/runtimes/cuda")]
#[case("C:\\Audex\\runtimes\\cuda\0")]
#[case("C:\\Audex\\runtimes\\NUL")]
fn cuda_runtime_dir_validation_rejects_unsafe_paths(#[case] raw_path: &str) {
    assert!(
        validate_cuda_runtime_dir(Path::new(raw_path)).is_err(),
        "unsafe CUDA runtime dir '{raw_path}' must be rejected"
    );
}

#[test]
fn cuda_offline_source_dir_and_zip_basename_enforce_security_boundaries() {
    #[cfg(windows)]
    assert!(validate_cuda_offline_source_dir(Path::new(r"E:\")).is_ok());

    for unsafe_path in [
        r"\\server\share\cuda",
        r"\\?\UNC\server\share\cuda",
        r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\cuda",
        r"\\.\PhysicalDrive0",
        r"E:\..\cuda",
        "E:\\cuda\0",
        r"E:\AUX",
    ] {
        assert!(
            validate_cuda_offline_source_dir(Path::new(unsafe_path)).is_err(),
            "unsafe offline source dir '{unsafe_path}' must be rejected"
        );
    }

    assert!(parse_safe_zip_entry_basename("../cudart64_12.dll", false).is_err());
    assert!(parse_safe_zip_entry_basename(r"C:\cudart64_12.dll", false).is_err());
    assert!(parse_safe_zip_entry_basename("bin/cudart64_12.dll:stream", false).is_err());
    assert_eq!(
        parse_safe_zip_entry_basename("bin/12.8/cudart64_12.dll", false),
        Ok(Some("cudart64_12.dll"))
    );
}

#[test]
fn cuda_runtime_manifest_rejects_traversal_tampering_and_extra_dlls() {
    let mut traversal = InstalledCudaRuntimeManifest::pinned();
    traversal.files[0].file_name = "../onnxruntime.dll".to_owned();
    assert!(traversal.validate_manifest().is_err());

    let mut wrong_hash = InstalledCudaRuntimeManifest::pinned();
    wrong_hash.files[3].sha256 = "f".repeat(64);
    assert!(wrong_hash.validate_manifest().is_err());

    let mut wrong_size = InstalledCudaRuntimeManifest::pinned();
    wrong_size.files[3].size_bytes += 16;
    assert!(wrong_size.validate_manifest().is_err());

    let mut with_adv = InstalledCudaRuntimeManifest::pinned();
    with_adv.files.push(InstalledCudaDllRecord {
        file_name: "cudnn_adv64_9.dll".to_owned(),
        size_bytes: 282_444_800,
        sha256: "b".repeat(64),
    });
    assert!(with_adv.validate_manifest().is_err());
}

#[test]
fn audex_core_has_zero_network_ffi_ort_or_zip_dependencies_and_denies_unsafe() {
    let core_manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = core_manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("audex-core resides under <workspace>/crates/audex-core");

    let core_toml: toml::Value = toml::from_str(
        &fs::read_to_string(core_manifest_dir.join("Cargo.toml")).expect("read core Cargo.toml"),
    )
    .expect("parse core Cargo.toml");
    let core_deps = core_toml
        .get("dependencies")
        .and_then(toml::Value::as_table)
        .expect("[dependencies] table in audex-core/Cargo.toml");

    for forbidden in [
        "ureq",
        "rustls",
        "ort",
        "windows",
        "windows-core",
        "zip",
        "audex-audio",
        "audex-inference",
        "audex-ui",
        "audex-app",
    ] {
        assert!(
            !core_deps.contains_key(forbidden),
            "audex-core must never depend on '{forbidden}'"
        );
    }

    let core_lib =
        fs::read_to_string(core_manifest_dir.join("src").join("lib.rs")).expect("read core lib.rs");
    assert!(
        core_lib.contains("#![deny(unsafe_code)]"),
        "audex-core/src/lib.rs must retain #![deny(unsafe_code)]"
    );

    // Verify network/archive crates remain strictly excluded from audio capture and UI crates.
    for crate_name in ["audex-audio", "audex-ui"] {
        let cargo_path = workspace_root
            .join("crates")
            .join(crate_name)
            .join("Cargo.toml");
        let parsed: toml::Value = toml::from_str(
            &fs::read_to_string(&cargo_path).expect("read adapter crate Cargo.toml"),
        )
        .expect("parse adapter crate Cargo.toml");
        let deps = parsed
            .get("dependencies")
            .and_then(toml::Value::as_table)
            .expect("[dependencies] table in adapter Cargo.toml");
        for forbidden in ["ureq", "rustls", "zip"] {
            assert!(
                !deps.contains_key(forbidden),
                "{crate_name} must not depend on network/archive crate '{forbidden}'"
            );
        }
    }
}

#[test]
fn cuda_runtime_pack_never_auto_downloads_at_catalog_or_runtime_level() {
    assert!(
        CUDA_RUNTIME_LICENSE_NOTICE.contains("Never downloads automatically"),
        "CUDA license notice must disclose zero automatic downloads"
    );

    for denied_id in [CUDA_RUNTIME_PACK_VERSION, "cuda", "cuda-runtime", "ort-gpu"] {
        assert!(
            !is_auto_download_allowed(denied_id),
            "CUDA runtime identifier '{denied_id}' must never be auto-downloadable"
        );
    }
    for archive in CUDA_RUNTIME_ARCHIVES {
        assert!(!is_auto_download_allowed(archive.id));
        assert!(!is_auto_download_allowed(archive.file_name));
    }
    for dll in CUDA_RUNTIME_DLLS {
        assert!(!is_auto_download_allowed(dll.file_name));
    }

    // Source-level runtime invariant: CUDA runtime install/import jobs are triggered ONLY by
    // explicit user UI events (`UiEvent::InstallCudaRuntime` / `UiEvent::ImportCudaRuntimeOffline`)
    // and never from startup or Auto-listen paths.
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let runtime_src = fs::read_to_string(
        workspace_root
            .join("crates")
            .join("audex-app")
            .join("src")
            .join("runtime.rs"),
    )
    .expect("read audex-app/src/runtime.rs");
    let prod_src = runtime_src
        .split("#[cfg(test)]")
        .next()
        .expect("production runtime source before #[cfg(test)]");

    let cuda_job_calls: Vec<&str> = prod_src
        .lines()
        .filter(|line| line.contains("handle_start_cuda_runtime_job("))
        .collect();
    assert_eq!(
        cuda_job_calls.len(),
        3,
        "expected exactly 1 definition + 2 explicit UI event call sites for handle_start_cuda_runtime_job, found: {cuda_job_calls:?}"
    );
    assert!(
        prod_src.contains("UiEvent::InstallCudaRuntime")
            && prod_src.contains("UiEvent::ImportCudaRuntimeOffline"),
        "CUDA runtime jobs must be wired exclusively from explicit Settings UI events"
    );
    assert_eq!(
        prod_src.matches("CudaRuntimeInstaller::").count(),
        1,
        "CudaRuntimeInstaller must be constructed in a single user-triggered worker helper"
    );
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
