//! Application configuration schema (`V1` legacy and `V2` MVP) and validation.

use std::fs;
use std::path::{Component, Path, PathBuf, Prefix};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::catalog::{
    DEFAULT_ASR_PROFILE_ID, ExecutionProvider, ModelKind, default_profile_for_tier, find_profile,
};
use crate::fs_util::{is_unc_or_device_path, write_file_atomic};
use crate::storage::is_windows_reserved_name;

/// Current configuration schema version.
pub const CURRENT_CONFIG_VERSION: u32 = 2;

/// Default filename for the application configuration.
pub const CONFIG_FILE_NAME: &str = "config.toml";

/// Default subdirectory under the user's Documents folder when `output_dir` is `None`.
pub const DEFAULT_TRANSCRIPTS_SUBDIR: &str = "Audex Transcripts";

/// Default floating subtitle font size in points.
pub const DEFAULT_SUBTITLE_FONT_SIZE: u16 = 12;
/// Minimum allowed floating subtitle font size in points.
pub const MIN_SUBTITLE_FONT_SIZE: u16 = 10;
/// Maximum allowed floating subtitle font size in points.
pub const MAX_SUBTITLE_FONT_SIZE: u16 = 32;

/// Default continuous silence duration (seconds) before ending an active session.
pub const DEFAULT_SESSION_SILENCE_TIMEOUT_SECS: u32 = 30;
/// Minimum allowed session silence timeout in seconds.
pub const MIN_SESSION_SILENCE_TIMEOUT_SECS: u32 = 10;
/// Maximum allowed session silence timeout in seconds.
pub const MAX_SESSION_SILENCE_TIMEOUT_SECS: u32 = 300;

/// Default idle duration (seconds) before terminating the on-demand inference worker.
pub const DEFAULT_WORKER_IDLE_TIMEOUT_SECS: u32 = 60;
/// Minimum allowed worker idle timeout in seconds.
pub const MIN_WORKER_IDLE_TIMEOUT_SECS: u32 = 15;
/// Maximum allowed worker idle timeout in seconds.
pub const MAX_WORKER_IDLE_TIMEOUT_SECS: u32 = 600;

/// Exact validation message for invalid `output_dir` values (per `.docs/design/data.md`).
pub const INVALID_OUTPUT_DIR_MESSAGE: &str = "Output folder must be a local path and cannot use UNC/device prefixes or parent traversal ('..').";

/// Audio listening mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListeningMode {
    /// Continuously listen and transcribe whenever audio is present.
    AlwaysOn,
    /// Trigger transcription automatically when voice activity is detected.
    #[default]
    VoiceActivated,
}

impl ListeningMode {
    /// Returns the concise English display label used in transcript headers and UI.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::AlwaysOn => "Always-on",
            Self::VoiceActivated => "Auto-listen",
        }
    }
}

/// Hardware VRAM tier for local ASR models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Smallest footprint (`<= 300 MB` VRAM).
    #[default]
    UltraLight,
    /// Balanced speed and accuracy (`<= 600 MB` VRAM).
    Balanced,
    /// Highest accuracy (`<= 2 GB` VRAM).
    HighAccuracy,
    /// Optional large discrete GPU tier (`> 2 GB` VRAM, e.g., `<= 4 GB` / `<= 8 GB`).
    LargeGpu,
}

/// Legacy `V1` configuration schema preserved for immutable `V1` initialization and
/// `V1 -> V2` migrations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfigV1 {
    /// Legacy schema version (always `1`).
    pub version: u32,
    /// Active audio listening mode.
    pub listening_mode: ListeningMode,
    /// Optional user-selected folder where plain-text transcripts are written.
    pub output_dir: Option<PathBuf>,
    /// Selected model VRAM tier.
    pub model_tier: ModelTier,
}

impl Default for AppConfigV1 {
    fn default() -> Self {
        Self {
            version: 1,
            listening_mode: ListeningMode::VoiceActivated,
            output_dir: None,
            model_tier: ModelTier::Balanced,
        }
    }
}

/// Persisted `V2` user configuration stored under `%APPDATA%\Audex\config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfig {
    /// Schema version for incremental migrations (`2` for current MVP schema).
    pub version: u32,
    /// Active audio listening mode.
    pub listening_mode: ListeningMode,
    /// Optional user-selected folder where plain-text transcripts are written.
    pub output_dir: Option<PathBuf>,
    /// Selected model VRAM tier aligned with `active_model_profile`.
    pub model_tier: ModelTier,
    /// Active pinned ASR model profile ID from [`crate::catalog`].
    pub active_model_profile: String,
    /// Preferred ONNX Runtime execution provider.
    pub execution_provider: ExecutionProvider,
    /// Floating subtitle font size in points (`10..=32`, default `12`).
    pub subtitle_font_size: u16,
    /// Whether Audex launches automatically at Windows sign-in.
    pub launch_at_signin: bool,
    /// Continuous silence duration (seconds) before ending an active session (`10..=300`).
    pub session_silence_timeout_secs: u32,
    /// Idle duration (seconds) before terminating the on-demand inference worker (`15..=600`).
    pub worker_idle_timeout_secs: u32,
    /// Whether remote multi-speaker diarization (`Remote 1`, `Remote 2`) is enabled.
    pub enable_remote_diarization: bool,
    /// Whether 2-speaker overlap separation (`Conv-TasNet`) is enabled when installed.
    pub enable_overlap_separation: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            version: CURRENT_CONFIG_VERSION,
            listening_mode: ListeningMode::VoiceActivated,
            output_dir: None,
            model_tier: ModelTier::UltraLight,
            active_model_profile: DEFAULT_ASR_PROFILE_ID.to_owned(),
            execution_provider: ExecutionProvider::Auto,
            subtitle_font_size: DEFAULT_SUBTITLE_FONT_SIZE,
            launch_at_signin: false,
            session_silence_timeout_secs: DEFAULT_SESSION_SILENCE_TIMEOUT_SECS,
            worker_idle_timeout_secs: DEFAULT_WORKER_IDLE_TIMEOUT_SECS,
            enable_remote_diarization: true,
            enable_overlap_separation: true,
        }
    }
}

/// Errors produced when loading, validating, or saving [`AppConfig`] or [`AppConfigV1`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read or write config at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse config TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize config TOML: {0}")]
    Serialize(#[from] toml::ser::Error),
    #[error("Unsupported config version {found}; expected 1..={max_supported}.")]
    UnsupportedVersion { found: u32, max_supported: u32 },
    #[error("{reason}")]
    InvalidOutputDir { reason: &'static str },
    #[error("Unknown model profile '{id}'.")]
    UnknownModelProfile { id: String },
    #[error("Invalid model tier.")]
    InvalidModelTier {
        found: ModelTier,
        expected: ModelTier,
    },
    #[error("Subtitle font size must be between 10 and 32 pt.")]
    InvalidSubtitleFontSize { found: u16 },
    #[error("Session silence timeout must be between 10 and 300 seconds.")]
    InvalidSessionSilenceTimeout { found: u32 },
    #[error("Worker idle timeout must be between 15 and 600 seconds.")]
    InvalidWorkerIdleTimeout { found: u32 },
}

fn validate_output_dir(output_dir: Option<&Path>) -> Result<(), ConfigError> {
    let Some(dir) = output_dir else {
        return Ok(());
    };

    let invalid = || ConfigError::InvalidOutputDir {
        reason: INVALID_OUTPUT_DIR_MESSAGE,
    };

    if dir.as_os_str().is_empty() || is_unc_or_device_path(dir) || !dir.is_absolute() {
        return Err(invalid());
    }

    if let Some(raw) = dir.to_str()
        && (raw.trim().is_empty() || raw.chars().any(|c| c == '\0' || c.is_control()))
    {
        return Err(invalid());
    }

    let mut has_disk_prefix = false;
    for component in dir.components() {
        match component {
            Component::ParentDir => return Err(invalid()),
            Component::Prefix(prefix) => {
                if matches!(prefix.kind(), Prefix::Disk(_)) {
                    has_disk_prefix = true;
                } else {
                    return Err(invalid());
                }
            }
            Component::Normal(seg) => {
                if let Some(s) = seg.to_str()
                    && (s.chars().any(|c| c == '\0' || c.is_control())
                        || is_windows_reserved_name(s))
                {
                    return Err(invalid());
                }
            }
            Component::RootDir | Component::CurDir => {}
        }
    }

    if cfg!(windows) && !has_disk_prefix {
        return Err(invalid());
    }

    Ok(())
}

impl AppConfigV1 {
    /// Validates `V1` configuration invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.version != 1 {
            return Err(ConfigError::UnsupportedVersion {
                found: self.version,
                max_supported: CURRENT_CONFIG_VERSION,
            });
        }
        validate_output_dir(self.output_dir.as_deref())
    }

    /// Parses and validates an [`AppConfigV1`] from a TOML string.
    pub fn parse_toml(input: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(input)?;
        config.validate()?;
        Ok(config)
    }

    /// Validates and serializes an [`AppConfigV1`] to a pretty-printed TOML string.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        self.validate()?;
        Ok(toml::to_string_pretty(self)?)
    }

    /// Loads and validates an [`AppConfigV1`] from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, ConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_toml(&raw)
    }
}

impl AppConfig {
    /// Upgrades a validated [`AppConfigV1`] into a `V2` [`AppConfig`], preserving
    /// `listening_mode`, `output_dir`, and `model_tier` while mapping `model_tier`
    /// to its canonical pinned ASR profile and populating new `V2` defaults.
    pub fn from_v1(v1: AppConfigV1) -> Self {
        let active_model_profile = default_profile_for_tier(v1.model_tier).to_owned();
        Self {
            version: CURRENT_CONFIG_VERSION,
            listening_mode: v1.listening_mode,
            output_dir: v1.output_dir,
            model_tier: v1.model_tier,
            active_model_profile,
            ..Self::default()
        }
    }

    /// Sets `active_model_profile` to a pinned ASR catalog ID and synchronizes `model_tier`.
    pub fn set_active_model_profile(
        &mut self,
        profile_id: impl Into<String>,
    ) -> Result<(), ConfigError> {
        let id = profile_id.into();
        let Some(profile) = find_profile(&id).filter(|p| p.kind == ModelKind::Asr) else {
            return Err(ConfigError::UnknownModelProfile { id });
        };
        if let Some(tier) = profile.tier {
            self.model_tier = tier;
        }
        self.active_model_profile = id;
        Ok(())
    }

    /// Resolves the runtime transcript output directory, falling back to
    /// `<user_documents_dir>/Audex Transcripts` when `output_dir` is `None`.
    pub fn resolve_output_dir(&self, user_documents_dir: &Path) -> PathBuf {
        match &self.output_dir {
            Some(dir) => dir.clone(),
            None => user_documents_dir.join(DEFAULT_TRANSCRIPTS_SUBDIR),
        }
    }

    /// Validates all `V2` configuration invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.version == 0 || self.version > CURRENT_CONFIG_VERSION {
            return Err(ConfigError::UnsupportedVersion {
                found: self.version,
                max_supported: CURRENT_CONFIG_VERSION,
            });
        }

        validate_output_dir(self.output_dir.as_deref())?;

        let Some(profile) =
            find_profile(&self.active_model_profile).filter(|p| p.kind == ModelKind::Asr)
        else {
            return Err(ConfigError::UnknownModelProfile {
                id: self.active_model_profile.clone(),
            });
        };

        if let Some(expected_tier) = profile.tier
            && self.model_tier != expected_tier
        {
            return Err(ConfigError::InvalidModelTier {
                found: self.model_tier,
                expected: expected_tier,
            });
        }

        if !(MIN_SUBTITLE_FONT_SIZE..=MAX_SUBTITLE_FONT_SIZE).contains(&self.subtitle_font_size) {
            return Err(ConfigError::InvalidSubtitleFontSize {
                found: self.subtitle_font_size,
            });
        }

        if !(MIN_SESSION_SILENCE_TIMEOUT_SECS..=MAX_SESSION_SILENCE_TIMEOUT_SECS)
            .contains(&self.session_silence_timeout_secs)
        {
            return Err(ConfigError::InvalidSessionSilenceTimeout {
                found: self.session_silence_timeout_secs,
            });
        }

        if !(MIN_WORKER_IDLE_TIMEOUT_SECS..=MAX_WORKER_IDLE_TIMEOUT_SECS)
            .contains(&self.worker_idle_timeout_secs)
        {
            return Err(ConfigError::InvalidWorkerIdleTimeout {
                found: self.worker_idle_timeout_secs,
            });
        }

        Ok(())
    }

    /// Parses and validates an [`AppConfig`] from a TOML string.
    pub fn parse_toml(input: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(input)?;
        config.validate()?;
        Ok(config)
    }

    /// Validates and serializes an [`AppConfig`] to a pretty-printed TOML string.
    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        self.validate()?;
        Ok(toml::to_string_pretty(self)?)
    }

    /// Loads and validates an [`AppConfig`] from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, ConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_toml(&raw)
    }

    /// Validates and atomically persists an [`AppConfig`] to disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), ConfigError> {
        let serialized = self.to_toml_string()?;
        write_file_atomic(path, serialized.as_bytes()).map_err(|(err_path, source)| {
            ConfigError::Io {
                path: err_path,
                source,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use crate::catalog::{
        OVERLAP_SEPARATION_PROFILE_ID, REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID,
    };

    use super::*;

    #[test]
    fn default_v2_config_is_valid() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.version, CURRENT_CONFIG_VERSION);
        assert_eq!(cfg.version, 2);
        assert_eq!(cfg.listening_mode, ListeningMode::VoiceActivated);
        assert!(cfg.output_dir.is_none());
        assert_eq!(cfg.model_tier, ModelTier::UltraLight);
        assert_eq!(cfg.active_model_profile, "streaming-bilingual-zh-en");
        assert_eq!(cfg.execution_provider, ExecutionProvider::Auto);
        assert_eq!(cfg.subtitle_font_size, 12);
        assert!(!cfg.launch_at_signin);
        assert_eq!(cfg.session_silence_timeout_secs, 30);
        assert_eq!(cfg.worker_idle_timeout_secs, 60);
        assert!(cfg.enable_remote_diarization);
        assert!(cfg.enable_overlap_separation);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn resolve_output_dir_uses_default_subdir_or_override() {
        let docs = Path::new("C:/Users/example/Documents");
        let default_cfg = AppConfig::default();
        assert_eq!(
            default_cfg.resolve_output_dir(docs),
            docs.join(DEFAULT_TRANSCRIPTS_SUBDIR)
        );

        let custom_cfg = AppConfig {
            output_dir: Some(PathBuf::from("D:/Meetings")),
            ..AppConfig::default()
        };
        assert_eq!(
            custom_cfg.resolve_output_dir(docs),
            PathBuf::from("D:/Meetings")
        );
    }

    #[rstest]
    #[case(0)]
    #[case(CURRENT_CONFIG_VERSION + 1)]
    fn rejects_unsupported_versions(#[case] version: u32) {
        let cfg = AppConfig {
            version,
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected unsupported version");
        assert!(matches!(err, ConfigError::UnsupportedVersion { .. }));
        assert_eq!(
            err.to_string(),
            format!("Unsupported config version {version}; expected 1..={CURRENT_CONFIG_VERSION}.")
        );
    }

    #[rstest]
    #[case("")]
    #[case("   ")]
    #[case("relative/transcripts")]
    #[case("../outside")]
    #[case("transcripts/../escape")]
    #[case("\\\\server\\share\\transcripts")]
    #[case("\\\\?\\UNC\\server\\share\\transcripts")]
    #[case("\\\\?\\C:\\Transcripts")]
    #[case("\\\\.\\PhysicalDrive0")]
    #[case("//server/share/transcripts")]
    #[case("C:\\Transcripts\\CON\\out")]
    #[case("C:\\Transcripts\\nul")]
    #[case("C:\\Transcripts\\bad\0dir")]
    #[case("C:\\Transcripts\\bad\x07dir")]
    fn rejects_invalid_output_dirs(#[case] raw_dir: &str) {
        let cfg = AppConfig {
            output_dir: Some(PathBuf::from(raw_dir)),
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected invalid output_dir");
        assert!(matches!(err, ConfigError::InvalidOutputDir { .. }));
        assert_eq!(err.to_string(), INVALID_OUTPUT_DIR_MESSAGE);
    }

    #[test]
    fn rejects_mismatched_model_tier_and_profile() {
        let cfg = AppConfig {
            model_tier: ModelTier::HighAccuracy,
            active_model_profile: "streaming-bilingual-zh-en".to_owned(),
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected model tier mismatch");
        assert!(matches!(
            err,
            ConfigError::InvalidModelTier {
                found: ModelTier::HighAccuracy,
                expected: ModelTier::UltraLight,
            }
        ));
        assert_eq!(err.to_string(), "Invalid model tier.");
    }

    #[rstest]
    #[case("")]
    #[case("does-not-exist")]
    #[case(SILERO_VAD_PROFILE_ID)]
    #[case(REMOTE_DIARIZATION_PROFILE_ID)]
    #[case(OVERLAP_SEPARATION_PROFILE_ID)]
    fn rejects_unknown_or_non_asr_model_profiles(#[case] profile_id: &str) {
        let cfg = AppConfig {
            active_model_profile: profile_id.to_owned(),
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected unknown model profile");
        assert!(matches!(err, ConfigError::UnknownModelProfile { .. }));
        assert_eq!(
            err.to_string(),
            format!("Unknown model profile '{profile_id}'.")
        );
    }

    #[rstest]
    #[case(9)]
    #[case(33)]
    fn rejects_out_of_range_subtitle_font_size(#[case] font_size: u16) {
        let cfg = AppConfig {
            subtitle_font_size: font_size,
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected invalid font size");
        assert!(matches!(err, ConfigError::InvalidSubtitleFontSize { .. }));
        assert_eq!(
            err.to_string(),
            "Subtitle font size must be between 10 and 32 pt."
        );
    }

    #[rstest]
    #[case(10)]
    #[case(12)]
    #[case(18)]
    #[case(32)]
    fn accepts_valid_subtitle_font_sizes(#[case] font_size: u16) {
        let cfg = AppConfig {
            subtitle_font_size: font_size,
            ..AppConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[rstest]
    #[case(9)]
    #[case(301)]
    fn rejects_out_of_range_session_silence_timeout(#[case] secs: u32) {
        let cfg = AppConfig {
            session_silence_timeout_secs: secs,
            ..AppConfig::default()
        };
        let err = cfg
            .validate()
            .expect_err("expected invalid session silence timeout");
        assert!(matches!(
            err,
            ConfigError::InvalidSessionSilenceTimeout { .. }
        ));
        assert_eq!(
            err.to_string(),
            "Session silence timeout must be between 10 and 300 seconds."
        );
    }

    #[rstest]
    #[case(14)]
    #[case(601)]
    fn rejects_out_of_range_worker_idle_timeout(#[case] secs: u32) {
        let cfg = AppConfig {
            worker_idle_timeout_secs: secs,
            ..AppConfig::default()
        };
        let err = cfg
            .validate()
            .expect_err("expected invalid worker idle timeout");
        assert!(matches!(err, ConfigError::InvalidWorkerIdleTimeout { .. }));
        assert_eq!(
            err.to_string(),
            "Worker idle timeout must be between 15 and 600 seconds."
        );
    }

    #[test]
    fn round_trips_valid_v2_toml() {
        let cfg = AppConfig {
            version: 2,
            listening_mode: ListeningMode::AlwaysOn,
            output_dir: Some(PathBuf::from("C:/Transcripts/Audex")),
            model_tier: ModelTier::HighAccuracy,
            active_model_profile: "whisper-base-fp32-gpu".to_owned(),
            execution_provider: ExecutionProvider::DirectMl,
            subtitle_font_size: 24,
            launch_at_signin: true,
            session_silence_timeout_secs: 45,
            worker_idle_timeout_secs: 120,
            enable_remote_diarization: false,
            enable_overlap_separation: false,
        };
        let serialized = cfg.to_toml_string().expect("serialize");
        assert!(serialized.contains("execution_provider = \"directml\""));
        let parsed = AppConfig::parse_toml(&serialized).expect("parse");
        assert_eq!(parsed, cfg);
    }

    #[rstest]
    #[case("distil-whisper-large-v3.5-fp32-gpu")]
    #[case("whisper-large-v3-fp32-gpu")]
    fn round_trips_large_gpu_tier_v2_toml(#[case] profile_id: &str) {
        let cfg = AppConfig {
            version: 2,
            model_tier: ModelTier::LargeGpu,
            active_model_profile: profile_id.to_owned(),
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        };
        let serialized = cfg.to_toml_string().expect("serialize large_gpu config");
        assert!(serialized.contains("model_tier = \"large_gpu\""));
        let parsed = AppConfig::parse_toml(&serialized).expect("parse large_gpu config");
        assert_eq!(parsed, cfg);
    }

    #[rstest]
    #[case("parakeet-tdt-0.6b-v2-int8", ModelTier::Balanced)]
    #[case("canary-1b-v2-int8", ModelTier::HighAccuracy)]
    #[case("distil-whisper-large-v3.5-fp32-gpu", ModelTier::LargeGpu)]
    #[case("whisper-large-v3-fp32-gpu", ModelTier::LargeGpu)]
    fn set_active_model_profile_synchronizes_tier_for_new_asr_profiles(
        #[case] profile_id: &str,
        #[case] expected_tier: ModelTier,
    ) {
        let mut cfg = AppConfig::default();
        cfg.set_active_model_profile(profile_id)
            .expect("set valid new ASR profile");
        assert_eq!(cfg.active_model_profile, profile_id);
        assert_eq!(cfg.model_tier, expected_tier);
        assert!(cfg.validate().is_ok());
    }

    #[rstest]
    #[case(
        "parakeet-tdt-0.6b-v2-int8",
        ModelTier::UltraLight,
        ModelTier::Balanced
    )]
    #[case("canary-1b-v2-int8", ModelTier::Balanced, ModelTier::HighAccuracy)]
    #[case(
        "distil-whisper-large-v3.5-fp32-gpu",
        ModelTier::HighAccuracy,
        ModelTier::LargeGpu
    )]
    #[case(
        "whisper-large-v3-fp32-gpu",
        ModelTier::HighAccuracy,
        ModelTier::LargeGpu
    )]
    #[case(
        "streaming-bilingual-zh-en",
        ModelTier::LargeGpu,
        ModelTier::UltraLight
    )]
    fn rejects_mismatched_tier_for_new_and_large_gpu_profiles(
        #[case] profile_id: &str,
        #[case] wrong_tier: ModelTier,
        #[case] expected_tier: ModelTier,
    ) {
        let cfg = AppConfig {
            model_tier: wrong_tier,
            active_model_profile: profile_id.to_owned(),
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected model tier mismatch");
        assert!(matches!(
            err,
            ConfigError::InvalidModelTier { found, expected }
                if found == wrong_tier && expected == expected_tier
        ));
        assert_eq!(err.to_string(), "Invalid model tier.");
    }

    #[test]
    fn save_to_file_overwrites_atomically() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join(CONFIG_FILE_NAME);

        let initial = AppConfig::default();
        initial.save_to_file(&path).expect("initial save");
        assert_eq!(AppConfig::load_from_file(&path).expect("load 1"), initial);

        let mut updated = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            subtitle_font_size: 22,
            ..AppConfig::default()
        };
        updated
            .set_active_model_profile("parakeet-tdt-0.6b-v3-int8")
            .expect("set valid profile");
        assert_eq!(updated.model_tier, ModelTier::Balanced);
        updated.save_to_file(&path).expect("updated save");
        assert_eq!(AppConfig::load_from_file(&path).expect("load 2"), updated);
    }

    proptest! {
        #[test]
        fn valid_ranges_always_pass_validation(
            font in MIN_SUBTITLE_FONT_SIZE..=MAX_SUBTITLE_FONT_SIZE,
            silence in MIN_SESSION_SILENCE_TIMEOUT_SECS..=MAX_SESSION_SILENCE_TIMEOUT_SECS,
            idle in MIN_WORKER_IDLE_TIMEOUT_SECS..=MAX_WORKER_IDLE_TIMEOUT_SECS,
        ) {
            let cfg = AppConfig {
                subtitle_font_size: font,
                session_silence_timeout_secs: silence,
                worker_idle_timeout_secs: idle,
                ..AppConfig::default()
            };
            prop_assert!(cfg.validate().is_ok());
        }
    }
}
