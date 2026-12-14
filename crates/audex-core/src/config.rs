//! Application configuration schema and validation.

use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::fs_util::{is_unc_or_device_path, write_file_atomic};

/// Current configuration schema version.
pub const CURRENT_CONFIG_VERSION: u32 = 1;

/// Default filename for the application configuration.
pub const CONFIG_FILE_NAME: &str = "config.toml";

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

/// Hardware VRAM tier for local ASR models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Smallest footprint (`<= 300 MB` VRAM).
    UltraLight,
    /// Balanced speed and accuracy (`<= 600 MB` VRAM).
    #[default]
    Balanced,
    /// Highest accuracy (`<= 2 GB` VRAM).
    HighAccuracy,
}

/// Persisted user configuration stored under `%APPDATA%\Audex\config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfig {
    /// Schema version for incremental migrations.
    pub version: u32,
    /// Active audio listening mode.
    pub listening_mode: ListeningMode,
    /// Optional user-selected folder where plain-text transcripts are written.
    pub output_dir: Option<PathBuf>,
    /// Selected model VRAM tier.
    pub model_tier: ModelTier,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            version: CURRENT_CONFIG_VERSION,
            listening_mode: ListeningMode::default(),
            output_dir: None,
            model_tier: ModelTier::default(),
        }
    }
}

/// Errors produced when loading, validating, or saving [`AppConfig`].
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
    #[error("unsupported config version {found}; expected 1..={max_supported}")]
    UnsupportedVersion { found: u32, max_supported: u32 },
    #[error("invalid output_dir: {reason}")]
    InvalidOutputDir { reason: &'static str },
}

impl AppConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.version == 0 || self.version > CURRENT_CONFIG_VERSION {
            return Err(ConfigError::UnsupportedVersion {
                found: self.version,
                max_supported: CURRENT_CONFIG_VERSION,
            });
        }

        if let Some(dir) = &self.output_dir {
            if dir.as_os_str().is_empty() {
                return Err(ConfigError::InvalidOutputDir {
                    reason: "output_dir cannot be empty",
                });
            }
            if is_unc_or_device_path(dir) {
                return Err(ConfigError::InvalidOutputDir {
                    reason: "output_dir must be a local path and cannot use UNC or Windows device prefixes",
                });
            }
            if dir.components().any(|c| matches!(c, Component::ParentDir)) {
                return Err(ConfigError::InvalidOutputDir {
                    reason: "output_dir must not contain parent directory traversal ('..')",
                });
            }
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
    use rstest::rstest;

    use super::*;

    #[test]
    fn default_config_is_valid() {
        let cfg = AppConfig::default();
        assert_eq!(cfg.version, CURRENT_CONFIG_VERSION);
        assert_eq!(cfg.listening_mode, ListeningMode::VoiceActivated);
        assert_eq!(cfg.model_tier, ModelTier::Balanced);
        assert!(cfg.output_dir.is_none());
        assert!(cfg.validate().is_ok());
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
    }

    #[rstest]
    #[case("")]
    #[case("../outside")]
    #[case("transcripts/../escape")]
    #[case("\\\\server\\share\\transcripts")]
    #[case("\\\\?\\UNC\\server\\share\\transcripts")]
    #[case("\\\\.\\PhysicalDrive0")]
    #[case("//server/share/transcripts")]
    fn rejects_invalid_output_dirs(#[case] raw_dir: &str) {
        let cfg = AppConfig {
            output_dir: Some(PathBuf::from(raw_dir)),
            ..AppConfig::default()
        };
        let err = cfg.validate().expect_err("expected invalid output_dir");
        assert!(matches!(err, ConfigError::InvalidOutputDir { .. }));
    }

    #[test]
    fn round_trips_valid_toml() {
        let cfg = AppConfig {
            version: 1,
            listening_mode: ListeningMode::AlwaysOn,
            output_dir: Some(PathBuf::from("C:/Transcripts/Audex")),
            model_tier: ModelTier::HighAccuracy,
        };
        let serialized = cfg.to_toml_string().expect("serialize");
        let parsed = AppConfig::parse_toml(&serialized).expect("parse");
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn save_to_file_overwrites_atomically() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join(CONFIG_FILE_NAME);

        let initial = AppConfig::default();
        initial.save_to_file(&path).expect("initial save");
        assert_eq!(AppConfig::load_from_file(&path).expect("load 1"), initial);

        let updated = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            model_tier: ModelTier::UltraLight,
            ..AppConfig::default()
        };
        updated.save_to_file(&path).expect("updated save");
        assert_eq!(AppConfig::load_from_file(&path).expect("load 2"), updated);
    }
}
