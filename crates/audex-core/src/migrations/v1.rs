//! V1 migration: initializes default `config.toml` if absent and validates it.

use std::fs;
use std::path::Path;

use crate::config::{
    AppConfig, AppConfigV1, CONFIG_FILE_NAME, CURRENT_CONFIG_VERSION, ConfigError,
};
use crate::fs_util::write_file_atomic;

use super::{Migration, MigrationError, probe_config_version};

const SPEC: &str = "Create default config.toml (version = 1, listening_mode = voice_activated, model_tier = balanced) if absent, then validate config.toml.";

pub(super) fn migration() -> Migration {
    Migration {
        version: 1,
        name: "initial_config",
        script_id: "0001_initial_config",
        spec: SPEC,
        apply,
    }
}

fn apply(config_dir: &Path) -> Result<(), MigrationError> {
    let config_path = config_dir.join(CONFIG_FILE_NAME);

    match fs::read_to_string(&config_path) {
        Ok(raw) => match probe_config_version(&raw)? {
            1 => {
                let _ = AppConfigV1::parse_toml(&raw)?;
                Ok(())
            }
            2 => {
                let _ = AppConfig::parse_toml(&raw)?;
                Ok(())
            }
            found => Err(MigrationError::Config(ConfigError::UnsupportedVersion {
                found,
                max_supported: CURRENT_CONFIG_VERSION,
            })),
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let serialized = AppConfigV1::default().to_toml_string()?;
            write_file_atomic(&config_path, serialized.as_bytes())
                .map_err(|(path, source)| MigrationError::Io { path, source })?;
            Ok(())
        }
        Err(source) => Err(MigrationError::Io {
            path: config_path,
            source,
        }),
    }
}
