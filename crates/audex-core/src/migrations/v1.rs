//! V1 migration: initializes default `config.toml` if absent and validates it.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use crate::config::{
    AppConfig, AppConfigV1, CONFIG_FILE_NAME, CURRENT_CONFIG_VERSION, ConfigError,
};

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
    let serialized = AppConfigV1::default().to_toml_string()?;

    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&config_path)
    {
        Ok(mut file) => {
            let write_result = (|| -> std::io::Result<()> {
                file.write_all(serialized.as_bytes())?;
                file.sync_all()?;
                Ok(())
            })();
            if let Err(source) = write_result {
                drop(file);
                let _ = fs::remove_file(&config_path);
                return Err(MigrationError::Io {
                    path: config_path,
                    source,
                });
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let raw = fs::read_to_string(&config_path).map_err(|source| MigrationError::Io {
                path: config_path,
                source,
            })?;
            match probe_config_version(&raw)? {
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
            }
        }
        Err(source) => Err(MigrationError::Io {
            path: config_path,
            source,
        }),
    }
}
