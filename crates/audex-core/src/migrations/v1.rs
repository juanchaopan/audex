//! V1 migration: initializes default `config.toml` if absent and validates it.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;

use crate::config::{AppConfig, CONFIG_FILE_NAME};

use super::{Migration, MigrationError};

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
    let serialized = AppConfig::default().to_toml_string()?;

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
            let _ = AppConfig::load_from_file(&config_path)?;
            Ok(())
        }
        Err(source) => Err(MigrationError::Io {
            path: config_path,
            source,
        }),
    }
}
