//! V1 migration: initializes default `config.toml` if absent and validates it.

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
    if config_path.exists() {
        let _ = AppConfig::load_from_file(&config_path)?;
    } else {
        AppConfig::default().save_to_file(&config_path)?;
    }
    Ok(())
}
