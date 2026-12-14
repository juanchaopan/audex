//! V2 migration: upgrades `config.toml` from V1 to V2 MVP settings while preserving user choices.

use std::fs;
use std::path::Path;

use crate::config::{
    AppConfig, AppConfigV1, CONFIG_FILE_NAME, CURRENT_CONFIG_VERSION, ConfigError,
};

use super::{Migration, MigrationError, probe_config_version};

const SPEC: &str = "Upgrade config.toml from version 1 to version 2 with MVP settings (active_model_profile mapped from model_tier, execution_provider, subtitle_font_size, launch_at_signin, session_silence_timeout_secs, worker_idle_timeout_secs, enable_remote_diarization, enable_overlap_separation), preserving listening_mode, output_dir, and model_tier.";

pub(super) fn migration() -> Migration {
    Migration {
        version: 2,
        name: "mvp_settings",
        script_id: "0002_mvp_settings",
        spec: SPEC,
        apply,
    }
}

fn apply(config_dir: &Path) -> Result<(), MigrationError> {
    let config_path = config_dir.join(CONFIG_FILE_NAME);
    let raw = fs::read_to_string(&config_path).map_err(|source| MigrationError::Io {
        path: config_path.clone(),
        source,
    })?;

    match probe_config_version(&raw)? {
        2 => {
            let _ = AppConfig::parse_toml(&raw)?;
            Ok(())
        }
        1 => {
            let v1 = AppConfigV1::parse_toml(&raw)?;
            let upgraded = AppConfig::from_v1(v1);
            upgraded.save_to_file(&config_path)?;
            Ok(())
        }
        found => Err(MigrationError::Config(ConfigError::UnsupportedVersion {
            found,
            max_supported: CURRENT_CONFIG_VERSION,
        })),
    }
}
