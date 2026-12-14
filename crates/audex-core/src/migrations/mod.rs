//! Versioned sequential local config and state migration runner.

mod v1;
mod v2;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::config::ConfigError;
use crate::fs_util::write_file_atomic;

/// Filename recording applied migrations and their SHA-256 checksums.
pub const SCHEMA_STATE_FILE_NAME: &str = "schema_state.toml";

/// Errors produced during local config/state migrations.
#[derive(Debug, Error)]
pub enum MigrationError {
    #[error("migration I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse schema_state.toml: {0}")]
    ParseState(#[from] toml::de::Error),
    #[error("failed to serialize schema_state.toml: {0}")]
    SerializeState(#[from] toml::ser::Error),
    #[error("configuration validation failed during migration: {0}")]
    Config(#[from] ConfigError),
    #[error(
        "checksum mismatch for already-applied migration v{version} ({name}): expected {expected}, found {actual}"
    )]
    ChecksumMismatch {
        version: u32,
        name: String,
        expected: String,
        actual: String,
    },
    #[error("already-applied migration v{version} ({name}) is missing from the registered runner")]
    MissingAppliedMigration { version: u32, name: String },
    #[error("migrations must have strictly ascending positive versions; invalid version {version}")]
    InvalidMigrationOrder { version: u32 },
    #[error("target migration version {target} exceeds latest registered version {latest}")]
    TargetVersionOutOfRange { target: u32, latest: u32 },
}

/// Definition of a single incremental migration step.
#[derive(Debug, Clone, Copy)]
pub struct Migration {
    /// Monotonically increasing positive schema version number.
    pub version: u32,
    /// Human-readable migration name.
    pub name: &'static str,
    /// Stable identifier for this migration step (e.g., `0001_initial_config`).
    pub script_id: &'static str,
    /// Canonical specification text hashed to detect accidental modification after release.
    pub spec: &'static str,
    /// Idempotent/forward-only migration function operating on the config directory.
    pub apply: fn(&Path) -> Result<(), MigrationError>,
}

impl Migration {
    /// Computes the canonical lowercase hex SHA-256 checksum for this migration.
    pub fn checksum(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.version.to_be_bytes());
        hasher.update(b":");
        hasher.update(self.name.as_bytes());
        hasher.update(b":");
        hasher.update(self.script_id.as_bytes());
        hasher.update(b":");
        hasher.update(self.spec.as_bytes());
        let digest = hasher.finalize();

        let mut hex = String::with_capacity(digest.len() * 2);
        for byte in digest {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }
}

/// Single applied migration record persisted in `schema_state.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedMigration {
    pub version: u32,
    pub name: String,
    pub script_id: String,
    pub checksum: String,
}

/// Persisted schema state for a configuration directory.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchemaState {
    pub schema_version: u32,
    #[serde(default)]
    pub applied: Vec<AppliedMigration>,
}

/// Summary returned after running migrations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationReport {
    /// Schema version active after the migration run.
    pub current_version: u32,
    /// Versions applied during this invocation, in execution order.
    pub newly_applied: Vec<u32>,
}

/// Sequential local migration runner.
#[derive(Debug, Clone)]
pub struct MigrationRunner {
    migrations: Vec<Migration>,
}

impl Default for MigrationRunner {
    fn default() -> Self {
        Self {
            migrations: vec![v1::migration(), v2::migration()],
        }
    }
}

impl MigrationRunner {
    /// Creates a runner with a custom migration list (primarily for testing).
    pub fn new(migrations: Vec<Migration>) -> Self {
        Self { migrations }
    }

    /// Returns the registered migrations in order.
    pub fn migrations(&self) -> &[Migration] {
        &self.migrations
    }

    /// Applies all pending migrations up to the latest registered version.
    pub fn migrate_up(&self, config_dir: &Path) -> Result<MigrationReport, MigrationError> {
        let latest = self.migrations.last().map_or(0, |m| m.version);
        self.migrate_to(config_dir, latest)
    }

    /// Applies all pending migrations up to `target_version` (inclusive).
    pub fn migrate_to(
        &self,
        config_dir: &Path,
        target_version: u32,
    ) -> Result<MigrationReport, MigrationError> {
        self.validate_order()?;

        let latest = self.migrations.last().map_or(0, |m| m.version);
        if target_version > latest {
            return Err(MigrationError::TargetVersionOutOfRange {
                target: target_version,
                latest,
            });
        }

        fs::create_dir_all(config_dir).map_err(|source| MigrationError::Io {
            path: config_dir.to_path_buf(),
            source,
        })?;

        let state_path = config_dir.join(SCHEMA_STATE_FILE_NAME);
        let mut state = load_state(&state_path)?;

        let by_version: HashMap<u32, &Migration> =
            self.migrations.iter().map(|m| (m.version, m)).collect();

        for applied in &state.applied {
            let Some(registered) = by_version.get(&applied.version) else {
                return Err(MigrationError::MissingAppliedMigration {
                    version: applied.version,
                    name: applied.name.clone(),
                });
            };
            let current_checksum = registered.checksum();
            if applied.checksum != current_checksum {
                return Err(MigrationError::ChecksumMismatch {
                    version: applied.version,
                    name: applied.name.clone(),
                    expected: applied.checksum.clone(),
                    actual: current_checksum,
                });
            }
        }

        let mut newly_applied = Vec::new();
        for migration in &self.migrations {
            if migration.version > target_version {
                break;
            }
            if state.applied.iter().any(|a| a.version == migration.version) {
                continue;
            }

            (migration.apply)(config_dir)?;

            state.applied.push(AppliedMigration {
                version: migration.version,
                name: migration.name.to_owned(),
                script_id: migration.script_id.to_owned(),
                checksum: migration.checksum(),
            });
            state.schema_version = state.schema_version.max(migration.version);
            save_state(&state_path, &state)?;
            newly_applied.push(migration.version);
        }

        Ok(MigrationReport {
            current_version: state.schema_version,
            newly_applied,
        })
    }

    fn validate_order(&self) -> Result<(), MigrationError> {
        let mut prev = 0_u32;
        for migration in &self.migrations {
            if migration.version == 0 || migration.version <= prev {
                return Err(MigrationError::InvalidMigrationOrder {
                    version: migration.version,
                });
            }
            prev = migration.version;
        }
        Ok(())
    }
}

/// Loads `schema_state.toml` from a config directory, or returns an empty state if absent.
pub fn load_schema_state(config_dir: &Path) -> Result<SchemaState, MigrationError> {
    load_state(&config_dir.join(SCHEMA_STATE_FILE_NAME))
}

fn load_state(state_path: &Path) -> Result<SchemaState, MigrationError> {
    let raw = match fs::read_to_string(state_path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(SchemaState::default());
        }
        Err(source) => {
            return Err(MigrationError::Io {
                path: state_path.to_path_buf(),
                source,
            });
        }
    };
    Ok(toml::from_str(&raw)?)
}

fn save_state(state_path: &Path, state: &SchemaState) -> Result<(), MigrationError> {
    let serialized = toml::to_string_pretty(state)?;
    write_file_atomic(state_path, serialized.as_bytes())
        .map_err(|(path, source)| MigrationError::Io { path, source })
}

#[derive(Deserialize)]
struct ConfigVersionProbe {
    version: u32,
}

pub(super) fn probe_config_version(raw: &str) -> Result<u32, MigrationError> {
    let probe: ConfigVersionProbe =
        toml::from_str(raw).map_err(|err| MigrationError::Config(ConfigError::Parse(err)))?;
    Ok(probe.version)
}
