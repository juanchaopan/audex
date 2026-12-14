//! Migration tests covering sequential order, previous -> new upgrades,
//! state persistence, and checksum tamper detection.

use std::fs;
use std::path::Path;

use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::migrations::{
    Migration, MigrationError, MigrationRunner, SCHEMA_STATE_FILE_NAME, load_schema_state,
};

fn v1_apply(config_dir: &Path) -> Result<(), MigrationError> {
    let log_path = config_dir.join("order.log");
    fs::write(&log_path, "v1\n").map_err(|source| MigrationError::Io {
        path: log_path,
        source,
    })?;
    // Simulate raw V1 config file written by an older release.
    let raw_v1 = "version = 1\nlistening_mode = \"always_on\"\nmodel_tier = \"balanced\"\n";
    let cfg_path = config_dir.join(CONFIG_FILE_NAME);
    fs::write(&cfg_path, raw_v1).map_err(|source| MigrationError::Io {
        path: cfg_path,
        source,
    })
}

fn v2_apply(config_dir: &Path) -> Result<(), MigrationError> {
    let log_path = config_dir.join("order.log");
    let existing = fs::read_to_string(&log_path).map_err(|source| MigrationError::Io {
        path: log_path.clone(),
        source,
    })?;
    fs::write(&log_path, format!("{existing}v2\n")).map_err(|source| MigrationError::Io {
        path: log_path,
        source,
    })?;
    // Verify raw previous-version file is readable before upgrading.
    let cfg = AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME))?;
    assert_eq!(cfg.listening_mode, ListeningMode::AlwaysOn);
    let marker_path = config_dir.join("v2_upgraded.flag");
    fs::write(&marker_path, "ok").map_err(|source| MigrationError::Io {
        path: marker_path,
        source,
    })
}

fn v3_apply(config_dir: &Path) -> Result<(), MigrationError> {
    let log_path = config_dir.join("order.log");
    let existing = fs::read_to_string(&log_path).map_err(|source| MigrationError::Io {
        path: log_path.clone(),
        source,
    })?;
    fs::write(&log_path, format!("{existing}v3\n")).map_err(|source| MigrationError::Io {
        path: log_path,
        source,
    })
}

#[allow(clippy::unnecessary_wraps)]
fn noop_migration(_: &Path) -> Result<(), MigrationError> {
    Ok(())
}

#[test]
fn default_v1_migration_creates_valid_config_and_is_idempotent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let runner = MigrationRunner::default();

    let first = runner.migrate_up(dir.path()).expect("first migrate_up");
    assert_eq!(first.current_version, 1);
    assert_eq!(first.newly_applied, vec![1]);

    let config =
        AppConfig::load_from_file(&dir.path().join(CONFIG_FILE_NAME)).expect("load config");
    assert_eq!(config, AppConfig::default());

    let state = load_schema_state(dir.path()).expect("load state");
    assert_eq!(state.schema_version, 1);
    assert_eq!(state.applied.len(), 1);
    assert_eq!(state.applied[0].script_id, "0001_initial_config");
    assert_eq!(state.applied[0].checksum.len(), 64);

    let second = runner.migrate_up(dir.path()).expect("second migrate_up");
    assert_eq!(second.current_version, 1);
    assert_eq!(second.newly_applied, Vec::<u32>::new());
}

#[test]
fn multi_step_previous_to_new_upgrade_runs_in_order_and_records_versions() {
    let dir = tempfile::tempdir().expect("tempdir");

    let migrations = vec![
        Migration {
            version: 1,
            name: "initial_config",
            script_id: "0001_initial_config",
            spec: "v1 spec",
            apply: v1_apply,
        },
        Migration {
            version: 2,
            name: "upgrade_v2",
            script_id: "0002_upgrade_v2",
            spec: "v2 spec",
            apply: v2_apply,
        },
        Migration {
            version: 3,
            name: "upgrade_v3",
            script_id: "0003_upgrade_v3",
            spec: "v3 spec",
            apply: v3_apply,
        },
    ];

    let runner = MigrationRunner::new(migrations);

    // Stop at V1 first to simulate an existing older installation.
    let at_v1 = runner.migrate_to(dir.path(), 1).expect("migrate_to v1");
    assert_eq!(at_v1.current_version, 1);
    assert_eq!(at_v1.newly_applied, vec![1]);
    assert!(!dir.path().join("v2_upgraded.flag").exists());

    // Upgrade directly from V1 -> V3 (skipping intermediate release).
    let at_v3 = runner.migrate_up(dir.path()).expect("migrate_up to v3");
    assert_eq!(at_v3.current_version, 3);
    assert_eq!(at_v3.newly_applied, vec![2, 3]);

    let order = fs::read_to_string(dir.path().join("order.log")).expect("read order log");
    assert_eq!(order, "v1\nv2\nv3\n");
    assert!(dir.path().join("v2_upgraded.flag").exists());
    assert!(dir.path().join(SCHEMA_STATE_FILE_NAME).exists());

    let state = load_schema_state(dir.path()).expect("load final state");
    assert_eq!(state.schema_version, 3);
    assert_eq!(
        state.applied.iter().map(|a| a.version).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn fails_when_already_applied_migration_checksum_changes() {
    let dir = tempfile::tempdir().expect("tempdir");

    let original_runner = MigrationRunner::new(vec![Migration {
        version: 1,
        name: "initial",
        script_id: "0001_initial",
        spec: "original immutable spec",
        apply: noop_migration,
    }]);
    original_runner
        .migrate_up(dir.path())
        .expect("initial apply");

    let tampered_runner = MigrationRunner::new(vec![Migration {
        version: 1,
        name: "initial",
        script_id: "0001_initial",
        spec: "modified spec after release",
        apply: noop_migration,
    }]);

    let err = tampered_runner
        .migrate_up(dir.path())
        .expect_err("expected checksum mismatch");
    assert!(matches!(
        err,
        MigrationError::ChecksumMismatch { version: 1, .. }
    ));
}

#[test]
fn rejects_non_ascending_migration_versions() {
    let dir = tempfile::tempdir().expect("tempdir");

    let bad_runner = MigrationRunner::new(vec![
        Migration {
            version: 2,
            name: "second",
            script_id: "0002_second",
            spec: "v2",
            apply: noop_migration,
        },
        Migration {
            version: 1,
            name: "first",
            script_id: "0001_first",
            spec: "v1",
            apply: noop_migration,
        },
    ]);

    let err = bad_runner
        .migrate_up(dir.path())
        .expect_err("expected invalid order");
    assert!(matches!(
        err,
        MigrationError::InvalidMigrationOrder { version: 1 }
    ));
}

#[test]
fn propagates_io_error_when_state_or_config_path_is_a_directory() {
    let state_dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir(state_dir.path().join(SCHEMA_STATE_FILE_NAME)).expect("create dir at state");
    let state_err = load_schema_state(state_dir.path())
        .expect_err("directory at schema_state.toml must return I/O error");
    assert!(matches!(state_err, MigrationError::Io { .. }));

    let cfg_dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir(cfg_dir.path().join(CONFIG_FILE_NAME)).expect("create dir at config");
    let cfg_err = MigrationRunner::default()
        .migrate_up(cfg_dir.path())
        .expect_err("directory at config.toml must fail migration");
    assert!(matches!(
        cfg_err,
        MigrationError::Io { .. } | MigrationError::Config(_)
    ));
}
