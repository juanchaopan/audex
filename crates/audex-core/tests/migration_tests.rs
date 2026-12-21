//! Migration tests covering sequential order, real V1 -> V2 upgrades,
//! state persistence, V1 checksum immutability, and checksum tamper detection.

use std::fs;
use std::path::{Path, PathBuf};

use audex_core::catalog::ExecutionProvider;
use audex_core::config::{AppConfig, AppConfigV1, CONFIG_FILE_NAME, ListeningMode, ModelTier};
use audex_core::migrations::{
    Migration, MigrationError, MigrationRunner, SCHEMA_STATE_FILE_NAME, load_schema_state,
};
use rstest::rstest;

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
    // Verify raw previous-version V1 file is readable before upgrading.
    let cfg = AppConfigV1::load_from_file(&config_dir.join(CONFIG_FILE_NAME))?;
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
fn default_v1_to_v2_migration_creates_valid_config_and_is_idempotent() {
    let dir = tempfile::tempdir().expect("tempdir");
    let runner = MigrationRunner::default();

    let first = runner.migrate_up(dir.path()).expect("first migrate_up");
    assert_eq!(first.current_version, 2);
    assert_eq!(first.newly_applied, vec![1, 2]);

    let config =
        AppConfig::load_from_file(&dir.path().join(CONFIG_FILE_NAME)).expect("load config");
    assert_eq!(config.version, 2);
    assert_eq!(config.listening_mode, ListeningMode::VoiceActivated);
    assert_eq!(config.output_dir, None);
    // V1 initialized balanced tier; V2 maps balanced -> parakeet-tdt-0.6b-v3-int8.
    assert_eq!(config.model_tier, ModelTier::Balanced);
    assert_eq!(config.active_model_profile, "parakeet-tdt-0.6b-v3-int8");
    assert_eq!(config.execution_provider, ExecutionProvider::Auto);
    assert_eq!(config.subtitle_font_size, 12);
    assert!(!config.launch_at_signin);
    assert_eq!(config.session_silence_timeout_secs, 30);
    assert_eq!(config.worker_idle_timeout_secs, 60);
    assert!(config.enable_remote_diarization);
    assert!(config.enable_overlap_separation);

    let state = load_schema_state(dir.path()).expect("load state");
    assert_eq!(state.schema_version, 2);
    assert_eq!(state.applied.len(), 2);
    assert_eq!(state.applied[0].script_id, "0001_initial_config");
    assert_eq!(state.applied[0].checksum.len(), 64);
    assert_eq!(state.applied[1].script_id, "0002_mvp_settings");
    assert_eq!(state.applied[1].checksum.len(), 64);

    // Ensure immutable V1 migration definition checksum matches the original release spec.
    let v1_migration = &runner.migrations()[0];
    assert_eq!(v1_migration.version, 1);
    assert_eq!(v1_migration.name, "initial_config");
    assert_eq!(v1_migration.script_id, "0001_initial_config");
    assert_eq!(state.applied[0].checksum, v1_migration.checksum());

    let second = runner.migrate_up(dir.path()).expect("second migrate_up");
    assert_eq!(second.current_version, 2);
    assert_eq!(second.newly_applied, Vec::<u32>::new());
}

#[rstest]
#[case("ultra_light", ModelTier::UltraLight, "streaming-bilingual-zh-en")]
#[case("balanced", ModelTier::Balanced, "parakeet-tdt-0.6b-v3-int8")]
#[case("high_accuracy", ModelTier::HighAccuracy, "whisper-base-fp32-gpu")]
#[case("large_gpu", ModelTier::LargeGpu, "distil-whisper-large-v3.5-fp32-gpu")]
fn upgrades_preexisting_raw_v1_config_preserving_user_preferences(
    #[case] raw_tier: &str,
    #[case] expected_tier: ModelTier,
    #[case] expected_profile: &str,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let runner = MigrationRunner::default();

    // Simulate an installation originally initialized at schema V1.
    let at_v1 = runner.migrate_to(dir.path(), 1).expect("migrate_to v1");
    assert_eq!(at_v1.current_version, 1);
    assert_eq!(at_v1.newly_applied, vec![1]);

    // Overwrite config.toml with realistic customized V1 user settings.
    let raw_v1 = format!(
        "version = 1\nlistening_mode = \"always_on\"\noutput_dir = \"C:/Users/demo/Meetings\"\nmodel_tier = \"{raw_tier}\"\n"
    );
    fs::write(dir.path().join(CONFIG_FILE_NAME), raw_v1).expect("write raw v1 config");

    // Upgrade from V1 -> V2.
    let upgraded = runner.migrate_up(dir.path()).expect("upgrade v1 -> v2");
    assert_eq!(upgraded.current_version, 2);
    assert_eq!(upgraded.newly_applied, vec![2]);

    let cfg = AppConfig::load_from_file(&dir.path().join(CONFIG_FILE_NAME)).expect("load v2");
    assert_eq!(cfg.version, 2);
    assert_eq!(cfg.listening_mode, ListeningMode::AlwaysOn);
    assert_eq!(
        cfg.output_dir,
        Some(PathBuf::from("C:/Users/demo/Meetings"))
    );
    assert_eq!(cfg.model_tier, expected_tier);
    assert_eq!(cfg.active_model_profile, expected_profile);
    assert_eq!(cfg.execution_provider, ExecutionProvider::Auto);
    assert_eq!(cfg.subtitle_font_size, 12);
    assert!(!cfg.launch_at_signin);
    assert_eq!(cfg.session_silence_timeout_secs, 30);
    assert_eq!(cfg.worker_idle_timeout_secs, 60);
    assert!(cfg.enable_remote_diarization);
    assert!(cfg.enable_overlap_separation);

    // Idempotent re-run must not modify anything or re-apply migrations.
    let rerun = runner.migrate_up(dir.path()).expect("idempotent rerun");
    assert_eq!(rerun.current_version, 2);
    assert_eq!(rerun.newly_applied, Vec::<u32>::new());
}

#[test]
fn persisted_v2_config_with_18pt_font_migrates_idempotently_and_preserves_font_size() {
    let dir = tempfile::tempdir().expect("tempdir");
    let runner = MigrationRunner::default();

    // Initialize V2 migration metadata first.
    let initial = runner.migrate_up(dir.path()).expect("initial migrate_up");
    assert_eq!(initial.current_version, 2);
    assert_eq!(initial.newly_applied, vec![1, 2]);

    // Simulate an already-persisted V2 config.toml written with the previous 18 pt default.
    let existing_v2 = AppConfig {
        subtitle_font_size: 18,
        ..AppConfig::default()
    };
    let config_path = dir.path().join(CONFIG_FILE_NAME);
    existing_v2
        .save_to_file(&config_path)
        .expect("write persisted v2 config");

    // Re-running startup migrations must succeed idempotently with zero schema bump
    // and leave the saved 18 pt preference completely untouched.
    let rerun = runner
        .migrate_up(dir.path())
        .expect("idempotent v2 migrate_up");
    assert_eq!(rerun.current_version, 2);
    assert_eq!(rerun.newly_applied, Vec::<u32>::new());

    let loaded = AppConfig::load_from_file(&config_path).expect("load persisted v2 config");
    assert_eq!(loaded.subtitle_font_size, 18);
    assert_eq!(loaded, existing_v2);
}

#[rstest]
#[case("distil-whisper-large-v3.5-fp32-gpu", ModelTier::LargeGpu)]
#[case("whisper-large-v3-fp32-gpu", ModelTier::LargeGpu)]
#[case("parakeet-tdt-0.6b-v2-int8", ModelTier::Balanced)]
#[case("canary-1b-v2-int8", ModelTier::HighAccuracy)]
fn persisted_v2_config_with_new_profiles_and_large_gpu_migrates_idempotently(
    #[case] profile_id: &str,
    #[case] expected_tier: ModelTier,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let runner = MigrationRunner::default();

    let initial = runner.migrate_up(dir.path()).expect("initial migrate_up");
    assert_eq!(initial.current_version, 2);
    assert_eq!(initial.newly_applied, vec![1, 2]);

    let mut cfg = AppConfig::default();
    cfg.set_active_model_profile(profile_id)
        .expect("set new profile");
    assert_eq!(cfg.model_tier, expected_tier);

    let config_path = dir.path().join(CONFIG_FILE_NAME);
    cfg.save_to_file(&config_path)
        .expect("save v2 config with new profile");

    // Re-running migrations stays at V2 (no V2 -> V3 bump) and preserves the profile/tier.
    let rerun = runner
        .migrate_up(dir.path())
        .expect("idempotent v2 migrate_up");
    assert_eq!(rerun.current_version, 2);
    assert_eq!(rerun.newly_applied, Vec::<u32>::new());

    let loaded = AppConfig::load_from_file(&config_path).expect("reload persisted v2 config");
    assert_eq!(loaded, cfg);
    assert_eq!(loaded.active_model_profile, profile_id);
    assert_eq!(loaded.model_tier, expected_tier);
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
