//! End-to-end tests executing the real compiled `audex.exe` binary.

use std::fs;
use std::path::{Path, PathBuf};

use assert_cmd::Command;
use assert_cmd::cargo::cargo_bin_cmd;
use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::config::CONFIG_FILE_NAME;
use audex_core::migrations::SCHEMA_STATE_FILE_NAME;

fn audex_cmd() -> Command {
    if let Ok(bin_path) = std::env::var("AUDEX_BIN") {
        let candidate = PathBuf::from(&bin_path);
        if candidate.is_absolute() || candidate.exists() {
            return Command::new(candidate);
        }
        if let Some(workspace_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
        {
            let from_root = workspace_root.join(&candidate);
            if from_root.exists() {
                return Command::new(from_root);
            }
        }
        Command::new(candidate)
    } else {
        cargo_bin_cmd!("audex")
    }
}

#[test]
fn version_flag_prints_binary_version() {
    let output = audex_cmd()
        .arg("--version")
        .output()
        .expect("run audex --version");

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        stdout.trim(),
        format!("audex {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn migrate_flag_initializes_config_and_schema_state() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("profile");

    let output = audex_cmd()
        .args(["--migrate", "--config-dir"])
        .arg(&config_dir)
        .output()
        .expect("run audex --migrate");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(config_dir.join(CONFIG_FILE_NAME).exists());
    assert!(config_dir.join(SCHEMA_STATE_FILE_NAME).exists());
}

#[test]
fn rebuild_cache_flag_resets_marked_directory_and_refuses_unmarked_directory() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&cache_dir).expect("create cache dir");
    fs::write(cache_dir.join(CACHE_MARKER_FILE), b"cache_version = 1\n").expect("write marker");
    let stale_file = cache_dir.join("old-model.onnx");
    fs::write(&stale_file, b"stale").expect("write stale");

    let output = audex_cmd()
        .args(["--rebuild-cache", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("run audex --rebuild-cache");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!stale_file.exists());
    assert!(cache_dir.join(CACHE_MARKER_FILE).exists());

    // A non-empty directory without a cache marker must not be deleted.
    let unmarked_dir = temp.path().join("user-files");
    fs::create_dir_all(&unmarked_dir).expect("create unmarked dir");
    let user_file = unmarked_dir.join("keep.txt");
    fs::write(&user_file, b"keep").expect("write user file");

    let refused = audex_cmd()
        .args(["--rebuild-cache", "--cache-dir"])
        .arg(&unmarked_dir)
        .output()
        .expect("run audex --rebuild-cache on unmarked dir");

    assert!(!refused.status.success());
    assert!(user_file.exists());
}

#[test]
fn smoke_flag_runs_full_headless_desktop_smoke_check() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("smoke-profile");

    let output = audex_cmd()
        .args(["--smoke", "--config-dir"])
        .arg(&config_dir)
        .output()
        .expect("run audex --smoke");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("audex smoke check passed"),
        "expected smoke confirmation in output, got:\n{combined}"
    );
    assert!(config_dir.join(CONFIG_FILE_NAME).exists());
}

#[test]
fn rejects_conflicting_action_flags_and_invalid_dir_arguments() {
    for args in [
        vec!["--smoke", "--migrate"],
        vec!["--version", "--smoke"],
        vec!["--config-dir"],
        vec!["--config-dir", ""],
        vec!["--config-dir", "--smoke"],
        vec!["--cache-dir", "--migrate"],
    ] {
        let output = audex_cmd()
            .args(&args)
            .output()
            .expect("run audex with invalid args");
        assert!(
            !output.status.success(),
            "expected failure for args {args:?}, got success"
        );
    }
}
