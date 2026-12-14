//! End-to-end tests executing the real compiled `audex.exe` binary.

use std::fs;

use assert_cmd::cargo::cargo_bin_cmd;
use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::config::CONFIG_FILE_NAME;
use audex_core::migrations::SCHEMA_STATE_FILE_NAME;

#[test]
fn version_flag_prints_binary_version() {
    let output = cargo_bin_cmd!("audex")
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

    let output = cargo_bin_cmd!("audex")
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
fn rebuild_cache_flag_resets_directory_and_writes_marker() {
    let temp = tempfile::tempdir().expect("tempdir");
    let cache_dir = temp.path().join("models");
    fs::create_dir_all(&cache_dir).expect("create cache dir");
    let stale_file = cache_dir.join("old-model.onnx");
    fs::write(&stale_file, b"stale").expect("write stale");

    let output = cargo_bin_cmd!("audex")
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
}

#[test]
fn smoke_flag_runs_full_headless_desktop_smoke_check() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("smoke-profile");

    let output = cargo_bin_cmd!("audex")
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
