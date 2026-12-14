//! End-to-end tests executing the real compiled `audex.exe` binary.

use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Stdio};

use assert_cmd::Command;
use assert_cmd::cargo::cargo_bin_cmd;
use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::catalog::ExecutionProvider;
use audex_core::config::{AppConfig, CONFIG_FILE_NAME};
use audex_core::migrations::SCHEMA_STATE_FILE_NAME;
use audex_core::ports::AudioSource;
use audex_inference::ENV_SYNTHETIC_WORKER;
use audex_inference::ipc::{
    IpcAudioChunk, WorkerInitConfig, WorkerRequest, WorkerResponse, read_worker_response,
    write_audio_chunk, write_request,
};

fn resolve_audex_bin_path() -> Option<PathBuf> {
    let bin_path = std::env::var("AUDEX_BIN").ok()?;
    let candidate = PathBuf::from(&bin_path);
    if candidate.is_absolute() || candidate.exists() {
        return Some(candidate);
    }
    if let Some(workspace_root) = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
    {
        let from_root = workspace_root.join(&candidate);
        if from_root.exists() {
            return Some(from_root);
        }
    }
    Some(candidate)
}

fn audex_cmd() -> Command {
    if let Some(path) = resolve_audex_bin_path() {
        Command::new(path)
    } else {
        cargo_bin_cmd!("audex")
    }
}

fn audex_std_cmd() -> StdCommand {
    if let Some(path) = resolve_audex_bin_path() {
        StdCommand::new(path)
    } else {
        StdCommand::new(env!("CARGO_BIN_EXE_audex"))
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
    let config_path = config_dir.join(CONFIG_FILE_NAME);
    let state_path = config_dir.join(SCHEMA_STATE_FILE_NAME);
    assert!(config_path.exists());
    assert!(state_path.exists());

    let loaded = AppConfig::load_from_file(&config_path).expect("load migrated V2 config");
    assert_eq!(loaded.version, 2);

    let state_raw = fs::read_to_string(&state_path).expect("read migrations.toml");
    assert!(
        state_raw.contains("version = 1") && state_raw.contains("version = 2"),
        "expected both V1 and V2 migrations recorded, got:\n{state_raw}"
    );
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
    let cfg =
        AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME)).expect("load V2 config");
    assert_eq!(cfg.version, 2);
}

#[test]
fn smoke_binary_uses_windows_gui_subsystem() {
    const IMAGE_SUBSYSTEM_WINDOWS_GUI: u16 = 2;
    const PE32_MAGIC: u16 = 0x010B;
    const PE32_PLUS_MAGIC: u16 = 0x020B;
    const DOS_E_LFANEW_OFFSET: usize = 0x3C;
    const PE_SIGNATURE_LEN: usize = 4;
    const COFF_HEADER_LEN: usize = 20;
    const OPTIONAL_HEADER_SUBSYSTEM_OFFSET: usize = 68;

    let bin_path =
        resolve_audex_bin_path().unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_audex")));
    let bytes = fs::read(&bin_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", bin_path.display()));

    assert!(
        bytes.len() >= DOS_E_LFANEW_OFFSET + 4 && &bytes[0..2] == b"MZ",
        "{} is not a valid PE binary (missing MZ DOS header)",
        bin_path.display()
    );

    let e_lfanew = u32::from_le_bytes(
        bytes[DOS_E_LFANEW_OFFSET..DOS_E_LFANEW_OFFSET + 4]
            .try_into()
            .expect("DOS e_lfanew slice"),
    );
    let pe_offset = usize::try_from(e_lfanew).expect("e_lfanew fits in usize");
    let opt_offset = pe_offset
        .checked_add(PE_SIGNATURE_LEN + COFF_HEADER_LEN)
        .expect("PE optional header offset overflow");
    let subsystem_offset = opt_offset
        .checked_add(OPTIONAL_HEADER_SUBSYSTEM_OFFSET)
        .expect("PE subsystem offset overflow");

    assert!(
        subsystem_offset
            .checked_add(2)
            .is_some_and(|end| end <= bytes.len()),
        "{} is truncated before PE Optional Header Subsystem field",
        bin_path.display()
    );
    assert_eq!(
        &bytes[pe_offset..pe_offset + PE_SIGNATURE_LEN],
        b"PE\0\0",
        "{} is missing PE\\0\\0 signature at offset {pe_offset:#x}",
        bin_path.display()
    );

    let opt_magic = u16::from_le_bytes(
        bytes[opt_offset..opt_offset + 2]
            .try_into()
            .expect("PE optional header magic slice"),
    );
    assert!(
        matches!(opt_magic, PE32_MAGIC | PE32_PLUS_MAGIC),
        "unexpected PE optional header magic {opt_magic:#06x} in {}",
        bin_path.display()
    );

    let subsystem = u16::from_le_bytes(
        bytes[subsystem_offset..subsystem_offset + 2]
            .try_into()
            .expect("PE subsystem slice"),
    );
    assert_eq!(
        subsystem,
        IMAGE_SUBSYSTEM_WINDOWS_GUI,
        "expected {} to use Windows GUI subsystem ({IMAGE_SUBSYSTEM_WINDOWS_GUI}, IMAGE_SUBSYSTEM_WINDOWS_GUI), got subsystem {subsystem}",
        bin_path.display()
    );
}

#[test]
fn inference_worker_flag_round_trips_binary_ipc_and_exits_cleanly() {
    let mut child = audex_std_cmd()
        .arg("--inference-worker")
        .env(ENV_SYNTHETIC_WORKER, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn audex --inference-worker");

    let mut stdin = child.stdin.take().expect("worker stdin");
    let mut stdout = child.stdout.take().expect("worker stdout");

    write_request(
        &mut stdin,
        &WorkerRequest::Init(WorkerInitConfig {
            profile_id: "streaming-bilingual-zh-en".to_owned(),
            model_dir: PathBuf::from("C:/Models/streaming-bilingual-zh-en"),
            execution_provider: ExecutionProvider::Auto,
            enable_remote_diarization: true,
            enable_overlap_separation: false,
            diarization_dir: Some(PathBuf::from("C:/Models/remote-diarization-pack")),
            separation_dir: None,
        }),
    )
    .expect("write Init frame");

    let samples: Vec<f32> = (0..1_600)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32 / 16_000.0;
            0.25 * (2.0 * PI * 440.0 * t).sin()
        })
        .collect();
    write_audio_chunk(
        &mut stdin,
        &IpcAudioChunk {
            source: AudioSource::Me,
            timestamp_ms: 100,
            samples,
        },
    )
    .expect("write PCM audio chunk");
    write_request(&mut stdin, &WorkerRequest::FlushSession).expect("write FlushSession");
    write_request(&mut stdin, &WorkerRequest::Shutdown).expect("write Shutdown");
    drop(stdin);

    let mut responses = Vec::new();
    while let Some(resp) = read_worker_response(&mut stdout).expect("read WorkerResponse") {
        responses.push(resp);
    }

    let status = child.wait().expect("wait for worker exit");
    assert_eq!(status.code(), Some(0), "expected clean exit code 0");

    assert!(
        matches!(
            responses.first(),
            Some(WorkerResponse::Ready {
                profile_id,
                active_ep: ExecutionProvider::Cpu,
                ..
            }) if profile_id == "streaming-bilingual-zh-en"
        ),
        "expected Ready as first response, got: {responses:?}"
    );
    assert!(
        responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::Me,
                ..
            }
        )),
        "expected Final utterance response, got: {responses:?}"
    );
    assert_eq!(
        responses.last(),
        Some(&WorkerResponse::ShutdownAck),
        "expected ShutdownAck as final response, got: {responses:?}"
    );
}

#[test]
fn rejects_conflicting_action_flags_and_invalid_dir_arguments() {
    for args in [
        vec!["--smoke", "--migrate"],
        vec!["--version", "--smoke"],
        vec!["--inference-worker", "--smoke"],
        vec!["--unknown-flag"],
        vec!["--config-dir"],
        vec!["--config-dir", ""],
        vec!["--config-dir", "   "],
        vec!["--config-dir", "--smoke"],
        vec!["--cache-dir"],
        vec!["--cache-dir", ""],
        vec!["--cache-dir", " \t "],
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
