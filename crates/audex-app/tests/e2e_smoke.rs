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
use audex_core::hardware::{CUDA_RUNTIME_MANIFEST_FILE_NAME, InstalledCudaRuntimeManifest};
use audex_core::migrations::SCHEMA_STATE_FILE_NAME;
use audex_core::ports::{AudioSource, SpeakerLabel};
use audex_inference::ENV_SYNTHETIC_WORKER;
use audex_inference::ipc::{
    IpcAudioChunk, WorkerInitConfig, WorkerRequest, WorkerResponse, read_worker_response,
    write_audio_chunk, write_request,
};
use audex_ui::PNG_MAGIC;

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

fn contains_raw_audio_files(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if contains_raw_audio_files(&path) {
                return true;
            }
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str())
            && matches!(ext.to_ascii_lowercase().as_str(), "wav" | "pcm" | "raw")
        {
            return true;
        }
    }
    false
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
    assert!(
        !contains_raw_audio_files(temp.path()),
        "audex --smoke must never write raw audio files to disk"
    );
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

fn run_synthetic_worker_ipc_roundtrip(
    enable_remote_diarization: bool,
    diarization_dir: Option<PathBuf>,
) -> Vec<WorkerResponse> {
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
            enable_remote_diarization,
            enable_overlap_separation: false,
            diarization_dir,
            separation_dir: None,
            runtimes_dir: None,
        }),
    )
    .expect("write Init frame");

    let tone = |freq_hz: f32| -> Vec<f32> {
        (0..1_600)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                0.25 * (2.0 * PI * freq_hz * t).sin()
            })
            .collect()
    };
    write_audio_chunk(
        &mut stdin,
        &IpcAudioChunk {
            source: AudioSource::Mic,
            timestamp_ms: 100,
            vad_probability: 0.90,
            vad_speech: true,
            samples: tone(440.0),
        },
    )
    .expect("write Mic PCM audio chunk");
    write_audio_chunk(
        &mut stdin,
        &IpcAudioChunk {
            source: AudioSource::System,
            timestamp_ms: 200,
            vad_probability: 0.90,
            vad_speech: true,
            samples: tone(520.0),
        },
    )
    .expect("write System PCM audio chunk");
    write_request(&mut stdin, &WorkerRequest::FlushSession).expect("write FlushSession");
    write_request(&mut stdin, &WorkerRequest::Shutdown).expect("write Shutdown");
    drop(stdin);

    let mut responses = Vec::new();
    while let Some(resp) = read_worker_response(&mut stdout).expect("read WorkerResponse") {
        responses.push(resp);
    }

    let status = child.wait().expect("wait for worker exit");
    assert_eq!(status.code(), Some(0), "expected clean exit code 0");
    responses
}

#[test]
fn inference_worker_flag_round_trips_binary_ipc_and_exits_cleanly() {
    let responses = run_synthetic_worker_ipc_roundtrip(
        true,
        Some(PathBuf::from("C:/Models/remote-diarization-pack")),
    );

    assert!(
        matches!(
            responses.first(),
            Some(WorkerResponse::Ready {
                profile_id,
                active_ep: ExecutionProvider::Cpu,
                diarization_active: true,
                ..
            }) if profile_id == "streaming-bilingual-zh-en"
        ),
        "expected Ready with diarization_active=true as first response, got: {responses:?}"
    );
    assert!(
        responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Speaker(1),
                ..
            }
        )),
        "expected Final Mic utterance with neutral Speaker(1) label, got: {responses:?}"
    );
    assert!(
        responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::Speaker(2),
                ..
            }
        )),
        "expected Final System utterance with neutral Speaker(2) label, got: {responses:?}"
    );
    assert_eq!(
        responses.last(),
        Some(&WorkerResponse::ShutdownAck),
        "expected ShutdownAck as final response, got: {responses:?}"
    );
}

#[test]
fn inference_worker_flag_uses_neutral_channel_labels_when_diarization_disabled() {
    let responses = run_synthetic_worker_ipc_roundtrip(false, None);

    assert!(
        matches!(
            responses.first(),
            Some(WorkerResponse::Ready {
                profile_id,
                active_ep: ExecutionProvider::Cpu,
                diarization_active: false,
                ..
            }) if profile_id == "streaming-bilingual-zh-en"
        ),
        "expected Ready with diarization_active=false, got: {responses:?}"
    );
    assert!(
        responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                ..
            }
        )),
        "expected Final Mic utterance with neutral SpeakerLabel::Mic, got: {responses:?}"
    );
    assert!(
        responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::System,
                ..
            }
        )),
        "expected Final System utterance with neutral SpeakerLabel::System, got: {responses:?}"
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

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("audex-app manifest must reside under workspace/crates/audex-app")
        .to_path_buf()
}

fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("u16 little-endian slice"),
    )
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("u32 little-endian slice"),
    )
}

fn read_i32_le(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("i32 little-endian slice"),
    )
}

fn read_u32_be(bytes: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("u32 big-endian slice"),
    )
}

#[test]
fn installer_app_icon_has_all_required_resolutions_and_valid_frames() {
    const EXPECTED_SIZES: [u32; 6] = [16, 24, 32, 48, 64, 256];
    const ICONDIR_LEN: usize = 6;
    const ICONDIRENTRY_LEN: usize = 16;
    const BITMAPINFOHEADER_LEN: usize = 40;

    let icon_path = workspace_root().join("installer/assets/audex.ico");
    let bytes = fs::read(&icon_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", icon_path.display()));
    assert!(
        bytes.len() >= ICONDIR_LEN,
        "{} is too short for ICO header",
        icon_path.display()
    );

    let reserved = read_u16_le(&bytes, 0);
    let icon_type = read_u16_le(&bytes, 2);
    let frame_count = usize::from(read_u16_le(&bytes, 4));
    assert_eq!(reserved, 0, "ICO reserved field must be 0");
    assert_eq!(icon_type, 1, "ICO type field must be 1 (icon)");
    assert_eq!(
        frame_count,
        EXPECTED_SIZES.len(),
        "ICO must contain exactly {} resolutions",
        EXPECTED_SIZES.len()
    );

    let directory_end = ICONDIR_LEN + frame_count * ICONDIRENTRY_LEN;
    assert!(
        bytes.len() >= directory_end,
        "{} is truncated before end of ICONDIRENTRY table",
        icon_path.display()
    );

    let mut resolutions = Vec::with_capacity(frame_count);
    for idx in 0..frame_count {
        let entry = ICONDIR_LEN + idx * ICONDIRENTRY_LEN;
        let width = if bytes[entry] == 0 {
            256_u32
        } else {
            u32::from(bytes[entry])
        };
        let height = if bytes[entry + 1] == 0 {
            256_u32
        } else {
            u32::from(bytes[entry + 1])
        };
        let planes = read_u16_le(&bytes, entry + 4);
        let bit_count = read_u16_le(&bytes, entry + 6);
        let payload_len = usize::try_from(read_u32_le(&bytes, entry + 8)).expect("payload len");
        let payload_offset =
            usize::try_from(read_u32_le(&bytes, entry + 12)).expect("payload offset");

        assert_eq!(width, height, "icon frame {idx} must be square");
        assert_eq!(planes, 1, "icon frame {width}px must declare 1 plane");
        assert_eq!(bit_count, 32, "icon frame {width}px must be 32bpp");
        assert!(payload_len > 0, "icon frame {width}px must be non-empty");
        assert!(
            payload_offset >= directory_end,
            "icon frame {width}px offset {payload_offset} overlaps directory"
        );
        let payload_end = payload_offset
            .checked_add(payload_len)
            .expect("icon frame end overflow");
        assert!(
            payload_end <= bytes.len(),
            "icon frame {width}px exceeds file length ({payload_end} > {})",
            bytes.len()
        );

        let payload = &bytes[payload_offset..payload_end];
        if width == 256 {
            assert!(
                payload.len() >= 24 && payload.starts_with(&PNG_MAGIC),
                "256px icon frame must be PNG-compressed"
            );
            assert_eq!(&payload[12..16], b"IHDR", "256px PNG must begin with IHDR");
            assert_eq!(read_u32_be(payload, 16), 256, "256px PNG width mismatch");
            assert_eq!(read_u32_be(payload, 20), 256, "256px PNG height mismatch");
        } else {
            assert!(
                payload.len() >= BITMAPINFOHEADER_LEN,
                "{width}px DIB frame is truncated before BITMAPINFOHEADER"
            );
            let bi_size = read_u32_le(payload, 0);
            let bi_width = read_i32_le(payload, 4);
            let bi_height = read_i32_le(payload, 8);
            let bi_planes = read_u16_le(payload, 12);
            let bi_bit_count = read_u16_le(payload, 14);
            let bi_compression = read_u32_le(payload, 16);
            let dim_i32 = i32::try_from(width).expect("icon dim fits i32");
            assert_eq!(bi_size, 40, "{width}px DIB biSize must be 40");
            assert_eq!(bi_width, dim_i32, "{width}px DIB biWidth mismatch");
            assert_eq!(
                bi_height,
                dim_i32 * 2,
                "{width}px DIB biHeight must be width * 2 (XOR + AND mask)"
            );
            assert_eq!(bi_planes, 1, "{width}px DIB biPlanes must be 1");
            assert_eq!(bi_bit_count, 32, "{width}px DIB biBitCount must be 32");
            assert_eq!(
                bi_compression, 0,
                "{width}px DIB must be uncompressed BI_RGB"
            );

            let dim_usize = usize::try_from(width).expect("icon dim fits usize");
            let xor_bytes = dim_usize * dim_usize * 4;
            let and_stride = dim_usize.div_ceil(32) * 4;
            let expected_min = BITMAPINFOHEADER_LEN + xor_bytes + and_stride * dim_usize;
            assert!(
                payload.len() >= expected_min,
                "{width}px DIB payload too short: {} < {expected_min}",
                payload.len()
            );
        }

        resolutions.push(width);
    }

    assert_eq!(
        resolutions, EXPECTED_SIZES,
        "installer/assets/audex.ico must contain exactly the 6 required Windows resolutions"
    );
}

#[cfg(windows)]
mod win32_pe_resources {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::Storage::FileSystem::{
        GetFileVersionInfoSizeW, GetFileVersionInfoW, VS_FIXEDFILEINFO, VerQueryValueW,
    };
    use windows::Win32::System::LibraryLoader::{
        EnumResourceNamesW, FindResourceW, LOAD_LIBRARY_AS_DATAFILE, LoadLibraryExW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{RT_GROUP_ICON, RT_ICON};
    use windows::core::{BOOL, PCWSTR};

    struct LoadedDatafile(HMODULE);

    impl Drop for LoadedDatafile {
        fn drop(&mut self) {
            // SAFETY: `self.0` was successfully returned by `LoadLibraryExW` and is freed once here.
            let _ = unsafe { FreeLibrary(self.0) };
        }
    }

    struct EnumCounter {
        count: usize,
        find_failures: usize,
    }

    unsafe extern "system" fn count_resource_names(
        hmodule: HMODULE,
        lptype: PCWSTR,
        lpname: PCWSTR,
        lparam: isize,
    ) -> BOOL {
        // SAFETY: `lparam` is a valid `&mut EnumCounter` pointer passed by `count_resources`
        // for the synchronous duration of `EnumResourceNamesW`, and `hmodule`/`lptype`/`lpname`
        // are provided directly by Windows during enumeration.
        unsafe {
            let counter = &mut *(lparam as *mut EnumCounter);
            counter.count += 1;
            let found = FindResourceW(Some(hmodule), lpname, lptype);
            if found.is_invalid() {
                counter.find_failures += 1;
            }
        }
        BOOL(1)
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn path_to_wide_null(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    fn count_resources(hmodule: HMODULE, res_type: PCWSTR) -> usize {
        let mut counter = EnumCounter {
            count: 0,
            find_failures: 0,
        };
        // SAFETY: `hmodule` is a live datafile module handle, `count_resource_names` matches
        // `ENUMRESNAMEPROCW`, and `&raw mut counter` remains valid until `EnumResourceNamesW` returns.
        let _ = unsafe {
            EnumResourceNamesW(
                Some(hmodule),
                res_type,
                Some(count_resource_names),
                (&raw mut counter) as isize,
            )
        };
        assert_eq!(
            counter.find_failures, 0,
            "FindResourceW failed for one or more enumerated PE resources"
        );
        counter.count
    }

    fn version_block_bytes(version_block: &[u32]) -> Vec<u8> {
        version_block
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect()
    }

    fn query_version_bytes(version_block: &[u32], sub_block: &str, elem_size: usize) -> Vec<u8> {
        let wide_sub_block = to_wide_null(sub_block);
        let mut value_ptr: *mut c_void = std::ptr::null_mut();
        let mut value_len: u32 = 0;

        // SAFETY: `version_block` holds the buffer populated by `GetFileVersionInfoW`,
        // `wide_sub_block` is NUL-terminated UTF-16, and out-pointers are valid stack locations.
        let ok = unsafe {
            VerQueryValueW(
                version_block.as_ptr().cast(),
                PCWSTR(wide_sub_block.as_ptr()),
                &raw mut value_ptr,
                &raw mut value_len,
            )
        };
        assert!(
            ok.as_bool() && !value_ptr.is_null(),
            "VerQueryValueW failed for VERSIONINFO sub-block '{sub_block}'"
        );

        let base_addr = version_block.as_ptr() as usize;
        let value_addr = value_ptr as usize;
        let byte_len = usize::try_from(value_len)
            .expect("VerQueryValueW length fits usize")
            .checked_mul(elem_size)
            .expect("VerQueryValueW byte length overflow");
        let total_bytes = std::mem::size_of_val(version_block);
        let offset = value_addr
            .checked_sub(base_addr)
            .expect("VerQueryValueW pointer preceded version_block");
        let end = offset
            .checked_add(byte_len)
            .expect("VerQueryValueW slice end overflow");
        assert!(
            end <= total_bytes,
            "VerQueryValueW slice {offset}..{end} exceeded version_block ({total_bytes} bytes)"
        );
        let all_bytes = version_block_bytes(version_block);
        all_bytes[offset..end].to_vec()
    }

    fn query_version_string(version_block: &[u32], lang_cp: &str, key: &str) -> String {
        let sub_block = format!("\\StringFileInfo\\{lang_cp}\\{key}");
        let bytes = query_version_bytes(version_block, &sub_block, std::mem::size_of::<u16>());
        let (chunks, remainder) = bytes.as_chunks::<2>();
        assert!(
            !chunks.is_empty() && remainder.is_empty(),
            "invalid StringFileInfo entry {lang_cp}\\{key} (byte length {})",
            bytes.len()
        );

        let units: Vec<u16> = chunks
            .iter()
            .map(|&chunk| u16::from_ne_bytes(chunk))
            .collect();
        let trimmed = match units.iter().position(|&c| c == 0) {
            Some(nul) => &units[..nul],
            None => &units,
        };
        String::from_utf16(trimmed).expect("StringFileInfo value must be valid UTF-16")
    }

    fn read_version_block(wide_path: &[u16]) -> Vec<u32> {
        let mut handle: u32 = 0;
        // SAFETY: `wide_path` is a NUL-terminated UTF-16 path and `handle` is a valid out-pointer.
        let size =
            unsafe { GetFileVersionInfoSizeW(PCWSTR(wide_path.as_ptr()), Some(&raw mut handle)) };
        assert!(
            size > 0,
            "GetFileVersionInfoSizeW returned 0; binary is missing VERSIONINFO resource"
        );

        let size_usize = usize::try_from(size).expect("version info size fits usize");
        let mut buffer = vec![0_u32; size_usize.div_ceil(4)];
        // SAFETY: `buffer` has at least `size` writable bytes and `wide_path` is NUL-terminated UTF-16.
        unsafe {
            GetFileVersionInfoW(
                PCWSTR(wide_path.as_ptr()),
                None,
                size,
                buffer.as_mut_ptr().cast(),
            )
        }
        .expect("GetFileVersionInfoW failed");
        buffer
    }

    fn read_u32_ne(bytes: &[u8], offset: usize) -> u32 {
        let slice = bytes
            .get(offset..offset + 4)
            .expect("VS_FIXEDFILEINFO field within bounds");
        u32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]])
    }

    fn verify_fixed_file_info(version_block: &[u32], pkg_version: &str) {
        const VS_FFI_SIGNATURE: u32 = 0xFEEF_04BD;
        const OFF_SIGNATURE: usize = std::mem::offset_of!(VS_FIXEDFILEINFO, dwSignature);
        const OFF_FILE_VER_MS: usize = std::mem::offset_of!(VS_FIXEDFILEINFO, dwFileVersionMS);
        const OFF_FILE_VER_LS: usize = std::mem::offset_of!(VS_FIXEDFILEINFO, dwFileVersionLS);
        const OFF_PROD_VER_MS: usize = std::mem::offset_of!(VS_FIXEDFILEINFO, dwProductVersionMS);
        const OFF_PROD_VER_LS: usize = std::mem::offset_of!(VS_FIXEDFILEINFO, dwProductVersionLS);

        let bytes = query_version_bytes(version_block, "\\", 1);
        assert!(
            bytes.len() >= std::mem::size_of::<VS_FIXEDFILEINFO>(),
            "VS_FIXEDFILEINFO size {} is smaller than expected",
            bytes.len()
        );

        let signature = read_u32_ne(&bytes, OFF_SIGNATURE);
        assert_eq!(
            signature, VS_FFI_SIGNATURE,
            "unexpected VS_FIXEDFILEINFO signature"
        );

        let parts: Vec<u32> = pkg_version
            .split(['.', '-', '+'])
            .take(3)
            .map(|p| p.parse::<u32>().expect("numeric semver component"))
            .collect();
        assert_eq!(
            parts.len(),
            3,
            "expected major.minor.patch in {pkg_version}"
        );
        let (major, minor, patch) = (parts[0], parts[1], parts[2]);

        let file_version_high = read_u32_ne(&bytes, OFF_FILE_VER_MS);
        let file_version_low = read_u32_ne(&bytes, OFF_FILE_VER_LS);
        let product_version_high = read_u32_ne(&bytes, OFF_PROD_VER_MS);
        let product_version_low = read_u32_ne(&bytes, OFF_PROD_VER_LS);

        assert_eq!(file_version_high >> 16, major, "FileVersion major");
        assert_eq!(file_version_high & 0xFFFF, minor, "FileVersion minor");
        assert_eq!(file_version_low >> 16, patch, "FileVersion patch");
        assert_eq!(product_version_high >> 16, major, "ProductVersion major");
        assert_eq!(product_version_high & 0xFFFF, minor, "ProductVersion minor");
        assert_eq!(product_version_low >> 16, patch, "ProductVersion patch");
    }

    fn read_translation_code(version_block: &[u32]) -> String {
        let bytes = query_version_bytes(version_block, "\\VarFileInfo\\Translation", 1);
        assert!(
            bytes.len() >= 4,
            "VERSIONINFO is missing VarFileInfo\\Translation"
        );

        let lang = u16::from_ne_bytes([bytes[0], bytes[1]]);
        let codepage = u16::from_ne_bytes([bytes[2], bytes[3]]);
        format!("{lang:04x}{codepage:04x}")
    }

    pub fn assert_binary_embeds_icon_and_version_metadata(bin_path: &Path) {
        let wide_path = path_to_wide_null(bin_path);

        // SAFETY: `wide_path` is a NUL-terminated UTF-16 path; `LOAD_LIBRARY_AS_DATAFILE` maps the PE
        // read-only for resource inspection without executing DllMain or resolving imports.
        let hmodule =
            unsafe { LoadLibraryExW(PCWSTR(wide_path.as_ptr()), None, LOAD_LIBRARY_AS_DATAFILE) }
                .unwrap_or_else(|err| {
                    panic!(
                        "LoadLibraryExW(LOAD_LIBRARY_AS_DATAFILE) failed for {}: {err}",
                        bin_path.display()
                    )
                });
        let module = LoadedDatafile(hmodule);

        let group_icon_count = count_resources(module.0, RT_GROUP_ICON);
        assert!(
            group_icon_count >= 1,
            "expected at least 1 RT_GROUP_ICON resource in {}, found {group_icon_count}",
            bin_path.display()
        );

        let icon_frame_count = count_resources(module.0, RT_ICON);
        assert!(
            icon_frame_count >= 6,
            "expected at least 6 RT_ICON frames (16..256px) in {}, found {icon_frame_count}",
            bin_path.display()
        );
        drop(module);

        let version_block = read_version_block(&wide_path);
        let expected_version = env!("CARGO_PKG_VERSION");
        verify_fixed_file_info(&version_block, expected_version);

        let lang_cp = read_translation_code(&version_block);
        let expected_fields = [
            ("ProductName", "Audex"),
            (
                "FileDescription",
                "Real-time local Windows audio transcription",
            ),
            ("OriginalFilename", "audex.exe"),
            ("InternalName", "audex"),
            ("FileVersion", expected_version),
            ("ProductVersion", expected_version),
        ];
        for (key, expected) in expected_fields {
            let actual = query_version_string(&version_block, &lang_cp, key);
            assert_eq!(
                actual,
                expected,
                "VERSIONINFO StringFileInfo {key} mismatch in {}",
                bin_path.display()
            );
        }
    }
}

#[test]
#[cfg(windows)]
fn smoke_binary_embeds_icon_and_version_metadata() {
    let bin_path =
        resolve_audex_bin_path().unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_audex")));
    win32_pe_resources::assert_binary_embeds_icon_and_version_metadata(&bin_path);
}

#[test]
fn smoke_with_custom_dirs_exits_cleanly_with_zero_cuda_auto_download() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let cache_dir = temp.path().join("models");
    let runtimes_dir = temp.path().join("runtimes");

    let output = audex_cmd()
        .args(["--smoke", "--config-dir"])
        .arg(&config_dir)
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--runtimes-dir")
        .arg(&runtimes_dir)
        .output()
        .expect("run audex --smoke with custom dirs");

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
    assert!(
        !runtimes_dir.join("cuda").exists(),
        "--smoke must never create or auto-download files under <runtimes_dir>/cuda"
    );
    assert!(
        !runtimes_dir.exists()
            || fs::read_dir(&runtimes_dir)
                .expect("read runtimes_dir")
                .next()
                .is_none(),
        "--smoke must leave <runtimes_dir> completely empty (zero auto-downloads)"
    );
    assert!(
        !contains_raw_audio_files(temp.path()),
        "audex --smoke must never write raw audio files to disk"
    );
}

#[test]
fn rebuild_cache_resets_models_while_preserving_cuda_runtime_pack() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let cache_dir = temp.path().join("models");
    let runtimes_dir = temp.path().join("runtimes");
    let cuda_dir = runtimes_dir.join("cuda");

    fs::create_dir_all(cache_dir.join("streaming-en")).expect("create model dir");
    fs::write(cache_dir.join(CACHE_MARKER_FILE), b"cache_version = 1\n").expect("write marker");
    let stale_model = cache_dir.join("streaming-en").join("encoder.int8.onnx");
    fs::write(&stale_model, b"stale-model-bytes").expect("write stale model");

    fs::create_dir_all(&cuda_dir).expect("create cuda runtime dir");
    let manifest_json = InstalledCudaRuntimeManifest::pinned()
        .to_json_pretty()
        .expect("serialize pinned cuda manifest");
    let manifest_path = cuda_dir.join(CUDA_RUNTIME_MANIFEST_FILE_NAME);
    let sentinel_dll = cuda_dir.join("onnxruntime.dll");
    let sentinel_bytes = b"sentinel-isolated-cuda-ort-1.24.4";
    fs::write(&manifest_path, &manifest_json).expect("write cuda manifest");
    fs::write(&sentinel_dll, sentinel_bytes).expect("write cuda sentinel dll");

    let output = audex_cmd()
        .args(["--rebuild-cache", "--config-dir"])
        .arg(&config_dir)
        .arg("--cache-dir")
        .arg(&cache_dir)
        .arg("--runtimes-dir")
        .arg(&runtimes_dir)
        .output()
        .expect("run audex --rebuild-cache with custom dirs");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !stale_model.exists(),
        "--rebuild-cache must remove stale files in <cache_dir>"
    );
    assert!(cache_dir.join(CACHE_MARKER_FILE).exists());

    // Isolated CUDA runtime pack under <runtimes_dir>/cuda must stay 100% untouched.
    assert_eq!(
        fs::read_to_string(&manifest_path).expect("read preserved cuda manifest"),
        manifest_json
    );
    assert_eq!(
        fs::read(&sentinel_dll).expect("read preserved cuda sentinel dll"),
        sentinel_bytes
    );
}

#[test]
fn smoke_rejects_unsafe_runtimes_dir_paths() {
    for args in [
        vec!["--smoke", "--runtimes-dir", r"\\server\share\cuda"],
        vec!["--smoke", "--runtimes-dir", r"\\.\PhysicalDrive0"],
        vec!["--smoke", "--runtimes-dir", r"C:\Audex\..\runtimes"],
        vec!["--smoke", "--runtimes-dir"],
        vec!["--smoke", "--runtimes-dir", ""],
        vec!["--smoke", "--runtimes-dir", "   "],
    ] {
        let output = audex_cmd()
            .args(&args)
            .output()
            .expect("run audex --smoke with unsafe --runtimes-dir");
        assert!(
            !output.status.success(),
            "expected non-zero exit for unsafe --runtimes-dir args {args:?}, got success"
        );
    }
}
