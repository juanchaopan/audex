//! Native Win32 DXGI GPU probing and isolated on-demand CUDA runtime pack installer,
//! dual-layout offline importer, and uninstaller.
//!
//! Network access lives exclusively in explicit user-initiated [`CudaRuntimeInstaller::install`]
//! calls routed through [`crate::downloader::ModelDownloader`]'s shared `ureq` + `rustls`
//! (`ring`) + `rustls-platform-verifier` + Windows/environment proxy stack. No automatic
//! downloads ever occur here, and zero writes ever touch `models/`, system `PATH`, or
//! `C:\Program Files\Audex\`.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use audex_core::hardware::{
    CUDA_RUNTIME_ARCHIVES, CUDA_RUNTIME_DLLS, CUDA_RUNTIME_MANIFEST_FILE_NAME,
    CUDA_RUNTIME_PACK_VERSION, CudaRuntimeArchiveSpec, CudaRuntimeDllSpec, CudaRuntimeState,
    GpuAdapterInfo, GpuVendor, HardwareProbeResult, InstalledCudaDllRecord,
    InstalledCudaRuntimeManifest, parse_safe_zip_entry_basename, validate_cuda_offline_source_dir,
    validate_cuda_runtime_dir,
};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::{debug, warn};
use zip::ZipArchive;

use crate::downloader::{
    DownloadError, ModelDownloader, encode_hex_lower, is_regular_non_symlink_dir,
    is_regular_non_symlink_file, is_symlink_or_reparse_point, starts_with_https,
    stream_reader_to_part, validate_expected_sha256, validate_relative_filename,
};

const CUDA_DIR_NAME: &str = "cuda";
const STAGING_DIR_PREFIX: &str = ".staging-cuda-";
const BACKUP_DIR_PREFIX: &str = ".backup-cuda-";
const NVCUDA_DLL_NAME: &str = "nvcuda.dll";
const DIRECTML_DLL_NAME: &str = "DirectML.dll";
const STREAM_VERIFY_BUFFER_BYTES: usize = 64 * 1024;
const DXGI_ADAPTER_FLAG_REMOTE_BIT: u32 = 1;
const DXGI_ADAPTER_FLAG_SOFTWARE_BIT: u32 = 2;
const MICROSOFT_VENDOR_ID: u32 = 0x1414;
const BASIC_RENDER_DRIVER_DEVICE_ID: u32 = 0x008C;

static STAGING_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Progress snapshot emitted while installing or offline-importing the CUDA runtime pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaInstallProgress {
    /// Human-readable active stage description.
    pub stage: String,
    /// 1-based index of the archive (or DLL during extracted-folder import) being processed.
    pub archive_index: usize,
    /// Total number of archives (or DLLs during extracted-folder import).
    pub archive_count: usize,
    /// Cumulative bytes processed/downloaded across the operation so far.
    pub bytes_downloaded: u64,
    /// Total expected bytes across the operation when known.
    pub total_bytes: Option<u64>,
}

/// Errors returned while inspecting, installing, offline-importing, or deleting the isolated
/// CUDA runtime pack.
#[derive(Debug, Error)]
pub enum CudaRuntimeError {
    /// User cancelled an in-progress install or offline import.
    #[error("CUDA runtime installation was cancelled.")]
    Cancelled,
    /// Non-HTTPS or unsafe archive download URL was rejected.
    #[error("Only HTTPS URLs are allowed for CUDA runtime downloads (got '{url}').")]
    UnsafeUrl { url: String },
    /// Target runtimes directory or offline source folder failed path safety validation.
    #[error("Unsafe CUDA runtime path: {reason}")]
    UnsafePath { reason: String },
    /// TLS handshake or Windows certificate store error during download.
    #[error("CUDA runtime download TLS error: {message}")]
    Tls { message: String },
    /// Proxy configuration, tunnel, or authentication error during download.
    #[error("CUDA runtime download proxy error: {message}")]
    Proxy { message: String },
    /// HTTP transport or non-success status code error during download.
    #[error("CUDA runtime download HTTP error: {0}")]
    Http(String),
    /// Archive or extracted DLL failed SHA-256 checksum verification.
    #[error("SHA-256 mismatch for '{file}': expected {expected}, got {actual}.")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    /// Archive or extracted DLL byte length did not match its pinned specification.
    #[error(
        "Size mismatch for '{file}': expected {expected_bytes} bytes, got {actual_bytes} bytes."
    )]
    SizeMismatch {
        file: String,
        expected_bytes: u64,
        actual_bytes: u64,
    },
    /// Archive contained a zip-slip traversal path, symlink, or duplicate allowlisted DLL entry.
    #[error("Unsafe ZIP archive entry rejected: '{entry}'.")]
    UnsafeArchiveEntry { entry: String },
    /// A required DLL was missing from its expected archive or after extraction.
    #[error("Required CUDA runtime DLL '{file}' was missing from archive '{archive}'.")]
    MissingArchiveDll { archive: String, file: String },
    /// Selected offline folder did not contain a complete set of required DLLs or archives.
    #[error("Missing required CUDA runtime file '{file}' in offline folder '{}'.", source_dir.display())]
    MissingOfflineFile { file: String, source_dir: PathBuf },
    /// Manifest validation or serialization failed.
    #[error("Invalid CUDA runtime manifest: {0}")]
    Manifest(String),
    /// Failed to open or read a ZIP archive.
    #[error("Failed to read CUDA runtime archive: {0}")]
    Zip(#[from] zip::result::ZipError),
    /// Local filesystem I/O error.
    #[error("CUDA runtime I/O error at '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Pinned (or synthetic test) specification of archives and allowlisted DLLs comprising
/// the isolated CUDA runtime pack.
#[derive(Debug, Clone, Copy)]
pub struct CudaRuntimePackSpec<'a> {
    /// Pack version identifier written to `manifest.json`.
    pub version: &'a str,
    /// Official archives to download or import.
    pub archives: &'a [CudaRuntimeArchiveSpec],
    /// Allowlisted DLLs extracted from [`Self::archives`].
    pub dlls: &'a [CudaRuntimeDllSpec],
}

impl CudaRuntimePackSpec<'static> {
    /// Returns the production pinned specification (`ORT 1.24.4 + CUDA 12.8 + cuDNN 9.10`,
    /// 5 archives, 14 allowlisted DLLs).
    pub const fn pinned() -> Self {
        Self {
            version: CUDA_RUNTIME_PACK_VERSION,
            archives: CUDA_RUNTIME_ARCHIVES,
            dlls: CUDA_RUNTIME_DLLS,
        }
    }
}

impl<'a> CudaRuntimePackSpec<'a> {
    /// Returns `true` when this spec matches the production pinned constants in `audex-core`.
    pub fn is_pinned(&self) -> bool {
        self.version == CUDA_RUNTIME_PACK_VERSION
            && std::ptr::eq(self.archives, CUDA_RUNTIME_ARCHIVES)
            && std::ptr::eq(self.dlls, CUDA_RUNTIME_DLLS)
    }

    /// Total expected archive download size in bytes across [`Self::archives`].
    pub fn total_archive_bytes(&self) -> u64 {
        self.archives
            .iter()
            .fold(0_u64, |acc, archive| acc.saturating_add(archive.size_bytes))
    }

    /// Total expected extracted size in bytes across [`Self::dlls`].
    pub fn total_extracted_bytes(&self) -> u64 {
        self.dlls
            .iter()
            .fold(0_u64, |acc, dll| acc.saturating_add(dll.size_bytes))
    }

    /// Looks up a DLL spec by exact case-insensitive basename.
    pub fn find_dll(&self, file_name: &str) -> Option<&'a CudaRuntimeDllSpec> {
        self.dlls
            .iter()
            .find(|dll| dll.file_name.eq_ignore_ascii_case(file_name))
    }

    /// Returns an iterator over all allowlisted DLLs sourced from `archive_id`.
    pub fn dlls_for_archive(
        &self,
        archive_id: &str,
    ) -> impl Iterator<Item = &'a CudaRuntimeDllSpec> {
        self.dlls
            .iter()
            .filter(move |dll| dll.archive_id == archive_id)
    }
}

/// Returns the isolated CUDA runtime directory (`<runtimes_dir>/cuda`).
pub fn cuda_runtime_dir(runtimes_dir: &Path) -> PathBuf {
    runtimes_dir.join(CUDA_DIR_NAME)
}

/// Opens a ZIP archive reader using the pure-Rust `zip` crate for allowlisted DLL inspection.
pub fn open_runtime_archive<R: Read + Seek>(reader: R) -> Result<ZipArchive<R>, CudaRuntimeError> {
    Ok(ZipArchive::new(reader)?)
}

/// Returns `true` when a DXGI adapter represents a software/WARP, remote, or Microsoft Basic
/// Render Driver adapter that must be excluded from hardware GPU detection.
///
/// Headless Windows VMs, Hyper-V, RDP sessions, and CI runners (such as `windows-2025`) can
/// expose `"Microsoft Basic Render Driver"` (`VendorId == 0x1414`, `DeviceId == 0x008C`) with
/// `DXGI_ADAPTER_FLAG_SOFTWARE` unset, so all four indicators are checked.
pub(crate) fn is_software_or_remote_dxgi_adapter(
    flags: u32,
    vendor_id: u32,
    device_id: u32,
    name: &str,
) -> bool {
    (flags & DXGI_ADAPTER_FLAG_SOFTWARE_BIT) != 0
        || (flags & DXGI_ADAPTER_FLAG_REMOTE_BIT) != 0
        || (vendor_id == MICROSOFT_VENDOR_ID && device_id == BASIC_RENDER_DRIVER_DEVICE_ID)
        || name
            .to_ascii_lowercase()
            .contains("microsoft basic render driver")
}

/// Enumerates local hardware Windows GPU adapters via native Win32 DXGI (`CreateDXGIFactory1` /
/// `EnumAdapters1`), excluding software / WARP / remote adapters such as Microsoft Basic Render
/// Driver.
///
/// Never panics; returns an empty `Vec` on non-Windows platforms or headless environments without
/// DXGI hardware adapters.
#[cfg(windows)]
pub fn enumerate_dxgi_adapters() -> Vec<GpuAdapterInfo> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ERROR_NOT_FOUND, IDXGIFactory1};

    // SAFETY: `CreateDXGIFactory1::<IDXGIFactory1>()` takes no raw pointer arguments and returns
    // an owned COM interface pointer managed by the `windows` crate's reference-counted wrapper.
    let factory = match unsafe { CreateDXGIFactory1::<IDXGIFactory1>() } {
        Ok(factory) => factory,
        Err(err) => {
            warn!(error = %err, "CreateDXGIFactory1 failed while probing local GPU adapters");
            return Vec::new();
        }
    };

    let mut adapters = Vec::new();
    let mut index = 0_u32;

    loop {
        // SAFETY: `factory` is a valid `IDXGIFactory1` COM object and `index` is a valid 0-based
        // adapter enumeration index; DXGI returns `DXGI_ERROR_NOT_FOUND` past the final adapter.
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(err) => {
                if err.code() != DXGI_ERROR_NOT_FOUND {
                    debug!(
                        index,
                        error = %err,
                        "DXGI EnumAdapters1 stopped before DXGI_ERROR_NOT_FOUND"
                    );
                }
                break;
            }
        };

        // SAFETY: `adapter` is a valid `IDXGIAdapter1` returned by `EnumAdapters1`; `GetDesc1`
        // initializes and returns a plain `DXGI_ADAPTER_DESC1` value by value.
        match unsafe { adapter.GetDesc1() } {
            Ok(desc) => {
                let nul_pos = desc
                    .Description
                    .iter()
                    .position(|&ch| ch == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..nul_pos])
                    .trim()
                    .to_owned();
                if !is_software_or_remote_dxgi_adapter(
                    desc.Flags,
                    desc.VendorId,
                    desc.DeviceId,
                    &name,
                ) {
                    let vendor = GpuVendor::from_pci_vendor_id(desc.VendorId);
                    let dedicated_vram_bytes =
                        u64::try_from(desc.DedicatedVideoMemory).unwrap_or(u64::MAX);
                    adapters.push(GpuAdapterInfo {
                        name,
                        vendor,
                        dedicated_vram_bytes,
                    });
                }
            }
            Err(err) => {
                debug!(index, error = %err, "DXGI GetDesc1 failed for adapter");
            }
        }

        let Some(next_index) = index.checked_add(1) else {
            break;
        };
        index = next_index;
    }

    adapters
}

/// Non-Windows fallback returning an empty adapter list.
#[cfg(not(windows))]
pub fn enumerate_dxgi_adapters() -> Vec<GpuAdapterInfo> {
    Vec::new()
}

/// Checks whether the Windows NVIDIA CUDA driver (`nvcuda.dll`) exists in `%SystemRoot%\System32`
/// without loading the DLL or executing `DllMain`.
pub fn detect_nvidia_driver() -> bool {
    let dirs = collect_driver_search_dirs();
    detect_nvidia_driver_in_dirs(&dirs)
}

fn detect_nvidia_driver_in_dirs(dirs: &[PathBuf]) -> bool {
    dirs.iter()
        .any(|dir| is_regular_non_symlink_file(&dir.join(NVCUDA_DLL_NAME)))
}

fn collect_driver_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(sys_root) = env::var_os("SystemRoot").or_else(|| env::var_os("WINDIR")) {
        let sys32 = PathBuf::from(sys_root).join("System32");
        if !sys32.as_os_str().is_empty() {
            dirs.push(sys32);
        }
    }
    dirs
}

/// Returns `true` when at least one hardware GPU adapter is present and `DirectML` runtime
/// support is available (bundled `DirectML.dll` beside `audex.exe`, `DirectML.dll` in `System32`,
/// or `ort::ep::DirectML::is_available()`).
pub fn detect_directml_available(adapters: &[GpuAdapterInfo]) -> bool {
    let dirs = collect_directml_search_dirs();
    detect_directml_available_with(adapters, &dirs, || {
        crate::runtime::is_directml_available().unwrap_or(false)
    })
}

fn detect_directml_available_with(
    adapters: &[GpuAdapterInfo],
    dll_search_dirs: &[PathBuf],
    ort_directml_check: impl FnOnce() -> bool,
) -> bool {
    if adapters.is_empty() {
        return false;
    }

    if dll_search_dirs
        .iter()
        .any(|dir| is_regular_non_symlink_file(&dir.join(DIRECTML_DLL_NAME)))
    {
        return true;
    }

    ort_directml_check()
}

fn collect_directml_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe_path) = env::current_exe()
        && let Some(exe_dir) = exe_path.parent()
    {
        dirs.push(exe_dir.to_path_buf());
    }
    if let Some(sys_root) = env::var_os("SystemRoot").or_else(|| env::var_os("WINDIR")) {
        let sys32 = PathBuf::from(sys_root).join("System32");
        if !dirs.contains(&sys32) {
            dirs.push(sys32);
        }
    }
    dirs
}

enum CudaDirMetadataCheck {
    NotInstalled,
    Ready {
        cuda_dir: PathBuf,
        manifest: InstalledCudaRuntimeManifest,
    },
    Invalid(CudaRuntimeError),
}

fn check_cuda_dir_metadata(
    runtimes_dir: &Path,
    spec: CudaRuntimePackSpec<'_>,
) -> CudaDirMetadataCheck {
    if let Err(err) = validate_runtimes_dir(runtimes_dir) {
        return CudaDirMetadataCheck::Invalid(err);
    }

    match verify_regular_dir_if_exists(
        runtimes_dir,
        "CUDA runtimes root path is not a regular directory.",
    ) {
        Ok(false) => return CudaDirMetadataCheck::NotInstalled,
        Ok(true) => {}
        Err(err) => return CudaDirMetadataCheck::Invalid(err),
    }

    let cuda_dir = cuda_runtime_dir(runtimes_dir);
    match verify_regular_dir_if_exists(&cuda_dir, "CUDA runtime path is not a regular directory.") {
        Ok(false) => return CudaDirMetadataCheck::NotInstalled,
        Ok(true) => {}
        Err(err) => return CudaDirMetadataCheck::Invalid(err),
    }

    let manifest_path = cuda_dir.join(CUDA_RUNTIME_MANIFEST_FILE_NAME);
    if !is_regular_non_symlink_file(&manifest_path) {
        return CudaDirMetadataCheck::Invalid(CudaRuntimeError::Manifest(
            "CUDA runtime pack is incomplete: missing manifest.json.".to_owned(),
        ));
    }

    let manifest = match InstalledCudaRuntimeManifest::load_from_file_with_spec(
        &manifest_path,
        spec.version,
        spec.dlls,
    ) {
        Ok(manifest) => manifest,
        Err(reason) => return CudaDirMetadataCheck::Invalid(CudaRuntimeError::Manifest(reason)),
    };

    if let Err(err) = verify_cuda_dir_entries_and_sizes(&cuda_dir, spec) {
        return CudaDirMetadataCheck::Invalid(err);
    }

    CudaDirMetadataCheck::Ready { cuda_dir, manifest }
}

fn verify_regular_dir_if_exists(dir: &Path, invalid_msg: &str) -> Result<bool, CudaRuntimeError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                return Err(CudaRuntimeError::UnsafePath {
                    reason: invalid_msg.to_owned(),
                });
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(CudaRuntimeError::Io {
            path: dir.to_path_buf(),
            source,
        }),
    }
}

fn verify_cuda_dir_entries_and_sizes(
    cuda_dir: &Path,
    spec: CudaRuntimePackSpec<'_>,
) -> Result<(), CudaRuntimeError> {
    let allowed_names: HashSet<String> = spec
        .dlls
        .iter()
        .map(|dll| dll.file_name.to_ascii_lowercase())
        .chain(std::iter::once(
            CUDA_RUNTIME_MANIFEST_FILE_NAME.to_ascii_lowercase(),
        ))
        .collect();

    let entries = fs::read_dir(cuda_dir).map_err(|source| CudaRuntimeError::Io {
        path: cuda_dir.to_path_buf(),
        source,
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|source| CudaRuntimeError::Io {
            path: cuda_dir.to_path_buf(),
            source,
        })?;
        let entry_path = entry.path();
        let entry_name = entry.file_name();
        let Some(name_str) = entry_name.to_str() else {
            return Err(CudaRuntimeError::UnsafePath {
                reason: "CUDA runtime directory contains an unexpected non-UTF-8 entry.".to_owned(),
            });
        };
        if !allowed_names.contains(&name_str.to_ascii_lowercase()) {
            return Err(CudaRuntimeError::UnsafePath {
                reason: format!(
                    "CUDA runtime directory contains unexpected file or folder '{name_str}'."
                ),
            });
        }
        let meta = fs::symlink_metadata(&entry_path).map_err(|source| CudaRuntimeError::Io {
            path: entry_path,
            source,
        })?;
        if is_symlink_or_reparse_point(&meta) || !meta.is_file() {
            return Err(CudaRuntimeError::UnsafePath {
                reason: format!("CUDA runtime entry '{name_str}' is not a regular file."),
            });
        }
    }

    for dll in spec.dlls {
        let dll_path = cuda_dir.join(dll.file_name);
        match fs::symlink_metadata(&dll_path) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) || !meta.is_file() {
                    return Err(CudaRuntimeError::UnsafePath {
                        reason: format!(
                            "CUDA runtime file '{}' is not a regular file.",
                            dll.file_name
                        ),
                    });
                }
                if meta.len() != dll.size_bytes {
                    return Err(CudaRuntimeError::SizeMismatch {
                        file: dll.file_name.to_owned(),
                        expected_bytes: dll.size_bytes,
                        actual_bytes: meta.len(),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(CudaRuntimeError::Manifest(format!(
                    "CUDA runtime pack is incomplete: missing '{}'.",
                    dll.file_name
                )));
            }
            Err(source) => {
                return Err(CudaRuntimeError::Io {
                    path: dll_path,
                    source,
                });
            }
        }
    }

    Ok(())
}

/// Inspects `<runtimes_dir>/cuda/` for a complete, manifest-validated isolated CUDA runtime pack.
///
/// Returns:
/// - [`CudaRuntimeState::NotInstalled`] when `<runtimes_dir>/cuda` does not exist.
/// - [`CudaRuntimeState::Ready`] when `manifest.json` validates against the 14 pinned DLLs,
///   no extra files/directories exist inside `<runtimes_dir>/cuda/`, and every pinned DLL exists
///   as a regular non-reparse-point file with exact expected `size_bytes`.
/// - [`CudaRuntimeState::Error`] when `runtimes_dir` is unsafe or the installed pack is corrupt
///   or incomplete.
pub fn inspect_cuda_runtime_state(runtimes_dir: &Path) -> CudaRuntimeState {
    inspect_cuda_runtime_state_with_spec(runtimes_dir, CudaRuntimePackSpec::pinned())
}

/// Inspects `<runtimes_dir>/cuda/` against a custom [`CudaRuntimePackSpec`] (used for hermetic
/// tests with synthetic archives/DLLs as well as [`inspect_cuda_runtime_state`]).
pub fn inspect_cuda_runtime_state_with_spec(
    runtimes_dir: &Path,
    spec: CudaRuntimePackSpec<'_>,
) -> CudaRuntimeState {
    match check_cuda_dir_metadata(runtimes_dir, spec) {
        CudaDirMetadataCheck::NotInstalled => CudaRuntimeState::NotInstalled,
        CudaDirMetadataCheck::Ready { manifest, .. } => CudaRuntimeState::Ready {
            version: manifest.version,
            installed_bytes: manifest.installed_bytes,
        },
        CudaDirMetadataCheck::Invalid(err) => CudaRuntimeState::Error(err.to_string()),
    }
}

/// Performs full cryptographic verification of `<runtimes_dir>/cuda/` before loading native
/// DLLs into `--inference-worker`:
/// - Validates `runtimes_dir` and `<runtimes_dir>/cuda/` are regular non-reparse-point directories.
/// - Validates `manifest.json` against the pinned pack specification.
/// - Rejects any unexpected extra files or subdirectories inside `<runtimes_dir>/cuda/`.
/// - Streams every allowlisted DLL on disk to verify exact byte length AND pinned SHA-256 digest.
pub fn verify_cuda_runtime_dir_full(
    runtimes_dir: &Path,
) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
    verify_cuda_runtime_dir_full_with_spec(runtimes_dir, CudaRuntimePackSpec::pinned())
}

/// Performs full cryptographic verification of `<runtimes_dir>/cuda/` against `spec`.
pub fn verify_cuda_runtime_dir_full_with_spec(
    runtimes_dir: &Path,
    spec: CudaRuntimePackSpec<'_>,
) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
    let (cuda_dir, manifest) = match check_cuda_dir_metadata(runtimes_dir, spec) {
        CudaDirMetadataCheck::NotInstalled => {
            return Err(CudaRuntimeError::Io {
                path: cuda_runtime_dir(runtimes_dir),
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "CUDA runtime pack is not installed",
                ),
            });
        }
        CudaDirMetadataCheck::Invalid(err) => return Err(err),
        CudaDirMetadataCheck::Ready { cuda_dir, manifest } => (cuda_dir, manifest),
    };

    let mut buf = vec![0_u8; STREAM_VERIFY_BUFFER_BYTES];
    for dll in spec.dlls {
        let dll_path = cuda_dir.join(dll.file_name);
        let expected_sha =
            validate_expected_sha256(dll.file_name, dll.sha256).map_err(map_download_error)?;
        let mut file = File::open(&dll_path).map_err(|source| CudaRuntimeError::Io {
            path: dll_path.clone(),
            source,
        })?;
        let mut hasher = Sha256::new();
        let mut total_read = 0_u64;
        loop {
            let n = file.read(&mut buf).map_err(|source| CudaRuntimeError::Io {
                path: dll_path.clone(),
                source,
            })?;
            if n == 0 {
                break;
            }
            let next_total = total_read.saturating_add(n as u64);
            if next_total > dll.size_bytes {
                return Err(CudaRuntimeError::SizeMismatch {
                    file: dll.file_name.to_owned(),
                    expected_bytes: dll.size_bytes,
                    actual_bytes: next_total,
                });
            }
            hasher.update(&buf[..n]);
            total_read = next_total;
        }
        if total_read != dll.size_bytes {
            return Err(CudaRuntimeError::SizeMismatch {
                file: dll.file_name.to_owned(),
                expected_bytes: dll.size_bytes,
                actual_bytes: total_read,
            });
        }
        let actual_sha = encode_hex_lower(&hasher.finalize());
        if actual_sha != expected_sha {
            return Err(CudaRuntimeError::ChecksumMismatch {
                file: dll.file_name.to_owned(),
                expected: expected_sha,
                actual: actual_sha,
            });
        }
    }

    Ok(manifest)
}

/// Returns `true` when `<runtimes_dir>/cuda/` holds a valid installed CUDA runtime pack.
pub fn is_cuda_runtime_installed(runtimes_dir: &Path) -> bool {
    inspect_cuda_runtime_state(runtimes_dir).is_ready()
}

/// Pure, testable constructor assembling a [`HardwareProbeResult`] from pre-probed components.
pub fn probe_hardware_from_parts(
    adapters: Vec<GpuAdapterInfo>,
    has_nvidia_driver: bool,
    directml_available: bool,
    cuda_runtime: CudaRuntimeState,
) -> HardwareProbeResult {
    HardwareProbeResult::from_probe(
        adapters,
        has_nvidia_driver,
        directml_available,
        cuda_runtime,
    )
}

/// Probes local Windows DXGI hardware GPUs, NVIDIA driver presence (`nvcuda.dll`), `DirectML`
/// availability, and isolated CUDA runtime pack readiness under `runtimes_dir`.
pub fn probe_local_hardware(runtimes_dir: &Path) -> HardwareProbeResult {
    let adapters = enumerate_dxgi_adapters();
    let has_nvidia_driver = detect_nvidia_driver();
    let directml_available = detect_directml_available(&adapters);
    let cuda_runtime = inspect_cuda_runtime_state(runtimes_dir);
    probe_hardware_from_parts(
        adapters,
        has_nvidia_driver,
        directml_available,
        cuda_runtime,
    )
}

/// RAII guard that removes a temporary `.staging-cuda-*` directory on any error or cancellation
/// unless explicitly disarmed after successful atomic promotion.
struct StagingDirGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingDirGuard {
    fn create(runtimes_dir: &Path) -> Result<Self, CudaRuntimeError> {
        match fs::symlink_metadata(runtimes_dir) {
            Ok(meta) => {
                if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                    return Err(CudaRuntimeError::UnsafePath {
                        reason: format!(
                            "Refusing to stage CUDA runtime inside non-directory or symlink '{}'.",
                            runtimes_dir.display()
                        ),
                    });
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir_all(runtimes_dir).map_err(|source| CudaRuntimeError::Io {
                    path: runtimes_dir.to_path_buf(),
                    source,
                })?;
            }
            Err(source) => {
                return Err(CudaRuntimeError::Io {
                    path: runtimes_dir.to_path_buf(),
                    source,
                });
            }
        }

        let pid = std::process::id();
        for _ in 0..64 {
            let seq = STAGING_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let candidate = runtimes_dir.join(format!("{STAGING_DIR_PREFIX}{pid}-{seq}"));
            match fs::create_dir(&candidate) {
                Ok(()) => {
                    return Ok(Self {
                        path: candidate,
                        armed: true,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(source) => {
                    return Err(CudaRuntimeError::Io {
                        path: candidate,
                        source,
                    });
                }
            }
        }

        Err(CudaRuntimeError::Io {
            path: runtimes_dir.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate a unique CUDA runtime staging directory",
            ),
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        if self.armed
            && fs::symlink_metadata(&self.path).is_ok()
            && let Err(err) = fs::remove_dir_all(&self.path)
        {
            warn!(
                path = %self.path.display(),
                error = %err,
                "failed to clean up CUDA runtime staging directory"
            );
        }
    }
}

/// Explicit user-initiated installer and zero-network offline importer for the isolated CUDA
/// runtime pack stored under `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
#[derive(Debug, Clone)]
pub struct CudaRuntimeInstaller<'a> {
    spec: CudaRuntimePackSpec<'a>,
    downloader: ModelDownloader,
}

impl Default for CudaRuntimeInstaller<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaRuntimeInstaller<'static> {
    /// Creates an idle CUDA runtime installer configured with the pinned production pack spec
    /// and the shared HTTPS/proxy [`ModelDownloader`] (opens zero network connections on creation).
    pub fn new() -> Self {
        Self {
            spec: CudaRuntimePackSpec::pinned(),
            downloader: ModelDownloader::default(),
        }
    }

    /// Creates an installer using the pinned production pack spec and a custom [`ModelDownloader`].
    pub fn with_downloader(downloader: ModelDownloader) -> Self {
        Self {
            spec: CudaRuntimePackSpec::pinned(),
            downloader,
        }
    }
}

impl<'a> CudaRuntimeInstaller<'a> {
    /// Creates an installer using a custom [`CudaRuntimePackSpec`] and the default HTTPS downloader.
    pub fn with_spec(spec: CudaRuntimePackSpec<'a>) -> Self {
        Self {
            spec,
            downloader: ModelDownloader::default(),
        }
    }

    /// Creates an installer using a custom [`CudaRuntimePackSpec`] and [`ModelDownloader`].
    pub fn with_spec_and_downloader(
        spec: CudaRuntimePackSpec<'a>,
        downloader: ModelDownloader,
    ) -> Self {
        Self { spec, downloader }
    }

    /// Returns the pack specification configured for this installer.
    pub const fn spec(&self) -> CudaRuntimePackSpec<'a> {
        self.spec
    }

    /// Downloads, verifies, extracts, and atomically installs the isolated CUDA runtime pack into
    /// `<runtimes_dir>/cuda/`.
    ///
    /// Security & integrity invariants:
    /// - Enforces HTTPS-only URLs (including redirect hops) using Windows OS root certificates.
    /// - Streams each archive into a unique staging directory, checking `cancel` on every 64 KiB
    ///   chunk, rejecting oversized streams, and verifying exact byte count + SHA-256 BEFORE
    ///   opening the ZIP archive.
    /// - Extracts ONLY allowlisted DLL basenames (rejecting zip-slip paths, symlinks, and
    ///   duplicate entries), verifying every extracted DLL's exact byte size and SHA-256.
    /// - Deletes each `.part` archive immediately after extracting its DLLs.
    /// - Atomically promotes staging -> `<runtimes_dir>/cuda/` with rollback on failure, and
    ///   cleans up staging on any error or cancellation.
    pub fn install(
        &self,
        runtimes_dir: &Path,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(CudaInstallProgress),
    ) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
        validate_runtimes_dir(runtimes_dir)?;
        check_cancelled(cancel)?;
        self.validate_spec_for_install()?;

        let mut staging = StagingDirGuard::create(runtimes_dir)?;
        let total_archive_bytes = self.spec.total_archive_bytes();
        let archive_count = self.spec.archives.len();
        let mut cumulative_bytes = 0_u64;
        let mut extracted_records: HashMap<String, InstalledCudaDllRecord> =
            HashMap::with_capacity(self.spec.dlls.len());

        for (idx, archive) in self.spec.archives.iter().enumerate() {
            check_cancelled(cancel)?;
            let archive_index = idx + 1;
            let stage_download = format!(
                "Downloading archive {archive_index}/{archive_count} ({})",
                archive.display_name
            );
            on_progress(CudaInstallProgress {
                stage: stage_download.clone(),
                archive_index,
                archive_count,
                bytes_downloaded: cumulative_bytes,
                total_bytes: Some(total_archive_bytes),
            });

            let archive_part = staging.path().join(format!("{}.part", archive.file_name));
            let base_bytes = cumulative_bytes;
            let mut on_chunk = |chunk_bytes: u64, _file_total: Option<u64>| {
                on_progress(CudaInstallProgress {
                    stage: stage_download.clone(),
                    archive_index,
                    archive_count,
                    bytes_downloaded: base_bytes.saturating_add(chunk_bytes),
                    total_bytes: Some(total_archive_bytes),
                });
            };

            let (_, downloaded_bytes) = self
                .downloader
                .download_file_to_part(
                    archive.url,
                    &archive_part,
                    archive.file_name,
                    archive.sha256,
                    archive.size_bytes,
                    cancel,
                    &mut on_chunk,
                )
                .map_err(map_download_error)?;

            if downloaded_bytes != archive.size_bytes {
                let _ = fs::remove_file(&archive_part);
                return Err(CudaRuntimeError::SizeMismatch {
                    file: archive.file_name.to_owned(),
                    expected_bytes: archive.size_bytes,
                    actual_bytes: downloaded_bytes,
                });
            }

            cumulative_bytes = cumulative_bytes.saturating_add(downloaded_bytes);
            on_progress(CudaInstallProgress {
                stage: format!(
                    "Extracting & verifying archive {archive_index}/{archive_count} ({})",
                    archive.display_name
                ),
                archive_index,
                archive_count,
                bytes_downloaded: cumulative_bytes,
                total_bytes: Some(total_archive_bytes),
            });

            let extract_res = extract_archive_file_to_staging(
                &archive_part,
                archive,
                self.spec,
                staging.path(),
                cancel,
                &mut extracted_records,
            );
            // Delete the temporary archive immediately to minimize peak disk usage.
            let _ = fs::remove_file(&archive_part);
            extract_res?;
        }

        let manifest = finalize_and_promote(
            self.spec,
            extracted_records,
            &mut staging,
            runtimes_dir,
            cancel,
        )?;
        Ok(manifest)
    }

    /// Zero-network offline importer supporting both:
    /// - **Layout A**: a local folder containing all required extracted `.dll` files directly.
    /// - **Layout B**: a local folder containing all required official `.nupkg`/`.zip` archives.
    ///
    /// Enforces exact byte-size and SHA-256 verification and zip-slip protection before atomic
    /// promotion into `<runtimes_dir>/cuda/`. Makes zero network calls.
    pub fn import_offline_folder(
        &self,
        source_dir: &Path,
        runtimes_dir: &Path,
        cancel: &AtomicBool,
        mut on_progress: impl FnMut(CudaInstallProgress),
    ) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
        validate_offline_source_dir(source_dir)?;
        validate_runtimes_dir(runtimes_dir)?;
        check_cancelled(cancel)?;
        self.validate_spec_common()?;

        if !is_regular_non_symlink_dir(source_dir) {
            return Err(CudaRuntimeError::UnsafePath {
                reason: format!(
                    "Offline source folder '{}' does not exist or is not a regular directory.",
                    source_dir.display()
                ),
            });
        }

        let all_dlls_present = self
            .spec
            .dlls
            .iter()
            .all(|dll| is_regular_non_symlink_file(&source_dir.join(dll.file_name)));

        if all_dlls_present {
            return self.import_offline_extracted_dlls(
                source_dir,
                runtimes_dir,
                cancel,
                &mut on_progress,
            );
        }

        let all_archives_present =
            !self.spec.archives.is_empty()
                && self.spec.archives.iter().all(|archive| {
                    is_regular_non_symlink_file(&source_dir.join(archive.file_name))
                });

        if all_archives_present {
            return self.import_offline_archives(
                source_dir,
                runtimes_dir,
                cancel,
                &mut on_progress,
            );
        }

        // Report the first missing archive when the folder partially resembles Layout B,
        // otherwise report the first missing required DLL.
        let has_any_archive = self
            .spec
            .archives
            .iter()
            .any(|archive| is_regular_non_symlink_file(&source_dir.join(archive.file_name)));
        if has_any_archive
            && let Some(missing) =
                self.spec.archives.iter().find(|archive| {
                    !is_regular_non_symlink_file(&source_dir.join(archive.file_name))
                })
        {
            return Err(CudaRuntimeError::MissingOfflineFile {
                file: missing.file_name.to_owned(),
                source_dir: source_dir.to_path_buf(),
            });
        }

        let missing_name = self
            .spec
            .dlls
            .iter()
            .find(|dll| !is_regular_non_symlink_file(&source_dir.join(dll.file_name)))
            .map_or("onnxruntime.dll", |dll| dll.file_name);
        Err(CudaRuntimeError::MissingOfflineFile {
            file: missing_name.to_owned(),
            source_dir: source_dir.to_path_buf(),
        })
    }

    fn import_offline_extracted_dlls(
        &self,
        source_dir: &Path,
        runtimes_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(CudaInstallProgress),
    ) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
        let mut staging = StagingDirGuard::create(runtimes_dir)?;
        let total_bytes = self.spec.total_extracted_bytes();
        let dll_count = self.spec.dlls.len();
        let mut cumulative_bytes = 0_u64;
        let mut records: HashMap<String, InstalledCudaDllRecord> =
            HashMap::with_capacity(dll_count);

        for (idx, dll) in self.spec.dlls.iter().enumerate() {
            check_cancelled(cancel)?;
            let item_index = idx + 1;
            let stage = format!("Importing {} ({item_index}/{dll_count})", dll.file_name);
            let src_path = source_dir.join(dll.file_name);
            let meta = fs::symlink_metadata(&src_path).map_err(|source| CudaRuntimeError::Io {
                path: src_path.clone(),
                source,
            })?;
            if is_symlink_or_reparse_point(&meta) || !meta.is_file() {
                return Err(CudaRuntimeError::UnsafePath {
                    reason: format!("'{}' is not a regular file.", src_path.display()),
                });
            }
            if meta.len() != dll.size_bytes {
                return Err(CudaRuntimeError::SizeMismatch {
                    file: dll.file_name.to_owned(),
                    expected_bytes: dll.size_bytes,
                    actual_bytes: meta.len(),
                });
            }

            let expected_sha =
                validate_expected_sha256(dll.file_name, dll.sha256).map_err(map_download_error)?;
            let mut reader = File::open(&src_path).map_err(|source| CudaRuntimeError::Io {
                path: src_path.clone(),
                source,
            })?;
            let dest_path = staging.path().join(dll.file_name);
            let base_bytes = cumulative_bytes;
            let mut on_chunk = |chunk_bytes: u64, _| {
                on_progress(CudaInstallProgress {
                    stage: stage.clone(),
                    archive_index: item_index,
                    archive_count: dll_count,
                    bytes_downloaded: base_bytes.saturating_add(chunk_bytes),
                    total_bytes: Some(total_bytes),
                });
            };

            let (actual_sha, written) = stream_reader_to_part(
                &mut reader,
                &dest_path,
                dll.file_name,
                &expected_sha,
                Some(meta.len()),
                dll.size_bytes,
                Some(cancel),
                Some(&mut on_chunk),
                |source| DownloadError::Io {
                    path: src_path.clone(),
                    source,
                },
            )
            .map_err(map_download_error)?;

            if written != dll.size_bytes {
                return Err(CudaRuntimeError::SizeMismatch {
                    file: dll.file_name.to_owned(),
                    expected_bytes: dll.size_bytes,
                    actual_bytes: written,
                });
            }

            cumulative_bytes = cumulative_bytes.saturating_add(written);
            records.insert(
                dll.file_name.to_ascii_lowercase(),
                InstalledCudaDllRecord {
                    file_name: dll.file_name.to_owned(),
                    size_bytes: written,
                    sha256: actual_sha,
                },
            );
        }

        finalize_and_promote(self.spec, records, &mut staging, runtimes_dir, cancel)
    }

    fn import_offline_archives(
        &self,
        source_dir: &Path,
        runtimes_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(CudaInstallProgress),
    ) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
        let mut staging = StagingDirGuard::create(runtimes_dir)?;
        let total_bytes = self.spec.total_archive_bytes();
        let archive_count = self.spec.archives.len();
        let mut cumulative_bytes = 0_u64;
        let mut extracted_records: HashMap<String, InstalledCudaDllRecord> =
            HashMap::with_capacity(self.spec.dlls.len());

        for (idx, archive) in self.spec.archives.iter().enumerate() {
            check_cancelled(cancel)?;
            let archive_index = idx + 1;
            let archive_path = source_dir.join(archive.file_name);
            let verify_stage = format!(
                "Verifying archive {archive_index}/{archive_count} ({})",
                archive.display_name
            );
            let base_bytes = cumulative_bytes;

            let (verified_file, verified_bytes) =
                verify_local_archive_file(&archive_path, archive, cancel, &mut |chunk_bytes| {
                    on_progress(CudaInstallProgress {
                        stage: verify_stage.clone(),
                        archive_index,
                        archive_count,
                        bytes_downloaded: base_bytes.saturating_add(chunk_bytes),
                        total_bytes: Some(total_bytes),
                    });
                })?;
            cumulative_bytes = cumulative_bytes.saturating_add(verified_bytes);

            on_progress(CudaInstallProgress {
                stage: format!(
                    "Extracting & verifying archive {archive_index}/{archive_count} ({})",
                    archive.display_name
                ),
                archive_index,
                archive_count,
                bytes_downloaded: cumulative_bytes,
                total_bytes: Some(total_bytes),
            });

            let mut zip_archive = open_runtime_archive(verified_file)?;
            extract_verified_archive_dlls(
                &mut zip_archive,
                archive,
                self.spec,
                staging.path(),
                cancel,
                &mut extracted_records,
            )?;
        }

        finalize_and_promote(
            self.spec,
            extracted_records,
            &mut staging,
            runtimes_dir,
            cancel,
        )
    }

    fn validate_spec_common(&self) -> Result<(), CudaRuntimeError> {
        if self.spec.version.trim().is_empty() || self.spec.dlls.is_empty() {
            return Err(CudaRuntimeError::Manifest(
                "CUDA runtime pack specification must declare a version and at least one DLL."
                    .to_owned(),
            ));
        }
        for dll in self.spec.dlls {
            validate_relative_filename(dll.file_name).map_err(|err| {
                CudaRuntimeError::Manifest(format!(
                    "Invalid DLL filename '{}': {err}",
                    dll.file_name
                ))
            })?;
            let _ =
                validate_expected_sha256(dll.file_name, dll.sha256).map_err(map_download_error)?;
        }
        for archive in self.spec.archives {
            validate_relative_filename(archive.file_name).map_err(|err| {
                CudaRuntimeError::Manifest(format!(
                    "Invalid archive filename '{}': {err}",
                    archive.file_name
                ))
            })?;
            let _ = validate_expected_sha256(archive.file_name, archive.sha256)
                .map_err(map_download_error)?;
        }
        Ok(())
    }

    fn validate_spec_for_install(&self) -> Result<(), CudaRuntimeError> {
        self.validate_spec_common()?;
        if self.spec.archives.is_empty() {
            return Err(CudaRuntimeError::Manifest(
                "CUDA runtime pack specification declares no archives.".to_owned(),
            ));
        }
        if !self.downloader.allows_insecure_http_for_tests() {
            for archive in self.spec.archives {
                if !starts_with_https(archive.url) {
                    return Err(CudaRuntimeError::UnsafeUrl {
                        url: archive.url.to_owned(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Safely removes `<runtimes_dir>/cuda/` and any leftover `.staging-cuda-*` / `.backup-cuda-*`
/// directories inside `runtimes_dir`, never touching sibling `models/` or anything outside
/// `runtimes_dir`.
///
/// Returns `Ok(true)` if `<runtimes_dir>/cuda/` existed and was removed, or `Ok(false)` if it
/// was already absent.
pub fn delete_cuda_runtime(runtimes_dir: &Path) -> Result<bool, CudaRuntimeError> {
    validate_runtimes_dir(runtimes_dir)?;

    match fs::symlink_metadata(runtimes_dir) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                return Err(CudaRuntimeError::UnsafePath {
                    reason: format!(
                        "Refusing to delete inside non-directory or symlink '{}'.",
                        runtimes_dir.display()
                    ),
                });
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(source) => {
            return Err(CudaRuntimeError::Io {
                path: runtimes_dir.to_path_buf(),
                source,
            });
        }
    }

    let cuda_dir = cuda_runtime_dir(runtimes_dir);
    let removed = match fs::symlink_metadata(&cuda_dir) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                return Err(CudaRuntimeError::UnsafePath {
                    reason: format!(
                        "Refusing to delete non-directory or symlink '{}'.",
                        cuda_dir.display()
                    ),
                });
            }
            fs::remove_dir_all(&cuda_dir).map_err(|source| CudaRuntimeError::Io {
                path: cuda_dir,
                source,
            })?;
            true
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(source) => {
            return Err(CudaRuntimeError::Io {
                path: cuda_dir,
                source,
            });
        }
    };

    if is_regular_non_symlink_dir(runtimes_dir)
        && let Ok(entries) = fs::read_dir(runtimes_dir)
    {
        for entry in entries.flatten() {
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.starts_with(STAGING_DIR_PREFIX) || name.starts_with(BACKUP_DIR_PREFIX) {
                let path = entry.path();
                if !is_regular_non_symlink_dir(&path) {
                    continue;
                }
                if let Err(err) = fs::remove_dir_all(&path) {
                    warn!(
                        path = %path.display(),
                        error = %err,
                        "failed to remove leftover CUDA runtime staging directory"
                    );
                }
            }
        }
    }

    Ok(removed)
}

fn validate_runtimes_dir(path: &Path) -> Result<(), CudaRuntimeError> {
    validate_cuda_runtime_dir(path).map_err(|reason| CudaRuntimeError::UnsafePath { reason })
}

fn validate_offline_source_dir(path: &Path) -> Result<(), CudaRuntimeError> {
    validate_cuda_offline_source_dir(path).map_err(|reason| CudaRuntimeError::UnsafePath { reason })
}

fn check_cancelled(cancel: &AtomicBool) -> Result<(), CudaRuntimeError> {
    if cancel.load(Ordering::Acquire) {
        Err(CudaRuntimeError::Cancelled)
    } else {
        Ok(())
    }
}

fn verify_local_archive_file(
    path: &Path,
    archive: &CudaRuntimeArchiveSpec,
    cancel: &AtomicBool,
    on_chunk: &mut dyn FnMut(u64),
) -> Result<(File, u64), CudaRuntimeError> {
    let meta = fs::symlink_metadata(path).map_err(|source| CudaRuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if is_symlink_or_reparse_point(&meta) || !meta.is_file() {
        return Err(CudaRuntimeError::UnsafePath {
            reason: format!("'{}' is not a regular archive file.", path.display()),
        });
    }
    if meta.len() != archive.size_bytes {
        return Err(CudaRuntimeError::SizeMismatch {
            file: archive.file_name.to_owned(),
            expected_bytes: archive.size_bytes,
            actual_bytes: meta.len(),
        });
    }

    let expected_sha =
        validate_expected_sha256(archive.file_name, archive.sha256).map_err(map_download_error)?;
    let mut file = File::open(path).map_err(|source| CudaRuntimeError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; STREAM_VERIFY_BUFFER_BYTES];
    let mut total_read = 0_u64;

    loop {
        check_cancelled(cancel)?;
        let n = file.read(&mut buf).map_err(|source| CudaRuntimeError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        check_cancelled(cancel)?;
        let next_total = total_read.saturating_add(n as u64);
        if next_total > archive.size_bytes {
            return Err(CudaRuntimeError::SizeMismatch {
                file: archive.file_name.to_owned(),
                expected_bytes: archive.size_bytes,
                actual_bytes: next_total,
            });
        }
        hasher.update(&buf[..n]);
        total_read = next_total;
        on_chunk(total_read);
    }

    if total_read != archive.size_bytes {
        return Err(CudaRuntimeError::SizeMismatch {
            file: archive.file_name.to_owned(),
            expected_bytes: archive.size_bytes,
            actual_bytes: total_read,
        });
    }

    let actual_sha = encode_hex_lower(&hasher.finalize());
    if actual_sha != expected_sha {
        return Err(CudaRuntimeError::ChecksumMismatch {
            file: archive.file_name.to_owned(),
            expected: expected_sha,
            actual: actual_sha,
        });
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|source| CudaRuntimeError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    Ok((file, total_read))
}

fn extract_archive_file_to_staging(
    archive_path: &Path,
    archive_spec: &CudaRuntimeArchiveSpec,
    pack_spec: CudaRuntimePackSpec<'_>,
    staging_dir: &Path,
    cancel: &AtomicBool,
    extracted_records: &mut HashMap<String, InstalledCudaDllRecord>,
) -> Result<(), CudaRuntimeError> {
    let file = File::open(archive_path).map_err(|source| CudaRuntimeError::Io {
        path: archive_path.to_path_buf(),
        source,
    })?;
    let mut zip_archive = open_runtime_archive(file)?;
    extract_verified_archive_dlls(
        &mut zip_archive,
        archive_spec,
        pack_spec,
        staging_dir,
        cancel,
        extracted_records,
    )
}

fn extract_verified_archive_dlls<R: Read + Seek>(
    zip_archive: &mut ZipArchive<R>,
    archive_spec: &CudaRuntimeArchiveSpec,
    pack_spec: CudaRuntimePackSpec<'_>,
    staging_dir: &Path,
    cancel: &AtomicBool,
    extracted_records: &mut HashMap<String, InstalledCudaDllRecord>,
) -> Result<(), CudaRuntimeError> {
    let mut expected_from_archive: HashSet<String> = pack_spec
        .dlls_for_archive(archive_spec.id)
        .map(|dll| dll.file_name.to_ascii_lowercase())
        .collect();

    for entry_idx in 0..zip_archive.len() {
        check_cancelled(cancel)?;
        let mut entry = zip_archive.by_index(entry_idx)?;
        let raw_name = entry.name()?.into_owned();

        // Reject any symlink or path-traversal entry before inspecting allowlist membership.
        if entry.is_symlink() {
            return Err(CudaRuntimeError::UnsafeArchiveEntry { entry: raw_name });
        }
        let Some(basename) = validate_zip_entry_name(&raw_name, entry.is_dir())? else {
            continue;
        };
        if !entry.is_file() {
            continue;
        }

        let Some(dll_spec) = match_allowlisted_dll(pack_spec, basename, archive_spec.id) else {
            continue;
        };

        let key = dll_spec.file_name.to_ascii_lowercase();
        if extracted_records.contains_key(&key) {
            return Err(CudaRuntimeError::UnsafeArchiveEntry { entry: raw_name });
        }

        let expected_sha = validate_expected_sha256(dll_spec.file_name, dll_spec.sha256)
            .map_err(map_download_error)?;
        let dest_path = staging_dir.join(dll_spec.file_name);
        let declared_size = entry.size();
        if declared_size > dll_spec.size_bytes {
            return Err(CudaRuntimeError::SizeMismatch {
                file: dll_spec.file_name.to_owned(),
                expected_bytes: dll_spec.size_bytes,
                actual_bytes: declared_size,
            });
        }

        let (actual_sha, written) = stream_reader_to_part(
            &mut entry,
            &dest_path,
            dll_spec.file_name,
            &expected_sha,
            Some(declared_size),
            dll_spec.size_bytes,
            Some(cancel),
            None,
            |source| DownloadError::Io {
                path: dest_path.clone(),
                source,
            },
        )
        .map_err(map_download_error)?;

        if written != dll_spec.size_bytes {
            let _ = fs::remove_file(&dest_path);
            return Err(CudaRuntimeError::SizeMismatch {
                file: dll_spec.file_name.to_owned(),
                expected_bytes: dll_spec.size_bytes,
                actual_bytes: written,
            });
        }

        expected_from_archive.remove(&key);
        extracted_records.insert(
            key,
            InstalledCudaDllRecord {
                file_name: dll_spec.file_name.to_owned(),
                size_bytes: written,
                sha256: actual_sha,
            },
        );
    }

    if let Some(missing_dll) = pack_spec
        .dlls_for_archive(archive_spec.id)
        .find(|dll| expected_from_archive.contains(&dll.file_name.to_ascii_lowercase()))
    {
        return Err(CudaRuntimeError::MissingArchiveDll {
            archive: archive_spec.file_name.to_owned(),
            file: missing_dll.file_name.to_owned(),
        });
    }

    Ok(())
}

fn validate_zip_entry_name(raw_name: &str, is_dir: bool) -> Result<Option<&str>, CudaRuntimeError> {
    parse_safe_zip_entry_basename(raw_name, is_dir).map_err(|_| {
        CudaRuntimeError::UnsafeArchiveEntry {
            entry: raw_name.to_owned(),
        }
    })
}

fn match_allowlisted_dll<'a>(
    pack_spec: CudaRuntimePackSpec<'a>,
    basename: &str,
    archive_id: &str,
) -> Option<&'a CudaRuntimeDllSpec> {
    if validate_relative_filename(basename).is_err() {
        return None;
    }

    pack_spec
        .dlls_for_archive(archive_id)
        .find(|dll| dll.file_name.eq_ignore_ascii_case(basename))
}

fn finalize_and_promote(
    spec: CudaRuntimePackSpec<'_>,
    mut records: HashMap<String, InstalledCudaDllRecord>,
    staging: &mut StagingDirGuard,
    runtimes_dir: &Path,
    cancel: &AtomicBool,
) -> Result<InstalledCudaRuntimeManifest, CudaRuntimeError> {
    check_cancelled(cancel)?;

    let mut ordered_files = Vec::with_capacity(spec.dlls.len());
    let mut total_installed_bytes = 0_u64;
    for dll in spec.dlls {
        let key = dll.file_name.to_ascii_lowercase();
        let record = records
            .remove(&key)
            .ok_or_else(|| CudaRuntimeError::MissingArchiveDll {
                archive: dll.archive_id.to_owned(),
                file: dll.file_name.to_owned(),
            })?;
        total_installed_bytes = total_installed_bytes.saturating_add(record.size_bytes);
        ordered_files.push(record);
    }

    let manifest = InstalledCudaRuntimeManifest {
        version: spec.version.to_owned(),
        installed_bytes: total_installed_bytes,
        files: ordered_files,
    };
    manifest
        .validate_against(spec.version, spec.dlls)
        .map_err(CudaRuntimeError::Manifest)?;

    let manifest_path = staging.path().join(CUDA_RUNTIME_MANIFEST_FILE_NAME);
    manifest
        .save_to_file_with_spec(&manifest_path, spec.version, spec.dlls)
        .map_err(CudaRuntimeError::Manifest)?;

    promote_staging_dir(staging, &cuda_runtime_dir(runtimes_dir), runtimes_dir)?;
    Ok(manifest)
}

fn promote_staging_dir(
    staging: &mut StagingDirGuard,
    target_cuda_dir: &Path,
    runtimes_dir: &Path,
) -> Result<(), CudaRuntimeError> {
    let backup_dir = match fs::symlink_metadata(target_cuda_dir) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                return Err(CudaRuntimeError::UnsafePath {
                    reason: format!(
                        "Refusing to overwrite non-directory or symlink '{}'.",
                        target_cuda_dir.display()
                    ),
                });
            }
            let pid = std::process::id();
            let seq = STAGING_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let backup = runtimes_dir.join(format!("{BACKUP_DIR_PREFIX}{pid}-{seq}"));
            fs::rename(target_cuda_dir, &backup).map_err(|source| CudaRuntimeError::Io {
                path: target_cuda_dir.to_path_buf(),
                source,
            })?;
            Some(backup)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(source) => {
            return Err(CudaRuntimeError::Io {
                path: target_cuda_dir.to_path_buf(),
                source,
            });
        }
    };

    if let Err(source) = fs::rename(staging.path(), target_cuda_dir) {
        if let Some(backup) = backup_dir
            && let Err(rollback_err) = fs::rename(&backup, target_cuda_dir)
        {
            warn!(
                backup = %backup.display(),
                target = %target_cuda_dir.display(),
                error = %rollback_err,
                "failed to roll back previous CUDA runtime directory after promotion failure"
            );
        }
        return Err(CudaRuntimeError::Io {
            path: target_cuda_dir.to_path_buf(),
            source,
        });
    }

    staging.disarm();

    if let Some(backup) = backup_dir
        && let Err(err) = fs::remove_dir_all(&backup)
    {
        warn!(
            backup = %backup.display(),
            error = %err,
            "failed to remove previous CUDA runtime backup directory after upgrade"
        );
    }

    Ok(())
}

fn map_download_error(err: DownloadError) -> CudaRuntimeError {
    match err {
        DownloadError::Cancelled => CudaRuntimeError::Cancelled,
        DownloadError::Tls { message } => CudaRuntimeError::Tls { message },
        DownloadError::Proxy { message } => CudaRuntimeError::Proxy { message },
        DownloadError::Http(message) => CudaRuntimeError::Http(message),
        DownloadError::ChecksumMismatch {
            file,
            expected,
            actual,
        } => CudaRuntimeError::ChecksumMismatch {
            file,
            expected,
            actual,
        },
        DownloadError::FileTooLarge {
            file,
            max_bytes,
            actual_bytes,
        } => CudaRuntimeError::SizeMismatch {
            file,
            expected_bytes: max_bytes,
            actual_bytes,
        },
        DownloadError::UnsafePath { path } => CudaRuntimeError::UnsafePath {
            reason: path.display().to_string(),
        },
        DownloadError::Io { path, source } => CudaRuntimeError::Io { path, source },
        DownloadError::MissingExpectedChecksum { file } => {
            CudaRuntimeError::Manifest(format!("Missing or invalid SHA-256 for '{file}'."))
        }
        other => CudaRuntimeError::Http(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    use audex_core::catalog::ExecutionProvider;
    use zip::CompressionMethod;
    use zip::write::{SimpleFileOptions, ZipWriter};

    use super::*;

    fn sha256_hex(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        encode_hex_lower(&hasher.finalize())
    }

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut cursor);
            let options =
                SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            for (name, data) in entries {
                writer.start_file(*name, options).expect("start zip entry");
                writer.write_all(data).expect("write zip entry");
            }
            writer.finish().expect("finish zip");
        }
        cursor.into_inner()
    }

    struct SyntheticPackFixture {
        archive1_bytes: Vec<u8>,
        archive2_bytes: Vec<u8>,
        dll1_bytes: Vec<u8>,
        dll2_bytes: Vec<u8>,
        dll3_bytes: Vec<u8>,
        archives: Vec<CudaRuntimeArchiveSpec>,
        dlls: Vec<CudaRuntimeDllSpec>,
    }

    impl SyntheticPackFixture {
        fn new(url1: &'static str, url2: &'static str) -> Self {
            let dll1_bytes = b"synthetic-onnxruntime-dll-payload-v1".to_vec();
            let dll2_bytes = b"synthetic-providers-cuda-dll-payload-v1".to_vec();
            let dll3_bytes = b"synthetic-cudnn-ops-dll-payload-v1".to_vec();

            let archive1_bytes = build_stored_zip(&[
                ("[Content_Types].xml", b"<Types/>"),
                ("runtimes/win-x64/native/onnxruntime.dll", &dll1_bytes),
                (
                    "runtimes/win-x64/native/onnxruntime_providers_cuda.dll",
                    &dll2_bytes,
                ),
            ]);
            let archive2_bytes = build_stored_zip(&[
                ("cudnn-archive/LICENSE", b"NVIDIA EULA"),
                ("cudnn-archive/bin/12.8/cudnn_ops64_9.dll", &dll3_bytes),
                // Unused 269 MiB DLL must be ignored cleanly.
                (
                    "cudnn-archive/bin/12.8/cudnn_adv64_9.dll",
                    b"unused-adv-payload",
                ),
            ]);

            let archives = vec![
                CudaRuntimeArchiveSpec {
                    id: "ort-gpu",
                    display_name: "Synthetic ORT GPU",
                    version: "1.24.4",
                    file_name: "ort-gpu.nupkg",
                    url: url1,
                    size_bytes: archive1_bytes.len() as u64,
                    sha256: Box::leak(sha256_hex(&archive1_bytes).into_boxed_str()),
                },
                CudaRuntimeArchiveSpec {
                    id: "cudnn-pack",
                    display_name: "Synthetic cuDNN",
                    version: "9.10.2.21",
                    file_name: "cudnn.zip",
                    url: url2,
                    size_bytes: archive2_bytes.len() as u64,
                    sha256: Box::leak(sha256_hex(&archive2_bytes).into_boxed_str()),
                },
            ];

            let dlls = vec![
                CudaRuntimeDllSpec {
                    file_name: "onnxruntime.dll",
                    archive_id: "ort-gpu",
                    size_bytes: dll1_bytes.len() as u64,
                    sha256: Box::leak(sha256_hex(&dll1_bytes).into_boxed_str()),
                },
                CudaRuntimeDllSpec {
                    file_name: "onnxruntime_providers_cuda.dll",
                    archive_id: "ort-gpu",
                    size_bytes: dll2_bytes.len() as u64,
                    sha256: Box::leak(sha256_hex(&dll2_bytes).into_boxed_str()),
                },
                CudaRuntimeDllSpec {
                    file_name: "cudnn_ops64_9.dll",
                    archive_id: "cudnn-pack",
                    size_bytes: dll3_bytes.len() as u64,
                    sha256: Box::leak(sha256_hex(&dll3_bytes).into_boxed_str()),
                },
            ];

            Self {
                archive1_bytes,
                archive2_bytes,
                dll1_bytes,
                dll2_bytes,
                dll3_bytes,
                archives,
                dlls,
            }
        }

        fn spec(&self) -> CudaRuntimePackSpec<'_> {
            CudaRuntimePackSpec {
                version: "synthetic-cuda-pack-1.0",
                archives: &self.archives,
                dlls: &self.dlls,
            }
        }
    }

    fn has_any_staging_dir(runtimes_dir: &Path) -> bool {
        fs::read_dir(runtimes_dir).is_ok_and(|entries| {
            entries.flatten().any(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name.starts_with(STAGING_DIR_PREFIX))
            })
        })
    }

    #[test]
    fn rejects_invalid_archive_bytes() {
        let err = open_runtime_archive(Cursor::new(b"not-a-zip".as_slice()))
            .expect_err("invalid zip should fail");
        assert!(matches!(err, CudaRuntimeError::Zip(_)));
    }

    #[test]
    fn enumerate_dxgi_adapters_smoke_test_never_panics_and_skips_software() {
        let adapters = enumerate_dxgi_adapters();
        for adapter in &adapters {
            assert!(
                !adapter
                    .name
                    .eq_ignore_ascii_case("Microsoft Basic Render Driver"),
                "WARP / Microsoft Basic Render Driver must be excluded"
            );
        }
    }

    #[test]
    fn driver_and_directml_detection_helpers_and_probe_parts() {
        let temp = tempfile::tempdir().expect("tempdir");
        let empty_dir = temp.path().join("empty");
        fs::create_dir_all(&empty_dir).expect("mkdir");
        assert!(!detect_nvidia_driver_in_dirs(std::slice::from_ref(
            &empty_dir
        )));

        fs::write(empty_dir.join(NVCUDA_DLL_NAME), b"stub").expect("write nvcuda");
        assert!(detect_nvidia_driver_in_dirs(std::slice::from_ref(
            &empty_dir
        )));

        let rtx = vec![GpuAdapterInfo {
            name: "NVIDIA GeForce RTX 4080".to_owned(),
            vendor: GpuVendor::Nvidia,
            dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
        }];
        assert!(!detect_directml_available_with(&[], &[], || true));
        assert!(!detect_directml_available_with(
            &rtx,
            std::slice::from_ref(&empty_dir),
            || false
        ));
        assert!(detect_directml_available_with(
            &rtx,
            std::slice::from_ref(&empty_dir),
            || true
        ));

        fs::write(empty_dir.join(DIRECTML_DLL_NAME), b"stub").expect("write directml");
        assert!(detect_directml_available_with(
            &rtx,
            std::slice::from_ref(&empty_dir),
            || false
        ));

        let probe = probe_hardware_from_parts(rtx, true, true, CudaRuntimeState::NotInstalled);
        assert!(probe.has_nvidia_gpu);
        assert!(probe.has_nvidia_driver);
        assert!(probe.directml_available);
        assert!(!probe.is_cuda_ready());
        assert_eq!(
            probe.effective_runtime_provider(ExecutionProvider::Cuda),
            ExecutionProvider::Auto
        );
    }

    #[test]
    fn offline_import_layout_a_extracted_dlls_happy_path_and_inspect() {
        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("offline-dlls");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&source_dir).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("onnxruntime.dll"), &fixture.dll1_bytes).expect("write dll1");
        fs::write(
            source_dir.join("onnxruntime_providers_cuda.dll"),
            &fixture.dll2_bytes,
        )
        .expect("write dll2");
        fs::write(source_dir.join("cudnn_ops64_9.dll"), &fixture.dll3_bytes).expect("write dll3");

        assert_eq!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::NotInstalled
        );

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let cancel = AtomicBool::new(false);
        let mut updates = Vec::new();
        let manifest = installer
            .import_offline_folder(&source_dir, &runtimes_dir, &cancel, |p| updates.push(p))
            .expect("Layout A import should succeed");

        assert_eq!(manifest.version, "synthetic-cuda-pack-1.0");
        assert_eq!(manifest.files.len(), 3);
        assert!(updates.len() >= 3);
        assert!(!has_any_staging_dir(&runtimes_dir));

        let state = inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec());
        assert_eq!(
            state,
            CudaRuntimeState::Ready {
                version: "synthetic-cuda-pack-1.0".to_owned(),
                installed_bytes: fixture.spec().total_extracted_bytes(),
            }
        );
    }

    #[test]
    fn offline_import_layout_b_archives_ignores_unallowlisted_dlls_and_inspects_ready() {
        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("offline-archives");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&source_dir).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(source_dir.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let cancel = AtomicBool::new(false);
        let mut stages = Vec::new();
        let manifest = installer
            .import_offline_folder(&source_dir, &runtimes_dir, &cancel, |p| {
                stages.push(p.stage);
            })
            .expect("Layout B import should succeed");

        assert_eq!(manifest.files.len(), 3);
        let cuda_dir = cuda_runtime_dir(&runtimes_dir);
        assert!(cuda_dir.join("onnxruntime.dll").is_file());
        assert!(cuda_dir.join("onnxruntime_providers_cuda.dll").is_file());
        assert!(cuda_dir.join("cudnn_ops64_9.dll").is_file());
        assert!(
            !cuda_dir.join("cudnn_adv64_9.dll").exists(),
            "unallowlisted cudnn_adv64_9.dll must never be extracted"
        );
        assert!(!cuda_dir.join("LICENSE").exists());
        assert!(!has_any_staging_dir(&runtimes_dir));
        assert!(stages.iter().any(|s| s.contains("Verifying archive 1/2")));
        assert!(
            stages
                .iter()
                .any(|s| s.contains("Extracting & verifying archive 2/2"))
        );

        assert_eq!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Ready {
                version: "synthetic-cuda-pack-1.0".to_owned(),
                installed_bytes: fixture.spec().total_extracted_bytes(),
            }
        );
    }

    #[test]
    fn rejects_archive_and_dll_sha256_mismatch_and_preserves_existing_install() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtimes_dir = temp.path().join("runtimes");
        let good_src = temp.path().join("good-src");
        fs::create_dir_all(&good_src).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(good_src.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(good_src.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let cancel = AtomicBool::new(false);
        installer
            .import_offline_folder(&good_src, &runtimes_dir, &cancel, |_| {})
            .expect("initial install");

        // 1. Archive SHA-256 mismatch (same byte length, flipped byte) rejected before extraction.
        let bad_archive_src = temp.path().join("bad-archive-src");
        fs::create_dir_all(&bad_archive_src).expect("mkdir");
        let mut tampered_archive = fixture.archive1_bytes.clone();
        tampered_archive[0] ^= 0xFF;
        fs::write(bad_archive_src.join("ort-gpu.nupkg"), &tampered_archive).expect("write bad a1");
        fs::write(bad_archive_src.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let err = installer
            .import_offline_folder(&bad_archive_src, &runtimes_dir, &cancel, |_| {})
            .expect_err("tampered archive must fail checksum");
        assert!(matches!(err, CudaRuntimeError::ChecksumMismatch { .. }));
        assert!(!has_any_staging_dir(&runtimes_dir));
        assert!(inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()).is_ready());

        // 2. Extracted DLL SHA-256 mismatch (valid archive hash, bad DLL hash inside archive).
        let mut bad_dll1 = fixture.dll1_bytes.clone();
        bad_dll1[0] ^= 0xFF;
        let bad_dll_archive = build_stored_zip(&[
            ("runtimes/win-x64/native/onnxruntime.dll", &bad_dll1),
            (
                "runtimes/win-x64/native/onnxruntime_providers_cuda.dll",
                &fixture.dll2_bytes,
            ),
        ]);
        let bad_dll_archive_hash: &'static str =
            Box::leak(sha256_hex(&bad_dll_archive).into_boxed_str());
        let mut custom_archives = fixture.archives.clone();
        custom_archives[0].size_bytes = bad_dll_archive.len() as u64;
        custom_archives[0].sha256 = bad_dll_archive_hash;

        let bad_dll_src = temp.path().join("bad-dll-src");
        fs::create_dir_all(&bad_dll_src).expect("mkdir");
        fs::write(bad_dll_src.join("ort-gpu.nupkg"), &bad_dll_archive).expect("write bad dll zip");
        fs::write(bad_dll_src.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let bad_spec = CudaRuntimePackSpec {
            version: "synthetic-cuda-pack-1.0",
            archives: &custom_archives,
            dlls: &fixture.dlls,
        };
        let err = CudaRuntimeInstaller::with_spec(bad_spec)
            .import_offline_folder(&bad_dll_src, &runtimes_dir, &cancel, |_| {})
            .expect_err("tampered DLL inside archive must fail SHA-256");
        assert!(matches!(err, CudaRuntimeError::ChecksumMismatch { .. }));
        assert!(!has_any_staging_dir(&runtimes_dir));
        // Existing valid cuda/ directory remains completely untouched!
        assert!(inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()).is_ready());
    }

    #[test]
    fn rejects_zip_slip_entries_without_writing_outside_staging() {
        for evil_entry in [
            "../evil.dll",
            r"C:\evil.dll",
            "/etc/evil.dll",
            "a/../../evil.dll",
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let source_dir = temp.path().join("evil-src");
            let runtimes_dir = temp.path().join("runtimes");
            fs::create_dir_all(&source_dir).expect("mkdir");

            let dll1_bytes = b"good-dll-1".to_vec();
            let evil_zip = build_stored_zip(&[
                (evil_entry, b"evil-payload"),
                ("runtimes/win-x64/native/onnxruntime.dll", &dll1_bytes),
            ]);

            let archives = [CudaRuntimeArchiveSpec {
                id: "ort-gpu",
                display_name: "Evil Zip",
                version: "1.0",
                file_name: "evil.zip",
                url: "https://example.invalid/evil.zip",
                size_bytes: evil_zip.len() as u64,
                sha256: Box::leak(sha256_hex(&evil_zip).into_boxed_str()),
            }];
            let dlls = [CudaRuntimeDllSpec {
                file_name: "onnxruntime.dll",
                archive_id: "ort-gpu",
                size_bytes: dll1_bytes.len() as u64,
                sha256: Box::leak(sha256_hex(&dll1_bytes).into_boxed_str()),
            }];
            let spec = CudaRuntimePackSpec {
                version: "evil-test",
                archives: &archives,
                dlls: &dlls,
            };

            fs::write(source_dir.join("evil.zip"), &evil_zip).expect("write evil zip");
            let cancel = AtomicBool::new(false);
            let err = CudaRuntimeInstaller::with_spec(spec)
                .import_offline_folder(&source_dir, &runtimes_dir, &cancel, |_| {})
                .expect_err("zip-slip entry must be rejected");
            assert!(matches!(err, CudaRuntimeError::UnsafeArchiveEntry { .. }));
            assert!(!temp.path().join("evil.dll").exists());
            assert!(!runtimes_dir.join("evil.dll").exists());
            assert!(!cuda_runtime_dir(&runtimes_dir).exists());
            assert!(!has_any_staging_dir(&runtimes_dir));
        }
    }

    #[test]
    fn cancellation_aborts_cleanly_and_deletes_staging_directory() {
        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("cancel-src");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&source_dir).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(source_dir.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let cancel = AtomicBool::new(false);
        let err = installer
            .import_offline_folder(&source_dir, &runtimes_dir, &cancel, |_| {
                cancel.store(true, Ordering::Release);
            })
            .expect_err("cancelled import must return Cancelled");
        assert!(matches!(err, CudaRuntimeError::Cancelled));
        assert!(!cuda_runtime_dir(&runtimes_dir).exists());
        assert!(!has_any_staging_dir(&runtimes_dir));
    }

    #[test]
    fn delete_cuda_runtime_removes_only_cuda_and_preserves_sibling_models() {
        let temp = tempfile::tempdir().expect("tempdir");
        let models_dir = temp.path().join("models");
        let runtimes_dir = temp.path().join("runtimes");
        let source_dir = temp.path().join("src");
        fs::create_dir_all(&models_dir).expect("mkdir models");
        fs::create_dir_all(&source_dir).expect("mkdir src");
        fs::write(models_dir.join("keep.onnx"), b"model-weights").expect("write model");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(source_dir.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let cancel = AtomicBool::new(false);
        installer
            .import_offline_folder(&source_dir, &runtimes_dir, &cancel, |_| {})
            .expect("install");
        // Simulate a leftover staging folder alongside cuda/.
        let stale_staging = runtimes_dir.join(".staging-cuda-999-0");
        fs::create_dir_all(&stale_staging).expect("mkdir stale staging");

        assert!(inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()).is_ready());
        let removed = delete_cuda_runtime(&runtimes_dir).expect("delete");
        assert!(removed);
        assert_eq!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::NotInstalled
        );
        assert!(!stale_staging.exists());
        assert!(models_dir.join("keep.onnx").is_file());

        // Second delete is a clean idempotent no-op returning false.
        assert!(!delete_cuda_runtime(&runtimes_dir).expect("second delete"));
    }

    #[test]
    fn inspect_reports_error_when_installed_dll_is_missing_or_corrupt() {
        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("src");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&source_dir).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(source_dir.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        installer
            .import_offline_folder(&source_dir, &runtimes_dir, &AtomicBool::new(false), |_| {})
            .expect("install");

        // Corrupt size of one DLL -> Error.
        let dll_path = cuda_runtime_dir(&runtimes_dir).join("cudnn_ops64_9.dll");
        fs::write(&dll_path, b"short").expect("corrupt dll");
        assert!(matches!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Error(msg)
                if msg.contains("cudnn_ops64_9.dll")
                    && msg.to_ascii_lowercase().contains("size mismatch")
        ));

        // Remove one DLL -> Error.
        fs::remove_file(&dll_path).expect("remove dll");
        assert!(matches!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Error(msg) if msg.contains("missing 'cudnn_ops64_9.dll'")
        ));
    }

    #[test]
    fn rejects_extra_files_and_same_size_tampered_dlls_in_cuda_dir() {
        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("src");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&source_dir).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        fs::write(source_dir.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        fs::write(source_dir.join("cudnn.zip"), &fixture.archive2_bytes).expect("write a2");

        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        installer
            .import_offline_folder(&source_dir, &runtimes_dir, &AtomicBool::new(false), |_| {})
            .expect("install");

        // Full verification succeeds on clean install.
        verify_cuda_runtime_dir_full_with_spec(&runtimes_dir, fixture.spec())
            .expect("full SHA-256 verification succeeds");

        // 1. Extra unexpected file (e.g. rogue DirectML.dll) rejected by BOTH inspect and full verify.
        let rogue_file = cuda_runtime_dir(&runtimes_dir).join("DirectML.dll");
        fs::write(&rogue_file, b"rogue").expect("write rogue dll");
        assert!(matches!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Error(msg) if msg.contains("DirectML.dll")
        ));
        assert!(matches!(
            verify_cuda_runtime_dir_full_with_spec(&runtimes_dir, fixture.spec()),
            Err(CudaRuntimeError::UnsafePath { ref reason }) if reason.contains("DirectML.dll")
        ));
        fs::remove_file(&rogue_file).expect("remove rogue dll");

        // 2. Unexpected subdirectory inside cuda/ rejected by BOTH inspect and full verify.
        let rogue_dir = cuda_runtime_dir(&runtimes_dir).join("extra_subdir");
        fs::create_dir(&rogue_dir).expect("mkdir rogue dir");
        assert!(matches!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Error(msg) if msg.contains("extra_subdir")
        ));
        assert!(matches!(
            verify_cuda_runtime_dir_full_with_spec(&runtimes_dir, fixture.spec()),
            Err(CudaRuntimeError::UnsafePath { ref reason }) if reason.contains("extra_subdir")
        ));
        fs::remove_dir(&rogue_dir).expect("remove rogue dir");

        // 3. Same-size byte-tampered DLL rejected by full SHA-256 verification.
        let mut tampered_dll = fixture.dll1_bytes.clone();
        tampered_dll[0] ^= 0xFF;
        assert_eq!(tampered_dll.len(), fixture.dll1_bytes.len());
        fs::write(
            cuda_runtime_dir(&runtimes_dir).join("onnxruntime.dll"),
            &tampered_dll,
        )
        .expect("tamper dll");
        assert!(matches!(
            verify_cuda_runtime_dir_full_with_spec(&runtimes_dir, fixture.spec()),
            Err(CudaRuntimeError::ChecksumMismatch { ref file, .. }) if file == "onnxruntime.dll"
        ));
    }

    #[test]
    fn verify_local_archive_file_returns_rewound_verified_handle_without_reopen() {
        let temp = tempfile::tempdir().expect("tempdir");
        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        let archive_path = temp.path().join("ort-gpu.nupkg");
        fs::write(&archive_path, &fixture.archive1_bytes).expect("write archive");

        let cancel = AtomicBool::new(false);
        let (mut handle, bytes) =
            verify_local_archive_file(&archive_path, &fixture.archives[0], &cancel, &mut |_| {})
                .expect("verify local archive");
        assert_eq!(bytes, fixture.archive1_bytes.len() as u64);
        assert_eq!(
            handle.stream_position().expect("stream position"),
            0,
            "verified archive handle must be rewound to byte 0 for direct extraction"
        );
        let zip_archive = open_runtime_archive(handle).expect("open verified handle");
        assert!(zip_archive.len() >= 2);
    }

    #[cfg(windows)]
    #[test]
    fn windows_ntfs_junction_is_rejected_for_runtimes_root_cuda_dir_and_delete() {
        use std::process::Command;

        let temp = tempfile::tempdir().expect("tempdir");
        let real_target = temp.path().join("real_target");
        let real_cuda = real_target.join("cuda");
        fs::create_dir_all(&real_cuda).expect("mkdir target");
        let sentinel = real_cuda.join("keep.txt");
        fs::write(&sentinel, b"must-not-be-deleted").expect("write sentinel");

        let junction_runtimes = temp.path().join("runtimes_junction");
        let status = Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &junction_runtimes.to_string_lossy(),
                &real_target.to_string_lossy(),
            ])
            .status()
            .expect("spawn mklink /J");
        assert!(
            status.success(),
            "mklink /J should succeed without elevation"
        );

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        // 1. Reparse-point check detects NTFS junction.
        assert!(!is_regular_non_symlink_dir(&junction_runtimes));
        // 2. inspect_cuda_runtime_state_with_spec rejects junction runtimes_dir.
        assert!(matches!(
            inspect_cuda_runtime_state_with_spec(&junction_runtimes, fixture.spec()),
            CudaRuntimeState::Error(_)
        ));
        // 3. verify_cuda_runtime_dir_full_with_spec rejects junction runtimes_dir.
        assert!(matches!(
            verify_cuda_runtime_dir_full_with_spec(&junction_runtimes, fixture.spec()),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        // 4. StagingDirGuard::create rejects junction runtimes_dir.
        assert!(matches!(
            StagingDirGuard::create(&junction_runtimes),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        // 5. delete_cuda_runtime rejects junction runtimes_dir BEFORE touching cuda_dir!
        assert!(matches!(
            delete_cuda_runtime(&junction_runtimes),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        assert!(
            sentinel.is_file(),
            "delete_cuda_runtime must never traverse or delete through a junction runtimes_dir"
        );

        // 6. Regular runtimes_dir with a junction `cuda` child is also rejected by delete_cuda_runtime.
        let safe_runtimes = temp.path().join("safe_runtimes");
        fs::create_dir_all(&safe_runtimes).expect("mkdir safe runtimes");
        let cuda_junction = safe_runtimes.join("cuda");
        let status2 = Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &cuda_junction.to_string_lossy(),
                &real_cuda.to_string_lossy(),
            ])
            .status()
            .expect("spawn mklink /J cuda");
        assert!(status2.success());
        assert!(matches!(
            delete_cuda_runtime(&safe_runtimes),
            Err(CudaRuntimeError::UnsafePath { .. })
        ));
        assert!(sentinel.is_file());
    }

    #[cfg(windows)]
    #[test]
    fn offline_import_accepts_local_drive_root_as_read_only_source_dir() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtimes_dir = temp.path().join("runtimes");
        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());

        // Drive root C:\ must pass read-only source path validation (failing with MissingOfflineFile,
        // NOT UnsafePath), while writable runtimes_dir at E:\ is still rejected with UnsafePath.
        let err = installer
            .import_offline_folder(
                Path::new(r"C:\"),
                &runtimes_dir,
                &AtomicBool::new(false),
                |_| {},
            )
            .expect_err("C:\\ does not contain synthetic DLLs");
        assert!(
            matches!(err, CudaRuntimeError::MissingOfflineFile { .. }),
            "expected MissingOfflineFile for drive root source_dir, got {err:?}"
        );

        let err_dest = installer
            .import_offline_folder(
                temp.path(),
                Path::new(r"E:\"),
                &AtomicBool::new(false),
                |_| {},
            )
            .expect_err("drive root runtimes_dir must still be rejected");
        assert!(matches!(err_dest, CudaRuntimeError::UnsafePath { .. }));
    }

    #[test]
    fn install_rejects_non_https_urls() {
        for bad_url in [
            "http://example.com/archive.zip",
            "file:///C:/temp/archive.zip",
            "ftp://example.com/archive.zip",
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let runtimes_dir = temp.path().join("runtimes");
            let fixture = SyntheticPackFixture::new(bad_url, "https://example.invalid/2");
            let installer = CudaRuntimeInstaller::with_spec_and_downloader(
                fixture.spec(),
                ModelDownloader::new_https_no_proxy_for_tests(Duration::from_secs(5)),
            );
            let err = installer
                .install(&runtimes_dir, &AtomicBool::new(false), |_| {})
                .expect_err("non-HTTPS URL must be rejected");
            assert!(matches!(err, CudaRuntimeError::UnsafeUrl { .. }));
        }
    }

    #[test]
    fn offline_import_reports_first_missing_file_concisely() {
        let temp = tempfile::tempdir().expect("tempdir");
        let empty_src = temp.path().join("empty-src");
        let runtimes_dir = temp.path().join("runtimes");
        fs::create_dir_all(&empty_src).expect("mkdir");

        let fixture =
            SyntheticPackFixture::new("https://example.invalid/1", "https://example.invalid/2");
        let installer = CudaRuntimeInstaller::with_spec(fixture.spec());
        let err = installer
            .import_offline_folder(&empty_src, &runtimes_dir, &AtomicBool::new(false), |_| {})
            .expect_err("empty folder must fail");
        assert!(matches!(
            err,
            CudaRuntimeError::MissingOfflineFile { ref file, .. } if file == "onnxruntime.dll"
        ));

        // Partial Layout B (one archive present) reports the missing second archive.
        fs::write(empty_src.join("ort-gpu.nupkg"), &fixture.archive1_bytes).expect("write a1");
        let err = installer
            .import_offline_folder(&empty_src, &runtimes_dir, &AtomicBool::new(false), |_| {})
            .expect_err("incomplete archive folder must fail");
        assert!(matches!(
            err,
            CudaRuntimeError::MissingOfflineFile { ref file, .. } if file == "cudnn.zip"
        ));
    }

    #[test]
    fn install_streams_from_loopback_http_server_verifies_and_promotes_atomically() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let url1: &'static str = Box::leak(format!("http://{addr}/a1.nupkg").into_boxed_str());
        let url2: &'static str = Box::leak(format!("http://{addr}/a2.zip").into_boxed_str());

        let fixture = SyntheticPackFixture::new(url1, url2);
        let a1 = fixture.archive1_bytes.clone();
        let a2 = fixture.archive2_bytes.clone();

        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut req_buf = [0_u8; 1024];
                let n = stream.read(&mut req_buf).expect("read req");
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let body = if req.contains("GET /a1.nupkg") {
                    &a1
                } else {
                    &a2
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(header.as_bytes()).expect("write header");
                stream.write_all(body).expect("write body");
            }
        });

        let temp = tempfile::tempdir().expect("tempdir");
        let runtimes_dir = temp.path().join("runtimes");
        let installer = CudaRuntimeInstaller::with_spec_and_downloader(
            fixture.spec(),
            ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5)),
        );
        let mut progress = Vec::new();
        let manifest = installer
            .install(&runtimes_dir, &AtomicBool::new(false), |p| progress.push(p))
            .expect("loopback install should succeed");

        server.join().expect("server thread");

        assert_eq!(manifest.files.len(), 3);
        assert!(!has_any_staging_dir(&runtimes_dir));
        assert!(
            !cuda_runtime_dir(&runtimes_dir)
                .join("ort-gpu.nupkg.part")
                .exists()
        );
        assert!(
            progress
                .last()
                .is_some_and(|p| p.bytes_downloaded == fixture.spec().total_archive_bytes())
        );
        assert_eq!(
            inspect_cuda_runtime_state_with_spec(&runtimes_dir, fixture.spec()),
            CudaRuntimeState::Ready {
                version: "synthetic-cuda-pack-1.0".to_owned(),
                installed_bytes: fixture.spec().total_extracted_bytes(),
            }
        );
    }

    #[test]
    fn software_or_remote_dxgi_adapter_filters_all_four_conditions() {
        // 1. DXGI_ADAPTER_FLAG_SOFTWARE bit set.
        assert!(is_software_or_remote_dxgi_adapter(
            DXGI_ADAPTER_FLAG_SOFTWARE_BIT,
            0x10DE,
            0x2704,
            "NVIDIA GeForce RTX 4080"
        ));

        // 2. DXGI_ADAPTER_FLAG_REMOTE bit set.
        assert!(is_software_or_remote_dxgi_adapter(
            DXGI_ADAPTER_FLAG_REMOTE_BIT,
            0x10DE,
            0x2704,
            "Remote Display Adapter"
        ));

        // 3. Microsoft Basic Render Driver PCI IDs (0x1414 / 0x008C) even with flags == 0.
        assert!(is_software_or_remote_dxgi_adapter(
            0,
            MICROSOFT_VENDOR_ID,
            BASIC_RENDER_DRIVER_DEVICE_ID,
            "Generic Virtual GPU"
        ));

        // 4. Adapter description containing "Microsoft Basic Render Driver" (case-insensitive)
        //    even with flags == 0 and non-Microsoft PCI IDs.
        assert!(is_software_or_remote_dxgi_adapter(
            0,
            0x0000,
            0x0000,
            "Microsoft Basic Render Driver"
        ));
        assert!(is_software_or_remote_dxgi_adapter(
            0,
            0x0000,
            0x0000,
            "  MICROSOFT BASIC RENDER DRIVER (WARP)  "
        ));

        // Genuine NVIDIA, AMD, and Intel hardware adapters are not filtered.
        assert!(!is_software_or_remote_dxgi_adapter(
            0,
            0x10DE,
            0x2684,
            "NVIDIA GeForce RTX 4090"
        ));
        assert!(!is_software_or_remote_dxgi_adapter(
            0,
            0x1002,
            0x744C,
            "AMD Radeon RX 7900 XTX"
        ));
        assert!(!is_software_or_remote_dxgi_adapter(
            0,
            0x8086,
            0x56A0,
            "Intel(R) Arc(TM) A770 Graphics"
        ));
        // Microsoft vendor ID with a different device ID and non-Basic Render Driver name passes.
        assert!(!is_software_or_remote_dxgi_adapter(
            0,
            MICROSOFT_VENDOR_ID,
            0x008D,
            "Microsoft Hyper-V GPU-P"
        ));
    }

    #[cfg(windows)]
    #[test]
    fn dxgi_flag_constants_match_windows_sdk_values() {
        use windows::Win32::Graphics::Dxgi::{
            DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE,
        };

        assert_eq!(
            DXGI_ADAPTER_FLAG_REMOTE.0.cast_unsigned(),
            DXGI_ADAPTER_FLAG_REMOTE_BIT
        );
        assert_eq!(
            DXGI_ADAPTER_FLAG_SOFTWARE.0.cast_unsigned(),
            DXGI_ADAPTER_FLAG_SOFTWARE_BIT
        );
    }
}
