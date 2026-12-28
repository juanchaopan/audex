//! Pure-Rust GPU adapter models, execution provider availability types,
//! and pinned isolated CUDA runtime pack manifest metadata.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, Prefix};

use serde::{Deserialize, Serialize};

use crate::catalog::ExecutionProvider;
use crate::fs_util::{is_unc_or_device_path, write_file_atomic};
use crate::storage::{is_windows_reserved_name, validate_filename};

/// PCI vendor ID for NVIDIA GPUs.
pub const PCI_VENDOR_ID_NVIDIA: u32 = 0x10DE;
/// PCI vendor ID for AMD GPUs.
pub const PCI_VENDOR_ID_AMD: u32 = 0x1002;
/// PCI vendor ID for Intel GPUs.
pub const PCI_VENDOR_ID_INTEL: u32 = 0x8086;

/// Relative subdirectory under `%LOCALAPPDATA%\Audex\` storing the isolated CUDA runtime pack.
pub const CUDA_RUNTIME_SUBDIR: &str = "runtimes/cuda";

/// Manifest filename persisted inside `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
pub const CUDA_RUNTIME_MANIFEST_FILE_NAME: &str = "manifest.json";

/// Pinned isolated CUDA runtime pack identifier (`ORT 1.24.4 + CUDA 12.8 + cuDNN 9.10`).
pub const CUDA_RUNTIME_PACK_VERSION: &str = "ort-1.24.4-cuda-12.8-cudnn-9.10";

/// Minimum supported Windows NVIDIA driver version for CUDA 12 minor version compatibility.
pub const CUDA_RUNTIME_MIN_NVIDIA_DRIVER: &str = "528.33";

/// Concise English inline license and size summary displayed in Settings before installation.
pub const CUDA_RUNTIME_LICENSE_NOTICE: &str = "Official NuGet & NVIDIA Redist (~1.50 GB download / ~1.94 GB disk) \u{00b7} Subject to MIT & NVIDIA CUDA / cuDNN EULAs \u{00b7} Never downloads automatically";

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// GPU hardware vendor classified from DXGI adapter PCI vendor IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    /// NVIDIA GPU (`0x10DE`).
    Nvidia,
    /// AMD GPU (`0x1002`).
    Amd,
    /// Intel GPU (`0x8086`).
    Intel,
    /// Unrecognized or other hardware GPU vendor with its raw PCI vendor ID.
    Other(u32),
}

impl GpuVendor {
    /// Classifies a PCI vendor ID into a [`GpuVendor`].
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            PCI_VENDOR_ID_NVIDIA => Self::Nvidia,
            PCI_VENDOR_ID_AMD => Self::Amd,
            PCI_VENDOR_ID_INTEL => Self::Intel,
            other => Self::Other(other),
        }
    }

    /// Returns the raw PCI vendor ID represented by this vendor variant.
    pub const fn pci_vendor_id(self) -> u32 {
        match self {
            Self::Nvidia => PCI_VENDOR_ID_NVIDIA,
            Self::Amd => PCI_VENDOR_ID_AMD,
            Self::Intel => PCI_VENDOR_ID_INTEL,
            Self::Other(id) => id,
        }
    }

    /// Returns a concise English vendor label.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Other(_) => "Other",
        }
    }
}

/// Hardware GPU adapter metadata reported by local DXGI probing (software/WARP adapters excluded).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    /// Adapter display name reported by Windows DXGI.
    pub name: String,
    /// Hardware vendor classified from the adapter's PCI vendor ID.
    pub vendor: GpuVendor,
    /// Dedicated video memory in bytes.
    pub dedicated_vram_bytes: u64,
}

impl GpuAdapterInfo {
    /// Formats [`Self::dedicated_vram_bytes`] as a concise VRAM string (for example `"12.0 GB VRAM"`).
    pub fn format_vram(&self) -> String {
        format_vram_bytes(self.dedicated_vram_bytes)
    }

    /// Formats the adapter name together with its VRAM summary.
    pub fn display_summary(&self) -> String {
        let trimmed = self.name.trim();
        let vram = self.format_vram();
        if trimmed.is_empty() {
            format!("{} GPU ({vram})", self.vendor.display_name())
        } else {
            format!("{trimmed} ({vram})")
        }
    }
}

/// Lifecycle state of the optional isolated CUDA runtime pack under `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CudaRuntimeState {
    /// Pack is not installed on disk.
    #[default]
    NotInstalled,
    /// Pack is actively downloading, extracting, or verifying SHA-256 digests.
    Installing {
        /// Human-readable active stage description.
        stage: String,
        /// 1-based index of the archive currently being processed.
        archive_index: usize,
        /// Total number of pinned archives (`5`).
        archive_count: usize,
        /// Cumulative bytes downloaded so far.
        bytes_downloaded: u64,
        /// Optional total expected download bytes across the install operation.
        total_bytes: Option<u64>,
    },
    /// Pack is installed and all 14 pinned DLLs passed SHA-256 verification.
    Ready {
        /// Installed pack version (`CUDA_RUNTIME_PACK_VERSION`).
        version: String,
        /// Verified total extracted byte size on disk.
        installed_bytes: u64,
    },
    /// Last verification, install, offline import, or delete failed.
    Error(String),
}

impl CudaRuntimeState {
    /// Returns `true` when the isolated CUDA runtime pack is verified ready.
    pub const fn is_ready(&self) -> bool {
        matches!(self, Self::Ready { .. })
    }

    /// Returns `true` while an install or offline import is actively running.
    pub const fn is_installing(&self) -> bool {
        matches!(self, Self::Installing { .. })
    }
}

/// One dynamic option rendered in the Settings `Execution Provider` dropdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderOptionView {
    /// Underlying execution provider enum value.
    pub provider: ExecutionProvider,
    /// Concise English label reflecting current local hardware and CUDA runtime state.
    pub label: String,
    /// Whether this option may be selected and persisted by the user.
    pub selectable: bool,
}

/// Result of local hardware GPU probing and execution provider availability checks.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HardwareProbeResult {
    /// Hardware GPU adapters discovered via DXGI (software/WARP adapters excluded).
    pub adapters: Vec<GpuAdapterInfo>,
    /// Whether at least one NVIDIA hardware GPU adapter is present.
    pub has_nvidia_gpu: bool,
    /// Whether the Windows NVIDIA driver (`nvcuda.dll`) is available.
    pub has_nvidia_driver: bool,
    /// Whether bundled `DirectML` GPU execution is available.
    pub directml_available: bool,
    /// Current state of the isolated CUDA runtime pack.
    pub cuda_runtime: CudaRuntimeState,
}

impl HardwareProbeResult {
    /// Builds a [`HardwareProbeResult`], deriving `has_nvidia_gpu` from `adapters`.
    pub fn from_probe(
        adapters: Vec<GpuAdapterInfo>,
        has_nvidia_driver: bool,
        directml_available: bool,
        cuda_runtime: CudaRuntimeState,
    ) -> Self {
        let has_nvidia_gpu = adapters
            .iter()
            .any(|adapter| adapter.vendor == GpuVendor::Nvidia);
        Self {
            adapters,
            has_nvidia_gpu,
            has_nvidia_driver,
            directml_available,
            cuda_runtime,
        }
    }

    /// Returns a CPU-only probe result with no hardware GPUs and `DirectML` unavailable.
    pub fn cpu_only() -> Self {
        Self::default()
    }

    /// Selects the primary hardware GPU adapter for display: prefers an NVIDIA GPU if present
    /// (highest dedicated VRAM among NVIDIA adapters), else the highest dedicated VRAM adapter,
    /// else the first hardware adapter.
    pub fn primary_adapter(&self) -> Option<&GpuAdapterInfo> {
        let mut best_nvidia: Option<&GpuAdapterInfo> = None;
        let mut best_any: Option<&GpuAdapterInfo> = None;

        for adapter in &self.adapters {
            if adapter.vendor == GpuVendor::Nvidia
                && best_nvidia
                    .is_none_or(|cur| adapter.dedicated_vram_bytes > cur.dedicated_vram_bytes)
            {
                best_nvidia = Some(adapter);
            }
            if best_any.is_none_or(|cur| adapter.dedicated_vram_bytes > cur.dedicated_vram_bytes) {
                best_any = Some(adapter);
            }
        }

        best_nvidia.or(best_any)
    }

    /// Returns the concise English Detected GPU summary displayed in `Settings -> Models`.
    pub fn detected_gpu_summary(&self) -> String {
        match self.primary_adapter() {
            Some(adapter) => adapter.display_summary(),
            None => "No discrete GPU detected (CPU fallback)".to_owned(),
        }
    }

    /// Returns `true` only when an NVIDIA GPU, NVIDIA driver, and verified CUDA runtime pack
    /// are all present.
    pub const fn is_cuda_ready(&self) -> bool {
        self.has_nvidia_gpu
            && self.has_nvidia_driver
            && matches!(self.cuda_runtime, CudaRuntimeState::Ready { .. })
    }

    /// Returns the four dynamic Settings `Execution Provider` dropdown items in canonical order
    /// (`Auto`, `DirectML`, `CUDA`, `CPU`).
    pub fn provider_options(&self) -> [ProviderOptionView; 4] {
        let auto_label = if self.is_cuda_ready() {
            "Auto (CUDA + CPU)"
        } else if self.directml_available {
            "Auto (DirectML + CPU)"
        } else {
            "Auto (CPU only)"
        };

        let directml_label = if self.directml_available {
            "DirectML (Available)"
        } else {
            "DirectML (Unavailable \u{2014} CPU fallback)"
        };

        let (cuda_label, cuda_selectable) = if !self.has_nvidia_gpu {
            ("CUDA (Requires NVIDIA GPU)", false)
        } else if !self.has_nvidia_driver {
            ("CUDA (NVIDIA driver required)", false)
        } else if matches!(self.cuda_runtime, CudaRuntimeState::Ready { .. }) {
            ("CUDA (Ready)", true)
        } else {
            ("CUDA (Not installed \u{2014} install pack below)", false)
        };

        [
            ProviderOptionView {
                provider: ExecutionProvider::Auto,
                label: auto_label.to_owned(),
                selectable: true,
            },
            ProviderOptionView {
                provider: ExecutionProvider::DirectMl,
                label: directml_label.to_owned(),
                selectable: true,
            },
            ProviderOptionView {
                provider: ExecutionProvider::Cuda,
                label: cuda_label.to_owned(),
                selectable: cuda_selectable,
            },
            ProviderOptionView {
                provider: ExecutionProvider::Cpu,
                label: "CPU".to_owned(),
                selectable: true,
            },
        ]
    }

    /// Returns whether `ep` is currently selectable in Settings on this machine.
    pub const fn is_provider_selectable(&self, ep: ExecutionProvider) -> bool {
        match ep {
            ExecutionProvider::Auto | ExecutionProvider::DirectMl | ExecutionProvider::Cpu => true,
            ExecutionProvider::Cuda => self.is_cuda_ready(),
        }
    }

    /// Resolves the effective runtime execution provider without mutating persisted `config.toml`.
    ///
    /// If `configured` is [`ExecutionProvider::Cuda`] on a machine where CUDA is not ready
    /// (for example a copied `config.toml`), returns [`ExecutionProvider::Auto`] so inference
    /// falls back cleanly to bundled `DirectML` or CPU.
    pub const fn effective_runtime_provider(
        &self,
        configured: ExecutionProvider,
    ) -> ExecutionProvider {
        match configured {
            ExecutionProvider::Cuda if !self.is_cuda_ready() => ExecutionProvider::Auto,
            other => other,
        }
    }

    /// Resolves which execution provider should appear selected in Settings without corrupting
    /// a persisted `config.toml` that specifies `cuda` on an unready machine.
    pub const fn display_selected_provider(
        &self,
        configured: ExecutionProvider,
    ) -> ExecutionProvider {
        self.effective_runtime_provider(configured)
    }
}

/// Static pinned specification for one official upstream archive in the CUDA runtime pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaRuntimeArchiveSpec {
    /// Stable archive identifier referenced by [`CudaRuntimeDllSpec::archive_id`].
    pub id: &'static str,
    /// Concise English archive name for Settings install progress.
    pub display_name: &'static str,
    /// Pinned upstream archive version.
    pub version: &'static str,
    /// Official archive filename (also accepted during offline archive-folder import).
    pub file_name: &'static str,
    /// Official login-free HTTPS download URL.
    pub url: &'static str,
    /// Exact expected archive size in bytes.
    pub size_bytes: u64,
    /// Pinned 64-character lowercase hexadecimal SHA-256 digest of the archive.
    pub sha256: &'static str,
}

/// Static pinned specification for one allowlisted DLL extracted into `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaRuntimeDllSpec {
    /// Canonical extracted DLL basename.
    pub file_name: &'static str,
    /// Source archive identifier matching [`CudaRuntimeArchiveSpec::id`].
    pub archive_id: &'static str,
    /// Exact expected extracted DLL size in bytes.
    pub size_bytes: u64,
    /// Pinned 64-character lowercase hexadecimal SHA-256 digest of the extracted DLL.
    pub sha256: &'static str,
}

/// All 5 pinned official login-free upstream archives for the isolated CUDA runtime pack
/// (`1,613,020,677` bytes total download).
pub const CUDA_RUNTIME_ARCHIVES: &[CudaRuntimeArchiveSpec] = &[
    CudaRuntimeArchiveSpec {
        id: "ort-gpu-windows",
        display_name: "ONNX Runtime GPU (Windows)",
        version: "1.24.4",
        file_name: "microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.4/microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg",
        size_bytes: 172_417_405,
        sha256: "e897a13d318483e71e1eef91005634846201ab50bc6a582ae913dc5a6ccc0240",
    },
    CudaRuntimeArchiveSpec {
        id: "cuda-cudart",
        display_name: "NVIDIA CUDA Runtime (cudart)",
        version: "12.8.90",
        file_name: "cuda_cudart-windows-x86_64-12.8.90-archive.zip",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip",
        size_bytes: 3_037_735,
        sha256: "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b",
    },
    CudaRuntimeArchiveSpec {
        id: "libcublas",
        display_name: "NVIDIA cuBLAS",
        version: "12.8.4.1",
        file_name: "libcublas-windows-x86_64-12.8.4.1-archive.zip",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip",
        size_bytes: 563_660_944,
        sha256: "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa",
    },
    CudaRuntimeArchiveSpec {
        id: "libcufft",
        display_name: "NVIDIA cuFFT",
        version: "11.3.3.83",
        file_name: "libcufft-windows-x86_64-11.3.3.83-archive.zip",
        url: "https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.3.83-archive.zip",
        size_bytes: 190_568_498,
        sha256: "cc6e0ba958cf23387b462017a24464c72bd901549046133f3d1ebcc3d7444c90",
    },
    CudaRuntimeArchiveSpec {
        id: "cudnn",
        display_name: "NVIDIA cuDNN (CUDA 12)",
        version: "9.10.2.21",
        file_name: "cudnn-windows-x86_64-9.10.2.21_cuda12-archive.zip",
        url: "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.10.2.21_cuda12-archive.zip",
        size_bytes: 683_336_095,
        sha256: "c1a4567d822ebda7373fa1f19255dff4942302de741f830160b6c7d1fb31af23",
    },
];

/// All 14 pinned allowlisted DLLs extracted into `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
///
/// Strictly omits the unused 269.36 MiB `cudnn_adv64_9.dll`.
pub const CUDA_RUNTIME_DLLS: &[CudaRuntimeDllSpec] = &[
    CudaRuntimeDllSpec {
        file_name: "onnxruntime.dll",
        archive_id: "ort-gpu-windows",
        size_bytes: 14_430_752,
        sha256: "3b46571d12a9567791a42a2b2967a79c4e2e957aacdba09a2ddb4fb391707baa",
    },
    CudaRuntimeDllSpec {
        file_name: "onnxruntime_providers_shared.dll",
        archive_id: "ort-gpu-windows",
        size_bytes: 22_040,
        sha256: "1bcbad19d14bc8395c1422c752e9e4cdd79e316e2582cdcd767bb8f500cdae99",
    },
    CudaRuntimeDllSpec {
        file_name: "onnxruntime_providers_cuda.dll",
        archive_id: "ort-gpu-windows",
        size_bytes: 275_606_552,
        sha256: "ce1c698cae708fd4ed9ab36eddf256213df40779d0806d20f32132c5d422da72",
    },
    CudaRuntimeDllSpec {
        file_name: "cudart64_12.dll",
        archive_id: "cuda-cudart",
        size_bytes: 573_952,
        sha256: "c2c9a9c22a9bcba90e261825968836787b331038047a26770cffb7a583c28344",
    },
    CudaRuntimeDllSpec {
        file_name: "cublas64_12.dll",
        archive_id: "libcublas",
        size_bytes: 113_716_224,
        sha256: "9513540e4ec4c51ee9e7304138c2cc255c29a8c181f9e80c38efa25738becd99",
    },
    CudaRuntimeDllSpec {
        file_name: "cublasLt64_12.dll",
        archive_id: "libcublas",
        size_bytes: 674_667_520,
        sha256: "b199d1ff892a81b7fd3d57ba1781549609b41500b36008fef326038393ad46c7",
    },
    CudaRuntimeDllSpec {
        file_name: "cufft64_11.dll",
        archive_id: "libcufft",
        size_bytes: 276_121_600,
        sha256: "f4fea9227b14843894ad5436725f9638b172171142c95291fc6ae7a493248221",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn64_9.dll",
        archive_id: "cudnn",
        size_bytes: 266_288,
        sha256: "9edbcdff73b0af070eb160b2ce66e59feca04aa017351d8eedcc5e8e149967d2",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_graph64_9.dll",
        archive_id: "cudnn",
        size_bytes: 2_420_256,
        sha256: "a933efeb280a3252297f92d79f7e83003bcbc6f665872d11645d1dbbab9cb598",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_ops64_9.dll",
        archive_id: "cudnn",
        size_bytes: 126_508_576,
        sha256: "851d8f4191a24b322b0be738d191a3159455f0da4db47a19f5cc7ad6e55edf61",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_heuristic64_9.dll",
        archive_id: "cudnn",
        size_bytes: 56_823_328,
        sha256: "458175f12771a35de0ea39c04250d727c2424d42a7ffe0bc987ae81204748fba",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_engines_precompiled64_9.dll",
        archive_id: "cudnn",
        size_bytes: 513_926_688,
        sha256: "ebc2c1f74366b029a4350f7f9a3b109ccd5aa9b4ae02527950793dd29f7b74fb",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_engines_runtime_compiled64_9.dll",
        archive_id: "cudnn",
        size_bytes: 20_201_008,
        sha256: "93ab6351ca0f2b6ca842f83d284e56c427525778c14657229801a13cf8121bd8",
    },
    CudaRuntimeDllSpec {
        file_name: "cudnn_cnn64_9.dll",
        archive_id: "cudnn",
        size_bytes: 4_618_272,
        sha256: "3f03dec3b81f137f049e1d1c06ff469248eef54ff9424b3b9045fc0f69559d1a",
    },
];

const fn sum_archive_bytes(archives: &[CudaRuntimeArchiveSpec]) -> u64 {
    let mut total = 0_u64;
    let mut idx = 0;
    while idx < archives.len() {
        total = total.saturating_add(archives[idx].size_bytes);
        idx += 1;
    }
    total
}

const fn sum_dll_bytes(dlls: &[CudaRuntimeDllSpec]) -> u64 {
    let mut total = 0_u64;
    let mut idx = 0;
    while idx < dlls.len() {
        total = total.saturating_add(dlls[idx].size_bytes);
        idx += 1;
    }
    total
}

/// Exact combined download size across all 5 pinned CUDA runtime archives (`1,613,020,677` bytes).
pub const CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES: u64 = sum_archive_bytes(CUDA_RUNTIME_ARCHIVES);

/// Exact combined extracted size across all 14 pinned CUDA runtime DLLs (`2,079,903,056` bytes).
pub const CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES: u64 = sum_dll_bytes(CUDA_RUNTIME_DLLS);

/// Looks up a pinned [`CudaRuntimeArchiveSpec`] by its stable archive ID.
pub fn find_cuda_archive(id: &str) -> Option<&'static CudaRuntimeArchiveSpec> {
    CUDA_RUNTIME_ARCHIVES
        .iter()
        .find(|archive| archive.id == id)
}

/// Looks up a pinned [`CudaRuntimeArchiveSpec`] by exact case-insensitive archive filename.
pub fn find_cuda_archive_by_file_name(file_name: &str) -> Option<&'static CudaRuntimeArchiveSpec> {
    CUDA_RUNTIME_ARCHIVES
        .iter()
        .find(|archive| archive.file_name.eq_ignore_ascii_case(file_name))
}

/// Looks up a pinned [`CudaRuntimeDllSpec`] by exact case-insensitive DLL basename.
pub fn find_cuda_dll(file_name: &str) -> Option<&'static CudaRuntimeDllSpec> {
    CUDA_RUNTIME_DLLS
        .iter()
        .find(|dll| dll.file_name.eq_ignore_ascii_case(file_name))
}

/// Returns an iterator over all pinned DLLs extracted from `archive_id`.
pub fn cuda_dlls_for_archive(
    archive_id: &str,
) -> impl Iterator<Item = &'static CudaRuntimeDllSpec> {
    CUDA_RUNTIME_DLLS
        .iter()
        .filter(move |dll| dll.archive_id == archive_id)
}

/// Verified DLL entry stored inside `%LOCALAPPDATA%\Audex\runtimes\cuda\manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledCudaDllRecord {
    /// Canonical DLL basename inside the CUDA runtime directory.
    pub file_name: String,
    /// Verified file size in bytes.
    pub size_bytes: u64,
    /// Verified 64-character hexadecimal SHA-256 digest.
    pub sha256: String,
}

/// Manifest stored as `manifest.json` inside `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledCudaRuntimeManifest {
    /// Installed CUDA runtime pack version (`CUDA_RUNTIME_PACK_VERSION`).
    pub version: String,
    /// Verified total installed byte size across all 14 DLLs.
    pub installed_bytes: u64,
    /// Verified DLL records present in the runtime directory.
    pub files: Vec<InstalledCudaDllRecord>,
}

impl InstalledCudaRuntimeManifest {
    /// Builds the canonical manifest matching all 14 pinned DLLs in [`CUDA_RUNTIME_DLLS`].
    pub fn pinned() -> Self {
        Self {
            version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
            installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            files: CUDA_RUNTIME_DLLS
                .iter()
                .map(|dll| InstalledCudaDllRecord {
                    file_name: dll.file_name.to_owned(),
                    size_bytes: dll.size_bytes,
                    sha256: dll.sha256.to_owned(),
                })
                .collect(),
        }
    }

    /// Validates that this manifest matches [`CUDA_RUNTIME_PACK_VERSION`] and contains the exact
    /// set of all 14 pinned DLLs with matching `size_bytes`, case-insensitive 64-char hex `sha256`,
    /// safe filenames, and consistent `installed_bytes`.
    pub fn validate_manifest(&self) -> Result<(), String> {
        self.validate_against(CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_DLLS)
    }

    /// Validates that this manifest matches `expected_version` and contains the exact set of
    /// allowlisted DLLs in `expected_dlls` with matching `size_bytes`, case-insensitive 64-char
    /// hex `sha256`, safe filenames, and consistent `installed_bytes`.
    pub fn validate_against(
        &self,
        expected_version: &str,
        expected_dlls: &[CudaRuntimeDllSpec],
    ) -> Result<(), String> {
        if self.version != expected_version {
            return Err(format!(
                "CUDA runtime manifest version '{}' does not match required version '{expected_version}'.",
                self.version
            ));
        }

        if self.files.len() != expected_dlls.len() {
            return Err(format!(
                "CUDA runtime manifest lists {} DLLs; expected exactly {}.",
                self.files.len(),
                expected_dlls.len()
            ));
        }

        let mut seen = HashSet::with_capacity(self.files.len());
        let mut total_bytes = 0_u64;

        for record in &self.files {
            validate_filename(&record.file_name).map_err(|err| {
                format!(
                    "CUDA runtime manifest contains unsafe filename '{}': {err}",
                    record.file_name
                )
            })?;

            let lower_name = record.file_name.to_ascii_lowercase();
            if !seen.insert(lower_name) {
                return Err(format!(
                    "CUDA runtime manifest contains duplicate DLL entry '{}'.",
                    record.file_name
                ));
            }

            let Some(expected) = expected_dlls
                .iter()
                .find(|dll| dll.file_name.eq_ignore_ascii_case(&record.file_name))
            else {
                return Err(format!(
                    "CUDA runtime manifest contains unexpected DLL '{}'.",
                    record.file_name
                ));
            };

            if record.size_bytes != expected.size_bytes {
                return Err(format!(
                    "CUDA runtime DLL '{}' size mismatch: expected {} bytes, found {}.",
                    expected.file_name, expected.size_bytes, record.size_bytes
                ));
            }

            if !is_valid_sha256_hex_case_insensitive(&record.sha256)
                || !record.sha256.eq_ignore_ascii_case(expected.sha256)
            {
                return Err(format!(
                    "CUDA runtime DLL '{}' SHA-256 mismatch.",
                    expected.file_name
                ));
            }

            total_bytes = total_bytes.saturating_add(record.size_bytes);
        }

        let expected_total_bytes = expected_dlls
            .iter()
            .fold(0_u64, |acc, dll| acc.saturating_add(dll.size_bytes));
        if self.installed_bytes != total_bytes || total_bytes != expected_total_bytes {
            return Err(format!(
                "CUDA runtime manifest installed_bytes ({}) does not match expected total ({expected_total_bytes}).",
                self.installed_bytes
            ));
        }

        Ok(())
    }

    /// Parses and validates an [`InstalledCudaRuntimeManifest`] from JSON against the pinned spec.
    pub fn from_json(input: &str) -> Result<Self, String> {
        Self::from_json_with_spec(input, CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_DLLS)
    }

    /// Parses and validates an [`InstalledCudaRuntimeManifest`] from JSON against an explicit
    /// pack version and DLL allowlist.
    pub fn from_json_with_spec(
        input: &str,
        expected_version: &str,
        expected_dlls: &[CudaRuntimeDllSpec],
    ) -> Result<Self, String> {
        let manifest: Self = serde_json::from_str(input)
            .map_err(|err| format!("Invalid CUDA runtime manifest JSON: {err}"))?;
        manifest.validate_against(expected_version, expected_dlls)?;
        Ok(manifest)
    }

    /// Validates against the pinned spec and serializes this manifest as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, String> {
        self.to_json_pretty_with_spec(CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_DLLS)
    }

    /// Validates against an explicit pack version and DLL allowlist, then serializes as
    /// pretty-printed JSON.
    pub fn to_json_pretty_with_spec(
        &self,
        expected_version: &str,
        expected_dlls: &[CudaRuntimeDllSpec],
    ) -> Result<String, String> {
        self.validate_against(expected_version, expected_dlls)?;
        serde_json::to_string_pretty(self)
            .map_err(|err| format!("Failed to serialize CUDA runtime manifest JSON: {err}"))
    }

    /// Loads and validates an [`InstalledCudaRuntimeManifest`] from disk against the pinned spec.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        Self::load_from_file_with_spec(path, CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_DLLS)
    }

    /// Loads and validates an [`InstalledCudaRuntimeManifest`] from disk against an explicit
    /// pack version and DLL allowlist.
    pub fn load_from_file_with_spec(
        path: &Path,
        expected_version: &str,
        expected_dlls: &[CudaRuntimeDllSpec],
    ) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|err| {
            format!(
                "Failed to read CUDA runtime manifest '{}': {err}",
                path.display()
            )
        })?;
        Self::from_json_with_spec(&raw, expected_version, expected_dlls)
    }

    /// Validates against the pinned spec and atomically persists this manifest to disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        self.save_to_file_with_spec(path, CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_DLLS)
    }

    /// Validates against an explicit pack version and DLL allowlist, then atomically persists
    /// this manifest to disk.
    pub fn save_to_file_with_spec(
        &self,
        path: &Path,
        expected_version: &str,
        expected_dlls: &[CudaRuntimeDllSpec],
    ) -> Result<(), String> {
        let serialized = self.to_json_pretty_with_spec(expected_version, expected_dlls)?;
        write_file_atomic(path, serialized.as_bytes()).map_err(|(err_path, err)| {
            format!(
                "Failed to write CUDA runtime manifest '{}': {err}",
                err_path.display()
            )
        })
    }
}

/// Validates that `path` is a safe local absolute directory path for isolated CUDA runtime storage.
///
/// Rejects empty paths, relative paths, UNC or device prefixes, parent traversal (`..`),
/// `.` segments, filesystem roots, NUL/control bytes, and Windows reserved device names.
pub fn validate_cuda_runtime_dir(path: &Path) -> Result<(), String> {
    validate_local_dir_path(path, false, "CUDA runtime directory")
}

/// Validates that `path` is a safe local absolute directory path for read-only offline CUDA
/// runtime pack import.
///
/// Permits local drive roots (such as `E:\`) while still rejecting empty paths, relative paths,
/// UNC or device prefixes, parent traversal (`..`), `.` segments, NUL/control bytes, and Windows
/// reserved device names.
pub fn validate_cuda_offline_source_dir(path: &Path) -> Result<(), String> {
    validate_local_dir_path(path, true, "CUDA offline source directory")
}

fn validate_local_dir_path(path: &Path, allow_root: bool, label: &str) -> Result<(), String> {
    let invalid = |reason: &str| format!("Unsafe {label} path '{}': {reason}", path.display());

    if path.as_os_str().is_empty() {
        return Err(invalid("path cannot be empty."));
    }

    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(invalid("path cannot contain NUL bytes."));
    }

    if is_unc_or_device_path(path) {
        return Err(invalid("UNC and Windows device prefixes are not allowed."));
    }

    if !path.is_absolute() {
        return Err(invalid("path must be an absolute local path."));
    }

    if let Some(raw) = path.to_str() {
        if raw.trim().is_empty() {
            return Err(invalid("path cannot be whitespace."));
        }
        if raw.chars().any(|ch| ch == '\0' || ch.is_control()) {
            return Err(invalid("path cannot contain control or NUL characters."));
        }
        if raw
            .split(['\\', '/'])
            .any(|segment| segment == "." || segment == "..")
        {
            return Err(invalid(
                "path cannot contain '.' or parent traversal ('..') segments.",
            ));
        }
    }

    if !allow_root && path.parent().is_none() {
        return Err(invalid("path cannot be a filesystem root."));
    }

    let mut has_normal = false;
    let mut has_disk_prefix = false;
    for component in path.components() {
        match component {
            Component::ParentDir | Component::CurDir => {
                return Err(invalid(
                    "path cannot contain '.' or parent traversal ('..') segments.",
                ));
            }
            Component::Prefix(prefix) => {
                if matches!(prefix.kind(), Prefix::Disk(_)) {
                    has_disk_prefix = true;
                } else {
                    return Err(invalid("only local drive prefixes are allowed."));
                }
            }
            Component::Normal(segment) => {
                has_normal = true;
                if let Some(seg) = segment.to_str()
                    && (seg.chars().any(|ch| ch == '\0' || ch.is_control())
                        || is_windows_reserved_name(seg))
                {
                    return Err(invalid(
                        "path contains a control character or Windows reserved device name.",
                    ));
                }
            }
            Component::RootDir => {}
        }
    }

    if !allow_root && !has_normal {
        return Err(invalid("path cannot be a filesystem root."));
    }

    if cfg!(windows) && !has_disk_prefix {
        return Err(invalid(
            "Windows runtime path must include a local drive letter.",
        ));
    }

    Ok(())
}

/// Validates a ZIP archive entry path against zip-slip traversal attacks and returns its safe
/// file basename (or `Ok(None)` for safe directory entries).
///
/// Rejects empty entries, leading path separators (`/` or `\`), `..` or `.` segments, empty
/// interior segments, drive/stream colons (`:`), NUL (`\0`), and control characters.
pub fn parse_safe_zip_entry_basename(
    zip_entry_name: &str,
    is_dir: bool,
) -> Result<Option<&str>, &'static str> {
    if zip_entry_name.is_empty()
        || zip_entry_name.starts_with(['/', '\\'])
        || zip_entry_name.contains("..")
        || zip_entry_name.contains(':')
        || zip_entry_name
            .chars()
            .any(|ch| ch == '\0' || ch.is_control())
    {
        return Err("ZIP entry path contains unsafe traversal, prefix, or control characters.");
    }

    let trimmed = zip_entry_name.trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return Err("ZIP entry path cannot be empty.");
    }

    let mut basename = None;
    for segment in trimmed.split(['/', '\\']) {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err("ZIP entry path contains an empty, '.', or '..' segment.");
        }
        basename = Some(segment);
    }

    if is_dir || zip_entry_name.ends_with(['/', '\\']) {
        return Ok(None);
    }

    basename.ok_or("ZIP entry path has no filename.").map(Some)
}

/// Validates a ZIP archive entry path against zip-slip attacks and matches its basename against
/// the 14 pinned allowlisted DLLs in [`CUDA_RUNTIME_DLLS`].
///
/// Rejects any entry containing `..`, NUL (`\0`), control characters, drive/stream colons (`:`),
/// leading or trailing path separators (`/` or `\`), or `.`/`..` segments. Returns `None` for any
/// non-allowlisted file (including `cudnn_adv64_9.dll`, SDK headers, and license files).
pub fn extract_allowlisted_dll_name(zip_entry_name: &str) -> Option<&'static CudaRuntimeDllSpec> {
    let file_name = parse_safe_zip_entry_basename(zip_entry_name, false).ok()??;
    if validate_filename(file_name).is_err() {
        return None;
    }

    find_cuda_dll(file_name)
}

/// Formats a byte count using binary IEC thresholds (`B`, `KB`, `MB`, `GB`) matching `Settings -> Models`.
#[allow(clippy::cast_precision_loss)]
pub fn format_binary_size_bytes(bytes: u64) -> String {
    let mib = bytes as f64 / MIB as f64;
    if mib >= 1023.95 {
        return format!("{:.2} GB", bytes as f64 / GIB as f64);
    }
    if bytes >= MIB {
        return format!("{mib:.1} MB");
    }
    if bytes >= KIB {
        let kib = bytes as f64 / KIB as f64;
        if kib >= 1023.95 {
            return format!("{mib:.1} MB");
        }
        return format!("{kib:.1} KB");
    }
    format!("{bytes} B")
}

/// Formats dedicated GPU VRAM bytes as a concise English string (for example `"12.0 GB VRAM"`).
#[allow(clippy::cast_precision_loss)]
pub fn format_vram_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 MB VRAM".to_owned();
    }
    let mib = bytes as f64 / MIB as f64;
    if mib >= 1023.5 {
        return format!("{:.1} GB VRAM", bytes as f64 / GIB as f64);
    }
    if bytes >= MIB {
        return format!("{mib:.0} MB VRAM");
    }
    "< 1 MB VRAM".to_owned()
}

fn is_valid_sha256_hex_case_insensitive(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use crate::catalog::is_valid_sha256_hex;

    use super::*;

    fn nvidia_rtx_4080() -> GpuAdapterInfo {
        GpuAdapterInfo {
            name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
            vendor: GpuVendor::Nvidia,
            dedicated_vram_bytes: 12 * GIB,
        }
    }

    fn amd_rx_7900() -> GpuAdapterInfo {
        GpuAdapterInfo {
            name: "AMD Radeon RX 7900 XTX".to_owned(),
            vendor: GpuVendor::Amd,
            dedicated_vram_bytes: 24 * GIB,
        }
    }

    fn intel_uhd() -> GpuAdapterInfo {
        GpuAdapterInfo {
            name: "Intel(R) UHD Graphics".to_owned(),
            vendor: GpuVendor::Intel,
            dedicated_vram_bytes: 128 * MIB,
        }
    }

    #[test]
    fn classifies_known_and_unknown_pci_vendor_ids() {
        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_NVIDIA),
            GpuVendor::Nvidia
        );
        assert_eq!(GpuVendor::Nvidia.pci_vendor_id(), PCI_VENDOR_ID_NVIDIA);
        assert_eq!(GpuVendor::Nvidia.display_name(), "NVIDIA");

        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_AMD),
            GpuVendor::Amd
        );
        assert_eq!(GpuVendor::Amd.pci_vendor_id(), PCI_VENDOR_ID_AMD);

        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_INTEL),
            GpuVendor::Intel
        );
        assert_eq!(GpuVendor::Intel.pci_vendor_id(), PCI_VENDOR_ID_INTEL);

        assert_eq!(
            GpuVendor::from_pci_vendor_id(0x1414),
            GpuVendor::Other(0x1414)
        );
        assert_eq!(GpuVendor::Other(0x1414).pci_vendor_id(), 0x1414);
        assert_eq!(GpuVendor::Other(0x1414).display_name(), "Other");
    }

    #[test]
    fn formats_vram_and_binary_sizes_cleanly() {
        assert_eq!(format_vram_bytes(0), "0 MB VRAM");
        assert_eq!(format_vram_bytes(512 * KIB), "< 1 MB VRAM");
        assert_eq!(format_vram_bytes(128 * MIB), "128 MB VRAM");
        assert_eq!(format_vram_bytes(512 * MIB), "512 MB VRAM");
        assert_eq!(format_vram_bytes(GIB), "1.0 GB VRAM");
        assert_eq!(format_vram_bytes(12 * GIB), "12.0 GB VRAM");
        // Real DXGI RTX 4080 Laptop reported dedicated VRAM (~11.994 GiB) rounds cleanly to 12.0 GB VRAM.
        assert_eq!(format_vram_bytes(12_878_610_432), "12.0 GB VRAM");

        assert_eq!(format_binary_size_bytes(0), "0 B");
        assert_eq!(format_binary_size_bytes(512), "512 B");
        assert_eq!(format_binary_size_bytes(1536), "1.5 KB");
        assert_eq!(format_binary_size_bytes(172_417_405), "164.4 MB");
        assert_eq!(format_binary_size_bytes(GIB), "1.00 GB");
        assert_eq!(
            format_binary_size_bytes(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
            "1.50 GB"
        );
        assert_eq!(
            format_binary_size_bytes(CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES),
            "1.94 GB"
        );
    }

    #[test]
    fn pinned_cuda_runtime_manifest_constants_are_exact_and_valid() {
        assert_eq!(CUDA_RUNTIME_ARCHIVES.len(), 5);
        assert_eq!(CUDA_RUNTIME_DLLS.len(), 14);
        assert_eq!(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES, 1_613_020_677);
        assert_eq!(CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, 2_079_903_056);
        assert_eq!(CUDA_RUNTIME_MIN_NVIDIA_DRIVER, "528.33");
        assert!(CUDA_RUNTIME_LICENSE_NOTICE.contains("NVIDIA CUDA / cuDNN EULAs"));
        assert!(CUDA_RUNTIME_LICENSE_NOTICE.contains("Never downloads automatically"));

        let mut archive_ids = HashSet::new();
        let mut archive_sum = 0_u64;
        for archive in CUDA_RUNTIME_ARCHIVES {
            assert!(
                archive_ids.insert(archive.id),
                "duplicate archive id '{}'",
                archive.id
            );
            assert!(archive.url.starts_with("https://"));
            assert!(archive.size_bytes > 0);
            assert!(
                is_valid_sha256_hex(archive.sha256),
                "archive '{}' SHA-256 must be valid 64-char lowercase hex",
                archive.id
            );
            archive_sum += archive.size_bytes;
        }
        assert_eq!(archive_sum, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES);

        let mut dll_names = HashSet::new();
        let mut dll_sum = 0_u64;
        for dll in CUDA_RUNTIME_DLLS {
            assert!(
                dll_names.insert(dll.file_name.to_ascii_lowercase()),
                "duplicate DLL '{}'",
                dll.file_name
            );
            assert!(
                find_cuda_archive(dll.archive_id).is_some(),
                "DLL '{}' references unknown archive '{}'",
                dll.file_name,
                dll.archive_id
            );
            assert!(dll.size_bytes > 0);
            assert!(
                is_valid_sha256_hex(dll.sha256),
                "DLL '{}' SHA-256 must be valid 64-char lowercase hex",
                dll.file_name
            );
            assert!(
                !dll.file_name.eq_ignore_ascii_case("cudnn_adv64_9.dll"),
                "unused 269 MiB cudnn_adv64_9.dll must be excluded"
            );
            dll_sum += dll.size_bytes;
        }
        assert_eq!(dll_sum, CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES);
        assert!(find_cuda_dll("cudnn_adv64_9.dll").is_none());
        assert_eq!(cuda_dlls_for_archive("ort-gpu-windows").count(), 3);
        assert_eq!(cuda_dlls_for_archive("cuda-cudart").count(), 1);
        assert_eq!(cuda_dlls_for_archive("libcublas").count(), 2);
        assert_eq!(cuda_dlls_for_archive("libcufft").count(), 1);
        assert_eq!(cuda_dlls_for_archive("cudnn").count(), 7);
    }

    #[test]
    fn primary_adapter_prefers_nvidia_then_highest_vram_then_first() {
        let hybrid = HardwareProbeResult::from_probe(
            vec![intel_uhd(), nvidia_rtx_4080()],
            true,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert_eq!(
            hybrid.detected_gpu_summary(),
            "NVIDIA GeForce RTX 4080 Laptop GPU (12.0 GB VRAM)"
        );

        let multi_nvidia = HardwareProbeResult::from_probe(
            vec![
                GpuAdapterInfo {
                    name: "NVIDIA GeForce GTX 1650".to_owned(),
                    vendor: GpuVendor::Nvidia,
                    dedicated_vram_bytes: 4 * GIB,
                },
                nvidia_rtx_4080(),
            ],
            true,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert_eq!(
            multi_nvidia.primary_adapter().map(|a| a.name.as_str()),
            Some("NVIDIA GeForce RTX 4080 Laptop GPU")
        );

        let amd_plus_intel = HardwareProbeResult::from_probe(
            vec![intel_uhd(), amd_rx_7900()],
            false,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert_eq!(
            amd_plus_intel.detected_gpu_summary(),
            "AMD Radeon RX 7900 XTX (24.0 GB VRAM)"
        );

        let zero_vram_pair = HardwareProbeResult::from_probe(
            vec![
                GpuAdapterInfo {
                    name: "Intel Iris Xe Graphics".to_owned(),
                    vendor: GpuVendor::Intel,
                    dedicated_vram_bytes: 0,
                },
                GpuAdapterInfo {
                    name: "Secondary Adapter".to_owned(),
                    vendor: GpuVendor::Other(0x9999),
                    dedicated_vram_bytes: 0,
                },
            ],
            false,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert_eq!(
            zero_vram_pair.detected_gpu_summary(),
            "Intel Iris Xe Graphics (0 MB VRAM)"
        );

        let cpu = HardwareProbeResult::cpu_only();
        assert!(cpu.primary_adapter().is_none());
        assert_eq!(
            cpu.detected_gpu_summary(),
            "No discrete GPU detected (CPU fallback)"
        );
    }

    #[test]
    fn provider_options_cover_nvidia_ready_not_installed_installing_and_no_driver() {
        let nvidia_ready = HardwareProbeResult::from_probe(
            vec![intel_uhd(), nvidia_rtx_4080()],
            true,
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        );
        assert!(nvidia_ready.is_cuda_ready());
        assert!(nvidia_ready.is_provider_selectable(ExecutionProvider::Cuda));
        assert_eq!(
            nvidia_ready.effective_runtime_provider(ExecutionProvider::Cuda),
            ExecutionProvider::Cuda
        );
        assert_eq!(
            nvidia_ready.display_selected_provider(ExecutionProvider::Cuda),
            ExecutionProvider::Cuda
        );
        let opts = nvidia_ready.provider_options();
        assert_eq!(opts[0].provider, ExecutionProvider::Auto);
        assert_eq!(opts[0].label, "Auto (CUDA + CPU)");
        assert!(opts[0].selectable);
        assert_eq!(opts[1].provider, ExecutionProvider::DirectMl);
        assert_eq!(opts[1].label, "DirectML (Available)");
        assert!(opts[1].selectable);
        assert_eq!(opts[2].provider, ExecutionProvider::Cuda);
        assert_eq!(opts[2].label, "CUDA (Ready)");
        assert!(opts[2].selectable);
        assert_eq!(opts[3].provider, ExecutionProvider::Cpu);
        assert_eq!(opts[3].label, "CPU");
        assert!(opts[3].selectable);

        let nvidia_not_installed = HardwareProbeResult::from_probe(
            vec![nvidia_rtx_4080()],
            true,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert!(!nvidia_not_installed.is_cuda_ready());
        assert!(!nvidia_not_installed.is_provider_selectable(ExecutionProvider::Cuda));
        let opts = nvidia_not_installed.provider_options();
        assert_eq!(opts[0].label, "Auto (DirectML + CPU)");
        assert_eq!(
            opts[2].label,
            "CUDA (Not installed \u{2014} install pack below)"
        );
        assert!(!opts[2].selectable);

        let nvidia_installing = HardwareProbeResult::from_probe(
            vec![nvidia_rtx_4080()],
            true,
            true,
            CudaRuntimeState::Installing {
                stage: "Downloading NVIDIA cuDNN".to_owned(),
                archive_index: 5,
                archive_count: 5,
                bytes_downloaded: 1_200_000_000,
                total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
            },
        );
        assert!(!nvidia_installing.is_cuda_ready());
        assert!(nvidia_installing.cuda_runtime.is_installing());
        let opts = nvidia_installing.provider_options();
        assert_eq!(opts[0].label, "Auto (DirectML + CPU)");
        assert_eq!(
            opts[2].label,
            "CUDA (Not installed \u{2014} install pack below)"
        );
        assert!(!opts[2].selectable);

        let nvidia_no_driver = HardwareProbeResult::from_probe(
            vec![nvidia_rtx_4080()],
            false,
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        );
        assert!(!nvidia_no_driver.is_cuda_ready());
        let opts = nvidia_no_driver.provider_options();
        assert_eq!(opts[0].label, "Auto (DirectML + CPU)");
        assert_eq!(opts[2].label, "CUDA (NVIDIA driver required)");
        assert!(!opts[2].selectable);
    }

    #[test]
    fn provider_options_cover_amd_intel_and_cpu_only_systems() {
        for probe in [
            HardwareProbeResult::from_probe(
                vec![amd_rx_7900()],
                false,
                true,
                CudaRuntimeState::NotInstalled,
            ),
            HardwareProbeResult::from_probe(
                vec![intel_uhd()],
                false,
                true,
                CudaRuntimeState::NotInstalled,
            ),
        ] {
            assert!(!probe.has_nvidia_gpu);
            assert!(!probe.is_cuda_ready());
            let opts = probe.provider_options();
            assert_eq!(opts[0].label, "Auto (DirectML + CPU)");
            assert!(opts[0].selectable);
            assert_eq!(opts[1].label, "DirectML (Available)");
            assert!(opts[1].selectable);
            assert_eq!(opts[2].label, "CUDA (Requires NVIDIA GPU)");
            assert!(!opts[2].selectable);
            assert_eq!(opts[3].label, "CPU");
            assert!(opts[3].selectable);
        }

        let cpu_only = HardwareProbeResult::cpu_only();
        assert!(!cpu_only.is_cuda_ready());
        let opts = cpu_only.provider_options();
        assert_eq!(opts[0].label, "Auto (CPU only)");
        assert!(opts[0].selectable);
        assert_eq!(
            opts[1].label,
            "DirectML (Unavailable \u{2014} CPU fallback)"
        );
        assert!(opts[1].selectable);
        assert_eq!(opts[2].label, "CUDA (Requires NVIDIA GPU)");
        assert!(!opts[2].selectable);
        assert_eq!(opts[3].label, "CPU");
        assert!(opts[3].selectable);
    }

    #[test]
    fn effective_and_display_provider_fall_back_from_cuda_when_unready() {
        let amd_probe = HardwareProbeResult::from_probe(
            vec![amd_rx_7900()],
            false,
            true,
            CudaRuntimeState::NotInstalled,
        );
        assert_eq!(
            amd_probe.effective_runtime_provider(ExecutionProvider::Cuda),
            ExecutionProvider::Auto
        );
        assert_eq!(
            amd_probe.display_selected_provider(ExecutionProvider::Cuda),
            ExecutionProvider::Auto
        );
        assert_eq!(
            amd_probe.effective_runtime_provider(ExecutionProvider::DirectMl),
            ExecutionProvider::DirectMl
        );
        assert_eq!(
            amd_probe.effective_runtime_provider(ExecutionProvider::Cpu),
            ExecutionProvider::Cpu
        );
        assert_eq!(
            amd_probe.effective_runtime_provider(ExecutionProvider::Auto),
            ExecutionProvider::Auto
        );
    }

    #[test]
    fn installed_cuda_runtime_manifest_validates_case_insensitive_hex_and_rejects_tampering() {
        let mut manifest = InstalledCudaRuntimeManifest::pinned();
        manifest.validate_manifest().expect("pinned manifest valid");

        // Case-insensitive hex digests are accepted.
        manifest.files[0].sha256 = manifest.files[0].sha256.to_ascii_uppercase();
        manifest
            .validate_manifest()
            .expect("uppercase hex digest valid");

        // Round-trip via file persistence.
        let temp = tempfile::tempdir().expect("tempdir");
        let manifest_path = temp.path().join(CUDA_RUNTIME_MANIFEST_FILE_NAME);
        manifest.save_to_file(&manifest_path).expect("save");
        let loaded = InstalledCudaRuntimeManifest::load_from_file(&manifest_path).expect("load");
        assert_eq!(loaded, manifest);

        // Wrong version rejected.
        let mut bad_version = InstalledCudaRuntimeManifest::pinned();
        bad_version.version = "ort-1.23.0-cuda-12.4".to_owned();
        assert!(bad_version.validate_manifest().is_err());

        // Missing DLL rejected.
        let mut missing_dll = InstalledCudaRuntimeManifest::pinned();
        missing_dll.files.pop();
        assert!(missing_dll.validate_manifest().is_err());

        // Extra unallowlisted DLL (`cudnn_adv64_9.dll`) rejected.
        let mut extra_dll = InstalledCudaRuntimeManifest::pinned();
        extra_dll.files.push(InstalledCudaDllRecord {
            file_name: "cudnn_adv64_9.dll".to_owned(),
            size_bytes: 282_444_800,
            sha256: "a".repeat(64),
        });
        assert!(extra_dll.validate_manifest().is_err());

        // Duplicate DLL replacing another rejected.
        let mut duplicate = InstalledCudaRuntimeManifest::pinned();
        duplicate.files[13] = duplicate.files[0].clone();
        assert!(duplicate.validate_manifest().is_err());

        // Size mismatch rejected.
        let mut bad_size = InstalledCudaRuntimeManifest::pinned();
        bad_size.files[0].size_bytes += 1;
        assert!(bad_size.validate_manifest().is_err());

        // SHA-256 mismatch rejected.
        let mut bad_hash = InstalledCudaRuntimeManifest::pinned();
        bad_hash.files[0].sha256 = "0".repeat(64);
        assert!(bad_hash.validate_manifest().is_err());

        // Mismatched total installed_bytes rejected.
        let mut bad_total = InstalledCudaRuntimeManifest::pinned();
        bad_total.installed_bytes -= 1;
        assert!(bad_total.validate_manifest().is_err());
    }

    #[test]
    fn cuda_runtime_state_serde_round_trips_all_variants() {
        let states = [
            CudaRuntimeState::NotInstalled,
            CudaRuntimeState::Installing {
                stage: "Extracting cudnn".to_owned(),
                archive_index: 5,
                archive_count: 5,
                bytes_downloaded: 123_456,
                total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
            },
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
            CudaRuntimeState::Error("Network timeout".to_owned()),
        ];

        for state in states {
            let json = serde_json::to_string(&state).expect("serialize state");
            let parsed: CudaRuntimeState = serde_json::from_str(&json).expect("deserialize state");
            assert_eq!(parsed, state);
        }
    }

    #[rstest]
    #[case("runtimes/win-x64/native/onnxruntime.dll", Some("onnxruntime.dll"))]
    #[case(
        "runtimes\\win-x64\\native\\ONNXRUNTIME_PROVIDERS_CUDA.DLL",
        Some("onnxruntime_providers_cuda.dll")
    )]
    #[case(
        "cuda_cudart-windows-x86_64-12.8.90-archive/bin/cudart64_12.dll",
        Some("cudart64_12.dll")
    )]
    #[case(
        "cudnn-windows-x86_64-9.10.2.21_cuda12-archive/bin/12.8/cudnn_cnn64_9.dll",
        Some("cudnn_cnn64_9.dll")
    )]
    #[case("cudart64_12.dll", Some("cudart64_12.dll"))]
    #[case("bin/cudnn_adv64_9.dll", None)]
    #[case("include/cuda_runtime.h", None)]
    #[case("../cudart64_12.dll", None)]
    #[case("bin/../cudart64_12.dll", None)]
    #[case("..\\cudart64_12.dll", None)]
    #[case("C:\\cudart64_12.dll", None)]
    #[case("C:/bin/cudart64_12.dll", None)]
    #[case("c:cudart64_12.dll", None)]
    #[case("/bin/cudart64_12.dll", None)]
    #[case("\\bin\\cudart64_12.dll", None)]
    #[case("bin/cudart64_12.dll\0.txt", None)]
    #[case("bin/cudart64_12.dll/", None)]
    #[case("bin/cudart64_12.dll:stream", None)]
    #[case("", None)]
    fn allowlisted_zip_entry_extraction_handles_valid_and_malicious_paths(
        #[case] entry: &str,
        #[case] expected_dll: Option<&str>,
    ) {
        let matched = extract_allowlisted_dll_name(entry).map(|spec| spec.file_name);
        assert_eq!(matched, expected_dll);
    }

    #[rstest]
    #[case("")]
    #[case("   ")]
    #[case(".")]
    #[case("..")]
    #[case("runtimes/cuda")]
    #[case("C:\\")]
    #[case("C:")]
    #[case("\\runtimes\\cuda")]
    #[case("C:\\Audex\\..\\runtimes\\cuda")]
    #[case("C:\\Audex\\.\\runtimes\\cuda")]
    #[case("\\\\server\\share\\cuda")]
    #[case("\\\\?\\UNC\\server\\share\\cuda")]
    #[case("\\\\?\\C:\\Audex\\runtimes\\cuda")]
    #[case("\\\\.\\PhysicalDrive0")]
    #[case("//server/share/cuda")]
    #[case("C:\\Audex\\runtimes\\cuda\0evil")]
    #[case("C:\\Audex\\runtimes\\CON")]
    fn validate_cuda_runtime_dir_rejects_unsafe_paths(#[case] raw_path: &str) {
        assert!(validate_cuda_runtime_dir(Path::new(raw_path)).is_err());
    }

    #[test]
    fn validate_cuda_runtime_dir_accepts_safe_local_directory() {
        let temp = tempfile::tempdir().expect("tempdir");
        let runtime_dir = temp.path().join("runtimes").join("cuda");
        validate_cuda_runtime_dir(&runtime_dir).expect("safe local runtime dir");
    }

    #[test]
    fn validate_cuda_offline_source_dir_allows_local_drive_roots_and_rejects_unsafe_paths() {
        #[cfg(windows)]
        {
            validate_cuda_offline_source_dir(Path::new(r"E:\")).expect("drive root E:\\ allowed");
            validate_cuda_offline_source_dir(Path::new(r"C:\")).expect("drive root C:\\ allowed");
            assert!(
                validate_cuda_runtime_dir(Path::new(r"E:\")).is_err(),
                "writable runtimes_dir must still reject drive root E:\\"
            );
        }

        for unsafe_path in [
            "",
            "   ",
            ".",
            "..",
            "E:",
            "runtimes/cuda",
            r"E:\..\cuda",
            r"E:\.\cuda",
            r"\\server\share",
            r"\\?\UNC\server\share\cuda",
            r"\\?\E:\cuda",
            r"\\.\PhysicalDrive0",
            "//server/share/cuda",
            "E:\\cuda\0evil",
            r"E:\CON",
        ] {
            assert!(
                validate_cuda_offline_source_dir(Path::new(unsafe_path)).is_err(),
                "unsafe offline source path '{unsafe_path}' must be rejected"
            );
        }
    }

    #[test]
    fn parse_safe_zip_entry_basename_and_custom_spec_manifest_round_trip() {
        assert_eq!(
            parse_safe_zip_entry_basename("bin/12.8/cudnn64_9.dll", false),
            Ok(Some("cudnn64_9.dll"))
        );
        assert_eq!(parse_safe_zip_entry_basename("bin/12.8/", false), Ok(None));
        assert_eq!(parse_safe_zip_entry_basename("bin/12.8", true), Ok(None));
        assert!(parse_safe_zip_entry_basename("../evil.dll", false).is_err());
        assert!(parse_safe_zip_entry_basename("a//b.dll", false).is_err());
        assert!(parse_safe_zip_entry_basename("C:/evil.dll", false).is_err());

        let custom_dlls = [CudaRuntimeDllSpec {
            file_name: "custom.dll",
            archive_id: "custom",
            size_bytes: 128,
            sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        }];
        let manifest = InstalledCudaRuntimeManifest {
            version: "custom-v1".to_owned(),
            installed_bytes: 128,
            files: vec![InstalledCudaDllRecord {
                file_name: "custom.dll".to_owned(),
                size_bytes: 128,
                sha256: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                    .to_owned(),
            }],
        };
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join(CUDA_RUNTIME_MANIFEST_FILE_NAME);
        manifest
            .save_to_file_with_spec(&path, "custom-v1", &custom_dlls)
            .expect("save custom manifest");
        let loaded = InstalledCudaRuntimeManifest::load_from_file_with_spec(
            &path,
            "custom-v1",
            &custom_dlls,
        )
        .expect("load custom manifest");
        assert_eq!(loaded, manifest);
    }

    proptest! {
        #[test]
        fn zip_entries_with_traversal_or_prefix_never_match_allowlist(
            prefix in prop_oneof![
                Just("../"),
                Just("..\\"),
                Just("a/../"),
                Just("C:\\"),
                Just("C:/"),
                Just("/"),
                Just("\\"),
            ],
            dll_idx in 0..CUDA_RUNTIME_DLLS.len(),
        ) {
            let entry = format!("{prefix}{}", CUDA_RUNTIME_DLLS[dll_idx].file_name);
            prop_assert!(extract_allowlisted_dll_name(&entry).is_none());
        }

        #[test]
        fn effective_provider_never_returns_cuda_when_cuda_not_ready(
            has_nvidia_gpu in any::<bool>(),
            has_nvidia_driver in any::<bool>(),
            directml_available in any::<bool>(),
            pack_ready in any::<bool>(),
        ) {
            let cuda_runtime = if pack_ready {
                CudaRuntimeState::Ready {
                    version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                    installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
                }
            } else {
                CudaRuntimeState::NotInstalled
            };
            let probe = HardwareProbeResult {
                adapters: Vec::new(),
                has_nvidia_gpu,
                has_nvidia_driver,
                directml_available,
                cuda_runtime,
            };

            let effective = probe.effective_runtime_provider(ExecutionProvider::Cuda);
            if probe.is_cuda_ready() {
                prop_assert_eq!(effective, ExecutionProvider::Cuda);
                prop_assert!(probe.is_provider_selectable(ExecutionProvider::Cuda));
            } else {
                prop_assert_eq!(effective, ExecutionProvider::Auto);
                prop_assert!(!probe.is_provider_selectable(ExecutionProvider::Cuda));
            }
        }
    }
}
