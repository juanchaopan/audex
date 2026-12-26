#![deny(unsafe_code)]

//! Pure domain logic, configuration, versioned migrations, storage helpers,
//! cache management, and adapter port traits for Audex.

pub mod cache;
pub mod catalog;
pub mod config;
pub(crate) mod fs_util;
pub mod hardware;
pub mod migrations;
pub mod pipeline;
pub mod ports;
pub mod storage;

pub use hardware::{
    CUDA_RUNTIME_ARCHIVES, CUDA_RUNTIME_DLLS, CUDA_RUNTIME_LICENSE_NOTICE,
    CUDA_RUNTIME_MANIFEST_FILE_NAME, CUDA_RUNTIME_MIN_NVIDIA_DRIVER, CUDA_RUNTIME_PACK_VERSION,
    CUDA_RUNTIME_SUBDIR, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES, CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
    CudaRuntimeArchiveSpec, CudaRuntimeDllSpec, CudaRuntimeState, GpuAdapterInfo, GpuVendor,
    HardwareProbeResult, InstalledCudaDllRecord, InstalledCudaRuntimeManifest, PCI_VENDOR_ID_AMD,
    PCI_VENDOR_ID_INTEL, PCI_VENDOR_ID_NVIDIA, ProviderOptionView, cuda_dlls_for_archive,
    extract_allowlisted_dll_name, find_cuda_archive, find_cuda_archive_by_file_name, find_cuda_dll,
    format_binary_size_bytes, format_vram_bytes, parse_safe_zip_entry_basename,
    validate_cuda_offline_source_dir, validate_cuda_runtime_dir,
};
