//! Pure-Rust GPU adapter models, execution provider availability types, and
//! isolated CUDA runtime pack manifest metadata.

use serde::{Deserialize, Serialize};

/// PCI vendor ID for NVIDIA GPUs.
pub const PCI_VENDOR_ID_NVIDIA: u32 = 0x10DE;
/// PCI vendor ID for AMD GPUs.
pub const PCI_VENDOR_ID_AMD: u32 = 0x1002;
/// PCI vendor ID for Intel GPUs.
pub const PCI_VENDOR_ID_INTEL: u32 = 0x8086;

/// Relative subdirectory under `%LOCALAPPDATA%\Audex\` storing the isolated CUDA runtime pack.
pub const CUDA_RUNTIME_SUBDIR: &str = "runtimes/cuda";

/// GPU hardware vendor classified from DXGI adapter PCI vendor IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    /// NVIDIA GPU (`0x10DE`).
    Nvidia,
    /// AMD GPU (`0x1002`).
    Amd,
    /// Intel GPU (`0x8086`).
    Intel,
    /// Unrecognized or other hardware GPU vendor.
    #[default]
    Other,
}

impl GpuVendor {
    /// Classifies a PCI vendor ID into a [`GpuVendor`].
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            PCI_VENDOR_ID_NVIDIA => Self::Nvidia,
            PCI_VENDOR_ID_AMD => Self::Amd,
            PCI_VENDOR_ID_INTEL => Self::Intel,
            _ => Self::Other,
        }
    }
}

/// Hardware GPU adapter metadata reported by local DXGI probing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    /// Hardware vendor classified from `vendor_id`.
    pub vendor: GpuVendor,
    /// Raw PCI vendor ID.
    pub vendor_id: u32,
    /// Adapter display name reported by Windows DXGI.
    pub name: String,
    /// Dedicated video memory in bytes.
    pub dedicated_vram_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_known_and_unknown_pci_vendor_ids() {
        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_NVIDIA),
            GpuVendor::Nvidia
        );
        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_AMD),
            GpuVendor::Amd
        );
        assert_eq!(
            GpuVendor::from_pci_vendor_id(PCI_VENDOR_ID_INTEL),
            GpuVendor::Intel
        );
        assert_eq!(GpuVendor::from_pci_vendor_id(0x1414), GpuVendor::Other);
    }
}
