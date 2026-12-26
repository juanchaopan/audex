//! Isolated on-demand CUDA runtime pack archive extraction and hardware probing scaffolding.

use std::io::{Read, Seek};

use thiserror::Error;
use zip::ZipArchive;

/// Errors returned while inspecting or extracting CUDA runtime pack archives.
#[derive(Debug, Error)]
pub enum CudaRuntimeError {
    /// Failed to open or read a ZIP archive.
    #[error("failed to read CUDA runtime archive: {0}")]
    Zip(#[from] zip::result::ZipError),
}

/// Opens a ZIP archive reader using the pure-Rust `zip` crate for allowlisted DLL inspection.
pub fn open_runtime_archive<R: Read + Seek>(reader: R) -> Result<ZipArchive<R>, CudaRuntimeError> {
    Ok(ZipArchive::new(reader)?)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn rejects_invalid_archive_bytes() {
        let err = open_runtime_archive(Cursor::new(b"not-a-zip".as_slice()))
            .expect_err("invalid zip should fail");
        assert!(matches!(err, CudaRuntimeError::Zip(_)));
    }
}
