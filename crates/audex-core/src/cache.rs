//! Rebuildable local ONNX model cache management (`%LOCALAPPDATA%\Audex\models`).

use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

/// Marker file placed inside a freshly initialized model cache directory.
pub const CACHE_MARKER_FILE: &str = ".audex-cache-marker";

/// Errors returned while rebuilding the model cache directory.
#[derive(Debug, Error)]
pub enum CacheError {
    #[error("refusing to rebuild unsafe cache directory path: {path}")]
    UnsafeCachePath { path: PathBuf },
    #[error("cache directory I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Safely removes and recreates the rebuildable model cache directory with a fresh marker file.
pub fn rebuild_model_cache(cache_dir: &Path) -> Result<PathBuf, CacheError> {
    if cache_dir.as_os_str().is_empty() || cache_dir.parent().is_none() {
        return Err(CacheError::UnsafeCachePath {
            path: cache_dir.to_path_buf(),
        });
    }

    if cache_dir.exists() {
        fs::remove_dir_all(cache_dir).map_err(|source| CacheError::Io {
            path: cache_dir.to_path_buf(),
            source,
        })?;
    }

    fs::create_dir_all(cache_dir).map_err(|source| CacheError::Io {
        path: cache_dir.to_path_buf(),
        source,
    })?;

    let marker_path = cache_dir.join(CACHE_MARKER_FILE);
    fs::write(&marker_path, "cache_version = 1\n").map_err(|source| CacheError::Io {
        path: marker_path.clone(),
        source,
    })?;

    Ok(marker_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_removes_stale_files_and_writes_marker() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");
        fs::create_dir_all(&cache_dir).expect("create");
        let stale = cache_dir.join("stale.onnx");
        fs::write(&stale, b"stale").expect("write stale");

        let marker = rebuild_model_cache(&cache_dir).expect("rebuild");
        assert!(!stale.exists());
        assert!(marker.exists());
        assert_eq!(
            marker.file_name().and_then(|n| n.to_str()),
            Some(CACHE_MARKER_FILE)
        );
    }

    #[test]
    fn refuses_empty_or_root_path() {
        assert!(matches!(
            rebuild_model_cache(Path::new("")),
            Err(CacheError::UnsafeCachePath { .. })
        ));
    }
}
