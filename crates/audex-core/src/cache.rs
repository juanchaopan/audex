//! Rebuildable local ONNX model cache management (`%LOCALAPPDATA%\Audex\models`).

use std::fs;
use std::path::{Component, Path, PathBuf};

use thiserror::Error;

use crate::fs_util::{is_unc_or_device_path, write_file_atomic};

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

fn is_safe_cache_dir_path(cache_dir: &Path) -> bool {
    if cache_dir.as_os_str().is_empty()
        || is_unc_or_device_path(cache_dir)
        || !cache_dir.is_absolute()
        || cache_dir.parent().is_none()
    {
        return false;
    }

    if cache_dir.to_str().is_some_and(|raw| {
        raw.split(['\\', '/'])
            .any(|segment| segment == "." || segment == "..")
    }) {
        return false;
    }

    let mut has_normal = false;
    for component in cache_dir.components() {
        match component {
            Component::CurDir | Component::ParentDir => return false,
            Component::Normal(_) => has_normal = true,
            Component::Prefix(_) | Component::RootDir => {}
        }
    }
    has_normal
}

/// Safely removes and recreates the rebuildable model cache directory with a fresh marker file.
///
/// Refuses empty, relative, root, traversal, UNC, or device paths. If `cache_dir` already exists
/// and is non-empty, refuses to delete it unless [`CACHE_MARKER_FILE`] is present inside it.
pub fn rebuild_model_cache(cache_dir: &Path) -> Result<PathBuf, CacheError> {
    if !is_safe_cache_dir_path(cache_dir) {
        return Err(CacheError::UnsafeCachePath {
            path: cache_dir.to_path_buf(),
        });
    }

    match fs::symlink_metadata(cache_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(CacheError::UnsafeCachePath {
                    path: cache_dir.to_path_buf(),
                });
            }

            let is_non_empty = {
                let mut entries = fs::read_dir(cache_dir).map_err(|source| CacheError::Io {
                    path: cache_dir.to_path_buf(),
                    source,
                })?;
                entries
                    .next()
                    .transpose()
                    .map_err(|source| CacheError::Io {
                        path: cache_dir.to_path_buf(),
                        source,
                    })?
                    .is_some()
            };

            if is_non_empty {
                let marker_path = cache_dir.join(CACHE_MARKER_FILE);
                let has_marker = match fs::symlink_metadata(&marker_path) {
                    Ok(marker_meta) => marker_meta.is_file(),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
                    Err(source) => {
                        return Err(CacheError::Io {
                            path: marker_path,
                            source,
                        });
                    }
                };
                if !has_marker {
                    return Err(CacheError::UnsafeCachePath {
                        path: cache_dir.to_path_buf(),
                    });
                }

                clear_directory_contents(cache_dir)?;
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(CacheError::Io {
                path: cache_dir.to_path_buf(),
                source,
            });
        }
    }

    fs::create_dir_all(cache_dir).map_err(|source| CacheError::Io {
        path: cache_dir.to_path_buf(),
        source,
    })?;

    let marker_path = cache_dir.join(CACHE_MARKER_FILE);
    write_file_atomic(&marker_path, b"cache_version = 1\n")
        .map_err(|(path, source)| CacheError::Io { path, source })?;

    Ok(marker_path)
}

fn clear_directory_contents(dir: &Path) -> Result<(), CacheError> {
    let entries = fs::read_dir(dir).map_err(|source| CacheError::Io {
        path: dir.to_path_buf(),
        source,
    })?;

    for entry in entries {
        let entry = entry.map_err(|source| CacheError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| CacheError::Io {
            path: path.clone(),
            source,
        })?;

        if file_type.is_dir() && !file_type.is_symlink() {
            fs::remove_dir_all(&path).map_err(|source| CacheError::Io { path, source })?;
        } else if let Err(err) = fs::remove_file(&path) {
            if file_type.is_symlink() {
                fs::remove_dir(&path).map_err(|source| CacheError::Io { path, source })?;
            } else {
                return Err(CacheError::Io { path, source: err });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[test]
    fn rebuild_initializes_new_or_empty_dir_and_clears_marked_cache() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");

        // Fresh non-existent directory succeeds and writes marker.
        let marker = rebuild_model_cache(&cache_dir).expect("initial rebuild");
        assert!(marker.exists());
        assert_eq!(
            marker.file_name().and_then(|n| n.to_str()),
            Some(CACHE_MARKER_FILE)
        );

        // Stale files in a marked cache directory are removed on rebuild.
        let stale = cache_dir.join("stale.onnx");
        fs::write(&stale, b"stale").expect("write stale");

        let rebuilt_marker = rebuild_model_cache(&cache_dir).expect("rebuild marked cache");
        assert!(!stale.exists());
        assert!(rebuilt_marker.exists());

        // Existing empty directory (like a fresh tempdir) also succeeds.
        let empty_dir = tempfile::tempdir().expect("empty tempdir");
        let empty_marker = rebuild_model_cache(empty_dir.path()).expect("rebuild empty dir");
        assert!(empty_marker.exists());
    }

    #[rstest]
    #[case("")]
    #[case(".")]
    #[case("..")]
    #[case("relative/models")]
    #[case("C:\\")]
    #[case("C:\\Audex\\..")]
    #[case("C:\\Audex\\.\\models")]
    #[case("\\\\server\\share\\models")]
    #[case("\\\\?\\UNC\\server\\share\\models")]
    #[case("\\\\.\\PhysicalDrive0")]
    fn refuses_unsafe_cache_paths(#[case] raw_path: &str) {
        assert!(matches!(
            rebuild_model_cache(Path::new(raw_path)),
            Err(CacheError::UnsafeCachePath { .. })
        ));
    }

    #[test]
    fn refuses_non_empty_directory_without_cache_marker() {
        let temp = tempfile::tempdir().expect("tempdir");
        let user_dir = temp.path().join("documents");
        fs::create_dir_all(&user_dir).expect("create user dir");
        let important_file = user_dir.join("notes.txt");
        fs::write(&important_file, b"important user data").expect("write user data");

        let err = rebuild_model_cache(&user_dir)
            .expect_err("must refuse deleting unmarked non-empty directory");
        assert!(matches!(err, CacheError::UnsafeCachePath { .. }));
        assert!(important_file.exists());
        assert_eq!(
            fs::read_to_string(&important_file).expect("read preserved data"),
            "important user data"
        );
    }
}
