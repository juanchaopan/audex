//! Internal filesystem and path-safety helpers shared across `audex-core`.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if `path` uses a Windows UNC share, verbatim UNC, verbatim, verbatim disk,
/// or device namespace prefix.
pub(crate) fn is_unc_or_device_path(path: &Path) -> bool {
    let has_disallowed_prefix = path.components().any(|component| {
        matches!(
            component,
            Component::Prefix(prefix)
                if matches!(
                    prefix.kind(),
                    Prefix::UNC(_, _)
                        | Prefix::VerbatimUNC(_, _)
                        | Prefix::DeviceNS(_)
                        | Prefix::Verbatim(_)
                        | Prefix::VerbatimDisk(_)
                )
        )
    });
    if has_disallowed_prefix {
        return true;
    }

    path.to_str()
        .is_some_and(|raw| raw.starts_with(r"\\") || raw.starts_with("//"))
}

/// Atomically writes `bytes` to `target` using a unique sibling temp file, `sync_all`, and rename.
///
/// On failure, returns the path at which the I/O error occurred along with the error,
/// cleaning up any created temporary file.
pub(crate) fn write_file_atomic(
    target: &Path,
    bytes: &[u8],
) -> Result<(), (PathBuf, std::io::Error)> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");

    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.{}.{unique}.tmp", std::process::id());
    let tmp_path = parent.join(tmp_name);

    let write_result = (|| -> Result<(), std::io::Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err((tmp_path, source));
    }

    if let Err(source) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err((target.to_path_buf(), source));
    }

    Ok(())
}
