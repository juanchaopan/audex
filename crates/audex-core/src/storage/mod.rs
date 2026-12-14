//! Safe filename sanitization and atomic transcript writing.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

/// Maximum number of characters preserved in a sanitized filename segment.
pub const MAX_SEGMENT_CHARS: usize = 80;

/// Fallback segment used when sanitization yields an empty string.
pub const FALLBACK_SEGMENT: &str = "session";

const WINDOWS_FORBIDDEN_CHARS: [char; 9] = ['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

const WINDOWS_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Errors returned when writing transcript files.
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("unsafe transcript filename '{filename}': {reason}")]
    UnsafeFilename {
        filename: String,
        reason: &'static str,
    },
    #[error("resolved transcript path escaped output directory")]
    PathEscape,
    #[error("transcript storage I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Sanitizes an arbitrary string into a single Windows-safe filename segment.
///
/// Guarantees:
/// - Never empty (falls back to `"session"`).
/// - Never contains path separators (`/`, `\`), control characters, or Windows forbidden characters.
/// - Never ends with a dot or space.
/// - Never matches a Windows reserved device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`).
/// - Length bounded to [`MAX_SEGMENT_CHARS`].
pub fn sanitize_filename_segment(input: &str) -> String {
    let mut cleaned = String::with_capacity(input.len().min(MAX_SEGMENT_CHARS));
    let mut prev_space = false;

    for ch in input.chars() {
        if ch.is_control() || WINDOWS_FORBIDDEN_CHARS.contains(&ch) {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        if ch.is_whitespace() {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
            }
            continue;
        }
        cleaned.push(ch);
        prev_space = false;
    }

    let trimmed = cleaned.trim().trim_end_matches(['.', ' ']);
    let mut bounded: String = trimmed.chars().take(MAX_SEGMENT_CHARS).collect();
    while bounded.ends_with(['.', ' ']) {
        bounded.pop();
    }

    if bounded.is_empty() || bounded.chars().all(|c| c == '.') {
        return FALLBACK_SEGMENT.to_owned();
    }

    if is_windows_reserved_name(&bounded) {
        let prefixed = format!("_{bounded}");
        let mut final_name: String = prefixed.chars().take(MAX_SEGMENT_CHARS).collect();
        while final_name.ends_with(['.', ' ']) {
            final_name.pop();
        }
        return final_name;
    }

    bounded
}

/// Returns `true` if `name` (ignoring extension and ASCII case) is a Windows reserved device name.
pub fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim();
    WINDOWS_RESERVED_NAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
}

/// Validates that `filename` is a single safe filename strictly inside a directory.
fn validate_filename(filename: &str) -> Result<(), StorageError> {
    if filename.is_empty() {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename cannot be empty",
        });
    }
    if filename.contains('/') || filename.contains('\\') || filename.contains('\0') {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename must not contain path separators or NUL bytes",
        });
    }
    if filename.contains("..") {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename must not contain parent directory traversal ('..')",
        });
    }
    if filename
        .chars()
        .any(|c| c.is_control() || WINDOWS_FORBIDDEN_CHARS.contains(&c))
    {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename contains control or Windows-forbidden characters",
        });
    }
    if filename.ends_with(['.', ' ']) || filename == "." {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename must not end with a dot or space",
        });
    }
    if is_windows_reserved_name(filename) {
        return Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename uses a Windows reserved device name",
        });
    }

    let mut components = Path::new(filename).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(StorageError::UnsafeFilename {
            filename: filename.to_owned(),
            reason: "filename must resolve to a single normal path component",
        }),
    }
}

/// Atomically writes plain-text transcript `content` to `output_dir/filename`.
///
/// Rejects path traversal, path separators, forbidden Windows characters, and reserved names.
/// Verifies the canonical destination stays strictly inside `output_dir`.
pub fn write_transcript_atomic(
    output_dir: &Path,
    filename: &str,
    content: &str,
) -> Result<PathBuf, StorageError> {
    validate_filename(filename)?;

    fs::create_dir_all(output_dir).map_err(|source| StorageError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    let canonical_dir = fs::canonicalize(output_dir).map_err(|source| StorageError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    let target = canonical_dir.join(filename);
    if target.parent() != Some(canonical_dir.as_path()) {
        return Err(StorageError::PathEscape);
    }

    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{filename}.{}.{unique}.tmp", std::process::id());
    let tmp_path = canonical_dir.join(tmp_name);

    let write_result = (|| -> Result<(), std::io::Error> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(StorageError::Io {
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = fs::rename(&tmp_path, &target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(StorageError::Io {
            path: target,
            source,
        });
    }

    Ok(target)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case("CON", "_CON")]
    #[case("nul.txt", "_nul.txt")]
    #[case("COM1", "_COM1")]
    #[case("lpt9.log", "_lpt9.log")]
    #[case("   ...  ", "session")]
    #[case("meeting: Q4/Q1 <sync>?", "meeting Q4 Q1 sync")]
    #[case("notes...", "notes")]
    fn sanitizes_known_edge_cases(#[case] input: &str, #[case] expected: &str) {
        assert_eq!(sanitize_filename_segment(input), expected);
    }

    proptest! {
        #[test]
        fn sanitized_segment_satisfies_invariants(input in ".*") {
            let out = sanitize_filename_segment(&input);
            prop_assert!(!out.is_empty());
            prop_assert!(out.chars().count() <= MAX_SEGMENT_CHARS);
            prop_assert!(!out.contains('/'));
            prop_assert!(!out.contains('\\'));
            prop_assert!(!out.ends_with('.'));
            prop_assert!(!out.ends_with(' '));
            prop_assert!(!out.chars().any(|c| c.is_control() || WINDOWS_FORBIDDEN_CHARS.contains(&c)));
            prop_assert!(!is_windows_reserved_name(&out));
        }
    }
}
