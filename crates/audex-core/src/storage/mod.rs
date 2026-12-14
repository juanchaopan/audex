//! Safe filename sanitization and atomic transcript writing.

use std::fs;
use std::path::{Component, Path, PathBuf};

use jiff::ZonedDateTime;
use thiserror::Error;

use crate::fs_util::write_file_atomic;

/// Maximum number of characters preserved in a sanitized filename segment.
pub const MAX_SEGMENT_CHARS: usize = 80;

/// Fallback segment used when sanitization yields an empty string.
pub const FALLBACK_SEGMENT: &str = "session";

const WINDOWS_FORBIDDEN_CHARS: [char; 9] = ['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

const WINDOWS_RESERVED_NAMES: [&str; 22] = [
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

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

fn truncate_segment(input: &str) -> String {
    let mut bounded: String = input.chars().take(MAX_SEGMENT_CHARS).collect();
    while bounded.ends_with(['.', ' ']) {
        bounded.pop();
    }
    bounded
}

/// Sanitizes an arbitrary string into a single Windows-safe filename segment.
///
/// Guarantees:
/// - Never empty (falls back to `"session"`).
/// - Never contains path separators (`/`, `\`), control characters, or Windows forbidden characters.
/// - Never contains consecutive dots (`..`).
/// - Never ends with a dot or space.
/// - Never matches a Windows reserved device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`..`COM9`, `LPT1`..`LPT9`).
/// - Length bounded to [`MAX_SEGMENT_CHARS`].
pub fn sanitize_filename_segment(input: &str) -> String {
    let mut cleaned = String::with_capacity(input.len().min(MAX_SEGMENT_CHARS));
    let mut prev_space = false;
    let mut prev_dot = false;

    for ch in input.chars() {
        if ch.is_control() || ch.is_whitespace() || WINDOWS_FORBIDDEN_CHARS.contains(&ch) {
            if !prev_space && !cleaned.is_empty() {
                cleaned.push(' ');
                prev_space = true;
                prev_dot = false;
            }
            continue;
        }
        if ch == '.' {
            if prev_dot {
                continue;
            }
            cleaned.push('.');
            prev_dot = true;
            prev_space = false;
            continue;
        }
        cleaned.push(ch);
        prev_space = false;
        prev_dot = false;
    }

    let bounded = truncate_segment(&cleaned);
    if bounded.is_empty() {
        return FALLBACK_SEGMENT.to_owned();
    }

    if is_windows_reserved_name(&bounded) {
        return truncate_segment(&format!("_{bounded}"));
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

/// Formats a local wall-clock timestamp as `[HH:MM]` for transcript utterances.
pub fn format_utterance_timestamp(dt: &ZonedDateTime) -> String {
    dt.strftime("[%H:%M]").to_string()
}

/// Formats a local wall-clock timestamp as `YYYY-MM-DD HH-MM` for transcript filenames.
pub fn format_transcript_prefix(dt: &ZonedDateTime) -> String {
    dt.strftime("%Y-%m-%d %H-%M").to_string()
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

    write_file_atomic(&target, content.as_bytes())
        .map_err(|(path, source)| StorageError::Io { path, source })?;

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
    #[case("Q4 planning... next steps", "Q4 planning. next steps")]
    #[case("..notes", ".notes")]
    #[case("v1..v2", "v1.v2")]
    fn sanitizes_known_edge_cases(#[case] input: &str, #[case] expected: &str) {
        let out = sanitize_filename_segment(input);
        assert_eq!(out, expected);
        assert!(
            validate_filename(&format!("2026-12-14 09-00 {out}.txt")).is_ok(),
            "sanitized segment '{out}' must produce a valid transcript filename"
        );
    }

    #[test]
    fn formats_local_utterance_and_filename_timestamps() {
        let dt: ZonedDateTime = "2026-12-14T09:05:00+00:00[UTC]"
            .parse()
            .expect("parse fixed zoned timestamp");
        assert_eq!(format_utterance_timestamp(&dt), "[09:05]");
        assert_eq!(format_transcript_prefix(&dt), "2026-12-14 09-05");
    }

    proptest! {
        #[test]
        fn sanitized_segment_satisfies_invariants(input in ".*") {
            let out = sanitize_filename_segment(&input);
            prop_assert!(!out.is_empty());
            prop_assert!(out.chars().count() <= MAX_SEGMENT_CHARS);
            prop_assert!(!out.contains('/'));
            prop_assert!(!out.contains('\\'));
            prop_assert!(!out.contains(".."));
            prop_assert!(!out.ends_with('.'));
            prop_assert!(!out.ends_with(' '));
            prop_assert!(!out.chars().any(|c| c.is_control() || WINDOWS_FORBIDDEN_CHARS.contains(&c)));
            prop_assert!(!is_windows_reserved_name(&out));
            prop_assert!(validate_filename(&out).is_ok());
            let transcript_name = format!("2026-12-14 09-00 {out}.txt");
            prop_assert!(validate_filename(&transcript_name).is_ok());
        }
    }
}
