//! Safe filename sanitization, extractive filename summarization, and crash-safe
//! per-sentence transcript writing.

pub mod summarizer;

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};

use jiff::ZonedDateTime;
use thiserror::Error;

use crate::fs_util::write_file_atomic;

pub use summarizer::{FALLBACK_SUMMARY, MAX_SUMMARY_CHARS, summarize_for_filename};

/// Maximum number of characters preserved in a sanitized filename segment.
pub const MAX_SEGMENT_CHARS: usize = 80;

/// Fallback segment used when [`sanitize_filename_segment`] yields an empty string.
pub const FALLBACK_SEGMENT: &str = "session";

const MAX_COLLISION_ATTEMPTS: u32 = 10_000;

pub(crate) const WINDOWS_FORBIDDEN_CHARS: [char; 9] =
    ['<', '>', ':', '"', '/', '\\', '|', '?', '*'];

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

fn truncate_segment(input: &str, max_chars: usize) -> String {
    let mut bounded: String = input.chars().take(max_chars).collect();
    while bounded.ends_with(['.', ' ']) {
        bounded.pop();
    }
    bounded
}

fn clean_segment_raw(input: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(input.len().min(max_chars));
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

    truncate_segment(&cleaned, max_chars)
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
    let bounded = clean_segment_raw(input, MAX_SEGMENT_CHARS);
    if bounded.is_empty() {
        return FALLBACK_SEGMENT.to_owned();
    }

    if is_windows_reserved_name(&bounded) {
        return truncate_segment(&format!("_{bounded}"), MAX_SEGMENT_CHARS);
    }

    bounded
}

pub(super) fn sanitize_summary_segment(input: &str) -> String {
    let bounded = clean_segment_raw(input, MAX_SUMMARY_CHARS);
    if bounded.is_empty() || is_windows_reserved_name(&bounded) {
        FALLBACK_SUMMARY.to_owned()
    } else {
        bounded
    }
}

/// Returns `true` if `name` (ignoring extension and ASCII case) is a Windows reserved device name.
pub fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim();
    WINDOWS_RESERVED_NAMES
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
}

/// Validates that `filename` is a single safe filename strictly inside a directory.
pub(crate) fn validate_filename(filename: &str) -> Result<(), StorageError> {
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

/// Formats a local wall-clock timestamp as `YYYY-MM-DD HH-MM`.
pub fn format_transcript_prefix(dt: &ZonedDateTime) -> String {
    dt.strftime("%Y-%m-%d %H-%M").to_string()
}

/// Formats a local wall-clock timestamp as compact `YYYYMMDDHHMM` digits for transcript filenames.
pub fn format_filename_timestamp_compact(ts: &ZonedDateTime) -> String {
    ts.strftime("%Y%m%d%H%M").to_string()
}

/// Formats a local wall-clock timestamp as `YYYY-MM-DD HH:MM` for the transcript `Date:` header.
pub fn format_header_datetime(ts: &ZonedDateTime) -> String {
    ts.strftime("%Y-%m-%d %H:%M").to_string()
}

/// Builds a safe transcript filename following the MVP pattern `YYYYMMDDHHMM <summary>.txt`,
/// appending `" (2)"`, `" (3)"`, etc. before `.txt` when `collision_index >= 2`.
pub fn build_transcript_filename(
    ts: &ZonedDateTime,
    summary: &str,
    collision_index: u32,
) -> String {
    let prefix = format_filename_timestamp_compact(ts);
    let safe_summary = sanitize_summary_segment(summary);
    if collision_index >= 2 {
        format!("{prefix} {safe_summary} ({collision_index}).txt")
    } else {
        format!("{prefix} {safe_summary}.txt")
    }
}

/// Formats one finalized utterance line (`[HH:MM] Speaker: text\n` or
/// `[HH:MM] Speaker [Overlap]: text\n`).
pub fn format_utterance_line(
    timestamp: &ZonedDateTime,
    speaker: &str,
    text: &str,
    overlap: bool,
) -> String {
    let clean_speaker = speaker.trim();
    let overlap_extra = if overlap { " [Overlap]".len() } else { 0 };
    let mut out = String::with_capacity(11 + clean_speaker.len() + overlap_extra + text.len());
    let _ = write!(
        &mut out,
        "{} {clean_speaker}",
        timestamp.strftime("[%H:%M]")
    );
    if overlap {
        out.push_str(" [Overlap]");
    }
    out.push_str(": ");
    let mut first = true;
    for word in text.split_whitespace() {
        if !first {
            out.push(' ');
        }
        out.push_str(word);
        first = false;
    }
    out.push('\n');
    out
}

/// Metadata written to the header of a plain-text transcript file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptMetadata {
    /// Local wall-clock timestamp when the session started.
    pub started_at: ZonedDateTime,
    /// Human-readable listening mode label (for example, `"Auto-listen"` or `"Always-on"`).
    pub mode_label: String,
    /// Human-readable active ASR model display name (for example, `"Streaming Bilingual EN/ZH"`).
    pub model_name: String,
}

impl TranscriptMetadata {
    /// Formats the UTF-8 plain-text transcript header specified in `.docs/design/data.md`.
    pub fn format_header(&self) -> String {
        let date = format_header_datetime(&self.started_at);
        let mode = self.mode_label.trim();
        let model = self.model_name.trim();
        format!("# Audex Transcript\nDate: {date}\nMode: {mode}\nModel: {model}\n\n")
    }
}

/// Outcome of persisting a finalized utterance to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteOutcome {
    /// Written inside the user-configured primary output directory.
    Primary(PathBuf),
    /// Primary output directory was unwritable; transparently written inside the fallback directory.
    Fallback {
        /// Final canonical path inside the fallback directory.
        path: PathBuf,
        /// Concise description of the I/O error encountered on the primary directory.
        primary_error: String,
    },
}

impl WriteOutcome {
    /// Returns the path of the transcript file that was written.
    pub fn path(&self) -> &Path {
        match self {
            Self::Primary(path) | Self::Fallback { path, .. } => path,
        }
    }
}

enum WriterState {
    Pending,
    Primary {
        path: PathBuf,
        file: File,
        summary: String,
        persisted_buffer: Option<String>,
    },
    Fallback {
        path: PathBuf,
        file: File,
        summary: String,
        primary_error: String,
    },
}

/// Crash-safe per-sentence plain-text transcript writer.
///
/// - Creates no intermediate file: the final `YYYYMMDDHHMM <summary>.txt` file is created
///   directly upon receiving the **first finalized utterance**.
/// - Resolves same-minute filename collisions atomically using `" (2)"`, `" (3)"`, etc.
/// - Flushes and calls `sync_data()` after every finalized utterance.
/// - Transparently recovers into `fallback_dir` (for example, `%APPDATA%\Audex\unsaved-transcripts\`)
///   when `primary_dir` cannot be created or written.
pub struct TranscriptSessionWriter {
    primary_dir: PathBuf,
    fallback_dir: Option<PathBuf>,
    metadata: TranscriptMetadata,
    state: WriterState,
}

impl TranscriptSessionWriter {
    /// Creates a lazy session writer that will open its final transcript file on the first
    /// finalized utterance.
    pub const fn new(
        primary_dir: PathBuf,
        fallback_dir: Option<PathBuf>,
        metadata: TranscriptMetadata,
    ) -> Self {
        Self {
            primary_dir,
            fallback_dir,
            metadata,
            state: WriterState::Pending,
        }
    }

    /// Returns the path of the currently open transcript file, or `None` before the first utterance.
    pub fn current_path(&self) -> Option<&Path> {
        match &self.state {
            WriterState::Pending => None,
            WriterState::Primary { path, .. } | WriterState::Fallback { path, .. } => {
                Some(path.as_path())
            }
        }
    }

    /// Returns the generated filename summary once the first finalized utterance has been written.
    pub fn summary(&self) -> Option<&str> {
        match &self.state {
            WriterState::Pending => None,
            WriterState::Primary { summary, .. } | WriterState::Fallback { summary, .. } => {
                Some(summary.as_str())
            }
        }
    }

    /// Returns `true` if this session is currently writing to the fallback directory.
    pub const fn is_using_fallback(&self) -> bool {
        matches!(self.state, WriterState::Fallback { .. })
    }

    /// Persists a finalized utterance immediately and syncs it to disk.
    pub fn append_utterance(
        &mut self,
        timestamp: &ZonedDateTime,
        speaker: &str,
        text: &str,
        overlap: bool,
    ) -> Result<WriteOutcome, StorageError> {
        let line = format_utterance_line(timestamp, speaker, text, overlap);

        match &mut self.state {
            WriterState::Pending => {
                let summary = summarize_for_filename(text);
                let mut initial_content = self.metadata.format_header();
                initial_content.push_str(&line);

                match create_unique_session_file(
                    &self.primary_dir,
                    &self.metadata.started_at,
                    &summary,
                    &initial_content,
                ) {
                    Ok((path, file)) => {
                        let persisted_buffer = self.fallback_dir.as_ref().map(|_| initial_content);
                        self.state = WriterState::Primary {
                            path: path.clone(),
                            file,
                            summary,
                            persisted_buffer,
                        };
                        Ok(WriteOutcome::Primary(path))
                    }
                    Err(primary_err @ StorageError::Io { .. }) => {
                        let Some(fallback_dir) = &self.fallback_dir else {
                            return Err(primary_err);
                        };
                        let primary_error = primary_err.to_string();
                        let (path, file) = create_unique_session_file(
                            fallback_dir,
                            &self.metadata.started_at,
                            &summary,
                            &initial_content,
                        )?;
                        self.state = WriterState::Fallback {
                            path: path.clone(),
                            file,
                            summary,
                            primary_error: primary_error.clone(),
                        };
                        Ok(WriteOutcome::Fallback {
                            path,
                            primary_error,
                        })
                    }
                    Err(security_err) => Err(security_err),
                }
            }
            WriterState::Primary {
                path,
                file,
                summary,
                persisted_buffer,
            } => {
                match write_and_sync(file, line.as_bytes()) {
                    Ok(()) => {
                        if let Some(buf) = persisted_buffer {
                            buf.push_str(&line);
                        }
                        Ok(WriteOutcome::Primary(path.clone()))
                    }
                    Err(io_err) => {
                        let err_path = path.clone();
                        let Some(fallback_dir) = &self.fallback_dir else {
                            return Err(StorageError::Io {
                                path: err_path,
                                source: io_err,
                            });
                        };
                        let primary_error = StorageError::Io {
                            path: err_path,
                            source: io_err,
                        }
                        .to_string();
                        let mut recovered = persisted_buffer
                            .take()
                            .unwrap_or_else(|| self.metadata.format_header());
                        recovered.push_str(&line);
                        let summary_owned = summary.clone();
                        let (fb_path, fb_file) = create_unique_session_file(
                            fallback_dir,
                            &self.metadata.started_at,
                            &summary_owned,
                            &recovered,
                        )?;
                        // Drop `persisted_buffer` immediately upon transitioning into Fallback.
                        self.state = WriterState::Fallback {
                            path: fb_path.clone(),
                            file: fb_file,
                            summary: summary_owned,
                            primary_error: primary_error.clone(),
                        };
                        Ok(WriteOutcome::Fallback {
                            path: fb_path,
                            primary_error,
                        })
                    }
                }
            }
            WriterState::Fallback {
                path,
                file,
                primary_error,
                ..
            } => {
                write_and_sync(file, line.as_bytes()).map_err(|source| StorageError::Io {
                    path: path.clone(),
                    source,
                })?;
                Ok(WriteOutcome::Fallback {
                    path: path.clone(),
                    primary_error: primary_error.clone(),
                })
            }
        }
    }
}

fn write_and_sync(file: &mut File, bytes: &[u8]) -> std::io::Result<()> {
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_data()
}

fn ensure_canonical_dir(output_dir: &Path) -> Result<PathBuf, StorageError> {
    fs::create_dir_all(output_dir).map_err(|source| StorageError::Io {
        path: output_dir.to_path_buf(),
        source,
    })?;

    fs::canonicalize(output_dir).map_err(|source| StorageError::Io {
        path: output_dir.to_path_buf(),
        source,
    })
}

fn resolve_contained_path(canonical_dir: &Path, filename: &str) -> Result<PathBuf, StorageError> {
    validate_filename(filename)?;
    let target = canonical_dir.join(filename);
    if target.parent() != Some(canonical_dir) {
        return Err(StorageError::PathEscape);
    }
    Ok(target)
}

fn create_unique_session_file(
    output_dir: &Path,
    started_at: &ZonedDateTime,
    summary: &str,
    initial_content: &str,
) -> Result<(PathBuf, File), StorageError> {
    let canonical_dir = ensure_canonical_dir(output_dir)?;

    for collision_index in 1..=MAX_COLLISION_ATTEMPTS {
        let filename = build_transcript_filename(started_at, summary, collision_index);
        let target = resolve_contained_path(&canonical_dir, &filename)?;

        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
        {
            Ok(mut file) => {
                if let Err(source) = write_and_sync(&mut file, initial_content.as_bytes()) {
                    drop(file);
                    let _ = fs::remove_file(&target);
                    return Err(StorageError::Io {
                        path: target,
                        source,
                    });
                }
                return Ok((target, file));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(StorageError::Io {
                    path: target,
                    source,
                });
            }
        }
    }

    Err(StorageError::Io {
        path: canonical_dir,
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exceeded maximum same-minute transcript filename collision attempts",
        ),
    })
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
    let canonical_dir = ensure_canonical_dir(output_dir)?;
    let target = resolve_contained_path(&canonical_dir, filename)?;

    write_file_atomic(&target, content.as_bytes())
        .map_err(|(path, source)| StorageError::Io { path, source })?;

    Ok(target)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use rstest::rstest;

    use super::*;

    fn fixed_time(iso: &str) -> ZonedDateTime {
        iso.parse().expect("parse fixed zoned timestamp")
    }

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
        let dt = fixed_time("2026-12-25T20:31:00+00:00[UTC]");
        assert_eq!(format_utterance_timestamp(&dt), "[20:31]");
        assert_eq!(format_transcript_prefix(&dt), "2026-12-25 20-31");
        assert_eq!(format_filename_timestamp_compact(&dt), "202612252031");
        assert_eq!(format_header_datetime(&dt), "2026-12-25 20:31");
    }

    #[test]
    fn builds_compact_transcript_filenames_with_collision_suffixes() {
        let dt = fixed_time("2026-12-25T20:31:00+00:00[UTC]");
        assert_eq!(
            build_transcript_filename(&dt, "Q4 Architecture Sync", 1),
            "202612252031 Q4 Architecture Sync.txt"
        );
        assert_eq!(
            build_transcript_filename(&dt, "Q4 Architecture Sync", 2),
            "202612252031 Q4 Architecture Sync (2).txt"
        );
        assert_eq!(
            build_transcript_filename(&dt, "Q4 Architecture Sync", 3),
            "202612252031 Q4 Architecture Sync (3).txt"
        );
        assert_eq!(
            build_transcript_filename(&dt, "CON", 1),
            "202612252031 Transcript.txt"
        );
        assert_eq!(
            build_transcript_filename(&dt, "   ...   ", 1),
            "202612252031 Transcript.txt"
        );
    }

    #[test]
    fn session_writer_creates_final_file_lazily_and_flushes_every_utterance() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("transcripts");
        let started_at = fixed_time("2026-12-25T20:31:00+00:00[UTC]");

        let metadata = TranscriptMetadata {
            started_at: started_at.clone(),
            mode_label: "Auto-listen".to_owned(),
            model_name: "Streaming Bilingual EN/ZH".to_owned(),
        };

        let mut writer = TranscriptSessionWriter::new(output_dir.clone(), None, metadata);
        // No file created before the first finalized utterance (zero intermediate file).
        assert!(writer.current_path().is_none());
        assert!(!output_dir.exists());

        let first = writer
            .append_utterance(
                &started_at,
                "Me",
                "Let's confirm the Q4 release checklist before we wrap up.",
                false,
            )
            .expect("write first utterance");
        let path = match &first {
            WriteOutcome::Primary(p) => p.clone(),
            WriteOutcome::Fallback { .. } => panic!("expected primary write"),
        };

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("utf-8 filename");
        assert!(file_name.starts_with("202612252031 "));
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("txt"));

        // Immediately readable on disk after utterance #1.
        let after_first = fs::read_to_string(&path).expect("read after first utterance");
        assert!(after_first.starts_with(
            "# Audex Transcript\nDate: 2026-12-25 20:31\nMode: Auto-listen\nModel: Streaming Bilingual EN/ZH\n\n"
        ));
        assert!(
            after_first.contains(
                "[20:31] Me: Let's confirm the Q4 release checklist before we wrap up.\n"
            )
        );

        // Second utterance with CJK text and third utterance with [Overlap] tag.
        writer
            .append_utterance(
                &started_at,
                "Remote 1",
                "下周三发布前完成压力测试，DirectML 显存已稳定在 0 MB 空闲。",
                false,
            )
            .expect("write second utterance");
        writer
            .append_utterance(
                &started_at,
                "Remote 2",
                "I will verify the Windows installer upgrade path tonight.",
                true,
            )
            .expect("write third utterance");

        let final_content = fs::read_to_string(&path).expect("read final content");
        assert!(final_content.contains(
            "[20:31] Remote 1: 下周三发布前完成压力测试，DirectML 显存已稳定在 0 MB 空闲。\n"
        ));
        assert!(final_content.contains(
            "[20:31] Remote 2 [Overlap]: I will verify the Windows installer upgrade path tonight.\n"
        ));

        // Exactly one file exists in output_dir (no intermediate or temp files).
        let entries: Vec<_> = fs::read_dir(&output_dir)
            .expect("read_dir")
            .collect::<Result<Vec<_>, _>>()
            .expect("entries");
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn session_writer_resolves_same_minute_filename_collisions() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("transcripts");
        let started_at = fixed_time("2026-12-25T20:31:00+00:00[UTC]");
        let metadata = TranscriptMetadata {
            started_at: started_at.clone(),
            mode_label: "Auto-listen".to_owned(),
            model_name: "Streaming English".to_owned(),
        };

        let utterance = "Quarterly architecture review for Windows deployment";
        let mut w1 = TranscriptSessionWriter::new(output_dir.clone(), None, metadata.clone());
        let p1 = w1
            .append_utterance(&started_at, "Me", utterance, false)
            .expect("write 1")
            .path()
            .to_path_buf();

        let mut w2 = TranscriptSessionWriter::new(output_dir.clone(), None, metadata.clone());
        let p2 = w2
            .append_utterance(&started_at, "Me", utterance, false)
            .expect("write 2")
            .path()
            .to_path_buf();

        let mut w3 = TranscriptSessionWriter::new(output_dir, None, metadata);
        let p3 = w3
            .append_utterance(&started_at, "Me", utterance, false)
            .expect("write 3")
            .path()
            .to_path_buf();

        assert_ne!(p1, p2);
        assert_ne!(p2, p3);
        assert!(
            p2.file_name()
                .and_then(|n| n.to_str())
                .unwrap()
                .ends_with(" (2).txt")
        );
        assert!(
            p3.file_name()
                .and_then(|n| n.to_str())
                .unwrap()
                .ends_with(" (3).txt")
        );
    }

    #[test]
    fn session_writer_falls_back_when_primary_output_dir_is_unwritable() {
        let temp = tempfile::tempdir().expect("tempdir");
        // Block primary_dir by placing a regular file at that path so create_dir_all fails cleanly.
        let blocked_primary = temp.path().join("blocked-output-dir");
        fs::write(&blocked_primary, b"not a directory").expect("create blocker file");
        let fallback_dir = temp.path().join("unsaved-transcripts");

        let started_at = fixed_time("2026-12-25T20:31:00+00:00[UTC]");
        let metadata = TranscriptMetadata {
            started_at: started_at.clone(),
            mode_label: "Always-on".to_owned(),
            model_name: "Streaming Bilingual EN/ZH".to_owned(),
        };

        let mut writer =
            TranscriptSessionWriter::new(blocked_primary, Some(fallback_dir.clone()), metadata);
        let outcome = writer
            .append_utterance(
                &started_at,
                "Me",
                "Verify failover storage preserves every finalized sentence.",
                false,
            )
            .expect("fallback write must succeed");

        let fallback_path = match outcome {
            WriteOutcome::Fallback {
                path,
                primary_error,
            } => {
                assert_ne!(primary_error, "");
                path
            }
            WriteOutcome::Primary(_) => panic!("expected fallback write outcome"),
        };

        assert!(writer.is_using_fallback());
        let canonical_fallback = fs::canonicalize(&fallback_dir).expect("canonical fallback");
        assert_eq!(fallback_path.parent(), Some(canonical_fallback.as_path()));

        // Subsequent utterances also continue writing cleanly to the fallback file.
        let second = writer
            .append_utterance(&started_at, "Remote 1", "Second sentence preserved.", false)
            .expect("second fallback write");
        assert_eq!(second.path(), fallback_path.as_path());

        let saved = fs::read_to_string(&fallback_path).expect("read fallback transcript");
        assert!(
            saved.contains(
                "[20:31] Me: Verify failover storage preserves every finalized sentence.\n"
            )
        );
        assert!(saved.contains("[20:31] Remote 1: Second sentence preserved.\n"));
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
