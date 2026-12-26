//! Session coordinator orchestrating listening state, 1.5 s pre-speech buffering,
//! VAD gating, on-demand inference worker lifecycle, crash-safe transcript saving,
//! floating subtitle snapshots, and system tray notifications.

use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf, Prefix};

use jiff::ZonedDateTime;
use thiserror::Error;

use crate::catalog::{ExecutionProvider, find_profile, format_missing_models_reason};
use crate::config::{AppConfig, ConfigError};
use crate::pipeline::hallucination::is_non_speech_or_degenerate_repetition;
use crate::pipeline::ring_buffer::PreSpeechRingBuffer;
use crate::pipeline::state_machine::{
    ListeningState, ListeningStateMachine, MISSING_MODELS_ERROR_REASON, PipelineActions,
};
use crate::ports::{
    AudioDeviceEvent, AudioSource, DualAudioFrame, InferenceBackend, MAX_SUBTITLE_LINES,
    NotificationAction, NotificationLevel, OverlayPresenter, PortError, SubtitleLine,
    SubtitleSnapshot, TrayNotification, TrayNotifier, TrayState, UtteranceEvent, VadFrameDecision,
    VoiceActivityDetector,
};
use crate::storage::{StorageError, TranscriptMetadata, TranscriptSessionWriter, WriteOutcome};

/// Per-frame Silero VAD probability threshold required to accumulate speech onset (`>= 0.55`).
pub const VAD_ONSET_PROB_THRESHOLD: f32 = 0.55;

/// Per-frame Silero VAD probability threshold required to sustain an active channel (`>= 0.35`).
pub const VAD_SUSTAIN_PROB_THRESHOLD: f32 = 0.35;

/// Consecutive `32 ms` frames at or above [`VAD_ONSET_PROB_THRESHOLD`] required on a single
/// channel before confirming speech onset (`4 * 32 ms = 128 ms <= 300 ms`).
pub const VAD_ONSET_CONSECUTIVE_FRAMES: usize = 4;

/// Speech probability threshold alias matching [`VAD_ONSET_PROB_THRESHOLD`].
pub const VAD_SPEECH_THRESHOLD: f32 = VAD_ONSET_PROB_THRESHOLD;

/// Subdirectory under `%APPDATA%\Audex\` used when the user's primary output directory is unwritable.
pub const FALLBACK_TRANSCRIPTS_SUBDIR: &str = "unsaved-transcripts";

/// Maximum character length for GPU fallback tray notification bodies so they fit comfortably
/// within Windows `NOTIFYICONDATAW::szInfo` (255 UTF-16 code units) and toast widths without
/// truncating the trailing fallback explanation.
pub const MAX_GPU_FALLBACK_BODY_CHARS: usize = 180;

const CPU_FALLBACK_TITLE: &str = "Switched Inference to CPU";
const DIRECTML_FALLBACK_TITLE: &str = "Switched Inference to DirectML";
const CPU_FALLBACK_SUFFIX: &str = "Continuing on CPU.";
const DIRECTML_HYBRID_FALLBACK_SUFFIX: &str = "Continuing with DirectML encoder + CPU decoder.";
const DIRECTML_FALLBACK_SUFFIX: &str = "Continuing with DirectML.";

/// Errors returned by [`SessionCoordinator`] operations.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Underlying audio, VAD, inference, overlay, or tray adapter error.
    #[error(transparent)]
    Port(#[from] PortError),
    /// Transcript persistence error (both primary and fallback writes failed, or path unsafe).
    #[error(transparent)]
    Storage(#[from] StorageError),
    /// Invalid configuration update rejected before mutating live coordinator state.
    #[error(transparent)]
    Config(#[from] ConfigError),
}

/// Filesystem directory roots used by [`SessionCoordinator`] to resolve transcript paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionPaths {
    /// User's Documents directory used when `AppConfig::output_dir` is `None`.
    pub user_documents_dir: PathBuf,
    /// Fallback transcript directory (typically `%APPDATA%\Audex\unsaved-transcripts\`).
    pub fallback_output_dir: PathBuf,
}

impl SessionPaths {
    /// Builds [`SessionPaths`] from the user's Documents directory and `%APPDATA%\Audex` config root.
    pub fn from_app_dirs(user_documents_dir: PathBuf, app_data_dir: &Path) -> Self {
        Self {
            user_documents_dir,
            fallback_output_dir: app_data_dir.join(FALLBACK_TRANSCRIPTS_SUBDIR),
        }
    }
}

/// Returns the human-readable display name for `config.active_model_profile`.
pub fn active_model_display_name(config: &AppConfig) -> &str {
    find_profile(&config.active_model_profile)
        .map_or(config.active_model_profile.as_str(), |profile| {
            profile.display_name
        })
}

/// Formats the Windows system tray tooltip string for `state` and `config`.
pub fn format_tray_tooltip(state: &ListeningState, config: &AppConfig) -> String {
    format!(
        "Audex — {} ({})",
        state.tray_state(),
        active_model_display_name(config)
    )
}

/// Formats the Windows system tray tooltip while `Silero VAD v6.3` is automatically
/// downloading in `Auto-listen` mode.
pub fn format_tray_tooltip_downloading_vad(config: &AppConfig) -> String {
    format!(
        "Audex — Downloading Silero VAD v6.3... ({})",
        active_model_display_name(config)
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackTarget {
    Cpu,
    DirectMlHybrid,
    DirectMl,
}

fn detect_fallback_target(collapsed: &str) -> FallbackTarget {
    let lower = collapsed.to_ascii_lowercase();
    let explicitly_cpu = lower.contains("continuing on cpu")
        || lower.contains("fell back to cpu")
        || lower.contains("falling back to cpu")
        || lower.contains("restarted inference worker on cpu")
        || lower.contains("directml also unavailable");

    if !explicitly_cpu {
        if lower.contains("directml encoder") && lower.contains("cpu decoder") {
            return FallbackTarget::DirectMlHybrid;
        }
        if lower.contains("continuing with directml")
            || lower.contains("fell back to directml")
            || lower.contains("falling back to directml")
        {
            return FallbackTarget::DirectMl;
        }
    }
    FallbackTarget::Cpu
}

fn strip_trailing_fallback_clauses(input: &str) -> String {
    const TRAILING_CLAUSES: &[&str] = &[
        "continuing with directml encoder + cpu decoder",
        "falling back to directml encoder + cpu decoder",
        "fell back to directml encoder + cpu decoder",
        "continuing with directml",
        "falling back to directml",
        "fell back to directml",
        "continuing transcription on cpu fallback",
        "continuing on cpu fallback",
        "continuing on cpu",
        "restarted inference worker on cpu fallback",
        "restarted inference worker on cpu",
        "falling back to cpu",
        "fell back to cpu",
    ];

    let mut current = input.trim();
    loop {
        let trimmed_end = current
            .trim_end_matches(|ch: char| ch.is_whitespace() || matches!(ch, '.' | ';' | ',' | ':'));
        let lower = trimmed_end.to_ascii_lowercase();
        let mut stripped_any = false;

        for clause in TRAILING_CLAUSES {
            let parenthesized = format!("({clause})");
            if lower.ends_with(&parenthesized) {
                let cut = trimmed_end.len() - parenthesized.len();
                current = trimmed_end[..cut].trim_end_matches(|ch: char| {
                    ch.is_whitespace() || matches!(ch, ';' | ',' | '.' | ':' | '-')
                });
                stripped_any = true;
                break;
            }
            if lower.ends_with(clause) {
                let cut = trimmed_end.len() - clause.len();
                let at_boundary = cut == 0
                    || trimmed_end[..cut].ends_with(|ch: char| {
                        ch.is_whitespace() || matches!(ch, ';' | ',' | '.' | ':' | '(' | '-')
                    });
                if at_boundary {
                    current = trimmed_end[..cut].trim_end_matches(|ch: char| {
                        ch.is_whitespace() || matches!(ch, ';' | ',' | '.' | ':' | '-')
                    });
                    stripped_any = true;
                    break;
                }
            }
        }

        if !stripped_any {
            return trimmed_end.to_owned();
        }
    }
}

fn has_any_extension_ci(path: &str, exts: &[&str]) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|ext| exts.iter().any(|target| ext.eq_ignore_ascii_case(target)))
}

fn extract_dll_basename(raw: &str) -> Option<String> {
    let trimmed = raw.trim_matches(|ch: char| {
        matches!(
            ch,
            '"' | '\'' | '(' | ')' | '[' | ']' | ',' | ';' | ':' | '.'
        )
    });
    if trimmed.len() <= 4 || !has_any_extension_ci(trimmed, &["dll"]) {
        return None;
    }
    let basename = trimmed
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(trimmed)
        .trim_matches(|ch: char| matches!(ch, '"' | '\'' | '(' | ')' | '[' | ']'));
    if basename.len() <= 4 || !has_any_extension_ci(basename, &["dll"]) {
        return None;
    }
    Some(basename.to_owned())
}

fn detect_load_library_dll_summary(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    if !lower.contains("loadlibrary failed") {
        return None;
    }

    let mut found_dll = None;
    for quote in ['"', '\''] {
        let mut rest = text;
        while let Some(start) = rest.find(quote) {
            let after_start = &rest[start + 1..];
            let Some(end) = after_start.find(quote) else {
                break;
            };
            if let Some(dll) = extract_dll_basename(&after_start[..end]) {
                found_dll = Some(dll);
                break;
            }
            rest = &after_start[end + 1..];
        }
        if found_dll.is_some() {
            break;
        }
    }

    if found_dll.is_none() {
        found_dll = text.split_whitespace().find_map(extract_dll_basename);
    }

    if let Some(dll) = found_dll {
        let dll_lower = dll.to_ascii_lowercase();
        let prefix = if dll_lower.contains("cuda")
            || dll_lower.contains("cudnn")
            || dll_lower.contains("cublas")
            || dll_lower.contains("cudart")
            || dll_lower.contains("cufft")
            || dll_lower.contains("nvrtc")
            || lower.contains("cuda")
        {
            "CUDA provider DLL"
        } else if dll_lower.contains("dml")
            || dll_lower.contains("directml")
            || lower.contains("directml")
        {
            "DirectML provider DLL"
        } else {
            "Provider DLL"
        };
        return Some(format!("{prefix} ({dll}) unavailable"));
    }

    if lower.contains("cuda") {
        Some("CUDA provider DLL unavailable".to_owned())
    } else if lower.contains("directml") {
        Some("DirectML provider DLL unavailable".to_owned())
    } else {
        Some("GPU provider DLL unavailable".to_owned())
    }
}

/// Strips `[ONNXRuntimeError]` tags and their leading `: <code> : <severity> :` segments
/// (case-insensitively) from an ONNX Runtime error message while preserving the readable text
/// before and after each tag.
pub fn strip_onnxruntime_error_tags(input: &str) -> String {
    const TAG: &str = "[onnxruntimeerror]";
    let mut current = input.to_owned();
    while let Some(pos) = current.to_ascii_lowercase().find(TAG) {
        let before = current[..pos].trim_end().to_owned();
        let mut after = current[pos + TAG.len()..].trim_start();
        for _ in 0..3 {
            let Some(after_colon) = after.strip_prefix(':') else {
                break;
            };
            let rest = after_colon.trim_start();
            let Some(next_colon) = rest.find(':') else {
                after = rest;
                break;
            };
            let seg = rest[..next_colon].trim();
            let is_code_or_severity =
                !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
            if is_code_or_severity {
                after = &rest[next_colon..];
            } else {
                after = rest;
                break;
            }
        }
        if let Some(after_colon) = after.strip_prefix(':') {
            after = after_colon.trim_start();
        }
        current = if before.is_empty() {
            after.to_owned()
        } else if after.is_empty() {
            before
        } else {
            format!("{before} {after}")
        };
    }
    current
}

fn strip_failed_to_load_model_prefix(input: &str) -> String {
    const PREFIX: &str = "failed to load onnx model '";
    let lower = input.to_ascii_lowercase();
    let Some(pos) = lower.find(PREFIX) else {
        return input.to_owned();
    };
    let rest = &input[pos + PREFIX.len()..];
    let Some((_, after_model)) = rest.split_once("' on ") else {
        return input.to_owned();
    };
    let Some((ep_name, detail)) = after_model.split_once(": ") else {
        return input.to_owned();
    };
    let ep_clean = ep_name.trim();
    let detail_clean = detail.trim();
    let prefix_before = input[..pos].trim_end();
    let replacement = if detail_clean
        .to_ascii_lowercase()
        .starts_with(&ep_clean.to_ascii_lowercase())
    {
        detail_clean.to_owned()
    } else {
        format!("{ep_clean} model load failed: {detail_clean}")
    };
    if prefix_before.is_empty() {
        replacement
    } else {
        format!("{prefix_before} {replacement}")
    }
}

fn looks_like_filesystem_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    let has_windows_drive = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/');
    if has_windows_drive || s.starts_with(r"\\") || s.contains('\\') {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    s.contains('/')
        && (s.starts_with('/')
            || lower.contains("/_work/")
            || lower.contains("/onnxruntime/")
            || has_any_extension_ci(s, &["onnx", "dll", "cc", "cpp", "h", "hpp"]))
}

fn sanitize_quoted_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let next_quote = rest.find(['"', '\'']);
        let Some(start) = next_quote else {
            out.push_str(rest);
            break;
        };
        let quote = rest.as_bytes()[start] as char;
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        let Some(end) = after_open.find(quote) else {
            out.push(quote);
            out.push_str(after_open);
            break;
        };
        let inside = &after_open[..end];
        if inside.is_empty() {
            // Drop empty quote pairs such as ORT's `error 126 ""`.
        } else if looks_like_filesystem_path(inside) {
            if let Some(dll) = extract_dll_basename(inside) {
                out.push_str(&dll);
            }
        } else {
            out.push(quote);
            out.push_str(inside);
            out.push(quote);
        }
        rest = &after_open[end + 1..];
    }
    out
}

/// Returns `true` when `token` is an ONNX Runtime C++ build path, source location, symbol frame,
/// or empty quote token that should be removed from user-facing error summaries.
pub fn is_ort_cpp_diagnostic_noise(token: &str) -> bool {
    if token.is_empty() || token == "\"\"" || token == "''" {
        return true;
    }
    let lower = token.to_ascii_lowercase();
    lower.contains(r"\_work\")
        || lower.contains("/_work/")
        || lower.contains("provider_bridge_ort")
        || lower.contains(r"\onnxruntime\")
        || lower.contains("/onnxruntime/")
        || lower.contains("onnxruntime::")
        || lower.contains(".cc:")
        || lower.contains(".cpp:")
        || lower.contains(".hpp:")
        || lower.contains(".h:")
        || lower.contains(".cxx:")
}

fn is_cpp_or_path_noise(core: &str) -> bool {
    is_ort_cpp_diagnostic_noise(core)
        || has_any_extension_ci(core, &["onnx"])
        || looks_like_filesystem_path(core)
}

fn sanitize_fallback_detail(input: &str) -> String {
    let mut text = input.trim();
    if let Some(stripped) = text
        .strip_prefix("inference error:")
        .or_else(|| text.strip_prefix("Inference error:"))
    {
        text = stripped.trim();
    }

    let text = strip_failed_to_load_model_prefix(text);
    let text = strip_onnxruntime_error_tags(&text);
    let text = sanitize_quoted_paths(&text);

    let mut kept_tokens: Vec<String> = Vec::new();
    for token in text.split_whitespace() {
        let lead_len = token
            .bytes()
            .take_while(|b| matches!(b, b'(' | b'['))
            .count();
        let after_lead = &token[lead_len..];
        let trail_len = after_lead
            .bytes()
            .rev()
            .take_while(|b| matches!(b, b')' | b']' | b',' | b';' | b':' | b'.'))
            .count();
        let core_end = after_lead.len().saturating_sub(trail_len);
        let lead = &token[..lead_len];
        let core = &after_lead[..core_end];
        let trail = &after_lead[core_end..];

        if let Some(dll) = extract_dll_basename(core) {
            kept_tokens.push(format!("{lead}{dll}{trail}"));
            continue;
        }
        if is_cpp_or_path_noise(core) {
            let lead_parens: String = lead.chars().filter(|&c| c == '(').collect();
            let trail_parens: String = trail.chars().filter(|&c| c == ')').collect();
            if !lead_parens.is_empty() || !trail_parens.is_empty() {
                kept_tokens.push(format!("{lead_parens}{trail_parens}"));
            }
            continue;
        }
        kept_tokens.push(token.to_owned());
    }

    let mut cleaned = kept_tokens.join(" ");
    for (pat, rep) in [
        ("( ", "("),
        (" )", ")"),
        ("()", ""),
        ("(; ", "("),
        ("(: ", "("),
        ("; )", ")"),
        (": )", ")"),
        ("  ", " "),
    ] {
        while cleaned.contains(pat) {
            cleaned = cleaned.replace(pat, rep);
        }
    }

    // Remove any unmatched stray parentheses left behind after stripping C++ frames.
    let open_count = cleaned.chars().filter(|&c| c == '(').count();
    let close_count = cleaned.chars().filter(|&c| c == ')').count();
    if open_count != close_count {
        cleaned = cleaned.replace(['(', ')'], "");
    }

    cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, ':' | ';' | ',' | '.' | '-'))
        .to_owned()
}

fn assemble_concise_fallback_body(detail: &str, suffix: &str) -> String {
    let clean_detail = detail
        .trim()
        .trim_end_matches(|ch: char| ch.is_whitespace() || matches!(ch, '.' | ';' | ',' | ':'));
    let clean_detail = if clean_detail.is_empty() {
        "GPU provider unavailable"
    } else {
        clean_detail
    };

    let separator = if clean_detail.ends_with(['!', '?']) {
        " "
    } else {
        ". "
    };
    let full_len =
        clean_detail.chars().count() + separator.chars().count() + suffix.chars().count();
    if full_len <= MAX_GPU_FALLBACK_BODY_CHARS {
        return format!("{clean_detail}{separator}{suffix}");
    }

    // Truncate only the middle detail with `…` before appending ` {suffix}` so the trailing
    // fallback mode explanation is never truncated.
    let budget = MAX_GPU_FALLBACK_BODY_CHARS
        .saturating_sub(suffix.chars().count())
        .saturating_sub(2);
    let mut prefix: String = clean_detail.chars().take(budget).collect();
    if clean_detail
        .chars()
        .nth(budget)
        .is_some_and(|ch| !ch.is_whitespace())
        && let Some(last_space) = prefix.rfind(' ')
        && last_space >= prefix.len() / 2
    {
        prefix.truncate(last_space);
    }
    let trimmed_prefix = prefix.trim_end_matches(|ch: char| {
        ch.is_whitespace() || matches!(ch, '.' | ';' | ',' | ':' | '(' | '-')
    });
    if trimmed_prefix.is_empty() {
        suffix.to_owned()
    } else {
        format!("{trimmed_prefix}… {suffix}")
    }
}

fn format_concise_gpu_fallback_notification_collapsed(
    collapsed: &str,
    target: FallbackTarget,
) -> (String, String) {
    let (title, suffix) = match target {
        FallbackTarget::Cpu => (CPU_FALLBACK_TITLE, CPU_FALLBACK_SUFFIX),
        FallbackTarget::DirectMlHybrid => {
            (DIRECTML_FALLBACK_TITLE, DIRECTML_HYBRID_FALLBACK_SUFFIX)
        }
        FallbackTarget::DirectMl => (DIRECTML_FALLBACK_TITLE, DIRECTML_FALLBACK_SUFFIX),
    };

    let stripped = strip_trailing_fallback_clauses(collapsed);
    let detail = detect_load_library_dll_summary(&stripped)
        .unwrap_or_else(|| sanitize_fallback_detail(&stripped));
    let body = assemble_concise_fallback_body(&detail, suffix);
    (title.to_owned(), body)
}

/// Formats a raw GPU fallback reason into a concise, user-facing `(title, body)` pair suitable
/// for Windows system tray notifications.
///
/// Strips raw ONNX Runtime C++ paths (`E:\_work\...`, `provider_bridge_ort`, `[ONNXRuntimeError]`,
/// local `.onnx` paths), recognizes missing provider DLL diagnostics, preserves whether execution
/// continues on `"DirectML encoder + CPU decoder"` vs `"CPU"`, and guarantees
/// `body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS` without ever truncating the trailing
/// fallback explanation.
pub fn format_concise_gpu_fallback_notification(raw_reason: &str) -> (String, String) {
    let collapsed = raw_reason.split_whitespace().collect::<Vec<_>>().join(" ");
    let target = detect_fallback_target(&collapsed);
    format_concise_gpu_fallback_notification_collapsed(&collapsed, target)
}

fn record_first_error(slot: &mut Option<PipelineError>, result: Result<(), PipelineError>) {
    if let Err(err) = result
        && slot.is_none()
    {
        *slot = Some(err);
    }
}

/// Strips a Windows verbatim local-drive prefix (`\\?\<Drive>:\...`) while leaving UNC
/// (`\\?\UNC\...`), volume-GUID (`\\?\Volume{...}\...`), and non-verbatim paths untouched.
fn normalize_reveal_transcript_path(path: &Path) -> PathBuf {
    let is_verbatim_disk = matches!(
        path.components().next(),
        Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::VerbatimDisk(_))
    );
    if is_verbatim_disk
        && let Some(raw) = path.to_str()
        && let Some(stripped) = raw.strip_prefix(r"\\?\")
        && let [drive, b':', b'\\', ..] = stripped.as_bytes()
        && drive.is_ascii_alphabetic()
    {
        return PathBuf::from(stripped);
    }
    path.to_path_buf()
}

type WallClock = Box<dyn Fn() -> ZonedDateTime + Send>;

#[derive(Debug, Default, Clone, Copy)]
struct ChannelVadHysteresis {
    speech_active: bool,
    consecutive_onset_frames: usize,
}

impl ChannelVadHysteresis {
    fn update(&mut self, probability: f32) -> bool {
        if self.speech_active {
            if probability >= VAD_SUSTAIN_PROB_THRESHOLD {
                true
            } else {
                self.speech_active = false;
                self.consecutive_onset_frames = 0;
                false
            }
        } else if probability >= VAD_ONSET_PROB_THRESHOLD {
            self.consecutive_onset_frames = self.consecutive_onset_frames.saturating_add(1);
            if self.consecutive_onset_frames >= VAD_ONSET_CONSECUTIVE_FRAMES {
                self.speech_active = true;
                true
            } else {
                false
            }
        } else {
            self.consecutive_onset_frames = 0;
            false
        }
    }

    const fn reset(&mut self) {
        self.speech_active = false;
        self.consecutive_onset_frames = 0;
    }
}

/// Coordinates the end-to-end Audex domain pipeline across decoupled port traits.
pub struct SessionCoordinator<V, I, O, T> {
    config: AppConfig,
    paths: SessionPaths,
    primary_output_dir: PathBuf,
    state_machine: ListeningStateMachine,
    ring_buffer: PreSpeechRingBuffer,
    mic_vad_state: ChannelVadHysteresis,
    system_vad_state: ChannelVadHysteresis,
    vad: V,
    inference: I,
    overlay: O,
    tray: T,
    session_started_at: Option<ZonedDateTime>,
    session_writer: Option<TranscriptSessionWriter>,
    fallback_notified_for_session: bool,
    last_fallback_notified_key: Option<(String, ExecutionProvider, FallbackTarget)>,
    finalized_lines: VecDeque<SubtitleLine>,
    active_partials: Vec<(AudioSource, SubtitleLine)>,
    clock: WallClock,
}

impl<V, I, O, T> SessionCoordinator<V, I, O, T>
where
    V: VoiceActivityDetector,
    I: InferenceBackend,
    O: OverlayPresenter,
    T: TrayNotifier,
{
    /// Creates a new [`SessionCoordinator`] in [`ListeningState::Idle`] using the system wall clock.
    pub fn new(
        config: AppConfig,
        paths: SessionPaths,
        vad: V,
        inference: I,
        overlay: O,
        tray: T,
    ) -> Self {
        let primary_output_dir = config.resolve_output_dir(&paths.user_documents_dir);
        let state_machine = ListeningStateMachine::new(config.listening_mode);
        Self {
            config,
            paths,
            primary_output_dir,
            state_machine,
            ring_buffer: PreSpeechRingBuffer::new(),
            mic_vad_state: ChannelVadHysteresis::default(),
            system_vad_state: ChannelVadHysteresis::default(),
            vad,
            inference,
            overlay,
            tray,
            session_started_at: None,
            session_writer: None,
            fallback_notified_for_session: false,
            last_fallback_notified_key: None,
            finalized_lines: VecDeque::with_capacity(MAX_SUBTITLE_LINES),
            active_partials: Vec::with_capacity(2),
            clock: Box::new(ZonedDateTime::now),
        }
    }

    /// Replaces the wall-clock provider (used in deterministic tests).
    #[must_use]
    pub fn with_clock<F>(mut self, clock: F) -> Self
    where
        F: Fn() -> ZonedDateTime + Send + 'static,
    {
        self.clock = Box::new(clock);
        self
    }

    /// Returns the current [`ListeningState`].
    pub const fn state(&self) -> &ListeningState {
        self.state_machine.state()
    }

    /// Returns the active [`AppConfig`].
    pub const fn config(&self) -> &AppConfig {
        &self.config
    }

    /// Returns a mutable reference to the underlying [`InferenceBackend`] adapter.
    pub const fn inference_mut(&mut self) -> &mut I {
        &mut self.inference
    }

    /// Formats the current system tray tooltip for the coordinator's state and active model.
    pub fn tooltip(&self) -> String {
        format_tray_tooltip(self.state_machine.state(), &self.config)
    }

    /// Returns the currently open transcript file path, if a finalized utterance has been saved.
    pub fn current_transcript_path(&self) -> Option<&Path> {
        self.session_writer
            .as_ref()
            .and_then(TranscriptSessionWriter::current_path)
    }

    /// Returns the current [`SubtitleSnapshot`] reflecting finalized lines and up to two
    /// independent live partial lines (`Mic` and `System`), ordered with the most recently
    /// updated partial last at the bottom.
    pub fn subtitle_snapshot(&self) -> SubtitleSnapshot {
        let has_content = !self.finalized_lines.is_empty() || !self.active_partials.is_empty();
        if self.state_machine.state() != &ListeningState::Transcribing || !has_content {
            return SubtitleSnapshot::hidden(self.config.subtitle_font_size);
        }

        let max_finalized = MAX_SUBTITLE_LINES.saturating_sub(self.active_partials.len());
        let skip = self.finalized_lines.len().saturating_sub(max_finalized);
        let mut lines: Vec<SubtitleLine> =
            self.finalized_lines.iter().skip(skip).cloned().collect();
        lines.extend(self.active_partials.iter().map(|(_, line)| line.clone()));

        SubtitleSnapshot {
            visible: true,
            font_size_pt: self.config.subtitle_font_size,
            lines,
        }
    }

    /// Consumes the coordinator and returns the underlying port adapters.
    pub fn into_parts(self) -> (V, I, O, T) {
        (self.vad, self.inference, self.overlay, self.tray)
    }

    /// Starts listening in the configured mode, or transitions to [`ListeningState::Error`]
    /// if required local models are missing.
    pub fn start_listening(
        &mut self,
        models_ready: bool,
    ) -> Result<PipelineActions, PipelineError> {
        let was_active = self.state_machine.state().is_active();
        let actions = self
            .state_machine
            .start_listening(self.config.listening_mode, models_ready);

        if !models_ready {
            return self.finish_error_transition(
                actions,
                "Models Required",
                MISSING_MODELS_ERROR_REASON,
            );
        }

        if !was_active {
            self.vad.reset();
            self.reset_vad_hysteresis();
            self.ring_buffer.clear();
        }

        if actions.start_worker {
            self.ensure_worker_started_with_fallback()?;
        }

        if actions.state_changed || !was_active {
            self.update_tray_state()?;
        }
        Ok(actions)
    }

    /// Stops listening, flushing any active session and shutting down the inference worker.
    ///
    /// Runs every teardown step unconditionally so an early I/O or IPC failure never leaks
    /// GPU VRAM, leaves an open transcript session, or leaves the floating overlay stuck.
    pub fn stop_listening(&mut self) -> Result<PipelineActions, PipelineError> {
        let actions = self.state_machine.stop_listening();
        self.apply_teardown_actions(actions, true)
    }

    /// Processes a single incoming 16 kHz mono frame from either `Mic` or `System`.
    pub fn on_audio_frame(&mut self, frame: DualAudioFrame) -> Result<(), PipelineError> {
        if !self.state_machine.state().is_active() {
            return Ok(());
        }

        let raw_prob = self
            .vad
            .speech_probability_for(frame.source, &frame.samples)?;
        let vad_decision = self.evaluate_channel_vad(frame.source, raw_prob);

        match self.state_machine.state() {
            ListeningState::Monitoring | ListeningState::Listening => {
                if !vad_decision.is_speech {
                    self.ring_buffer.push(frame, vad_decision);
                    return Ok(());
                }

                let actions = self.state_machine.on_speech_detected(frame.timestamp_ms);
                self.session_started_at = Some((self.clock)());

                if actions.start_worker {
                    self.ensure_worker_started_with_fallback()?;
                }
                if actions.state_changed {
                    self.update_tray_state()?;
                }

                if actions.replay_pre_speech {
                    let buffered = self.ring_buffer.drain_ordered();
                    for pre_frame in &buffered {
                        self.process_inference_frame(&pre_frame.frame, pre_frame.vad)?;
                    }
                }
                self.process_inference_frame(&frame, vad_decision)?;
                Ok(())
            }
            ListeningState::Transcribing => {
                if vad_decision.is_speech {
                    let _ = self.state_machine.on_speech_detected(frame.timestamp_ms);
                }
                self.process_inference_frame(&frame, vad_decision)?;
                Ok(())
            }
            ListeningState::Idle | ListeningState::Error { .. } => Ok(()),
        }
    }

    /// Advances silence and worker-idle timers at `now_ms`.
    ///
    /// Runs every teardown step unconditionally and returns the first encountered error, if any.
    pub fn on_tick(&mut self, now_ms: u64) -> Result<PipelineActions, PipelineError> {
        let actions = self.state_machine.on_tick(
            now_ms,
            self.config.session_silence_timeout_secs,
            self.config.worker_idle_timeout_secs,
        );
        self.apply_teardown_actions(actions, false)
    }

    fn apply_teardown_actions(
        &mut self,
        actions: PipelineActions,
        reset_capture_state: bool,
    ) -> Result<PipelineActions, PipelineError> {
        let mut first_err: Option<PipelineError> = None;

        if actions.flush_session {
            match self.inference.flush_session() {
                Ok(flushed) => {
                    record_first_error(&mut first_err, self.handle_utterances(flushed, false));
                }
                Err(err) => record_first_error(&mut first_err, Err(PipelineError::Port(err))),
            }
        }

        if actions.close_session {
            record_first_error(&mut first_err, self.close_active_session());
        }

        if reset_capture_state {
            self.ring_buffer.clear();
            self.vad.reset();
            self.reset_vad_hysteresis();
            self.clear_subtitle_lines();
        }

        if actions.hide_overlay {
            self.clear_subtitle_lines();
            record_first_error(&mut first_err, self.present_hidden_overlay());
        }

        if actions.shutdown_worker {
            record_first_error(
                &mut first_err,
                self.inference
                    .shutdown_worker()
                    .map_err(PipelineError::Port),
            );
        }

        if actions.state_changed {
            record_first_error(&mut first_err, self.update_tray_state());
        }

        match first_err {
            Some(err) => Err(err),
            None => Ok(actions),
        }
    }

    /// Applies a live Settings update without interrupting an active transcript session.
    ///
    /// - Validates `new_config` before mutating state.
    /// - Immediately applies `subtitle_font_size`, `output_dir`, timeouts, `listening_mode`,
    ///   and diarization/overlap toggles.
    /// - If `active_model_profile`, `execution_provider`, `enable_remote_diarization`, or
    ///   `enable_overlap_separation` changed while the worker is running, flushes the current
    ///   utterance (only when `Transcribing`), restarts the worker cleanly, and preserves the
    ///   active transcript file.
    pub fn apply_config_update(&mut self, new_config: AppConfig) -> Result<(), PipelineError> {
        new_config.validate()?;

        let profile_changed = self.config.active_model_profile != new_config.active_model_profile;
        let ep_changed = self.config.execution_provider != new_config.execution_provider;
        let diarization_changed =
            self.config.enable_remote_diarization != new_config.enable_remote_diarization;
        let overlap_changed =
            self.config.enable_overlap_separation != new_config.enable_overlap_separation;
        let font_changed = self.config.subtitle_font_size != new_config.subtitle_font_size;
        let listening_mode_changed = self.config.listening_mode != new_config.listening_mode;
        let worker_reload_needed =
            profile_changed || ep_changed || diarization_changed || overlap_changed;

        self.primary_output_dir = new_config.resolve_output_dir(&self.paths.user_documents_dir);
        self.config = new_config;
        if profile_changed || ep_changed {
            self.last_fallback_notified_key = None;
        }

        let mut tray_updated = false;
        let mut worker_just_started = false;
        if listening_mode_changed {
            let actions = self.state_machine.set_mode(self.config.listening_mode);
            if actions.state_changed {
                self.reset_vad_hysteresis();
            }
            if actions.start_worker {
                self.ensure_worker_started_with_fallback()?;
                worker_just_started = true;
            }
            if actions.state_changed {
                self.update_tray_state()?;
                tray_updated = true;
            }
        }

        if worker_reload_needed && !worker_just_started {
            self.reload_worker()?;
        }

        if profile_changed && !tray_updated {
            self.update_tray_state()?;
        }

        if font_changed {
            let snapshot = self.subtitle_snapshot();
            if snapshot.visible {
                self.overlay.present(&snapshot)?;
            }
        }

        Ok(())
    }

    /// Surfaces audio hot-plug and system sleep/resume events via tray notifications
    /// while preserving any active transcription session.
    pub fn on_audio_device_event(&mut self, event: AudioDeviceEvent) -> Result<(), PipelineError> {
        let notification = match event {
            AudioDeviceEvent::DeviceChanged {
                source,
                device_name,
            } => TrayNotification::new(
                NotificationLevel::Info,
                "Audio Device Changed",
                format!("{source} audio switched to {device_name}."),
            ),
            AudioDeviceEvent::DeviceLost { source, reason } => TrayNotification::new(
                NotificationLevel::Warning,
                "Audio Device Disconnected",
                format!(
                    "{source} audio device lost ({reason}). Reconnecting automatically; active transcript preserved."
                ),
            ),
            AudioDeviceEvent::DeviceRecovered {
                source,
                device_name,
            } => TrayNotification::new(
                NotificationLevel::Info,
                "Audio Device Recovered",
                format!("{source} audio reconnected to {device_name}."),
            ),
            AudioDeviceEvent::SystemSuspended => TrayNotification::new(
                NotificationLevel::Info,
                "Audio Paused for Sleep",
                "System suspended. Audio devices will reconnect automatically on wake.",
            ),
            AudioDeviceEvent::SystemResumed => TrayNotification::new(
                NotificationLevel::Info,
                "Audio Resumed",
                "System resumed from sleep. Reconnecting audio devices.",
            ),
        };

        self.tray.notify(&notification)?;
        Ok(())
    }

    /// Resets GPU fallback notification deduplication so the next fallback event after a
    /// runtime environment change (for example installing or removing the isolated CUDA runtime
    /// pack) is surfaced once.
    pub fn reset_fallback_notification_dedup(&mut self) {
        self.last_fallback_notified_key = None;
    }

    /// Flushes any active utterance (when `Transcribing`), shuts down the running inference
    /// worker cleanly, and clears any stale partial overlay lines while keeping the listening
    /// state and open transcript session intact.
    ///
    /// Returns `Ok(true)` if a worker was running and shut down, or `Ok(false)` if no worker
    /// was running. Always shuts down the worker even if flushing returns an error so OS DLL
    /// locks and GPU VRAM are released.
    pub fn suspend_worker(&mut self) -> Result<bool, PipelineError> {
        if !self.inference.is_worker_running() {
            return Ok(false);
        }
        let mut first_err: Option<PipelineError> = None;
        if self.state_machine.state() == &ListeningState::Transcribing {
            match self.inference.flush_session() {
                Ok(flushed) => {
                    record_first_error(&mut first_err, self.handle_utterances(flushed, true));
                }
                Err(err) => record_first_error(&mut first_err, Err(PipelineError::Port(err))),
            }
        }
        record_first_error(
            &mut first_err,
            self.inference
                .shutdown_worker()
                .map_err(PipelineError::Port),
        );
        record_first_error(&mut first_err, self.clear_active_partials_and_refresh());
        match first_err {
            Some(err) => Err(err),
            None => Ok(true),
        }
    }

    /// Starts the inference worker if Audex is actively listening (`Listening` or `Transcribing`)
    /// and no worker is currently running (for example after [`Self::suspend_worker`] during
    /// CUDA runtime pack deletion).
    pub fn resume_worker_if_active(&mut self) -> Result<(), PipelineError> {
        if matches!(
            self.state_machine.state(),
            ListeningState::Listening | ListeningState::Transcribing
        ) && !self.inference.is_worker_running()
        {
            self.ensure_worker_started_with_fallback()?;
        }
        Ok(())
    }

    /// Flushes any active utterances and restarts the running inference worker while
    /// preserving the active transcript session.
    ///
    /// Does nothing if no inference worker is currently running.
    pub fn reload_worker(&mut self) -> Result<(), PipelineError> {
        if !self.inference.is_worker_running() {
            return Ok(());
        }
        if self.state_machine.state() == &ListeningState::Transcribing {
            let flushed = self.inference.flush_session()?;
            self.handle_utterances(flushed, true)?;
        }
        self.inference.shutdown_worker()?;
        self.clear_active_partials_and_refresh()?;
        self.ensure_worker_started_with_fallback()
    }

    /// Transitions the coordinator into [`ListeningState::Error`] with a concise English
    /// `title` and `reason`, cleanly tearing down any active session, worker, or overlay,
    /// updating the tray icon, and surfacing an error notification.
    pub fn report_error(
        &mut self,
        title: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<PipelineActions, PipelineError> {
        let reason = reason.into();
        let actions = self.state_machine.on_error(reason.clone());
        self.finish_error_transition(actions, title, reason)
    }

    /// Transitions the coordinator into [`ListeningState::Error`] with an explicit
    /// missing-models diagnostic naming every missing required model's display name,
    /// cleanly tearing down any active session, worker, or overlay, updating the tray
    /// icon, and surfacing a `"Models Required"` error notification.
    pub fn report_missing_models(
        &mut self,
        missing_profile_ids: &[&str],
    ) -> Result<PipelineActions, PipelineError> {
        self.report_error(
            "Models Required",
            format_missing_models_reason(missing_profile_ids),
        )
    }

    fn finish_error_transition(
        &mut self,
        actions: PipelineActions,
        title: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<PipelineActions, PipelineError> {
        let mut first_err: Option<PipelineError> = None;

        if actions.close_session {
            record_first_error(&mut first_err, self.close_active_session());
        }
        if actions.shutdown_worker {
            record_first_error(
                &mut first_err,
                self.inference
                    .shutdown_worker()
                    .map_err(PipelineError::Port),
            );
        }
        self.ring_buffer.clear();
        self.vad.reset();
        self.reset_vad_hysteresis();
        self.clear_subtitle_lines();
        if actions.hide_overlay {
            record_first_error(&mut first_err, self.present_hidden_overlay());
        }
        record_first_error(&mut first_err, self.update_tray_state());
        record_first_error(
            &mut first_err,
            self.tray
                .notify(&TrayNotification::new(
                    NotificationLevel::Error,
                    title,
                    reason,
                ))
                .map_err(PipelineError::Port),
        );

        match first_err {
            Some(err) => Err(err),
            None => Ok(actions),
        }
    }

    /// Surfaces a recoverable GPU fallback reported by the inference worker as a concise,
    /// untruncated tray warning, deduplicated per
    /// `(active_model_profile, execution_provider, fallback_target)` until the user changes
    /// model profile or execution provider, or execution degrades to a different fallback target
    /// (for example `DirectML` -> `CPU`).
    pub fn report_worker_fallback(&mut self, reason: &str) -> Result<(), PipelineError> {
        let collapsed = reason.split_whitespace().collect::<Vec<_>>().join(" ");
        let target = detect_fallback_target(&collapsed);
        let key = (
            self.config.active_model_profile.clone(),
            self.config.execution_provider,
            target,
        );
        if self.last_fallback_notified_key.as_ref() == Some(&key) {
            return Ok(());
        }
        let (title, body) = format_concise_gpu_fallback_notification_collapsed(&collapsed, target);
        self.tray.notify(&TrayNotification::new(
            NotificationLevel::Warning,
            title,
            body,
        ))?;
        self.last_fallback_notified_key = Some(key);
        Ok(())
    }

    /// Recovers from [`ListeningState::Error`] back into the standby state for the active mode.
    pub fn on_recovered(&mut self) -> Result<PipelineActions, PipelineError> {
        let actions = self.state_machine.on_recovered(self.config.listening_mode);
        if actions.state_changed {
            self.vad.reset();
            self.reset_vad_hysteresis();
            self.ring_buffer.clear();
        }
        if actions.start_worker {
            self.ensure_worker_started_with_fallback()?;
        }
        if actions.state_changed {
            self.update_tray_state()?;
        }
        Ok(actions)
    }

    fn active_model_display_name(&self) -> &str {
        active_model_display_name(&self.config)
    }

    fn update_tray_state(&mut self) -> Result<(), PipelineError> {
        let tray_state: TrayState = self.state_machine.state().tray_state();
        let tooltip = self.tooltip();
        self.tray.set_state(tray_state, &tooltip)?;
        Ok(())
    }

    fn present_hidden_overlay(&mut self) -> Result<(), PipelineError> {
        let hidden = SubtitleSnapshot::hidden(self.config.subtitle_font_size);
        self.overlay.present(&hidden)?;
        Ok(())
    }

    fn clear_subtitle_lines(&mut self) {
        self.finalized_lines.clear();
        self.active_partials.clear();
    }

    fn clear_partial_for_source(&mut self, source: AudioSource) -> bool {
        let before = self.active_partials.len();
        self.active_partials.retain(|(s, _)| *s != source);
        self.active_partials.len() != before
    }

    fn clear_active_partials_and_refresh(&mut self) -> Result<(), PipelineError> {
        if self.active_partials.is_empty() {
            return Ok(());
        }
        self.active_partials.clear();
        if self.state_machine.state() == &ListeningState::Transcribing {
            let snapshot = self.subtitle_snapshot();
            self.overlay.present(&snapshot)?;
        }
        Ok(())
    }

    fn ensure_worker_started_with_fallback(&mut self) -> Result<(), PipelineError> {
        match self.inference.ensure_started(&self.config) {
            Ok(()) => Ok(()),
            Err(primary_err) => self.handle_worker_failure(primary_err, false),
        }
    }

    const fn reset_vad_hysteresis(&mut self) {
        self.mic_vad_state.reset();
        self.system_vad_state.reset();
    }

    fn evaluate_channel_vad(&mut self, source: AudioSource, raw_prob: f32) -> VadFrameDecision {
        let mut decision = VadFrameDecision::new(raw_prob, false);
        decision.is_speech = match source {
            AudioSource::Mic => self.mic_vad_state.update(decision.probability),
            AudioSource::System => self.system_vad_state.update(decision.probability),
        };
        decision
    }

    fn process_inference_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: VadFrameDecision,
    ) -> Result<(), PipelineError> {
        match self.inference.process_frame(frame, vad) {
            Ok(events) => self.handle_utterances(events, true),
            Err(primary_err) => {
                self.handle_worker_failure(primary_err, true)?;
                match self.inference.process_frame(frame, vad) {
                    Ok(retry_events) => self.handle_utterances(retry_events, true),
                    Err(retry_err) => self.enter_fatal_error(retry_err),
                }
            }
        }
    }

    fn handle_worker_failure(
        &mut self,
        primary_err: PortError,
        allow_cpu_restart: bool,
    ) -> Result<(), PipelineError> {
        let reason = primary_err.to_string();

        if self.config.execution_provider != ExecutionProvider::Cpu {
            // Ensure any half-alive GPU worker is torn down before retrying on CPU.
            let _ = self.inference.shutdown_worker();
            let mut cpu_config = self.config.clone();
            cpu_config.execution_provider = ExecutionProvider::Cpu;
            if self.inference.ensure_started(&cpu_config).is_ok() {
                let _ = self.clear_active_partials_and_refresh();
                let _ = self.report_worker_fallback(&reason);
                return Ok(());
            }
        } else if allow_cpu_restart {
            let _ = self.inference.shutdown_worker();
            if self.inference.ensure_started(&self.config).is_ok() {
                let _ = self.clear_active_partials_and_refresh();
                let _ = self.tray.notify(&TrayNotification::new(
                    NotificationLevel::Warning,
                    "Inference Worker Restarted",
                    format!(
                        "Local speech recognition worker stopped unexpectedly ({reason}) and was restarted on CPU."
                    ),
                ));
                return Ok(());
            }
        }

        self.enter_fatal_error(primary_err)
    }

    fn enter_fatal_error(&mut self, err: PortError) -> Result<(), PipelineError> {
        let reason = err.to_string();
        let actions = self.state_machine.on_error(reason.clone());
        if actions.close_session {
            let _ = self.close_active_session();
        }
        if actions.shutdown_worker {
            let _ = self.inference.shutdown_worker();
        }
        self.ring_buffer.clear();
        self.reset_vad_hysteresis();
        self.clear_subtitle_lines();
        if actions.hide_overlay {
            let _ = self.present_hidden_overlay();
        }
        let _ = self.update_tray_state();
        let _ = self.tray.notify(&TrayNotification::new(
            NotificationLevel::Error,
            "Inference Worker Error",
            format!("Local speech recognition failed: {reason}"),
        ));
        Err(PipelineError::Port(err))
    }

    fn handle_utterances(
        &mut self,
        events: Vec<UtteranceEvent>,
        update_overlay: bool,
    ) -> Result<(), PipelineError> {
        let mut any_visible_change = false;

        for event in events {
            let trimmed = event.text.trim();
            if trimmed.is_empty() || is_non_speech_or_degenerate_repetition(trimmed) {
                if event.is_final && self.clear_partial_for_source(event.source) {
                    any_visible_change = true;
                }
                continue;
            }

            let now = (self.clock)();
            let line = SubtitleLine {
                timestamp_hhmm: now.strftime("%H:%M").to_string(),
                speaker: event.speaker,
                text: trimmed.to_owned(),
                is_final: event.is_final,
                overlap: event.overlap,
            };

            if event.is_final {
                // Persist before mutating visible finalized lines so disk failures never leave
                // unsaved utterances marked as finalized in the overlay.
                self.persist_finalized_utterance(&now, &event, trimmed)?;
                let _ = self.clear_partial_for_source(event.source);
                if self.finalized_lines.len() >= MAX_SUBTITLE_LINES {
                    self.finalized_lines.pop_front();
                }
                self.finalized_lines.push_back(line);
            } else {
                self.active_partials.retain(|(s, _)| *s != event.source);
                self.active_partials.push((event.source, line));
            }
            any_visible_change = true;
        }

        if update_overlay && any_visible_change {
            let snapshot = self.subtitle_snapshot();
            self.overlay.present(&snapshot)?;
        }

        Ok(())
    }

    fn persist_finalized_utterance(
        &mut self,
        timestamp: &ZonedDateTime,
        event: &UtteranceEvent,
        text: &str,
    ) -> Result<(), PipelineError> {
        if self.session_writer.is_none() {
            let started_at = self
                .session_started_at
                .clone()
                .unwrap_or_else(|| timestamp.clone());
            let metadata = TranscriptMetadata {
                started_at,
                mode_label: self.config.listening_mode.display_label().to_owned(),
                model_name: self.active_model_display_name().to_owned(),
            };
            self.session_writer = Some(TranscriptSessionWriter::new(
                self.primary_output_dir.clone(),
                Some(self.paths.fallback_output_dir.clone()),
                metadata,
            ));
        }

        let speaker_str = event.speaker.to_string();
        let outcome = self
            .session_writer
            .as_mut()
            .expect("session writer initialized above")
            .append_utterance(timestamp, &speaker_str, text, event.overlap);

        match outcome {
            Ok(WriteOutcome::Primary(_)) => Ok(()),
            Ok(WriteOutcome::Fallback {
                path,
                primary_error,
            }) => {
                if !self.fallback_notified_for_session {
                    self.fallback_notified_for_session = true;
                    self.tray.notify(&TrayNotification::new(
                        NotificationLevel::Warning,
                        "Output Folder Unavailable",
                        format!(
                            "Could not write to the configured output folder ({primary_error}). Saved transcript to fallback path: {}",
                            path.display()
                        ),
                    ))?;
                }
                Ok(())
            }
            Err(storage_err) => {
                let _ = self.tray.notify(&TrayNotification::new(
                    NotificationLevel::Error,
                    "Transcript Save Failed",
                    format!("Failed to write transcript: {storage_err}"),
                ));
                Err(PipelineError::Storage(storage_err))
            }
        }
    }

    fn close_active_session(&mut self) -> Result<(), PipelineError> {
        self.session_started_at = None;
        self.fallback_notified_for_session = false;
        self.reset_vad_hysteresis();

        let Some(writer) = self.session_writer.take() else {
            return Ok(());
        };

        if let Some(path) = writer.current_path() {
            let reveal_path = normalize_reveal_transcript_path(path);
            let display_name = reveal_path
                .file_name()
                .and_then(|name| name.to_str())
                .map_or_else(|| reveal_path.display().to_string(), str::to_owned);
            self.tray.notify(&TrayNotification {
                level: NotificationLevel::Info,
                title: "Transcript Saved".to_owned(),
                body: format!("Saved transcript: {display_name}"),
                action: Some(NotificationAction::RevealTranscript(reveal_path)),
            })?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::{Arc, Mutex};

    use mockall::Sequence;

    use crate::ports::{
        AudioSource, MockInferenceBackend, MockOverlayPresenter, MockTrayNotifier,
        MockVoiceActivityDetector, SpeakerLabel,
    };

    use super::*;

    const FIXED_UTC: &str = "2026-12-25T20:31:00+00:00[UTC]";

    fn fixed_clock(iso: &'static str) -> impl Fn() -> ZonedDateTime + Send + 'static {
        move || iso.parse().expect("parse fixed zoned datetime")
    }

    fn audio_frame(source: AudioSource, timestamp_ms: u64, level: f32) -> DualAudioFrame {
        DualAudioFrame {
            source,
            samples: vec![level; 512],
            sample_rate_hz: 16_000,
            rms_dbfs: -20.0,
            timestamp_ms,
        }
    }

    /// Feeds [`VAD_ONSET_CONSECUTIVE_FRAMES`] consecutive 32 ms speech frames ending at
    /// `confirm_timestamp_ms` so per-channel 4-frame VAD onset confirmation triggers cleanly.
    fn feed_onset_frames<V, I, O, T>(
        coord: &mut SessionCoordinator<V, I, O, T>,
        source: AudioSource,
        confirm_timestamp_ms: u64,
        level: f32,
    ) -> Result<(), PipelineError>
    where
        V: VoiceActivityDetector,
        I: InferenceBackend,
        O: OverlayPresenter,
        T: TrayNotifier,
    {
        let frames = VAD_ONSET_CONSECUTIVE_FRAMES as u64;
        for idx in 0..frames {
            let offset = (frames - 1 - idx) * 32;
            let ts = confirm_timestamp_ms.saturating_sub(offset);
            coord.on_audio_frame(audio_frame(source, ts, level))?;
        }
        Ok(())
    }

    fn utterance(
        source: AudioSource,
        speaker: SpeakerLabel,
        text: &str,
        is_final: bool,
        overlap: bool,
        timestamp_ms: u64,
    ) -> UtteranceEvent {
        UtteranceEvent {
            source,
            speaker,
            text: text.to_owned(),
            is_final,
            overlap,
            timestamp_ms,
        }
    }

    fn test_paths(root: &Path) -> SessionPaths {
        SessionPaths {
            user_documents_dir: root.join("Documents"),
            fallback_output_dir: root.join("AppData").join(FALLBACK_TRANSCRIPTS_SUBDIR),
        }
    }

    struct AutoListenFixture {
        vad: MockVoiceActivityDetector,
        inference: MockInferenceBackend,
        overlay: MockOverlayPresenter,
        tray: MockTrayNotifier,
        processed_frames: Arc<Mutex<Vec<(AudioSource, u64, VadFrameDecision)>>>,
        snapshots: Arc<Mutex<Vec<SubtitleSnapshot>>>,
        tray_states: Arc<Mutex<Vec<(TrayState, String)>>>,
        tray_notes: Arc<Mutex<Vec<TrayNotification>>>,
    }

    fn auto_listen_frame_events(timestamp_ms: u64) -> Vec<UtteranceEvent> {
        match timestamp_ms {
            1_000 => vec![
                utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "Let's confirm the Q4 release checklist.",
                    true,
                    false,
                    1_000,
                ),
                utterance(
                    AudioSource::System,
                    SpeakerLabel::Speaker(1),
                    "DirectML idle VRAM is zero.",
                    true,
                    false,
                    1_000,
                ),
            ],
            1_200 => vec![utterance(
                AudioSource::System,
                SpeakerLabel::Speaker(2),
                "Windows installer upgrade checks passed.",
                true,
                true,
                1_200,
            )],
            1_400 => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Mic,
                "Shipping tomorrow",
                false,
                false,
                1_400,
            )],
            _ => Vec::new(),
        }
    }

    fn build_auto_listen_fixture() -> AutoListenFixture {
        let mut vad = MockVoiceActivityDetector::new();
        let mut vad_seq = Sequence::new();
        vad.expect_reset()
            .times(1)
            .in_sequence(&mut vad_seq)
            .return_const(());
        vad.expect_speech_probability_for()
            .times(2)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.12));
        vad.expect_speech_probability_for()
            .times(6)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.88));

        let processed_frames = Arc::new(Mutex::new(Vec::new()));
        let frame_log = Arc::clone(&processed_frames);
        let mut inference = MockInferenceBackend::new();
        let mut inf_seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut inf_seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(8)
            .in_sequence(&mut inf_seq)
            .returning(move |frame, vad| {
                frame_log.lock().expect("lock frame_log").push((
                    frame.source,
                    frame.timestamp_ms,
                    vad,
                ));
                Ok(auto_listen_frame_events(frame.timestamp_ms))
            });
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut inf_seq)
            .returning(|| {
                Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "Shipping tomorrow morning.",
                    true,
                    false,
                    1_500,
                )])
            });
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut inf_seq)
            .returning(|| Ok(()));

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&snapshots);
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(4).returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let tray_states = Arc::new(Mutex::new(Vec::new()));
        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let state_log = Arc::clone(&tray_states);
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(3).returning(move |st, tip| {
            state_log
                .lock()
                .expect("lock tray states")
                .push((st, tip.to_owned()));
            Ok(())
        });
        tray.expect_notify().times(1).returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        AutoListenFixture {
            vad,
            inference,
            overlay,
            tray,
            processed_frames,
            snapshots,
            tray_states,
            tray_notes,
        }
    }

    fn assert_saved_transcript_notification(
        notes: &[TrayNotification],
        file_name: &str,
        transcript_path: &Path,
    ) {
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Info);
        assert_eq!(notes[0].title, "Transcript Saved");
        assert!(notes[0].body.contains(file_name));
        let expected_reveal = normalize_reveal_transcript_path(transcript_path);
        assert!(
            !expected_reveal
                .to_str()
                .is_some_and(|raw| raw.starts_with(r"\\?\")),
            "RevealTranscript notification path must strip Windows verbatim disk prefix"
        );
        assert_eq!(
            notes[0].action,
            Some(NotificationAction::RevealTranscript(expected_reveal))
        );
    }

    #[test]
    fn auto_listen_onset_replays_prespeech_updates_overlay_saves_transcript_and_releases_worker() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        let config = AppConfig {
            output_dir: Some(output_dir.clone()),
            ..AppConfig::default()
        };
        let fixture = build_auto_listen_fixture();
        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            fixture.vad,
            fixture.inference,
            fixture.overlay,
            fixture.tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start listening");
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        // Silent pre-speech frames stay in RAM only (no output dir created yet).
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 200, 0.01))
            .expect("silent system");
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 100, 0.01))
            .expect("silent mic");
        assert!(coord.current_transcript_path().is_none());
        assert!(!output_dir.exists());

        // 4-frame speech onset triggers worker start, replays buffered frames with their real
        // VadFrameDecisions ahead of 1_000, and creates the direct transcript file.
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("onset frames");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        let transcript_path = coord
            .current_transcript_path()
            .expect("transcript file created on first finalized utterance")
            .to_path_buf();
        let file_name = transcript_path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("utf-8 filename");
        assert!(file_name.starts_with("202612252031 "));
        assert_eq!(
            transcript_path.extension().and_then(|e| e.to_str()),
            Some("txt")
        );

        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_200, 0.4))
            .expect("overlap frame");
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_400, 0.4))
            .expect("partial frame");

        assert_eq!(
            *fixture.processed_frames.lock().expect("read frame_log"),
            vec![
                (AudioSource::Mic, 100, VadFrameDecision::new(0.12, false)),
                (AudioSource::System, 200, VadFrameDecision::new(0.12, false)),
                (AudioSource::Mic, 904, VadFrameDecision::new(0.88, false)),
                (AudioSource::Mic, 936, VadFrameDecision::new(0.88, false)),
                (AudioSource::Mic, 968, VadFrameDecision::new(0.88, false)),
                (AudioSource::Mic, 1_000, VadFrameDecision::new(0.88, true)),
                (
                    AudioSource::System,
                    1_200,
                    VadFrameDecision::new(0.88, false)
                ),
                (AudioSource::Mic, 1_400, VadFrameDecision::new(0.88, true)),
            ]
        );

        {
            let snaps = fixture.snapshots.lock().expect("read snapshots");
            assert_eq!(snaps.len(), 3);
            let active = &snaps[2];
            assert!(active.visible);
            assert_eq!(active.font_size_pt, 12);
            assert_eq!(active.lines.len(), 4);
            assert_eq!(active.lines[0].speaker, SpeakerLabel::Mic);
            assert_eq!(active.lines[1].speaker, SpeakerLabel::Speaker(1));
            assert_eq!(active.lines[2].speaker, SpeakerLabel::Speaker(2));
            assert!(active.lines[2].overlap);
            assert!(!active.lines[3].is_final);
            assert_eq!(active.lines[3].text, "Shipping tomorrow");
        }

        // 30 s silence closes session, flushes final line, hides overlay, notifies user.
        let close_actions = coord.on_tick(31_400).expect("silence close tick");
        assert!(close_actions.close_session);
        assert!(close_actions.hide_overlay);
        assert!(!close_actions.shutdown_worker);
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        {
            let snaps = fixture.snapshots.lock().expect("read snapshots");
            assert_eq!(snaps.len(), 4);
            assert!(!snaps[3].visible);
            assert_eq!(snaps[3].lines.len(), 0);
        }

        let saved_text = fs::read_to_string(&transcript_path).expect("read saved transcript");
        assert!(saved_text.contains("[20:31] Mic: Let's confirm the Q4 release checklist.\n"));
        assert!(saved_text.contains("[20:31] Speaker 1: DirectML idle VRAM is zero.\n"));
        assert!(
            saved_text.contains(
                "[20:31] Speaker 2 [Overlap]: Windows installer upgrade checks passed.\n"
            )
        );
        assert!(saved_text.contains("[20:31] Mic: Shipping tomorrow morning.\n"));

        assert_saved_transcript_notification(
            &fixture.tray_notes.lock().expect("read tray notes"),
            file_name,
            &transcript_path,
        );

        // 60 s idle shuts down inference worker to release VRAM.
        let idle_actions = coord.on_tick(61_400).expect("worker idle tick");
        assert!(idle_actions.shutdown_worker);

        let observed_states: Vec<TrayState> = fixture
            .tray_states
            .lock()
            .expect("read tray states")
            .iter()
            .map(|(st, _)| *st)
            .collect();
        assert_eq!(
            observed_states,
            vec![
                TrayState::Monitoring,
                TrayState::Transcribing,
                TrayState::Monitoring,
            ]
        );
    }

    #[test]
    fn missing_required_models_transitions_to_error_and_notifies_without_starting_worker() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        let mut inference = MockInferenceBackend::new();
        let mut overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();

        inference.expect_ensure_started().times(0);
        overlay.expect_present().times(1).returning(|snap| {
            assert!(!snap.visible);
            Ok(())
        });
        tray.expect_set_state()
            .times(1)
            .returning(|state, tooltip| {
                assert_eq!(state, TrayState::Error);
                assert!(tooltip.contains("Error"));
                Ok(())
            });
        tray.expect_notify().times(1).returning(|note| {
            assert_eq!(note.level, NotificationLevel::Error);
            assert!(note.body.contains("Settings -> Models"));
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            AppConfig::default(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        let actions = coord
            .start_listening(false)
            .expect("start with missing models");
        assert!(matches!(actions.new_state, ListeningState::Error { .. }));
        assert!(matches!(coord.state(), ListeningState::Error { .. }));
    }

    fn always_speech_vad(frames: usize) -> MockVoiceActivityDetector {
        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(frames)
            .returning(|_, _| Ok(0.9));
        vad
    }

    fn build_live_switch_inference_mock() -> MockInferenceBackend {
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.active_model_profile, "streaming-bilingual-zh-en");
                Ok(())
            });
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "First utterance before model switch.",
                        true,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_is_worker_running()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| true);
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| {
                Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "Flushed utterance during switch.",
                    true,
                    false,
                    1_500,
                )])
            });
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.active_model_profile, "streaming-en");
                Ok(())
            });
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "Third utterance after model switch.",
                    true,
                    false,
                    2_000,
                )])
            });
        inference
    }

    #[test]
    fn live_model_profile_update_flushes_restarts_worker_and_preserves_active_transcript_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(4).returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(3).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            build_live_switch_inference_mock(),
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("frame 1 onset");

        let original_path = coord
            .current_transcript_path()
            .expect("session file open")
            .to_path_buf();

        // Invalid config update is rejected without mutating live config.
        let invalid_cfg = AppConfig {
            subtitle_font_size: 99,
            ..config.clone()
        };
        assert!(matches!(
            coord.apply_config_update(invalid_cfg),
            Err(PipelineError::Config(_))
        ));
        assert_eq!(coord.config().subtitle_font_size, 12);

        // Live update of active_model_profile + font size restarts worker cleanly.
        let mut updated = config;
        updated
            .set_active_model_profile("streaming-en")
            .expect("valid profile");
        updated.subtitle_font_size = 24;
        coord
            .apply_config_update(updated)
            .expect("apply live config update");

        assert_eq!(
            coord.current_transcript_path(),
            Some(original_path.as_path())
        );
        assert_eq!(coord.subtitle_snapshot().font_size_pt, 24);

        coord
            .on_audio_frame(audio_frame(AudioSource::System, 2_000, 0.5))
            .expect("frame 2");
        assert_eq!(
            coord.current_transcript_path(),
            Some(original_path.as_path())
        );

        let content = fs::read_to_string(&original_path).expect("read transcript");
        assert!(content.contains("First utterance before model switch.\n"));
        assert!(content.contains("Flushed utterance during switch.\n"));
        assert!(content.contains("Third utterance after model switch.\n"));
    }

    #[test]
    fn unwritable_primary_output_dir_uses_fallback_and_fires_warning_notification() {
        let temp = tempfile::tempdir().expect("tempdir");
        let blocked_primary = temp.path().join("blocked-output-dir");
        fs::write(&blocked_primary, b"file blocking directory creation")
            .expect("write blocker file");

        let paths = test_paths(temp.path());
        let expected_fallback_dir = paths.fallback_output_dir.clone();
        let config = AppConfig {
            output_dir: Some(blocked_primary),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);
        let mut inference = MockInferenceBackend::new();
        let mut overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();

        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(5)
            .returning(|frame, _| {
                if frame.timestamp_ms >= 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        &format!("Sentence at {}", frame.timestamp_ms),
                        true,
                        false,
                        frame.timestamp_ms,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        overlay.expect_present().times(2).returning(|_| Ok(()));
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let fallback_name = expected_fallback_dir
            .file_name()
            .expect("fallback dir name")
            .to_string_lossy()
            .into_owned();
        tray.expect_notify().times(1).returning(move |note| {
            assert_eq!(note.level, NotificationLevel::Warning);
            assert!(note.body.contains(fallback_name.as_str()));
            Ok(())
        });

        let mut coord = SessionCoordinator::new(config, paths, vad, inference, overlay, tray)
            .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("first fallback write");
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 2_000, 0.5))
            .expect("second fallback write");

        let saved_path = coord
            .current_transcript_path()
            .expect("fallback transcript path")
            .to_path_buf();
        let canonical_fallback =
            fs::canonicalize(&expected_fallback_dir).expect("canonical fallback dir");
        assert_eq!(saved_path.parent(), Some(canonical_fallback.as_path()));
        let text = fs::read_to_string(&saved_path).expect("read fallback transcript");
        assert!(text.contains("Sentence at 1000"));
        assert!(text.contains("Sentence at 2000"));
    }

    #[test]
    fn audio_device_lost_and_recovered_notifies_user_without_losing_active_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);
        let mut inference = MockInferenceBackend::new();
        let mut overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();

        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(5)
            .returning(|frame, _| {
                if frame.timestamp_ms < 1_000 {
                    return Ok(Vec::new());
                }
                let speaker = if frame.source == AudioSource::Mic {
                    SpeakerLabel::Mic
                } else {
                    SpeakerLabel::System
                };
                Ok(vec![utterance(
                    frame.source,
                    speaker,
                    &format!("Utterance {}", frame.timestamp_ms),
                    true,
                    false,
                    frame.timestamp_ms,
                )])
            });
        overlay.expect_present().times(2).returning(|_| Ok(()));
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut notify_seq = Sequence::new();
        tray.expect_notify()
            .times(1)
            .in_sequence(&mut notify_seq)
            .returning(|note| {
                assert_eq!(note.level, NotificationLevel::Warning);
                assert!(note.body.contains("Mic"));
                assert!(!note.body.contains("Me audio"));
                assert!(note.body.contains("USB headset unplugged"));
                Ok(())
            });
        tray.expect_notify()
            .times(1)
            .in_sequence(&mut notify_seq)
            .returning(|note| {
                assert_eq!(note.level, NotificationLevel::Info);
                assert!(note.body.contains("Mic"));
                assert!(note.body.contains("Built-in Microphone"));
                Ok(())
            });
        tray.expect_notify()
            .times(1)
            .in_sequence(&mut notify_seq)
            .returning(|note| {
                assert_eq!(note.level, NotificationLevel::Info);
                assert!(note.body.contains("System"));
                assert!(!note.body.contains("Remote"));
                assert!(note.body.contains("Speakers (Realtek)"));
                Ok(())
            });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("before device loss");
        let active_path = coord
            .current_transcript_path()
            .expect("active session")
            .to_path_buf();

        coord
            .on_audio_device_event(AudioDeviceEvent::DeviceLost {
                source: AudioSource::Mic,
                reason: "USB headset unplugged".to_owned(),
            })
            .expect("device lost event");
        assert_eq!(coord.state(), &ListeningState::Transcribing);
        assert_eq!(coord.current_transcript_path(), Some(active_path.as_path()));

        coord
            .on_audio_device_event(AudioDeviceEvent::DeviceRecovered {
                source: AudioSource::Mic,
                device_name: "Built-in Microphone".to_owned(),
            })
            .expect("device recovered event");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        coord
            .on_audio_device_event(AudioDeviceEvent::DeviceChanged {
                source: AudioSource::System,
                device_name: "Speakers (Realtek)".to_owned(),
            })
            .expect("system device changed event");

        coord
            .on_audio_frame(audio_frame(AudioSource::System, 2_000, 0.5))
            .expect("after device recovery");
        assert_eq!(coord.current_transcript_path(), Some(active_path.as_path()));

        let content = fs::read_to_string(&active_path).expect("read active session");
        assert!(content.contains("Utterance 1000"));
        assert!(content.contains("Utterance 2000"));
    }

    #[test]
    fn gpu_worker_start_failure_falls_back_to_cpu_and_notifies_user() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        };

        let vad = always_speech_vad(4);

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.execution_provider, ExecutionProvider::DirectMl);
                Err(PortError::Inference("DirectML device removed".to_owned()))
            });
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.execution_provider, ExecutionProvider::Cpu);
                Ok(())
            });
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Recovered cleanly on CPU.",
                        true,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(1).returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));
        tray.expect_notify().times(1).returning(|note| {
            assert_eq!(note.level, NotificationLevel::Warning);
            assert!(note.body.contains("DirectML device removed"));
            assert!(note.body.contains("CPU"));
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("CPU fallback succeeds");
        assert_eq!(coord.state(), &ListeningState::Transcribing);
        assert!(coord.current_transcript_path().is_some());
    }

    #[test]
    fn stop_listening_runs_full_teardown_even_when_flush_fails() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(2).return_const(());
        vad.expect_speech_probability_for()
            .times(4)
            .returning(|_, _| Ok(0.9));

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Saved before flush error.",
                        true,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Err(PortError::Inference("worker pipe broken".to_owned())));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(2).returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(3).returning(|_, _| Ok(()));
        tray.expect_notify().times(1).returning(|note| {
            assert_eq!(note.title, "Transcript Saved");
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("onset frames");
        assert!(coord.current_transcript_path().is_some());

        let err = coord
            .stop_listening()
            .expect_err("flush error should be surfaced after full teardown");
        assert!(err.to_string().contains("worker pipe broken"));
        assert_eq!(coord.state(), &ListeningState::Idle);
        assert!(coord.current_transcript_path().is_none());
        assert!(!coord.subtitle_snapshot().visible);
    }

    #[test]
    fn cpu_worker_crash_restarts_once_and_routes_second_failure_to_error_state() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::Cpu,
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        // First replayed frame crashes once, restarts cleanly, and succeeds on retry along with
        // the remaining 3 frames of the 4-frame onset window.
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| Err(PortError::Inference("transient crash".to_owned())));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Recovered on CPU restart.",
                        true,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        // Frame 2 crashes twice -> enters fatal Error state and closes session/overlay.
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| Err(PortError::Inference("fatal crash 1".to_owned())));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| Err(PortError::Inference("fatal crash 2".to_owned())));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(2).returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(3).returning(|_, _| Ok(()));
        // 1: Frame 1 restart warning, 2: Frame 2 restart warning,
        // 3: Transcript Saved on fatal close_session, 4: Inference Worker Error.
        tray.expect_notify().times(4).returning(|_| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5)
            .expect("CPU worker restart recovers frame 1");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        let err = coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 2_000, 0.5))
            .expect_err("second failure on retry must enter fatal error");
        assert!(err.to_string().contains("fatal crash 2"));
        assert!(matches!(coord.state(), ListeningState::Error { .. }));
        assert!(coord.current_transcript_path().is_none());
        assert!(!coord.subtitle_snapshot().visible);
    }

    #[test]
    fn coordinator_routes_per_source_vad_and_preserves_other_source_partial() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let seen_sources = Arc::new(Mutex::new(Vec::new()));
        let seen_log = Arc::clone(&seen_sources);
        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(5)
            .returning(move |src, _| {
                seen_log.lock().expect("lock seen").push(src);
                Ok(0.9)
            });

        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(5)
            .returning(|frame, _| {
                if frame.timestamp_ms < 1_000 {
                    return Ok(Vec::new());
                }
                if frame.source == AudioSource::Mic {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "I am still speaking",
                        false,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(vec![utterance(
                        AudioSource::System,
                        SpeakerLabel::Speaker(1),
                        "System sentence finished.",
                        true,
                        false,
                        1_100,
                    )])
                }
            });

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(2).returning(|_| Ok(()));
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("mic partial");
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_100, 0.5))
            .expect("system final");

        assert_eq!(
            *seen_sources.lock().expect("read seen"),
            vec![
                AudioSource::Mic,
                AudioSource::Mic,
                AudioSource::Mic,
                AudioSource::Mic,
                AudioSource::System
            ]
        );
        let snap = coord.subtitle_snapshot();
        assert_eq!(snap.lines.len(), 2);
        assert_eq!(snap.lines[0].speaker, SpeakerLabel::Speaker(1));
        assert!(snap.lines[0].is_final);
        assert_eq!(snap.lines[1].speaker, SpeakerLabel::Mic);
        assert!(!snap.lines[1].is_final);
    }

    #[test]
    fn toggling_diarization_reloads_running_worker_without_flushing_in_monitoring() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_is_worker_running()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| true);
        // Must NOT call flush_session while in Monitoring!
        inference.expect_flush_session().times(0);
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert!(!cfg.enable_remote_diarization);
                Ok(())
            });

        let overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(1).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );
        coord.start_listening(true).expect("start");
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        let updated = AppConfig {
            enable_remote_diarization: false,
            ..config
        };
        coord
            .apply_config_update(updated)
            .expect("diarization toggle reloads worker");
        assert!(coord.current_transcript_path().is_none());
    }

    #[test]
    fn report_error_transitions_to_error_and_tears_down_active_state() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::AlwaysOn,
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(2).return_const(());

        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_shutdown_worker()
            .times(1)
            .returning(|| Ok(()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(1).returning(|snap| {
            assert!(!snap.visible);
            Ok(())
        });

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));
        tray.expect_notify().times(1).returning(|note| {
            assert_eq!(note.level, NotificationLevel::Error);
            assert_eq!(note.title, "Audio Hardware Unavailable");
            assert!(note.body.contains("WASAPI"));
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );
        coord.start_listening(true).expect("start always-on");
        assert_eq!(coord.state(), &ListeningState::Listening);

        let actions = coord
            .report_error("Audio Hardware Unavailable", "WASAPI init failed")
            .expect("report audio error");
        assert!(actions.shutdown_worker);
        assert!(actions.hide_overlay);
        assert_eq!(
            coord.state(),
            &ListeningState::Error {
                reason: "WASAPI init failed".to_owned(),
            }
        );
        assert!(coord.tooltip().contains("Error"));
    }

    #[test]
    fn reload_worker_flushes_transcribing_session_and_restarts_worker() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(4)
            .returning(|_, _| Ok(0.9));

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "First line before reload.",
                        true,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_is_worker_running()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| true);
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| {
                Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "Flushed before addon deletion.",
                    true,
                    false,
                    1_100,
                )])
            });
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(2).returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("speech onset");
        let path_before = coord
            .current_transcript_path()
            .expect("transcript file created")
            .to_path_buf();

        coord.reload_worker().expect("reload running worker");
        assert_eq!(coord.state(), &ListeningState::Transcribing);
        assert_eq!(coord.current_transcript_path(), Some(path_before.as_path()));
        let content = fs::read_to_string(&path_before).expect("read transcript");
        assert!(content.contains("Flushed before addon deletion."));
    }

    #[test]
    fn report_missing_models_enters_error_state_and_notifies_every_missing_model() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let expected_reason = format_missing_models_reason(&[
            crate::catalog::DEFAULT_ASR_PROFILE_ID,
            crate::catalog::SILERO_VAD_PROFILE_ID,
        ]);
        let expected_for_notify = expected_reason.clone();

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());

        let inference = MockInferenceBackend::new();

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(1).returning(|snap| {
            assert!(!snap.visible);
            Ok(())
        });

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state()
            .times(1)
            .returning(|state, tooltip| {
                assert_eq!(state, TrayState::Error);
                assert!(tooltip.contains("Error"));
                Ok(())
            });
        tray.expect_notify().times(1).returning(move |note| {
            assert_eq!(note.level, NotificationLevel::Error);
            assert_eq!(note.title, "Models Required");
            assert_eq!(note.body, expected_for_notify);
            assert!(note.body.contains("Streaming Bilingual EN/ZH"));
            assert!(note.body.contains("Silero VAD v6.3"));
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        let actions = coord
            .report_missing_models(&[
                crate::catalog::DEFAULT_ASR_PROFILE_ID,
                crate::catalog::SILERO_VAD_PROFILE_ID,
            ])
            .expect("report missing models");
        assert!(actions.state_changed);
        assert!(actions.hide_overlay);
        assert_eq!(
            coord.state(),
            &ListeningState::Error {
                reason: expected_reason,
            }
        );
    }

    #[test]
    fn format_tray_tooltip_downloading_vad_names_vad_and_active_model() {
        let mut config = AppConfig::default();
        assert_eq!(
            format_tray_tooltip_downloading_vad(&config),
            "Audex — Downloading Silero VAD v6.3... (Streaming Bilingual EN/ZH)"
        );

        config
            .set_active_model_profile("streaming-en")
            .expect("set streaming-en");
        assert_eq!(
            format_tray_tooltip_downloading_vad(&config),
            "Audex — Downloading Silero VAD v6.3... (Streaming English)"
        );
    }

    #[test]
    fn non_transcript_notifications_carry_no_click_action() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        let inference = MockInferenceBackend::new();
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(1).returning(|_| Ok(()));

        let recorded = Arc::new(Mutex::new(Vec::new()));
        let notes_log = Arc::clone(&recorded);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(1).returning(|_, _| Ok(()));
        tray.expect_notify().times(3).returning(move |note| {
            notes_log.lock().expect("lock notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            AppConfig::default(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        coord
            .on_audio_device_event(AudioDeviceEvent::DeviceChanged {
                source: AudioSource::Mic,
                device_name: "USB Mic".to_owned(),
            })
            .expect("device event");
        coord
            .report_worker_fallback("DirectML unavailable")
            .expect("worker fallback");
        coord
            .report_error("Audio Error", "No capture device")
            .expect("report error");

        let notes = recorded.lock().expect("read recorded notes");
        assert_eq!(notes.len(), 3);
        for note in notes.iter() {
            assert_eq!(
                note.action, None,
                "non-transcript notification '{}' must not carry a click action",
                note.title
            );
        }
    }

    #[test]
    fn normalize_reveal_transcript_path_strips_only_verbatim_local_drive_prefix() {
        assert_eq!(
            normalize_reveal_transcript_path(Path::new(
                r"\\?\C:\Transcripts\202612252031 Sync.txt"
            )),
            PathBuf::from(r"C:\Transcripts\202612252031 Sync.txt")
        );
        assert_eq!(
            normalize_reveal_transcript_path(Path::new(r"D:\Transcripts\202612252031 Sync.txt")),
            PathBuf::from(r"D:\Transcripts\202612252031 Sync.txt")
        );
        assert_eq!(
            normalize_reveal_transcript_path(Path::new(r"\\?\UNC\server\share\transcript.txt")),
            PathBuf::from(r"\\?\UNC\server\share\transcript.txt")
        );
        assert_eq!(
            normalize_reveal_transcript_path(Path::new(
                r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\transcript.txt"
            )),
            PathBuf::from(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\transcript.txt")
        );
    }

    fn concurrent_partials_frame_events(
        source: AudioSource,
        timestamp_ms: u64,
    ) -> Vec<UtteranceEvent> {
        match (source, timestamp_ms) {
            (AudioSource::Mic, 1_000) => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Mic,
                "Final 1",
                true,
                false,
                1_000,
            )],
            (AudioSource::System, 1_100) => vec![utterance(
                AudioSource::System,
                SpeakerLabel::System,
                "Final 2",
                true,
                false,
                1_100,
            )],
            (AudioSource::Mic, 1_200) => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Speaker(1),
                "Final 3",
                true,
                false,
                1_200,
            )],
            (AudioSource::Mic, 1_300) => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Mic,
                "Mic partial v1",
                false,
                false,
                1_300,
            )],
            (AudioSource::System, 1_400) => vec![utterance(
                AudioSource::System,
                SpeakerLabel::System,
                "System partial v1",
                false,
                false,
                1_400,
            )],
            (AudioSource::Mic, 1_500) => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Mic,
                "Mic partial v2",
                false,
                false,
                1_500,
            )],
            (AudioSource::Mic, 1_600) => vec![utterance(
                AudioSource::Mic,
                SpeakerLabel::Speaker(1),
                "Final 4",
                true,
                false,
                1_600,
            )],
            (AudioSource::System, 1_700) => vec![utterance(
                AudioSource::System,
                SpeakerLabel::Speaker(2),
                "Final 5",
                true,
                false,
                1_700,
            )],
            _ => Vec::new(),
        }
    }

    #[test]
    fn concurrent_mic_and_system_partials_are_independent_ordered_capped_and_cleared_per_source() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(11);
        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(11)
            .returning(|frame, _| {
                Ok(concurrent_partials_frame_events(
                    frame.source,
                    frame.timestamp_ms,
                ))
            });

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(8).returning(|_| Ok(()));
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("onset mic final 1");
        for (src, ts) in [
            (AudioSource::System, 1_100),
            (AudioSource::Mic, 1_200),
            (AudioSource::Mic, 1_300),
        ] {
            coord
                .on_audio_frame(audio_frame(src, ts, 0.5))
                .expect("process frame");
        }

        // 3 finals + 1 Mic partial = 4 lines.
        let snap1 = coord.subtitle_snapshot();
        assert_eq!(snap1.lines.len(), MAX_SUBTITLE_LINES);
        assert_eq!(snap1.lines[0].text, "Final 1");
        assert_eq!(snap1.lines[1].text, "Final 2");
        assert_eq!(snap1.lines[2].text, "Final 3");
        assert_eq!(snap1.lines[3].text, "Mic partial v1");
        assert_eq!(snap1.lines[3].speaker, SpeakerLabel::Mic);
        assert!(!snap1.lines[3].is_final);

        // Add System partial: 2 newest finals ("Final 2", "Final 3") + 2 active partials
        // ordered [Mic partial v1, System partial v1] (most recently updated last).
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_400, 0.5))
            .expect("system partial");
        let snap2 = coord.subtitle_snapshot();
        assert_eq!(snap2.lines.len(), MAX_SUBTITLE_LINES);
        assert_eq!(snap2.lines[0].text, "Final 2");
        assert!(snap2.lines[0].is_final);
        assert_eq!(snap2.lines[1].text, "Final 3");
        assert!(snap2.lines[1].is_final);
        assert_eq!(snap2.lines[2].text, "Mic partial v1");
        assert_eq!(snap2.lines[2].speaker, SpeakerLabel::Mic);
        assert!(!snap2.lines[2].is_final);
        assert_eq!(snap2.lines[3].text, "System partial v1");
        assert_eq!(snap2.lines[3].speaker, SpeakerLabel::System);
        assert!(!snap2.lines[3].is_final);

        // Update Mic partial: both partials stay visible, now [System partial v1, Mic partial v2].
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_500, 0.5))
            .expect("mic partial v2");
        let snap3 = coord.subtitle_snapshot();
        assert_eq!(snap3.lines.len(), MAX_SUBTITLE_LINES);
        assert_eq!(snap3.lines[0].text, "Final 2");
        assert_eq!(snap3.lines[1].text, "Final 3");
        assert_eq!(snap3.lines[2].text, "System partial v1");
        assert_eq!(snap3.lines[2].speaker, SpeakerLabel::System);
        assert!(!snap3.lines[2].is_final);
        assert_eq!(snap3.lines[3].text, "Mic partial v2");
        assert_eq!(snap3.lines[3].speaker, SpeakerLabel::Mic);
        assert!(!snap3.lines[3].is_final);

        // Finalizing Mic clears ONLY Mic partial and keeps System partial alive at bottom,
        // with 3 newest finals ("Final 2", "Final 3", "Final 4") above it.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_600, 0.5))
            .expect("mic final");
        let snap4 = coord.subtitle_snapshot();
        assert_eq!(snap4.lines.len(), MAX_SUBTITLE_LINES);
        assert_eq!(snap4.lines[0].text, "Final 2");
        assert_eq!(snap4.lines[1].text, "Final 3");
        assert_eq!(snap4.lines[2].text, "Final 4");
        assert!(snap4.lines[2].is_final);
        assert_eq!(snap4.lines[3].text, "System partial v1");
        assert_eq!(snap4.lines[3].speaker, SpeakerLabel::System);
        assert!(!snap4.lines[3].is_final);

        // Finalizing System clears System partial -> 4 newest finals.
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_700, 0.5))
            .expect("system final");
        let snap5 = coord.subtitle_snapshot();
        assert_eq!(snap5.lines.len(), MAX_SUBTITLE_LINES);
        assert_eq!(snap5.lines[0].text, "Final 2");
        assert_eq!(snap5.lines[1].text, "Final 3");
        assert_eq!(snap5.lines[2].text, "Final 4");
        assert_eq!(snap5.lines[3].text, "Final 5");
        assert!(snap5.lines.iter().all(|line| line.is_final));
    }

    #[test]
    fn stop_listening_clears_both_mic_and_system_partials() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(2).return_const(());
        vad.expect_speech_probability_for()
            .times(5)
            .returning(|_, _| Ok(0.9));

        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(5)
            .returning(|frame, _| {
                if frame.timestamp_ms < 1_000 {
                    return Ok(Vec::new());
                }
                match frame.source {
                    AudioSource::Mic => Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Mic live partial",
                        false,
                        false,
                        1_000,
                    )]),
                    AudioSource::System => Ok(vec![utterance(
                        AudioSource::System,
                        SpeakerLabel::System,
                        "System live partial",
                        false,
                        false,
                        1_100,
                    )]),
                }
            });
        inference
            .expect_flush_session()
            .times(1)
            .returning(|| Ok(Vec::new()));
        inference
            .expect_shutdown_worker()
            .times(1)
            .returning(|| Ok(()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(3).returning(|_| Ok(()));
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(3).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("mic partial");
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_100, 0.5))
            .expect("system partial");
        assert_eq!(coord.subtitle_snapshot().lines.len(), 2);

        coord.stop_listening().expect("stop listening");
        let after_stop = coord.subtitle_snapshot();
        assert!(!after_stop.visible);
        assert_eq!(after_stop.lines.len(), 0);
    }

    #[test]
    fn reload_worker_clears_orphaned_mic_partial_and_refreshes_overlay() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Orphaned mic partial",
                        false,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "System partial before reload",
                    false,
                    false,
                    1_100,
                )])
            });
        inference
            .expect_is_worker_running()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| true);
        // Flush only emits System final; Mic partial would be orphaned if not cleared on reload.
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| {
                Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "System finalized on reload.",
                    true,
                    false,
                    1_200,
                )])
            });
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&snapshots);
        let mut overlay = MockOverlayPresenter::new();
        // 1: Mic partial, 2: System partial, 3: System final from flush, 4: orphaned Mic cleared.
        overlay.expect_present().times(4).returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("mic partial");
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_100, 0.5))
            .expect("system partial");
        assert_eq!(coord.subtitle_snapshot().lines.len(), 2);

        coord.reload_worker().expect("reload worker");

        let after_reload = coord.subtitle_snapshot();
        assert!(after_reload.visible);
        assert_eq!(after_reload.lines.len(), 1);
        assert!(after_reload.lines[0].is_final);
        assert_eq!(after_reload.lines[0].text, "System finalized on reload.");

        let snaps = snapshots.lock().expect("read snapshots");
        assert_eq!(snaps.last(), Some(&after_reload));
    }

    #[test]
    fn handle_worker_failure_gpu_to_cpu_fallback_clears_orphaned_partials_and_refreshes_overlay() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        };

        let vad = always_speech_vad(5);
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.execution_provider, ExecutionProvider::DirectMl);
                Ok(())
            });
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![
                        utterance(
                            AudioSource::Mic,
                            SpeakerLabel::Mic,
                            "Saved line before GPU crash.",
                            true,
                            false,
                            1_000,
                        ),
                        utterance(
                            AudioSource::Mic,
                            SpeakerLabel::Mic,
                            "Orphaned partial before crash",
                            false,
                            false,
                            1_050,
                        ),
                    ])
                } else {
                    Ok(Vec::new())
                }
            });
        // Second frame triggers GPU worker failure -> shutdown + CPU restart + retry returning empty.
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| Err(PortError::Inference("DirectML device hung".to_owned())));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|cfg| {
                assert_eq!(cfg.execution_provider, ExecutionProvider::Cpu);
                Ok(())
            });
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| Ok(Vec::new()));

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&snapshots);
        let mut overlay = MockOverlayPresenter::new();
        // 1: initial final + partial, 2: orphaned partial cleared after GPU->CPU fallback.
        overlay.expect_present().times(2).returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));
        tray.expect_notify().times(1).returning(|note| {
            assert_eq!(note.level, NotificationLevel::Warning);
            assert_eq!(note.title, "Switched Inference to CPU");
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("frame 1");
        assert_eq!(coord.subtitle_snapshot().lines.len(), 2);

        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_100, 0.5))
            .expect("frame 2 recovers on CPU");

        let after_fallback = coord.subtitle_snapshot();
        assert!(after_fallback.visible);
        assert_eq!(after_fallback.lines.len(), 1);
        assert!(after_fallback.lines[0].is_final);
        assert_eq!(after_fallback.lines[0].text, "Saved line before GPU crash.");

        let snaps = snapshots.lock().expect("read snapshots");
        assert_eq!(snaps.last(), Some(&after_fallback));
    }

    #[test]
    fn empty_final_clears_only_matching_source_partial_without_persisting() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        let config = AppConfig {
            output_dir: Some(output_dir.clone()),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(6);
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Mic live partial",
                        false,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "System live partial",
                    false,
                    false,
                    1_100,
                )])
            });
        // Empty whitespace-only Final on Mic must clear Mic's partial while preserving System's.
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "   ",
                    true,
                    false,
                    1_200,
                )])
            });

        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&snapshots);
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(3).returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("mic partial");
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_100, 0.5))
            .expect("system partial");
        assert_eq!(coord.subtitle_snapshot().lines.len(), 2);

        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_200, 0.5))
            .expect("empty mic final");

        let after_empty_final = coord.subtitle_snapshot();
        assert!(after_empty_final.visible);
        assert_eq!(after_empty_final.lines.len(), 1);
        assert_eq!(after_empty_final.lines[0].speaker, SpeakerLabel::System);
        assert_eq!(after_empty_final.lines[0].text, "System live partial");
        assert!(!after_empty_final.lines[0].is_final);
        assert!(coord.current_transcript_path().is_none());
        assert!(!output_dir.exists());

        let snaps = snapshots.lock().expect("read snapshots");
        assert_eq!(snaps.last(), Some(&after_empty_final));
    }

    #[test]
    fn repro_fallback_notification_strips_raw_ort_cpp_paths_and_fits_tray_limit() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };

        let vad = MockVoiceActivityDetector::new();
        let inference = MockInferenceBackend::new();
        let overlay = MockOverlayPresenter::new();

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        let raw_ort_error = r#"CUDA initialization failed for 'whisper-base-fp32-gpu' (E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548 onnxruntime::ProviderLibrary::Get [ONNXRuntimeError] : 1 : FAIL : LoadLibrary failed with error 126 "" when trying to load "onnxruntime_providers_cuda.dll"); fell back to CPU"#;
        coord
            .report_worker_fallback(raw_ort_error)
            .expect("report worker fallback");

        let notes = tray_notes.lock().expect("read tray notes");
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Warning);
        assert!(
            !notes[0].body.contains("provider_bridge_ort"),
            "notification body must strip raw C++ ORT source paths: {}",
            notes[0].body
        );
        assert!(
            !notes[0].body.contains(r"E:\_work"),
            "notification body must strip raw Windows CI build paths: {}",
            notes[0].body
        );
        assert!(
            notes[0].body.contains("CPU"),
            "notification body must mention CPU fallback: {}",
            notes[0].body
        );
        assert!(
            notes[0].body.chars().count() <= 180,
            "notification body must fit 180-char tray limit (got {}): {}",
            notes[0].body.chars().count(),
            notes[0].body
        );
    }

    #[test]
    fn repro_fallback_notification_deduplicates_until_model_or_ep_changes() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };

        let vad = MockVoiceActivityDetector::new();
        let mut inference = MockInferenceBackend::new();
        inference.expect_is_worker_running().returning(|| false);
        let overlay = MockOverlayPresenter::new();

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        coord
            .report_worker_fallback("CUDA provider unavailable")
            .expect("first fallback report");
        coord
            .report_worker_fallback("CUDA provider unavailable")
            .expect("duplicate fallback report");

        assert_eq!(
            tray_notes.lock().expect("read tray notes").len(),
            1,
            "repeated fallback for unchanged (model, EP) must deduplicate"
        );

        let updated_config = AppConfig {
            execution_provider: ExecutionProvider::DirectMl,
            ..config
        };
        coord
            .apply_config_update(updated_config)
            .expect("update execution provider");

        coord
            .report_worker_fallback("DirectML initialization failed")
            .expect("fallback report after EP change");

        assert_eq!(
            tray_notes.lock().expect("read tray notes").len(),
            2,
            "changing execution_provider must reset fallback deduplication"
        );
    }

    #[test]
    fn concise_gpu_fallback_truncates_overlong_reason_preserving_cpu_suffix_and_strips_onnx_paths()
    {
        let overlong = format!(
            "Failed to load ONNX model 'C:\\Users\\alice\\AppData\\Local\\Audex\\models\\whisper-base-fp32-gpu\\encoder_model.onnx' on CUDA: {} (E:\\_work\\1\\s\\onnxruntime\\core\\session\\provider_bridge_ort.cc:1548 [ONNXRuntimeError] : 1 : FAIL : device OOM); fell back to CPU",
            "driver allocation failed on stream ".repeat(14)
        );
        assert!(overlong.chars().count() > 400);

        let (title, body) = format_concise_gpu_fallback_notification(&overlong);
        assert_eq!(title, CPU_FALLBACK_TITLE);
        assert!(
            body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS,
            "body must be <= {MAX_GPU_FALLBACK_BODY_CHARS} chars (got {}): {body}",
            body.chars().count()
        );
        assert!(
            body.ends_with("Continuing on CPU."),
            "trailing CPU fallback explanation must never be truncated: {body}"
        );
        assert!(
            body.contains('…'),
            "overlong middle detail must be ellipsized with '…': {body}"
        );
        assert!(!body.contains("provider_bridge_ort"));
        assert!(!body.contains(r"E:\_work"));
        assert!(!body.contains("[ONNXRuntimeError]"));
        assert!(!body.contains(".onnx"));
        assert!(!body.contains(r"C:\Users"));
    }

    #[test]
    fn concise_gpu_fallback_preserves_directml_encoder_cpu_decoder_mode() {
        let concise_reason = "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder.";
        let (title, body) = format_concise_gpu_fallback_notification(concise_reason);
        assert_eq!(title, DIRECTML_FALLBACK_TITLE);
        assert!(body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS);
        assert!(body.contains("cudnn64_9.dll"));
        assert!(
            body.ends_with("Continuing with DirectML encoder + CPU decoder."),
            "DirectML hybrid fallback explanation must be preserved: {body}"
        );

        let overlong_hybrid = format!(
            "CUDA initialization failed: {}; continuing with DirectML Encoder + CPU Decoder.",
            "unexpected driver capability mismatch detail ".repeat(12)
        );
        assert!(overlong_hybrid.chars().count() > 400);
        let (long_title, long_body) = format_concise_gpu_fallback_notification(&overlong_hybrid);
        assert_eq!(long_title, DIRECTML_FALLBACK_TITLE);
        assert!(
            long_body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS,
            "hybrid body must fit 180 chars (got {}): {long_body}",
            long_body.chars().count()
        );
        assert!(
            long_body.ends_with("Continuing with DirectML encoder + CPU decoder."),
            "overlong hybrid fallback explanation must never be truncated: {long_body}"
        );
    }

    #[test]
    fn fallback_deduplication_persists_across_session_close_and_idle_shutdown_and_resets_on_model_change()
     {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            output_dir: Some(temp.path().join("Transcripts")),
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(8)
            .returning(|_, _| Ok(0.9));

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|_, _| Ok(Vec::new()));
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(Vec::new()));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|_, _| Ok(Vec::new()));
        inference
            .expect_is_worker_running()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| false);

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(|_| Ok(()));

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start listening");

        // Speech onset #1 spawns worker and reports fallback once.
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("onset 1");
        coord
            .report_worker_fallback(
                "CUDA provider requires missing runtime libraries: cudnn64_9.dll",
            )
            .expect("fallback 1");
        assert_eq!(tray_notes.lock().expect("read notes").len(), 1);

        // 30 s silence closes session; 60 s idle shuts down worker.
        let close = coord.on_tick(32_000).expect("close session");
        assert!(close.close_session);
        let idle = coord.on_tick(65_000).expect("idle worker shutdown");
        assert!(idle.shutdown_worker);

        // Speech onset #2 respawns worker -> identical (model, EP) fallback must deduplicate.
        feed_onset_frames(&mut coord, AudioSource::Mic, 70_000, 0.5).expect("onset 2");
        coord
            .report_worker_fallback(
                "CUDA provider requires missing runtime libraries: cudnn64_9.dll",
            )
            .expect("fallback 2 deduplicated");
        assert_eq!(
            tray_notes.lock().expect("read notes").len(),
            1,
            "deduplication must persist across session close and idle worker shutdown"
        );

        // Switching active_model_profile resets deduplication so the new model reports once.
        let mut switched = config;
        switched
            .set_active_model_profile("whisper-base-fp32-gpu")
            .expect("set whisper fp32");
        coord
            .apply_config_update(switched)
            .expect("switch active_model_profile");
        coord
            .report_worker_fallback(
                "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder.",
            )
            .expect("fallback after model change");

        let notes = tray_notes.lock().expect("read notes");
        assert_eq!(
            notes.len(),
            2,
            "changing active_model_profile must reset fallback deduplication"
        );
        assert_eq!(notes[1].title, DIRECTML_FALLBACK_TITLE);
        assert!(
            notes[1]
                .body
                .ends_with("Continuing with DirectML encoder + CPU decoder.")
        );
    }

    fn count_txt_files(dir: &Path) -> usize {
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
            })
            .count()
    }

    fn mock_empty_then_real_inference() -> MockInferenceBackend {
        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|_, _| Ok(Vec::new()));
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "   ",
                    true,
                    false,
                    1_100,
                )])
            });
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(Vec::new()));
        inference
            .expect_shutdown_worker()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(()));
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 70_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "Quarterly engineering sync confirmed.",
                        true,
                        false,
                        70_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_flush_session()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|| Ok(Vec::new()));
        inference
    }

    #[test]
    fn auto_listen_empty_filtered_session_creates_zero_files_and_toasts_then_subsequent_session_saves()
     {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        fs::create_dir_all(&output_dir).expect("create primary output dir");
        let paths = test_paths(temp.path());
        let fallback_dir = paths.fallback_output_dir.clone();

        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(output_dir.clone()),
            session_silence_timeout_secs: 30,
            worker_idle_timeout_secs: 60,
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(9)
            .returning(|_, _| Ok(0.95));

        let overlay_snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&overlay_snapshots);
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config,
            paths,
            vad,
            mock_empty_then_real_inference(),
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start Auto-listen");
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        // Session 1: speech onset followed only by filtered/empty inference outputs.
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.4).expect("onset frame 1");
        assert_eq!(coord.state(), &ListeningState::Transcribing);
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_100, 0.3))
            .expect("empty/filtered frame 2");
        assert!(coord.current_transcript_path().is_none());

        // 30 s silence closes empty session and auto-hides overlay with zero files or toasts.
        let close_empty = coord.on_tick(1_100 + 30_000).expect("empty session close");
        assert!(close_empty.close_session && close_empty.hide_overlay);
        assert!(!close_empty.shutdown_worker);
        assert_eq!(coord.state(), &ListeningState::Monitoring);
        assert!(!coord.subtitle_snapshot().visible);
        assert!(
            overlay_snapshots
                .lock()
                .expect("read snapshots")
                .last()
                .is_some_and(|snap| !snap.visible)
        );
        assert_eq!(count_txt_files(&output_dir), 0);
        assert_eq!(count_txt_files(&fallback_dir), 0);
        assert!(
            tray_notes
                .lock()
                .expect("read notes")
                .iter()
                .all(|n| n.title != "Transcript Saved")
        );

        // 60 s idle shuts down the inference worker cleanly.
        assert!(
            coord
                .on_tick(1_100 + 60_000)
                .expect("empty worker idle")
                .shutdown_worker
        );

        // Session 2: real spoken utterance respawns worker, creates 1 .txt file, and emits 1 toast.
        feed_onset_frames(&mut coord, AudioSource::Mic, 70_000, 0.4).expect("real speech onset");
        let saved_path = coord
            .current_transcript_path()
            .expect("real utterance must create transcript file")
            .to_path_buf();
        assert!(coord.subtitle_snapshot().visible);

        let close_real = coord.on_tick(70_000 + 30_000).expect("real session close");
        assert!(close_real.close_session && close_real.hide_overlay);
        assert_eq!(coord.state(), &ListeningState::Monitoring);
        assert!(!coord.subtitle_snapshot().visible);

        assert_eq!(count_txt_files(&output_dir), 1);
        assert_eq!(count_txt_files(&fallback_dir), 0);
        assert!(
            fs::read_to_string(&saved_path)
                .expect("read saved transcript")
                .contains("Quarterly engineering sync confirmed.")
        );

        let notes = tray_notes.lock().expect("read notes");
        let saved_toasts: Vec<_> = notes
            .iter()
            .filter(|n| n.title == "Transcript Saved")
            .collect();
        assert_eq!(saved_toasts.len(), 1);
        assert_eq!(
            saved_toasts[0].action,
            Some(NotificationAction::RevealTranscript(
                normalize_reveal_transcript_path(&saved_path)
            ))
        );
    }

    #[test]
    fn fallback_deduplication_notifies_again_when_degrading_from_directml_hybrid_to_cpu() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut config = AppConfig {
            execution_provider: ExecutionProvider::Cuda,
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };
        config
            .set_active_model_profile("whisper-base-fp32-gpu")
            .expect("set whisper fp32 profile");

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().return_const(());

        let mut inference = MockInferenceBackend::new();
        inference.expect_is_worker_running().returning(|| false);

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(|_| Ok(()));

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        // 1. Initial CUDA -> DirectML hybrid fallback emits 1 DirectML toast.
        let hybrid_reason = "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder.";
        coord
            .report_worker_fallback(hybrid_reason)
            .expect("initial hybrid fallback");
        assert_eq!(tray_notes.lock().expect("read notes").len(), 1);

        // 2. Repeated Auto-listen respawn hitting CUDA -> DirectML hybrid deduplicates.
        coord
            .report_worker_fallback(hybrid_reason)
            .expect("repeated hybrid fallback");
        assert_eq!(tray_notes.lock().expect("read notes").len(), 1);

        // 3. Subsequent runtime degradation DirectML -> CPU (e.g. DXGI reset / crash recovery)
        //    emits 1 fresh CPU fallback toast.
        let cpu_reason = "DXGI device reset; restarted inference worker on CPU fallback";
        coord
            .report_worker_fallback(cpu_reason)
            .expect("runtime CPU degradation");
        assert_eq!(tray_notes.lock().expect("read notes").len(), 2);

        // 4. Repeated CPU fallback deduplicates until model/EP changes.
        coord
            .report_worker_fallback("inference worker process exited unexpectedly; restarted inference worker on CPU fallback")
            .expect("repeated CPU fallback");
        assert_eq!(tray_notes.lock().expect("read notes").len(), 2);

        // 5. Changing execution_provider resets deduplication so a future CPU fallback notifies.
        let mut changed_ep = config;
        changed_ep.execution_provider = ExecutionProvider::DirectMl;
        coord
            .apply_config_update(changed_ep)
            .expect("switch execution provider");
        coord
            .report_worker_fallback(cpu_reason)
            .expect("CPU fallback after EP change");

        let notes = tray_notes.lock().expect("read notes");
        assert_eq!(notes.len(), 3);
        assert_eq!(notes[0].title, DIRECTML_FALLBACK_TITLE);
        assert!(
            notes[0]
                .body
                .ends_with("Continuing with DirectML encoder + CPU decoder.")
        );
        assert_eq!(notes[1].title, CPU_FALLBACK_TITLE);
        assert!(notes[1].body.ends_with("Continuing on CPU."));
        assert_eq!(notes[2].title, CPU_FALLBACK_TITLE);
        assert!(notes[2].body.ends_with("Continuing on CPU."));
    }

    #[test]
    fn suppressed_empty_final_clears_stale_overlay_partial_without_saving_transcript() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        fs::create_dir_all(&output_dir).expect("create output dir");
        let paths = test_paths(temp.path());
        let fallback_dir = paths.fallback_output_dir.clone();

        let config = AppConfig {
            output_dir: Some(output_dir.clone()),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(5)
            .returning(|_, _| Ok(0.95));

        let mut inference = MockInferenceBackend::new();
        let mut seq = Sequence::new();
        inference
            .expect_ensure_started()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(4)
            .in_sequence(&mut seq)
            .returning(|frame, _| {
                if frame.timestamp_ms == 1_000 {
                    Ok(vec![utterance(
                        AudioSource::Mic,
                        SpeakerLabel::Mic,
                        "stale partial draft",
                        false,
                        false,
                        1_000,
                    )])
                } else {
                    Ok(Vec::new())
                }
            });
        inference
            .expect_process_frame()
            .times(1)
            .in_sequence(&mut seq)
            .returning(|_, _| {
                Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "",
                    true,
                    false,
                    1_500,
                )])
            });

        let overlay_snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&overlay_snapshots);
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(config, paths, vad, inference, overlay, tray)
            .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start listening");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.4).expect("rolling partial");
        assert!(coord.subtitle_snapshot().visible);
        assert_eq!(coord.subtitle_snapshot().lines.len(), 1);
        assert_eq!(
            coord.subtitle_snapshot().lines[0].text,
            "stale partial draft"
        );

        // Suppressed empty final immediately clears the stale partial and hides the overlay.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_500, 0.0))
            .expect("suppressed empty final");
        assert!(!coord.subtitle_snapshot().visible);
        assert_eq!(coord.subtitle_snapshot().lines, Vec::<SubtitleLine>::new());
        assert!(coord.current_transcript_path().is_none());
        assert_eq!(count_txt_files(&output_dir), 0);
        assert_eq!(count_txt_files(&fallback_dir), 0);
        assert!(
            tray_notes
                .lock()
                .expect("read notes")
                .iter()
                .all(|n| n.title != "Transcript Saved")
        );
        let snaps = overlay_snapshots.lock().expect("read snapshots");
        assert_eq!(snaps.len(), 2);
        assert!(snaps[0].visible);
        assert!(!snaps[1].visible);
    }

    #[test]
    fn brief_non_speech_chime_under_four_frames_does_not_wake_transcription() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        fs::create_dir_all(&output_dir).expect("create output dir");

        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(output_dir),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        let mut vad_seq = Sequence::new();
        vad.expect_reset()
            .times(1)
            .in_sequence(&mut vad_seq)
            .return_const(());
        // Three consecutive 32 ms chime frames (96 ms < 4-frame 128 ms onset confirmation).
        vad.expect_speech_probability_for()
            .times(3)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.85));
        // Followed by non-speech frames that reset the onset counter.
        vad.expect_speech_probability_for()
            .times(3)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.05));

        let worker_starts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let start_counter = Arc::clone(&worker_starts);
        let mut inference = MockInferenceBackend::new();
        inference.expect_ensure_started().returning(move |_| {
            start_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        });
        inference
            .expect_process_frame()
            .returning(|_, _| Ok(Vec::new()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(|_| Ok(()));

        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(|_| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start Auto-listen");
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        for idx in 0_u64..6 {
            let level = if idx < 3 { 0.45 } else { 0.01 };
            coord
                .on_audio_frame(audio_frame(AudioSource::Mic, 1_000 + idx * 32, level))
                .expect("process frame");
            assert_eq!(
                coord.state(),
                &ListeningState::Monitoring,
                "brief 3-frame chime must keep coordinator in Monitoring (frame {idx})"
            );
        }

        assert_eq!(
            worker_starts.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "brief 3-frame chime must never start the inference worker"
        );
    }

    fn hallucination_frame_events(timestamp_ms: u64) -> Vec<UtteranceEvent> {
        let cases: &[(u64, &str, bool)] = &[
            (1_096, "Thank you. Thank you. Thank you. Thank you.", false),
            (1_128, "Thank you. Thank you. Thank you. Thank you.", true),
            (1_160, "the the the the the", false),
            (1_192, "the the the the the", true),
            (1_224, "谢谢观看谢谢观看谢谢观看", false),
            (1_256, "谢谢观看谢谢观看谢谢观看", true),
            (1_288, "[MUSIC]", false),
            (1_320, "[MUSIC]", true),
        ];
        cases
            .iter()
            .filter(|&&(ts, _, _)| ts == timestamp_ms)
            .map(|&(ts, text, is_final)| {
                utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    text,
                    is_final,
                    false,
                    ts,
                )
            })
            .collect()
    }

    #[test]
    fn degenerate_repetitive_hallucinations_suppress_subtitles_file_and_notification() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        fs::create_dir_all(&output_dir).expect("create output dir");
        let paths = test_paths(temp.path());
        let fallback_dir = paths.fallback_output_dir.clone();

        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(output_dir.clone()),
            session_silence_timeout_secs: 30,
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .returning(|_, _| Ok(0.90));

        let mut inference = MockInferenceBackend::new();
        inference.expect_ensure_started().returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .returning(|frame, _| Ok(hallucination_frame_events(frame.timestamp_ms)));
        inference
            .expect_flush_session()
            .returning(|| Ok(Vec::new()));

        let overlay_snapshots = Arc::new(Mutex::new(Vec::new()));
        let snap_log = Arc::clone(&overlay_snapshots);
        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(move |snap| {
            snap_log.lock().expect("lock snapshots").push(snap.clone());
            Ok(())
        });

        let tray_notes = Arc::new(Mutex::new(Vec::new()));
        let note_log = Arc::clone(&tray_notes);
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));
        tray.expect_notify().returning(move |note| {
            note_log.lock().expect("lock tray notes").push(note.clone());
            Ok(())
        });

        let mut coord = SessionCoordinator::new(config, paths, vad, inference, overlay, tray)
            .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start Auto-listen");

        // Feed 11 consecutive 32 ms speech frames so 4-frame onset confirms and all scripted
        // Partial + Final hallucination events are delivered.
        for idx in 0_u64..11 {
            coord
                .on_audio_frame(audio_frame(AudioSource::Mic, 1_000 + idx * 32, 0.4))
                .expect("process speech frame");
        }
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        let close = coord
            .on_tick(1_320 + 30_000)
            .expect("close session on silence timeout");
        assert!(close.close_session && close.hide_overlay);
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        let forbidden_snippets = ["Thank you.", "the the", "谢谢观看", "[MUSIC]"];
        let presented_hallucinations: Vec<String> = overlay_snapshots
            .lock()
            .expect("read snapshots")
            .iter()
            .flat_map(|snap| snap.lines.iter())
            .filter(|line| {
                forbidden_snippets
                    .iter()
                    .any(|snippet| line.text.contains(snippet))
            })
            .map(|line| line.text.clone())
            .collect();
        assert!(
            presented_hallucinations.is_empty(),
            "degenerate hallucinations must never be presented in subtitles, got: {presented_hallucinations:?}"
        );
        assert!(coord.current_transcript_path().is_none());
        assert_eq!(
            count_txt_files(&output_dir),
            0,
            "degenerate hallucinations must not create .txt files in output_dir"
        );
        assert_eq!(
            count_txt_files(&fallback_dir),
            0,
            "degenerate hallucinations must not create .txt files in fallback_dir"
        );
        assert!(
            tray_notes
                .lock()
                .expect("read tray notes")
                .iter()
                .all(|note| note.title != "Transcript Saved"),
            "degenerate hallucinations must not post a Transcript Saved notification"
        );
    }

    #[test]
    fn per_channel_onset_counters_are_independent_two_mic_plus_two_system_do_not_trigger() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        vad.expect_reset().times(1).return_const(());
        vad.expect_speech_probability_for()
            .times(4)
            .returning(|_, _| Ok(0.85));

        let mut inference = MockInferenceBackend::new();
        inference.expect_ensure_started().times(0);
        inference.expect_process_frame().times(0);

        let overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(1).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        );

        coord.start_listening(true).expect("start");
        for (idx, source) in [
            AudioSource::Mic,
            AudioSource::System,
            AudioSource::Mic,
            AudioSource::System,
        ]
        .into_iter()
        .enumerate()
        {
            coord
                .on_audio_frame(audio_frame(source, 1_000 + (idx as u64) * 32, 0.4))
                .expect("process frame");
            assert_eq!(
                coord.state(),
                &ListeningState::Monitoring,
                "2 Mic + 2 System frames must NOT satisfy 4-frame per-channel onset"
            );
        }
    }

    #[test]
    fn sustain_hysteresis_and_isolated_chime_during_transcribing_respect_silence_timeout() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(temp.path().join("Transcripts")),
            session_silence_timeout_secs: 30,
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        let mut vad_seq = Sequence::new();
        vad.expect_reset()
            .times(1)
            .in_sequence(&mut vad_seq)
            .return_const(());
        // 4 onset frames (>= 0.55) confirm Mic speech at ts = 1_096.
        vad.expect_speech_probability_for()
            .times(4)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.80));
        // 1 sustain frame (0.40 >= 0.35, < 0.55) keeps Mic active at ts = 2_000.
        vad.expect_speech_probability_for()
            .times(1)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.40));
        // 1 silence frame (0.20 < 0.35) ends active Mic speech at ts = 2_100.
        vad.expect_speech_probability_for()
            .times(1)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.20));
        // 1 isolated chime frame (0.92) at ts = 20_000 must NOT refresh last_speech_ms.
        vad.expect_speech_probability_for()
            .times(1)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.92));

        let observed_decisions = Arc::new(Mutex::new(Vec::new()));
        let dec_log = Arc::clone(&observed_decisions);
        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(7)
            .returning(move |frame, vad| {
                dec_log
                    .lock()
                    .expect("lock dec_log")
                    .push((frame.timestamp_ms, vad));
                Ok(Vec::new())
            });
        inference
            .expect_flush_session()
            .times(1)
            .returning(|| Ok(Vec::new()));

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().returning(|_| Ok(()));
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config,
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_096, 0.5).expect("onset");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        // Sustain at 0.40 refreshes last_speech_ms to 2_000.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 2_000, 0.25))
            .expect("sustain frame");
        // Drop below 0.35 clears active speech.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 2_100, 0.01))
            .expect("silence frame");
        // Isolated single chime at 20_000 must NOT extend last_speech_ms.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 20_000, 0.6))
            .expect("isolated chime");

        // At 31_999 (29.999 s after sustain at 2_000), session stays open.
        assert!(
            !coord
                .on_tick(31_999)
                .expect("before silence timeout")
                .close_session
        );
        // At 32_000 (exactly 30 s after sustain at 2_000, ignoring isolated chime at 20_000),
        // session closes cleanly!
        let closed = coord.on_tick(32_000).expect("at silence timeout");
        assert!(closed.close_session);
        assert_eq!(coord.state(), &ListeningState::Monitoring);

        let decisions = observed_decisions.lock().expect("read decisions");
        assert_eq!(
            *decisions,
            vec![
                (1_000, VadFrameDecision::new(0.80, false)),
                (1_032, VadFrameDecision::new(0.80, false)),
                (1_064, VadFrameDecision::new(0.80, false)),
                (1_096, VadFrameDecision::new(0.80, true)),
                (2_000, VadFrameDecision::new(0.40, true)),
                (2_100, VadFrameDecision::new(0.20, false)),
                (20_000, VadFrameDecision::new(0.92, false)),
            ]
        );
    }

    #[test]
    fn hallucinated_final_clears_only_matching_source_partial_without_creating_file() {
        let temp = tempfile::tempdir().expect("tempdir");
        let output_dir = temp.path().join("Transcripts");
        fs::create_dir_all(&output_dir).expect("create output dir");
        let paths = test_paths(temp.path());
        let fallback_dir = paths.fallback_output_dir.clone();

        let config = AppConfig {
            output_dir: Some(output_dir.clone()),
            ..AppConfig::default()
        };

        let vad = always_speech_vad(6);
        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(6)
            .returning(|frame, _| match frame.timestamp_ms {
                1_000 => Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "Mic live draft",
                    false,
                    false,
                    1_000,
                )]),
                1_100 => Ok(vec![utterance(
                    AudioSource::System,
                    SpeakerLabel::System,
                    "System live draft",
                    false,
                    false,
                    1_100,
                )]),
                1_200 => Ok(vec![utterance(
                    AudioSource::Mic,
                    SpeakerLabel::Mic,
                    "Thank you. Thank you. Thank you.",
                    true,
                    false,
                    1_200,
                )]),
                _ => Ok(Vec::new()),
            });

        let mut overlay = MockOverlayPresenter::new();
        overlay.expect_present().times(3).returning(|_| Ok(()));
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(config, paths, vad, inference, overlay, tray)
            .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_000, 0.5).expect("mic draft");
        coord
            .on_audio_frame(audio_frame(AudioSource::System, 1_100, 0.5))
            .expect("system draft");
        assert_eq!(coord.subtitle_snapshot().lines.len(), 2);

        // Suppressed hallucinated Final on Mic clears Mic's draft while keeping System's draft.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_200, 0.5))
            .expect("hallucinated final");
        let snap = coord.subtitle_snapshot();
        assert!(snap.visible);
        assert_eq!(snap.lines.len(), 1);
        assert_eq!(snap.lines[0].speaker, SpeakerLabel::System);
        assert_eq!(snap.lines[0].text, "System live draft");
        assert!(coord.current_transcript_path().is_none());
        assert_eq!(count_txt_files(&output_dir), 0);
        assert_eq!(count_txt_files(&fallback_dir), 0);
    }

    #[test]
    fn switching_listening_mode_while_transcribing_preserves_vad_sustain_state() {
        let temp = tempfile::tempdir().expect("tempdir");
        let config = AppConfig {
            listening_mode: crate::config::ListeningMode::VoiceActivated,
            output_dir: Some(temp.path().join("Transcripts")),
            ..AppConfig::default()
        };

        let mut vad = MockVoiceActivityDetector::new();
        let mut vad_seq = Sequence::new();
        vad.expect_reset()
            .times(1)
            .in_sequence(&mut vad_seq)
            .return_const(());
        // 4 onset frames (>= 0.55) confirm Mic speech and transition to Transcribing.
        vad.expect_speech_probability_for()
            .times(4)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.80));
        // Sustain-band frame (0.45 >= 0.35, < 0.55) after mode toggle must remain speech_active.
        vad.expect_speech_probability_for()
            .times(1)
            .in_sequence(&mut vad_seq)
            .returning(|_, _| Ok(0.45));

        let observed_decisions = Arc::new(Mutex::new(Vec::new()));
        let dec_log = Arc::clone(&observed_decisions);
        let mut inference = MockInferenceBackend::new();
        inference
            .expect_ensure_started()
            .times(1)
            .returning(|_| Ok(()));
        inference
            .expect_process_frame()
            .times(5)
            .returning(move |frame, vad| {
                dec_log
                    .lock()
                    .expect("lock dec_log")
                    .push((frame.timestamp_ms, vad));
                Ok(Vec::new())
            });

        let overlay = MockOverlayPresenter::new();
        let mut tray = MockTrayNotifier::new();
        tray.expect_set_state().times(2).returning(|_, _| Ok(()));

        let mut coord = SessionCoordinator::new(
            config.clone(),
            test_paths(temp.path()),
            vad,
            inference,
            overlay,
            tray,
        )
        .with_clock(fixed_clock(FIXED_UTC));

        coord.start_listening(true).expect("start");
        feed_onset_frames(&mut coord, AudioSource::Mic, 1_096, 0.5).expect("onset");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        // Toggle listening_mode mid-utterance while Transcribing -> state does not change,
        // so active VAD sustain hysteresis must NOT be reset.
        let updated = AppConfig {
            listening_mode: crate::config::ListeningMode::AlwaysOn,
            ..config
        };
        coord
            .apply_config_update(updated)
            .expect("toggle listening_mode while transcribing");
        assert_eq!(coord.state(), &ListeningState::Transcribing);

        // Subsequent sustain-band frame (prob = 0.45) must keep is_speech == true.
        coord
            .on_audio_frame(audio_frame(AudioSource::Mic, 1_128, 0.3))
            .expect("sustain frame after mode toggle");

        let decisions = observed_decisions.lock().expect("read decisions");
        assert_eq!(
            decisions.last().copied(),
            Some((1_128, VadFrameDecision::new(0.45, true))),
            "mid-utterance mode toggle must preserve speech_active on sustain-band frames"
        );
    }
}
