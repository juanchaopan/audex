//! Thin composition root and CLI entrypoint for `audex.exe`.

#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

mod autostart;
mod runtime;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use audex_audio::DualStubAudioCapture;
use audex_core::cache::rebuild_model_cache;
use audex_core::config::{AppConfig, CONFIG_FILE_NAME};
use audex_core::hardware::validate_cuda_runtime_dir;
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{SessionCoordinator, SessionPaths};
use audex_core::ports::{
    AudioSource, DualAudioFrame, InferenceBackend, PortError, SpeakerLabel, TrayNotification,
    TrayNotifier, TrayState, UtteranceEvent, VadFrameDecision,
};
use audex_inference::{EnergyVad, run_stdio_worker_from_env};
use audex_ui::{PNG_MAGIC, WarpOverlayPresenter};
use directories::BaseDirs;
use jiff::ZonedDateTime;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum CliAction {
    #[default]
    Run,
    Version,
    Migrate,
    RebuildCache,
    Smoke,
    InferenceWorker,
}

#[derive(Debug, Default)]
struct CliOptions {
    action: CliAction,
    config_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    runtimes_dir: Option<PathBuf>,
}

#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AppDirs {
    pub config_dir: PathBuf,
    pub cache_dir: PathBuf,
    pub runtimes_dir: PathBuf,
}

fn set_action(current: &mut Option<CliAction>, next: CliAction, flag: &str) -> Result<()> {
    if current.is_some() {
        bail!("conflicting action flag '{flag}': specify at most one action mode");
    }
    *current = Some(next);
    Ok(())
}

fn parse_dir_arg(flag: &str, iter: &mut impl Iterator<Item = String>) -> Result<PathBuf> {
    let value = iter
        .next()
        .with_context(|| format!("missing path argument after {flag}"))?;
    if value.trim().is_empty() || value.starts_with("--") {
        bail!("invalid path argument for {flag}: '{value}'");
    }
    Ok(PathBuf::from(value))
}

fn parse_args<I>(args: I) -> Result<CliOptions>
where
    I: IntoIterator<Item = String>,
{
    let mut action: Option<CliAction> = None;
    let mut config_dir: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut runtimes_dir: Option<PathBuf> = None;
    let mut iter = args.into_iter().skip(1);

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--version" => set_action(&mut action, CliAction::Version, "--version")?,
            "--migrate" => set_action(&mut action, CliAction::Migrate, "--migrate")?,
            "--rebuild-cache" => {
                set_action(&mut action, CliAction::RebuildCache, "--rebuild-cache")?;
            }
            "--smoke" => set_action(&mut action, CliAction::Smoke, "--smoke")?,
            "--inference-worker" => {
                set_action(
                    &mut action,
                    CliAction::InferenceWorker,
                    "--inference-worker",
                )?;
            }
            "--config-dir" => config_dir = Some(parse_dir_arg("--config-dir", &mut iter)?),
            "--cache-dir" => cache_dir = Some(parse_dir_arg("--cache-dir", &mut iter)?),
            "--runtimes-dir" => runtimes_dir = Some(parse_dir_arg("--runtimes-dir", &mut iter)?),
            other => bail!("unknown argument: {other}"),
        }
    }

    Ok(CliOptions {
        action: action.unwrap_or_default(),
        config_dir,
        cache_dir,
        runtimes_dir,
    })
}

fn resolve_dirs(opts: &CliOptions) -> Result<AppDirs> {
    let base_dirs =
        if opts.config_dir.is_none() || opts.cache_dir.is_none() || opts.runtimes_dir.is_none() {
            Some(BaseDirs::new().context("failed to resolve Windows application directories")?)
        } else {
            None
        };

    let config_dir = opts.config_dir.clone().unwrap_or_else(|| {
        base_dirs
            .as_ref()
            .expect("base_dirs resolved when config_dir omitted")
            .config_dir()
            .join("Audex")
    });
    let cache_dir = opts.cache_dir.clone().unwrap_or_else(|| {
        base_dirs
            .as_ref()
            .expect("base_dirs resolved when cache_dir omitted")
            .cache_dir()
            .join("Audex")
            .join("models")
    });
    let runtimes_dir = opts.runtimes_dir.clone().unwrap_or_else(|| {
        base_dirs
            .as_ref()
            .expect("base_dirs resolved when runtimes_dir omitted")
            .data_local_dir()
            .join("Audex")
            .join("runtimes")
    });

    validate_cuda_runtime_dir(&runtimes_dir)
        .map_err(|reason| anyhow::anyhow!("invalid --runtimes-dir: {reason}"))?;

    Ok(AppDirs {
        config_dir,
        cache_dir,
        runtimes_dir,
    })
}

fn init_tracing(stderr_only: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    if stderr_only {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .with_writer(std::io::stderr)
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_target(false)
            .try_init();
    }
}

struct ThrowawayDir {
    path: PathBuf,
}

impl ThrowawayDir {
    fn create(prefix: &str) -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&path)
            .with_context(|| format!("failed to create throwaway dir {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ThrowawayDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Default)]
struct SmokeInferenceBackend {
    running: bool,
    emitted_mic: bool,
    emitted_system: bool,
}

impl InferenceBackend for SmokeInferenceBackend {
    fn ensure_started(&mut self, _config: &AppConfig) -> Result<(), PortError> {
        self.running = true;
        Ok(())
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        _vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        if !self.running {
            return Err(PortError::Inference(
                "smoke worker was not started".to_owned(),
            ));
        }
        let mut events = Vec::new();
        if frame.source == AudioSource::Mic && !self.emitted_mic && frame.rms_dbfs > -40.0 {
            self.emitted_mic = true;
            events.push(UtteranceEvent {
                source: AudioSource::Mic,
                speaker: SpeakerLabel::Speaker(1),
                text: "Confirming Audex Q4 architecture checklist.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: frame.timestamp_ms,
            });
        } else if frame.source == AudioSource::System
            && !self.emitted_system
            && frame.rms_dbfs > -40.0
        {
            self.emitted_system = true;
            events.push(UtteranceEvent {
                source: AudioSource::System,
                speaker: SpeakerLabel::Speaker(2),
                text: "DirectML idle VRAM check verified.".to_owned(),
                is_final: true,
                overlap: false,
                timestamp_ms: frame.timestamp_ms,
            });
        }
        Ok(events)
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        Ok(Vec::new())
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        self.running = false;
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.running
    }
}

#[derive(Default)]
struct SmokeTrayNotifier {
    states: Vec<TrayState>,
    notifications: Vec<TrayNotification>,
}

impl TrayNotifier for SmokeTrayNotifier {
    fn set_state(&mut self, state: TrayState, _tooltip: &str) -> Result<(), PortError> {
        self.states.push(state);
        Ok(())
    }

    fn notify(&mut self, notification: &TrayNotification) -> Result<(), PortError> {
        self.notifications.push(notification.clone());
        Ok(())
    }
}

fn contains_raw_audio_files(dir: &Path) -> Result<bool> {
    if !dir.exists() {
        return Ok(false);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            if contains_raw_audio_files(&path)? {
                return Ok(true);
            }
        } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            if matches!(lower.as_str(), "wav" | "pcm" | "raw") {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn run_smoke(config_dir: &Path) -> Result<()> {
    let report = MigrationRunner::default()
        .migrate_up(config_dir)
        .context("startup migration failed during smoke check")?;
    if report.current_version != 2 {
        bail!(
            "expected V2 schema after migration, got v{}",
            report.current_version
        );
    }

    let loaded_config = AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME))
        .context("config load failed during smoke check")?;

    let scratch = ThrowawayDir::create("audex-smoke")?;
    let output_dir = scratch.path().join("transcripts");
    let smoke_config = AppConfig {
        output_dir: Some(output_dir.clone()),
        ..loaded_config
    };
    let session_paths = SessionPaths {
        user_documents_dir: scratch.path().join("Documents"),
        fallback_output_dir: scratch.path().join("unsaved-transcripts"),
    };

    let capture = DualStubAudioCapture::with_defaults();
    capture.push_silence(AudioSource::Mic, 2, 0);
    capture.push_silence(AudioSource::System, 2, 64);
    capture.push_tone(AudioSource::Mic, 440.0, 0.45, 4, 128);
    capture.push_tone(AudioSource::System, 520.0, 0.45, 4, 256);

    let vad = EnergyVad::default();
    let backend = SmokeInferenceBackend::default();
    let overlay = WarpOverlayPresenter::new(640, 200, 96.0);
    let tray = SmokeTrayNotifier::default();
    let fixed_clock = || -> ZonedDateTime {
        "2026-12-25T20:31:00+00:00[UTC]"
            .parse()
            .expect("valid fixed smoke timestamp")
    };

    let mut coordinator =
        SessionCoordinator::new(smoke_config, session_paths, vad, backend, overlay, tray)
            .with_clock(fixed_clock);
    coordinator
        .start_listening(true)
        .context("smoke coordinator start_listening failed")?;

    let mut last_ts = 0_u64;
    while let Ok(frame) = capture.frames_receiver().try_recv() {
        last_ts = last_ts.max(frame.timestamp_ms);
        coordinator
            .on_audio_frame(frame)
            .context("smoke coordinator audio frame step failed")?;
    }

    if !coordinator.subtitle_snapshot().visible {
        bail!("expected visible subtitle snapshot during active smoke session");
    }

    let transcript_path = coordinator
        .current_transcript_path()
        .context("smoke session did not create a direct transcript file")?
        .to_path_buf();

    let silence_ms = u64::from(coordinator.config().session_silence_timeout_secs) * 1_000;
    coordinator
        .on_tick(last_ts + silence_ms + 1_000)
        .context("smoke coordinator silence timeout tick failed")?;
    coordinator
        .stop_listening()
        .context("smoke coordinator stop_listening failed")?;

    let (_vad, _backend, overlay, _tray) = coordinator.into_parts();
    let png = overlay
        .last_png()
        .context("WARP overlay presenter produced no PNG output")?;
    if !png.starts_with(&PNG_MAGIC) {
        bail!("WARP overlay presenter output did not start with PNG signature");
    }

    let file_name = transcript_path
        .file_name()
        .and_then(|n| n.to_str())
        .context("smoke transcript filename missing")?;
    let has_txt_ext = transcript_path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
    if !file_name.starts_with("202612252031 ") || !has_txt_ext {
        bail!("unexpected smoke transcript filename format: {file_name}");
    }
    let transcript_body =
        fs::read_to_string(&transcript_path).context("failed to read smoke transcript output")?;
    if transcript_body.trim().is_empty()
        || !transcript_body.contains("Speaker 1:")
        || !transcript_body.contains("Speaker 2:")
    {
        bail!("smoke transcript output missing expected neutral speaker lines");
    }

    if contains_raw_audio_files(scratch.path())? || contains_raw_audio_files(config_dir)? {
        bail!("raw audio files (.wav/.pcm/.raw) must never be written to disk");
    }

    info!(
        schema_version = report.current_version,
        rendered_bytes = png.len(),
        transcript_file = %file_name,
        "audex smoke check passed"
    );
    Ok(())
}

fn should_attach_parent_console(
    action: Option<CliAction>,
    has_stdout: bool,
    has_stderr: bool,
) -> bool {
    match action {
        Some(CliAction::Run | CliAction::InferenceWorker) => false,
        Some(
            CliAction::Version | CliAction::Migrate | CliAction::RebuildCache | CliAction::Smoke,
        )
        | None => !(has_stdout && has_stderr),
    }
}

#[cfg(all(windows, not(test)))]
fn has_valid_std_handle(handle: windows::Win32::Foundation::HANDLE) -> bool {
    use windows::Win32::Foundation::{GetLastError, NO_ERROR, SetLastError};
    use windows::Win32::Storage::FileSystem::{FILE_TYPE_UNKNOWN, GetFileType};

    if handle.is_invalid() {
        return false;
    }
    // SAFETY: `SetLastError(NO_ERROR)` clears the thread-local error slot before calling
    // `GetFileType` on a non-null, non-`INVALID_HANDLE_VALUE` handle so valid unknown-type
    // handles (`FILE_TYPE_UNKNOWN` with `NO_ERROR`) are distinguished from invalid handles.
    // `GetFileType` only queries the kernel object type and does not close or mutate `handle`.
    unsafe {
        SetLastError(NO_ERROR);
        let file_type = GetFileType(handle);
        file_type != FILE_TYPE_UNKNOWN || GetLastError() == NO_ERROR
    }
}

#[cfg(all(windows, not(test)))]
fn maybe_attach_parent_console(action: Option<CliAction>) {
    use windows::Win32::System::Console::{
        ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE,
        SetStdHandle,
    };

    // SAFETY: `GetStdHandle` queries process-owned standard handle slots without taking
    // ownership or altering handle lifetimes.
    let saved_out = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) }.ok();
    // SAFETY: `GetStdHandle` queries process-owned standard handle slots without taking
    // ownership or altering handle lifetimes.
    let saved_err = unsafe { GetStdHandle(STD_ERROR_HANDLE) }.ok();
    let has_stdout = saved_out.is_some_and(has_valid_std_handle);
    let has_stderr = saved_err.is_some_and(has_valid_std_handle);

    if !should_attach_parent_console(action, has_stdout, has_stderr) {
        return;
    }

    // SAFETY: `ATTACH_PARENT_PROCESS` attaches this GUI-subsystem process to its parent console
    // when invoked interactively with an explicit CLI action (or invalid CLI arguments). Any
    // previously valid redirected stdout/stderr handle is immediately restored via `SetStdHandle`
    // so asymmetric redirection (`> out.log` or `2> err.log`) stays intact.
    unsafe {
        if AttachConsole(ATTACH_PARENT_PROCESS).is_ok() {
            if let Some(handle) = saved_out.filter(|_| has_stdout) {
                let _ = SetStdHandle(STD_OUTPUT_HANDLE, handle);
            }
            if let Some(handle) = saved_err.filter(|_| has_stderr) {
                let _ = SetStdHandle(STD_ERROR_HANDLE, handle);
            }
        }
    }
}

#[cfg(not(all(windows, not(test))))]
fn maybe_attach_parent_console(_action: Option<CliAction>) {}

fn main() -> Result<()> {
    let raw_args: Vec<String> = std::env::args().collect();
    let parsed = parse_args(raw_args);
    maybe_attach_parent_console(parsed.as_ref().ok().map(|opts| opts.action));
    let opts = parsed?;

    if opts.action == CliAction::Version {
        println!("audex {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    if opts.action == CliAction::InferenceWorker {
        init_tracing(true);
        run_stdio_worker_from_env().context("inference worker stdio loop failed")?;
        return Ok(());
    }

    init_tracing(false);
    let dirs = resolve_dirs(&opts)?;

    match opts.action {
        CliAction::Version | CliAction::InferenceWorker => {
            unreachable!("handled before directory resolution")
        }
        CliAction::Migrate => {
            let report = MigrationRunner::default()
                .migrate_up(&dirs.config_dir)
                .context("failed to run local config migrations")?;
            info!(
                schema_version = report.current_version,
                newly_applied = ?report.newly_applied,
                config_dir = %dirs.config_dir.display(),
                "migrations complete"
            );
            Ok(())
        }
        CliAction::RebuildCache => {
            // `--rebuild-cache` clears ONLY `cache_dir` (`%LOCALAPPDATA%\Audex\models\`) and
            // intentionally never touches `dirs.runtimes_dir` (`%LOCALAPPDATA%\Audex\runtimes\`).
            let marker =
                rebuild_model_cache(&dirs.cache_dir).context("failed to rebuild model cache")?;
            info!(marker = %marker.display(), "model cache rebuilt");
            Ok(())
        }
        CliAction::Smoke => run_smoke(&dirs.config_dir),
        CliAction::Run => {
            runtime::run_desktop_runtime(&dirs.config_dir, &dirs.cache_dir, &dirs.runtimes_dir)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_args(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parse_args_recognizes_all_action_flags() {
        assert_eq!(
            parse_args(to_args(&["audex"])).expect("default").action,
            CliAction::Run
        );
        assert_eq!(
            parse_args(to_args(&["audex", "--version"]))
                .expect("version")
                .action,
            CliAction::Version
        );
        assert_eq!(
            parse_args(to_args(&["audex", "--migrate"]))
                .expect("migrate")
                .action,
            CliAction::Migrate
        );
        assert_eq!(
            parse_args(to_args(&["audex", "--rebuild-cache"]))
                .expect("rebuild")
                .action,
            CliAction::RebuildCache
        );
        assert_eq!(
            parse_args(to_args(&["audex", "--smoke"]))
                .expect("smoke")
                .action,
            CliAction::Smoke
        );
        assert_eq!(
            parse_args(to_args(&["audex", "--inference-worker"]))
                .expect("worker")
                .action,
            CliAction::InferenceWorker
        );
    }

    #[test]
    fn parse_args_rejects_conflicting_actions() {
        for pair in [
            ["audex", "--smoke", "--migrate"],
            ["audex", "--inference-worker", "--smoke"],
            ["audex", "--version", "--inference-worker"],
        ] {
            let err = parse_args(to_args(&pair)).expect_err("must reject conflicting action flags");
            assert!(err.to_string().contains("conflicting action flag"));
        }
    }

    #[test]
    fn parse_args_rejects_missing_empty_or_flag_dir_values() {
        for args in [
            vec!["audex", "--config-dir"],
            vec!["audex", "--config-dir", ""],
            vec!["audex", "--config-dir", "   "],
            vec!["audex", "--config-dir", "\t \r\n"],
            vec!["audex", "--config-dir", "--smoke"],
            vec!["audex", "--cache-dir"],
            vec!["audex", "--cache-dir", ""],
            vec!["audex", "--cache-dir", "   "],
            vec!["audex", "--cache-dir", " \t "],
            vec!["audex", "--cache-dir", "--migrate"],
            vec!["audex", "--runtimes-dir"],
            vec!["audex", "--runtimes-dir", ""],
            vec!["audex", "--runtimes-dir", "   "],
            vec!["audex", "--runtimes-dir", " \t "],
            vec!["audex", "--runtimes-dir", "--smoke"],
        ] {
            assert!(
                parse_args(to_args(&args)).is_err(),
                "expected failure for args {args:?}"
            );
        }
    }

    #[test]
    fn parse_args_accepts_runtimes_dir_modifier() {
        let parsed = parse_args(to_args(&[
            "audex",
            "--runtimes-dir",
            r"D:\Portable\Audex\runtimes",
            "--smoke",
        ]))
        .expect("parse --runtimes-dir");
        assert_eq!(parsed.action, CliAction::Smoke);
        assert_eq!(
            parsed.runtimes_dir,
            Some(PathBuf::from(r"D:\Portable\Audex\runtimes"))
        );
    }

    #[test]
    fn resolve_dirs_uses_architecture_defaults_and_explicit_overrides() {
        let explicit = CliOptions {
            action: CliAction::Run,
            config_dir: Some(PathBuf::from("C:\\Custom\\Config")),
            cache_dir: Some(PathBuf::from("C:\\Custom\\Models")),
            runtimes_dir: Some(PathBuf::from("C:\\Custom\\Runtimes")),
        };
        let dirs = resolve_dirs(&explicit).expect("explicit dirs");
        assert_eq!(dirs.config_dir, PathBuf::from("C:\\Custom\\Config"));
        assert_eq!(dirs.cache_dir, PathBuf::from("C:\\Custom\\Models"));
        assert_eq!(dirs.runtimes_dir, PathBuf::from("C:\\Custom\\Runtimes"));

        let defaults = CliOptions::default();
        let def_dirs = resolve_dirs(&defaults).expect("default dirs");
        assert_eq!(
            def_dirs.config_dir.file_name().and_then(|n| n.to_str()),
            Some("Audex")
        );
        assert_eq!(
            def_dirs.cache_dir.file_name().and_then(|n| n.to_str()),
            Some("models")
        );
        assert_eq!(
            def_dirs
                .cache_dir
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("Audex")
        );
        assert_eq!(
            def_dirs.runtimes_dir.file_name().and_then(|n| n.to_str()),
            Some("runtimes")
        );
        assert_eq!(
            def_dirs
                .runtimes_dir
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str()),
            Some("Audex")
        );
        assert_eq!(def_dirs.runtimes_dir.parent(), def_dirs.cache_dir.parent());
    }

    #[test]
    fn resolve_dirs_rejects_unsafe_runtimes_dir_paths() {
        for unsafe_path in [
            r"relative\runtimes",
            r"\\server\share\runtimes",
            r"C:\Audex\..\Other",
            r"C:\CON\runtimes",
            r"C:\",
        ] {
            let opts = CliOptions {
                action: CliAction::Run,
                config_dir: Some(PathBuf::from(r"C:\Custom\Config")),
                cache_dir: Some(PathBuf::from(r"C:\Custom\Models")),
                runtimes_dir: Some(PathBuf::from(unsafe_path)),
            };
            let err = resolve_dirs(&opts).expect_err(&format!(
                "must reject unsafe --runtimes-dir '{unsafe_path}'"
            ));
            assert!(
                err.to_string().contains("--runtimes-dir"),
                "unexpected error for '{unsafe_path}': {err}"
            );
        }
    }

    fn assert_never_attaches_for_all_stdio_states(action: CliAction) {
        for (has_stdout, has_stderr) in [(false, false), (true, false), (false, true), (true, true)]
        {
            assert!(
                !should_attach_parent_console(Some(action), has_stdout, has_stderr),
                "action {action:?} must never attach console for stdio=({has_stdout}, {has_stderr})"
            );
        }
    }

    #[test]
    fn should_attach_parent_console_is_false_for_resident_tray_launches() {
        for raw_args in [
            to_args(&["audex.exe"]),
            to_args(&["audex.exe", "--config-dir", r"D:\Portable\Config"]),
            to_args(&[
                "audex.exe",
                "--config-dir",
                r"D:\Portable\Config",
                "--cache-dir",
                r"D:\Portable\Models",
            ]),
        ] {
            let action = parse_args(raw_args).expect("resident launch args").action;
            assert_eq!(action, CliAction::Run);
            assert_never_attaches_for_all_stdio_states(action);
        }
    }

    #[test]
    fn should_attach_parent_console_is_false_for_inference_worker() {
        for raw_args in [
            to_args(&["audex.exe", "--inference-worker"]),
            to_args(&[
                "audex.exe",
                "--config-dir",
                r"C:\Audex",
                "--inference-worker",
            ]),
        ] {
            let action = parse_args(raw_args).expect("worker args").action;
            assert_eq!(action, CliAction::InferenceWorker);
            assert_never_attaches_for_all_stdio_states(action);
        }
    }

    #[test]
    fn should_attach_parent_console_handles_explicit_cli_actions_and_parse_errors() {
        let actions = [
            Some(CliAction::Version),
            Some(CliAction::Migrate),
            Some(CliAction::RebuildCache),
            Some(CliAction::Smoke),
            None, // Invalid CLI arguments / parse error
        ];
        assert!(parse_args(to_args(&["audex.exe", "--unknown-flag"])).is_err());

        for action in actions {
            // Neither or only one stream redirected -> attach (preserving any redirected stream).
            assert!(
                should_attach_parent_console(action, false, false),
                "expected attach for {action:?} with no redirected stdio"
            );
            assert!(
                should_attach_parent_console(action, true, false),
                "expected attach for {action:?} with stdout-only redirection"
            );
            assert!(
                should_attach_parent_console(action, false, true),
                "expected attach for {action:?} with stderr-only redirection"
            );
            // Both stdout and stderr already redirected -> do not touch console attachment.
            assert!(
                !should_attach_parent_console(action, true, true),
                "expected no attach for {action:?} when both stdout and stderr are redirected"
            );
        }
    }
}
