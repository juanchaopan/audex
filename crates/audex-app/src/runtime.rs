//! Thin desktop runtime wiring `audex-core`, `audex-audio`, `audex-inference`, and `audex-ui`.
//!
//! Contains zero domain business logic: all state machine transitions, VAD thresholds,
//! pre-speech buffering, filename summarization, and transcript formatting live in `audex-core`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use audex_audio::{DualWasapiCapture, LiveAudioLevels};
use audex_core::cache::rebuild_model_cache;
use audex_core::catalog::{
    ModelKind, ModelProfileSpec, OVERLAP_SEPARATION_PROFILE_ID, REMOTE_DIARIZATION_PROFILE_ID,
    SILERO_VAD_PROFILE_ID, default_catalog, find_profile, required_profiles_for_mode,
};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{ListeningState, SessionCoordinator, SessionPaths, format_tray_tooltip};
use audex_core::ports::{
    AudioDeviceEvent, AutostartManager, DualAudioFrame, InferenceBackend, NotificationLevel,
    TrayNotification, TrayState,
};
use audex_inference::vad::RuntimeVad;
use audex_inference::{
    ChildWorkerBackend, DownloadError, ModelDownloader, WorkerLaunchSpec, delete_installed_profile,
    import_offline_profile, is_profile_installed, is_profile_spec_installed,
};
use audex_ui::{
    AudioLevelsSnapshot, DesktopUiConfig, ModelInstallStatus, UiCommand, UiEvent, UiHandle,
    open_folder_in_explorer, run_desktop_ui_loop,
};
use crossbeam_channel::{Receiver, Sender, bounded, never, select, tick};
use directories::{BaseDirs, UserDirs};
use tracing::{error, info, warn};

use crate::autostart::{
    SingleInstanceAcquisition, SingleInstanceGuard, WindowsAutostartManager,
    broadcast_show_settings,
};

const UI_CHANNEL_CAPACITY: usize = 128;
const DOWNLOAD_EVENT_CAPACITY: usize = 32;
const IMPORT_EVENT_CAPACITY: usize = 4;
const RUNTIME_TICK_INTERVAL: Duration = Duration::from_millis(100);
const PROGRESS_PUSH_MIN_INTERVAL: Duration = Duration::from_millis(80);
const IDLE_RECOVERY_STATUS: &str = "Idle — audio capture starts when listening is enabled";
const ACTIVE_RECOVERY_STATUS: &str = "Hot-plug & Sleep/Wake Recovery Active";

struct ActiveDownload {
    id: u64,
    cancel: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    bytes_downloaded: Arc<AtomicU64>,
    total_bytes: Arc<AtomicU64>,
}

struct DownloadFinished {
    download_id: u64,
    profile_id: String,
    result: Result<(), DownloadError>,
}

struct ActiveOfflineImport {
    id: u64,
    handle: Option<thread::JoinHandle<()>>,
}

struct OfflineImportFinished {
    import_id: u64,
    folder: PathBuf,
    imported_profile_ids: Vec<&'static str>,
    imported_names: Vec<&'static str>,
    failed_profiles: Vec<(&'static str, String)>,
}

struct RuntimeContext {
    config_path: PathBuf,
    cache_dir: PathBuf,
    user_documents_dir: PathBuf,
    ui_handle: UiHandle,
    vad_handle: RuntimeVad,
    autostart: Option<WindowsAutostartManager>,
    downloader: ModelDownloader,
    next_job_id: u64,
    active_downloads: HashMap<String, ActiveDownload>,
    download_errors: HashMap<String, String>,
    dl_tx: Sender<DownloadFinished>,
    active_import: Option<ActiveOfflineImport>,
    import_tx: Sender<OfflineImportFinished>,
    start_instant: Instant,
    recovery_status: String,
    last_audio_levels: Option<AudioLevelsSnapshot>,
}

impl RuntimeContext {
    fn alloc_job_id(&mut self) -> u64 {
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        self.next_job_id
    }
}

type DesktopCoordinator = SessionCoordinator<RuntimeVad, ChildWorkerBackend, UiHandle, UiHandle>;

/// Launches the resident Windows tray desktop application (`CliAction::Run`).
pub fn run_desktop_runtime(config_dir: &Path, cache_dir: &Path) -> Result<()> {
    let instance_guard =
        match SingleInstanceGuard::acquire().context("failed to acquire single-instance guard")? {
            SingleInstanceAcquisition::Primary(guard) => guard,
            SingleInstanceAcquisition::AlreadyRunning => {
                if let Err(err) = broadcast_show_settings() {
                    warn!(error = %err, "failed to signal running Audex instance to show Settings");
                }
                info!("audex is already running; signaled existing instance to focus Settings");
                return Ok(());
            }
        };

    let report = MigrationRunner::default()
        .migrate_up(config_dir)
        .context("failed to run startup config migrations")?;
    let config_path = config_dir.join(CONFIG_FILE_NAME);
    let config =
        AppConfig::load_from_file(&config_path).context("failed to load V2 configuration")?;

    let user_documents_dir = resolve_user_documents_dir(config_dir);
    let default_output_dir = config.resolve_output_dir(&user_documents_dir);
    let session_paths = SessionPaths::from_app_dirs(user_documents_dir.clone(), config_dir);

    fs::create_dir_all(cache_dir).with_context(|| {
        format!(
            "failed to initialize model cache dir {}",
            cache_dir.display()
        )
    })?;

    let mut autostart = match WindowsAutostartManager::for_current_exe() {
        Ok(mgr) => Some(mgr),
        Err(err) => {
            warn!(error = %err, "unable to initialize HKCU autostart manager");
            None
        }
    };
    let mut startup_warning: Option<String> = None;
    if config.launch_at_signin {
        if let Some(mgr) = autostart.as_mut() {
            if let Err(err) = mgr.set_enabled(true) {
                warn!(error = %err, "failed to sync Windows sign-in startup setting on launch");
                startup_warning = Some(format!(
                    "Failed to update Windows sign-in startup setting: {err}"
                ));
            }
        } else {
            warn!(
                "launch_at_signin is enabled in config, but Windows autostart manager could not be initialized"
            );
            startup_warning = Some(
                "Failed to update Windows sign-in startup setting: could not resolve the current executable path."
                    .to_owned(),
            );
        }
    }

    let worker_spec = WorkerLaunchSpec::current_exe(cache_dir)
        .context("failed to configure inference worker launch spec")?;

    let (ui_handle, ui_loop_rx, ui_event_tx, ui_event_rx) =
        UiHandle::create_channels(UI_CHANNEL_CAPACITY);

    let initial_tooltip = format_tray_tooltip(&ListeningState::Idle, &config);
    let ui_config = DesktopUiConfig {
        initial_config: config.clone(),
        default_output_dir,
        initial_tray_state: TrayState::Idle,
        initial_tooltip,
    };

    // Pre-populate Settings -> Models install statuses before opening the Win32 message loop.
    let initial_statuses = build_model_statuses(cache_dir, &HashMap::new(), &HashMap::new());
    if let Err(err) = ui_handle.update_model_statuses(initial_statuses) {
        warn!(error = %err, "failed to enqueue initial model statuses for Settings UI");
    }
    if let Some(warning) = startup_warning {
        send_notification(
            &ui_handle,
            NotificationLevel::Warning,
            "Sign-In Startup Warning",
            warning,
        );
    }

    let cache_dir_owned = cache_dir.to_path_buf();
    let coordinator_thread = thread::Builder::new()
        .name("audex-coordinator".to_owned())
        .spawn(move || {
            run_coordinator_thread(
                config,
                config_path,
                cache_dir_owned,
                user_documents_dir,
                session_paths,
                worker_spec,
                autostart,
                ui_handle,
                &ui_event_rx,
            );
        })
        .context("failed to spawn Audex coordinator thread")?;

    info!(
        version = env!("CARGO_PKG_VERSION"),
        schema_version = report.current_version,
        "starting Audex resident desktop UI loop"
    );
    let ui_result = run_desktop_ui_loop(ui_config, ui_loop_rx, ui_event_tx);

    // Ensure the coordinator thread exits and flushes active transcripts/worker even if the
    // UI loop exited via an OS WM_QUIT message rather than the tray Exit item.
    if let Err(payload) = coordinator_thread.join() {
        error!("Audex coordinator thread panicked: {payload:?}");
    }
    drop(instance_guard);

    ui_result.context("Win32 desktop UI message loop failed")
}

#[allow(clippy::too_many_arguments)]
fn run_coordinator_thread(
    config: AppConfig,
    config_path: PathBuf,
    cache_dir: PathBuf,
    user_documents_dir: PathBuf,
    session_paths: SessionPaths,
    worker_spec: WorkerLaunchSpec,
    autostart: Option<WindowsAutostartManager>,
    ui_handle: UiHandle,
    ui_event_rx: &Receiver<UiEvent>,
) {
    let vad = RuntimeVad::new(cache_dir.clone());
    let vad_handle = vad.clone();
    let backend = ChildWorkerBackend::new(worker_spec);
    let mut coordinator = SessionCoordinator::new(
        config,
        session_paths,
        vad,
        backend,
        ui_handle.clone(),
        ui_handle.clone(),
    );

    let (dl_tx, dl_rx) = bounded::<DownloadFinished>(DOWNLOAD_EVENT_CAPACITY);
    let (import_tx, import_rx) = bounded::<OfflineImportFinished>(IMPORT_EVENT_CAPACITY);
    let start_instant = Instant::now();
    let mut ctx = RuntimeContext {
        config_path,
        cache_dir,
        user_documents_dir,
        ui_handle,
        vad_handle,
        autostart,
        downloader: ModelDownloader::default(),
        next_job_id: 0,
        active_downloads: HashMap::new(),
        download_errors: HashMap::new(),
        dl_tx,
        active_import: None,
        import_tx,
        start_instant,
        recovery_status: IDLE_RECOVERY_STATUS.to_owned(),
        last_audio_levels: None,
    };

    // Keep WASAPI capture closed while Idle so Audex does not light the Windows 11 microphone
    // indicator or emit device-switch balloons before the user starts listening.
    let mut capture: Option<DualWasapiCapture> = None;
    let ticker = tick(RUNTIME_TICK_INTERVAL);
    let empty_frames: Receiver<DualAudioFrame> = never();
    let empty_events: Receiver<AudioDeviceEvent> = never();

    loop {
        let frames_rx = capture
            .as_ref()
            .map_or(&empty_frames, DualWasapiCapture::frames_receiver);
        let events_rx = capture
            .as_ref()
            .map_or(&empty_events, DualWasapiCapture::events_receiver);

        select! {
            recv(ui_event_rx) -> msg => {
                match msg {
                    Ok(UiEvent::ExitRequested) | Err(_) => {
                        shutdown_runtime(&mut ctx, &mut coordinator, &mut capture);
                        break;
                    }
                    Ok(event) => {
                        handle_ui_event(event, &mut ctx, &mut coordinator, &mut capture);
                    }
                }
            }
            recv(dl_rx) -> msg => {
                if let Ok(finished) = msg {
                    handle_download_finished(finished, &mut ctx);
                }
            }
            recv(import_rx) -> msg => {
                if let Ok(finished) = msg {
                    handle_offline_import_finished(&finished, &mut ctx);
                }
            }
            recv(events_rx) -> msg => {
                match msg {
                    Ok(device_event) => {
                        handle_audio_device_event(device_event, &mut ctx, &mut coordinator);
                    }
                    Err(_) => {
                        handle_audio_capture_disconnected("events", &mut ctx, &mut coordinator, &mut capture);
                    }
                }
            }
            recv(frames_rx) -> msg => {
                match msg {
                    Ok(frame) => {
                        if let Err(err) = coordinator.on_audio_frame(frame) {
                            warn!(error = %err, "coordinator failed while processing audio frame");
                        }
                        forward_worker_fallback(&mut coordinator);
                        if !coordinator.state().is_active() && capture.is_some() {
                            stop_capture(&mut capture, &mut ctx.recovery_status);
                            sync_tray_mode(&ctx.ui_handle, &coordinator);
                        }
                    }
                    Err(_) => {
                        handle_audio_capture_disconnected("frames", &mut ctx, &mut coordinator, &mut capture);
                    }
                }
            }
            recv(ticker) -> _ => {
                let elapsed_ms = u64::try_from(ctx.start_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
                if let Err(err) = coordinator.on_tick(elapsed_ms) {
                    warn!(error = %err, "coordinator tick error");
                }
                if !coordinator.state().is_active() && capture.is_some() {
                    stop_capture(&mut capture, &mut ctx.recovery_status);
                }
                push_live_audio_levels(&mut ctx, capture.as_ref());
            }
        }
    }
}

fn stop_capture(capture: &mut Option<DualWasapiCapture>, recovery_status: &mut String) {
    if let Some(mut cap) = capture.take() {
        cap.stop();
    }
    if *recovery_status == ACTIVE_RECOVERY_STATUS
        || recovery_status.contains("reconnected")
        || recovery_status.contains("switched")
    {
        IDLE_RECOVERY_STATUS.clone_into(recovery_status);
    }
}

fn handle_audio_capture_disconnected(
    channel_name: &str,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    warn!(
        channel = channel_name,
        "WASAPI audio capture channel disconnected unexpectedly"
    );
    if let Some(mut cap) = capture.take() {
        cap.stop();
    }
    "Audio capture disconnected — toggle listening to retry.".clone_into(&mut ctx.recovery_status);

    let reason = "Windows audio capture stopped unexpectedly. Check your audio devices and toggle listening to retry.";
    if coordinator.state().is_active() {
        if let Err(err) = coordinator.report_error("Audio Capture Stopped", reason) {
            warn!(error = %err, "failed to report audio capture disconnect to coordinator");
        }
        sync_tray_mode(&ctx.ui_handle, coordinator);
    } else {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Warning,
            "Audio Capture Stopped",
            reason,
        );
    }
}

fn forward_worker_fallback(coordinator: &mut DesktopCoordinator) {
    if let Some(reason) = coordinator.inference_mut().take_fallback_notice() {
        warn!(reason = %reason, "inference worker fell back to CPU");
        if let Err(err) = coordinator.report_worker_fallback(&reason) {
            warn!(error = %err, "failed to forward worker fallback notification to tray");
        }
    }
}

fn stop_listening_and_notify(
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    if let Err(err) = coordinator.stop_listening() {
        warn!(error = %err, "failed to stop listening cleanly");
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Warning,
            "Stop Listening Warning",
            format!("Listening stopped with an error: {err}"),
        );
    }
    stop_capture(capture, &mut ctx.recovery_status);
    sync_tray_mode(&ctx.ui_handle, coordinator);
}

fn handle_audio_device_event(
    event: AudioDeviceEvent,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
) {
    match &event {
        AudioDeviceEvent::DeviceLost { source, reason } => {
            ctx.recovery_status = format!("{source} device lost ({reason}) — reconnecting...");
        }
        AudioDeviceEvent::DeviceRecovered {
            source,
            device_name,
        } => {
            ctx.recovery_status = format!("{source} reconnected ({device_name})");
        }
        AudioDeviceEvent::DeviceChanged {
            source,
            device_name,
        } => {
            ctx.recovery_status = format!("{source} switched to {device_name}");
        }
        AudioDeviceEvent::SystemSuspended => {
            "Audio paused for Windows sleep".clone_into(&mut ctx.recovery_status);
        }
        AudioDeviceEvent::SystemResumed => {
            "Reconnecting audio devices after wake...".clone_into(&mut ctx.recovery_status);
        }
    }

    if let Err(err) = coordinator.on_audio_device_event(event) {
        warn!(error = %err, "failed to forward audio device event to tray");
    }
}

fn handle_ui_event(
    event: UiEvent,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    match event {
        UiEvent::OpenSettings => {
            push_model_statuses(ctx);
            if let Err(err) = ctx.ui_handle.show_settings() {
                warn!(error = %err, "failed to open Settings window");
            }
        }
        UiEvent::OpenOutputFolder(override_dir) => {
            let output_dir = override_dir
                .filter(|dir| {
                    AppConfig {
                        output_dir: Some(dir.clone()),
                        ..AppConfig::default()
                    }
                    .validate()
                    .is_ok()
                })
                .unwrap_or_else(|| {
                    coordinator
                        .config()
                        .resolve_output_dir(&ctx.user_documents_dir)
                });
            if let Err(err) = fs::create_dir_all(&output_dir) {
                warn!(error = %err, path = %output_dir.display(), "failed to create output folder");
                send_notification(
                    &ctx.ui_handle,
                    NotificationLevel::Warning,
                    "Output Folder Unavailable",
                    format!("Could not open {}: {err}", output_dir.display()),
                );
                return;
            }
            if let Err(err) = open_folder_in_explorer(&output_dir) {
                warn!(error = %err, path = %output_dir.display(), "failed to open output folder in Explorer");
                send_notification(
                    &ctx.ui_handle,
                    NotificationLevel::Warning,
                    "Could Not Open Folder",
                    format!("Failed to open {}: {err}", output_dir.display()),
                );
            }
        }
        UiEvent::ToggleListening => {
            handle_toggle_listening(ctx, coordinator, capture);
        }
        UiEvent::SetMode(mode) => {
            let mut updated = coordinator.config().clone();
            if updated.listening_mode == mode {
                return;
            }
            updated.listening_mode = mode;
            apply_and_persist_config(updated, false, ctx, coordinator, capture);
        }
        UiEvent::SaveConfig(mut new_cfg) => {
            // `Set Active` is the sole UI action that changes the active ASR profile; preserve
            // the live profile/tier so a Save queued before the UI drains
            // `UpdateActiveModelProfile` can never revert a just-activated model.
            let current = coordinator.config();
            current
                .active_model_profile
                .clone_into(&mut new_cfg.active_model_profile);
            new_cfg.model_tier = current.model_tier;
            apply_and_persist_config(new_cfg, true, ctx, coordinator, capture);
        }
        UiEvent::DownloadModel(profile_id) => {
            start_user_model_download(profile_id, ctx);
        }
        UiEvent::CancelDownload(profile_id) => {
            if let Some(active) = ctx.active_downloads.get(&profile_id) {
                active.cancel.store(true, Ordering::Release);
            }
        }
        UiEvent::DeleteModel(profile_id) => {
            handle_delete_model(&profile_id, ctx, coordinator, capture);
        }
        UiEvent::ImportOfflineFolder(folder) => {
            start_offline_import(folder, ctx);
        }
        UiEvent::RebuildCache => {
            handle_rebuild_cache(ctx, coordinator, capture);
        }
        UiEvent::SystemSuspended => {
            if let Some(cap) = capture.as_ref() {
                cap.notify_power_event(true);
            }
        }
        UiEvent::SystemResumed => {
            if let Some(cap) = capture.as_ref() {
                cap.notify_power_event(false);
            }
        }
        UiEvent::SetActiveModel(profile_id) => {
            handle_set_active_model(profile_id, ctx, coordinator, capture);
        }
        UiEvent::ExitRequested => {}
    }
}

fn handle_toggle_listening(
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    if coordinator.state().is_active() {
        stop_listening_and_notify(ctx, coordinator, capture);
        return;
    }

    let models_ready = check_models_ready(ctx, coordinator.config());
    if !models_ready {
        stop_capture(capture, &mut ctx.recovery_status);
        if let Err(err) = coordinator.start_listening(false) {
            warn!(error = %err, "failed to report missing models on ToggleListening");
        }
        sync_tray_mode(&ctx.ui_handle, coordinator);
        return;
    }

    if capture.is_none() {
        match DualWasapiCapture::start_with_clock(ctx.start_instant) {
            Ok(cap) => {
                ACTIVE_RECOVERY_STATUS.clone_into(&mut ctx.recovery_status);
                *capture = Some(cap);
            }
            Err(err) => {
                warn!(error = %err, "failed to start WASAPI dual-source capture");
                ctx.recovery_status = format!("Audio unavailable: {err}");
                let reason = format!(
                    "Could not initialize Windows audio capture ({err}). Connect an audio device and toggle listening to retry."
                );
                if let Err(coord_err) =
                    coordinator.report_error("Audio Hardware Unavailable", reason)
                {
                    warn!(error = %coord_err, "failed to transition coordinator into audio error state");
                }
                sync_tray_mode(&ctx.ui_handle, coordinator);
                return;
            }
        }
    }

    if let Err(err) = coordinator.start_listening(true) {
        warn!(error = %err, "failed to start listening");
    }
    forward_worker_fallback(coordinator);
    if !coordinator.state().is_active() {
        stop_capture(capture, &mut ctx.recovery_status);
    }
    sync_tray_mode(&ctx.ui_handle, coordinator);
}

fn check_models_ready(ctx: &RuntimeContext, config: &AppConfig) -> bool {
    let required = required_profiles_for_mode(config);
    if required.is_empty()
        || !required
            .iter()
            .all(|profile_id| is_profile_installed(&ctx.cache_dir, profile_id))
    {
        return false;
    }

    if required.contains(&SILERO_VAD_PROFILE_ID) {
        match ctx.vad_handle.ensure_silero_loaded() {
            Ok(loaded) => return loaded,
            Err(err) => {
                warn!(error = %err, "failed to initialize Silero VAD runtime");
                send_notification(
                    &ctx.ui_handle,
                    NotificationLevel::Error,
                    "VAD Initialization Failed",
                    format!(
                        "Could not load Silero VAD ({err}). Ensure onnxruntime.dll and Silero VAD are installed."
                    ),
                );
                return false;
            }
        }
    }

    true
}

fn validate_and_persist_config(config: &AppConfig, ctx: &RuntimeContext) -> bool {
    if let Err(err) = config.validate() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Invalid Settings",
            err.to_string(),
        );
        return false;
    }

    if let Err(err) = config.save_to_file(&ctx.config_path) {
        warn!(error = %err, path = %ctx.config_path.display(), "failed to persist config.toml");
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Failed to Save Settings",
            format!("Could not save configuration: {err}"),
        );
        return false;
    }

    true
}

fn apply_live_config_to_coordinator(
    new_cfg: &AppConfig,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    let was_active = coordinator.state().is_active();
    if was_active && !check_models_ready(ctx, new_cfg) {
        // Stop the running session/worker cleanly BEFORE updating the active profile so we never
        // spawn a doomed worker for an uninstalled model or missing Silero VAD.
        stop_listening_and_notify(ctx, coordinator, capture);
        if let Err(err) = coordinator.apply_config_update(new_cfg.clone()) {
            warn!(error = %err, "failed to store updated config while idle");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Configuration Update Error",
                format!("Could not apply updated settings: {err}"),
            );
        } else if let Err(err) = coordinator.start_listening(false) {
            warn!(error = %err, "failed to transition coordinator into missing-model error state");
        }
    } else {
        if let Err(err) = coordinator.apply_config_update(new_cfg.clone()) {
            warn!(error = %err, "failed to apply live config update");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Configuration Update Error",
                format!("Could not apply updated settings: {err}"),
            );
        }
        forward_worker_fallback(coordinator);
        if !coordinator.state().is_active() {
            stop_capture(capture, &mut ctx.recovery_status);
        }
    }
}

fn apply_and_persist_config(
    new_cfg: AppConfig,
    sync_autostart: bool,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    if !validate_and_persist_config(&new_cfg, ctx) {
        return;
    }

    if sync_autostart {
        if let Some(mgr) = ctx.autostart.as_mut() {
            if let Err(err) = mgr.set_enabled(new_cfg.launch_at_signin) {
                warn!(error = %err, "failed to update HKCU Run autostart setting");
                send_notification(
                    &ctx.ui_handle,
                    NotificationLevel::Error,
                    "Sign-In Startup Error",
                    format!("Failed to update Windows sign-in startup setting: {err}"),
                );
            }
        } else if new_cfg.launch_at_signin {
            warn!("launch_at_signin requested, but HKCU autostart manager is unavailable");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Sign-In Startup Error",
                "Failed to update Windows sign-in startup setting.".to_owned(),
            );
        }
    }

    apply_live_config_to_coordinator(&new_cfg, ctx, coordinator, capture);

    if let Err(err) = ctx.ui_handle.send(UiCommand::UpdateConfig(new_cfg)) {
        warn!(error = %err, "failed to sync updated configuration to Settings UI");
    }
    sync_tray_mode(&ctx.ui_handle, coordinator);
}

fn handle_set_active_model(
    profile_id: String,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    let spec = match find_profile(&profile_id) {
        Some(spec) if spec.kind == ModelKind::Asr => spec,
        Some(spec) => {
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Cannot Set Active Model",
                format!(
                    "{} cannot be selected as the active speech recognition model.",
                    spec.display_name
                ),
            );
            return;
        }
        None => {
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Cannot Set Active Model",
                format!("Unknown speech recognition model profile '{profile_id}'."),
            );
            return;
        }
    };

    let is_downloading = ctx.active_downloads.contains_key(spec.id);
    if is_downloading || !is_profile_spec_installed(&ctx.cache_dir, spec) {
        let (title, body) = if is_downloading {
            (
                "Model Download In Progress",
                format!(
                    "{} is currently downloading. Wait for it to finish before setting it active.",
                    spec.display_name
                ),
            )
        } else {
            (
                "Model Not Installed",
                format!(
                    "{} is not installed on disk. Download or import it in Settings -> Models first.",
                    spec.display_name
                ),
            )
        };
        send_notification(&ctx.ui_handle, NotificationLevel::Error, title, body);
        push_model_statuses(ctx);
        return;
    }

    let mut updated = coordinator.config().clone();
    if let Err(err) = updated.set_active_model_profile(profile_id) {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Cannot Set Active Model",
            err.to_string(),
        );
        return;
    }

    if !validate_and_persist_config(&updated, ctx) {
        push_model_statuses(ctx);
        return;
    }

    // Notify Settings UI immediately after persistence succeeds (before potentially blocking on
    // worker reload) so the active profile state stays synchronized.
    if let Err(err) = ctx
        .ui_handle
        .update_active_model_profile(&updated.active_model_profile)
    {
        warn!(error = %err, "failed to sync active model profile to Settings UI");
    }

    apply_live_config_to_coordinator(&updated, ctx, coordinator, capture);
    sync_tray_mode(&ctx.ui_handle, coordinator);
}

fn start_user_model_download(profile_id: String, ctx: &mut RuntimeContext) {
    if ctx.active_downloads.contains_key(&profile_id) {
        return;
    }
    let Some(spec) = find_profile(&profile_id) else {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Unknown Model",
            format!("Unknown model profile '{profile_id}'."),
        );
        return;
    };

    ctx.download_errors.remove(&profile_id);
    let download_id = ctx.alloc_job_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let expected_total = spec.total_size_bytes();
    let bytes_downloaded = Arc::new(AtomicU64::new(0));
    let total_bytes = Arc::new(AtomicU64::new(expected_total));

    let file_offsets: Vec<u64> = {
        let mut acc = 0_u64;
        spec.files
            .iter()
            .map(|f| {
                let offset = acc;
                acc = acc.saturating_add(f.size_bytes);
                offset
            })
            .collect()
    };

    let downloader = ctx.downloader.clone();
    let cache_dir = ctx.cache_dir.clone();
    let ui_handle = ctx.ui_handle.clone();
    let dl_tx = ctx.dl_tx.clone();
    let dl_profile_id = profile_id.clone();
    let cancel_thread = Arc::clone(&cancel);
    let bytes_thread = Arc::clone(&bytes_downloaded);
    let total_thread = Arc::clone(&total_bytes);

    let spawn_res = thread::Builder::new()
        .name(format!("audex-dl-{profile_id}"))
        .spawn(move || {
            let mut last_push = Instant::now()
                .checked_sub(PROGRESS_PUSH_MIN_INTERVAL)
                .unwrap_or_else(Instant::now);

            let result = downloader
                .download_profile_by_id(
                    &dl_profile_id,
                    &cache_dir,
                    &cancel_thread,
                    &mut |progress| {
                        let base_offset =
                            file_offsets.get(progress.file_index).copied().unwrap_or(0);
                        let cumulative = base_offset.saturating_add(progress.bytes_downloaded);
                        let total =
                            expected_total.max(cumulative.max(progress.total_bytes.unwrap_or(0)));
                        bytes_thread.store(cumulative, Ordering::Relaxed);
                        total_thread.store(total, Ordering::Relaxed);

                        let is_file_done = progress
                            .total_bytes
                            .is_some_and(|t| progress.bytes_downloaded >= t);
                        if is_file_done || last_push.elapsed() >= PROGRESS_PUSH_MIN_INTERVAL {
                            last_push = Instant::now();
                            if let Err(err) = ui_handle.update_download_progress(
                                &progress.profile_id,
                                cumulative,
                                total,
                            ) {
                                warn!(error = %err, "failed to push download progress to UI");
                            }
                        }
                    },
                )
                .map(|_| ());

            if let Err(err) = dl_tx.send(DownloadFinished {
                download_id,
                profile_id: dl_profile_id,
                result,
            }) {
                warn!(error = %err, "failed to report download completion to coordinator");
            }
        });

    match spawn_res {
        Ok(handle) => {
            ctx.active_downloads.insert(
                profile_id,
                ActiveDownload {
                    id: download_id,
                    cancel,
                    handle: Some(handle),
                    bytes_downloaded,
                    total_bytes,
                },
            );
            push_model_statuses(ctx);
        }
        Err(err) => {
            let msg = format!("Could not start download thread: {err}");
            ctx.download_errors.insert(profile_id, msg.clone());
            push_model_statuses(ctx);
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Model Download Failed",
                msg,
            );
        }
    }
}

fn handle_download_finished(finished: DownloadFinished, ctx: &mut RuntimeContext) {
    let matches_active = ctx
        .active_downloads
        .get(&finished.profile_id)
        .is_some_and(|active| active.id == finished.download_id);
    if !matches_active {
        // Already cancelled and joined synchronously by delete/rebuild/shutdown.
        return;
    }

    if let Some(mut active) = ctx.active_downloads.remove(&finished.profile_id)
        && let Some(handle) = active.handle.take()
        && let Err(payload) = handle.join()
    {
        warn!(
            profile_id = %finished.profile_id,
            "model download thread panicked: {payload:?}"
        );
    }

    let display_name = find_profile(&finished.profile_id).map_or_else(
        || finished.profile_id.clone(),
        |s| s.display_name.to_owned(),
    );

    match finished.result {
        Ok(()) => {
            ctx.download_errors.remove(&finished.profile_id);
            push_model_statuses(ctx);
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Info,
                "Model Download Complete",
                format!("{display_name} is verified and ready to use."),
            );
        }
        Err(DownloadError::Cancelled) => {
            ctx.download_errors.remove(&finished.profile_id);
            push_model_statuses(ctx);
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Info,
                "Download Cancelled",
                format!("Cancelled download for {display_name}."),
            );
        }
        Err(err) => {
            let reason = err.to_string();
            warn!(profile_id = %finished.profile_id, error = %reason, "model download failed");
            ctx.download_errors
                .insert(finished.profile_id, reason.clone());
            push_model_statuses(ctx);
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Model Download Failed",
                format!("{display_name}: {reason}"),
            );
        }
    }
}

fn cancel_and_join_download(ctx: &mut RuntimeContext, profile_id: &str) {
    if let Some(mut active) = ctx.active_downloads.remove(profile_id) {
        active.cancel.store(true, Ordering::Release);
        if let Some(handle) = active.handle.take()
            && let Err(payload) = handle.join()
        {
            warn!(
                profile_id,
                "model download thread panicked while cancelling: {payload:?}"
            );
        }
    }
}

fn cancel_and_join_all_downloads(ctx: &mut RuntimeContext) {
    for active in ctx.active_downloads.values() {
        active.cancel.store(true, Ordering::Release);
    }
    for (profile_id, mut active) in ctx.active_downloads.drain() {
        if let Some(handle) = active.handle.take()
            && let Err(payload) = handle.join()
        {
            warn!(
                profile_id = %profile_id,
                "model download thread panicked during shutdown/rebuild: {payload:?}"
            );
        }
    }
}

fn join_active_import(ctx: &mut RuntimeContext) {
    if let Some(mut import) = ctx.active_import.take()
        && let Some(handle) = import.handle.take()
        && let Err(payload) = handle.join()
    {
        warn!("offline model import thread panicked: {payload:?}");
    }
}

fn handle_delete_model(
    profile_id: &str,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    cancel_and_join_download(ctx, profile_id);
    join_active_import(ctx);

    let is_active = coordinator.state().is_active();
    let deleting_active_asr = profile_id == coordinator.config().active_model_profile;
    let deleting_required_vad = profile_id == SILERO_VAD_PROFILE_ID
        && coordinator.config().listening_mode == ListeningMode::VoiceActivated;
    let deleting_addon = matches!(
        profile_id,
        REMOTE_DIARIZATION_PROFILE_ID | OVERLAP_SEPARATION_PROFILE_ID
    );

    if is_active && (deleting_active_asr || deleting_required_vad) {
        stop_listening_and_notify(ctx, coordinator, capture);
        let body = if deleting_required_vad {
            "Silero VAD was deleted while Auto-listen was active. Reinstall Silero VAD in Settings -> Models or switch to Always-on mode."
        } else {
            "The active speech recognition model was deleted. Select or install a model in Settings -> Models to resume listening."
        };
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Warning,
            "Listening Stopped",
            body,
        );
    }

    if profile_id == SILERO_VAD_PROFILE_ID {
        ctx.vad_handle.unload_silero();
    }

    match delete_installed_profile(&ctx.cache_dir, profile_id) {
        Ok(()) => {
            ctx.download_errors.remove(profile_id);
            push_model_statuses(ctx);

            if deleting_addon && coordinator.inference_mut().is_worker_running() {
                if let Err(err) = coordinator.reload_worker() {
                    warn!(profile_id, error = %err, "failed to reload worker after deleting add-on pack");
                    send_notification(
                        &ctx.ui_handle,
                        NotificationLevel::Error,
                        "Worker Reload Failed",
                        format!("Deleted add-on pack, but restarting the worker failed: {err}"),
                    );
                }
                forward_worker_fallback(coordinator);
                if !coordinator.state().is_active() {
                    stop_capture(capture, &mut ctx.recovery_status);
                    sync_tray_mode(&ctx.ui_handle, coordinator);
                }
            }
        }
        Err(err) => {
            warn!(profile_id, error = %err, "failed to delete installed model");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Delete Model Failed",
                err.to_string(),
            );
        }
    }
}

fn start_offline_import(folder: PathBuf, ctx: &mut RuntimeContext) {
    if ctx.active_import.is_some() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Info,
            "Offline Import In Progress",
            "Wait for the current offline model import to finish before starting another.",
        );
        return;
    }

    let import_id = ctx.alloc_job_id();
    let cache_dir = ctx.cache_dir.clone();
    let import_tx = ctx.import_tx.clone();
    let active_dl_ids: HashSet<String> = ctx.active_downloads.keys().cloned().collect();

    let spawn_res = thread::Builder::new()
        .name("audex-offline-import".to_owned())
        .spawn(move || {
            let mut imported_profile_ids = Vec::new();
            let mut imported_names = Vec::new();
            let mut failed_profiles = Vec::new();

            for spec in default_catalog() {
                let Some(source_dir) = find_offline_source_dir(&folder, spec) else {
                    continue;
                };
                if active_dl_ids.contains(spec.id) {
                    failed_profiles.push((
                        spec.id,
                        format!(
                            "{}: download is currently in progress; cancel it first",
                            spec.display_name
                        ),
                    ));
                    continue;
                }
                match import_offline_profile(spec, &source_dir, &cache_dir) {
                    Ok(_) => {
                        imported_profile_ids.push(spec.id);
                        imported_names.push(spec.display_name);
                    }
                    Err(err) => {
                        warn!(profile_id = spec.id, error = %err, "offline model import failed");
                        failed_profiles.push((spec.id, format!("{}: {err}", spec.display_name)));
                    }
                }
            }

            if let Err(err) = import_tx.send(OfflineImportFinished {
                import_id,
                folder,
                imported_profile_ids,
                imported_names,
                failed_profiles,
            }) {
                warn!(error = %err, "failed to deliver offline import result to coordinator");
            }
        });

    match spawn_res {
        Ok(handle) => {
            ctx.active_import = Some(ActiveOfflineImport {
                id: import_id,
                handle: Some(handle),
            });
        }
        Err(err) => {
            warn!(error = %err, "failed to spawn offline import thread");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Offline Import Failed",
                format!("Could not start offline import worker: {err}"),
            );
        }
    }
}

fn handle_offline_import_finished(finished: &OfflineImportFinished, ctx: &mut RuntimeContext) {
    if ctx
        .active_import
        .as_ref()
        .is_some_and(|active| active.id == finished.import_id)
    {
        join_active_import(ctx);
    }

    for profile_id in &finished.imported_profile_ids {
        ctx.download_errors.remove(*profile_id);
    }
    for (profile_id, err_msg) in &finished.failed_profiles {
        ctx.download_errors
            .insert((*profile_id).to_owned(), err_msg.clone());
    }

    push_model_statuses(ctx);

    let (level, title, body) = format_offline_import_notification(
        &finished.folder,
        &finished.imported_names,
        &finished.failed_profiles,
    );
    send_notification(&ctx.ui_handle, level, title, body);
}

fn format_offline_import_notification(
    folder: &Path,
    imported_names: &[&str],
    failed_profiles: &[(&str, String)],
) -> (NotificationLevel, &'static str, String) {
    let error_summary = failed_profiles
        .iter()
        .map(|(_, msg)| msg.as_str())
        .collect::<Vec<_>>()
        .join(" | ");

    match (imported_names.is_empty(), failed_profiles.is_empty()) {
        (false, true) => (
            NotificationLevel::Info,
            "Offline Models Imported",
            format!("Imported: {}.", imported_names.join(", ")),
        ),
        (false, false) => (
            NotificationLevel::Warning,
            "Offline Import Completed with Errors",
            format!(
                "Imported: {}. Failed: {error_summary}",
                imported_names.join(", ")
            ),
        ),
        (true, false) => (
            NotificationLevel::Error,
            "Offline Import Failed",
            error_summary,
        ),
        (true, true) => (
            NotificationLevel::Warning,
            "No Matching Models Found",
            format!(
                "No complete Audex model files were found in {}.",
                folder.display()
            ),
        ),
    }
}

fn find_offline_source_dir(root: &Path, spec: &ModelProfileSpec) -> Option<PathBuf> {
    let direct_ok = spec
        .files
        .iter()
        .all(|file| root.join(file.relative_path).is_file());
    if direct_ok {
        return Some(root.to_path_buf());
    }
    let nested = root.join(spec.id);
    let nested_ok = spec
        .files
        .iter()
        .all(|file| nested.join(file.relative_path).is_file());
    nested_ok.then_some(nested)
}

fn handle_rebuild_cache(
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    cancel_and_join_all_downloads(ctx);
    join_active_import(ctx);

    if coordinator.state().is_active() {
        stop_listening_and_notify(ctx, coordinator, capture);
    }
    ctx.vad_handle.unload_silero();

    match rebuild_model_cache(&ctx.cache_dir) {
        Ok(_) => {
            ctx.download_errors.clear();
            push_model_statuses(ctx);
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Info,
                "Model Cache Rebuilt",
                "Cleared local model cache. Download or import models in Settings -> Models.",
            );
        }
        Err(err) => {
            warn!(error = %err, "failed to rebuild model cache");
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Cache Rebuild Failed",
                err.to_string(),
            );
        }
    }
}

fn shutdown_runtime(
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
    capture: &mut Option<DualWasapiCapture>,
) {
    cancel_and_join_all_downloads(ctx);
    join_active_import(ctx);

    if let Err(err) = coordinator.stop_listening() {
        warn!(error = %err, "error stopping listening coordinator during shutdown");
    }
    if let Some(mut cap) = capture.take() {
        cap.stop();
    }
    ctx.vad_handle.unload_silero();
    if let Err(err) = ctx.ui_handle.quit() {
        warn!(error = %err, "failed to send quit command to UI loop during shutdown");
    }
}

fn push_live_audio_levels(ctx: &mut RuntimeContext, capture: Option<&DualWasapiCapture>) {
    let levels = capture.map_or_else(LiveAudioLevels::default, DualWasapiCapture::live_levels);
    let (me_fallback, remote_fallback) = if capture.is_some() {
        ("Microphone Unavailable", "System Playback Unavailable")
    } else {
        ("Microphone (Idle)", "System Playback (Idle)")
    };
    let snapshot = AudioLevelsSnapshot {
        me_device_name: levels.me_device.unwrap_or_else(|| me_fallback.to_owned()),
        me_dbfs: levels.me_dbfs,
        remote_device_name: levels
            .remote_device
            .unwrap_or_else(|| remote_fallback.to_owned()),
        remote_dbfs: levels.remote_dbfs,
        recovery_status: ctx.recovery_status.clone(),
    };

    if ctx.last_audio_levels.as_ref() == Some(&snapshot) {
        return;
    }
    ctx.last_audio_levels = Some(snapshot.clone());
    if let Err(err) = ctx.ui_handle.update_audio_levels(snapshot) {
        warn!(error = %err, "failed to send live audio levels to Settings UI");
    }
}

fn push_model_statuses(ctx: &RuntimeContext) {
    let statuses =
        build_model_statuses(&ctx.cache_dir, &ctx.active_downloads, &ctx.download_errors);
    if let Err(err) = ctx.ui_handle.update_model_statuses(statuses) {
        warn!(error = %err, "failed to update model statuses in Settings UI");
    }
}

fn build_model_statuses(
    cache_dir: &Path,
    active_downloads: &HashMap<String, ActiveDownload>,
    download_errors: &HashMap<String, String>,
) -> HashMap<String, ModelInstallStatus> {
    let mut map = HashMap::with_capacity(default_catalog().len());
    for spec in default_catalog() {
        let status = if let Some(active) = active_downloads.get(spec.id) {
            let live_total = active.total_bytes.load(Ordering::Relaxed);
            let total_bytes = if live_total == 0 {
                spec.total_size_bytes()
            } else {
                live_total
            };
            ModelInstallStatus::Downloading {
                bytes_downloaded: active.bytes_downloaded.load(Ordering::Relaxed),
                total_bytes,
            }
        } else if is_profile_installed(cache_dir, spec.id) {
            ModelInstallStatus::Installed
        } else if let Some(err) = download_errors.get(spec.id) {
            ModelInstallStatus::Error(err.clone())
        } else {
            ModelInstallStatus::NotInstalled
        };
        map.insert(spec.id.to_owned(), status);
    }
    map
}

fn sync_tray_mode(ui_handle: &UiHandle, coordinator: &DesktopCoordinator) {
    let state = coordinator.state().tray_state();
    let mode = coordinator.config().listening_mode;
    let tooltip = coordinator.tooltip();
    if let Err(err) = ui_handle.update_tray_state(state, Some(mode), tooltip) {
        warn!(error = %err, "failed to synchronize system tray state");
    }
}

fn send_notification(
    ui_handle: &UiHandle,
    level: NotificationLevel,
    title: impl Into<String>,
    body: impl Into<String>,
) {
    if let Err(err) = ui_handle.show_notification(TrayNotification {
        level,
        title: title.into(),
        body: body.into(),
    }) {
        warn!(error = %err, "failed to send tray notification");
    }
}

fn resolve_user_documents_dir(fallback_root: &Path) -> PathBuf {
    if let Some(user_dirs) = UserDirs::new()
        && let Some(docs) = user_dirs.document_dir()
    {
        return docs.to_path_buf();
    }
    if let Some(base_dirs) = BaseDirs::new() {
        return base_dirs.home_dir().join("Documents");
    }
    fallback_root.join("Documents")
}

#[cfg(test)]
mod tests {
    use audex_core::catalog::{
        DEFAULT_ASR_PROFILE_ID, InstalledModelManifest, MANIFEST_FILE_NAME, ModelArtifactSpec,
    };
    use audex_core::config::ModelTier;

    use super::*;

    struct TestRuntimeHarness {
        temp: tempfile::TempDir,
        ctx: RuntimeContext,
        coordinator: DesktopCoordinator,
        capture: Option<DualWasapiCapture>,
        loop_rx: audex_ui::UiLoopReceiver,
        _dl_rx: Receiver<DownloadFinished>,
        _import_rx: Receiver<OfflineImportFinished>,
    }

    impl TestRuntimeHarness {
        fn new(initial_config: AppConfig) -> Self {
            let temp = tempfile::tempdir().expect("tempdir");
            let config_dir = temp.path().join("config");
            let cache_dir = temp.path().join("cache");
            let user_documents_dir = temp.path().join("Documents");
            fs::create_dir_all(&config_dir).expect("create config dir");
            fs::create_dir_all(&cache_dir).expect("create cache dir");

            let config_path = config_dir.join(CONFIG_FILE_NAME);
            initial_config
                .save_to_file(&config_path)
                .expect("write initial config.toml");

            let (ui_handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(32);
            let (dl_tx, dl_rx) = bounded(4);
            let (import_tx, import_rx) = bounded(4);
            let vad = RuntimeVad::new(cache_dir.clone());
            let vad_handle = vad.clone();
            let worker_spec = WorkerLaunchSpec::current_exe(&cache_dir).expect("worker spec");
            let backend = ChildWorkerBackend::new(worker_spec);
            let session_paths =
                SessionPaths::from_app_dirs(user_documents_dir.clone(), &config_dir);
            let coordinator = SessionCoordinator::new(
                initial_config,
                session_paths,
                vad,
                backend,
                ui_handle.clone(),
                ui_handle.clone(),
            );

            let ctx = RuntimeContext {
                config_path,
                cache_dir,
                user_documents_dir,
                ui_handle,
                vad_handle,
                autostart: None,
                downloader: ModelDownloader::default(),
                next_job_id: 0,
                active_downloads: HashMap::new(),
                download_errors: HashMap::new(),
                dl_tx,
                active_import: None,
                import_tx,
                start_instant: Instant::now(),
                recovery_status: IDLE_RECOVERY_STATUS.to_owned(),
                last_audio_levels: None,
            };

            Self {
                temp,
                ctx,
                coordinator,
                capture: None,
                loop_rx,
                _dl_rx: dl_rx,
                _import_rx: import_rx,
            }
        }

        fn drain_commands(&self) -> Vec<UiCommand> {
            let mut commands = Vec::new();
            while let Ok(cmd) = self.loop_rx.try_recv_command() {
                commands.push(cmd);
            }
            commands
        }

        fn send_set_active(&mut self, profile_id: &str) -> Vec<UiCommand> {
            handle_ui_event(
                UiEvent::SetActiveModel(profile_id.to_owned()),
                &mut self.ctx,
                &mut self.coordinator,
                &mut self.capture,
            );
            self.drain_commands()
        }

        fn assert_persisted_and_live_profile(&self, expected_id: &str, expected_tier: ModelTier) {
            let persisted =
                AppConfig::load_from_file(&self.ctx.config_path).expect("reload config.toml");
            assert_eq!(persisted.active_model_profile, expected_id);
            assert_eq!(persisted.model_tier, expected_tier);
            assert_eq!(self.coordinator.config().active_model_profile, expected_id);
            assert_eq!(self.coordinator.config().model_tier, expected_tier);
        }
    }

    fn assert_rejected_set_active(
        commands: &[UiCommand],
        expect_status_refresh: bool,
        context: &str,
    ) {
        assert!(
            commands.iter().any(|cmd| matches!(
                cmd,
                UiCommand::ShowNotification(note) if note.level == NotificationLevel::Error
            )),
            "expected error notification for {context}, got: {commands:?}"
        );
        if expect_status_refresh {
            assert!(
                commands
                    .iter()
                    .any(|cmd| matches!(cmd, UiCommand::UpdateModelStatuses(_))),
                "expected UpdateModelStatuses refresh for {context}, got: {commands:?}"
            );
        }
        assert!(
            !commands.iter().any(|cmd| matches!(
                cmd,
                UiCommand::UpdateActiveModelProfile(_) | UiCommand::UpdateConfig(_)
            )),
            "rejected SetActiveModel ({context}) must not update UI profile/config: {commands:?}"
        );
    }

    fn install_stub_profile(cache_dir: &Path, profile_id: &str) {
        let spec = find_profile(profile_id).expect("catalog profile exists");
        let profile_dir = cache_dir.join(spec.id);
        fs::create_dir_all(&profile_dir).expect("create profile dir");
        let mut files = Vec::with_capacity(spec.files.len());
        for file in spec.files {
            fs::write(profile_dir.join(file.relative_path), b"stub-model-bytes")
                .expect("write stub model file");
            files.push(ModelArtifactSpec {
                relative_path: file.relative_path.to_owned(),
                sha256: file.sha256.to_owned(),
                size_bytes: file.size_bytes,
            });
        }
        let manifest = InstalledModelManifest {
            profile_id: spec.id.to_owned(),
            hf_revision: spec.hf_revision.to_owned(),
            files,
        };
        manifest
            .save_to_file(&profile_dir.join(MANIFEST_FILE_NAME))
            .expect("write manifest.json");
        assert!(
            is_profile_installed(cache_dir, profile_id),
            "stub profile {profile_id} must be recognized as installed"
        );
    }

    #[test]
    fn set_active_model_persists_and_applies_installed_asr_profile_immediately() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        install_stub_profile(&harness.ctx.cache_dir, "streaming-en");

        let commands = harness.send_set_active("streaming-en");
        harness.assert_persisted_and_live_profile("streaming-en", ModelTier::UltraLight);

        assert!(
            commands.iter().any(
                |cmd| matches!(cmd, UiCommand::UpdateActiveModelProfile(id) if id == "streaming-en")
            ),
            "expected UiCommand::UpdateActiveModelProfile(\"streaming-en\"), got: {commands:?}"
        );
        assert!(
            !commands
                .iter()
                .any(|cmd| matches!(cmd, UiCommand::UpdateConfig(_))),
            "SetActiveModel must not emit UiCommand::UpdateConfig and clobber unsaved edits"
        );
        assert!(
            commands.iter().any(|cmd| matches!(
                cmd,
                UiCommand::UpdateTrayState { tooltip, .. } if tooltip.contains("Streaming English")
            )),
            "expected tray tooltip update containing 'Streaming English', got: {commands:?}"
        );
    }

    #[test]
    fn set_active_model_updates_model_tier_and_preserves_other_persisted_fields() {
        let initial = AppConfig {
            subtitle_font_size: 24,
            session_silence_timeout_secs: 45,
            ..AppConfig::default()
        };
        let mut harness = TestRuntimeHarness::new(initial);
        install_stub_profile(&harness.ctx.cache_dir, "parakeet-tdt-0.6b-v3-int8");

        let commands = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        harness.assert_persisted_and_live_profile("parakeet-tdt-0.6b-v3-int8", ModelTier::Balanced);

        let persisted =
            AppConfig::load_from_file(&harness.ctx.config_path).expect("reload config.toml");
        assert_eq!(persisted.subtitle_font_size, 24);
        assert_eq!(persisted.session_silence_timeout_secs, 45);

        assert!(commands.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateActiveModelProfile(id) if id == "parakeet-tdt-0.6b-v3-int8"
        )));
        assert!(
            !commands
                .iter()
                .any(|cmd| matches!(cmd, UiCommand::UpdateConfig(_)))
        );
        assert!(commands.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateTrayState { tooltip, .. } if tooltip.contains("EU + EN High-Precision")
        )));
    }

    #[test]
    fn set_active_model_rejects_uninstalled_asr_profile_and_refreshes_statuses() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());

        let commands = harness.send_set_active("streaming-en");
        harness.assert_persisted_and_live_profile(DEFAULT_ASR_PROFILE_ID, ModelTier::UltraLight);
        assert_rejected_set_active(&commands, true, "uninstalled ASR profile");
    }

    #[test]
    fn set_active_model_rejects_downloading_asr_profile() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        let spec = find_profile("streaming-en").expect("streaming-en in catalog");
        install_stub_profile(&harness.ctx.cache_dir, spec.id);
        harness.ctx.active_downloads.insert(
            spec.id.to_owned(),
            ActiveDownload {
                id: 1,
                cancel: Arc::new(AtomicBool::new(false)),
                handle: None,
                bytes_downloaded: Arc::new(AtomicU64::new(1024)),
                total_bytes: Arc::new(AtomicU64::new(spec.total_size_bytes())),
            },
        );

        let commands = harness.send_set_active(spec.id);
        harness.assert_persisted_and_live_profile(DEFAULT_ASR_PROFILE_ID, ModelTier::UltraLight);
        assert_rejected_set_active(&commands, true, "downloading ASR profile");
    }

    #[test]
    fn set_active_model_rejects_non_asr_and_unknown_profiles() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        install_stub_profile(&harness.ctx.cache_dir, SILERO_VAD_PROFILE_ID);

        for invalid_id in [SILERO_VAD_PROFILE_ID, "non-existent-profile"] {
            let commands = harness.send_set_active(invalid_id);
            harness
                .assert_persisted_and_live_profile(DEFAULT_ASR_PROFILE_ID, ModelTier::UltraLight);
            assert_rejected_set_active(&commands, false, invalid_id);
        }
    }

    #[test]
    fn set_active_model_leaves_live_state_unchanged_when_config_file_is_unwritable() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        install_stub_profile(&harness.ctx.cache_dir, "parakeet-tdt-0.6b-v3-int8");

        // Replace config_path with an existing directory so atomic write fails deterministically.
        let unwritable_path = harness.temp.path().join("config_dir_blocker");
        fs::create_dir_all(&unwritable_path).expect("create blocker dir");
        harness.ctx.config_path = unwritable_path;

        let commands = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        assert_eq!(
            harness.coordinator.config().active_model_profile,
            DEFAULT_ASR_PROFILE_ID
        );
        assert_eq!(
            harness.coordinator.config().model_tier,
            ModelTier::UltraLight
        );
        assert_rejected_set_active(&commands, true, "unwritable config.toml");
    }

    #[test]
    fn save_config_with_stale_profile_preserves_just_activated_model_and_saves_other_fields() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        install_stub_profile(&harness.ctx.cache_dir, "streaming-en");
        install_stub_profile(&harness.ctx.cache_dir, "parakeet-tdt-0.6b-v3-int8");

        // 1. User clicks Set Active for `streaming-en`.
        let _ = harness.send_set_active("streaming-en");
        harness.assert_persisted_and_live_profile("streaming-en", ModelTier::UltraLight);

        // 2. Before UI drains `UpdateActiveModelProfile`, user clicks Save carrying stale
        //    `active_model_profile = "streaming-bilingual-zh-en"` and an updated `subtitle_font_size`.
        let stale_save = AppConfig {
            active_model_profile: DEFAULT_ASR_PROFILE_ID.to_owned(),
            model_tier: ModelTier::UltraLight,
            subtitle_font_size: 26,
            ..AppConfig::default()
        };
        handle_ui_event(
            UiEvent::SaveConfig(stale_save),
            &mut harness.ctx,
            &mut harness.coordinator,
            &mut harness.capture,
        );
        let commands = harness.drain_commands();

        harness.assert_persisted_and_live_profile("streaming-en", ModelTier::UltraLight);
        let persisted =
            AppConfig::load_from_file(&harness.ctx.config_path).expect("reload config.toml");
        assert_eq!(persisted.subtitle_font_size, 26);
        assert_eq!(harness.coordinator.config().subtitle_font_size, 26);
        assert!(commands.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateConfig(cfg)
                if cfg.active_model_profile == "streaming-en" && cfg.subtitle_font_size == 26
        )));

        // 3. Also verify a cross-tier switch (`Balanced`) preserves both profile and `model_tier`.
        let _ = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        let stale_tier_save = AppConfig {
            active_model_profile: DEFAULT_ASR_PROFILE_ID.to_owned(),
            model_tier: ModelTier::UltraLight,
            subtitle_font_size: 28,
            ..AppConfig::default()
        };
        handle_ui_event(
            UiEvent::SaveConfig(stale_tier_save),
            &mut harness.ctx,
            &mut harness.coordinator,
            &mut harness.capture,
        );
        let _ = harness.drain_commands();
        harness.assert_persisted_and_live_profile("parakeet-tdt-0.6b-v3-int8", ModelTier::Balanced);
        let persisted =
            AppConfig::load_from_file(&harness.ctx.config_path).expect("reload config.toml");
        assert_eq!(persisted.subtitle_font_size, 28);
    }

    #[test]
    fn build_model_statuses_preserves_live_download_progress_across_refreshes() {
        let temp = tempfile::tempdir().expect("tempdir");
        let spec = find_profile("streaming-en").expect("streaming-en in catalog");
        let mut active = HashMap::new();
        active.insert(
            spec.id.to_owned(),
            ActiveDownload {
                id: 1,
                cancel: Arc::new(AtomicBool::new(false)),
                handle: None,
                bytes_downloaded: Arc::new(AtomicU64::new(12_345_678)),
                total_bytes: Arc::new(AtomicU64::new(spec.total_size_bytes())),
            },
        );

        let statuses = build_model_statuses(temp.path(), &active, &HashMap::new());
        assert_eq!(
            statuses.get(spec.id),
            Some(&ModelInstallStatus::Downloading {
                bytes_downloaded: 12_345_678,
                total_bytes: spec.total_size_bytes(),
            })
        );
    }

    #[test]
    fn offline_import_notification_reports_every_error_even_with_partial_success() {
        let folder = Path::new(r"C:\OfflineModels");
        let (level, title, body) = format_offline_import_notification(
            folder,
            &["Silero VAD v6.3 (VAD)"],
            &[
                (
                    "streaming-en",
                    "Streaming English: SHA-256 mismatch".to_owned(),
                ),
                ("moonshine-base-en", "Fast English: missing file".to_owned()),
            ],
        );
        assert_eq!(level, NotificationLevel::Warning);
        assert_eq!(title, "Offline Import Completed with Errors");
        assert!(body.contains("Silero VAD v6.3 (VAD)"));
        assert!(body.contains("Streaming English: SHA-256 mismatch"));
        assert!(body.contains("Fast English: missing file"));
    }

    #[test]
    fn push_live_audio_levels_skips_duplicate_snapshots_while_idle() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());

        // First call pushes the initial Idle snapshot.
        push_live_audio_levels(&mut harness.ctx, None);
        let first = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("initial idle snapshot sent");
        assert_eq!(first.recovery_status, IDLE_RECOVERY_STATUS);

        // Identical subsequent call must be deduplicated (zero UI wakeups).
        push_live_audio_levels(&mut harness.ctx, None);
        assert!(harness.loop_rx.take_latest_audio_levels().is_none());

        // Changing recovery status pushes a new snapshot.
        harness.ctx.recovery_status = "Audio unavailable: no device".to_owned();
        push_live_audio_levels(&mut harness.ctx, None);
        let updated = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("changed snapshot sent");
        assert_eq!(updated.recovery_status, "Audio unavailable: no device");
    }
}
