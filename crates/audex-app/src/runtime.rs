//! Thin desktop runtime wiring `audex-core`, `audex-audio`, `audex-inference`, and `audex-ui`.
//!
//! Contains zero domain business logic: all state machine transitions, VAD thresholds,
//! pre-speech buffering, filename summarization, and transcript formatting live in `audex-core`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use audex_audio::{DualWasapiCapture, LiveAudioLevels};
use audex_core::cache::rebuild_model_cache;
use audex_core::catalog::{ModelProfileSpec, SILERO_VAD_PROFILE_ID, default_catalog, find_profile};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{ListeningState, SessionCoordinator, SessionPaths};
use audex_core::ports::{
    AudioDeviceEvent, AutostartManager, DualAudioFrame, InferenceBackend, NotificationLevel,
    PortError, TrayNotification, TrayState, UtteranceEvent, VoiceActivityDetector,
};
use audex_inference::{
    ChildWorkerBackend, DownloadError, EnergyVad, ModelDownloader, SileroVad, WorkerLaunchSpec,
    delete_installed_profile, ensure_ort_initialized, import_offline_profile, is_profile_installed,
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
const RUNTIME_TICK_INTERVAL: Duration = Duration::from_millis(100);
const PROGRESS_PUSH_MIN_INTERVAL: Duration = Duration::from_millis(80);
const DEFAULT_RECOVERY_STATUS: &str = "Hot-plug & Sleep/Wake Recovery Active";

/// Shared runtime VAD adapter that loads CPU [`SileroVad`] when installed in `cache_dir`
/// and uses [`EnergyVad`] only in Always-on mode when Silero VAD is not installed.
struct RuntimeVadInner {
    cache_dir: PathBuf,
    silero: Option<SileroVad>,
    energy_fallback: EnergyVad,
}

#[derive(Clone)]
struct RuntimeVad {
    inner: Arc<Mutex<RuntimeVadInner>>,
}

impl RuntimeVad {
    fn new(cache_dir: PathBuf) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RuntimeVadInner {
                cache_dir,
                silero: None,
                energy_fallback: EnergyVad::default(),
            })),
        }
    }

    fn ensure_silero_loaded(&self) -> Result<bool, PortError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PortError::Inference("runtime VAD lock poisoned".to_owned()))?;
        if !is_profile_installed(&guard.cache_dir, SILERO_VAD_PROFILE_ID) {
            guard.silero = None;
            return Ok(false);
        }
        if guard.silero.is_some() {
            return Ok(true);
        }

        let Some(spec) = find_profile(SILERO_VAD_PROFILE_ID) else {
            return Ok(false);
        };
        let Some(file_spec) = spec.files.first() else {
            return Ok(false);
        };
        let model_path = guard
            .cache_dir
            .join(SILERO_VAD_PROFILE_ID)
            .join(file_spec.relative_path);

        ensure_ort_initialized(&[]).map_err(PortError::from)?;
        let vad = SileroVad::from_model_path(&model_path).map_err(PortError::from)?;
        guard.silero = Some(vad);
        Ok(true)
    }

    fn unload_silero(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.silero = None;
            guard.energy_fallback.reset();
        }
    }
}

impl VoiceActivityDetector for RuntimeVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PortError::Inference("runtime VAD lock poisoned".to_owned()))?;
        if let Some(silero) = guard.silero.as_mut() {
            silero.speech_probability(samples_16k)
        } else {
            guard.energy_fallback.speech_probability(samples_16k)
        }
    }

    fn reset(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(silero) = guard.silero.as_mut() {
                silero.reset();
            }
            guard.energy_fallback.reset();
        }
    }
}

/// Thin wrapper around [`ChildWorkerBackend`] that forwards internal GPU-to-CPU fallback notices
/// to the system tray so no fallback happens silently.
struct NotifyingWorkerBackend {
    inner: ChildWorkerBackend,
    ui: UiHandle,
}

impl NotifyingWorkerBackend {
    const fn new(inner: ChildWorkerBackend, ui: UiHandle) -> Self {
        Self { inner, ui }
    }

    fn flush_fallback_notice(&mut self) {
        if let Some(reason) = self.inner.take_fallback_reason() {
            warn!(reason = %reason, "inference worker fell back to CPU");
            send_notification(
                &self.ui,
                NotificationLevel::Warning,
                "Switched Inference to CPU",
                reason,
            );
        }
    }
}

impl InferenceBackend for NotifyingWorkerBackend {
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError> {
        let res = self.inner.ensure_started(config);
        self.flush_fallback_notice();
        res
    }

    fn process_frame(&mut self, frame: &DualAudioFrame) -> Result<Vec<UtteranceEvent>, PortError> {
        let res = self.inner.process_frame(frame);
        self.flush_fallback_notice();
        res
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        self.inner.flush_session()
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        self.inner.shutdown_worker()
    }

    fn is_worker_running(&self) -> bool {
        self.inner.is_worker_running()
    }
}

struct DownloadFinished {
    profile_id: String,
    result: Result<(), DownloadError>,
}

struct RuntimeContext {
    config_path: PathBuf,
    cache_dir: PathBuf,
    user_documents_dir: PathBuf,
    ui_handle: UiHandle,
    vad_handle: RuntimeVad,
    autostart: Option<WindowsAutostartManager>,
    downloader: ModelDownloader,
    active_downloads: HashMap<String, Arc<AtomicBool>>,
    download_errors: HashMap<String, String>,
    dl_tx: Sender<DownloadFinished>,
    recovery_status: String,
}

type DesktopCoordinator =
    SessionCoordinator<RuntimeVad, NotifyingWorkerBackend, UiHandle, UiHandle>;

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
    if config.launch_at_signin
        && let Some(mgr) = autostart.as_mut()
        && let Err(err) = mgr.set_enabled(true)
    {
        warn!(error = %err, "failed to sync Windows sign-in startup setting on launch");
        startup_warning = Some(format!(
            "Failed to update Windows sign-in startup setting: {err}"
        ));
    }

    let worker_spec = WorkerLaunchSpec::current_exe(cache_dir)
        .context("failed to configure inference worker launch spec")?;

    let (ui_handle, ui_loop_rx, ui_event_tx, ui_event_rx) =
        UiHandle::create_channels(UI_CHANNEL_CAPACITY);

    let initial_tooltip = format_tray_tooltip(TrayState::Idle, &config.active_model_profile);
    let ui_config = DesktopUiConfig {
        initial_config: config.clone(),
        default_output_dir,
        initial_tray_state: TrayState::Idle,
        initial_tooltip,
    };

    // Pre-populate Settings -> Models install statuses before opening the Win32 message loop.
    let initial_statuses = build_model_statuses(cache_dir, &HashMap::new(), &HashMap::new());
    let _ = ui_handle.update_model_statuses(initial_statuses);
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
    let backend =
        NotifyingWorkerBackend::new(ChildWorkerBackend::new(worker_spec), ui_handle.clone());
    let mut coordinator = SessionCoordinator::new(
        config,
        session_paths,
        vad,
        backend,
        ui_handle.clone(),
        ui_handle.clone(),
    );

    let (dl_tx, dl_rx) = bounded::<DownloadFinished>(DOWNLOAD_EVENT_CAPACITY);
    let mut ctx = RuntimeContext {
        config_path,
        cache_dir,
        user_documents_dir,
        ui_handle,
        vad_handle,
        autostart,
        downloader: ModelDownloader::default(),
        active_downloads: HashMap::new(),
        download_errors: HashMap::new(),
        dl_tx,
        recovery_status: DEFAULT_RECOVERY_STATUS.to_owned(),
    };

    let mut capture = start_audio_capture_or_notify(&ctx.ui_handle, &mut ctx.recovery_status);
    let start_instant = Instant::now();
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
            recv(events_rx) -> msg => {
                if let Ok(device_event) = msg {
                    handle_audio_device_event(device_event, &mut ctx, &mut coordinator);
                }
            }
            recv(frames_rx) -> msg => {
                if let Ok(frame) = msg
                    && let Err(err) = coordinator.on_audio_frame(frame)
                {
                    warn!(error = %err, "coordinator failed while processing audio frame");
                }
            }
            recv(ticker) -> _ => {
                let elapsed_ms = u64::try_from(start_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
                if let Err(err) = coordinator.on_tick(elapsed_ms) {
                    warn!(error = %err, "coordinator tick error");
                }
                push_live_audio_levels(&ctx.ui_handle, capture.as_ref(), &ctx.recovery_status);
            }
        }
    }
}

fn start_audio_capture_or_notify(
    ui_handle: &UiHandle,
    recovery_status: &mut String,
) -> Option<DualWasapiCapture> {
    match DualWasapiCapture::start() {
        Ok(capture) => {
            DEFAULT_RECOVERY_STATUS.clone_into(recovery_status);
            Some(capture)
        }
        Err(err) => {
            warn!(error = %err, "failed to start WASAPI dual-source capture");
            format!("Audio unavailable: {err}").clone_into(recovery_status);
            send_notification(
                ui_handle,
                NotificationLevel::Warning,
                "Audio Hardware Unavailable",
                format!(
                    "Could not initialize Windows audio capture ({err}). Connect an audio device and toggle listening to retry."
                ),
            );
            None
        }
    }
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
            let _ = ctx.ui_handle.show_settings();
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
            if matches!(
                coordinator.state(),
                ListeningState::Idle | ListeningState::Error { .. }
            ) {
                if capture.is_none() {
                    *capture =
                        start_audio_capture_or_notify(&ctx.ui_handle, &mut ctx.recovery_status);
                }
                let models_ready = check_models_ready(ctx, coordinator.config());
                if let Err(err) = coordinator.start_listening(models_ready) {
                    warn!(error = %err, "failed to start listening");
                }
            } else if let Err(err) = coordinator.stop_listening() {
                warn!(error = %err, "failed to stop listening");
            }
            sync_tray_mode(&ctx.ui_handle, coordinator);
        }
        UiEvent::SetMode(mode) => {
            let mut updated = coordinator.config().clone();
            if updated.listening_mode == mode {
                return;
            }
            updated.listening_mode = mode;
            apply_and_persist_config(updated, false, ctx, coordinator);
        }
        UiEvent::SaveConfig(new_cfg) => {
            apply_and_persist_config(new_cfg, true, ctx, coordinator);
        }
        UiEvent::DownloadModel(profile_id) => {
            start_user_model_download(profile_id, ctx);
        }
        UiEvent::CancelDownload(profile_id) => {
            if let Some(flag) = ctx.active_downloads.get(&profile_id) {
                flag.store(true, Ordering::Release);
            }
        }
        UiEvent::DeleteModel(profile_id) => {
            handle_delete_model(&profile_id, ctx, coordinator);
        }
        UiEvent::ImportOfflineFolder(folder) => {
            handle_offline_import(&folder, ctx);
        }
        UiEvent::RebuildCache => {
            handle_rebuild_cache(ctx, coordinator);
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
        UiEvent::ExitRequested => {}
    }
}

fn check_models_ready(ctx: &RuntimeContext, config: &AppConfig) -> bool {
    let asr_installed = is_profile_installed(&ctx.cache_dir, &config.active_model_profile);
    let silero_ready = match ctx.vad_handle.ensure_silero_loaded() {
        Ok(loaded) => loaded,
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
            false
        }
    };

    match config.listening_mode {
        ListeningMode::VoiceActivated => asr_installed && silero_ready,
        ListeningMode::AlwaysOn => asr_installed,
    }
}

fn apply_and_persist_config(
    new_cfg: AppConfig,
    sync_autostart: bool,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
) {
    if let Err(err) = new_cfg.validate() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Invalid Settings",
            err.to_string(),
        );
        return;
    }

    if let Err(err) = new_cfg.save_to_file(&ctx.config_path) {
        warn!(error = %err, path = %ctx.config_path.display(), "failed to persist config.toml");
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Failed to Save Settings",
            format!("Could not save configuration: {err}"),
        );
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
            send_notification(
                &ctx.ui_handle,
                NotificationLevel::Error,
                "Sign-In Startup Error",
                "Failed to update Windows sign-in startup setting.".to_owned(),
            );
        }
    }

    let was_active = !matches!(
        coordinator.state(),
        ListeningState::Idle | ListeningState::Error { .. }
    );
    if let Err(err) = coordinator.apply_config_update(new_cfg.clone()) {
        warn!(error = %err, "failed to apply live config update");
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Configuration Update Error",
            format!("Could not apply updated settings: {err}"),
        );
    }

    if was_active && !check_models_ready(ctx, coordinator.config()) {
        let _ = coordinator.stop_listening();
        let _ = coordinator.start_listening(false);
    }

    let _ = ctx.ui_handle.send(UiCommand::UpdateConfig(new_cfg));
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
    let cancel = Arc::new(AtomicBool::new(false));
    ctx.active_downloads
        .insert(profile_id.clone(), Arc::clone(&cancel));
    push_model_statuses(ctx);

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
    let expected_total: u64 = spec
        .files
        .iter()
        .map(|f| f.size_bytes)
        .fold(0_u64, u64::saturating_add);

    let downloader = ctx.downloader.clone();
    let cache_dir = ctx.cache_dir.clone();
    let ui_handle = ctx.ui_handle.clone();
    let dl_tx = ctx.dl_tx.clone();
    let dl_profile_id = profile_id.clone();

    let spawn_res = thread::Builder::new()
        .name(format!("audex-dl-{profile_id}"))
        .spawn(move || {
            let mut last_push = Instant::now()
                .checked_sub(PROGRESS_PUSH_MIN_INTERVAL)
                .unwrap_or_else(Instant::now);

            let result = downloader
                .download_profile_by_id(&dl_profile_id, &cache_dir, &cancel, &mut |progress| {
                    let base_offset = file_offsets.get(progress.file_index).copied().unwrap_or(0);
                    let cumulative = base_offset.saturating_add(progress.bytes_downloaded);
                    let total =
                        expected_total.max(cumulative.max(progress.total_bytes.unwrap_or(0)));
                    let is_file_done = progress
                        .total_bytes
                        .is_some_and(|t| progress.bytes_downloaded >= t);
                    if is_file_done || last_push.elapsed() >= PROGRESS_PUSH_MIN_INTERVAL {
                        last_push = Instant::now();
                        let _ = ui_handle.update_download_progress(
                            &progress.profile_id,
                            cumulative,
                            total,
                        );
                    }
                })
                .map(|_| ());

            let _ = dl_tx.send(DownloadFinished {
                profile_id: dl_profile_id,
                result,
            });
        });

    if let Err(err) = spawn_res {
        ctx.active_downloads.remove(&profile_id);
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

fn handle_download_finished(finished: DownloadFinished, ctx: &mut RuntimeContext) {
    ctx.active_downloads.remove(&finished.profile_id);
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

fn handle_delete_model(
    profile_id: &str,
    ctx: &mut RuntimeContext,
    coordinator: &mut DesktopCoordinator,
) {
    if let Some(flag) = ctx.active_downloads.get(profile_id) {
        flag.store(true, Ordering::Release);
    }
    if profile_id == coordinator.config().active_model_profile
        && !matches!(
            coordinator.state(),
            ListeningState::Idle | ListeningState::Error { .. }
        )
    {
        let _ = coordinator.stop_listening();
    }
    if profile_id == SILERO_VAD_PROFILE_ID {
        ctx.vad_handle.unload_silero();
    }

    match delete_installed_profile(&ctx.cache_dir, profile_id) {
        Ok(()) => {
            ctx.download_errors.remove(profile_id);
            push_model_statuses(ctx);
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

fn handle_offline_import(folder: &Path, ctx: &mut RuntimeContext) {
    let mut imported_names = Vec::new();
    let mut errors = Vec::new();

    for spec in default_catalog() {
        let Some(source_dir) = find_offline_source_dir(folder, spec) else {
            continue;
        };
        match import_offline_profile(spec, &source_dir, &ctx.cache_dir) {
            Ok(_) => {
                ctx.download_errors.remove(spec.id);
                imported_names.push(spec.display_name);
            }
            Err(err) => {
                warn!(profile_id = spec.id, error = %err, "offline model import failed");
                errors.push(format!("{}: {err}", spec.display_name));
            }
        }
    }

    push_model_statuses(ctx);

    if !imported_names.is_empty() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Info,
            "Offline Models Imported",
            format!("Imported: {}.", imported_names.join(", ")),
        );
    } else if !errors.is_empty() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Error,
            "Offline Import Failed",
            errors.join(" | "),
        );
    } else {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Warning,
            "No Matching Models Found",
            format!(
                "No complete Audex model files were found in {}.",
                folder.display()
            ),
        );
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

fn handle_rebuild_cache(ctx: &mut RuntimeContext, coordinator: &mut DesktopCoordinator) {
    for flag in ctx.active_downloads.values() {
        flag.store(true, Ordering::Release);
    }
    if !matches!(
        coordinator.state(),
        ListeningState::Idle | ListeningState::Error { .. }
    ) {
        let _ = coordinator.stop_listening();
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
                "Cleared local model cache. Download or import models in Settings -> Models."
                    .to_owned(),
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
    for flag in ctx.active_downloads.values() {
        flag.store(true, Ordering::Release);
    }
    if let Err(err) = coordinator.stop_listening() {
        warn!(error = %err, "error stopping listening coordinator during shutdown");
    }
    if let Some(mut cap) = capture.take() {
        cap.stop();
    }
    ctx.vad_handle.unload_silero();
    let _ = ctx.ui_handle.quit();
}

fn push_live_audio_levels(
    ui_handle: &UiHandle,
    capture: Option<&DualWasapiCapture>,
    recovery_status: &str,
) {
    let levels = capture.map_or_else(LiveAudioLevels::default, DualWasapiCapture::live_levels);
    let snapshot = AudioLevelsSnapshot {
        me_device_name: levels
            .me_device
            .unwrap_or_else(|| "Microphone Unavailable".to_owned()),
        me_dbfs: levels.me_dbfs,
        remote_device_name: levels
            .remote_device
            .unwrap_or_else(|| "System Playback Unavailable".to_owned()),
        remote_dbfs: levels.remote_dbfs,
        recovery_status: recovery_status.to_owned(),
    };
    let _ = ui_handle.update_audio_levels(snapshot);
}

fn push_model_statuses(ctx: &RuntimeContext) {
    let statuses =
        build_model_statuses(&ctx.cache_dir, &ctx.active_downloads, &ctx.download_errors);
    let _ = ctx.ui_handle.update_model_statuses(statuses);
}

fn build_model_statuses(
    cache_dir: &Path,
    active_downloads: &HashMap<String, Arc<AtomicBool>>,
    download_errors: &HashMap<String, String>,
) -> HashMap<String, ModelInstallStatus> {
    let mut map = HashMap::with_capacity(default_catalog().len());
    for spec in default_catalog() {
        let status = if active_downloads.contains_key(spec.id) {
            let total_bytes = spec
                .files
                .iter()
                .map(|f| f.size_bytes)
                .fold(0_u64, u64::saturating_add);
            ModelInstallStatus::Downloading {
                bytes_downloaded: 0,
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
    let tooltip = format_tray_tooltip(state, &coordinator.config().active_model_profile);
    let _ = ui_handle.update_tray_state(state, Some(mode), tooltip);
}

fn format_tray_tooltip(state: TrayState, active_profile_id: &str) -> String {
    let model_name =
        find_profile(active_profile_id).map_or(active_profile_id, |profile| profile.display_name);
    format!("Audex \u{2014} {state} ({model_name})")
}

fn send_notification(
    ui_handle: &UiHandle,
    level: NotificationLevel,
    title: impl Into<String>,
    body: impl Into<String>,
) {
    let _ = ui_handle.show_notification(TrayNotification {
        level,
        title: title.into(),
        body: body.into(),
    });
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
