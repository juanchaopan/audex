//! Thin desktop runtime wiring `audex-core`, `audex-audio`, `audex-inference`, and `audex-ui`.
//!
//! Contains zero domain business logic: all state machine transitions, VAD thresholds,
//! pre-speech buffering, filename summarization, and transcript formatting live in `audex-core`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use audex_audio::{DualWasapiCapture, LiveAudioLevels};
use audex_core::cache::rebuild_model_cache;
use audex_core::catalog::{
    ExecutionProvider, ModelKind, ModelProfileSpec, OVERLAP_SEPARATION_PROFILE_ID,
    REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID, default_catalog, find_profile,
    is_auto_download_allowed, required_profiles_for_mode,
};
use audex_core::config::{AppConfig, CONFIG_FILE_NAME, ListeningMode};
use audex_core::hardware::{
    CUDA_RUNTIME_ARCHIVES, CUDA_RUNTIME_MIN_NVIDIA_DRIVER, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES,
    CudaRuntimeState, HardwareProbeResult, validate_cuda_runtime_dir,
};
use audex_core::migrations::MigrationRunner;
use audex_core::pipeline::{
    AutoStartPolicy, ListeningState, SessionCoordinator, SessionPaths, append_auto_start_note,
    format_tray_tooltip, format_tray_tooltip_downloading_vad,
};
use audex_core::ports::{
    AudioDeviceEvent, AutostartManager, DualAudioFrame, InferenceBackend, NotificationLevel,
    PortError, TrayNotification, TrayState, VoiceActivityDetector,
};
use audex_inference::vad::RuntimeVad;
use audex_inference::{
    ChildWorkerBackend, CudaInstallProgress, CudaRuntimeError, CudaRuntimeInstaller, DownloadError,
    ModelDownloader, WorkerLaunchSpec, delete_cuda_runtime, delete_installed_profile,
    import_offline_profile, is_profile_installed, is_profile_spec_installed, probe_local_hardware,
};
use audex_ui::{
    AudioLevelsSnapshot, DesktopUiConfig, ModelInstallStatus, UiCommand, UiEvent, UiHandle,
    dbfs_to_meter_percent, open_folder_in_explorer, reveal_transcript_in_explorer_maximized,
    run_desktop_ui_loop,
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
const CUDA_PROGRESS_CAPACITY: usize = 32;
const CUDA_DONE_CAPACITY: usize = 4;
const RUNTIME_TICK_INTERVAL: Duration = Duration::from_millis(100);
const PROGRESS_PUSH_MIN_INTERVAL: Duration = Duration::from_millis(80);
const IDLE_RECOVERY_STATUS: &str = "Idle — audio capture starts when listening is enabled";
const ACTIVE_RECOVERY_STATUS: &str = "Hot-plug & Sleep/Wake Recovery Active";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaJobKind {
    Install,
    OfflineImport,
}

struct ActiveCudaInstall {
    id: u64,
    cancel: Arc<AtomicBool>,
    shutting_down: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    latest_state: Arc<Mutex<CudaRuntimeState>>,
}

impl Drop for ActiveCudaInstall {
    fn drop(&mut self) {
        self.shutting_down.store(true, Ordering::Release);
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct CudaProgressUpdate {
    job_id: u64,
    state: CudaRuntimeState,
}

struct CudaJobFinished {
    job_id: u64,
    kind: CudaJobKind,
    result: std::result::Result<(), CudaRuntimeError>,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartTrigger {
    Explicit,
    AutoWhenReady,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AutoStartOutcome {
    NotAttempted,
    Started { fallback_notice: Option<String> },
    Failed,
}

enum ReadinessFailure {
    MissingModels(Vec<&'static str>),
    VadInitFailed(String),
}

trait VadLoader {
    fn ensure_silero_loaded(&self) -> std::result::Result<bool, PortError>;
    fn unload_silero(&self);
}

impl VadLoader for RuntimeVad {
    fn ensure_silero_loaded(&self) -> std::result::Result<bool, PortError> {
        Self::ensure_silero_loaded(self)
    }

    fn unload_silero(&self) {
        Self::unload_silero(self);
    }
}

trait CaptureController {
    fn is_active(&self) -> bool;
    fn ensure_started(&mut self, start_instant: Instant) -> std::result::Result<(), String>;
    fn stop(&mut self);
    fn notify_power_event(&self, suspended: bool);
}

impl CaptureController for Option<DualWasapiCapture> {
    fn is_active(&self) -> bool {
        self.is_some()
    }

    fn ensure_started(&mut self, start_instant: Instant) -> std::result::Result<(), String> {
        if self.is_some() {
            return Ok(());
        }
        let cap =
            DualWasapiCapture::start_with_clock(start_instant).map_err(|err| err.to_string())?;
        *self = Some(cap);
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(mut cap) = self.take() {
            cap.stop();
        }
    }

    fn notify_power_event(&self, suspended: bool) {
        if let Some(cap) = self.as_ref() {
            cap.notify_power_event(suspended);
        }
    }
}

trait WorkerFallbackSource: InferenceBackend {
    fn take_fallback_notice(&mut self) -> Option<String>;
}

impl WorkerFallbackSource for ChildWorkerBackend {
    fn take_fallback_notice(&mut self) -> Option<String> {
        Self::take_fallback_notice(self)
    }
}

/// Thin adapter wrapping an [`InferenceBackend`] to resolve the effective execution provider via
/// [`HardwareProbeResult::effective_runtime_provider`] when starting `--inference-worker` without
/// mutating persisted `config.toml`.
struct HardwareAwareBackend<I> {
    inner: I,
    hardware: Arc<Mutex<HardwareProbeResult>>,
}

impl<I> HardwareAwareBackend<I> {
    const fn new(inner: I, hardware: Arc<Mutex<HardwareProbeResult>>) -> Self {
        Self { inner, hardware }
    }
}

impl<I> Deref for HardwareAwareBackend<I> {
    type Target = I;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<I> DerefMut for HardwareAwareBackend<I> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl<I: InferenceBackend> InferenceBackend for HardwareAwareBackend<I> {
    fn ensure_started(&mut self, config: &AppConfig) -> std::result::Result<(), PortError> {
        let effective_ep = self
            .hardware
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .effective_runtime_provider(config.execution_provider);
        if effective_ep == config.execution_provider {
            self.inner.ensure_started(config)
        } else {
            let mut effective_cfg = config.clone();
            effective_cfg.execution_provider = effective_ep;
            self.inner.ensure_started(&effective_cfg)
        }
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: audex_core::ports::VadFrameDecision,
    ) -> std::result::Result<Vec<audex_core::ports::UtteranceEvent>, PortError> {
        self.inner.process_frame(frame, vad)
    }

    fn flush_session(
        &mut self,
    ) -> std::result::Result<Vec<audex_core::ports::UtteranceEvent>, PortError> {
        self.inner.flush_session()
    }

    fn shutdown_worker(&mut self) -> std::result::Result<(), PortError> {
        self.inner.shutdown_worker()
    }

    fn is_worker_running(&self) -> bool {
        self.inner.is_worker_running()
    }
}

impl<I: WorkerFallbackSource> WorkerFallbackSource for HardwareAwareBackend<I> {
    fn take_fallback_notice(&mut self) -> Option<String> {
        self.inner.take_fallback_notice()
    }
}

trait HardwareProber {
    fn probe(&self, runtimes_dir: &Path) -> HardwareProbeResult;
}

struct LocalHardwareProber;

impl HardwareProber for LocalHardwareProber {
    fn probe(&self, runtimes_dir: &Path) -> HardwareProbeResult {
        probe_local_hardware(runtimes_dir)
    }
}

trait CudaRuntimeManager {
    fn start_install(&mut self, ctx: &mut RuntimeContext) -> std::result::Result<(), String>;
    fn start_offline_import(
        &mut self,
        source_dir: PathBuf,
        ctx: &mut RuntimeContext,
    ) -> std::result::Result<(), String>;
    fn delete(&mut self, runtimes_dir: &Path) -> std::result::Result<bool, CudaRuntimeError>;
}

struct ThreadedCudaRuntimeManager;

impl CudaRuntimeManager for ThreadedCudaRuntimeManager {
    fn start_install(&mut self, ctx: &mut RuntimeContext) -> std::result::Result<(), String> {
        start_threaded_cuda_runtime_job(CudaJobKind::Install, None, ctx)
    }

    fn start_offline_import(
        &mut self,
        source_dir: PathBuf,
        ctx: &mut RuntimeContext,
    ) -> std::result::Result<(), String> {
        start_threaded_cuda_runtime_job(CudaJobKind::OfflineImport, Some(source_dir), ctx)
    }

    fn delete(&mut self, runtimes_dir: &Path) -> std::result::Result<bool, CudaRuntimeError> {
        delete_cuda_runtime(runtimes_dir)
    }
}

trait ModelDownloadStarter {
    fn start_download(
        &mut self,
        spec: &'static ModelProfileSpec,
        ctx: &mut RuntimeContext,
    ) -> std::result::Result<(), String>;
}

struct ThreadedModelDownloadStarter;

impl ModelDownloadStarter for ThreadedModelDownloadStarter {
    fn start_download(
        &mut self,
        spec: &'static ModelProfileSpec,
        ctx: &mut RuntimeContext,
    ) -> std::result::Result<(), String> {
        start_threaded_model_download(spec, ctx)
    }
}

trait TranscriptOpener {
    fn reveal_transcript(&mut self, path: &Path) -> std::result::Result<(), String>;
}

struct Win32TranscriptOpener;

impl TranscriptOpener for Win32TranscriptOpener {
    fn reveal_transcript(&mut self, path: &Path) -> std::result::Result<(), String> {
        reveal_transcript_in_explorer_maximized(path).map_err(|err| err.to_string())
    }
}

struct RuntimeContext {
    config_path: PathBuf,
    cache_dir: PathBuf,
    runtimes_dir: PathBuf,
    user_documents_dir: PathBuf,
    ui_handle: UiHandle,
    auto_start: AutoStartPolicy,
    autostart: Option<WindowsAutostartManager>,
    downloader: ModelDownloader,
    next_job_id: u64,
    active_downloads: HashMap<String, ActiveDownload>,
    download_errors: HashMap<String, String>,
    dl_tx: Sender<DownloadFinished>,
    active_import: Option<ActiveOfflineImport>,
    import_tx: Sender<OfflineImportFinished>,
    hardware: HardwareProbeResult,
    shared_hardware: Arc<Mutex<HardwareProbeResult>>,
    active_cuda_install: Option<ActiveCudaInstall>,
    cuda_runtime_error: Option<String>,
    cuda_progress_tx: Sender<CudaProgressUpdate>,
    cuda_done_tx: Sender<CudaJobFinished>,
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

type RuntimeCoordinator<V, I> = SessionCoordinator<V, HardwareAwareBackend<I>, UiHandle, UiHandle>;

struct RuntimeController<
    V,
    I,
    C,
    D = ThreadedModelDownloadStarter,
    O = Win32TranscriptOpener,
    H = LocalHardwareProber,
    K = ThreadedCudaRuntimeManager,
> {
    ctx: RuntimeContext,
    vad_handle: V,
    coordinator: RuntimeCoordinator<V, I>,
    capture: C,
    download_starter: D,
    transcript_opener: O,
    hardware_prober: H,
    cuda_manager: K,
}

/// Launches the resident Windows tray desktop application (`CliAction::Run`).
pub fn run_desktop_runtime(config_dir: &Path, cache_dir: &Path, runtimes_dir: &Path) -> Result<()> {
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

    validate_cuda_runtime_dir(runtimes_dir)
        .map_err(|reason| anyhow::anyhow!("invalid runtimes directory: {reason}"))?;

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
        .context("failed to configure inference worker launch spec")?
        .with_runtimes_dir(runtimes_dir);

    let (ui_handle, ui_loop_rx, ui_event_tx, ui_event_rx) =
        UiHandle::create_channels(UI_CHANNEL_CAPACITY);

    let initial_tooltip = format_tray_tooltip(&ListeningState::Idle, &config);
    let ui_config = DesktopUiConfig {
        initial_config: config.clone(),
        default_output_dir,
        initial_tray_state: TrayState::Idle,
        initial_tooltip,
    };

    // Pre-populate Settings -> Models install statuses before opening the Win32 message loop
    // (zero network calls). Local GPU hardware probing runs once on the coordinator thread during
    // `start_on_launch` so the Win32 UI thread stays non-blocking.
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
    let runtimes_dir_owned = runtimes_dir.to_path_buf();
    let coordinator_thread = thread::Builder::new()
        .name("audex-coordinator".to_owned())
        .spawn(move || {
            run_coordinator_thread(
                config,
                config_path,
                cache_dir_owned,
                runtimes_dir_owned,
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
    runtimes_dir: PathBuf,
    user_documents_dir: PathBuf,
    session_paths: SessionPaths,
    worker_spec: WorkerLaunchSpec,
    autostart: Option<WindowsAutostartManager>,
    ui_handle: UiHandle,
    ui_event_rx: &Receiver<UiEvent>,
) {
    let vad = RuntimeVad::new(cache_dir.clone());
    let vad_handle = vad.clone();
    let initial_hardware = HardwareProbeResult::default();
    let shared_hardware = Arc::new(Mutex::new(initial_hardware.clone()));
    let backend = HardwareAwareBackend::new(
        ChildWorkerBackend::new(worker_spec),
        Arc::clone(&shared_hardware),
    );
    let coordinator = SessionCoordinator::new(
        config,
        session_paths,
        vad,
        backend,
        ui_handle.clone(),
        ui_handle.clone(),
    );

    let (dl_tx, dl_rx) = bounded::<DownloadFinished>(DOWNLOAD_EVENT_CAPACITY);
    let (import_tx, import_rx) = bounded::<OfflineImportFinished>(IMPORT_EVENT_CAPACITY);
    let (cuda_progress_tx, cuda_progress_rx) =
        bounded::<CudaProgressUpdate>(CUDA_PROGRESS_CAPACITY);
    let (cuda_done_tx, cuda_done_rx) = bounded::<CudaJobFinished>(CUDA_DONE_CAPACITY);
    let start_instant = Instant::now();
    let ctx = RuntimeContext {
        config_path,
        cache_dir,
        runtimes_dir,
        user_documents_dir,
        ui_handle,
        auto_start: AutoStartPolicy::new(),
        autostart,
        downloader: ModelDownloader::default(),
        next_job_id: 0,
        active_downloads: HashMap::new(),
        download_errors: HashMap::new(),
        dl_tx,
        active_import: None,
        import_tx,
        hardware: initial_hardware,
        shared_hardware,
        active_cuda_install: None,
        cuda_runtime_error: None,
        cuda_progress_tx,
        cuda_done_tx,
        start_instant,
        recovery_status: IDLE_RECOVERY_STATUS.to_owned(),
        last_audio_levels: None,
    };

    // WASAPI capture stays closed until listening actually starts (automatically on launch when
    // required models are ready, once models become ready, or via manual Start Listening).
    let mut controller = RuntimeController {
        ctx,
        vad_handle,
        coordinator,
        capture: None,
        download_starter: ThreadedModelDownloadStarter,
        transcript_opener: Win32TranscriptOpener,
        hardware_prober: LocalHardwareProber,
        cuda_manager: ThreadedCudaRuntimeManager,
    };
    controller.start_on_launch();

    let ticker = tick(RUNTIME_TICK_INTERVAL);
    let empty_frames: Receiver<DualAudioFrame> = never();
    let empty_events: Receiver<AudioDeviceEvent> = never();

    loop {
        let frames_rx = controller
            .capture
            .as_ref()
            .map_or(&empty_frames, DualWasapiCapture::frames_receiver)
            .clone();
        let events_rx = controller
            .capture
            .as_ref()
            .map_or(&empty_events, DualWasapiCapture::events_receiver)
            .clone();

        select! {
            recv(ui_event_rx) -> msg => {
                match msg {
                    Ok(UiEvent::ExitRequested) | Err(_) => {
                        controller.shutdown();
                        break;
                    }
                    Ok(event) => controller.handle_ui_event(event),
                }
            }
            recv(dl_rx) -> msg => {
                if let Ok(finished) = msg {
                    controller.handle_download_finished(finished);
                }
            }
            recv(import_rx) -> msg => {
                if let Ok(finished) = msg {
                    controller.handle_offline_import_finished(&finished);
                }
            }
            recv(cuda_progress_rx) -> msg => {
                if let Ok(update) = msg {
                    controller.handle_cuda_runtime_progress(update);
                }
            }
            recv(cuda_done_rx) -> msg => {
                if let Ok(finished) = msg {
                    controller.handle_cuda_runtime_finished(finished);
                }
            }
            recv(events_rx) -> msg => {
                match msg {
                    Ok(device_event) => controller.handle_audio_device_event(device_event),
                    Err(_) => controller.handle_audio_capture_disconnected("events"),
                }
            }
            recv(frames_rx) -> msg => {
                match msg {
                    Ok(frame) => controller.handle_audio_frame(frame),
                    Err(_) => controller.handle_audio_capture_disconnected("frames"),
                }
            }
            recv(ticker) -> _ => {
                controller.handle_tick();
                push_live_audio_levels(&mut controller.ctx, controller.capture.as_ref());
            }
        }
    }
}

impl<V, I, C, D, O, H, K> RuntimeController<V, I, C, D, O, H, K>
where
    V: VoiceActivityDetector + VadLoader,
    I: WorkerFallbackSource,
    C: CaptureController,
    D: ModelDownloadStarter,
    O: TranscriptOpener,
    H: HardwareProber,
    K: CudaRuntimeManager,
{
    fn start_on_launch(&mut self) {
        self.refresh_hardware_status();
        let _ = self.try_start_listening(StartTrigger::Explicit);
    }

    fn apply_hardware_status(&mut self, hardware: HardwareProbeResult) {
        *self
            .ctx
            .shared_hardware
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = hardware.clone();
        self.ctx.hardware = hardware.clone();
        if let Err(err) = self.ctx.ui_handle.update_hardware_status(hardware) {
            warn!(error = %err, "failed to push hardware status to Settings UI");
        }
    }

    fn refresh_hardware_status(&mut self) {
        let mut probed = self.hardware_prober.probe(&self.ctx.runtimes_dir);
        if let Some(active) = self.ctx.active_cuda_install.as_ref() {
            let live_state = active
                .latest_state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            probed.cuda_runtime = live_state;
        } else if probed.cuda_runtime.is_ready() {
            self.ctx.cuda_runtime_error = None;
        } else if let Some(err) = &self.ctx.cuda_runtime_error
            && matches!(probed.cuda_runtime, CudaRuntimeState::NotInstalled)
        {
            probed.cuda_runtime = CudaRuntimeState::Error(err.clone());
        }
        self.apply_hardware_status(probed);
    }
    fn stop_capture(&mut self) {
        self.capture.stop();
        if self.ctx.recovery_status == ACTIVE_RECOVERY_STATUS
            || self.ctx.recovery_status.contains("reconnected")
            || self.ctx.recovery_status.contains("switched")
        {
            IDLE_RECOVERY_STATUS.clone_into(&mut self.ctx.recovery_status);
        }
    }

    fn sync_tray_mode(&self) {
        let state = self.coordinator.state().tray_state();
        let mode = self.coordinator.config().listening_mode;
        let tooltip = if self.coordinator.state() == &ListeningState::Idle
            && mode == ListeningMode::VoiceActivated
            && !self.ctx.auto_start.is_manually_paused()
            && self
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID)
        {
            format_tray_tooltip_downloading_vad(self.coordinator.config())
        } else {
            self.coordinator.tooltip()
        };
        if let Err(err) = self
            .ctx
            .ui_handle
            .update_tray_state(state, Some(mode), tooltip)
        {
            warn!(error = %err, "failed to synchronize system tray state");
        }
    }

    fn report_worker_fallback(&mut self, reason: &str) {
        warn!(reason = %reason, "inference worker fell back from requested GPU provider");
        if let Err(err) = self.coordinator.report_worker_fallback(reason) {
            warn!(error = %err, "failed to forward worker fallback notification to tray");
        }
    }

    fn forward_worker_fallback(&mut self) {
        if let Some(reason) = self.coordinator.inference_mut().take_fallback_notice() {
            self.report_worker_fallback(&reason);
        }
    }

    fn sync_after_worker_reload(&mut self, was_active: bool) {
        self.forward_worker_fallback();
        if was_active && !self.coordinator.state().is_active() {
            self.stop_capture();
            self.ctx.auto_start.on_non_model_error();
            self.sync_tray_mode();
        }
    }

    fn handle_audio_frame(&mut self, frame: DualAudioFrame) {
        if let Err(err) = self.coordinator.on_audio_frame(frame) {
            warn!(error = %err, "coordinator failed while processing audio frame");
        }
        self.forward_worker_fallback();
        if !self.coordinator.state().is_active() && self.capture.is_active() {
            self.stop_capture();
            self.ctx.auto_start.on_non_model_error();
            self.sync_tray_mode();
        }
    }

    fn handle_tick(&mut self) {
        let elapsed_ms =
            u64::try_from(self.ctx.start_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
        if let Err(err) = self.coordinator.on_tick(elapsed_ms) {
            warn!(error = %err, "coordinator tick error");
        }
        if !self.coordinator.state().is_active() && self.capture.is_active() {
            self.stop_capture();
            self.ctx.auto_start.on_non_model_error();
        }
    }

    fn handle_audio_capture_disconnected(&mut self, channel_name: &str) {
        warn!(
            channel = channel_name,
            "WASAPI audio capture channel disconnected unexpectedly"
        );
        self.capture.stop();
        "Audio capture disconnected — toggle listening to retry."
            .clone_into(&mut self.ctx.recovery_status);

        let reason = "Windows audio capture stopped unexpectedly. Check your audio devices and toggle listening to retry.";
        if self.coordinator.state().is_active() {
            if let Err(err) = self
                .coordinator
                .report_error("Audio Capture Stopped", reason)
            {
                warn!(error = %err, "failed to report audio capture disconnect to coordinator");
            }
            self.ctx.auto_start.on_non_model_error();
            self.sync_tray_mode();
        } else {
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Warning,
                "Audio Capture Stopped",
                reason,
            );
        }
    }

    fn stop_listening_and_notify(&mut self) {
        if let Err(err) = self.coordinator.stop_listening() {
            warn!(error = %err, "failed to stop listening cleanly");
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Warning,
                "Stop Listening Warning",
                format!("Listening stopped with an error: {err}"),
            );
        }
        self.stop_capture();
        self.sync_tray_mode();
    }

    fn handle_audio_device_event(&mut self, event: AudioDeviceEvent) {
        match &event {
            AudioDeviceEvent::DeviceLost { source, reason } => {
                self.ctx.recovery_status =
                    format!("{source} device lost ({reason}) — reconnecting...");
            }
            AudioDeviceEvent::DeviceRecovered {
                source,
                device_name,
            } => {
                self.ctx.recovery_status = format!("{source} reconnected ({device_name})");
            }
            AudioDeviceEvent::DeviceChanged {
                source,
                device_name,
            } => {
                self.ctx.recovery_status = format!("{source} switched to {device_name}");
            }
            AudioDeviceEvent::SystemSuspended => {
                "Audio paused for Windows sleep".clone_into(&mut self.ctx.recovery_status);
            }
            AudioDeviceEvent::SystemResumed => {
                "Reconnecting audio devices after wake..."
                    .clone_into(&mut self.ctx.recovery_status);
            }
        }

        if let Err(err) = self.coordinator.on_audio_device_event(event) {
            warn!(error = %err, "failed to forward audio device event to tray");
        }
    }

    fn handle_ui_event(&mut self, event: UiEvent) {
        match event {
            UiEvent::OpenSettings => {
                push_model_statuses(&self.ctx);
                self.refresh_hardware_status();
                if let Err(err) = self.ctx.ui_handle.show_settings() {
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
                        self.coordinator
                            .config()
                            .resolve_output_dir(&self.ctx.user_documents_dir)
                    });
                if let Err(err) = fs::create_dir_all(&output_dir) {
                    warn!(error = %err, path = %output_dir.display(), "failed to create output folder");
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Warning,
                        "Output Folder Unavailable",
                        format!("Could not open {}: {err}", output_dir.display()),
                    );
                    return;
                }
                if let Err(err) = open_folder_in_explorer(&output_dir) {
                    warn!(error = %err, path = %output_dir.display(), "failed to open output folder in Explorer");
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Warning,
                        "Could Not Open Folder",
                        format!("Failed to open {}: {err}", output_dir.display()),
                    );
                }
            }
            UiEvent::OpenTranscriptFile(path) => {
                if let Err(err) = self.transcript_opener.reveal_transcript(&path) {
                    warn!(
                        error = %err,
                        path = %path.display(),
                        "failed to reveal saved transcript in Explorer"
                    );
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Warning,
                        "Unable to Open Transcript",
                        format!("Failed to open {}: {err}", path.display()),
                    );
                }
            }
            UiEvent::StartListening => self.handle_start_listening(),
            UiEvent::StopListening => self.handle_stop_listening(),
            UiEvent::SetMode(mode) => {
                let mut updated = self.coordinator.config().clone();
                if updated.listening_mode == mode {
                    return;
                }
                updated.listening_mode = mode;
                self.apply_and_persist_config(updated, false);
            }
            UiEvent::SaveConfig(mut new_cfg) => {
                // `Set Active` is the sole UI action that changes the active ASR profile; preserve
                // the live profile/tier so a Save queued before the UI drains
                // `UpdateActiveModelProfile` can never revert a just-activated model.
                let current = self.coordinator.config();
                current
                    .active_model_profile
                    .clone_into(&mut new_cfg.active_model_profile);
                new_cfg.model_tier = current.model_tier;
                // Clamp `execution_provider` against current local hardware readiness so a `Save`
                // racing with `DeleteCudaRuntime` can never persist unavailable `cuda`.
                new_cfg.execution_provider = self
                    .ctx
                    .hardware
                    .effective_runtime_provider(new_cfg.execution_provider);
                self.apply_and_persist_config(new_cfg, true);
            }
            UiEvent::DownloadModel(profile_id) => {
                self.handle_user_download_model(&profile_id);
            }
            UiEvent::CancelDownload(profile_id) => {
                if let Some(active) = self.ctx.active_downloads.get(&profile_id) {
                    active.cancel.store(true, Ordering::Release);
                }
            }
            UiEvent::DeleteModel(profile_id) => self.handle_delete_model(&profile_id),
            UiEvent::ImportOfflineFolder(folder) => start_offline_import(folder, &mut self.ctx),
            UiEvent::RebuildCache => self.handle_rebuild_cache(),
            UiEvent::SystemSuspended => self.capture.notify_power_event(true),
            UiEvent::SystemResumed => self.capture.notify_power_event(false),
            UiEvent::SetActiveModel(profile_id) => self.handle_set_active_model(profile_id),
            UiEvent::InstallCudaRuntime => {
                self.handle_start_cuda_runtime_job(CudaJobKind::Install, None);
            }
            UiEvent::CancelCudaRuntimeInstall => self.handle_cancel_cuda_runtime_install(),
            UiEvent::ImportCudaRuntimeOffline(source_dir) => {
                self.handle_start_cuda_runtime_job(CudaJobKind::OfflineImport, Some(source_dir));
            }
            UiEvent::DeleteCudaRuntime => self.handle_delete_cuda_runtime(),
            UiEvent::ExitRequested => {}
        }
    }

    fn handle_start_listening(&mut self) {
        self.ctx.auto_start.on_manual_start_attempt();
        if self.coordinator.state().is_active() {
            self.sync_tray_mode();
            return;
        }
        let _ = self.try_start_listening(StartTrigger::Explicit);
    }

    fn handle_stop_listening(&mut self) {
        self.ctx.auto_start.on_manual_stop();
        self.stop_listening_and_notify();
    }

    fn try_auto_start_if_ready(&mut self) -> AutoStartOutcome {
        if !self
            .ctx
            .auto_start
            .should_auto_start_when_models_ready(self.coordinator.state().is_active())
        {
            return AutoStartOutcome::NotAttempted;
        }
        self.try_start_listening(StartTrigger::AutoWhenReady)
    }

    fn start_model_download(&mut self, profile_id: &str, notify_if_unknown_or_busy: bool) -> bool {
        if self.ctx.active_downloads.contains_key(profile_id) {
            return true;
        }
        if self.ctx.active_import.is_some() {
            if notify_if_unknown_or_busy {
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Info,
                    "Offline Import In Progress",
                    "Wait for the current offline model import to finish before starting a download.",
                );
            }
            return false;
        }
        let Some(spec) = find_profile(profile_id) else {
            if notify_if_unknown_or_busy {
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Unknown Model",
                    format!("Unknown model profile '{profile_id}'."),
                );
            }
            return false;
        };

        self.ctx.download_errors.remove(spec.id);
        match self.download_starter.start_download(spec, &mut self.ctx) {
            Ok(()) => {
                push_model_statuses(&self.ctx);
                true
            }
            Err(msg) => {
                self.ctx
                    .download_errors
                    .insert(spec.id.to_owned(), msg.clone());
                push_model_statuses(&self.ctx);
                if notify_if_unknown_or_busy {
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Error,
                        "Model Download Failed",
                        msg,
                    );
                }
                false
            }
        }
    }

    fn handle_user_download_model(&mut self, profile_id: &str) {
        let started = self.start_model_download(profile_id, true);
        if started && profile_id == SILERO_VAD_PROFILE_ID {
            let mode = self.coordinator.config().listening_mode;
            if mode == ListeningMode::VoiceActivated
                && !self.ctx.auto_start.is_manually_paused()
                && matches!(self.coordinator.state(), ListeningState::Error { .. })
                && is_profile_installed(
                    &self.ctx.cache_dir,
                    &self.coordinator.config().active_model_profile,
                )
                && let Err(err) = self.coordinator.stop_listening()
            {
                warn!(
                    error = %err,
                    "failed to transition coordinator to Idle while retrying Silero VAD download"
                );
            }
            self.sync_tray_mode();
        }
    }

    fn try_start_listening(&mut self, trigger: StartTrigger) -> AutoStartOutcome {
        if let Err(failure) = self.check_model_readiness(self.coordinator.config()) {
            match failure {
                ReadinessFailure::MissingModels(missing) => {
                    if trigger == StartTrigger::AutoWhenReady {
                        if self.coordinator.config().listening_mode == ListeningMode::VoiceActivated
                            && missing.as_slice() == [SILERO_VAD_PROFILE_ID]
                            && self
                                .ctx
                                .active_downloads
                                .contains_key(SILERO_VAD_PROFILE_ID)
                            && matches!(self.coordinator.state(), ListeningState::Error { .. })
                        {
                            if let Err(err) = self.coordinator.stop_listening() {
                                warn!(
                                    error = %err,
                                    "failed to clear stale missing-model error while awaiting automatic Silero VAD download"
                                );
                            }
                            self.sync_tray_mode();
                        }
                        return AutoStartOutcome::NotAttempted;
                    }
                    self.stop_capture();
                    let waiting_on_auto_vad =
                        self.handle_missing_models_failure(missing, true, true);
                    self.sync_tray_mode();
                    return if waiting_on_auto_vad {
                        AutoStartOutcome::NotAttempted
                    } else {
                        AutoStartOutcome::Failed
                    };
                }
                ReadinessFailure::VadInitFailed(err) => {
                    self.stop_capture();
                    self.handle_vad_init_failure(&err, true);
                    self.sync_tray_mode();
                    return AutoStartOutcome::Failed;
                }
            }
        }

        if let Err(err) = self.capture.ensure_started(self.ctx.start_instant) {
            warn!(error = %err, "failed to start WASAPI dual-source capture");
            self.ctx.recovery_status = format!("Audio unavailable: {err}");
            let reason = format!(
                "Could not initialize Windows audio capture ({err}). Connect an audio device and toggle listening to retry."
            );
            if let Err(coord_err) = self
                .coordinator
                .report_error("Audio Hardware Unavailable", reason)
            {
                warn!(error = %coord_err, "failed to transition coordinator into audio error state");
            }
            self.ctx.auto_start.on_non_model_error();
            self.sync_tray_mode();
            return AutoStartOutcome::Failed;
        }
        ACTIVE_RECOVERY_STATUS.clone_into(&mut self.ctx.recovery_status);

        if let Err(err) = self.coordinator.start_listening(true) {
            warn!(error = %err, "failed to start listening");
        }
        let fallback_notice = self.coordinator.inference_mut().take_fallback_notice();
        if self.coordinator.state().is_active() {
            self.ctx.auto_start.on_listening_started();
            self.sync_tray_mode();
            if trigger == StartTrigger::Explicit {
                if let Some(reason) = fallback_notice {
                    self.report_worker_fallback(&reason);
                }
                return AutoStartOutcome::Started {
                    fallback_notice: None,
                };
            }
            return AutoStartOutcome::Started { fallback_notice };
        }

        self.stop_capture();
        self.ctx.auto_start.on_non_model_error();
        self.sync_tray_mode();
        AutoStartOutcome::Failed
    }

    fn check_model_readiness(
        &self,
        config: &AppConfig,
    ) -> std::result::Result<(), ReadinessFailure> {
        let required = required_profiles_for_mode(config);
        if required.is_empty() {
            return Err(ReadinessFailure::MissingModels(Vec::new()));
        }
        let missing: Vec<&'static str> = required
            .iter()
            .copied()
            .filter(|profile_id| !is_profile_installed(&self.ctx.cache_dir, profile_id))
            .collect();
        if !missing.is_empty() {
            return Err(ReadinessFailure::MissingModels(missing));
        }

        if required.contains(&SILERO_VAD_PROFILE_ID) {
            match self.vad_handle.ensure_silero_loaded() {
                Ok(true) => Ok(()),
                Ok(false) => Err(ReadinessFailure::MissingModels(vec![SILERO_VAD_PROFILE_ID])),
                Err(err) => {
                    warn!(error = %err, "failed to initialize Silero VAD runtime");
                    Err(ReadinessFailure::VadInitFailed(err.to_string()))
                }
            }
        } else {
            Ok(())
        }
    }

    fn handle_missing_models_failure(
        &mut self,
        missing: Vec<&'static str>,
        allow_auto_vad: bool,
        report_to_coordinator: bool,
    ) -> bool {
        let mode = self.coordinator.config().listening_mode;
        let vad_was_missing = missing.contains(&SILERO_VAD_PROFILE_ID);
        if allow_auto_vad
            && mode == ListeningMode::VoiceActivated
            && vad_was_missing
            && is_auto_download_allowed(SILERO_VAD_PROFILE_ID)
        {
            let _ = self.start_model_download(SILERO_VAD_PROFILE_ID, false);
        }

        let vad_downloading = mode == ListeningMode::VoiceActivated
            && vad_was_missing
            && self
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID);
        let unmet_missing: Vec<&str> = missing
            .into_iter()
            .filter(|&id| !(vad_downloading && id == SILERO_VAD_PROFILE_ID))
            .collect();

        if vad_downloading && unmet_missing.is_empty() {
            if self.coordinator.state() != &ListeningState::Idle
                && let Err(err) = self.coordinator.stop_listening()
            {
                warn!(
                    error = %err,
                    "failed to transition coordinator to Idle while awaiting automatic Silero VAD download"
                );
            }
            self.ctx.auto_start.on_missing_models_blocked();
            return true;
        }

        if report_to_coordinator
            && let Err(err) = self.coordinator.report_missing_models(&unmet_missing)
        {
            warn!(error = %err, "failed to report missing models when starting listening");
        }
        self.ctx.auto_start.on_missing_models_blocked();
        false
    }

    fn handle_vad_init_failure(&mut self, err: &str, report_to_coordinator: bool) {
        if report_to_coordinator
            && let Err(coord_err) = self
                .coordinator
                .report_error("VAD Initialization Failed", format_vad_init_error(err))
        {
            warn!(error = %coord_err, "failed to report VAD initialization failure to coordinator");
        }
        self.ctx.auto_start.on_non_model_error();
    }

    fn apply_config_update_or_notify(&mut self, new_cfg: AppConfig, context_log: &str) -> bool {
        if let Err(err) = self.coordinator.apply_config_update(new_cfg) {
            warn!(error = %err, "{context_log}");
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Error,
                "Configuration Update Error",
                format!("Could not apply updated settings: {err}"),
            );
            return false;
        }
        true
    }

    fn apply_live_config_to_coordinator(&mut self, new_cfg: &AppConfig) {
        let prev_mode = self.coordinator.config().listening_mode;
        let entering_auto_listen = prev_mode != ListeningMode::VoiceActivated
            && new_cfg.listening_mode == ListeningMode::VoiceActivated;

        if self.coordinator.state().is_active() {
            if let Err(failure) = self.check_model_readiness(new_cfg) {
                // Stop the running session/worker cleanly BEFORE updating the active profile so we
                // never spawn a doomed worker for an uninstalled model or missing Silero VAD.
                self.stop_listening_and_notify();
                let updated = self.apply_config_update_or_notify(
                    new_cfg.clone(),
                    "failed to store updated config while idle",
                );
                match failure {
                    ReadinessFailure::MissingModels(missing) => {
                        let allow_auto_vad = updated
                            && entering_auto_listen
                            && !self.ctx.auto_start.is_manually_paused();
                        let _ =
                            self.handle_missing_models_failure(missing, allow_auto_vad, updated);
                    }
                    ReadinessFailure::VadInitFailed(err) => {
                        self.handle_vad_init_failure(&err, updated);
                    }
                }
                return;
            }

            let _ = self.apply_config_update_or_notify(
                new_cfg.clone(),
                "failed to apply live config update",
            );
            self.sync_after_worker_reload(true);
        } else {
            if !self.apply_config_update_or_notify(
                new_cfg.clone(),
                "failed to apply live config update",
            ) {
                return;
            }
            if entering_auto_listen
                && !self.ctx.auto_start.is_manually_paused()
                && let Err(ReadinessFailure::MissingModels(missing)) =
                    self.check_model_readiness(self.coordinator.config())
                && missing.contains(&SILERO_VAD_PROFILE_ID)
            {
                let _ = self.handle_missing_models_failure(missing, true, true);
                return;
            }
            if let AutoStartOutcome::Started {
                fallback_notice: Some(reason),
            } = self.try_auto_start_if_ready()
            {
                self.report_worker_fallback(&reason);
            }
        }
    }

    fn apply_and_persist_config(&mut self, new_cfg: AppConfig, sync_autostart: bool) {
        if !validate_and_persist_config(&new_cfg, &self.ctx) {
            return;
        }

        if sync_autostart {
            if let Some(mgr) = self.ctx.autostart.as_mut() {
                if let Err(err) = mgr.set_enabled(new_cfg.launch_at_signin) {
                    warn!(error = %err, "failed to update HKCU Run autostart setting");
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Error,
                        "Sign-In Startup Error",
                        format!("Failed to update Windows sign-in startup setting: {err}"),
                    );
                }
            } else if new_cfg.launch_at_signin {
                warn!("launch_at_signin requested, but HKCU autostart manager is unavailable");
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Sign-In Startup Error",
                    "Failed to update Windows sign-in startup setting.".to_owned(),
                );
            }
        }

        self.apply_live_config_to_coordinator(&new_cfg);

        if let Err(err) = self.ctx.ui_handle.send(UiCommand::UpdateConfig(new_cfg)) {
            warn!(error = %err, "failed to sync updated configuration to Settings UI");
        }
        self.sync_tray_mode();
    }

    fn handle_set_active_model(&mut self, profile_id: String) {
        let spec = match find_profile(&profile_id) {
            Some(spec) if spec.kind == ModelKind::Asr => spec,
            Some(spec) => {
                send_notification(
                    &self.ctx.ui_handle,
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
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Cannot Set Active Model",
                    format!("Unknown speech recognition model profile '{profile_id}'."),
                );
                return;
            }
        };

        let is_downloading = self.ctx.active_downloads.contains_key(spec.id);
        if is_downloading || !is_profile_spec_installed(&self.ctx.cache_dir, spec) {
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
            send_notification(&self.ctx.ui_handle, NotificationLevel::Error, title, body);
            push_model_statuses(&self.ctx);
            return;
        }

        let mut updated = self.coordinator.config().clone();
        if let Err(err) = updated.set_active_model_profile(profile_id) {
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Error,
                "Cannot Set Active Model",
                err.to_string(),
            );
            return;
        }

        if !validate_and_persist_config(&updated, &self.ctx) {
            push_model_statuses(&self.ctx);
            return;
        }

        // Notify Settings UI immediately after persistence succeeds (before potentially blocking on
        // worker reload) so the active profile state stays synchronized.
        if let Err(err) = self
            .ctx
            .ui_handle
            .update_active_model_profile(&updated.active_model_profile)
        {
            warn!(error = %err, "failed to sync active model profile to Settings UI");
        }

        self.apply_live_config_to_coordinator(&updated);
        self.sync_tray_mode();
    }

    fn notify_acquisition_result(
        &mut self,
        outcome: AutoStartOutcome,
        level: NotificationLevel,
        title: &str,
        body: &str,
    ) {
        match outcome {
            AutoStartOutcome::NotAttempted => {
                send_notification(
                    &self.ctx.ui_handle,
                    level,
                    title,
                    append_auto_start_note(body, false),
                );
            }
            AutoStartOutcome::Started { fallback_notice } => {
                send_notification(
                    &self.ctx.ui_handle,
                    level,
                    title,
                    append_auto_start_note(body, true),
                );
                if let Some(reason) = fallback_notice {
                    self.report_worker_fallback(&reason);
                }
            }
            AutoStartOutcome::Failed => {
                // `try_start_listening` already emitted the authoritative Error notification
                // (audio hardware, VAD, or worker failure); do not overwrite it with a routine
                // completion balloon.
            }
        }
    }

    fn handle_download_finished(&mut self, finished: DownloadFinished) {
        let matches_active = self
            .ctx
            .active_downloads
            .get(&finished.profile_id)
            .is_some_and(|active| active.id == finished.download_id);
        if !matches_active {
            // Already cancelled and joined synchronously by delete/rebuild/shutdown.
            return;
        }

        if let Some(mut active) = self.ctx.active_downloads.remove(&finished.profile_id)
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
                self.ctx.download_errors.remove(&finished.profile_id);
                push_model_statuses(&self.ctx);
                let outcome = self.try_auto_start_if_ready();
                let body = format!("{display_name} is verified and ready to use.");
                self.notify_acquisition_result(
                    outcome,
                    NotificationLevel::Info,
                    "Model Download Complete",
                    &body,
                );
                self.sync_tray_mode();
            }
            Err(DownloadError::Cancelled) => {
                self.ctx.download_errors.remove(&finished.profile_id);
                push_model_statuses(&self.ctx);
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Info,
                    "Download Cancelled",
                    format!("Cancelled download for {display_name}."),
                );
                self.sync_tray_mode();
            }
            Err(err) => {
                let reason = err.to_string();
                let is_silero_vad = finished.profile_id == SILERO_VAD_PROFILE_ID;
                warn!(profile_id = %finished.profile_id, error = %reason, "model download failed");
                self.ctx
                    .download_errors
                    .insert(finished.profile_id, reason.clone());
                push_model_statuses(&self.ctx);

                let message = format!("{display_name}: {reason}");
                if is_silero_vad
                    && self.coordinator.config().listening_mode == ListeningMode::VoiceActivated
                    && !self.ctx.auto_start.is_manually_paused()
                    && !self.coordinator.state().is_active()
                {
                    if let Err(coord_err) = self
                        .coordinator
                        .report_error("Model Download Failed", message)
                    {
                        warn!(
                            error = %coord_err,
                            "failed to report Silero VAD download failure to coordinator"
                        );
                    }
                    self.ctx.auto_start.on_missing_models_blocked();
                    self.sync_tray_mode();
                } else {
                    send_notification(
                        &self.ctx.ui_handle,
                        NotificationLevel::Error,
                        "Model Download Failed",
                        message,
                    );
                }
            }
        }
    }

    fn handle_delete_model(&mut self, profile_id: &str) {
        cancel_and_join_download(&mut self.ctx, profile_id);
        join_active_import(&mut self.ctx);

        let is_active = self.coordinator.state().is_active();
        let deleting_active_asr = profile_id == self.coordinator.config().active_model_profile;
        let deleting_required_vad = profile_id == SILERO_VAD_PROFILE_ID
            && self.coordinator.config().listening_mode == ListeningMode::VoiceActivated;
        let deleting_addon = matches!(
            profile_id,
            REMOTE_DIARIZATION_PROFILE_ID | OVERLAP_SEPARATION_PROFILE_ID
        );

        if is_active && (deleting_active_asr || deleting_required_vad) {
            self.stop_listening_and_notify();
            self.ctx.auto_start.on_missing_models_blocked();
            let body = if deleting_required_vad {
                "Silero VAD was deleted while Auto-listen was active. Reinstall Silero VAD in Settings -> Models or switch to Always-on mode."
            } else {
                "The active speech recognition model was deleted. Select or install a model in Settings -> Models to resume listening."
            };
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Warning,
                "Listening Stopped",
                body,
            );
        }

        if profile_id == SILERO_VAD_PROFILE_ID {
            self.vad_handle.unload_silero();
        }

        match delete_installed_profile(&self.ctx.cache_dir, profile_id) {
            Ok(()) => {
                self.ctx.download_errors.remove(profile_id);
                push_model_statuses(&self.ctx);

                if deleting_addon && self.coordinator.inference_mut().is_worker_running() {
                    let was_active = self.coordinator.state().is_active();
                    if let Err(err) = self.coordinator.reload_worker() {
                        warn!(profile_id, error = %err, "failed to reload worker after deleting add-on pack");
                        send_notification(
                            &self.ctx.ui_handle,
                            NotificationLevel::Error,
                            "Worker Reload Failed",
                            format!("Deleted add-on pack, but restarting the worker failed: {err}"),
                        );
                    }
                    self.sync_after_worker_reload(was_active);
                }
            }
            Err(err) => {
                warn!(profile_id, error = %err, "failed to delete installed model");
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Delete Model Failed",
                    err.to_string(),
                );
            }
        }
    }

    fn handle_offline_import_finished(&mut self, finished: &OfflineImportFinished) {
        if self
            .ctx
            .active_import
            .as_ref()
            .is_some_and(|active| active.id == finished.import_id)
        {
            join_active_import(&mut self.ctx);
        }

        for profile_id in &finished.imported_profile_ids {
            self.ctx.download_errors.remove(*profile_id);
        }
        for (profile_id, err_msg) in &finished.failed_profiles {
            self.ctx
                .download_errors
                .insert((*profile_id).to_owned(), err_msg.clone());
        }

        push_model_statuses(&self.ctx);

        let outcome = if finished.imported_profile_ids.is_empty() {
            AutoStartOutcome::NotAttempted
        } else {
            self.try_auto_start_if_ready()
        };

        let (level, title, body) = format_offline_import_notification(
            &finished.folder,
            &finished.imported_names,
            &finished.failed_profiles,
        );
        if matches!(outcome, AutoStartOutcome::Failed) && !finished.failed_profiles.is_empty() {
            warn!(
                failed_count = finished.failed_profiles.len(),
                summary = %body,
                "offline import completed with profile failures alongside auto-start error"
            );
        }
        self.notify_acquisition_result(outcome, level, title, &body);
        self.sync_tray_mode();
    }

    fn handle_start_cuda_runtime_job(&mut self, kind: CudaJobKind, offline_dir: Option<PathBuf>) {
        if self.ctx.active_cuda_install.is_some() {
            return;
        }

        self.refresh_hardware_status();
        if !self.ctx.hardware.has_nvidia_gpu {
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Warning,
                "CUDA Runtime Unavailable",
                "An NVIDIA GPU is required to install the isolated CUDA runtime pack.",
            );
            return;
        }
        if !self.ctx.hardware.has_nvidia_driver {
            send_notification(
                &self.ctx.ui_handle,
                NotificationLevel::Warning,
                "NVIDIA Driver Required",
                format!(
                    "NVIDIA driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER} (nvcuda.dll) is required before installing the CUDA runtime pack."
                ),
            );
            return;
        }
        if self.ctx.hardware.cuda_runtime.is_ready() {
            return;
        }

        self.ctx.cuda_runtime_error = None;
        let start_result = match kind {
            CudaJobKind::Install => self.cuda_manager.start_install(&mut self.ctx),
            CudaJobKind::OfflineImport => {
                let Some(dir) = offline_dir else {
                    return;
                };
                self.cuda_manager.start_offline_import(dir, &mut self.ctx)
            }
        };

        match start_result {
            Ok(()) => {
                if let Some(active) = self.ctx.active_cuda_install.as_ref() {
                    let live_state = active
                        .latest_state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    let mut updated = self.ctx.hardware.clone();
                    updated.cuda_runtime = live_state;
                    self.apply_hardware_status(updated);
                }
            }
            Err(msg) => {
                self.ctx.cuda_runtime_error = Some(msg.clone());
                let mut updated = self.ctx.hardware.clone();
                updated.cuda_runtime = CudaRuntimeState::Error(msg.clone());
                self.apply_hardware_status(updated);
                let title = match kind {
                    CudaJobKind::Install => "CUDA Runtime Install Failed",
                    CudaJobKind::OfflineImport => "CUDA Runtime Import Failed",
                };
                send_notification(&self.ctx.ui_handle, NotificationLevel::Error, title, msg);
            }
        }
    }

    fn handle_cancel_cuda_runtime_install(&mut self) {
        if let Some(active) = self.ctx.active_cuda_install.as_ref() {
            active.cancel.store(true, Ordering::Release);
        }
    }

    fn handle_cuda_runtime_progress(&mut self, update: CudaProgressUpdate) {
        let Some(active) = self.ctx.active_cuda_install.as_ref() else {
            return;
        };
        if active.id != update.job_id {
            return;
        }
        *active
            .latest_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = update.state.clone();
        let mut updated = self.ctx.hardware.clone();
        updated.cuda_runtime = update.state;
        self.apply_hardware_status(updated);
    }

    fn handle_cuda_runtime_finished(&mut self, finished: CudaJobFinished) {
        let CudaJobFinished {
            job_id,
            kind,
            result,
        } = finished;
        let matches_active = self
            .ctx
            .active_cuda_install
            .as_ref()
            .is_some_and(|active| active.id == job_id);
        if !matches_active {
            return;
        }
        if let Some(mut active) = self.ctx.active_cuda_install.take()
            && let Some(handle) = active.handle.take()
            && let Err(payload) = handle.join()
        {
            warn!(?kind, "CUDA runtime worker thread panicked: {payload:?}");
        }

        match result {
            Ok(()) => {
                self.ctx.cuda_runtime_error = None;
                self.refresh_hardware_status();
                self.coordinator.reset_fallback_notification_dedup();
                let body = match kind {
                    CudaJobKind::Install => {
                        "Isolated CUDA runtime pack (ORT 1.24.4 + CUDA 12.8 / cuDNN 9) is verified and ready."
                    }
                    CudaJobKind::OfflineImport => {
                        "Imported and verified the isolated CUDA runtime pack from offline folder."
                    }
                };
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Info,
                    "CUDA Runtime Installed",
                    body,
                );

                let configured_ep = self.coordinator.config().execution_provider;
                if matches!(
                    configured_ep,
                    ExecutionProvider::Auto | ExecutionProvider::Cuda
                ) && self.coordinator.inference_mut().is_worker_running()
                {
                    let was_active = self.coordinator.state().is_active();
                    if let Err(err) = self.coordinator.reload_worker() {
                        warn!(
                            error = %err,
                            "failed to reload inference worker onto isolated CUDA runtime"
                        );
                        send_notification(
                            &self.ctx.ui_handle,
                            NotificationLevel::Warning,
                            "Worker Reload Failed",
                            format!(
                                "CUDA runtime installed, but restarting the inference worker failed: {err}"
                            ),
                        );
                    }
                    self.sync_after_worker_reload(was_active);
                }
            }
            Err(CudaRuntimeError::Cancelled) => {
                self.ctx.cuda_runtime_error = None;
                self.refresh_hardware_status();
            }
            Err(err) => {
                let msg = err.to_string();
                warn!(?kind, error = %msg, "CUDA runtime pack acquisition failed");
                self.ctx.cuda_runtime_error = Some(msg.clone());
                let mut probed = self.hardware_prober.probe(&self.ctx.runtimes_dir);
                probed.cuda_runtime = CudaRuntimeState::Error(msg.clone());
                self.apply_hardware_status(probed);
                let title = match kind {
                    CudaJobKind::Install => "CUDA Runtime Install Failed",
                    CudaJobKind::OfflineImport => "CUDA Runtime Import Failed",
                };
                send_notification(&self.ctx.ui_handle, NotificationLevel::Error, title, msg);
            }
        }
    }

    fn handle_delete_cuda_runtime(&mut self) {
        if self.ctx.active_cuda_install.is_some() {
            return;
        }

        // CRITICAL Windows concurrency rule: flush any active utterance and shut down any
        // running `--inference-worker` FIRST so Windows releases all CUDA DLL file locks and
        // GPU VRAM returns to 0 MB before removing `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
        let was_active = self.coordinator.state().is_active();
        let worker_was_running = self.coordinator.inference_mut().is_worker_running();
        if let Err(err) = self.coordinator.suspend_worker() {
            warn!(
                error = %err,
                "error flushing or shutting down inference worker before deleting CUDA runtime"
            );
        }

        match self.cuda_manager.delete(&self.ctx.runtimes_dir) {
            Ok(_) => {
                self.ctx.cuda_runtime_error = None;
                self.refresh_hardware_status();
                self.coordinator.reset_fallback_notification_dedup();
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Info,
                    "CUDA Runtime Removed",
                    "Deleted the isolated CUDA runtime pack. Audex continues using bundled DirectML and CPU.",
                );

                if let Err(err) = self.coordinator.resume_worker_if_active() {
                    warn!(
                        error = %err,
                        "failed to respawn inference worker after deleting CUDA runtime"
                    );
                }
                self.sync_after_worker_reload(was_active);
            }
            Err(err) => {
                let msg = err.to_string();
                warn!(error = %msg, "failed to delete isolated CUDA runtime pack");
                self.ctx.cuda_runtime_error = Some(msg.clone());
                let mut probed = self.hardware_prober.probe(&self.ctx.runtimes_dir);
                if !probed.cuda_runtime.is_ready() {
                    probed.cuda_runtime = CudaRuntimeState::Error(msg.clone());
                }
                self.apply_hardware_status(probed);
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Delete CUDA Runtime Failed",
                    msg,
                );
                if worker_was_running {
                    let _ = self.coordinator.resume_worker_if_active();
                    self.sync_after_worker_reload(was_active);
                }
            }
        }
    }

    fn handle_rebuild_cache(&mut self) {
        cancel_and_join_all_downloads(&mut self.ctx);
        join_active_import(&mut self.ctx);

        if self.coordinator.state().is_active() {
            self.stop_listening_and_notify();
            self.ctx.auto_start.on_missing_models_blocked();
        }
        self.vad_handle.unload_silero();

        // Rebuild Cache clears ONLY `cache_dir` (`%LOCALAPPDATA%\Audex\models\`) and leaves
        // `runtimes_dir` (`%LOCALAPPDATA%\Audex\runtimes\`) untouched.
        match rebuild_model_cache(&self.ctx.cache_dir) {
            Ok(_) => {
                self.ctx.download_errors.clear();
                push_model_statuses(&self.ctx);
                self.refresh_hardware_status();
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Info,
                    "Model Cache Rebuilt",
                    "Cleared local model cache. Download or import models in Settings -> Models.",
                );
            }
            Err(err) => {
                warn!(error = %err, "failed to rebuild model cache");
                send_notification(
                    &self.ctx.ui_handle,
                    NotificationLevel::Error,
                    "Cache Rebuild Failed",
                    err.to_string(),
                );
            }
        }
        self.sync_tray_mode();
    }

    fn shutdown(&mut self) {
        cancel_and_join_cuda_install(&mut self.ctx);
        cancel_and_join_all_downloads(&mut self.ctx);
        join_active_import(&mut self.ctx);

        if let Err(err) = self.coordinator.stop_listening() {
            warn!(error = %err, "error stopping listening coordinator during shutdown");
        }
        self.capture.stop();
        self.vad_handle.unload_silero();
        if let Err(err) = self.ctx.ui_handle.quit() {
            warn!(error = %err, "failed to send quit command to UI loop during shutdown");
        }
    }
}

fn format_vad_init_error(err: &str) -> String {
    format!(
        "Could not load Silero VAD ({err}). Ensure onnxruntime.dll and Silero VAD are installed."
    )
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

fn start_threaded_model_download(
    spec: &'static ModelProfileSpec,
    ctx: &mut RuntimeContext,
) -> std::result::Result<(), String> {
    let profile_id = spec.id.to_owned();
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
            Ok(())
        }
        Err(err) => Err(format!("Could not start download thread: {err}")),
    }
}

fn cancel_and_join_cuda_install(ctx: &mut RuntimeContext) {
    if let Some(mut active) = ctx.active_cuda_install.take() {
        active.shutting_down.store(true, Ordering::Release);
        active.cancel.store(true, Ordering::Release);
        if let Some(handle) = active.handle.take()
            && let Err(payload) = handle.join()
        {
            warn!("CUDA runtime install thread panicked while cancelling: {payload:?}");
        }
    }
}

fn initial_cuda_installing_state(kind: CudaJobKind) -> CudaRuntimeState {
    match kind {
        CudaJobKind::Install => CudaRuntimeState::Installing {
            stage: "Preparing CUDA runtime pack download...".to_owned(),
            archive_index: 1,
            archive_count: CUDA_RUNTIME_ARCHIVES.len(),
            bytes_downloaded: 0,
            total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
        },
        CudaJobKind::OfflineImport => CudaRuntimeState::Installing {
            stage: "Inspecting offline CUDA runtime folder...".to_owned(),
            archive_index: 1,
            archive_count: CUDA_RUNTIME_ARCHIVES.len(),
            bytes_downloaded: 0,
            total_bytes: None,
        },
    }
}

fn start_threaded_cuda_runtime_job(
    kind: CudaJobKind,
    offline_dir: Option<PathBuf>,
    ctx: &mut RuntimeContext,
) -> std::result::Result<(), String> {
    let job_id = ctx.alloc_job_id();
    let cancel = Arc::new(AtomicBool::new(false));
    let shutting_down = Arc::new(AtomicBool::new(false));
    let initial_state = initial_cuda_installing_state(kind);
    let latest_state = Arc::new(Mutex::new(initial_state));

    let downloader = ctx.downloader.clone();
    let runtimes_dir = ctx.runtimes_dir.clone();
    let cuda_progress_tx = ctx.cuda_progress_tx.clone();
    let cuda_done_tx = ctx.cuda_done_tx.clone();
    let cancel_thread = Arc::clone(&cancel);
    let shutting_down_thread = Arc::clone(&shutting_down);
    let latest_state_thread = Arc::clone(&latest_state);
    let thread_name = match kind {
        CudaJobKind::Install => "audex-cuda-install",
        CudaJobKind::OfflineImport => "audex-cuda-import",
    };

    let spawn_res = thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || {
            let mut last_push = Instant::now()
                .checked_sub(PROGRESS_PUSH_MIN_INTERVAL)
                .unwrap_or_else(Instant::now);
            let mut last_stage = String::new();
            let mut last_archive_index = 0_usize;

            let mut on_progress = |progress: CudaInstallProgress| {
                let state = CudaRuntimeState::Installing {
                    stage: progress.stage.clone(),
                    archive_index: progress.archive_index,
                    archive_count: progress.archive_count,
                    bytes_downloaded: progress.bytes_downloaded,
                    total_bytes: progress.total_bytes,
                };
                *latest_state_thread
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = state.clone();

                let stage_changed =
                    progress.stage != last_stage || progress.archive_index != last_archive_index;
                let is_complete = progress
                    .total_bytes
                    .is_some_and(|total| progress.bytes_downloaded >= total);
                if stage_changed || is_complete || last_push.elapsed() >= PROGRESS_PUSH_MIN_INTERVAL
                {
                    last_push = Instant::now();
                    last_stage = progress.stage;
                    last_archive_index = progress.archive_index;
                    let _ = cuda_progress_tx.try_send(CudaProgressUpdate { job_id, state });
                }
            };

            let installer = CudaRuntimeInstaller::with_downloader(downloader);
            let result = match kind {
                CudaJobKind::Install => installer
                    .install(&runtimes_dir, &cancel_thread, &mut on_progress)
                    .map(|_| ()),
                CudaJobKind::OfflineImport => {
                    let source_dir = offline_dir.unwrap_or_default();
                    installer
                        .import_offline_folder(
                            &source_dir,
                            &runtimes_dir,
                            &cancel_thread,
                            &mut on_progress,
                        )
                        .map(|_| ())
                }
            };

            if !shutting_down_thread.load(Ordering::Acquire)
                && let Err(err) = cuda_done_tx.try_send(CudaJobFinished {
                    job_id,
                    kind,
                    result,
                })
            {
                warn!(error = %err, "failed to report CUDA runtime job completion to coordinator");
            }
        });

    match spawn_res {
        Ok(handle) => {
            ctx.active_cuda_install = Some(ActiveCudaInstall {
                id: job_id,
                cancel,
                shutting_down,
                handle: Some(handle),
                latest_state,
            });
            Ok(())
        }
        Err(err) => Err(format!("Could not start CUDA runtime worker thread: {err}")),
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

fn start_offline_import(folder: PathBuf, ctx: &mut RuntimeContext) {
    start_offline_import_with(folder, ctx, |spec, source_dir, cache_dir| {
        import_offline_profile(spec, source_dir, cache_dir).map(|_| ())
    });
}

fn start_offline_import_with<F>(folder: PathBuf, ctx: &mut RuntimeContext, import_fn: F)
where
    F: Fn(&'static ModelProfileSpec, &Path, &Path) -> std::result::Result<(), DownloadError>
        + Send
        + 'static,
{
    if ctx.active_import.is_some() {
        send_notification(
            &ctx.ui_handle,
            NotificationLevel::Info,
            "Offline Import In Progress",
            "Wait for the current offline model import to finish before starting another.",
        );
        return;
    }

    if ctx.active_downloads.contains_key(SILERO_VAD_PROFILE_ID)
        && find_profile(SILERO_VAD_PROFILE_ID)
            .is_some_and(|vad_spec| find_offline_source_dir(&folder, vad_spec).is_some())
    {
        cancel_and_join_download(ctx, SILERO_VAD_PROFILE_ID);
        push_model_statuses(ctx);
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
                match import_fn(spec, &source_dir, &cache_dir) {
                    Ok(()) => {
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

fn push_live_audio_levels(ctx: &mut RuntimeContext, capture: Option<&DualWasapiCapture>) {
    let levels = capture.map_or_else(LiveAudioLevels::default, DualWasapiCapture::live_levels);
    push_live_audio_levels_from_levels(ctx, capture.is_some(), levels);
}

fn sanitize_display_dbfs(dbfs: f32) -> f32 {
    if dbfs.is_finite() {
        dbfs.clamp(-96.0, 0.0)
    } else {
        -96.0
    }
}

#[allow(clippy::cast_possible_truncation)]
fn display_dbfs_key(dbfs: f32) -> (i32, i32) {
    let clean = sanitize_display_dbfs(dbfs);
    let rounded_db = clean.round_ties_even() as i32;
    (rounded_db, dbfs_to_meter_percent(clean))
}

fn push_live_audio_levels_from_levels(
    ctx: &mut RuntimeContext,
    capture_active: bool,
    levels: LiveAudioLevels,
) {
    let (mic_fallback, system_fallback) = if capture_active {
        ("Microphone Unavailable", "System Playback Unavailable")
    } else {
        ("Microphone (Idle)", "System Playback (Idle)")
    };
    let mic_dbfs = sanitize_display_dbfs(levels.mic_dbfs);
    let system_dbfs = sanitize_display_dbfs(levels.system_dbfs);
    let mic_device_name = levels.mic_device.as_deref().unwrap_or(mic_fallback);
    let system_device_name = levels.system_device.as_deref().unwrap_or(system_fallback);

    if ctx.last_audio_levels.as_ref().is_some_and(|prev| {
        prev.mic_device_name == mic_device_name
            && prev.system_device_name == system_device_name
            && prev.recovery_status == ctx.recovery_status
            && display_dbfs_key(prev.mic_dbfs) == display_dbfs_key(mic_dbfs)
            && display_dbfs_key(prev.system_dbfs) == display_dbfs_key(system_dbfs)
    }) {
        return;
    }

    let snapshot = AudioLevelsSnapshot {
        mic_device_name: levels.mic_device.unwrap_or_else(|| mic_fallback.to_owned()),
        mic_dbfs,
        system_device_name: levels
            .system_device
            .unwrap_or_else(|| system_fallback.to_owned()),
        system_dbfs,
        recovery_status: ctx.recovery_status.clone(),
    };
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

fn send_notification(
    ui_handle: &UiHandle,
    level: NotificationLevel,
    title: impl Into<String>,
    body: impl Into<String>,
) {
    if let Err(err) = ui_handle.show_notification(TrayNotification::new(level, title, body)) {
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
    use audex_core::hardware::{
        CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, GpuAdapterInfo, GpuVendor,
    };
    use audex_core::pipeline::AUTO_START_LISTENING_NOTE;
    use audex_core::ports::UtteranceEvent;

    use super::*;

    struct TestRuntimeHarness<
        V,
        I,
        C,
        D = ThreadedModelDownloadStarter,
        O = Win32TranscriptOpener,
        H = LocalHardwareProber,
        K = ThreadedCudaRuntimeManager,
    > {
        temp: tempfile::TempDir,
        controller: RuntimeController<V, I, C, D, O, H, K>,
        loop_rx: audex_ui::UiLoopReceiver,
        _dl_rx: Receiver<DownloadFinished>,
        import_rx: Receiver<OfflineImportFinished>,
        cuda_progress_rx: Receiver<CudaProgressUpdate>,
        cuda_done_rx: Receiver<CudaJobFinished>,
    }

    impl
        TestRuntimeHarness<
            RuntimeVad,
            ChildWorkerBackend,
            Option<DualWasapiCapture>,
            ThreadedModelDownloadStarter,
            Win32TranscriptOpener,
            LocalHardwareProber,
            ThreadedCudaRuntimeManager,
        >
    {
        fn new(initial_config: AppConfig) -> Self {
            Self::with_adapters(initial_config, |cache_dir, runtimes_dir| {
                let vad = RuntimeVad::new(cache_dir.to_path_buf());
                let worker_spec = WorkerLaunchSpec::current_exe(cache_dir)
                    .expect("worker spec")
                    .with_runtimes_dir(runtimes_dir);
                let backend = ChildWorkerBackend::new(worker_spec);
                (
                    vad,
                    backend,
                    None,
                    ThreadedModelDownloadStarter,
                    Win32TranscriptOpener,
                    LocalHardwareProber,
                    ThreadedCudaRuntimeManager,
                )
            })
        }
    }

    impl
        TestRuntimeHarness<
            FakeVad,
            FakeInferenceBackend,
            FakeCapture,
            FakeDownloadStarter,
            FakeTranscriptOpener,
            FakeHardwareProber,
            FakeCudaRuntimeManager,
        >
    {
        fn with_fakes(initial_config: AppConfig) -> Self {
            Self::with_fakes_and_hardware(
                initial_config,
                FakeHardwareProber::nvidia_not_installed(),
            )
        }

        fn with_fakes_and_hardware(initial_config: AppConfig, prober: FakeHardwareProber) -> Self {
            Self::with_adapters(initial_config, |_, _| {
                (
                    FakeVad::new(),
                    FakeInferenceBackend::default(),
                    FakeCapture::default(),
                    FakeDownloadStarter::default(),
                    FakeTranscriptOpener::default(),
                    prober,
                    FakeCudaRuntimeManager::default(),
                )
            })
        }
    }

    impl<V, I, C, D, O, H, K> TestRuntimeHarness<V, I, C, D, O, H, K>
    where
        V: VoiceActivityDetector + VadLoader + Clone,
        I: WorkerFallbackSource,
        C: CaptureController,
        D: ModelDownloadStarter,
        O: TranscriptOpener,
        H: HardwareProber,
        K: CudaRuntimeManager,
    {
        fn with_adapters(
            initial_config: AppConfig,
            build_adapters: impl FnOnce(&Path, &Path) -> (V, I, C, D, O, H, K),
        ) -> Self {
            let temp = tempfile::tempdir().expect("tempdir");
            let config_dir = temp.path().join("config");
            let cache_dir = temp.path().join("cache");
            let runtimes_dir = temp.path().join("runtimes");
            let user_documents_dir = temp.path().join("Documents");
            fs::create_dir_all(&config_dir).expect("create config dir");
            fs::create_dir_all(&cache_dir).expect("create cache dir");
            fs::create_dir_all(&runtimes_dir).expect("create runtimes dir");

            let config_path = config_dir.join(CONFIG_FILE_NAME);
            initial_config
                .save_to_file(&config_path)
                .expect("write initial config.toml");

            let (ui_handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(64);
            let (dl_tx, dl_rx) = bounded(8);
            let (import_tx, import_rx) = bounded(8);
            let (cuda_progress_tx, cuda_progress_rx) = bounded(CUDA_PROGRESS_CAPACITY);
            let (cuda_done_tx, cuda_done_rx) = bounded(CUDA_DONE_CAPACITY);
            let (
                vad,
                backend,
                capture,
                download_starter,
                transcript_opener,
                hardware_prober,
                cuda_manager,
            ) = build_adapters(&cache_dir, &runtimes_dir);
            let initial_hardware = hardware_prober.probe(&runtimes_dir);
            let shared_hardware = Arc::new(Mutex::new(initial_hardware.clone()));
            let vad_handle = vad.clone();
            let session_paths =
                SessionPaths::from_app_dirs(user_documents_dir.clone(), &config_dir);
            let coordinator = SessionCoordinator::new(
                initial_config,
                session_paths,
                vad,
                HardwareAwareBackend::new(backend, Arc::clone(&shared_hardware)),
                ui_handle.clone(),
                ui_handle.clone(),
            );

            let ctx = RuntimeContext {
                config_path,
                cache_dir,
                runtimes_dir,
                user_documents_dir,
                ui_handle,
                auto_start: AutoStartPolicy::new(),
                autostart: None,
                downloader: ModelDownloader::default(),
                next_job_id: 0,
                active_downloads: HashMap::new(),
                download_errors: HashMap::new(),
                dl_tx,
                active_import: None,
                import_tx,
                hardware: initial_hardware,
                shared_hardware,
                active_cuda_install: None,
                cuda_runtime_error: None,
                cuda_progress_tx,
                cuda_done_tx,
                start_instant: Instant::now(),
                recovery_status: IDLE_RECOVERY_STATUS.to_owned(),
                last_audio_levels: None,
            };

            Self {
                temp,
                controller: RuntimeController {
                    ctx,
                    vad_handle,
                    coordinator,
                    capture,
                    download_starter,
                    transcript_opener,
                    hardware_prober,
                    cuda_manager,
                },
                loop_rx,
                _dl_rx: dl_rx,
                import_rx,
                cuda_progress_rx,
                cuda_done_rx,
            }
        }

        fn install_profile(&self, profile_id: &str) {
            install_stub_profile(&self.controller.ctx.cache_dir, profile_id);
        }

        fn drain_commands(&self) -> Vec<UiCommand> {
            let mut commands = Vec::new();
            while let Ok(cmd) = self.loop_rx.try_recv_command() {
                commands.push(cmd);
            }
            commands
        }

        fn run_startup(&mut self) -> Vec<UiCommand> {
            self.controller.start_on_launch();
            self.drain_commands()
        }

        fn send_event(&mut self, event: UiEvent) -> Vec<UiCommand> {
            self.controller.handle_ui_event(event);
            self.drain_commands()
        }

        fn push_cuda_progress(&mut self, state: CudaRuntimeState) -> Vec<UiCommand> {
            let job_id = self
                .controller
                .ctx
                .active_cuda_install
                .as_ref()
                .expect("expected active CUDA install")
                .id;
            self.controller
                .handle_cuda_runtime_progress(CudaProgressUpdate { job_id, state });
            self.drain_commands()
        }

        fn finish_cuda_job(
            &mut self,
            kind: CudaJobKind,
            result: std::result::Result<(), CudaRuntimeError>,
        ) -> Vec<UiCommand> {
            let job_id = self
                .controller
                .ctx
                .active_cuda_install
                .as_ref()
                .expect("expected active CUDA install")
                .id;
            self.controller
                .handle_cuda_runtime_finished(CudaJobFinished {
                    job_id,
                    kind,
                    result,
                });
            self.drain_commands()
        }

        fn send_set_active(&mut self, profile_id: &str) -> Vec<UiCommand> {
            self.send_event(UiEvent::SetActiveModel(profile_id.to_owned()))
        }

        fn complete_download(&mut self, profile_id: &str) -> Vec<UiCommand> {
            let download_id =
                if let Some(active) = self.controller.ctx.active_downloads.get(profile_id) {
                    active.id
                } else {
                    let id = self.controller.ctx.alloc_job_id();
                    let total_bytes =
                        find_profile(profile_id).map_or(1, ModelProfileSpec::total_size_bytes);
                    self.controller.ctx.active_downloads.insert(
                        profile_id.to_owned(),
                        ActiveDownload {
                            id,
                            cancel: Arc::new(AtomicBool::new(false)),
                            handle: None,
                            bytes_downloaded: Arc::new(AtomicU64::new(total_bytes)),
                            total_bytes: Arc::new(AtomicU64::new(total_bytes)),
                        },
                    );
                    id
                };
            self.install_profile(profile_id);
            self.controller.handle_download_finished(DownloadFinished {
                download_id,
                profile_id: profile_id.to_owned(),
                result: Ok(()),
            });
            self.drain_commands()
        }

        fn fail_active_download(&mut self, profile_id: &str, err: DownloadError) -> Vec<UiCommand> {
            let download_id = self
                .controller
                .ctx
                .active_downloads
                .get(profile_id)
                .unwrap_or_else(|| panic!("expected active download for '{profile_id}'"))
                .id;
            self.controller.handle_download_finished(DownloadFinished {
                download_id,
                profile_id: profile_id.to_owned(),
                result: Err(err),
            });
            self.drain_commands()
        }

        fn complete_offline_import(&mut self, profile_ids: &[&'static str]) -> Vec<UiCommand> {
            let import_id = self.controller.ctx.alloc_job_id();
            let mut imported_names = Vec::with_capacity(profile_ids.len());
            for &profile_id in profile_ids {
                self.install_profile(profile_id);
                let name = find_profile(profile_id)
                    .expect("catalog profile exists")
                    .display_name;
                imported_names.push(name);
            }
            let finished = OfflineImportFinished {
                import_id,
                folder: PathBuf::from(r"C:\OfflineModels"),
                imported_profile_ids: profile_ids.to_vec(),
                imported_names,
                failed_profiles: Vec::new(),
            };
            self.controller.handle_offline_import_finished(&finished);
            self.drain_commands()
        }

        fn assert_persisted_and_live_profile(&self, expected_id: &str, expected_tier: ModelTier) {
            let persisted = AppConfig::load_from_file(&self.controller.ctx.config_path)
                .expect("reload config.toml");
            assert_eq!(persisted.active_model_profile, expected_id);
            assert_eq!(persisted.model_tier, expected_tier);
            assert_eq!(
                self.controller.coordinator.config().active_model_profile,
                expected_id
            );
            assert_eq!(
                self.controller.coordinator.config().model_tier,
                expected_tier
            );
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
        harness.install_profile("streaming-en");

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
        harness.install_profile("parakeet-tdt-0.6b-v3-int8");

        let commands = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        harness.assert_persisted_and_live_profile("parakeet-tdt-0.6b-v3-int8", ModelTier::Balanced);

        let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config.toml");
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
        harness.install_profile(spec.id);
        harness.controller.ctx.active_downloads.insert(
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
        harness.install_profile(SILERO_VAD_PROFILE_ID);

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
        harness.install_profile("parakeet-tdt-0.6b-v3-int8");

        // Replace config_path with an existing directory so atomic write fails deterministically.
        let unwritable_path = harness.temp.path().join("config_dir_blocker");
        fs::create_dir_all(&unwritable_path).expect("create blocker dir");
        harness.controller.ctx.config_path = unwritable_path;

        let commands = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        assert_eq!(
            harness.controller.coordinator.config().active_model_profile,
            DEFAULT_ASR_PROFILE_ID
        );
        assert_eq!(
            harness.controller.coordinator.config().model_tier,
            ModelTier::UltraLight
        );
        assert_rejected_set_active(&commands, true, "unwritable config.toml");
    }

    #[test]
    fn save_config_with_stale_profile_preserves_just_activated_model_and_saves_other_fields() {
        let mut harness = TestRuntimeHarness::new(AppConfig::default());
        harness.install_profile("streaming-en");
        harness.install_profile("parakeet-tdt-0.6b-v3-int8");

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
        let commands = harness.send_event(UiEvent::SaveConfig(stale_save));

        harness.assert_persisted_and_live_profile("streaming-en", ModelTier::UltraLight);
        let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config.toml");
        assert_eq!(persisted.subtitle_font_size, 26);
        assert_eq!(
            harness.controller.coordinator.config().subtitle_font_size,
            26
        );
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
        let _ = harness.send_event(UiEvent::SaveConfig(stale_tier_save));
        harness.assert_persisted_and_live_profile("parakeet-tdt-0.6b-v3-int8", ModelTier::Balanced);
        let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config.toml");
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
        push_live_audio_levels(&mut harness.controller.ctx, None);
        let first = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("initial idle snapshot sent");
        assert_eq!(first.recovery_status, IDLE_RECOVERY_STATUS);

        // Identical subsequent call must be deduplicated (zero UI wakeups).
        push_live_audio_levels(&mut harness.controller.ctx, None);
        assert!(harness.loop_rx.take_latest_audio_levels().is_none());

        // Changing recovery status pushes a new snapshot.
        harness.controller.ctx.recovery_status = "Audio unavailable: no device".to_owned();
        push_live_audio_levels(&mut harness.controller.ctx, None);
        let updated = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("changed snapshot sent");
        assert_eq!(updated.recovery_status, "Audio unavailable: no device");
    }

    #[derive(Debug)]
    struct FakeVadState {
        load_result: std::result::Result<bool, String>,
        load_calls: usize,
        unload_calls: usize,
        speech_prob: f32,
    }

    #[derive(Debug, Clone)]
    struct FakeVad {
        state: Arc<Mutex<FakeVadState>>,
    }

    impl FakeVad {
        fn new() -> Self {
            Self {
                state: Arc::new(Mutex::new(FakeVadState {
                    load_result: Ok(true),
                    load_calls: 0,
                    unload_calls: 0,
                    speech_prob: 0.0,
                })),
            }
        }

        fn set_load_result(&self, result: std::result::Result<bool, String>) {
            self.state.lock().expect("lock fake vad").load_result = result;
        }

        fn set_speech_probability(&self, prob: f32) {
            self.state.lock().expect("lock fake vad").speech_prob = prob;
        }

        fn load_calls(&self) -> usize {
            self.state.lock().expect("lock fake vad").load_calls
        }

        fn unload_calls(&self) -> usize {
            self.state.lock().expect("lock fake vad").unload_calls
        }
    }

    impl VoiceActivityDetector for FakeVad {
        fn speech_probability(
            &mut self,
            _samples_16k: &[f32],
        ) -> std::result::Result<f32, PortError> {
            Ok(self.state.lock().expect("lock fake vad").speech_prob)
        }

        fn reset(&mut self) {}
    }

    impl VadLoader for FakeVad {
        fn ensure_silero_loaded(&self) -> std::result::Result<bool, PortError> {
            let mut guard = self.state.lock().expect("lock fake vad");
            guard.load_calls += 1;
            guard.load_result.clone().map_err(PortError::Inference)
        }

        fn unload_silero(&self) {
            self.state.lock().expect("lock fake vad").unload_calls += 1;
        }
    }

    #[derive(Debug, Default)]
    struct FakeInferenceBackend {
        running: bool,
        start_count: usize,
        shutdown_count: usize,
        flush_count: usize,
        started_eps: Vec<ExecutionProvider>,
        fallback_notice: Option<String>,
        fallback_on_each_start: Option<String>,
        event_log: Option<Arc<Mutex<Vec<&'static str>>>>,
    }

    impl InferenceBackend for FakeInferenceBackend {
        fn ensure_started(&mut self, config: &AppConfig) -> std::result::Result<(), PortError> {
            self.running = true;
            self.start_count += 1;
            self.started_eps.push(config.execution_provider);
            if let Some(log) = &self.event_log {
                log.lock().expect("lock log").push("ensure_started");
            }
            if let Some(reason) = &self.fallback_on_each_start {
                self.fallback_notice = Some(reason.clone());
            }
            Ok(())
        }

        fn process_frame(
            &mut self,
            _frame: &DualAudioFrame,
            _vad: audex_core::ports::VadFrameDecision,
        ) -> std::result::Result<Vec<UtteranceEvent>, PortError> {
            Ok(Vec::new())
        }

        fn flush_session(&mut self) -> std::result::Result<Vec<UtteranceEvent>, PortError> {
            self.flush_count += 1;
            if let Some(log) = &self.event_log {
                log.lock().expect("lock log").push("flush_session");
            }
            Ok(Vec::new())
        }

        fn shutdown_worker(&mut self) -> std::result::Result<(), PortError> {
            self.running = false;
            self.shutdown_count += 1;
            if let Some(log) = &self.event_log {
                log.lock().expect("lock log").push("shutdown_worker");
            }
            Ok(())
        }

        fn is_worker_running(&self) -> bool {
            self.running
        }
    }

    impl WorkerFallbackSource for FakeInferenceBackend {
        fn take_fallback_notice(&mut self) -> Option<String> {
            self.fallback_notice.take()
        }
    }

    #[derive(Debug, Clone)]
    struct FakeHardwareProber {
        result: Arc<Mutex<HardwareProbeResult>>,
    }

    impl FakeHardwareProber {
        fn new(initial: HardwareProbeResult) -> Self {
            Self {
                result: Arc::new(Mutex::new(initial)),
            }
        }

        fn nvidia_not_installed() -> Self {
            Self::new(HardwareProbeResult::from_probe(
                vec![GpuAdapterInfo {
                    name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
                    vendor: GpuVendor::Nvidia,
                    dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
                }],
                true,
                true,
                CudaRuntimeState::NotInstalled,
            ))
        }

        fn nvidia_ready() -> Self {
            Self::new(HardwareProbeResult::from_probe(
                vec![GpuAdapterInfo {
                    name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
                    vendor: GpuVendor::Nvidia,
                    dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
                }],
                true,
                true,
                CudaRuntimeState::Ready {
                    version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                    installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
                },
            ))
        }

        fn nvidia_no_driver() -> Self {
            Self::new(HardwareProbeResult::from_probe(
                vec![GpuAdapterInfo {
                    name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
                    vendor: GpuVendor::Nvidia,
                    dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
                }],
                false,
                true,
                CudaRuntimeState::NotInstalled,
            ))
        }

        fn non_nvidia_amd() -> Self {
            Self::new(HardwareProbeResult::from_probe(
                vec![GpuAdapterInfo {
                    name: "AMD Radeon RX 7800 XT".to_owned(),
                    vendor: GpuVendor::Amd,
                    dedicated_vram_bytes: 16 * 1024 * 1024 * 1024,
                }],
                false,
                true,
                CudaRuntimeState::NotInstalled,
            ))
        }

        fn set_cuda_state(&self, state: CudaRuntimeState) {
            self.result.lock().expect("lock fake prober").cuda_runtime = state;
        }
    }

    impl HardwareProber for FakeHardwareProber {
        fn probe(&self, _runtimes_dir: &Path) -> HardwareProbeResult {
            self.result.lock().expect("lock fake prober").clone()
        }
    }

    #[derive(Debug, Default)]
    struct FakeCudaRuntimeManager {
        install_starts: usize,
        offline_imports: Vec<PathBuf>,
        delete_calls: usize,
        start_error: Option<String>,
        delete_error: Option<String>,
        event_log: Option<Arc<Mutex<Vec<&'static str>>>>,
        on_delete_state: Option<Arc<Mutex<HardwareProbeResult>>>,
    }

    impl FakeCudaRuntimeManager {
        fn record_active_job(kind: CudaJobKind, ctx: &mut RuntimeContext) {
            let job_id = ctx.alloc_job_id();
            let cancel = Arc::new(AtomicBool::new(false));
            let shutting_down = Arc::new(AtomicBool::new(false));
            let latest_state = Arc::new(Mutex::new(initial_cuda_installing_state(kind)));
            ctx.active_cuda_install = Some(ActiveCudaInstall {
                id: job_id,
                cancel,
                shutting_down,
                handle: None,
                latest_state,
            });
        }
    }

    impl CudaRuntimeManager for FakeCudaRuntimeManager {
        fn start_install(&mut self, ctx: &mut RuntimeContext) -> std::result::Result<(), String> {
            self.install_starts += 1;
            if let Some(err) = &self.start_error {
                return Err(err.clone());
            }
            Self::record_active_job(CudaJobKind::Install, ctx);
            Ok(())
        }

        fn start_offline_import(
            &mut self,
            source_dir: PathBuf,
            ctx: &mut RuntimeContext,
        ) -> std::result::Result<(), String> {
            self.offline_imports.push(source_dir);
            if let Some(err) = &self.start_error {
                return Err(err.clone());
            }
            Self::record_active_job(CudaJobKind::OfflineImport, ctx);
            Ok(())
        }

        fn delete(&mut self, runtimes_dir: &Path) -> std::result::Result<bool, CudaRuntimeError> {
            self.delete_calls += 1;
            if let Some(log) = &self.event_log {
                log.lock().expect("lock log").push("delete_cuda_runtime");
            }
            if let Some(err) = &self.delete_error {
                return Err(CudaRuntimeError::Manifest(err.clone()));
            }
            let removed = delete_cuda_runtime(runtimes_dir)?;
            if let Some(hw) = &self.on_delete_state {
                hw.lock().expect("lock hw").cuda_runtime = CudaRuntimeState::NotInstalled;
            }
            Ok(removed)
        }
    }

    fn last_hardware_update(commands: &[UiCommand]) -> Option<&HardwareProbeResult> {
        commands.iter().rev().find_map(|cmd| match cmd {
            UiCommand::UpdateHardwareStatus(hw) => Some(hw),
            _ => None,
        })
    }

    #[derive(Debug, Default)]
    struct FakeCapture {
        active: bool,
        start_attempts: usize,
        start_error: Option<String>,
    }

    impl CaptureController for FakeCapture {
        fn is_active(&self) -> bool {
            self.active
        }

        fn ensure_started(&mut self, _start_instant: Instant) -> std::result::Result<(), String> {
            if self.active {
                return Ok(());
            }
            self.start_attempts += 1;
            if let Some(err) = &self.start_error {
                return Err(err.clone());
            }
            self.active = true;
            Ok(())
        }

        fn stop(&mut self) {
            self.active = false;
        }

        fn notify_power_event(&self, _suspended: bool) {}
    }

    #[derive(Debug, Default)]
    struct FakeDownloadStarter {
        started: Vec<String>,
        start_error: Option<String>,
    }

    impl ModelDownloadStarter for FakeDownloadStarter {
        fn start_download(
            &mut self,
            spec: &'static ModelProfileSpec,
            ctx: &mut RuntimeContext,
        ) -> std::result::Result<(), String> {
            self.started.push(spec.id.to_owned());
            if let Some(err) = &self.start_error {
                return Err(err.clone());
            }
            let download_id = ctx.alloc_job_id();
            ctx.active_downloads.insert(
                spec.id.to_owned(),
                ActiveDownload {
                    id: download_id,
                    cancel: Arc::new(AtomicBool::new(false)),
                    handle: None,
                    bytes_downloaded: Arc::new(AtomicU64::new(0)),
                    total_bytes: Arc::new(AtomicU64::new(spec.total_size_bytes())),
                },
            );
            Ok(())
        }
    }

    #[derive(Debug, Default)]
    struct FakeTranscriptOpener {
        opened_paths: Vec<PathBuf>,
        open_error: Option<String>,
    }

    impl TranscriptOpener for FakeTranscriptOpener {
        fn reveal_transcript(&mut self, path: &Path) -> std::result::Result<(), String> {
            self.opened_paths.push(path.to_path_buf());
            if let Some(err) = &self.open_error {
                return Err(err.clone());
            }
            Ok(())
        }
    }

    fn collect_notifications(commands: &[UiCommand]) -> Vec<&TrayNotification> {
        commands
            .iter()
            .filter_map(|cmd| match cmd {
                UiCommand::ShowNotification(note) => Some(note),
                _ => None,
            })
            .collect()
    }

    fn last_model_statuses(commands: &[UiCommand]) -> Option<&HashMap<String, ModelInstallStatus>> {
        commands.iter().rev().find_map(|cmd| match cmd {
            UiCommand::UpdateModelStatuses(statuses) => Some(statuses),
            _ => None,
        })
    }

    fn last_tray_update(
        commands: &[UiCommand],
    ) -> Option<(TrayState, Option<ListeningMode>, &str)> {
        commands.iter().rev().find_map(|cmd| match cmd {
            UiCommand::UpdateTrayState {
                state,
                mode,
                tooltip,
            } => Some((*state, *mode, tooltip.as_str())),
            _ => None,
        })
    }

    #[test]
    fn startup_auto_starts_monitoring_silently_when_auto_listen_models_are_ready() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        let commands = harness.run_startup();

        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(
            !harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        assert_eq!(harness.controller.vad_handle.load_calls(), 1);
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let (state, mode, tooltip) =
            last_tray_update(&commands).expect("tray state updated on startup");
        assert_eq!(state, TrayState::Monitoring);
        assert_eq!(mode, Some(ListeningMode::VoiceActivated));
        assert!(tooltip.contains("Monitoring"));
        assert!(
            collect_notifications(&commands).is_empty(),
            "startup with ready models must be silent (no balloon), got: {commands:?}"
        );
    }

    #[test]
    fn startup_auto_starts_listening_with_warm_worker_when_always_on_model_is_ready() {
        let cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        let mut harness = TestRuntimeHarness::with_fakes(cfg);
        // Deliberately omit Silero VAD: Always-on requires only the active ASR profile.
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        let commands = harness.run_startup();

        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(
            harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        assert_eq!(harness.controller.vad_handle.load_calls(), 0);

        let (state, mode, tooltip) =
            last_tray_update(&commands).expect("tray state updated on startup");
        assert_eq!(state, TrayState::Listening);
        assert_eq!(mode, Some(ListeningMode::AlwaysOn));
        assert!(tooltip.contains("Listening"));
        assert!(
            collect_notifications(&commands).is_empty(),
            "Always-on startup with ready model must be silent, got: {commands:?}"
        );
    }

    #[test]
    fn startup_with_missing_models_enters_error_notifies_and_opens_zero_capture() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let commands = harness.run_startup();

        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        assert_eq!(harness.controller.vad_handle.load_calls(), 0);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());

        let (state, _, _) = last_tray_update(&commands).expect("tray state updated on error");
        assert_eq!(state, TrayState::Error);

        let notes = collect_notifications(&commands);
        assert_eq!(notes.len(), 1, "expected exactly one error notification");
        assert_eq!(notes[0].level, NotificationLevel::Error);
        assert_eq!(notes[0].title, "Models Required");
        assert!(notes[0].body.contains("Settings -> Models"));
    }

    #[test]
    fn startup_audio_hardware_error_does_not_retry_on_unrelated_download() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness.controller.capture.start_error = Some("no audio endpoints available".to_owned());

        let startup_cmds = harness.run_startup();
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let startup_notes = collect_notifications(&startup_cmds);
        assert_eq!(startup_notes.len(), 1);
        assert_eq!(startup_notes[0].level, NotificationLevel::Error);
        assert_eq!(startup_notes[0].title, "Audio Hardware Unavailable");

        // Completing an unrelated add-on download must NOT retry WASAPI capture.
        let dl_cmds = harness.complete_download(REMOTE_DIARIZATION_PROFILE_ID);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.capture.active);
        let dl_notes = collect_notifications(&dl_cmds);
        assert_eq!(dl_notes.len(), 1);
        assert_eq!(dl_notes[0].title, "Model Download Complete");
        assert!(!dl_notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn startup_vad_load_failure_notifies_once_without_opening_capture_or_retrying_on_download() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness
            .controller
            .vad_handle
            .set_load_result(Err("onnxruntime.dll missing".to_owned()));

        let startup_cmds = harness.run_startup();
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        assert_eq!(harness.controller.vad_handle.load_calls(), 1);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let startup_notes = collect_notifications(&startup_cmds);
        assert_eq!(
            startup_notes.len(),
            1,
            "VAD load failure must notify once without emitting Models Required: {startup_notes:?}"
        );
        assert_eq!(startup_notes[0].level, NotificationLevel::Error);
        assert_eq!(startup_notes[0].title, "VAD Initialization Failed");
        assert!(startup_notes[0].body.contains("onnxruntime.dll missing"));

        // Completing an unrelated download must NOT retry VAD load or capture.
        let dl_cmds = harness.complete_download(REMOTE_DIARIZATION_PROFILE_ID);
        assert_eq!(harness.controller.vad_handle.load_calls(), 1);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        let dl_notes = collect_notifications(&dl_cmds);
        assert_eq!(dl_notes.len(), 1);
        assert_eq!(dl_notes[0].title, "Model Download Complete");
        assert!(!dl_notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn parallel_downloads_auto_start_only_after_all_required_models_finish() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let _ = harness.run_startup();
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        // First required model finishes while active ASR is still missing: stay quietly waiting.
        let first_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        assert_eq!(harness.controller.vad_handle.load_calls(), 0);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        let first_notes = collect_notifications(&first_cmds);
        assert_eq!(
            first_notes.len(),
            1,
            "partial download must not emit duplicate missing-model error: {first_notes:?}"
        );
        assert_eq!(first_notes[0].title, "Model Download Complete");
        assert!(!first_notes[0].body.contains(AUTO_START_LISTENING_NOTE));

        // Second required model finishes: auto-start opens capture and enters Monitoring.
        let second_cmds = harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());
        let (state, _, _) =
            last_tray_update(&second_cmds).expect("tray updated when auto-start succeeds");
        assert_eq!(state, TrayState::Monitoring);
        let second_notes = collect_notifications(&second_cmds);
        assert_eq!(second_notes.len(), 1);
        assert_eq!(second_notes[0].title, "Model Download Complete");
        assert!(second_notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn offline_import_auto_starts_listening_after_missing_model_startup() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let _ = harness.run_startup();
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        assert_eq!(harness.controller.capture.start_attempts, 0);

        let import_cmds =
            harness.complete_offline_import(&[SILERO_VAD_PROFILE_ID, DEFAULT_ASR_PROFILE_ID]);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let (state, _, _) =
            last_tray_update(&import_cmds).expect("tray updated after offline import auto-start");
        assert_eq!(state, TrayState::Monitoring);
        let notes = collect_notifications(&import_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title, "Offline Models Imported");
        assert!(notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn mode_switch_and_set_active_auto_start_when_waiting_for_models() {
        // 1. Missing-model startup in Auto-listen with active ASR installed (only VAD missing):
        //    switching to Always-on immediately auto-starts Listening with a warm worker.
        let mut mode_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        mode_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = mode_harness.run_startup();
        assert!(
            mode_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert_eq!(mode_harness.controller.capture.start_attempts, 0);

        let mode_cmds = mode_harness.send_event(UiEvent::SetMode(ListeningMode::AlwaysOn));
        assert_eq!(
            mode_harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(mode_harness.controller.capture.active);
        assert_eq!(mode_harness.controller.capture.start_attempts, 1);
        assert!(
            mode_harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        let (state, mode, _) =
            last_tray_update(&mode_cmds).expect("tray updated after mode-switch auto-start");
        assert_eq!(state, TrayState::Listening);
        assert_eq!(mode, Some(ListeningMode::AlwaysOn));

        // 2. Missing-model startup in Auto-listen with VAD + streaming-en installed (default ASR
        //    missing): clicking Set Active on streaming-en immediately auto-starts Monitoring.
        let mut active_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        active_harness.install_profile(SILERO_VAD_PROFILE_ID);
        active_harness.install_profile("streaming-en");
        let _ = active_harness.run_startup();
        assert!(
            active_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert_eq!(active_harness.controller.capture.start_attempts, 0);

        let active_cmds =
            active_harness.send_event(UiEvent::SetActiveModel("streaming-en".to_owned()));
        assert_eq!(
            active_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(active_harness.controller.capture.active);
        assert_eq!(active_harness.controller.capture.start_attempts, 1);
        let (state, _, tooltip) =
            last_tray_update(&active_cmds).expect("tray updated after Set Active auto-start");
        assert_eq!(state, TrayState::Monitoring);
        assert!(tooltip.contains("Streaming English"));
    }

    #[test]
    fn manual_stop_listening_pauses_and_blocks_auto_start_until_manual_start() {
        let cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        let mut harness = TestRuntimeHarness::with_fakes(cfg);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness.install_profile("streaming-en");

        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(harness.controller.capture.active);
        assert!(
            harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );

        // Explicit Stop Listening sets manual pause and releases capture & worker.
        let stop_cmds = harness.send_event(UiEvent::StopListening);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(
            !harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        assert!(harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());
        let (state, _, _) = last_tray_update(&stop_cmds).expect("tray updated to Idle");
        assert_eq!(state, TrayState::Idle);

        // Downloads, offline imports, mode switches, and Set Active must all keep state Idle.
        let dl_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(
            !collect_notifications(&dl_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        let import_cmds = harness.complete_offline_import(&[REMOTE_DIARIZATION_PROFILE_ID]);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(
            !collect_notifications(&import_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        let _ = harness.send_event(UiEvent::SetMode(ListeningMode::VoiceActivated));
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);

        let _ = harness.send_event(UiEvent::SetActiveModel("streaming-en".to_owned()));
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);

        // Explicit Start Listening clears manual pause and resumes listening.
        let _ = harness.send_event(UiEvent::StartListening);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
    }

    #[test]
    fn start_listening_event_while_already_active_keeps_listening_active_without_pausing() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);

        // Simulate a stale "Start Listening" tray click arriving after startup auto-listen
        // already transitioned into Monitoring: it must stay active and not pause or stop capture.
        let cmds = harness.send_event(UiEvent::StartListening);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(
            collect_notifications(&cmds).is_empty(),
            "idempotent StartListening must not emit notifications, got: {cmds:?}"
        );
    }

    #[test]
    fn auto_start_failure_on_download_or_offline_import_preserves_error_notification() {
        // 1. Download completes required models, then WASAPI capture init fails: Error balloon
        //    must stay the final visible notification (not overwritten by Info completion).
        let mut dl_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        let _ = dl_harness.run_startup();
        assert!(dl_harness.controller.ctx.auto_start.is_waiting_for_models());

        dl_harness.install_profile(SILERO_VAD_PROFILE_ID);
        dl_harness.controller.capture.start_error = Some("no audio endpoints available".to_owned());

        let dl_cmds = dl_harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert!(matches!(
            dl_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!dl_harness.controller.capture.active);
        assert!(!dl_harness.controller.ctx.auto_start.is_waiting_for_models());
        let dl_notes = collect_notifications(&dl_cmds);
        assert_eq!(
            dl_notes.len(),
            1,
            "download auto-start failure must not emit trailing Info balloon: {dl_notes:?}"
        );
        assert_eq!(dl_notes[0].level, NotificationLevel::Error);
        assert_eq!(dl_notes[0].title, "Audio Hardware Unavailable");

        // 2. Offline import installs required models, then Silero VAD fails to load: Error balloon
        //    must stay the final visible notification (not overwritten by Info completion).
        let mut import_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        let _ = import_harness.run_startup();
        assert!(
            import_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );

        import_harness
            .controller
            .vad_handle
            .set_load_result(Err("onnxruntime.dll missing".to_owned()));

        let import_cmds = import_harness
            .complete_offline_import(&[SILERO_VAD_PROFILE_ID, DEFAULT_ASR_PROFILE_ID]);
        assert!(matches!(
            import_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!import_harness.controller.capture.active);
        assert!(
            !import_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        let import_notes = collect_notifications(&import_cmds);
        assert_eq!(
            import_notes.len(),
            1,
            "offline import auto-start failure must not emit trailing Info balloon: {import_notes:?}"
        );
        assert_eq!(import_notes[0].level, NotificationLevel::Error);
        assert_eq!(import_notes[0].title, "VAD Initialization Failed");
    }

    #[test]
    fn download_auto_start_in_always_on_emits_gpu_fallback_warning_after_completion_info() {
        let cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        let mut harness = TestRuntimeHarness::with_fakes(cfg);
        let _ = harness.run_startup();
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        harness
            .controller
            .coordinator
            .inference_mut()
            .fallback_notice = Some("DirectML device unavailable".to_owned());

        let dl_cmds = harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(harness.controller.capture.active);
        assert!(
            harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );

        let notes = collect_notifications(&dl_cmds);
        assert_eq!(
            notes.len(),
            2,
            "expected Info completion followed by Warning GPU fallback, got: {notes:?}"
        );
        assert_eq!(notes[0].level, NotificationLevel::Info);
        assert_eq!(notes[0].title, "Model Download Complete");
        assert!(notes[0].body.contains(AUTO_START_LISTENING_NOTE));
        assert_eq!(notes[1].level, NotificationLevel::Warning);
        assert_eq!(notes[1].title, "Switched Inference to CPU");
        assert!(notes[1].body.contains("DirectML device unavailable"));
    }

    #[test]
    fn delete_required_model_and_rebuild_cache_auto_resume_unless_manually_paused() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        // Active Auto-listen -> delete active ASR -> stops without manual pause -> re-download
        // auto-resumes Monitoring.
        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );

        let _ = harness.send_event(UiEvent::DeleteModel(DEFAULT_ASR_PROFILE_ID.to_owned()));
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        let redl_cmds = harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert!(
            collect_notifications(&redl_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        // Active Auto-listen -> rebuild cache -> stops without manual pause -> offline import
        // auto-resumes Monitoring.
        let _ = harness.send_event(UiEvent::RebuildCache);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(harness.controller.vad_handle.unload_calls() >= 1);

        let reimport_cmds =
            harness.complete_offline_import(&[SILERO_VAD_PROFILE_ID, DEFAULT_ASR_PROFILE_ID]);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert!(
            collect_notifications(&reimport_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        // Manual Stop Listening before delete & rebuild keeps manual pause intact so reinstalling
        // stays Idle.
        let _ = harness.send_event(UiEvent::StopListening);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(harness.controller.ctx.auto_start.is_manually_paused());

        let _ = harness.send_event(UiEvent::DeleteModel(DEFAULT_ASR_PROFILE_ID.to_owned()));
        assert!(harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let paused_dl_cmds = harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(
            !collect_notifications(&paused_dl_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        let _ = harness.send_event(UiEvent::RebuildCache);
        assert!(harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let paused_import_cmds =
            harness.complete_offline_import(&[SILERO_VAD_PROFILE_ID, DEFAULT_ASR_PROFILE_ID]);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(
            !collect_notifications(&paused_import_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );
    }

    #[test]
    fn startup_auto_listen_with_asr_ready_auto_downloads_silero_vad_only_and_auto_starts() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        let startup_cmds = harness.run_startup();

        assert_eq!(
            harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()],
            "startup in Auto-listen with ASR ready must auto-download Silero VAD only"
        );
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(
            collect_notifications(&startup_cmds).is_empty(),
            "auto-VAD startup must stay silent without Models Required error: {startup_cmds:?}"
        );

        let (tray_state, tray_mode, tooltip) =
            last_tray_update(&startup_cmds).expect("tray updated while downloading VAD");
        assert_eq!(tray_state, TrayState::Idle);
        assert_eq!(tray_mode, Some(ListeningMode::VoiceActivated));
        assert_eq!(
            tooltip,
            format_tray_tooltip_downloading_vad(harness.controller.coordinator.config())
        );

        let statuses = last_model_statuses(&startup_cmds).expect("model statuses pushed");
        assert!(matches!(
            statuses.get(SILERO_VAD_PROFILE_ID),
            Some(ModelInstallStatus::Downloading { .. })
        ));

        // Completing the automatic Silero VAD download auto-starts Monitoring.
        let dl_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 1);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());

        let (state, _, tooltip) = last_tray_update(&dl_cmds).expect("tray updated to Monitoring");
        assert_eq!(state, TrayState::Monitoring);
        assert!(tooltip.contains("Monitoring"));

        let notes = collect_notifications(&dl_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Info);
        assert_eq!(notes[0].title, "Model Download Complete");
        assert!(notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn startup_auto_listen_with_both_asr_and_vad_missing_downloads_vad_only_and_names_missing_asr()
    {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let commands = harness.run_startup();

        assert_eq!(
            harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()],
            "only Silero VAD may auto-download; ASR profiles must never auto-download"
        );
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        let notes = collect_notifications(&commands);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Error);
        assert_eq!(notes[0].title, "Models Required");
        assert!(
            notes[0].body.contains("Streaming Bilingual EN/ZH"),
            "Models Required must name active ASR profile, got: {}",
            notes[0].body
        );
        assert!(
            !notes[0].body.contains("Silero VAD"),
            "Models Required must omit Silero VAD while auto-VAD is downloading, got: {}",
            notes[0].body
        );
    }

    #[test]
    fn switching_always_on_to_auto_listen_while_active_triggers_auto_vad() {
        // 1. Active Always-on (Listening) -> SetMode(VoiceActivated) with VAD missing.
        let cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        let mut active_harness = TestRuntimeHarness::with_fakes(cfg.clone());
        active_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = active_harness.run_startup();
        assert_eq!(
            active_harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(
            active_harness
                .controller
                .download_starter
                .started
                .is_empty(),
            "Always-on startup must not start downloads"
        );

        let switch_cmds =
            active_harness.send_event(UiEvent::SetMode(ListeningMode::VoiceActivated));
        assert_eq!(
            active_harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()]
        );
        assert_eq!(
            active_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!active_harness.controller.capture.active);
        assert!(
            active_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert!(
            collect_notifications(&switch_cmds).is_empty(),
            "switching to Auto-listen while auto-VAD downloads must not flash Models Required: {switch_cmds:?}"
        );
        let (state, mode, tooltip) = last_tray_update(&switch_cmds).expect("tray updated");
        assert_eq!(state, TrayState::Idle);
        assert_eq!(mode, Some(ListeningMode::VoiceActivated));
        assert_eq!(
            tooltip,
            format_tray_tooltip_downloading_vad(active_harness.controller.coordinator.config())
        );

        let dl_cmds = active_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            active_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(active_harness.controller.capture.active);
        assert!(
            collect_notifications(&dl_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        // 2. Active Always-on -> SaveConfig switching into VoiceActivated with VAD missing.
        let mut save_harness = TestRuntimeHarness::with_fakes(cfg);
        save_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = save_harness.run_startup();
        let mut updated_cfg = save_harness.controller.coordinator.config().clone();
        updated_cfg.listening_mode = ListeningMode::VoiceActivated;
        let save_cmds = save_harness.send_event(UiEvent::SaveConfig(updated_cfg));
        assert_eq!(
            save_harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()]
        );
        assert_eq!(
            save_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            collect_notifications(&save_cmds).is_empty(),
            "SaveConfig mode switch while auto-VAD downloads must not emit error: {save_cmds:?}"
        );
        let _ = save_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            save_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
    }

    #[test]
    fn switching_always_on_to_auto_listen_while_inactive_triggers_auto_vad() {
        let cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };

        // 1. Inactive & not manually paused in Always-on -> SetMode(VoiceActivated) with ASR
        //    installed and VAD missing: starts auto-VAD and auto-starts Monitoring on completion.
        let mut idle_harness = TestRuntimeHarness::with_fakes(cfg.clone());
        idle_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            idle_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        let idle_switch_cmds =
            idle_harness.send_event(UiEvent::SetMode(ListeningMode::VoiceActivated));
        assert_eq!(
            idle_harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()]
        );
        assert_eq!(
            idle_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            idle_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert!(
            collect_notifications(&idle_switch_cmds).is_empty(),
            "idle switch to Auto-listen while auto-VAD downloads must stay silent: {idle_switch_cmds:?}"
        );
        let (_, _, idle_tooltip) = last_tray_update(&idle_switch_cmds).expect("tray updated");
        assert_eq!(
            idle_tooltip,
            format_tray_tooltip_downloading_vad(idle_harness.controller.coordinator.config())
        );

        let idle_dl_cmds = idle_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            idle_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(idle_harness.controller.capture.active);
        assert!(
            collect_notifications(&idle_dl_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        // 2. Waiting in Always-on with missing ASR -> SetMode(VoiceActivated) with VAD missing:
        //    starts auto-VAD ONLY and reports missing ASR.
        let mut waiting_harness = TestRuntimeHarness::with_fakes(cfg);
        let _ = waiting_harness.run_startup();
        assert!(
            waiting_harness
                .controller
                .download_starter
                .started
                .is_empty(),
            "Always-on missing ASR startup must not start downloads"
        );
        let wait_switch_cmds =
            waiting_harness.send_event(UiEvent::SetMode(ListeningMode::VoiceActivated));
        assert_eq!(
            waiting_harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()]
        );
        assert!(matches!(
            waiting_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        let notes = collect_notifications(&wait_switch_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title, "Models Required");
        assert!(notes[0].body.contains("Streaming Bilingual EN/ZH"));
        assert!(!notes[0].body.contains("Silero VAD"));
    }

    #[test]
    fn auto_vad_download_failure_reports_error_and_recovers_via_retry_or_start_listening() {
        // 1. Recovery via Retry button (`UiEvent::DownloadModel("silero-vad-v6.3")`).
        let mut retry_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        retry_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = retry_harness.run_startup();

        let fail_cmds = retry_harness.fail_active_download(
            SILERO_VAD_PROFILE_ID,
            DownloadError::Http("network unreachable".to_owned()),
        );
        assert!(matches!(
            retry_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(
            retry_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert!(!retry_harness.controller.ctx.auto_start.is_manually_paused());
        let (state, _, _) = last_tray_update(&fail_cmds).expect("tray transitioned to Error");
        assert_eq!(state, TrayState::Error);

        let statuses = last_model_statuses(&fail_cmds).expect("model statuses updated on error");
        assert!(matches!(
            statuses.get(SILERO_VAD_PROFILE_ID),
            Some(ModelInstallStatus::Error(msg)) if msg.contains("network unreachable")
        ));

        let fail_notes = collect_notifications(&fail_cmds);
        assert_eq!(
            fail_notes.len(),
            1,
            "VAD failure must emit exactly one Error notification: {fail_notes:?}"
        );
        assert_eq!(fail_notes[0].level, NotificationLevel::Error);
        assert_eq!(fail_notes[0].title, "Model Download Failed");
        assert!(fail_notes[0].body.contains("Silero VAD v6.3 (VAD)"));
        assert!(fail_notes[0].body.contains("network unreachable"));

        let retry_cmds =
            retry_harness.send_event(UiEvent::DownloadModel(SILERO_VAD_PROFILE_ID.to_owned()));
        assert_eq!(retry_harness.controller.download_starter.started.len(), 2);
        assert_eq!(
            retry_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        let (retry_state, _, retry_tooltip) =
            last_tray_update(&retry_cmds).expect("tray updated on Retry");
        assert_eq!(retry_state, TrayState::Idle);
        assert_eq!(
            retry_tooltip,
            format_tray_tooltip_downloading_vad(retry_harness.controller.coordinator.config())
        );

        let recovered_cmds = retry_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            retry_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(retry_harness.controller.capture.active);
        assert!(
            collect_notifications(&recovered_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );

        // 2. Recovery via tray `Start Listening` (`UiEvent::StartListening`).
        let mut start_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        start_harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = start_harness.run_startup();
        let _ = start_harness.fail_active_download(
            SILERO_VAD_PROFILE_ID,
            DownloadError::Http("connection reset".to_owned()),
        );
        assert!(matches!(
            start_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));

        let restart_cmds = start_harness.send_event(UiEvent::StartListening);
        assert_eq!(start_harness.controller.download_starter.started.len(), 2);
        assert_eq!(
            start_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            collect_notifications(&restart_cmds).is_empty(),
            "StartListening retry while auto-VAD downloads must not emit error: {restart_cmds:?}"
        );
        let (restart_state, _, restart_tooltip) =
            last_tray_update(&restart_cmds).expect("tray updated on StartListening retry");
        assert_eq!(restart_state, TrayState::Idle);
        assert_eq!(
            restart_tooltip,
            format_tray_tooltip_downloading_vad(start_harness.controller.coordinator.config())
        );

        let start_recovered_cmds = start_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            start_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(start_harness.controller.capture.active);
        assert!(
            collect_notifications(&start_recovered_cmds)[0]
                .body
                .contains(AUTO_START_LISTENING_NOTE)
        );
    }

    #[test]
    fn start_listening_with_missing_asr_in_always_on_names_asr_with_zero_auto_downloads() {
        let mut cfg = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        cfg.set_active_model_profile("streaming-en")
            .expect("set streaming-en");
        let mut harness = TestRuntimeHarness::with_fakes(cfg);

        let commands = harness.send_event(UiEvent::StartListening);

        assert!(
            harness.controller.download_starter.started.is_empty(),
            "Always-on must never trigger automatic downloads"
        );
        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(!harness.controller.capture.active);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        let notes = collect_notifications(&commands);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Error);
        assert_eq!(notes[0].title, "Models Required");
        assert!(
            notes[0].body.contains("Streaming English"),
            "Models Required must name configured active ASR profile, got: {}",
            notes[0].body
        );
        assert!(
            !notes[0].body.contains("Silero VAD"),
            "Always-on must not require Silero VAD, got: {}",
            notes[0].body
        );
    }

    #[test]
    fn stop_listening_while_auto_vad_downloading_enforces_manual_pause_when_vad_finishes() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = harness.run_startup();
        assert!(
            harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID)
        );

        let stop_cmds = harness.send_event(UiEvent::StopListening);
        assert!(harness.controller.ctx.auto_start.is_manually_paused());
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());
        let (state, _, tooltip) = last_tray_update(&stop_cmds).expect("tray updated on stop");
        assert_eq!(state, TrayState::Idle);
        assert!(
            !tooltip.contains("Downloading Silero VAD"),
            "manual pause must clear downloading-VAD tooltip, got: {tooltip}"
        );

        // Background VAD download finishes caching, but manual pause blocks auto-start.
        let dl_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert_eq!(harness.controller.capture.start_attempts, 0);
        let notes = collect_notifications(&dl_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title, "Model Download Complete");
        assert!(!notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn switching_auto_listen_to_always_on_while_auto_vad_downloading_starts_listening_immediately()
    {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID)
        );

        let switch_cmds = harness.send_event(UiEvent::SetMode(ListeningMode::AlwaysOn));
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(harness.controller.capture.active);
        assert!(
            harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        assert!(
            harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID),
            "in-flight Silero VAD download should continue quietly in background"
        );
        let (state, mode, _) = last_tray_update(&switch_cmds).expect("tray updated to Listening");
        assert_eq!(state, TrayState::Listening);
        assert_eq!(mode, Some(ListeningMode::AlwaysOn));

        // VAD finishes quietly while Always-on Listening stays uninterrupted.
        let dl_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Listening
        );
        assert!(harness.controller.capture.active);
        let notes = collect_notifications(&dl_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title, "Model Download Complete");
        assert!(!notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn rebuild_cache_in_auto_listen_does_not_trigger_auto_vad_redownload_loop() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        rebuild_model_cache(&harness.controller.ctx.cache_dir).expect("initialize cache marker");
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(
            harness.controller.download_starter.started.is_empty(),
            "startup with ready models must not start downloads"
        );

        let rebuild_cmds = harness.send_event(UiEvent::RebuildCache);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(!harness.controller.capture.active);
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(!harness.controller.ctx.auto_start.is_manually_paused());
        assert!(
            !is_profile_installed(&harness.controller.ctx.cache_dir, SILERO_VAD_PROFILE_ID),
            "Rebuild Cache must clear Silero VAD from disk"
        );
        assert!(
            !is_profile_installed(&harness.controller.ctx.cache_dir, DEFAULT_ASR_PROFILE_ID),
            "Rebuild Cache must clear ASR profile from disk"
        );
        assert!(
            harness.controller.download_starter.started.is_empty(),
            "Rebuild Cache must not trigger an automatic Silero VAD re-download loop"
        );
        assert!(harness.controller.ctx.active_downloads.is_empty());
        assert!(
            collect_notifications(&rebuild_cmds)
                .iter()
                .any(|note| note.title == "Model Cache Rebuilt"),
            "expected Model Cache Rebuilt notification, got: {rebuild_cmds:?}"
        );
    }

    #[test]
    fn duplicate_auto_vad_triggers_are_deduplicated_into_a_single_download() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        // 1. Startup initiates the single Silero VAD download.
        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()]
        );

        // 2. Subsequent StartListening, Retry DownloadModel, and repeated startup triggers
        //    must all deduplicate into the active download.
        let start_cmds = harness.send_event(UiEvent::StartListening);
        assert!(
            collect_notifications(&start_cmds).is_empty(),
            "duplicate StartListening while VAD is downloading must stay silent: {start_cmds:?}"
        );

        let retry_cmds =
            harness.send_event(UiEvent::DownloadModel(SILERO_VAD_PROFILE_ID.to_owned()));
        assert!(
            collect_notifications(&retry_cmds).is_empty(),
            "duplicate DownloadModel while VAD is downloading must stay silent: {retry_cmds:?}"
        );

        assert_eq!(
            harness.controller.download_starter.started,
            vec![SILERO_VAD_PROFILE_ID.to_owned()],
            "duplicate VAD download triggers must deduplicate into one active download"
        );
        assert_eq!(harness.controller.ctx.active_downloads.len(), 1);
    }

    #[test]
    fn auto_vad_spawn_failure_names_silero_vad_in_models_required() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness.controller.download_starter.start_error =
            Some("Could not start download thread: os error".to_owned());

        let commands = harness.run_startup();

        assert!(matches!(
            harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(harness.controller.ctx.active_downloads.is_empty());
        assert!(harness.controller.ctx.auto_start.is_waiting_for_models());

        let notes = collect_notifications(&commands);
        assert_eq!(
            notes.len(),
            1,
            "auto-VAD spawn failure should emit single Models Required error: {notes:?}"
        );
        assert_eq!(notes[0].title, "Models Required");
        assert!(
            notes[0].body.contains("Silero VAD v6.3 (VAD)"),
            "Models Required must name Silero VAD when it failed to start downloading: {}",
            notes[0].body
        );
    }

    #[test]
    fn offline_import_with_silero_vad_cancels_active_auto_vad_and_auto_starts() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        let _ = harness.run_startup();
        let vad_cancel = Arc::clone(
            &harness
                .controller
                .ctx
                .active_downloads
                .get(SILERO_VAD_PROFILE_ID)
                .expect("auto-VAD download active on startup")
                .cancel,
        );
        assert!(!vad_cancel.load(Ordering::Acquire));

        let offline_dir = harness.temp.path().join("offline_vad_bundle");
        let vad_spec = find_profile(SILERO_VAD_PROFILE_ID).expect("silero-vad-v6.3 in catalog");
        let vad_subdir = offline_dir.join(vad_spec.id);
        fs::create_dir_all(&vad_subdir).expect("create offline VAD subdir");
        for file in vad_spec.files {
            fs::write(vad_subdir.join(file.relative_path), b"offline-vad-stub")
                .expect("write offline VAD stub");
        }

        start_offline_import_with(
            offline_dir,
            &mut harness.controller.ctx,
            |spec, _source_dir, cache_dir| {
                install_stub_profile(cache_dir, spec.id);
                Ok(())
            },
        );

        assert!(
            vad_cancel.load(Ordering::Acquire),
            "offline import containing Silero VAD must cancel the background auto-VAD download"
        );
        assert!(
            !harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID),
            "active auto-VAD download must be removed before spawning offline import"
        );

        let finished = harness
            .import_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("offline import thread finished");
        assert!(
            finished.failed_profiles.is_empty(),
            "offline import of Silero VAD must not fail with 'cancel it first': {:?}",
            finished.failed_profiles
        );
        assert_eq!(finished.imported_profile_ids, vec![SILERO_VAD_PROFILE_ID]);

        let _ = harness.drain_commands();
        harness.controller.handle_offline_import_finished(&finished);
        let cmds = harness.drain_commands();

        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(harness.controller.capture.active);
        assert!(!harness.controller.ctx.auto_start.is_waiting_for_models());
        let (state, _, _) = last_tray_update(&cmds).expect("tray updated to Monitoring");
        assert_eq!(state, TrayState::Monitoring);
        let notes = collect_notifications(&cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].title, "Offline Models Imported");
        assert!(notes[0].body.contains(AUTO_START_LISTENING_NOTE));
    }

    #[test]
    fn model_downloads_are_blocked_while_offline_import_is_active() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.controller.ctx.active_import = Some(ActiveOfflineImport {
            id: 99,
            handle: None,
        });

        // 1. User-triggered download emits an Info notification and does not spawn a download.
        let user_cmds = harness.send_event(UiEvent::DownloadModel("streaming-en".to_owned()));
        assert!(
            harness.controller.download_starter.started.is_empty(),
            "user download must not spawn while offline import is active"
        );
        assert!(harness.controller.ctx.active_downloads.is_empty());
        let notes = collect_notifications(&user_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Info);
        assert_eq!(notes[0].title, "Offline Import In Progress");
        assert!(
            notes[0]
                .body
                .contains("Wait for the current offline model import")
        );

        // 2. Automatic silent VAD download returns false quietly without spawning or extra info.
        let auto_started = harness
            .controller
            .start_model_download(SILERO_VAD_PROFILE_ID, false);
        assert!(!auto_started);
        assert!(
            harness.controller.download_starter.started.is_empty(),
            "automatic VAD download must not spawn while offline import is active"
        );
        assert!(harness.drain_commands().is_empty());
    }

    #[test]
    fn active_asr_becoming_ready_while_auto_vad_downloads_clears_stale_error_to_idle() {
        // 1. Set Active on an installed ASR while auto-VAD is still downloading.
        let mut set_active_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        set_active_harness.install_profile("streaming-en");
        let _ = set_active_harness.run_startup();
        assert!(matches!(
            set_active_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        assert!(
            set_active_harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID)
        );
        assert!(
            set_active_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );

        let set_cmds = set_active_harness.send_set_active("streaming-en");
        assert_eq!(
            set_active_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            set_active_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models(),
            "clearing stale error must keep waiting_for_models armed"
        );
        assert!(
            !set_active_harness
                .controller
                .ctx
                .auto_start
                .is_manually_paused(),
            "clearing stale error must not set manual pause"
        );
        let (state, mode, tooltip) =
            last_tray_update(&set_cmds).expect("tray updated after Set Active");
        assert_eq!(state, TrayState::Idle);
        assert_eq!(mode, Some(ListeningMode::VoiceActivated));
        assert_eq!(
            tooltip,
            format_tray_tooltip_downloading_vad(set_active_harness.controller.coordinator.config())
        );

        // Once the in-flight VAD download finishes, Monitoring still auto-starts cleanly.
        let _ = set_active_harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            set_active_harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(set_active_harness.controller.capture.active);

        // 2. Completing an explicit ASR download while auto-VAD is still downloading.
        let mut dl_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        let _ = dl_harness.run_startup();
        assert!(matches!(
            dl_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        let dl_cmds = dl_harness.complete_download(DEFAULT_ASR_PROFILE_ID);
        assert_eq!(
            dl_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(dl_harness.controller.ctx.auto_start.is_waiting_for_models());
        assert!(!dl_harness.controller.ctx.auto_start.is_manually_paused());
        let (dl_state, _, dl_tooltip) =
            last_tray_update(&dl_cmds).expect("tray updated after ASR download");
        assert_eq!(dl_state, TrayState::Idle);
        assert_eq!(
            dl_tooltip,
            format_tray_tooltip_downloading_vad(dl_harness.controller.coordinator.config())
        );

        // 3. Completing an offline import of the active ASR while auto-VAD is still downloading.
        let mut import_harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        let _ = import_harness.run_startup();
        assert!(matches!(
            import_harness.controller.coordinator.state(),
            ListeningState::Error { .. }
        ));
        let import_cmds = import_harness.complete_offline_import(&[DEFAULT_ASR_PROFILE_ID]);
        assert_eq!(
            import_harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            import_harness
                .controller
                .ctx
                .auto_start
                .is_waiting_for_models()
        );
        assert!(
            !import_harness
                .controller
                .ctx
                .auto_start
                .is_manually_paused()
        );
        let (imp_state, _, imp_tooltip) =
            last_tray_update(&import_cmds).expect("tray updated after ASR offline import");
        assert_eq!(imp_state, TrayState::Idle);
        assert_eq!(
            imp_tooltip,
            format_tray_tooltip_downloading_vad(import_harness.controller.coordinator.config())
        );
    }

    #[test]
    fn wm_close_cleanly_exits_desktop_ui_loop_and_releases_single_instance_mutex() {
        use std::time::{Instant, SystemTime, UNIX_EPOCH};

        use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
        use windows::Win32::System::Threading::GetCurrentThreadId;
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumThreadWindows, GetClassNameW, PostMessageW, WM_CLOSE,
        };
        use windows::core::BOOL;

        struct ThreadWindowSearch {
            target_class: &'static str,
            found: Option<HWND>,
        }

        unsafe extern "system" fn enum_thread_window_by_class(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let mut class_buf = [0_u16; 128];
            // SAFETY: `hwnd` is a valid window enumerated by `EnumThreadWindows` and `class_buf`
            // is a writable UTF-16 buffer.
            let len = unsafe { GetClassNameW(hwnd, &mut class_buf) };
            if len <= 0 {
                return BOOL(1);
            }
            let len = usize::try_from(len).unwrap_or(0).min(class_buf.len());
            let class_name = String::from_utf16_lossy(&class_buf[..len]);

            // SAFETY: `lparam` points to `ThreadWindowSearch` on the caller's stack for the
            // synchronous duration of `EnumThreadWindows`.
            let search = unsafe { &mut *(lparam.0 as *mut ThreadWindowSearch) };
            if class_name == search.target_class {
                search.found = Some(hwnd);
                return BOOL(0);
            }
            BOOL(1)
        }

        fn find_thread_window_by_class(thread_id: u32, target_class: &'static str) -> Option<HWND> {
            let mut search = ThreadWindowSearch {
                target_class,
                found: None,
            };
            let lparam = LPARAM((&raw mut search) as isize);
            // SAFETY: `enum_thread_window_by_class` runs synchronously inside `EnumThreadWindows`
            // while `search` remains valid and uniquely referenced by this call.
            let _ =
                unsafe { EnumThreadWindows(thread_id, Some(enum_thread_window_by_class), lparam) };
            search.found
        }

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let mutex_name = format!(
            "Local\\AudexWmCloseShutdownTest_{}_{}",
            std::process::id(),
            nonce
        );

        let instance_guard = match SingleInstanceGuard::acquire_named(&mutex_name)
            .expect("acquire throwaway single-instance mutex")
        {
            SingleInstanceAcquisition::Primary(guard) => guard,
            SingleInstanceAcquisition::AlreadyRunning => {
                panic!("throwaway single-instance mutex unexpectedly already held");
            }
        };
        assert!(matches!(
            SingleInstanceGuard::acquire_named(&mutex_name).expect("duplicate check"),
            SingleInstanceAcquisition::AlreadyRunning
        ));

        let temp_dir = tempfile::tempdir().expect("create throwaway output dir");
        let (ui_handle, ui_loop_rx, ui_event_tx, ui_event_rx) = UiHandle::create_channels(16);
        let ui_config = DesktopUiConfig {
            initial_config: AppConfig::default(),
            default_output_dir: temp_dir.path().to_path_buf(),
            initial_tray_state: TrayState::Idle,
            initial_tooltip: "Audex — WM_CLOSE Shutdown Test".to_owned(),
        };

        let (tid_tx, tid_rx) = bounded::<u32>(1);
        let (done_tx, done_rx) = bounded::<std::result::Result<(), audex_ui::UiError>>(1);
        let ui_thread = thread::Builder::new()
            .name("audex-ui-wm-close-test".to_owned())
            .spawn(move || {
                // SAFETY: `GetCurrentThreadId` has no preconditions and returns the OS thread ID.
                let thread_id = unsafe { GetCurrentThreadId() };
                let _ = tid_tx.send(thread_id);
                let result = run_desktop_ui_loop(ui_config, ui_loop_rx, ui_event_tx);
                let _ = done_tx.send(result);
            })
            .expect("spawn desktop UI test thread");

        let ui_thread_id = tid_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("receive UI thread ID");

        let find_deadline = Instant::now() + Duration::from_secs(5);
        let tray_hwnd = loop {
            if let Some(hwnd) =
                find_thread_window_by_class(ui_thread_id, "AudexTrayHostWindowClass")
            {
                break hwnd;
            }
            if let Ok(early_result) = done_rx.try_recv() {
                panic!("desktop UI loop exited before creating tray window: {early_result:?}");
            }
            assert!(
                Instant::now() < find_deadline,
                "timed out waiting for AudexTrayHostWindowClass on test UI thread"
            );
            thread::sleep(Duration::from_millis(10));
        };

        // Post `WM_CLOSE` exclusively to our test UI thread's tray host window (never touching any
        // live Audex instance on the host machine).
        // SAFETY: `tray_hwnd` belongs to our spawned `ui_thread` and `PostMessageW` is thread-safe.
        unsafe { PostMessageW(Some(tray_hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) }
            .expect("post WM_CLOSE to test tray host window");

        let event_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let remaining = event_deadline.saturating_duration_since(Instant::now());
            let event = ui_event_rx
                .recv_timeout(remaining)
                .expect("expected UiEvent::ExitRequested after WM_CLOSE");
            if event == UiEvent::ExitRequested {
                break;
            }
        }

        // Mirror `RuntimeController::shutdown` by signaling `ui_handle.quit()`.
        ui_handle.quit().expect("signal UI loop quit");

        let loop_result = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("desktop UI loop must exit within 5 seconds after WM_CLOSE");
        loop_result.expect("desktop UI loop should exit cleanly");
        ui_thread.join().expect("join desktop UI test thread");

        // Mirror `run_desktop_runtime` releasing the single-instance mutex after loop teardown.
        drop(instance_guard);

        let reacquired = SingleInstanceGuard::acquire_named(&mutex_name)
            .expect("re-acquire single-instance mutex after shutdown");
        assert!(
            matches!(reacquired, SingleInstanceAcquisition::Primary(_)),
            "single-instance mutex must be released immediately after WM_CLOSE shutdown"
        );
    }

    #[test]
    fn open_transcript_file_event_invokes_transcript_opener_with_exact_path() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        let expected_path =
            PathBuf::from(r"C:\Users\tester\Documents\Audex Transcripts\202612151930 Sync.txt");

        let commands = harness.send_event(UiEvent::OpenTranscriptFile(expected_path.clone()));

        assert_eq!(
            harness.controller.transcript_opener.opened_paths,
            vec![expected_path]
        );
        assert!(
            collect_notifications(&commands).is_empty(),
            "successful transcript reveal must not emit warning notifications"
        );
    }

    #[test]
    fn open_transcript_file_failure_emits_warning_notification_with_no_action() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());
        harness.controller.transcript_opener.open_error =
            Some("transcript and parent folder do not exist".to_owned());
        let missing_path =
            PathBuf::from(r"C:\Users\tester\Documents\Audex Transcripts\missing.txt");

        let commands = harness.send_event(UiEvent::OpenTranscriptFile(missing_path.clone()));

        assert_eq!(
            harness.controller.transcript_opener.opened_paths,
            vec![missing_path.clone()]
        );
        let notes = collect_notifications(&commands);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Warning);
        assert_eq!(notes[0].title, "Unable to Open Transcript");
        assert!(notes[0].body.contains(&missing_path.display().to_string()));
        assert!(
            notes[0]
                .body
                .contains("transcript and parent folder do not exist")
        );
        assert_eq!(notes[0].action, None);
    }

    #[test]
    fn auto_listen_idle_worker_respawn_deduplicates_gpu_fallback_warning_until_model_or_ep_changes()
    {
        use audex_core::catalog::ExecutionProvider;
        use audex_core::pipeline::MAX_GPU_FALLBACK_BODY_CHARS;
        use audex_core::ports::AudioSource;

        let mut cfg = AppConfig {
            listening_mode: ListeningMode::VoiceActivated,
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };
        cfg.set_active_model_profile("whisper-base-fp32-gpu")
            .expect("select whisper-base-fp32-gpu");

        let mut harness = TestRuntimeHarness::with_fakes(cfg.clone());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile("whisper-base-fp32-gpu");
        harness.install_profile("parakeet-tdt-0.6b-v3-int8");
        harness.controller.vad_handle.set_speech_probability(0.92);
        harness
            .controller
            .coordinator
            .inference_mut()
            .fallback_on_each_start = Some(
            "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder."
                .to_owned(),
        );

        let startup_cmds = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );
        assert!(
            collect_notifications(&startup_cmds).is_empty(),
            "startup with ready models must be silent"
        );

        let speech_frame = |timestamp_ms: u64| DualAudioFrame {
            source: AudioSource::Mic,
            samples: vec![0.35_f32; 512],
            sample_rate_hz: 16_000,
            rms_dbfs: -15.0,
            timestamp_ms,
        };

        // 1. Speech onset #1 (4 consecutive frames) spawns worker -> emits one concise DirectML hybrid fallback notice.
        for idx in 0_u64..4 {
            harness
                .controller
                .handle_audio_frame(speech_frame(1_000 + idx * 32));
        }
        let first_cmds = harness.drain_commands();
        let first_notes = collect_notifications(&first_cmds);
        assert_eq!(first_notes.len(), 1, "expected 1 warning: {first_notes:?}");
        assert_eq!(first_notes[0].level, NotificationLevel::Warning);
        assert_eq!(first_notes[0].title, "Switched Inference to DirectML");
        assert!(first_notes[0].body.chars().count() <= MAX_GPU_FALLBACK_BODY_CHARS);
        assert!(first_notes[0].body.contains("cudnn64_9.dll"));
        assert!(
            first_notes[0]
                .body
                .ends_with("Continuing with DirectML encoder + CPU decoder.")
        );

        // 2. Silence closes session and idle timeout shuts down worker (0 MB VRAM).
        let close = harness
            .controller
            .coordinator
            .on_tick(32_000)
            .expect("silence timeout");
        let idle = harness
            .controller
            .coordinator
            .on_tick(65_000)
            .expect("idle timeout");
        assert!(close.close_session && idle.shutdown_worker);
        assert!(
            !harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        let _ = harness.drain_commands();

        // 3. Speech onset #2 (4 consecutive frames) respawns worker -> fallback notice deduplicates for unchanged (model, EP).
        for idx in 0_u64..4 {
            harness
                .controller
                .handle_audio_frame(speech_frame(70_000 + idx * 32));
        }
        let respawn_cmds = harness.drain_commands();
        let respawn_notes = collect_notifications(&respawn_cmds);
        assert_eq!(
            harness.controller.coordinator.inference_mut().start_count,
            2
        );
        assert!(
            respawn_notes.is_empty(),
            "respawn after idle exit must not spam duplicate warnings: {respawn_notes:?}"
        );

        // 4. Switching execution_provider via SaveConfig resets deduplication and notifies once.
        harness
            .controller
            .coordinator
            .inference_mut()
            .fallback_on_each_start = Some("DirectML device unavailable".to_owned());
        let ep_cmds = harness.send_event(UiEvent::SaveConfig(AppConfig {
            execution_provider: ExecutionProvider::DirectMl,
            ..cfg
        }));
        let ep_notes = collect_notifications(&ep_cmds);
        assert_eq!(
            ep_notes.len(),
            1,
            "expected 1 warning after EP switch: {ep_notes:?}"
        );
        assert_eq!(ep_notes[0].title, "Switched Inference to CPU");
        assert!(ep_notes[0].body.contains("DirectML device unavailable"));
        assert!(ep_notes[0].body.ends_with("Continuing on CPU."));

        // 5. Switching active_model_profile via SetActiveModel resets deduplication again.
        let model_cmds = harness.send_set_active("parakeet-tdt-0.6b-v3-int8");
        let model_notes = collect_notifications(&model_cmds);
        assert_eq!(
            harness.controller.coordinator.inference_mut().start_count,
            4
        );
        assert_eq!(
            model_notes.len(),
            1,
            "expected 1 warning after model switch: {model_notes:?}"
        );
        assert_eq!(model_notes[0].title, "Switched Inference to CPU");
    }

    #[test]
    fn repro_push_live_audio_levels_suppresses_sub_decibel_noise_jitter_ui_wakeups() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            LiveAudioLevels {
                mic_dbfs: -54.12,
                system_dbfs: -96.0,
                mic_device: Some("USB Mic".to_owned()),
                system_device: Some("Speakers".to_owned()),
            },
        );
        assert!(
            harness.loop_rx.take_latest_audio_levels().is_some(),
            "initial live audio levels snapshot must be delivered to the UI"
        );

        for jitter_dbfs in [-54.18_f32, -54.09_f32, -54.24_f32] {
            push_live_audio_levels_from_levels(
                &mut harness.controller.ctx,
                true,
                LiveAudioLevels {
                    mic_dbfs: jitter_dbfs,
                    system_dbfs: -96.0,
                    mic_device: Some("USB Mic".to_owned()),
                    system_device: Some("Speakers".to_owned()),
                },
            );
            assert!(
                harness.loop_rx.take_latest_audio_levels().is_none(),
                "sub-decibel ambient floor jitter ({jitter_dbfs} dBFS) must not trigger a UI wakeup"
            );
        }
    }

    #[test]
    fn push_live_audio_levels_propagates_visible_dbfs_device_and_recovery_changes() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let base = LiveAudioLevels {
            mic_dbfs: -54.12,
            system_dbfs: -96.0,
            mic_device: Some("USB Mic".to_owned()),
            system_device: Some("Speakers".to_owned()),
        };
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, base.clone());
        let initial = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("initial snapshot must be pushed");
        assert_eq!(initial.mic_device_name, "USB Mic");
        assert_eq!(initial.system_device_name, "Speakers");

        // 1. Meter-percent-only change (-54.12 -> -54.4 keeps rounded -54 dBFS, changes 10% -> 9%).
        let meter_change = LiveAudioLevels {
            mic_dbfs: -54.4,
            ..base.clone()
        };
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, meter_change.clone());
        let updated_meter = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("visible meter percent change must wake UI");
        assert!((updated_meter.mic_dbfs - -54.4).abs() < f32::EPSILON);

        // 2. Visible rounded dBFS change (-54.4 -> -52.0).
        let db_change = LiveAudioLevels {
            mic_dbfs: -52.0,
            ..meter_change
        };
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, db_change.clone());
        let updated_db = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("visible rounded dBFS change must wake UI");
        assert!((updated_db.mic_dbfs - -52.0).abs() < f32::EPSILON);

        // 3. System playback dBFS change (-96.0 -> -24.0).
        let sys_db_change = LiveAudioLevels {
            system_dbfs: -24.0,
            ..db_change
        };
        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            sys_db_change.clone(),
        );
        let updated_sys_db = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("visible system dBFS change must wake UI");
        assert!((updated_sys_db.system_dbfs - -24.0).abs() < f32::EPSILON);

        // 4. Device name change (mic and system).
        let device_change = LiveAudioLevels {
            mic_device: Some("Headset Mic".to_owned()),
            ..sys_db_change
        };
        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            device_change.clone(),
        );
        let updated_mic_dev = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("mic device name change must wake UI");
        assert_eq!(updated_mic_dev.mic_device_name, "Headset Mic");

        let sys_device_change = LiveAudioLevels {
            system_device: Some("HDMI Monitor".to_owned()),
            ..device_change
        };
        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            sys_device_change.clone(),
        );
        let updated_sys_dev = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("system device name change must wake UI");
        assert_eq!(updated_sys_dev.system_device_name, "HDMI Monitor");

        // 5. Recovery status change.
        harness.controller.ctx.recovery_status = "Mic reconnected (Headset Mic)".to_owned();
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, sys_device_change);
        let updated_recovery = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("recovery status change must wake UI");
        assert_eq!(
            updated_recovery.recovery_status,
            "Mic reconnected (Headset Mic)"
        );
    }

    #[test]
    fn push_live_audio_levels_sanitizes_non_finite_and_uses_ties_to_even_rounding() {
        let mut harness = TestRuntimeHarness::with_fakes(AppConfig::default());

        let active = LiveAudioLevels {
            mic_dbfs: -30.0,
            system_dbfs: -24.0,
            mic_device: Some("Headset Mic".to_owned()),
            system_device: Some("HDMI Monitor".to_owned()),
        };
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, active);
        assert!(harness.loop_rx.take_latest_audio_levels().is_some());

        // 1. Non-finite dBFS values are sanitized to -96.0 in the emitted snapshot so UI never
        //    renders "NaN dBFS" or "-inf dBFS", and subsequent -96.0 silence deduplicates cleanly.
        let nan_levels = LiveAudioLevels {
            mic_dbfs: f32::NAN,
            system_dbfs: f32::NEG_INFINITY,
            mic_device: Some("Headset Mic".to_owned()),
            system_device: Some("HDMI Monitor".to_owned()),
        };
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, nan_levels.clone());
        let sanitized = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("transition from active levels to non-finite silence must push once");
        assert!(
            (sanitized.mic_dbfs - -96.0).abs() < f32::EPSILON,
            "NaN mic_dbfs must be sanitized to -96.0, got {}",
            sanitized.mic_dbfs
        );
        assert!(
            (sanitized.system_dbfs - -96.0).abs() < f32::EPSILON,
            "-inf system_dbfs must be sanitized to -96.0, got {}",
            sanitized.system_dbfs
        );
        push_live_audio_levels_from_levels(&mut harness.controller.ctx, true, nan_levels);
        assert!(
            harness.loop_rx.take_latest_audio_levels().is_none(),
            "repeated non-finite dBFS values must not cause endless UI wakeups"
        );
        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            LiveAudioLevels {
                mic_dbfs: -96.0,
                system_dbfs: -96.0,
                mic_device: Some("Headset Mic".to_owned()),
                system_device: Some("HDMI Monitor".to_owned()),
            },
        );
        assert!(
            harness.loop_rx.take_latest_audio_levels().is_none(),
            "finite -96.0 silence following sanitized non-finite silence must deduplicate cleanly"
        );

        // 2. Half-to-even rounding consistency with Rust `{dbfs:.0}` formatting:
        //    -54.5 formats as "-54" and -54.6 formats as "-55" while both map to 9% meter width,
        //    so transitioning -54.5 -> -54.6 MUST emit a UI update.
        assert_eq!(format!("{:.0}", -54.5_f32), "-54");
        assert_eq!(format!("{:.0}", -54.6_f32), "-55");
        assert_eq!(dbfs_to_meter_percent(-54.5), dbfs_to_meter_percent(-54.6));
        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            LiveAudioLevels {
                mic_dbfs: -54.5,
                system_dbfs: -96.0,
                mic_device: Some("Headset Mic".to_owned()),
                system_device: Some("HDMI Monitor".to_owned()),
            },
        );
        let half_even = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("-54.5 dBFS transition must push");
        assert!((half_even.mic_dbfs - -54.5).abs() < f32::EPSILON);

        push_live_audio_levels_from_levels(
            &mut harness.controller.ctx,
            true,
            LiveAudioLevels {
                mic_dbfs: -54.6,
                system_dbfs: -96.0,
                mic_device: Some("Headset Mic".to_owned()),
                system_device: Some("HDMI Monitor".to_owned()),
            },
        );
        let rounded_down = harness
            .loop_rx
            .take_latest_audio_levels()
            .expect("-54.5 (-54 dBFS) -> -54.6 (-55 dBFS) must emit a UI update");
        assert!((rounded_down.mic_dbfs - -54.6).abs() < f32::EPSILON);
    }

    #[test]
    fn set_active_large_gpu_models_persists_tier_preserves_drafts_and_resets_fallback_dedup() {
        use audex_core::catalog::ExecutionProvider;
        use audex_core::ports::AudioSource;

        let mut cfg = AppConfig {
            listening_mode: ListeningMode::VoiceActivated,
            execution_provider: ExecutionProvider::Cuda,
            subtitle_font_size: 22,
            session_silence_timeout_secs: 45,
            ..AppConfig::default()
        };
        cfg.set_active_model_profile("whisper-base-fp32-gpu")
            .expect("select whisper-base-fp32-gpu");

        let mut harness = TestRuntimeHarness::with_fakes(cfg);
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile("whisper-base-fp32-gpu");
        harness.install_profile("distil-whisper-large-v3.5-fp32-gpu");
        harness.install_profile("whisper-large-v3-fp32-gpu");
        harness.controller.vad_handle.set_speech_probability(0.92);
        harness
            .controller
            .coordinator
            .inference_mut()
            .fallback_on_each_start = Some(
            "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder."
                .to_owned(),
        );

        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring
        );

        let speech_frame = |timestamp_ms: u64| DualAudioFrame {
            source: AudioSource::Mic,
            samples: vec![0.35_f32; 512],
            sample_rate_hz: 16_000,
            rms_dbfs: -15.0,
            timestamp_ms,
        };

        // 1. Live Set Active to Distil-Whisper Large v3.5 persists LargeGpu tier and preserves
        //    unsaved draft edits (never emits UiCommand::UpdateConfig).
        let distil_cmds = harness.send_set_active("distil-whisper-large-v3.5-fp32-gpu");
        harness.assert_persisted_and_live_profile(
            "distil-whisper-large-v3.5-fp32-gpu",
            ModelTier::LargeGpu,
        );
        let persisted_distil = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config after Distil-Whisper Set Active");
        assert_eq!(persisted_distil.subtitle_font_size, 22);
        assert_eq!(persisted_distil.session_silence_timeout_secs, 45);
        assert!(distil_cmds.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateActiveModelProfile(id) if id == "distil-whisper-large-v3.5-fp32-gpu"
        )));
        assert!(
            !distil_cmds
                .iter()
                .any(|cmd| matches!(cmd, UiCommand::UpdateConfig(_)))
        );
        assert!(distil_cmds.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateTrayState { tooltip, .. }
                if tooltip.contains("Distil-Whisper Large v3.5")
        )));

        // 2. Speech onset #1 spawns worker -> emits one GPU fallback notice; idle exit + respawn
        //    deduplicates for unchanged (distil-whisper-large-v3.5-fp32-gpu, Cuda).
        for idx in 0_u64..4 {
            harness
                .controller
                .handle_audio_frame(speech_frame(1_000 + idx * 32));
        }
        let onset1_cmds = harness.drain_commands();
        let onset1_notes = collect_notifications(&onset1_cmds);
        assert_eq!(onset1_notes.len(), 1);
        assert_eq!(onset1_notes[0].title, "Switched Inference to DirectML");

        let close = harness
            .controller
            .coordinator
            .on_tick(50_000)
            .expect("silence timeout");
        let idle = harness
            .controller
            .coordinator
            .on_tick(70_000)
            .expect("idle timeout");
        assert!(close.close_session && idle.shutdown_worker);
        let _ = harness.drain_commands();

        for idx in 0_u64..4 {
            harness
                .controller
                .handle_audio_frame(speech_frame(80_000 + idx * 32));
        }
        let respawn_cmds = harness.drain_commands();
        let respawn_notes = collect_notifications(&respawn_cmds);
        assert!(
            respawn_notes.is_empty(),
            "idle respawn on same Large GPU profile must deduplicate fallback notice: {respawn_notes:?}"
        );

        // 3. Live Set Active to Whisper Large v3 persists LargeGpu tier, keeps drafts intact,
        //    and resets GPU fallback deduplication so the newly chosen profile reports once.
        let large_cmds = harness.send_set_active("whisper-large-v3-fp32-gpu");
        harness.assert_persisted_and_live_profile("whisper-large-v3-fp32-gpu", ModelTier::LargeGpu);
        assert!(large_cmds.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateActiveModelProfile(id) if id == "whisper-large-v3-fp32-gpu"
        )));
        assert!(
            !large_cmds
                .iter()
                .any(|cmd| matches!(cmd, UiCommand::UpdateConfig(_)))
        );
        assert!(large_cmds.iter().any(|cmd| matches!(
            cmd,
            UiCommand::UpdateTrayState { tooltip, .. } if tooltip.contains("Whisper Large v3")
        )));
        let large_notes = collect_notifications(&large_cmds);
        assert_eq!(
            large_notes.len(),
            1,
            "switching to Whisper Large v3 must reset GPU fallback deduplication: {large_notes:?}"
        );
        assert_eq!(large_notes[0].title, "Switched Inference to DirectML");
    }

    #[test]
    fn missing_active_large_gpu_model_never_auto_downloads_and_names_distil_whisper() {
        for mode in [ListeningMode::VoiceActivated, ListeningMode::AlwaysOn] {
            let mut cfg = AppConfig {
                listening_mode: mode,
                ..AppConfig::default()
            };
            cfg.set_active_model_profile("distil-whisper-large-v3.5-fp32-gpu")
                .expect("select distil-whisper-large-v3.5-fp32-gpu");

            let mut harness = TestRuntimeHarness::with_fakes(cfg);
            let cmds = harness.run_startup();

            let expected_downloads = if mode == ListeningMode::VoiceActivated {
                vec![SILERO_VAD_PROFILE_ID.to_owned()]
            } else {
                Vec::new()
            };
            assert_eq!(
                harness.controller.download_starter.started, expected_downloads,
                "large-GPU ASR profile must never auto-download in {mode:?}"
            );
            assert!(matches!(
                harness.controller.coordinator.state(),
                ListeningState::Error { .. }
            ));
            assert!(!harness.controller.capture.active);

            let notes = collect_notifications(&cmds);
            assert_eq!(notes.len(), 1);
            assert_eq!(notes[0].level, NotificationLevel::Error);
            assert_eq!(notes[0].title, "Models Required");
            assert!(
                notes[0].body.contains("Distil-Whisper Large v3.5"),
                "Models Required must name Distil-Whisper Large v3.5 in {mode:?}, got: {}",
                notes[0].body
            );
        }
    }

    #[test]
    fn startup_on_nvidia_without_cuda_pack_never_auto_downloads_cuda_and_updates_ui() {
        for mode in [ListeningMode::VoiceActivated, ListeningMode::AlwaysOn] {
            let cfg = AppConfig {
                listening_mode: mode,
                ..AppConfig::default()
            };
            let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
                cfg,
                FakeHardwareProber::nvidia_not_installed(),
            );
            harness.install_profile(SILERO_VAD_PROFILE_ID);
            harness.install_profile(DEFAULT_ASR_PROFILE_ID);

            let cmds = harness.run_startup();
            assert_eq!(
                harness.controller.cuda_manager.install_starts, 0,
                "startup in {mode:?} must NEVER initiate CUDA runtime download"
            );
            assert_eq!(
                harness.controller.cuda_manager.offline_imports,
                Vec::<PathBuf>::new()
            );

            let hw = last_hardware_update(&cmds)
                .expect("startup must push UpdateHardwareStatus to Settings UI");
            assert!(hw.has_nvidia_gpu);
            assert!(hw.has_nvidia_driver);
            assert!(hw.directml_available);
            assert_eq!(hw.cuda_runtime, CudaRuntimeState::NotInstalled);

            // Toggling StartListening / RebuildCache must also never trigger CUDA downloads.
            let _ = harness.send_event(UiEvent::StopListening);
            let _ = harness.send_event(UiEvent::StartListening);
            assert_eq!(harness.controller.cuda_manager.install_starts, 0);
        }
    }

    #[test]
    fn duplicate_install_and_offline_import_while_installing_are_deduplicated_and_preserve_progress()
     {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_not_installed(),
        );

        let first_cmds = harness.send_event(UiEvent::InstallCudaRuntime);
        assert_eq!(harness.controller.cuda_manager.install_starts, 1);
        assert!(
            last_hardware_update(&first_cmds).is_some_and(|hw| hw.cuda_runtime.is_installing())
        );

        // Push mid-download progress.
        let live_state = CudaRuntimeState::Installing {
            stage: "Downloading archive 3/5 (NVIDIA cuBLAS)".to_owned(),
            archive_index: 3,
            archive_count: 5,
            bytes_downloaded: 500_000_000,
            total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
        };
        let prog_cmds = harness.push_cuda_progress(live_state.clone());
        assert_eq!(
            last_hardware_update(&prog_cmds).map(|hw| &hw.cuda_runtime),
            Some(&live_state)
        );

        // Duplicate InstallCudaRuntime, ImportCudaRuntimeOffline, and DeleteCudaRuntime are
        // ignored while the active install is in flight.
        let _ = harness.send_event(UiEvent::InstallCudaRuntime);
        let _ = harness.send_event(UiEvent::ImportCudaRuntimeOffline(PathBuf::from(
            r"C:\OfflineCuda",
        )));
        let _ = harness.send_event(UiEvent::DeleteCudaRuntime);
        assert_eq!(harness.controller.cuda_manager.install_starts, 1);
        assert_eq!(
            harness.controller.cuda_manager.offline_imports,
            Vec::<PathBuf>::new()
        );
        assert_eq!(harness.controller.cuda_manager.delete_calls, 0);

        // Opening Settings while installing must preserve live progress rather than clobbering it.
        let open_cmds = harness.send_event(UiEvent::OpenSettings);
        assert_eq!(
            last_hardware_update(&open_cmds).map(|hw| &hw.cuda_runtime),
            Some(&live_state)
        );
    }

    #[test]
    fn install_and_offline_import_rejected_cleanly_on_non_nvidia_or_missing_driver() {
        for (label, prober, expected_title) in [
            (
                "non-NVIDIA AMD",
                FakeHardwareProber::non_nvidia_amd(),
                "CUDA Runtime Unavailable",
            ),
            (
                "NVIDIA missing driver",
                FakeHardwareProber::nvidia_no_driver(),
                "NVIDIA Driver Required",
            ),
        ] {
            let mut harness =
                TestRuntimeHarness::with_fakes_and_hardware(AppConfig::default(), prober);
            let install_cmds = harness.send_event(UiEvent::InstallCudaRuntime);
            assert_eq!(
                harness.controller.cuda_manager.install_starts, 0,
                "{label} must reject InstallCudaRuntime"
            );
            let install_notes = collect_notifications(&install_cmds);
            assert_eq!(install_notes.len(), 1);
            assert_eq!(install_notes[0].title, expected_title);

            let import_cmds = harness.send_event(UiEvent::ImportCudaRuntimeOffline(PathBuf::from(
                r"C:\OfflineCuda",
            )));
            assert!(
                harness.controller.cuda_manager.offline_imports.is_empty(),
                "{label} must reject ImportCudaRuntimeOffline"
            );
            let import_notes = collect_notifications(&import_cmds);
            assert_eq!(import_notes.len(), 1);
            assert_eq!(import_notes[0].title, expected_title);
        }
    }

    #[test]
    fn cancel_cuda_runtime_install_flips_flag_and_restores_not_installed_without_error_toast() {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_not_installed(),
        );
        let _ = harness.send_event(UiEvent::InstallCudaRuntime);
        let cancel_flag = Arc::clone(
            &harness
                .controller
                .ctx
                .active_cuda_install
                .as_ref()
                .expect("active install")
                .cancel,
        );
        assert!(!cancel_flag.load(Ordering::Acquire));

        let _ = harness.send_event(UiEvent::CancelCudaRuntimeInstall);
        assert!(
            cancel_flag.load(Ordering::Acquire),
            "CancelCudaRuntimeInstall must flip cancel AtomicBool immediately"
        );

        let finish_cmds =
            harness.finish_cuda_job(CudaJobKind::Install, Err(CudaRuntimeError::Cancelled));
        assert!(harness.controller.ctx.active_cuda_install.is_none());
        assert_eq!(
            last_hardware_update(&finish_cmds).map(|hw| &hw.cuda_runtime),
            Some(&CudaRuntimeState::NotInstalled)
        );
        assert!(
            collect_notifications(&finish_cmds).is_empty(),
            "user cancellation must not show an error toast: {finish_cmds:?}"
        );
    }

    #[test]
    fn cuda_runtime_install_failure_sets_error_state_and_persists_across_open_settings() {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_not_installed(),
        );
        let _ = harness.send_event(UiEvent::InstallCudaRuntime);
        let fail_cmds = harness.finish_cuda_job(
            CudaJobKind::Install,
            Err(CudaRuntimeError::Http(
                "connection reset by peer".to_owned(),
            )),
        );
        assert!(harness.controller.ctx.active_cuda_install.is_none());
        assert!(matches!(
            last_hardware_update(&fail_cmds).map(|hw| &hw.cuda_runtime),
            Some(CudaRuntimeState::Error(msg)) if msg.contains("connection reset by peer")
        ));
        let notes = collect_notifications(&fail_cmds);
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].level, NotificationLevel::Error);
        assert_eq!(notes[0].title, "CUDA Runtime Install Failed");

        // Reopening Settings preserves the Error state so Retry + Import Offline Folder remain visible.
        let open_cmds = harness.send_event(UiEvent::OpenSettings);
        assert!(matches!(
            last_hardware_update(&open_cmds).map(|hw| &hw.cuda_runtime),
            Some(CudaRuntimeState::Error(msg)) if msg.contains("connection reset by peer")
        ));
    }

    #[test]
    fn cuda_install_and_offline_import_completion_reloads_only_auto_and_cuda_workers() {
        for (ep, expect_reload, job_kind) in [
            (ExecutionProvider::Auto, true, CudaJobKind::Install),
            (ExecutionProvider::Cuda, true, CudaJobKind::OfflineImport),
            (ExecutionProvider::DirectMl, false, CudaJobKind::Install),
            (ExecutionProvider::Cpu, false, CudaJobKind::OfflineImport),
        ] {
            let cfg = AppConfig {
                listening_mode: ListeningMode::AlwaysOn,
                execution_provider: ep,
                ..AppConfig::default()
            };
            let prober = FakeHardwareProber::nvidia_not_installed();
            let mut harness = TestRuntimeHarness::with_fakes_and_hardware(cfg, prober.clone());
            harness.install_profile(DEFAULT_ASR_PROFILE_ID);

            let _ = harness.run_startup();
            assert!(
                harness
                    .controller
                    .coordinator
                    .inference_mut()
                    .is_worker_running()
            );
            assert_eq!(
                harness.controller.coordinator.inference_mut().start_count,
                1
            );

            // Start either Install or OfflineImport.
            match job_kind {
                CudaJobKind::Install => {
                    let _ = harness.send_event(UiEvent::InstallCudaRuntime);
                }
                CudaJobKind::OfflineImport => {
                    let _ = harness.send_event(UiEvent::ImportCudaRuntimeOffline(PathBuf::from(
                        r"C:\OfflineCuda",
                    )));
                }
            }

            // Simulate pack promoted to disk and finish job.
            prober.set_cuda_state(CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            });
            let finish_cmds = harness.finish_cuda_job(job_kind, Ok(()));

            assert!(
                last_hardware_update(&finish_cmds).is_some_and(HardwareProbeResult::is_cuda_ready),
                "UI must be updated to Ready for {ep:?}/{job_kind:?}"
            );
            let notes = collect_notifications(&finish_cmds);
            assert!(
                notes.iter().any(|n| n.title == "CUDA Runtime Installed"),
                "expected 'CUDA Runtime Installed' notification, got: {notes:?}"
            );

            let expected_starts = if expect_reload { 2 } else { 1 };
            assert_eq!(
                harness.controller.coordinator.inference_mut().start_count,
                expected_starts,
                "EP {ep:?} reload expectation mismatch"
            );
            if ep == ExecutionProvider::Cuda {
                // First start fell back to Auto (pack not installed); after install, reload uses Cuda!
                assert_eq!(
                    harness.controller.coordinator.inference_mut().started_eps,
                    vec![ExecutionProvider::Auto, ExecutionProvider::Cuda]
                );
            }
        }
    }

    #[test]
    fn delete_cuda_runtime_shuts_down_worker_before_delete_and_respawns_on_bundled_fallback() {
        let cfg = AppConfig {
            listening_mode: ListeningMode::VoiceActivated,
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };
        let prober = FakeHardwareProber::nvidia_ready();
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(cfg, prober.clone());
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness.controller.vad_handle.set_speech_probability(0.95);

        // Create a real `<runtimes_dir>/cuda/dummy.dll` to verify physical deletion.
        let cuda_dir = harness.controller.ctx.runtimes_dir.join("cuda");
        fs::create_dir_all(&cuda_dir).expect("create cuda dir");
        fs::write(cuda_dir.join("dummy.dll"), b"dll").expect("write dummy dll");

        // Wire shared ordering spy onto both FakeInferenceBackend and FakeCudaRuntimeManager.
        let event_log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        harness.controller.coordinator.inference_mut().event_log = Some(Arc::clone(&event_log));
        harness.controller.cuda_manager.event_log = Some(Arc::clone(&event_log));
        harness.controller.cuda_manager.on_delete_state = Some(Arc::clone(&prober.result));

        let _ = harness.run_startup();
        // Trigger 4-frame speech onset so coordinator enters `Transcribing` with a live worker.
        for idx in 0_u64..4 {
            harness.controller.handle_audio_frame(DualAudioFrame {
                source: audex_core::ports::AudioSource::Mic,
                samples: vec![0.35_f32; 512],
                sample_rate_hz: 16_000,
                rms_dbfs: -15.0,
                timestamp_ms: 1_000 + idx * 32,
            });
        }
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Transcribing
        );
        assert!(
            harness
                .controller
                .coordinator
                .inference_mut()
                .is_worker_running()
        );
        assert_eq!(
            harness.controller.coordinator.inference_mut().started_eps,
            vec![ExecutionProvider::Cuda]
        );
        event_log.lock().expect("lock log").clear();

        let delete_cmds = harness.send_event(UiEvent::DeleteCudaRuntime);

        // CRITICAL ordering check: flush -> shutdown_worker -> delete_cuda_runtime -> ensure_started!
        assert_eq!(
            *event_log.lock().expect("lock log"),
            vec![
                "flush_session",
                "shutdown_worker",
                "delete_cuda_runtime",
                "ensure_started"
            ]
        );
        assert!(
            !cuda_dir.exists(),
            "runtimes/cuda directory must be deleted"
        );
        assert_eq!(
            last_hardware_update(&delete_cmds).map(|hw| &hw.cuda_runtime),
            Some(&CudaRuntimeState::NotInstalled)
        );
        let notes = collect_notifications(&delete_cmds);
        assert!(
            notes.iter().any(|n| n.title == "CUDA Runtime Removed"),
            "expected 'CUDA Runtime Removed' notification, got: {notes:?}"
        );
        // Respawned worker must fall back cleanly to Auto (bundled DirectML/CPU) without errors
        // and WITHOUT mutating persisted config.toml!
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Transcribing
        );
        assert_eq!(
            harness.controller.coordinator.inference_mut().started_eps,
            vec![ExecutionProvider::Cuda, ExecutionProvider::Auto]
        );
        let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config.toml");
        assert_eq!(persisted.execution_provider, ExecutionProvider::Cuda);
    }

    #[test]
    fn copied_config_with_cuda_on_unready_machine_resolves_auto_without_mutating_config() {
        for (label, prober) in [
            ("non-NVIDIA AMD", FakeHardwareProber::non_nvidia_amd()),
            (
                "NVIDIA without pack",
                FakeHardwareProber::nvidia_not_installed(),
            ),
        ] {
            let cfg = AppConfig {
                listening_mode: ListeningMode::AlwaysOn,
                execution_provider: ExecutionProvider::Cuda,
                ..AppConfig::default()
            };
            let mut harness = TestRuntimeHarness::with_fakes_and_hardware(cfg, prober);
            harness.install_profile(DEFAULT_ASR_PROFILE_ID);

            let _ = harness.run_startup();
            assert_eq!(
                harness.controller.coordinator.inference_mut().started_eps,
                vec![ExecutionProvider::Auto],
                "{label} must launch worker with effective EP Auto"
            );

            // Persisted config.toml must remain untouched (`cuda`).
            let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
                .expect("reload config.toml");
            assert_eq!(
                persisted.execution_provider,
                ExecutionProvider::Cuda,
                "{label} must never mutate config.toml on load"
            );
        }
    }

    #[test]
    fn rebuild_cache_preserves_runtimes_cuda_dir_and_keeps_hardware_status_accurate() {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_ready(),
        );
        harness.install_profile(SILERO_VAD_PROFILE_ID);
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);

        // Mark cache_dir as a valid Audex model cache so rebuild_model_cache succeeds.
        fs::write(
            harness
                .controller
                .ctx
                .cache_dir
                .join(audex_core::cache::CACHE_MARKER_FILE),
            b"audex-cache-v1\n",
        )
        .expect("create cache marker");

        // Place sentinel CUDA runtime files under `<runtimes_dir>/cuda/`.
        let cuda_dir = harness.controller.ctx.runtimes_dir.join("cuda");
        fs::create_dir_all(&cuda_dir).expect("create cuda dir");
        let sentinel = cuda_dir.join("onnxruntime_providers_cuda.dll");
        fs::write(&sentinel, b"sentinel-cuda-pack").expect("write sentinel");

        let cmds = harness.send_event(UiEvent::RebuildCache);

        assert!(
            sentinel.is_file(),
            "RebuildCache must NEVER touch runtimes/cuda"
        );
        assert!(
            !harness
                .controller
                .ctx
                .cache_dir
                .join(DEFAULT_ASR_PROFILE_ID)
                .exists(),
            "RebuildCache must clear cached model profiles"
        );
        assert!(
            last_hardware_update(&cmds).is_some_and(HardwareProbeResult::is_cuda_ready),
            "RebuildCache must keep CUDA hardware status accurate"
        );
    }

    #[test]
    fn shutdown_cancels_and_joins_in_flight_cuda_install_thread_cleanly() {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_not_installed(),
        );

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_thread = Arc::clone(&cancel);
        let thread_observed_cancel = Arc::new(AtomicBool::new(false));
        let observed_clone = Arc::clone(&thread_observed_cancel);

        let handle = thread::spawn(move || {
            while !cancel_thread.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(5));
            }
            observed_clone.store(true, Ordering::Release);
        });

        harness.controller.ctx.active_cuda_install = Some(ActiveCudaInstall {
            id: 42,
            cancel,
            shutting_down: Arc::new(AtomicBool::new(false)),
            handle: Some(handle),
            latest_state: Arc::new(Mutex::new(initial_cuda_installing_state(
                CudaJobKind::Install,
            ))),
        });

        harness.controller.shutdown();

        assert!(harness.controller.ctx.active_cuda_install.is_none());
        assert!(
            thread_observed_cancel.load(Ordering::Acquire),
            "shutdown must cancel and join any active CUDA runtime install thread"
        );
    }

    #[test]
    fn shutdown_completes_without_deadlock_when_cuda_progress_channel_is_full() {
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig::default(),
            FakeHardwareProber::nvidia_not_installed(),
        );

        // Fill `cuda_progress_rx` to 100% capacity without draining it (simulating heavy
        // 80 ms progress backpressure when ExitRequested arrives).
        for idx in 0..CUDA_PROGRESS_CAPACITY {
            let state = CudaRuntimeState::Installing {
                stage: format!("Downloading archive 1/5 (chunk {idx})"),
                archive_index: 1,
                archive_count: 5,
                bytes_downloaded: (idx as u64) * 1024,
                total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
            };
            harness
                .controller
                .ctx
                .cuda_progress_tx
                .try_send(CudaProgressUpdate { job_id: 99, state })
                .expect("progress slot must accept up to CUDA_PROGRESS_CAPACITY messages");
        }
        assert!(
            harness
                .controller
                .ctx
                .cuda_progress_tx
                .try_send(CudaProgressUpdate {
                    job_id: 99,
                    state: initial_cuda_installing_state(CudaJobKind::Install),
                })
                .is_err(),
            "cuda_progress_tx must be completely full before shutdown"
        );

        // Verify that even while `cuda_progress_rx` is completely full and undrained, the
        // dedicated `cuda_done_tx` still delivers completion without blocking!
        harness
            .controller
            .ctx
            .cuda_done_tx
            .try_send(CudaJobFinished {
                job_id: 1,
                kind: CudaJobKind::Install,
                result: Err(CudaRuntimeError::Cancelled),
            })
            .expect("dedicated cuda_done_tx must never be blocked by full progress channel");
        assert!(harness.cuda_done_rx.try_recv().is_ok());

        // Spawn a worker thread that mirrors `start_threaded_cuda_runtime_job`: keeps attempting
        // non-blocking progress sends into the full progress channel, observes `cancel`, and
        // completes cleanly on shutdown without blocking on either channel.
        let cancel = Arc::new(AtomicBool::new(false));
        let shutting_down = Arc::new(AtomicBool::new(false));
        let cancel_thread = Arc::clone(&cancel);
        let shutting_down_thread = Arc::clone(&shutting_down);
        let progress_tx = harness.controller.ctx.cuda_progress_tx.clone();
        let done_tx = harness.controller.ctx.cuda_done_tx.clone();
        let finished_flag = Arc::new(AtomicBool::new(false));
        let finished_flag_thread = Arc::clone(&finished_flag);

        let handle = thread::spawn(move || {
            while !cancel_thread.load(Ordering::Acquire) {
                let _ = progress_tx.try_send(CudaProgressUpdate {
                    job_id: 99,
                    state: initial_cuda_installing_state(CudaJobKind::Install),
                });
                thread::sleep(Duration::from_millis(2));
            }
            if !shutting_down_thread.load(Ordering::Acquire) {
                let _ = done_tx.try_send(CudaJobFinished {
                    job_id: 99,
                    kind: CudaJobKind::Install,
                    result: Err(CudaRuntimeError::Cancelled),
                });
            }
            finished_flag_thread.store(true, Ordering::Release);
        });

        harness.controller.ctx.active_cuda_install = Some(ActiveCudaInstall {
            id: 99,
            cancel,
            shutting_down,
            handle: Some(handle),
            latest_state: Arc::new(Mutex::new(initial_cuda_installing_state(
                CudaJobKind::Install,
            ))),
        });

        // Keep `cuda_progress_rx` alive and completely undrained during `shutdown()`.
        assert_eq!(harness.cuda_progress_rx.len(), CUDA_PROGRESS_CAPACITY);
        let (done_signal_tx, done_signal_rx) = bounded(1);
        let shutdown_thread = thread::spawn(move || {
            harness.controller.shutdown();
            let _ = done_signal_tx.send(harness.controller.ctx.active_cuda_install.is_none());
            // Keep receivers alive until after shutdown completes.
            drop(harness.cuda_progress_rx);
            drop(harness.cuda_done_rx);
        });

        let cleared = done_signal_rx.recv_timeout(Duration::from_secs(3)).expect(
            "shutdown() must complete promptly without deadlocking on full cuda_progress_rx",
        );
        assert!(cleared);
        shutdown_thread.join().expect("shutdown thread join");
        assert!(finished_flag.load(Ordering::Acquire));
    }

    #[test]
    fn delete_cuda_runtime_preserves_waiting_for_models_and_still_auto_starts_when_vad_finishes() {
        let prober = FakeHardwareProber::nvidia_ready();
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig {
                listening_mode: ListeningMode::VoiceActivated,
                ..AppConfig::default()
            },
            prober.clone(),
        );
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        // Leave `silero-vad-v6.3` missing so startup enters `Idle` with `WaitingForModels` armed
        // and starts the automatic background Silero VAD download.
        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );
        assert!(
            harness
                .controller
                .ctx
                .active_downloads
                .contains_key(SILERO_VAD_PROFILE_ID)
        );
        assert!(!harness.controller.capture.active);

        // Wire fake deletion to flip probed state to NotInstalled and click DeleteCudaRuntime
        // while Audex is idle and waiting for Silero VAD v6.3.
        harness.controller.cuda_manager.on_delete_state = Some(Arc::clone(&prober.result));
        let delete_cmds = harness.send_event(UiEvent::DeleteCudaRuntime);
        assert_eq!(
            last_hardware_update(&delete_cmds).map(|hw| &hw.cuda_runtime),
            Some(&CudaRuntimeState::NotInstalled)
        );
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Idle
        );

        // Completing the Silero VAD download must STILL auto-start listening (`WaitingForModels`
        // was NOT disarmed by DeleteCudaRuntime).
        let vad_cmds = harness.complete_download(SILERO_VAD_PROFILE_ID);
        assert_eq!(
            harness.controller.coordinator.state(),
            &ListeningState::Monitoring,
            "DeleteCudaRuntime while WaitingForModels must not disarm auto-start"
        );
        assert!(harness.controller.capture.active);
        let notes = collect_notifications(&vad_cmds);
        assert!(
            notes.iter().any(|n| n.title == "Model Download Complete"
                && n.body.contains(AUTO_START_LISTENING_NOTE)),
            "expected auto-start confirmation note, got: {notes:?}"
        );
    }

    #[test]
    fn save_config_after_delete_cuda_runtime_clamps_unavailable_cuda_to_auto() {
        let prober = FakeHardwareProber::nvidia_ready();
        let mut harness = TestRuntimeHarness::with_fakes_and_hardware(
            AppConfig {
                listening_mode: ListeningMode::AlwaysOn,
                execution_provider: ExecutionProvider::Cuda,
                ..AppConfig::default()
            },
            prober.clone(),
        );
        harness.install_profile(DEFAULT_ASR_PROFILE_ID);
        harness.controller.cuda_manager.on_delete_state = Some(Arc::clone(&prober.result));

        let _ = harness.run_startup();
        assert_eq!(
            harness.controller.coordinator.inference_mut().started_eps,
            vec![ExecutionProvider::Cuda]
        );

        // Delete the CUDA runtime pack; then simulate a racing SaveConfig carrying stale `Cuda`.
        let _ = harness.send_event(UiEvent::DeleteCudaRuntime);
        assert!(!harness.controller.ctx.hardware.is_cuda_ready());

        let stale_save = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            execution_provider: ExecutionProvider::Cuda,
            subtitle_font_size: 16,
            ..AppConfig::default()
        };
        let save_cmds = harness.send_event(UiEvent::SaveConfig(stale_save));

        let persisted = AppConfig::load_from_file(&harness.controller.ctx.config_path)
            .expect("reload config.toml");
        assert_eq!(
            persisted.execution_provider,
            ExecutionProvider::Auto,
            "SaveConfig must clamp unavailable Cuda to Auto before persisting config.toml"
        );
        assert_eq!(persisted.subtitle_font_size, 16);
        assert_eq!(
            harness.controller.coordinator.config().execution_provider,
            ExecutionProvider::Auto
        );
        assert!(
            save_cmds.iter().any(|cmd| matches!(
                cmd,
                UiCommand::UpdateConfig(cfg) if cfg.execution_provider == ExecutionProvider::Auto
            )),
            "SaveConfig must sync clamped Auto EP back to Settings UI: {save_cmds:?}"
        );
    }
}
