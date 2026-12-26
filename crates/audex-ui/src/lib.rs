//! Win32, Direct2D, DirectWrite, and WIC desktop UI adapter crate for Audex.
//!
//! Provides:
//! - [`overlay`]: Deterministic WARP offscreen Direct2D/DirectWrite subtitle renderer,
//!   headless [`WarpOverlayPresenter`], and live click-through [`Win32SubtitleOverlayWindow`].
//! - [`tray`]: Programmatic 5-state tray icon generator, [`Win32TrayHost`] (`Shell_NotifyIconW`,
//!   right-click context menu, balloon notifications, sleep/wake & Explorer restart handling).
//! - [`settings`]: Pure-Rust validated [`SettingsFormState`] and native Win32 3-tab
//!   [`Win32SettingsWindow`] (`General`, `Models`, `Audio & Subtitles`).
//! - Non-blocking [`UiCommand`] / [`UiEvent`] channels, coalesced high-frequency snapshots, and
//!   [`run_desktop_ui_loop`] so `audex-app` stays a thin composition root and the Win32 UI thread
//!   never blocks.

pub mod overlay;
pub mod settings;
mod settings_render;
pub mod tray;
mod win_util;

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};

use audex_core::config::{AppConfig, ListeningMode};
use audex_core::hardware::HardwareProbeResult;
use audex_core::ports::{
    OverlayPresenter, PortError, SubtitleSnapshot, TrayNotification, TrayNotifier, TrayState,
};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use tracing::warn;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, IsDialogMessageW, MSG, PostMessageW, PostQuitMessage,
    TranslateMessage,
};

pub use overlay::{
    OVERLAY_BASE_MAX_HEIGHT_DIP, OVERLAY_BASE_WIDTH_DIP, OVERLAY_SCREEN_MARGIN_DIP,
    WarpOverlayPresenter, WarpSubtitleRenderer, Win32SubtitleOverlayWindow,
    measure_overlay_surface_dip, overlay_dimensions_dip, render_subtitle_snapshot_fitted_png,
    render_subtitle_snapshot_png, render_subtitle_surface_png,
};
pub use settings::{
    AudioLevelsSnapshot, CatalogRowView, CudaPackRowView, DownloadButtonState,
    ExplorerRevealTarget, ModelInstallStatus, ModelsSelectionView, SETTINGS_LOGICAL_CLIENT_HEIGHT,
    SETTINGS_LOGICAL_CLIENT_WIDTH, SettingsFormState, SettingsTab, SettingsValidation, VadRowView,
    Win32SettingsWindow, build_explorer_select_args, compute_settings_outer_size,
    compute_settings_outer_size_for_work_area, dbfs_to_meter_percent, format_disk_size_mb,
    format_mic_meter_label, format_system_meter_label, open_folder_in_explorer, pick_folder_dialog,
    progress_percent, resolve_explorer_reveal_target, reveal_transcript_in_explorer_maximized,
    scale_logical_px,
};
pub use settings_render::render_settings_models_gpu_panel_png;
pub use tray::{
    ALL_TRAY_STATES, Win32TrayHost, create_tray_hicon, create_tray_hicon_sized,
    format_toggle_listening_label, format_tray_menu_status_header, render_tray_icon_rgba,
    render_tray_states_strip_png,
};
pub use win_util::{
    MAX_DPI, MAX_SURFACE_DIMENSION, MIN_DPI, OwnedIcon, PNG_MAGIC, UiError, decode_png_rgba,
};

use win_util::{ComGuard, WM_AUDEX_COMMAND};

/// Commands sent from background application threads to the Win32 UI message loop.
#[derive(Debug, Clone)]
pub enum UiCommand {
    /// Updates the system tray icon state, tooltip, and optionally active listening mode.
    UpdateTrayState {
        state: TrayState,
        mode: Option<ListeningMode>,
        tooltip: String,
    },
    /// Displays a non-blocking Windows tray balloon/toast notification.
    ShowNotification(TrayNotification),
    /// Updates or auto-hides the floating Direct2D subtitle overlay.
    UpdateOverlay(SubtitleSnapshot),
    /// Updates live dual-source WASAPI audio meters in `Settings -> Audio & Subtitles`.
    UpdateAudioLevels(AudioLevelsSnapshot),
    /// Replaces the full map of installed/downloading/error statuses in `Settings -> Models`.
    UpdateModelStatuses(HashMap<String, ModelInstallStatus>),
    /// Updates streaming download progress for a single model profile in `Settings -> Models`.
    UpdateDownloadProgress {
        profile_id: String,
        bytes_downloaded: u64,
        total_bytes: u64,
    },
    /// Synchronizes Settings form fields after an external or confirmed configuration save.
    UpdateConfig(AppConfig),
    /// Updates only the active ASR profile in `Settings -> Models` without overwriting unsaved
    /// draft edits on other Settings tabs.
    UpdateActiveModelProfile(String),
    /// Updates detected GPU adapter, execution provider availability, and isolated CUDA runtime
    /// pack state in `Settings -> Models`.
    UpdateHardwareStatus(HardwareProbeResult),
    /// Shows and focuses the native 3-tab Settings window.
    ShowSettingsWindow,
    /// Cleanly exits the Win32 UI message loop.
    Quit,
}

/// Non-blocking user and OS lifecycle events emitted by the Win32 UI thread to `audex-app`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiEvent {
    /// User clicked `Save` in Settings with a validated `V2` [`AppConfig`].
    SaveConfig(AppConfig),
    /// User clicked `Set Active` for an installed non-active ASR profile in `Settings -> Models`.
    SetActiveModel(String),
    /// User clicked `Download` / `Retry` for a catalog profile ID in `Settings -> Models`.
    DownloadModel(String),
    /// User clicked `Cancel` for an in-progress model download.
    CancelDownload(String),
    /// User clicked `Delete` for an installed model profile ID.
    DeleteModel(String),
    /// User selected a local folder via `Import Offline Folder...`.
    ImportOfflineFolder(PathBuf),
    /// User clicked `Rebuild Cache` in `Settings -> Models`.
    RebuildCache,
    /// User clicked `Install` or `Retry` for the isolated CUDA runtime pack in `Settings -> Models`.
    InstallCudaRuntime,
    /// User clicked `Cancel` while installing the isolated CUDA runtime pack.
    CancelCudaRuntimeInstall,
    /// User selected a local folder via `Import Offline Folder...` for the isolated CUDA runtime pack.
    ImportCudaRuntimeOffline(PathBuf),
    /// User clicked `Delete` for the installed isolated CUDA runtime pack.
    DeleteCudaRuntime,
    /// User clicked `Open Output Folder` in the tray menu (`None`) or `Open Folder` in Settings
    /// (`Some(path)` with the currently valid browsed directory or resolved default).
    OpenOutputFolder(Option<PathBuf>),
    /// User clicked a `Transcript Saved` tray notification to reveal the saved local `.txt` file
    /// in Windows File Explorer.
    OpenTranscriptFile(PathBuf),
    /// User clicked `Open Settings...` or double-clicked the system tray icon.
    OpenSettings,
    /// User clicked `Start Listening` in the tray menu.
    StartListening,
    /// User clicked `Stop Listening` in the tray menu.
    StopListening,
    /// User selected a listening mode radio item in the tray menu.
    SetMode(ListeningMode),
    /// User clicked `Exit` in the tray menu.
    ExitRequested,
    /// Windows broadcast `PBT_APMSUSPEND` (entering sleep/hibernate).
    SystemSuspended,
    /// Windows broadcast `PBT_APMRESUMEAUTOMATIC` (waking from sleep/hibernate).
    SystemResumed,
}

/// Initial state required to start the resident Win32 desktop UI message loop.
#[derive(Debug, Clone)]
pub struct DesktopUiConfig {
    pub initial_config: AppConfig,
    pub default_output_dir: PathBuf,
    pub initial_tray_state: TrayState,
    pub initial_tooltip: String,
}

#[derive(Debug)]
struct UiSharedState {
    wakeup_hwnd: AtomicIsize,
    wakeup_pending: AtomicBool,
    quit_requested: AtomicBool,
    receiver_closed: AtomicBool,
    latest_audio_levels: Mutex<Option<AudioLevelsSnapshot>>,
    latest_overlay: Mutex<Option<SubtitleSnapshot>>,
}

impl UiSharedState {
    fn new() -> Self {
        Self {
            wakeup_hwnd: AtomicIsize::new(0),
            wakeup_pending: AtomicBool::new(false),
            quit_requested: AtomicBool::new(false),
            receiver_closed: AtomicBool::new(false),
            latest_audio_levels: Mutex::new(None),
            latest_overlay: Mutex::new(None),
        }
    }

    fn bind_wakeup_hwnd(&self, hwnd: HWND) {
        self.wakeup_pending.store(false, Ordering::Release);
        self.wakeup_hwnd.store(hwnd.0 as isize, Ordering::Release);
    }

    fn clear_wakeup_hwnd(&self) {
        self.wakeup_hwnd.store(0, Ordering::Release);
        self.wakeup_pending.store(false, Ordering::Release);
    }

    fn clear_wakeup_pending(&self) {
        self.wakeup_pending.store(false, Ordering::SeqCst);
    }

    fn wake_ui_thread(&self) {
        let raw = self.wakeup_hwnd.load(Ordering::Acquire);
        if raw == 0 {
            return;
        }
        if self
            .wakeup_pending
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let hwnd = HWND(raw as *mut c_void);
        // SAFETY: `PostMessageW` is thread-safe and asynchronously wakes `GetMessageW` on the
        // UI thread; if the window is closing, Windows safely returns an error.
        if unsafe { PostMessageW(Some(hwnd), WM_AUDEX_COMMAND, WPARAM(0), LPARAM(0)) }.is_err() {
            self.wakeup_pending.store(false, Ordering::Release);
        }
    }
}

/// Drops the last `Sender<UiCommand>` BEFORE waking `GetMessageW`, guaranteeing the UI loop
/// observes `TryRecvError::Disconnected` immediately when all background [`UiHandle`] clones drop.
#[derive(Debug)]
struct UiSenderGuard {
    cmd_tx: Option<Sender<UiCommand>>,
    shared: Arc<UiSharedState>,
}

impl Drop for UiSenderGuard {
    fn drop(&mut self) {
        // Close the command channel first so the UI thread is guaranteed to observe `Disconnected`
        // once it wakes up from the posted message.
        self.cmd_tx.take();
        self.shared.wake_ui_thread();
    }
}

/// Receiver-side counterpart to [`UiHandle`] owned exclusively by [`run_desktop_ui_loop`].
///
/// Holds **no** `Sender<UiCommand>`, so dropping all background [`UiHandle`] clones (for example
/// if the coordinator thread exits or panics) immediately disconnects the channel and terminates
/// the Win32 UI message loop without deadlocking.
#[derive(Debug)]
pub struct UiLoopReceiver {
    cmd_rx: Receiver<UiCommand>,
    shared: Arc<UiSharedState>,
}

impl UiLoopReceiver {
    /// Attempts to receive the next discrete [`UiCommand`] without blocking.
    pub fn try_recv_command(&self) -> Result<UiCommand, TryRecvError> {
        self.cmd_rx.try_recv()
    }

    /// Takes the most recent coalesced subtitle overlay snapshot, if any.
    pub fn take_latest_overlay(&self) -> Option<SubtitleSnapshot> {
        self.shared
            .latest_overlay
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Takes the most recent coalesced dual-source audio level snapshot, if any.
    pub fn take_latest_audio_levels(&self) -> Option<AudioLevelsSnapshot> {
        self.shared
            .latest_audio_levels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    /// Returns `true` if [`UiHandle::quit`] has been signaled.
    pub fn is_quit_requested(&self) -> bool {
        self.shared.quit_requested.load(Ordering::Acquire)
    }

    fn bind_wakeup_hwnd(&self, hwnd: HWND) {
        self.shared.bind_wakeup_hwnd(hwnd);
    }

    fn clear_wakeup_hwnd(&self) {
        self.shared.clear_wakeup_hwnd();
    }
}

impl Drop for UiLoopReceiver {
    fn drop(&mut self) {
        self.shared.receiver_closed.store(true, Ordering::Release);
        self.shared.clear_wakeup_hwnd();
    }
}

/// Thread-safe, non-blocking handle for sending [`UiCommand`] updates to the Win32 UI thread
/// and waking `GetMessageW` immediately via `PostMessageW`.
#[derive(Debug, Clone)]
pub struct UiHandle {
    inner: Arc<UiSenderGuard>,
}

impl UiHandle {
    /// Creates bounded command and event channels along with a [`UiHandle`] and [`UiLoopReceiver`].
    pub fn create_channels(
        capacity: usize,
    ) -> (Self, UiLoopReceiver, Sender<UiEvent>, Receiver<UiEvent>) {
        let cap = capacity.max(8);
        let (cmd_tx, cmd_rx) = bounded(cap);
        let (event_tx, event_rx) = bounded(cap);
        let shared = Arc::new(UiSharedState::new());
        let handle = Self {
            inner: Arc::new(UiSenderGuard {
                cmd_tx: Some(cmd_tx),
                shared: Arc::clone(&shared),
            }),
        };
        let loop_rx = UiLoopReceiver { cmd_rx, shared };
        (handle, loop_rx, event_tx, event_rx)
    }

    /// Sends a [`UiCommand`] without blocking and posts a wakeup message to the Win32 UI loop.
    ///
    /// High-frequency [`UiCommand::UpdateOverlay`] and [`UiCommand::UpdateAudioLevels`] updates
    /// are coalesced into latest-value slots outside the bounded command queue so modal dialogs
    /// or tray menus can never saturate the channel, and [`UiCommand::Quit`] sets a dedicated
    /// atomic flag so shutdown can never be dropped.
    pub fn send(&self, command: UiCommand) -> Result<(), UiError> {
        match command {
            UiCommand::UpdateOverlay(snapshot) => self.update_overlay(snapshot),
            UiCommand::UpdateAudioLevels(levels) => self.update_audio_levels(levels),
            UiCommand::Quit => self.quit(),
            other => {
                let tx = self
                    .inner
                    .cmd_tx
                    .as_ref()
                    .ok_or_else(|| UiError::Channel("UI command channel closed".to_owned()))?;
                tx.try_send(other)
                    .map_err(|err| UiError::Channel(err.to_string()))?;
                self.inner.shared.wake_ui_thread();
                Ok(())
            }
        }
    }

    /// Updates the system tray icon state, active listening mode, and tooltip text.
    pub fn update_tray_state(
        &self,
        state: TrayState,
        mode: Option<ListeningMode>,
        tooltip: impl Into<String>,
    ) -> Result<(), UiError> {
        self.send(UiCommand::UpdateTrayState {
            state,
            mode,
            tooltip: tooltip.into(),
        })
    }

    /// Displays a non-blocking Windows tray balloon/toast notification.
    pub fn show_notification(&self, notification: TrayNotification) -> Result<(), UiError> {
        self.send(UiCommand::ShowNotification(notification))
    }

    /// Updates or hides the floating subtitle overlay (coalesced latest-value slot).
    pub fn update_overlay(&self, snapshot: SubtitleSnapshot) -> Result<(), UiError> {
        if self.inner.shared.receiver_closed.load(Ordering::Acquire) {
            return Err(UiError::Channel("UI loop receiver closed".to_owned()));
        }
        *self
            .inner
            .shared
            .latest_overlay
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot);
        self.inner.shared.wake_ui_thread();
        Ok(())
    }

    /// Updates live dual-source audio level meters in the Settings window (coalesced latest-value slot).
    pub fn update_audio_levels(&self, levels: AudioLevelsSnapshot) -> Result<(), UiError> {
        if self.inner.shared.receiver_closed.load(Ordering::Acquire) {
            return Err(UiError::Channel("UI loop receiver closed".to_owned()));
        }
        *self
            .inner
            .shared
            .latest_audio_levels
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(levels);
        self.inner.shared.wake_ui_thread();
        Ok(())
    }

    /// Updates catalog model statuses in `Settings -> Models`.
    pub fn update_model_statuses(
        &self,
        statuses: HashMap<String, ModelInstallStatus>,
    ) -> Result<(), UiError> {
        self.send(UiCommand::UpdateModelStatuses(statuses))
    }

    /// Updates streaming download progress for `profile_id` in `Settings -> Models`.
    pub fn update_download_progress(
        &self,
        profile_id: impl Into<String>,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) -> Result<(), UiError> {
        self.send(UiCommand::UpdateDownloadProgress {
            profile_id: profile_id.into(),
            bytes_downloaded,
            total_bytes,
        })
    }

    /// Updates only the active ASR profile in `Settings -> Models` without overwriting unsaved
    /// draft edits on other Settings tabs.
    pub fn update_active_model_profile(
        &self,
        profile_id: impl Into<String>,
    ) -> Result<(), UiError> {
        self.send(UiCommand::UpdateActiveModelProfile(profile_id.into()))
    }

    /// Updates detected GPU, execution provider availability, and isolated CUDA runtime pack state
    /// in `Settings -> Models`.
    pub fn update_hardware_status(&self, hardware: HardwareProbeResult) -> Result<(), UiError> {
        self.send(UiCommand::UpdateHardwareStatus(hardware))
    }

    /// Shows and focuses the Settings window.
    pub fn show_settings(&self) -> Result<(), UiError> {
        self.send(UiCommand::ShowSettingsWindow)
    }

    /// Signals the Win32 UI message loop to shut down cleanly (never dropped even if the discrete
    /// command channel is full).
    pub fn quit(&self) -> Result<(), UiError> {
        self.inner
            .shared
            .quit_requested
            .store(true, Ordering::Release);
        if let Some(tx) = self.inner.cmd_tx.as_ref() {
            let _ = tx.try_send(UiCommand::Quit);
        }
        self.inner.shared.wake_ui_thread();
        Ok(())
    }
}

impl OverlayPresenter for UiHandle {
    fn present(&mut self, snapshot: &SubtitleSnapshot) -> Result<(), PortError> {
        self.update_overlay(snapshot.clone())
            .map_err(|err| PortError::Ui(err.to_string()))
    }
}

impl TrayNotifier for UiHandle {
    fn set_state(&mut self, state: TrayState, tooltip: &str) -> Result<(), PortError> {
        self.update_tray_state(state, None, tooltip)
            .map_err(|err| PortError::Ui(err.to_string()))
    }

    fn notify(&mut self, notification: &TrayNotification) -> Result<(), PortError> {
        self.show_notification(notification.clone())
            .map_err(|err| PortError::Ui(err.to_string()))
    }
}

/// Runs the resident Win32 desktop UI message loop (system tray, click-through Direct2D subtitle
/// overlay, and native 3-tab Settings window) until [`UiCommand::Quit`] is received, all
/// background [`UiHandle`] clones are dropped, or the thread receives `WM_QUIT`.
///
/// Must be called on the dedicated UI thread (typically `main`). Never performs blocking I/O or
/// inference on the UI thread.
pub fn run_desktop_ui_loop(
    ui_config: DesktopUiConfig,
    loop_rx: UiLoopReceiver,
    event_tx: Sender<UiEvent>,
) -> Result<(), UiError> {
    // Enable Per-Monitor V2 DPI awareness before creating any Win32 windows so the floating
    // Direct2D overlay and native Settings dialog render crisply on HiDPI displays.
    // SAFETY: `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` is a standard Windows constant;
    // ignoring errors is safe when the process manifest or caller already set DPI awareness.
    let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };

    let _com = ComGuard::init_sta()?;

    let mut current_mode = ui_config.initial_config.listening_mode;
    let mut tray_host = Win32TrayHost::create(
        ui_config.initial_tray_state,
        current_mode,
        ui_config.initial_tooltip,
        event_tx.clone(),
    )?;
    let mut overlay = Win32SubtitleOverlayWindow::create()?;
    let mut settings = Win32SettingsWindow::create(
        &ui_config.initial_config,
        ui_config.default_output_dir,
        event_tx,
    )?;

    loop_rx.bind_wakeup_hwnd(tray_host.hwnd());

    // Drain any commands or coalesced snapshots enqueued before the wakeup HWND was bound.
    let mut should_quit = drain_ui_commands(
        &loop_rx,
        &mut current_mode,
        &mut tray_host,
        &mut overlay,
        &mut settings,
    );

    let mut msg = MSG::default();
    while !should_quit {
        // SAFETY: `GetMessageW` blocks efficiently (0% CPU) until a Win32 message arrives.
        let status = unsafe { GetMessageW(&raw mut msg, None, 0, 0) };
        if status.0 <= 0 {
            break;
        }
        if !(msg.hwnd == tray_host.hwnd() && msg.message == WM_AUDEX_COMMAND) {
            let handled_by_dialog = settings.is_visible()
                // SAFETY: `settings.hwnd()` is a valid top-level window on this UI thread;
                // `IsDialogMessageW` enables native Tab, Enter, Escape, and radio arrow keys.
                && unsafe { IsDialogMessageW(settings.hwnd(), &raw const msg) }.as_bool();
            if !handled_by_dialog {
                // SAFETY: Standard Win32 keyboard translation and window procedure dispatch.
                unsafe {
                    let _ = TranslateMessage(&raw const msg);
                    DispatchMessageW(&raw const msg);
                }
            }
        }

        // Drain once per loop iteration so commands posted either via `WM_AUDEX_COMMAND` or while
        // a modal dialog / popup menu was open are applied immediately.
        should_quit = drain_ui_commands(
            &loop_rx,
            &mut current_mode,
            &mut tray_host,
            &mut overlay,
            &mut settings,
        );
        if should_quit {
            // SAFETY: Cleanly signals exit for any remaining thread message queue consumers.
            unsafe { PostQuitMessage(0) };
            break;
        }
    }

    loop_rx.clear_wakeup_hwnd();
    drop(loop_rx);
    Ok(())
}

/// Drains all currently queued [`UiCommand`]s and coalesced snapshots without blocking.
/// Returns `true` when [`UiCommand::Quit`], `quit_requested`, or a disconnected channel requests
/// loop termination.
fn drain_ui_commands(
    loop_rx: &UiLoopReceiver,
    current_mode: &mut ListeningMode,
    tray_host: &mut Win32TrayHost,
    overlay: &mut Win32SubtitleOverlayWindow,
    settings: &mut Win32SettingsWindow,
) -> bool {
    loop_rx.shared.clear_wakeup_pending();
    if loop_rx.is_quit_requested() {
        return true;
    }

    loop {
        match loop_rx.try_recv_command() {
            Ok(UiCommand::UpdateTrayState {
                state,
                mode,
                tooltip,
            }) => {
                if let Some(m) = mode {
                    *current_mode = m;
                }
                if let Err(err) = tray_host.set_state(state, *current_mode, &tooltip) {
                    warn!(error = %err, "failed to update system tray state");
                }
            }
            Ok(UiCommand::ShowNotification(notification)) => {
                if let Err(err) = tray_host.show_notification(&notification) {
                    warn!(error = %err, "failed to display tray notification");
                }
            }
            Ok(UiCommand::UpdateOverlay(snapshot)) => {
                if let Err(err) = overlay.present(&snapshot) {
                    warn!(error = %err, "failed to update floating subtitle overlay");
                }
            }
            Ok(UiCommand::UpdateAudioLevels(levels)) => {
                settings.update_audio_levels(levels);
            }
            Ok(UiCommand::UpdateModelStatuses(statuses)) => {
                settings.update_model_statuses(statuses);
            }
            Ok(UiCommand::UpdateDownloadProgress {
                profile_id,
                bytes_downloaded,
                total_bytes,
            }) => {
                settings.update_download_progress(&profile_id, bytes_downloaded, total_bytes);
            }
            Ok(UiCommand::UpdateConfig(cfg)) => {
                *current_mode = cfg.listening_mode;
                tray_host.set_mode(cfg.listening_mode);
                settings.update_config(&cfg);
            }
            Ok(UiCommand::UpdateActiveModelProfile(profile_id)) => {
                settings.update_active_model_profile(&profile_id);
            }
            Ok(UiCommand::UpdateHardwareStatus(hardware)) => {
                settings.update_hardware_status(hardware);
            }
            Ok(UiCommand::ShowSettingsWindow) => {
                settings.show_and_focus();
            }
            Ok(UiCommand::Quit) | Err(TryRecvError::Disconnected) => return true,
            Err(TryRecvError::Empty) => break,
        }
    }

    if let Some(snapshot) = loop_rx.take_latest_overlay()
        && let Err(err) = overlay.present(&snapshot)
    {
        warn!(error = %err, "failed to update floating subtitle overlay");
    }

    if let Some(levels) = loop_rx.take_latest_audio_levels() {
        settings.update_audio_levels(levels);
    }

    loop_rx.is_quit_requested()
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use audex_core::ports::{NotificationLevel, SpeakerLabel, SubtitleLine};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, HWND_MESSAGE, WINDOW_EX_STYLE, WINDOW_STYLE,
    };
    use windows::core::w;

    use super::*;

    #[test]
    fn ui_handle_forwards_overlay_and_tray_port_commands() {
        let (mut handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(16);

        let snap = SubtitleSnapshot {
            visible: true,
            font_size_pt: 18,
            lines: vec![SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Mic,
                text: "Hello".to_owned(),
                is_final: true,
                overlap: false,
            }],
        };
        handle.present(&snap).expect("present overlay");
        handle
            .set_state(TrayState::Monitoring, "Audex — Monitoring")
            .expect("set tray state");
        handle
            .notify(&TrayNotification::new(
                NotificationLevel::Info,
                "Transcript saved",
                "202612251432 Sync.txt",
            ))
            .expect("notify");

        assert_eq!(loop_rx.take_latest_overlay(), Some(snap));
        assert!(matches!(
            loop_rx.try_recv_command(),
            Ok(UiCommand::UpdateTrayState {
                state: TrayState::Monitoring,
                mode: None,
                ..
            })
        ));
        assert!(matches!(
            loop_rx.try_recv_command(),
            Ok(UiCommand::ShowNotification(_))
        ));
    }

    #[test]
    fn high_frequency_audio_and_overlay_updates_never_saturate_command_channel() {
        let (handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(8);

        for i in 0..500_u16 {
            handle
                .update_audio_levels(AudioLevelsSnapshot {
                    mic_dbfs: -60.0 + f32::from(i % 60),
                    ..AudioLevelsSnapshot::default()
                })
                .expect("coalesced audio level update never fills command queue");
            handle
                .update_overlay(SubtitleSnapshot {
                    visible: true,
                    font_size_pt: 18,
                    lines: vec![SubtitleLine {
                        timestamp_hhmm: "14:32".to_owned(),
                        speaker: SpeakerLabel::Mic,
                        text: format!("utterance {i}"),
                        is_final: false,
                        overlap: false,
                    }],
                })
                .expect("coalesced overlay update never fills command queue");
        }

        // Fill discrete command queue completely to capacity 8 and verify `quit()` still succeeds.
        for i in 0..8 {
            handle
                .show_notification(TrayNotification::new(
                    NotificationLevel::Info,
                    format!("Note {i}"),
                    "body",
                ))
                .expect("discrete command fits in queue");
        }
        handle
            .quit()
            .expect("quit must never fail even when discrete queue is full");
        assert!(loop_rx.is_quit_requested());

        let latest_overlay = loop_rx.take_latest_overlay().expect("latest overlay");
        assert_eq!(latest_overlay.lines[0].text, "utterance 499");
        let latest_levels = loop_rx
            .take_latest_audio_levels()
            .expect("latest audio levels");
        assert!((latest_levels.mic_dbfs - (-60.0 + f32::from(499_u16 % 60))).abs() < f32::EPSILON);
    }

    #[test]
    fn dropping_last_ui_handle_disconnects_and_wakes_win32_message_loop() {
        let (handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(8);

        // Create a lightweight message-only window on this thread to exercise real `GetMessageW`
        // wakeup when the last background `UiHandle` drops without calling `quit()`.
        // SAFETY: Built-in `"Message"` class with `HWND_MESSAGE` creates a hidden message-only window.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("Message"),
                w!(""),
                WINDOW_STYLE(0),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                None,
                None,
            )
        }
        .expect("create message-only wakeup window");

        loop_rx.bind_wakeup_hwnd(hwnd);

        let drop_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            drop(handle);
        });

        let started = Instant::now();
        let mut msg = MSG::default();
        let mut disconnected = false;
        while started.elapsed() < Duration::from_secs(3) {
            // SAFETY: Standard Win32 message retrieval on this thread.
            let status = unsafe { GetMessageW(&raw mut msg, Some(hwnd), 0, 0) };
            if status.0 <= 0 {
                break;
            }
            if matches!(loop_rx.try_recv_command(), Err(TryRecvError::Disconnected)) {
                disconnected = true;
                break;
            }
        }

        loop_rx.clear_wakeup_hwnd();
        // SAFETY: Clean up the message-only window created by this test.
        let _ = unsafe { DestroyWindow(hwnd) };
        drop_thread.join().expect("drop thread join");

        assert!(
            disconnected,
            "dropping the last UiHandle must wake GetMessageW and disconnect UiLoopReceiver"
        );
    }

    #[test]
    fn ui_handle_enqueues_update_active_model_profile_command() {
        let (handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(8);

        handle
            .update_active_model_profile("parakeet-tdt-0.6b-v3-int8")
            .expect("enqueue active model profile update");

        assert!(matches!(
            loop_rx.try_recv_command(),
            Ok(UiCommand::UpdateActiveModelProfile(ref id)) if id == "parakeet-tdt-0.6b-v3-int8"
        ));
    }

    #[test]
    fn ui_handle_enqueues_update_hardware_status_command() {
        use audex_core::hardware::{CudaRuntimeState, GpuAdapterInfo, GpuVendor};

        let (handle, loop_rx, _event_tx, _event_rx) = UiHandle::create_channels(8);
        let probe = HardwareProbeResult::from_probe(
            vec![GpuAdapterInfo {
                name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
                vendor: GpuVendor::Nvidia,
                dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
            }],
            true,
            true,
            CudaRuntimeState::NotInstalled,
        );

        handle
            .update_hardware_status(probe.clone())
            .expect("enqueue hardware status update");

        assert!(matches!(
            loop_rx.try_recv_command(),
            Ok(UiCommand::UpdateHardwareStatus(ref received)) if received == &probe
        ));
    }
}
