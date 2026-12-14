//! Win32, Direct2D, DirectWrite, and WIC desktop UI adapter crate for Audex.
//!
//! Provides:
//! - [`overlay`]: Deterministic WARP offscreen Direct2D/DirectWrite subtitle renderer,
//!   headless [`WarpOverlayPresenter`], and live click-through [`Win32SubtitleOverlayWindow`].
//! - [`tray`]: Programmatic 5-state tray icon generator, [`Win32TrayHost`] (`Shell_NotifyIconW`,
//!   right-click context menu, balloon notifications, sleep/wake & Explorer restart handling).
//! - [`settings`]: Pure-Rust validated [`SettingsFormState`] and native Win32 3-tab
//!   [`Win32SettingsWindow`] (`General`, `Models`, `Audio & Subtitles`).
//! - Non-blocking [`UiCommand`] / [`UiEvent`] channels and [`run_desktop_ui_loop`] so
//!   `audex-app` stays a thin composition root and the Win32 UI thread never blocks.

pub mod overlay;
pub mod settings;
pub mod tray;
mod win_util;

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, Ordering};

use audex_core::config::{AppConfig, ListeningMode};
use audex_core::ports::{
    OverlayPresenter, PortError, SubtitleSnapshot, TrayNotification, TrayNotifier, TrayState,
};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use tracing::warn;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, GetMessageW, MSG, PostMessageW, PostQuitMessage, TranslateMessage,
};

pub use overlay::{
    WarpOverlayPresenter, WarpSubtitleRenderer, Win32SubtitleOverlayWindow,
    render_subtitle_snapshot_png, render_subtitle_surface_png,
};
pub use settings::{
    AudioLevelsSnapshot, CatalogRowView, ModelInstallStatus, SettingsFormState, SettingsTab,
    SettingsValidation, Win32SettingsWindow, dbfs_to_meter_percent, open_folder_in_explorer,
    pick_folder_dialog, progress_percent,
};
pub use tray::{
    ALL_TRAY_STATES, Win32TrayHost, create_tray_hicon, format_toggle_listening_label,
    format_tray_menu_status_header, render_tray_icon_rgba, render_tray_states_strip_png,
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
    /// User clicked `Download` for a catalog profile ID in `Settings -> Models`.
    DownloadModel(String),
    /// User clicked `Cancel` for an in-progress model download.
    CancelDownload(String),
    /// User clicked `Delete` for an installed model profile ID.
    DeleteModel(String),
    /// User selected a local folder via `Import Offline Folder...`.
    ImportOfflineFolder(PathBuf),
    /// User clicked `Rebuild Cache` in `Settings -> Models`.
    RebuildCache,
    /// User clicked `Open Output Folder` in the tray menu or `Open Folder` in Settings.
    OpenOutputFolder,
    /// User clicked `Open Settings...` or double-clicked the system tray icon.
    OpenSettings,
    /// User clicked `Start Listening` / `Stop Listening` in the tray menu.
    ToggleListening,
    /// User selected a listening mode radio item in the tray menu.
    SetMode(ListeningMode),
    /// User clicked `Exit` in the tray menu.
    ExitRequested,
    /// Windows broadcast `PBT_APMSUSPEND` (entering sleep/hibernate).
    SystemSuspended,
    /// Windows broadcast `PBT_APMRESUMEAUTOMATIC` or `PBT_APMRESUMESUSPEND`.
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

/// Thread-safe, non-blocking handle for sending [`UiCommand`] updates to the Win32 UI thread
/// and waking `GetMessageW` immediately via `PostMessageW`.
#[derive(Debug, Clone)]
pub struct UiHandle {
    cmd_tx: Sender<UiCommand>,
    wakeup_hwnd: Arc<AtomicIsize>,
}

impl UiHandle {
    /// Creates bounded command and event channels along with a [`UiHandle`].
    pub fn create_channels(
        capacity: usize,
    ) -> (
        Self,
        Receiver<UiCommand>,
        Sender<UiEvent>,
        Receiver<UiEvent>,
    ) {
        let cap = capacity.max(8);
        let (cmd_tx, cmd_rx) = bounded(cap);
        let (event_tx, event_rx) = bounded(cap);
        let handle = Self {
            cmd_tx,
            wakeup_hwnd: Arc::new(AtomicIsize::new(0)),
        };
        (handle, cmd_rx, event_tx, event_rx)
    }

    /// Sends a [`UiCommand`] without blocking and posts a wakeup message to the Win32 UI loop.
    pub fn send(&self, command: UiCommand) -> Result<(), UiError> {
        self.cmd_tx
            .try_send(command)
            .map_err(|err| UiError::Channel(err.to_string()))?;
        self.wake_ui_thread();
        Ok(())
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

    /// Updates or hides the floating subtitle overlay.
    pub fn update_overlay(&self, snapshot: SubtitleSnapshot) -> Result<(), UiError> {
        self.send(UiCommand::UpdateOverlay(snapshot))
    }

    /// Updates live dual-source audio level meters in the Settings window.
    pub fn update_audio_levels(&self, levels: AudioLevelsSnapshot) -> Result<(), UiError> {
        self.send(UiCommand::UpdateAudioLevels(levels))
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

    /// Shows and focuses the Settings window.
    pub fn show_settings(&self) -> Result<(), UiError> {
        self.send(UiCommand::ShowSettingsWindow)
    }

    /// Signals the Win32 UI message loop to shut down cleanly.
    pub fn quit(&self) -> Result<(), UiError> {
        self.send(UiCommand::Quit)
    }

    fn bind_wakeup_hwnd(&self, hwnd: HWND) {
        self.wakeup_hwnd.store(hwnd.0 as isize, Ordering::Release);
    }

    fn clear_wakeup_hwnd(&self) {
        self.wakeup_hwnd.store(0, Ordering::Release);
    }

    fn wake_ui_thread(&self) {
        let raw = self.wakeup_hwnd.load(Ordering::Acquire);
        if raw != 0 {
            let hwnd = HWND(raw as *mut c_void);
            // SAFETY: `PostMessageW` is thread-safe and asynchronously wakes `GetMessageW` on the
            // UI thread; if the window is closing, Windows safely ignores the post with an error.
            let _ = unsafe { PostMessageW(Some(hwnd), WM_AUDEX_COMMAND, WPARAM(0), LPARAM(0)) };
        }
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
/// overlay, and native 3-tab Settings window) until [`UiCommand::Quit`] is received or the loop
/// receives `WM_QUIT`.
///
/// Must be called on the dedicated UI thread (typically `main`). Never performs blocking I/O or
/// inference on the UI thread.
pub fn run_desktop_ui_loop(
    ui_config: DesktopUiConfig,
    handle: &UiHandle,
    cmd_rx: &Receiver<UiCommand>,
    event_tx: Sender<UiEvent>,
) -> Result<(), UiError> {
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

    handle.bind_wakeup_hwnd(tray_host.hwnd());

    // Drain any commands enqueued before the message loop bound the wakeup HWND.
    let mut should_quit = drain_ui_commands(
        cmd_rx,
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
        if msg.hwnd == tray_host.hwnd() && msg.message == WM_AUDEX_COMMAND {
            should_quit = drain_ui_commands(
                cmd_rx,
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
            continue;
        }

        // SAFETY: Standard Win32 keyboard translation and window procedure dispatch.
        unsafe {
            let _ = TranslateMessage(&raw const msg);
            DispatchMessageW(&raw const msg);
        }

        // Also drain after dispatch so commands posted during modal dialogs or popup menus are
        // applied immediately without waiting for another wakeup message.
        should_quit = drain_ui_commands(
            cmd_rx,
            &mut current_mode,
            &mut tray_host,
            &mut overlay,
            &mut settings,
        );
        if should_quit {
            // SAFETY: Cleanly signals exit for the UI thread.
            unsafe { PostQuitMessage(0) };
            break;
        }
    }

    handle.clear_wakeup_hwnd();
    Ok(())
}

/// Drains all currently queued [`UiCommand`]s without blocking. Returns `true` when
/// [`UiCommand::Quit`] or a disconnected channel requests loop termination.
fn drain_ui_commands(
    cmd_rx: &Receiver<UiCommand>,
    current_mode: &mut ListeningMode,
    tray_host: &mut Win32TrayHost,
    overlay: &mut Win32SubtitleOverlayWindow,
    settings: &mut Win32SettingsWindow,
) -> bool {
    loop {
        match cmd_rx.try_recv() {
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
                settings.update_config(&cfg);
            }
            Ok(UiCommand::ShowSettingsWindow) => {
                settings.show_and_focus();
            }
            Ok(UiCommand::Quit) | Err(TryRecvError::Disconnected) => return true,
            Err(TryRecvError::Empty) => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use audex_core::ports::{NotificationLevel, SpeakerLabel, SubtitleLine};

    use super::*;

    #[test]
    fn ui_handle_forwards_overlay_and_tray_port_commands() {
        let (mut handle, cmd_rx, _event_tx, _event_rx) = UiHandle::create_channels(16);

        let snap = SubtitleSnapshot {
            visible: true,
            font_size_pt: 18,
            lines: vec![SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Me,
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
            .notify(&TrayNotification {
                level: NotificationLevel::Info,
                title: "Transcript saved".to_owned(),
                body: "202612251432 Sync.txt".to_owned(),
            })
            .expect("notify");

        assert!(matches!(cmd_rx.try_recv(), Ok(UiCommand::UpdateOverlay(s)) if s == snap));
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(UiCommand::UpdateTrayState {
                state: TrayState::Monitoring,
                mode: None,
                ..
            })
        ));
        assert!(matches!(
            cmd_rx.try_recv(),
            Ok(UiCommand::ShowNotification(_))
        ));
    }
}
