//! Native Win32 3-tab Settings dialog (`General`, `Models`, `Audio & Subtitles`) and
//! pure-Rust, unit-testable [`SettingsFormState`] + [`SettingsValidation`].

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{OsStr, OsString, c_void};
use std::fs;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Component, Path, PathBuf, Prefix};
use std::rc::Rc;
use std::sync::OnceLock;

use audex_core::catalog::{
    ExecutionProvider, ModelKind, ModelProfileSpec, SILERO_VAD_PROFILE_ID, default_catalog,
    is_valid_asr_profile,
};
use audex_core::config::{
    AppConfig, INVALID_OUTPUT_DIR_MESSAGE, ListeningMode, MAX_SESSION_SILENCE_TIMEOUT_SECS,
    MAX_SUBTITLE_FONT_SIZE, MAX_WORKER_IDLE_TIMEOUT_SECS, MIN_SESSION_SILENCE_TIMEOUT_SECS,
    MIN_SUBTITLE_FONT_SIZE, MIN_WORKER_IDLE_TIMEOUT_SECS,
};
use audex_core::hardware::{
    CUDA_RUNTIME_LICENSE_NOTICE, CUDA_RUNTIME_MIN_NVIDIA_DRIVER, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES,
    CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, CudaRuntimeState, HardwareProbeResult, ProviderOptionView,
    format_binary_size_bytes,
};
use audex_core::ports::TrayState;
use audex_core::storage::is_windows_reserved_name;
use crossbeam_channel::Sender;
use tracing::warn;
use windows::Win32::Foundation::{
    COLORREF, ERROR_CANCELLED, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    COLOR_BTNFACE, CreateFontW, CreateSolidBrush, FONT_CHARSET, FONT_CLIP_PRECISION,
    FONT_OUTPUT_PRECISION, FONT_QUALITY, FW_NORMAL, GetMonitorInfoW, GetSysColorBrush, HBRUSH, HDC,
    InvalidateRect, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect, MonitorFromWindow,
    OPAQUE, RDW_ALLCHILDREN, RDW_ERASE, RDW_FRAME, RDW_INVALIDATE, RDW_UPDATENOW, RedrawWindow,
    SetBkColor, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree};
use windows::Win32::System::SystemInformation::GetSystemWindowsDirectoryW;
use windows::Win32::UI::Controls::{
    ICC_BAR_CLASSES, ICC_PROGRESS_CLASS, ICC_STANDARD_CLASSES, ICC_TAB_CLASSES,
    INITCOMMONCONTROLSEX, InitCommonControlsEx, NMHDR, PBM_SETPOS, PBM_SETRANGE, PROGRESS_CLASSW,
    TBM_SETPOS, TBM_SETRANGE, TCIF_TEXT, TCITEMW, TCM_GETCURSEL, TCM_INSERTITEMW, TCN_SELCHANGE,
    TRACKBAR_CLASSW, WC_TABCONTROLW,
};
use windows::Win32::UI::HiDpi::{
    AdjustWindowRectExForDpi, GetDpiForWindow, GetSystemMetricsForDpi,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, GetFocus, SetFocus};
use windows::Win32::UI::Shell::{
    FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog,
    SIGDN_FILESYSPATH, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_AUTORADIOBUTTON, BS_DEFPUSHBUTTON,
    BS_PUSHBUTTON, CB_ADDSTRING, CB_GETCURSEL, CB_RESETCONTENT, CB_SETCURSEL, CBN_SELCHANGE,
    CBS_DROPDOWNLIST, CreateWindowExW, DefWindowProcW, EN_CHANGE, ES_AUTOHSCROLL, GetClientRect,
    GetWindowRect, HMENU, HWND_BOTTOM, ICON_BIG, ICON_SMALL, IDC_ARROW, IDCANCEL, IsIconic,
    IsWindowVisible, LB_ADDSTRING, LB_GETCURSEL, LB_GETTOPINDEX, LB_RESETCONTENT, LB_SETCURSEL,
    LB_SETHORIZONTALEXTENT, LB_SETTOPINDEX, LBN_SELCHANGE, LBS_NOTIFY, LoadCursorW, MINMAXINFO,
    SHOW_WINDOW_CMD, SM_CXICON, SM_CXSMICON, SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWMAXIMIZED,
    SW_SHOWNORMAL, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SYSTEM_METRICS_INDEX,
    SendMessageW, SetForegroundWindow, SetWindowPos, ShowWindow, WINDOW_EX_STYLE, WINDOW_STYLE,
    WM_CLOSE, WM_COMMAND, WM_CTLCOLORSTATIC, WM_DPICHANGED, WM_GETMINMAXINFO, WM_HSCROLL,
    WM_NCDESTROY, WM_NOTIFY, WM_SETFONT, WM_SETICON, WM_SETREDRAW, WM_USER, WS_BORDER, WS_CAPTION,
    WS_CHILD, WS_CLIPCHILDREN, WS_CLIPSIBLINGS, WS_EX_CLIENTEDGE, WS_GROUP, WS_HSCROLL,
    WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
};
use windows::core::{PCWSTR, PWSTR, w};

use crate::UiEvent;
use crate::tray::create_tray_hicon_sized;
use crate::win_util::{
    ComGuard, OwnedBrush, OwnedFont, OwnedIcon, PendingWindowGuard, UiError, attach_window_context,
    clone_window_context, current_hinstance, detach_userdata_and_destroy, get_window_text,
    primary_work_area, reclaim_window_context, register_window_class_once, set_window_text,
    to_wide_null, win_err,
};

const SETTINGS_CLASS_NAME: &str = "AudexSettingsWindowClass";
/// Logical (96-DPI) client-area width of the Audex Settings window in pixels.
pub const SETTINGS_LOGICAL_CLIENT_WIDTH: i32 = 744;
/// Logical (96-DPI) client-area height of the Audex Settings window in pixels, fitting cleanly
/// inside `1920x1080 @ 150%` (`144 DPI`) and `2560x1440 @ 200%` (`192 DPI`) Windows taskbar
/// work areas while preserving an `18` logical px bottom margin below `Save` and `Close`.
pub const SETTINGS_LOGICAL_CLIENT_HEIGHT: i32 = 620;
const INSTALLED_LIST_LOGICAL_HEIGHT: i32 = 84;
const AVAILABLE_LIST_LOGICAL_HEIGHT: i32 = 98;
const MIN_MODEL_LIST_LOGICAL_HEIGHT: i32 = 28;
const ATTRIBUTIONS_LOGICAL_HEIGHT: i32 = 52;
const MIN_ATTRIBUTIONS_LOGICAL_HEIGHT: i32 = 18;
const DEFAULT_DPI: u32 = 96;
const MIN_SETTINGS_DPI: u32 = 48;
const MAX_SETTINGS_DPI: u32 = 480;
const SETTINGS_UI_FONT_LOGICAL_PX: i32 = 15;
const MODEL_LIST_HORIZONTAL_EXTENT_LOGICAL_PX: i32 = 1200;
const SETTINGS_WINDOW_STYLE: WINDOW_STYLE = WINDOW_STYLE(
    WS_OVERLAPPED.0 | WS_CAPTION.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0 | WS_CLIPCHILDREN.0,
);

// Child control IDs
const IDC_TAB_CONTROL: isize = 2000;
const IDC_OUTPUT_DIR_EDIT: isize = 2001;
const IDC_BROWSE_BTN: isize = 2002;
const IDC_OPEN_FOLDER_BTN: isize = 2003;
const IDC_ERROR_BANNER: isize = 2004;
const IDC_MODE_AUTO: isize = 2005;
const IDC_MODE_ALWAYS_ON: isize = 2006;
const IDC_LAUNCH_AT_SIGNIN: isize = 2007;
const IDC_SILENCE_TIMEOUT_EDIT: isize = 2008;
const IDC_WORKER_IDLE_EDIT: isize = 2009;

const IDC_EP_COMBO: isize = 2101;
const IDC_VAD_STATUS: isize = 2102;
const IDC_VAD_RETRY: isize = 2103;
const IDC_INSTALLED_MODEL_LIST: isize = 2104;
const IDC_MODEL_SET_ACTIVE: isize = 2105;
const IDC_MODEL_DELETE: isize = 2106;
const IDC_IMPORT_OFFLINE: isize = 2107;
const IDC_REBUILD_CACHE: isize = 2108;
const IDC_AVAILABLE_MODEL_LIST: isize = 2109;
const IDC_MODEL_DOWNLOAD: isize = 2110;
const IDC_MODEL_CANCEL: isize = 2111;
const IDC_DOWNLOAD_PROGRESS: isize = 2112;
const IDC_DOWNLOAD_STATUS: isize = 2113;
const IDC_ATTRIBUTIONS_LABEL: isize = 2114;
const IDC_GPU_SUMMARY: isize = 2115;
const IDC_PROVIDERS_STATUS: isize = 2116;
const IDC_CUDA_PACK_STATUS: isize = 2117;
const IDC_CUDA_HINT: isize = 2118;
const IDC_CUDA_INSTALL: isize = 2119;
const IDC_CUDA_IMPORT_OFFLINE: isize = 2120;
const IDC_CUDA_PROGRESS: isize = 2121;
const IDC_CUDA_CANCEL: isize = 2122;
const IDC_CUDA_DELETE: isize = 2123;

const IDC_AUDIO_RECOVERY_STATUS: isize = 2201;
const IDC_MIC_LEVEL_LABEL: isize = 2202;
const IDC_MIC_LEVEL_BAR: isize = 2203;
const IDC_SYSTEM_LEVEL_LABEL: isize = 2204;
const IDC_SYSTEM_LEVEL_BAR: isize = 2205;
const IDC_ENABLE_DIARIZATION: isize = 2206;
const IDC_ENABLE_OVERLAP: isize = 2207;
const IDC_FONT_SLIDER: isize = 2208;
const IDC_FONT_VALUE_LABEL: isize = 2209;

const IDC_FOOTER_STATUS: isize = 2301;
const IDC_SAVE_BTN: isize = 2302;
const IDC_CLOSE_BTN: isize = 2303;

const BST_CHECKED: usize = 1;
const BST_UNCHECKED: usize = 0;
const TBM_GETPOS: u32 = WM_USER;
const IDLE_DOWNLOAD_STATUS: &str =
    "Idle \u{2014} Auto-VAD for Auto-listen; ASR and add-on models are explicit download only";
const EMPTY_INSTALLED_MODELS_PLACEHOLDER: &str = "No models installed yet \u{2014} download from Available Models Catalog below or import offline.";
const EMPTY_AVAILABLE_MODELS_PLACEHOLDER: &str =
    "All catalog models and optional add-on packs are installed.";
const MULTI_SPEAKER_SECTION_LABEL: &str = "Multi-Speaker Handling";
const DIARIZATION_CHECKBOX_LABEL: &str = "Enable multi-speaker diarization (Speaker 1 / Speaker 2)";
const DIARIZATION_HINT_LABEL: &str =
    "Runs pyannote + 3dspeaker on CPU (0 MB VRAM) across both Mic and System channels.";
const OVERLAP_CHECKBOX_LABEL: &str = "Enable on-demand 2-speaker overlap separation (Conv-TasNet)";
const OVERLAP_HINT_LABEL: &str =
    "Triggered only on 2-speaker overlaps; degrades cleanly to [Overlap] if unavailable.";
const AUDIO_TAB_FOOTER_STATUS: &str = "Dual capture & AEC3 \u{00b7} Zero raw audio written to disk";

/// Install and download state for one catalog model profile.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ModelInstallStatus {
    /// Model files are not present in `%LOCALAPPDATA%\Audex\models\`.
    #[default]
    NotInstalled,
    /// Explicit user-initiated download is currently in progress.
    Downloading {
        bytes_downloaded: u64,
        total_bytes: u64,
    },
    /// Model files are installed and SHA-256 verified on disk.
    Installed,
    /// Last download or offline import attempt failed with a concise English error.
    Error(String),
}

impl ModelInstallStatus {
    /// Returns a concise English status label for the Models tab list.
    pub fn display_label(&self) -> String {
        match self {
            Self::NotInstalled => "Not installed".to_owned(),
            Self::Downloading {
                bytes_downloaded,
                total_bytes,
            } => {
                let pct = progress_percent(*bytes_downloaded, *total_bytes);
                format!("Downloading ({pct}%)")
            }
            Self::Installed => "Installed".to_owned(),
            Self::Error(msg) => format!("Error: {msg}"),
        }
    }
}

/// Live dual-source audio level and device status snapshot shown in `Audio & Subtitles`.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioLevelsSnapshot {
    pub mic_device_name: String,
    pub mic_dbfs: f32,
    pub system_device_name: String,
    pub system_dbfs: f32,
    pub recovery_status: String,
}

impl Default for AudioLevelsSnapshot {
    fn default() -> Self {
        Self {
            mic_device_name: "Default Microphone".to_owned(),
            mic_dbfs: -60.0,
            system_device_name: "Default System Playback".to_owned(),
            system_dbfs: -60.0,
            recovery_status: "Hot-plug & Sleep/Wake Recovery Active".to_owned(),
        }
    }
}

/// Formats the neutral live Microphone (`Mic`) meter label for `Settings -> Audio & Subtitles`.
pub fn format_mic_meter_label(device_name: &str, dbfs: f32) -> String {
    format!(
        "Microphone (Mic) \u{2014} {} (16 kHz mono \u{00b7} AEC3) \u{00b7} {dbfs:.0} dBFS",
        device_name.trim()
    )
}

/// Formats the neutral live System Playback (`System`) loopback meter label for
/// `Settings -> Audio & Subtitles`.
pub fn format_system_meter_label(device_name: &str, dbfs: f32) -> String {
    let trimmed = device_name.trim();
    if trimmed.ends_with("[Loopback]") {
        format!("System Playback (System) \u{2014} {trimmed} \u{00b7} {dbfs:.0} dBFS")
    } else {
        format!("System Playback (System) \u{2014} {trimmed} [Loopback] \u{00b7} {dbfs:.0} dBFS")
    }
}

fn format_footer_status(
    active_tab: SettingsTab,
    listening_label: &str,
    profile_name: &str,
) -> String {
    match active_tab {
        SettingsTab::AudioSubtitles => AUDIO_TAB_FOOTER_STATUS.to_owned(),
        SettingsTab::General | SettingsTab::Models => {
            format!("{listening_label} \u{00b7} {profile_name} \u{00b7} AEC3")
        }
    }
}

/// Active tab of the Audex Settings window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsTab {
    #[default]
    General = 0,
    Models = 1,
    AudioSubtitles = 2,
}

impl SettingsTab {
    const fn from_index(index: isize) -> Self {
        match index {
            1 => Self::Models,
            2 => Self::AudioSubtitles,
            _ => Self::General,
        }
    }
}

/// Field-level inline validation results mirroring [`AppConfig::validate`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SettingsValidation {
    pub output_dir_error: Option<String>,
    pub active_model_profile_error: Option<String>,
    pub subtitle_font_size_error: Option<String>,
    pub session_silence_timeout_error: Option<String>,
    pub worker_idle_timeout_error: Option<String>,
}

impl SettingsValidation {
    /// Returns `true` when every Settings field passes validation.
    pub fn is_valid(&self) -> bool {
        self.output_dir_error.is_none()
            && self.active_model_profile_error.is_none()
            && self.subtitle_font_size_error.is_none()
            && self.session_silence_timeout_error.is_none()
            && self.worker_idle_timeout_error.is_none()
    }

    /// Returns `true` when the `Save` button should be enabled.
    pub fn can_save(&self) -> bool {
        self.is_valid()
    }

    /// Returns the highest-priority concise English error message for the inline error banner.
    pub fn first_error(&self) -> Option<&str> {
        self.output_dir_error
            .as_deref()
            .or(self.active_model_profile_error.as_deref())
            .or(self.session_silence_timeout_error.as_deref())
            .or(self.worker_idle_timeout_error.as_deref())
            .or(self.subtitle_font_size_error.as_deref())
    }

    /// Returns all active inline error messages in display order.
    pub fn all_errors(&self) -> Vec<&str> {
        [
            self.output_dir_error.as_deref(),
            self.active_model_profile_error.as_deref(),
            self.session_silence_timeout_error.as_deref(),
            self.worker_idle_timeout_error.as_deref(),
            self.subtitle_font_size_error.as_deref(),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Formats a catalog disk footprint in binary MiB (`< 1023.95 MiB` as `MB`, `>= 1023.95 MiB` as `GB`).
pub fn format_disk_size_mb(disk_size_mb: f32) -> String {
    if !disk_size_mb.is_finite() || disk_size_mb <= 0.0 {
        return "0.0 MB".to_owned();
    }
    if disk_size_mb >= 1023.95 {
        format!("{:.2} GB", disk_size_mb / 1024.0)
    } else {
        format!("{disk_size_mb:.1} MB")
    }
}

/// Pure-Rust view row for one entry in the pinned model catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogRowView {
    pub id: &'static str,
    pub display_name: &'static str,
    pub kind: ModelKind,
    pub vram_label: &'static str,
    pub speed_label: &'static str,
    pub languages: &'static str,
    pub disk_size_mb: f32,
    pub license: &'static str,
    pub attribution_note: Option<&'static str>,
    pub status: ModelInstallStatus,
    pub is_active: bool,
}

impl CatalogRowView {
    /// Returns the concise status badge text (without surrounding brackets) for this catalog row.
    pub fn status_tag(&self) -> String {
        if self.is_active {
            format!("Active \u{00b7} {}", self.status.display_label())
        } else if self.kind != ModelKind::Asr
            && matches!(self.status, ModelInstallStatus::Installed)
        {
            "Installed \u{00b7} Auto-used".to_owned()
        } else {
            self.status.display_label()
        }
    }

    /// Formats a compact single-line summary for the Win32 Models list box.
    pub fn format_list_line(&self) -> String {
        format!(
            "{} | {} | {} | {} | {} | {} | [{}]",
            self.display_name,
            self.vram_label,
            self.speed_label,
            self.languages,
            format_disk_size_mb(self.disk_size_mb),
            self.license,
            self.status_tag()
        )
    }
}

/// State of the primary Download/Retry button in `Settings -> Models`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadButtonState {
    /// Disabled (selected profile is already installed, actively downloading, or missing).
    Disabled,
    /// Enabled with `"Download"` label for a not-yet-installed profile.
    Download,
    /// Enabled with `"Retry"` label after a failed download or offline import.
    Retry,
}

impl DownloadButtonState {
    /// Returns the concise English Win32 button caption.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Retry => "Retry",
            Self::Disabled | Self::Download => "Download",
        }
    }

    /// Returns `true` when the button should be enabled.
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

/// Pure-Rust view model for the Detected GPU banner, Execution Provider status badges, and
/// isolated CUDA Runtime Pack row at the top of `Settings -> Models`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CudaPackRowView {
    /// Detected GPU adapter line (for example `"Detected GPU: NVIDIA GeForce RTX 4080 Laptop GPU (12.0 GB VRAM)"`).
    pub gpu_summary_line: String,
    /// Per-provider availability summary line (`Auto`, `DirectML`, `CUDA`, `CPU`).
    pub providers_status_line: String,
    /// Compact badge text for `DirectML` status (`"DirectML Ready"` or `"DirectML Unavailable"`).
    pub directml_badge: String,
    /// Compact badge text for CUDA status (`"CUDA Ready"`, `"CUDA Not Installed"`, `"CUDA Installing"`, `"Driver Required"`, `"CUDA Unavailable"`, or `"CUDA Error"`).
    pub cuda_badge: String,
    /// CUDA Runtime Pack status headline.
    pub pack_status_line: String,
    /// License notice, isolated runtime path summary, or hardware guidance line.
    pub license_or_hint_line: String,
    /// Whether the `Install` / `Retry` button is shown.
    pub show_install: bool,
    /// Button caption for the install action (`"Install"` or `"Retry"`).
    pub install_label: &'static str,
    /// Whether the `Install` / `Retry` button is enabled.
    pub install_enabled: bool,
    /// Whether the `Cancel` button is shown.
    pub show_cancel: bool,
    /// Whether the `Cancel` button is enabled.
    pub cancel_enabled: bool,
    /// Whether the CUDA `Import Offline Folder...` button is shown.
    pub show_import_offline: bool,
    /// Whether the CUDA `Import Offline Folder...` button is enabled.
    pub import_offline_enabled: bool,
    /// Whether the CUDA `Delete` button is shown.
    pub show_delete: bool,
    /// Whether the CUDA `Delete` button is enabled.
    pub delete_enabled: bool,
    /// Active download/extraction progress percentage (`0..=100`) while installing.
    pub progress_percent: Option<u32>,
    /// `true` when the CUDA runtime pack is in an error state.
    pub is_error: bool,
}

/// Pure-Rust view model for the compact top `Auto-Listen VAD` status row in `Settings -> Models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VadRowView {
    pub status_label: String,
    pub full_text: String,
    pub can_retry: bool,
    pub is_error: bool,
}

/// Pure-Rust view model for the `Settings -> Models` compact VAD row, action buttons, and download
/// status area.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelsSelectionView {
    pub vad_row: VadRowView,
    pub can_set_active: bool,
    pub can_delete: bool,
    pub download_button: DownloadButtonState,
    pub can_cancel: bool,
    pub progress_pct: u32,
    pub status_text: String,
}

/// Pure-Rust, unit-testable draft state for all three Settings tabs.
#[derive(Debug, Clone, PartialEq)]
pub struct SettingsFormState {
    pub output_dir_text: String,
    pub default_output_dir: PathBuf,
    pub listening_mode: ListeningMode,
    pub launch_at_signin: bool,
    pub session_silence_timeout_text: String,
    pub worker_idle_timeout_text: String,
    pub execution_provider: ExecutionProvider,
    pub active_model_profile: String,
    pub subtitle_font_size: u16,
    pub enable_remote_diarization: bool,
    pub enable_overlap_separation: bool,
    pub hardware: HardwareProbeResult,
    pub provider_hint: Option<String>,
    pub model_statuses: HashMap<String, ModelInstallStatus>,
    pub audio_levels: AudioLevelsSnapshot,
    pub selected_installed_profile_id: Option<String>,
    pub selected_available_profile_id: Option<String>,
    pub active_tab: SettingsTab,
}

impl SettingsFormState {
    /// Builds draft Settings form state from a persisted [`AppConfig`] and runtime default output
    /// directory (`%USERPROFILE%\Documents\Audex Transcripts`).
    pub fn from_config(config: &AppConfig, default_output_dir: PathBuf) -> Self {
        let output_dir_text = match &config.output_dir {
            Some(path) => path.to_string_lossy().into_owned(),
            None => default_output_dir.to_string_lossy().into_owned(),
        };
        Self {
            output_dir_text,
            default_output_dir,
            listening_mode: config.listening_mode,
            launch_at_signin: config.launch_at_signin,
            session_silence_timeout_text: config.session_silence_timeout_secs.to_string(),
            worker_idle_timeout_text: config.worker_idle_timeout_secs.to_string(),
            execution_provider: config.execution_provider,
            active_model_profile: config.active_model_profile.clone(),
            subtitle_font_size: config.subtitle_font_size,
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
            hardware: HardwareProbeResult::cpu_only(),
            provider_hint: None,
            model_statuses: HashMap::new(),
            audio_levels: AudioLevelsSnapshot::default(),
            selected_installed_profile_id: None,
            selected_available_profile_id: Some(config.active_model_profile.clone()),
            active_tab: SettingsTab::General,
        }
    }

    /// Applies an updated persisted [`AppConfig`] onto the draft form while preserving transient
    /// UI state (selected installed/available model IDs, `model_statuses`, `audio_levels`, and
    /// `active_tab`).
    pub fn apply_config(&mut self, config: &AppConfig) {
        self.output_dir_text = match &config.output_dir {
            Some(path) => path.to_string_lossy().into_owned(),
            None => self.default_output_dir.to_string_lossy().into_owned(),
        };
        self.listening_mode = config.listening_mode;
        self.launch_at_signin = config.launch_at_signin;
        self.session_silence_timeout_text = config.session_silence_timeout_secs.to_string();
        self.worker_idle_timeout_text = config.worker_idle_timeout_secs.to_string();
        self.execution_provider = config.execution_provider;
        config
            .active_model_profile
            .clone_into(&mut self.active_model_profile);
        self.subtitle_font_size = config.subtitle_font_size;
        self.enable_remote_diarization = config.enable_remote_diarization;
        self.enable_overlap_separation = config.enable_overlap_separation;
        self.provider_hint = None;
    }

    /// Updates detected local GPU hardware, provider readiness, and CUDA runtime pack state
    /// without mutating the underlying persisted `execution_provider` preference.
    ///
    /// Preserves `self.provider_hint` across incremental `Installing` progress ticks while CUDA
    /// remains non-selectable, clearing it only when CUDA becomes ready or hardware capabilities
    /// or the CUDA pack UI phase actually change.
    pub fn set_hardware_status(&mut self, hardware: HardwareProbeResult) {
        let prev_phase = CudaPackUiPhase::from_hardware(&self.hardware);
        let next_phase = CudaPackUiPhase::from_hardware(&hardware);
        let capability_changed = self.hardware.has_nvidia_gpu != hardware.has_nvidia_gpu
            || self.hardware.has_nvidia_driver != hardware.has_nvidia_driver
            || self.hardware.directml_available != hardware.directml_available;
        let clear_hint = hardware.is_cuda_ready() || capability_changed || prev_phase != next_phase;
        self.hardware = hardware;
        if clear_hint {
            self.provider_hint = None;
        }
    }

    /// Returns the four dynamic `Execution Provider` dropdown items (`Auto`, `DirectML`, `CUDA`,
    /// `CPU`) reflecting current local hardware and isolated CUDA runtime pack readiness.
    pub fn provider_options(&self) -> [ProviderOptionView; 4] {
        self.hardware.provider_options()
    }

    /// Returns the execution provider displayed as selected in Settings without mutating a
    /// portable/copied `config.toml` that requests `CUDA` on an unready machine.
    pub const fn display_selected_execution_provider(&self) -> ExecutionProvider {
        self.hardware
            .display_selected_provider(self.execution_provider)
    }

    /// Attempts to select `ep` in Settings, rejecting any provider that is not currently
    /// selectable on this machine while leaving the previous valid selection intact.
    pub fn try_select_execution_provider(&mut self, ep: ExecutionProvider) -> Result<(), String> {
        if self.hardware.is_provider_selectable(ep) {
            self.execution_provider = ep;
            self.provider_hint = None;
            return Ok(());
        }

        let hint = if !self.hardware.has_nvidia_gpu {
            "CUDA requires an NVIDIA GPU.".to_owned()
        } else if !self.hardware.has_nvidia_driver {
            format!(
                "NVIDIA driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER} (nvcuda.dll) is required for CUDA."
            )
        } else if self.hardware.cuda_runtime.is_installing() {
            "Wait for the CUDA Runtime Pack installation to finish before selecting CUDA."
                .to_owned()
        } else {
            "Install the CUDA Runtime Pack below before selecting CUDA.".to_owned()
        };
        self.provider_hint = Some(hint.clone());
        Err(hint)
    }

    /// Computes the pure-Rust view model for the Detected GPU banner and CUDA Runtime Pack row
    /// from [`Self::hardware`].
    pub fn cuda_pack_row_view(&self) -> CudaPackRowView {
        let gpu_summary_line = format!("Detected GPU: {}", self.hardware.detected_gpu_summary());
        let auto_label = &self.hardware.provider_options()[0].label;
        let (directml_badge, cuda_badge, cuda_provider_status) =
            compute_hardware_badges(&self.hardware);
        let providers_status_line = format!(
            "Providers: {auto_label} \u{00b7} {directml_badge} \u{00b7} {cuda_provider_status} \u{00b7} CPU Ready"
        );

        let mut view = CudaPackRowView {
            gpu_summary_line,
            providers_status_line,
            directml_badge,
            cuda_badge,
            pack_status_line: String::new(),
            license_or_hint_line: String::new(),
            show_install: false,
            install_label: "Install",
            install_enabled: false,
            show_cancel: false,
            cancel_enabled: false,
            show_import_offline: false,
            import_offline_enabled: false,
            show_delete: false,
            delete_enabled: false,
            progress_percent: None,
            is_error: false,
        };

        if !self.hardware.has_nvidia_gpu {
            "CUDA Runtime Pack \u{00b7} Unavailable on non-NVIDIA GPU"
                .clone_into(&mut view.pack_status_line);
            view.license_or_hint_line = if self.hardware.directml_available {
                format!(
                    "Requires an NVIDIA GPU (Turing / RTX 20-series or newer, driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER}). Bundled DirectML accelerates FP32 models on AMD & Intel GPUs."
                )
            } else {
                format!(
                    "Requires an NVIDIA GPU (Turing / RTX 20-series or newer, driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER}). Audex runs on CPU fallback when no GPU is available."
                )
            };
            return view;
        }

        if !self.hardware.has_nvidia_driver {
            view.pack_status_line = format!(
                "CUDA Runtime Pack \u{00b7} NVIDIA driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER} required (nvcuda.dll not found)"
            );
            view.license_or_hint_line = format!(
                "Install NVIDIA driver >= {CUDA_RUNTIME_MIN_NVIDIA_DRIVER} before installing the isolated CUDA runtime pack. Bundled DirectML + CPU remains available."
            );
            view.show_install = true;
            view.show_import_offline = true;
            return view;
        }

        apply_nvidia_cuda_runtime_state(&self.hardware.cuda_runtime, &mut view);
        view
    }

    /// Updates only `active_model_profile` in draft state without modifying unsaved edits on
    /// `General` or `Audio & Subtitles`.
    pub fn apply_active_model_profile(&mut self, profile_id: &str) {
        profile_id.clone_into(&mut self.active_model_profile);
    }

    /// Validates all draft fields identically to [`AppConfig::validate`].
    pub fn validate(&self) -> SettingsValidation {
        let mut out = SettingsValidation::default();

        let trimmed_dir = self.output_dir_text.trim();
        if trimmed_dir.is_empty() || !is_safe_local_output_dir(trimmed_dir) {
            out.output_dir_error = Some(INVALID_OUTPUT_DIR_MESSAGE.to_owned());
        }

        if !is_valid_asr_profile(&self.active_model_profile) {
            out.active_model_profile_error = Some(format!(
                "Unknown model profile '{}'.",
                self.active_model_profile
            ));
        }

        if !(MIN_SUBTITLE_FONT_SIZE..=MAX_SUBTITLE_FONT_SIZE).contains(&self.subtitle_font_size) {
            out.subtitle_font_size_error =
                Some("Subtitle font size must be between 10 and 32 pt.".to_owned());
        }

        let silence_ok = self
            .session_silence_timeout_text
            .trim()
            .parse::<u32>()
            .is_ok_and(|v| {
                (MIN_SESSION_SILENCE_TIMEOUT_SECS..=MAX_SESSION_SILENCE_TIMEOUT_SECS).contains(&v)
            });
        if !silence_ok {
            out.session_silence_timeout_error =
                Some("Session silence timeout must be between 10 and 300 seconds.".to_owned());
        }

        let idle_ok = self
            .worker_idle_timeout_text
            .trim()
            .parse::<u32>()
            .is_ok_and(|v| {
                (MIN_WORKER_IDLE_TIMEOUT_SECS..=MAX_WORKER_IDLE_TIMEOUT_SECS).contains(&v)
            });
        if !idle_ok {
            out.worker_idle_timeout_error =
                Some("Worker idle timeout must be between 15 and 600 seconds.".to_owned());
        }

        out
    }

    /// Returns `true` when all draft fields are valid and `Save` may be enabled.
    pub fn can_save(&self) -> bool {
        self.validate().can_save()
    }

    /// Converts validated draft state into a persisted `V2` [`AppConfig`].
    pub fn to_app_config(&self) -> Result<AppConfig, SettingsValidation> {
        let validation = self.validate();
        if !validation.is_valid() {
            return Err(validation);
        }

        let trimmed_dir = self.output_dir_text.trim();
        let output_dir = if Path::new(trimmed_dir) == self.default_output_dir {
            None
        } else {
            Some(PathBuf::from(trimmed_dir))
        };

        let silence_secs = self
            .session_silence_timeout_text
            .trim()
            .parse::<u32>()
            .unwrap_or(30);
        let idle_secs = self
            .worker_idle_timeout_text
            .trim()
            .parse::<u32>()
            .unwrap_or(60);

        let mut cfg = AppConfig {
            listening_mode: self.listening_mode,
            output_dir,
            execution_provider: self
                .hardware
                .effective_runtime_provider(self.execution_provider),
            subtitle_font_size: self.subtitle_font_size,
            launch_at_signin: self.launch_at_signin,
            session_silence_timeout_secs: silence_secs,
            worker_idle_timeout_secs: idle_secs,
            enable_remote_diarization: self.enable_remote_diarization,
            enable_overlap_separation: self.enable_overlap_separation,
            ..AppConfig::default()
        };
        if cfg
            .set_active_model_profile(self.active_model_profile.clone())
            .is_err()
        {
            return Err(self.validate());
        }
        if cfg.validate().is_err() {
            return Err(self.validate());
        }
        Ok(cfg)
    }

    /// Builds view rows for all 14 pinned catalog entries (`Silero VAD`, 11 ASR profiles, 2 add-ons).
    pub fn catalog_rows(&self) -> Vec<CatalogRowView> {
        default_catalog()
            .iter()
            .map(|spec| self.build_catalog_row(spec))
            .collect()
    }

    /// Returns `true` when `Silero VAD v6.3` is currently in an error state.
    pub fn is_vad_error(&self) -> bool {
        matches!(
            self.model_statuses.get(SILERO_VAD_PROFILE_ID),
            Some(ModelInstallStatus::Error(_))
        )
    }

    /// Builds the compact top `Auto-Listen VAD` row view for `Silero VAD v6.3`.
    pub fn vad_row_view(&self) -> VadRowView {
        let status = self
            .model_statuses
            .get(SILERO_VAD_PROFILE_ID)
            .cloned()
            .unwrap_or(ModelInstallStatus::NotInstalled);
        let status_label = match &status {
            ModelInstallStatus::Installed => "Ready".to_owned(),
            ModelInstallStatus::Downloading {
                bytes_downloaded,
                total_bytes,
            } => {
                let pct = progress_percent(*bytes_downloaded, *total_bytes);
                format!("Downloading ({pct}%)")
            }
            ModelInstallStatus::NotInstalled => "Not installed".to_owned(),
            ModelInstallStatus::Error(reason) => format!("Error: {reason}"),
        };
        let can_retry = matches!(
            status,
            ModelInstallStatus::NotInstalled | ModelInstallStatus::Error(_)
        );
        let is_error = self.is_vad_error();
        let full_text = format!(
            "Auto-Listen VAD \u{00b7} Silero VAD v6.3 (MIT \u{00b7} 1.2 MB \u{00b7} CPU) \u{2014} {status_label}"
        );
        VadRowView {
            status_label,
            full_text,
            can_retry,
            is_error,
        }
    }

    fn non_vad_model_rows(&self, installed: bool) -> Vec<CatalogRowView> {
        default_catalog()
            .iter()
            .filter(|spec| {
                spec.kind != ModelKind::Vad
                    && spec.id != SILERO_VAD_PROFILE_ID
                    && matches!(
                        self.model_statuses.get(spec.id),
                        Some(ModelInstallStatus::Installed)
                    ) == installed
            })
            .map(|spec| self.build_catalog_row(spec))
            .collect()
    }

    /// Returns all installed non-VAD catalog entries (ASR profiles and optional add-on packs)
    /// for the **Installed Models** list. `Silero VAD v6.3` is strictly excluded.
    pub fn installed_model_rows(&self) -> Vec<CatalogRowView> {
        self.non_vad_model_rows(true)
    }

    /// Returns all not-yet-installed non-VAD catalog entries (ASR profiles and optional add-on
    /// packs in `NotInstalled`, `Downloading`, or `Error` state) for the **Available Models
    /// Catalog** list. `Silero VAD v6.3` is strictly excluded.
    pub fn available_model_rows(&self) -> Vec<CatalogRowView> {
        self.non_vad_model_rows(false)
    }

    /// Resolves the currently selected row in **Installed Models** by stable profile ID, falling
    /// back to the first installed row when non-empty.
    pub fn selected_installed_row(&self) -> Option<CatalogRowView> {
        let rows = self.installed_model_rows();
        let idx = resolve_selection_index(&rows, self.selected_installed_profile_id.as_deref())?;
        rows.into_iter().nth(idx)
    }

    /// Resolves the currently selected row in **Available Models Catalog** by stable profile ID,
    /// falling back to the first available row when non-empty.
    pub fn selected_available_row(&self) -> Option<CatalogRowView> {
        let rows = self.available_model_rows();
        let idx = resolve_selection_index(&rows, self.selected_available_profile_id.as_deref())?;
        rows.into_iter().nth(idx)
    }

    /// Selects a row in **Installed Models** by its current list index (clearing selection if
    /// out of bounds or empty).
    pub fn select_installed_index(&mut self, index: usize) {
        self.selected_installed_profile_id = self
            .installed_model_rows()
            .get(index)
            .map(|row| row.id.to_owned());
    }

    /// Selects a row in **Available Models Catalog** by its current list index (clearing selection
    /// if out of bounds or empty).
    pub fn select_available_index(&mut self, index: usize) {
        self.selected_available_profile_id = self
            .available_model_rows()
            .get(index)
            .map(|row| row.id.to_owned());
    }

    /// Reconciles stored installed/available profile ID selections after status updates so valid
    /// selections remain pinned by ID while moved or deleted profiles fall back cleanly.
    pub fn reconcile_model_selections(&mut self) {
        self.selected_installed_profile_id =
            self.selected_installed_row().map(|row| row.id.to_owned());
        self.selected_available_profile_id =
            self.selected_available_row().map(|row| row.id.to_owned());
    }

    /// Returns the selected **Installed Models** profile ID if and only if it is an installed,
    /// non-active ASR profile eligible for `Set Active`.
    pub fn selected_activatable_asr_profile(&self) -> Option<&'static str> {
        let row = self.selected_installed_row()?;
        is_activatable_asr(&row).then_some(row.id)
    }

    /// Computes compact VAD row state, action button enablement, Download/Retry label, and
    /// progress/error status text for the two-list `Settings -> Models` tab.
    pub fn models_selection_view(&self) -> ModelsSelectionView {
        let vad_row = self.vad_row_view();
        let selected_installed = self.selected_installed_row();
        let selected_available = self.selected_available_row();

        let is_selected_available_downloading = selected_available
            .as_ref()
            .is_some_and(|r| matches!(r.status, ModelInstallStatus::Downloading { .. }));
        let selected_available_error = selected_available.as_ref().and_then(|r| match &r.status {
            ModelInstallStatus::Error(reason) => Some(reason.as_str()),
            _ => None,
        });

        let download_button = if selected_available.is_none() || is_selected_available_downloading {
            DownloadButtonState::Disabled
        } else if selected_available_error.is_some() {
            DownloadButtonState::Retry
        } else {
            DownloadButtonState::Download
        };

        let selected_available_dl = selected_available.as_ref().and_then(|r| match r.status {
            ModelInstallStatus::Downloading {
                bytes_downloaded,
                total_bytes,
            } => Some((
                r.display_name,
                progress_percent(bytes_downloaded, total_bytes),
            )),
            _ => None,
        });

        let any_active_dl = selected_available_dl.or_else(|| {
            default_catalog()
                .iter()
                .find_map(|spec| match self.model_statuses.get(spec.id) {
                    Some(ModelInstallStatus::Downloading {
                        bytes_downloaded,
                        total_bytes,
                    }) => Some((
                        spec.display_name,
                        progress_percent(*bytes_downloaded, *total_bytes),
                    )),
                    _ => None,
                })
        });

        let vad_error = match self.model_statuses.get(SILERO_VAD_PROFILE_ID) {
            Some(ModelInstallStatus::Error(reason)) => Some(reason.as_str()),
            _ => None,
        };

        let (progress_pct, status_text) = if let Some((name, pct)) = any_active_dl {
            (pct, format!("{name}: {pct}%"))
        } else if let Some(reason) = selected_available_error {
            (0, format!("Download failed: {reason}"))
        } else if let Some(reason) = vad_error {
            (0, format!("Auto-Listen VAD download failed: {reason}"))
        } else {
            (0, IDLE_DOWNLOAD_STATUS.to_owned())
        };

        ModelsSelectionView {
            vad_row,
            can_set_active: selected_installed.as_ref().is_some_and(is_activatable_asr),
            can_delete: selected_installed.is_some(),
            download_button,
            can_cancel: is_selected_available_downloading,
            progress_pct,
            status_text,
        }
    }

    fn build_catalog_row(&self, spec: &'static ModelProfileSpec) -> CatalogRowView {
        let status = self
            .model_statuses
            .get(spec.id)
            .cloned()
            .unwrap_or(ModelInstallStatus::NotInstalled);
        CatalogRowView {
            id: spec.id,
            display_name: spec.display_name,
            kind: spec.kind,
            vram_label: spec.vram_label,
            speed_label: spec.speed_label,
            languages: spec.languages,
            disk_size_mb: spec.disk_size_mb,
            license: spec.license,
            attribution_note: spec.attribution_note,
            status,
            is_active: spec.id == self.active_model_profile,
        }
    }

    /// Returns the combined license attribution notice text for the Models tab (`FunAudioLLM`,
    /// `CC-BY-4.0`, `CC-BY-SA-4.0`).
    pub fn attributions_summary(&self) -> String {
        default_catalog()
            .iter()
            .filter_map(|spec| spec.attribution_note)
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// Updates download progress for `profile_id` without modifying other profiles.
    /// Returns `true` when the displayed integer percentage or status variant changed.
    pub fn set_download_progress(
        &mut self,
        profile_id: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) -> bool {
        let new_pct = progress_percent(bytes_downloaded, total_bytes);
        let pct_unchanged = matches!(
            self.model_statuses.get(profile_id),
            Some(ModelInstallStatus::Downloading {
                bytes_downloaded: prev_dl,
                total_bytes: prev_total,
            }) if progress_percent(*prev_dl, *prev_total) == new_pct
        );
        self.model_statuses.insert(
            profile_id.to_owned(),
            ModelInstallStatus::Downloading {
                bytes_downloaded,
                total_bytes,
            },
        );
        !pct_unchanged
    }

    /// Resolves the currently configured output directory for `Open Folder` actions, falling back
    /// to `default_output_dir` whenever the draft text is empty or fails local-path validation.
    pub fn resolved_output_dir(&self) -> PathBuf {
        let trimmed = self.output_dir_text.trim();
        if !trimmed.is_empty() && is_safe_local_output_dir(trimmed) {
            PathBuf::from(trimmed)
        } else {
            self.default_output_dir.clone()
        }
    }
}

const fn is_activatable_asr(row: &CatalogRowView) -> bool {
    matches!(row.kind, ModelKind::Asr)
        && !row.is_active
        && matches!(row.status, ModelInstallStatus::Installed)
}

fn compute_hardware_badges(hardware: &HardwareProbeResult) -> (String, String, String) {
    let directml_badge = if hardware.directml_available {
        "DirectML Ready"
    } else {
        "DirectML Unavailable"
    }
    .to_owned();

    let (cuda_badge, cuda_provider_status) = if !hardware.has_nvidia_gpu {
        (
            "CUDA Unavailable".to_owned(),
            "CUDA Requires NVIDIA GPU".to_owned(),
        )
    } else if !hardware.has_nvidia_driver {
        (
            "Driver Required".to_owned(),
            "CUDA Driver Required".to_owned(),
        )
    } else {
        match &hardware.cuda_runtime {
            CudaRuntimeState::Ready { .. } => ("CUDA Ready".to_owned(), "CUDA Ready".to_owned()),
            CudaRuntimeState::Installing {
                bytes_downloaded,
                total_bytes,
                ..
            } => {
                let pct = total_bytes.map_or(0, |t| progress_percent(*bytes_downloaded, t));
                (
                    "CUDA Installing".to_owned(),
                    format!("CUDA Installing ({pct}%)"),
                )
            }
            CudaRuntimeState::NotInstalled => (
                "CUDA Not Installed".to_owned(),
                "CUDA Not Installed".to_owned(),
            ),
            CudaRuntimeState::Error(_) => ("CUDA Error".to_owned(), "CUDA Error".to_owned()),
        }
    };

    (directml_badge, cuda_badge, cuda_provider_status)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CudaPackUiPhase {
    NonNvidia,
    DriverMissing,
    NotInstalled,
    Installing,
    Ready,
    Error,
}

impl CudaPackUiPhase {
    const fn from_hardware(hardware: &HardwareProbeResult) -> Self {
        if !hardware.has_nvidia_gpu {
            Self::NonNvidia
        } else if !hardware.has_nvidia_driver {
            Self::DriverMissing
        } else {
            match hardware.cuda_runtime {
                CudaRuntimeState::NotInstalled => Self::NotInstalled,
                CudaRuntimeState::Installing { .. } => Self::Installing,
                CudaRuntimeState::Ready { .. } => Self::Ready,
                CudaRuntimeState::Error(_) => Self::Error,
            }
        }
    }
}

pub(crate) fn format_cuda_installing_stage_and_detail(
    stage: &str,
    archive_index: usize,
    archive_count: usize,
    bytes_downloaded: u64,
    total_bytes: Option<u64>,
) -> (String, String) {
    let dl_str = format_binary_size_bytes(bytes_downloaded);
    let progress_detail = match total_bytes {
        Some(total) => {
            let pct = progress_percent(bytes_downloaded, total);
            format!(
                "{pct}% \u{00b7} {dl_str} / {}",
                format_binary_size_bytes(total)
            )
        }
        None => format!("{dl_str} downloaded"),
    };
    let stage_text = if stage.trim().is_empty() {
        format!("Downloading archive {archive_index}/{archive_count}")
    } else {
        stage.trim().to_owned()
    };
    (stage_text, progress_detail)
}

fn apply_nvidia_cuda_runtime_state(cuda_runtime: &CudaRuntimeState, view: &mut CudaPackRowView) {
    match cuda_runtime {
        CudaRuntimeState::NotInstalled => {
            view.pack_status_line = format!(
                "CUDA Runtime Pack \u{00b7} Not installed (~{} download / {} disk)",
                format_binary_size_bytes(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
                format_binary_size_bytes(CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES),
            );
            CUDA_RUNTIME_LICENSE_NOTICE.clone_into(&mut view.license_or_hint_line);
            view.show_install = true;
            view.install_enabled = true;
            view.show_import_offline = true;
            view.import_offline_enabled = true;
        }
        CudaRuntimeState::Installing {
            stage,
            archive_index,
            archive_count,
            bytes_downloaded,
            total_bytes,
        } => {
            let pct = total_bytes.map_or(0, |t| progress_percent(*bytes_downloaded, t));
            let (stage_text, progress_detail) = format_cuda_installing_stage_and_detail(
                stage,
                *archive_index,
                *archive_count,
                *bytes_downloaded,
                *total_bytes,
            );
            view.pack_status_line =
                format!("CUDA Runtime Pack \u{00b7} {stage_text} ({progress_detail})");
            "Streaming SHA-256 verification into staging folder \u{00b7} Canceling deletes partial files cleanly."
                .clone_into(&mut view.license_or_hint_line);
            view.show_cancel = true;
            view.cancel_enabled = true;
            view.progress_percent = Some(pct);
        }
        CudaRuntimeState::Ready {
            installed_bytes, ..
        } => {
            let size_bytes = if *installed_bytes > 0 {
                *installed_bytes
            } else {
                CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES
            };
            view.pack_status_line = format!(
                "CUDA Runtime Pack \u{00b7} Ready ({} \u{00b7} ORT 1.24.4 + CUDA 12.8 / cuDNN 9)",
                format_binary_size_bytes(size_bytes)
            );
            "Isolated in %LOCALAPPDATA%\\Audex\\runtimes\\cuda \u{00b7} Zero PATH changes \u{00b7} 0 MB idle VRAM on worker exit."
                .clone_into(&mut view.license_or_hint_line);
            view.show_delete = true;
            view.delete_enabled = true;
        }
        CudaRuntimeState::Error(reason) => {
            view.pack_status_line = format!("CUDA Runtime Pack \u{00b7} Error: {reason}");
            CUDA_RUNTIME_LICENSE_NOTICE.clone_into(&mut view.license_or_hint_line);
            view.show_install = true;
            view.install_label = "Retry";
            view.install_enabled = true;
            view.show_import_offline = true;
            view.import_offline_enabled = true;
            view.is_error = true;
        }
    }
}

fn resolve_selection_index(rows: &[CatalogRowView], selected_id: Option<&str>) -> Option<usize> {
    if rows.is_empty() {
        return None;
    }
    selected_id
        .and_then(|id| rows.iter().position(|row| row.id == id))
        .or(Some(0))
}

/// Checks whether a candidate output directory string satisfies [`AppConfig::validate`] (single
/// source of truth for local-path, UNC/device, traversal, control-character, and reserved-name rules).
fn is_safe_local_output_dir(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    let probe = AppConfig {
        output_dir: Some(PathBuf::from(trimmed)),
        ..AppConfig::default()
    };
    probe.validate().is_ok()
}

/// Maps a dBFS level (`-60.0..=0.0`) to a progress-bar percentage (`0..=100`).
#[allow(clippy::cast_possible_truncation)]
pub fn dbfs_to_meter_percent(dbfs: f32) -> i32 {
    if !dbfs.is_finite() {
        return 0;
    }
    let clamped = dbfs.clamp(-60.0, 0.0);
    (((clamped + 60.0) / 60.0) * 100.0).round() as i32
}

/// Computes integer download progress percentage (`0..=100`).
pub fn progress_percent(bytes_downloaded: u64, total_bytes: u64) -> u32 {
    if total_bytes == 0 {
        return 0;
    }
    let scaled = bytes_downloaded
        .saturating_mul(100)
        .checked_div(total_bytes)
        .unwrap_or(0)
        .min(100);
    u32::try_from(scaled).unwrap_or(100)
}

/// Opens a native Windows folder picker (`IFileOpenDialog` with `FOS_PICKFOLDERS`).
/// Returns `Ok(None)` when the user cancels the dialog.
pub fn pick_folder_dialog(owner: HWND, title: &str) -> Result<Option<PathBuf>, UiError> {
    // SAFETY: STA COM is initialized on the UI thread; `FileOpenDialog` is the standard Shell class.
    let dialog: IFileOpenDialog =
        unsafe { CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER) }
            .map_err(win_err("CoCreateInstance(FileOpenDialog)"))?;

    let title_wide = to_wide_null(title);
    // SAFETY: `dialog` is valid; configuring folder-picker options and title before `Show`.
    unsafe {
        let mut opts = dialog
            .GetOptions()
            .map_err(win_err("IFileOpenDialog::GetOptions"))?;
        opts |= FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST;
        dialog
            .SetOptions(opts)
            .map_err(win_err("IFileOpenDialog::SetOptions"))?;
        dialog
            .SetTitle(PCWSTR(title_wide.as_ptr()))
            .map_err(win_err("IFileOpenDialog::SetTitle"))?;
    }

    // SAFETY: `owner` is a valid parent window handle on the UI thread.
    let show_res = unsafe { dialog.Show(Some(owner)) };
    if let Err(err) = show_res {
        if err.code() == ERROR_CANCELLED.to_hresult() {
            return Ok(None);
        }
        return Err(UiError::Windows {
            context: "IFileOpenDialog::Show",
            source: err,
        });
    }

    // SAFETY: `dialog.Show` succeeded, so `GetResult` returns the selected `IShellItem`.
    let item = unsafe { dialog.GetResult() }.map_err(win_err("IFileOpenDialog::GetResult"))?;
    // SAFETY: `SIGDN_FILESYSPATH` returns a CoTaskMem-allocated null-terminated UTF-16 path.
    let raw_path: PWSTR = unsafe { item.GetDisplayName(SIGDN_FILESYSPATH) }
        .map_err(win_err("IShellItem::GetDisplayName"))?;

    // SAFETY: `raw_path` was allocated by `GetDisplayName` and is freed immediately after conversion.
    let path_string = unsafe {
        let s = raw_path
            .to_string()
            .map_err(|_| UiError::Channel("selected folder path was not valid UTF-16".to_owned()));
        CoTaskMemFree(Some(raw_path.0.cast::<c_void>()));
        s
    }?;

    Ok(Some(PathBuf::from(path_string)))
}

fn has_forbidden_shell_chars(path: &Path) -> bool {
    if path
        .as_os_str()
        .encode_wide()
        .any(|unit| unit < 0x20 || unit == 0x7f || unit == u16::from(b'"'))
    {
        return true;
    }
    path.to_str()
        .is_some_and(|raw| raw.chars().any(char::is_control))
}

/// Strips a Windows verbatim local-drive prefix (`\\?\<Drive>:\...`) while leaving UNC
/// (`\\?\UNC\...`), volume-GUID (`\\?\Volume{...}\...`), device (`\\.\...`), and non-verbatim
/// paths untouched so downstream validation still rejects unsafe prefixes.
fn strip_verbatim_disk_prefix(path: &Path) -> Cow<'_, Path> {
    let is_verbatim_disk = matches!(
        path.components().next(),
        Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::VerbatimDisk(_))
    );
    if !is_verbatim_disk {
        return Cow::Borrowed(path);
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.len() >= 7
        && wide[0] == u16::from(b'\\')
        && wide[1] == u16::from(b'\\')
        && wide[2] == u16::from(b'?')
        && wide[3] == u16::from(b'\\')
        && u8::try_from(wide[4]).is_ok_and(|drive| drive.is_ascii_alphabetic())
        && wide[5] == u16::from(b':')
        && wide[6] == u16::from(b'\\')
    {
        return Cow::Owned(PathBuf::from(OsString::from_wide(&wide[4..])));
    }
    Cow::Borrowed(path)
}

fn validate_raw_local_shell_path(path: &Path, label: &str) -> Result<(), UiError> {
    if path.as_os_str().is_empty() || path.to_str().is_some_and(|raw| raw.trim().is_empty()) {
        return Err(UiError::InvalidPath(format!("{label} path is empty")));
    }
    if has_forbidden_shell_chars(path) {
        return Err(UiError::InvalidPath(format!(
            "{label} path cannot contain quotes, NUL, or control characters"
        )));
    }
    if path
        .to_str()
        .is_some_and(|raw| raw.starts_with(r"\\") || raw.starts_with("//"))
    {
        return Err(UiError::InvalidPath(format!(
            "{label} path must be a local path without UNC or device prefixes"
        )));
    }
    if !path.is_absolute() {
        return Err(UiError::InvalidPath(format!(
            "{label} path must be an absolute local path"
        )));
    }

    let mut has_disk_prefix = false;
    for component in path.components() {
        match component {
            Component::ParentDir => {
                return Err(UiError::InvalidPath(format!(
                    "{label} path cannot contain parent-directory traversal ('..')"
                )));
            }
            Component::Prefix(prefix) => {
                if matches!(prefix.kind(), Prefix::Disk(_)) {
                    has_disk_prefix = true;
                } else {
                    return Err(UiError::InvalidPath(format!(
                        "{label} path must reside on a local drive without UNC or device prefixes"
                    )));
                }
            }
            Component::Normal(seg) => {
                if seg.to_str().is_some_and(is_windows_reserved_name) {
                    return Err(UiError::InvalidPath(format!(
                        "{label} path contains a Windows reserved device name"
                    )));
                }
            }
            Component::RootDir | Component::CurDir => {}
        }
    }
    if !has_disk_prefix {
        return Err(UiError::InvalidPath(format!(
            "{label} path must include a local drive letter"
        )));
    }
    Ok(())
}

fn normalize_canonical_local_shell_path(canonical: &Path, label: &str) -> Result<PathBuf, UiError> {
    // Strip a validated `\\?\<Drive>:\` verbatim disk prefix so Windows Explorer handles the path
    // cleanly; UNC, device, and volume-GUID prefixes stay intact and are rejected below.
    let explorer_path = strip_verbatim_disk_prefix(canonical).into_owned();
    validate_raw_local_shell_path(&explorer_path, label)?;
    Ok(explorer_path)
}

fn canonicalize_local_shell_path(path: &Path, label: &str) -> Result<PathBuf, UiError> {
    let canonical = fs::canonicalize(path).map_err(|err| {
        UiError::InvalidPath(format!(
            "could not resolve {label} '{}': {err}",
            path.display()
        ))
    })?;
    normalize_canonical_local_shell_path(&canonical, label)
}

fn validate_local_explorer_folder(path: &Path) -> Result<PathBuf, UiError> {
    validate_raw_local_shell_path(path, "folder")?;
    let explorer_path = canonicalize_local_shell_path(path, "folder")?;

    let metadata = fs::metadata(&explorer_path).map_err(|err| {
        UiError::InvalidPath(format!(
            "could not inspect folder '{}': {err}",
            explorer_path.display()
        ))
    })?;
    if !metadata.is_dir() {
        return Err(UiError::InvalidPath(format!(
            "'{}' is not a directory",
            explorer_path.display()
        )));
    }
    Ok(explorer_path)
}

fn os_str_to_wide_null(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

const fn describe_shell_execute_error(code: usize) -> &'static str {
    match code {
        0 => "out of memory or resources",
        2 => "file not found",
        3 => "path not found",
        5 => "access denied",
        8 => "out of memory",
        26 => "sharing violation",
        27 => "incomplete or invalid file association",
        28 => "DDE transaction timed out",
        29 => "DDE transaction failed",
        30 => "DDE busy",
        31 => "no application associated with file",
        32 => "required DLL not found",
        _ => "shell execution failed",
    }
}

fn check_shell_execute_result(result: HINSTANCE, context: &'static str) -> Result<(), UiError> {
    let code = result.0 as usize;
    if code <= 32 {
        return Err(UiError::ShellExecute {
            context,
            code,
            reason: describe_shell_execute_error(code),
        });
    }
    Ok(())
}

fn shell_execute_explorer_folder(
    safe_dir: &Path,
    show_cmd: SHOW_WINDOW_CMD,
) -> Result<(), UiError> {
    let _com = ComGuard::init_sta()?;
    let target = os_str_to_wide_null(safe_dir.as_os_str());
    // SAFETY: STA COM is initialized on this thread; verb `w!("explore")` and `target` are
    // null-terminated UTF-16 strings referencing a verified local directory; `ShellExecuteW`
    // returns an `HINSTANCE` value `> 32` on success.
    let result = unsafe {
        ShellExecuteW(
            None,
            w!("explore"),
            PCWSTR(target.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            show_cmd,
        )
    };
    check_shell_execute_result(result, "ShellExecuteW(explore)")
}

/// Validated local File Explorer target resolved from a saved transcript path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExplorerRevealTarget {
    /// Select an existing local transcript file in Windows File Explorer (`/select,"<file>"`).
    SelectFile(PathBuf),
    /// Open the existing parent directory maximized when the transcript file was moved or deleted.
    OpenParentFolder(PathBuf),
}

/// Validates a saved transcript path and resolves whether Windows File Explorer should select the
/// existing file or fall back to opening its existing parent directory.
pub fn resolve_explorer_reveal_target(path: &Path) -> Result<ExplorerRevealTarget, UiError> {
    let normalized = strip_verbatim_disk_prefix(path);
    validate_raw_local_shell_path(&normalized, "transcript")?;

    // Resolve the target file directly; if it does not exist (including a narrow TOCTOU deletion
    // race), fall through cleanly to the parent-folder fallback while still failing closed on
    // permission, UNC/symlink-escape, or other validation errors.
    match fs::canonicalize(normalized.as_ref()) {
        Ok(canonical) => {
            let clean_file = normalize_canonical_local_shell_path(&canonical, "transcript")?;
            match fs::metadata(&clean_file) {
                Ok(metadata) if metadata.is_file() => {
                    return Ok(ExplorerRevealTarget::SelectFile(clean_file));
                }
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(UiError::InvalidPath(format!(
                        "could not inspect transcript '{}': {err}",
                        clean_file.display()
                    )));
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(UiError::InvalidPath(format!(
                "could not resolve transcript '{}': {err}",
                normalized.display()
            )));
        }
    }

    if let Some(parent) = normalized.parent()
        && !parent.as_os_str().is_empty()
        && parent.is_dir()
    {
        let clean_dir = validate_local_explorer_folder(parent)?;
        return Ok(ExplorerRevealTarget::OpenParentFolder(clean_dir));
    }

    Err(UiError::InvalidPath(format!(
        "transcript '{}' and its parent folder do not exist",
        normalized.display()
    )))
}

/// Builds the `/select,"<file>"` argument string passed to `explorer.exe`, rejecting quotes,
/// NUL bytes, and control characters.
pub fn build_explorer_select_args(file: &Path) -> Result<String, UiError> {
    if file.as_os_str().is_empty() {
        return Err(UiError::InvalidPath("transcript path is empty".to_owned()));
    }
    if has_forbidden_shell_chars(file) {
        return Err(UiError::InvalidPath(
            "transcript path cannot contain quotes, NUL, or control characters".to_owned(),
        ));
    }
    let raw = file
        .to_str()
        .ok_or_else(|| UiError::InvalidPath("transcript path is not valid UTF-8".to_owned()))?;
    if raw.trim().is_empty() {
        return Err(UiError::InvalidPath("transcript path is blank".to_owned()));
    }
    Ok(format!("/select,\"{raw}\""))
}

fn system_windows_directory() -> Result<PathBuf, UiError> {
    // SAFETY: Passing `None` queries the required UTF-16 buffer length (including null terminator)
    // for the shared Windows directory.
    let required = unsafe { GetSystemWindowsDirectoryW(None) };
    if required == 0 {
        return Err(UiError::Windows {
            context: "GetSystemWindowsDirectoryW",
            source: windows::core::Error::from_thread(),
        });
    }

    let mut capacity = usize::try_from(required).map_err(|_| UiError::StreamOverflow)?;
    for _ in 0..3 {
        let mut buf = vec![0_u16; capacity];
        // SAFETY: `buf` is a writable UTF-16 slice of length `capacity`; Windows writes at most
        // `buf.len()` code units and returns either the copied count (excluding NUL) on success
        // or the required buffer length (including NUL) if `buf` was too small.
        let written = unsafe { GetSystemWindowsDirectoryW(Some(&mut buf)) };
        if written == 0 {
            return Err(UiError::Windows {
                context: "GetSystemWindowsDirectoryW",
                source: windows::core::Error::from_thread(),
            });
        }
        let written_usize = usize::try_from(written).map_err(|_| UiError::StreamOverflow)?;
        if written_usize < buf.len() {
            return Ok(PathBuf::from(OsString::from_wide(&buf[..written_usize])));
        }
        capacity = written_usize;
    }

    Err(UiError::InvalidPath(
        "could not determine system Windows directory".to_owned(),
    ))
}

fn resolve_explorer_executable() -> Result<PathBuf, UiError> {
    let windows_dir = system_windows_directory()?;
    let candidate = windows_dir.join("explorer.exe");
    validate_raw_local_shell_path(&candidate, "explorer")?;
    let canonical = canonicalize_local_shell_path(&candidate, "explorer")?;
    let metadata = fs::metadata(&canonical).map_err(|err| {
        UiError::InvalidPath(format!(
            "could not inspect explorer executable '{}': {err}",
            canonical.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(UiError::InvalidPath(format!(
            "explorer executable '{}' is not a file",
            canonical.display()
        )));
    }
    Ok(canonical)
}

/// Validates and opens a local directory in Windows Explorer via `ShellExecuteW` using the
/// explicit `"explore"` verb (rejecting NUL bytes, UNC/device paths, and non-directories).
pub fn open_folder_in_explorer(path: &Path) -> Result<(), UiError> {
    let safe_dir = validate_local_explorer_folder(path)?;
    shell_execute_explorer_folder(&safe_dir, SW_SHOWNORMAL)
}

/// Validates `path` and launches Windows File Explorer maximized (`SW_SHOWMAXIMIZED`) selecting
/// the saved local transcript `.txt` file, falling back to opening its parent directory maximized
/// if the file was moved or deleted.
pub fn reveal_transcript_in_explorer_maximized(path: &Path) -> Result<(), UiError> {
    match resolve_explorer_reveal_target(path)? {
        ExplorerRevealTarget::SelectFile(file) => {
            let args = build_explorer_select_args(&file)?;
            let explorer_exe = resolve_explorer_executable()?;
            let _com = ComGuard::init_sta()?;
            let explorer_wide = os_str_to_wide_null(explorer_exe.as_os_str());
            let args_wide = to_wide_null(&args);
            // SAFETY: STA COM is initialized on this thread; verb `w!("open")`, `explorer_wide`,
            // and `args_wide` are null-terminated UTF-16 strings referencing the canonicalized
            // system `explorer.exe` and a validated `/select` argument; `ShellExecuteW` returns an
            // `HINSTANCE` value `> 32` on success.
            let result = unsafe {
                ShellExecuteW(
                    None,
                    w!("open"),
                    PCWSTR(explorer_wide.as_ptr()),
                    PCWSTR(args_wide.as_ptr()),
                    PCWSTR::null(),
                    SW_SHOWMAXIMIZED,
                )
            };
            check_shell_execute_result(result, "ShellExecuteW(explorer /select)")
        }
        ExplorerRevealTarget::OpenParentFolder(dir) => {
            shell_execute_explorer_folder(&dir, SW_SHOWMAXIMIZED)
        }
    }
}

/// Normalizes a Win32 DPI value, falling back to `96` when `0` and clamping to `48..=480`.
const fn effective_dpi(dpi: u32) -> u32 {
    if dpi == 0 {
        DEFAULT_DPI
    } else if dpi < MIN_SETTINGS_DPI {
        MIN_SETTINGS_DPI
    } else if dpi > MAX_SETTINGS_DPI {
        MAX_SETTINGS_DPI
    } else {
        dpi
    }
}

/// Scales a 96-DPI logical pixel coordinate or dimension to physical pixels for `dpi`,
/// rounding to the nearest integer (`(logical_px * clamped_dpi + 48) / 96` for non-negative
/// values) and treating `0` as `96` DPI.
pub fn scale_logical_px(logical_px: i32, dpi: u32) -> i32 {
    let clamped_dpi = i64::from(effective_dpi(dpi));
    let numerator = i64::from(logical_px) * clamped_dpi;
    let rounded = if numerator >= 0 {
        (numerator + 48) / 96
    } else {
        (numerator - 48) / 96
    };
    i32::try_from(rounded).unwrap_or(if rounded >= 0 { i32::MAX } else { i32::MIN })
}

fn compute_outer_size_for_client_and_nc_dpi(
    content_dpi: u32,
    nc_dpi: u32,
) -> Result<(i32, i32), UiError> {
    let eff_content_dpi = effective_dpi(content_dpi);
    let eff_nc_dpi = effective_dpi(nc_dpi);
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, eff_content_dpi),
        bottom: scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, eff_content_dpi),
    };
    // SAFETY: `rect` is a valid writable `RECT`, `SETTINGS_WINDOW_STYLE` has no menu, and
    // `eff_nc_dpi` is clamped to `48..=480`.
    unsafe {
        AdjustWindowRectExForDpi(
            &raw mut rect,
            SETTINGS_WINDOW_STYLE,
            false,
            WINDOW_EX_STYLE(0),
            eff_nc_dpi,
        )
    }
    .map_err(win_err("AdjustWindowRectExForDpi"))?;
    Ok((rect.right - rect.left, rect.bottom - rect.top))
}

/// Computes the exact outer Win32 window `(width, height)` for the Audex Settings window at `dpi`
/// by scaling the 96-DPI logical client area and adding DPI-accurate non-client borders and title
/// bar via `AdjustWindowRectExForDpi`.
pub fn compute_settings_outer_size(dpi: u32) -> Result<(i32, i32), UiError> {
    compute_outer_size_for_client_and_nc_dpi(dpi, dpi)
}

fn compute_outer_size_for_client_and_nc_dpi_in_work_area(
    content_dpi: u32,
    nc_dpi: u32,
    work_area: Option<RECT>,
) -> Result<(i32, i32), UiError> {
    let (mut outer_w, mut outer_h) = compute_outer_size_for_client_and_nc_dpi(content_dpi, nc_dpi)?;
    if let Some(wa) = work_area {
        let avail_w = wa.right - wa.left;
        let avail_h = wa.bottom - wa.top;
        if avail_w > 0 {
            outer_w = outer_w.min(avail_w);
        }
        if avail_h > 0 {
            outer_h = outer_h.min(avail_h);
        }
    }
    Ok((outer_w, outer_h))
}

/// Computes the outer Win32 window `(width, height)` for the Audex Settings window at `dpi`,
/// clamping to `work_area` when provided so the window never overflows a monitor's taskbar work
/// area (for example, `1920x1080` at `175%` or `200%` scaling).
pub fn compute_settings_outer_size_for_work_area(
    dpi: u32,
    work_area: Option<RECT>,
) -> Result<(i32, i32), UiError> {
    compute_outer_size_for_client_and_nc_dpi_in_work_area(dpi, dpi, work_area)
}

fn clamp_origin_to_work_area(
    x: i32,
    y: i32,
    outer_w: i32,
    outer_h: i32,
    work_area: RECT,
) -> (i32, i32) {
    let max_x = (work_area.right - outer_w).max(work_area.left);
    let max_y = (work_area.bottom - outer_h).max(work_area.top);
    (
        x.clamp(work_area.left, max_x),
        y.clamp(work_area.top, max_y),
    )
}

fn monitor_work_area_from_handle(
    hmonitor: windows::Win32::Graphics::Gdi::HMONITOR,
) -> Option<RECT> {
    if hmonitor.is_invalid() {
        return None;
    }
    let mut info = MONITORINFO {
        cbSize: u32::try_from(size_of::<MONITORINFO>()).unwrap_or(40),
        ..MONITORINFO::default()
    };
    // SAFETY: `hmonitor` is a valid monitor handle and `info.cbSize` is initialized.
    if unsafe { GetMonitorInfoW(hmonitor, &raw mut info) }.as_bool() {
        Some(info.rcWork)
    } else {
        None
    }
}

fn monitor_work_area_for_window(hwnd: HWND) -> Option<RECT> {
    // SAFETY: `hwnd` is a valid top-level Win32 window handle on this UI thread.
    let hmonitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    monitor_work_area_from_handle(hmonitor).or_else(|| primary_work_area().ok())
}

fn monitor_work_area_for_rect(rect: &RECT) -> Option<RECT> {
    // SAFETY: `rect` is a valid `RECT` in virtual screen coordinates.
    let hmonitor = unsafe { MonitorFromRect(rect, MONITOR_DEFAULTTONEAREST) };
    monitor_work_area_from_handle(hmonitor).or_else(|| primary_work_area().ok())
}

fn actual_client_size(hwnd: HWND, fallback_dpi: u32) -> (i32, i32) {
    let mut client = RECT::default();
    // SAFETY: `hwnd` is a valid top-level Win32 window handle and `client` is writable.
    if unsafe { GetClientRect(hwnd, &raw mut client) }.is_ok() {
        let w = client.right - client.left;
        let h = client.bottom - client.top;
        if w > 0 && h > 0 {
            return (w, h);
        }
    }
    (
        scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, fallback_dpi),
        scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, fallback_dpi),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlLayoutRole {
    /// Fixed logical bounds (General tab, Audio tab, and header rows of Models tab).
    Static,
    /// Outer tab control frame whose size tracks the actual client area above the footer.
    TabFrame,
    /// First adaptive Models listbox (`installed_model_list`).
    InstalledList,
    /// Controls positioned between `installed_model_list` and `available_model_list`.
    BetweenLists,
    /// Second adaptive Models listbox (`available_model_list`).
    AvailableList,
    /// Controls positioned below `available_model_list` inside the Models tab.
    BelowAvailableList,
    /// License attributions static text at the bottom of the Models tab.
    ModelsAttributions,
    /// Footer status label pinned to the bottom-left of the actual client area.
    FooterStatus,
    /// Footer action button (`Save` / `Close`) pinned to the bottom-right of the actual client area.
    FooterButton,
}

#[derive(Debug, Clone, Copy)]
struct ControlPlacement {
    hwnd: HWND,
    logical_bounds: [i32; 4],
    role: ControlLayoutRole,
}

fn layout_control_rect(
    logical_bounds: [i32; 4],
    role: ControlLayoutRole,
    actual_client_w: i32,
    actual_client_h: i32,
    dpi: u32,
) -> [i32; 4] {
    let sx = scale_logical_px(logical_bounds[0], dpi);
    let sy = scale_logical_px(logical_bounds[1], dpi);
    let sw = scale_logical_px(logical_bounds[2], dpi);
    let sh = scale_logical_px(logical_bounds[3], dpi);

    let ideal_w = scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, dpi);
    let ideal_h = scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, dpi);
    let delta_w = (ideal_w - actual_client_w).max(0);
    let delta_h = (ideal_h - actual_client_h).max(0);

    if delta_w == 0 && delta_h == 0 {
        return [sx, sy, sw, sh];
    }

    let inst_ideal_h = scale_logical_px(INSTALLED_LIST_LOGICAL_HEIGHT, dpi);
    let avail_ideal_h = scale_logical_px(AVAILABLE_LIST_LOGICAL_HEIGHT, dpi);
    let min_list_h = scale_logical_px(MIN_MODEL_LIST_LOGICAL_HEIGHT, dpi);
    let inst_max_shrink = (inst_ideal_h - min_list_h).max(0);
    let avail_max_shrink = (avail_ideal_h - min_list_h).max(0);
    let total_list_slack = inst_max_shrink + avail_max_shrink;
    let list_shrink = delta_h.min(total_list_slack);
    let inst_shrink = if total_list_slack > 0 {
        let weighted = (i64::from(list_shrink) * i64::from(inst_max_shrink)
            + i64::from(total_list_slack) / 2)
            / i64::from(total_list_slack);
        i32::try_from(weighted).unwrap_or(0).min(inst_max_shrink)
    } else {
        0
    };
    let avail_shrink = (list_shrink - inst_shrink).min(avail_max_shrink);
    let inst_shrink = (list_shrink - avail_shrink).min(inst_max_shrink);
    let remaining_h = (delta_h - inst_shrink - avail_shrink).max(0);
    let attr_ideal_h = scale_logical_px(ATTRIBUTIONS_LOGICAL_HEIGHT, dpi);
    let min_attr_h = scale_logical_px(MIN_ATTRIBUTIONS_LOGICAL_HEIGHT, dpi);
    let attr_shrink = remaining_h.min((attr_ideal_h - min_attr_h).max(0));

    match role {
        ControlLayoutRole::Static => [sx, sy, sw, sh],
        ControlLayoutRole::TabFrame => [sx, sy, (sw - delta_w).max(1), (sh - delta_h).max(1)],
        ControlLayoutRole::InstalledList => {
            [sx, sy, (sw - delta_w).max(1), (sh - inst_shrink).max(1)]
        }
        ControlLayoutRole::BetweenLists => [sx, sy - inst_shrink, sw, sh],
        ControlLayoutRole::AvailableList => [
            sx,
            sy - inst_shrink,
            (sw - delta_w).max(1),
            (sh - avail_shrink).max(1),
        ],
        ControlLayoutRole::BelowAvailableList => [sx, sy - inst_shrink - avail_shrink, sw, sh],
        ControlLayoutRole::ModelsAttributions => [
            sx,
            sy - inst_shrink - avail_shrink,
            (sw - delta_w).max(1),
            (sh - attr_shrink).max(1),
        ],
        ControlLayoutRole::FooterStatus => [sx, sy - delta_h, (sw - delta_w).max(1), sh],
        ControlLayoutRole::FooterButton => [(sx - delta_w).max(0), sy - delta_h, sw, sh],
    }
}

fn relayout_controls(
    controls: &SettingsControls,
    actual_client_w: i32,
    actual_client_h: i32,
    dpi: u32,
) {
    for placement in &controls.placements {
        let [x, y, w, h] = layout_control_rect(
            placement.logical_bounds,
            placement.role,
            actual_client_w,
            actual_client_h,
            dpi,
        );
        // SAFETY: `placement.hwnd` is a valid child HWND owned by `Win32SettingsWindow`;
        // no `RefCell` borrow is held.
        let _ = unsafe {
            SetWindowPos(
                placement.hwnd,
                None,
                x,
                y,
                w,
                h,
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        };
    }
}

fn create_settings_icons_for_dpi(dpi: u32) -> Result<(OwnedIcon, OwnedIcon), UiError> {
    let big = OwnedIcon::from_raw(create_tray_hicon_sized(
        TrayState::Monitoring,
        system_icon_size_for_dpi(SM_CXICON, dpi, 32),
    )?);
    let small = OwnedIcon::from_raw(create_tray_hicon_sized(
        TrayState::Monitoring,
        system_icon_size_for_dpi(SM_CXSMICON, dpi, 16),
    )?);
    Ok((big, small))
}

fn apply_window_icons(hwnd: HWND, big: &OwnedIcon, small: &OwnedIcon) {
    // SAFETY: `hwnd` is a valid top-level Settings window on this UI thread, and callers retain
    // ownership of `big` and `small` in `SettingsWindowContext` for the lifetime of `hwnd`.
    unsafe {
        SendMessageW(
            hwnd,
            WM_SETICON,
            Some(WPARAM(ICON_BIG as usize)),
            Some(LPARAM(big.handle().0 as isize)),
        );
        SendMessageW(
            hwnd,
            WM_SETICON,
            Some(WPARAM(ICON_SMALL as usize)),
            Some(LPARAM(small.handle().0 as isize)),
        );
    }
}

fn scaled_model_list_horizontal_extent(dpi: u32) -> usize {
    usize::try_from(scale_logical_px(
        MODEL_LIST_HORIZONTAL_EXTENT_LOGICAL_PX,
        dpi,
    ))
    .unwrap_or(1200)
}

fn window_dpi(hwnd: HWND) -> u32 {
    // SAFETY: `hwnd` is a valid top-level Win32 window handle on this UI thread.
    let raw = unsafe { GetDpiForWindow(hwnd) };
    effective_dpi(raw)
}

fn enforce_tab_z_order(tab: HWND) {
    // SAFETY: `tab` is a valid `WC_TABCONTROLW` child control; moving it to `HWND_BOTTOM` keeps
    // every tab-page sibling control above the tab frame so `WC_TABCONTROLW` never overpaints them.
    let _ = unsafe {
        SetWindowPos(
            tab,
            Some(HWND_BOTTOM),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    };
}

fn force_repaint_settings(hwnd: HWND) {
    // SAFETY: `hwnd` is a valid top-level Settings window on the UI thread; invalidating and
    // immediately painting the window and all visible child controls prevents blank regions after
    // tab switches, reopen from tray, or DPI relayout.
    let _ = unsafe {
        RedrawWindow(
            Some(hwnd),
            None,
            None,
            RDW_INVALIDATE | RDW_ERASE | RDW_ALLCHILDREN | RDW_UPDATENOW,
        )
    };
}

struct SettingsControls {
    tab: HWND,
    placements: Vec<ControlPlacement>,
    general_controls: Vec<HWND>,
    models_controls: Vec<HWND>,
    audio_controls: Vec<HWND>,
    output_dir_edit: HWND,
    open_folder_btn: HWND,
    error_banner: HWND,
    mode_auto: HWND,
    mode_always_on: HWND,
    launch_at_signin: HWND,
    silence_timeout_edit: HWND,
    worker_idle_edit: HWND,
    gpu_summary: HWND,
    providers_status: HWND,
    ep_combo: HWND,
    cuda_pack_status: HWND,
    cuda_hint: HWND,
    cuda_install_btn: HWND,
    cuda_import_offline_btn: HWND,
    cuda_progress: HWND,
    cuda_cancel_btn: HWND,
    cuda_delete_btn: HWND,
    vad_status: HWND,
    vad_retry_btn: HWND,
    installed_model_list: HWND,
    available_model_list: HWND,
    model_set_active_btn: HWND,
    model_download_btn: HWND,
    model_cancel_btn: HWND,
    model_delete_btn: HWND,
    download_progress: HWND,
    download_status: HWND,
    attributions_label: HWND,
    audio_recovery_status: HWND,
    mic_level_label: HWND,
    mic_level_bar: HWND,
    system_level_label: HWND,
    system_level_bar: HWND,
    enable_diarization: HWND,
    enable_overlap: HWND,
    font_slider: HWND,
    font_value_label: HWND,
    footer_status: HWND,
    save_btn: HWND,
    #[cfg_attr(not(test), allow(dead_code))]
    close_btn: HWND,
}

struct SettingsWindowContext {
    state: SettingsFormState,
    controls: Rc<SettingsControls>,
    event_tx: Sender<UiEvent>,
    font: OwnedFont,
    icon_big: OwnedIcon,
    icon_small: OwnedIcon,
    error_bg_brush: OwnedBrush,
    outer_size: (i32, i32),
    suppress_change_events: bool,
    is_valid: bool,
    last_ep_combo: Option<([ProviderOptionView; 4], ExecutionProvider)>,
    last_cuda_phase: Option<CudaPackUiPhase>,
}

/// RAII guard that sets `suppress_change_events = true` without holding a `RefCell` borrow across
/// synchronous Win32 `SetWindowTextW` / `SendMessageW` calls.
struct SuppressChangeEventsGuard<'a> {
    ctx_rc: &'a Rc<RefCell<SettingsWindowContext>>,
    prev: bool,
}

impl<'a> SuppressChangeEventsGuard<'a> {
    fn enter(ctx_rc: &'a Rc<RefCell<SettingsWindowContext>>) -> Self {
        let prev = ctx_rc.try_borrow_mut().is_ok_and(|mut ctx| {
            let old = ctx.suppress_change_events;
            ctx.suppress_change_events = true;
            old
        });
        Self { ctx_rc, prev }
    }
}

impl Drop for SuppressChangeEventsGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut ctx) = self.ctx_rc.try_borrow_mut() {
            ctx.suppress_change_events = self.prev;
        }
    }
}

/// Native Win32 3-tab Settings window (`General`, `Models`, `Audio & Subtitles`).
pub struct Win32SettingsWindow {
    hwnd: HWND,
    context: Rc<RefCell<SettingsWindowContext>>,
}

impl Win32SettingsWindow {
    /// Creates the initially hidden native Win32 3-tab Settings window on the UI message thread.
    pub fn create(
        initial_config: &AppConfig,
        default_output_dir: PathBuf,
        event_tx: Sender<UiEvent>,
    ) -> Result<Self, UiError> {
        init_common_controls();
        let hinstance = current_hinstance()?;
        register_settings_class(hinstance)?;

        let init_work_area = primary_work_area().ok();
        let (init_w, init_h) =
            compute_settings_outer_size_for_work_area(DEFAULT_DPI, init_work_area)?;
        let (init_x, init_y) = centered_window_origin_in_work_area(init_w, init_h, init_work_area);
        let class_wide = to_wide_null(SETTINGS_CLASS_NAME);
        let title_wide = to_wide_null("Audex Settings");

        // SAFETY: Class is registered above and UTF-16 strings are null-terminated.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                PCWSTR(class_wide.as_ptr()),
                PCWSTR(title_wide.as_ptr()),
                SETTINGS_WINDOW_STYLE,
                init_x,
                init_y,
                init_w,
                init_h,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(win_err("CreateWindowExW(AudexSettingsWindowClass)"))?;

        let mut guard = PendingWindowGuard::new(hwnd);

        let dpi = window_dpi(hwnd);
        let work_area = monitor_work_area_for_window(hwnd);
        let (outer_w, outer_h) = compute_settings_outer_size_for_work_area(dpi, work_area)?;
        let (x, y) = centered_window_origin_in_work_area(outer_w, outer_h, work_area);

        let font = create_ui_font_for_dpi(dpi);
        let (icon_big, icon_small) = create_settings_icons_for_dpi(dpi)?;
        // Soft red background `#fee2e2` (`COLORREF` is `0x00BBGGRR`).
        // SAFETY: `CreateSolidBrush` creates a GDI brush owned by `OwnedBrush`.
        let error_bg_brush = OwnedBrush(unsafe { CreateSolidBrush(COLORREF(0x00E2_E2FE)) });

        let state = SettingsFormState::from_config(initial_config, default_output_dir);
        let is_valid = state.can_save();
        let initial_ep_combo = (
            state.provider_options(),
            state.display_selected_execution_provider(),
        );
        let controls = Rc::new(build_settings_controls(
            hwnd, hinstance, font.0, dpi, &state,
        )?);
        apply_window_icons(hwnd, &icon_big, &icon_small);
        enforce_tab_z_order(controls.tab);

        let context = Rc::new(RefCell::new(SettingsWindowContext {
            state,
            controls: Rc::clone(&controls),
            event_tx,
            font,
            icon_big,
            icon_small,
            error_bg_brush,
            outer_size: (outer_w, outer_h),
            suppress_change_events: false,
            is_valid,
            last_ep_combo: Some(initial_ep_combo),
            last_cuda_phase: None,
        }));

        let hwnd = guard.disarm();
        attach_window_context(hwnd, &context);

        // SAFETY: `hwnd` is a valid top-level window on the UI thread with `SettingsWindowContext`
        // attached (so `WM_GETMINMAXINFO` allows the computed target dimensions).
        let _ = unsafe {
            SetWindowPos(
                hwnd,
                None,
                x,
                y,
                outer_w,
                outer_h,
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        };
        let (actual_client_w, actual_client_h) = actual_client_size(hwnd, dpi);
        relayout_controls(&controls, actual_client_w, actual_client_h, dpi);
        enforce_tab_z_order(controls.tab);

        sync_controls_from_state(&context);
        let active_tab = context.borrow().state.active_tab;
        switch_visible_tab(&controls, active_tab);
        refresh_validation_ui(&context);

        Ok(Self { hwnd, context })
    }

    /// Returns the underlying Win32 `HWND`.
    pub const fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Returns `true` when the Settings window is currently visible.
    pub fn is_visible(&self) -> bool {
        // SAFETY: `self.hwnd` is a valid top-level window handle on the UI thread.
        unsafe { IsWindowVisible(self.hwnd) }.as_bool()
    }

    /// Shows the Settings window, restoring it if minimized, and brings it to the foreground.
    pub fn show_and_focus(&self) {
        let active_tab = self.context.borrow().state.active_tab;
        // SAFETY: `self.hwnd` is a valid top-level window on the UI thread; no `RefCell` borrow is held.
        unsafe {
            let show_cmd = if IsIconic(self.hwnd).as_bool() {
                SW_RESTORE
            } else {
                SW_SHOW
            };
            let _ = ShowWindow(self.hwnd, show_cmd);
            let _ = SetForegroundWindow(self.hwnd);
        }
        match active_tab {
            SettingsTab::Models => {
                refresh_hardware_ui(&self.context);
                refresh_models_list_and_selection(&self.context);
            }
            SettingsTab::AudioSubtitles => refresh_audio_meters_from_ctx(&self.context),
            SettingsTab::General => {}
        }
        force_repaint_settings(self.hwnd);
    }

    /// Hides the Settings window without exiting the tray application.
    pub fn hide(&self) {
        // SAFETY: `self.hwnd` is valid.
        let _ = unsafe { ShowWindow(self.hwnd, SW_HIDE) };
    }

    /// Replaces draft form values with an updated persisted [`AppConfig`] while preserving
    /// transient model list selection, install statuses, live audio levels, and active tab.
    pub fn update_config(&mut self, config: &AppConfig) {
        self.context.borrow_mut().state.apply_config(config);
        sync_controls_from_state(&self.context);
    }

    /// Updates only the active ASR profile in `Settings -> Models` and the validation footer,
    /// preserving any unsaved draft edits on `General` or `Audio & Subtitles`.
    pub fn update_active_model_profile(&mut self, profile_id: &str) {
        self.context
            .borrow_mut()
            .state
            .apply_active_model_profile(profile_id);
        refresh_models_list_and_selection(&self.context);
        refresh_validation_ui(&self.context);
    }

    /// Updates detected GPU hardware, provider readiness, and isolated CUDA runtime pack status
    /// in `Settings -> Models`.
    pub fn update_hardware_status(&mut self, hardware: HardwareProbeResult) {
        let active_tab = {
            let mut ctx = self.context.borrow_mut();
            ctx.state.set_hardware_status(hardware);
            ctx.state.active_tab
        };
        let needs_full_repaint = refresh_hardware_ui(&self.context);
        if needs_full_repaint && active_tab == SettingsTab::Models && self.is_visible() {
            force_repaint_settings(self.hwnd);
        }
    }

    /// Updates live dual-source WASAPI audio meters in the `Audio & Subtitles` tab, skipping
    /// Win32 control updates whenever the Settings window is hidden or another tab is active.
    pub fn update_audio_levels(&mut self, levels: AudioLevelsSnapshot) {
        let active_tab = {
            let mut ctx = self.context.borrow_mut();
            ctx.state.audio_levels = levels;
            ctx.state.active_tab
        };
        if active_tab == SettingsTab::AudioSubtitles && self.is_visible() {
            refresh_audio_meters_from_ctx(&self.context);
        }
    }

    /// Updates installed/downloading/error statuses for catalog models in the `Models` tab.
    pub fn update_model_statuses(&mut self, statuses: HashMap<String, ModelInstallStatus>) {
        {
            let mut ctx = self.context.borrow_mut();
            ctx.state.model_statuses = statuses;
            ctx.state.reconcile_model_selections();
        }
        refresh_models_list_and_selection(&self.context);
    }

    /// Updates streaming download progress for one profile in the `Models` tab, avoiding redundant
    /// list-box rebuilds when the displayed integer percentage has not changed or when updating
    /// `Silero VAD v6.3` (which renders outside both model lists).
    pub fn update_download_progress(
        &mut self,
        profile_id: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) {
        let (changed, was_installed) = {
            let mut ctx = self.context.borrow_mut();
            let was_installed = matches!(
                ctx.state.model_statuses.get(profile_id),
                Some(ModelInstallStatus::Installed)
            );
            let changed =
                ctx.state
                    .set_download_progress(profile_id, bytes_downloaded, total_bytes);
            if changed && profile_id != SILERO_VAD_PROFILE_ID && was_installed {
                ctx.state.reconcile_model_selections();
            }
            (changed, was_installed)
        };
        if !changed {
            return;
        }
        if profile_id == SILERO_VAD_PROFILE_ID {
            refresh_models_selection_ui(&self.context);
        } else if was_installed {
            refresh_models_list_and_selection(&self.context);
        } else {
            refresh_model_lists(&self.context, false, true);
        }
    }
}

impl Drop for Win32SettingsWindow {
    fn drop(&mut self) {
        detach_userdata_and_destroy::<SettingsWindowContext>(self.hwnd);
    }
}

fn init_common_controls() {
    static INIT: OnceLock<()> = OnceLock::new();
    INIT.get_or_init(|| {
        let icc = INITCOMMONCONTROLSEX {
            dwSize: u32::try_from(size_of::<INITCOMMONCONTROLSEX>()).unwrap_or(8),
            dwICC: ICC_TAB_CLASSES | ICC_PROGRESS_CLASS | ICC_BAR_CLASSES | ICC_STANDARD_CLASSES,
        };
        // SAFETY: `icc` is initialized with exact struct size and standard common control flags.
        let _ = unsafe { InitCommonControlsEx(&raw const icc) };
    });
}

fn system_icon_size_for_dpi(metric: SYSTEM_METRICS_INDEX, dpi: u32, fallback: u32) -> u32 {
    let eff_dpi = effective_dpi(dpi);
    // SAFETY: `GetSystemMetricsForDpi` is a pure read-only Win32 query for DPI-scaled icon sizes.
    let raw = unsafe { GetSystemMetricsForDpi(metric, eff_dpi) };
    u32::try_from(raw)
        .ok()
        .filter(|&px| px > 0)
        .unwrap_or(fallback)
        .clamp(16, 256)
}

fn create_ui_font_for_dpi(dpi: u32) -> OwnedFont {
    let face = to_wide_null("Segoe UI");
    let font_height = -scale_logical_px(SETTINGS_UI_FONT_LOGICAL_PX, dpi);
    // SAFETY: `CreateFontW` creates a standard logical font; `OwnedFont` calls `DeleteObject` on drop.
    let font = unsafe {
        CreateFontW(
            font_height,
            0,
            0,
            0,
            FW_NORMAL.0.cast_signed(),
            0,
            0,
            0,
            FONT_CHARSET(0),
            FONT_OUTPUT_PRECISION(0),
            FONT_CLIP_PRECISION(0),
            FONT_QUALITY(0),
            0,
            PCWSTR(face.as_ptr()),
        )
    };
    OwnedFont(font)
}

fn centered_window_origin_in_work_area(
    width: i32,
    height: i32,
    work_area: Option<RECT>,
) -> (i32, i32) {
    let Some(rect) = work_area.or_else(|| primary_work_area().ok()) else {
        return (120, 80);
    };
    let avail_w = rect.right - rect.left;
    let avail_h = rect.bottom - rect.top;
    let centered_x = rect.left + (avail_w - width) / 2;
    let centered_y = rect.top + (avail_h - height) / 2;
    clamp_origin_to_work_area(centered_x, centered_y, width, height, rect)
}

struct ChildSpec<'a> {
    class: PCWSTR,
    text: &'a str,
    style: WINDOW_STYLE,
    ex_style: WINDOW_EX_STYLE,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    id: isize,
}

fn create_child(
    parent: HWND,
    hinstance: HINSTANCE,
    font: windows::Win32::Graphics::Gdi::HFONT,
    spec: &ChildSpec<'_>,
) -> Result<HWND, UiError> {
    let text_wide = to_wide_null(spec.text);
    // SAFETY: `parent` and `hinstance` are valid; `class` and `text_wide` are null-terminated UTF-16.
    let child = unsafe {
        CreateWindowExW(
            spec.ex_style,
            spec.class,
            PCWSTR(text_wide.as_ptr()),
            WS_CHILD | WS_VISIBLE | WS_CLIPSIBLINGS | spec.style,
            spec.x,
            spec.y,
            spec.w,
            spec.h,
            Some(parent),
            Some(HMENU(spec.id as *mut c_void)),
            Some(hinstance),
            None,
        )
    }
    .map_err(win_err("CreateWindowExW(settings_child)"))?;

    if !font.is_invalid() {
        // SAFETY: Sending `WM_SETFONT` with a valid `HFONT` applies the UI font to `child`.
        unsafe {
            SendMessageW(
                child,
                WM_SETFONT,
                Some(WPARAM(font.0 as usize)),
                Some(LPARAM(1)),
            );
        }
    }
    Ok(child)
}

struct ControlFactory {
    parent: HWND,
    hinstance: HINSTANCE,
    font: windows::Win32::Graphics::Gdi::HFONT,
    dpi: u32,
    placements: Vec<ControlPlacement>,
}

impl ControlFactory {
    #[allow(clippy::too_many_arguments)]
    fn child_with_role(
        &mut self,
        class: PCWSTR,
        text: &str,
        style: WINDOW_STYLE,
        ex_style: WINDOW_EX_STYLE,
        logical_bounds: [i32; 4],
        id: isize,
        role: ControlLayoutRole,
    ) -> Result<HWND, UiError> {
        let child = create_child(
            self.parent,
            self.hinstance,
            self.font,
            &ChildSpec {
                class,
                text,
                style,
                ex_style,
                x: scale_logical_px(logical_bounds[0], self.dpi),
                y: scale_logical_px(logical_bounds[1], self.dpi),
                w: scale_logical_px(logical_bounds[2], self.dpi),
                h: scale_logical_px(logical_bounds[3], self.dpi),
                id,
            },
        )?;
        self.placements.push(ControlPlacement {
            hwnd: child,
            logical_bounds,
            role,
        });
        Ok(child)
    }

    fn child(
        &mut self,
        class: PCWSTR,
        text: &str,
        style: WINDOW_STYLE,
        ex_style: WINDOW_EX_STYLE,
        logical_bounds: [i32; 4],
        id: isize,
    ) -> Result<HWND, UiError> {
        self.child_with_role(
            class,
            text,
            style,
            ex_style,
            logical_bounds,
            id,
            ControlLayoutRole::Static,
        )
    }

    fn label(&mut self, text: &str, bounds: [i32; 4], id: isize) -> Result<HWND, UiError> {
        self.label_with_role(text, bounds, id, ControlLayoutRole::Static)
    }

    fn label_with_role(
        &mut self,
        text: &str,
        bounds: [i32; 4],
        id: isize,
        role: ControlLayoutRole,
    ) -> Result<HWND, UiError> {
        self.child_with_role(
            w!("STATIC"),
            text,
            WINDOW_STYLE(0),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
            role,
        )
    }

    fn button(
        &mut self,
        text: &str,
        bounds: [i32; 4],
        id: isize,
        style: u32,
    ) -> Result<HWND, UiError> {
        self.button_with_role(text, bounds, id, style, ControlLayoutRole::Static)
    }

    fn button_with_role(
        &mut self,
        text: &str,
        bounds: [i32; 4],
        id: isize,
        style: u32,
        role: ControlLayoutRole,
    ) -> Result<HWND, UiError> {
        self.child_with_role(
            w!("BUTTON"),
            text,
            WS_TABSTOP | WINDOW_STYLE(style),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
            role,
        )
    }

    fn push_button(
        &mut self,
        text: &str,
        bounds: [i32; 4],
        id: isize,
        role: ControlLayoutRole,
    ) -> Result<HWND, UiError> {
        self.button_with_role(
            text,
            bounds,
            id,
            u32::try_from(BS_PUSHBUTTON).unwrap_or(0),
            role,
        )
    }

    fn edit(
        &mut self,
        text: &str,
        extra_style: u32,
        bounds: [i32; 4],
        id: isize,
    ) -> Result<HWND, UiError> {
        self.child(
            w!("EDIT"),
            text,
            WS_TABSTOP | WS_BORDER | WINDOW_STYLE(extra_style),
            WS_EX_CLIENTEDGE,
            bounds,
            id,
        )
    }

    fn progress(&mut self, bounds: [i32; 4], id: isize) -> Result<HWND, UiError> {
        self.progress_with_role(bounds, id, ControlLayoutRole::Static)
    }

    fn progress_with_role(
        &mut self,
        bounds: [i32; 4],
        id: isize,
        role: ControlLayoutRole,
    ) -> Result<HWND, UiError> {
        let bar = self.child_with_role(
            PROGRESS_CLASSW,
            "",
            WINDOW_STYLE(0),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
            role,
        )?;
        // SAFETY: `bar` is a valid `PROGRESS_CLASSW` control configured for `0..=100`.
        unsafe {
            SendMessageW(bar, PBM_SETRANGE, None, Some(LPARAM(100 << 16)));
        }
        Ok(bar)
    }
}

fn insert_tab_item(tab: HWND, index: usize, label: &str) {
    let mut wide = to_wide_null(label);
    let item = TCITEMW {
        mask: TCIF_TEXT,
        pszText: PWSTR(wide.as_mut_ptr()),
        ..TCITEMW::default()
    };
    // SAFETY: `tab` is a `WC_TABCONTROLW` control and `item.pszText` stays valid for `SendMessageW`.
    unsafe {
        SendMessageW(
            tab,
            TCM_INSERTITEMW,
            Some(WPARAM(index)),
            Some(LPARAM((&raw const item) as isize)),
        );
    }
}

fn build_settings_controls(
    parent: HWND,
    hinstance: HINSTANCE,
    font: windows::Win32::Graphics::Gdi::HFONT,
    dpi: u32,
    state: &SettingsFormState,
) -> Result<SettingsControls, UiError> {
    let mut f = ControlFactory {
        parent,
        hinstance,
        font,
        dpi,
        placements: Vec::new(),
    };
    let tab = f.child_with_role(
        WC_TABCONTROLW,
        "",
        WS_TABSTOP,
        WINDOW_EX_STYLE(0),
        [16, 12, 712, 548],
        IDC_TAB_CONTROL,
        ControlLayoutRole::TabFrame,
    )?;
    insert_tab_item(tab, 0, "General");
    insert_tab_item(tab, 1, "Models");
    insert_tab_item(tab, 2, "Audio & Subtitles");

    let general = build_general_tab(&mut f)?;
    let models = build_models_tab(&mut f, state)?;
    let audio = build_audio_tab(&mut f)?;

    let footer_status = f.label_with_role(
        "Settings valid",
        [18, 576, 512, 22],
        IDC_FOOTER_STATUS,
        ControlLayoutRole::FooterStatus,
    )?;
    let save_btn = f.button_with_role(
        "Save",
        [540, 572, 90, 30],
        IDC_SAVE_BTN,
        u32::try_from(BS_DEFPUSHBUTTON).unwrap_or(1),
        ControlLayoutRole::FooterButton,
    )?;
    let close_btn = f.button_with_role(
        "Close",
        [638, 572, 90, 30],
        IDC_CLOSE_BTN,
        u32::try_from(BS_PUSHBUTTON).unwrap_or(0),
        ControlLayoutRole::FooterButton,
    )?;

    Ok(SettingsControls {
        tab,
        placements: f.placements,
        general_controls: general.all,
        models_controls: models.all,
        audio_controls: audio.all,
        output_dir_edit: general.output_dir_edit,
        open_folder_btn: general.open_folder_btn,
        error_banner: general.error_banner,
        mode_auto: general.mode_auto,
        mode_always_on: general.mode_always_on,
        launch_at_signin: general.launch_at_signin,
        silence_timeout_edit: general.silence_timeout_edit,
        worker_idle_edit: general.worker_idle_edit,
        gpu_summary: models.hw.gpu_summary,
        providers_status: models.hw.providers_status,
        ep_combo: models.hw.ep_combo,
        cuda_pack_status: models.hw.cuda_pack_status,
        cuda_hint: models.hw.cuda_hint,
        cuda_install_btn: models.hw.cuda_install_btn,
        cuda_import_offline_btn: models.hw.cuda_import_offline_btn,
        cuda_progress: models.hw.cuda_progress,
        cuda_cancel_btn: models.hw.cuda_cancel_btn,
        cuda_delete_btn: models.hw.cuda_delete_btn,
        vad_status: models.vad_status,
        vad_retry_btn: models.vad_retry_btn,
        installed_model_list: models.installed_model_list,
        available_model_list: models.available_model_list,
        model_set_active_btn: models.set_active_btn,
        model_download_btn: models.download_btn,
        model_cancel_btn: models.cancel_btn,
        model_delete_btn: models.delete_btn,
        download_progress: models.download_progress,
        download_status: models.download_status,
        attributions_label: models.attributions_label,
        audio_recovery_status: audio.recovery_status,
        mic_level_label: audio.mic_label,
        mic_level_bar: audio.mic_bar,
        system_level_label: audio.system_label,
        system_level_bar: audio.system_bar,
        enable_diarization: audio.enable_diarization,
        enable_overlap: audio.enable_overlap,
        font_slider: audio.font_slider,
        font_value_label: audio.font_value_label,
        footer_status,
        save_btn,
        close_btn,
    })
}

struct GeneralTabHandles {
    all: Vec<HWND>,
    output_dir_edit: HWND,
    open_folder_btn: HWND,
    error_banner: HWND,
    mode_auto: HWND,
    mode_always_on: HWND,
    launch_at_signin: HWND,
    silence_timeout_edit: HWND,
    worker_idle_edit: HWND,
}

fn build_general_tab(f: &mut ControlFactory) -> Result<GeneralTabHandles, UiError> {
    let push = u32::try_from(BS_PUSHBUTTON).unwrap_or(0);
    let radio = u32::try_from(BS_AUTORADIOBUTTON).unwrap_or(9);
    let check = u32::try_from(BS_AUTOCHECKBOX).unwrap_or(3);
    let auto_hscroll = u32::try_from(ES_AUTOHSCROLL).unwrap_or(0);

    let lbl_out = f.label(
        "Transcript Output Folder (plain-text YYYYMMDDHHMM <summary>.txt; zero raw audio saved):",
        [36, 48, 668, 20],
        0,
    )?;
    let output_dir_edit = f.edit("", auto_hscroll, [36, 72, 468, 26], IDC_OUTPUT_DIR_EDIT)?;
    let browse_btn = f.button("Browse...", [514, 72, 86, 26], IDC_BROWSE_BTN, push)?;
    let open_folder_btn = f.button("Open Folder", [608, 72, 96, 26], IDC_OPEN_FOLDER_BTN, push)?;
    // Intentionally excluded from `GeneralTabHandles::all` so `switch_visible_tab` never shows an
    // empty pink banner; visibility is controlled exclusively by `refresh_validation_ui`.
    let error_banner = f.label("", [36, 104, 668, 34], IDC_ERROR_BANNER)?;
    // SAFETY: Start hidden until an actual validation or folder-picker error is present.
    let _ = unsafe { ShowWindow(error_banner, SW_HIDE) };

    let lbl_mode = f.label("Listening Mode", [36, 148, 300, 20], 0)?;
    let mode_auto = f.button(
        "Auto-listen (Voice-activated — CPU Silero VAD, 0 MB idle VRAM)",
        [36, 172, 640, 22],
        IDC_MODE_AUTO,
        radio | WS_GROUP.0,
    )?;
    let mode_always_on = f.button(
        "Always-on (Keep transcription worker active while listening is enabled)",
        [36, 198, 640, 22],
        IDC_MODE_ALWAYS_ON,
        radio,
    )?;

    let lbl_startup = f.label("Startup & Resource Management", [36, 238, 400, 20], 0)?;
    let launch_at_signin = f.button(
        "Launch Audex at Windows sign-in (HKCU Run, current user only)",
        [36, 264, 640, 22],
        IDC_LAUNCH_AT_SIGNIN,
        check,
    )?;
    let lbl_silence = f.label(
        "End session after continuous silence (seconds, 10-300):",
        [36, 304, 460, 22],
        0,
    )?;
    let silence_timeout_edit = f.edit("30", 0, [560, 300, 100, 26], IDC_SILENCE_TIMEOUT_EDIT)?;
    let lbl_idle = f.label(
        "Release worker & VRAM after idle timeout (seconds, 15-600):",
        [36, 342, 460, 22],
        0,
    )?;
    let worker_idle_edit = f.edit("60", 0, [560, 338, 100, 26], IDC_WORKER_IDLE_EDIT)?;

    Ok(GeneralTabHandles {
        all: vec![
            lbl_out,
            output_dir_edit,
            browse_btn,
            open_folder_btn,
            lbl_mode,
            mode_auto,
            mode_always_on,
            lbl_startup,
            launch_at_signin,
            lbl_silence,
            silence_timeout_edit,
            lbl_idle,
            worker_idle_edit,
        ],
        output_dir_edit,
        open_folder_btn,
        error_banner,
        mode_auto,
        mode_always_on,
        launch_at_signin,
        silence_timeout_edit,
        worker_idle_edit,
    })
}

struct ModelsTabHandles {
    all: Vec<HWND>,
    hw: EpAndCudaHandles,
    vad_status: HWND,
    vad_retry_btn: HWND,
    installed_model_list: HWND,
    available_model_list: HWND,
    set_active_btn: HWND,
    download_btn: HWND,
    cancel_btn: HWND,
    delete_btn: HWND,
    download_progress: HWND,
    download_status: HWND,
    attributions_label: HWND,
}

fn create_model_listbox(
    f: &mut ControlFactory,
    bounds: [i32; 4],
    id: isize,
    role: ControlLayoutRole,
) -> Result<HWND, UiError> {
    let list = f.child_with_role(
        w!("LISTBOX"),
        "",
        WS_TABSTOP
            | WS_BORDER
            | WS_VSCROLL
            | WS_HSCROLL
            | WINDOW_STYLE(u32::try_from(LBS_NOTIFY).unwrap_or(1)),
        WS_EX_CLIENTEDGE,
        bounds,
        id,
        role,
    )?;
    let horizontal_extent = scaled_model_list_horizontal_extent(f.dpi);
    // SAFETY: `list` is a valid `LISTBOX`; setting horizontal extent enables scrolling for long rows.
    unsafe {
        SendMessageW(
            list,
            LB_SETHORIZONTALEXTENT,
            Some(WPARAM(horizontal_extent)),
            None,
        );
    }
    Ok(list)
}

const fn ep_to_combo_index(ep: ExecutionProvider) -> usize {
    match ep {
        ExecutionProvider::Auto => 0,
        ExecutionProvider::DirectMl => 1,
        ExecutionProvider::Cuda => 2,
        ExecutionProvider::Cpu => 3,
    }
}

const fn combo_index_to_ep(idx: isize) -> ExecutionProvider {
    match idx {
        1 => ExecutionProvider::DirectMl,
        2 => ExecutionProvider::Cuda,
        3 => ExecutionProvider::Cpu,
        _ => ExecutionProvider::Auto,
    }
}

fn populate_ep_combo(
    ep_combo: HWND,
    options: &[ProviderOptionView; 4],
    selected: ExecutionProvider,
) {
    // SAFETY: `ep_combo` is a valid Win32 `COMBOBOX` child control and each label is UTF-16 NUL-terminated.
    unsafe {
        SendMessageW(ep_combo, CB_RESETCONTENT, None, None);
        for opt in options {
            let wide = to_wide_null(&opt.label);
            SendMessageW(
                ep_combo,
                CB_ADDSTRING,
                None,
                Some(LPARAM(wide.as_ptr() as isize)),
            );
        }
        SendMessageW(
            ep_combo,
            CB_SETCURSEL,
            Some(WPARAM(ep_to_combo_index(selected))),
            None,
        );
    }
}

struct EpAndCudaHandles {
    gpu_summary: HWND,
    providers_status: HWND,
    lbl_ep: HWND,
    ep_combo: HWND,
    cuda_pack_status: HWND,
    cuda_hint: HWND,
    cuda_install_btn: HWND,
    cuda_import_offline_btn: HWND,
    cuda_progress: HWND,
    cuda_cancel_btn: HWND,
    cuda_delete_btn: HWND,
}

impl EpAndCudaHandles {
    const fn always_shown_handles(&self) -> [HWND; 6] {
        [
            self.gpu_summary,
            self.providers_status,
            self.lbl_ep,
            self.ep_combo,
            self.cuda_pack_status,
            self.cuda_hint,
        ]
    }
}

fn build_ep_and_cuda_rows(
    f: &mut ControlFactory,
    state: &SettingsFormState,
) -> Result<EpAndCudaHandles, UiError> {
    let cuda_view = state.cuda_pack_row_view();
    let gpu_summary = f.label(
        &cuda_view.gpu_summary_line,
        [36, 44, 668, 18],
        IDC_GPU_SUMMARY,
    )?;
    let providers_status = f.label(
        &cuda_view.providers_status_line,
        [36, 62, 668, 18],
        IDC_PROVIDERS_STATUS,
    )?;

    let lbl_ep = f.label(
        "Execution Provider (INT8 -> CPU; DirectML/CUDA -> FP32/FP16):",
        [36, 86, 404, 20],
        0,
    )?;
    let ep_combo = f.child(
        w!("COMBOBOX"),
        "",
        WS_TABSTOP | WS_VSCROLL | WINDOW_STYLE(u32::try_from(CBS_DROPDOWNLIST).unwrap_or(3)),
        WINDOW_EX_STYLE(0),
        [444, 83, 260, 160],
        IDC_EP_COMBO,
    )?;
    populate_ep_combo(
        ep_combo,
        &state.provider_options(),
        state.display_selected_execution_provider(),
    );

    let cuda_pack_status = f.label(
        &cuda_view.pack_status_line,
        [36, 112, 424, 18],
        IDC_CUDA_PACK_STATUS,
    )?;
    let cuda_install_btn = f.push_button(
        cuda_view.install_label,
        [466, 109, 76, 24],
        IDC_CUDA_INSTALL,
        ControlLayoutRole::Static,
    )?;
    let cuda_import_offline_btn = f.push_button(
        "Import Offline Folder...",
        [548, 109, 156, 24],
        IDC_CUDA_IMPORT_OFFLINE,
        ControlLayoutRole::Static,
    )?;
    let cuda_progress = f.progress([466, 113, 152, 16], IDC_CUDA_PROGRESS)?;
    let cuda_cancel_btn = f.push_button(
        "Cancel",
        [624, 109, 80, 24],
        IDC_CUDA_CANCEL,
        ControlLayoutRole::Static,
    )?;
    let cuda_delete_btn = f.push_button(
        "Delete",
        [624, 109, 80, 24],
        IDC_CUDA_DELETE,
        ControlLayoutRole::Static,
    )?;
    let cuda_hint = f.label(
        &cuda_view.license_or_hint_line,
        [36, 134, 668, 18],
        IDC_CUDA_HINT,
    )?;

    // Start conditional CUDA action controls hidden; `refresh_hardware_ui` shows only active ones.
    for ctrl in [
        cuda_install_btn,
        cuda_import_offline_btn,
        cuda_progress,
        cuda_cancel_btn,
        cuda_delete_btn,
    ] {
        // SAFETY: Valid child control created above.
        let _ = unsafe { ShowWindow(ctrl, SW_HIDE) };
    }

    Ok(EpAndCudaHandles {
        gpu_summary,
        providers_status,
        lbl_ep,
        ep_combo,
        cuda_pack_status,
        cuda_hint,
        cuda_install_btn,
        cuda_import_offline_btn,
        cuda_progress,
        cuda_cancel_btn,
        cuda_delete_btn,
    })
}

fn build_models_tab(
    f: &mut ControlFactory,
    state: &SettingsFormState,
) -> Result<ModelsTabHandles, UiError> {
    use ControlLayoutRole::{
        AvailableList, BelowAvailableList, BetweenLists, InstalledList, ModelsAttributions,
    };

    let hw = build_ep_and_cuda_rows(f, state)?;
    let vad_row = state.vad_row_view();
    let vad_status = f.label(&vad_row.full_text, [36, 158, 586, 18], IDC_VAD_STATUS)?;
    let vad_retry_btn = f.push_button(
        "Retry",
        [630, 155, 74, 24],
        IDC_VAD_RETRY,
        ControlLayoutRole::Static,
    )?;

    let lbl_installed = f.label(
        "Installed Models (Set Active for ASR \u{00b7} Add-ons are Auto-used):",
        [36, 184, 668, 18],
        0,
    )?;
    let installed_model_list = create_model_listbox(
        f,
        [36, 204, 668, INSTALLED_LIST_LOGICAL_HEIGHT],
        IDC_INSTALLED_MODEL_LIST,
        InstalledList,
    )?;
    let set_active_btn = f.push_button(
        "Set Active",
        [36, 293, 96, 25],
        IDC_MODEL_SET_ACTIVE,
        BetweenLists,
    )?;
    let delete_btn = f.push_button("Delete", [140, 293, 84, 25], IDC_MODEL_DELETE, BetweenLists)?;
    let import_btn = f.push_button(
        "Import Offline Folder...",
        [416, 293, 174, 25],
        IDC_IMPORT_OFFLINE,
        BetweenLists,
    )?;
    let rebuild_btn = f.push_button(
        "Rebuild Cache",
        [598, 293, 106, 25],
        IDC_REBUILD_CACHE,
        BetweenLists,
    )?;

    let lbl_available = f.label_with_role(
        "Available Models Catalog (Explicit User Download Only):",
        [36, 324, 668, 18],
        0,
        BetweenLists,
    )?;
    let available_model_list = create_model_listbox(
        f,
        [36, 344, 668, AVAILABLE_LIST_LOGICAL_HEIGHT],
        IDC_AVAILABLE_MODEL_LIST,
        AvailableList,
    )?;
    let download_btn = f.push_button(
        "Download",
        [36, 447, 96, 25],
        IDC_MODEL_DOWNLOAD,
        BelowAvailableList,
    )?;
    let cancel_btn = f.push_button(
        "Cancel",
        [140, 447, 84, 25],
        IDC_MODEL_CANCEL,
        BelowAvailableList,
    )?;
    let download_progress = f.progress_with_role(
        [236, 451, 468, 16],
        IDC_DOWNLOAD_PROGRESS,
        BelowAvailableList,
    )?;
    let download_status = f.label_with_role(
        IDLE_DOWNLOAD_STATUS,
        [36, 476, 668, 22],
        IDC_DOWNLOAD_STATUS,
        BelowAvailableList,
    )?;
    let attributions_label = f.label_with_role(
        &format!("License Attributions: {}", state.attributions_summary()),
        [36, 502, 668, ATTRIBUTIONS_LOGICAL_HEIGHT],
        IDC_ATTRIBUTIONS_LABEL,
        ModelsAttributions,
    )?;

    let mut all = Vec::with_capacity(21);
    all.extend(hw.always_shown_handles());
    all.extend([
        vad_status,
        vad_retry_btn,
        lbl_installed,
        installed_model_list,
        set_active_btn,
        delete_btn,
        import_btn,
        rebuild_btn,
        lbl_available,
        available_model_list,
        download_btn,
        cancel_btn,
        download_progress,
        download_status,
        attributions_label,
    ]);

    Ok(ModelsTabHandles {
        all,
        hw,
        vad_status,
        vad_retry_btn,
        installed_model_list,
        available_model_list,
        set_active_btn,
        download_btn,
        cancel_btn,
        delete_btn,
        download_progress,
        download_status,
        attributions_label,
    })
}

struct AudioTabHandles {
    all: Vec<HWND>,
    recovery_status: HWND,
    mic_label: HWND,
    mic_bar: HWND,
    system_label: HWND,
    system_bar: HWND,
    enable_diarization: HWND,
    enable_overlap: HWND,
    font_slider: HWND,
    font_value_label: HWND,
}

fn build_audio_tab(f: &mut ControlFactory) -> Result<AudioTabHandles, UiError> {
    let check = u32::try_from(BS_AUTOCHECKBOX).unwrap_or(3);
    let defaults = AudioLevelsSnapshot::default();
    let lbl_capture = f.label("Live Dual-Source WASAPI Capture", [36, 46, 320, 20], 0)?;
    let recovery_status = f.label(
        &defaults.recovery_status,
        [380, 46, 324, 20],
        IDC_AUDIO_RECOVERY_STATUS,
    )?;
    let mic_label = f.label(
        &format_mic_meter_label(&defaults.mic_device_name, defaults.mic_dbfs),
        [36, 74, 668, 20],
        IDC_MIC_LEVEL_LABEL,
    )?;
    let mic_bar = f.progress([36, 96, 668, 18], IDC_MIC_LEVEL_BAR)?;
    let system_label = f.label(
        &format_system_meter_label(&defaults.system_device_name, defaults.system_dbfs),
        [36, 124, 668, 20],
        IDC_SYSTEM_LEVEL_LABEL,
    )?;
    let system_bar = f.progress([36, 146, 668, 18], IDC_SYSTEM_LEVEL_BAR)?;

    let multi_speaker_section_label =
        f.label(MULTI_SPEAKER_SECTION_LABEL, [36, 180, 400, 20], 0)?;
    let enable_diarization = f.button(
        DIARIZATION_CHECKBOX_LABEL,
        [36, 204, 668, 22],
        IDC_ENABLE_DIARIZATION,
        check,
    )?;
    let diarization_hint_label = f.label(DIARIZATION_HINT_LABEL, [56, 226, 648, 18], 0)?;
    let enable_overlap = f.button(
        OVERLAP_CHECKBOX_LABEL,
        [36, 250, 668, 22],
        IDC_ENABLE_OVERLAP,
        check,
    )?;
    let overlap_hint_label = f.label(OVERLAP_HINT_LABEL, [56, 272, 648, 18], 0)?;

    let lbl_overlay = f.label(
        "Floating Subtitle Overlay — Font Size (10–32 pt, default: 12 pt, HiDPI + CJK fallback):",
        [36, 304, 668, 20],
        0,
    )?;
    let font_slider = f.child(
        TRACKBAR_CLASSW,
        "",
        WS_TABSTOP,
        WINDOW_EX_STYLE(0),
        [36, 328, 560, 34],
        IDC_FONT_SLIDER,
    )?;
    let font_range = (isize::from(MAX_SUBTITLE_FONT_SIZE.cast_signed()) << 16)
        | isize::from(MIN_SUBTITLE_FONT_SIZE.cast_signed());
    // SAFETY: `font_slider` is a valid `TRACKBAR_CLASSW` control; range is `10..=32`.
    unsafe {
        SendMessageW(
            font_slider,
            TBM_SETRANGE,
            Some(WPARAM(1)),
            Some(LPARAM(font_range)),
        );
    }
    let font_value_label = f.label("12 pt", [612, 334, 90, 22], IDC_FONT_VALUE_LABEL)?;

    Ok(AudioTabHandles {
        all: vec![
            lbl_capture,
            recovery_status,
            mic_label,
            mic_bar,
            system_label,
            system_bar,
            multi_speaker_section_label,
            enable_diarization,
            diarization_hint_label,
            enable_overlap,
            overlap_hint_label,
            lbl_overlay,
            font_slider,
            font_value_label,
        ],
        recovery_status,
        mic_label,
        mic_bar,
        system_label,
        system_bar,
        enable_diarization,
        enable_overlap,
        font_slider,
        font_value_label,
    })
}

fn switch_visible_tab(controls: &SettingsControls, tab: SettingsTab) {
    let show_tab = |handles: &[HWND], visible: bool| {
        let cmd = if visible { SW_SHOW } else { SW_HIDE };
        for &h in handles {
            // SAFETY: Each `h` is a valid child window handle owned by `Win32SettingsWindow`.
            let _ = unsafe { ShowWindow(h, cmd) };
        }
    };
    show_tab(&controls.general_controls, tab == SettingsTab::General);
    show_tab(&controls.models_controls, tab == SettingsTab::Models);
    show_tab(&controls.audio_controls, tab == SettingsTab::AudioSubtitles);
    if tab != SettingsTab::Models {
        for ctrl in [
            controls.cuda_install_btn,
            controls.cuda_import_offline_btn,
            controls.cuda_progress,
            controls.cuda_cancel_btn,
            controls.cuda_delete_btn,
        ] {
            // SAFETY: Conditional CUDA controls are always hidden on non-Models tabs.
            let _ = unsafe { ShowWindow(ctrl, SW_HIDE) };
        }
    }
    enforce_tab_z_order(controls.tab);
}

fn refresh_hardware_ui(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) -> bool {
    let _suppress = SuppressChangeEventsGuard::enter(ctx_rc);

    let snapshot = {
        let Ok(mut ctx) = ctx_rc.try_borrow_mut() else {
            return false;
        };
        let options = ctx.state.provider_options();
        let display_ep = ctx.state.display_selected_execution_provider();
        let phase = CudaPackUiPhase::from_hardware(&ctx.state.hardware);
        let combo_key = (options.clone(), display_ep);
        let combo_changed = ctx.last_ep_combo.as_ref() != Some(&combo_key);
        let phase_changed = ctx.last_cuda_phase != Some(phase);
        if combo_changed {
            ctx.last_ep_combo = Some(combo_key);
        }
        if phase_changed {
            ctx.last_cuda_phase = Some(phase);
        }
        (
            Rc::clone(&ctx.controls),
            options,
            display_ep,
            ctx.state.cuda_pack_row_view(),
            ctx.state.provider_hint.clone(),
            ctx.state.active_tab == SettingsTab::Models,
            combo_changed,
            phase_changed,
        )
    };

    let (
        controls,
        options,
        display_ep,
        view,
        provider_hint,
        on_models_tab,
        combo_changed,
        phase_changed,
    ) = snapshot;

    set_window_text(controls.gpu_summary, &view.gpu_summary_line);
    set_window_text(controls.providers_status, &view.providers_status_line);
    if combo_changed {
        populate_ep_combo(controls.ep_combo, &options, display_ep);
    }
    set_window_text(controls.cuda_pack_status, &view.pack_status_line);
    let hint_text = provider_hint
        .as_deref()
        .unwrap_or(&view.license_or_hint_line);
    set_window_text(controls.cuda_hint, hint_text);
    set_window_text(controls.cuda_install_btn, view.install_label);

    set_button_enabled_preserving_focus(
        controls.cuda_install_btn,
        view.show_install && view.install_enabled,
        controls.tab,
    );
    set_button_enabled_preserving_focus(
        controls.cuda_import_offline_btn,
        view.show_import_offline && view.import_offline_enabled,
        controls.tab,
    );
    set_button_enabled_preserving_focus(
        controls.cuda_cancel_btn,
        view.show_cancel && view.cancel_enabled,
        controls.tab,
    );
    set_button_enabled_preserving_focus(
        controls.cuda_delete_btn,
        view.show_delete && view.delete_enabled,
        controls.tab,
    );

    let show_if = |ctrl: HWND, visible: bool| {
        // SAFETY: `ctrl` is a valid child control handle owned by `Win32SettingsWindow`.
        let _ = unsafe {
            ShowWindow(
                ctrl,
                if on_models_tab && visible {
                    SW_SHOW
                } else {
                    SW_HIDE
                },
            )
        };
    };
    show_if(controls.cuda_install_btn, view.show_install);
    show_if(controls.cuda_import_offline_btn, view.show_import_offline);
    show_if(controls.cuda_progress, view.progress_percent.is_some());
    show_if(controls.cuda_cancel_btn, view.show_cancel);
    show_if(controls.cuda_delete_btn, view.show_delete);

    // SAFETY: `cuda_progress`, `providers_status`, `cuda_pack_status`, and `cuda_hint` are valid
    // child controls.
    unsafe {
        SendMessageW(
            controls.cuda_progress,
            PBM_SETPOS,
            Some(WPARAM(view.progress_percent.unwrap_or(0) as usize)),
            None,
        );
        let _ = InvalidateRect(Some(controls.providers_status), None, true);
        let _ = InvalidateRect(Some(controls.cuda_pack_status), None, true);
        let _ = InvalidateRect(Some(controls.cuda_hint), None, true);
    }

    combo_changed || phase_changed
}

fn sync_controls_from_state(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    let _suppress = SuppressChangeEventsGuard::enter(ctx_rc);

    let snapshot = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        let s = &ctx.state;
        (
            Rc::clone(&ctx.controls),
            s.output_dir_text.clone(),
            s.session_silence_timeout_text.clone(),
            s.worker_idle_timeout_text.clone(),
            s.listening_mode,
            s.launch_at_signin,
            s.enable_remote_diarization,
            s.enable_overlap_separation,
            s.subtitle_font_size,
            s.attributions_summary(),
        )
    };

    let (
        c,
        output_dir_text,
        silence_text,
        idle_text,
        listening_mode,
        launch_at_signin,
        enable_remote_diarization,
        enable_overlap_separation,
        subtitle_font_size,
        attributions,
    ) = snapshot;

    set_window_text(c.output_dir_edit, &output_dir_text);
    set_window_text(c.silence_timeout_edit, &silence_text);
    set_window_text(c.worker_idle_edit, &idle_text);

    // SAFETY: Radio, checkbox, and trackbar handles are valid child controls; no `RefCell`
    // borrow is held while sending messages.
    unsafe {
        SendMessageW(
            c.mode_auto,
            BM_SETCHECK,
            Some(WPARAM(if listening_mode == ListeningMode::VoiceActivated {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.mode_always_on,
            BM_SETCHECK,
            Some(WPARAM(if listening_mode == ListeningMode::AlwaysOn {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.launch_at_signin,
            BM_SETCHECK,
            Some(WPARAM(if launch_at_signin {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.enable_diarization,
            BM_SETCHECK,
            Some(WPARAM(if enable_remote_diarization {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.enable_overlap,
            BM_SETCHECK,
            Some(WPARAM(if enable_overlap_separation {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.font_slider,
            TBM_SETPOS,
            Some(WPARAM(1)),
            Some(LPARAM(isize::from(subtitle_font_size.cast_signed()))),
        );
    }

    set_window_text(c.font_value_label, &format!("{subtitle_font_size} pt"));
    set_window_text(
        c.attributions_label,
        &format!("License Attributions: {attributions}"),
    );
    refresh_hardware_ui(ctx_rc);
    refresh_models_list_and_selection(ctx_rc);
    refresh_audio_meters_from_ctx(ctx_rc);
    refresh_validation_ui(ctx_rc);
}

fn refresh_validation_ui(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    let snapshot = {
        let Ok(mut ctx) = ctx_rc.try_borrow_mut() else {
            return;
        };
        let validation = ctx.state.validate();
        let can_save = validation.can_save();
        ctx.is_valid = can_save;
        let first_error = validation.first_error().map(str::to_owned);
        let output_dir_ok = validation.output_dir_error.is_none();
        let active_tab = ctx.state.active_tab;
        let listening_label = ctx.state.listening_mode.display_label();
        let profile_name = audex_core::catalog::find_profile(&ctx.state.active_model_profile)
            .map_or_else(
                || ctx.state.active_model_profile.clone(),
                |p| p.display_name.to_owned(),
            );
        (
            Rc::clone(&ctx.controls),
            can_save,
            output_dir_ok,
            active_tab,
            first_error,
            listening_label,
            profile_name,
        )
    };

    let (controls, can_save, output_dir_ok, active_tab, first_error, listening_label, profile_name) =
        snapshot;

    // SAFETY: `save_btn` and `open_folder_btn` are valid child controls; no `RefCell` borrow held.
    unsafe {
        let _ = EnableWindow(controls.save_btn, can_save);
        let _ = EnableWindow(controls.open_folder_btn, output_dir_ok);
    }

    if let Some(err) = first_error {
        set_window_text(controls.error_banner, &format!("! {err}"));
        set_window_text(
            controls.footer_status,
            "Fix validation errors before saving. Previous settings remain active.",
        );
        let banner_cmd = if active_tab == SettingsTab::General {
            SW_SHOW
        } else {
            SW_HIDE
        };
        // SAFETY: `error_banner` is a valid child static control.
        let _ = unsafe { ShowWindow(controls.error_banner, banner_cmd) };
    } else {
        set_window_text(controls.error_banner, "");
        set_window_text(
            controls.footer_status,
            &format_footer_status(active_tab, listening_label, &profile_name),
        );
        // SAFETY: `error_banner` is hidden whenever there are no validation errors.
        let _ = unsafe { ShowWindow(controls.error_banner, SW_HIDE) };
    }

    // SAFETY: Invalidate `footer_status` so `WM_CTLCOLORSTATIC` repaints with updated crimson/normal state.
    let _ = unsafe { InvalidateRect(Some(controls.footer_status), None, true) };
}

fn show_general_dialog_error(ctx_rc: &Rc<RefCell<SettingsWindowContext>>, message: &str) {
    let snapshot = {
        let Ok(mut ctx) = ctx_rc.try_borrow_mut() else {
            return;
        };
        ctx.is_valid = false;
        (Rc::clone(&ctx.controls), ctx.state.active_tab)
    };
    let (controls, active_tab) = snapshot;
    set_window_text(controls.error_banner, &format!("! {message}"));
    set_window_text(controls.footer_status, message);
    let banner_cmd = if active_tab == SettingsTab::General {
        SW_SHOW
    } else {
        SW_HIDE
    };
    // SAFETY: `error_banner` and `footer_status` are valid child static controls.
    unsafe {
        let _ = ShowWindow(controls.error_banner, banner_cmd);
        let _ = InvalidateRect(Some(controls.footer_status), None, true);
    }
}

fn populate_model_listbox(
    list: HWND,
    lines: &[String],
    selected_index: Option<usize>,
    empty_placeholder: &str,
) {
    // SAFETY: `list` is a valid Win32 `LISTBOX` child control; no `RefCell` borrow is held.
    // Wrapping bulk updates in `WM_SETREDRAW(0..1)` followed by `RedrawWindow` prevents flicker,
    // preserves the user's vertical scroll offset (`LB_GETTOPINDEX`/`LB_SETTOPINDEX`), and
    // guarantees immediate painting with zero blank regions.
    unsafe {
        let prev_top_index = SendMessageW(list, LB_GETTOPINDEX, None, None).0;
        SendMessageW(list, WM_SETREDRAW, Some(WPARAM(0)), None);
        SendMessageW(list, LB_RESETCONTENT, None, None);
        if lines.is_empty() {
            let wide = to_wide_null(empty_placeholder);
            SendMessageW(
                list,
                LB_ADDSTRING,
                None,
                Some(LPARAM(wide.as_ptr() as isize)),
            );
            SendMessageW(list, LB_SETCURSEL, Some(WPARAM(usize::MAX)), None);
        } else {
            for line in lines {
                let wide = to_wide_null(line);
                SendMessageW(
                    list,
                    LB_ADDSTRING,
                    None,
                    Some(LPARAM(wide.as_ptr() as isize)),
                );
            }
            let sel = selected_index.unwrap_or(usize::MAX);
            SendMessageW(list, LB_SETCURSEL, Some(WPARAM(sel)), None);
            if let Ok(top) = usize::try_from(prev_top_index)
                && top > 0
            {
                let clamped_top = top.min(lines.len().saturating_sub(1));
                SendMessageW(list, LB_SETTOPINDEX, Some(WPARAM(clamped_top)), None);
            }
        }
        SendMessageW(list, WM_SETREDRAW, Some(WPARAM(1)), None);
        let _ = RedrawWindow(
            Some(list),
            None,
            None,
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_UPDATENOW,
        );
    }
}

fn refresh_model_lists(
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
    refresh_installed: bool,
    refresh_available: bool,
) {
    let snapshot = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        let installed = refresh_installed.then(|| {
            let rows = ctx.state.installed_model_rows();
            let lines: Vec<String> = rows.iter().map(CatalogRowView::format_list_line).collect();
            let sel =
                resolve_selection_index(&rows, ctx.state.selected_installed_profile_id.as_deref());
            (lines, sel)
        });
        let available = refresh_available.then(|| {
            let rows = ctx.state.available_model_rows();
            let lines: Vec<String> = rows.iter().map(CatalogRowView::format_list_line).collect();
            let sel =
                resolve_selection_index(&rows, ctx.state.selected_available_profile_id.as_deref());
            (lines, sel)
        });
        (Rc::clone(&ctx.controls), installed, available)
    };

    let (controls, installed, available) = snapshot;
    if let Some((lines, sel)) = installed {
        populate_model_listbox(
            controls.installed_model_list,
            &lines,
            sel,
            EMPTY_INSTALLED_MODELS_PLACEHOLDER,
        );
    }
    if let Some((lines, sel)) = available {
        populate_model_listbox(
            controls.available_model_list,
            &lines,
            sel,
            EMPTY_AVAILABLE_MODELS_PLACEHOLDER,
        );
    }

    refresh_models_selection_ui(ctx_rc);
}

fn refresh_models_list_and_selection(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    refresh_model_lists(ctx_rc, true, true);
}

fn set_button_enabled_preserving_focus(ctrl: HWND, enabled: bool, fallback: HWND) {
    // SAFETY: `ctrl` and `fallback` are valid child controls owned by `Win32SettingsWindow` on the
    // UI thread, and no `RefCell` borrow is held. Moving focus to `fallback` before disabling a
    // focused button prevents Win32 keyboard navigation (`Tab`/`Esc`) from stalling.
    unsafe {
        if !enabled && GetFocus() == ctrl {
            let _ = SetFocus(Some(fallback));
        }
        let _ = EnableWindow(ctrl, enabled);
    }
}

fn refresh_models_selection_ui(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    let snapshot = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        (Rc::clone(&ctx.controls), ctx.state.models_selection_view())
    };

    let (controls, view) = snapshot;
    set_window_text(controls.vad_status, &view.vad_row.full_text);
    // SAFETY: Invalidate `vad_status` so `WM_CTLCOLORSTATIC` repaints crimson/normal text cleanly.
    let _ = unsafe { InvalidateRect(Some(controls.vad_status), None, true) };
    set_window_text(controls.model_download_btn, view.download_button.label());
    set_window_text(controls.download_status, &view.status_text);

    set_button_enabled_preserving_focus(
        controls.vad_retry_btn,
        view.vad_row.can_retry,
        controls.tab,
    );
    set_button_enabled_preserving_focus(
        controls.model_set_active_btn,
        view.can_set_active,
        controls.installed_model_list,
    );
    set_button_enabled_preserving_focus(
        controls.model_delete_btn,
        view.can_delete,
        controls.installed_model_list,
    );
    set_button_enabled_preserving_focus(
        controls.model_download_btn,
        view.download_button.is_enabled(),
        controls.available_model_list,
    );
    set_button_enabled_preserving_focus(
        controls.model_cancel_btn,
        view.can_cancel,
        controls.available_model_list,
    );

    // SAFETY: `download_progress` is a valid `PROGRESS_CLASSW` child control; no `RefCell` borrow held.
    unsafe {
        SendMessageW(
            controls.download_progress,
            PBM_SETPOS,
            Some(WPARAM(view.progress_pct as usize)),
            None,
        );
    }
}

fn refresh_audio_meters_from_ctx(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    let snapshot = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        (Rc::clone(&ctx.controls), ctx.state.audio_levels.clone())
    };
    let (controls, levels) = snapshot;
    refresh_audio_meters(&controls, &levels);
}

fn refresh_audio_meters(controls: &SettingsControls, levels: &AudioLevelsSnapshot) {
    set_window_text(controls.audio_recovery_status, &levels.recovery_status);
    set_window_text(
        controls.mic_level_label,
        &format_mic_meter_label(&levels.mic_device_name, levels.mic_dbfs),
    );
    set_window_text(
        controls.system_level_label,
        &format_system_meter_label(&levels.system_device_name, levels.system_dbfs),
    );
    let mic_pct = usize::try_from(dbfs_to_meter_percent(levels.mic_dbfs)).unwrap_or(0);
    let system_pct = usize::try_from(dbfs_to_meter_percent(levels.system_dbfs)).unwrap_or(0);
    // SAFETY: Both handles are valid `PROGRESS_CLASSW` controls.
    unsafe {
        SendMessageW(
            controls.mic_level_bar,
            PBM_SETPOS,
            Some(WPARAM(mic_pct)),
            None,
        );
        SendMessageW(
            controls.system_level_bar,
            PBM_SETPOS,
            Some(WPARAM(system_pct)),
            None,
        );
    }
}

fn emit_settings_event(tx: &Sender<UiEvent>, event: UiEvent) {
    if let Err(err) = tx.try_send(event) {
        warn!(error = %err, "dropping Settings UI event because event channel is full or closed");
    }
}

fn read_checkbox_checked(ctrl: HWND) -> bool {
    // SAFETY: `ctrl` is a valid Win32 checkbox handle; no `RefCell` borrow is held.
    unsafe { SendMessageW(ctrl, BM_GETCHECK, None, None) }
        .0
        .cast_unsigned()
        == BST_CHECKED
}

fn handle_general_or_audio_command(
    hwnd: HWND,
    cmd_id: isize,
    notify_code: u32,
    controls: &SettingsControls,
    event_tx: &Sender<UiEvent>,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) -> bool {
    match (cmd_id, notify_code) {
        (IDC_OUTPUT_DIR_EDIT, code) if code == EN_CHANGE => {
            let text = get_window_text(controls.output_dir_edit);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.output_dir_text = text;
            }
            refresh_validation_ui(ctx_rc);
        }
        (IDC_SILENCE_TIMEOUT_EDIT, code) if code == EN_CHANGE => {
            let text = get_window_text(controls.silence_timeout_edit);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.session_silence_timeout_text = text;
            }
            refresh_validation_ui(ctx_rc);
        }
        (IDC_WORKER_IDLE_EDIT, code) if code == EN_CHANGE => {
            let text = get_window_text(controls.worker_idle_edit);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.worker_idle_timeout_text = text;
            }
            refresh_validation_ui(ctx_rc);
        }
        (IDC_BROWSE_BTN, code) if code == BN_CLICKED => {
            // No `RefCell` borrow is held across the modal `IFileOpenDialog::Show` call.
            match pick_folder_dialog(hwnd, "Select Transcript Output Folder") {
                Ok(Some(folder)) => {
                    let folder_text = folder.to_string_lossy().into_owned();
                    if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                        ctx.state.output_dir_text.clone_from(&folder_text);
                    }
                    {
                        let _suppress = SuppressChangeEventsGuard::enter(ctx_rc);
                        set_window_text(controls.output_dir_edit, &folder_text);
                    }
                    refresh_validation_ui(ctx_rc);
                }
                Ok(None) => {}
                Err(err) => {
                    warn!(error = %err, "failed to open folder picker dialog");
                    show_general_dialog_error(
                        ctx_rc,
                        &format!("Could not open folder picker: {err}"),
                    );
                }
            }
        }
        (IDC_OPEN_FOLDER_BTN, code) if code == BN_CLICKED => {
            let target_dir = ctx_rc
                .try_borrow()
                .ok()
                .map(|ctx| ctx.state.resolved_output_dir());
            emit_settings_event(event_tx, UiEvent::OpenOutputFolder(target_dir));
        }
        (IDC_MODE_AUTO, code) if code == BN_CLICKED => {
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.listening_mode = ListeningMode::VoiceActivated;
            }
            refresh_validation_ui(ctx_rc);
        }
        (IDC_MODE_ALWAYS_ON, code) if code == BN_CLICKED => {
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.listening_mode = ListeningMode::AlwaysOn;
            }
            refresh_validation_ui(ctx_rc);
        }
        (IDC_LAUNCH_AT_SIGNIN, code) if code == BN_CLICKED => {
            let checked = read_checkbox_checked(controls.launch_at_signin);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.launch_at_signin = checked;
            }
        }
        (IDC_ENABLE_DIARIZATION, code) if code == BN_CLICKED => {
            let checked = read_checkbox_checked(controls.enable_diarization);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.enable_remote_diarization = checked;
            }
        }
        (IDC_ENABLE_OVERLAP, code) if code == BN_CLICKED => {
            let checked = read_checkbox_checked(controls.enable_overlap);
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.enable_overlap_separation = checked;
            }
        }
        _ => return false,
    }
    true
}

fn handle_model_list_selchange(
    list: HWND,
    is_installed_list: bool,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) {
    // SAFETY: `list` is a valid `LISTBOX`; no `RefCell` borrow held.
    let idx = unsafe { SendMessageW(list, LB_GETCURSEL, None, None) }.0;
    let is_empty = ctx_rc.try_borrow_mut().is_ok_and(|mut ctx| {
        let rows = ctx.state.non_vad_model_rows(is_installed_list);
        let selected_slot = if is_installed_list {
            &mut ctx.state.selected_installed_profile_id
        } else {
            &mut ctx.state.selected_available_profile_id
        };
        if rows.is_empty() {
            *selected_slot = None;
            true
        } else {
            if let Ok(u) = usize::try_from(idx) {
                *selected_slot = rows.get(u).map(|row| row.id.to_owned());
            }
            false
        }
    });
    if is_empty {
        // SAFETY: Clear visual selection highlight on the empty-state placeholder row.
        unsafe {
            SendMessageW(list, LB_SETCURSEL, Some(WPARAM(usize::MAX)), None);
        }
    }
    refresh_models_selection_ui(ctx_rc);
}

fn handle_cuda_and_ep_command(
    hwnd: HWND,
    cmd_id: isize,
    notify_code: u32,
    controls: &SettingsControls,
    event_tx: &Sender<UiEvent>,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) -> bool {
    match (cmd_id, notify_code) {
        (IDC_EP_COMBO, code) if code == CBN_SELCHANGE => {
            // SAFETY: `ep_combo` is a valid `COMBOBOX`; no `RefCell` borrow held.
            let idx = unsafe { SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None) }.0;
            let chosen = combo_index_to_ep(idx);
            let outcome = ctx_rc.try_borrow_mut().ok().map(|mut ctx| {
                let res = ctx.state.try_select_execution_provider(chosen);
                let display_ep = ctx.state.display_selected_execution_provider();
                let default_hint = ctx.state.cuda_pack_row_view().license_or_hint_line;
                ctx.last_ep_combo = Some((ctx.state.provider_options(), display_ep));
                (res, display_ep, default_hint)
            });
            if let Some((res, display_ep, default_hint)) = outcome {
                match res {
                    Ok(()) => set_window_text(controls.cuda_hint, &default_hint),
                    Err(hint) => {
                        let _suppress = SuppressChangeEventsGuard::enter(ctx_rc);
                        // SAFETY: Restore previous valid EP selection immediately on `ep_combo`.
                        unsafe {
                            SendMessageW(
                                controls.ep_combo,
                                CB_SETCURSEL,
                                Some(WPARAM(ep_to_combo_index(display_ep))),
                                None,
                            );
                        }
                        set_window_text(controls.cuda_hint, &hint);
                    }
                }
                // SAFETY: Repaint `cuda_hint` so crimson/normal text color matches rejection state.
                let _ = unsafe { InvalidateRect(Some(controls.cuda_hint), None, true) };
            }
        }
        (IDC_CUDA_INSTALL, code) if code == BN_CLICKED => {
            let allowed = ctx_rc.try_borrow().is_ok_and(|ctx| {
                let view = ctx.state.cuda_pack_row_view();
                view.show_install && view.install_enabled
            });
            if allowed {
                emit_settings_event(event_tx, UiEvent::InstallCudaRuntime);
            }
        }
        (IDC_CUDA_CANCEL, code) if code == BN_CLICKED => {
            let allowed = ctx_rc.try_borrow().is_ok_and(|ctx| {
                let view = ctx.state.cuda_pack_row_view();
                view.show_cancel && view.cancel_enabled
            });
            if allowed {
                emit_settings_event(event_tx, UiEvent::CancelCudaRuntimeInstall);
            }
        }
        (IDC_CUDA_DELETE, code) if code == BN_CLICKED => {
            let allowed = ctx_rc.try_borrow().is_ok_and(|ctx| {
                let view = ctx.state.cuda_pack_row_view();
                view.show_delete && view.delete_enabled
            });
            if allowed {
                emit_settings_event(event_tx, UiEvent::DeleteCudaRuntime);
            }
        }
        (IDC_CUDA_IMPORT_OFFLINE, code) if code == BN_CLICKED => {
            let allowed = ctx_rc.try_borrow().is_ok_and(|ctx| {
                let view = ctx.state.cuda_pack_row_view();
                view.show_import_offline && view.import_offline_enabled
            });
            if allowed {
                match pick_folder_dialog(hwnd, "Select Offline CUDA Runtime Folder") {
                    Ok(Some(folder)) => {
                        emit_settings_event(event_tx, UiEvent::ImportCudaRuntimeOffline(folder));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        warn!(error = %err, "failed to open offline CUDA runtime folder picker");
                        set_window_text(controls.cuda_hint, &format!("Folder picker error: {err}"));
                    }
                }
            }
        }
        _ => return false,
    }
    true
}

fn handle_models_command(
    hwnd: HWND,
    cmd_id: isize,
    notify_code: u32,
    controls: &SettingsControls,
    event_tx: &Sender<UiEvent>,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) -> bool {
    if handle_cuda_and_ep_command(hwnd, cmd_id, notify_code, controls, event_tx, ctx_rc) {
        return true;
    }
    match (cmd_id, notify_code) {
        (IDC_VAD_RETRY, code) if code == BN_CLICKED => {
            let can_retry = ctx_rc
                .try_borrow()
                .is_ok_and(|ctx| ctx.state.vad_row_view().can_retry);
            if can_retry {
                emit_settings_event(
                    event_tx,
                    UiEvent::DownloadModel(SILERO_VAD_PROFILE_ID.to_owned()),
                );
            }
        }
        (IDC_INSTALLED_MODEL_LIST, code) if code == LBN_SELCHANGE => {
            handle_model_list_selchange(controls.installed_model_list, true, ctx_rc);
        }
        (IDC_AVAILABLE_MODEL_LIST, code) if code == LBN_SELCHANGE => {
            handle_model_list_selchange(controls.available_model_list, false, ctx_rc);
        }
        (IDC_MODEL_SET_ACTIVE, code) if code == BN_CLICKED => {
            let selected = ctx_rc
                .try_borrow()
                .ok()
                .and_then(|ctx| ctx.state.selected_activatable_asr_profile());
            if let Some(id) = selected {
                emit_settings_event(event_tx, UiEvent::SetActiveModel(id.to_owned()));
            }
        }
        (IDC_MODEL_DOWNLOAD, code) if code == BN_CLICKED => {
            let selected = ctx_rc.try_borrow().ok().and_then(|ctx| {
                ctx.state.selected_available_row().and_then(|row| {
                    (!matches!(row.status, ModelInstallStatus::Downloading { .. }))
                        .then_some(row.id)
                })
            });
            if let Some(id) = selected {
                emit_settings_event(event_tx, UiEvent::DownloadModel(id.to_owned()));
            }
        }
        (IDC_MODEL_CANCEL, code) if code == BN_CLICKED => {
            let selected = ctx_rc.try_borrow().ok().and_then(|ctx| {
                ctx.state.selected_available_row().and_then(|row| {
                    matches!(row.status, ModelInstallStatus::Downloading { .. }).then_some(row.id)
                })
            });
            if let Some(id) = selected {
                emit_settings_event(event_tx, UiEvent::CancelDownload(id.to_owned()));
            }
        }
        (IDC_MODEL_DELETE, code) if code == BN_CLICKED => {
            let selected = ctx_rc
                .try_borrow()
                .ok()
                .and_then(|ctx| ctx.state.selected_installed_row().map(|row| row.id));
            if let Some(id) = selected {
                emit_settings_event(event_tx, UiEvent::DeleteModel(id.to_owned()));
            }
        }
        (IDC_IMPORT_OFFLINE, code) if code == BN_CLICKED => {
            // No `RefCell` borrow is held across the modal `IFileOpenDialog::Show` call.
            match pick_folder_dialog(hwnd, "Select Offline Model Folder") {
                Ok(Some(folder)) => {
                    emit_settings_event(event_tx, UiEvent::ImportOfflineFolder(folder));
                }
                Ok(None) => {}
                Err(err) => {
                    warn!(error = %err, "failed to open offline model folder picker");
                    set_window_text(
                        controls.download_status,
                        &format!("Folder picker error: {err}"),
                    );
                }
            }
        }
        (IDC_REBUILD_CACHE, code) if code == BN_CLICKED => {
            emit_settings_event(event_tx, UiEvent::RebuildCache);
        }
        _ => return false,
    }
    true
}

fn handle_settings_command(
    hwnd: HWND,
    cmd_id: isize,
    notify_code: u32,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) {
    let (suppressed, controls, event_tx) = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        (
            ctx.suppress_change_events,
            Rc::clone(&ctx.controls),
            ctx.event_tx.clone(),
        )
    };
    if suppressed {
        return;
    }

    if handle_general_or_audio_command(hwnd, cmd_id, notify_code, &controls, &event_tx, ctx_rc)
        || handle_models_command(hwnd, cmd_id, notify_code, &controls, &event_tx, ctx_rc)
    {
        return;
    }

    let cancel_cmd_id = isize::try_from(IDCANCEL.0).unwrap_or(2);
    match (cmd_id, notify_code) {
        (IDC_SAVE_BTN, code) if code == BN_CLICKED => {
            let cfg_res = ctx_rc
                .try_borrow()
                .ok()
                .map(|ctx| ctx.state.to_app_config());
            match cfg_res {
                Some(Ok(cfg)) => emit_settings_event(&event_tx, UiEvent::SaveConfig(cfg)),
                Some(Err(_)) => refresh_validation_ui(ctx_rc),
                None => {}
            }
        }
        (id, code) if (id == IDC_CLOSE_BTN || id == cancel_cmd_id) && code == BN_CLICKED => {
            // SAFETY: Hiding Settings (Close button or Esc/`IDCANCEL`) leaves the tray app running.
            let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
        }
        _ => {}
    }
}

fn register_settings_class(hinstance: HINSTANCE) -> Result<(), UiError> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    // SAFETY: `IDC_ARROW` is a standard system cursor resource ID.
    let arrow_cursor = unsafe { LoadCursorW(None, IDC_ARROW) }.unwrap_or_default();
    let btnface_brush = HBRUSH((COLOR_BTNFACE.0 + 1) as *mut c_void);
    register_window_class_once(
        &REGISTERED,
        SETTINGS_CLASS_NAME,
        hinstance,
        Some(settings_wnd_proc),
        arrow_cursor,
        btnface_brush,
    )
}

fn handle_dpi_changed(
    hwnd: HWND,
    wparam: WPARAM,
    lparam: LPARAM,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) {
    let low_word = u32::try_from(wparam.0 & 0xFFFF).unwrap_or(0);
    let new_dpi = if low_word > 0 {
        effective_dpi(low_word)
    } else {
        window_dpi(hwnd)
    };
    let nc_dpi = window_dpi(hwnd);

    let suggested_ptr = lparam.0 as *const RECT;
    let suggested_rect = if suggested_ptr.is_null() {
        None
    } else {
        // SAFETY: `WM_DPICHANGED` passes a valid pointer to Windows' suggested `RECT` in `lparam`.
        Some(unsafe { *suggested_ptr })
    };
    let work_area = suggested_rect
        .as_ref()
        .and_then(monitor_work_area_for_rect)
        .or_else(|| monitor_work_area_for_window(hwnd));
    let Ok((outer_w, outer_h)) =
        compute_outer_size_for_client_and_nc_dpi_in_work_area(new_dpi, nc_dpi, work_area)
    else {
        return;
    };

    let (raw_x, raw_y) = if let Some(suggested) = suggested_rect {
        (suggested.left, suggested.top)
    } else {
        let mut current = RECT::default();
        // SAFETY: `hwnd` is a valid top-level window handle on this UI thread.
        if unsafe { GetWindowRect(hwnd, &raw mut current) }.is_ok() {
            (current.left, current.top)
        } else {
            centered_window_origin_in_work_area(outer_w, outer_h, work_area)
        }
    };
    let (anchor_x, anchor_y) = match work_area {
        Some(wa) => clamp_origin_to_work_area(raw_x, raw_y, outer_w, outer_h, wa),
        None => (raw_x, raw_y),
    };

    let controls = {
        let Ok(mut ctx) = ctx_rc.try_borrow_mut() else {
            return;
        };
        ctx.outer_size = (outer_w, outer_h);
        Rc::clone(&ctx.controls)
    };

    // SAFETY: `hwnd` is a valid top-level window handle on the UI thread; no `RefCell` borrow held.
    let _ = unsafe {
        SetWindowPos(
            hwnd,
            None,
            anchor_x,
            anchor_y,
            outer_w,
            outer_h,
            SWP_NOZORDER | SWP_NOACTIVATE,
        )
    };

    // Create the new DPI-scaled font and apply it to every child control BEFORE replacing
    // `ctx.font` so the previous `HFONT` is dropped only after no control references it.
    let new_font = create_ui_font_for_dpi(new_dpi);
    let new_font_handle = new_font.0;
    if !new_font_handle.is_invalid() {
        for placement in &controls.placements {
            // SAFETY: Each `placement.hwnd` is a valid child HWND owned by `hwnd`;
            // `new_font_handle` stays alive until moved into `ctx.font` immediately after.
            unsafe {
                SendMessageW(
                    placement.hwnd,
                    WM_SETFONT,
                    Some(WPARAM(new_font_handle.0 as usize)),
                    Some(LPARAM(0)),
                );
            }
        }
        if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
            ctx.font = new_font;
        }
    }

    // Refresh icons for the new monitor DPI if creation succeeds; send `WM_SETICON` before
    // dropping the previous `OwnedIcon` handles.
    if let Ok((new_big, new_small)) = create_settings_icons_for_dpi(new_dpi) {
        apply_window_icons(hwnd, &new_big, &new_small);
        if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
            ctx.icon_big = new_big;
            ctx.icon_small = new_small;
        }
    }

    let (actual_client_w, actual_client_h) = actual_client_size(hwnd, new_dpi);
    relayout_controls(&controls, actual_client_w, actual_client_h, new_dpi);

    let scaled_extent = scaled_model_list_horizontal_extent(new_dpi);
    // SAFETY: Both handles are valid `LISTBOX` child controls owned by `hwnd`.
    unsafe {
        SendMessageW(
            controls.installed_model_list,
            LB_SETHORIZONTALEXTENT,
            Some(WPARAM(scaled_extent)),
            None,
        );
        SendMessageW(
            controls.available_model_list,
            LB_SETHORIZONTALEXTENT,
            Some(WPARAM(scaled_extent)),
            None,
        );
    }

    enforce_tab_z_order(controls.tab);
    force_repaint_settings(hwnd);
}

fn handle_get_minmax_info(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) -> LRESULT {
    let mmi_ptr = lparam.0 as *mut MINMAXINFO;
    if mmi_ptr.is_null() {
        // SAFETY: Delegate when `lparam` is null.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: Let `DefWindowProcW` populate default monitor track limits, then ensure
    // `ptMaxTrackSize` allows the exact DPI-scaled Settings dimensions so `Save` and
    // `Close` are never truncated on smaller displays.
    let _ = unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    if let Ok(ctx) = ctx_rc.try_borrow() {
        let (outer_w, outer_h) = ctx.outer_size;
        // SAFETY: `WM_GETMINMAXINFO` passes a valid writable `MINMAXINFO` pointer.
        unsafe {
            let mmi = &mut *mmi_ptr;
            mmi.ptMaxTrackSize.x = mmi.ptMaxTrackSize.x.max(outer_w);
            mmi.ptMaxTrackSize.y = mmi.ptMaxTrackSize.y.max(outer_h);
        }
    }
    LRESULT(0)
}

fn handle_settings_notify(
    hwnd: HWND,
    lparam: LPARAM,
    ctx_rc: &Rc<RefCell<SettingsWindowContext>>,
) -> bool {
    let hdr_ptr = lparam.0 as *const NMHDR;
    if hdr_ptr.is_null() {
        return false;
    }
    // SAFETY: `WM_NOTIFY` passes a valid pointer to an `NMHDR` struct in `lparam`.
    let hdr = unsafe { *hdr_ptr };
    let controls = ctx_rc.try_borrow().ok().map(|ctx| Rc::clone(&ctx.controls));
    if let Some(controls) = controls
        && hdr.hwndFrom == controls.tab
        && hdr.code == TCN_SELCHANGE
    {
        // SAFETY: `controls.tab` is a valid `WC_TABCONTROLW`; no `RefCell` borrow held.
        let idx = unsafe { SendMessageW(controls.tab, TCM_GETCURSEL, None, None) }.0;
        let new_tab = SettingsTab::from_index(idx);
        if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
            ctx.state.active_tab = new_tab;
        }
        switch_visible_tab(&controls, new_tab);
        refresh_validation_ui(ctx_rc);
        match new_tab {
            SettingsTab::Models => {
                refresh_hardware_ui(ctx_rc);
                refresh_models_list_and_selection(ctx_rc);
            }
            SettingsTab::AudioSubtitles => refresh_audio_meters_from_ctx(ctx_rc),
            SettingsTab::General => {}
        }
        force_repaint_settings(hwnd);
        return true;
    }
    false
}

unsafe extern "system" fn settings_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCDESTROY {
        reclaim_window_context::<SettingsWindowContext>(hwnd);
        // SAFETY: Standard default teardown after reclaiming `GWLP_USERDATA`.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    let Some(ctx_rc) = clone_window_context::<SettingsWindowContext>(hwnd) else {
        // SAFETY: Fallback before context attachment or during teardown.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    };

    match msg {
        WM_CLOSE => {
            // SAFETY: Closing Settings hides the window rather than terminating the tray host.
            let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
            LRESULT(0)
        }
        WM_GETMINMAXINFO => handle_get_minmax_info(hwnd, msg, wparam, lparam, &ctx_rc),
        WM_DPICHANGED => {
            handle_dpi_changed(hwnd, wparam, lparam, &ctx_rc);
            LRESULT(0)
        }
        WM_NOTIFY => {
            if handle_settings_notify(hwnd, lparam, &ctx_rc) {
                return LRESULT(0);
            }
            // SAFETY: Delegate unhandled notifications to `DefWindowProcW`.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_HSCROLL => {
            let source_hwnd = HWND(lparam.0 as *mut c_void);
            let controls = ctx_rc.try_borrow().ok().map(|ctx| Rc::clone(&ctx.controls));
            if let Some(controls) = controls
                && source_hwnd == controls.font_slider
            {
                // SAFETY: `font_slider` is a valid `TRACKBAR_CLASSW`; no `RefCell` borrow held.
                let pos = unsafe { SendMessageW(controls.font_slider, TBM_GETPOS, None, None) }.0;
                if let Ok(pt) = u16::try_from(pos) {
                    let clamped = pt.clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE);
                    if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                        ctx.state.subtitle_font_size = clamped;
                    }
                    set_window_text(controls.font_value_label, &format!("{clamped} pt"));
                    refresh_validation_ui(&ctx_rc);
                }
                return LRESULT(0);
            }
            // SAFETY: Delegate other scroll messages.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_COMMAND => {
            let cmd_id = (wparam.0 & 0xFFFF).cast_signed();
            let notify_code = u32::try_from((wparam.0 >> 16) & 0xFFFF).unwrap_or(0);
            handle_settings_command(hwnd, cmd_id, notify_code, &ctx_rc);
            LRESULT(0)
        }
        WM_CTLCOLORSTATIC => {
            let ctrl = HWND(lparam.0 as *mut c_void);
            let hdc = HDC(wparam.0 as *mut c_void);
            let style_info = ctx_rc.try_borrow().ok().map(|ctx| {
                (
                    ctx.controls.error_banner,
                    ctx.controls.footer_status,
                    ctx.controls.vad_status,
                    ctx.controls.cuda_pack_status,
                    ctx.controls.cuda_hint,
                    ctx.is_valid,
                    ctx.state.is_vad_error(),
                    ctx.state.cuda_pack_row_view().is_error,
                    ctx.state.provider_hint.is_some(),
                    ctx.error_bg_brush.0,
                )
            });
            if let Some((
                error_banner,
                footer_status,
                vad_status,
                cuda_pack_status,
                cuda_hint,
                is_valid,
                vad_is_error,
                cuda_is_error,
                has_provider_hint,
                error_bg_brush,
            )) = style_info
            {
                if ctrl == error_banner {
                    // SAFETY: `hdc` is provided by Windows for `WM_CTLCOLORSTATIC`; crimson text
                    // `#b91c1c` (`0x001C1CB9`) on soft red `#fee2e2` (`0x00E2E2FE`).
                    unsafe {
                        SetTextColor(hdc, COLORREF(0x001C_1CB9));
                        SetBkMode(hdc, OPAQUE);
                        SetBkColor(hdc, COLORREF(0x00E2_E2FE));
                    }
                    return LRESULT(error_bg_brush.0 as isize);
                }
                if (ctrl == footer_status && !is_valid)
                    || (ctrl == vad_status && vad_is_error)
                    || (ctrl == cuda_pack_status && cuda_is_error)
                    || (ctrl == cuda_hint && has_provider_hint)
                {
                    // SAFETY: `hdc` is provided by Windows for `WM_CTLCOLORSTATIC`; returning
                    // `GetSysColorBrush(COLOR_BTNFACE)` directly preserves the crimson text color
                    // instead of letting `DefWindowProcW` reset it to black.
                    let bg_brush = unsafe {
                        SetTextColor(hdc, COLORREF(0x001C_1CB9));
                        SetBkMode(hdc, TRANSPARENT);
                        GetSysColorBrush(COLOR_BTNFACE)
                    };
                    return LRESULT(bg_brush.0 as isize);
                }
            }
            // SAFETY: Default static control coloring.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        // SAFETY: Standard default window procedure.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_docs() -> PathBuf {
        PathBuf::from(r"C:\Users\Alex\Documents\Audex Transcripts")
    }

    #[test]
    fn valid_form_round_trips_to_app_config() {
        let initial = AppConfig::default();
        let mut form = SettingsFormState::from_config(&initial, default_docs());
        assert!(form.can_save());
        assert_eq!(form.to_app_config().expect("valid round-trip"), initial);

        form.output_dir_text = r"D:\Meetings\Audex".to_owned();
        form.listening_mode = ListeningMode::AlwaysOn;
        form.launch_at_signin = true;
        form.session_silence_timeout_text = "45".to_owned();
        form.worker_idle_timeout_text = "120".to_owned();
        form.execution_provider = ExecutionProvider::DirectMl;
        form.active_model_profile = "parakeet-tdt-0.6b-v3-int8".to_owned();
        form.subtitle_font_size = 24;
        form.enable_remote_diarization = false;
        form.enable_overlap_separation = false;

        let saved = form.to_app_config().expect("updated config valid");
        assert_eq!(saved.output_dir, Some(PathBuf::from(r"D:\Meetings\Audex")));
        assert_eq!(saved.listening_mode, ListeningMode::AlwaysOn);
        assert!(saved.launch_at_signin);
        assert_eq!(saved.session_silence_timeout_secs, 45);
        assert_eq!(saved.worker_idle_timeout_secs, 120);
        assert_eq!(saved.execution_provider, ExecutionProvider::DirectMl);
        assert_eq!(saved.active_model_profile, "parakeet-tdt-0.6b-v3-int8");
        assert_eq!(saved.model_tier, audex_core::config::ModelTier::Balanced);
        assert_eq!(saved.subtitle_font_size, 24);
        assert!(!saved.enable_remote_diarization);
        assert!(!saved.enable_overlap_separation);
    }

    #[test]
    fn unc_and_traversal_paths_disable_save_with_exact_error() {
        for bad_path in [
            r"\\fileserver\shared\transcripts",
            r"\\?\UNC\server\share\transcripts",
            r"\\.\PhysicalDrive0",
            r"C:\Transcripts\..\escape",
            "",
        ] {
            let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
            form.output_dir_text = bad_path.to_owned();
            let validation = form.validate();
            assert!(!form.can_save(), "Save must be disabled for '{bad_path}'");
            assert_eq!(
                validation.output_dir_error.as_deref(),
                Some(INVALID_OUTPUT_DIR_MESSAGE)
            );
            assert!(form.to_app_config().is_err());
        }
    }

    #[test]
    fn out_of_range_font_timeouts_and_unknown_profile_disable_save() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        form.subtitle_font_size = 9;
        form.session_silence_timeout_text = "5".to_owned();
        form.worker_idle_timeout_text = "900".to_owned();
        form.active_model_profile = "not-a-profile".to_owned();

        let v = form.validate();
        assert!(!v.can_save());
        assert_eq!(
            v.subtitle_font_size_error.as_deref(),
            Some("Subtitle font size must be between 10 and 32 pt.")
        );
        assert_eq!(
            v.session_silence_timeout_error.as_deref(),
            Some("Session silence timeout must be between 10 and 300 seconds.")
        );
        assert_eq!(
            v.worker_idle_timeout_error.as_deref(),
            Some("Worker idle timeout must be between 15 and 600 seconds.")
        );
        assert_eq!(
            v.active_model_profile_error.as_deref(),
            Some("Unknown model profile 'not-a-profile'.")
        );
        assert_eq!(v.all_errors().len(), 4);
    }

    #[test]
    fn subtitle_font_size_validation_accepts_10_through_32_and_rejects_9_and_33() {
        for valid_pt in [10_u16, 12, 18, 32] {
            let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
            form.subtitle_font_size = valid_pt;
            let v = form.validate();
            assert!(
                v.subtitle_font_size_error.is_none(),
                "expected {valid_pt} pt to be accepted"
            );
            assert!(v.can_save(), "expected Save enabled for {valid_pt} pt");
            let saved = form
                .to_app_config()
                .expect("valid font size must produce AppConfig");
            assert_eq!(saved.subtitle_font_size, valid_pt);
        }

        for invalid_pt in [9_u16, 33] {
            let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
            form.subtitle_font_size = invalid_pt;
            let v = form.validate();
            assert!(!v.can_save(), "expected Save disabled for {invalid_pt} pt");
            assert_eq!(
                v.subtitle_font_size_error.as_deref(),
                Some("Subtitle font size must be between 10 and 32 pt.")
            );
            assert!(form.to_app_config().is_err());
        }
    }

    #[test]
    fn catalog_rows_cover_all_fourteen_entries_with_required_attributions() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        assert!(form.set_download_progress("sense-voice-cjk-en", 96, 229));
        // Same integer percentage (41%) must report unchanged to avoid redundant listbox rebuilds.
        assert!(!form.set_download_progress("sense-voice-cjk-en", 96, 229));
        let rows = form.catalog_rows();
        assert_eq!(rows.len(), 14);
        assert!(
            rows.iter()
                .any(|r| r.id == "streaming-bilingual-zh-en" && r.is_active)
        );
        assert!(
            rows.iter()
                .any(|r| r.id == "sense-voice-cjk-en" && r.format_list_line().contains("41%"))
        );

        let attributions = form.attributions_summary();
        assert!(attributions.contains("FunAudioLLM"));
        assert!(attributions.contains("CC-BY-4.0"));
        assert!(attributions.contains("CC-BY-SA-4.0"));
    }

    #[test]
    fn apply_config_preserves_selection_statuses_and_retry_state() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        let failed_id = "sense-voice-cjk-en";
        let installed_id = "streaming-bilingual-zh-en";
        form.selected_available_profile_id = Some(failed_id.to_owned());
        form.selected_installed_profile_id = Some(installed_id.to_owned());
        form.active_tab = SettingsTab::Models;
        form.model_statuses.insert(
            failed_id.to_owned(),
            ModelInstallStatus::Error("SHA-256 digest mismatch".to_owned()),
        );
        form.model_statuses
            .insert(installed_id.to_owned(), ModelInstallStatus::Installed);
        form.audio_levels.mic_dbfs = -18.0;

        let updated = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            subtitle_font_size: 22,
            ..AppConfig::default()
        };
        form.apply_config(&updated);

        assert_eq!(
            form.selected_available_profile_id.as_deref(),
            Some(failed_id)
        );
        assert_eq!(
            form.selected_installed_profile_id.as_deref(),
            Some(installed_id)
        );
        assert_eq!(form.active_tab, SettingsTab::Models);
        assert_eq!(form.listening_mode, ListeningMode::AlwaysOn);
        assert_eq!(form.subtitle_font_size, 22);
        assert!((form.audio_levels.mic_dbfs - (-18.0)).abs() < f32::EPSILON);

        let view = form.models_selection_view();
        assert_eq!(view.download_button, DownloadButtonState::Retry);
        assert_eq!(view.download_button.label(), "Retry");
        assert!(view.download_button.is_enabled());
        assert!(!view.can_cancel);
        assert!(view.can_delete);
        assert!(!view.can_set_active);
        assert!(
            view.status_text.contains("SHA-256 digest mismatch"),
            "status text should surface failure reason: {}",
            view.status_text
        );
    }

    #[test]
    fn open_folder_in_explorer_rejects_nul_unc_device_and_non_dir() {
        assert!(matches!(
            open_folder_in_explorer(Path::new("C:\\Windows\0\\Temp")),
            Err(UiError::InvalidPath(_))
        ));
        assert!(matches!(
            open_folder_in_explorer(Path::new(r"\\fileserver\share\transcripts")),
            Err(UiError::InvalidPath(_))
        ));
        assert!(matches!(
            open_folder_in_explorer(Path::new(r"\\?\UNC\fileserver\share")),
            Err(UiError::InvalidPath(_))
        ));
        assert!(matches!(
            open_folder_in_explorer(Path::new(r"\\.\PhysicalDrive0")),
            Err(UiError::InvalidPath(_))
        ));

        let temp_file =
            std::env::temp_dir().join(format!("audex-ui-not-a-dir-{}.txt", std::process::id()));
        fs::write(&temp_file, b"test").expect("create temp file");
        let file_res = open_folder_in_explorer(&temp_file);
        let _ = fs::remove_file(&temp_file);
        assert!(matches!(file_res, Err(UiError::InvalidPath(_))));
    }

    #[test]
    fn resolve_explorer_reveal_target_selects_existing_file_and_builds_select_args() {
        let base_dir =
            std::env::temp_dir().join(format!("audex-ui-reveal-file-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).expect("create temp transcript dir");
        let transcript = base_dir.join("202612151930 Release Sync.txt");
        fs::write(&transcript, b"[19:30] Speaker 1: Hello").expect("write transcript");

        let target = resolve_explorer_reveal_target(&transcript).expect("resolve existing file");
        let clean_expected = fs::canonicalize(&transcript)
            .expect("canonicalize transcript")
            .to_str()
            .and_then(|s| s.strip_prefix(r"\\?\"))
            .map(PathBuf::from)
            .expect("stripped local path");
        assert_eq!(
            target,
            ExplorerRevealTarget::SelectFile(clean_expected.clone())
        );

        let args = build_explorer_select_args(&clean_expected).expect("build /select args");
        assert_eq!(args, format!("/select,\"{}\"", clean_expected.display()));

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn resolve_explorer_reveal_target_falls_back_to_parent_dir_when_file_deleted() {
        let base_dir =
            std::env::temp_dir().join(format!("audex-ui-reveal-parent-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).expect("create temp parent dir");
        let moved_transcript = base_dir.join("202612151930 Moved.txt");

        let target =
            resolve_explorer_reveal_target(&moved_transcript).expect("fallback to parent dir");
        let clean_parent = fs::canonicalize(&base_dir)
            .expect("canonicalize parent")
            .to_str()
            .and_then(|s| s.strip_prefix(r"\\?\"))
            .map(PathBuf::from)
            .expect("stripped local parent");
        assert_eq!(target, ExplorerRevealTarget::OpenParentFolder(clean_parent));

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn resolve_explorer_reveal_target_and_select_args_reject_missing_and_unsafe_paths() {
        let missing_dir =
            std::env::temp_dir().join(format!("audex-ui-reveal-missing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&missing_dir);
        assert!(matches!(
            resolve_explorer_reveal_target(&missing_dir.join("gone.txt")),
            Err(UiError::InvalidPath(_))
        ));

        let invalid_paths = [
            "",
            r"\\fileserver\share\transcript.txt",
            r"\\?\UNC\fileserver\share\transcript.txt",
            r"\\.\PhysicalDrive0",
            r"C:\Users\tester\..\Windows\win.ini",
            "relative\\transcript.txt",
            "C:\\Users\\tester\\bad\0file.txt",
            "C:\\Users\\tester\\bad\nfile.txt",
            r#"C:\Users\tester\quote"inject.txt"#,
            r"C:\Users\tester\CON.txt",
        ];
        for raw in invalid_paths {
            assert!(
                matches!(
                    resolve_explorer_reveal_target(Path::new(raw)),
                    Err(UiError::InvalidPath(_))
                ),
                "expected InvalidPath for {raw:?}"
            );
        }

        assert!(matches!(
            build_explorer_select_args(Path::new(r#"C:\Users\tester\foo"bar.txt"#)),
            Err(UiError::InvalidPath(_))
        ));
        assert!(matches!(
            build_explorer_select_args(Path::new("C:\\Users\\tester\\foo\0bar.txt")),
            Err(UiError::InvalidPath(_))
        ));
        assert!(matches!(
            build_explorer_select_args(Path::new("C:\\Users\\tester\\foo\rbar.txt")),
            Err(UiError::InvalidPath(_))
        ));
    }

    #[test]
    fn resolve_explorer_reveal_target_accepts_canonical_verbatim_disk_paths_and_rejects_non_disk_verbatim()
     {
        let base_dir =
            std::env::temp_dir().join(format!("audex-ui-reveal-verbatim-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base_dir);
        fs::create_dir_all(&base_dir).expect("create temp transcript dir");
        let transcript = base_dir.join("202612151930 Verbatim.txt");
        fs::write(&transcript, b"[19:30] Speaker 1: Canonical path test")
            .expect("write transcript");

        // Real `fs::canonicalize` produces a `\\?\<Drive>:\...` verbatim disk path on Windows.
        let canonical_file = fs::canonicalize(&transcript).expect("canonicalize transcript");
        let canonical_str = canonical_file
            .to_str()
            .expect("canonical path is valid UTF-8");
        assert!(
            canonical_str.starts_with(r"\\?\"),
            "expected Windows canonical path with \\\\?\\ prefix, got '{canonical_str}'"
        );
        let clean_expected = PathBuf::from(
            canonical_str
                .strip_prefix(r"\\?\")
                .expect("strip verbatim prefix"),
        );

        let selected = resolve_explorer_reveal_target(&canonical_file)
            .expect("resolve verbatim disk path for existing file");
        assert_eq!(selected, ExplorerRevealTarget::SelectFile(clean_expected));

        // Deleted canonicalized file whose parent exists must fall back to a clean parent folder.
        let canonical_missing = fs::canonicalize(&base_dir)
            .expect("canonicalize base dir")
            .join("missing.txt");
        let clean_parent = PathBuf::from(
            fs::canonicalize(&base_dir)
                .expect("canonicalize base dir")
                .to_str()
                .and_then(|s| s.strip_prefix(r"\\?\"))
                .expect("strip verbatim prefix"),
        );
        let parent_target = resolve_explorer_reveal_target(&canonical_missing)
            .expect("resolve deleted verbatim disk path to parent folder");
        assert_eq!(
            parent_target,
            ExplorerRevealTarget::OpenParentFolder(clean_parent)
        );

        // Non-disk verbatim paths (UNC and volume-GUID) and traversal must remain strictly rejected.
        for bad_verbatim in [
            r"\\?\UNC\server\share\file.txt",
            r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\file.txt",
            r"\\?\C:\Users\tester\..\escape.txt",
            r"\\?\C:\Users\tester\CON.txt",
        ] {
            assert!(
                matches!(
                    resolve_explorer_reveal_target(Path::new(bad_verbatim)),
                    Err(UiError::InvalidPath(_))
                ),
                "expected InvalidPath for {bad_verbatim:?}"
            );
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn resolve_explorer_executable_returns_existing_canonical_local_path() {
        let exe = resolve_explorer_executable().expect("resolve system explorer.exe");
        assert!(exe.is_file(), "resolved explorer.exe must exist on disk");
        let exe_str = exe.to_str().expect("UTF-8 path");
        assert!(
            !exe_str.starts_with(r"\\?\"),
            "resolved explorer.exe path must not contain verbatim prefix: '{exe_str}'"
        );
        assert!(
            exe.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("explorer.exe")),
            "expected explorer.exe filename, got '{}'",
            exe.display()
        );
    }

    #[test]
    fn check_shell_execute_result_reports_error_code_and_accepts_gt_32() {
        assert!(check_shell_execute_result(HINSTANCE(33 as *mut c_void), "test").is_ok());

        for (code, expected_substr) in [
            (2_usize, "file not found"),
            (3, "path not found"),
            (5, "access denied"),
            (31, "no application associated"),
            (32, "required DLL not found"),
        ] {
            let err = check_shell_execute_result(HINSTANCE(code as *mut c_void), "ShellExecuteW")
                .expect_err("code <= 32 must fail");
            let msg = err.to_string();
            assert!(
                msg.contains(expected_substr) && msg.contains(&format!("code {code}")),
                "unexpected ShellExecuteW error message for code {code}: '{msg}'"
            );
        }
    }

    #[test]
    fn resolved_output_dir_falls_back_to_default_on_invalid_draft() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        form.output_dir_text = r"D:\Valid\Transcripts".to_owned();
        assert_eq!(
            form.resolved_output_dir(),
            PathBuf::from(r"D:\Valid\Transcripts")
        );

        form.output_dir_text = r"\\server\share".to_owned();
        assert_eq!(form.resolved_output_dir(), default_docs());
    }

    #[test]
    fn dbfs_to_meter_percent_clamps_smoothly() {
        assert_eq!(dbfs_to_meter_percent(-90.0), 0);
        assert_eq!(dbfs_to_meter_percent(-60.0), 0);
        assert_eq!(dbfs_to_meter_percent(-30.0), 50);
        assert_eq!(dbfs_to_meter_percent(0.0), 100);
        assert_eq!(dbfs_to_meter_percent(6.0), 100);
        assert_eq!(dbfs_to_meter_percent(f32::NAN), 0);
    }

    #[test]
    fn silero_vad_never_appears_in_installed_or_available_lists_across_all_statuses() {
        let statuses = [
            ModelInstallStatus::NotInstalled,
            ModelInstallStatus::Downloading {
                bytes_downloaded: 600,
                total_bytes: 1200,
            },
            ModelInstallStatus::Installed,
            ModelInstallStatus::Error("offline".to_owned()),
        ];

        for status in statuses {
            let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
            form.model_statuses
                .insert(SILERO_VAD_PROFILE_ID.to_owned(), status.clone());

            let installed = form.installed_model_rows();
            let available = form.available_model_rows();
            assert!(
                installed
                    .iter()
                    .all(|r| r.id != SILERO_VAD_PROFILE_ID && r.kind != ModelKind::Vad),
                "Silero VAD must never appear in installed_model_rows for status {status:?}"
            );
            assert!(
                available
                    .iter()
                    .all(|r| r.id != SILERO_VAD_PROFILE_ID && r.kind != ModelKind::Vad),
                "Silero VAD must never appear in available_model_rows for status {status:?}"
            );
            assert_eq!(
                installed.len() + available.len(),
                default_catalog().len() - 1,
                "both lists together must partition all non-VAD catalog entries"
            );
        }
    }

    #[test]
    fn vad_row_view_reports_exact_labels_retry_and_error_flags() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());

        // Not installed
        let not_installed = form.vad_row_view();
        assert_eq!(not_installed.status_label, "Not installed");
        assert!(not_installed.full_text.ends_with("\u{2014} Not installed"));
        assert!(not_installed.can_retry);
        assert!(!not_installed.is_error);

        // Downloading
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Downloading {
                bytes_downloaded: 60,
                total_bytes: 100,
            },
        );
        let downloading = form.vad_row_view();
        assert_eq!(downloading.status_label, "Downloading (60%)");
        assert!(
            downloading
                .full_text
                .ends_with("\u{2014} Downloading (60%)")
        );
        assert!(!downloading.can_retry);
        assert!(!downloading.is_error);

        // Installed
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Installed,
        );
        let ready = form.vad_row_view();
        assert_eq!(ready.status_label, "Ready");
        assert!(ready.full_text.ends_with("\u{2014} Ready"));
        assert!(!ready.can_retry);
        assert!(!ready.is_error);

        // Error
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Error("TLS handshake failed".to_owned()),
        );
        let errored = form.vad_row_view();
        assert_eq!(errored.status_label, "Error: TLS handshake failed");
        assert!(
            errored
                .full_text
                .ends_with("\u{2014} Error: TLS handshake failed")
        );
        assert!(errored.can_retry);
        assert!(errored.is_error);
    }

    #[test]
    fn two_list_partitioning_preserves_active_asr_and_addon_badges() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        let active_asr_id = form.active_model_profile.clone();

        // Install a non-active ASR and both optional add-ons, leaving the active ASR uninstalled.
        form.model_statuses.insert(
            "parakeet-tdt-0.6b-v3-int8".to_owned(),
            ModelInstallStatus::Installed,
        );
        form.model_statuses.insert(
            "remote-diarization-pack".to_owned(),
            ModelInstallStatus::Installed,
        );
        form.model_statuses.insert(
            "overlap-convtasnet".to_owned(),
            ModelInstallStatus::Installed,
        );
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Installed,
        );

        let installed = form.installed_model_rows();
        assert_eq!(installed.len(), 3);
        let parakeet = installed
            .iter()
            .find(|r| r.id == "parakeet-tdt-0.6b-v3-int8")
            .expect("parakeet in installed list");
        assert!(parakeet.format_list_line().ends_with("[Installed]"));
        for addon_id in ["remote-diarization-pack", "overlap-convtasnet"] {
            let addon = installed
                .iter()
                .find(|r| r.id == addon_id)
                .expect("installed add-on in installed list");
            assert!(
                addon
                    .format_list_line()
                    .ends_with("[Installed \u{00b7} Auto-used]"),
                "expected installed add-on '{addon_id}' to show Installed · Auto-used"
            );
        }

        // Uninstalled active ASR appears in Available Models Catalog with Active status badges.
        let active_cases = [
            (
                ModelInstallStatus::NotInstalled,
                "[Active \u{00b7} Not installed]",
            ),
            (
                ModelInstallStatus::Downloading {
                    bytes_downloaded: 45,
                    total_bytes: 100,
                },
                "[Active \u{00b7} Downloading (45%)]",
            ),
            (
                ModelInstallStatus::Error("TLS handshake failed".to_owned()),
                "[Active \u{00b7} Error: TLS handshake failed]",
            ),
        ];
        for (status, expected_tag) in active_cases {
            form.model_statuses.insert(active_asr_id.clone(), status);
            let available = form.available_model_rows();
            assert_eq!(available.len(), default_catalog().len() - 1 - 3);
            let active_row = available
                .iter()
                .find(|r| r.id == active_asr_id)
                .expect("uninstalled active ASR appears in Available Models Catalog");
            assert!(
                active_row.format_list_line().ends_with(expected_tag),
                "expected active available row to end with '{expected_tag}', got '{}'",
                active_row.format_list_line()
            );
        }

        // Installing the active ASR moves it into Installed Models with [Active · Installed].
        form.model_statuses
            .insert(active_asr_id.clone(), ModelInstallStatus::Installed);
        let installed = form.installed_model_rows();
        let active_row = installed
            .iter()
            .find(|r| r.id == active_asr_id)
            .expect("installed active ASR appears in Installed Models");
        assert!(
            active_row
                .format_list_line()
                .ends_with("[Active \u{00b7} Installed]")
        );
        assert!(
            form.available_model_rows()
                .iter()
                .all(|r| r.id != active_asr_id)
        );
    }

    #[test]
    fn selection_stays_pinned_by_profile_id_across_progress_and_list_moves() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        // Select the 3rd available model (`sense-voice-cjk-en`).
        form.select_available_index(2);
        assert_eq!(
            form.selected_available_row().map(|r| r.id),
            Some("sense-voice-cjk-en")
        );

        // Background download progress on an earlier model (`streaming-en`) and Silero VAD
        // must not change the selected profile.
        assert!(form.set_download_progress("streaming-en", 30, 100));
        assert!(form.set_download_progress(SILERO_VAD_PROFILE_ID, 50, 100));
        form.reconcile_model_selections();
        assert_eq!(
            form.selected_available_row().map(|r| r.id),
            Some("sense-voice-cjk-en")
        );

        // When `streaming-en` finishes installing and shifts out of Available, selection
        // stays pinned to `sense-voice-cjk-en` even though its index decreased.
        form.model_statuses
            .insert("streaming-en".to_owned(), ModelInstallStatus::Installed);
        form.reconcile_model_selections();
        assert_eq!(
            form.selected_available_row().map(|r| r.id),
            Some("sense-voice-cjk-en")
        );
        assert_eq!(
            form.selected_installed_row().map(|r| r.id),
            Some("streaming-en")
        );
    }

    #[test]
    fn models_selection_view_button_matrix_and_status_priority() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        let active_asr_id = form.active_model_profile.clone();

        // Initially: Installed is empty, Available has all 9 non-VAD models, VAD is NotInstalled.
        let initial = form.models_selection_view();
        assert!(initial.vad_row.can_retry);
        assert!(!initial.can_set_active);
        assert!(!initial.can_delete);
        assert_eq!(initial.download_button, DownloadButtonState::Download);
        assert!(!initial.can_cancel);
        assert_eq!(initial.progress_pct, 0);
        assert_eq!(initial.status_text, IDLE_DOWNLOAD_STATUS);

        // VAD error surfaces in status_text when no download or selected available error exists.
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Error("proxy refused".to_owned()),
        );
        let vad_err = form.models_selection_view();
        assert!(vad_err.vad_row.can_retry);
        assert!(vad_err.vad_row.is_error);
        assert!(vad_err.status_text.contains("proxy refused"));

        // Selected available error takes precedence over VAD error.
        form.model_statuses.insert(
            active_asr_id.clone(),
            ModelInstallStatus::Error("HTTP 503".to_owned()),
        );
        let avail_err = form.models_selection_view();
        assert_eq!(avail_err.download_button, DownloadButtonState::Retry);
        assert!(avail_err.status_text.contains("HTTP 503"));

        // Active download on VAD takes precedence over selected available error.
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Downloading {
                bytes_downloaded: 70,
                total_bytes: 100,
            },
        );
        let vad_dl = form.models_selection_view();
        assert!(!vad_dl.vad_row.can_retry);
        assert_eq!(vad_dl.progress_pct, 70);
        assert!(vad_dl.status_text.contains("Silero VAD v6.3"));
        assert!(vad_dl.status_text.contains("70%"));

        // Selected available downloading takes precedence over other active downloads and enables Cancel.
        form.model_statuses.insert(
            active_asr_id.clone(),
            ModelInstallStatus::Downloading {
                bytes_downloaded: 25,
                total_bytes: 100,
            },
        );
        let sel_dl = form.models_selection_view();
        assert_eq!(sel_dl.download_button, DownloadButtonState::Disabled);
        assert!(sel_dl.can_cancel);
        assert_eq!(sel_dl.progress_pct, 25);
        assert!(sel_dl.status_text.contains("25%"));

        // Installed list button matrix: active ASR, add-on, non-active ASR.
        form.model_statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Installed,
        );
        form.model_statuses
            .insert(active_asr_id.clone(), ModelInstallStatus::Installed);
        form.model_statuses.insert(
            "parakeet-tdt-0.6b-v3-int8".to_owned(),
            ModelInstallStatus::Installed,
        );
        form.model_statuses.insert(
            "remote-diarization-pack".to_owned(),
            ModelInstallStatus::Installed,
        );

        // Selected active ASR -> Delete enabled, Set Active disabled.
        form.selected_installed_profile_id = Some(active_asr_id);
        let active_inst = form.models_selection_view();
        assert!(!active_inst.can_set_active);
        assert!(active_inst.can_delete);
        assert!(!active_inst.vad_row.can_retry);

        // Selected installed add-on -> Delete enabled, Set Active disabled.
        form.selected_installed_profile_id = Some("remote-diarization-pack".to_owned());
        let addon_inst = form.models_selection_view();
        assert!(!addon_inst.can_set_active);
        assert!(addon_inst.can_delete);

        // Selected installed non-active ASR -> Set Active AND Delete enabled.
        form.selected_installed_profile_id = Some("parakeet-tdt-0.6b-v3-int8".to_owned());
        let non_active_inst = form.models_selection_view();
        assert!(non_active_inst.can_set_active);
        assert!(non_active_inst.can_delete);

        // When every non-VAD catalog model is installed, Available is empty and Download/Cancel are disabled.
        for spec in default_catalog() {
            form.model_statuses
                .insert(spec.id.to_owned(), ModelInstallStatus::Installed);
        }
        form.reconcile_model_selections();
        assert_eq!(form.available_model_rows().len(), 0);
        let all_installed = form.models_selection_view();
        assert_eq!(all_installed.download_button, DownloadButtonState::Disabled);
        assert!(!all_installed.can_cancel);
        assert!(all_installed.can_delete);
    }

    #[test]
    fn apply_active_model_profile_preserves_unsaved_draft_edits() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        // Introduce unsaved (including invalid!) draft edits on General and Audio & Subtitles.
        form.output_dir_text = r"\\server\invalid-unc-draft".to_owned();
        form.listening_mode = ListeningMode::AlwaysOn;
        form.launch_at_signin = true;
        form.session_silence_timeout_text = "999".to_owned();
        form.worker_idle_timeout_text = "5".to_owned();
        form.subtitle_font_size = 28;
        form.enable_remote_diarization = false;
        form.enable_overlap_separation = false;

        form.apply_active_model_profile("parakeet-tdt-0.6b-v3-int8");

        assert_eq!(form.active_model_profile, "parakeet-tdt-0.6b-v3-int8");
        assert_eq!(form.output_dir_text, r"\\server\invalid-unc-draft");
        assert_eq!(form.listening_mode, ListeningMode::AlwaysOn);
        assert!(form.launch_at_signin);
        assert_eq!(form.session_silence_timeout_text, "999");
        assert_eq!(form.worker_idle_timeout_text, "5");
        assert_eq!(form.subtitle_font_size, 28);
        assert!(!form.enable_remote_diarization);
        assert!(!form.enable_overlap_separation);
        assert!(!form.can_save());
    }

    fn send_button_click(hwnd: HWND, cmd_id: isize) {
        let wparam = WPARAM((usize::try_from(cmd_id).unwrap_or(0)) | ((BN_CLICKED as usize) << 16));
        // SAFETY: `hwnd` is a valid hidden `Win32SettingsWindow` on the current thread;
        // sending `WM_COMMAND` simulates a button click on `cmd_id`.
        unsafe {
            SendMessageW(hwnd, WM_COMMAND, Some(wparam), None);
        }
    }

    fn listbox_items(list: HWND) -> Vec<String> {
        use windows::Win32::UI::WindowsAndMessaging::{LB_GETCOUNT, LB_GETTEXT, LB_GETTEXTLEN};

        // SAFETY: `list` is a valid Win32 `LISTBOX` child handle on this UI thread.
        let count = unsafe { SendMessageW(list, LB_GETCOUNT, None, None) }.0;
        let Ok(count) = usize::try_from(count) else {
            return Vec::new();
        };
        let mut items = Vec::with_capacity(count);
        for i in 0..count {
            // SAFETY: `i < count` is a valid listbox index.
            let len = unsafe { SendMessageW(list, LB_GETTEXTLEN, Some(WPARAM(i)), None) }.0;
            let Ok(len) = usize::try_from(len) else {
                continue;
            };
            let mut buf = vec![0_u16; len + 1];
            // SAFETY: `buf` is allocated with `len + 1` UTF-16 code units for `LB_GETTEXT`.
            let written = unsafe {
                SendMessageW(
                    list,
                    LB_GETTEXT,
                    Some(WPARAM(i)),
                    Some(LPARAM(buf.as_mut_ptr() as isize)),
                )
            }
            .0;
            if let Ok(n) = usize::try_from(written) {
                items.push(String::from_utf16_lossy(&buf[..n]));
            }
        }
        items
    }

    #[test]
    fn win32_vad_retry_and_available_download_cancel_emit_exact_events() {
        use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;

        let (event_tx, event_rx) = crossbeam_channel::bounded::<UiEvent>(16);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");

        let active_asr_id = AppConfig::default().active_model_profile;
        let controls = Rc::clone(&window.context.borrow().controls);

        // Empty Installed Models shows placeholder, disables Set Active & Delete, emits nothing.
        assert_eq!(
            listbox_items(controls.installed_model_list),
            vec![EMPTY_INSTALLED_MODELS_PLACEHOLDER]
        );
        // SAFETY: Valid Win32 button handles owned by `window`.
        unsafe {
            assert!(!IsWindowEnabled(controls.model_set_active_btn).as_bool());
            assert!(!IsWindowEnabled(controls.model_delete_btn).as_bool());
            assert!(IsWindowEnabled(controls.vad_retry_btn).as_bool());
            assert!(IsWindowEnabled(controls.model_download_btn).as_bool());
            assert!(!IsWindowEnabled(controls.model_cancel_btn).as_bool());
        }
        send_button_click(window.hwnd(), IDC_MODEL_SET_ACTIVE);
        send_button_click(window.hwnd(), IDC_MODEL_DELETE);
        send_button_click(window.hwnd(), IDC_MODEL_CANCEL);
        assert!(event_rx.try_recv().is_err());

        // Silero VAD never appears in Available Models Catalog.
        let available_lines = listbox_items(controls.available_model_list);
        assert_eq!(available_lines.len(), default_catalog().len() - 1);
        assert!(
            available_lines
                .iter()
                .all(|line| !line.contains("Silero VAD"))
        );

        // Clicking Retry on compact Auto-Listen VAD row emits DownloadModel("silero-vad-v6.3").
        send_button_click(window.hwnd(), IDC_VAD_RETRY);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::DownloadModel(SILERO_VAD_PROFILE_ID.to_owned()))
        );

        // Clicking Download on selected Available model emits DownloadModel(active_asr_id).
        send_button_click(window.hwnd(), IDC_MODEL_DOWNLOAD);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::DownloadModel(active_asr_id.clone()))
        );

        // While Downloading, Download is disabled and Cancel emits CancelDownload.
        window.update_download_progress(&active_asr_id, 40, 100);
        // SAFETY: Valid Win32 button handles owned by `window`.
        unsafe {
            assert!(!IsWindowEnabled(controls.model_download_btn).as_bool());
            assert!(IsWindowEnabled(controls.model_cancel_btn).as_bool());
        }
        send_button_click(window.hwnd(), IDC_MODEL_DOWNLOAD);
        assert!(event_rx.try_recv().is_err());
        send_button_click(window.hwnd(), IDC_MODEL_CANCEL);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::CancelDownload(active_asr_id))
        );
    }

    #[test]
    fn win32_installed_set_active_delete_and_all_installed_placeholder_behave_correctly() {
        use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;

        let (event_tx, event_rx) = crossbeam_channel::bounded::<UiEvent>(16);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");

        let active_asr_id = AppConfig::default().active_model_profile;
        let other_asr_id = "parakeet-tdt-0.6b-v3-int8";
        let addon_id = "remote-diarization-pack";
        let controls = Rc::clone(&window.context.borrow().controls);

        // Install VAD, active ASR, non-active ASR, and add-on; verify VAD Ready & Retry disabled.
        let mut statuses = HashMap::new();
        statuses.insert(
            SILERO_VAD_PROFILE_ID.to_owned(),
            ModelInstallStatus::Installed,
        );
        statuses.insert(active_asr_id.clone(), ModelInstallStatus::Installed);
        statuses.insert(other_asr_id.to_owned(), ModelInstallStatus::Installed);
        statuses.insert(addon_id.to_owned(), ModelInstallStatus::Installed);
        window.update_model_statuses(statuses.clone());

        let vad_header = get_window_text(controls.vad_status);
        assert!(
            vad_header.ends_with("\u{2014} Ready"),
            "expected VAD header to end with '— Ready', got '{vad_header}'"
        );
        // SAFETY: Valid Win32 button handle owned by `window`.
        assert!(!unsafe { IsWindowEnabled(controls.vad_retry_btn).as_bool() });
        send_button_click(window.hwnd(), IDC_VAD_RETRY);
        assert!(event_rx.try_recv().is_err());

        let installed_lines = listbox_items(controls.installed_model_list);
        assert_eq!(installed_lines.len(), 3);
        assert!(
            installed_lines
                .iter()
                .all(|line| !line.contains("Silero VAD"))
        );

        // Active ASR selected in Installed -> Set Active emits nothing, Delete emits DeleteModel.
        window
            .context
            .borrow_mut()
            .state
            .selected_installed_profile_id = Some(active_asr_id.clone());
        refresh_models_selection_ui(&window.context);
        send_button_click(window.hwnd(), IDC_MODEL_SET_ACTIVE);
        assert!(event_rx.try_recv().is_err());
        send_button_click(window.hwnd(), IDC_MODEL_DELETE);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::DeleteModel(active_asr_id.clone()))
        );

        // Installed add-on selected -> Set Active emits nothing, Delete emits DeleteModel(addon_id).
        window
            .context
            .borrow_mut()
            .state
            .selected_installed_profile_id = Some(addon_id.to_owned());
        refresh_models_selection_ui(&window.context);
        send_button_click(window.hwnd(), IDC_MODEL_SET_ACTIVE);
        assert!(event_rx.try_recv().is_err());
        send_button_click(window.hwnd(), IDC_MODEL_DELETE);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::DeleteModel(addon_id.to_owned()))
        );

        // Installed non-active ASR selected -> Set Active emits SetActiveModel immediately without
        // overwriting unsaved General edits on update_active_model_profile.
        window
            .context
            .borrow_mut()
            .state
            .selected_installed_profile_id = Some(other_asr_id.to_owned());
        refresh_models_selection_ui(&window.context);
        send_button_click(window.hwnd(), IDC_MODEL_SET_ACTIVE);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::SetActiveModel(other_asr_id.to_owned()))
        );
        assert_eq!(
            window.context.borrow().state.active_model_profile,
            active_asr_id
        );

        let edit_hwnd = controls.output_dir_edit;
        set_window_text(edit_hwnd, r"\\unsaved\invalid-draft");
        window.context.borrow_mut().state.output_dir_text = r"\\unsaved\invalid-draft".to_owned();
        window.update_active_model_profile(other_asr_id);
        assert_eq!(
            window.context.borrow().state.active_model_profile,
            other_asr_id
        );
        assert_eq!(get_window_text(edit_hwnd), r"\\unsaved\invalid-draft");
        send_button_click(window.hwnd(), IDC_MODEL_SET_ACTIVE);
        assert!(event_rx.try_recv().is_err());

        // All catalog entries installed -> Available Models Catalog shows empty placeholder and
        // clicking Download or Cancel emits nothing.
        for spec in default_catalog() {
            statuses.insert(spec.id.to_owned(), ModelInstallStatus::Installed);
        }
        window.update_model_statuses(statuses);
        assert_eq!(
            listbox_items(controls.available_model_list),
            vec![EMPTY_AVAILABLE_MODELS_PLACEHOLDER]
        );
        // SAFETY: Valid Win32 button handles owned by `window`.
        unsafe {
            assert!(!IsWindowEnabled(controls.model_download_btn).as_bool());
            assert!(!IsWindowEnabled(controls.model_cancel_btn).as_bool());
        }
        send_button_click(window.hwnd(), IDC_MODEL_DOWNLOAD);
        send_button_click(window.hwnd(), IDC_MODEL_CANCEL);
        assert!(event_rx.try_recv().is_err());
    }

    fn send_dpi_changed(hwnd: HWND, dpi: u32) {
        let (outer_w, outer_h) = compute_settings_outer_size(dpi).expect("outer size for dpi");
        let suggested = RECT {
            left: 40,
            top: 40,
            right: 40 + outer_w,
            bottom: 40 + outer_h,
        };
        let dpi_word = dpi as usize;
        let wparam = WPARAM(dpi_word | (dpi_word << 16));
        // SAFETY: `hwnd` is a valid `Win32SettingsWindow` on the current thread and `suggested`
        // remains alive for the duration of the synchronous `SendMessageW` call.
        unsafe {
            SendMessageW(
                hwnd,
                WM_DPICHANGED,
                Some(wparam),
                Some(LPARAM((&raw const suggested) as isize)),
            );
        }
    }

    fn switch_tab_via_notify(hwnd: HWND, tab_ctrl: HWND, tab: SettingsTab) {
        use windows::Win32::UI::Controls::TCM_SETCURSEL;

        // SAFETY: `tab_ctrl` is a valid `WC_TABCONTROLW` child control owned by `hwnd`.
        unsafe {
            SendMessageW(tab_ctrl, TCM_SETCURSEL, Some(WPARAM(tab as usize)), None);
        }
        let nmhdr = NMHDR {
            hwndFrom: tab_ctrl,
            idFrom: usize::try_from(IDC_TAB_CONTROL).unwrap_or(0),
            code: TCN_SELCHANGE,
        };
        // SAFETY: `hwnd` is valid and `nmhdr` remains alive for synchronous `SendMessageW`.
        unsafe {
            SendMessageW(
                hwnd,
                WM_NOTIFY,
                Some(WPARAM(nmhdr.idFrom)),
                Some(LPARAM((&raw const nmhdr) as isize)),
            );
        }
    }

    fn child_rect_in_parent_client(parent: HWND, child: HWND) -> RECT {
        use windows::Win32::Foundation::POINT;
        use windows::Win32::Graphics::Gdi::ScreenToClient;

        let mut rect = RECT::default();
        // SAFETY: `child` is a valid Win32 control handle on the current thread.
        unsafe { GetWindowRect(child, &raw mut rect) }.expect("GetWindowRect(child)");
        let mut tl = POINT {
            x: rect.left,
            y: rect.top,
        };
        let mut br = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        // SAFETY: `parent` is valid and `tl`/`br` are valid writable `POINT` structs.
        unsafe {
            let _ = ScreenToClient(parent, &raw mut tl);
            let _ = ScreenToClient(parent, &raw mut br);
        }
        RECT {
            left: tl.x,
            top: tl.y,
            right: br.x,
            bottom: br.y,
        }
    }

    fn is_window_below_in_z_order(upper: HWND, lower: HWND) -> bool {
        use windows::Win32::UI::WindowsAndMessaging::{GW_HWNDNEXT, GetWindow};

        let mut cur = upper;
        for _ in 0..256 {
            // SAFETY: `cur` is a valid sibling child `HWND`; `GW_HWNDNEXT` walks toward the bottom
            // of the sibling z-order.
            let Ok(next) = (unsafe { GetWindow(cur, GW_HWNDNEXT) }) else {
                return false;
            };
            if next.is_invalid() {
                return false;
            }
            if next == lower {
                return true;
            }
            cur = next;
        }
        false
    }

    #[test]
    fn settings_outer_size_and_logical_bounds_fit_with_margin_across_hidpi_scales() {
        // Verify scale_logical_px fallback and clamping behavior.
        assert_eq!(scale_logical_px(100, 0), 100);
        assert_eq!(scale_logical_px(100, 96), 100);
        assert_eq!(scale_logical_px(100, 10), 50); // clamped to 48 DPI
        assert_eq!(scale_logical_px(100, 960), 500); // clamped to 480 DPI
        assert_eq!(scale_logical_px(15, 144), 23);

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let window = Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
            .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        assert!(
            controls.placements.iter().any(|p| p.hwnd == controls.tab),
            "tab control must be tracked in placements"
        );
        assert!(
            controls
                .placements
                .iter()
                .any(|p| p.hwnd == controls.save_btn),
            "Save button must be tracked in placements"
        );
        assert!(
            controls
                .placements
                .iter()
                .any(|p| p.hwnd == controls.close_btn),
            "Close button must be tracked in placements"
        );

        // Verify compact default height fits Windows 11 taskbar work areas at 150% and 200% DPI.
        let (outer_144_w, outer_144_h) =
            compute_settings_outer_size(144).expect("compute 144 DPI outer size");
        assert!(
            outer_144_w <= 1920 && outer_144_h <= 1008,
            "144 DPI outer {outer_144_w}x{outer_144_h} must fit inside 1920x1008 work area"
        );
        let (outer_192_w, outer_192_h) =
            compute_settings_outer_size(192).expect("compute 192 DPI outer size");
        assert!(
            outer_192_w <= 2560 && outer_192_h <= 1344,
            "192 DPI outer {outer_192_w}x{outer_192_h} must fit inside 2560x1344 work area"
        );

        for dpi in [96_u32, 120, 144, 168, 192] {
            let scaled_client_w = scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, dpi);
            let scaled_client_h = scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, dpi);
            let (outer_w, outer_h) =
                compute_settings_outer_size(dpi).expect("compute outer size for dpi");
            assert!(
                outer_w > scaled_client_w,
                "outer width {outer_w} must exceed scaled client width {scaled_client_w} at {dpi} DPI"
            );
            assert!(
                outer_h > scaled_client_h,
                "outer height {outer_h} must exceed scaled client height {scaled_client_h} at {dpi} DPI"
            );

            let min_margin = scale_logical_px(16, dpi);
            let tab_rect = controls
                .placements
                .iter()
                .find(|p| p.hwnd == controls.tab)
                .map(|p| {
                    layout_control_rect(
                        p.logical_bounds,
                        p.role,
                        scaled_client_w,
                        scaled_client_h,
                        dpi,
                    )
                })
                .expect("tab placement");
            let tab_bottom = tab_rect[1] + tab_rect[3];

            for p in &controls.placements {
                let [sx, sy, sw, sh] = layout_control_rect(
                    p.logical_bounds,
                    p.role,
                    scaled_client_w,
                    scaled_client_h,
                    dpi,
                );
                assert!(
                    sx >= 0 && sy >= 0 && sw > 0 && sh > 0,
                    "control bounds must be positive at {dpi} DPI: [{sx}, {sy}, {sw}, {sh}]"
                );
                assert!(
                    sx + sw <= scaled_client_w && sy + sh <= scaled_client_h,
                    "control [{sx}, {sy}, {sw}, {sh}] exceeds scaled client {scaled_client_w}x{scaled_client_h} at {dpi} DPI"
                );
                if p.hwnd == controls.save_btn || p.hwnd == controls.close_btn {
                    let bottom_margin = scaled_client_h - (sy + sh);
                    assert!(
                        bottom_margin >= min_margin,
                        "footer button bottom margin {bottom_margin} < {min_margin} at {dpi} DPI"
                    );
                    assert!(
                        sy > tab_bottom,
                        "footer button top {sy} must sit below tab bottom {tab_bottom} at {dpi} DPI"
                    );
                } else if p.hwnd != controls.tab && p.hwnd != controls.footer_status {
                    assert!(
                        sy + sh <= tab_bottom,
                        "tab child [{sx}, {sy}, {sw}, {sh}] overflows tab bottom {tab_bottom} at {dpi} DPI"
                    );
                }
            }
        }
    }

    #[test]
    fn settings_tight_work_area_clamps_and_keeps_footer_buttons_unclipped() {
        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let window = Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
            .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        let (outer_192_w, outer_192_h) =
            compute_settings_outer_size(192).expect("compute 192 DPI outer size");
        // Tight work-area clamping (1920x1080 @ 200% / 192 DPI, work area 1920x1008).
        let tight_wa = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1008,
        };
        let (clamped_w, clamped_h) = compute_settings_outer_size_for_work_area(192, Some(tight_wa))
            .expect("clamped outer size");
        assert!(
            clamped_w <= 1920 && clamped_h <= 1008,
            "clamped outer {clamped_w}x{clamped_h} must fit inside 1920x1008 work area"
        );
        assert_eq!(clamped_h, 1008);

        let nc_w = outer_192_w - scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, 192);
        let nc_h = outer_192_h - scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, 192);
        let clamped_client_w = clamped_w - nc_w;
        let clamped_client_h = clamped_h - nc_h;
        let rect_for = |target: HWND| {
            controls
                .placements
                .iter()
                .find(|p| p.hwnd == target)
                .map(|p| {
                    layout_control_rect(
                        p.logical_bounds,
                        p.role,
                        clamped_client_w,
                        clamped_client_h,
                        192,
                    )
                })
                .expect("placement exists")
        };

        let clamped_tab = rect_for(controls.tab);
        let clamped_tab_bottom = clamped_tab[1] + clamped_tab[3];
        let clamped_save = rect_for(controls.save_btn);
        let clamped_close = rect_for(controls.close_btn);
        for (name, rect) in [("Save", clamped_save), ("Close", clamped_close)] {
            assert!(
                rect[1] > clamped_tab_bottom,
                "{name} top {} must sit below clamped tab bottom {clamped_tab_bottom}",
                rect[1]
            );
            assert!(
                rect[1] + rect[3] <= clamped_client_h - scale_logical_px(16, 192),
                "{name} {rect:?} must keep positive bottom margin inside clamped client {clamped_client_h}"
            );
        }
        assert!(clamped_save[0] + clamped_save[2] < clamped_close[0]);
        for p in &controls.placements {
            let [sx, sy, sw, sh] = layout_control_rect(
                p.logical_bounds,
                p.role,
                clamped_client_w,
                clamped_client_h,
                192,
            );
            assert!(
                sx >= 0
                    && sy >= 0
                    && sw > 0
                    && sh > 0
                    && sx + sw <= clamped_client_w
                    && sy + sh <= clamped_client_h,
                "clamped control [{sx}, {sy}, {sw}, {sh}] out of {clamped_client_w}x{clamped_client_h}"
            );
            if p.hwnd != controls.tab
                && p.hwnd != controls.footer_status
                && p.hwnd != controls.save_btn
                && p.hwnd != controls.close_btn
            {
                assert!(
                    sy + sh <= clamped_tab_bottom,
                    "clamped tab child [{sx}, {sy}, {sw}, {sh}] overflows clamped tab bottom {clamped_tab_bottom}"
                );
            }
        }
    }

    #[test]
    fn win32_settings_window_wm_dpichanged_scales_client_and_footer_buttons_without_clipping() {
        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let window = Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
            .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        for dpi in [96_u32, 120, 144, 168, 192] {
            send_dpi_changed(window.hwnd(), dpi);

            let mut win_rect = RECT::default();
            // SAFETY: `window.hwnd()` is a valid top-level window handle on this UI thread.
            unsafe { GetWindowRect(window.hwnd(), &raw mut win_rect) }.expect("GetWindowRect");
            let mut client = RECT::default();
            // SAFETY: `window.hwnd()` is a valid top-level window handle on this UI thread.
            unsafe { GetClientRect(window.hwnd(), &raw mut client) }.expect("GetClientRect");
            let ideal_w = scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, dpi);
            let ideal_h = scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, dpi);
            let client_w = client.right - client.left;
            let client_h = client.bottom - client.top;
            let outer_w = win_rect.right - win_rect.left;
            let outer_h = win_rect.bottom - win_rect.top;
            if let Some(wa) = monitor_work_area_for_window(window.hwnd()) {
                assert!(
                    outer_w <= wa.right - wa.left && outer_h <= wa.bottom - wa.top,
                    "outer {outer_w}x{outer_h} must fit monitor work area {wa:?} at {dpi} DPI"
                );
                let (unclamped_w, unclamped_h) =
                    compute_outer_size_for_client_and_nc_dpi(dpi, window_dpi(window.hwnd()))
                        .expect("unclamped outer size");
                if unclamped_w <= wa.right - wa.left && unclamped_h <= wa.bottom - wa.top {
                    assert_eq!(
                        (client_w, client_h),
                        (ideal_w, ideal_h),
                        "unclamped client rect must match DPI-scaled logical size at {dpi} DPI"
                    );
                }
            }

            let min_margin = scale_logical_px(12, dpi);
            let tab_rect = child_rect_in_parent_client(window.hwnd(), controls.tab);
            let save_rect = child_rect_in_parent_client(window.hwnd(), controls.save_btn);
            let close_rect = child_rect_in_parent_client(window.hwnd(), controls.close_btn);
            for (name, rect) in [("Save", save_rect), ("Close", close_rect)] {
                assert!(
                    rect.left >= 0
                        && rect.top >= 0
                        && rect.right <= client_w
                        && rect.bottom <= client_h,
                    "{name} button {rect:?} clipped outside {client_w}x{client_h} client at {dpi} DPI"
                );
                assert!(
                    rect.top > tab_rect.bottom,
                    "{name} button {rect:?} overlaps tab frame {tab_rect:?} at {dpi} DPI"
                );
                let bottom_margin = client_h - rect.bottom;
                assert!(
                    bottom_margin >= min_margin,
                    "{name} button bottom margin {bottom_margin} < {min_margin} at {dpi} DPI"
                );
            }
            assert!(
                save_rect.right < close_rect.left,
                "Save ({save_rect:?}) and Close ({close_rect:?}) must not overlap at {dpi} DPI"
            );
        }
    }

    #[test]
    fn win32_settings_window_clipping_styles_and_tab_z_order() {
        use windows::Win32::UI::WindowsAndMessaging::{GWL_STYLE, GetWindowLongPtrW};

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let window = Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
            .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        // SAFETY: `window.hwnd()` is a valid top-level window handle on this UI thread.
        let top_style = unsafe { GetWindowLongPtrW(window.hwnd(), GWL_STYLE) }.cast_unsigned();
        assert_ne!(
            top_style & (WS_CLIPCHILDREN.0 as usize),
            0,
            "Settings window must set WS_CLIPCHILDREN"
        );

        for (name, ctrl) in [
            ("tab", controls.tab),
            ("installed_model_list", controls.installed_model_list),
            ("available_model_list", controls.available_model_list),
            ("save_btn", controls.save_btn),
            ("close_btn", controls.close_btn),
        ] {
            // SAFETY: `ctrl` is a valid child window handle owned by `window`.
            let style = unsafe { GetWindowLongPtrW(ctrl, GWL_STYLE) }.cast_unsigned();
            assert_ne!(
                style & (WS_CLIPSIBLINGS.0 as usize),
                0,
                "{name} must set WS_CLIPSIBLINGS"
            );
        }

        assert!(
            is_window_below_in_z_order(controls.installed_model_list, controls.tab),
            "tab control must sit below installed_model_list in sibling z-order"
        );
        assert!(
            is_window_below_in_z_order(controls.available_model_list, controls.tab),
            "tab control must sit below available_model_list in sibling z-order"
        );

        // Verify tab remains at HWND_BOTTOM after tab switch and WM_DPICHANGED.
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::Models);
        send_dpi_changed(window.hwnd(), 144);
        assert!(
            is_window_below_in_z_order(controls.installed_model_list, controls.tab),
            "tab control must stay below installed_model_list after tab switch and DPI change"
        );
        assert!(
            is_window_below_in_z_order(controls.available_model_list, controls.tab),
            "tab control must stay below available_model_list after tab switch and DPI change"
        );
    }

    #[test]
    fn win32_tab_switches_and_hide_reopen_during_download_repaint_both_model_lists() {
        use windows::Win32::Graphics::Gdi::GetUpdateRect;

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(16);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);
        let active_asr_id = AppConfig::default().active_model_profile;

        let mut statuses = HashMap::new();
        statuses.insert(
            "parakeet-tdt-0.6b-v3-int8".to_owned(),
            ModelInstallStatus::Installed,
        );
        window.update_model_statuses(statuses);
        window.show_and_focus();

        // Switch General -> Models and confirm both model listboxes are visible and painted.
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::Models);
        for (name, list) in [
            ("installed_model_list", controls.installed_model_list),
            ("available_model_list", controls.available_model_list),
        ] {
            // SAFETY: `list` is a valid child listbox handle on this UI thread.
            let visible = unsafe { IsWindowVisible(list) }.as_bool();
            assert!(visible, "{name} must be visible on General -> Models");
            // SAFETY: Passing `None` with `erase = false` queries whether a dirty paint rect remains.
            let has_dirty = unsafe { GetUpdateRect(list, None, false) }.as_bool();
            assert!(
                !has_dirty,
                "{name} must have no unrepainted dirty region after General -> Models"
            );
        }

        // Switch Models -> Audio & Subtitles -> Models.
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::AudioSubtitles);
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::Models);
        for (name, list) in [
            ("installed_model_list", controls.installed_model_list),
            ("available_model_list", controls.available_model_list),
        ] {
            // SAFETY: `list` is a valid child listbox handle on this UI thread.
            assert!(
                unsafe { IsWindowVisible(list) }.as_bool(),
                "{name} must be visible on Audio & Subtitles -> Models"
            );
            // SAFETY: Query whether any unrepainted dirty region remains.
            assert!(
                !unsafe { GetUpdateRect(list, None, false) }.as_bool(),
                "{name} must have no unrepainted dirty region after Audio & Subtitles -> Models"
            );
        }

        // Hide Settings, push live download progress while hidden, then reopen via show_and_focus.
        window.hide();
        assert!(!window.is_visible());
        window.update_download_progress(&active_asr_id, 65, 100);
        window.show_and_focus();
        assert!(window.is_visible());

        let available_items = listbox_items(controls.available_model_list);
        assert!(
            available_items.iter().any(|line| line.contains("65%")),
            "available_model_list must show updated 65% progress after reopen: {available_items:?}"
        );
        let expected_installed_name =
            audex_core::catalog::find_profile("parakeet-tdt-0.6b-v3-int8")
                .expect("catalog entry")
                .display_name;
        let installed_items = listbox_items(controls.installed_model_list);
        assert!(
            installed_items
                .iter()
                .any(|line| line.contains(expected_installed_name)),
            "installed_model_list must retain installed models after reopen: {installed_items:?}"
        );

        for (name, list) in [
            ("installed_model_list", controls.installed_model_list),
            ("available_model_list", controls.available_model_list),
        ] {
            // SAFETY: `list` is a valid child listbox handle on this UI thread.
            assert!(
                unsafe { IsWindowVisible(list) }.as_bool(),
                "{name} must be visible after hide/progress/show_and_focus"
            );
            // SAFETY: Query whether any unrepainted dirty region remains.
            assert!(
                !unsafe { GetUpdateRect(list, None, false) }.as_bool(),
                "{name} must have no unrepainted dirty region after hide/progress/show_and_focus"
            );
        }

        window.hide();
    }

    #[test]
    fn win32_vad_and_available_progress_ticks_preserve_listbox_scroll_position() {
        use windows::Win32::UI::Controls::PBM_GETPOS;

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        // Populate enough items in both lists so scrolling is active (5 installed, 4 available
        // or 0 installed + 9 available; test with 7 installed + 2 available first, then 9 available).
        // Put 9 items in Available (default state) so `LB_SETTOPINDEX` can scroll down cleanly.
        let avail_count = listbox_items(controls.available_model_list).len();
        assert!(avail_count >= 9);

        // Scroll Available Models Catalog down to a non-zero top index.
        // SAFETY: `available_model_list` is a valid `LISTBOX` child handle on this UI thread.
        unsafe {
            SendMessageW(
                controls.available_model_list,
                LB_SETTOPINDEX,
                Some(WPARAM(3)),
                None,
            );
        }
        // SAFETY: Query actual top index achieved by the listbox.
        let avail_top_before =
            unsafe { SendMessageW(controls.available_model_list, LB_GETTOPINDEX, None, None) }.0;
        assert!(
            avail_top_before > 0,
            "expected Available listbox to scroll to a non-zero top index, got {avail_top_before}"
        );

        // 1. Progress updates for Silero VAD must update VAD label and progress bar WITHOUT
        //    rebuilding listboxes or resetting scroll position.
        window.update_download_progress(SILERO_VAD_PROFILE_ID, 45, 100);
        let vad_text = get_window_text(controls.vad_status);
        assert!(
            vad_text.ends_with("\u{2014} Downloading (45%)"),
            "expected VAD label to show 45%, got '{vad_text}'"
        );
        // SAFETY: `download_progress` is a valid `PROGRESS_CLASSW` child control.
        let bar_pos = unsafe { SendMessageW(controls.download_progress, PBM_GETPOS, None, None) }.0;
        assert_eq!(bar_pos, 45);
        // SAFETY: Query scroll offset after VAD progress tick.
        let avail_top_after_vad =
            unsafe { SendMessageW(controls.available_model_list, LB_GETTOPINDEX, None, None) }.0;
        assert_eq!(
            avail_top_after_vad, avail_top_before,
            "VAD progress tick must not reset Available listbox scroll position"
        );

        // 2. Progress updates for an Available model refresh Available list while preserving
        //    scroll position via LB_GETTOPINDEX / LB_SETTOPINDEX.
        let active_asr_id = AppConfig::default().active_model_profile;
        window.update_download_progress(&active_asr_id, 52, 100);
        // SAFETY: Query scroll offset after Available model progress tick.
        let avail_top_after_asr =
            unsafe { SendMessageW(controls.available_model_list, LB_GETTOPINDEX, None, None) }.0;
        assert_eq!(
            avail_top_after_asr, avail_top_before,
            "Available model progress tick must preserve Available listbox scroll position"
        );

        // 3. Also verify Installed listbox scroll position is untouched during VAD & Available ticks.
        let mut statuses = HashMap::new();
        for spec in default_catalog()
            .iter()
            .filter(|s| s.id != SILERO_VAD_PROFILE_ID && s.id != active_asr_id)
        {
            statuses.insert(spec.id.to_owned(), ModelInstallStatus::Installed);
        }
        window.update_model_statuses(statuses);
        assert!(listbox_items(controls.installed_model_list).len() >= 8);
        // SAFETY: Scroll Installed Models listbox to a non-zero top index.
        unsafe {
            SendMessageW(
                controls.installed_model_list,
                LB_SETTOPINDEX,
                Some(WPARAM(3)),
                None,
            );
        }
        // SAFETY: Query top index on Installed Models listbox.
        let inst_top_before =
            unsafe { SendMessageW(controls.installed_model_list, LB_GETTOPINDEX, None, None) }.0;
        assert!(
            inst_top_before > 0,
            "expected Installed listbox to scroll to a non-zero top index, got {inst_top_before}"
        );

        window.update_download_progress(SILERO_VAD_PROFILE_ID, 80, 100);
        window.update_download_progress(&active_asr_id, 77, 100);
        // SAFETY: Query top index on Installed Models listbox after VAD and Available ticks.
        let inst_top_after =
            unsafe { SendMessageW(controls.installed_model_list, LB_GETTOPINDEX, None, None) }.0;
        assert_eq!(
            inst_top_after, inst_top_before,
            "VAD and Available progress ticks must never reset Installed listbox scroll position"
        );
    }

    #[test]
    fn neutral_audio_meter_labels_checkbox_copy_and_diarization_catalog_row_have_zero_me_or_remote()
    {
        // 1. Verify pure meter label formatting matches `.docs/design/interfaces.md`.
        let mic_label = format_mic_meter_label("Shure MV7 USB", -14.0);
        assert_eq!(
            mic_label,
            "Microphone (Mic) \u{2014} Shure MV7 USB (16 kHz mono \u{00b7} AEC3) \u{00b7} -14 dBFS"
        );
        let sys_label = format_system_meter_label("Speakers (Realtek Audio)", -9.0);
        assert_eq!(
            sys_label,
            "System Playback (System) \u{2014} Speakers (Realtek Audio) [Loopback] \u{00b7} -9 dBFS"
        );
        // Avoid duplicating `[Loopback]` if a device name already ends with it.
        let sys_dedup = format_system_meter_label("Speakers (Realtek Audio) [Loopback]", -12.0);
        assert_eq!(
            sys_dedup,
            "System Playback (System) \u{2014} Speakers (Realtek Audio) [Loopback] \u{00b7} -12 dBFS"
        );

        // 2. Verify catalog row for `remote-diarization-pack` displays neutral `Speaker Diarization`.
        let form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        let diarization_row = form
            .catalog_rows()
            .into_iter()
            .find(|row| row.id == "remote-diarization-pack")
            .expect("diarization pack must exist in catalog");
        assert!(
            diarization_row.display_name.contains("Speaker Diarization"),
            "expected 'Speaker Diarization' in catalog row display_name, got '{}'",
            diarization_row.display_name
        );
        let formatted_row = diarization_row.format_list_line();
        assert!(formatted_row.contains("Speaker Diarization"));
        assert!(!formatted_row.contains("Remote"));

        // 3. Verify live Win32 Settings window controls render exact neutral copy & live meter updates.
        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);

        let audio_texts: Vec<String> = controls
            .audio_controls
            .iter()
            .map(|&hwnd| get_window_text(hwnd))
            .collect();
        let diarization_text = get_window_text(controls.enable_diarization);
        let overlap_text = get_window_text(controls.enable_overlap);

        assert!(
            audio_texts.iter().any(|t| t == "Multi-Speaker Handling"),
            "expected 'Multi-Speaker Handling' section label in audio_controls: {audio_texts:?}"
        );
        assert_eq!(
            diarization_text,
            "Enable multi-speaker diarization (Speaker 1 / Speaker 2)"
        );
        assert!(
            audio_texts
                .iter()
                .any(|t| t.contains("Mic") && t.contains("System") && t.contains("0 MB VRAM")),
            "expected diarization hint mentioning Mic, System, and 0 MB VRAM in audio_controls: {audio_texts:?}"
        );
        assert_eq!(
            overlap_text,
            "Enable on-demand 2-speaker overlap separation (Conv-TasNet)"
        );
        assert!(
            audio_texts.iter().any(|t| t.contains("[Overlap]")),
            "expected overlap hint mentioning [Overlap] in audio_controls: {audio_texts:?}"
        );

        // Switch to Audio & Subtitles tab and push live audio levels.
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::AudioSubtitles);
        window.update_audio_levels(AudioLevelsSnapshot {
            mic_device_name: "Shure MV7 USB".to_owned(),
            mic_dbfs: -14.0,
            system_device_name: "Speakers (Realtek Audio)".to_owned(),
            system_dbfs: -9.0,
            recovery_status: "Hot-plug & Sleep/Wake Recovery Active".to_owned(),
        });
        refresh_audio_meters_from_ctx(&window.context);

        let live_mic = get_window_text(controls.mic_level_label);
        let live_sys = get_window_text(controls.system_level_label);
        let footer = get_window_text(controls.footer_status);

        assert_eq!(live_mic, mic_label);
        assert_eq!(live_sys, sys_label);
        assert!(
            footer.contains("Dual capture & AEC3"),
            "Audio & Subtitles footer must mention Dual capture & AEC3, got '{footer}'"
        );

        let updated_audio_texts = controls
            .audio_controls
            .iter()
            .map(|&hwnd| get_window_text(hwnd))
            .chain(std::iter::once(footer));
        for text in updated_audio_texts {
            assert!(
                !text.contains("(Me)") && !text.contains("Remote"),
                "stale Me/Remote speaker copy found in Settings UI text: '{text}'"
            );
        }
    }

    #[test]
    fn format_disk_size_mb_formats_mb_gb_and_invalid_edge_cases() {
        assert_eq!(format_disk_size_mb(0.0), "0.0 MB");
        assert_eq!(format_disk_size_mb(-0.0_f32), "0.0 MB");
        assert_eq!(format_disk_size_mb(1.2), "1.2 MB");
        assert_eq!(format_disk_size_mb(616.3), "616.3 MB");
        assert_eq!(format_disk_size_mb(1001.6), "1001.6 MB");
        assert_eq!(format_disk_size_mb(1023.9), "1023.9 MB");
        assert_eq!(format_disk_size_mb(1023.96_f32), "1.00 GB");
        assert_eq!(format_disk_size_mb(1024.0), "1.00 GB");
        assert_eq!(format_disk_size_mb(2889.8), "2.82 GB");
        assert_eq!(format_disk_size_mb(5894.3), "5.76 GB");
        assert_eq!(format_disk_size_mb(f32::NAN), "0.0 MB");
        assert_eq!(format_disk_size_mb(f32::INFINITY), "0.0 MB");
        assert_eq!(format_disk_size_mb(f32::NEG_INFINITY), "0.0 MB");
        assert_eq!(format_disk_size_mb(-12.5), "0.0 MB");
    }

    #[test]
    fn new_asr_profiles_expose_exact_catalog_metadata_disk_sizes_and_all_five_attributions() {
        let expected = [
            (
                "parakeet-tdt-0.6b-v2-int8",
                "NVIDIA Parakeet-TDT 0.6B v2",
                "Balanced (<= 600 MB)",
                "Chunked",
                "English",
                "616.3 MB",
                "CC-BY-4.0",
            ),
            (
                "canary-1b-v2-int8",
                "NVIDIA Canary 1B v2",
                "High-accuracy (<= 2 GB)",
                "Chunked",
                "English",
                "1001.6 MB",
                "CC-BY-4.0",
            ),
            (
                "distil-whisper-large-v3.5-fp32-gpu",
                "Distil-Whisper Large v3.5",
                "Large GPU (<= 4 GB)",
                "Chunked",
                "English",
                "2.82 GB",
                "MIT",
            ),
            (
                "whisper-large-v3-fp32-gpu",
                "Whisper Large v3",
                "Large GPU (<= 8 GB)",
                "Chunked",
                "99 languages",
                "5.76 GB",
                "MIT",
            ),
        ];

        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        let available = form.available_model_rows();
        assert_eq!(available.len(), 13);

        for (id, display_name, vram, speed, languages, size_str, license) in expected {
            let row = available
                .iter()
                .find(|r| r.id == id)
                .unwrap_or_else(|| panic!("expected {id} in available_model_rows"));
            assert_eq!(row.display_name, display_name);
            assert_eq!(row.vram_label, vram);
            assert_eq!(row.speed_label, speed);
            assert_eq!(row.languages, languages);
            assert_eq!(row.license, license);
            let line = row.format_list_line();
            assert_eq!(
                line,
                format!(
                    "{display_name} | {vram} | {speed} | {languages} | {size_str} | {license} | [Not installed]"
                )
            );
            form.model_statuses
                .insert(id.to_owned(), ModelInstallStatus::Installed);
        }

        let installed = form.installed_model_rows();
        assert_eq!(installed.len(), expected.len());
        for (id, display_name, vram, speed, languages, size_str, license) in expected {
            let row = installed
                .iter()
                .find(|r| r.id == id)
                .unwrap_or_else(|| panic!("expected {id} in installed_model_rows"));
            assert_eq!(
                row.format_list_line(),
                format!(
                    "{display_name} | {vram} | {speed} | {languages} | {size_str} | {license} | [Installed]"
                )
            );
        }

        let attributions = form.attributions_summary();
        for required_note in [
            "FunAudioLLM",
            "NVIDIA Parakeet-TDT 0.6B v2",
            "NVIDIA Parakeet-TDT 0.6B v3",
            "NVIDIA Canary 1B v2",
            "Conv-TasNet",
        ] {
            assert!(
                attributions.contains(required_note),
                "attributions_summary must include '{required_note}', got: {attributions}"
            );
        }

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(8);
        let window = Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
            .expect("create hidden Win32SettingsWindow");
        let label_text = get_window_text(window.context.borrow().controls.attributions_label);
        for required_note in [
            "FunAudioLLM",
            "NVIDIA Parakeet-TDT 0.6B v2",
            "NVIDIA Parakeet-TDT 0.6B v3",
            "NVIDIA Canary 1B v2",
            "Conv-TasNet",
        ] {
            assert!(
                label_text.contains(required_note),
                "IDC_ATTRIBUTIONS_LABEL must include '{required_note}', got: {label_text}"
            );
        }
    }

    #[test]
    fn large_gpu_profiles_transition_through_download_cancel_retry_set_active_delete_and_save() {
        for profile_id in [
            "distil-whisper-large-v3.5-fp32-gpu",
            "whisper-large-v3-fp32-gpu",
        ] {
            let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
            form.selected_available_profile_id = Some(profile_id.to_owned());

            // 1. Not installed -> Download enabled, Cancel disabled.
            let initial_view = form.models_selection_view();
            assert_eq!(initial_view.download_button, DownloadButtonState::Download);
            assert!(!initial_view.can_cancel);
            assert!(!initial_view.can_set_active);
            assert!(!initial_view.can_delete);

            // 2. Downloading -> Download disabled, Cancel enabled, progress shown.
            assert!(form.set_download_progress(profile_id, 512, 1024));
            let dl_view = form.models_selection_view();
            assert_eq!(dl_view.download_button, DownloadButtonState::Disabled);
            assert!(dl_view.can_cancel);
            assert_eq!(dl_view.progress_pct, 50);

            // 3. Error -> Retry enabled, Cancel disabled, reason surfaced.
            form.model_statuses.insert(
                profile_id.to_owned(),
                ModelInstallStatus::Error(
                    "checksum mismatch on encoder_model.onnx_data".to_owned(),
                ),
            );
            let err_view = form.models_selection_view();
            assert_eq!(err_view.download_button, DownloadButtonState::Retry);
            assert_eq!(err_view.download_button.label(), "Retry");
            assert!(!err_view.can_cancel);
            assert!(err_view.status_text.contains("encoder_model.onnx_data"));

            // 4. Installed (non-active) -> Set Active & Delete enabled.
            form.model_statuses
                .insert(profile_id.to_owned(), ModelInstallStatus::Installed);
            form.selected_installed_profile_id = Some(profile_id.to_owned());
            let installed_view = form.models_selection_view();
            assert!(installed_view.can_set_active);
            assert!(installed_view.can_delete);
            assert_eq!(form.selected_activatable_asr_profile(), Some(profile_id));

            // 5. Set Active -> active badge, Set Active disabled, Delete still enabled, save maps to LargeGpu.
            form.apply_active_model_profile(profile_id);
            let active_view = form.models_selection_view();
            assert!(!active_view.can_set_active);
            assert!(active_view.can_delete);
            let active_row = form
                .selected_installed_row()
                .expect("active large-GPU row installed");
            assert_eq!(active_row.status_tag(), "Active \u{00b7} Installed");

            let saved = form
                .to_app_config()
                .expect("saving form with large-GPU profile succeeds");
            assert_eq!(saved.active_model_profile, profile_id);
            assert_eq!(saved.model_tier, audex_core::config::ModelTier::LargeGpu);

            // 6. Delete active profile -> moves back to Available Models Catalog with Active · Not installed.
            form.model_statuses.remove(profile_id);
            form.reconcile_model_selections();
            form.selected_available_profile_id = Some(profile_id.to_owned());
            let deleted_row = form
                .selected_available_row()
                .expect("deleted active large-GPU row in Available catalog");
            assert_eq!(deleted_row.id, profile_id);
            assert_eq!(deleted_row.status_tag(), "Active \u{00b7} Not installed");
        }
    }

    fn nvidia_probe(has_driver: bool, cuda_runtime: CudaRuntimeState) -> HardwareProbeResult {
        use audex_core::hardware::{GpuAdapterInfo, GpuVendor};

        HardwareProbeResult::from_probe(
            vec![GpuAdapterInfo {
                name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
                vendor: GpuVendor::Nvidia,
                dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
            }],
            has_driver,
            true,
            cuda_runtime,
        )
    }

    fn non_nvidia_probe(
        name: &str,
        vendor: audex_core::hardware::GpuVendor,
        vram_gb: u64,
    ) -> HardwareProbeResult {
        use audex_core::hardware::GpuAdapterInfo;

        HardwareProbeResult::from_probe(
            vec![GpuAdapterInfo {
                name: name.to_owned(),
                vendor,
                dedicated_vram_bytes: vram_gb * 1024 * 1024 * 1024,
            }],
            false,
            true,
            CudaRuntimeState::NotInstalled,
        )
    }

    #[test]
    fn cuda_pack_row_view_covers_non_nvidia_and_driver_missing_states() {
        use audex_core::hardware::GpuVendor;

        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());

        // 1. CPU-only default
        let cpu = form.cuda_pack_row_view();
        assert_eq!(
            cpu.gpu_summary_line,
            "Detected GPU: No discrete GPU detected (CPU fallback)"
        );
        assert!(cpu.providers_status_line.contains("Auto (CPU only)"));
        assert!(cpu.providers_status_line.contains("DirectML Unavailable"));
        assert!(
            cpu.providers_status_line
                .contains("CUDA Requires NVIDIA GPU")
        );
        assert!(
            cpu.pack_status_line
                .contains("Unavailable on non-NVIDIA GPU")
        );
        assert!(
            !cpu.show_install && !cpu.show_cancel && !cpu.show_import_offline && !cpu.show_delete
        );
        assert_eq!(cpu.progress_percent, None);
        assert!(!cpu.is_error);

        // 2. Non-NVIDIA AMD
        form.set_hardware_status(non_nvidia_probe(
            "AMD Radeon RX 7800 XT",
            GpuVendor::Amd,
            16,
        ));
        let amd = form.cuda_pack_row_view();
        assert_eq!(
            amd.gpu_summary_line,
            "Detected GPU: AMD Radeon RX 7800 XT (16.0 GB VRAM)"
        );
        assert!(amd.providers_status_line.contains("Auto (DirectML + CPU)"));
        assert!(amd.providers_status_line.contains("DirectML Ready"));
        assert!(amd.license_or_hint_line.contains("DirectML"));
        assert!(
            !amd.show_install && !amd.show_cancel && !amd.show_import_offline && !amd.show_delete
        );

        // 3. Non-NVIDIA Intel
        form.set_hardware_status(non_nvidia_probe("Intel Arc A770", GpuVendor::Intel, 16));
        let intel = form.cuda_pack_row_view();
        assert_eq!(
            intel.gpu_summary_line,
            "Detected GPU: Intel Arc A770 (16.0 GB VRAM)"
        );
        assert!(
            !intel.show_install
                && !intel.show_cancel
                && !intel.show_import_offline
                && !intel.show_delete
        );

        // 4. NVIDIA driver missing
        form.set_hardware_status(nvidia_probe(false, CudaRuntimeState::NotInstalled));
        let no_drv = form.cuda_pack_row_view();
        assert!(no_drv.pack_status_line.contains("nvcuda.dll not found"));
        assert!(
            no_drv
                .pack_status_line
                .contains(CUDA_RUNTIME_MIN_NVIDIA_DRIVER)
        );
        assert!(no_drv.show_install && !no_drv.install_enabled);
        assert!(no_drv.show_import_offline && !no_drv.import_offline_enabled);
        assert!(!no_drv.show_cancel && !no_drv.show_delete);
    }

    #[test]
    fn cuda_pack_row_view_covers_nvidia_pack_lifecycle_states() {
        use audex_core::hardware::CUDA_RUNTIME_PACK_VERSION;

        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());

        // 1. NVIDIA NotInstalled
        form.set_hardware_status(nvidia_probe(true, CudaRuntimeState::NotInstalled));
        let not_inst = form.cuda_pack_row_view();
        assert!(
            not_inst
                .pack_status_line
                .contains("~1.50 GB download / 1.94 GB disk")
        );
        assert_eq!(not_inst.license_or_hint_line, CUDA_RUNTIME_LICENSE_NOTICE);
        assert!(
            not_inst.show_install
                && not_inst.install_enabled
                && not_inst.install_label == "Install"
        );
        assert!(not_inst.show_import_offline && not_inst.import_offline_enabled);
        assert!(!not_inst.show_cancel && !not_inst.show_delete);

        // 2. NVIDIA Installing
        form.set_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Installing {
                stage: "Downloading archive 3/5 (libcublas 12.8.4.1)".to_owned(),
                archive_index: 3,
                archive_count: 5,
                bytes_downloaded: 775_946_240,
                total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
            },
        ));
        let installing = form.cuda_pack_row_view();
        assert!(
            installing
                .providers_status_line
                .contains("CUDA Installing (48%)")
        );
        assert!(
            installing
                .pack_status_line
                .contains("Downloading archive 3/5")
        );
        assert!(installing.pack_status_line.contains("48%"));
        assert!(
            !installing.show_install && !installing.show_import_offline && !installing.show_delete
        );
        assert!(installing.show_cancel && installing.cancel_enabled);
        assert_eq!(installing.progress_percent, Some(48));

        // 3. NVIDIA Ready
        form.set_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        ));
        let ready = form.cuda_pack_row_view();
        assert!(ready.providers_status_line.contains("Auto (CUDA + CPU)"));
        assert!(ready.providers_status_line.contains("CUDA Ready"));
        assert!(
            ready
                .pack_status_line
                .contains("ORT 1.24.4 + CUDA 12.8 / cuDNN 9")
        );
        assert!(ready.license_or_hint_line.contains("Zero PATH changes"));
        assert!(!ready.show_install && !ready.show_cancel && !ready.show_import_offline);
        assert!(ready.show_delete && ready.delete_enabled);
        assert_eq!(ready.progress_percent, None);

        // 4. NVIDIA Error
        form.set_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Error("SHA-256 mismatch on cublas64_12.dll".to_owned()),
        ));
        let errored = form.cuda_pack_row_view();
        assert!(errored.is_error);
        assert!(
            errored
                .pack_status_line
                .contains("SHA-256 mismatch on cublas64_12.dll")
        );
        assert_eq!(errored.license_or_hint_line, CUDA_RUNTIME_LICENSE_NOTICE);
        assert!(
            errored.show_install && errored.install_enabled && errored.install_label == "Retry"
        );
        assert!(errored.show_import_offline && errored.import_offline_enabled);
        assert!(!errored.show_cancel && !errored.show_delete);
    }

    #[test]
    fn execution_provider_selection_gating_blocks_unready_cuda_and_never_persists_it() {
        use audex_core::hardware::{CUDA_RUNTIME_PACK_VERSION, GpuVendor};

        let copied_cuda_cfg = AppConfig {
            execution_provider: ExecutionProvider::Cuda,
            ..AppConfig::default()
        };
        let mut form = SettingsFormState::from_config(&copied_cuda_cfg, default_docs());
        form.set_hardware_status(non_nvidia_probe(
            "AMD Radeon RX 7800 XT",
            GpuVendor::Amd,
            16,
        ));

        // Copied config.toml with CUDA displays Auto on non-NVIDIA without mutating stored field
        // and to_app_config() never persists Cuda.
        assert_eq!(
            form.display_selected_execution_provider(),
            ExecutionProvider::Auto
        );
        assert_eq!(
            form.to_app_config().expect("valid").execution_provider,
            ExecutionProvider::Auto
        );

        // Selecting Auto, DirectMl, CPU always succeeds; selecting Cuda fails with hint.
        assert!(
            form.try_select_execution_provider(ExecutionProvider::DirectMl)
                .is_ok()
        );
        assert_eq!(form.execution_provider, ExecutionProvider::DirectMl);
        let err = form
            .try_select_execution_provider(ExecutionProvider::Cuda)
            .expect_err("CUDA must be blocked on non-NVIDIA");
        assert!(err.contains("NVIDIA GPU"));
        assert_eq!(form.execution_provider, ExecutionProvider::DirectMl);
        assert!(
            form.try_select_execution_provider(ExecutionProvider::Cpu)
                .is_ok()
        );

        // NVIDIA driver missing blocks CUDA with driver hint.
        form.set_hardware_status(nvidia_probe(false, CudaRuntimeState::NotInstalled));
        let drv_err = form
            .try_select_execution_provider(ExecutionProvider::Cuda)
            .expect_err("CUDA must be blocked when driver is missing");
        assert!(drv_err.contains("nvcuda.dll"));
        assert_eq!(form.execution_provider, ExecutionProvider::Cpu);

        // NVIDIA pack not installed blocks CUDA with pack hint.
        form.set_hardware_status(nvidia_probe(true, CudaRuntimeState::NotInstalled));
        let pack_err = form
            .try_select_execution_provider(ExecutionProvider::Cuda)
            .expect_err("CUDA must be blocked when pack is not installed");
        assert!(pack_err.contains("Install the CUDA Runtime Pack"));
        assert_eq!(form.execution_provider, ExecutionProvider::Cpu);

        // NVIDIA pack Ready allows CUDA and persists ExecutionProvider::Cuda.
        form.set_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        ));
        assert!(
            form.try_select_execution_provider(ExecutionProvider::Cuda)
                .is_ok()
        );
        assert_eq!(
            form.display_selected_execution_provider(),
            ExecutionProvider::Cuda
        );
        assert_eq!(
            form.to_app_config().expect("valid").execution_provider,
            ExecutionProvider::Cuda
        );
    }

    #[test]
    fn win32_ep_combo_reverts_blocked_cuda_and_cuda_buttons_emit_exact_events() {
        use audex_core::hardware::{CUDA_RUNTIME_PACK_VERSION, GpuVendor};
        use windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled;
        use windows::Win32::UI::WindowsAndMessaging::{GWL_STYLE, GetWindowLongPtrW};

        let is_shown = |ctrl: HWND| -> bool {
            // SAFETY: `ctrl` is a valid child window handle owned by the hidden Settings window.
            (unsafe { GetWindowLongPtrW(ctrl, GWL_STYLE) }.cast_unsigned()
                & (WS_VISIBLE.0 as usize))
                != 0
        };

        let (event_tx, event_rx) = crossbeam_channel::bounded::<UiEvent>(16);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::Models);

        // 1. Non-NVIDIA GPU: selecting CUDA (index 2) immediately reverts combobox to DirectML (index 1).
        window.update_hardware_status(non_nvidia_probe(
            "AMD Radeon RX 7800 XT",
            GpuVendor::Amd,
            16,
        ));
        assert!(!is_shown(controls.cuda_install_btn));
        assert!(!is_shown(controls.cuda_import_offline_btn));
        assert!(!is_shown(controls.cuda_cancel_btn));
        assert!(!is_shown(controls.cuda_delete_btn));
        // SAFETY: Valid Win32 combobox handle owned by `window`.
        unsafe {
            SendMessageW(controls.ep_combo, CB_SETCURSEL, Some(WPARAM(1)), None);
            let sel_change = WPARAM(
                (usize::try_from(IDC_EP_COMBO).unwrap_or(0)) | ((CBN_SELCHANGE as usize) << 16),
            );
            SendMessageW(window.hwnd(), WM_COMMAND, Some(sel_change), None);
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None).0,
                1
            );

            // Attempt to pick CUDA (index 2) -> must revert immediately to index 1 (DirectML).
            SendMessageW(controls.ep_combo, CB_SETCURSEL, Some(WPARAM(2)), None);
            SendMessageW(window.hwnd(), WM_COMMAND, Some(sel_change), None);
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None).0,
                1,
                "blocked CUDA selection on non-NVIDIA must revert CB_SETCURSEL to previous valid EP"
            );
        }
        assert!(get_window_text(controls.cuda_hint).contains("NVIDIA GPU"));

        // Clicking hidden/disabled CUDA buttons emits nothing on non-NVIDIA.
        send_button_click(window.hwnd(), IDC_CUDA_INSTALL);
        send_button_click(window.hwnd(), IDC_CUDA_CANCEL);
        send_button_click(window.hwnd(), IDC_CUDA_DELETE);
        assert!(event_rx.try_recv().is_err());

        // 2. NVIDIA NotInstalled: Install & Import Offline visible/enabled; Install emits InstallCudaRuntime.
        window.update_hardware_status(nvidia_probe(true, CudaRuntimeState::NotInstalled));
        assert!(is_shown(controls.cuda_install_btn));
        assert!(is_shown(controls.cuda_import_offline_btn));
        assert!(!is_shown(controls.cuda_cancel_btn));
        assert!(!is_shown(controls.cuda_delete_btn));
        // SAFETY: Valid Win32 button handles owned by `window`.
        unsafe {
            assert!(IsWindowEnabled(controls.cuda_install_btn).as_bool());
            assert!(IsWindowEnabled(controls.cuda_import_offline_btn).as_bool());
        }
        send_button_click(window.hwnd(), IDC_CUDA_INSTALL);
        assert_eq!(event_rx.try_recv().ok(), Some(UiEvent::InstallCudaRuntime));

        // 3. NVIDIA Installing: Cancel & progress bar visible; Cancel emits CancelCudaRuntimeInstall.
        window.update_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Installing {
                stage: "Downloading archive 2/5".to_owned(),
                archive_index: 2,
                archive_count: 5,
                bytes_downloaded: 500,
                total_bytes: Some(1000),
            },
        ));
        assert!(is_shown(controls.cuda_cancel_btn));
        assert!(is_shown(controls.cuda_progress));
        assert!(!is_shown(controls.cuda_install_btn));
        assert!(!is_shown(controls.cuda_delete_btn));
        // SAFETY: Valid Win32 button handle owned by `window`.
        unsafe {
            assert!(IsWindowEnabled(controls.cuda_cancel_btn).as_bool());
        }
        send_button_click(window.hwnd(), IDC_CUDA_CANCEL);
        assert_eq!(
            event_rx.try_recv().ok(),
            Some(UiEvent::CancelCudaRuntimeInstall)
        );

        // 4. NVIDIA Ready: Delete visible/enabled, CUDA selectable in combobox, Delete emits DeleteCudaRuntime.
        window.update_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        ));
        assert!(is_shown(controls.cuda_delete_btn));
        assert!(!is_shown(controls.cuda_install_btn));
        assert!(!is_shown(controls.cuda_cancel_btn));
        // SAFETY: Valid Win32 button and combobox handles owned by `window`.
        unsafe {
            assert!(IsWindowEnabled(controls.cuda_delete_btn).as_bool());

            let sel_change = WPARAM(
                (usize::try_from(IDC_EP_COMBO).unwrap_or(0)) | ((CBN_SELCHANGE as usize) << 16),
            );
            SendMessageW(controls.ep_combo, CB_SETCURSEL, Some(WPARAM(2)), None);
            SendMessageW(window.hwnd(), WM_COMMAND, Some(sel_change), None);
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None).0,
                2,
                "CUDA must stay selected when runtime pack is Ready"
            );
        }
        send_button_click(window.hwnd(), IDC_CUDA_DELETE);
        assert_eq!(event_rx.try_recv().ok(), Some(UiEvent::DeleteCudaRuntime));
    }

    #[test]
    fn win32_incremental_cuda_progress_preserves_provider_hint_and_does_not_reset_ep_combo() {
        use audex_core::hardware::CUDA_RUNTIME_PACK_VERSION;
        use windows::Win32::UI::Controls::PBM_GETPOS;
        use windows::Win32::UI::WindowsAndMessaging::{CB_GETITEMDATA, CB_SETITEMDATA};

        const SENTINEL_DATA: isize = 0x5A5A;

        let (event_tx, _event_rx) = crossbeam_channel::bounded::<UiEvent>(16);
        let mut window =
            Win32SettingsWindow::create(&AppConfig::default(), default_docs(), event_tx)
                .expect("create hidden Win32SettingsWindow");
        let controls = Rc::clone(&window.context.borrow().controls);
        switch_tab_via_notify(window.hwnd(), controls.tab, SettingsTab::Models);

        // 1. Enter Installing phase (20%) and attempt to pick CUDA (index 2) so `provider_hint`
        //    is displayed while selection reverts to Auto (index 0).
        window.update_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Installing {
                stage: "Downloading archive 1/5".to_owned(),
                archive_index: 1,
                archive_count: 5,
                bytes_downloaded: 200,
                total_bytes: Some(1000),
            },
        ));
        let sel_change =
            WPARAM((usize::try_from(IDC_EP_COMBO).unwrap_or(0)) | ((CBN_SELCHANGE as usize) << 16));
        // SAFETY: Valid Win32 combobox handle owned by `window`.
        unsafe {
            SendMessageW(controls.ep_combo, CB_SETCURSEL, Some(WPARAM(2)), None);
            SendMessageW(window.hwnd(), WM_COMMAND, Some(sel_change), None);
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None).0,
                0
            );
            // Tag item 0 with sentinel item data; if `CB_RESETCONTENT` were called on subsequent
            // progress ticks, this item data would be wiped back to 0.
            SendMessageW(
                controls.ep_combo,
                CB_SETITEMDATA,
                Some(WPARAM(0)),
                Some(LPARAM(SENTINEL_DATA)),
            );
        }
        assert!(
            window
                .context
                .borrow()
                .state
                .provider_hint
                .as_deref()
                .is_some_and(|h| h.contains("Wait for the CUDA Runtime Pack")),
            "blocked CUDA click during install must set provider_hint"
        );
        assert!(get_window_text(controls.cuda_hint).contains("Wait for the CUDA Runtime Pack"));

        // 2. Push incremental 80 ms Installing ticks (45% -> 75%): must NOT clear `provider_hint`
        //    and must NOT issue `CB_RESETCONTENT` on `ep_combo`, while updating status & progress.
        for (stage, bytes, expected_pct) in [
            ("Downloading archive 2/5", 450_u64, 45_isize),
            ("Downloading archive 4/5", 750_u64, 75_isize),
        ] {
            window.update_hardware_status(nvidia_probe(
                true,
                CudaRuntimeState::Installing {
                    stage: stage.to_owned(),
                    archive_index: 2,
                    archive_count: 5,
                    bytes_downloaded: bytes,
                    total_bytes: Some(1000),
                },
            ));
            assert!(
                window
                    .context
                    .borrow()
                    .state
                    .provider_hint
                    .as_deref()
                    .is_some_and(|h| h.contains("Wait for the CUDA Runtime Pack")),
                "incremental Installing tick ({expected_pct}%) must preserve provider_hint"
            );
            assert!(get_window_text(controls.cuda_hint).contains("Wait for the CUDA Runtime Pack"));
            assert!(
                get_window_text(controls.cuda_pack_status).contains(&format!("{expected_pct}%"))
            );
            // SAFETY: Valid Win32 combobox and progress bar handles owned by `window`.
            unsafe {
                assert_eq!(
                    SendMessageW(controls.ep_combo, CB_GETITEMDATA, Some(WPARAM(0)), None).0,
                    SENTINEL_DATA,
                    "incremental Installing tick must NOT reset ep_combo (would collapse open dropdown)"
                );
                assert_eq!(
                    SendMessageW(controls.cuda_progress, PBM_GETPOS, None, None).0,
                    expected_pct
                );
            }
        }

        // 3. Transitioning Installing -> Ready clears `provider_hint` AND repopulates `ep_combo`.
        window.update_hardware_status(nvidia_probe(
            true,
            CudaRuntimeState::Ready {
                version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
                installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
            },
        ));
        assert!(window.context.borrow().state.provider_hint.is_none());
        // SAFETY: Valid Win32 combobox handle owned by `window`.
        unsafe {
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETITEMDATA, Some(WPARAM(0)), None).0,
                0,
                "Installing -> Ready transition must repopulate ep_combo with updated Ready labels"
            );
        }

        // 4. External `update_config` changing `execution_provider` updates `ep_combo` selection
        //    cleanly through `refresh_hardware_ui`.
        window.update_config(&AppConfig {
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        });
        // SAFETY: Valid Win32 combobox handle owned by `window`.
        unsafe {
            assert_eq!(
                SendMessageW(controls.ep_combo, CB_GETCURSEL, None, None).0,
                1
            );
        }
    }
}
