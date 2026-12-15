//! Native Win32 3-tab Settings dialog (`General`, `Models`, `Audio & Subtitles`) and
//! pure-Rust, unit-testable [`SettingsFormState`] + [`SettingsValidation`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::os::windows::ffi::OsStrExt;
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
use audex_core::ports::TrayState;
use crossbeam_channel::Sender;
use tracing::warn;
use windows::Win32::Foundation::{
    COLORREF, ERROR_CANCELLED, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    COLOR_BTNFACE, CreateFontW, CreateSolidBrush, FONT_CHARSET, FONT_CLIP_PRECISION,
    FONT_OUTPUT_PRECISION, FONT_QUALITY, FW_NORMAL, GetSysColorBrush, HBRUSH, HDC, InvalidateRect,
    OPAQUE, SetBkColor, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree};
use windows::Win32::UI::Controls::{
    ICC_BAR_CLASSES, ICC_PROGRESS_CLASS, ICC_STANDARD_CLASSES, ICC_TAB_CLASSES,
    INITCOMMONCONTROLSEX, InitCommonControlsEx, NMHDR, PBM_SETPOS, PBM_SETRANGE, PROGRESS_CLASSW,
    TBM_SETPOS, TBM_SETRANGE, TCIF_TEXT, TCITEMW, TCM_GETCURSEL, TCM_INSERTITEMW, TCN_SELCHANGE,
    TRACKBAR_CLASSW, WC_TABCONTROLW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, GetFocus, SetFocus};
use windows::Win32::UI::Shell::{
    FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog,
    SIGDN_FILESYSPATH, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_AUTORADIOBUTTON, BS_DEFPUSHBUTTON,
    BS_PUSHBUTTON, CB_ADDSTRING, CB_GETCURSEL, CB_SETCURSEL, CBN_SELCHANGE, CBS_DROPDOWNLIST,
    CreateWindowExW, DefWindowProcW, EN_CHANGE, ES_AUTOHSCROLL, GetSystemMetrics, HMENU, ICON_BIG,
    ICON_SMALL, IDC_ARROW, IDCANCEL, IsIconic, IsWindowVisible, LB_ADDSTRING, LB_GETCURSEL,
    LB_RESETCONTENT, LB_SETCURSEL, LB_SETHORIZONTALEXTENT, LBN_SELCHANGE, LBS_NOTIFY, LoadCursorW,
    SM_CXICON, SM_CXSMICON, SW_HIDE, SW_RESTORE, SW_SHOW, SW_SHOWNORMAL, SYSTEM_METRICS_INDEX,
    SendMessageW, SetForegroundWindow, ShowWindow, WINDOW_EX_STYLE, WINDOW_STYLE, WM_CLOSE,
    WM_COMMAND, WM_CTLCOLORSTATIC, WM_HSCROLL, WM_NCDESTROY, WM_NOTIFY, WM_SETFONT, WM_SETICON,
    WM_USER, WS_BORDER, WS_CAPTION, WS_CHILD, WS_EX_CLIENTEDGE, WS_GROUP, WS_HSCROLL,
    WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
};
use windows::core::{PCWSTR, PWSTR, w};

use crate::UiEvent;
use crate::tray::create_tray_hicon_sized;
use crate::win_util::{
    OwnedBrush, OwnedFont, OwnedIcon, PendingWindowGuard, UiError, attach_window_context,
    clone_window_context, current_hinstance, detach_userdata_and_destroy, get_window_text,
    primary_work_area, reclaim_window_context, register_window_class_once, set_window_text,
    to_wide_null, win_err,
};

const SETTINGS_CLASS_NAME: &str = "AudexSettingsWindowClass";
const SETTINGS_WIDTH: i32 = 760;
const SETTINGS_HEIGHT: i32 = 760;
const MODEL_LIST_HORIZONTAL_EXTENT_PX: usize = 1200;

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

const IDC_AUDIO_RECOVERY_STATUS: isize = 2201;
const IDC_ME_LEVEL_LABEL: isize = 2202;
const IDC_ME_LEVEL_BAR: isize = 2203;
const IDC_REMOTE_LEVEL_LABEL: isize = 2204;
const IDC_REMOTE_LEVEL_BAR: isize = 2205;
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
    pub me_device_name: String,
    pub me_dbfs: f32,
    pub remote_device_name: String,
    pub remote_dbfs: f32,
    pub recovery_status: String,
}

impl Default for AudioLevelsSnapshot {
    fn default() -> Self {
        Self {
            me_device_name: "Default Microphone".to_owned(),
            me_dbfs: -60.0,
            remote_device_name: "Default System Playback [Loopback]".to_owned(),
            remote_dbfs: -60.0,
            recovery_status: "Hot-plug & Sleep/Wake Recovery Active".to_owned(),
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
            "{} | {} | {} | {} | {:.1} MB | {} | [{}]",
            self.display_name,
            self.vram_label,
            self.speed_label,
            self.languages,
            self.disk_size_mb,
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
                Some("Subtitle font size must be between 14 and 32 pt.".to_owned());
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
            execution_provider: self.execution_provider,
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

    /// Builds view rows for all 10 pinned catalog entries (`Silero VAD`, 7 ASR profiles, 2 add-ons).
    pub fn catalog_rows(&self) -> Vec<CatalogRowView> {
        default_catalog()
            .iter()
            .map(|spec| self.build_catalog_row(spec))
            .collect()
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
        let is_error = matches!(status, ModelInstallStatus::Error(_));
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

    /// Returns all installed non-VAD catalog entries (ASR profiles and optional add-on packs)
    /// for the **Installed Models** list. `Silero VAD v6.3` is strictly excluded.
    pub fn installed_model_rows(&self) -> Vec<CatalogRowView> {
        default_catalog()
            .iter()
            .filter(|spec| spec.kind != ModelKind::Vad && spec.id != SILERO_VAD_PROFILE_ID)
            .map(|spec| self.build_catalog_row(spec))
            .filter(|row| matches!(row.status, ModelInstallStatus::Installed))
            .collect()
    }

    /// Returns all not-yet-installed non-VAD catalog entries (ASR profiles and optional add-on
    /// packs in `NotInstalled`, `Downloading`, or `Error` state) for the **Available Models
    /// Catalog** list. `Silero VAD v6.3` is strictly excluded.
    pub fn available_model_rows(&self) -> Vec<CatalogRowView> {
        default_catalog()
            .iter()
            .filter(|spec| spec.kind != ModelKind::Vad && spec.id != SILERO_VAD_PROFILE_ID)
            .map(|spec| self.build_catalog_row(spec))
            .filter(|row| !matches!(row.status, ModelInstallStatus::Installed))
            .collect()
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
        if row.kind == ModelKind::Asr
            && !row.is_active
            && matches!(row.status, ModelInstallStatus::Installed)
        {
            Some(row.id)
        } else {
            None
        }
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
            self.catalog_rows()
                .into_iter()
                .find_map(|r| match r.status {
                    ModelInstallStatus::Downloading {
                        bytes_downloaded,
                        total_bytes,
                    } => Some((
                        r.display_name,
                        progress_percent(bytes_downloaded, total_bytes),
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
            can_set_active: self.selected_activatable_asr_profile().is_some(),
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

fn has_embedded_nul(path: &Path) -> bool {
    path.as_os_str().encode_wide().any(|unit| unit == 0)
}

fn has_disallowed_shell_prefix(path: &Path) -> bool {
    let has_disallowed_prefix = path.components().any(|component| {
        matches!(
            component,
            Component::Prefix(prefix)
                if matches!(
                    prefix.kind(),
                    Prefix::UNC(_, _)
                        | Prefix::VerbatimUNC(_, _)
                        | Prefix::DeviceNS(_)
                        | Prefix::Verbatim(_)
                        | Prefix::VerbatimDisk(_)
                )
        )
    });
    if has_disallowed_prefix {
        return true;
    }
    path.to_str()
        .is_some_and(|raw| raw.trim().is_empty() || raw.starts_with(r"\\") || raw.starts_with("//"))
}

fn validate_local_explorer_folder(path: &Path) -> Result<PathBuf, UiError> {
    if path.as_os_str().is_empty() {
        return Err(UiError::InvalidPath("folder path is empty".to_owned()));
    }
    if has_embedded_nul(path) {
        return Err(UiError::InvalidPath(
            "folder path cannot contain embedded NUL characters".to_owned(),
        ));
    }
    if has_disallowed_shell_prefix(path) {
        return Err(UiError::InvalidPath(
            "folder path must be a local path without UNC or device prefixes".to_owned(),
        ));
    }

    let canonical = fs::canonicalize(path).map_err(|err| {
        UiError::InvalidPath(format!(
            "could not resolve folder '{}': {err}",
            path.display()
        ))
    })?;
    if has_embedded_nul(&canonical) {
        return Err(UiError::InvalidPath(
            "resolved folder path contains NUL characters".to_owned(),
        ));
    }

    let mut has_local_disk = false;
    for component in canonical.components() {
        if let Component::Prefix(prefix) = component {
            match prefix.kind() {
                Prefix::Disk(_) | Prefix::VerbatimDisk(_) => has_local_disk = true,
                Prefix::UNC(_, _)
                | Prefix::VerbatimUNC(_, _)
                | Prefix::DeviceNS(_)
                | Prefix::Verbatim(_) => {
                    return Err(UiError::InvalidPath(
                        "resolved folder cannot target a UNC share or device path".to_owned(),
                    ));
                }
            }
        }
    }
    if !has_local_disk {
        return Err(UiError::InvalidPath(
            "resolved folder must reside on a local drive".to_owned(),
        ));
    }

    let metadata = fs::metadata(&canonical).map_err(|err| {
        UiError::InvalidPath(format!(
            "could not inspect folder '{}': {err}",
            canonical.display()
        ))
    })?;
    if !metadata.is_dir() {
        return Err(UiError::InvalidPath(format!(
            "'{}' is not a directory",
            canonical.display()
        )));
    }

    // Strip the `\\?\` verbatim disk prefix so Windows Explorer opens the folder cleanly.
    let explorer_path = canonical
        .to_str()
        .and_then(|s| s.strip_prefix(r"\\?\"))
        .map_or_else(|| canonical.clone(), PathBuf::from);
    Ok(explorer_path)
}

/// Validates and opens a local directory in Windows Explorer via `ShellExecuteW` using the
/// explicit `"explore"` verb (rejecting NUL bytes, UNC/device paths, and non-directories).
pub fn open_folder_in_explorer(path: &Path) -> Result<(), UiError> {
    let safe_dir = validate_local_explorer_folder(path)?;
    let target: Vec<u16> = safe_dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: Verb `w!("explore")` and `target` are null-terminated UTF-16 strings referencing a
    // verified local directory; `ShellExecuteW` returns an `HINSTANCE` value `> 32` on success.
    let result = unsafe {
        ShellExecuteW(
            None,
            w!("explore"),
            PCWSTR(target.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        )
    };
    if (result.0 as usize) <= 32 {
        return Err(UiError::Windows {
            context: "ShellExecuteW(explore)",
            source: windows::core::Error::from_thread(),
        });
    }
    Ok(())
}

struct SettingsControls {
    tab: HWND,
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
    ep_combo: HWND,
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
    me_level_label: HWND,
    me_level_bar: HWND,
    remote_level_label: HWND,
    remote_level_bar: HWND,
    enable_diarization: HWND,
    enable_overlap: HWND,
    font_slider: HWND,
    font_value_label: HWND,
    footer_status: HWND,
    save_btn: HWND,
}

struct SettingsWindowContext {
    state: SettingsFormState,
    controls: Rc<SettingsControls>,
    event_tx: Sender<UiEvent>,
    _font: OwnedFont,
    _icon_big: OwnedIcon,
    _icon_small: OwnedIcon,
    error_bg_brush: OwnedBrush,
    suppress_change_events: bool,
    is_valid: bool,
    vad_is_error: bool,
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

        let (x, y) = centered_window_origin(SETTINGS_WIDTH, SETTINGS_HEIGHT);
        let class_wide = to_wide_null(SETTINGS_CLASS_NAME);
        let title_wide = to_wide_null("Audex Settings");
        let style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;

        // SAFETY: Class is registered above and UTF-16 strings are null-terminated.
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                PCWSTR(class_wide.as_ptr()),
                PCWSTR(title_wide.as_ptr()),
                style,
                x,
                y,
                SETTINGS_WIDTH,
                SETTINGS_HEIGHT,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(win_err("CreateWindowExW(AudexSettingsWindowClass)"))?;

        let mut guard = PendingWindowGuard::new(hwnd);

        let font = create_ui_font();
        let icon_big = OwnedIcon::from_raw(create_tray_hicon_sized(
            TrayState::Monitoring,
            system_icon_size(SM_CXICON, 32),
        )?);
        let icon_small = OwnedIcon::from_raw(create_tray_hicon_sized(
            TrayState::Monitoring,
            system_icon_size(SM_CXSMICON, 16),
        )?);
        let icon_big_handle = icon_big.handle();
        let icon_small_handle = icon_small.handle();
        // Soft red background `#fee2e2` (`COLORREF` is `0x00BBGGRR`).
        // SAFETY: `CreateSolidBrush` creates a GDI brush owned by `OwnedBrush`.
        let error_bg_brush = OwnedBrush(unsafe { CreateSolidBrush(COLORREF(0x00E2_E2FE)) });

        let state = SettingsFormState::from_config(initial_config, default_output_dir);
        let is_valid = state.can_save();
        let vad_is_error = state.vad_row_view().is_error;
        let controls = Rc::new(build_settings_controls(hwnd, hinstance, font.0, &state)?);

        let context = Rc::new(RefCell::new(SettingsWindowContext {
            state,
            controls: Rc::clone(&controls),
            event_tx,
            _font: font,
            _icon_big: icon_big,
            _icon_small: icon_small,
            error_bg_brush,
            suppress_change_events: false,
            is_valid,
            vad_is_error,
        }));

        let hwnd = guard.disarm();
        attach_window_context(hwnd, &context);

        // SAFETY: `hwnd` is a valid top-level window on the UI thread, and both `HICON` handles
        // are owned by `SettingsWindowContext` for the entire lifetime of `hwnd` (destroyed only
        // after `DestroyWindow` completes in `Drop`).
        unsafe {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_BIG as usize)),
                Some(LPARAM(icon_big_handle.0 as isize)),
            );
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_SMALL as usize)),
                Some(LPARAM(icon_small_handle.0 as isize)),
            );
        }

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
        let should_refresh_audio =
            self.context.borrow().state.active_tab == SettingsTab::AudioSubtitles;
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
        if should_refresh_audio {
            refresh_audio_meters_from_ctx(&self.context);
        }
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
    /// list-box rebuilds when the displayed integer percentage has not changed.
    pub fn update_download_progress(
        &mut self,
        profile_id: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) {
        let changed = {
            let mut ctx = self.context.borrow_mut();
            let changed =
                ctx.state
                    .set_download_progress(profile_id, bytes_downloaded, total_bytes);
            if changed {
                ctx.state.reconcile_model_selections();
            }
            changed
        };
        if changed {
            refresh_models_list_and_selection(&self.context);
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

fn system_icon_size(metric: SYSTEM_METRICS_INDEX, fallback: u32) -> u32 {
    // SAFETY: `GetSystemMetrics` is a pure read-only Win32 query for system icon dimensions.
    let raw = unsafe { GetSystemMetrics(metric) };
    u32::try_from(raw)
        .ok()
        .filter(|&px| px > 0)
        .unwrap_or(fallback)
        .clamp(16, 256)
}

fn create_ui_font() -> OwnedFont {
    let face = to_wide_null("Segoe UI");
    // SAFETY: `CreateFontW` creates a standard logical font; `OwnedFont` calls `DeleteObject` on drop.
    let font = unsafe {
        CreateFontW(
            -15,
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

fn centered_window_origin(width: i32, height: i32) -> (i32, i32) {
    let Ok(rect) = primary_work_area() else {
        return (120, 80);
    };
    let x = rect.left + ((rect.right - rect.left - width) / 2).max(20);
    let y = rect.top + ((rect.bottom - rect.top - height) / 2).max(20);
    (x, y)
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
            WS_CHILD | WS_VISIBLE | spec.style,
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
}

impl ControlFactory {
    fn child(
        &self,
        class: PCWSTR,
        text: &str,
        style: WINDOW_STYLE,
        ex_style: WINDOW_EX_STYLE,
        bounds: [i32; 4],
        id: isize,
    ) -> Result<HWND, UiError> {
        create_child(
            self.parent,
            self.hinstance,
            self.font,
            &ChildSpec {
                class,
                text,
                style,
                ex_style,
                x: bounds[0],
                y: bounds[1],
                w: bounds[2],
                h: bounds[3],
                id,
            },
        )
    }

    fn label(&self, text: &str, bounds: [i32; 4], id: isize) -> Result<HWND, UiError> {
        self.child(
            w!("STATIC"),
            text,
            WINDOW_STYLE(0),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
        )
    }

    fn button(&self, text: &str, bounds: [i32; 4], id: isize, style: u32) -> Result<HWND, UiError> {
        self.child(
            w!("BUTTON"),
            text,
            WS_TABSTOP | WINDOW_STYLE(style),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
        )
    }

    fn edit(
        &self,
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

    fn progress(&self, bounds: [i32; 4], id: isize) -> Result<HWND, UiError> {
        let bar = self.child(
            PROGRESS_CLASSW,
            "",
            WINDOW_STYLE(0),
            WINDOW_EX_STYLE(0),
            bounds,
            id,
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
    state: &SettingsFormState,
) -> Result<SettingsControls, UiError> {
    let f = ControlFactory {
        parent,
        hinstance,
        font,
    };
    let tab = f.child(
        WC_TABCONTROLW,
        "",
        WS_TABSTOP,
        WINDOW_EX_STYLE(0),
        [16, 12, 712, 628],
        IDC_TAB_CONTROL,
    )?;
    insert_tab_item(tab, 0, "General");
    insert_tab_item(tab, 1, "Models");
    insert_tab_item(tab, 2, "Audio & Subtitles");

    let general = build_general_tab(&f)?;
    let models = build_models_tab(&f, state)?;
    let audio = build_audio_tab(&f)?;

    let footer_status = f.label("Settings valid", [18, 658, 504, 24], IDC_FOOTER_STATUS)?;
    let save_btn = f.button(
        "Save",
        [540, 654, 90, 32],
        IDC_SAVE_BTN,
        u32::try_from(BS_DEFPUSHBUTTON).unwrap_or(1),
    )?;
    let _close_btn = f.button(
        "Close",
        [638, 654, 90, 32],
        IDC_CLOSE_BTN,
        u32::try_from(BS_PUSHBUTTON).unwrap_or(0),
    )?;

    Ok(SettingsControls {
        tab,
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
        ep_combo: models.ep_combo,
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
        me_level_label: audio.me_label,
        me_level_bar: audio.me_bar,
        remote_level_label: audio.remote_label,
        remote_level_bar: audio.remote_bar,
        enable_diarization: audio.enable_diarization,
        enable_overlap: audio.enable_overlap,
        font_slider: audio.font_slider,
        font_value_label: audio.font_value_label,
        footer_status,
        save_btn,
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

fn build_general_tab(f: &ControlFactory) -> Result<GeneralTabHandles, UiError> {
    let push = u32::try_from(BS_PUSHBUTTON).unwrap_or(0);
    let radio = u32::try_from(BS_AUTORADIOBUTTON).unwrap_or(9);
    let check = u32::try_from(BS_AUTOCHECKBOX).unwrap_or(3);
    let auto_hscroll = u32::try_from(ES_AUTOHSCROLL).unwrap_or(0);

    let lbl_out = f.label(
        "Transcript Output Folder (plain-text YYYYMMDDHHMM <summary>.txt; zero raw audio saved):",
        [36, 56, 668, 22],
        0,
    )?;
    let output_dir_edit = f.edit("", auto_hscroll, [36, 82, 468, 28], IDC_OUTPUT_DIR_EDIT)?;
    let browse_btn = f.button("Browse...", [514, 82, 86, 28], IDC_BROWSE_BTN, push)?;
    let open_folder_btn = f.button("Open Folder", [608, 82, 96, 28], IDC_OPEN_FOLDER_BTN, push)?;
    // Intentionally excluded from `GeneralTabHandles::all` so `switch_visible_tab` never shows an
    // empty pink banner; visibility is controlled exclusively by `refresh_validation_ui`.
    let error_banner = f.label("", [36, 118, 668, 36], IDC_ERROR_BANNER)?;
    // SAFETY: Start hidden until an actual validation or folder-picker error is present.
    let _ = unsafe { ShowWindow(error_banner, SW_HIDE) };

    let lbl_mode = f.label("Listening Mode", [36, 168, 300, 22], 0)?;
    let mode_auto = f.button(
        "Auto-listen (Voice-activated — CPU Silero VAD, 0 MB idle VRAM)",
        [36, 196, 640, 24],
        IDC_MODE_AUTO,
        radio | WS_GROUP.0,
    )?;
    let mode_always_on = f.button(
        "Always-on (Keep transcription worker active while listening is enabled)",
        [36, 226, 640, 24],
        IDC_MODE_ALWAYS_ON,
        radio,
    )?;

    let lbl_startup = f.label("Startup & Resource Management", [36, 274, 400, 22], 0)?;
    let launch_at_signin = f.button(
        "Launch Audex at Windows sign-in (HKCU Run, current user only)",
        [36, 304, 640, 24],
        IDC_LAUNCH_AT_SIGNIN,
        check,
    )?;
    let lbl_silence = f.label(
        "End session after continuous silence (seconds, 10-300):",
        [36, 348, 460, 24],
        0,
    )?;
    let silence_timeout_edit = f.edit("30", 0, [560, 344, 100, 26], IDC_SILENCE_TIMEOUT_EDIT)?;
    let lbl_idle = f.label(
        "Release worker & VRAM after idle timeout (seconds, 15-600):",
        [36, 390, 460, 24],
        0,
    )?;
    let worker_idle_edit = f.edit("60", 0, [560, 386, 100, 26], IDC_WORKER_IDLE_EDIT)?;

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
    ep_combo: HWND,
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

fn create_model_listbox(f: &ControlFactory, bounds: [i32; 4], id: isize) -> Result<HWND, UiError> {
    let list = f.child(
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
    )?;
    // SAFETY: `list` is a valid `LISTBOX`; setting horizontal extent enables scrolling for long rows.
    unsafe {
        SendMessageW(
            list,
            LB_SETHORIZONTALEXTENT,
            Some(WPARAM(MODEL_LIST_HORIZONTAL_EXTENT_PX)),
            None,
        );
    }
    Ok(list)
}

fn build_models_tab(
    f: &ControlFactory,
    state: &SettingsFormState,
) -> Result<ModelsTabHandles, UiError> {
    let push = u32::try_from(BS_PUSHBUTTON).unwrap_or(0);
    let lbl_ep = f.label(
        "Execution Provider (INT8 runs on CPU; DirectML/CUDA accelerate FP32/FP16):",
        [36, 52, 460, 22],
        0,
    )?;
    let ep_combo = f.child(
        w!("COMBOBOX"),
        "",
        WS_TABSTOP | WS_VSCROLL | WINDOW_STYLE(u32::try_from(CBS_DROPDOWNLIST).unwrap_or(3)),
        WINDOW_EX_STYLE(0),
        [504, 48, 200, 160],
        IDC_EP_COMBO,
    )?;
    for label in ["Auto (DirectML + CPU)", "DirectML", "CUDA (Opt-in)", "CPU"] {
        let wide = to_wide_null(label);
        // SAFETY: `ep_combo` is a valid Win32 `COMBOBOX` and `wide` is null-terminated UTF-16.
        unsafe {
            SendMessageW(
                ep_combo,
                CB_ADDSTRING,
                None,
                Some(LPARAM(wide.as_ptr() as isize)),
            );
        }
    }

    let vad_row = state.vad_row_view();
    let vad_status = f.label(&vad_row.full_text, [36, 84, 586, 22], IDC_VAD_STATUS)?;
    let vad_retry_btn = f.button("Retry", [630, 80, 74, 26], IDC_VAD_RETRY, push)?;

    let lbl_installed = f.label(
        "Installed Models (Set Active for ASR \u{00b7} Add-ons are Auto-used):",
        [36, 114, 668, 20],
        0,
    )?;
    let installed_model_list =
        create_model_listbox(f, [36, 136, 668, 124], IDC_INSTALLED_MODEL_LIST)?;

    let set_active_btn = f.button("Set Active", [36, 268, 96, 28], IDC_MODEL_SET_ACTIVE, push)?;
    let delete_btn = f.button("Delete", [140, 268, 84, 28], IDC_MODEL_DELETE, push)?;
    let import_btn = f.button(
        "Import Offline Folder...",
        [416, 268, 174, 28],
        IDC_IMPORT_OFFLINE,
        push,
    )?;
    let rebuild_btn = f.button(
        "Rebuild Cache",
        [598, 268, 106, 28],
        IDC_REBUILD_CACHE,
        push,
    )?;

    let lbl_available = f.label(
        "Available Models Catalog (Explicit User Download Only):",
        [36, 308, 668, 20],
        0,
    )?;
    let available_model_list =
        create_model_listbox(f, [36, 330, 668, 144], IDC_AVAILABLE_MODEL_LIST)?;

    let download_btn = f.button("Download", [36, 482, 96, 28], IDC_MODEL_DOWNLOAD, push)?;
    let cancel_btn = f.button("Cancel", [140, 482, 84, 28], IDC_MODEL_CANCEL, push)?;
    let download_progress = f.progress([236, 486, 468, 20], IDC_DOWNLOAD_PROGRESS)?;
    let download_status = f.label(
        IDLE_DOWNLOAD_STATUS,
        [36, 516, 668, 34],
        IDC_DOWNLOAD_STATUS,
    )?;
    let attributions_label = f.label(
        &format!("License Attributions: {}", state.attributions_summary()),
        [36, 554, 668, 76],
        IDC_ATTRIBUTIONS_LABEL,
    )?;

    Ok(ModelsTabHandles {
        all: vec![
            lbl_ep,
            ep_combo,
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
        ],
        ep_combo,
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
    me_label: HWND,
    me_bar: HWND,
    remote_label: HWND,
    remote_bar: HWND,
    enable_diarization: HWND,
    enable_overlap: HWND,
    font_slider: HWND,
    font_value_label: HWND,
}

fn build_audio_tab(f: &ControlFactory) -> Result<AudioTabHandles, UiError> {
    let check = u32::try_from(BS_AUTOCHECKBOX).unwrap_or(3);
    let lbl_capture = f.label("Live Dual-Source WASAPI Capture", [36, 56, 320, 22], 0)?;
    let recovery_status = f.label(
        "Hot-plug & Sleep/Wake Recovery Active",
        [380, 56, 324, 22],
        IDC_AUDIO_RECOVERY_STATUS,
    )?;
    let me_label = f.label(
        "Microphone (Me) — -60 dBFS",
        [36, 90, 668, 22],
        IDC_ME_LEVEL_LABEL,
    )?;
    let me_bar = f.progress([36, 116, 668, 20], IDC_ME_LEVEL_BAR)?;
    let remote_label = f.label(
        "System Playback (Remote) [Loopback] — -60 dBFS",
        [36, 150, 668, 22],
        IDC_REMOTE_LEVEL_LABEL,
    )?;
    let remote_bar = f.progress([36, 176, 668, 20], IDC_REMOTE_LEVEL_BAR)?;

    let lbl_remote = f.label("Remote Multi-Speaker Handling", [36, 224, 400, 22], 0)?;
    let enable_diarization = f.button(
        "Enable remote speaker diarization (Remote 1 / Remote 2, CPU 0 MB VRAM)",
        [36, 254, 668, 24],
        IDC_ENABLE_DIARIZATION,
        check,
    )?;
    let enable_overlap = f.button(
        "Enable on-demand 2-speaker overlap separation (Conv-TasNet; degrades to [Overlap])",
        [36, 286, 668, 24],
        IDC_ENABLE_OVERLAP,
        check,
    )?;

    let lbl_overlay = f.label(
        "Floating Subtitle Overlay — Font Size (14-32 pt, HiDPI + CJK fallback):",
        [36, 344, 540, 22],
        0,
    )?;
    let font_slider = f.child(
        TRACKBAR_CLASSW,
        "",
        WS_TABSTOP,
        WINDOW_EX_STYLE(0),
        [36, 374, 560, 34],
        IDC_FONT_SLIDER,
    )?;
    let font_range = (isize::from(MAX_SUBTITLE_FONT_SIZE.cast_signed()) << 16)
        | isize::from(MIN_SUBTITLE_FONT_SIZE.cast_signed());
    // SAFETY: `font_slider` is a valid `TRACKBAR_CLASSW` control; range is `14..=32`.
    unsafe {
        SendMessageW(
            font_slider,
            TBM_SETRANGE,
            Some(WPARAM(1)),
            Some(LPARAM(font_range)),
        );
    }
    let font_value_label = f.label("18 pt", [612, 380, 90, 24], IDC_FONT_VALUE_LABEL)?;

    Ok(AudioTabHandles {
        all: vec![
            lbl_capture,
            recovery_status,
            me_label,
            me_bar,
            remote_label,
            remote_bar,
            lbl_remote,
            enable_diarization,
            enable_overlap,
            lbl_overlay,
            font_slider,
            font_value_label,
        ],
        recovery_status,
        me_label,
        me_bar,
        remote_label,
        remote_bar,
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
            s.execution_provider,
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
        execution_provider,
        subtitle_font_size,
        attributions,
    ) = snapshot;

    set_window_text(c.output_dir_edit, &output_dir_text);
    set_window_text(c.silence_timeout_edit, &silence_text);
    set_window_text(c.worker_idle_edit, &idle_text);

    // SAFETY: Radio, checkbox, combo, and trackbar handles are valid child controls; no `RefCell`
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
        let ep_idx = match execution_provider {
            ExecutionProvider::Auto => 0,
            ExecutionProvider::DirectMl => 1,
            ExecutionProvider::Cuda => 2,
            ExecutionProvider::Cpu => 3,
        };
        SendMessageW(c.ep_combo, CB_SETCURSEL, Some(WPARAM(ep_idx)), None);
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
            &format!("{listening_label} · {profile_name}"),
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
    unsafe {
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
        }
    }
}

fn refresh_models_list_and_selection(ctx_rc: &Rc<RefCell<SettingsWindowContext>>) {
    let snapshot = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            return;
        };
        let installed_rows = ctx.state.installed_model_rows();
        let installed_lines: Vec<String> = installed_rows
            .iter()
            .map(CatalogRowView::format_list_line)
            .collect();
        let installed_sel = resolve_selection_index(
            &installed_rows,
            ctx.state.selected_installed_profile_id.as_deref(),
        );

        let available_rows = ctx.state.available_model_rows();
        let available_lines: Vec<String> = available_rows
            .iter()
            .map(CatalogRowView::format_list_line)
            .collect();
        let available_sel = resolve_selection_index(
            &available_rows,
            ctx.state.selected_available_profile_id.as_deref(),
        );

        (
            Rc::clone(&ctx.controls),
            installed_lines,
            installed_sel,
            available_lines,
            available_sel,
        )
    };

    let (controls, installed_lines, installed_sel, available_lines, available_sel) = snapshot;
    populate_model_listbox(
        controls.installed_model_list,
        &installed_lines,
        installed_sel,
        EMPTY_INSTALLED_MODELS_PLACEHOLDER,
    );
    populate_model_listbox(
        controls.available_model_list,
        &available_lines,
        available_sel,
        EMPTY_AVAILABLE_MODELS_PLACEHOLDER,
    );

    refresh_models_selection_ui(ctx_rc);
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
        let Ok(mut ctx) = ctx_rc.try_borrow_mut() else {
            return;
        };
        let view = ctx.state.models_selection_view();
        ctx.vad_is_error = view.vad_row.is_error;
        (Rc::clone(&ctx.controls), view)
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
        controls.me_level_label,
        &format!(
            "Microphone (Me) — {} ({:.0} dBFS)",
            levels.me_device_name, levels.me_dbfs
        ),
    );
    set_window_text(
        controls.remote_level_label,
        &format!(
            "System Playback (Remote) — {} ({:.0} dBFS)",
            levels.remote_device_name, levels.remote_dbfs
        ),
    );
    let me_pct = usize::try_from(dbfs_to_meter_percent(levels.me_dbfs)).unwrap_or(0);
    let remote_pct = usize::try_from(dbfs_to_meter_percent(levels.remote_dbfs)).unwrap_or(0);
    // SAFETY: Both handles are valid `PROGRESS_CLASSW` controls.
    unsafe {
        SendMessageW(
            controls.me_level_bar,
            PBM_SETPOS,
            Some(WPARAM(me_pct)),
            None,
        );
        SendMessageW(
            controls.remote_level_bar,
            PBM_SETPOS,
            Some(WPARAM(remote_pct)),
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
        if is_installed_list {
            let empty = ctx.state.installed_model_rows().is_empty();
            if empty {
                ctx.state.selected_installed_profile_id = None;
            } else if let Ok(u) = usize::try_from(idx) {
                ctx.state.select_installed_index(u);
            }
            empty
        } else {
            let empty = ctx.state.available_model_rows().is_empty();
            if empty {
                ctx.state.selected_available_profile_id = None;
            } else if let Ok(u) = usize::try_from(idx) {
                ctx.state.select_available_index(u);
            }
            empty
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

fn handle_models_command(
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
            if let Ok(mut ctx) = ctx_rc.try_borrow_mut() {
                ctx.state.execution_provider = match idx {
                    1 => ExecutionProvider::DirectMl,
                    2 => ExecutionProvider::Cuda,
                    3 => ExecutionProvider::Cpu,
                    _ => ExecutionProvider::Auto,
                };
            }
        }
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
        WM_NOTIFY => {
            let hdr_ptr = lparam.0 as *const NMHDR;
            if !hdr_ptr.is_null() {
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
                    refresh_validation_ui(&ctx_rc);
                    if new_tab == SettingsTab::AudioSubtitles {
                        refresh_audio_meters_from_ctx(&ctx_rc);
                    }
                    return LRESULT(0);
                }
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
                    ctx.is_valid,
                    ctx.vad_is_error,
                    ctx.error_bg_brush.0,
                )
            });
            if let Some((
                error_banner,
                footer_status,
                vad_status,
                is_valid,
                vad_is_error,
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
                if (ctrl == footer_status && !is_valid) || (ctrl == vad_status && vad_is_error) {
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
        form.subtitle_font_size = 12;
        form.session_silence_timeout_text = "5".to_owned();
        form.worker_idle_timeout_text = "900".to_owned();
        form.active_model_profile = "not-a-profile".to_owned();

        let v = form.validate();
        assert!(!v.can_save());
        assert_eq!(
            v.subtitle_font_size_error.as_deref(),
            Some("Subtitle font size must be between 14 and 32 pt.")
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
    fn catalog_rows_cover_all_ten_entries_with_required_attributions() {
        let mut form = SettingsFormState::from_config(&AppConfig::default(), default_docs());
        assert!(form.set_download_progress("sense-voice-cjk-en", 96, 229));
        // Same integer percentage (41%) must report unchanged to avoid redundant listbox rebuilds.
        assert!(!form.set_download_progress("sense-voice-cjk-en", 96, 229));
        let rows = form.catalog_rows();
        assert_eq!(rows.len(), 10);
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
        form.audio_levels.me_dbfs = -18.0;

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
        assert!((form.audio_levels.me_dbfs - (-18.0)).abs() < f32::EPSILON);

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
                "both lists together must partition all 9 non-VAD catalog entries"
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
            assert_eq!(available.len(), 6);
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
}
