//! Native Win32 3-tab Settings dialog (`General`, `Models`, `Audio & Subtitles`) and
//! pure-Rust, unit-testable [`SettingsFormState`] + [`SettingsValidation`].

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Component, Path, PathBuf};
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
use crossbeam_channel::Sender;
use tracing::warn;
use windows::Win32::Foundation::{
    COLORREF, ERROR_CANCELLED, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    CreateFontW, CreateSolidBrush, FONT_CHARSET, FONT_CLIP_PRECISION, FONT_OUTPUT_PRECISION,
    FONT_QUALITY, FW_NORMAL, HDC, OPAQUE, SetBkColor, SetBkMode, SetTextColor,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance, CoTaskMemFree};
use windows::Win32::UI::Controls::{
    ICC_BAR_CLASSES, ICC_PROGRESS_CLASS, ICC_STANDARD_CLASSES, ICC_TAB_CLASSES,
    INITCOMMONCONTROLSEX, InitCommonControlsEx, NMHDR, PBM_SETPOS, PBM_SETRANGE, PROGRESS_CLASSW,
    TBM_SETPOS, TBM_SETRANGE, TCIF_TEXT, TCITEMW, TCM_GETCURSEL, TCM_INSERTITEMW, TCN_SELCHANGE,
    TRACKBAR_CLASSW, WC_TABCONTROLW,
};
use windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows::Win32::UI::Shell::{
    FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, FileOpenDialog, IFileOpenDialog,
    SIGDN_FILESYSPATH, ShellExecuteW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_AUTORADIOBUTTON, BS_DEFPUSHBUTTON,
    BS_PUSHBUTTON, CB_ADDSTRING, CB_GETCURSEL, CB_SETCURSEL, CBN_SELCHANGE, CBS_DROPDOWNLIST,
    CreateWindowExW, DefWindowProcW, DestroyWindow, EN_CHANGE, ES_AUTOHSCROLL, GWLP_USERDATA,
    GetWindowLongPtrW, HMENU, LB_ADDSTRING, LB_GETCURSEL, LB_RESETCONTENT, LB_SETCURSEL,
    LBN_SELCHANGE, LBS_NOTIFY, SPI_GETWORKAREA, SW_HIDE, SW_SHOW, SW_SHOWNORMAL,
    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SendMessageW, SetForegroundWindow, SetWindowLongPtrW,
    ShowWindow, SystemParametersInfoW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_CLOSE, WM_COMMAND,
    WM_CTLCOLORSTATIC, WM_HSCROLL, WM_NOTIFY, WM_SETFONT, WM_USER, WS_BORDER, WS_CAPTION, WS_CHILD,
    WS_EX_CLIENTEDGE, WS_GROUP, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE,
    WS_VSCROLL,
};
use windows::core::{PCWSTR, PWSTR, w};

use crate::UiEvent;
use crate::win_util::{
    OwnedBrush, OwnedFont, UiError, current_hinstance, get_window_text, register_window_class_once,
    set_window_text, to_wide_null, win_err,
};

const SETTINGS_CLASS_NAME: &str = "AudexSettingsWindowClass";
const SETTINGS_WIDTH: i32 = 760;
const SETTINGS_HEIGHT: i32 = 660;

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
const IDC_MODEL_LIST: isize = 2103;
const IDC_MODEL_SET_ACTIVE: isize = 2104;
const IDC_MODEL_DOWNLOAD: isize = 2105;
const IDC_MODEL_CANCEL: isize = 2106;
const IDC_MODEL_DELETE: isize = 2107;
const IDC_IMPORT_OFFLINE: isize = 2108;
const IDC_REBUILD_CACHE: isize = 2109;
const IDC_DOWNLOAD_PROGRESS: isize = 2110;
const IDC_DOWNLOAD_STATUS: isize = 2111;
const IDC_ATTRIBUTIONS_LABEL: isize = 2112;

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
    /// Formats a compact single-line summary for the Win32 Models list box.
    pub fn format_list_line(&self) -> String {
        let status_tag = if self.is_active {
            "Active".to_owned()
        } else {
            self.status.display_label()
        };
        format!(
            "{} | {} | {} | {} | {:.1} MB | {} | [{}]",
            self.display_name,
            self.vram_label,
            self.speed_label,
            self.languages,
            self.disk_size_mb,
            self.license,
            status_tag
        )
    }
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
    pub selected_catalog_index: usize,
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
            selected_catalog_index: 1, // Default ASR profile row (after Silero VAD).
            active_tab: SettingsTab::General,
        }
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
    pub fn set_download_progress(
        &mut self,
        profile_id: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) {
        self.model_statuses.insert(
            profile_id.to_owned(),
            ModelInstallStatus::Downloading {
                bytes_downloaded,
                total_bytes,
            },
        );
    }

    /// Resolves the currently configured output directory for `Open Folder` actions.
    pub fn resolved_output_dir(&self) -> PathBuf {
        let trimmed = self.output_dir_text.trim();
        if trimmed.is_empty() {
            self.default_output_dir.clone()
        } else {
            PathBuf::from(trimmed)
        }
    }
}

/// Checks whether a candidate output directory string satisfies the same local-only rules as
/// [`AppConfig::validate`].
fn is_safe_local_output_dir(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("\\\\")
        || trimmed.starts_with("//")
        || trimmed.starts_with(r"\\?\")
        || trimmed.starts_with(r"\\.\")
    {
        return false;
    }
    let path = Path::new(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return false;
    }
    let probe = AppConfig {
        output_dir: Some(path.to_path_buf()),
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

/// Opens a local folder in Windows Explorer via `ShellExecuteW`.
pub fn open_folder_in_explorer(path: &Path) -> Result<(), UiError> {
    let verb = to_wide_null("open");
    let target = to_wide_null(&path.to_string_lossy());
    // SAFETY: `verb` and `target` are null-terminated UTF-16 strings; `ShellExecuteW` returns an
    // `HINSTANCE` value `> 32` on success.
    let result = unsafe {
        ShellExecuteW(
            None,
            PCWSTR(verb.as_ptr()),
            PCWSTR(target.as_ptr()),
            PCWSTR::null(),
            PCWSTR::null(),
            SW_SHOWNORMAL,
        )
    };
    if (result.0 as usize) <= 32 {
        return Err(UiError::Windows {
            context: "ShellExecuteW(open)",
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
    model_list: HWND,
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
    controls: SettingsControls,
    event_tx: Sender<UiEvent>,
    _font: OwnedFont,
    error_bg_brush: OwnedBrush,
    suppress_change_events: bool,
}

/// Native Win32 3-tab Settings window (`General`, `Models`, `Audio & Subtitles`).
pub struct Win32SettingsWindow {
    hwnd: HWND,
    context: Box<SettingsWindowContext>,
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

        let font = create_ui_font();
        // Soft red background `#fee2e2` (`COLORREF` is `0x00BBGGRR`).
        // SAFETY: `CreateSolidBrush` creates a GDI brush owned by `OwnedBrush`.
        let error_bg_brush = OwnedBrush(unsafe { CreateSolidBrush(COLORREF(0x00E2_E2FE)) });

        let state = SettingsFormState::from_config(initial_config, default_output_dir);
        let controls = build_settings_controls(hwnd, hinstance, font.0, &state)?;

        let mut context = Box::new(SettingsWindowContext {
            state,
            controls,
            event_tx,
            _font: font,
            error_bg_brush,
            suppress_change_events: false,
        });

        sync_controls_from_state(&mut context);
        switch_visible_tab(&context.controls, context.state.active_tab);

        let ctx_ptr = std::ptr::from_mut(&mut *context) as isize;
        // SAFETY: `hwnd` is owned by `Self`; `Drop` clears `GWLP_USERDATA` and destroys `hwnd`
        // before `context` is dropped.
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr);
        }

        Ok(Self { hwnd, context })
    }

    /// Returns the underlying Win32 `HWND`.
    pub const fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Shows the Settings window and brings it to the foreground.
    pub fn show_and_focus(&self) {
        // SAFETY: `self.hwnd` is a valid top-level window on the UI thread.
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_SHOW);
            let _ = SetForegroundWindow(self.hwnd);
        }
    }

    /// Hides the Settings window without exiting the tray application.
    pub fn hide(&self) {
        // SAFETY: `self.hwnd` is valid.
        let _ = unsafe { ShowWindow(self.hwnd, SW_HIDE) };
    }

    /// Replaces draft form values with an updated persisted [`AppConfig`].
    pub fn update_config(&mut self, config: &AppConfig) {
        let preserved_statuses = self.context.state.model_statuses.clone();
        let preserved_levels = self.context.state.audio_levels.clone();
        let preserved_tab = self.context.state.active_tab;
        let default_dir = self.context.state.default_output_dir.clone();

        let mut next = SettingsFormState::from_config(config, default_dir);
        next.model_statuses = preserved_statuses;
        next.audio_levels = preserved_levels;
        next.active_tab = preserved_tab;
        self.context.state = next;
        sync_controls_from_state(&mut self.context);
    }

    /// Updates live dual-source WASAPI audio meters in the `Audio & Subtitles` tab.
    pub fn update_audio_levels(&mut self, levels: AudioLevelsSnapshot) {
        self.context.state.audio_levels = levels;
        refresh_audio_meters(&self.context.controls, &self.context.state.audio_levels);
    }

    /// Updates installed/downloading/error statuses for catalog models in the `Models` tab.
    pub fn update_model_statuses(&mut self, statuses: HashMap<String, ModelInstallStatus>) {
        self.context.state.model_statuses = statuses;
        refresh_models_tab(&self.context.controls, &self.context.state);
    }

    /// Updates streaming download progress for one profile in the `Models` tab.
    pub fn update_download_progress(
        &mut self,
        profile_id: &str,
        bytes_downloaded: u64,
        total_bytes: u64,
    ) {
        self.context
            .state
            .set_download_progress(profile_id, bytes_downloaded, total_bytes);
        refresh_models_tab(&self.context.controls, &self.context.state);
    }
}

impl Drop for Win32SettingsWindow {
    fn drop(&mut self) {
        if !self.hwnd.is_invalid() {
            // SAFETY: Clear `GWLP_USERDATA` before destroying `hwnd` so no message during destroy
            // can touch `self.context`.
            unsafe {
                SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(self.hwnd);
            }
        }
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
    let mut rect = RECT::default();
    // SAFETY: `SPI_GETWORKAREA` writes the primary work area rectangle.
    let ok = unsafe {
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some((&raw mut rect).cast::<c_void>()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    }
    .is_ok();
    if !ok {
        return (120, 80);
    }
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
        [16, 12, 712, 540],
        IDC_TAB_CONTROL,
    )?;
    insert_tab_item(tab, 0, "General");
    insert_tab_item(tab, 1, "Models");
    insert_tab_item(tab, 2, "Audio & Subtitles");

    let general = build_general_tab(&f)?;
    let models = build_models_tab(&f, state)?;
    let audio = build_audio_tab(&f)?;

    let footer_status = f.label("Settings valid", [18, 572, 490, 24], IDC_FOOTER_STATUS)?;
    let save_btn = f.button(
        "Save",
        [540, 568, 90, 32],
        IDC_SAVE_BTN,
        u32::try_from(BS_DEFPUSHBUTTON).unwrap_or(1),
    )?;
    let _close_btn = f.button(
        "Close",
        [638, 568, 90, 32],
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
        model_list: models.model_list,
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
    let error_banner = f.label("", [36, 118, 668, 36], IDC_ERROR_BANNER)?;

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
            error_banner,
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
    model_list: HWND,
    set_active_btn: HWND,
    download_btn: HWND,
    cancel_btn: HWND,
    delete_btn: HWND,
    download_progress: HWND,
    download_status: HWND,
    attributions_label: HWND,
}

fn build_models_tab(
    f: &ControlFactory,
    state: &SettingsFormState,
) -> Result<ModelsTabHandles, UiError> {
    let push = u32::try_from(BS_PUSHBUTTON).unwrap_or(0);
    let lbl_ep = f.label(
        "Execution Provider (INT8 runs on CPU; DirectML/CUDA accelerate FP32/FP16):",
        [36, 56, 460, 24],
        0,
    )?;
    let ep_combo = f.child(
        w!("COMBOBOX"),
        "",
        WS_TABSTOP | WS_VSCROLL | WINDOW_STYLE(u32::try_from(CBS_DROPDOWNLIST).unwrap_or(3)),
        WINDOW_EX_STYLE(0),
        [504, 52, 200, 160],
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

    let vad_status = f.label(
        "Auto-Listen VAD: Silero VAD v6.3 (MIT · 1.2 MB · CPU)",
        [36, 88, 668, 22],
        IDC_VAD_STATUS,
    )?;
    let lbl_catalog = f.label(
        "Pinned Model Catalog (Explicit User Download or Offline Folder Import Only):",
        [36, 118, 668, 22],
        0,
    )?;
    let model_list = f.child(
        w!("LISTBOX"),
        "",
        WS_TABSTOP | WS_BORDER | WS_VSCROLL | WINDOW_STYLE(u32::try_from(LBS_NOTIFY).unwrap_or(1)),
        WS_EX_CLIENTEDGE,
        [36, 144, 668, 224],
        IDC_MODEL_LIST,
    )?;

    let set_active_btn = f.button("Set Active", [36, 378, 92, 28], IDC_MODEL_SET_ACTIVE, push)?;
    let download_btn = f.button("Download", [136, 378, 92, 28], IDC_MODEL_DOWNLOAD, push)?;
    let cancel_btn = f.button("Cancel", [236, 378, 82, 28], IDC_MODEL_CANCEL, push)?;
    let delete_btn = f.button("Delete", [326, 378, 82, 28], IDC_MODEL_DELETE, push)?;
    let import_btn = f.button(
        "Import Offline Folder...",
        [424, 378, 166, 28],
        IDC_IMPORT_OFFLINE,
        push,
    )?;
    let rebuild_btn = f.button(
        "Rebuild Cache",
        [598, 378, 106, 28],
        IDC_REBUILD_CACHE,
        push,
    )?;

    let download_progress = f.progress([36, 418, 440, 20], IDC_DOWNLOAD_PROGRESS)?;
    let download_status = f.label(
        "Idle — zero automatic network calls",
        [486, 418, 218, 22],
        IDC_DOWNLOAD_STATUS,
    )?;
    let attributions_label = f.label(
        &format!("License Attributions: {}", state.attributions_summary()),
        [36, 452, 668, 84],
        IDC_ATTRIBUTIONS_LABEL,
    )?;

    Ok(ModelsTabHandles {
        all: vec![
            lbl_ep,
            ep_combo,
            vad_status,
            lbl_catalog,
            model_list,
            set_active_btn,
            download_btn,
            cancel_btn,
            delete_btn,
            import_btn,
            rebuild_btn,
            download_progress,
            download_status,
            attributions_label,
        ],
        ep_combo,
        vad_status,
        model_list,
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

fn sync_controls_from_state(ctx: &mut SettingsWindowContext) {
    ctx.suppress_change_events = true;
    let c = &ctx.controls;
    let s = &ctx.state;

    set_window_text(c.output_dir_edit, &s.output_dir_text);
    set_window_text(c.silence_timeout_edit, &s.session_silence_timeout_text);
    set_window_text(c.worker_idle_edit, &s.worker_idle_timeout_text);

    // SAFETY: Radio and checkbox handles are valid child `BUTTON` controls.
    unsafe {
        SendMessageW(
            c.mode_auto,
            BM_SETCHECK,
            Some(WPARAM(
                if s.listening_mode == ListeningMode::VoiceActivated {
                    BST_CHECKED
                } else {
                    BST_UNCHECKED
                },
            )),
            None,
        );
        SendMessageW(
            c.mode_always_on,
            BM_SETCHECK,
            Some(WPARAM(if s.listening_mode == ListeningMode::AlwaysOn {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.launch_at_signin,
            BM_SETCHECK,
            Some(WPARAM(if s.launch_at_signin {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.enable_diarization,
            BM_SETCHECK,
            Some(WPARAM(if s.enable_remote_diarization {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        SendMessageW(
            c.enable_overlap,
            BM_SETCHECK,
            Some(WPARAM(if s.enable_overlap_separation {
                BST_CHECKED
            } else {
                BST_UNCHECKED
            })),
            None,
        );
        let ep_idx = match s.execution_provider {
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
            Some(LPARAM(isize::from(s.subtitle_font_size.cast_signed()))),
        );
    }

    set_window_text(c.font_value_label, &format!("{} pt", s.subtitle_font_size));
    set_window_text(
        c.attributions_label,
        &format!("License Attributions: {}", s.attributions_summary()),
    );
    refresh_models_tab(c, s);
    refresh_audio_meters(c, &s.audio_levels);
    refresh_validation_ui(c, s);

    ctx.suppress_change_events = false;
}

fn refresh_validation_ui(controls: &SettingsControls, state: &SettingsFormState) {
    let validation = state.validate();
    let can_save = validation.can_save();

    // SAFETY: `save_btn` and `open_folder_btn` are valid child controls.
    unsafe {
        let _ = EnableWindow(controls.save_btn, can_save);
        let _ = EnableWindow(
            controls.open_folder_btn,
            validation.output_dir_error.is_none(),
        );
    }

    if let Some(err) = validation.first_error() {
        set_window_text(controls.error_banner, &format!("! {err}"));
        set_window_text(
            controls.footer_status,
            "Fix validation errors before saving. Previous settings remain active.",
        );
        if state.active_tab == SettingsTab::General {
            // SAFETY: `error_banner` is a valid child static control.
            let _ = unsafe { ShowWindow(controls.error_banner, SW_SHOW) };
        }
    } else {
        set_window_text(controls.error_banner, "");
        let profile_name = audex_core::catalog::find_profile(&state.active_model_profile)
            .map_or(state.active_model_profile.as_str(), |p| p.display_name);
        set_window_text(
            controls.footer_status,
            &format!(
                "{} · {}",
                state.listening_mode.display_label(),
                profile_name
            ),
        );
        // SAFETY: `error_banner` is hidden when there are no validation errors.
        let _ = unsafe { ShowWindow(controls.error_banner, SW_HIDE) };
    }
}

fn refresh_models_tab(controls: &SettingsControls, state: &SettingsFormState) {
    let rows = state.catalog_rows();
    let vad_state = state.model_statuses.get(SILERO_VAD_PROFILE_ID).map_or_else(
        || "Not installed".to_owned(),
        ModelInstallStatus::display_label,
    );
    set_window_text(
        controls.vad_status,
        &format!("Auto-Listen VAD · Silero VAD v6.3 (MIT · 1.2 MB · CPU) — {vad_state}"),
    );

    // SAFETY: `model_list` is a valid `LISTBOX` control.
    unsafe {
        SendMessageW(controls.model_list, LB_RESETCONTENT, None, None);
        for row in &rows {
            let wide = to_wide_null(&row.format_list_line());
            SendMessageW(
                controls.model_list,
                LB_ADDSTRING,
                None,
                Some(LPARAM(wide.as_ptr() as isize)),
            );
        }
        let sel = state
            .selected_catalog_index
            .min(rows.len().saturating_sub(1));
        SendMessageW(controls.model_list, LB_SETCURSEL, Some(WPARAM(sel)), None);
    }

    let selected = rows.get(state.selected_catalog_index);
    let is_asr = selected.is_some_and(|r| r.kind == ModelKind::Asr);
    let is_downloading =
        selected.is_some_and(|r| matches!(r.status, ModelInstallStatus::Downloading { .. }));
    let is_installed = selected.is_some_and(|r| matches!(r.status, ModelInstallStatus::Installed));

    // SAFETY: Action buttons are valid Win32 `BUTTON` controls.
    unsafe {
        let _ = EnableWindow(controls.model_set_active_btn, is_asr && !is_downloading);
        let _ = EnableWindow(
            controls.model_download_btn,
            selected.is_some() && !is_downloading,
        );
        let _ = EnableWindow(controls.model_cancel_btn, is_downloading);
        let _ = EnableWindow(controls.model_delete_btn, is_installed);
    }

    let active_dl = rows.iter().find_map(|r| match r.status {
        ModelInstallStatus::Downloading {
            bytes_downloaded,
            total_bytes,
        } => Some((
            r.display_name,
            progress_percent(bytes_downloaded, total_bytes),
        )),
        _ => None,
    });
    if let Some((name, pct)) = active_dl {
        // SAFETY: `download_progress` is a valid `PROGRESS_CLASSW` bar.
        unsafe {
            SendMessageW(
                controls.download_progress,
                PBM_SETPOS,
                Some(WPARAM(pct as usize)),
                None,
            );
        }
        set_window_text(controls.download_status, &format!("{name}: {pct}%"));
    } else {
        // SAFETY: `download_progress` is a valid `PROGRESS_CLASSW` bar.
        unsafe {
            SendMessageW(
                controls.download_progress,
                PBM_SETPOS,
                Some(WPARAM(0)),
                None,
            );
        }
        set_window_text(
            controls.download_status,
            "Idle — zero automatic network calls",
        );
    }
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

fn selected_profile_id(state: &SettingsFormState) -> Option<&'static str> {
    default_catalog()
        .get(state.selected_catalog_index)
        .map(|spec| spec.id)
}

fn handle_settings_command(
    hwnd: HWND,
    cmd_id: isize,
    notify_code: u32,
    ctx: &mut SettingsWindowContext,
) {
    if ctx.suppress_change_events {
        return;
    }

    match (cmd_id, notify_code) {
        (IDC_OUTPUT_DIR_EDIT, code) if code == EN_CHANGE => {
            ctx.state.output_dir_text = get_window_text(ctx.controls.output_dir_edit);
            refresh_validation_ui(&ctx.controls, &ctx.state);
        }
        (IDC_SILENCE_TIMEOUT_EDIT, code) if code == EN_CHANGE => {
            ctx.state.session_silence_timeout_text =
                get_window_text(ctx.controls.silence_timeout_edit);
            refresh_validation_ui(&ctx.controls, &ctx.state);
        }
        (IDC_WORKER_IDLE_EDIT, code) if code == EN_CHANGE => {
            ctx.state.worker_idle_timeout_text = get_window_text(ctx.controls.worker_idle_edit);
            refresh_validation_ui(&ctx.controls, &ctx.state);
        }
        (IDC_BROWSE_BTN, code) if code == BN_CLICKED => {
            if let Ok(Some(folder)) = pick_folder_dialog(hwnd, "Select Transcript Output Folder") {
                ctx.state.output_dir_text = folder.to_string_lossy().into_owned();
                set_window_text(ctx.controls.output_dir_edit, &ctx.state.output_dir_text);
                refresh_validation_ui(&ctx.controls, &ctx.state);
            }
        }
        (IDC_OPEN_FOLDER_BTN, code) if code == BN_CLICKED => {
            emit_settings_event(&ctx.event_tx, UiEvent::OpenOutputFolder);
        }
        (IDC_MODE_AUTO, code) if code == BN_CLICKED => {
            ctx.state.listening_mode = ListeningMode::VoiceActivated;
            refresh_validation_ui(&ctx.controls, &ctx.state);
        }
        (IDC_MODE_ALWAYS_ON, code) if code == BN_CLICKED => {
            ctx.state.listening_mode = ListeningMode::AlwaysOn;
            refresh_validation_ui(&ctx.controls, &ctx.state);
        }
        (IDC_LAUNCH_AT_SIGNIN, code) if code == BN_CLICKED => {
            // SAFETY: `launch_at_signin` is a valid checkbox handle.
            let checked =
                unsafe { SendMessageW(ctx.controls.launch_at_signin, BM_GETCHECK, None, None) };
            ctx.state.launch_at_signin = checked.0.cast_unsigned() == BST_CHECKED;
        }
        (IDC_ENABLE_DIARIZATION, code) if code == BN_CLICKED => {
            // SAFETY: `enable_diarization` is a valid checkbox handle.
            let checked =
                unsafe { SendMessageW(ctx.controls.enable_diarization, BM_GETCHECK, None, None) };
            ctx.state.enable_remote_diarization = checked.0.cast_unsigned() == BST_CHECKED;
        }
        (IDC_ENABLE_OVERLAP, code) if code == BN_CLICKED => {
            // SAFETY: `enable_overlap` is a valid checkbox handle.
            let checked =
                unsafe { SendMessageW(ctx.controls.enable_overlap, BM_GETCHECK, None, None) };
            ctx.state.enable_overlap_separation = checked.0.cast_unsigned() == BST_CHECKED;
        }
        (IDC_EP_COMBO, code) if code == CBN_SELCHANGE => {
            // SAFETY: `ep_combo` is a valid `COMBOBOX`.
            let idx = unsafe { SendMessageW(ctx.controls.ep_combo, CB_GETCURSEL, None, None) }.0;
            ctx.state.execution_provider = match idx {
                1 => ExecutionProvider::DirectMl,
                2 => ExecutionProvider::Cuda,
                3 => ExecutionProvider::Cpu,
                _ => ExecutionProvider::Auto,
            };
        }
        (IDC_MODEL_LIST, code) if code == LBN_SELCHANGE => {
            // SAFETY: `model_list` is a valid `LISTBOX`.
            let idx = unsafe { SendMessageW(ctx.controls.model_list, LB_GETCURSEL, None, None) }.0;
            if let Ok(u) = usize::try_from(idx) {
                ctx.state.selected_catalog_index = u;
                refresh_models_tab(&ctx.controls, &ctx.state);
            }
        }
        (IDC_MODEL_SET_ACTIVE, code) if code == BN_CLICKED => {
            if let Some(id) = selected_profile_id(&ctx.state)
                && is_valid_asr_profile(id)
            {
                ctx.state.active_model_profile = id.to_owned();
                refresh_models_tab(&ctx.controls, &ctx.state);
                refresh_validation_ui(&ctx.controls, &ctx.state);
            }
        }
        (IDC_MODEL_DOWNLOAD, code) if code == BN_CLICKED => {
            if let Some(id) = selected_profile_id(&ctx.state) {
                emit_settings_event(&ctx.event_tx, UiEvent::DownloadModel(id.to_owned()));
            }
        }
        (IDC_MODEL_CANCEL, code) if code == BN_CLICKED => {
            if let Some(id) = selected_profile_id(&ctx.state) {
                emit_settings_event(&ctx.event_tx, UiEvent::CancelDownload(id.to_owned()));
            }
        }
        (IDC_MODEL_DELETE, code) if code == BN_CLICKED => {
            if let Some(id) = selected_profile_id(&ctx.state) {
                emit_settings_event(&ctx.event_tx, UiEvent::DeleteModel(id.to_owned()));
            }
        }
        (IDC_IMPORT_OFFLINE, code) if code == BN_CLICKED => {
            if let Ok(Some(folder)) = pick_folder_dialog(hwnd, "Select Offline Model Folder") {
                emit_settings_event(&ctx.event_tx, UiEvent::ImportOfflineFolder(folder));
            }
        }
        (IDC_REBUILD_CACHE, code) if code == BN_CLICKED => {
            emit_settings_event(&ctx.event_tx, UiEvent::RebuildCache);
        }
        (IDC_SAVE_BTN, code) if code == BN_CLICKED => {
            if let Ok(cfg) = ctx.state.to_app_config() {
                emit_settings_event(&ctx.event_tx, UiEvent::SaveConfig(cfg));
            } else {
                refresh_validation_ui(&ctx.controls, &ctx.state);
            }
        }
        (IDC_CLOSE_BTN, code) if code == BN_CLICKED => {
            // SAFETY: Hiding the Settings window leaves the resident tray app running.
            let _ = unsafe { ShowWindow(hwnd, SW_HIDE) };
        }
        _ => {}
    }
}

fn register_settings_class(hinstance: HINSTANCE) -> Result<(), UiError> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    register_window_class_once(
        &REGISTERED,
        SETTINGS_CLASS_NAME,
        hinstance,
        Some(settings_wnd_proc),
    )
}

unsafe extern "system" fn settings_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: `GWLP_USERDATA` holds either `0` or a valid pointer to `SettingsWindowContext`
    // owned by `Win32SettingsWindow` on this UI thread.
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut SettingsWindowContext;
    if ptr.is_null() {
        // SAFETY: Fallback before context attachment or during teardown.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: Pointer is non-null, aligned, and exclusively accessed on the UI thread.
    let ctx = unsafe { &mut *ptr };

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
                let hdr = unsafe { &*hdr_ptr };
                if hdr.hwndFrom == ctx.controls.tab && hdr.code == TCN_SELCHANGE {
                    // SAFETY: `ctx.controls.tab` is a valid `WC_TABCONTROLW`.
                    let idx =
                        unsafe { SendMessageW(ctx.controls.tab, TCM_GETCURSEL, None, None) }.0;
                    ctx.state.active_tab = SettingsTab::from_index(idx);
                    switch_visible_tab(&ctx.controls, ctx.state.active_tab);
                    refresh_validation_ui(&ctx.controls, &ctx.state);
                    return LRESULT(0);
                }
            }
            // SAFETY: Delegate unhandled notifications to `DefWindowProcW`.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_HSCROLL => {
            let source_hwnd = HWND(lparam.0 as *mut c_void);
            if source_hwnd == ctx.controls.font_slider {
                // SAFETY: `font_slider` is a valid `TRACKBAR_CLASSW`.
                let pos =
                    unsafe { SendMessageW(ctx.controls.font_slider, TBM_GETPOS, None, None) }.0;
                if let Ok(pt) = u16::try_from(pos) {
                    ctx.state.subtitle_font_size =
                        pt.clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE);
                    set_window_text(
                        ctx.controls.font_value_label,
                        &format!("{} pt", ctx.state.subtitle_font_size),
                    );
                    refresh_validation_ui(&ctx.controls, &ctx.state);
                }
                return LRESULT(0);
            }
            // SAFETY: Delegate other scroll messages.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_COMMAND => {
            let cmd_id = (wparam.0 & 0xFFFF).cast_signed();
            let notify_code = u32::try_from((wparam.0 >> 16) & 0xFFFF).unwrap_or(0);
            handle_settings_command(hwnd, cmd_id, notify_code, ctx);
            LRESULT(0)
        }
        WM_CTLCOLORSTATIC => {
            let ctrl = HWND(lparam.0 as *mut c_void);
            let hdc = HDC(wparam.0 as *mut c_void);
            if ctrl == ctx.controls.error_banner
                || (ctrl == ctx.controls.footer_status && !ctx.state.can_save())
            {
                // SAFETY: `hdc` is provided by Windows for `WM_CTLCOLORSTATIC` painting;
                // crimson text `#b91c1c` (`0x001C1CB9`) on `#fee2e2` (`0x00E2E2FE`).
                unsafe {
                    SetTextColor(hdc, COLORREF(0x001C_1CB9));
                    if ctrl == ctx.controls.error_banner {
                        SetBkMode(hdc, OPAQUE);
                        SetBkColor(hdc, COLORREF(0x00E2_E2FE));
                        return LRESULT(ctx.error_bg_brush.0.0 as isize);
                    }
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
        form.set_download_progress("sense-voice-cjk-en", 96, 229);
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
    fn dbfs_to_meter_percent_clamps_smoothly() {
        assert_eq!(dbfs_to_meter_percent(-90.0), 0);
        assert_eq!(dbfs_to_meter_percent(-60.0), 0);
        assert_eq!(dbfs_to_meter_percent(-30.0), 50);
        assert_eq!(dbfs_to_meter_percent(0.0), 100);
        assert_eq!(dbfs_to_meter_percent(6.0), 100);
        assert_eq!(dbfs_to_meter_percent(f32::NAN), 0);
    }
}
