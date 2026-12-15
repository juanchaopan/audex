//! Shared Win32, COM, Direct2D, DirectWrite, WIC, and GDI utilities and RAII guards for `audex-ui`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::OnceLock;

use thiserror::Error;
use windows::Win32::Foundation::{HGLOBAL, HINSTANCE, HMODULE, HWND, RECT, RPC_E_CHANGED_MODE};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_FEATURE_LEVEL_DEFAULT, D2D1_RENDER_TARGET_PROPERTIES,
    D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_RENDER_TARGET_USAGE_NONE,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory, ID2D1Factory, ID2D1RenderTarget,
    ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS,
    DeleteDC, DeleteObject, HBITMAP, HBRUSH, HDC, HFONT, HGDIOBJ,
};
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatPng, GUID_WICPixelFormat32bppBGRA,
    GUID_WICPixelFormat32bppPBGRA, GUID_WICPixelFormat32bppRGBA, IWICBitmap, IWICImagingFactory,
    WICBitmapCacheOnLoad, WICBitmapDitherTypeNone, WICBitmapEncoderNoCache,
    WICBitmapPaletteTypeMedianCut, WICDecodeMetadataCacheOnLoad,
};
use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT, COINIT_APARTMENTTHREADED, COINIT_MULTITHREADED, CoCreateInstance,
    CoInitializeEx, CoUninitialize, IStream, STATFLAG_NONAME, STATSTG, STREAM_SEEK_SET,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    DestroyIcon, DestroyMenu, DestroyWindow, GWLP_USERDATA, GetWindowLongPtrW,
    GetWindowTextLengthW, GetWindowTextW, HCURSOR, HICON, HMENU, RegisterClassExW, SPI_GETWORKAREA,
    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS, SetWindowLongPtrW, SetWindowTextW, SystemParametersInfoW,
    WM_APP, WNDCLASSEXW, WNDPROC,
};
use windows::core::{PCWSTR, w};

/// Standard 8-byte PNG file signature.
pub const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

/// Maximum permitted offscreen render dimension in pixels.
pub const MAX_SURFACE_DIMENSION: u32 = 8192;

/// Minimum permitted DPI for Direct2D offscreen rendering.
pub const MIN_DPI: f32 = 48.0;

/// Maximum permitted DPI for Direct2D offscreen rendering.
pub const MAX_DPI: f32 = 480.0;

/// Custom Win32 message posted to the tray host window to wake the UI loop and drain `UiCommand`s.
pub const WM_AUDEX_COMMAND: u32 = WM_APP + 1;

/// Custom Win32 callback message delivered by `Shell_NotifyIconW` for tray mouse/keyboard events.
pub const WM_AUDEX_TRAY: u32 = WM_APP + 2;

/// Errors returned by Direct2D/DirectWrite/WIC rendering and Win32 desktop UI routines.
#[derive(Debug, Error)]
pub enum UiError {
    /// Width or height was zero or exceeded [`MAX_SURFACE_DIMENSION`].
    #[error(
        "invalid render surface dimensions {width}x{height} (expected 1..={MAX_SURFACE_DIMENSION})"
    )]
    InvalidDimensions { width: u32, height: u32 },
    /// DPI value was non-finite or outside `48.0..=480.0`.
    #[error("invalid DPI value {dpi} (expected finite {MIN_DPI}..={MAX_DPI})")]
    InvalidDpi { dpi: f32 },
    /// Path failed security or directory validation before a shell operation.
    #[error("invalid local folder path: {0}")]
    InvalidPath(String),
    /// Underlying Windows COM / Direct2D / DirectWrite / WIC / Win32 call failed.
    #[error("{context}: {source}")]
    Windows {
        context: &'static str,
        #[source]
        source: windows::core::Error,
    },
    /// `ShellExecuteW` returned an `HINSTANCE` error code (`<= 32`).
    #[error("{context}: {reason} (ShellExecuteW code {code})")]
    ShellExecute {
        context: &'static str,
        code: usize,
        reason: &'static str,
    },
    /// Stream or decoded pixel buffer size could not be represented in memory.
    #[error("encoded PNG stream exceeded addressable buffer size")]
    StreamOverflow,
    /// Command channel to the UI message loop is closed or full.
    #[error("UI message channel error: {0}")]
    Channel(String),
}

pub(crate) fn win_err(context: &'static str) -> impl FnOnce(windows::core::Error) -> UiError {
    move |source| UiError::Windows { context, source }
}

/// Validates surface dimensions against `1..=MAX_SURFACE_DIMENSION`.
pub(crate) fn validate_dimensions(width: u32, height: u32) -> Result<(), UiError> {
    if width == 0 || height == 0 || width > MAX_SURFACE_DIMENSION || height > MAX_SURFACE_DIMENSION
    {
        return Err(UiError::InvalidDimensions { width, height });
    }
    Ok(())
}

/// Validates DPI against finite `MIN_DPI..=MAX_DPI`.
pub(crate) fn validate_dpi(dpi: f32) -> Result<(), UiError> {
    if !dpi.is_finite() || !(MIN_DPI..=MAX_DPI).contains(&dpi) {
        return Err(UiError::InvalidDpi { dpi });
    }
    Ok(())
}

/// Computes `(stride_bytes, total_bytes)` for a 32bpp RGBA/BGRA image with overflow checks.
pub(crate) fn checked_rgba_layout(width: u32, height: u32) -> Result<(u32, usize), UiError> {
    let stride = width.checked_mul(4).ok_or(UiError::StreamOverflow)?;
    let total_bytes = usize::try_from(stride)
        .ok()
        .and_then(|s| usize::try_from(height).ok().and_then(|h| s.checked_mul(h)))
        .ok_or(UiError::StreamOverflow)?;
    Ok((stride, total_bytes))
}

/// Encodes a Rust string slice as a null-terminated UTF-16 buffer for Win32 `W` APIs.
pub(crate) fn to_wide_null(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Copies a Rust string into a fixed-length UTF-16 buffer, guaranteeing null termination and
/// never splitting a UTF-16 surrogate pair across the buffer boundary.
pub(crate) fn copy_wide_fixed<const N: usize>(dest: &mut [u16; N], text: &str) {
    dest.fill(0);
    if N <= 1 {
        return;
    }
    let max_units = N - 1;
    let mut written = 0_usize;
    let mut pair_buf = [0_u16; 2];
    for ch in text.chars() {
        let encoded = ch.encode_utf16(&mut pair_buf);
        if written + encoded.len() > max_units {
            break;
        }
        dest[written..written + encoded.len()].copy_from_slice(encoded);
        written += encoded.len();
    }
}

/// Returns the current executable module's `HINSTANCE`.
pub(crate) fn current_hinstance() -> Result<HINSTANCE, UiError> {
    // SAFETY: Passing `None` queries the module handle of the current process image.
    let module: HMODULE = unsafe { GetModuleHandleW(None) }.map_err(win_err("GetModuleHandleW"))?;
    Ok(HINSTANCE(module.0))
}

/// Queries the primary monitor work area rectangle (excluding the Windows taskbar).
pub(crate) fn primary_work_area() -> Result<RECT, UiError> {
    let mut rect = RECT::default();
    // SAFETY: `SPI_GETWORKAREA` expects a pointer to a writable `RECT`.
    unsafe {
        SystemParametersInfoW(
            SPI_GETWORKAREA,
            0,
            Some((&raw mut rect).cast::<c_void>()),
            SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
        )
    }
    .map_err(win_err("SystemParametersInfoW(SPI_GETWORKAREA)"))?;
    Ok(rect)
}

/// Reads the UTF-8 text of a Win32 window or control.
pub(crate) fn get_window_text(hwnd: HWND) -> String {
    // SAFETY: `hwnd` is a valid Win32 window handle; `GetWindowTextLengthW` returns character count.
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    if len <= 0 {
        return String::new();
    }
    let Ok(buf_len) = usize::try_from(len).map(|n| n + 1) else {
        return String::new();
    };
    let mut buf = vec![0_u16; buf_len];
    // SAFETY: `buf` has capacity `len + 1` UTF-16 code units, matching the Win32 contract.
    let copied = unsafe { GetWindowTextW(hwnd, &mut buf) };
    if copied <= 0 {
        return String::new();
    }
    let used = usize::try_from(copied)
        .unwrap_or(0)
        .min(buf.len().saturating_sub(1));
    String::from_utf16_lossy(&buf[..used])
}

/// Sets the UTF-16 text of a Win32 window or control.
pub(crate) fn set_window_text(hwnd: HWND, text: &str) {
    let wide = to_wide_null(text);
    // SAFETY: `hwnd` is a valid Win32 window handle and `wide` is null-terminated UTF-16.
    let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(wide.as_ptr())) };
}

/// Registers a Win32 window class exactly once per process using `guard`.
pub(crate) fn register_window_class_once(
    guard: &OnceLock<Result<(), String>>,
    class_name: &str,
    hinstance: HINSTANCE,
    wnd_proc: WNDPROC,
    hcursor: HCURSOR,
    hbr_background: HBRUSH,
) -> Result<(), UiError> {
    let result = guard.get_or_init(|| {
        let class_wide = to_wide_null(class_name);
        let wc = WNDCLASSEXW {
            cbSize: u32::try_from(size_of::<WNDCLASSEXW>()).unwrap_or(80),
            lpfnWndProc: wnd_proc,
            hInstance: hinstance,
            hCursor: hcursor,
            hbrBackground: hbr_background,
            lpszClassName: PCWSTR(class_wide.as_ptr()),
            ..WNDCLASSEXW::default()
        };
        // SAFETY: `wc` is initialized with a valid window proc and null-terminated class name.
        let atom = unsafe { RegisterClassExW(&raw const wc) };
        if atom == 0 {
            Err(windows::core::Error::from_thread().to_string())
        } else {
            Ok(())
        }
    });
    match result {
        Ok(()) => Ok(()),
        Err(msg) => Err(UiError::Channel(format!(
            "RegisterClassExW({class_name}) failed: {msg}"
        ))),
    }
}

/// Stores a strong `Rc<RefCell<T>>` clone in `GWLP_USERDATA` for `hwnd`.
///
/// Must be balanced by [`reclaim_window_context`] (typically in `WM_NCDESTROY` and/or
/// [`detach_userdata_and_destroy`]).
pub(crate) fn attach_window_context<T>(hwnd: HWND, ctx: &Rc<RefCell<T>>) {
    let raw = Rc::into_raw(Rc::clone(ctx)) as isize;
    // SAFETY: `hwnd` is a valid UI-thread window handle; `raw` is a leaked `Rc` pointer
    // that will be reclaimed exactly once via `reclaim_window_context`.
    let prev = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw) };
    if prev != 0 {
        let prev_ptr = prev as *const RefCell<T>;
        // SAFETY: If an earlier `Rc<RefCell<T>>` was attached to this `hwnd`, reclaim it once.
        drop(unsafe { Rc::from_raw(prev_ptr) });
    }
}

/// Clones the `Rc<RefCell<T>>` attached to `hwnd` without transferring ownership away from
/// `GWLP_USERDATA`, keeping the allocation alive even if a re-entrant message destroys `hwnd`.
pub(crate) fn clone_window_context<T>(hwnd: HWND) -> Option<Rc<RefCell<T>>> {
    // SAFETY: `GWLP_USERDATA` holds either `0` or a pointer produced by `attach_window_context`
    // on this UI thread.
    let raw = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) };
    if raw == 0 {
        return None;
    }
    let ptr = raw as *const RefCell<T>;
    // SAFETY: `GWLP_USERDATA` owns at least one strong count on this single UI thread;
    // incrementing the strong count before `Rc::from_raw` produces an independent `Rc` clone.
    unsafe {
        Rc::increment_strong_count(ptr);
        Some(Rc::from_raw(ptr))
    }
}

/// Atomically clears `GWLP_USERDATA` on `hwnd` and reclaims the stored `Rc<RefCell<T>>` once.
pub(crate) fn reclaim_window_context<T>(hwnd: HWND) {
    if hwnd.is_invalid() {
        return;
    }
    // SAFETY: Clearing `GWLP_USERDATA` returns its previous value; if non-zero, it was stored by
    // `attach_window_context` and has not yet been reclaimed.
    let prev = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) };
    if prev != 0 {
        let ptr = prev as *const RefCell<T>;
        // SAFETY: `prev` came from `Rc::into_raw` in `attach_window_context` and is reclaimed once.
        drop(unsafe { Rc::from_raw(ptr) });
    }
}

/// Detaches and reclaims `GWLP_USERDATA` before destroying `hwnd` so no destruction message
/// observes a dangling context or leaks the window's `Rc` reference.
pub(crate) fn detach_userdata_and_destroy<T>(hwnd: HWND) {
    if !hwnd.is_invalid() {
        reclaim_window_context::<T>(hwnd);
        // SAFETY: `hwnd` is a valid UI-thread window owned by the caller; `GWLP_USERDATA` is already `0`.
        let _ = unsafe { DestroyWindow(hwnd) };
    }
}

/// RAII guard that destroys an `HWND` if window initialization fails before handing off ownership.
pub(crate) struct PendingWindowGuard(Option<HWND>);

impl PendingWindowGuard {
    pub(crate) const fn new(hwnd: HWND) -> Self {
        Self(Some(hwnd))
    }

    pub(crate) const fn disarm(&mut self) -> HWND {
        match self.0.take() {
            Some(hwnd) => hwnd,
            None => HWND(std::ptr::null_mut()),
        }
    }
}

impl Drop for PendingWindowGuard {
    fn drop(&mut self) {
        if let Some(hwnd) = self.0.take()
            && !hwnd.is_invalid()
        {
            // SAFETY: Destroying a partially initialized window that was never returned to caller.
            let _ = unsafe { DestroyWindow(hwnd) };
        }
    }
}

/// Creates a 32bpp top-down DIB section in `mem_dc` and returns `(bitmap, bits_ptr, byte_len)`.
#[allow(clippy::cast_possible_wrap)]
pub(crate) fn create_top_down_dib_section_raw(
    mem_dc: HDC,
    width: u32,
    height: u32,
    context: &'static str,
) -> Result<(OwnedBitmap, *mut u8, usize), UiError> {
    let (_, expected_len) = checked_rgba_layout(width, height)?;

    let bmi = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: u32::try_from(size_of::<BITMAPINFOHEADER>()).unwrap_or(40),
            biWidth: width as i32,
            biHeight: -(height as i32),
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..BITMAPINFOHEADER::default()
        },
        ..BITMAPINFO::default()
    };

    let mut bits_ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: `bmi` defines a 32bpp top-down DIB section; `bits_ptr` receives the allocated buffer.
    let dib_handle = unsafe {
        CreateDIBSection(
            Some(mem_dc),
            &raw const bmi,
            DIB_RGB_COLORS,
            &raw mut bits_ptr,
            None,
            0,
        )
    }
    .map_err(win_err(context))?;
    let dib = OwnedBitmap(dib_handle);

    if bits_ptr.is_null() {
        return Err(UiError::StreamOverflow);
    }

    Ok((dib, bits_ptr.cast::<u8>(), expected_len))
}

/// Creates a 32bpp top-down DIB section in `mem_dc` and copies `bgra_pixels` into it.
pub(crate) fn create_top_down_dib_section(
    mem_dc: HDC,
    width: u32,
    height: u32,
    bgra_pixels: &[u8],
    context: &'static str,
) -> Result<OwnedBitmap, UiError> {
    let (dib, bits_ptr, expected_len) =
        create_top_down_dib_section_raw(mem_dc, width, height, context)?;
    if bgra_pixels.len() != expected_len {
        return Err(UiError::StreamOverflow);
    }

    // SAFETY: `CreateDIBSection` allocated `expected_len` writable bytes at `bits_ptr`.
    unsafe {
        std::ptr::copy_nonoverlapping(bgra_pixels.as_ptr(), bits_ptr, expected_len);
    }

    Ok(dib)
}

/// RAII guard balancing `CoInitializeEx` with `CoUninitialize` on the current thread.
pub(crate) struct ComGuard {
    should_uninitialize: bool,
}

impl ComGuard {
    fn init_with_mode(mode: COINIT) -> Result<Self, UiError> {
        // SAFETY: `CoInitializeEx` is safe to call per thread with `None` reserved pointer.
        let hr = unsafe { CoInitializeEx(None, mode) };
        if hr.is_ok() {
            Ok(Self {
                should_uninitialize: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            // COM is already initialized on this thread with a different apartment model;
            // we must not call CoUninitialize on drop.
            Ok(Self {
                should_uninitialize: false,
            })
        } else {
            Err(UiError::Windows {
                context: "CoInitializeEx",
                source: windows::core::Error::from(hr),
            })
        }
    }

    /// Initializes multithreaded COM for offscreen Direct2D/WIC rendering.
    pub(crate) fn init_mta() -> Result<Self, UiError> {
        Self::init_with_mode(COINIT_MULTITHREADED)
    }

    /// Initializes single-threaded apartment COM required by Shell dialogs (`IFileOpenDialog`).
    pub(crate) fn init_sta() -> Result<Self, UiError> {
        Self::init_with_mode(COINIT_APARTMENTTHREADED)
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninitialize {
            // SAFETY: Matches a successful `CoInitializeEx` call on the same thread.
            unsafe { CoUninitialize() };
        }
    }
}

/// RAII wrapper around a Win32 `HICON` that invokes `DestroyIcon` on drop.
#[derive(Debug)]
pub struct OwnedIcon(HICON);

impl OwnedIcon {
    /// Takes ownership of a valid `HICON` handle created by `CreateIconIndirect` or equivalent.
    pub const fn from_raw(icon: HICON) -> Self {
        Self(icon)
    }

    /// Returns the raw `HICON` without transferring ownership.
    pub const fn handle(&self) -> HICON {
        self.0
    }
}

impl Drop for OwnedIcon {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedIcon` exclusively owns `self.0` and destroys it exactly once.
            let _ = unsafe { DestroyIcon(self.0) };
        }
    }
}

/// RAII wrapper around a Win32 `HBITMAP` that calls `DeleteObject` on drop.
#[derive(Debug)]
pub(crate) struct OwnedBitmap(pub(crate) HBITMAP);

impl Drop for OwnedBitmap {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedBitmap` owns `self.0` and deletes it once it is no longer selected.
            let _ = unsafe { DeleteObject(HGDIOBJ(self.0.0)) };
        }
    }
}

/// RAII wrapper around a memory `HDC` that calls `DeleteDC` on drop.
#[derive(Debug)]
pub(crate) struct OwnedMemoryDc(pub(crate) HDC);

impl OwnedMemoryDc {
    /// Creates a memory DC compatible with the primary screen.
    pub(crate) fn create_screen_compatible() -> Result<Self, UiError> {
        // SAFETY: Passing `None` creates a screen-compatible memory DC.
        let dc = Self(unsafe { CreateCompatibleDC(None) });
        if dc.0.is_invalid() {
            return Err(UiError::Windows {
                context: "CreateCompatibleDC",
                source: windows::core::Error::from_thread(),
            });
        }
        Ok(dc)
    }
}

impl Drop for OwnedMemoryDc {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedMemoryDc` owns a memory DC created by `CreateCompatibleDC`.
            let _ = unsafe { DeleteDC(self.0) };
        }
    }
}

/// RAII wrapper around a Win32 `HFONT` that calls `DeleteObject` on drop.
pub(crate) struct OwnedFont(pub(crate) HFONT);

impl Drop for OwnedFont {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedFont` owns `self.0` for the lifetime of the window using it.
            let _ = unsafe { DeleteObject(HGDIOBJ(self.0.0)) };
        }
    }
}

/// RAII wrapper around a Win32 `HBRUSH` that calls `DeleteObject` on drop.
pub(crate) struct OwnedBrush(pub(crate) HBRUSH);

impl Drop for OwnedBrush {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedBrush` owns `self.0` created by `CreateSolidBrush`.
            let _ = unsafe { DeleteObject(HGDIOBJ(self.0.0)) };
        }
    }
}

/// RAII wrapper around a popup `HMENU` that calls `DestroyMenu` on drop.
pub(crate) struct OwnedMenu(pub(crate) HMENU);

impl Drop for OwnedMenu {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedMenu` owns `self.0` created by `CreatePopupMenu`.
            let _ = unsafe { DestroyMenu(self.0) };
        }
    }
}

/// Creates a WIC imaging factory on a COM-initialized thread.
pub(crate) fn create_wic_factory() -> Result<IWICImagingFactory, UiError> {
    // SAFETY: COM is initialized on this thread; `CLSID_WICImagingFactory` is an in-proc
    // system COM class implementing `IWICImagingFactory`.
    unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER) }
        .map_err(win_err("CoCreateInstance(CLSID_WICImagingFactory)"))
}

/// Creates a single-threaded Direct2D factory.
pub(crate) fn create_d2d_factory() -> Result<ID2D1Factory, UiError> {
    // SAFETY: `D2D1CreateFactory` creates a standalone single-threaded Direct2D factory.
    unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }
        .map_err(win_err("D2D1CreateFactory"))
}

/// Creates a shared DirectWrite factory.
pub(crate) fn create_dwrite_factory() -> Result<IDWriteFactory, UiError> {
    // SAFETY: `DWriteCreateFactory` initializes a shared DirectWrite factory.
    unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
        .map_err(win_err("DWriteCreateFactory"))
}

/// Creates a solid-color Direct2D brush on `render_target`.
pub(crate) fn create_solid_brush(
    render_target: &ID2D1RenderTarget,
    color: D2D1_COLOR_F,
    label: &'static str,
) -> Result<ID2D1SolidColorBrush, UiError> {
    // SAFETY: `render_target` is valid and `color` contains finite sRGB float components.
    unsafe { render_target.CreateSolidColorBrush(&raw const color, None) }.map_err(win_err(label))
}

/// Creates a centered `Segoe UI` semi-bold DirectWrite text format.
pub(crate) fn create_centered_semibold_text_format(
    dwrite: &IDWriteFactory,
    size_dip: f32,
) -> Result<IDWriteTextFormat, UiError> {
    // SAFETY: `dwrite` is valid and font family / locale strings are null-terminated UTF-16.
    let fmt = unsafe {
        dwrite.CreateTextFormat(
            w!("Segoe UI"),
            None,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            size_dip,
            w!("en-US"),
        )
    }
    .map_err(win_err("IDWriteFactory::CreateTextFormat"))?;

    // SAFETY: `fmt` is a valid `IDWriteTextFormat`.
    unsafe {
        fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)
            .map_err(win_err("IDWriteTextFormat::SetTextAlignment"))?;
        fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)
            .map_err(win_err("IDWriteTextFormat::SetParagraphAlignment"))?;
    }
    Ok(fmt)
}

/// Creates a PBGRA WIC bitmap and software (WARP) Direct2D render target from existing factories.
pub(crate) fn create_software_render_target_with_factories(
    wic_factory: &IWICImagingFactory,
    d2d_factory: &ID2D1Factory,
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<(IWICBitmap, ID2D1RenderTarget), UiError> {
    validate_dimensions(width, height)?;
    validate_dpi(dpi)?;

    // SAFETY: `wic_factory` is a valid COM interface pointer and dimensions were validated.
    let wic_bitmap = unsafe {
        wic_factory.CreateBitmap(
            width,
            height,
            &GUID_WICPixelFormat32bppPBGRA,
            WICBitmapCacheOnLoad,
        )
    }
    .map_err(win_err("IWICImagingFactory::CreateBitmap"))?;

    let rt_props = D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: dpi,
        dpiY: dpi,
        usage: D2D1_RENDER_TARGET_USAGE_NONE,
        minLevel: D2D1_FEATURE_LEVEL_DEFAULT,
    };

    // SAFETY: `wic_bitmap` uses `GUID_WICPixelFormat32bppPBGRA`, matching `rt_props`.
    let render_target =
        unsafe { d2d_factory.CreateWicBitmapRenderTarget(&wic_bitmap, &raw const rt_props) }
            .map_err(win_err("ID2D1Factory::CreateWicBitmapRenderTarget"))?;

    // Grayscale antialiasing avoids host ClearType subpixel variation across machines/CI.
    // SAFETY: `render_target` is a valid `ID2D1RenderTarget`.
    unsafe {
        render_target.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
    }

    Ok((wic_bitmap, render_target))
}

/// Creates a WIC imaging factory, a PBGRA WIC bitmap, and a Direct2D software (WARP) render target.
pub(crate) fn create_software_render_target(
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<(IWICImagingFactory, IWICBitmap, ID2D1RenderTarget), UiError> {
    validate_dimensions(width, height)?;
    validate_dpi(dpi)?;

    let wic_factory = create_wic_factory()?;
    let d2d_factory = create_d2d_factory()?;
    let (wic_bitmap, render_target) = create_software_render_target_with_factories(
        &wic_factory,
        &d2d_factory,
        width,
        height,
        dpi,
    )?;

    Ok((wic_factory, wic_bitmap, render_target))
}

/// Encodes an `IWICBitmap` into PNG bytes in memory using WIC.
pub(crate) fn encode_wic_bitmap_as_png(
    wic_factory: &IWICImagingFactory,
    wic_bitmap: &IWICBitmap,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UiError> {
    // SAFETY: Passing null `HGLOBAL` with `fdeleteonrelease = true` allocates a new
    // self-managed in-memory `IStream`.
    let stream: IStream = unsafe { CreateStreamOnHGlobal(HGLOBAL::default(), true) }
        .map_err(win_err("CreateStreamOnHGlobal"))?;

    // SAFETY: `wic_factory` is valid and `GUID_ContainerFormatPng` is a built-in WIC codec.
    let encoder = unsafe { wic_factory.CreateEncoder(&GUID_ContainerFormatPng, std::ptr::null()) }
        .map_err(win_err("IWICImagingFactory::CreateEncoder"))?;

    // SAFETY: `encoder` and `stream` are valid COM objects.
    unsafe { encoder.Initialize(&stream, WICBitmapEncoderNoCache) }
        .map_err(win_err("IWICBitmapEncoder::Initialize"))?;

    let mut frame_opt = None;
    let mut props_opt = None;
    // SAFETY: `encoder` is initialized; out-pointers receive newly created COM objects.
    unsafe { encoder.CreateNewFrame(&raw mut frame_opt, &raw mut props_opt) }
        .map_err(win_err("IWICBitmapEncoder::CreateNewFrame"))?;

    let frame = frame_opt.ok_or_else(|| UiError::Windows {
        context: "IWICBitmapEncoder::CreateNewFrame returned null frame",
        source: windows::core::Error::empty(),
    })?;

    let mut pixel_format = GUID_WICPixelFormat32bppBGRA;
    // SAFETY: `frame` and `wic_bitmap` are valid COM interfaces; `WriteSource` accepts
    // any `IWICBitmapSource` (which `IWICBitmap` inherits from).
    unsafe {
        frame
            .Initialize(props_opt.as_ref())
            .map_err(win_err("IWICBitmapFrameEncode::Initialize"))?;
        frame
            .SetSize(width, height)
            .map_err(win_err("IWICBitmapFrameEncode::SetSize"))?;
        frame
            .SetPixelFormat(&raw mut pixel_format)
            .map_err(win_err("IWICBitmapFrameEncode::SetPixelFormat"))?;
        frame
            .WriteSource(wic_bitmap, std::ptr::null())
            .map_err(win_err("IWICBitmapFrameEncode::WriteSource"))?;
        frame
            .Commit()
            .map_err(win_err("IWICBitmapFrameEncode::Commit"))?;
        encoder
            .Commit()
            .map_err(win_err("IWICBitmapEncoder::Commit"))?;
    }

    read_all_stream_bytes(&stream)
}

fn read_all_stream_bytes(stream: &IStream) -> Result<Vec<u8>, UiError> {
    let mut stat = STATSTG::default();
    // SAFETY: `stream` is valid and `STATFLAG_NONAME` avoids allocating a `pwcsName`.
    unsafe { stream.Stat(&raw mut stat, STATFLAG_NONAME) }.map_err(win_err("IStream::Stat"))?;

    let total_len = usize::try_from(stat.cbSize).map_err(|_| UiError::StreamOverflow)?;
    // SAFETY: `stream` is valid; seeking to offset 0 rewinds to the start of the encoded PNG.
    unsafe { stream.Seek(0, STREAM_SEEK_SET, None) }.map_err(win_err("IStream::Seek"))?;

    let mut buffer = vec![0_u8; total_len];
    let mut offset = 0_usize;
    while offset < total_len {
        let remaining = u32::try_from(total_len - offset).unwrap_or(u32::MAX);
        let mut bytes_read = 0_u32;
        // SAFETY: `buffer[offset..]` has at least `remaining` writable bytes.
        let hr = unsafe {
            stream.Read(
                buffer.as_mut_ptr().add(offset).cast(),
                remaining,
                Some(&raw mut bytes_read),
            )
        };
        if hr.is_err() {
            return Err(UiError::Windows {
                context: "IStream::Read",
                source: windows::core::Error::from(hr),
            });
        }
        if bytes_read == 0 {
            break;
        }
        offset += bytes_read as usize;
    }
    buffer.truncate(offset);

    Ok(buffer)
}

/// Decodes PNG bytes into `(width, height, rgba_pixels)` using WIC.
pub fn decode_png_rgba(png_bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), UiError> {
    if png_bytes.is_empty() || u32::try_from(png_bytes.len()).is_err() {
        return Err(UiError::StreamOverflow);
    }

    let _com = ComGuard::init_mta()?;
    let wic_factory = create_wic_factory()?;

    // SAFETY: `wic_factory` is a valid COM interface pointer.
    let wic_stream = unsafe { wic_factory.CreateStream() }
        .map_err(win_err("IWICImagingFactory::CreateStream"))?;

    // SAFETY: `png_bytes` remains valid and immutable for the entire lifetime of `wic_stream`
    // within this function.
    unsafe { wic_stream.InitializeFromMemory(png_bytes) }
        .map_err(win_err("IWICStream::InitializeFromMemory"))?;

    // SAFETY: `wic_stream` is initialized with valid memory; null vendor GUID selects the default PNG codec.
    let decoder = unsafe {
        wic_factory.CreateDecoderFromStream(
            &wic_stream,
            std::ptr::null(),
            WICDecodeMetadataCacheOnLoad,
        )
    }
    .map_err(win_err("IWICImagingFactory::CreateDecoderFromStream"))?;

    // SAFETY: `decoder` is a valid WIC decoder; frame 0 is the primary image frame.
    let frame = unsafe { decoder.GetFrame(0) }.map_err(win_err("IWICBitmapDecoder::GetFrame"))?;

    let mut width = 0_u32;
    let mut height = 0_u32;
    // SAFETY: `frame` is a valid `IWICBitmapFrameDecode`; out-pointers are valid mutable references.
    unsafe { frame.GetSize(&raw mut width, &raw mut height) }
        .map_err(win_err("IWICBitmapFrameDecode::GetSize"))?;

    validate_dimensions(width, height)?;

    // SAFETY: `wic_factory` is a valid COM interface pointer.
    let converter = unsafe { wic_factory.CreateFormatConverter() }
        .map_err(win_err("IWICImagingFactory::CreateFormatConverter"))?;

    // SAFETY: `frame` implements `IWICBitmapSource`; converting to 32bpp RGBA with no palette.
    unsafe {
        converter.Initialize(
            &frame,
            &GUID_WICPixelFormat32bppRGBA,
            WICBitmapDitherTypeNone,
            None,
            0.0,
            WICBitmapPaletteTypeMedianCut,
        )
    }
    .map_err(win_err("IWICFormatConverter::Initialize"))?;

    let (stride, total_bytes) = checked_rgba_layout(width, height)?;

    let mut pixels = vec![0_u8; total_bytes];
    // SAFETY: `pixels` has exact capacity `stride * height` bytes and `std::ptr::null()` copies the full image.
    unsafe { converter.CopyPixels(std::ptr::null(), stride, &mut pixels) }
        .map_err(win_err("IWICFormatConverter::CopyPixels"))?;

    Ok((width, height, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_wide_fixed_never_splits_surrogate_pair_at_boundary() {
        // '😀' (U+1F600) encodes to a 2-unit UTF-16 surrogate pair [0xD83D, 0xDE00].
        // With buffer size 4 (3 usable units + 1 NUL), "ab😀" must truncate before the emoji
        // rather than emitting an orphaned high surrogate 0xD83D.
        let mut buf4 = [0xFFFF_u16; 4];
        copy_wide_fixed(&mut buf4, "ab😀");
        assert_eq!(buf4, [u16::from(b'a'), u16::from(b'b'), 0, 0]);
        assert!(String::from_utf16(&buf4[..2]).is_ok());

        // With buffer size 5 (4 usable units + 1 NUL), the entire surrogate pair fits cleanly.
        let mut buf5 = [0xFFFF_u16; 5];
        copy_wide_fixed(&mut buf5, "ab😀");
        assert_eq!(buf5, [u16::from(b'a'), u16::from(b'b'), 0xD83D, 0xDE00, 0]);
        assert_eq!(
            String::from_utf16(&buf5[..4]).expect("valid UTF-16"),
            "ab😀"
        );

        // Edge case: buffer size 2 (1 usable unit + 1 NUL) with leading surrogate pair writes empty string.
        let mut buf2 = [0xFFFF_u16; 2];
        copy_wide_fixed(&mut buf2, "😀x");
        assert_eq!(buf2, [0, 0]);

        // Edge case: buffer size 1 only writes NUL.
        let mut buf1 = [0xFFFF_u16; 1];
        copy_wide_fixed(&mut buf1, "hello");
        assert_eq!(buf1, [0]);
    }
}
