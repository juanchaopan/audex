//! Programmatic 5-state system tray icon renderer, Win32 `Shell_NotifyIconW` host,
//! native right-click context menu, non-blocking tray notifications, and Windows power/taskbar
//! lifecycle handling.

use std::sync::OnceLock;

use audex_core::config::ListeningMode;
use audex_core::ports::{NotificationLevel, TrayNotification, TrayState};
use crossbeam_channel::Sender;
use tracing::warn;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, D2D1_BITMAP_PROPERTIES, D2D1_DRAW_TEXT_OPTIONS_CLIP,
    D2D1_ROUNDED_RECT, ID2D1RenderTarget,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWriteCreateFactory, IDWriteFactory,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{CreateBitmap, CreateCompatibleDC};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_ERROR, NIIF_INFO, NIIF_WARNING, NIM_ADD,
    NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW, NOTIFYICONDATAW_0, Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CheckMenuRadioItem, CreateIconIndirect, CreatePopupMenu, CreateWindowExW,
    DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetCursorPos, GetWindowLongPtrW, HICON, ICONINFO,
    MF_BYCOMMAND, MF_GRAYED, MF_SEPARATOR, MF_STRING, PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND,
    PBT_APMSUSPEND, RegisterWindowMessageW, SetForegroundWindow, SetWindowLongPtrW,
    TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RIGHTBUTTON, TrackPopupMenu, WM_COMMAND, WM_CONTEXTMENU,
    WM_LBUTTONDBLCLK, WM_POWERBROADCAST, WM_RBUTTONUP, WS_EX_TOOLWINDOW, WS_OVERLAPPEDWINDOW,
};
use windows::core::{BOOL, PCWSTR, w};

use crate::UiEvent;
use crate::win_util::{
    ComGuard, OwnedBitmap, OwnedIcon, OwnedMemoryDc, OwnedMenu, UiError, WM_AUDEX_COMMAND,
    WM_AUDEX_TRAY, copy_wide_fixed, create_software_render_target, create_top_down_dib_section,
    current_hinstance, encode_wic_bitmap_as_png, register_window_class_once, to_wide_null, win_err,
};

const TRAY_CLASS_NAME: &str = "AudexTrayHostWindowClass";
const TRAY_ICON_UID: u32 = 1;
const TRAY_ICON_SIZE: u32 = 32;

const IDM_STATUS_HEADER: usize = 1000;
const IDM_TOGGLE_LISTENING: usize = 1001;
const IDM_MODE_AUTO: usize = 1002;
const IDM_MODE_ALWAYS_ON: usize = 1003;
const IDM_OPEN_SETTINGS: usize = 1004;
const IDM_OPEN_OUTPUT_FOLDER: usize = 1005;
const IDM_EXIT: usize = 1006;

/// All five Audex system tray icon states in canonical display order.
pub const ALL_TRAY_STATES: [TrayState; 5] = [
    TrayState::Idle,
    TrayState::Monitoring,
    TrayState::Listening,
    TrayState::Transcribing,
    TrayState::Error,
];

/// Returns `(badge_rgb, status_dot_rgb)` matching `.docs/design/screens/tray-menu-states.png`.
const fn tray_state_palette(state: TrayState) -> ([u8; 3], [u8; 3]) {
    match state {
        TrayState::Idle => ([0x52, 0x52, 0x5b], [0xa1, 0xa1, 0xaa]),
        TrayState::Monitoring => ([0x00, 0x67, 0xc0], [0x38, 0xbd, 0xf8]),
        TrayState::Listening => ([0x0f, 0x7b, 0x0f], [0x4a, 0xde, 0x80]),
        TrayState::Transcribing => ([0xd9, 0x77, 0x06], [0xfd, 0xe0, 0x47]),
        TrayState::Error => ([0xc4, 0x2b, 0x1c], [0xfc, 0xa5, 0xa5]),
    }
}

/// Signed distance to a rounded rectangle centered at `(cx, cy)` with half-extents `(hx, hy)`.
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, radius: f32) -> f32 {
    let qx = (px - cx).abs() - hx + radius;
    let qy = (py - cy).abs() - hy + radius;
    let out_x = qx.max(0.0);
    let out_y = qy.max(0.0);
    out_x.hypot(out_y) + qx.max(qy).min(0.0) - radius
}

/// Distance from point `(px, py)` to line segment `(ax, ay) -> (bx, by)`.
fn dist_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = bax * bax + bay * bay;
    let h = if denom > f32::EPSILON {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (pax - bax * h).hypot(pay - bay * h)
}

/// Evaluates whether normalized point `(u, v)` in `0.0..=1.0` lies inside the geometric `"A"` glyph.
fn inside_letter_a(u: f32, v: f32) -> bool {
    // Centered inside the badge region (badge spans roughly 0.06..0.90).
    let apex_x = 0.48;
    let apex_y = 0.25;
    let base_y = 0.71;
    let left_x = 0.30;
    let right_x = 0.66;
    let stroke_r = 0.048;

    let d_left = dist_to_segment(u, v, apex_x, apex_y, left_x, base_y);
    let d_right = dist_to_segment(u, v, apex_x, apex_y, right_x, base_y);
    let d_bar = dist_to_segment(u, v, 0.365, 0.565, 0.595, 0.565);

    d_left <= stroke_r || d_right <= stroke_r || d_bar <= (stroke_r * 0.85)
}

/// Composites a foreground straight-alpha sample over a premultiplied RGBA accumulator.
fn blend_over(dst: [f32; 4], src_rgb: [u8; 3], src_a: f32) -> [f32; 4] {
    let inv = 1.0 - src_a;
    [
        (f32::from(src_rgb[0]) / 255.0) * src_a + dst[0] * inv,
        (f32::from(src_rgb[1]) / 255.0) * src_a + dst[1] * inv,
        (f32::from(src_rgb[2]) / 255.0) * src_a + dst[2] * inv,
        src_a + dst[3] * inv,
    ]
}

/// Evaluates one supersample at normalized coordinates `(u, v)` in `0.0..=1.0`.
fn sample_tray_icon(u: f32, v: f32, badge_rgb: [u8; 3], dot_rgb: [u8; 3]) -> [f32; 4] {
    let mut color = [0.0_f32; 4];

    // Rounded square badge occupying `[0.06, 0.90]` so the corner status dot pops cleanly.
    let badge_d = sd_rounded_box(u, v, 0.48, 0.48, 0.42, 0.42, 0.16);
    if badge_d <= 0.0 {
        color = blend_over(color, badge_rgb, 1.0);
        if inside_letter_a(u, v) {
            color = blend_over(color, [255, 255, 255], 1.0);
        }
    }

    // Bottom-right status indicator dot with crisp white outer ring.
    let dot_dist = (u - 0.80).hypot(v - 0.80);
    if dot_dist <= 0.185 {
        color = blend_over(color, [255, 255, 255], 1.0);
    }
    if dot_dist <= 0.135 {
        color = blend_over(color, dot_rgb, 1.0);
    }

    color
}

/// Programmatically renders the Audex system tray icon for `state` into a straight-alpha
/// `size x size` 32bpp RGBA buffer (`size * size * 4` bytes).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn render_tray_icon_rgba(state: TrayState, size: u32) -> Vec<u8> {
    // 4x4 supersampling for crisp, deterministic anti-aliased edges at 16px, 32px, and 48px.
    const SUB: usize = 4;
    const INV_SAMPLES: f32 = 1.0 / ((SUB * SUB) as f32);

    if size == 0 {
        return Vec::new();
    }
    let (badge_rgb, dot_rgb) = tray_state_palette(state);
    let total_pixels = (size as usize).saturating_mul(size as usize);
    let mut rgba = vec![0_u8; total_pixels.saturating_mul(4)];
    let inv_size = 1.0 / (size as f32);

    for y in 0..size {
        for x in 0..size {
            let mut acc = [0.0_f32; 4];
            for sy in 0..SUB {
                let v = (y as f32 + (sy as f32 + 0.5) / (SUB as f32)) * inv_size;
                for sx in 0..SUB {
                    let u = (x as f32 + (sx as f32 + 0.5) / (SUB as f32)) * inv_size;
                    let s = sample_tray_icon(u, v, badge_rgb, dot_rgb);
                    for i in 0..4 {
                        acc[i] += s[i];
                    }
                }
            }
            let a = (acc[3] * INV_SAMPLES).clamp(0.0, 1.0);
            let (r, g, b) = if a > f32::EPSILON {
                (
                    (acc[0] * INV_SAMPLES / a).clamp(0.0, 1.0),
                    (acc[1] * INV_SAMPLES / a).clamp(0.0, 1.0),
                    (acc[2] * INV_SAMPLES / a).clamp(0.0, 1.0),
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            let idx = ((y as usize) * (size as usize) + (x as usize)) * 4;
            rgba[idx] = (r * 255.0).round() as u8;
            rgba[idx + 1] = (g * 255.0).round() as u8;
            rgba[idx + 2] = (b * 255.0).round() as u8;
            rgba[idx + 3] = (a * 255.0).round() as u8;
        }
    }

    rgba
}

/// Creates a Win32 `HICON` for `state` from [`render_tray_icon_rgba`].
///
/// Callers should wrap the returned handle in [`OwnedIcon::from_raw`] to guarantee `DestroyIcon`
/// is invoked on drop.
#[allow(clippy::cast_possible_wrap)]
pub fn create_tray_hicon(state: TrayState) -> Result<HICON, UiError> {
    let size = TRAY_ICON_SIZE;
    let rgba = render_tray_icon_rgba(state, size);
    let pixel_count = (size as usize) * (size as usize);
    let mut bgra = vec![0_u8; pixel_count * 4];
    for i in 0..pixel_count {
        let off = i * 4;
        bgra[off] = rgba[off + 2];
        bgra[off + 1] = rgba[off + 1];
        bgra[off + 2] = rgba[off];
        bgra[off + 3] = rgba[off + 3];
    }

    // SAFETY: Passing `None` creates a screen-compatible memory DC.
    let mem_dc = OwnedMemoryDc(unsafe { CreateCompatibleDC(None) });
    if mem_dc.0.is_invalid() {
        return Err(UiError::Windows {
            context: "CreateCompatibleDC",
            source: windows::core::Error::from_thread(),
        });
    }

    let color_bmp =
        create_top_down_dib_section(mem_dc.0, size, size, &bgra, "CreateDIBSection(tray_icon)")?;

    // SAFETY: Creates a valid 1bpp monochrome mask bitmap of matching dimensions.
    let mask_bmp = OwnedBitmap(unsafe { CreateBitmap(size as i32, size as i32, 1, 1, None) });
    if mask_bmp.0.is_invalid() {
        return Err(UiError::Windows {
            context: "CreateBitmap(tray_icon_mask)",
            source: windows::core::Error::from_thread(),
        });
    }

    let icon_info = ICONINFO {
        fIcon: BOOL(1),
        xHotspot: 0,
        yHotspot: 0,
        hbmMask: mask_bmp.0,
        hbmColor: color_bmp.0,
    };

    // SAFETY: `CreateIconIndirect` copies both bitmaps into a new `HICON`; our RAII `OwnedBitmap`
    // guards safely free the temporary bitmaps when this function returns.
    unsafe { CreateIconIndirect(&raw const icon_info) }.map_err(win_err("CreateIconIndirect"))
}

/// Converts straight-alpha RGBA pixels into premultiplied BGRA pixels for Direct2D `ID2D1Bitmap`.
fn rgba_to_premultiplied_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0_u8; rgba.len()];
    for (src, dst) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        let a = u16::from(src[3]);
        dst[0] = u8::try_from((u16::from(src[2]) * a + 127) / 255).unwrap_or(0);
        dst[1] = u8::try_from((u16::from(src[1]) * a + 127) / 255).unwrap_or(0);
        dst[2] = u8::try_from((u16::from(src[0]) * a + 127) / 255).unwrap_or(0);
        dst[3] = src[3];
    }
    out
}

/// Renders all five tray icon states (`Idle`, `Monitoring`, `Listening`, `Transcribing`, `Error`)
/// side-by-side into a deterministic PNG for visual and pixel-baseline verification.
#[allow(clippy::cast_precision_loss)]
pub fn render_tray_states_strip_png() -> Result<Vec<u8>, UiError> {
    const STRIP_W: u32 = 560;
    const STRIP_H: u32 = 112;
    const ICON_PX: u32 = 48;

    let _com = ComGuard::init_mta()?;
    let (wic_factory, wic_bitmap, render_target) =
        create_software_render_target(STRIP_W, STRIP_H, 96.0)?;

    // SAFETY: `DWriteCreateFactory` initializes a shared DirectWrite factory.
    let dwrite: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }
        .map_err(win_err("DWriteCreateFactory"))?;

    // SAFETY: `dwrite` is valid and font/locale are null-terminated UTF-16.
    let label_fmt = unsafe {
        dwrite.CreateTextFormat(
            w!("Segoe UI"),
            None,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            13.0,
            w!("en-US"),
        )
    }
    .map_err(win_err("IDWriteFactory::CreateTextFormat(tray_strip)"))?;

    // SAFETY: `label_fmt` is a valid `IDWriteTextFormat`.
    unsafe {
        label_fmt
            .SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)
            .map_err(win_err("SetTextAlignment"))?;
        label_fmt
            .SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)
            .map_err(win_err("SetParagraphAlignment"))?;
    }

    draw_tray_states_strip(&render_target, &label_fmt, STRIP_W, STRIP_H, ICON_PX)?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, STRIP_W, STRIP_H)
}

#[allow(clippy::cast_precision_loss)]
fn draw_tray_states_strip(
    render_target: &ID2D1RenderTarget,
    label_fmt: &windows::Win32::Graphics::DirectWrite::IDWriteTextFormat,
    width: u32,
    height: u32,
    icon_px: u32,
) -> Result<(), UiError> {
    let card_bg = D2D1_COLOR_F {
        r: 0.97,
        g: 0.98,
        b: 0.99,
        a: 1.0,
    };
    let card_border = D2D1_COLOR_F {
        r: 0.85,
        g: 0.88,
        b: 0.92,
        a: 1.0,
    };
    let text_color = D2D1_COLOR_F {
        r: 0.12,
        g: 0.16,
        b: 0.23,
        a: 1.0,
    };
    let clear_color = D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    // SAFETY: `render_target` is valid and all color structs contain finite floats.
    let bg_brush = unsafe { render_target.CreateSolidColorBrush(&raw const card_bg, None) }
        .map_err(win_err("CreateSolidColorBrush(strip_bg)"))?;
    // SAFETY: `render_target` is valid.
    let border_brush = unsafe { render_target.CreateSolidColorBrush(&raw const card_border, None) }
        .map_err(win_err("CreateSolidColorBrush(strip_border)"))?;
    // SAFETY: `render_target` is valid.
    let text_brush = unsafe { render_target.CreateSolidColorBrush(&raw const text_color, None) }
        .map_err(win_err("CreateSolidColorBrush(strip_text)"))?;

    let bmp_props = D2D1_BITMAP_PROPERTIES {
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
    };
    let icon_size = windows::Win32::Graphics::Direct2D::Common::D2D_SIZE_U {
        width: icon_px,
        height: icon_px,
    };
    let pitch = icon_px * 4;

    let mut d2d_icons = Vec::with_capacity(ALL_TRAY_STATES.len());
    for state in ALL_TRAY_STATES {
        let pbgra = rgba_to_premultiplied_bgra(&render_tray_icon_rgba(state, icon_px));
        // SAFETY: `pbgra` has `icon_px * icon_px * 4` bytes matching `icon_size` and `pitch`.
        let bmp = unsafe {
            render_target.CreateBitmap(
                icon_size,
                Some(pbgra.as_ptr().cast()),
                pitch,
                &raw const bmp_props,
            )
        }
        .map_err(win_err("ID2D1RenderTarget::CreateBitmap(tray_icon)"))?;
        d2d_icons.push((state, bmp));
    }

    let card_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: 4.0,
            top: 4.0,
            right: (width as f32) - 4.0,
            bottom: (height as f32) - 4.0,
        },
        radiusX: 10.0,
        radiusY: 10.0,
    };

    let cell_w = ((width as f32) - 24.0) / (ALL_TRAY_STATES.len() as f32);

    // SAFETY: All D2D resources stay alive across BeginDraw..EndDraw.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target.FillRoundedRectangle(&raw const card_rect, &bg_brush);
        render_target.DrawRoundedRectangle(&raw const card_rect, &border_brush, 1.0, None);

        for (idx, (state, bmp)) in d2d_icons.iter().enumerate() {
            let cell_left = 12.0 + (idx as f32) * cell_w;
            let icon_left = cell_left + (cell_w - (icon_px as f32)) * 0.5;
            let icon_top = 18.0;
            let dst_rect = D2D_RECT_F {
                left: icon_left,
                top: icon_top,
                right: icon_left + (icon_px as f32),
                bottom: icon_top + (icon_px as f32),
            };
            render_target.DrawBitmap(
                bmp,
                Some(&raw const dst_rect),
                1.0,
                D2D1_BITMAP_INTERPOLATION_MODE_LINEAR,
                None,
            );

            let label_rect = D2D_RECT_F {
                left: cell_left,
                top: icon_top + (icon_px as f32) + 8.0,
                right: cell_left + cell_w,
                bottom: (height as f32) - 10.0,
            };
            let wide: Vec<u16> = state.display_label().encode_utf16().collect();
            render_target.DrawText(
                &wide,
                label_fmt,
                &raw const label_rect,
                &text_brush,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }

        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw(tray_strip)"))?;
    }

    Ok(())
}

/// Formats the disabled status header shown at the top of the system tray context menu.
pub fn format_tray_menu_status_header(state: TrayState, mode: ListeningMode) -> String {
    match state {
        TrayState::Idle => "Idle (Off)".to_owned(),
        TrayState::Error => format!("{} \u{2014} Error", mode.display_label()),
        TrayState::Monitoring | TrayState::Listening | TrayState::Transcribing => {
            format!(
                "{} \u{2014} {}",
                mode.display_label(),
                state.display_label()
            )
        }
    }
}

/// Returns the Start/Stop Listening label for the tray context menu based on `state`.
pub const fn format_toggle_listening_label(state: TrayState) -> &'static str {
    match state {
        TrayState::Idle | TrayState::Error => "Start Listening",
        TrayState::Monitoring | TrayState::Listening | TrayState::Transcribing => "Stop Listening",
    }
}

struct TrayWindowContext {
    state: TrayState,
    mode: ListeningMode,
    tooltip: String,
    icon: OwnedIcon,
    taskbar_created_msg: u32,
    show_settings_msg: u32,
    event_tx: Sender<UiEvent>,
    on_command_wakeup: Option<Box<dyn FnMut()>>,
}

/// Live Win32 system tray icon host backed by a hidden top-level window (receiving
/// `WM_POWERBROADCAST` sleep/wake events and `TaskbarCreated` Explorer restart broadcasts).
pub struct Win32TrayHost {
    hwnd: HWND,
    context: Box<TrayWindowContext>,
}

impl Win32TrayHost {
    /// Creates the hidden top-level tray host window and registers the system tray icon via
    /// `Shell_NotifyIconW(NIM_ADD, ...)`. Must be called on the UI message-loop thread.
    pub fn create(
        initial_state: TrayState,
        initial_mode: ListeningMode,
        initial_tooltip: impl Into<String>,
        event_tx: Sender<UiEvent>,
    ) -> Result<Self, UiError> {
        let hinstance = current_hinstance()?;
        register_tray_class(hinstance)?;

        let class_wide = to_wide_null(TRAY_CLASS_NAME);
        let title_wide = to_wide_null("Audex Tray Host");

        // Top-level hidden window (NOT `HWND_MESSAGE`) so Windows delivers `WM_POWERBROADCAST`
        // and `TaskbarCreated` broadcast messages.
        // SAFETY: Class is registered above and UTF-16 strings are null-terminated.
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW,
                PCWSTR(class_wide.as_ptr()),
                PCWSTR(title_wide.as_ptr()),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                0,
                0,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(win_err("CreateWindowExW(AudexTrayHostWindowClass)"))?;

        // SAFETY: `"TaskbarCreated"` and `"Audex.ShowSettings"` are null-terminated UTF-16 strings.
        let taskbar_created_msg = unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) };
        let show_settings_msg = unsafe { RegisterWindowMessageW(w!("Audex.ShowSettings")) };
        let initial_icon = OwnedIcon::from_raw(create_tray_hicon(initial_state)?);
        let tooltip = initial_tooltip.into();

        let mut context = Box::new(TrayWindowContext {
            state: initial_state,
            mode: initial_mode,
            tooltip,
            icon: initial_icon,
            taskbar_created_msg,
            show_settings_msg,
            event_tx,
            on_command_wakeup: None,
        });

        let ctx_ptr = std::ptr::from_mut(&mut *context) as isize;
        // SAFETY: `hwnd` is a freshly created window owned by `Self`; `Drop` clears `GWLP_USERDATA`
        // and destroys `hwnd` before `context` is dropped.
        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, ctx_ptr);
        }

        let host = Self { hwnd, context };
        host.register_notify_icon()?;
        Ok(host)
    }

    /// Returns the underlying Win32 `HWND` used for `PostMessageW` command wakeups.
    pub const fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Registers a callback invoked on the UI thread whenever `WM_AUDEX_COMMAND` is received.
    pub fn set_command_wakeup_handler(&mut self, handler: Box<dyn FnMut()>) {
        self.context.on_command_wakeup = Some(handler);
    }

    /// Updates the system tray icon state, active listening mode, and tooltip text.
    pub fn set_state(
        &mut self,
        state: TrayState,
        mode: ListeningMode,
        tooltip: &str,
    ) -> Result<(), UiError> {
        let new_icon = OwnedIcon::from_raw(create_tray_hicon(state)?);
        self.context.state = state;
        self.context.mode = mode;
        tooltip.clone_into(&mut self.context.tooltip);
        self.context.icon = new_icon;

        let mut data = self.base_notify_data();
        data.uFlags = NIF_ICON | NIF_TIP;
        data.hIcon = self.context.icon.handle();
        copy_wide_fixed(&mut data.szTip, &self.context.tooltip);

        // SAFETY: `data` has valid `cbSize`, `hWnd`, `uID`, `hIcon`, and null-terminated `szTip`.
        if !unsafe { Shell_NotifyIconW(NIM_MODIFY, &raw const data) }.as_bool() {
            // If Explorer restarted and removed our icon before `TaskbarCreated`, re-add it.
            self.register_notify_icon()?;
        }
        Ok(())
    }

    /// Fires a non-blocking Windows tray balloon/toast notification (`NIF_INFO`).
    pub fn show_notification(&mut self, notification: &TrayNotification) -> Result<(), UiError> {
        let mut data = self.base_notify_data();
        data.uFlags = NIF_INFO;
        data.dwInfoFlags = match notification.level {
            NotificationLevel::Info => NIIF_INFO,
            NotificationLevel::Warning => NIIF_WARNING,
            NotificationLevel::Error => NIIF_ERROR,
        };
        copy_wide_fixed(&mut data.szInfoTitle, &notification.title);
        copy_wide_fixed(&mut data.szInfo, &notification.body);

        // SAFETY: `data` is fully initialized with null-terminated UTF-16 `szInfoTitle`/`szInfo`.
        if !unsafe { Shell_NotifyIconW(NIM_MODIFY, &raw const data) }.as_bool() {
            return Err(UiError::Windows {
                context: "Shell_NotifyIconW(NIM_MODIFY/NIF_INFO)",
                source: windows::core::Error::from_thread(),
            });
        }
        Ok(())
    }

    fn base_notify_data(&self) -> NOTIFYICONDATAW {
        NOTIFYICONDATAW {
            cbSize: u32::try_from(size_of::<NOTIFYICONDATAW>()).unwrap_or(0),
            hWnd: self.hwnd,
            uID: TRAY_ICON_UID,
            Anonymous: NOTIFYICONDATAW_0 { uVersion: 0 },
            ..NOTIFYICONDATAW::default()
        }
    }

    fn register_notify_icon(&self) -> Result<(), UiError> {
        let mut data = self.base_notify_data();
        data.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
        data.uCallbackMessage = WM_AUDEX_TRAY;
        data.hIcon = self.context.icon.handle();
        copy_wide_fixed(&mut data.szTip, &self.context.tooltip);

        // SAFETY: `data` has valid `cbSize`, `hWnd`, `uCallbackMessage`, `hIcon`, and `szTip`.
        if !unsafe { Shell_NotifyIconW(NIM_ADD, &raw const data) }.as_bool() {
            return Err(UiError::Windows {
                context: "Shell_NotifyIconW(NIM_ADD)",
                source: windows::core::Error::from_thread(),
            });
        }
        Ok(())
    }
}

impl Drop for Win32TrayHost {
    fn drop(&mut self) {
        let data = self.base_notify_data();
        // SAFETY: Removes our registered icon cleanly from the Windows notification area.
        let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &raw const data) };
        if !self.hwnd.is_invalid() {
            // SAFETY: Detach `GWLP_USERDATA` before destroying `self.hwnd` so no message during
            // `WM_DESTROY` can dereference `self.context` after drop.
            unsafe {
                SetWindowLongPtrW(self.hwnd, GWLP_USERDATA, 0);
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}

fn emit_non_blocking(tx: &Sender<UiEvent>, event: UiEvent) {
    if let Err(err) = tx.try_send(event) {
        warn!(error = %err, "dropping UI event because event channel is full or closed");
    }
}

fn show_tray_context_menu(hwnd: HWND, ctx: &TrayWindowContext) {
    // SAFETY: `CreatePopupMenu` creates a new empty Win32 popup menu.
    let Ok(menu_handle) = (unsafe { CreatePopupMenu() }) else {
        warn!("CreatePopupMenu failed for tray context menu");
        return;
    };
    let menu = OwnedMenu(menu_handle);

    let header = to_wide_null(&format_tray_menu_status_header(ctx.state, ctx.mode));
    let toggle = to_wide_null(format_toggle_listening_label(ctx.state));
    let mode_auto = to_wide_null("Auto-listen (Voice-activated)");
    let mode_always = to_wide_null("Always-on");
    let open_settings = to_wide_null("Open Settings...");
    let open_folder = to_wide_null("Open Output Folder");
    let exit_label = to_wide_null("Exit");

    let active_radio = match ctx.mode {
        ListeningMode::VoiceActivated => u32::try_from(IDM_MODE_AUTO).unwrap_or(0),
        ListeningMode::AlwaysOn => u32::try_from(IDM_MODE_ALWAYS_ON).unwrap_or(0),
    };

    // SAFETY: `menu.0` is a valid `HMENU` and all UTF-16 labels are null-terminated.
    unsafe {
        let _ = AppendMenuW(
            menu.0,
            MF_STRING | MF_GRAYED,
            IDM_STATUS_HEADER,
            PCWSTR(header.as_ptr()),
        );
        let _ = AppendMenuW(menu.0, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu.0,
            MF_STRING,
            IDM_TOGGLE_LISTENING,
            PCWSTR(toggle.as_ptr()),
        );
        let _ = AppendMenuW(menu.0, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu.0, MF_STRING, IDM_MODE_AUTO, PCWSTR(mode_auto.as_ptr()));
        let _ = AppendMenuW(
            menu.0,
            MF_STRING,
            IDM_MODE_ALWAYS_ON,
            PCWSTR(mode_always.as_ptr()),
        );
        let _ = CheckMenuRadioItem(
            menu.0,
            u32::try_from(IDM_MODE_AUTO).unwrap_or(0),
            u32::try_from(IDM_MODE_ALWAYS_ON).unwrap_or(0),
            active_radio,
            MF_BYCOMMAND.0,
        );
        let _ = AppendMenuW(menu.0, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu.0,
            MF_STRING,
            IDM_OPEN_SETTINGS,
            PCWSTR(open_settings.as_ptr()),
        );
        let _ = AppendMenuW(
            menu.0,
            MF_STRING,
            IDM_OPEN_OUTPUT_FOLDER,
            PCWSTR(open_folder.as_ptr()),
        );
        let _ = AppendMenuW(menu.0, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu.0, MF_STRING, IDM_EXIT, PCWSTR(exit_label.as_ptr()));
    }

    let mut cursor = POINT::default();
    // SAFETY: `cursor` is a valid writable `POINT`.
    let _ = unsafe { GetCursorPos(&raw mut cursor) };
    // Per Win32 documentation, call `SetForegroundWindow` before `TrackPopupMenu` so clicking
    // outside the menu dismisses it immediately.
    // SAFETY: `hwnd` and `menu.0` are valid handles on the UI thread.
    unsafe {
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(
            menu.0,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON,
            cursor.x,
            cursor.y,
            Some(0),
            hwnd,
            None,
        );
    }
}

fn readd_tray_icon_after_taskbar_restart(hwnd: HWND, ctx: &TrayWindowContext) {
    let mut data = NOTIFYICONDATAW {
        cbSize: u32::try_from(size_of::<NOTIFYICONDATAW>()).unwrap_or(0),
        hWnd: hwnd,
        uID: TRAY_ICON_UID,
        uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
        uCallbackMessage: WM_AUDEX_TRAY,
        hIcon: ctx.icon.handle(),
        ..NOTIFYICONDATAW::default()
    };
    copy_wide_fixed(&mut data.szTip, &ctx.tooltip);
    // SAFETY: `data` is initialized with valid handles and null-terminated `szTip`.
    let _ = unsafe { Shell_NotifyIconW(NIM_ADD, &raw const data) };
}

fn handle_tray_menu_command(cmd_id: usize, ctx: &TrayWindowContext) -> bool {
    let event = match cmd_id {
        IDM_TOGGLE_LISTENING => UiEvent::ToggleListening,
        IDM_MODE_AUTO => UiEvent::SetMode(ListeningMode::VoiceActivated),
        IDM_MODE_ALWAYS_ON => UiEvent::SetMode(ListeningMode::AlwaysOn),
        IDM_OPEN_SETTINGS => UiEvent::OpenSettings,
        IDM_OPEN_OUTPUT_FOLDER => UiEvent::OpenOutputFolder,
        IDM_EXIT => UiEvent::ExitRequested,
        _ => return false,
    };
    emit_non_blocking(&ctx.event_tx, event);
    true
}

fn register_tray_class(hinstance: HINSTANCE) -> Result<(), UiError> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    register_window_class_once(&REGISTERED, TRAY_CLASS_NAME, hinstance, Some(tray_wnd_proc))
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: `GWLP_USERDATA` holds either `0` or a valid pointer to `TrayWindowContext` owned by
    // `Win32TrayHost` on this same UI thread.
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *mut TrayWindowContext;
    if ptr.is_null() {
        // SAFETY: Standard fallback for messages arriving before context attachment or after drop.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: Pointer is non-null, properly aligned, and exclusively accessed on the UI thread.
    let ctx = unsafe { &mut *ptr };

    if ctx.taskbar_created_msg != 0 && msg == ctx.taskbar_created_msg {
        readd_tray_icon_after_taskbar_restart(hwnd, ctx);
        return LRESULT(0);
    }
    if ctx.show_settings_msg != 0 && msg == ctx.show_settings_msg {
        emit_non_blocking(&ctx.event_tx, UiEvent::OpenSettings);
        return LRESULT(0);
    }

    match msg {
        WM_AUDEX_COMMAND => {
            if let Some(ref mut handler) = ctx.on_command_wakeup {
                handler();
            }
            LRESULT(0)
        }
        WM_AUDEX_TRAY => {
            let mouse_msg = u32::try_from(lparam.0 & 0xFFFF).unwrap_or(0);
            if mouse_msg == WM_RBUTTONUP || mouse_msg == WM_CONTEXTMENU {
                show_tray_context_menu(hwnd, ctx);
            } else if mouse_msg == WM_LBUTTONDBLCLK {
                emit_non_blocking(&ctx.event_tx, UiEvent::OpenSettings);
            }
            LRESULT(0)
        }
        WM_COMMAND => {
            let cmd_id = wparam.0 & 0xFFFF;
            if handle_tray_menu_command(cmd_id, ctx) {
                return LRESULT(0);
            }
            // SAFETY: Delegate unhandled `WM_COMMAND` to `DefWindowProcW`.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_POWERBROADCAST => {
            let power_event = u32::try_from(wparam.0).unwrap_or(0);
            if power_event == PBT_APMSUSPEND {
                emit_non_blocking(&ctx.event_tx, UiEvent::SystemSuspended);
            } else if power_event == PBT_APMRESUMEAUTOMATIC || power_event == PBT_APMRESUMESUSPEND {
                emit_non_blocking(&ctx.event_tx, UiEvent::SystemResumed);
            }
            LRESULT(1)
        }
        // SAFETY: Standard default message handling.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
