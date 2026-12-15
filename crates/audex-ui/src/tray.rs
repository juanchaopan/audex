//! Programmatic 5-state system tray icon renderer, Win32 `Shell_NotifyIconW` host,
//! native right-click context menu, non-blocking tray notifications, and Windows power/taskbar
//! lifecycle handling.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::OnceLock;

use audex_core::config::ListeningMode;
use audex_core::ports::{NotificationAction, NotificationLevel, TrayNotification, TrayState};
use crossbeam_channel::Sender;
use tracing::warn;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D_SIZE_U, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, D2D1_BITMAP_PROPERTIES, D2D1_DRAW_TEXT_OPTIONS_CLIP,
    D2D1_ROUNDED_RECT, ID2D1RenderTarget,
};
use windows::Win32::Graphics::DirectWrite::{DWRITE_MEASURING_MODE_NATURAL, IDWriteTextFormat};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{CreateBitmap, HBRUSH};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIIF_ERROR, NIIF_INFO, NIIF_WARNING, NIM_ADD,
    NIM_DELETE, NIM_MODIFY, NIN_BALLOONUSERCLICK, NOTIFYICONDATAW, NOTIFYICONDATAW_0,
    Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CheckMenuRadioItem, CreateIconIndirect, CreatePopupMenu, CreateWindowExW,
    DefWindowProcW, EndMenu, GetCursorPos, HCURSOR, HICON, ICONINFO, MF_BYCOMMAND, MF_GRAYED,
    MF_SEPARATOR, MF_STRING, PBT_APMRESUMEAUTOMATIC, PBT_APMSUSPEND, PostMessageW, PostQuitMessage,
    RegisterWindowMessageW, SetForegroundWindow, TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RIGHTBUTTON,
    TrackPopupMenu, WM_CLOSE, WM_COMMAND, WM_CONTEXTMENU, WM_DESTROY, WM_ENDSESSION,
    WM_LBUTTONDBLCLK, WM_NCDESTROY, WM_NULL, WM_POWERBROADCAST, WM_QUERYENDSESSION, WM_RBUTTONUP,
    WS_EX_TOOLWINDOW, WS_OVERLAPPEDWINDOW,
};
use windows::core::{BOOL, PCWSTR, w};

use crate::UiEvent;
use crate::win_util::{
    ComGuard, OwnedBitmap, OwnedIcon, OwnedMemoryDc, OwnedMenu, PendingWindowGuard, UiError,
    WM_AUDEX_COMMAND, WM_AUDEX_TRAY, attach_window_context, clone_window_context, copy_wide_fixed,
    create_centered_semibold_text_format, create_dwrite_factory, create_software_render_target,
    create_solid_brush, create_top_down_dib_section, current_hinstance,
    detach_userdata_and_destroy, encode_wic_bitmap_as_png, reclaim_window_context,
    register_window_class_once, to_wide_null, validate_dimensions, win_err,
};

const TRAY_CLASS_NAME: &str = "AudexTrayHostWindowClass";
const TRAY_ICON_UID: u32 = 1;
const TRAY_ICON_SIZE: u32 = 32;

const IDM_STATUS_HEADER: usize = 1000;
const IDM_START_LISTENING: usize = 1001;
const IDM_STOP_LISTENING: usize = 1002;
const IDM_MODE_AUTO: usize = 1003;
const IDM_MODE_ALWAYS_ON: usize = 1004;
const IDM_OPEN_SETTINGS: usize = 1005;
const IDM_OPEN_OUTPUT_FOLDER: usize = 1006;
const IDM_EXIT: usize = 1007;

/// All five Audex system tray icon states in canonical display order.
pub const ALL_TRAY_STATES: [TrayState; 5] = [
    TrayState::Idle,
    TrayState::Monitoring,
    TrayState::Listening,
    TrayState::Transcribing,
    TrayState::Error,
];

const fn tray_state_index(state: TrayState) -> usize {
    match state {
        TrayState::Idle => 0,
        TrayState::Monitoring => 1,
        TrayState::Listening => 2,
        TrayState::Transcribing => 3,
        TrayState::Error => 4,
    }
}

/// Returns `(badge_rgb, status_dot_rgb)` matching `.docs/design/screens/tray-menu-states.png`.
const fn tray_state_palette(state: TrayState) -> ([u8; 3], [u8; 3]) {
    match state {
        TrayState::Idle => ([0x52, 0x52, 0x5b], [0xa1, 0xa1, 0xaa]),
        TrayState::Monitoring => ([0x00, 0x67, 0xc0], [0x38, 0xbd, 0xf8]),
        TrayState::Listening => ([0x0f, 0x7b, 0x0f], [0x4a, 0xde, 0x80]),
        TrayState::Transcribing => ([0x08, 0x91, 0xb2], [0x22, 0xd3, 0xee]),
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

/// Creates a Win32 `HICON` of `size x size` pixels for `state` from [`render_tray_icon_rgba`].
///
/// Callers should wrap the returned handle in [`OwnedIcon::from_raw`] to guarantee `DestroyIcon`
/// is invoked on drop.
#[allow(clippy::cast_possible_wrap)]
pub fn create_tray_hicon_sized(state: TrayState, size: u32) -> Result<HICON, UiError> {
    validate_dimensions(size, size)?;
    let mut bgra = render_tray_icon_rgba(state, size);
    // Swap R and B channels in place (RGBA -> BGRA) without allocating a second pixel buffer.
    for px in bgra.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }

    let mem_dc = OwnedMemoryDc::create_screen_compatible()?;
    let color_bmp =
        create_top_down_dib_section(mem_dc.0, size, size, &bgra, "CreateDIBSection(tray_icon)")?;

    // Windows 1bpp bitmaps require WORD-aligned (2-byte) scanlines; zeroing the AND mask avoids
    // uninitialized GDI memory when alpha comes from the 32bpp color DIB.
    let mask_stride = (size as usize).div_ceil(16) * 2;
    let mask_bits = vec![0_u8; mask_stride * (size as usize)];
    // SAFETY: `mask_bits` holds `mask_stride * size` zeroed bytes for a `size x size` 1bpp bitmap.
    let mask_bmp = OwnedBitmap(unsafe {
        CreateBitmap(
            size as i32,
            size as i32,
            1,
            1,
            Some(mask_bits.as_ptr().cast()),
        )
    });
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

/// Creates a Win32 `HICON` for `state` at the standard tray size (`32x32`).
///
/// Callers should wrap the returned handle in [`OwnedIcon::from_raw`] to guarantee `DestroyIcon`
/// is invoked on drop.
pub fn create_tray_hicon(state: TrayState) -> Result<HICON, UiError> {
    create_tray_hicon_sized(state, TRAY_ICON_SIZE)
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
pub fn render_tray_states_strip_png() -> Result<Vec<u8>, UiError> {
    const STRIP_W: u32 = 560;
    const STRIP_H: u32 = 112;
    const ICON_PX: u32 = 48;

    let _com = ComGuard::init_mta()?;
    let (wic_factory, wic_bitmap, render_target) =
        create_software_render_target(STRIP_W, STRIP_H, 96.0)?;

    let dwrite = create_dwrite_factory()?;
    let label_fmt = create_centered_semibold_text_format(&dwrite, 13.0)?;

    draw_tray_states_strip(&render_target, &label_fmt, STRIP_W, STRIP_H, ICON_PX)?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, STRIP_W, STRIP_H)
}

#[allow(clippy::cast_precision_loss)]
fn draw_tray_states_strip(
    render_target: &ID2D1RenderTarget,
    label_fmt: &IDWriteTextFormat,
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

    let bg_brush = create_solid_brush(render_target, card_bg, "strip_bg")?;
    let border_brush = create_solid_brush(render_target, card_border, "strip_border")?;
    let text_brush = create_solid_brush(render_target, text_color, "strip_text")?;

    let bmp_props = D2D1_BITMAP_PROPERTIES {
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
    };
    let icon_size = D2D_SIZE_U {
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

const fn listening_action_menu_item(state: TrayState) -> (usize, &'static str) {
    match state {
        TrayState::Idle | TrayState::Error => (IDM_START_LISTENING, "Start Listening"),
        TrayState::Monitoring | TrayState::Listening | TrayState::Transcribing => {
            (IDM_STOP_LISTENING, "Stop Listening")
        }
    }
}

/// Returns the Start/Stop Listening label for the tray context menu based on `state`.
pub const fn format_toggle_listening_label(state: TrayState) -> &'static str {
    listening_action_menu_item(state).1
}

struct TrayWindowContext {
    state: TrayState,
    mode: ListeningMode,
    tooltip: String,
    active_notification_action: Option<NotificationAction>,
    icons: [OwnedIcon; 5],
    taskbar_created_msg: u32,
    show_settings_msg: u32,
    event_tx: Sender<UiEvent>,
}

impl TrayWindowContext {
    fn current_icon_handle(&self) -> HICON {
        self.icons[tray_state_index(self.state)].handle()
    }
}

/// Live Win32 system tray icon host backed by a hidden top-level window (receiving
/// `WM_POWERBROADCAST` sleep/wake events and `TaskbarCreated` Explorer restart broadcasts).
pub struct Win32TrayHost {
    hwnd: HWND,
    context: Rc<RefCell<TrayWindowContext>>,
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

        let mut guard = PendingWindowGuard::new(hwnd);

        // SAFETY: `"TaskbarCreated"` and `"Audex.ShowSettings"` are null-terminated UTF-16 strings.
        let taskbar_created_msg = unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) };
        let show_settings_msg = unsafe { RegisterWindowMessageW(w!("Audex.ShowSettings")) };
        let icons = [
            OwnedIcon::from_raw(create_tray_hicon(TrayState::Idle)?),
            OwnedIcon::from_raw(create_tray_hicon(TrayState::Monitoring)?),
            OwnedIcon::from_raw(create_tray_hicon(TrayState::Listening)?),
            OwnedIcon::from_raw(create_tray_hicon(TrayState::Transcribing)?),
            OwnedIcon::from_raw(create_tray_hicon(TrayState::Error)?),
        ];
        let tooltip = initial_tooltip.into();

        let context = Rc::new(RefCell::new(TrayWindowContext {
            state: initial_state,
            mode: initial_mode,
            tooltip,
            active_notification_action: None,
            icons,
            taskbar_created_msg,
            show_settings_msg,
            event_tx,
        }));

        let hwnd = guard.disarm();
        attach_window_context(hwnd, &context);

        let host = Self { hwnd, context };
        host.register_notify_icon()?;
        Ok(host)
    }

    /// Returns the underlying Win32 `HWND` used for `PostMessageW` command wakeups.
    pub const fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Updates the active listening mode reflected in the tray right-click context menu.
    pub fn set_mode(&mut self, mode: ListeningMode) {
        self.context.borrow_mut().mode = mode;
    }

    /// Updates the system tray icon state, active listening mode, and tooltip text.
    pub fn set_state(
        &mut self,
        state: TrayState,
        mode: ListeningMode,
        tooltip: &str,
    ) -> Result<(), UiError> {
        let (icon_handle, tooltip_copy) = {
            let mut ctx = self.context.borrow_mut();
            ctx.state = state;
            ctx.mode = mode;
            tooltip.clone_into(&mut ctx.tooltip);
            (ctx.current_icon_handle(), ctx.tooltip.clone())
        };

        let mut data = base_notify_data(self.hwnd);
        data.uFlags = NIF_ICON | NIF_TIP;
        data.hIcon = icon_handle;
        copy_wide_fixed(&mut data.szTip, &tooltip_copy);

        // SAFETY: `data` has valid `cbSize`, `hWnd`, `uID`, `hIcon`, and null-terminated `szTip`;
        // no `RefCell` borrow is held across this Win32 call.
        if !unsafe { Shell_NotifyIconW(NIM_MODIFY, &raw const data) }.as_bool() {
            // If Explorer restarted and removed our icon before `TaskbarCreated`, re-add it.
            self.register_notify_icon()?;
        }
        Ok(())
    }

    /// Fires a non-blocking Windows tray balloon/toast notification (`NIF_INFO`) and updates the
    /// active notification click target (clearing any previous target when `notification.action`
    /// is `None`).
    pub fn show_notification(&mut self, notification: &TrayNotification) -> Result<(), UiError> {
        // Clear any earlier transcript click target before calling into the Shell so a failed
        // notification can never leave a stale file clickable, and release the borrow before Win32.
        self.context.borrow_mut().active_notification_action = None;

        let mut data = base_notify_data(self.hwnd);
        data.uFlags = NIF_INFO;
        data.dwInfoFlags = match notification.level {
            NotificationLevel::Info => NIIF_INFO,
            NotificationLevel::Warning => NIIF_WARNING,
            NotificationLevel::Error => NIIF_ERROR,
        };
        copy_wide_fixed(&mut data.szInfoTitle, &notification.title);
        copy_wide_fixed(&mut data.szInfo, &notification.body);

        // SAFETY: `data` is fully initialized with null-terminated UTF-16 `szInfoTitle`/`szInfo`;
        // no `RefCell` borrow is held across this Win32 call.
        if !unsafe { Shell_NotifyIconW(NIM_MODIFY, &raw const data) }.as_bool() {
            return Err(UiError::Windows {
                context: "Shell_NotifyIconW(NIM_MODIFY/NIF_INFO)",
                source: windows::core::Error::from_thread(),
            });
        }

        self.context
            .borrow_mut()
            .active_notification_action
            .clone_from(&notification.action);
        Ok(())
    }

    fn register_notify_icon(&self) -> Result<(), UiError> {
        let (icon_handle, tooltip_copy) = {
            let ctx = self.context.borrow();
            (ctx.current_icon_handle(), ctx.tooltip.clone())
        };
        add_notify_icon(self.hwnd, icon_handle, &tooltip_copy)
    }
}

impl Drop for Win32TrayHost {
    fn drop(&mut self) {
        let data = base_notify_data(self.hwnd);
        // SAFETY: Removes our registered icon cleanly from the Windows notification area.
        let _ = unsafe { Shell_NotifyIconW(NIM_DELETE, &raw const data) };
        detach_userdata_and_destroy::<TrayWindowContext>(self.hwnd);
    }
}

fn base_notify_data(hwnd: HWND) -> NOTIFYICONDATAW {
    NOTIFYICONDATAW {
        cbSize: u32::try_from(size_of::<NOTIFYICONDATAW>()).unwrap_or(0),
        hWnd: hwnd,
        uID: TRAY_ICON_UID,
        Anonymous: NOTIFYICONDATAW_0 { uVersion: 0 },
        ..NOTIFYICONDATAW::default()
    }
}

fn add_notify_icon(hwnd: HWND, icon: HICON, tooltip: &str) -> Result<(), UiError> {
    let mut data = base_notify_data(hwnd);
    data.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    data.uCallbackMessage = WM_AUDEX_TRAY;
    data.hIcon = icon;
    copy_wide_fixed(&mut data.szTip, tooltip);

    // SAFETY: `data` has valid `cbSize`, `hWnd`, `uCallbackMessage`, `hIcon`, and `szTip`.
    if !unsafe { Shell_NotifyIconW(NIM_ADD, &raw const data) }.as_bool() {
        return Err(UiError::Windows {
            context: "Shell_NotifyIconW(NIM_ADD)",
            source: windows::core::Error::from_thread(),
        });
    }
    Ok(())
}

fn emit_non_blocking(tx: &Sender<UiEvent>, event: UiEvent) {
    if let Err(err) = tx.try_send(event) {
        warn!(error = %err, "dropping UI event because event channel is full or closed");
    }
}

fn request_graceful_exit(event_tx: &Sender<UiEvent>) {
    // SAFETY: `EndMenu` safely dismisses any active modal popup menu on the calling UI thread
    // so `TrackPopupMenu` exits immediately and does not stall `run_desktop_ui_loop` shutdown.
    let _ = unsafe { EndMenu() };
    if let Err(err) = event_tx.try_send(UiEvent::ExitRequested) {
        warn!(
            error = %err,
            "UI event channel is full or closed during graceful exit; posting WM_QUIT directly"
        );
        // SAFETY: `PostQuitMessage(0)` posts `WM_QUIT` to the current UI thread's message queue
        // so `GetMessageW` exits cleanly even when `event_tx` is saturated or disconnected.
        unsafe { PostQuitMessage(0) };
    }
}

fn show_tray_context_menu(hwnd: HWND, state: TrayState, mode: ListeningMode) {
    // SAFETY: `CreatePopupMenu` creates a new empty Win32 popup menu.
    let Ok(menu_handle) = (unsafe { CreatePopupMenu() }) else {
        warn!("CreatePopupMenu failed for tray context menu");
        return;
    };
    let menu = OwnedMenu(menu_handle);

    let header = to_wide_null(&format_tray_menu_status_header(state, mode));
    let (listening_cmd_id, listening_label) = listening_action_menu_item(state);
    let toggle = to_wide_null(listening_label);
    let mode_auto = to_wide_null("Auto-listen (Voice-activated)");
    let mode_always = to_wide_null("Always-on");
    let open_settings = to_wide_null("Open Settings...");
    let open_folder = to_wide_null("Open Output Folder");
    let exit_label = to_wide_null("Exit");

    let active_radio = match mode {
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
        let _ = AppendMenuW(menu.0, MF_STRING, listening_cmd_id, PCWSTR(toggle.as_ptr()));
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
    // Per Windows KB135788, call `SetForegroundWindow` before `TrackPopupMenu` and post `WM_NULL`
    // immediately after so clicking outside the menu dismisses it reliably. No `RefCell` borrow is
    // held while `TrackPopupMenu` runs its modal message loop.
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
        let _ = PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0));
    }
}

fn handle_tray_menu_command(cmd_id: usize, event_tx: &Sender<UiEvent>) -> bool {
    let event = match cmd_id {
        IDM_START_LISTENING => UiEvent::StartListening,
        IDM_STOP_LISTENING => UiEvent::StopListening,
        IDM_MODE_AUTO => UiEvent::SetMode(ListeningMode::VoiceActivated),
        IDM_MODE_ALWAYS_ON => UiEvent::SetMode(ListeningMode::AlwaysOn),
        IDM_OPEN_SETTINGS => UiEvent::OpenSettings,
        IDM_OPEN_OUTPUT_FOLDER => UiEvent::OpenOutputFolder(None),
        IDM_EXIT => UiEvent::ExitRequested,
        _ => return false,
    };
    emit_non_blocking(event_tx, event);
    true
}

fn register_tray_class(hinstance: HINSTANCE) -> Result<(), UiError> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    register_window_class_once(
        &REGISTERED,
        TRAY_CLASS_NAME,
        hinstance,
        Some(tray_wnd_proc),
        HCURSOR::default(),
        HBRUSH::default(),
    )
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCDESTROY {
        reclaim_window_context::<TrayWindowContext>(hwnd);
        // SAFETY: Standard default teardown after reclaiming `GWLP_USERDATA`.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }

    let Some(ctx_rc) = clone_window_context::<TrayWindowContext>(hwnd) else {
        // SAFETY: Standard fallback for messages arriving before context attachment or after drop.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    };

    // Copy lightweight metadata inside a strictly scoped borrow and release it before any Win32
    // call (especially modal `TrackPopupMenu` or `DefWindowProcW`).
    let (taskbar_created_msg, show_settings_msg, event_tx) = {
        let Ok(ctx) = ctx_rc.try_borrow() else {
            // SAFETY: Re-entrant call while borrowed; delegate safely to default proc.
            return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
        };
        (
            ctx.taskbar_created_msg,
            ctx.show_settings_msg,
            ctx.event_tx.clone(),
        )
    };

    if taskbar_created_msg != 0 && msg == taskbar_created_msg {
        let icon_and_tip = ctx_rc
            .try_borrow()
            .ok()
            .map(|ctx| (ctx.current_icon_handle(), ctx.tooltip.clone()));
        if let Some((icon_handle, tooltip)) = icon_and_tip
            && let Err(err) = add_notify_icon(hwnd, icon_handle, &tooltip)
        {
            warn!(
                error = %err,
                "failed to re-register system tray icon after Explorer restart"
            );
        }
        return LRESULT(0);
    }
    if show_settings_msg != 0 && msg == show_settings_msg {
        emit_non_blocking(&event_tx, UiEvent::OpenSettings);
        return LRESULT(0);
    }

    match msg {
        WM_AUDEX_COMMAND => LRESULT(0),
        WM_AUDEX_TRAY => {
            let mouse_msg = u32::try_from(lparam.0 & 0xFFFF).unwrap_or(0);
            if mouse_msg == WM_RBUTTONUP || mouse_msg == WM_CONTEXTMENU {
                let menu_state = ctx_rc.try_borrow().ok().map(|ctx| (ctx.state, ctx.mode));
                if let Some((state, mode)) = menu_state {
                    show_tray_context_menu(hwnd, state, mode);
                }
            } else if mouse_msg == WM_LBUTTONDBLCLK {
                emit_non_blocking(&event_tx, UiEvent::OpenSettings);
            } else if mouse_msg == NIN_BALLOONUSERCLICK {
                let action = ctx_rc
                    .try_borrow()
                    .ok()
                    .and_then(|ctx| ctx.active_notification_action.clone());
                if let Some(NotificationAction::RevealTranscript(path)) = action {
                    emit_non_blocking(&event_tx, UiEvent::OpenTranscriptFile(path));
                }
            }
            LRESULT(0)
        }
        WM_COMMAND => {
            let cmd_id = wparam.0 & 0xFFFF;
            if handle_tray_menu_command(cmd_id, &event_tx) {
                return LRESULT(0);
            }
            // SAFETY: Delegate unhandled `WM_COMMAND` to `DefWindowProcW`.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_CLOSE => {
            request_graceful_exit(&event_tx);
            LRESULT(0)
        }
        WM_QUERYENDSESSION => LRESULT(1),
        WM_ENDSESSION => {
            if wparam.0 != 0 {
                request_graceful_exit(&event_tx);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            // Normal `Win32TrayHost::drop` detaches `GWLP_USERDATA` before `DestroyWindow`, so
            // `WM_DESTROY` only reaches this branch on external destruction. Emit directly and post
            // a single `WM_QUIT` to avoid double `PostQuitMessage(0)` when `event_tx` is full/closed.
            emit_non_blocking(&event_tx, UiEvent::ExitRequested);
            // SAFETY: The tray host window was destroyed externally outside `Win32TrayHost::drop`;
            // post `WM_QUIT` so `GetMessageW` never stays alive without a tray host window.
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        WM_POWERBROADCAST => {
            let power_event = u32::try_from(wparam.0).unwrap_or(0);
            if power_event == PBT_APMSUSPEND {
                emit_non_blocking(&event_tx, UiEvent::SystemSuspended);
            } else if power_event == PBT_APMRESUMEAUTOMATIC {
                // Handle `PBT_APMRESUMEAUTOMATIC` only (Windows always fires it on every resume;
                // also handling `PBT_APMRESUMESUSPEND` would emit duplicate events on interactive wake).
                emit_non_blocking(&event_tx, UiEvent::SystemResumed);
            }
            LRESULT(1)
        }
        // SAFETY: Standard default message handling.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

#[cfg(test)]
mod tests {
    use crossbeam_channel::{TryRecvError, bounded};
    use windows::Win32::UI::WindowsAndMessaging::{
        DestroyWindow, IsWindow, MSG, PM_REMOVE, PeekMessageW, SendMessageW, WM_PAINT, WM_QUIT,
    };

    use super::*;

    fn drain_wm_quit() -> bool {
        let mut msg = MSG::default();
        let mut saw_quit = false;
        // Win32 synthesizes `WM_QUIT` only after all posted messages ahead of it on the thread
        // queue have been removed, so drain queued messages first (stopping on `WM_PAINT` to avoid
        // spinning on an unvalidated paint rect).
        for _ in 0..256 {
            // SAFETY: `PeekMessageW` with `None` HWND safely inspects and removes pending
            // messages on the current test thread.
            if !unsafe { PeekMessageW(&raw mut msg, None, 0, 0, PM_REMOVE) }.as_bool() {
                break;
            }
            if msg.message == WM_QUIT {
                saw_quit = true;
            } else if msg.message == WM_PAINT {
                break;
            }
        }
        // SAFETY: Final explicit `WM_QUIT` range check in case `WM_PAINT` interrupted the loop.
        while unsafe { PeekMessageW(&raw mut msg, None, WM_QUIT, WM_QUIT, PM_REMOVE) }.as_bool() {
            saw_quit = true;
        }
        saw_quit
    }

    #[test]
    fn listening_menu_item_uses_distinct_command_ids_for_start_and_stop() {
        assert_eq!(
            listening_action_menu_item(TrayState::Idle),
            (IDM_START_LISTENING, "Start Listening")
        );
        assert_eq!(
            listening_action_menu_item(TrayState::Error),
            (IDM_START_LISTENING, "Start Listening")
        );
        assert_eq!(
            listening_action_menu_item(TrayState::Monitoring),
            (IDM_STOP_LISTENING, "Stop Listening")
        );
        assert_eq!(
            listening_action_menu_item(TrayState::Listening),
            (IDM_STOP_LISTENING, "Stop Listening")
        );
        assert_eq!(
            listening_action_menu_item(TrayState::Transcribing),
            (IDM_STOP_LISTENING, "Stop Listening")
        );
    }

    #[test]
    fn tray_menu_commands_emit_explicit_start_and_stop_listening_events() {
        let (tx, rx) = bounded(8);

        assert!(handle_tray_menu_command(IDM_START_LISTENING, &tx));
        assert_eq!(rx.try_recv(), Ok(UiEvent::StartListening));

        assert!(handle_tray_menu_command(IDM_STOP_LISTENING, &tx));
        assert_eq!(rx.try_recv(), Ok(UiEvent::StopListening));

        assert!(!handle_tray_menu_command(9999, &tx));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn wm_close_emits_exit_requested_and_keeps_tray_window_alive() {
        let _ = drain_wm_quit();
        let (tx, rx) = bounded(4);
        let host = Win32TrayHost::create(
            TrayState::Idle,
            ListeningMode::VoiceActivated,
            "Audex — Test",
            tx.clone(),
        )
        .expect("create tray host");
        let hwnd = host.hwnd();

        // SAFETY: `hwnd` is a live `Win32TrayHost` window on the current thread.
        let result = unsafe { SendMessageW(hwnd, WM_CLOSE, Some(WPARAM(0)), Some(LPARAM(0))) };
        assert_eq!(result, LRESULT(0));
        assert_eq!(rx.try_recv(), Ok(UiEvent::ExitRequested));
        // SAFETY: `IsWindow` safely validates whether `hwnd` is still alive.
        assert!(
            unsafe { IsWindow(Some(hwnd)) }.as_bool(),
            "WM_CLOSE must not destroy the tray host window via DefWindowProcW"
        );
        assert!(
            !drain_wm_quit(),
            "WM_CLOSE must not post WM_QUIT when event_tx accepted ExitRequested"
        );

        drop(host);
        // SAFETY: `IsWindow` safely verifies the window was destroyed on normal Drop.
        assert!(!unsafe { IsWindow(Some(hwnd)) }.as_bool());
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
        assert!(!drain_wm_quit());
    }

    #[test]
    fn wm_close_posts_wm_quit_fallback_when_event_channel_is_full_or_closed() {
        // Case 1: event channel is full.
        let _ = drain_wm_quit();
        let (full_tx, full_rx) = bounded(1);
        full_tx
            .try_send(UiEvent::OpenSettings)
            .expect("saturate event channel");
        let full_host = Win32TrayHost::create(
            TrayState::Idle,
            ListeningMode::VoiceActivated,
            "Audex — Full Channel Test",
            full_tx,
        )
        .expect("create tray host with full channel");

        // SAFETY: `full_host.hwnd()` is a live window on the current thread.
        let full_res =
            unsafe { SendMessageW(full_host.hwnd(), WM_CLOSE, Some(WPARAM(0)), Some(LPARAM(0))) };
        assert_eq!(full_res, LRESULT(0));
        assert!(
            drain_wm_quit(),
            "WM_CLOSE must post WM_QUIT fallback when event channel is full"
        );
        assert_eq!(full_rx.try_recv(), Ok(UiEvent::OpenSettings));
        assert_eq!(full_rx.try_recv(), Err(TryRecvError::Empty));
        drop(full_host);
        assert!(!drain_wm_quit());

        // Case 2: event channel receiver is dropped/closed.
        let _ = drain_wm_quit();
        let (closed_tx, closed_rx) = bounded(1);
        let closed_host = Win32TrayHost::create(
            TrayState::Idle,
            ListeningMode::VoiceActivated,
            "Audex — Closed Channel Test",
            closed_tx,
        )
        .expect("create tray host with closed channel");
        drop(closed_rx);

        // SAFETY: `closed_host.hwnd()` is a live window on the current thread.
        let closed_res = unsafe {
            SendMessageW(
                closed_host.hwnd(),
                WM_CLOSE,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
        };
        assert_eq!(closed_res, LRESULT(0));
        assert!(
            drain_wm_quit(),
            "WM_CLOSE must post WM_QUIT fallback when event channel is closed"
        );
        drop(closed_host);
        assert!(!drain_wm_quit());
    }

    #[test]
    fn wm_queryendsession_returns_true_and_wm_endsession_respects_wparam() {
        let _ = drain_wm_quit();
        let (tx, rx) = bounded(4);
        let host = Win32TrayHost::create(
            TrayState::Monitoring,
            ListeningMode::VoiceActivated,
            "Audex — Session End Test",
            tx.clone(),
        )
        .expect("create tray host");
        let hwnd = host.hwnd();

        // SAFETY: `hwnd` is a live `Win32TrayHost` window on the current thread.
        let query_res =
            unsafe { SendMessageW(hwnd, WM_QUERYENDSESSION, Some(WPARAM(0)), Some(LPARAM(0))) };
        assert_eq!(
            query_res,
            LRESULT(1),
            "WM_QUERYENDSESSION must return TRUE (1)"
        );
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));

        // Canceled session end (`WPARAM(0)`) must not request exit.
        // SAFETY: `hwnd` is a live `Win32TrayHost` window on the current thread.
        let cancel_res =
            unsafe { SendMessageW(hwnd, WM_ENDSESSION, Some(WPARAM(0)), Some(LPARAM(0))) };
        assert_eq!(cancel_res, LRESULT(0));
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));
        assert!(!drain_wm_quit());

        // Active session end (`WPARAM(1)`) must emit `UiEvent::ExitRequested`.
        // SAFETY: `hwnd` is a live `Win32TrayHost` window on the current thread.
        let end_res =
            unsafe { SendMessageW(hwnd, WM_ENDSESSION, Some(WPARAM(1)), Some(LPARAM(0))) };
        assert_eq!(end_res, LRESULT(0));
        assert_eq!(rx.try_recv(), Ok(UiEvent::ExitRequested));
        assert!(!drain_wm_quit());

        drop(host);
        assert!(!drain_wm_quit());
    }

    #[test]
    fn external_destroy_emits_exit_and_posts_wm_quit_while_normal_drop_does_not() {
        // Normal drop must not emit `ExitRequested` or post `WM_QUIT`.
        let _ = drain_wm_quit();
        let (normal_tx, normal_rx) = bounded(4);
        let normal_host = Win32TrayHost::create(
            TrayState::Idle,
            ListeningMode::VoiceActivated,
            "Audex — Normal Drop Test",
            normal_tx.clone(),
        )
        .expect("create tray host for normal drop");
        drop(normal_host);
        assert_eq!(
            normal_rx.try_recv(),
            Err(TryRecvError::Empty),
            "normal Drop must not emit UiEvent::ExitRequested"
        );
        assert!(
            !drain_wm_quit(),
            "normal Drop must not post WM_QUIT to the thread queue"
        );

        // External `DestroyWindow` outside Drop must emit `ExitRequested` and post `WM_QUIT`.
        let _ = drain_wm_quit();
        let (ext_tx, ext_rx) = bounded(4);
        let ext_host = Win32TrayHost::create(
            TrayState::Idle,
            ListeningMode::VoiceActivated,
            "Audex — External Destroy Test",
            ext_tx.clone(),
        )
        .expect("create tray host for external destroy");
        let hwnd = ext_host.hwnd();

        // SAFETY: Simulating external Win32 destruction of the tray window on its owning thread.
        unsafe { DestroyWindow(hwnd) }.expect("external DestroyWindow should succeed");
        assert_eq!(
            ext_rx.try_recv(),
            Ok(UiEvent::ExitRequested),
            "unexpected WM_DESTROY must emit UiEvent::ExitRequested"
        );
        assert!(
            drain_wm_quit(),
            "unexpected WM_DESTROY must post WM_QUIT to terminate the UI loop"
        );

        // Dropping the Rust wrapper afterwards must remain clean and idempotent.
        drop(ext_host);
        assert_eq!(ext_rx.try_recv(), Err(TryRecvError::Empty));
        assert!(!drain_wm_quit());
    }

    #[test]
    fn transcribing_tray_icon_uses_cool_cyan_palette_and_error_remains_red() {
        let transcribing = render_tray_icon_rgba(TrayState::Transcribing, 32);
        let mut cyan_pixels = 0usize;
        let mut amber_pixels = 0usize;
        for px in transcribing.as_chunks::<4>().0 {
            let [r, g, b, a] = *px;
            if a == 0 {
                continue;
            }
            if b > r.saturating_add(40) && g > r.saturating_add(40) {
                cyan_pixels += 1;
            }
            if r > b.saturating_add(40) {
                amber_pixels += 1;
            }
        }
        assert!(
            cyan_pixels > 100,
            "Transcribing tray icon must render cool cyan/teal pixels, found {cyan_pixels}"
        );
        assert_eq!(
            amber_pixels, 0,
            "Transcribing tray icon must contain zero amber/orange pixels"
        );

        let error = render_tray_icon_rgba(TrayState::Error, 32);
        let red_pixels = error
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| {
                let [r, g, b, a] = **px;
                a > 0 && r > g.saturating_add(80) && r > b.saturating_add(80)
            })
            .count();
        assert!(
            red_pixels > 100,
            "Error tray icon must remain red-dominant, found {red_pixels}"
        );
    }

    #[test]
    fn balloon_click_emits_latest_transcript_path_and_clears_on_non_transcript_notifications() {
        use std::path::PathBuf;

        let (tx, rx) = bounded(8);
        let mut host = Win32TrayHost::create(
            TrayState::Monitoring,
            ListeningMode::VoiceActivated,
            "Audex — Clickable Notification Test",
            tx,
        )
        .expect("create tray host");
        let hwnd = host.hwnd();

        let send_balloon_click = || {
            let click_lparam = LPARAM(isize::try_from(NIN_BALLOONUSERCLICK).expect("u32 fits"));
            // SAFETY: `hwnd` is a live `Win32TrayHost` window on the current thread.
            unsafe { SendMessageW(hwnd, WM_AUDEX_TRAY, Some(WPARAM(0)), Some(click_lparam)) }
        };

        // Before any notification is shown, clicking emits nothing.
        assert_eq!(send_balloon_click(), LRESULT(0));
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));

        // 1. Transcript Saved sets the click target.
        let path1 = PathBuf::from(r"C:\Users\tester\Documents\Audex Transcripts\first.txt");
        host.show_notification(&TrayNotification {
            level: NotificationLevel::Info,
            title: "Transcript Saved".to_owned(),
            body: "Saved transcript: first.txt".to_owned(),
            action: Some(NotificationAction::RevealTranscript(path1.clone())),
        })
        .expect("show first Transcript Saved notification");
        assert_eq!(send_balloon_click(), LRESULT(0));
        assert_eq!(rx.try_recv(), Ok(UiEvent::OpenTranscriptFile(path1)));

        // 2. A newer Transcript Saved replaces the click target.
        let path2 = PathBuf::from(r"C:\Users\tester\Documents\Audex Transcripts\second.txt");
        host.show_notification(&TrayNotification {
            level: NotificationLevel::Info,
            title: "Transcript Saved".to_owned(),
            body: "Saved transcript: second.txt".to_owned(),
            action: Some(NotificationAction::RevealTranscript(path2.clone())),
        })
        .expect("show second Transcript Saved notification");
        assert_eq!(send_balloon_click(), LRESULT(0));
        assert_eq!(rx.try_recv(), Ok(UiEvent::OpenTranscriptFile(path2)));

        // 3. Any non-transcript notification clears the stored target so stale files never open.
        host.show_notification(&TrayNotification::new(
            NotificationLevel::Warning,
            "Audio Device Disconnected",
            "Microphone disconnected.",
        ))
        .expect("show non-transcript notification");
        assert_eq!(send_balloon_click(), LRESULT(0));
        assert_eq!(rx.try_recv(), Err(TryRecvError::Empty));

        drop(host);
    }
}
