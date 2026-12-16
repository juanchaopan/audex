//! Direct2D/DirectWrite floating subtitle overlay: deterministic WARP offscreen renderer,
//! headless [`WarpOverlayPresenter`], and live click-through Win32 layered overlay window.

use std::sync::OnceLock;

use audex_core::config::{
    DEFAULT_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE, MIN_SUBTITLE_FONT_SIZE,
};
use audex_core::ports::{
    MAX_SUBTITLE_LINES, OverlayPresenter, PortError, SpeakerLabel, SubtitleLine, SubtitleRenderer,
    SubtitleSnapshot,
};
use windows::Foundation::Numerics::Vector2;
use windows::Win32::Foundation::{
    COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{D2D_RECT_F, D2D1_COLOR_F};
use windows::Win32::Graphics::Direct2D::{
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_ELLIPSE, D2D1_ROUNDED_RECT, ID2D1Factory, ID2D1RenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_ITALIC, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_HIT_TEST_METRICS,
    DWRITE_MEASURING_MODE_NATURAL, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_NO_WRAP, DWRITE_WORD_WRAPPING_WRAP, IDWriteFactory, IDWriteTextFormat,
    IDWriteTextLayout,
};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BLENDFUNCTION, HBRUSH, SelectObject,
};
use windows::Win32::Graphics::Imaging::{IWICBitmap, IWICImagingFactory};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, HCURSOR, SW_HIDE, SW_SHOWNOACTIVATE,
    ShowWindow, ULW_ALPHA, UpdateLayeredWindow, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::{PCWSTR, w};

use crate::win_util::{
    ComGuard, MAX_DPI, MIN_DPI, OwnedBitmap, OwnedMemoryDc, PendingWindowGuard, UiError,
    checked_rgba_layout, create_centered_semibold_text_format, create_d2d_factory,
    create_dwrite_factory, create_software_render_target,
    create_software_render_target_with_factories, create_solid_brush,
    create_top_down_dib_section_raw, create_wic_factory, current_hinstance,
    encode_wic_bitmap_as_png, primary_work_area, register_window_class_once, to_wide_null,
    validate_dpi, win_err,
};

const OVERLAY_CLASS_NAME: &str = "AudexSubtitleOverlayClass";

/// Default compact overlay width in DIP at the default `12` pt subtitle font size.
pub const OVERLAY_BASE_WIDTH_DIP: f32 = 420.0;

/// Default maximum overlay height in DIP at the default `12` pt subtitle font size.
pub const OVERLAY_BASE_MAX_HEIGHT_DIP: f32 = 132.0;

/// Margin in DIP separating the floating overlay card from the bottom-right work-area edges.
pub const OVERLAY_SCREEN_MARGIN_DIP: f32 = 16.0;

/// Unbounded DirectWrite layout height in DIP so wrapped line heights are never truncated early.
const UNBOUNDED_LAYOUT_HEIGHT_DIP: f32 = 10_000.0;

/// Returns the target `(width_dip, max_height_dip)` for the floating subtitle overlay at
/// `font_size_pt` (clamped to `10..=32` pt), scaling proportionally across the entire range
/// with an exact `420.0 x 132.0` DIP baseline at `12` pt.
pub fn overlay_dimensions_dip(font_size_pt: u16) -> (f32, f32) {
    let clamped_font_pt = font_size_pt.clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE);
    let font_scale = f32::from(clamped_font_pt) / f32::from(DEFAULT_SUBTITLE_FONT_SIZE);
    let width_dip = (OVERLAY_BASE_WIDTH_DIP * (1.0 + 0.37 * (font_scale - 1.0))).round();
    let max_height_dip = (OVERLAY_BASE_MAX_HEIGHT_DIP * font_scale).round();
    (width_dip, max_height_dip)
}

/// Helper constructing an sRGB `D2D1_COLOR_F` from 8-bit RGB channels and alpha `0.0..=1.0`.
const fn rgba_u8(r: u8, g: u8, b: u8, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: (r as f32) / 255.0,
        g: (g as f32) / 255.0,
        b: (b as f32) / 255.0,
        a,
    }
}

/// Returns the newest `MAX_SUBTITLE_LINES` lines to display on the floating subtitle overlay.
pub(crate) fn visible_subtitle_lines(lines: &[SubtitleLine]) -> &[SubtitleLine] {
    let start = lines.len().saturating_sub(MAX_SUBTITLE_LINES);
    &lines[start..]
}

/// Renders the legacy deterministic subtitle banner into an offscreen Direct2D software (WARP)
/// WIC bitmap and encodes it as PNG bytes using WIC.
pub fn render_subtitle_surface_png(
    text: &str,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UiError> {
    let _com = ComGuard::init_mta()?;
    let (wic_factory, wic_bitmap, render_target) =
        create_software_render_target(width, height, 96.0)?;
    draw_subtitle_banner(&render_target, text, width, height)?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width, height)
}

#[allow(clippy::cast_precision_loss)]
fn draw_subtitle_banner(
    render_target: &ID2D1RenderTarget,
    text: &str,
    width: u32,
    height: u32,
) -> Result<(), UiError> {
    let dwrite_factory = create_dwrite_factory()?;
    let text_format = create_centered_semibold_text_format(&dwrite_factory, 24.0)?;

    let bg_brush = create_solid_brush(
        render_target,
        D2D1_COLOR_F {
            r: 0.07,
            g: 0.09,
            b: 0.13,
            a: 0.94,
        },
        "background",
    )?;
    let border_brush = create_solid_brush(
        render_target,
        D2D1_COLOR_F {
            r: 0.30,
            g: 0.62,
            b: 0.98,
            a: 0.90,
        },
        "border",
    )?;
    let text_brush = create_solid_brush(
        render_target,
        D2D1_COLOR_F {
            r: 0.96,
            g: 0.97,
            b: 0.99,
            a: 1.0,
        },
        "text",
    )?;

    let w_f = width as f32;
    let h_f = height as f32;
    let inset = 4.0_f32.min(w_f / 4.0).min(h_f / 4.0);
    let panel_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: inset,
            top: inset,
            right: w_f - inset,
            bottom: h_f - inset,
        },
        radiusX: 12.0,
        radiusY: 12.0,
    };
    let text_rect = D2D_RECT_F {
        left: inset + 12.0,
        top: inset + 6.0,
        right: (w_f - inset - 12.0).max(inset + 12.0),
        bottom: (h_f - inset - 6.0).max(inset + 6.0),
    };
    let line_y = (h_f - inset - 10.0).max(inset + 2.0);
    let accent_bar = D2D_RECT_F {
        left: inset + 24.0,
        top: line_y,
        right: (w_f - inset - 24.0).max(inset + 24.0),
        bottom: line_y + 1.0,
    };
    let wide_text: Vec<u16> = text.encode_utf16().collect();
    let clear_color = D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    // SAFETY: All resources belong to `render_target` / `dwrite_factory` and live across BeginDraw..EndDraw.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target.FillRoundedRectangle(&raw const panel_rect, &bg_brush);
        render_target.DrawRoundedRectangle(&raw const panel_rect, &border_brush, 2.0, None);
        render_target.FillRectangle(&raw const accent_bar, &border_brush);
        render_target.DrawText(
            &wide_text,
            &text_format,
            &raw const text_rect,
            &text_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
            DWRITE_MEASURING_MODE_NATURAL,
        );
        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
    }

    Ok(())
}

struct OverlayTextFormats {
    meta: IDWriteTextFormat,
    pill: IDWriteTextFormat,
    final_text: IDWriteTextFormat,
    partial_text: IDWriteTextFormat,
}

impl OverlayTextFormats {
    fn new(dwrite: &IDWriteFactory, font_dip: f32, meta_dip: f32) -> Result<Self, UiError> {
        let meta = create_text_format(
            dwrite,
            meta_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        let pill = create_text_format(
            dwrite,
            meta_dip,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        let final_text = create_text_format(
            dwrite,
            font_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_WRAP,
        )?;
        let partial_text = create_text_format(
            dwrite,
            font_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_ITALIC,
            DWRITE_WORD_WRAPPING_WRAP,
        )?;
        Ok(Self {
            meta,
            pill,
            final_text,
            partial_text,
        })
    }
}

/// Deterministic speaker pill color slot for the floating subtitle overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeakerPillColor {
    /// Blue `#1d4ed8` (`Mic`, `Speaker 1`, `Speaker 5`, ...).
    Blue,
    /// Amber `#b45309` (`System`, `Speaker 2`, `Speaker 6`, ...).
    Amber,
    /// Teal `#0f766e` (`Speaker 3`, `Speaker 7`, ...).
    Teal,
    /// Violet `#6d28d9` (`Speaker 4`, `Speaker 8`, ...).
    Violet,
}

impl SpeakerPillColor {
    const fn rgba(self) -> D2D1_COLOR_F {
        match self {
            Self::Blue => rgba_u8(29, 78, 216, 1.0),
            Self::Amber => rgba_u8(180, 83, 9, 1.0),
            Self::Teal => rgba_u8(15, 118, 110, 1.0),
            Self::Violet => rgba_u8(109, 40, 217, 1.0),
        }
    }
}

/// Maps neutral speaker labels (`Mic`, `System`, `Speaker(id)`) to a deterministic 4-color
/// pill palette matching `.docs/design/interfaces.md`.
const fn speaker_pill_color(speaker: SpeakerLabel) -> SpeakerPillColor {
    match speaker {
        SpeakerLabel::Mic => SpeakerPillColor::Blue,
        SpeakerLabel::System => SpeakerPillColor::Amber,
        SpeakerLabel::Speaker(id) => match id % 4 {
            1 => SpeakerPillColor::Blue,
            2 => SpeakerPillColor::Amber,
            3 => SpeakerPillColor::Teal,
            _ => SpeakerPillColor::Violet,
        },
    }
}

struct OverlayResources {
    card_bg: ID2D1SolidColorBrush,
    card_border: ID2D1SolidColorBrush,
    timestamp_text: ID2D1SolidColorBrush,
    pill_blue: ID2D1SolidColorBrush,
    pill_amber: ID2D1SolidColorBrush,
    pill_teal: ID2D1SolidColorBrush,
    pill_violet: ID2D1SolidColorBrush,
    pill_text: ID2D1SolidColorBrush,
    overlap_bg: ID2D1SolidColorBrush,
    overlap_border: ID2D1SolidColorBrush,
    overlap_text: ID2D1SolidColorBrush,
    final_text: ID2D1SolidColorBrush,
    partial_text: ID2D1SolidColorBrush,
    streaming_dot: ID2D1SolidColorBrush,
}

impl OverlayResources {
    fn new(render_target: &ID2D1RenderTarget) -> Result<Self, UiError> {
        Ok(Self {
            card_bg: create_solid_brush(render_target, rgba_u8(18, 20, 24, 0.88), "card_bg")?,
            card_border: create_solid_brush(
                render_target,
                rgba_u8(255, 255, 255, 0.14),
                "card_border",
            )?,
            timestamp_text: create_solid_brush(
                render_target,
                rgba_u8(156, 163, 175, 1.0),
                "timestamp_text",
            )?,
            pill_blue: create_solid_brush(
                render_target,
                SpeakerPillColor::Blue.rgba(),
                "pill_blue",
            )?,
            pill_amber: create_solid_brush(
                render_target,
                SpeakerPillColor::Amber.rgba(),
                "pill_amber",
            )?,
            pill_teal: create_solid_brush(
                render_target,
                SpeakerPillColor::Teal.rgba(),
                "pill_teal",
            )?,
            pill_violet: create_solid_brush(
                render_target,
                SpeakerPillColor::Violet.rgba(),
                "pill_violet",
            )?,
            pill_text: create_solid_brush(render_target, rgba_u8(255, 255, 255, 1.0), "pill_text")?,
            overlap_bg: create_solid_brush(
                render_target,
                rgba_u8(255, 255, 255, 0.14),
                "overlap_bg",
            )?,
            overlap_border: create_solid_brush(
                render_target,
                rgba_u8(255, 255, 255, 0.24),
                "overlap_border",
            )?,
            overlap_text: create_solid_brush(
                render_target,
                rgba_u8(226, 232, 240, 1.0),
                "overlap_text",
            )?,
            final_text: create_solid_brush(
                render_target,
                rgba_u8(249, 250, 251, 1.0),
                "final_text",
            )?,
            partial_text: create_solid_brush(
                render_target,
                rgba_u8(203, 213, 225, 1.0),
                "partial_text",
            )?,
            streaming_dot: create_solid_brush(
                render_target,
                rgba_u8(56, 189, 248, 1.0),
                "streaming_dot",
            )?,
        })
    }

    fn speaker_brush(&self, speaker: SpeakerLabel) -> &ID2D1SolidColorBrush {
        match speaker_pill_color(speaker) {
            SpeakerPillColor::Blue => &self.pill_blue,
            SpeakerPillColor::Amber => &self.pill_amber,
            SpeakerPillColor::Teal => &self.pill_teal,
            SpeakerPillColor::Violet => &self.pill_violet,
        }
    }
}

fn create_text_format(
    dwrite: &IDWriteFactory,
    size_dip: f32,
    weight: windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT,
    style: windows::Win32::Graphics::DirectWrite::DWRITE_FONT_STYLE,
    wrapping: windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING,
) -> Result<IDWriteTextFormat, UiError> {
    // SAFETY: `dwrite` is a valid DirectWrite factory and font/locale are null-terminated UTF-16.
    // DirectWrite automatically falls back from Segoe UI to Microsoft YaHei UI for CJK glyphs.
    let fmt = unsafe {
        dwrite.CreateTextFormat(
            w!("Segoe UI"),
            None,
            weight,
            style,
            DWRITE_FONT_STRETCH_NORMAL,
            size_dip,
            w!("en-US"),
        )
    }
    .map_err(win_err("IDWriteFactory::CreateTextFormat"))?;

    // SAFETY: `fmt` is a valid `IDWriteTextFormat`.
    unsafe {
        fmt.SetWordWrapping(wrapping)
            .map_err(win_err("IDWriteTextFormat::SetWordWrapping"))?;
        fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING)
            .map_err(win_err("IDWriteTextFormat::SetTextAlignment"))?;
    }

    Ok(fmt)
}

fn create_layout(
    dwrite: &IDWriteFactory,
    text: &str,
    format: &IDWriteTextFormat,
    max_width: f32,
    max_height: f32,
) -> Result<(IDWriteTextLayout, DWRITE_TEXT_METRICS, usize), UiError> {
    // Clamp to positive finite bounds so narrow surfaces or long metadata badges never trigger
    // `E_INVALIDARG` from `IDWriteFactory::CreateTextLayout`.
    let safe_max_width = if max_width.is_finite() {
        max_width.max(1.0)
    } else {
        1.0
    };
    let safe_max_height = if max_height.is_finite() {
        max_height.max(1.0)
    } else {
        1.0
    };
    let wide: Vec<u16> = text.encode_utf16().collect();
    // SAFETY: `dwrite` and `format` are valid COM interfaces; `wide` slice lives for the call.
    let layout = unsafe { dwrite.CreateTextLayout(&wide, format, safe_max_width, safe_max_height) }
        .map_err(win_err("IDWriteFactory::CreateTextLayout"))?;
    let mut metrics = DWRITE_TEXT_METRICS::default();
    // SAFETY: `layout` is a valid `IDWriteTextLayout` and `metrics` is writable.
    unsafe { layout.GetMetrics(&raw mut metrics) }
        .map_err(win_err("IDWriteTextLayout::GetMetrics"))?;
    Ok((layout, metrics, wide.len()))
}

fn format_timestamp_label(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') {
        trimmed.to_owned()
    } else {
        format!("[{trimmed}]")
    }
}

fn compute_font_dips(font_size_pt: u16) -> (f32, f32) {
    let font_dip = f32::from(font_size_pt.clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE));
    let meta_dip = (font_dip * 0.72).clamp(8.5, 18.0);
    (font_dip, meta_dip)
}

#[derive(Debug, Clone, Copy)]
struct OverlayMetrics {
    meta_dip: f32,
    inset: f32,
    corner_radius: f32,
    pad_x: f32,
    pad_y: f32,
    line_gap: f32,
    pill_h: f32,
    pill_pad_x: f32,
    pill_radius: f32,
    overlap_pad_x: f32,
    item_gap: f32,
    first_line_h: f32,
    dot_radius: f32,
    dot_gap: f32,
}

impl OverlayMetrics {
    fn for_surface(font_size_pt: u16, dip_w: f32, dip_h: f32) -> Self {
        let (font_dip, meta_dip) = compute_font_dips(font_size_pt);
        let inset = (font_dip * 0.25)
            .clamp(3.0, 4.0)
            .min(dip_w / 8.0)
            .min(dip_h / 8.0);
        let corner_radius = (font_dip * 0.67).clamp(8.0, 10.0);
        let pad_x = (font_dip * 0.85).clamp(8.0, 14.0).min(dip_w / 10.0);
        let card_max_h = (dip_h - inset * 2.0).max(1.0);
        let pad_y = (font_dip * 0.65).clamp(6.0, 12.0).min(card_max_h * 0.25);
        let line_gap = (font_dip * 0.32).clamp(3.0, 9.0);
        let pill_h = (meta_dip * 1.60).round().max(12.0);
        let pill_pad_x = (meta_dip * 0.55).clamp(4.0, 10.0);
        let pill_radius = (meta_dip * 0.32).clamp(3.0, 4.5);
        let overlap_pad_x = (meta_dip * 0.42).clamp(3.0, 8.0);
        let item_gap = (meta_dip * 0.58).clamp(4.5, 8.5);
        let first_line_h = (font_dip * 1.32).max(pill_h);
        let dot_radius = (font_dip * 0.21).clamp(2.5, 5.5);
        let dot_gap = (font_dip * 0.42).clamp(4.5, 8.0);

        Self {
            meta_dip,
            inset,
            corner_radius,
            pad_x,
            pad_y,
            line_gap,
            pill_h,
            pill_pad_x,
            pill_radius,
            overlap_pad_x,
            item_gap,
            first_line_h,
            dot_radius,
            dot_gap,
        }
    }
}

struct MeasuredPill {
    layout: IDWriteTextLayout,
    x: f32,
    w: f32,
    text_h: f32,
    pad_x: f32,
}

struct MeasuredLine {
    speaker: SpeakerLabel,
    is_final: bool,
    ts_layout: IDWriteTextLayout,
    ts_x: f32,
    ts_h: f32,
    speaker_pill: MeasuredPill,
    overlap_pill: Option<MeasuredPill>,
    text_layout: IDWriteTextLayout,
    text_x: f32,
    line_h: f32,
    streaming_dot_offset: Option<(f32, f32)>,
}

fn measure_pill(
    dwrite: &IDWriteFactory,
    text: &str,
    format: &IDWriteTextFormat,
    origin_x: f32,
    pad_x: f32,
    pill_h: f32,
    max_width: f32,
) -> Result<MeasuredPill, UiError> {
    let (layout, metrics, _) = create_layout(dwrite, text, format, max_width.max(1.0), pill_h)?;
    let w = metrics.widthIncludingTrailingWhitespace + pad_x * 2.0;
    Ok(MeasuredPill {
        layout,
        x: origin_x,
        w,
        text_h: metrics.height,
        pad_x,
    })
}

fn compute_streaming_dot_offset(
    layout: &IDWriteTextLayout,
    utf16_len: usize,
    dot_gap: f32,
    dot_radius: f32,
) -> (f32, f32) {
    let mut caret_x = 0.0_f32;
    let mut caret_y = 0.0_f32;
    let mut hit_metrics = DWRITE_HIT_TEST_METRICS::default();
    let last_idx = u32::try_from(utf16_len.saturating_sub(1)).unwrap_or(0);
    let trailing = utf16_len > 0;
    // SAFETY: `layout` is valid and out-pointers point to stack variables.
    let hit_ok = unsafe {
        layout.HitTestTextPosition(
            last_idx,
            trailing,
            &raw mut caret_x,
            &raw mut caret_y,
            &raw mut hit_metrics,
        )
    }
    .is_ok();

    if hit_ok {
        (
            caret_x + dot_gap + dot_radius,
            caret_y + hit_metrics.height * 0.55,
        )
    } else {
        (dot_radius, dot_radius * 2.0)
    }
}

fn measure_subtitle_line(
    dwrite: &IDWriteFactory,
    formats: &OverlayTextFormats,
    line: &SubtitleLine,
    content_left: f32,
    content_right: f32,
    metrics: &OverlayMetrics,
) -> Result<MeasuredLine, UiError> {
    let mut cursor_x = content_left;

    // 1. Muted gray `[HH:MM]` timestamp.
    let ts_label = format_timestamp_label(&line.timestamp_hhmm);
    let (ts_layout, ts_metrics, _) = create_layout(
        dwrite,
        &ts_label,
        &formats.meta,
        (content_right - cursor_x).max(1.0),
        metrics.pill_h,
    )?;
    let ts_x = cursor_x;
    cursor_x += ts_metrics
        .widthIncludingTrailingWhitespace
        .max(metrics.meta_dip * 3.1)
        + metrics.item_gap;

    // 2. Color-coded rounded speaker pill.
    let speaker_text = line.speaker.to_string();
    let speaker_pill = measure_pill(
        dwrite,
        &speaker_text,
        &formats.pill,
        cursor_x,
        metrics.pill_pad_x,
        metrics.pill_h,
        (content_right - cursor_x).max(1.0),
    )?;
    cursor_x += speaker_pill.w + metrics.item_gap;

    // 3. Optional translucent `[Overlap]` badge.
    let overlap_pill = if line.overlap {
        let pill = measure_pill(
            dwrite,
            "[Overlap]",
            &formats.meta,
            cursor_x,
            metrics.overlap_pad_x,
            metrics.pill_h,
            (content_right - cursor_x).max(1.0),
        )?;
        cursor_x += pill.w + metrics.item_gap;
        Some(pill)
    } else {
        None
    };

    // 4. Utterance text measured with unbounded height so wrapped heights are exact.
    let dot_reserve = if line.is_final {
        0.0
    } else {
        metrics.dot_radius * 2.0 + metrics.dot_gap + 2.0
    };
    let text_max_w = (content_right - cursor_x - dot_reserve).max(1.0);
    let text_format = if line.is_final {
        &formats.final_text
    } else {
        &formats.partial_text
    };
    let (text_layout, text_metrics, utf16_len) = create_layout(
        dwrite,
        &line.text,
        text_format,
        text_max_w,
        UNBOUNDED_LAYOUT_HEIGHT_DIP,
    )?;
    let streaming_dot_offset = (!line.is_final).then(|| {
        compute_streaming_dot_offset(&text_layout, utf16_len, metrics.dot_gap, metrics.dot_radius)
    });

    Ok(MeasuredLine {
        speaker: line.speaker,
        is_final: line.is_final,
        ts_layout,
        ts_x,
        ts_h: ts_metrics.height,
        speaker_pill,
        overlap_pill,
        text_layout,
        text_x: cursor_x,
        line_h: text_metrics.height.max(metrics.first_line_h),
        streaming_dot_offset,
    })
}

/// Selects the newest suffix of `measured` lines whose combined height fits inside
/// `max_content_h`, always preserving the newest utterance. Returns `(start_idx, total_height)`.
fn select_newest_fitting_suffix(
    line_heights: &[f32],
    max_content_h: f32,
    line_gap: f32,
) -> (usize, f32) {
    let Some(&last_h) = line_heights.last() else {
        return (0, 0.0);
    };
    let mut start_idx = line_heights.len() - 1;
    let mut acc_h = last_h;
    while start_idx > 0 {
        let candidate_h = line_heights[start_idx - 1];
        let next_total = acc_h + line_gap + candidate_h;
        if next_total <= max_content_h {
            start_idx -= 1;
            acc_h = next_total;
        } else {
            break;
        }
    }
    (start_idx, acc_h)
}

fn layout_visible_lines(
    dwrite: &IDWriteFactory,
    formats: &OverlayTextFormats,
    lines: &[SubtitleLine],
    content_left: f32,
    content_right: f32,
    max_content_h: f32,
    metrics: &OverlayMetrics,
) -> Result<(Vec<MeasuredLine>, f32), UiError> {
    let candidates = visible_subtitle_lines(lines);
    let mut measured = Vec::with_capacity(candidates.len());
    for line in candidates {
        measured.push(measure_subtitle_line(
            dwrite,
            formats,
            line,
            content_left,
            content_right,
            metrics,
        )?);
    }
    let heights: Vec<f32> = measured.iter().map(|line| line.line_h).collect();
    let (start_idx, selected_content_h) =
        select_newest_fitting_suffix(&heights, max_content_h, metrics.line_gap);
    if start_idx > 0 {
        measured.drain(0..start_idx);
    }
    Ok((measured, selected_content_h))
}

struct LaidOutOverlay {
    metrics: OverlayMetrics,
    content_left: f32,
    content_right: f32,
    selected_lines: Vec<MeasuredLine>,
    selected_content_h: f32,
    snug_surface_h: f32,
}

fn layout_overlay_snapshot(
    dwrite: &IDWriteFactory,
    formats: &OverlayTextFormats,
    snapshot: &SubtitleSnapshot,
    max_width_dip: f32,
    max_height_dip: f32,
) -> Result<LaidOutOverlay, UiError> {
    let metrics = OverlayMetrics::for_surface(snapshot.font_size_pt, max_width_dip, max_height_dip);
    let card_left = metrics.inset;
    let card_right = (max_width_dip - metrics.inset).max(card_left + 1.0);
    let card_bottom = (max_height_dip - metrics.inset).max(metrics.inset + 1.0);
    let card_max_h = (card_bottom - metrics.inset).max(1.0);
    let content_left = (card_left + metrics.pad_x).min(card_right - 1.0);
    let content_right = (card_right - metrics.pad_x).max(content_left + 1.0);
    let max_content_h = (card_max_h - metrics.pad_y * 2.0).max(1.0);

    let (selected_lines, selected_content_h) = layout_visible_lines(
        dwrite,
        formats,
        &snapshot.lines,
        content_left,
        content_right,
        max_content_h,
        &metrics,
    )?;
    let visible_content_h = selected_content_h.min(max_content_h);
    let snug_surface_h = (visible_content_h + metrics.pad_y * 2.0 + metrics.inset * 2.0)
        .ceil()
        .min(max_height_dip)
        .max(1.0);

    Ok(LaidOutOverlay {
        metrics,
        content_left,
        content_right,
        selected_lines,
        selected_content_h,
        snug_surface_h,
    })
}

/// Measures the compact content-hugging `(width_dip, height_dip)` for `snapshot` bounded by
/// `max_width_dip` and `max_height_dip`. Returns `(0.0, 0.0)` when the snapshot is hidden or empty.
pub fn measure_overlay_surface_dip(
    snapshot: &SubtitleSnapshot,
    max_width_dip: f32,
    max_height_dip: f32,
) -> Result<(f32, f32), UiError> {
    if !max_width_dip.is_finite()
        || !max_height_dip.is_finite()
        || max_width_dip <= 0.0
        || max_height_dip <= 0.0
    {
        return Err(UiError::InvalidDimensions {
            width: 0,
            height: 0,
        });
    }
    if !snapshot.visible || snapshot.lines.is_empty() {
        return Ok((0.0, 0.0));
    }

    let _com = ComGuard::init_mta()?;
    let dwrite = create_dwrite_factory()?;
    let (font_dip, meta_dip) = compute_font_dips(snapshot.font_size_pt);
    let formats = OverlayTextFormats::new(&dwrite, font_dip, meta_dip)?;
    let laid_out =
        layout_overlay_snapshot(&dwrite, &formats, snapshot, max_width_dip, max_height_dip)?;
    Ok((max_width_dip, laid_out.snug_surface_h))
}

fn draw_measured_pill(
    render_target: &ID2D1RenderTarget,
    pill: &MeasuredPill,
    pill_y: f32,
    metrics: &OverlayMetrics,
    bg_brush: &ID2D1SolidColorBrush,
    border_brush: Option<&ID2D1SolidColorBrush>,
    text_brush: &ID2D1SolidColorBrush,
) {
    let rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: pill.x,
            top: pill_y,
            right: pill.x + pill.w,
            bottom: pill_y + metrics.pill_h,
        },
        radiusX: metrics.pill_radius,
        radiusY: metrics.pill_radius,
    };
    let text_origin = Vector2 {
        x: pill.x + pill.pad_x,
        y: pill_y + ((metrics.pill_h - pill.text_h) * 0.5).max(0.0),
    };
    // SAFETY: All brushes and text layout belong to the active target/factory during BeginDraw..EndDraw.
    unsafe {
        render_target.FillRoundedRectangle(&raw const rect, bg_brush);
        if let Some(border) = border_brush {
            let stroke_rect = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: rect.rect.left + 0.5,
                    top: rect.rect.top + 0.5,
                    right: (rect.rect.right - 0.5).max(rect.rect.left + 0.5),
                    bottom: (rect.rect.bottom - 0.5).max(rect.rect.top + 0.5),
                },
                radiusX: metrics.pill_radius,
                radiusY: metrics.pill_radius,
            };
            render_target.DrawRoundedRectangle(&raw const stroke_rect, border, 1.0, None);
        }
        render_target.DrawTextLayout(
            text_origin,
            &pill.layout,
            text_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }
}

fn draw_measured_lines(
    render_target: &ID2D1RenderTarget,
    res: &OverlayResources,
    lines: &[MeasuredLine],
    content_clip_rect: D2D_RECT_F,
    metrics: &OverlayMetrics,
) {
    let content_left = content_clip_rect.left;
    let content_top = content_clip_rect.top;
    let content_right = content_clip_rect.right;
    let content_bottom = content_clip_rect.bottom;
    let available_content_h = (content_bottom - content_top).max(1.0);

    // SAFETY: `render_target` is inside `BeginDraw..EndDraw`; every statement below is infallible
    // so `PushAxisAlignedClip` is unconditionally paired with `PopAxisAlignedClip`.
    unsafe {
        render_target.PushAxisAlignedClip(
            &raw const content_clip_rect,
            D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
        );
    }

    let mut y = content_top;
    for line in lines {
        if y >= content_bottom {
            break;
        }
        let pill_y = y + ((metrics.first_line_h - metrics.pill_h) * 0.5).max(0.0);
        let ts_origin = Vector2 {
            x: line.ts_x,
            y: pill_y + ((metrics.pill_h - line.ts_h) * 0.5).max(0.0),
        };
        // SAFETY: `line.ts_layout` and `res.timestamp_text` are valid during BeginDraw..EndDraw.
        unsafe {
            render_target.DrawTextLayout(
                ts_origin,
                &line.ts_layout,
                &res.timestamp_text,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
            );
        }

        draw_measured_pill(
            render_target,
            &line.speaker_pill,
            pill_y,
            metrics,
            res.speaker_brush(line.speaker),
            None,
            &res.pill_text,
        );
        if let Some(overlap_pill) = line.overlap_pill.as_ref() {
            draw_measured_pill(
                render_target,
                overlap_pill,
                pill_y,
                metrics,
                &res.overlap_bg,
                Some(&res.overlap_border),
                &res.overlap_text,
            );
        }

        // If a single long utterance exceeds `available_content_h`, keep left-column metadata
        // pinned at `content_top` and scroll the text column upward so the trailing wrapped lines
        // and cyan streaming indicator dot remain fully visible above `content_bottom`.
        let scroll_up = if lines.len() == 1 {
            (line.line_h - available_content_h).max(0.0)
        } else {
            0.0
        };
        let text_origin = Vector2 {
            x: line.text_x,
            y: y - scroll_up,
        };
        let text_brush = if line.is_final {
            &res.final_text
        } else {
            &res.partial_text
        };
        // SAFETY: `line.text_layout` and `text_brush` are valid inside BeginDraw..EndDraw and
        // clipped cleanly by the active axis-aligned `content_clip_rect`.
        unsafe {
            render_target.DrawTextLayout(
                text_origin,
                &line.text_layout,
                text_brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );
        }

        if let Some((offset_x, offset_y)) = line.streaming_dot_offset {
            let min_x = content_left + metrics.dot_radius;
            let max_x = (content_right - metrics.dot_radius).max(min_x);
            let min_y = content_top + metrics.dot_radius;
            let max_y = (content_bottom - metrics.dot_radius).max(min_y);
            let ellipse = D2D1_ELLIPSE {
                point: Vector2 {
                    x: (text_origin.x + offset_x).clamp(min_x, max_x),
                    y: (text_origin.y + offset_y).clamp(min_y, max_y),
                },
                radiusX: metrics.dot_radius,
                radiusY: metrics.dot_radius,
            };
            // SAFETY: `render_target` and `res.streaming_dot` are valid inside BeginDraw..EndDraw.
            unsafe {
                render_target.FillEllipse(&raw const ellipse, &res.streaming_dot);
            }
        }

        y += line.line_h + metrics.line_gap;
    }

    // SAFETY: Paired unconditionally with `PushAxisAlignedClip` above.
    unsafe {
        render_target.PopAxisAlignedClip();
    }
}

fn clear_render_target_transparent(render_target: &ID2D1RenderTarget) -> Result<(), UiError> {
    let clear_color = D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };
    // SAFETY: `render_target` is valid; clearing with alpha 0 yields a fully transparent surface.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn draw_laid_out_snapshot(
    render_target: &ID2D1RenderTarget,
    brushes: &OverlayResources,
    laid_out: &LaidOutOverlay,
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<(), UiError> {
    let clear_color = D2D1_COLOR_F {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    let dip_w = (width as f32) * 96.0 / dpi;
    let dip_h = (height as f32) * 96.0 / dpi;
    let metrics = &laid_out.metrics;

    let card_left = metrics.inset;
    let card_right = (dip_w - metrics.inset).max(card_left + 1.0);
    let card_bottom = (dip_h - metrics.inset).max(metrics.inset + 1.0);
    let card_max_h = (card_bottom - metrics.inset).max(1.0);
    let max_content_h = (card_max_h - metrics.pad_y * 2.0).max(1.0);

    let visible_content_h = laid_out.selected_content_h.min(max_content_h);
    let snug_card_h = (visible_content_h + metrics.pad_y * 2.0)
        .ceil()
        .min(card_max_h)
        .max(1.0);
    let card_top = (card_bottom - snug_card_h).max(metrics.inset);

    let card_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: card_left,
            top: card_top,
            right: card_right,
            bottom: card_bottom,
        },
        radiusX: metrics.corner_radius,
        radiusY: metrics.corner_radius,
    };
    let card_border_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: card_left + 0.5,
            top: card_top + 0.5,
            right: (card_right - 0.5).max(card_left + 0.5),
            bottom: (card_bottom - 0.5).max(card_top + 0.5),
        },
        radiusX: metrics.corner_radius,
        radiusY: metrics.corner_radius,
    };

    let content_top = (card_top + metrics.pad_y).min(card_bottom - 1.0);
    let content_bottom = (card_bottom - metrics.pad_y).max(content_top + 1.0);
    let content_clip_rect = D2D_RECT_F {
        left: laid_out.content_left,
        top: content_top,
        right: laid_out.content_right,
        bottom: content_bottom,
    };

    // SAFETY: `render_target` and all created brushes/layouts stay alive across BeginDraw..EndDraw.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target.FillRoundedRectangle(&raw const card_rect, &brushes.card_bg);
        render_target.DrawRoundedRectangle(
            &raw const card_border_rect,
            &brushes.card_border,
            1.0,
            None,
        );
    }

    draw_measured_lines(
        render_target,
        brushes,
        &laid_out.selected_lines,
        content_clip_rect,
        metrics,
    );

    // SAFETY: Always pair `BeginDraw` with `EndDraw`.
    unsafe {
        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
    }

    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn draw_snapshot_onto_target(
    render_target: &ID2D1RenderTarget,
    dwrite: &IDWriteFactory,
    brushes: &OverlayResources,
    snapshot: &SubtitleSnapshot,
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<(), UiError> {
    if !snapshot.visible || snapshot.lines.is_empty() {
        return clear_render_target_transparent(render_target);
    }

    let (font_dip, meta_dip) = compute_font_dips(snapshot.font_size_pt);
    let formats = OverlayTextFormats::new(dwrite, font_dip, meta_dip)?;
    let dip_w = (width as f32) * 96.0 / dpi;
    let dip_h = (height as f32) * 96.0 / dpi;
    let laid_out = layout_overlay_snapshot(dwrite, &formats, snapshot, dip_w, dip_h)?;
    draw_laid_out_snapshot(render_target, brushes, &laid_out, width, height, dpi)
}

fn render_subtitle_snapshot_surface(
    snapshot: &SubtitleSnapshot,
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<(IWICImagingFactory, IWICBitmap), UiError> {
    let (wic_factory, wic_bitmap, render_target) =
        create_software_render_target(width, height, dpi)?;

    if !snapshot.visible || snapshot.lines.is_empty() {
        clear_render_target_transparent(&render_target)?;
        return Ok((wic_factory, wic_bitmap));
    }

    let dwrite = create_dwrite_factory()?;
    let brushes = OverlayResources::new(&render_target)?;
    draw_snapshot_onto_target(
        &render_target,
        &dwrite,
        &brushes,
        snapshot,
        width,
        height,
        dpi,
    )?;

    Ok((wic_factory, wic_bitmap))
}

/// Renders a full [`SubtitleSnapshot`] (dark translucent card, timestamps, color-coded speaker
/// pills, `[Overlap]` badges, finalized vs. italic partial text + cyan streaming dot, CJK font
/// fallback, and `HiDPI` scaling) via the Direct2D WARP software renderer and encodes it to PNG.
pub fn render_subtitle_snapshot_png(
    snapshot: &SubtitleSnapshot,
    width: u32,
    height: u32,
    dpi: f32,
) -> Result<Vec<u8>, UiError> {
    let _com = ComGuard::init_mta()?;
    let (wic_factory, wic_bitmap) = render_subtitle_snapshot_surface(snapshot, width, height, dpi)?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width, height)
}

/// Renders a [`SubtitleSnapshot`] at its dynamically measured content-hugging dimensions for
/// `snapshot.font_size_pt` and `dpi` via the Direct2D WARP software renderer and encodes it to PNG.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn render_subtitle_snapshot_fitted_png(
    snapshot: &SubtitleSnapshot,
    dpi: f32,
) -> Result<Vec<u8>, UiError> {
    validate_dpi(dpi)?;
    let _com = ComGuard::init_mta()?;
    let (max_width_dip, max_height_dip) = overlay_dimensions_dip(snapshot.font_size_pt);
    let scale = dpi / 96.0;
    let width_px = ((max_width_dip * scale).round() as u32).max(1);

    if !snapshot.visible || snapshot.lines.is_empty() {
        let height_px = ((max_height_dip * scale).ceil() as u32).max(1);
        let (wic_factory, wic_bitmap, render_target) =
            create_software_render_target(width_px, height_px, dpi)?;
        clear_render_target_transparent(&render_target)?;
        return encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width_px, height_px);
    }

    let dwrite = create_dwrite_factory()?;
    let (font_dip, meta_dip) = compute_font_dips(snapshot.font_size_pt);
    let formats = OverlayTextFormats::new(&dwrite, font_dip, meta_dip)?;
    let laid_out =
        layout_overlay_snapshot(&dwrite, &formats, snapshot, max_width_dip, max_height_dip)?;
    let height_px = ((laid_out.snug_surface_h * scale).ceil() as u32).max(1);

    let (wic_factory, wic_bitmap, render_target) =
        create_software_render_target(width_px, height_px, dpi)?;
    let brushes = OverlayResources::new(&render_target)?;
    draw_laid_out_snapshot(
        &render_target,
        &brushes,
        &laid_out,
        width_px,
        height_px,
        dpi,
    )?;
    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width_px, height_px)
}

/// Offscreen WARP software renderer implementing [`SubtitleRenderer`] for wiring & smoke tests.
#[derive(Debug)]
pub struct WarpSubtitleRenderer {
    width: u32,
    height: u32,
    last_png: Option<Vec<u8>>,
}

impl WarpSubtitleRenderer {
    /// Creates a renderer targeting an offscreen surface of `width x height` pixels.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            last_png: None,
        }
    }

    /// Returns the most recently rendered PNG bytes, if any.
    pub fn last_png(&self) -> Option<&[u8]> {
        self.last_png.as_deref()
    }
}

impl SubtitleRenderer for WarpSubtitleRenderer {
    fn render_text(&mut self, text: &str) -> Result<(), PortError> {
        let png = render_subtitle_surface_png(text, self.width, self.height)
            .map_err(|err| PortError::Ui(err.to_string()))?;
        self.last_png = Some(png);
        Ok(())
    }
}

/// Headless WARP software overlay presenter implementing [`OverlayPresenter`] for component,
/// integration, and smoke testing.
#[derive(Debug)]
pub struct WarpOverlayPresenter {
    width: u32,
    height: u32,
    dpi: f32,
    last_png: Option<Vec<u8>>,
    last_snapshot: Option<SubtitleSnapshot>,
}

impl WarpOverlayPresenter {
    /// Creates a presenter targeting an offscreen surface of `width x height` pixels at `dpi`.
    pub fn new(width: u32, height: u32, dpi: f32) -> Self {
        Self {
            width,
            height,
            dpi,
            last_png: None,
            last_snapshot: None,
        }
    }

    /// Returns the most recently rendered PNG bytes, if any.
    pub fn last_png(&self) -> Option<&[u8]> {
        self.last_png.as_deref()
    }

    /// Returns the most recently presented [`SubtitleSnapshot`], if any.
    pub fn last_snapshot(&self) -> Option<&SubtitleSnapshot> {
        self.last_snapshot.as_ref()
    }
}

impl OverlayPresenter for WarpOverlayPresenter {
    fn present(&mut self, snapshot: &SubtitleSnapshot) -> Result<(), PortError> {
        let png = render_subtitle_snapshot_png(snapshot, self.width, self.height, self.dpi)
            .map_err(|err| PortError::Ui(err.to_string()))?;
        self.last_png = Some(png);
        self.last_snapshot = Some(snapshot.clone());
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OverlaySurfaceKey {
    width: u32,
    height: u32,
    dpi_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OverlayPlacement {
    pos_x: i32,
    pos_y: i32,
    key: OverlaySurfaceKey,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn compute_overlay_placement(
    width_dip: f32,
    height_dip: f32,
    dpi: f32,
    work_area: RECT,
) -> OverlayPlacement {
    let scale = dpi / 96.0;
    let work_w = (work_area.right - work_area.left).max(1);
    let work_h = (work_area.bottom - work_area.top).max(1);
    let max_w = (work_w - 16).max(1);
    let max_h = (work_h - 16).max(1);

    let target_w = ((width_dip * scale).round() as i32).clamp(1, max_w);
    let target_h = ((height_dip * scale).ceil() as i32).clamp(1, max_h);
    let margin = (OVERLAY_SCREEN_MARGIN_DIP * scale).round() as i32;

    let pos_x = (work_area.right - target_w - margin).max(work_area.left);
    let pos_y = (work_area.bottom - target_h - margin).max(work_area.top);

    OverlayPlacement {
        pos_x,
        pos_y,
        key: OverlaySurfaceKey {
            width: u32::try_from(target_w).unwrap_or(1),
            height: u32::try_from(target_h).unwrap_or(1),
            dpi_bits: dpi.to_bits(),
        },
    }
}

struct CachedOverlaySurface {
    key: OverlaySurfaceKey,
    wic_bitmap: IWICBitmap,
    render_target: ID2D1RenderTarget,
    resources: OverlayResources,
    mem_dc: OwnedMemoryDc,
    dib: OwnedBitmap,
    dib_bits: *mut u8,
    dib_len: usize,
    stride: u32,
}

impl CachedOverlaySurface {
    fn create(
        wic_factory: &IWICImagingFactory,
        d2d_factory: &ID2D1Factory,
        key: OverlaySurfaceKey,
    ) -> Result<Self, UiError> {
        let dpi = f32::from_bits(key.dpi_bits);
        let (wic_bitmap, render_target) = create_software_render_target_with_factories(
            wic_factory,
            d2d_factory,
            key.width,
            key.height,
            dpi,
        )?;
        let resources = OverlayResources::new(&render_target)?;
        let mem_dc = OwnedMemoryDc::create_screen_compatible()?;
        let (stride, _) = checked_rgba_layout(key.width, key.height)?;
        let (dib, dib_bits, dib_len) = create_top_down_dib_section_raw(
            mem_dc.0,
            key.width,
            key.height,
            "CreateDIBSection(overlay)",
        )?;

        Ok(Self {
            key,
            wic_bitmap,
            render_target,
            resources,
            mem_dc,
            dib,
            dib_bits,
            dib_len,
            stride,
        })
    }

    #[allow(clippy::cast_possible_wrap)]
    fn render_and_present(
        &mut self,
        hwnd: HWND,
        laid_out: &LaidOutOverlay,
        pos_x: i32,
        pos_y: i32,
    ) -> Result<(), UiError> {
        let dpi = f32::from_bits(self.key.dpi_bits);
        draw_laid_out_snapshot(
            &self.render_target,
            &self.resources,
            laid_out,
            self.key.width,
            self.key.height,
            dpi,
        )?;

        // Copy directly from the WIC bitmap into the cached GDI DIB buffer (zero heap alloc).
        // SAFETY: `self.dib_bits` points to the `self.dib_len`-byte buffer allocated by
        // `CreateDIBSection`, which remains valid for the entire lifetime of `self.dib`.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(self.dib_bits, self.dib_len) };
        // SAFETY: `dst_slice` has exact length `self.stride * self.key.height` bytes and null rect
        // copies the full bitmap.
        unsafe {
            self.wic_bitmap
                .CopyPixels(std::ptr::null(), self.stride, dst_slice)
        }
        .map_err(win_err("IWICBitmap::CopyPixels"))?;

        // SAFETY: Selecting `self.dib.0` into `self.mem_dc.0` before `UpdateLayeredWindow` and
        // immediately restoring `old_obj` preserves GDI selection invariants.
        let old_obj = unsafe { SelectObject(self.mem_dc.0, self.dib.0.into()) };

        let dst_pt = POINT { x: pos_x, y: pos_y };
        let size = SIZE {
            cx: self.key.width as i32,
            cy: self.key.height as i32,
        };
        let src_pt = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: u8::try_from(AC_SRC_OVER).unwrap_or(0),
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: u8::try_from(AC_SRC_ALPHA).unwrap_or(1),
        };

        // SAFETY: `hwnd` has `WS_EX_LAYERED`, `self.mem_dc.0` has a 32bpp PBGRA DIB selected, and
        // all pointer arguments remain valid for the duration of `UpdateLayeredWindow`.
        let update_res = unsafe {
            UpdateLayeredWindow(
                hwnd,
                None,
                Some(&raw const dst_pt),
                Some(&raw const size),
                Some(self.mem_dc.0),
                Some(&raw const src_pt),
                COLORREF(0),
                Some(&raw const blend),
                ULW_ALPHA,
            )
        }
        .map_err(win_err("UpdateLayeredWindow"));

        // SAFETY: Restore previous GDI object so `self.dib` is never selected when dropped.
        unsafe {
            SelectObject(self.mem_dc.0, old_obj);
        }

        update_res
    }
}

fn ensure_measure_formats<'a>(
    slot: &'a mut Option<(u16, OverlayTextFormats)>,
    dwrite: &IDWriteFactory,
    clamped_font_pt: u16,
) -> Result<&'a OverlayTextFormats, UiError> {
    let needs_rebuild = slot
        .as_ref()
        .is_none_or(|(cached_pt, _)| *cached_pt != clamped_font_pt);
    if needs_rebuild {
        let (font_dip, meta_dip) = compute_font_dips(clamped_font_pt);
        let formats = OverlayTextFormats::new(dwrite, font_dip, meta_dip)?;
        let (_, stored) = slot.insert((clamped_font_pt, formats));
        return Ok(stored);
    }
    match slot.as_ref() {
        Some((_, formats)) => Ok(formats),
        None => unreachable!("measure formats slot populated above"),
    }
}

/// Live Win32 always-on-top, click-through, non-focus-stealing bottom-right layered subtitle
/// overlay window backed by Direct2D/DirectWrite + `UpdateLayeredWindow` with cached surfaces.
pub struct Win32SubtitleOverlayWindow {
    hwnd: HWND,
    visible: bool,
    wic_factory: IWICImagingFactory,
    d2d_factory: ID2D1Factory,
    dwrite_factory: IDWriteFactory,
    measure_formats: Option<(u16, OverlayTextFormats)>,
    cached_surface: Option<CachedOverlaySurface>,
    last_snapshot: Option<SubtitleSnapshot>,
    last_placement: Option<OverlayPlacement>,
}

impl std::fmt::Debug for Win32SubtitleOverlayWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Win32SubtitleOverlayWindow")
            .field("hwnd", &self.hwnd)
            .field("visible", &self.visible)
            .field("has_cached_surface", &self.cached_surface.is_some())
            .finish_non_exhaustive()
    }
}

impl Win32SubtitleOverlayWindow {
    /// Registers the overlay window class (if needed) and creates the initially hidden layered
    /// Win32 window. Must be called on the UI message-loop thread after COM initialization.
    pub fn create() -> Result<Self, UiError> {
        let hinstance = current_hinstance()?;
        register_overlay_class(hinstance)?;

        let class_wide = to_wide_null(OVERLAY_CLASS_NAME);
        let title_wide = to_wide_null("Audex Subtitle Overlay");
        let ex_style =
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;

        // SAFETY: Class is registered above, strings are null-terminated UTF-16, and the window
        // starts hidden with minimal bounds until the first visible snapshot arrives.
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                PCWSTR(class_wide.as_ptr()),
                PCWSTR(title_wide.as_ptr()),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(hinstance),
                None,
            )
        }
        .map_err(win_err("CreateWindowExW(AudexSubtitleOverlayClass)"))?;

        let mut guard = PendingWindowGuard::new(hwnd);
        let wic_factory = create_wic_factory()?;
        let d2d_factory = create_d2d_factory()?;
        let dwrite_factory = create_dwrite_factory()?;
        let hwnd = guard.disarm();

        Ok(Self {
            hwnd,
            visible: false,
            wic_factory,
            d2d_factory,
            dwrite_factory,
            measure_formats: None,
            cached_surface: None,
            last_snapshot: None,
            last_placement: None,
        })
    }

    /// Returns the underlying Win32 `HWND`.
    pub const fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Returns `true` when the overlay window is currently shown.
    pub const fn is_visible(&self) -> bool {
        self.visible
    }

    /// Renders `snapshot` to a cached premultiplied BGRA surface and updates the layered window
    /// anchored to the bottom-right above the taskbar, growing upward as lines arrive, or hides
    /// the window when `!snapshot.visible || snapshot.lines.is_empty()`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn present(&mut self, snapshot: &SubtitleSnapshot) -> Result<(), UiError> {
        if !snapshot.visible || snapshot.lines.is_empty() {
            if self.visible {
                // SAFETY: `self.hwnd` is a valid overlay window handle owned by this struct.
                let _ = unsafe { ShowWindow(self.hwnd, SW_HIDE) };
                self.visible = false;
            }
            self.last_snapshot = None;
            self.last_placement = None;
            return Ok(());
        }

        // SAFETY: `self.hwnd` is valid; `GetDpiForWindow` returns 0 on failure.
        let raw_dpi = unsafe { GetDpiForWindow(self.hwnd) };
        let dpi = if raw_dpi > 0 {
            (raw_dpi as f32).clamp(MIN_DPI, MAX_DPI)
        } else {
            96.0
        };
        let scale = dpi / 96.0;

        let work_area = primary_work_area()?;
        let clamped_font_pt = snapshot
            .font_size_pt
            .clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE);
        let (base_width_dip, base_max_height_dip) = overlay_dimensions_dip(clamped_font_pt);

        let work_w = (work_area.right - work_area.left).max(1);
        let work_h = (work_area.bottom - work_area.top).max(1);
        let max_width_px = (work_w - 16).max(1);
        let max_height_px = (work_h - 16).max(1);
        let clamped_w_px = ((base_width_dip * scale).round() as i32).clamp(1, max_width_px);
        let effective_width_dip = ((clamped_w_px as f32) / scale).max(1.0);
        let effective_max_height_dip = base_max_height_dip
            .min((max_height_px as f32) / scale)
            .max(1.0);

        let formats = ensure_measure_formats(
            &mut self.measure_formats,
            &self.dwrite_factory,
            clamped_font_pt,
        )?;
        let laid_out = layout_overlay_snapshot(
            &self.dwrite_factory,
            formats,
            snapshot,
            effective_width_dip,
            effective_max_height_dip,
        )?;
        let placement =
            compute_overlay_placement(effective_width_dip, laid_out.snug_surface_h, dpi, work_area);
        let key = placement.key;
        let pos_x = placement.pos_x;
        let pos_y = placement.pos_y;

        if self.visible
            && self.last_placement == Some(placement)
            && self.last_snapshot.as_ref() == Some(snapshot)
        {
            return Ok(());
        }

        let needs_rebuild = self
            .cached_surface
            .as_ref()
            .is_none_or(|surface| surface.key != key);
        if needs_rebuild {
            self.cached_surface = Some(CachedOverlaySurface::create(
                &self.wic_factory,
                &self.d2d_factory,
                key,
            )?);
        }

        if let Some(surface) = self.cached_surface.as_mut() {
            surface.render_and_present(self.hwnd, &laid_out, pos_x, pos_y)?;
        }

        if !self.visible {
            // SAFETY: `SW_SHOWNOACTIVATE` displays the overlay without stealing foreground focus.
            let _ = unsafe { ShowWindow(self.hwnd, SW_SHOWNOACTIVATE) };
            self.visible = true;
        }
        self.last_snapshot = Some(snapshot.clone());
        self.last_placement = Some(placement);
        Ok(())
    }
}

impl Drop for Win32SubtitleOverlayWindow {
    fn drop(&mut self) {
        if !self.hwnd.is_invalid() {
            // SAFETY: `Win32SubtitleOverlayWindow` owns `self.hwnd` exclusively.
            let _ = unsafe { DestroyWindow(self.hwnd) };
        }
    }
}

fn register_overlay_class(hinstance: HINSTANCE) -> Result<(), UiError> {
    static REGISTERED: OnceLock<Result<(), String>> = OnceLock::new();
    register_window_class_once(
        &REGISTERED,
        OVERLAY_CLASS_NAME,
        hinstance,
        Some(overlay_wnd_proc),
        HCURSOR::default(),
        HBRUSH::default(),
    )
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: Delegating unhandled messages to `DefWindowProcW` is always safe for valid Win32 messages.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win_util::{PNG_MAGIC, decode_png_rgba};

    fn sample_line(idx: usize, overlap: bool) -> SubtitleLine {
        SubtitleLine {
            timestamp_hhmm: format!("14:{idx:02}"),
            speaker: SpeakerLabel::Speaker(1),
            text: format!("Line {idx}"),
            is_final: true,
            overlap,
        }
    }

    fn is_streaming_cyan_pixel(rgba: &[u8]) -> bool {
        let [red, green, blue, alpha] = [rgba[0], rgba[1], rgba[2], rgba[3]];
        alpha >= 200 && blue >= 190 && green >= 140 && red <= 100 && blue > green && green > red
    }

    fn is_amber_pill_pixel(rgba: &[u8]) -> bool {
        let [red, green, blue, alpha] = [rgba[0], rgba[1], rgba[2], rgba[3]];
        alpha >= 200 && red >= 150 && (60..=110).contains(&green) && blue <= 35
    }

    fn is_blue_pill_pixel(rgba: &[u8]) -> bool {
        let [red, green, blue, alpha] = [rgba[0], rgba[1], rgba[2], rgba[3]];
        alpha >= 200 && red <= 55 && (55..=105).contains(&green) && blue >= 185
    }

    fn is_teal_pill_pixel(rgba: &[u8]) -> bool {
        let [red, green, blue, alpha] = [rgba[0], rgba[1], rgba[2], rgba[3]];
        alpha >= 200 && red <= 40 && (95..=140).contains(&green) && (90..=135).contains(&blue)
    }

    fn is_violet_pill_pixel(rgba: &[u8]) -> bool {
        let [red, green, blue, alpha] = [rgba[0], rgba[1], rgba[2], rgba[3]];
        alpha >= 200 && (85..=135).contains(&red) && (20..=65).contains(&green) && blue >= 185
    }

    fn count_matching_pixels(rgba: &[u8], predicate: fn(&[u8]) -> bool) -> usize {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .filter(|px| predicate(px.as_slice()))
            .count()
    }

    fn cyan_pixel_y_positions(width: u32, height: u32, rgba: &[u8]) -> Vec<u32> {
        let mut ys = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 4) as usize;
                if is_streaming_cyan_pixel(&rgba[idx..idx + 4]) {
                    ys.push(y);
                }
            }
        }
        ys
    }

    #[test]
    fn visible_subtitle_lines_returns_newest_four_lines() {
        let lines: Vec<SubtitleLine> = (0..6).map(|i| sample_line(i, false)).collect();
        let visible = visible_subtitle_lines(&lines);
        assert_eq!(visible.len(), MAX_SUBTITLE_LINES);
        assert_eq!(visible[0].text, "Line 2");
        assert_eq!(visible[3].text, "Line 5");

        let exact_four = &lines[..MAX_SUBTITLE_LINES];
        assert_eq!(visible_subtitle_lines(exact_four), exact_four);

        let empty: [SubtitleLine; 0] = [];
        assert_eq!(visible_subtitle_lines(&empty), []);
    }

    #[test]
    fn narrow_surface_with_long_timestamp_and_overlap_renders_without_error() {
        let snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 32,
            lines: vec![SubtitleLine {
                timestamp_hhmm: "2026-12-25 14:32:59.999".to_owned(),
                speaker: SpeakerLabel::Speaker(2),
                text: "Narrow surface test".to_owned(),
                is_final: false,
                overlap: true,
            }],
        };

        let png = render_subtitle_snapshot_png(&snapshot, 48, 48, 96.0)
            .expect("narrow surface must clamp DirectWrite max_width and succeed");
        assert!(png.starts_with(&PNG_MAGIC));
    }

    #[test]
    fn overlay_dimensions_scale_proportionally_across_10_to_32_pt() {
        assert_eq!(
            overlay_dimensions_dip(DEFAULT_SUBTITLE_FONT_SIZE),
            (OVERLAY_BASE_WIDTH_DIP, OVERLAY_BASE_MAX_HEIGHT_DIP)
        );
        assert_eq!(overlay_dimensions_dip(12), (420.0, 132.0));

        // Verify strict monotonic increase across every single integer font size 10..=32 pt.
        let mut prev = overlay_dimensions_dip(MIN_SUBTITLE_FONT_SIZE);
        for pt in (MIN_SUBTITLE_FONT_SIZE + 1)..=MAX_SUBTITLE_FONT_SIZE {
            let cur = overlay_dimensions_dip(pt);
            assert!(
                cur.0 > prev.0,
                "width must strictly increase at {pt} pt (prev={}, cur={})",
                prev.0,
                cur.0
            );
            assert!(
                cur.1 > prev.1,
                "max height must strictly increase at {pt} pt (prev={}, cur={})",
                prev.1,
                cur.1
            );
            prev = cur;
        }

        // Verify key checkpoints: 10 < 12 < 18 < 24 < 32 (including scaling down below 12 and 18).
        let (w10, h10) = overlay_dimensions_dip(10);
        let (w12, h12) = overlay_dimensions_dip(12);
        let (w18, h18) = overlay_dimensions_dip(18);
        let (w24, h24) = overlay_dimensions_dip(24);
        let (w32, h32) = overlay_dimensions_dip(32);
        assert!(w10 < w12 && w12 < w18 && w18 < w24 && w24 < w32);
        assert!(h10 < h12 && h12 < h18 && h18 < h24 && h24 < h32);

        // Out-of-range font sizes clamp to MIN/MAX bounds.
        assert_eq!(overlay_dimensions_dip(6), overlay_dimensions_dip(10));
        assert_eq!(overlay_dimensions_dip(48), overlay_dimensions_dip(32));

        // Narrow work area clamping never underflows or exceeds `(work - 16).max(1)`.
        let tiny_work = RECT {
            left: 0,
            top: 0,
            right: 200,
            bottom: 90,
        };
        let placement = compute_overlay_placement(w32, h32, 96.0, tiny_work);
        assert_eq!(placement.key.width, 184);
        assert_eq!(placement.key.height, 74);
        assert!(placement.pos_x >= tiny_work.left);
        assert!(placement.pos_y >= tiny_work.top);
    }

    #[test]
    fn dynamic_content_hugging_height_grows_upward_from_bottom_right_anchor() {
        let (width_dip, max_height_dip) = overlay_dimensions_dip(12);

        // 0 lines / hidden -> zero dimensions.
        let hidden = SubtitleSnapshot::hidden(12);
        assert_eq!(
            measure_overlay_surface_dip(&hidden, width_dip, max_height_dip)
                .expect("measure hidden snapshot"),
            (0.0, 0.0)
        );
        let empty_visible = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: Vec::new(),
        };
        assert_eq!(
            measure_overlay_surface_dip(&empty_visible, width_dip, max_height_dip)
                .expect("measure empty visible snapshot"),
            (0.0, 0.0)
        );

        let snap_1 = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![sample_line(1, false)],
        };
        let snap_2 = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![sample_line(1, false), sample_line(2, false)],
        };
        let snap_4 = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![
                sample_line(1, false),
                sample_line(2, false),
                sample_line(3, false),
                sample_line(4, false),
            ],
        };

        let (_, h1) = measure_overlay_surface_dip(&snap_1, width_dip, max_height_dip)
            .expect("measure 1-line snapshot");
        let (_, h2) = measure_overlay_surface_dip(&snap_2, width_dip, max_height_dip)
            .expect("measure 2-line snapshot");
        let (_, h4) = measure_overlay_surface_dip(&snap_4, width_dip, max_height_dip)
            .expect("measure 4-line snapshot");

        assert!(
            (30.0..=44.0).contains(&h1),
            "1 short line at 12 pt should hug snugly around 34-40 DIP, got {h1}"
        );
        assert!(h1 < h2, "2 lines ({h2}) must be taller than 1 line ({h1})");
        assert!(h2 < h4, "4 lines ({h4}) must be taller than 2 lines ({h2})");
        assert!(
            h4 <= max_height_dip,
            "4 lines ({h4}) must not exceed max_height_dip ({max_height_dip})"
        );

        // Verify bottom-right pinning as lines grow 1 -> 2 -> 4: `pos_y + height` stays constant
        // at `work_area.bottom - margin` while `pos_y` moves upward.
        let work_area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        let margin = 16;
        let expected_bottom = work_area.bottom - margin;
        let expected_right = work_area.right - margin;

        let p1 = compute_overlay_placement(width_dip, h1, 96.0, work_area);
        let p2 = compute_overlay_placement(width_dip, h2, 96.0, work_area);
        let p4 = compute_overlay_placement(width_dip, h4, 96.0, work_area);

        for (label, p) in [("1-line", p1), ("2-line", p2), ("4-line", p4)] {
            let h_i32 = i32::try_from(p.key.height).expect("height fits i32");
            let w_i32 = i32::try_from(p.key.width).expect("width fits i32");
            assert_eq!(
                p.pos_y + h_i32,
                expected_bottom,
                "{label} bottom edge must stay pinned at work_area.bottom - margin"
            );
            assert_eq!(
                p.pos_x + w_i32,
                expected_right,
                "{label} right edge must stay pinned at work_area.right - margin"
            );
        }
        assert!(
            p1.pos_y > p2.pos_y && p2.pos_y > p4.pos_y,
            "overlay top edge must move upward as lines grow: p1={}, p2={}, p4={}",
            p1.pos_y,
            p2.pos_y,
            p4.pos_y
        );

        // On a fixed-size tall canvas, a 1-line snapshot must hug the bottom with transparent
        // pixels above the card.
        let png = render_subtitle_snapshot_png(&snap_1, 420, 132, 96.0)
            .expect("render 1-line snapshot onto tall canvas");
        let (w, h, rgba) = decode_png_rgba(&png).expect("decode fixed-canvas PNG");
        let top_half_opaque = (0..(h / 2))
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .any(|(x, y)| rgba[((y * w + x) * 4 + 3) as usize] > 0);
        assert!(
            !top_half_opaque,
            "top half of tall fixed canvas must remain transparent when 1 short line hugs bottom"
        );
        let bottom_band_opaque = ((h - 24)..(h - 4))
            .flat_map(|y| (10..(w - 10)).map(move |x| (x, y)))
            .any(|(x, y)| rgba[((y * w + x) * 4 + 3) as usize] > 180);
        assert!(
            bottom_band_opaque,
            "bottom region of tall fixed canvas must contain the anchored dark card"
        );
    }

    #[test]
    fn multi_utterance_vertical_overflow_evicts_oldest_and_keeps_newest_streaming_dot_visible() {
        let snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![
                SubtitleLine {
                    timestamp_hhmm: "14:30".to_owned(),
                    speaker: SpeakerLabel::Mic,
                    text: "First utterance wraps across several visual lines inside the compact 420 DIP overlay card to consume vertical budget quickly.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:31".to_owned(),
                    speaker: SpeakerLabel::Speaker(1),
                    text: "Second utterance also wraps across multiple lines so that all four utterances together definitely exceed the 132 DIP ceiling.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(2),
                    text: "Third utterance continues the conversation with more wrapped content before the active partial arrives.".to_owned(),
                    is_final: true,
                    overlap: true,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:33".to_owned(),
                    speaker: SpeakerLabel::Mic,
                    text: "Newest streaming partial must remain completely visible at the bottom with its cyan indicator dot.".to_owned(),
                    is_final: false,
                    overlap: false,
                },
            ],
        };

        // Verify suffix selection evicts oldest utterances rather than clipping the newest one.
        let (width_dip, max_height_dip) = overlay_dimensions_dip(12);
        let _com = ComGuard::init_mta().expect("init COM");
        let dwrite = create_dwrite_factory().expect("create dwrite");
        let (font_dip, meta_dip) = compute_font_dips(12);
        let formats = OverlayTextFormats::new(&dwrite, font_dip, meta_dip).expect("formats");
        let metrics = OverlayMetrics::for_surface(12, width_dip, max_height_dip);
        let content_left = metrics.inset + metrics.pad_x;
        let content_right = width_dip - metrics.inset - metrics.pad_x;
        let max_content_h = max_height_dip - metrics.inset * 2.0 - metrics.pad_y * 2.0;

        let (selected, selected_h) = layout_visible_lines(
            &dwrite,
            &formats,
            &snapshot.lines,
            content_left,
            content_right,
            max_content_h,
            &metrics,
        )
        .expect("layout visible lines");
        assert!(
            selected.len() < snapshot.lines.len(),
            "oldest wrapped utterances must be evicted when total height exceeds max_content_h"
        );
        assert!(
            !selected.last().expect("newest line retained").is_final,
            "newest streaming partial must always be retained at the bottom"
        );
        assert!(selected_h <= max_content_h);

        // Render via Direct2D WARP and verify cyan streaming dot (#38BDF8) appears in lower half.
        let png = render_subtitle_snapshot_fitted_png(&snapshot, 96.0)
            .expect("render multi-utterance overflow PNG");
        let (w, h, rgba) = decode_png_rgba(&png).expect("decode overflow PNG");
        assert_eq!(w, 420);
        assert!(h <= 132);
        let cyan_ys = cyan_pixel_y_positions(w, h, &rgba);
        assert!(
            cyan_ys.len() >= 8,
            "expected visible cyan streaming dot pixels in multi-utterance overflow, found {}",
            cyan_ys.len()
        );
        let max_cyan_y = *cyan_ys.iter().max().expect("non-empty cyan_ys");
        assert!(
            max_cyan_y >= h / 2,
            "streaming dot must be visible in lower half of card (max_cyan_y={max_cyan_y}, h={h})"
        );
    }

    #[test]
    fn single_huge_streaming_partial_crops_top_keeps_bottom_dot_and_never_leaks_outside_card() {
        let huge_text = (0..18)
            .map(|i| {
                format!(
                    "segment {i} with enough words to force deep wrapping across many visual lines"
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![SubtitleLine {
                timestamp_hhmm: "14:35".to_owned(),
                speaker: SpeakerLabel::System,
                text: huge_text,
                is_final: false,
                overlap: false,
            }],
        };

        let (width_dip, max_height_dip) = overlay_dimensions_dip(12);
        let (measured_w, measured_h) =
            measure_overlay_surface_dip(&snapshot, width_dip, max_height_dip)
                .expect("measure huge single partial");
        assert_eq!(measured_w, width_dip);
        assert_eq!(
            measured_h, max_height_dip,
            "single overflowing line must cap at max_height_dip"
        );

        let png = render_subtitle_snapshot_fitted_png(&snapshot, 96.0)
            .expect("render single huge partial without error");
        let (w, h, rgba) = decode_png_rgba(&png).expect("decode huge partial PNG");
        assert_eq!((w, h), (420, 132));

        // Cyan streaming dot (#38BDF8) must be clearly visible near the bottom of the card.
        let cyan_ys = cyan_pixel_y_positions(w, h, &rgba);
        assert!(
            cyan_ys.len() >= 8,
            "expected clearly visible cyan streaming dot pixels at bottom of scrolled partial, found {}",
            cyan_ys.len()
        );
        let min_cyan_y = *cyan_ys.iter().min().expect("non-empty cyan_ys");
        let max_cyan_y = *cyan_ys.iter().max().expect("non-empty cyan_ys");
        assert!(
            min_cyan_y >= (h * 2) / 3,
            "scrolled streaming dot should sit in bottom third of card (min_cyan_y={min_cyan_y}, h={h})"
        );
        assert!(
            max_cyan_y < h - 8,
            "scrolled streaming dot must remain inside bottom card padding (max_cyan_y={max_cyan_y}, h={h})"
        );

        // Speaker pill (System amber `#B45309`) remains pinned near the top of the card while
        // the text column scrolls upward.
        let top_third_speaker_pill_pixels = (0..(h / 3))
            .flat_map(|y| (0..(w / 2)).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let idx = ((y * w + x) * 4) as usize;
                is_amber_pill_pixel(&rgba[idx..idx + 4])
            })
            .count();
        assert!(
            top_third_speaker_pill_pixels >= 40,
            "speaker pill must remain pinned in top third while long partial scrolls (found {top_third_speaker_pill_pixels} pixels)"
        );

        // Verify zero pixels leak outside the card rect (`inset = 3` DIP at 12 pt, 96 DPI).
        let outer_margin = 3_u32;
        for y in 0..h {
            for x in 0..w {
                let outside_card = x < outer_margin
                    || x >= w - outer_margin
                    || y < outer_margin
                    || y >= h - outer_margin;
                if outside_card {
                    let alpha = rgba[((y * w + x) * 4 + 3) as usize];
                    assert_eq!(
                        alpha, 0,
                        "pixel ({x}, {y}) outside card rect leaked alpha={alpha}"
                    );
                }
            }
        }
    }

    #[test]
    fn speaker_pill_palette_maps_neutral_speakers_deterministically() {
        let expected_rgb = |color: SpeakerPillColor| -> (u8, u8, u8) {
            let c = color.rgba();
            let to_u8 = |v: f32| -> u8 {
                let scaled = (v * 255.0).round();
                u8::try_from(format!("{scaled:.0}").parse::<u16>().expect("byte")).expect("fits u8")
            };
            (to_u8(c.r), to_u8(c.g), to_u8(c.b))
        };

        assert_eq!(expected_rgb(SpeakerPillColor::Blue), (29, 78, 216));
        assert_eq!(expected_rgb(SpeakerPillColor::Amber), (180, 83, 9));
        assert_eq!(expected_rgb(SpeakerPillColor::Teal), (15, 118, 110));
        assert_eq!(expected_rgb(SpeakerPillColor::Violet), (109, 40, 217));

        assert_eq!(
            speaker_pill_color(SpeakerLabel::Mic),
            SpeakerPillColor::Blue
        );
        assert_eq!(
            speaker_pill_color(SpeakerLabel::System),
            SpeakerPillColor::Amber
        );

        let expected_cycle = [
            (1_u8, SpeakerPillColor::Blue),
            (2, SpeakerPillColor::Amber),
            (3, SpeakerPillColor::Teal),
            (4, SpeakerPillColor::Violet),
            (5, SpeakerPillColor::Blue),
            (6, SpeakerPillColor::Amber),
            (7, SpeakerPillColor::Teal),
            (8, SpeakerPillColor::Violet),
        ];
        for (id, expected) in expected_cycle {
            assert_eq!(
                speaker_pill_color(SpeakerLabel::Speaker(id)),
                expected,
                "Speaker({id}) must map to {expected:?}"
            );
        }

        // Render all four neutral palette colors via WARP and confirm each pill color appears.
        let palette_snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(1),
                    text: "Blue pill check.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(2),
                    text: "Amber pill check.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(3),
                    text: "Teal pill check.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(4),
                    text: "Violet pill check.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
            ],
        };
        let png = render_subtitle_snapshot_fitted_png(&palette_snapshot, 96.0)
            .expect("render 4-color neutral speaker palette");
        let (_, _, rgba) = decode_png_rgba(&png).expect("decode palette PNG");
        assert!(count_matching_pixels(&rgba, is_blue_pill_pixel) >= 40);
        assert!(count_matching_pixels(&rgba, is_amber_pill_pixel) >= 40);
        assert!(count_matching_pixels(&rgba, is_teal_pill_pixel) >= 40);
        assert!(count_matching_pixels(&rgba, is_violet_pill_pixel) >= 40);
    }

    fn group_vertical_clusters(mut ys: Vec<u32>) -> Vec<(u32, u32)> {
        ys.sort_unstable();
        ys.dedup();
        let mut clusters: Vec<(u32, u32)> = Vec::new();
        for y in ys {
            if let Some(last) = clusters.last_mut()
                && y <= last.1 + 2
            {
                last.1 = y;
            } else {
                clusters.push((y, y));
            }
        }
        clusters
    }

    fn assert_zero_outer_margin_leak(width: u32, height: u32, rgba: &[u8], outer_margin: u32) {
        for y in 0..height {
            for x in 0..width {
                if x < outer_margin
                    || x >= width - outer_margin
                    || y < outer_margin
                    || y >= height - outer_margin
                {
                    let alpha = rgba[((y * width + x) * 4 + 3) as usize];
                    assert_eq!(
                        alpha, 0,
                        "pixel ({x}, {y}) outside card rect leaked alpha={alpha}"
                    );
                }
            }
        }
    }

    #[test]
    fn simultaneous_dual_channel_partials_render_cleanly_without_overlap_or_clipping() {
        let snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 12,
            lines: vec![
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Mic,
                    text: "Audio capture and AEC3 are active.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::System,
                    text: "Sounds good, let's test dual live partials.".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(1),
                    text: "Speaking on Mic right now...".to_owned(),
                    is_final: false,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "14:32".to_owned(),
                    speaker: SpeakerLabel::Speaker(2),
                    text: "Simultaneous System reply streaming...".to_owned(),
                    is_final: false,
                    overlap: false,
                },
            ],
        };

        let (width_dip, max_height_dip) = overlay_dimensions_dip(12);
        let _com = ComGuard::init_mta().expect("init COM");
        let dwrite = create_dwrite_factory().expect("create dwrite");
        let (font_dip, meta_dip) = compute_font_dips(12);
        let formats = OverlayTextFormats::new(&dwrite, font_dip, meta_dip).expect("formats");
        let laid_out =
            layout_overlay_snapshot(&dwrite, &formats, &snapshot, width_dip, max_height_dip)
                .expect("layout simultaneous partials");

        assert_eq!(laid_out.selected_lines.len(), 4);
        assert!(laid_out.selected_lines[0].is_final && laid_out.selected_lines[1].is_final);
        assert!(!laid_out.selected_lines[2].is_final && !laid_out.selected_lines[3].is_final);
        assert!(laid_out.selected_lines[2].streaming_dot_offset.is_some());
        assert!(laid_out.selected_lines[3].streaming_dot_offset.is_some());
        assert!(laid_out.snug_surface_h <= max_height_dip);

        let m = &laid_out.metrics;
        let mut cursor_y = m.inset + m.pad_y;
        let mut row_ranges = Vec::new();
        for line in &laid_out.selected_lines {
            let top = cursor_y;
            let bottom = top + line.line_h;
            row_ranges.push((top, bottom));
            cursor_y = bottom + m.line_gap;
        }
        for pair in row_ranges.windows(2) {
            assert!(
                pair[0].1 < pair[1].0,
                "adjacent subtitle lines must not overlap vertically: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        let content_bottom = laid_out.snug_surface_h - m.inset - m.pad_y;
        assert!(
            row_ranges[3].1 <= content_bottom + 1.0,
            "second simultaneous partial bottom ({}) must not clip past content_bottom ({content_bottom})",
            row_ranges[3].1
        );

        let png = render_subtitle_snapshot_fitted_png(&snapshot, 96.0)
            .expect("render dual simultaneous partials PNG");
        let (width, height, rgba) = decode_png_rgba(&png).expect("decode dual partials PNG");
        assert_eq!(width, 420);
        assert!(height <= 132);

        let clusters = group_vertical_clusters(cyan_pixel_y_positions(width, height, &rgba));
        assert_eq!(
            clusters.len(),
            2,
            "expected exactly 2 vertically separated cyan streaming dots, got {clusters:?}"
        );
        assert!(
            clusters[1].0 > clusters[0].1 + 6 && clusters[1].1 < height - 6,
            "dual partial streaming dots must be separated inside padding (h={height}): {clusters:?}"
        );
        assert_zero_outer_margin_leak(width, height, &rgba, 3);
    }
}
