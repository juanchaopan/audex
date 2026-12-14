//! Direct2D/DirectWrite floating subtitle overlay: deterministic WARP offscreen renderer,
//! headless [`WarpOverlayPresenter`], and live click-through Win32 layered overlay window.

use std::sync::OnceLock;

use audex_core::config::{MAX_SUBTITLE_FONT_SIZE, MIN_SUBTITLE_FONT_SIZE};
use audex_core::ports::{
    MAX_SUBTITLE_LINES, OverlayPresenter, PortError, SpeakerLabel, SubtitleLine, SubtitleRenderer,
    SubtitleSnapshot,
};
use windows::Foundation::Numerics::Vector2;
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{D2D_RECT_F, D2D1_COLOR_F};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ELLIPSE, D2D1_ROUNDED_RECT, ID2D1Factory, ID2D1RenderTarget,
    ID2D1SolidColorBrush,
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
    encode_wic_bitmap_as_png, primary_work_area, register_window_class_once, to_wide_null, win_err,
};

const OVERLAY_CLASS_NAME: &str = "AudexSubtitleOverlayClass";
const OVERLAY_BASE_WIDTH_DIP: f32 = 580.0;
const OVERLAY_BASE_HEIGHT_DIP: f32 = 220.0;
const OVERLAY_SCREEN_MARGIN_DIP: f32 = 16.0;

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

struct OverlayResources {
    card_bg: ID2D1SolidColorBrush,
    card_border: ID2D1SolidColorBrush,
    timestamp_text: ID2D1SolidColorBrush,
    pill_me: ID2D1SolidColorBrush,
    pill_remote_primary: ID2D1SolidColorBrush,
    pill_remote_secondary: ID2D1SolidColorBrush,
    pill_text: ID2D1SolidColorBrush,
    overlap_bg: ID2D1SolidColorBrush,
    overlap_border: ID2D1SolidColorBrush,
    overlap_text: ID2D1SolidColorBrush,
    final_text: ID2D1SolidColorBrush,
    partial_text: ID2D1SolidColorBrush,
    streaming_dot: ID2D1SolidColorBrush,
    meta_format: IDWriteTextFormat,
    pill_format: IDWriteTextFormat,
    final_format: IDWriteTextFormat,
    partial_format: IDWriteTextFormat,
}

impl OverlayResources {
    fn new(
        render_target: &ID2D1RenderTarget,
        dwrite: &IDWriteFactory,
        font_dip: f32,
        meta_dip: f32,
    ) -> Result<Self, UiError> {
        let meta_format = create_text_format(
            dwrite,
            meta_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        let pill_format = create_text_format(
            dwrite,
            meta_dip,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_NO_WRAP,
        )?;
        let final_format = create_text_format(
            dwrite,
            font_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_WORD_WRAPPING_WRAP,
        )?;
        let partial_format = create_text_format(
            dwrite,
            font_dip,
            DWRITE_FONT_WEIGHT_NORMAL,
            DWRITE_FONT_STYLE_ITALIC,
            DWRITE_WORD_WRAPPING_WRAP,
        )?;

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
            pill_me: create_solid_brush(render_target, rgba_u8(29, 78, 216, 1.0), "pill_me")?,
            pill_remote_primary: create_solid_brush(
                render_target,
                rgba_u8(180, 83, 9, 1.0),
                "pill_remote_primary",
            )?,
            pill_remote_secondary: create_solid_brush(
                render_target,
                rgba_u8(15, 118, 110, 1.0),
                "pill_remote_secondary",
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
            meta_format,
            pill_format,
            final_format,
            partial_format,
        })
    }

    fn speaker_brush(&self, speaker: SpeakerLabel) -> &ID2D1SolidColorBrush {
        match speaker {
            SpeakerLabel::Me => &self.pill_me,
            SpeakerLabel::Remote | SpeakerLabel::RemoteSpeaker(1) => &self.pill_remote_primary,
            SpeakerLabel::RemoteSpeaker(_) => &self.pill_remote_secondary,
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

struct PillSpec<'a> {
    text: &'a str,
    format: &'a IDWriteTextFormat,
    bg_brush: &'a ID2D1SolidColorBrush,
    border_brush: Option<&'a ID2D1SolidColorBrush>,
    text_brush: &'a ID2D1SolidColorBrush,
    origin_x: f32,
    pill_y: f32,
    pill_h: f32,
    pad_x: f32,
    max_width: f32,
}

fn draw_pill(
    render_target: &ID2D1RenderTarget,
    dwrite: &IDWriteFactory,
    spec: &PillSpec<'_>,
) -> Result<f32, UiError> {
    let (layout, metrics, _) = create_layout(
        dwrite,
        spec.text,
        spec.format,
        spec.max_width.max(1.0),
        spec.pill_h,
    )?;
    let pill_w = metrics.widthIncludingTrailingWhitespace + spec.pad_x * 2.0;
    let rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: spec.origin_x,
            top: spec.pill_y,
            right: spec.origin_x + pill_w,
            bottom: spec.pill_y + spec.pill_h,
        },
        radiusX: 4.0,
        radiusY: 4.0,
    };
    let text_origin = Vector2 {
        x: spec.origin_x + spec.pad_x,
        y: spec.pill_y + ((spec.pill_h - metrics.height) * 0.5).max(0.0),
    };
    // SAFETY: All brushes and text layout belong to the active target/factory.
    unsafe {
        render_target.FillRoundedRectangle(&raw const rect, spec.bg_brush);
        if let Some(border) = spec.border_brush {
            render_target.DrawRoundedRectangle(&raw const rect, border, 1.0, None);
        }
        render_target.DrawTextLayout(
            text_origin,
            &layout,
            spec.text_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }
    Ok(pill_w)
}

struct LineLayoutParams {
    content_left: f32,
    content_right: f32,
    content_bottom: f32,
    font_dip: f32,
    meta_dip: f32,
}

fn draw_subtitle_line(
    render_target: &ID2D1RenderTarget,
    dwrite: &IDWriteFactory,
    res: &OverlayResources,
    line: &SubtitleLine,
    y: f32,
    params: &LineLayoutParams,
) -> Result<f32, UiError> {
    let available_h = (params.content_bottom - y).max(params.font_dip);
    let pill_h = (params.meta_dip * 1.65).round();
    let pill_pad_x = (params.meta_dip * 0.60).clamp(5.0, 10.0);
    let first_line_h = (params.font_dip * 1.32).max(pill_h);
    let pill_y = y + ((first_line_h - pill_h) * 0.5).max(0.0);
    let mut cursor_x = params.content_left;

    // 1. Muted gray `[HH:MM]` timestamp.
    let ts_label = format_timestamp_label(&line.timestamp_hhmm);
    let (ts_layout, ts_metrics, _) = create_layout(
        dwrite,
        &ts_label,
        &res.meta_format,
        (params.content_right - cursor_x).max(1.0),
        pill_h,
    )?;
    let ts_origin = Vector2 {
        x: cursor_x,
        y: pill_y + ((pill_h - ts_metrics.height) * 0.5).max(0.0),
    };
    // SAFETY: `ts_layout` and `res.timestamp_text` are valid during BeginDraw..EndDraw.
    unsafe {
        render_target.DrawTextLayout(
            ts_origin,
            &ts_layout,
            &res.timestamp_text,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }
    cursor_x += ts_metrics
        .widthIncludingTrailingWhitespace
        .max(params.meta_dip * 3.4)
        + 8.0;

    // 2. Color-coded rounded speaker pill.
    let speaker_text = line.speaker.to_string();
    let speaker_w = draw_pill(
        render_target,
        dwrite,
        &PillSpec {
            text: &speaker_text,
            format: &res.pill_format,
            bg_brush: res.speaker_brush(line.speaker),
            border_brush: None,
            text_brush: &res.pill_text,
            origin_x: cursor_x,
            pill_y,
            pill_h,
            pad_x: pill_pad_x,
            max_width: (params.content_right - cursor_x).max(1.0),
        },
    )?;
    cursor_x += speaker_w + 8.0;

    // 3. Optional translucent `[Overlap]` badge.
    if line.overlap {
        let ov_pad = (params.meta_dip * 0.45).clamp(4.0, 8.0);
        let ov_w = draw_pill(
            render_target,
            dwrite,
            &PillSpec {
                text: "[Overlap]",
                format: &res.meta_format,
                bg_brush: &res.overlap_bg,
                border_brush: Some(&res.overlap_border),
                text_brush: &res.overlap_text,
                origin_x: cursor_x,
                pill_y,
                pill_h,
                pad_x: ov_pad,
                max_width: (params.content_right - cursor_x).max(1.0),
            },
        )?;
        cursor_x += ov_w + 8.0;
    }

    // 4. Utterance text (white finalized vs muted italic partial + cyan streaming dot).
    let dot_radius = (params.font_dip * 0.21).clamp(3.0, 5.5);
    let dot_reserve = if line.is_final {
        0.0
    } else {
        dot_radius * 2.0 + 10.0
    };
    let text_max_w = (params.content_right - cursor_x - dot_reserve).max(40.0);
    let text_format = if line.is_final {
        &res.final_format
    } else {
        &res.partial_format
    };
    let text_brush = if line.is_final {
        &res.final_text
    } else {
        &res.partial_text
    };
    let (text_layout, text_metrics, utf16_len) =
        create_layout(dwrite, &line.text, text_format, text_max_w, available_h)?;

    let text_origin = Vector2 { x: cursor_x, y };
    // SAFETY: `text_layout` and `text_brush` are valid for the active `render_target`.
    unsafe {
        render_target.DrawTextLayout(
            text_origin,
            &text_layout,
            text_brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
        );
    }

    if !line.is_final {
        draw_streaming_dot(
            render_target,
            &text_layout,
            utf16_len,
            text_origin,
            params.content_right,
            dot_radius,
            &res.streaming_dot,
        );
    }

    Ok(text_metrics.height.max(first_line_h))
}

fn draw_streaming_dot(
    render_target: &ID2D1RenderTarget,
    layout: &IDWriteTextLayout,
    utf16_len: usize,
    origin: Vector2,
    content_right: f32,
    radius: f32,
    brush: &ID2D1SolidColorBrush,
) {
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

    let (cx, cy) = if hit_ok {
        let dot_x = (origin.x + caret_x + 7.0 + radius).min(content_right - radius);
        let dot_y = origin.y + caret_y + hit_metrics.height * 0.55;
        (dot_x, dot_y)
    } else {
        (origin.x + radius, origin.y + radius * 2.0)
    };

    let ellipse = D2D1_ELLIPSE {
        point: Vector2 { x: cx, y: cy },
        radiusX: radius,
        radiusY: radius,
    };
    // SAFETY: `render_target` and `brush` are valid inside BeginDraw..EndDraw.
    unsafe {
        render_target.FillEllipse(&raw const ellipse, brush);
    }
}

fn compute_font_dips(font_size_pt: u16) -> (f32, f32) {
    let font_dip = f32::from(font_size_pt.clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE));
    let meta_dip = (font_dip * 0.67).clamp(11.0, 18.0);
    (font_dip, meta_dip)
}

#[allow(clippy::cast_precision_loss)]
fn draw_snapshot_onto_target(
    render_target: &ID2D1RenderTarget,
    dwrite: &IDWriteFactory,
    res: &OverlayResources,
    snapshot: &SubtitleSnapshot,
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

    if !snapshot.visible || snapshot.lines.is_empty() {
        // SAFETY: `render_target` is valid; clearing with alpha 0 yields a fully transparent surface.
        unsafe {
            render_target.BeginDraw();
            render_target.Clear(Some(&raw const clear_color));
            render_target
                .EndDraw(None, None)
                .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
        }
        return Ok(());
    }

    let dip_w = (width as f32) * 96.0 / dpi;
    let dip_h = (height as f32) * 96.0 / dpi;
    let (font_dip, meta_dip) = compute_font_dips(snapshot.font_size_pt);

    let inset = 4.0_f32.min(dip_w / 8.0).min(dip_h / 8.0);
    let card_rect = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: inset,
            top: inset,
            right: (dip_w - inset).max(inset + 1.0),
            bottom: (dip_h - inset).max(inset + 1.0),
        },
        radiusX: 10.0,
        radiusY: 10.0,
    };

    let pad_x = 14.0_f32.min(dip_w / 10.0);
    let pad_y = 12.0_f32.min(dip_h / 10.0);
    let params = LineLayoutParams {
        content_left: card_rect.rect.left + pad_x,
        content_right: (card_rect.rect.right - pad_x).max(card_rect.rect.left + pad_x + 40.0),
        content_bottom: (card_rect.rect.bottom - pad_y).max(card_rect.rect.top + pad_y + font_dip),
        font_dip,
        meta_dip,
    };
    let line_gap = (font_dip * 0.35).clamp(4.0, 10.0);

    // SAFETY: `render_target` and all created brushes stay alive across BeginDraw..EndDraw.
    unsafe {
        render_target.BeginDraw();
        render_target.Clear(Some(&raw const clear_color));
        render_target.FillRoundedRectangle(&raw const card_rect, &res.card_bg);
        render_target.DrawRoundedRectangle(&raw const card_rect, &res.card_border, 1.0, None);
    }

    let mut y = card_rect.rect.top + pad_y;
    let mut draw_result = Ok(());
    for line in visible_subtitle_lines(&snapshot.lines) {
        if y >= params.content_bottom {
            break;
        }
        match draw_subtitle_line(render_target, dwrite, res, line, y, &params) {
            Ok(consumed_h) => y += consumed_h + line_gap,
            Err(err) => {
                draw_result = Err(err);
                break;
            }
        }
    }

    // SAFETY: Always pair `BeginDraw` with `EndDraw` even if a line draw call returned an error.
    let end_result = unsafe {
        render_target
            .EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))
    };
    draw_result?;
    end_result?;

    Ok(())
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
        return Ok((wic_factory, wic_bitmap));
    }

    let dwrite = create_dwrite_factory()?;
    let (font_dip, meta_dip) = compute_font_dips(snapshot.font_size_pt);
    let res = OverlayResources::new(&render_target, &dwrite, font_dip, meta_dip)?;
    draw_snapshot_onto_target(&render_target, &dwrite, &res, snapshot, width, height, dpi)?;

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
    font_size_pt: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OverlayPlacement {
    pos_x: i32,
    pos_y: i32,
    key: OverlaySurfaceKey,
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
        dwrite_factory: &IDWriteFactory,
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
        let (font_dip, meta_dip) = compute_font_dips(key.font_size_pt);
        let resources = OverlayResources::new(&render_target, dwrite_factory, font_dip, meta_dip)?;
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
        dwrite: &IDWriteFactory,
        snapshot: &SubtitleSnapshot,
        pos_x: i32,
        pos_y: i32,
    ) -> Result<(), UiError> {
        let dpi = f32::from_bits(self.key.dpi_bits);
        draw_snapshot_onto_target(
            &self.render_target,
            dwrite,
            &self.resources,
            snapshot,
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

/// Live Win32 always-on-top, click-through, non-focus-stealing bottom-right layered subtitle
/// overlay window backed by Direct2D/DirectWrite + `UpdateLayeredWindow` with cached surfaces.
pub struct Win32SubtitleOverlayWindow {
    hwnd: HWND,
    visible: bool,
    wic_factory: IWICImagingFactory,
    d2d_factory: ID2D1Factory,
    dwrite_factory: IDWriteFactory,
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
    /// above the taskbar, or hides the window when `!snapshot.visible || snapshot.lines.is_empty()`.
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
        let work_w = (work_area.right - work_area.left).max(320);
        let work_h = (work_area.bottom - work_area.top).max(160);
        let clamped_font_pt = snapshot
            .font_size_pt
            .clamp(MIN_SUBTITLE_FONT_SIZE, MAX_SUBTITLE_FONT_SIZE);
        let font_scale = (f32::from(clamped_font_pt) / 18.0).max(1.0);
        let target_w = ((OVERLAY_BASE_WIDTH_DIP * font_scale.min(1.35) * scale).round() as i32)
            .min(work_w - 16);
        let target_h =
            ((OVERLAY_BASE_HEIGHT_DIP * font_scale * 1.15 * scale).round() as i32).min(work_h - 16);
        let margin = (OVERLAY_SCREEN_MARGIN_DIP * scale).round() as i32;

        let pos_x = (work_area.right - target_w - margin).max(work_area.left);
        let pos_y = (work_area.bottom - target_h - margin).max(work_area.top);

        let width_u32 = u32::try_from(target_w.max(1)).unwrap_or(1);
        let height_u32 = u32::try_from(target_h.max(1)).unwrap_or(1);

        let key = OverlaySurfaceKey {
            width: width_u32,
            height: height_u32,
            dpi_bits: dpi.to_bits(),
            font_size_pt: clamped_font_pt,
        };
        let placement = OverlayPlacement { pos_x, pos_y, key };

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
                &self.dwrite_factory,
                key,
            )?);
        }

        if let Some(surface) = self.cached_surface.as_mut() {
            surface.render_and_present(self.hwnd, &self.dwrite_factory, snapshot, pos_x, pos_y)?;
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
    use crate::win_util::PNG_MAGIC;

    fn sample_line(idx: usize, overlap: bool) -> SubtitleLine {
        SubtitleLine {
            timestamp_hhmm: format!("14:{idx:02}"),
            speaker: SpeakerLabel::RemoteSpeaker(1),
            text: format!("Line {idx}"),
            is_final: true,
            overlap,
        }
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
                speaker: SpeakerLabel::RemoteSpeaker(2),
                text: "Narrow surface test".to_owned(),
                is_final: false,
                overlap: true,
            }],
        };

        let png = render_subtitle_snapshot_png(&snapshot, 48, 48, 96.0)
            .expect("narrow surface must clamp DirectWrite max_width and succeed");
        assert!(png.starts_with(&PNG_MAGIC));
    }
}
