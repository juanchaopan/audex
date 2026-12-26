//! Deterministic Direct2D/DirectWrite/WIC WARP offscreen renderer for the `Settings -> Models`
//! GPU detection, dynamic Execution Provider dropdown, isolated CUDA Runtime Pack, Auto-Listen
//! VAD, and Installed/Available model summary component baselines.

use audex_core::hardware::{CudaRuntimeState, format_binary_size_bytes};
use windows::Win32::Graphics::Direct2D::Common::{D2D_RECT_F, D2D1_COLOR_F};
use windows::Win32::Graphics::Direct2D::{
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ROUNDED_RECT,
    ID2D1RenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE, DWRITE_FONT_STYLE_ITALIC,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_PARAGRAPH_ALIGNMENT_NEAR, DWRITE_PIXEL_GEOMETRY_FLAT, DWRITE_RENDERING_MODE_NATURAL,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_WORD_WRAPPING,
    DWRITE_WORD_WRAPPING_NO_WRAP, DWRITE_WORD_WRAPPING_WRAP, IDWriteFactory, IDWriteTextFormat,
};
use windows::core::w;

use crate::settings::{CudaPackRowView, SettingsFormState, VadRowView, format_disk_size_mb};
use crate::win_util::{
    ComGuard, UiError, create_dwrite_factory, create_software_render_target, create_solid_brush,
    encode_wic_bitmap_as_png, win_err,
};

const fn rgb(r: u8, g: u8, b: u8) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: (r as f32) / 255.0,
        g: (g as f32) / 255.0,
        b: (b as f32) / 255.0,
        a: 1.0,
    }
}

struct PanelPalette {
    canvas_bg: ID2D1SolidColorBrush,
    card_bg: ID2D1SolidColorBrush,
    card_border: ID2D1SolidColorBrush,
    divider: ID2D1SolidColorBrush,
    text_primary: ID2D1SolidColorBrush,
    text_secondary: ID2D1SolidColorBrush,
    text_muted: ID2D1SolidColorBrush,
    accent_bg: ID2D1SolidColorBrush,
    accent_text: ID2D1SolidColorBrush,
    blue_pill_bg: ID2D1SolidColorBrush,
    blue_pill_fg: ID2D1SolidColorBrush,
    green_pill_bg: ID2D1SolidColorBrush,
    green_pill_fg: ID2D1SolidColorBrush,
    amber_pill_bg: ID2D1SolidColorBrush,
    amber_pill_fg: ID2D1SolidColorBrush,
    neutral_pill_bg: ID2D1SolidColorBrush,
    neutral_pill_fg: ID2D1SolidColorBrush,
    danger_bg: ID2D1SolidColorBrush,
    danger_fg: ID2D1SolidColorBrush,
    danger_border: ID2D1SolidColorBrush,
    dropdown_selected_bg: ID2D1SolidColorBrush,
    track_bg: ID2D1SolidColorBrush,
}

impl PanelPalette {
    fn new(rt: &ID2D1RenderTarget) -> Result<Self, UiError> {
        Ok(Self {
            canvas_bg: create_solid_brush(rt, rgb(243, 244, 246), "canvas_bg")?,
            card_bg: create_solid_brush(rt, rgb(255, 255, 255), "card_bg")?,
            card_border: create_solid_brush(rt, rgb(226, 232, 240), "card_border")?,
            divider: create_solid_brush(rt, rgb(229, 231, 235), "divider")?,
            text_primary: create_solid_brush(rt, rgb(15, 23, 42), "text_primary")?,
            text_secondary: create_solid_brush(rt, rgb(71, 85, 105), "text_secondary")?,
            text_muted: create_solid_brush(rt, rgb(148, 163, 184), "text_muted")?,
            accent_bg: create_solid_brush(rt, rgb(0, 103, 192), "accent_bg")?,
            accent_text: create_solid_brush(rt, rgb(255, 255, 255), "accent_text")?,
            blue_pill_bg: create_solid_brush(rt, rgb(224, 242, 254), "blue_pill_bg")?,
            blue_pill_fg: create_solid_brush(rt, rgb(3, 105, 161), "blue_pill_fg")?,
            green_pill_bg: create_solid_brush(rt, rgb(220, 252, 231), "green_pill_bg")?,
            green_pill_fg: create_solid_brush(rt, rgb(21, 128, 61), "green_pill_fg")?,
            amber_pill_bg: create_solid_brush(rt, rgb(254, 243, 199), "amber_pill_bg")?,
            amber_pill_fg: create_solid_brush(rt, rgb(180, 83, 9), "amber_pill_fg")?,
            neutral_pill_bg: create_solid_brush(rt, rgb(241, 245, 249), "neutral_pill_bg")?,
            neutral_pill_fg: create_solid_brush(rt, rgb(100, 116, 139), "neutral_pill_fg")?,
            danger_bg: create_solid_brush(rt, rgb(254, 226, 226), "danger_bg")?,
            danger_fg: create_solid_brush(rt, rgb(185, 28, 28), "danger_fg")?,
            danger_border: create_solid_brush(rt, rgb(248, 113, 113), "danger_border")?,
            dropdown_selected_bg: create_solid_brush(
                rt,
                rgb(239, 246, 255),
                "dropdown_selected_bg",
            )?,
            track_bg: create_solid_brush(rt, rgb(226, 232, 240), "track_bg")?,
        })
    }
}

struct PanelFormats {
    title: IDWriteTextFormat,
    heading: IDWriteTextFormat,
    body: IDWriteTextFormat,
    body_italic: IDWriteTextFormat,
    small: IDWriteTextFormat,
    pill: IDWriteTextFormat,
    button: IDWriteTextFormat,
    button_small: IDWriteTextFormat,
}

impl PanelFormats {
    fn new(dw: &IDWriteFactory) -> Result<Self, UiError> {
        let regular = DWRITE_FONT_WEIGHT_NORMAL;
        let semibold = DWRITE_FONT_WEIGHT_SEMI_BOLD;
        let normal = DWRITE_FONT_STYLE_NORMAL;
        let italic = DWRITE_FONT_STYLE_ITALIC;
        let wrap = DWRITE_WORD_WRAPPING_WRAP;
        let nowrap = DWRITE_WORD_WRAPPING_NO_WRAP;
        Ok(Self {
            title: make_fmt(dw, 14.0, semibold, normal, nowrap, false)?,
            heading: make_fmt(dw, 12.5, semibold, normal, nowrap, false)?,
            body: make_fmt(dw, 11.5, regular, normal, wrap, false)?,
            body_italic: make_fmt(dw, 11.5, regular, italic, nowrap, false)?,
            small: make_fmt(dw, 10.5, regular, normal, wrap, false)?,
            pill: make_fmt(dw, 10.5, semibold, normal, nowrap, true)?,
            button: make_fmt(dw, 11.5, semibold, normal, nowrap, true)?,
            button_small: make_fmt(dw, 10.5, regular, normal, nowrap, true)?,
        })
    }
}

struct PanelCtx<'a> {
    rt: &'a ID2D1RenderTarget,
    pal: &'a PanelPalette,
    fmt: &'a PanelFormats,
    card_left: f32,
    card_right: f32,
}

fn make_fmt(
    dw: &IDWriteFactory,
    size_dip: f32,
    weight: DWRITE_FONT_WEIGHT,
    style: DWRITE_FONT_STYLE,
    wrapping: DWRITE_WORD_WRAPPING,
    centered: bool,
) -> Result<IDWriteTextFormat, UiError> {
    // SAFETY: `dw` is a valid DirectWrite factory and font/locale strings are null-terminated UTF-16.
    let fmt = unsafe {
        dw.CreateTextFormat(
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
        fmt.SetTextAlignment(if centered {
            DWRITE_TEXT_ALIGNMENT_CENTER
        } else {
            DWRITE_TEXT_ALIGNMENT_LEADING
        })
        .map_err(win_err("IDWriteTextFormat::SetTextAlignment"))?;
        fmt.SetParagraphAlignment(if centered {
            DWRITE_PARAGRAPH_ALIGNMENT_CENTER
        } else {
            DWRITE_PARAGRAPH_ALIGNMENT_NEAR
        })
        .map_err(win_err("IDWriteTextFormat::SetParagraphAlignment"))?;
    }
    Ok(fmt)
}

fn draw_text(
    rt: &ID2D1RenderTarget,
    text: &str,
    fmt: &IDWriteTextFormat,
    rect: D2D_RECT_F,
    brush: &ID2D1SolidColorBrush,
) {
    let wide: Vec<u16> = text.encode_utf16().collect();
    // SAFETY: `rt`, `fmt`, and `brush` belong to the active Direct2D draw pass and `wide` stays
    // alive across the synchronous `DrawText` call.
    unsafe {
        rt.DrawText(
            &wide,
            fmt,
            &raw const rect,
            brush,
            D2D1_DRAW_TEXT_OPTIONS_CLIP,
            DWRITE_MEASURING_MODE_NATURAL,
        );
    }
}

fn draw_rounded_box(
    rt: &ID2D1RenderTarget,
    rect: D2D_RECT_F,
    radius: f32,
    fill: &ID2D1SolidColorBrush,
    border: Option<&ID2D1SolidColorBrush>,
) {
    let rr = D2D1_ROUNDED_RECT {
        rect,
        radiusX: radius,
        radiusY: radius,
    };
    // SAFETY: `rt` is inside BeginDraw..EndDraw and brushes are valid on `rt`.
    unsafe {
        rt.FillRoundedRectangle(&raw const rr, fill);
        if let Some(stroke) = border {
            rt.DrawRoundedRectangle(&raw const rr, stroke, 1.0, None);
        }
    }
}

fn draw_pill(
    ctx: &PanelCtx<'_>,
    text: &str,
    rect: D2D_RECT_F,
    bg: &ID2D1SolidColorBrush,
    fg: &ID2D1SolidColorBrush,
) {
    draw_rounded_box(ctx.rt, rect, 10.0, bg, None);
    draw_text(ctx.rt, text, &ctx.fmt.pill, rect, fg);
}

fn draw_divider(ctx: &PanelCtx<'_>, y: f32) {
    let line = D2D_RECT_F {
        left: ctx.card_left + 16.0,
        top: y,
        right: ctx.card_right - 16.0,
        bottom: y + 1.0,
    };
    // SAFETY: `rt` is inside BeginDraw..EndDraw and `divider` brush is valid on `rt`.
    unsafe {
        ctx.rt.FillRectangle(&raw const line, &ctx.pal.divider);
    }
}

fn ep_description_for_state(form: &SettingsFormState, cuda_view: &CudaPackRowView) -> &'static str {
    if !form.hardware.has_nvidia_gpu {
        "Auto, DirectML, and CPU remain selectable on AMD/Intel GPUs. CUDA stays visible as unavailable."
    } else if !form.hardware.has_nvidia_driver {
        "Install NVIDIA driver >= 528.33 before enabling CUDA. Bundled DirectML + CPU remains active."
    } else if form.hardware.is_cuda_ready() {
        "INT8 profiles run on CPU (0 MB VRAM); DirectML / isolated CUDA accelerates FP32 Whisper & Conv-TasNet."
    } else if cuda_view.progress_percent.is_some() {
        "Bundled DirectML + CPU remains active while the isolated CUDA runtime pack installs in the background."
    } else {
        "CUDA becomes selectable once the optional runtime pack below is installed. Default installer stays ~24 MB DirectML."
    }
}

/// Renders a deterministic Direct2D + DirectWrite + WIC WARP offscreen PNG preview of the
/// `Settings -> Models` GPU detection banner, dynamic Execution Provider dropdown (including
/// selection gating), CUDA Runtime Pack controls, Auto-Listen VAD row, and installed/available
/// model summary directly from [`SettingsFormState`].
#[allow(clippy::cast_precision_loss)]
pub fn render_settings_models_gpu_panel_png(
    form: &SettingsFormState,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, UiError> {
    let _com = ComGuard::init_mta()?;
    let (wic_factory, wic_bitmap, rt) = create_software_render_target(width, height, 96.0)?;
    let dw = create_dwrite_factory()?;
    // Pin explicit grayscale DirectWrite rendering params so glyph coverage is 100% deterministic
    // across Windows display/ClearType configurations and parallel test processes.
    // SAFETY: `dw` is a valid `IDWriteFactory` and `rt` is a valid software `ID2D1RenderTarget`.
    let rendering_params = unsafe {
        dw.CreateCustomRenderingParams(
            1.8,
            0.5,
            0.0,
            DWRITE_PIXEL_GEOMETRY_FLAT,
            DWRITE_RENDERING_MODE_NATURAL,
        )
    }
    .map_err(win_err("IDWriteFactory::CreateCustomRenderingParams"))?;
    // SAFETY: `rendering_params` is a valid `IDWriteRenderingParams` applied to `rt`.
    unsafe {
        rt.SetTextRenderingParams(&rendering_params);
    }

    let pal = PanelPalette::new(&rt)?;
    let fmt = PanelFormats::new(&dw)?;
    let w = width as f32;
    let h = height as f32;
    let ctx = PanelCtx {
        rt: &rt,
        pal: &pal,
        fmt: &fmt,
        card_left: 16.0,
        card_right: w - 16.0,
    };
    let cuda_view = form.cuda_pack_row_view();
    let vad_view = form.vad_row_view();

    // SAFETY: All Direct2D/DirectWrite resources are valid for the duration of BeginDraw..EndDraw.
    unsafe {
        rt.BeginDraw();
        rt.SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        let full = D2D_RECT_F {
            left: 0.0,
            top: 0.0,
            right: w,
            bottom: h,
        };
        rt.FillRectangle(&raw const full, &pal.canvas_bg);
    }

    draw_text(
        &rt,
        "Audex Settings  \u{00b7}  Models",
        &fmt.title,
        D2D_RECT_F {
            left: 16.0,
            top: 12.0,
            right: w - 16.0,
            bottom: 36.0,
        },
        &pal.text_primary,
    );

    let top_card = D2D_RECT_F {
        left: ctx.card_left,
        top: 42.0,
        right: ctx.card_right,
        bottom: 392.0,
    };
    draw_rounded_box(&rt, top_card, 8.0, &pal.card_bg, Some(&pal.card_border));

    draw_gpu_banner(&ctx, &cuda_view);
    draw_divider(&ctx, 102.0);
    draw_execution_provider_section(&ctx, form, &cuda_view);
    draw_divider(&ctx, 260.0);
    draw_cuda_pack_section(&ctx, form, &cuda_view);
    draw_divider(&ctx, 336.0);
    draw_vad_section(&ctx, &vad_view);
    draw_models_summary_card(&ctx, form, 404.0, h - 52.0);
    draw_footer_bar(&ctx, h - 42.0);

    // SAFETY: Matching `BeginDraw` above.
    unsafe {
        rt.EndDraw(None, None)
            .map_err(win_err("ID2D1RenderTarget::EndDraw"))?;
    }

    encode_wic_bitmap_as_png(&wic_factory, &wic_bitmap, width, height)
}

fn draw_gpu_banner(ctx: &PanelCtx<'_>, cuda_view: &CudaPackRowView) {
    let text_right = (ctx.card_right - 252.0).max(ctx.card_left + 160.0);
    draw_text(
        ctx.rt,
        &cuda_view.gpu_summary_line,
        &ctx.fmt.heading,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 54.0,
            right: text_right,
            bottom: 74.0,
        },
        &ctx.pal.text_primary,
    );
    draw_text(
        ctx.rt,
        &cuda_view.providers_status_line,
        &ctx.fmt.small,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 76.0,
            right: text_right,
            bottom: 98.0,
        },
        &ctx.pal.text_secondary,
    );

    let (dml_fill, dml_text) = if cuda_view.directml_badge == "DirectML Ready" {
        (&ctx.pal.blue_pill_bg, &ctx.pal.blue_pill_fg)
    } else {
        (&ctx.pal.neutral_pill_bg, &ctx.pal.neutral_pill_fg)
    };
    draw_pill(
        ctx,
        &cuda_view.directml_badge,
        D2D_RECT_F {
            left: ctx.card_right - 242.0,
            top: 62.0,
            right: ctx.card_right - 134.0,
            bottom: 84.0,
        },
        dml_fill,
        dml_text,
    );

    let (cuda_fill, cuda_text) = match cuda_view.cuda_badge.as_str() {
        "CUDA Ready" => (&ctx.pal.green_pill_bg, &ctx.pal.green_pill_fg),
        "CUDA Not Installed" => (&ctx.pal.amber_pill_bg, &ctx.pal.amber_pill_fg),
        "CUDA Installing" => (&ctx.pal.blue_pill_bg, &ctx.pal.blue_pill_fg),
        "CUDA Error" => (&ctx.pal.danger_bg, &ctx.pal.danger_fg),
        _ => (&ctx.pal.neutral_pill_bg, &ctx.pal.neutral_pill_fg),
    };
    draw_pill(
        ctx,
        &cuda_view.cuda_badge,
        D2D_RECT_F {
            left: ctx.card_right - 128.0,
            top: 62.0,
            right: ctx.card_right - 16.0,
            bottom: 84.0,
        },
        cuda_fill,
        cuda_text,
    );
}

#[allow(clippy::cast_precision_loss)]
fn draw_execution_provider_section(
    ctx: &PanelCtx<'_>,
    form: &SettingsFormState,
    cuda_view: &CudaPackRowView,
) {
    let combo_left = ctx.card_right - 296.0;
    let combo_right = ctx.card_right - 16.0;

    draw_text(
        ctx.rt,
        "Execution Provider",
        &ctx.fmt.heading,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 112.0,
            right: combo_left - 16.0,
            bottom: 132.0,
        },
        &ctx.pal.text_primary,
    );
    draw_text(
        ctx.rt,
        ep_description_for_state(form, cuda_view),
        &ctx.fmt.small,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 134.0,
            right: combo_left - 16.0,
            bottom: 248.0,
        },
        &ctx.pal.text_secondary,
    );

    let options = form.provider_options();
    let selected_ep = form.display_selected_execution_provider();
    let selected_label = options
        .iter()
        .find(|opt| opt.provider == selected_ep)
        .map_or("Auto", |opt| opt.label.as_str());

    let combo_rect = D2D_RECT_F {
        left: combo_left,
        top: 112.0,
        right: combo_right,
        bottom: 138.0,
    };
    draw_rounded_box(
        ctx.rt,
        combo_rect,
        5.0,
        &ctx.pal.card_bg,
        Some(&ctx.pal.card_border),
    );
    draw_text(
        ctx.rt,
        selected_label,
        &ctx.fmt.body,
        D2D_RECT_F {
            left: combo_left + 10.0,
            top: 117.0,
            right: combo_right - 24.0,
            bottom: 136.0,
        },
        &ctx.pal.text_primary,
    );
    draw_text(
        ctx.rt,
        "\u{25be}",
        &ctx.fmt.body,
        D2D_RECT_F {
            left: combo_right - 20.0,
            top: 116.0,
            right: combo_right - 6.0,
            bottom: 136.0,
        },
        &ctx.pal.text_secondary,
    );

    let menu_rect = D2D_RECT_F {
        left: combo_left,
        top: 142.0,
        right: combo_right,
        bottom: 250.0,
    };
    draw_rounded_box(
        ctx.rt,
        menu_rect,
        6.0,
        &ctx.pal.card_bg,
        Some(&ctx.pal.card_border),
    );

    for (idx, option) in options.iter().enumerate() {
        let row_top = 146.0 + (idx as f32) * 25.0;
        let row_rect = D2D_RECT_F {
            left: combo_left + 4.0,
            top: row_top,
            right: combo_right - 4.0,
            bottom: row_top + 23.0,
        };
        let is_selected = option.provider == selected_ep;
        if is_selected {
            draw_rounded_box(ctx.rt, row_rect, 4.0, &ctx.pal.dropdown_selected_bg, None);
        }
        let (text_fmt, text_brush) = if !option.selectable {
            (&ctx.fmt.body_italic, &ctx.pal.text_muted)
        } else if is_selected {
            (&ctx.fmt.body, &ctx.pal.accent_bg)
        } else {
            (&ctx.fmt.body, &ctx.pal.text_primary)
        };
        let label = if is_selected {
            format!("\u{2713} {}", option.label)
        } else {
            format!("   {}", option.label)
        };
        draw_text(
            ctx.rt,
            &label,
            text_fmt,
            D2D_RECT_F {
                left: row_rect.left + 6.0,
                top: row_rect.top + 3.0,
                right: row_rect.right - 6.0,
                bottom: row_rect.bottom,
            },
            text_brush,
        );
    }
}

fn draw_cuda_pack_section(
    ctx: &PanelCtx<'_>,
    form: &SettingsFormState,
    cuda_view: &CudaPackRowView,
) {
    let text_right = (ctx.card_right - 252.0).max(ctx.card_left + 200.0);
    let status_brush = if cuda_view.is_error {
        &ctx.pal.danger_fg
    } else {
        &ctx.pal.text_primary
    };
    let (headline, progress_caption) = match &form.hardware.cuda_runtime {
        CudaRuntimeState::Installing {
            stage,
            archive_index,
            archive_count,
            bytes_downloaded,
            total_bytes,
        } if form.hardware.has_nvidia_gpu && form.hardware.has_nvidia_driver => {
            let pct = cuda_view.progress_percent.unwrap_or(0);
            let dl_str = format_binary_size_bytes(*bytes_downloaded);
            let caption = match total_bytes {
                Some(total) => format!(
                    "{pct}% \u{00b7} {dl_str} / {}",
                    format_binary_size_bytes(*total)
                ),
                None => format!("{dl_str} downloaded"),
            };
            let stage_text = if stage.trim().is_empty() {
                format!("Downloading archive {archive_index}/{archive_count}")
            } else {
                stage.trim().to_owned()
            };
            (
                format!("CUDA Runtime Pack \u{00b7} {stage_text}"),
                Some(caption),
            )
        }
        _ => (cuda_view.pack_status_line.clone(), None),
    };

    draw_text(
        ctx.rt,
        &headline,
        &ctx.fmt.heading,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 270.0,
            right: text_right,
            bottom: 290.0,
        },
        status_brush,
    );
    draw_text(
        ctx.rt,
        &cuda_view.license_or_hint_line,
        &ctx.fmt.small,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 292.0,
            right: text_right,
            bottom: 332.0,
        },
        &ctx.pal.text_secondary,
    );

    draw_cuda_pack_actions(ctx, cuda_view, progress_caption.as_deref());
}

fn draw_cuda_installing_actions(ctx: &PanelCtx<'_>, pct: u32, progress_caption: Option<&str>) {
    let track_left = ctx.card_right - 242.0;
    let track_right = ctx.card_right - 90.0;
    let track = D2D_RECT_F {
        left: track_left,
        top: 296.0,
        right: track_right,
        bottom: 304.0,
    };
    draw_rounded_box(ctx.rt, track, 4.0, &ctx.pal.track_bg, None);
    let fill_w = (track_right - track_left)
        * (f32::from(u16::try_from(pct.min(100)).unwrap_or(100)) / 100.0);
    if fill_w > 1.0 {
        let fill = D2D_RECT_F {
            left: track_left,
            top: 296.0,
            right: track_left + fill_w,
            bottom: 304.0,
        };
        draw_rounded_box(ctx.rt, fill, 4.0, &ctx.pal.accent_bg, None);
    }
    let fallback = format!("{pct}%");
    let caption = progress_caption.unwrap_or(&fallback);
    draw_text(
        ctx.rt,
        caption,
        &ctx.fmt.small,
        D2D_RECT_F {
            left: track_left,
            top: 276.0,
            right: track_right,
            bottom: 294.0,
        },
        &ctx.pal.text_secondary,
    );
    let cancel_rect = D2D_RECT_F {
        left: ctx.card_right - 82.0,
        top: 282.0,
        right: ctx.card_right - 16.0,
        bottom: 308.0,
    };
    draw_rounded_box(
        ctx.rt,
        cancel_rect,
        5.0,
        &ctx.pal.card_bg,
        Some(&ctx.pal.danger_border),
    );
    draw_text(
        ctx.rt,
        "Cancel",
        &ctx.fmt.button,
        cancel_rect,
        &ctx.pal.danger_fg,
    );
}

fn draw_cuda_pack_actions(
    ctx: &PanelCtx<'_>,
    cuda_view: &CudaPackRowView,
    progress_caption: Option<&str>,
) {
    if let Some(pct) = cuda_view.progress_percent {
        draw_cuda_installing_actions(ctx, pct, progress_caption);
    } else if cuda_view.show_delete {
        draw_pill(
            ctx,
            "Ready",
            D2D_RECT_F {
                left: ctx.card_right - 146.0,
                top: 284.0,
                right: ctx.card_right - 90.0,
                bottom: 306.0,
            },
            &ctx.pal.green_pill_bg,
            &ctx.pal.green_pill_fg,
        );
        let del_rect = D2D_RECT_F {
            left: ctx.card_right - 82.0,
            top: 282.0,
            right: ctx.card_right - 16.0,
            bottom: 308.0,
        };
        draw_rounded_box(
            ctx.rt,
            del_rect,
            5.0,
            &ctx.pal.card_bg,
            Some(&ctx.pal.danger_border),
        );
        draw_text(
            ctx.rt,
            "Delete",
            &ctx.fmt.button,
            del_rect,
            &ctx.pal.danger_fg,
        );
    } else if cuda_view.show_install {
        let install_rect = D2D_RECT_F {
            left: ctx.card_right - 242.0,
            top: 282.0,
            right: ctx.card_right - 172.0,
            bottom: 308.0,
        };
        let (btn_fill, btn_text) = if cuda_view.install_enabled {
            (&ctx.pal.accent_bg, &ctx.pal.accent_text)
        } else {
            (&ctx.pal.neutral_pill_bg, &ctx.pal.neutral_pill_fg)
        };
        draw_rounded_box(ctx.rt, install_rect, 5.0, btn_fill, None);
        draw_text(
            ctx.rt,
            cuda_view.install_label,
            &ctx.fmt.button,
            install_rect,
            btn_text,
        );

        if cuda_view.show_import_offline {
            let imp_rect = D2D_RECT_F {
                left: ctx.card_right - 164.0,
                top: 282.0,
                right: ctx.card_right - 16.0,
                bottom: 308.0,
            };
            let imp_text = if cuda_view.import_offline_enabled {
                &ctx.pal.text_primary
            } else {
                &ctx.pal.text_muted
            };
            draw_rounded_box(
                ctx.rt,
                imp_rect,
                5.0,
                &ctx.pal.card_bg,
                Some(&ctx.pal.card_border),
            );
            draw_text(
                ctx.rt,
                "Import Offline Folder...",
                &ctx.fmt.button_small,
                imp_rect,
                imp_text,
            );
        }
    } else {
        draw_pill(
            ctx,
            "Requires NVIDIA GPU",
            D2D_RECT_F {
                left: ctx.card_right - 154.0,
                top: 284.0,
                right: ctx.card_right - 16.0,
                bottom: 306.0,
            },
            &ctx.pal.neutral_pill_bg,
            &ctx.pal.neutral_pill_fg,
        );
    }
}

fn draw_vad_section(ctx: &PanelCtx<'_>, vad_view: &VadRowView) {
    draw_text(
        ctx.rt,
        &vad_view.full_text,
        &ctx.fmt.heading,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 344.0,
            right: ctx.card_right - 120.0,
            bottom: 364.0,
        },
        if vad_view.is_error {
            &ctx.pal.danger_fg
        } else {
            &ctx.pal.text_primary
        },
    );
    draw_text(
        ctx.rt,
        "Automatically downloaded for Auto-listen mode (or installed via Import Offline Folder).",
        &ctx.fmt.small,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: 365.0,
            right: ctx.card_right - 120.0,
            bottom: 386.0,
        },
        &ctx.pal.text_secondary,
    );

    let (vad_fill, vad_text) = if vad_view.status_label == "Ready" {
        (&ctx.pal.green_pill_bg, &ctx.pal.green_pill_fg)
    } else if vad_view.is_error {
        (&ctx.pal.danger_bg, &ctx.pal.danger_fg)
    } else if vad_view.status_label.starts_with("Downloading") {
        (&ctx.pal.blue_pill_bg, &ctx.pal.blue_pill_fg)
    } else {
        (&ctx.pal.neutral_pill_bg, &ctx.pal.neutral_pill_fg)
    };
    draw_pill(
        ctx,
        &vad_view.status_label,
        D2D_RECT_F {
            left: ctx.card_right - 108.0,
            top: 354.0,
            right: ctx.card_right - 16.0,
            bottom: 376.0,
        },
        vad_fill,
        vad_text,
    );
}

fn draw_models_summary_card(ctx: &PanelCtx<'_>, form: &SettingsFormState, top: f32, bottom: f32) {
    if bottom <= top + 24.0 {
        return;
    }
    draw_rounded_box(
        ctx.rt,
        D2D_RECT_F {
            left: ctx.card_left,
            top,
            right: ctx.card_right,
            bottom,
        },
        8.0,
        &ctx.pal.card_bg,
        Some(&ctx.pal.card_border),
    );

    let installed = form.installed_model_rows();
    let available = form.available_model_rows();
    let header = format!(
        "Installed Models ({})  \u{00b7}  Available Catalog ({})",
        installed.len(),
        available.len()
    );
    draw_text(
        ctx.rt,
        &header,
        &ctx.fmt.heading,
        D2D_RECT_F {
            left: ctx.card_left + 16.0,
            top: top + 12.0,
            right: ctx.card_right - 16.0,
            bottom: top + 32.0,
        },
        &ctx.pal.text_primary,
    );

    let mut y = top + 38.0;
    for row in installed.iter().take(3) {
        if y + 22.0 > bottom - 8.0 {
            break;
        }
        let line = format!(
            "{}  \u{00b7}  {}  \u{00b7}  {}",
            row.display_name,
            row.vram_label,
            format_disk_size_mb(row.disk_size_mb)
        );
        draw_text(
            ctx.rt,
            &line,
            &ctx.fmt.body,
            D2D_RECT_F {
                left: ctx.card_left + 16.0,
                top: y,
                right: ctx.card_right - 156.0,
                bottom: y + 20.0,
            },
            &ctx.pal.text_primary,
        );
        let tag = row.status_tag();
        let (bg, fg) = if row.is_active {
            (&ctx.pal.green_pill_bg, &ctx.pal.green_pill_fg)
        } else {
            (&ctx.pal.neutral_pill_bg, &ctx.pal.neutral_pill_fg)
        };
        draw_pill(
            ctx,
            &tag,
            D2D_RECT_F {
                left: ctx.card_right - 148.0,
                top: y - 1.0,
                right: ctx.card_right - 16.0,
                bottom: y + 19.0,
            },
            bg,
            fg,
        );
        y += 26.0;
    }

    if installed.is_empty() {
        draw_text(
            ctx.rt,
            "No models installed yet \u{2014} download from Available Models Catalog or import offline.",
            &ctx.fmt.small,
            D2D_RECT_F {
                left: ctx.card_left + 16.0,
                top: y,
                right: ctx.card_right - 16.0,
                bottom: y + 20.0,
            },
            &ctx.pal.text_secondary,
        );
    }
}

fn draw_footer_bar(ctx: &PanelCtx<'_>, top: f32) {
    draw_text(
        ctx.rt,
        "Models: %LOCALAPPDATA%\\Audex\\models  \u{00b7}  CUDA pack: %LOCALAPPDATA%\\Audex\\runtimes\\cuda",
        &ctx.fmt.small,
        D2D_RECT_F {
            left: ctx.card_left,
            top: top + 8.0,
            right: ctx.card_right - 170.0,
            bottom: top + 28.0,
        },
        &ctx.pal.text_secondary,
    );
    let save_rect = D2D_RECT_F {
        left: ctx.card_right - 156.0,
        top: top + 4.0,
        right: ctx.card_right - 84.0,
        bottom: top + 30.0,
    };
    draw_rounded_box(ctx.rt, save_rect, 5.0, &ctx.pal.accent_bg, None);
    draw_text(
        ctx.rt,
        "Save",
        &ctx.fmt.button,
        save_rect,
        &ctx.pal.accent_text,
    );

    let close_rect = D2D_RECT_F {
        left: ctx.card_right - 76.0,
        top: top + 4.0,
        right: ctx.card_right,
        bottom: top + 30.0,
    };
    draw_rounded_box(
        ctx.rt,
        close_rect,
        5.0,
        &ctx.pal.card_bg,
        Some(&ctx.pal.card_border),
    );
    draw_text(
        ctx.rt,
        "Close",
        &ctx.fmt.button,
        close_rect,
        &ctx.pal.text_primary,
    );
}
