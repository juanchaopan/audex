//! Direct2D/DirectWrite/WIC WARP software offscreen component rendering and pixel-baseline tests.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use audex_core::catalog::SILERO_VAD_PROFILE_ID;
use audex_core::config::AppConfig;
use audex_core::hardware::{
    CUDA_RUNTIME_PACK_VERSION, CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES,
    CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES, CudaRuntimeState, GpuAdapterInfo, GpuVendor,
    HardwareProbeResult,
};
use audex_core::ports::{OverlayPresenter, SpeakerLabel, SubtitleLine, SubtitleSnapshot};
use audex_ui::{
    ALL_TRAY_STATES, ModelInstallStatus, OVERLAY_BASE_MAX_HEIGHT_DIP, OVERLAY_BASE_WIDTH_DIP,
    OwnedIcon, PNG_MAGIC, SETTINGS_LOGICAL_CLIENT_HEIGHT, SETTINGS_LOGICAL_CLIENT_WIDTH,
    SettingsFormState, UiError, UiEvent, WarpOverlayPresenter, Win32SettingsWindow,
    compute_settings_outer_size, compute_settings_outer_size_for_work_area, create_tray_hicon,
    decode_png_rgba, render_settings_models_gpu_panel_png, render_subtitle_snapshot_fitted_png,
    render_subtitle_snapshot_png, render_subtitle_surface_png, render_tray_icon_rgba,
    render_tray_states_strip_png, scale_logical_px,
};
use crossbeam_channel::bounded;
use windows::Win32::Foundation::{LPARAM, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    GW_CHILD, GW_HWNDNEXT, GWL_STYLE, GetClientRect, GetWindow, GetWindowLongPtrW, GetWindowRect,
    ICON_BIG, ICON_SMALL, SendMessageW, WM_DPICHANGED, WM_GETICON, WS_CLIPCHILDREN,
    WS_CLIPSIBLINGS,
};

const BANNER_TEXT: &str = "Audex \u{2014} Ready";
const BANNER_WIDTH: u32 = 480;
const BANNER_HEIGHT: u32 = 96;

const OVERLAY_12PT_WIDTH: u32 = 420;
const OVERLAY_12PT_HEIGHT: u32 = 132;

const OVERLAY_18PT_WIDTH: u32 = 580;
const OVERLAY_18PT_HEIGHT: u32 = 210;

const OVERLAY_24PT_HIDPI_WIDTH: u32 = 1120;
const OVERLAY_24PT_HIDPI_HEIGHT: u32 = 520;

const SETTINGS_MODELS_PANEL_WIDTH: u32 = 760;
const SETTINGS_MODELS_PANEL_HEIGHT: u32 = 580;

// Cross-Windows-build DirectWrite grayscale-AA tolerance for dense text panels
// (e.g. Windows 11 26200 vs. Windows Server 2025 26100 edge coverage deltas ~21/255).
const SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA: u8 = 48;
const SETTINGS_MODELS_AA_MAX_DIFF_RATIO: f64 = 0.015;

fn baseline_path(file_name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("__screenshots__")
        .join(file_name)
}

fn active_sample_snapshot(font_size_pt: u16) -> SubtitleSnapshot {
    SubtitleSnapshot {
        visible: true,
        font_size_pt,
        lines: vec![
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "Let's confirm the Q4 release checklist before we wrap up.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(2),
                text: "下周三发布前完成压力测试，DirectML 显存已稳定在 0 MB 空闲。".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(3),
                text: "I will verify the Windows installer upgrade path tonight.".to_owned(),
                is_final: true,
                overlap: true,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "Great, then I'll tag the release candidate right after...".to_owned(),
                is_final: false,
                overlap: false,
            },
        ],
    }
}

fn assert_png_matches_baseline(
    actual_png: &[u8],
    baseline_file: &str,
    expected_dims: Option<(u32, u32)>,
) -> (u32, u32, Vec<u8>) {
    assert!(
        actual_png.starts_with(&PNG_MAGIC),
        "rendered output for {baseline_file} must be a valid PNG"
    );

    let (actual_w, actual_h, actual_rgba) =
        decode_png_rgba(actual_png).expect("decode rendered PNG");
    if let Some((exp_w, exp_h)) = expected_dims {
        assert_eq!((actual_w, actual_h), (exp_w, exp_h));
    }

    let path = baseline_path(baseline_file);
    if std::env::var("UPDATE_SCREENSHOTS").ok().as_deref() == Some("1") {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create __screenshots__ directory");
        }
        fs::write(&path, actual_png).expect("write updated screenshot baseline");
        return (actual_w, actual_h, actual_rgba);
    }

    let expected_png = fs::read(&path).unwrap_or_else(|err| {
        panic!(
            "missing screenshot baseline at {}: {err}. Run with UPDATE_SCREENSHOTS=1 to generate it.",
            path.display()
        )
    });
    let (expected_w, expected_h, expected_rgba) =
        decode_png_rgba(&expected_png).expect("decode baseline PNG");

    assert_eq!(
        (actual_w, actual_h),
        (expected_w, expected_h),
        "screenshot dimensions mismatch for {} (expected {expected_w}x{expected_h}, got {actual_w}x{actual_h})",
        path.display()
    );

    if actual_rgba != expected_rgba {
        let first_diff_pixel = actual_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected_rgba.as_chunks::<4>().0.iter())
            .position(|(a, b)| a != b);
        let details = first_diff_pixel.map_or_else(
            || "buffer length mismatch".to_owned(),
            |idx| {
                let x = idx % (actual_w as usize);
                let y = idx / (actual_w as usize);
                let off = idx * 4;
                format!(
                    "first differing pixel ({x}, {y}): expected {:?}, got {:?}",
                    &expected_rgba[off..off + 4],
                    &actual_rgba[off..off + 4]
                )
            },
        );
        panic!(
            "screenshot pixel baseline mismatch for {} ({details}). \
             If the visual change is intentional, re-run with UPDATE_SCREENSHOTS=1.",
            path.display()
        );
    }

    (actual_w, actual_h, actual_rgba)
}

fn compare_rgba_with_aa_tolerance(
    width: u32,
    height: u32,
    actual_rgba: &[u8],
    expected_rgba: &[u8],
    max_channel_delta: u8,
    max_diff_ratio: f64,
) -> Result<(), String> {
    let total_pixels = (width as usize) * (height as usize);
    let expected_len = total_pixels * 4;
    if actual_rgba.len() != expected_rgba.len() || actual_rgba.len() != expected_len {
        return Err(format!(
            "buffer length mismatch (expected {expected_len}, actual {}, baseline {})",
            actual_rgba.len(),
            expected_rgba.len()
        ));
    }
    if total_pixels == 0 {
        return Err("image has zero pixels".to_owned());
    }

    let mut diff_pixels = 0_usize;
    let mut worst_delta = 0_u8;
    let mut worst_pixel: Option<(usize, [u8; 4], [u8; 4])> = None;

    for (idx, (actual_px, expected_px)) in actual_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected_rgba.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let px_delta = actual_px
            .iter()
            .zip(expected_px.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        if px_delta > 0 {
            diff_pixels += 1;
            if px_delta > worst_delta {
                worst_delta = px_delta;
                worst_pixel = Some((idx, *expected_px, *actual_px));
            }
        }
    }

    let diff_ratio = f64::from(u32::try_from(diff_pixels).expect("diff_pixels fits u32"))
        / f64::from(u32::try_from(total_pixels).expect("total_pixels fits u32"));
    if !max_diff_ratio.is_finite()
        || max_diff_ratio < 0.0
        || worst_delta > max_channel_delta
        || diff_ratio > max_diff_ratio
    {
        let (x, y, exp_px, act_px) = worst_pixel.map_or((0, 0, [0; 4], [0; 4]), |(idx, e, a)| {
            (idx % (width as usize), idx / (width as usize), e, a)
        });
        return Err(format!(
            "diff_pixels={diff_pixels}/{total_pixels} ({:.3}%, max {:.3}%), \
             worst_channel_delta={worst_delta} (max {max_channel_delta}) \
             at ({x}, {y}): expected {exp_px:?}, got {act_px:?}",
            diff_ratio * 100.0,
            max_diff_ratio * 100.0,
        ));
    }

    Ok(())
}

fn assert_png_matches_baseline_with_aa_tolerance(
    actual_png: &[u8],
    baseline_file: &str,
    expected_dims: Option<(u32, u32)>,
    max_channel_delta: u8,
    max_diff_ratio: f64,
) -> (u32, u32, Vec<u8>) {
    assert!(
        actual_png.starts_with(&PNG_MAGIC),
        "rendered output for {baseline_file} must be a valid PNG"
    );

    let (actual_w, actual_h, actual_rgba) =
        decode_png_rgba(actual_png).expect("decode rendered PNG");
    if let Some((exp_w, exp_h)) = expected_dims {
        assert_eq!((actual_w, actual_h), (exp_w, exp_h));
    }

    let path = baseline_path(baseline_file);
    if std::env::var("UPDATE_SCREENSHOTS").ok().as_deref() == Some("1") {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create __screenshots__ directory");
        }
        fs::write(&path, actual_png).expect("write updated screenshot baseline");
        return (actual_w, actual_h, actual_rgba);
    }

    let expected_png = fs::read(&path).unwrap_or_else(|err| {
        panic!(
            "missing screenshot baseline at {}: {err}. Run with UPDATE_SCREENSHOTS=1 to generate it.",
            path.display()
        )
    });
    let (expected_w, expected_h, expected_rgba) =
        decode_png_rgba(&expected_png).expect("decode baseline PNG");

    assert_eq!(
        (actual_w, actual_h),
        (expected_w, expected_h),
        "screenshot dimensions mismatch for {} (expected {expected_w}x{expected_h}, got {actual_w}x{actual_h})",
        path.display()
    );

    if let Err(details) = compare_rgba_with_aa_tolerance(
        actual_w,
        actual_h,
        &actual_rgba,
        &expected_rgba,
        max_channel_delta,
        max_diff_ratio,
    ) {
        panic!(
            "screenshot AA-tolerant pixel baseline mismatch for {} ({details}). \
             If the visual change is intentional, re-run with UPDATE_SCREENSHOTS=1.",
            path.display()
        );
    }

    (actual_w, actual_h, actual_rgba)
}

#[test]
fn skeleton_overlay_matches_pixel_baseline() {
    let actual_png = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("WARP software render must succeed");
    assert_png_matches_baseline(
        &actual_png,
        "skeleton_overlay.png",
        Some((BANNER_WIDTH, BANNER_HEIGHT)),
    );
}

#[test]
fn subtitle_overlay_active_12pt_matches_baseline() {
    let snapshot = active_sample_snapshot(12);
    let actual_png =
        render_subtitle_snapshot_png(&snapshot, OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT, 96.0)
            .expect("12pt WARP overlay render must succeed");

    let (_, _, rgba) = assert_png_matches_baseline(
        &actual_png,
        "subtitle_overlay_active_12pt.png",
        Some((OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT)),
    );
    assert!(
        rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
        "visible active 12pt subtitle overlay must contain opaque card and text pixels"
    );

    // Verify fitted compact render matches the bottom-anchored compact geometry at 96 DPI.
    let fitted_png = render_subtitle_snapshot_fitted_png(&snapshot, 96.0)
        .expect("12pt fitted WARP overlay render must succeed");
    let (fitted_w, fitted_h, fitted_rgba) =
        decode_png_rgba(&fitted_png).expect("decode fitted 12pt PNG");
    assert_eq!(fitted_w, OVERLAY_12PT_WIDTH);
    assert!(
        fitted_h > 0 && fitted_h <= OVERLAY_12PT_HEIGHT,
        "fitted 12pt height must stay within 420x132 ceiling, got {fitted_w}x{fitted_h}"
    );
    let row_bytes = (OVERLAY_12PT_WIDTH * 4) as usize;
    let y_offset = (OVERLAY_12PT_HEIGHT - fitted_h) as usize;
    assert_eq!(
        &rgba[y_offset * row_bytes..],
        fitted_rgba.as_slice(),
        "420x132 bottom-anchored 12pt card pixels must match the fitted compact render"
    );
    if y_offset > 0 {
        assert!(
            rgba[..y_offset * row_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 0),
            "rows above a snug bottom-anchored card must be fully transparent"
        );
    }

    let mut presenter = WarpOverlayPresenter::new(OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT, 96.0);
    presenter.present(&snapshot).expect("presenter render");
    assert_eq!(presenter.last_snapshot(), Some(&snapshot));
    let presented_rgba = decode_png_rgba(presenter.last_png().expect("png")).expect("decode");
    assert_eq!(presented_rgba.2, rgba);
}

#[test]
fn subtitle_overlay_active_18pt_matches_baseline() {
    let snapshot = active_sample_snapshot(18);
    let actual_png =
        render_subtitle_snapshot_png(&snapshot, OVERLAY_18PT_WIDTH, OVERLAY_18PT_HEIGHT, 96.0)
            .expect("18pt WARP overlay render must succeed");

    let (_, _, rgba) = assert_png_matches_baseline(
        &actual_png,
        "subtitle_overlay_active_18pt.png",
        Some((OVERLAY_18PT_WIDTH, OVERLAY_18PT_HEIGHT)),
    );
    assert!(
        rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
        "visible active subtitle overlay must contain opaque card and text pixels"
    );

    let mut presenter = WarpOverlayPresenter::new(OVERLAY_18PT_WIDTH, OVERLAY_18PT_HEIGHT, 96.0);
    presenter.present(&snapshot).expect("presenter render");
    assert_eq!(presenter.last_snapshot(), Some(&snapshot));
    let presented_rgba = decode_png_rgba(presenter.last_png().expect("png")).expect("decode");
    assert_eq!(presented_rgba.2, rgba);
}

#[test]
fn subtitle_overlay_active_24pt_hidpi_matches_baseline() {
    let snapshot = active_sample_snapshot(24);
    let actual_png = render_subtitle_snapshot_png(
        &snapshot,
        OVERLAY_24PT_HIDPI_WIDTH,
        OVERLAY_24PT_HIDPI_HEIGHT,
        144.0,
    )
    .expect("24pt 144 DPI WARP overlay render must succeed");

    let (_, _, rgba) = assert_png_matches_baseline(
        &actual_png,
        "subtitle_overlay_active_24pt_hidpi.png",
        Some((OVERLAY_24PT_HIDPI_WIDTH, OVERLAY_24PT_HIDPI_HEIGHT)),
    );
    assert!(
        rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
        "24pt HiDPI overlay must render visible pixels"
    );
}

#[test]
fn subtitle_overlay_idle_is_fully_transparent() {
    let hidden = SubtitleSnapshot::hidden(12);
    let actual_png =
        render_subtitle_snapshot_png(&hidden, OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT, 96.0)
            .expect("idle WARP overlay render must succeed");

    let (_, _, rgba) = assert_png_matches_baseline(
        &actual_png,
        "subtitle_overlay_idle.png",
        Some((OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT)),
    );
    assert!(
        rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 0),
        "idle hidden overlay must have exact zero alpha on every pixel"
    );
}

#[test]
fn subtitle_overlay_12pt_compact_fitted_and_overflow_keep_bottom_streaming_dot_visible() {
    assert!(
        (OVERLAY_BASE_WIDTH_DIP - f32::from(u16::try_from(OVERLAY_12PT_WIDTH).expect("fits u16")))
            .abs()
            < f32::EPSILON
    );
    assert!(
        (OVERLAY_BASE_MAX_HEIGHT_DIP
            - f32::from(u16::try_from(OVERLAY_12PT_HEIGHT).expect("fits u16")))
        .abs()
            < f32::EPSILON
    );

    // 1. A single short 12 pt utterance must hug snugly (<= 56 px tall) and stay strictly
    // shorter than the 4-line active snapshot.
    let single_line = SubtitleSnapshot {
        visible: true,
        font_size_pt: 12,
        lines: vec![SubtitleLine {
            timestamp_hhmm: "14:32".to_owned(),
            speaker: SpeakerLabel::Mic,
            text: "Quick check on the release build.".to_owned(),
            is_final: true,
            overlap: false,
        }],
    };
    let fitted_single_png = render_subtitle_snapshot_fitted_png(&single_line, 96.0)
        .expect("render 1-line 12pt fitted overlay");
    let (single_w, single_h, single_rgba) =
        decode_png_rgba(&fitted_single_png).expect("decode 1-line fitted PNG");
    let fitted_four_png = render_subtitle_snapshot_fitted_png(&active_sample_snapshot(12), 96.0)
        .expect("render 4-line 12pt fitted overlay");
    let (four_w, four_h, _) = decode_png_rgba(&fitted_four_png).expect("decode 4-line fitted PNG");

    assert_eq!(single_w, OVERLAY_12PT_WIDTH);
    assert_eq!(four_w, OVERLAY_12PT_WIDTH);
    assert!(
        single_h <= 56,
        "1-line 12pt fitted overlay must stay <= 56 px tall at 96 DPI, got {single_h}"
    );
    assert!(
        single_h < four_h,
        "1-line fitted height ({single_h}) must be strictly smaller than 4-line height ({four_h})"
    );
    assert!(
        single_rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
        "1-line fitted overlay must contain opaque card and text pixels"
    );

    // 2. An overflowing 12 pt snapshot rendered into 420x132 must evict oldest wrapped lines
    // and keep the newest streaming partial + cyan dot (#38BDF8) clearly visible in the bottom band.
    let overflow = SubtitleSnapshot {
        visible: true,
        font_size_pt: 12,
        lines: vec![
            SubtitleLine {
                timestamp_hhmm: "14:30".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "First long utterance wraps across multiple lines inside the compact 420 DIP overlay card to consume vertical space.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:31".to_owned(),
                speaker: SpeakerLabel::Speaker(2),
                text: "Second long utterance wraps across additional lines so the four utterances exceed the 132 DIP ceiling cleanly.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(3),
                text: "Third utterance confirms installer verification before the active streaming partial arrives.".to_owned(),
                is_final: true,
                overlap: true,
            },
            SubtitleLine {
                timestamp_hhmm: "14:33".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "Newest streaming partial stays cleanly visible at the bottom with its cyan indicator dot.".to_owned(),
                is_final: false,
                overlap: false,
            },
        ],
    };
    let overflow_png =
        render_subtitle_snapshot_png(&overflow, OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT, 96.0)
            .expect("render 12pt overflow snapshot");
    let (ov_w, ov_h, ov_rgba) = decode_png_rgba(&overflow_png).expect("decode overflow PNG");
    assert_eq!((ov_w, ov_h), (OVERLAY_12PT_WIDTH, OVERLAY_12PT_HEIGHT));

    let mut cyan_ys = Vec::new();
    for y in 0..ov_h {
        for x in 0..ov_w {
            let off = ((y * ov_w + x) * 4) as usize;
            let [r, g, b, a] = [
                ov_rgba[off],
                ov_rgba[off + 1],
                ov_rgba[off + 2],
                ov_rgba[off + 3],
            ];
            if a >= 200 && b >= 190 && g >= 140 && r <= 100 && b > g && g > r {
                cyan_ys.push(y);
            }
        }
    }
    assert!(
        cyan_ys.len() >= 8,
        "12pt overflow render must show visible cyan streaming dot pixels, found {}",
        cyan_ys.len()
    );
    let min_cyan_y = *cyan_ys.iter().min().expect("non-empty cyan_ys");
    let max_cyan_y = *cyan_ys.iter().max().expect("non-empty cyan_ys");
    assert!(
        min_cyan_y >= ov_h / 2 && max_cyan_y < ov_h - 6,
        "cyan streaming dot must sit cleanly in the bottom band inside padding (y={min_cyan_y}..={max_cyan_y}, h={ov_h})"
    );
}

#[test]
fn subtitle_overlay_12pt_dual_simultaneous_partials_render_both_streaming_dots() {
    let snapshot = SubtitleSnapshot {
        visible: true,
        font_size_pt: 12,
        lines: vec![
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "AEC3 and dual-channel capture are active.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(2),
                text: "Confirmed, starting live overlap check.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(1),
                text: "Mic partial streaming live...".to_owned(),
                is_final: false,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Speaker(2),
                text: "System partial streaming live...".to_owned(),
                is_final: false,
                overlap: false,
            },
        ],
    };

    let fitted_png = render_subtitle_snapshot_fitted_png(&snapshot, 96.0)
        .expect("render 12pt dual simultaneous partials");
    let (width, height, rgba) = decode_png_rgba(&fitted_png).expect("decode dual partials PNG");
    assert_eq!(width, OVERLAY_12PT_WIDTH);
    assert!(
        height > 0 && height <= OVERLAY_12PT_HEIGHT,
        "dual-partial 12pt card must fit within 420x132 ceiling, got {width}x{height}"
    );

    let mut cyan_ys = Vec::new();
    let mut blue_pill_count = 0_usize;
    let mut amber_pill_count = 0_usize;
    for y in 0..height {
        for x in 0..width {
            let off = ((y * width + x) * 4) as usize;
            let [red, green, blue, alpha] =
                [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]];
            if alpha >= 200
                && blue >= 190
                && green >= 140
                && red <= 100
                && blue > green
                && green > red
            {
                cyan_ys.push(y);
            }
            if alpha >= 200 && red <= 55 && (55..=105).contains(&green) && blue >= 185 {
                blue_pill_count += 1;
            }
            if alpha >= 200 && red >= 150 && (60..=110).contains(&green) && blue <= 35 {
                amber_pill_count += 1;
            }
        }
    }

    assert!(
        blue_pill_count >= 40 && amber_pill_count >= 40,
        "expected both Speaker 1 (blue) and Speaker 2 (amber) pills, got blue={blue_pill_count}, amber={amber_pill_count}"
    );

    cyan_ys.sort_unstable();
    cyan_ys.dedup();
    let mut clusters: Vec<(u32, u32)> = Vec::new();
    for y in cyan_ys {
        if let Some(last) = clusters.last_mut()
            && y <= last.1 + 2
        {
            last.1 = y;
        } else {
            clusters.push((y, y));
        }
    }
    assert_eq!(
        clusters.len(),
        2,
        "expected 2 distinct vertical cyan streaming-dot clusters for simultaneous Speaker 1 + Speaker 2 partials, got {clusters:?}"
    );
    assert!(
        clusters[0].0 >= height / 3
            && clusters[1].0 > clusters[0].1 + 6
            && clusters[1].1 < height - 6,
        "both cyan streaming dots must sit cleanly in the lower bands inside padding (h={height}): {clusters:?}"
    );
}

#[test]
fn tray_icons_all_five_states_match_baseline() {
    let mut signatures = HashSet::new();
    for state in ALL_TRAY_STATES {
        let icon_rgba = render_tray_icon_rgba(state, 32);
        assert_eq!(icon_rgba.len(), 32 * 32 * 4);
        assert!(
            icon_rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 200),
            "tray icon for {state} must have visible pixels"
        );
        assert!(
            signatures.insert(icon_rgba),
            "tray icon for {state} must have a distinct pixel signature"
        );

        let hicon = create_tray_hicon(state).expect("create Win32 HICON");
        let owned = OwnedIcon::from_raw(hicon);
        assert!(!owned.handle().is_invalid());
    }
    assert_eq!(signatures.len(), 5);

    let strip_png = render_tray_states_strip_png().expect("render 5-state tray strip PNG");
    assert_png_matches_baseline(&strip_png, "tray_icons_5states.png", None);
}

#[test]
fn warp_rendering_is_deterministic_and_validates_dimensions() {
    let first = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("first render");
    let second = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("second render");

    let decoded_first = decode_png_rgba(&first).expect("decode first");
    let decoded_second = decode_png_rgba(&second).expect("decode second");
    assert_eq!(decoded_first, decoded_second);
    assert_eq!(decoded_first.0, BANNER_WIDTH);
    assert_eq!(decoded_first.1, BANNER_HEIGHT);
    assert_eq!(
        decoded_first.2.len(),
        (BANNER_WIDTH * BANNER_HEIGHT * 4) as usize
    );

    assert!(matches!(
        render_subtitle_surface_png(BANNER_TEXT, 0, BANNER_HEIGHT),
        Err(UiError::InvalidDimensions { width: 0, .. })
    ));
    assert!(matches!(
        render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, 0),
        Err(UiError::InvalidDimensions { height: 0, .. })
    ));
    assert!(matches!(
        render_subtitle_snapshot_png(&SubtitleSnapshot::hidden(18), 400, 120, 0.0),
        Err(UiError::InvalidDpi { .. })
    ));
    assert!(matches!(
        decode_png_rgba(b"not a valid png"),
        Err(UiError::Windows { .. })
    ));
    assert!(matches!(decode_png_rgba(b""), Err(UiError::StreamOverflow)));
}

#[test]
fn settings_window_attaches_audex_big_and_small_icons() {
    let (event_tx, _event_rx) = bounded::<UiEvent>(8);
    let settings = Win32SettingsWindow::create(
        &AppConfig::default(),
        PathBuf::from(r"C:\Users\Alex\Documents\Audex Transcripts"),
        event_tx,
    )
    .expect("create hidden Win32SettingsWindow");

    // SAFETY: `settings.hwnd()` is a valid top-level window handle on the current thread;
    // `WM_GETICON` returns the attached `HICON` handle as an `LRESULT` (0 when unset).
    let icon_big = unsafe {
        SendMessageW(
            settings.hwnd(),
            WM_GETICON,
            Some(WPARAM(ICON_BIG as usize)),
            None,
        )
    };
    // SAFETY: `settings.hwnd()` is a valid top-level window handle on the current thread;
    // `WM_GETICON` returns the attached small `HICON` handle as an `LRESULT` (0 when unset).
    let icon_small = unsafe {
        SendMessageW(
            settings.hwnd(),
            WM_GETICON,
            Some(WPARAM(ICON_SMALL as usize)),
            None,
        )
    };

    assert_ne!(
        icon_big.0, 0,
        "Settings window must attach a valid ICON_BIG Audex icon"
    );
    assert_ne!(
        icon_small.0, 0,
        "Settings window must attach a valid ICON_SMALL Audex icon"
    );
}

#[test]
fn settings_window_hidpi_client_sizing_and_clipping_flags() {
    let (event_tx, _event_rx) = bounded::<UiEvent>(8);
    let settings = Win32SettingsWindow::create(
        &AppConfig::default(),
        PathBuf::from(r"C:\Users\Alex\Documents\Audex Transcripts"),
        event_tx,
    )
    .expect("create hidden Win32SettingsWindow");

    // SAFETY: `settings.hwnd()` is a valid top-level window handle on the current thread.
    let top_style = unsafe { GetWindowLongPtrW(settings.hwnd(), GWL_STYLE) }.cast_unsigned();
    assert_ne!(
        top_style & (WS_CLIPCHILDREN.0 as usize),
        0,
        "Settings top-level window must set WS_CLIPCHILDREN"
    );

    // Every child control must include `WS_CLIPSIBLINGS` so sibling controls never overpaint
    // each other when switching tabs or repainting live progress.
    let mut child_count = 0_usize;
    // SAFETY: `settings.hwnd()` is valid; `GetWindow(..., GW_CHILD)` returns the first child.
    let mut cur = unsafe { GetWindow(settings.hwnd(), GW_CHILD) }.ok();
    while let Some(child) = cur {
        if child.is_invalid() {
            break;
        }
        child_count += 1;
        // SAFETY: `child` is a valid child window handle owned by `settings`.
        let child_style = unsafe { GetWindowLongPtrW(child, GWL_STYLE) }.cast_unsigned();
        assert_ne!(
            child_style & (WS_CLIPSIBLINGS.0 as usize),
            0,
            "every Settings child control must set WS_CLIPSIBLINGS"
        );
        // SAFETY: `child` is valid; `GW_HWNDNEXT` iterates sibling controls.
        cur = unsafe { GetWindow(child, GW_HWNDNEXT) }.ok();
    }
    assert!(
        child_count >= 30,
        "expected full Settings control tree, found only {child_count} child controls"
    );

    // Verify unconstrained HiDPI outer sizing fits 1920x1080 @ 150% and 2560x1440 @ 200%,
    // and tight work-area clamping fits 1920x1080 @ 200% (1920x1008 taskbar work area).
    let (w_144, h_144) = compute_settings_outer_size(144).expect("144 DPI outer size");
    assert!(w_144 <= 1920 && h_144 <= 1008);
    let (w_192, h_192) = compute_settings_outer_size(192).expect("192 DPI outer size");
    assert!(w_192 <= 2560 && h_192 <= 1344);
    let tight_1080_wa = RECT {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1008,
    };
    let (clamped_w, clamped_h) =
        compute_settings_outer_size_for_work_area(192, Some(tight_1080_wa))
            .expect("clamped 192 DPI outer size");
    assert!(clamped_w <= 1920 && clamped_h <= 1008);

    for dpi in [96_u32, 120, 144, 168, 192] {
        let expected_w = scale_logical_px(SETTINGS_LOGICAL_CLIENT_WIDTH, dpi);
        let expected_h = scale_logical_px(SETTINGS_LOGICAL_CLIENT_HEIGHT, dpi);
        let (outer_w, outer_h) = compute_settings_outer_size(dpi).expect("outer size for dpi");
        assert!(outer_w > expected_w && outer_h > expected_h);

        let suggested = RECT {
            left: 32,
            top: 32,
            right: 32 + outer_w,
            bottom: 32 + outer_h,
        };
        let dpi_word = dpi as usize;
        let wparam = WPARAM(dpi_word | (dpi_word << 16));
        // SAFETY: `settings.hwnd()` is valid and `suggested` stays alive across `SendMessageW`.
        unsafe {
            SendMessageW(
                settings.hwnd(),
                WM_DPICHANGED,
                Some(wparam),
                Some(LPARAM((&raw const suggested) as isize)),
            );
        }

        let mut win_rect = RECT::default();
        // SAFETY: `settings.hwnd()` is valid and `win_rect` is a writable `RECT`.
        unsafe { GetWindowRect(settings.hwnd(), &raw mut win_rect) }.expect("GetWindowRect");
        let mut client = RECT::default();
        // SAFETY: `settings.hwnd()` is valid and `client` is a writable `RECT`.
        unsafe { GetClientRect(settings.hwnd(), &raw mut client) }.expect("GetClientRect");

        // SAFETY: `suggested` is a valid `RECT` and `info.cbSize` is initialized.
        let monitor_wa = unsafe {
            let hmon = MonitorFromRect(&raw const suggested, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: u32::try_from(size_of::<MONITORINFO>()).unwrap_or(40),
                ..MONITORINFO::default()
            };
            (!hmon.is_invalid() && GetMonitorInfoW(hmon, &raw mut info).as_bool())
                .then_some(info.rcWork)
        };
        if let Some(wa) = monitor_wa {
            let actual_outer_w = win_rect.right - win_rect.left;
            let actual_outer_h = win_rect.bottom - win_rect.top;
            assert!(
                actual_outer_w <= wa.right - wa.left && actual_outer_h <= wa.bottom - wa.top,
                "Settings outer rect {actual_outer_w}x{actual_outer_h} must fit work area {wa:?} at {dpi} DPI"
            );
            // SAFETY: `settings.hwnd()` is valid on this UI thread.
            let nc_dpi = unsafe { GetDpiForWindow(settings.hwnd()) };
            if outer_w <= wa.right - wa.left && outer_h <= wa.bottom - wa.top && nc_dpi == dpi {
                assert_eq!(
                    (client.right - client.left, client.bottom - client.top),
                    (expected_w, expected_h),
                    "Settings client area must match scaled logical size at {dpi} DPI"
                );
            }
        }
    }
}

fn sample_settings_form_for_gpu_baseline(
    hardware: HardwareProbeResult,
    active_profile: &str,
    installed_profiles: &[&str],
) -> SettingsFormState {
    let mut cfg = AppConfig::default();
    cfg.set_active_model_profile(active_profile.to_owned())
        .expect("valid active model profile");
    let mut form = SettingsFormState::from_config(
        &cfg,
        PathBuf::from(r"C:\Users\Alex\Documents\Audex Transcripts"),
    );
    form.set_hardware_status(hardware);
    form.model_statuses.insert(
        SILERO_VAD_PROFILE_ID.to_owned(),
        ModelInstallStatus::Installed,
    );
    for profile_id in installed_profiles {
        form.model_statuses
            .insert((*profile_id).to_owned(), ModelInstallStatus::Installed);
    }
    form
}

fn sample_rtx_4080_adapter() -> GpuAdapterInfo {
    GpuAdapterInfo {
        name: "NVIDIA GeForce RTX 4080 Laptop GPU".to_owned(),
        vendor: GpuVendor::Nvidia,
        dedicated_vram_bytes: 12 * 1024 * 1024 * 1024,
    }
}

fn sample_settings_form_nvidia_cuda_ready() -> SettingsFormState {
    let hardware = HardwareProbeResult::from_probe(
        vec![sample_rtx_4080_adapter()],
        true,
        true,
        CudaRuntimeState::Ready {
            version: CUDA_RUNTIME_PACK_VERSION.to_owned(),
            installed_bytes: CUDA_RUNTIME_TOTAL_EXTRACTED_BYTES,
        },
    );
    sample_settings_form_for_gpu_baseline(
        hardware,
        "whisper-large-v3-fp32-gpu",
        &[
            "whisper-large-v3-fp32-gpu",
            "streaming-bilingual-zh-en",
            "remote-diarization-pack",
        ],
    )
}

fn sample_settings_form_nvidia_cuda_not_installed() -> SettingsFormState {
    let hardware = HardwareProbeResult::from_probe(
        vec![sample_rtx_4080_adapter()],
        true,
        true,
        CudaRuntimeState::NotInstalled,
    );
    sample_settings_form_for_gpu_baseline(
        hardware,
        "streaming-bilingual-zh-en",
        &["streaming-bilingual-zh-en", "whisper-base-fp32-gpu"],
    )
}

fn sample_settings_form_nvidia_cuda_installing() -> SettingsFormState {
    let hardware = HardwareProbeResult::from_probe(
        vec![sample_rtx_4080_adapter()],
        true,
        true,
        CudaRuntimeState::Installing {
            stage: "Downloading archive 3/5 (libcublas 12.8.4.1)".to_owned(),
            archive_index: 3,
            archive_count: 5,
            bytes_downloaded: 775_946_240,
            total_bytes: Some(CUDA_RUNTIME_TOTAL_ARCHIVE_BYTES),
        },
    );
    sample_settings_form_for_gpu_baseline(
        hardware,
        "streaming-bilingual-zh-en",
        &["streaming-bilingual-zh-en", "whisper-large-v3-fp32-gpu"],
    )
}

fn sample_settings_form_non_nvidia() -> SettingsFormState {
    let hardware = HardwareProbeResult::from_probe(
        vec![GpuAdapterInfo {
            name: "AMD Radeon RX 7800 XT".to_owned(),
            vendor: GpuVendor::Amd,
            dedicated_vram_bytes: 16 * 1024 * 1024 * 1024,
        }],
        false,
        true,
        CudaRuntimeState::NotInstalled,
    );
    sample_settings_form_for_gpu_baseline(
        hardware,
        "streaming-bilingual-zh-en",
        &["streaming-bilingual-zh-en", "whisper-base-fp32-gpu"],
    )
}

#[test]
fn settings_models_nvidia_cuda_ready_matches_baseline() {
    let form = sample_settings_form_nvidia_cuda_ready();
    let png = render_settings_models_gpu_panel_png(
        &form,
        SETTINGS_MODELS_PANEL_WIDTH,
        SETTINGS_MODELS_PANEL_HEIGHT,
    )
    .expect("render NVIDIA CUDA Ready panel");
    assert_png_matches_baseline_with_aa_tolerance(
        &png,
        "settings_models_nvidia_cuda_ready.png",
        Some((SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)),
        SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
        SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
    );
}

#[test]
fn settings_models_nvidia_cuda_not_installed_matches_baseline() {
    let form = sample_settings_form_nvidia_cuda_not_installed();
    let png = render_settings_models_gpu_panel_png(
        &form,
        SETTINGS_MODELS_PANEL_WIDTH,
        SETTINGS_MODELS_PANEL_HEIGHT,
    )
    .expect("render NVIDIA CUDA Not Installed panel");
    assert_png_matches_baseline_with_aa_tolerance(
        &png,
        "settings_models_nvidia_cuda_not_installed.png",
        Some((SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)),
        SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
        SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
    );
}

#[test]
fn settings_models_nvidia_cuda_installing_matches_baseline() {
    let form = sample_settings_form_nvidia_cuda_installing();
    let png = render_settings_models_gpu_panel_png(
        &form,
        SETTINGS_MODELS_PANEL_WIDTH,
        SETTINGS_MODELS_PANEL_HEIGHT,
    )
    .expect("render NVIDIA CUDA Installing panel");
    assert_png_matches_baseline_with_aa_tolerance(
        &png,
        "settings_models_nvidia_cuda_installing.png",
        Some((SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)),
        SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
        SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
    );
}

#[test]
fn settings_models_non_nvidia_matches_baseline() {
    let form = sample_settings_form_non_nvidia();
    let png = render_settings_models_gpu_panel_png(
        &form,
        SETTINGS_MODELS_PANEL_WIDTH,
        SETTINGS_MODELS_PANEL_HEIGHT,
    )
    .expect("render Non-NVIDIA GPU panel");
    assert_png_matches_baseline_with_aa_tolerance(
        &png,
        "settings_models_non_nvidia.png",
        Some((SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)),
        SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
        SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
    );
}

#[test]
fn settings_models_panel_rendering_is_bit_exact_and_distinguishes_states() {
    let cases = [
        (
            "nvidia_cuda_ready",
            "settings_models_nvidia_cuda_ready.png",
            sample_settings_form_nvidia_cuda_ready(),
        ),
        (
            "nvidia_cuda_not_installed",
            "settings_models_nvidia_cuda_not_installed.png",
            sample_settings_form_nvidia_cuda_not_installed(),
        ),
        (
            "nvidia_cuda_installing",
            "settings_models_nvidia_cuda_installing.png",
            sample_settings_form_nvidia_cuda_installing(),
        ),
        (
            "non_nvidia",
            "settings_models_non_nvidia.png",
            sample_settings_form_non_nvidia(),
        ),
    ];

    let mut rendered: Vec<(&str, &str, Vec<u8>, Vec<u8>)> = Vec::with_capacity(cases.len());
    for (name, baseline_file, form) in &cases {
        let first_png = render_settings_models_gpu_panel_png(
            form,
            SETTINGS_MODELS_PANEL_WIDTH,
            SETTINGS_MODELS_PANEL_HEIGHT,
        )
        .expect("first render must succeed");
        let second_png = render_settings_models_gpu_panel_png(
            form,
            SETTINGS_MODELS_PANEL_WIDTH,
            SETTINGS_MODELS_PANEL_HEIGHT,
        )
        .expect("second render must succeed");

        let (w1, h1, rgba1) = decode_png_rgba(&first_png).expect("decode first render");
        let (w2, h2, rgba2) = decode_png_rgba(&second_png).expect("decode second render");
        assert_eq!(
            (w1, h1),
            (SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)
        );
        assert_eq!(
            (w2, h2),
            (SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)
        );
        let differing_pixels = rgba1
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba2.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differing_pixels, 0,
            "rendering {name} twice must produce 100% bit-for-bit identical RGBA pixels"
        );

        rendered.push((name, baseline_file, first_png, rgba1));
    }

    let updating_screenshots = std::env::var("UPDATE_SCREENSHOTS").ok().as_deref() == Some("1");
    for (i, (name_i, _, png_i, rgba_i)) in rendered.iter().enumerate() {
        for (j, (name_j, baseline_j, _, rgba_j)) in rendered.iter().enumerate() {
            if i == j {
                continue;
            }
            assert_ne!(
                rgba_i, rgba_j,
                "rendered states {name_i} and {name_j} must be visually distinct"
            );
            assert!(
                compare_rgba_with_aa_tolerance(
                    SETTINGS_MODELS_PANEL_WIDTH,
                    SETTINGS_MODELS_PANEL_HEIGHT,
                    rgba_i,
                    rgba_j,
                    SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
                    SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
                )
                .is_err(),
                "AA tolerance must reject state {name_i} compared against {name_j}"
            );
            if !updating_screenshots {
                let cross_result = std::panic::catch_unwind(|| {
                    assert_png_matches_baseline_with_aa_tolerance(
                        png_i,
                        baseline_j,
                        Some((SETTINGS_MODELS_PANEL_WIDTH, SETTINGS_MODELS_PANEL_HEIGHT)),
                        SETTINGS_MODELS_AA_MAX_CHANNEL_DELTA,
                        SETTINGS_MODELS_AA_MAX_DIFF_RATIO,
                    );
                });
                assert!(
                    cross_result.is_err(),
                    "assert_png_matches_baseline_with_aa_tolerance must reject state {name_i} against baseline {baseline_j}"
                );
            }
        }
    }
}
