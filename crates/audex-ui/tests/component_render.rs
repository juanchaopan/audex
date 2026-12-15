//! Direct2D/DirectWrite/WIC WARP software offscreen component rendering and pixel-baseline tests.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use audex_core::config::AppConfig;
use audex_core::ports::{OverlayPresenter, SpeakerLabel, SubtitleLine, SubtitleSnapshot};
use audex_ui::{
    ALL_TRAY_STATES, OwnedIcon, PNG_MAGIC, SETTINGS_LOGICAL_CLIENT_HEIGHT,
    SETTINGS_LOGICAL_CLIENT_WIDTH, UiError, UiEvent, WarpOverlayPresenter, Win32SettingsWindow,
    compute_settings_outer_size, compute_settings_outer_size_for_work_area, create_tray_hicon,
    decode_png_rgba, render_subtitle_snapshot_png, render_subtitle_surface_png,
    render_tray_icon_rgba, render_tray_states_strip_png, scale_logical_px,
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

const OVERLAY_18PT_WIDTH: u32 = 580;
const OVERLAY_18PT_HEIGHT: u32 = 210;

const OVERLAY_24PT_HIDPI_WIDTH: u32 = 1120;
const OVERLAY_24PT_HIDPI_HEIGHT: u32 = 520;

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
                speaker: SpeakerLabel::Me,
                text: "Let's confirm the Q4 release checklist before we wrap up.".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::RemoteSpeaker(1),
                text: "下周三发布前完成压力测试，DirectML 显存已稳定在 0 MB 空闲。".to_owned(),
                is_final: true,
                overlap: false,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::RemoteSpeaker(2),
                text: "I will verify the Windows installer upgrade path tonight.".to_owned(),
                is_final: true,
                overlap: true,
            },
            SubtitleLine {
                timestamp_hhmm: "14:32".to_owned(),
                speaker: SpeakerLabel::Me,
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
    let hidden = SubtitleSnapshot::hidden(18);
    let actual_png =
        render_subtitle_snapshot_png(&hidden, OVERLAY_18PT_WIDTH, OVERLAY_18PT_HEIGHT, 96.0)
            .expect("idle WARP overlay render must succeed");

    let (_, _, rgba) = assert_png_matches_baseline(
        &actual_png,
        "subtitle_overlay_idle.png",
        Some((OVERLAY_18PT_WIDTH, OVERLAY_18PT_HEIGHT)),
    );
    assert!(
        rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 0),
        "idle hidden overlay must have exact zero alpha on every pixel"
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
