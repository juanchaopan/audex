//! Direct2D/DirectWrite/WIC WARP software offscreen component rendering tests.

use std::fs;
use std::path::PathBuf;

use audex_ui::{PNG_MAGIC, UiError, decode_png_rgba, render_subtitle_surface_png};

const BANNER_TEXT: &str = "Audex \u{2014} Ready";
const BANNER_WIDTH: u32 = 480;
const BANNER_HEIGHT: u32 = 96;

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("__screenshots__")
        .join("skeleton_overlay.png")
}

#[test]
fn skeleton_overlay_matches_pixel_baseline() {
    let actual_png = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("WARP software render must succeed");

    assert!(
        actual_png.starts_with(&PNG_MAGIC),
        "rendered output must be a valid PNG"
    );

    let path = baseline_path();
    if std::env::var("UPDATE_SCREENSHOTS").ok().as_deref() == Some("1") {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create __screenshots__ directory");
        }
        fs::write(&path, &actual_png).expect("write updated screenshot baseline");
        return;
    }

    let expected_png = fs::read(&path).unwrap_or_else(|err| {
        panic!(
            "missing screenshot baseline at {}: {err}. Run with UPDATE_SCREENSHOTS=1 to generate it.",
            path.display()
        )
    });

    let (actual_w, actual_h, actual_rgba) =
        decode_png_rgba(&actual_png).expect("decode rendered PNG");
    let (expected_w, expected_h, expected_rgba) =
        decode_png_rgba(&expected_png).expect("decode baseline PNG");

    assert_eq!(
        (actual_w, actual_h),
        (expected_w, expected_h),
        "screenshot dimensions mismatch for {} (expected {expected_w}x{expected_h}, got {actual_w}x{actual_h})",
        path.display()
    );
    assert_eq!((actual_w, actual_h), (BANNER_WIDTH, BANNER_HEIGHT));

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
        decode_png_rgba(b"not a valid png"),
        Err(UiError::Windows { .. })
    ));
    assert!(matches!(decode_png_rgba(b""), Err(UiError::StreamOverflow)));
}
