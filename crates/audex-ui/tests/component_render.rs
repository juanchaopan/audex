//! Direct2D/DirectWrite/WIC WARP software offscreen component rendering tests.

use std::fs;
use std::path::PathBuf;

use audex_ui::{UiError, render_subtitle_surface_png};

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];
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

    if actual_png != expected_png {
        let first_diff = actual_png
            .iter()
            .zip(expected_png.iter())
            .position(|(a, b)| a != b);
        panic!(
            "screenshot baseline mismatch for {} (expected {} bytes, got {} bytes, first differing byte: {:?}). \
             If the visual change is intentional, re-run with UPDATE_SCREENSHOTS=1.",
            path.display(),
            expected_png.len(),
            actual_png.len(),
            first_diff
        );
    }
}

#[test]
fn warp_rendering_is_deterministic_and_validates_dimensions() {
    let first = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("first render");
    let second = render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, BANNER_HEIGHT)
        .expect("second render");
    assert_eq!(first, second);

    assert!(matches!(
        render_subtitle_surface_png(BANNER_TEXT, 0, BANNER_HEIGHT),
        Err(UiError::InvalidDimensions { width: 0, .. })
    ));
    assert!(matches!(
        render_subtitle_surface_png(BANNER_TEXT, BANNER_WIDTH, 0),
        Err(UiError::InvalidDimensions { height: 0, .. })
    ));
}
