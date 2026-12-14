//! Cross-crate integration test exercising migrations, audio stub, inference stub,
//! safe atomic transcript storage, and Direct2D WARP subtitle rendering.

use std::fs;

use audex_audio::StubAudioCapture;
use audex_core::config::{AppConfig, CONFIG_FILE_NAME};
use audex_core::migrations::MigrationRunner;
use audex_core::ports::run_pipeline_step;
use audex_core::storage::{sanitize_filename_segment, write_transcript_atomic};
use audex_inference::StubSpeechRecognizer;
use audex_ui::{WarpSubtitleRenderer, render_subtitle_surface_png};

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'];

#[test]
fn cross_crate_pipeline_migrates_recognizes_renders_and_writes_transcript() {
    let temp = tempfile::tempdir().expect("tempdir");
    let config_dir = temp.path().join("config");
    let output_dir = temp.path().join("transcripts");

    let report = MigrationRunner::default()
        .migrate_up(&config_dir)
        .expect("migrate_up");
    assert_eq!(report.current_version, 1);

    let config =
        AppConfig::load_from_file(&config_dir.join(CONFIG_FILE_NAME)).expect("load config");
    assert!(config.validate().is_ok());

    let mut capture = StubAudioCapture::with_single_silent_frame("integration-stub");
    let mut recognizer = StubSpeechRecognizer::new("Integration pipeline ok");
    let mut renderer = WarpSubtitleRenderer::new(480, 96);

    let chunk = run_pipeline_step(&mut capture, &mut recognizer, &mut renderer)
        .expect("pipeline step")
        .expect("expected chunk");
    assert_eq!(chunk.text, "Integration pipeline ok");
    assert!(chunk.is_final);

    let direct_png = render_subtitle_surface_png(&chunk.text, 480, 96).expect("direct WARP render");
    assert!(direct_png.starts_with(&PNG_MAGIC));
    assert_eq!(renderer.last_png(), Some(direct_png.as_slice()));

    let safe_summary = sanitize_filename_segment(&chunk.text);
    let filename = format!("2026-12-14 10-00 {safe_summary}.txt");
    let transcript_path =
        write_transcript_atomic(&output_dir, &filename, &format!("{}\n", chunk.text))
            .expect("write transcript");

    assert!(transcript_path.exists());
    assert_eq!(
        fs::read_to_string(&transcript_path).expect("read transcript"),
        "Integration pipeline ok\n"
    );
}
