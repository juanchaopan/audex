//! Adapter port traits decoupling `audex-core` from Win32, WASAPI, and ONNX Runtime.

use thiserror::Error;

/// Error returned by adapter implementations of core port traits.
#[derive(Debug, Error)]
pub enum PortError {
    #[error("audio capture error: {0}")]
    Audio(String),
    #[error("speech recognition error: {0}")]
    Inference(String),
    #[error("subtitle rendering error: {0}")]
    Ui(String),
}

/// Mono PCM audio frame normalized to 16 kHz for downstream inference.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    pub sample_rate_hz: u32,
}

/// Partial or finalized transcription output produced by a speech recognizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptChunk {
    pub text: String,
    pub is_final: bool,
}

/// Audio capture port implemented by `audex-audio`.
#[cfg_attr(test, mockall::automock)]
pub trait AudioCapture: Send {
    /// Returns the human-readable identifier of the capture source.
    fn source_name(&self) -> &str;

    /// Pulls the next available audio frame, or `None` when the stream ends.
    fn next_frame(&mut self) -> Result<Option<AudioFrame>, PortError>;
}

/// Local speech recognition port implemented by `audex-inference`.
#[cfg_attr(test, mockall::automock)]
pub trait SpeechRecognizer: Send {
    /// Processes a single audio frame and optionally emits a transcript chunk.
    fn recognize(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, PortError>;
}

/// Subtitle rendering port implemented by `audex-ui`.
#[cfg_attr(test, mockall::automock)]
pub trait SubtitleRenderer: Send {
    /// Updates the rendered subtitle text.
    fn render_text(&mut self, text: &str) -> Result<(), PortError>;
}

/// Drives one capture-recognize-render tick through the decoupled port traits.
pub fn run_pipeline_step<A, R, U>(
    capture: &mut A,
    recognizer: &mut R,
    renderer: &mut U,
) -> Result<Option<TranscriptChunk>, PortError>
where
    A: AudioCapture + ?Sized,
    R: SpeechRecognizer + ?Sized,
    U: SubtitleRenderer + ?Sized,
{
    let Some(frame) = capture.next_frame()? else {
        return Ok(None);
    };
    let chunk = recognizer.recognize(&frame)?;
    if let Some(ref text_chunk) = chunk {
        renderer.render_text(&text_chunk.text)?;
    }
    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use mockall::predicate::eq;

    use super::*;

    #[test]
    fn pipeline_step_wires_ports_in_order() {
        let mut capture = MockAudioCapture::new();
        let mut recognizer = MockSpeechRecognizer::new();
        let mut renderer = MockSubtitleRenderer::new();

        let expected_frame = AudioFrame {
            samples: vec![0.0_f32; 160],
            sample_rate_hz: 16_000,
        };
        let frame_for_capture = expected_frame.clone();

        capture
            .expect_next_frame()
            .times(1)
            .returning(move || Ok(Some(frame_for_capture.clone())));

        recognizer
            .expect_recognize()
            .with(eq(expected_frame))
            .times(1)
            .returning(|_| {
                Ok(Some(TranscriptChunk {
                    text: "Audex ready".to_owned(),
                    is_final: true,
                }))
            });

        renderer
            .expect_render_text()
            .with(eq("Audex ready"))
            .times(1)
            .returning(|_| Ok(()));

        let output = run_pipeline_step(&mut capture, &mut recognizer, &mut renderer)
            .expect("pipeline step succeeds");
        assert_eq!(
            output,
            Some(TranscriptChunk {
                text: "Audex ready".to_owned(),
                is_final: true,
            })
        );
    }
}
