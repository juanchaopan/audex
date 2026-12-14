//! Local speech-to-text inference adapter crate (ONNX Runtime: CUDA / `DirectML` / CPU).
//!
//! Currently exposes [`StubSpeechRecognizer`] for architecture wiring and headless testing.

use audex_core::ports::{AudioFrame, PortError, SpeechRecognizer, TranscriptChunk};

/// Deterministic in-memory stub implementing [`SpeechRecognizer`].
#[derive(Debug, Clone)]
pub struct StubSpeechRecognizer {
    canned_text: String,
}

impl Default for StubSpeechRecognizer {
    fn default() -> Self {
        Self::new("Audex — Ready")
    }
}

impl StubSpeechRecognizer {
    /// Creates a stub recognizer that emits `canned_text` for every non-empty frame.
    pub fn new(canned_text: impl Into<String>) -> Self {
        Self {
            canned_text: canned_text.into(),
        }
    }
}

impl SpeechRecognizer for StubSpeechRecognizer {
    fn recognize(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, PortError> {
        if frame.samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(TranscriptChunk {
            text: self.canned_text.clone(),
            is_final: true,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_recognizer_handles_empty_and_non_empty_frames() {
        let mut recognizer = StubSpeechRecognizer::new("Hello Audex");

        let empty = AudioFrame {
            samples: Vec::new(),
            sample_rate_hz: 16_000,
        };
        assert!(recognizer.recognize(&empty).expect("empty frame").is_none());

        let populated = AudioFrame {
            samples: vec![0.1_f32; 160],
            sample_rate_hz: 16_000,
        };
        let chunk = recognizer
            .recognize(&populated)
            .expect("populated frame")
            .expect("expected chunk");
        assert_eq!(chunk.text, "Hello Audex");
        assert!(chunk.is_final);
    }
}
