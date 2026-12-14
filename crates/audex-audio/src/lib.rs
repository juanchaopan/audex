//! Audio capture adapter crate (WASAPI loopback/mic capture & resampling).
//!
//! Currently exposes [`StubAudioCapture`] backed by a bounded `crossbeam-channel`
//! for architecture wiring and headless testing.

use audex_core::ports::{AudioCapture, AudioFrame, PortError};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};

/// Target sample rate expected by downstream speech recognition.
pub const TARGET_SAMPLE_RATE_HZ: u32 = 16_000;

/// In-memory stub implementing [`AudioCapture`] over a bounded channel.
#[derive(Debug)]
pub struct StubAudioCapture {
    source_name: String,
    rx: Receiver<AudioFrame>,
}

impl StubAudioCapture {
    /// Creates a bounded `(Sender, StubAudioCapture)` pair for testing or smoke checks.
    pub fn bounded_pair(
        source_name: impl Into<String>,
        capacity: usize,
    ) -> (Sender<AudioFrame>, Self) {
        let (tx, rx) = bounded(capacity.max(1));
        let capture = Self {
            source_name: source_name.into(),
            rx,
        };
        (tx, capture)
    }

    /// Creates a pre-seeded capture adapter containing one silent 16 kHz frame.
    pub fn with_single_silent_frame(source_name: impl Into<String>) -> Self {
        let (tx, capture) = Self::bounded_pair(source_name, 1);
        let _ = tx.send(AudioFrame {
            samples: vec![0.0_f32; 160],
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        });
        capture
    }
}

impl AudioCapture for StubAudioCapture {
    fn source_name(&self) -> &str {
        &self.source_name
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>, PortError> {
        match self.rx.try_recv() {
            Ok(frame) => Ok(Some(frame)),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_capture_delivers_seeded_frame_then_none() {
        let mut capture = StubAudioCapture::with_single_silent_frame("stub-loopback");
        assert_eq!(capture.source_name(), "stub-loopback");

        let frame = capture
            .next_frame()
            .expect("first next_frame")
            .expect("expected seeded frame");
        assert_eq!(frame.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
        assert_eq!(frame.samples.len(), 160);

        assert!(capture.next_frame().expect("second next_frame").is_none());
    }
}
