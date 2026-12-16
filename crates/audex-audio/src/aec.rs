//! Pure-Rust WebRTC AEC3 acoustic echo cancellation wrapper (`16 kHz` mono, `10 ms` frames).
//!
//! Wraps [`aec3::pipelines::linear::LinearPipeline`] with only the high-pass filter and AEC3
//! stages enabled so system-playback acoustic bleed is suppressed on the microphone stream
//! without altering voice gain or adding extra noise-suppression distortion ahead of Silero VAD.

use std::fmt;

use aec3::graph::GraphError;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use thiserror::Error;

use crate::resampler::TARGET_SAMPLE_RATE_HZ;

/// Sample rate configured for Audex's mono WebRTC AEC3 pipeline (`16 kHz`).
pub const AEC3_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;

/// Exact frame length required by WebRTC AEC3 (`10 ms` at `16 kHz` mono).
pub const AEC3_FRAME_SAMPLES: usize = (AEC3_SAMPLE_RATE_HZ / 100) as usize;

/// Errors returned while constructing or driving [`Aec3Processor`].
#[derive(Debug, Error)]
pub enum Aec3Error {
    /// A render, capture, or output slice did not contain exactly [`AEC3_FRAME_SAMPLES`] samples.
    #[error("invalid {kind} frame length: expected {expected} samples, got {actual}")]
    InvalidFrameLength {
        kind: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Underlying `aec3` graph construction or runtime error.
    #[error("AEC3 pipeline error: {0}")]
    Pipeline(#[from] GraphError),
}

/// Mono `16 kHz` WebRTC AEC3 echo-cancellation processor operating on `10 ms` (`160`-sample) frames.
///
/// The underlying [`LinearPipeline`] runtime is single-threaded (`!Send`), so this processor must
/// be constructed and driven on the thread owning the echo-cancellation loop.
pub struct Aec3Processor {
    pipeline: LinearPipeline,
}

impl fmt::Debug for Aec3Processor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Aec3Processor")
            .field("sample_rate_hz", &AEC3_SAMPLE_RATE_HZ)
            .field("frame_samples", &AEC3_FRAME_SAMPLES)
            .finish_non_exhaustive()
    }
}

impl Aec3Processor {
    /// Constructs a new `16 kHz` mono AEC3 processor (`10 ms` / `160`-sample frames).
    pub fn new() -> Result<Self, Aec3Error> {
        let format = AudioFormat::ten_ms(AEC3_SAMPLE_RATE_HZ, 1);
        let pipeline = linear::builder(format, format)
            .enable_high_pass_filter(true)
            .enable_noise_suppression(false)
            .enable_gain_controller2(false)
            .enable_post_filter(false)
            .build()?;

        Ok(Self { pipeline })
    }

    /// Returns the required sample count per `10 ms` frame (`160` samples at `16 kHz` mono).
    pub const fn frame_samples(&self) -> usize {
        AEC3_FRAME_SAMPLES
    }

    /// Feeds one `10 ms` (`160`-sample) system-playback render reference frame in `[-1.0, 1.0]`.
    pub fn feed_render(&mut self, render_10ms: &[f32]) -> Result<(), Aec3Error> {
        validate_frame_len("render", render_10ms.len())?;
        self.pipeline.handle_render_frame(render_10ms)?;
        Ok(())
    }

    /// Processes one `10 ms` (`160`-sample) microphone capture frame into `output_10ms`.
    ///
    /// Returns `true` when the AEC3 pipeline produced an output frame in `output_10ms`.
    pub fn process_capture(
        &mut self,
        capture_10ms: &[f32],
        output_10ms: &mut [f32],
    ) -> Result<bool, Aec3Error> {
        validate_frame_len("capture", capture_10ms.len())?;
        validate_frame_len("output", output_10ms.len())?;
        let produced = self
            .pipeline
            .process_capture_frame(capture_10ms, output_10ms)?;
        Ok(produced)
    }

    /// Resets the internal AEC3 filter and high-pass filter state (e.g., on audio device switch).
    pub fn reset(&mut self) -> Result<(), Aec3Error> {
        self.pipeline.reset_high_pass()?;
        self.pipeline.reset_aec3()?;
        Ok(())
    }
}

const fn validate_frame_len(kind: &'static str, actual: usize) -> Result<(), Aec3Error> {
    if actual != AEC3_FRAME_SAMPLES {
        return Err(Aec3Error::InvalidFrameLength {
            kind,
            expected: AEC3_FRAME_SAMPLES,
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    #[test]
    fn constructs_16khz_mono_processor_and_processes_10ms_frame() {
        let mut processor = Aec3Processor::new().expect("construct 16 kHz mono AEC3 processor");
        assert_eq!(processor.frame_samples(), 160);

        let mut render = [0.0_f32; AEC3_FRAME_SAMPLES];
        let mut capture = [0.0_f32; AEC3_FRAME_SAMPLES];
        let mut output = [0.0_f32; AEC3_FRAME_SAMPLES];

        #[allow(clippy::cast_precision_loss)]
        let sample_rate = AEC3_SAMPLE_RATE_HZ as f32;
        for i in 0..AEC3_FRAME_SAMPLES {
            #[allow(clippy::cast_precision_loss)]
            let t = (i as f32) / sample_rate;
            let far_end = 0.3_f32 * (TAU * 440.0_f32 * t).sin();
            let near_end = 0.25_f32 * (TAU * 880.0_f32 * t).sin();
            render[i] = far_end;
            capture[i] = near_end + 0.5_f32 * far_end;
        }

        processor.feed_render(&render).expect("feed render frame");
        let produced = processor
            .process_capture(&capture, &mut output)
            .expect("process capture frame");

        assert!(produced, "16 kHz mono AEC3 must produce a 10 ms frame");
        assert!(
            output.iter().all(|sample| sample.is_finite()),
            "AEC3 output samples must remain finite"
        );

        processor.reset().expect("reset AEC3 state");
    }

    #[test]
    fn rejects_non_10ms_frame_lengths() {
        let mut processor = Aec3Processor::new().expect("construct processor");
        let short = [0.0_f32; 80];
        let valid = [0.0_f32; AEC3_FRAME_SAMPLES];
        let mut short_out = [0.0_f32; 80];
        let mut valid_out = [0.0_f32; AEC3_FRAME_SAMPLES];

        assert!(matches!(
            processor.feed_render(&short),
            Err(Aec3Error::InvalidFrameLength {
                kind: "render",
                expected: 160,
                actual: 80
            })
        ));
        assert!(matches!(
            processor.process_capture(&short, &mut valid_out),
            Err(Aec3Error::InvalidFrameLength {
                kind: "capture",
                expected: 160,
                actual: 80
            })
        ));
        assert!(matches!(
            processor.process_capture(&valid, &mut short_out),
            Err(Aec3Error::InvalidFrameLength {
                kind: "output",
                expected: 160,
                actual: 80
            })
        ));
    }
}
