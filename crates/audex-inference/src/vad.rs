//! CPU voice activity detection (`SileroVad` v6.3 on 1-thread non-spinning CPU, plus
//! deterministic pure-Rust [`EnergyVad`] fallback/test double).

use std::path::Path;

use audex_core::catalog::{ExecutionProvider, SILERO_VAD_PROFILE_ID};
use audex_core::ports::{PortError, VoiceActivityDetector};
use ort::session::Session;
use ort::value::Tensor;

use crate::runtime::{InferenceError, build_session, resolve_execution_provider};

/// Expected PCM sample rate for Silero VAD v6.3 (16 kHz mono).
pub const SILERO_SAMPLE_RATE_HZ: i64 = 16_000;

/// Silero VAD v6.3 standard frame size (512 samples = 32 ms at 16 kHz).
pub const SILERO_FRAME_SAMPLES: usize = 512;

/// Silero VAD v6.3 prepended context window size (64 samples at 16 kHz).
pub const SILERO_CONTEXT_SAMPLES: usize = 64;

const SILERO_STATE_SHAPE: [usize; 3] = [2, 1, 128];
const SILERO_STATE_LEN: usize = 2 * 128;

/// Silero VAD v6.3 running strictly on CPU (`intra_threads = 1`, `inter_threads = 1`,
/// spin-wait disabled) to keep idle resident CPU `<= 2%` and VRAM `0 MB`.
#[derive(Debug)]
pub struct SileroVad {
    session: Session,
    has_sr_input: bool,
    context: [f32; SILERO_CONTEXT_SAMPLES],
    state: Vec<f32>,
    pending: Vec<f32>,
    last_prob: f32,
}

impl SileroVad {
    /// Loads `silero_vad_16k_op15.onnx` on single-thread non-spinning CPU.
    pub fn from_model_path(model_path: &Path) -> Result<Self, InferenceError> {
        let plan = resolve_execution_provider(SILERO_VAD_PROFILE_ID, ExecutionProvider::Auto);
        let (session, _active_ep) = build_session(model_path, &plan)?;
        let has_sr_input = session.inputs().iter().any(|input| input.name() == "sr");

        Ok(Self {
            session,
            has_sr_input,
            context: [0.0_f32; SILERO_CONTEXT_SAMPLES],
            state: vec![0.0_f32; SILERO_STATE_LEN],
            pending: Vec::with_capacity(SILERO_FRAME_SAMPLES * 2),
            last_prob: 0.0,
        })
    }

    fn run_frame(&mut self, frame_512: &[f32]) -> Result<f32, InferenceError> {
        let mut input_buf = Vec::with_capacity(SILERO_CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES);
        input_buf.extend_from_slice(&self.context);
        input_buf.extend_from_slice(frame_512);
        self.context
            .copy_from_slice(&frame_512[SILERO_FRAME_SAMPLES - SILERO_CONTEXT_SAMPLES..]);

        let input_tensor = Tensor::from_array((
            [1_usize, SILERO_CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES],
            input_buf,
        ))
        .map_err(|err| InferenceError::SessionRun {
            stage: "silero_vad_input",
            reason: err.to_string(),
        })?;

        let state_tensor =
            Tensor::from_array((SILERO_STATE_SHAPE, self.state.clone())).map_err(|err| {
                InferenceError::SessionRun {
                    stage: "silero_vad_state",
                    reason: err.to_string(),
                }
            })?;

        let outputs =
            if self.has_sr_input {
                let sr_tensor = Tensor::from_array(([1_usize], vec![SILERO_SAMPLE_RATE_HZ]))
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "silero_vad_sr",
                        reason: err.to_string(),
                    })?;
                self.session.run(ort::inputs![
                    "input" => input_tensor,
                    "state" => state_tensor,
                    "sr" => sr_tensor,
                ])
            } else {
                self.session.run(ort::inputs![
                    "input" => input_tensor,
                    "state" => state_tensor,
                ])
            }
            .map_err(|err| InferenceError::SessionRun {
                stage: "silero_vad_run",
                reason: err.to_string(),
            })?;

        let (_, prob_slice) = outputs["output"]
            .try_extract_tensor::<f32>()
            .map_err(|err| InferenceError::SessionRun {
                stage: "silero_vad_output",
                reason: err.to_string(),
            })?;
        let prob = prob_slice.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);

        let (_, next_state) = outputs["stateN"]
            .try_extract_tensor::<f32>()
            .map_err(|err| InferenceError::SessionRun {
                stage: "silero_vad_stateN",
                reason: err.to_string(),
            })?;
        if next_state.len() == SILERO_STATE_LEN {
            self.state.copy_from_slice(next_state);
        }

        self.last_prob = prob;
        Ok(prob)
    }
}

impl VoiceActivityDetector for SileroVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        if samples_16k.is_empty() {
            return Ok(self.last_prob);
        }

        if self.pending.is_empty() && samples_16k.len() == SILERO_FRAME_SAMPLES {
            return self.run_frame(samples_16k).map_err(PortError::from);
        }

        self.pending.extend_from_slice(samples_16k);
        let mut max_prob = self.last_prob;
        let mut ran_any = false;

        while self.pending.len() >= SILERO_FRAME_SAMPLES {
            let chunk: Vec<f32> = self.pending.drain(..SILERO_FRAME_SAMPLES).collect();
            let prob = self.run_frame(&chunk).map_err(PortError::from)?;
            if !ran_any || prob > max_prob {
                max_prob = prob;
            }
            ran_any = true;
        }

        Ok(max_prob)
    }

    fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
        self.pending.clear();
        self.last_prob = 0.0;
    }
}

/// Deterministic pure-Rust RMS energy VAD fallback and headless CI test double.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    noise_floor_rms: f32,
    speech_rms_midpoint: f32,
    smoothing: f32,
    smoothed_prob: f32,
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::new(0.005, 0.035, 0.35)
    }
}

impl EnergyVad {
    /// Creates an [`EnergyVad`] with explicit noise floor, midpoint RMS, and smoothing factor.
    pub fn new(noise_floor_rms: f32, speech_rms_midpoint: f32, smoothing: f32) -> Self {
        Self {
            noise_floor_rms: noise_floor_rms.max(0.0),
            speech_rms_midpoint: speech_rms_midpoint.max(noise_floor_rms + 1e-4),
            smoothing: smoothing.clamp(0.0, 0.95),
            smoothed_prob: 0.0,
        }
    }
}

impl VoiceActivityDetector for EnergyVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        let rms = compute_rms(samples_16k);
        let instant_prob = if rms <= self.noise_floor_rms {
            0.0
        } else {
            let span = (self.speech_rms_midpoint - self.noise_floor_rms).max(1e-4);
            let z = ((rms - self.speech_rms_midpoint) / (span * 0.35)).clamp(-12.0, 12.0);
            1.0 / (1.0 + (-z).exp())
        };

        self.smoothed_prob = self
            .smoothing
            .mul_add(self.smoothed_prob, (1.0 - self.smoothing) * instant_prob)
            .clamp(0.0, 1.0);
        Ok(self.smoothed_prob)
    }

    fn reset(&mut self) {
        self.smoothed_prob = 0.0;
    }
}

/// Computes root-mean-square amplitude of a mono PCM buffer (`0.0` when empty).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(crate) fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(if s.is_finite() { s } else { 0.0 });
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;

    #[test]
    fn energy_vad_distinguishes_silence_and_speech_and_resets() {
        let mut vad = EnergyVad::default();

        let silence = vec![0.0_f32; SILERO_FRAME_SAMPLES];
        let quiet_prob = vad.speech_probability(&silence).expect("silence frame");
        assert!(
            quiet_prob < 0.1,
            "expected silence probability < 0.1, got {quiet_prob}"
        );

        let loud_speech: Vec<f32> = (0..SILERO_FRAME_SAMPLES)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                0.25 * (2.0 * PI * 300.0 * t).sin()
            })
            .collect();
        let speech_prob = vad.speech_probability(&loud_speech).expect("speech frame");
        assert!(
            speech_prob > 0.5,
            "expected loud speech probability > 0.5, got {speech_prob}"
        );

        vad.reset();
        let post_reset = vad.speech_probability(&silence).expect("post-reset frame");
        assert!(
            post_reset < 0.01,
            "expected post-reset silence probability < 0.01, got {post_reset}"
        );
    }

    #[test]
    fn silero_vad_returns_clear_error_for_missing_onnx_file() {
        let err = SileroVad::from_model_path(Path::new("C:/nonexistent/silero_vad_16k_op15.onnx"))
            .expect_err("missing VAD file must error");
        assert!(matches!(err, InferenceError::ModelFileMissing { .. }));
    }
}
