//! CPU voice activity detection (`SileroVad` v6.3 on 1-thread non-spinning CPU,
//! lazy cache-backed [`RuntimeVad`] adapter, plus deterministic pure-Rust [`EnergyVad`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use audex_core::catalog::{ExecutionProvider, SILERO_VAD_PROFILE_ID, find_profile};
use audex_core::ports::{AudioSource, PortError, VoiceActivityDetector};
use ort::session::Session;
use ort::value::{TensorRef, ValueType};

use crate::downloader::{is_profile_installed, verify_installed_profile};
use crate::runtime::{
    InferenceError, build_session, ensure_ort_initialized, resolve_execution_provider,
    session_run_err,
};

/// Expected PCM sample rate for Silero VAD v6.3 (16 kHz mono).
pub const SILERO_SAMPLE_RATE_HZ: i64 = 16_000;

/// Silero VAD v6.3 standard frame size (512 samples = 32 ms at 16 kHz).
pub const SILERO_FRAME_SAMPLES: usize = 512;

/// Silero VAD v6.3 prepended context window size (64 samples at 16 kHz).
pub const SILERO_CONTEXT_SAMPLES: usize = 64;

const SILERO_INPUT_SAMPLES: usize = SILERO_CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES;
const SILERO_STATE_SHAPE: [usize; 3] = [2, 1, 128];
const SILERO_STATE_LEN: usize = 2 * 128;
const SILERO_SR_ARR: [i64; 1] = [SILERO_SAMPLE_RATE_HZ];

/// Maximum absolute sample amplitude treated as pure digital silence (`< -120 dBFS`, e.g.,
/// muted mic or zero-padded loopback silence).
const SILERO_DIGITAL_SILENCE_MAX_ABS: f32 = 1e-6;

/// Number of consecutive pure-digital-silence frames (`8 * 32 ms = 256 ms`) run through ONNX
/// so the recurrent LSTM settles before bypassing redundant digital-silence runs.
const SILERO_DIGITAL_SILENCE_SETTLE_FRAMES: usize = 8;

/// Maximum prior speech probability allowed before enabling the digital-silence fast-path.
const SILERO_DIGITAL_SILENCE_PROB_CEILING: f32 = 0.01;

fn is_pure_digital_silence(samples: &[f32]) -> bool {
    samples
        .iter()
        .all(|&s| !s.is_finite() || s.abs() <= SILERO_DIGITAL_SILENCE_MAX_ABS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SrInputKind {
    None,
    Scalar,
    Vec1,
}

#[derive(Debug, Clone)]
struct SileroChannelState {
    input_buf: [f32; SILERO_INPUT_SAMPLES],
    context: [f32; SILERO_CONTEXT_SAMPLES],
    state: [f32; SILERO_STATE_LEN],
    pending: Vec<f32>,
    last_prob: f32,
    consecutive_digital_silence_frames: usize,
}

impl SileroChannelState {
    fn new() -> Self {
        Self {
            input_buf: [0.0_f32; SILERO_INPUT_SAMPLES],
            context: [0.0_f32; SILERO_CONTEXT_SAMPLES],
            state: [0.0_f32; SILERO_STATE_LEN],
            pending: Vec::with_capacity(SILERO_FRAME_SAMPLES * 2),
            last_prob: 0.0,
            consecutive_digital_silence_frames: 0,
        }
    }

    fn reset(&mut self) {
        self.input_buf.fill(0.0);
        self.context.fill(0.0);
        self.state.fill(0.0);
        self.pending.clear();
        self.last_prob = 0.0;
        self.consecutive_digital_silence_frames = 0;
    }

    /// Fast-paths pure digital silence once the LSTM has already settled on `>= 8` consecutive
    /// digital-silence frames with `last_prob < 0.01`, skipping redundant ONNX LSTM execution.
    ///
    /// Returns `None` during the settle window, whenever `last_prob >= 0.01`, or on the very first
    /// non-silent frame (zero wakeup latency, no state mutation before inference commits).
    fn try_bypass_digital_silence(&mut self, frame_512: &[f32]) -> Option<f32> {
        if is_pure_digital_silence(frame_512)
            && self.consecutive_digital_silence_frames >= SILERO_DIGITAL_SILENCE_SETTLE_FRAMES
            && self.last_prob < SILERO_DIGITAL_SILENCE_PROB_CEILING
        {
            self.context.fill(0.0);
            self.last_prob = 0.0;
            self.consecutive_digital_silence_frames =
                self.consecutive_digital_silence_frames.saturating_add(1);
            Some(0.0)
        } else {
            None
        }
    }

    /// Prepares the 576-sample `[context | sanitized_frame]` input buffer without mutating
    /// `self.context` yet, so a failed inference call never corrupts recurrent state.
    fn stage_input_frame(&mut self, frame_512: &[f32]) {
        self.input_buf[..SILERO_CONTEXT_SAMPLES].copy_from_slice(&self.context);
        for (dst, &src) in self.input_buf[SILERO_CONTEXT_SAMPLES..]
            .iter_mut()
            .zip(frame_512.iter())
        {
            *dst = if src.is_finite() { src } else { 0.0 };
        }
    }

    /// Validates ONNX outputs for finiteness and shape before committing `context`, `state`,
    /// and `last_prob`.
    fn validate_and_commit(
        &mut self,
        prob_slice: &[f32],
        next_state: &[f32],
    ) -> Result<f32, InferenceError> {
        let raw_prob = prob_slice
            .first()
            .copied()
            .ok_or_else(|| InferenceError::SessionRun {
                stage: "silero_vad_output",
                reason: "Silero VAD output probability tensor was empty".to_owned(),
            })?;
        if !raw_prob.is_finite() {
            return Err(InferenceError::SessionRun {
                stage: "silero_vad_output",
                reason: "Silero VAD produced a non-finite speech probability".to_owned(),
            });
        }
        if next_state.len() != SILERO_STATE_LEN {
            return Err(InferenceError::SessionRun {
                stage: "silero_vad_stateN",
                reason: format!(
                    "expected Silero VAD state length {SILERO_STATE_LEN}, got {}",
                    next_state.len()
                ),
            });
        }
        if !next_state.iter().all(|v| v.is_finite()) {
            return Err(InferenceError::SessionRun {
                stage: "silero_vad_stateN",
                reason: "Silero VAD produced non-finite LSTM state values".to_owned(),
            });
        }

        let prob = raw_prob.clamp(0.0, 1.0);
        self.context
            .copy_from_slice(&self.input_buf[SILERO_INPUT_SAMPLES - SILERO_CONTEXT_SAMPLES..]);
        self.state.copy_from_slice(next_state);
        self.last_prob = prob;
        if is_pure_digital_silence(&self.input_buf[SILERO_CONTEXT_SAMPLES..]) {
            self.consecutive_digital_silence_frames =
                self.consecutive_digital_silence_frames.saturating_add(1);
        } else {
            self.consecutive_digital_silence_frames = 0;
        }
        Ok(prob)
    }
}

/// Silero VAD v6.3 running strictly on CPU (`intra_threads = 1`, `inter_threads = 1`,
/// spin-wait disabled) to keep idle resident CPU `<= 2%` and VRAM `0 MB`.
///
/// Maintains strictly independent recurrent LSTM states and 64-sample context buffers
/// for `Me` and `Remote` audio sources so interleaved dual-source frames never interfere.
#[derive(Debug)]
pub struct SileroVad {
    session: Session,
    sr_input: SrInputKind,
    me: SileroChannelState,
    remote: SileroChannelState,
}

impl SileroVad {
    /// Loads `silero_vad_16k_op15.onnx` on single-thread non-spinning CPU.
    pub fn from_model_path(model_path: &Path) -> Result<Self, InferenceError> {
        let plan = resolve_execution_provider(SILERO_VAD_PROFILE_ID, ExecutionProvider::Auto);
        let built = build_session(model_path, &plan)?;
        let sr_input = inspect_sr_input_kind(&built.session);

        Ok(Self {
            session: built.session,
            sr_input,
            me: SileroChannelState::new(),
            remote: SileroChannelState::new(),
        })
    }

    fn run_channel(
        session: &mut Session,
        sr_input: SrInputKind,
        channel: &mut SileroChannelState,
        samples_16k: &[f32],
    ) -> Result<f32, InferenceError> {
        if samples_16k.is_empty() {
            return Ok(channel.last_prob);
        }

        if channel.pending.is_empty() && samples_16k.len() == SILERO_FRAME_SAMPLES {
            return run_silero_frame(session, sr_input, channel, samples_16k);
        }

        channel.pending.extend_from_slice(samples_16k);
        let mut max_prob = channel.last_prob;
        let mut ran_any = false;
        let mut offset = 0_usize;

        while offset + SILERO_FRAME_SAMPLES <= channel.pending.len() {
            let mut frame = [0.0_f32; SILERO_FRAME_SAMPLES];
            frame.copy_from_slice(&channel.pending[offset..offset + SILERO_FRAME_SAMPLES]);
            let prob = match run_silero_frame(session, sr_input, channel, &frame) {
                Ok(p) => p,
                Err(err) => {
                    if offset > 0 {
                        channel.pending.drain(..offset);
                    }
                    return Err(err);
                }
            };
            if !ran_any || prob > max_prob {
                max_prob = prob;
            }
            ran_any = true;
            offset += SILERO_FRAME_SAMPLES;
        }

        if offset > 0 {
            channel.pending.drain(..offset);
        }

        Ok(max_prob)
    }
}

fn inspect_sr_input_kind(session: &Session) -> SrInputKind {
    let Some(outlet) = session.inputs().iter().find(|input| input.name() == "sr") else {
        return SrInputKind::None;
    };
    match outlet.dtype() {
        ValueType::Tensor { shape, .. } if shape.is_empty() => SrInputKind::Scalar,
        _ => SrInputKind::Vec1,
    }
}

fn run_silero_frame(
    session: &mut Session,
    sr_input: SrInputKind,
    channel: &mut SileroChannelState,
    frame_512: &[f32],
) -> Result<f32, InferenceError> {
    if let Some(prob) = channel.try_bypass_digital_silence(frame_512) {
        return Ok(prob);
    }

    channel.stage_input_frame(frame_512);

    let input_tensor =
        TensorRef::from_array_view(([1_usize, SILERO_INPUT_SAMPLES], &channel.input_buf[..]))
            .map_err(session_run_err("silero_vad_input"))?;
    let state_tensor = TensorRef::from_array_view((SILERO_STATE_SHAPE, &channel.state[..]))
        .map_err(session_run_err("silero_vad_state"))?;

    let outputs = match sr_input {
        SrInputKind::None => session.run(ort::inputs![
            "input" => input_tensor,
            "state" => state_tensor,
        ]),
        SrInputKind::Scalar => {
            let sr_tensor = TensorRef::from_array_view(([0_usize; 0], &SILERO_SR_ARR[..]))
                .map_err(session_run_err("silero_vad_sr"))?;
            session.run(ort::inputs![
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            ])
        }
        SrInputKind::Vec1 => {
            let sr_tensor = TensorRef::from_array_view(([1_usize], &SILERO_SR_ARR[..]))
                .map_err(session_run_err("silero_vad_sr"))?;
            session.run(ort::inputs![
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            ])
        }
    }
    .map_err(session_run_err("silero_vad_run"))?;

    let output_val = outputs
        .get("output")
        .ok_or_else(|| InferenceError::SessionRun {
            stage: "silero_vad_output",
            reason: "Silero VAD ONNX session did not return expected 'output' tensor".to_owned(),
        })?;
    let (_, prob_slice) = output_val
        .try_extract_tensor::<f32>()
        .map_err(session_run_err("silero_vad_output"))?;

    let state_val = outputs
        .get("stateN")
        .ok_or_else(|| InferenceError::SessionRun {
            stage: "silero_vad_stateN",
            reason: "Silero VAD ONNX session did not return expected 'stateN' tensor".to_owned(),
        })?;
    let (_, next_state) = state_val
        .try_extract_tensor::<f32>()
        .map_err(session_run_err("silero_vad_stateN"))?;

    channel.validate_and_commit(prob_slice, next_state)
}

impl VoiceActivityDetector for SileroVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        self.speech_probability_for(AudioSource::Mic, samples_16k)
    }

    fn speech_probability_for(
        &mut self,
        source: AudioSource,
        samples_16k: &[f32],
    ) -> Result<f32, PortError> {
        let channel = match source {
            AudioSource::Mic => &mut self.me,
            AudioSource::System => &mut self.remote,
        };
        Self::run_channel(&mut self.session, self.sr_input, channel, samples_16k)
            .map_err(PortError::from)
    }

    fn reset(&mut self) {
        self.me.reset();
        self.remote.reset();
    }
}

/// Deterministic pure-Rust RMS energy VAD fallback and headless CI test double with
/// independent per-source smoothing state.
#[derive(Debug, Clone)]
pub struct EnergyVad {
    noise_floor_rms: f32,
    speech_rms_midpoint: f32,
    smoothing: f32,
    smoothed_prob: [f32; 2],
}

impl Default for EnergyVad {
    fn default() -> Self {
        Self::new(0.005, 0.035, 0.35)
    }
}

impl EnergyVad {
    /// Creates an [`EnergyVad`] with explicit noise floor, midpoint RMS, and smoothing factor.
    pub fn new(noise_floor_rms: f32, speech_rms_midpoint: f32, smoothing: f32) -> Self {
        let floor = if noise_floor_rms.is_finite() {
            noise_floor_rms.max(0.0)
        } else {
            0.005
        };
        let midpoint = if speech_rms_midpoint.is_finite() {
            speech_rms_midpoint.max(floor + 1e-4)
        } else {
            (floor + 0.03).max(floor + 1e-4)
        };
        let smooth = if smoothing.is_finite() {
            smoothing.clamp(0.0, 0.95)
        } else {
            0.35
        };
        Self {
            noise_floor_rms: floor,
            speech_rms_midpoint: midpoint,
            smoothing: smooth,
            smoothed_prob: [0.0, 0.0],
        }
    }

    fn channel_index(source: AudioSource) -> usize {
        match source {
            AudioSource::Mic => 0,
            AudioSource::System => 1,
        }
    }
}

impl VoiceActivityDetector for EnergyVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        self.speech_probability_for(AudioSource::Mic, samples_16k)
    }

    fn speech_probability_for(
        &mut self,
        source: AudioSource,
        samples_16k: &[f32],
    ) -> Result<f32, PortError> {
        let rms = compute_rms(samples_16k);
        let instant_prob = if rms <= self.noise_floor_rms {
            0.0
        } else {
            let span = (self.speech_rms_midpoint - self.noise_floor_rms).max(1e-4);
            let z = ((rms - self.speech_rms_midpoint) / (span * 0.35)).clamp(-12.0, 12.0);
            1.0 / (1.0 + (-z).exp())
        };

        let idx = Self::channel_index(source);
        self.smoothed_prob[idx] = self
            .smoothing
            .mul_add(
                self.smoothed_prob[idx],
                (1.0 - self.smoothing) * instant_prob,
            )
            .clamp(0.0, 1.0);
        Ok(self.smoothed_prob[idx])
    }

    fn reset(&mut self) {
        self.smoothed_prob = [0.0, 0.0];
    }
}

#[derive(Debug)]
struct RuntimeVadInner {
    cache_dir: PathBuf,
    silero: Option<SileroVad>,
    energy_fallback: EnergyVad,
}

/// Thread-safe runtime VAD adapter that lazily verifies and loads CPU [`SileroVad`] from
/// `cache_dir` when installed, and falls back to [`EnergyVad`] when Silero VAD is not loaded.
#[derive(Debug, Clone)]
pub struct RuntimeVad {
    inner: Arc<Mutex<RuntimeVadInner>>,
}

impl RuntimeVad {
    /// Creates a new [`RuntimeVad`] pointing at the local model cache directory.
    pub fn new(cache_dir: PathBuf) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RuntimeVadInner {
                cache_dir,
                silero: None,
                energy_fallback: EnergyVad::default(),
            })),
        }
    }

    /// Verifies and lazily loads Silero VAD v6.3 from `cache_dir` if installed.
    ///
    /// Returns `Ok(true)` when Silero VAD is loaded and ready, or `Ok(false)` when the model
    /// pack is not installed in `cache_dir`.
    pub fn ensure_silero_loaded(&self) -> Result<bool, PortError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PortError::Inference("runtime VAD lock poisoned".to_owned()))?;
        if !is_profile_installed(&guard.cache_dir, SILERO_VAD_PROFILE_ID) {
            guard.silero = None;
            return Ok(false);
        }
        if guard.silero.is_some() {
            return Ok(true);
        }

        let Some(spec) = find_profile(SILERO_VAD_PROFILE_ID) else {
            return Ok(false);
        };
        let Some(file_spec) = spec.files.first() else {
            return Ok(false);
        };

        verify_installed_profile(&guard.cache_dir, spec).map_err(|err| {
            PortError::Inference(format!("Silero VAD integrity verification failed: {err}"))
        })?;

        let model_path = guard
            .cache_dir
            .join(SILERO_VAD_PROFILE_ID)
            .join(file_spec.relative_path);

        ensure_ort_initialized(&[]).map_err(PortError::from)?;
        let vad = SileroVad::from_model_path(&model_path).map_err(PortError::from)?;
        guard.silero = Some(vad);
        Ok(true)
    }

    /// Unloads any loaded [`SileroVad`] session and resets fallback VAD state.
    pub fn unload_silero(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.silero = None;
            guard.energy_fallback.reset();
        }
    }
}

impl VoiceActivityDetector for RuntimeVad {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        self.speech_probability_for(AudioSource::Mic, samples_16k)
    }

    fn speech_probability_for(
        &mut self,
        source: AudioSource,
        samples_16k: &[f32],
    ) -> Result<f32, PortError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PortError::Inference("runtime VAD lock poisoned".to_owned()))?;
        if let Some(silero) = guard.silero.as_mut() {
            silero.speech_probability_for(source, samples_16k)
        } else {
            guard
                .energy_fallback
                .speech_probability_for(source, samples_16k)
        }
    }

    fn reset(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(silero) = guard.silero.as_mut() {
                silero.reset();
            }
            guard.energy_fallback.reset();
        }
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

    fn sine_frame(amplitude: f32) -> Vec<f32> {
        (0..SILERO_FRAME_SAMPLES)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                amplitude * (2.0 * PI * 300.0 * t).sin()
            })
            .collect()
    }

    #[test]
    fn energy_vad_distinguishes_silence_and_speech_and_keeps_sources_isolated() {
        let mut vad = EnergyVad::default();

        let silence = vec![0.0_f32; SILERO_FRAME_SAMPLES];
        let quiet_prob = vad
            .speech_probability_for(AudioSource::Mic, &silence)
            .expect("silence frame");
        assert!(
            quiet_prob < 0.1,
            "expected silence probability < 0.1, got {quiet_prob}"
        );

        let loud_speech = sine_frame(0.25);
        let me_prob = vad
            .speech_probability_for(AudioSource::Mic, &loud_speech)
            .expect("me speech");
        let remote_prob = vad
            .speech_probability_for(AudioSource::System, &silence)
            .expect("remote silence");
        assert!(
            me_prob > 0.5,
            "expected loud Me speech > 0.5, got {me_prob}"
        );
        assert!(
            remote_prob < 0.01,
            "Remote silence must not be polluted by Me speech, got {remote_prob}"
        );

        vad.reset();
        let post_reset = vad.speech_probability(&silence).expect("post-reset frame");
        assert!(
            post_reset < 0.01,
            "expected post-reset silence probability < 0.01, got {post_reset}"
        );
    }

    #[test]
    fn silero_channel_state_sanitizes_non_finite_samples_and_rejects_bad_outputs_without_poison() {
        let mut ch = SileroChannelState::new();
        ch.context.fill(0.25);
        ch.state.fill(0.5);
        ch.last_prob = 0.42;

        let mut dirty_frame = vec![0.1_f32; SILERO_FRAME_SAMPLES];
        dirty_frame[0] = f32::NAN;
        dirty_frame[10] = f32::INFINITY;
        dirty_frame[SILERO_FRAME_SAMPLES - 1] = f32::NEG_INFINITY;
        ch.stage_input_frame(&dirty_frame);

        assert!(ch.input_buf.iter().all(|v| v.is_finite()));
        assert!((ch.input_buf[SILERO_CONTEXT_SAMPLES] - 0.0).abs() < f32::EPSILON);
        assert!((ch.input_buf[SILERO_INPUT_SAMPLES - 1] - 0.0).abs() < f32::EPSILON);
        // Context must NOT be mutated before validate_and_commit succeeds.
        assert!(ch.context.iter().all(|&v| (v - 0.25).abs() < f32::EPSILON));

        let valid_state = vec![0.75_f32; SILERO_STATE_LEN];

        // Non-finite probability rejected without mutating state/context.
        assert!(ch.validate_and_commit(&[f32::NAN], &valid_state).is_err());
        assert!(ch.context.iter().all(|&v| (v - 0.25).abs() < f32::EPSILON));
        assert!(ch.state.iter().all(|&v| (v - 0.5).abs() < f32::EPSILON));
        assert!((ch.last_prob - 0.42).abs() < f32::EPSILON);

        // Wrong state length rejected without mutating state/context.
        assert!(ch.validate_and_commit(&[0.8], &[0.1_f32; 16]).is_err());
        assert!(ch.state.iter().all(|&v| (v - 0.5).abs() < f32::EPSILON));

        // Non-finite state value rejected without mutating state/context.
        let mut bad_state = valid_state.clone();
        bad_state[12] = f32::NAN;
        assert!(ch.validate_and_commit(&[0.8], &bad_state).is_err());
        assert!(ch.state.iter().all(|&v| (v - 0.5).abs() < f32::EPSILON));

        // Valid outputs commit cleanly.
        let prob = ch
            .validate_and_commit(&[0.85], &valid_state)
            .expect("valid step commits");
        assert!((prob - 0.85).abs() < 1e-6);
        assert!((ch.last_prob - 0.85).abs() < 1e-6);
        assert!(ch.state.iter().all(|&v| (v - 0.75).abs() < f32::EPSILON));
        assert!((ch.context[SILERO_CONTEXT_SAMPLES - 1] - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn runtime_vad_uses_energy_fallback_when_silero_not_installed() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut vad = RuntimeVad::new(temp.path().to_path_buf());
        assert!(!vad.ensure_silero_loaded().expect("check installed"));

        let speech = sine_frame(0.25);
        let silence = vec![0.0_f32; SILERO_FRAME_SAMPLES];
        let me_p = vad
            .speech_probability_for(AudioSource::Mic, &speech)
            .expect("me fallback");
        let rem_p = vad
            .speech_probability_for(AudioSource::System, &silence)
            .expect("remote fallback");
        assert!(me_p > 0.5);
        assert!(rem_p < 0.01);

        vad.unload_silero();
        vad.reset();
    }

    #[test]
    fn silero_channel_state_bypasses_only_after_settled_digital_silence_and_wakes_immediately() {
        let mut ch = SileroChannelState::new();
        let zero_frame = [0.0_f32; SILERO_FRAME_SAMPLES];
        let valid_state = [0.0_f32; SILERO_STATE_LEN];

        // First 8 digital-silence frames must NOT bypass (settle window).
        for step in 0..SILERO_DIGITAL_SILENCE_SETTLE_FRAMES {
            assert_eq!(
                ch.try_bypass_digital_silence(&zero_frame),
                None,
                "frame {step} must run ONNX during settle window"
            );
            ch.stage_input_frame(&zero_frame);
            // A failed commit must NOT advance consecutive_digital_silence_frames.
            assert!(ch.validate_and_commit(&[f32::NAN], &valid_state).is_err());
            assert_eq!(ch.consecutive_digital_silence_frames, step);

            ch.validate_and_commit(&[0.002], &valid_state)
                .expect("settle frame commits");
            assert_eq!(ch.consecutive_digital_silence_frames, step + 1);
        }

        // Even after 8 digital-silence frames, last_prob >= 0.01 must NOT bypass.
        ch.last_prob = SILERO_DIGITAL_SILENCE_PROB_CEILING;
        assert_eq!(ch.try_bypass_digital_silence(&zero_frame), None);

        // Once settled with last_prob < 0.01, the 9th digital-silence frame bypasses immediately.
        ch.last_prob = 0.002;
        assert_eq!(ch.try_bypass_digital_silence(&zero_frame), Some(0.0));
        assert!(ch.context.iter().all(|&v| v == 0.0));
        assert!((ch.last_prob - 0.0).abs() < f32::EPSILON);

        // Non-finite samples sanitize to 0.0 (consistent with stage_input_frame) and stay bypassed.
        let mut non_finite_silence = zero_frame;
        non_finite_silence[0] = f32::NAN;
        non_finite_silence[100] = f32::INFINITY;
        non_finite_silence[511] = f32::NEG_INFINITY;
        assert_eq!(
            ch.try_bypass_digital_silence(&non_finite_silence),
            Some(0.0)
        );

        // A single sample above 1e-6 immediately wakes up (zero latency) without mutating counter
        // until validate_and_commit succeeds.
        let mut wake_frame = zero_frame;
        wake_frame[255] = 2e-6;
        let count_before_wake = ch.consecutive_digital_silence_frames;
        assert_eq!(ch.try_bypass_digital_silence(&wake_frame), None);
        assert_eq!(ch.consecutive_digital_silence_frames, count_before_wake);

        ch.stage_input_frame(&wake_frame);
        // Failed commit on wake frame preserves prior counter.
        assert!(ch.validate_and_commit(&[0.5], &[0.0_f32; 8]).is_err());
        assert_eq!(ch.consecutive_digital_silence_frames, count_before_wake);

        // Successful commit on wake frame resets the counter to 0.
        ch.validate_and_commit(&[0.5], &valid_state)
            .expect("wake frame commits");
        assert_eq!(ch.consecutive_digital_silence_frames, 0);
        assert_eq!(ch.try_bypass_digital_silence(&zero_frame), None);

        // reset() also clears the counter.
        ch.consecutive_digital_silence_frames = 12;
        ch.reset();
        assert_eq!(ch.consecutive_digital_silence_frames, 0);
    }

    #[test]
    fn silero_vad_returns_clear_error_for_missing_onnx_file() {
        let err = SileroVad::from_model_path(Path::new("C:/nonexistent/silero_vad_16k_op15.onnx"))
            .expect_err("missing VAD file must error");
        assert!(matches!(err, InferenceError::ModelFileMissing { .. }));
    }
}
