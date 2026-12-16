//! Pure-Rust WebRTC AEC3 acoustic echo cancellation wrapper (`16 kHz` mono, `10 ms` frames)
//! and streaming dual-channel bleed suppressor (`512` <-> `160`-sample frame adaptation).
//!
//! Wraps [`aec3::pipelines::linear::LinearPipeline`] with only the high-pass filter and AEC3
//! stages enabled so system-playback acoustic bleed is suppressed on the microphone stream
//! without altering voice gain or adding extra noise-suppression distortion ahead of Silero VAD.

use std::collections::VecDeque;
use std::fmt;

use aec3::graph::GraphError;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use audex_core::ports::{AudioSource, DualAudioFrame};
use thiserror::Error;
use tracing::warn;

use crate::resampler::{
    TARGET_SAMPLE_RATE_HZ, VAD_FRAME_DURATION_MS, VAD_FRAME_SAMPLES, compute_rms_dbfs,
    sanitize_sample,
};

/// Sample rate configured for Audex's mono WebRTC AEC3 pipeline (`16 kHz`).
pub const AEC3_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;

/// Exact frame length required by WebRTC AEC3 (`10 ms` at `16 kHz` mono).
pub const AEC3_FRAME_SAMPLES: usize = (AEC3_SAMPLE_RATE_HZ / 100) as usize;

/// Minimum `System` playback RMS level (in dBFS) considered acoustically active for AEC3.
pub const SYSTEM_ACTIVE_THRESHOLD_DBFS: f32 = -60.0;

/// Duration of continuous `System` silence (`1.0 s` at `16 kHz`) before bypassing AEC3.
pub const IDLE_HANGOVER_SAMPLES: usize = AEC3_SAMPLE_RATE_HZ as usize;

/// Hard upper bound on each internal streaming adaptation buffer (`1.0 s` at `16 kHz`).
const MAX_BUFFERED_SAMPLES: usize = AEC3_SAMPLE_RATE_HZ as usize;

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

fn push_capped(buffer: &mut VecDeque<f32>, samples: &[f32]) {
    if samples.len() >= MAX_BUFFERED_SAMPLES {
        buffer.clear();
        let start = samples.len() - MAX_BUFFERED_SAMPLES;
        buffer.extend(samples[start..].iter().copied().map(sanitize_sample));
        return;
    }

    let new_len = buffer.len().saturating_add(samples.len());
    if new_len > MAX_BUFFERED_SAMPLES {
        let excess = new_len - MAX_BUFFERED_SAMPLES;
        buffer.drain(..excess);
    }
    buffer.extend(samples.iter().copied().map(sanitize_sample));
}

fn pop_aec_block(buffer: &mut VecDeque<f32>) -> [f32; AEC3_FRAME_SAMPLES] {
    let mut block = [0.0_f32; AEC3_FRAME_SAMPLES];
    for slot in &mut block {
        *slot = buffer.pop_front().unwrap_or(0.0);
    }
    block
}

enum AecEngine {
    Real(Box<Aec3Processor>),
    #[cfg(test)]
    AlwaysFail,
}

impl AecEngine {
    fn feed_render(&mut self, render_10ms: &[f32]) -> Result<(), Aec3Error> {
        match self {
            Self::Real(aec) => aec.feed_render(render_10ms),
            #[cfg(test)]
            Self::AlwaysFail => Err(Aec3Error::InvalidFrameLength {
                kind: "render",
                expected: AEC3_FRAME_SAMPLES,
                actual: 0,
            }),
        }
    }

    fn process_capture(
        &mut self,
        capture_10ms: &[f32],
        output_10ms: &mut [f32],
    ) -> Result<bool, Aec3Error> {
        match self {
            Self::Real(aec) => aec.process_capture(capture_10ms, output_10ms),
            #[cfg(test)]
            Self::AlwaysFail => Err(Aec3Error::InvalidFrameLength {
                kind: "capture",
                expected: AEC3_FRAME_SAMPLES,
                actual: 0,
            }),
        }
    }

    fn reset(&mut self) -> Result<(), Aec3Error> {
        match self {
            Self::Real(aec) => aec.reset(),
            #[cfg(test)]
            Self::AlwaysFail => Ok(()),
        }
    }
}

/// Streaming dual-channel WebRTC AEC3 bleed suppressor adapting `512`-sample VAD frames to
/// `160`-sample (`10 ms`) AEC3 frames with zero-sample-loss idle bypass and fail-open behavior.
///
/// Like [`Aec3Processor`], this type is `!Send` and must be constructed and driven on the single
/// thread owning the echo-cancellation loop (the dedicated `audex-aec` thread in
/// [`crate::wasapi::DualWasapiCapture`], or a test thread).
pub struct DualAecProcessor {
    engine: AecEngine,
    render_in: VecDeque<f32>,
    mic_in: VecDeque<f32>,
    mic_out: VecDeque<f32>,
    aec_active: bool,
    silent_system_samples: usize,
    mic_samples_since_active_system: usize,
    last_mic_ts_ms: Option<u64>,
}

impl fmt::Debug for DualAecProcessor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DualAecProcessor")
            .field("aec_active", &self.aec_active)
            .field("silent_system_samples", &self.silent_system_samples)
            .field(
                "mic_samples_since_active_system",
                &self.mic_samples_since_active_system,
            )
            .field("render_in_len", &self.render_in.len())
            .field("mic_in_len", &self.mic_in.len())
            .field("mic_out_len", &self.mic_out.len())
            .finish_non_exhaustive()
    }
}

impl DualAecProcessor {
    /// Constructs a new `16 kHz` mono dual-channel AEC3 processor in idle-bypass mode.
    pub fn new() -> Result<Self, Aec3Error> {
        let aec = Aec3Processor::new()?;
        Ok(Self::from_engine(AecEngine::Real(Box::new(aec))))
    }

    fn from_engine(engine: AecEngine) -> Self {
        Self {
            engine,
            render_in: VecDeque::with_capacity(VAD_FRAME_SAMPLES * 2),
            mic_in: VecDeque::with_capacity(VAD_FRAME_SAMPLES * 2),
            mic_out: VecDeque::with_capacity(VAD_FRAME_SAMPLES * 2),
            aec_active: false,
            silent_system_samples: 0,
            mic_samples_since_active_system: 0,
            last_mic_ts_ms: None,
        }
    }

    #[cfg(test)]
    fn new_failing_for_test() -> Self {
        Self::from_engine(AecEngine::AlwaysFail)
    }

    /// Returns `true` when `System` playback is active or within the `1.0 s` idle hangover window.
    pub const fn is_aec_active(&self) -> bool {
        self.aec_active
    }

    /// Returns the total number of partial `Mic` samples currently queued across adaptation buffers.
    pub fn buffered_mic_samples(&self) -> usize {
        self.mic_in.len().saturating_add(self.mic_out.len())
    }

    /// Returns the number of partial `System` render samples awaiting a complete `160`-sample block.
    pub fn buffered_render_samples(&self) -> usize {
        self.render_in.len()
    }

    /// Processes a single incoming [`DualAudioFrame`] (`System` or `Mic`) and returns zero or more
    /// output [`DualAudioFrame`]s ready for downstream Silero VAD and worker IPC.
    ///
    /// - `AudioSource::System`: always passes through immediately untouched while updating playback
    ///   activity state and feeding `160`-sample render reference blocks to AEC3 whenever active or
    ///   within the `1.0 s` idle hangover window.
    /// - `AudioSource::Mic`: bypasses AEC3 cleanly when `System` playback is idle (stitching any
    ///   leftover partial samples seamlessly so zero samples are lost); runs `160`-sample WebRTC
    ///   AEC3 suppression and re-chunks into `512`-sample frames with recomputed post-AEC `rms_dbfs`
    ///   when `System` playback is active. Fails open on any AEC3 runtime error.
    pub fn process_frame(&mut self, frame: DualAudioFrame) -> Vec<DualAudioFrame> {
        match frame.source {
            AudioSource::System => self.process_system_frame(frame),
            AudioSource::Mic => self.process_mic_frame(frame),
        }
    }

    /// Clears partial adaptation buffers, resets idle hangover state, and resets AEC3's adaptive
    /// filter and high-pass filter state (e.g., on audio device hot-plug, recovery, or OS wake).
    pub fn reset(&mut self) {
        self.render_in.clear();
        self.mic_in.clear();
        self.mic_out.clear();
        self.aec_active = false;
        self.silent_system_samples = 0;
        self.mic_samples_since_active_system = 0;
        if let Err(err) = self.engine.reset() {
            warn!(error = %err, "AEC3 state reset failed; continuing");
        }
    }

    fn deactivate_aec(&mut self) {
        self.aec_active = false;
        self.silent_system_samples = 0;
        self.mic_samples_since_active_system = 0;
        self.render_in.clear();
    }

    fn process_system_frame(&mut self, frame: DualAudioFrame) -> Vec<DualAudioFrame> {
        let is_active =
            frame.rms_dbfs.is_finite() && frame.rms_dbfs >= SYSTEM_ACTIVE_THRESHOLD_DBFS;
        if is_active {
            self.aec_active = true;
            self.silent_system_samples = 0;
            self.mic_samples_since_active_system = 0;
            self.feed_render_samples(&frame.samples);
        } else if self.aec_active {
            self.feed_render_samples(&frame.samples);
            self.silent_system_samples = self
                .silent_system_samples
                .saturating_add(frame.samples.len());
            if self.silent_system_samples >= IDLE_HANGOVER_SAMPLES {
                self.deactivate_aec();
            }
        }
        vec![frame]
    }

    fn feed_render_samples(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        push_capped(&mut self.render_in, samples);
        while self.render_in.len() >= AEC3_FRAME_SAMPLES {
            let block = pop_aec_block(&mut self.render_in);
            if let Err(err) = self.engine.feed_render(&block) {
                warn!(
                    error = %err,
                    "AEC3 render reference feed failed; continuing without stalling"
                );
            }
        }
    }

    fn process_mic_frame(&mut self, frame: DualAudioFrame) -> Vec<DualAudioFrame> {
        if self.aec_active {
            self.mic_samples_since_active_system = self
                .mic_samples_since_active_system
                .saturating_add(frame.samples.len());
            if self.mic_samples_since_active_system >= IDLE_HANGOVER_SAMPLES {
                self.deactivate_aec();
            }
        }
        if !self.aec_active {
            return self.process_mic_idle(frame);
        }

        push_capped(&mut self.mic_in, &frame.samples);
        while self.mic_in.len() >= AEC3_FRAME_SAMPLES {
            let cap_160 = pop_aec_block(&mut self.mic_in);
            let mut out_160 = [0.0_f32; AEC3_FRAME_SAMPLES];
            match self.engine.process_capture(&cap_160, &mut out_160) {
                Ok(true) => {
                    push_capped(&mut self.mic_out, &out_160);
                }
                Ok(false) => {
                    // Fail open if pipeline suppressed frame output so sample stream stays continuous.
                    push_capped(&mut self.mic_out, &cap_160);
                }
                Err(err) => {
                    warn!(
                        error = %err,
                        "AEC3 capture processing failed; passing raw microphone samples through"
                    );
                    push_capped(&mut self.mic_out, &cap_160);
                }
            }
        }

        let mut out_frames = Vec::new();
        self.drain_mic_output_frames(frame.timestamp_ms, 0, &mut out_frames);
        out_frames
    }

    fn process_mic_idle(&mut self, mut frame: DualAudioFrame) -> Vec<DualAudioFrame> {
        // Stitch any leftover active-mode partial samples cleanly so zero samples are lost.
        if !self.mic_in.is_empty() {
            let (front, back) = self.mic_in.as_slices();
            if !front.is_empty() {
                push_capped(&mut self.mic_out, front);
            }
            if !back.is_empty() {
                push_capped(&mut self.mic_out, back);
            }
            self.mic_in.clear();
        }

        let mut out_frames = Vec::new();
        if self.mic_out.len().is_multiple_of(VAD_FRAME_SAMPLES)
            && frame.samples.len() == VAD_FRAME_SAMPLES
        {
            // Buffered samples are empty or form exact complete 512-sample frame(s); drain them
            // and then pass the new idle frame through bit-for-bit untouched.
            self.drain_mic_output_frames(frame.timestamp_ms, 1, &mut out_frames);
            frame.timestamp_ms = self.next_mic_timestamp(frame.timestamp_ms);
            out_frames.push(frame);
            return out_frames;
        }

        push_capped(&mut self.mic_out, &frame.samples);
        self.drain_mic_output_frames(frame.timestamp_ms, 0, &mut out_frames);
        out_frames
    }

    fn drain_mic_output_frames(
        &mut self,
        now_ms: u64,
        trailing_frames: usize,
        out_frames: &mut Vec<DualAudioFrame>,
    ) {
        let complete = self.mic_out.len() / VAD_FRAME_SAMPLES;
        if complete == 0 {
            return;
        }

        let total = complete.saturating_add(trailing_frames);
        for idx in 0..complete {
            let samples: Vec<f32> = self.mic_out.drain(..VAD_FRAME_SAMPLES).collect();
            let rms_dbfs = compute_rms_dbfs(&samples);
            let frames_behind = u64::try_from(total - 1 - idx).unwrap_or(0);
            let raw_ts = now_ms.saturating_sub(frames_behind.saturating_mul(VAD_FRAME_DURATION_MS));
            let timestamp_ms = self.next_mic_timestamp(raw_ts);
            out_frames.push(DualAudioFrame {
                source: AudioSource::Mic,
                samples,
                sample_rate_hz: AEC3_SAMPLE_RATE_HZ,
                rms_dbfs,
                timestamp_ms,
            });
        }
    }

    fn next_mic_timestamp(&mut self, raw_ts_ms: u64) -> u64 {
        let ts = match self.last_mic_ts_ms {
            Some(prev) => raw_ts_ms.max(prev.saturating_add(1)),
            None => raw_ts_ms,
        };
        self.last_mic_ts_ms = Some(ts);
        ts
    }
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

    /// Generates a deterministic speech-band broadband signal (`300 Hz..3.4 kHz` shaped PRNG noise
    /// with syllable-rate envelope modulation) that exercises WebRTC AEC3's delay estimator and
    /// adaptive filter much more realistically than a single pure tone.
    fn generate_speech_like_signal(num_samples: usize, seed: u64, amplitude: f32) -> Vec<f32> {
        let mut state = seed.max(1);
        let mut lp_state = 0.0_f32;
        let mut hp_prev_in = 0.0_f32;
        let mut hp_prev_out = 0.0_f32;
        let mut out = Vec::with_capacity(num_samples);
        #[allow(clippy::cast_precision_loss)]
        let sample_rate = AEC3_SAMPLE_RATE_HZ as f32;

        for idx in 0..num_samples {
            // Deterministic xorshift64* white noise in [-1.0, 1.0].
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            #[allow(clippy::cast_precision_loss)]
            let white = ((raw >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;

            // Simple 1-pole low-pass (~2.8 kHz) + 1-pole high-pass (~250 Hz) speech-band shaping.
            lp_state += 0.55 * (white - lp_state);
            let hp_out = 0.90 * (hp_prev_out + lp_state - hp_prev_in);
            hp_prev_in = lp_state;
            hp_prev_out = hp_out;

            // Syllable-like amplitude envelope (3.5 Hz + 7.2 Hz modulation, floor 0.35).
            #[allow(clippy::cast_precision_loss)]
            let t = (idx as f32) / sample_rate;
            let env = 0.65 + 0.25 * (TAU * 3.5 * t).sin() + 0.10 * (TAU * 7.2 * t).cos();
            out.push((hp_out * env * amplitude).clamp(-0.95, 0.95));
        }
        out
    }

    fn make_frame(source: AudioSource, samples: Vec<f32>, timestamp_ms: u64) -> DualAudioFrame {
        let rms_dbfs = compute_rms_dbfs(&samples);
        DualAudioFrame {
            source,
            samples,
            sample_rate_hz: AEC3_SAMPLE_RATE_HZ,
            rms_dbfs,
            timestamp_ms,
        }
    }

    #[test]
    fn dual_aec_suppresses_synthetic_speaker_to_mic_acoustic_bleed() {
        let mut processor = DualAecProcessor::new().expect("construct DualAecProcessor");
        let total_frames = 125_usize; // 125 * 512 = 64,000 samples = 4.0 s
        let total_samples = total_frames * VAD_FRAME_SAMPLES;
        let echo_delay_samples = 480_usize; // 30 ms acoustic propagation + buffer delay
        let echo_gain = 0.5_f32;

        let system_signal = generate_speech_like_signal(total_samples, 0xA0DE_0001, 0.45);
        let mut mic_signal = vec![0.0_f32; total_samples];
        for i in echo_delay_samples..total_samples {
            mic_signal[i] = echo_gain * system_signal[i - echo_delay_samples];
        }

        let mut cleaned_mic_samples = Vec::with_capacity(total_samples);
        let mut prev_mic_ts: Option<u64> = None;

        for frame_idx in 0..total_frames {
            let start = frame_idx * VAD_FRAME_SAMPLES;
            let end = start + VAD_FRAME_SAMPLES;
            let ts = (frame_idx as u64) * VAD_FRAME_DURATION_MS;

            let sys_in = make_frame(AudioSource::System, system_signal[start..end].to_vec(), ts);
            let sys_out = processor.process_frame(sys_in.clone());
            assert_eq!(sys_out.len(), 1);
            assert_eq!(
                sys_out[0], sys_in,
                "System frame must pass through untouched"
            );

            let mic_in = make_frame(AudioSource::Mic, mic_signal[start..end].to_vec(), ts);
            let mic_out = processor.process_frame(mic_in);
            for emitted in mic_out {
                assert_eq!(emitted.source, AudioSource::Mic);
                assert_eq!(emitted.samples.len(), VAD_FRAME_SAMPLES);
                assert_eq!(emitted.sample_rate_hz, AEC3_SAMPLE_RATE_HZ);
                assert!(emitted.samples.iter().all(|s| s.is_finite()));
                assert!(
                    (emitted.rms_dbfs - compute_rms_dbfs(&emitted.samples)).abs() < 1e-4,
                    "post-AEC rms_dbfs must match emitted samples"
                );
                if let Some(prev) = prev_mic_ts {
                    assert!(
                        emitted.timestamp_ms > prev,
                        "Mic timestamps must be strictly monotonic: {prev} -> {}",
                        emitted.timestamp_ms
                    );
                }
                prev_mic_ts = Some(emitted.timestamp_ms);
                cleaned_mic_samples.extend_from_slice(&emitted.samples);
            }
        }

        // Measure Echo Return Loss Enhancement (ERLE) over the second half (2.0 s..4.0 s).
        let half = cleaned_mic_samples.len() / 2;
        let raw_echo_db = compute_rms_dbfs(&mic_signal[half..cleaned_mic_samples.len()]);
        let post_aec_db = compute_rms_dbfs(&cleaned_mic_samples[half..]);
        let erle_db = raw_echo_db - post_aec_db;

        assert!(
            erle_db >= 12.0,
            "expected >= 12 dB post-convergence echo attenuation; raw={raw_echo_db:.2} dBFS, post={post_aec_db:.2} dBFS, ERLE={erle_db:.2} dB"
        );
    }

    #[test]
    fn dual_aec_preserves_near_end_speech_during_synthetic_double_talk() {
        let mut processor = DualAecProcessor::new().expect("construct DualAecProcessor");
        let total_frames = 140_usize; // ~4.48 s
        let total_samples = total_frames * VAD_FRAME_SAMPLES;
        let echo_delay_samples = 480_usize; // 30 ms
        let echo_gain = 0.5_f32;

        // Near-end speech burst starts at 2.5 s (40,000 samples) and lasts 1.5 s (24,000 samples).
        let burst_start = 40_000_usize;
        let burst_end = 64_000_usize;

        let system_signal = generate_speech_like_signal(total_samples, 0xCAFE_1001, 0.45);
        let near_end_burst =
            generate_speech_like_signal(burst_end - burst_start, 0xBEEF_2002, 0.50);

        let mut mic_signal = vec![0.0_f32; total_samples];
        for i in echo_delay_samples..total_samples {
            mic_signal[i] = echo_gain * system_signal[i - echo_delay_samples];
        }
        for (offset, &near_sample) in near_end_burst.iter().enumerate() {
            mic_signal[burst_start + offset] += near_sample;
        }

        let mut cleaned_mic_samples = Vec::with_capacity(total_samples);
        for frame_idx in 0..total_frames {
            let start = frame_idx * VAD_FRAME_SAMPLES;
            let end = start + VAD_FRAME_SAMPLES;
            let ts = (frame_idx as u64) * VAD_FRAME_DURATION_MS;

            let _ = processor.process_frame(make_frame(
                AudioSource::System,
                system_signal[start..end].to_vec(),
                ts,
            ));
            let mic_out = processor.process_frame(make_frame(
                AudioSource::Mic,
                mic_signal[start..end].to_vec(),
                ts,
            ));
            for emitted in mic_out {
                cleaned_mic_samples.extend_from_slice(&emitted.samples);
            }
        }

        // Echo-only converged window: 1.5 s..2.4 s (24,000..38,400 samples).
        let echo_only_raw_db = compute_rms_dbfs(&mic_signal[24_000..38_400]);
        let echo_only_post_db = compute_rms_dbfs(&cleaned_mic_samples[24_000..38_400]);
        let echo_only_erle_db = echo_only_raw_db - echo_only_post_db;

        // Double-talk steady window: 2.6 s..3.9 s (41,600..62,400 samples).
        let dt_end = 62_400_usize.min(cleaned_mic_samples.len());
        let near_end_only_db = compute_rms_dbfs(&near_end_burst[1_600..(dt_end - burst_start)]);
        let double_talk_post_db = compute_rms_dbfs(&cleaned_mic_samples[41_600..dt_end]);

        assert!(
            echo_only_erle_db >= 12.0,
            "echo-only window must be strongly suppressed: raw={echo_only_raw_db:.2} dBFS, post={echo_only_post_db:.2} dBFS, ERLE={echo_only_erle_db:.2} dB"
        );
        assert!(
            double_talk_post_db >= near_end_only_db - 8.0,
            "double-talk must preserve substantial near-end speech energy: near_end={near_end_only_db:.2} dBFS, post_aec={double_talk_post_db:.2} dBFS"
        );
        assert!(
            double_talk_post_db - echo_only_post_db >= 15.0,
            "double-talk speech must stand clearly above suppressed echo floor: dt={double_talk_post_db:.2} dBFS vs echo={echo_only_post_db:.2} dBFS"
        );
    }

    #[test]
    fn dual_aec_idle_bypass_and_seamless_active_to_idle_transition() {
        let mut processor = DualAecProcessor::new().expect("construct DualAecProcessor");
        assert!(!processor.is_aec_active());

        // 1. Before any System playback, Mic passes through bit-for-bit untouched.
        let idle_samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x1111, 0.3);
        let idle_frame = make_frame(AudioSource::Mic, idle_samples, 0);
        let out = processor.process_frame(idle_frame.clone());
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], idle_frame, "initial idle Mic must pass bit-for-bit");

        // 2. Activate System playback and send 3 Mic frames (non-multiple of 5 so partial buffers hold samples).
        let active_sys = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x2222, 0.4);
        let _ = processor.process_frame(make_frame(AudioSource::System, active_sys, 32));
        assert!(processor.is_aec_active());

        let mut total_mic_in_samples = 0_usize;
        let mut total_mic_out_samples = 0_usize;
        for idx in 1..=3_u64 {
            let samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x3330 + idx, 0.2);
            total_mic_in_samples += samples.len();
            let emitted = processor.process_frame(make_frame(
                AudioSource::Mic,
                samples,
                idx * VAD_FRAME_DURATION_MS,
            ));
            for f in emitted {
                total_mic_out_samples += f.samples.len();
            }
        }
        assert!(
            processor.buffered_mic_samples() > 0,
            "3 active frames should leave partial buffered samples before transition"
        );

        // 3. Feed 31 silent System frames (15,872 samples < 16,000): must stay in hangover.
        for idx in 0..31_u64 {
            let silent = vec![0.0_f32; VAD_FRAME_SAMPLES];
            let _ = processor.process_frame(make_frame(
                AudioSource::System,
                silent,
                128 + idx * VAD_FRAME_DURATION_MS,
            ));
        }
        assert!(
            processor.is_aec_active(),
            "AEC must remain active inside the 1.0 s hangover window"
        );

        // 4. 32nd silent System frame crosses 16,000 samples -> transitions cleanly to idle.
        let _ = processor.process_frame(make_frame(
            AudioSource::System,
            vec![0.0_f32; VAD_FRAME_SAMPLES],
            128 + 31 * VAD_FRAME_DURATION_MS,
        ));
        assert!(
            !processor.is_aec_active(),
            "AEC must transition to idle after > 1.0 s of < -60 dBFS System silence"
        );

        // 5. First idle Mic frame stitches leftover buffered samples AND emits itself bit-for-bit.
        let transition_samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x4444, 0.25);
        total_mic_in_samples += transition_samples.len();
        let transition_frame = make_frame(AudioSource::Mic, transition_samples, 1_200);
        let transition_out = processor.process_frame(transition_frame.clone());
        assert_eq!(
            transition_out.len(),
            2,
            "expected 1 stitched frame + 1 bit-for-bit idle frame on transition"
        );
        for f in &transition_out {
            total_mic_out_samples += f.samples.len();
        }
        assert_eq!(
            transition_out[1], transition_frame,
            "new idle Mic frame must pass through bit-for-bit after stitch"
        );
        assert_eq!(
            total_mic_out_samples, total_mic_in_samples,
            "zero Mic samples may be lost across active -> idle transition"
        );
        assert_eq!(processor.buffered_mic_samples(), 0);

        // 6. Subsequent idle Mic frame passes through bit-for-bit untouched.
        let post_idle = make_frame(
            AudioSource::Mic,
            generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x5555, 0.35),
            1_232,
        );
        let post_out = processor.process_frame(post_idle.clone());
        assert_eq!(post_out, vec![post_idle]);
    }

    #[test]
    fn dual_aec_reset_clears_state_and_resumes_cleanly() {
        let mut processor = DualAecProcessor::new().expect("construct DualAecProcessor");
        let sys_samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x6001, 0.4);
        let mic_samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x6002, 0.2);

        let _ = processor.process_frame(make_frame(AudioSource::System, sys_samples.clone(), 0));
        let _ = processor.process_frame(make_frame(AudioSource::Mic, mic_samples.clone(), 0));
        assert!(processor.is_aec_active());
        assert!(processor.buffered_mic_samples() > 0);
        assert!(processor.buffered_render_samples() > 0);

        processor.reset();
        assert!(!processor.is_aec_active());
        assert_eq!(processor.buffered_mic_samples(), 0);
        assert_eq!(processor.buffered_render_samples(), 0);

        // After reset, idle Mic passes through immediately without waiting for buffered residue.
        let idle_after = make_frame(AudioSource::Mic, mic_samples, 64);
        let out = processor.process_frame(idle_after.clone());
        assert_eq!(out, vec![idle_after]);

        // Re-activating System playback resumes AEC3 processing cleanly.
        let _ = processor.process_frame(make_frame(AudioSource::System, sys_samples, 96));
        assert!(processor.is_aec_active());
    }

    #[test]
    fn dual_aec_fails_open_on_engine_errors_and_caps_oversized_buffers() {
        let mut failing = DualAecProcessor::new_failing_for_test();
        let sys = make_frame(
            AudioSource::System,
            generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x7001, 0.4),
            0,
        );
        assert_eq!(failing.process_frame(sys.clone()), vec![sys]);
        assert!(failing.is_aec_active());

        // Feed 5 frames (exact lcm(512, 160) = 2560 samples) so all samples emerge unmodified.
        let mut input_all = Vec::new();
        let mut output_all = Vec::new();
        for idx in 0..5_u64 {
            let samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x7100 + idx, 0.3);
            input_all.extend_from_slice(&samples);
            let emitted = failing.process_frame(make_frame(
                AudioSource::Mic,
                samples,
                idx * VAD_FRAME_DURATION_MS,
            ));
            for f in emitted {
                output_all.extend_from_slice(&f.samples);
            }
        }
        assert_eq!(
            output_all, input_all,
            "fail-open must pass raw Mic samples through with zero loss"
        );

        // Pathological oversized input must never grow internal buffers beyond MAX_BUFFERED_SAMPLES.
        let mut real = DualAecProcessor::new().expect("construct real processor");
        let huge = vec![0.1_f32; MAX_BUFFERED_SAMPLES * 3];
        let _ = real.process_frame(make_frame(AudioSource::System, huge, 0));
        assert!(real.buffered_render_samples() < AEC3_FRAME_SAMPLES);
    }

    #[test]
    fn dual_aec_decays_to_idle_bypass_on_mic_only_frames_after_system_stream_stops() {
        let mut processor = DualAecProcessor::new().expect("construct DualAecProcessor");
        let active_sys = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x8001, 0.45);
        let _ = processor.process_frame(make_frame(AudioSource::System, active_sys, 0));
        assert!(processor.is_aec_active());

        let mut total_mic_in = 0_usize;
        let mut total_mic_out = 0_usize;

        // Feed 31 Mic-only frames (15,872 samples < 16,000) with ZERO further System frames.
        for idx in 1..=31_u64 {
            let samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x8100 + idx, 0.25);
            total_mic_in += samples.len();
            let emitted = processor.process_frame(make_frame(
                AudioSource::Mic,
                samples,
                idx * VAD_FRAME_DURATION_MS,
            ));
            for f in emitted {
                total_mic_out += f.samples.len();
            }
        }
        assert!(
            processor.is_aec_active(),
            "AEC must stay active until Mic-only elapsed samples reach 1.0 s"
        );

        // 32nd Mic-only frame crosses 16,000 samples (> 1.0 s) -> decays cleanly to idle bypass
        // and routes this frame through the idle-bypass path with zero sample loss.
        let transition_samples = generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x8200, 0.3);
        total_mic_in += transition_samples.len();
        let transition_frame = make_frame(
            AudioSource::Mic,
            transition_samples,
            32 * VAD_FRAME_DURATION_MS,
        );
        let transition_out = processor.process_frame(transition_frame.clone());
        assert!(
            !processor.is_aec_active(),
            "AEC must decay to idle bypass after > 1.0 s of Mic-only frames without System audio"
        );
        assert_eq!(processor.buffered_render_samples(), 0);
        assert_eq!(processor.buffered_mic_samples(), 0);
        for f in &transition_out {
            total_mic_out += f.samples.len();
        }
        assert_eq!(
            total_mic_out, total_mic_in,
            "zero Mic samples may be lost during Mic-driven hangover decay"
        );
        assert_eq!(
            transition_out.last(),
            Some(&transition_frame),
            "crossing frame itself must pass through bit-for-bit via idle bypass"
        );

        // Subsequent Mic frames pass through bit-for-bit untouched.
        let follow_up = make_frame(
            AudioSource::Mic,
            generate_speech_like_signal(VAD_FRAME_SAMPLES, 0x8300, 0.35),
            33 * VAD_FRAME_DURATION_MS,
        );
        assert_eq!(processor.process_frame(follow_up.clone()), vec![follow_up]);
    }
}
