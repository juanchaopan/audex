#![deny(unsafe_code)]

//! Always-on lightweight pure-Rust microphone noise preprocessor (`16 kHz` mono).
//!
//! Applies two zero-allocation-per-frame DSP stages to [`AudioSource::Mic`] audio ahead of
//! Silero VAD and `--inference-worker` IPC while leaving [`AudioSource::System`] frames
//! bit-for-bit untouched:
//!
//! 1. **`~85 Hz` 2nd-order Butterworth high-pass biquad** (Direct Form II Transposed, exact
//!    bilinear transform at `16 kHz`): immediately removes DC offset, `50/60 Hz` mains hum,
//!    desk vibration, and sub-speech fan rumble with zero adaptation delay.
//! 2. **Stationary spectral noise floor suppressor (`rustfft`)**: `512`-point FFT with
//!    `256`-sample (`50%`) overlap and periodic root-Hann (sine) analysis/synthesis windows
//!    providing exact COLA reconstruction (`w[n]^2 + w[n + 256]^2 == 1.0`). Tracks per-bin
//!    stationary noise PSD via two alternating minimum-statistics sub-windows (`~0.90 s` total
//!    lookback) with stationarity gating and asymmetric smoothing, then applies Decision-Directed
//!    oversubtracted Wiener attenuation with a bounded `-20 dB` gain floor.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fmt;
use std::sync::Arc;

use audex_core::ports::{AudioSource, DualAudioFrame};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::resampler::{TARGET_SAMPLE_RATE_HZ, compute_rms_dbfs, sanitize_sample};

/// Nominal sample rate expected by [`MicNoiseFilter`] (`16 kHz` mono).
pub const NOISE_FILTER_SAMPLE_RATE_HZ: u32 = TARGET_SAMPLE_RATE_HZ;

/// Stage-1 Butterworth high-pass cutoff frequency in Hz.
pub const HIGH_PASS_CUTOFF_HZ: f32 = 85.0;

/// Stage-2 STFT FFT length in samples (`32 ms` at `16 kHz`).
pub const NOISE_FILTER_FFT_SIZE: usize = 512;

/// Stage-2 STFT hop size in samples (`16 ms` / `50%` overlap at `16 kHz`).
pub const NOISE_FILTER_HOP_SIZE: usize = NOISE_FILTER_FFT_SIZE / 2;

/// Number of unique real-signal frequency bins (`0..=256`, DC through Nyquist).
const NUM_BINS: usize = NOISE_FILTER_FFT_SIZE / 2 + 1;

/// Inverse FFT normalization factor (`1 / 512`).
#[allow(clippy::cast_precision_loss)]
const INV_FFT_SIZE: f32 = 1.0 / (NOISE_FILTER_FFT_SIZE as f32);

/// Minimum spectral gain floor (`-20 dB`) to avoid harsh vacuum pumping artifacts.
const MIN_SPECTRAL_GAIN: f32 = 0.10;

/// Hops per minimum-statistics sub-window (`28 * 16 ms = 448 ms`; two sub-windows = `896 ms`).
const SUB_WINDOW_HOPS: usize = 28;

/// Exponential smoothing factor for per-bin power tracking (`~80 ms` time constant).
const POWER_SMOOTH_ALPHA: f32 = 0.80;

/// Exponential smoothing factor for broadband frame energy tracking (`~32 ms` time constant).
const ENERGY_SMOOTH_ALPHA: f32 = 0.50;

/// Downward-bias compensation applied to the rolling minimum of smoothed bin power.
const MIN_STAT_BIAS: f32 = 1.65;

/// Oversubtraction multiplier for Wiener a posteriori SNR calculation.
const OVERSUBTRACTION: f32 = 1.80;

/// Decision-Directed a priori SNR smoothing factor (fast enough to preserve speech onset).
const DD_ALPHA: f32 = 0.80;

/// Temporal gain smoothing: fast attack on speech onset, smoother release to curb musical noise.
const GAIN_ATTACK_ALPHA: f32 = 0.25;
const GAIN_RELEASE_ALPHA: f32 = 0.70;

/// Asymmetric smoothing factors for adapting the tracked stationary noise PSD.
const NOISE_RISE_ALPHA: f32 = 0.90;
const NOISE_FALL_ALPHA: f32 = 0.82;

/// Maximum peak-to-minimum smoothed broadband energy ratio considered stationary noise.
const STATIONARY_ENERGY_RATIO_MAX: f32 = 2.5;

/// Maximum per-bin smoothed power ratio relative to the stationary floor candidate to allow
/// upward noise floor adaptation in that bin.
const BIN_STATIONARY_RATIO_MAX: f32 = 3.0;

/// Tiny positive floor preventing division by zero in SNR ratios.
const POWER_EPS: f32 = 1e-12;

/// Safe finite amplitude ceiling applied to incoming samples before the HPF/STFT stages.
/// Orders of magnitude above normal `[-1.0, 1.0]` PCM while guaranteeing squared bin power
/// and `MIN_STAT_BIAS * min_est` can never overflow `f32` into `+Inf`.
const MAX_INPUT_AMPLITUDE: f32 = 1.0e3;

/// 2nd-order Butterworth high-pass biquad filter in Direct Form II Transposed (`f64` internal state).
#[derive(Debug, Clone)]
struct HighPassBiquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl HighPassBiquad {
    /// Computes exact bilinear-transform coefficients for a 2nd-order Butterworth HPF.
    fn butterworth_high_pass(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let omega = 2.0 * PI * (cutoff_hz / sample_rate_hz);
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let alpha = sin_w / (2.0 * FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let inv_a0 = 1.0 / a0;
        let b0 = f64::midpoint(1.0, cos_w) * inv_a0;
        let b1 = -(1.0 + cos_w) * inv_a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w) * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process_sample(&mut self, input: f32) -> f32 {
        let x = f64::from(sanitize_sample(input).clamp(-MAX_INPUT_AMPLITUDE, MAX_INPUT_AMPLITUDE));
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;

        if !y.is_finite() || !self.z1.is_finite() || !self.z2.is_finite() {
            self.reset();
            return 0.0;
        }

        #[allow(clippy::cast_possible_truncation)]
        let out = y as f32;
        sanitize_sample(out).clamp(-MAX_INPUT_AMPLITUDE, MAX_INPUT_AMPLITUDE)
    }

    const fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Precomputes the periodic root-Hann (sine) analysis/synthesis window for `512`-point `50%`-overlap
/// STFT, satisfying `w[n]^2 + w[n + 256]^2 == 1.0` for exact COLA reconstruction at unity gain.
fn build_root_hann_window() -> [f32; NOISE_FILTER_FFT_SIZE] {
    let mut window = [0.0_f32; NOISE_FILTER_FFT_SIZE];
    #[allow(clippy::cast_precision_loss)]
    let denom = NOISE_FILTER_FFT_SIZE as f64;
    for (idx, slot) in window.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let phase = PI * ((idx as f64) + 0.5) / denom;
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = phase.sin() as f32;
        }
    }
    window
}

/// Always-on lightweight pure-Rust microphone noise preprocessor (`~85 Hz` Butterworth high-pass
/// filter + `rustfft` stationary spectral noise floor suppressor).
///
/// Pre-allocates all FFT plans and scratch buffers in [`MicNoiseFilter::new`] so hot-path calls to
/// [`MicNoiseFilter::process_samples_in_place`] and [`MicNoiseFilter::process_frame`] perform
/// zero heap allocations.
pub struct MicNoiseFilter {
    high_pass: HighPassBiquad,
    window: [f32; NOISE_FILTER_FFT_SIZE],
    fft_forward: Arc<dyn Fft<f32>>,
    fft_inverse: Arc<dyn Fft<f32>>,
    fft_buf: [Complex<f32>; NOISE_FILTER_FFT_SIZE],
    fft_scratch: Vec<Complex<f32>>,
    prev_in: [f32; NOISE_FILTER_HOP_SIZE],
    ola_tail: [f32; NOISE_FILTER_HOP_SIZE],
    in_buf: [f32; NOISE_FILTER_HOP_SIZE],
    in_len: usize,
    hop_out: [f32; NOISE_FILTER_HOP_SIZE],
    hop_out_read: usize,
    smoothed_power: [f32; NUM_BINS],
    noise_psd: [f32; NUM_BINS],
    cur_min: [f32; NUM_BINS],
    prev_min: [f32; NUM_BINS],
    prev_clean_power: [f32; NUM_BINS],
    prev_gain: [f32; NUM_BINS],
    smoothed_energy: f32,
    cur_energy_min: f32,
    cur_energy_max: f32,
    prev_energy_min: f32,
    prev_energy_max: f32,
    hop_in_window: usize,
    windows_completed: u32,
    initialized_power: bool,
}

impl fmt::Debug for MicNoiseFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MicNoiseFilter")
            .field("sample_rate_hz", &NOISE_FILTER_SAMPLE_RATE_HZ)
            .field("high_pass_cutoff_hz", &HIGH_PASS_CUTOFF_HZ)
            .field("fft_size", &NOISE_FILTER_FFT_SIZE)
            .field("windows_completed", &self.windows_completed)
            .field("in_len", &self.in_len)
            .field(
                "hop_out_pending",
                &(NOISE_FILTER_HOP_SIZE - self.hop_out_read),
            )
            .finish_non_exhaustive()
    }
}

impl Default for MicNoiseFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl MicNoiseFilter {
    /// Constructs a new `16 kHz` mono microphone noise preprocessor with pre-allocated FFT state.
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft_forward = planner.plan_fft_forward(NOISE_FILTER_FFT_SIZE);
        let fft_inverse = planner.plan_fft_inverse(NOISE_FILTER_FFT_SIZE);
        let scratch_len = fft_forward
            .get_inplace_scratch_len()
            .max(fft_inverse.get_inplace_scratch_len());

        Self {
            high_pass: HighPassBiquad::butterworth_high_pass(
                f64::from(HIGH_PASS_CUTOFF_HZ),
                f64::from(NOISE_FILTER_SAMPLE_RATE_HZ),
            ),
            window: build_root_hann_window(),
            fft_forward,
            fft_inverse,
            fft_buf: [Complex::new(0.0, 0.0); NOISE_FILTER_FFT_SIZE],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            prev_in: [0.0; NOISE_FILTER_HOP_SIZE],
            ola_tail: [0.0; NOISE_FILTER_HOP_SIZE],
            in_buf: [0.0; NOISE_FILTER_HOP_SIZE],
            in_len: 0,
            hop_out: [0.0; NOISE_FILTER_HOP_SIZE],
            hop_out_read: NOISE_FILTER_HOP_SIZE,
            smoothed_power: [0.0; NUM_BINS],
            noise_psd: [0.0; NUM_BINS],
            cur_min: [f32::INFINITY; NUM_BINS],
            prev_min: [f32::INFINITY; NUM_BINS],
            prev_clean_power: [0.0; NUM_BINS],
            prev_gain: [1.0; NUM_BINS],
            smoothed_energy: 0.0,
            cur_energy_min: f32::INFINITY,
            cur_energy_max: 0.0,
            prev_energy_min: f32::INFINITY,
            prev_energy_max: 0.0,
            hop_in_window: 0,
            windows_completed: 0,
            initialized_power: false,
        }
    }

    /// Resets the high-pass biquad, STFT overlap-add buffers, and learned stationary noise floor
    /// (called on audio device switch, recovery, or OS sleep/wake).
    pub fn reset(&mut self) {
        self.high_pass.reset();
        self.prev_in.fill(0.0);
        self.ola_tail.fill(0.0);
        self.in_buf.fill(0.0);
        self.in_len = 0;
        self.hop_out.fill(0.0);
        self.hop_out_read = NOISE_FILTER_HOP_SIZE;
        self.smoothed_power.fill(0.0);
        self.noise_psd.fill(0.0);
        self.cur_min.fill(f32::INFINITY);
        self.prev_min.fill(f32::INFINITY);
        self.prev_clean_power.fill(0.0);
        self.prev_gain.fill(1.0);
        self.smoothed_energy = 0.0;
        self.cur_energy_min = f32::INFINITY;
        self.cur_energy_max = 0.0;
        self.prev_energy_min = f32::INFINITY;
        self.prev_energy_max = 0.0;
        self.hop_in_window = 0;
        self.windows_completed = 0;
        self.initialized_power = false;
    }

    /// Processes a [`DualAudioFrame`] in place.
    ///
    /// - [`AudioSource::System`] frames return immediately bit-for-bit untouched.
    /// - [`AudioSource::Mic`] frames are filtered in place with zero heap allocations and have
    ///   their `rms_dbfs` recomputed from the post-filter samples.
    pub fn process_frame(&mut self, frame: &mut DualAudioFrame) {
        if frame.source != AudioSource::Mic {
            return;
        }
        self.process_samples_in_place(&mut frame.samples);
        frame.rms_dbfs = compute_rms_dbfs(&frame.samples);
    }

    /// Filters a slice of `16 kHz` mono `f32` samples in place with zero heap allocations.
    ///
    /// Handles both standard `512`-sample VAD frames (at minimal `256`-sample / `16 ms` STFT
    /// framing delay) and arbitrary slice lengths seamlessly without losing or duplicating samples.
    /// Non-finite inputs (`NaN`, `±Inf`) are sanitized to `0.0` before filtering and all emitted
    /// outputs are guaranteed finite and clamped to `[-1.0, 1.0]`.
    pub fn process_samples_in_place(&mut self, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }

        let len = samples.len();
        let mut read_idx = 0_usize;
        let mut write_idx = 0_usize;

        while read_idx < len {
            let needed = NOISE_FILTER_HOP_SIZE - self.in_len;
            let take = needed.min(len - read_idx);

            for &raw in &samples[read_idx..read_idx + take] {
                self.in_buf[self.in_len] = self.high_pass.process_sample(raw);
                self.in_len += 1;
            }
            read_idx += take;

            // Drain any pending hop outputs into freed input slots (`write_idx < read_idx`).
            self.drain_hop_out_into(samples, &mut write_idx, read_idx);

            if self.in_len == NOISE_FILTER_HOP_SIZE {
                self.process_hop();
                self.in_len = 0;
                self.hop_out_read = 0;

                // Emit newly produced hop samples directly into available slots; any unread
                // remainder stays in `hop_out[hop_out_read..]` and is guaranteed drained before
                // the next `process_hop()` call.
                self.drain_hop_out_into(samples, &mut write_idx, read_idx);
            }
        }

        // For non-256-aligned initial slices that haven't completed a hop yet, pad startup silence.
        if write_idx < len {
            samples[write_idx..len].fill(0.0);
        }
    }

    #[inline]
    fn drain_hop_out_into(&mut self, samples: &mut [f32], write_idx: &mut usize, limit: usize) {
        let pending = NOISE_FILTER_HOP_SIZE - self.hop_out_read;
        let count = pending.min(limit.saturating_sub(*write_idx));
        if count > 0 {
            samples[*write_idx..*write_idx + count]
                .copy_from_slice(&self.hop_out[self.hop_out_read..self.hop_out_read + count]);
            self.hop_out_read += count;
            *write_idx += count;
        }
    }

    /// Executes one `512`-point `50%`-overlap STFT analysis, stationary noise estimation,
    /// Decision-Directed Wiener gain application, and overlap-add synthesis step.
    fn process_hop(&mut self) {
        // 1. Window `[prev_in, in_buf]` into `fft_buf`.
        for (idx, (&sample, &win)) in self
            .prev_in
            .iter()
            .zip(self.window[..NOISE_FILTER_HOP_SIZE].iter())
            .enumerate()
        {
            self.fft_buf[idx] = Complex::new(sample * win, 0.0);
        }
        for (idx, (&sample, &win)) in self
            .in_buf
            .iter()
            .zip(self.window[NOISE_FILTER_HOP_SIZE..].iter())
            .enumerate()
        {
            self.fft_buf[NOISE_FILTER_HOP_SIZE + idx] = Complex::new(sample * win, 0.0);
        }

        // 2. Forward 512-point FFT.
        self.fft_forward
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        // 3. Update stationary noise PSD tracker and apply symmetric Wiener spectral gains.
        self.update_noise_and_apply_gains();

        // 4. Inverse 512-point FFT.
        self.fft_inverse
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        // 5. Apply synthesis window and overlap-add into `hop_out` + next `ola_tail`.
        for (idx, (out_slot, tail_slot)) in self
            .hop_out
            .iter_mut()
            .zip(self.ola_tail.iter_mut())
            .enumerate()
        {
            let first = sanitize_sample(self.fft_buf[idx].re * INV_FFT_SIZE) * self.window[idx];
            let second =
                sanitize_sample(self.fft_buf[NOISE_FILTER_HOP_SIZE + idx].re * INV_FFT_SIZE)
                    * self.window[NOISE_FILTER_HOP_SIZE + idx];

            *out_slot = sanitize_sample(*tail_slot + first).clamp(-1.0, 1.0);
            *tail_slot = sanitize_sample(second);
        }

        // 6. Shift current hop input into `prev_in` for the next 50%-overlapped frame.
        self.prev_in.copy_from_slice(&self.in_buf);
    }

    fn update_noise_and_apply_gains(&mut self) {
        // Compute broadband post-HPF energy across bins 1..NUM_BINS (excluding DC bin 0).
        let mut frame_energy = 0.0_f32;
        for bin in &self.fft_buf[1..NUM_BINS] {
            let power = sanitize_sample(bin.norm_sqr()).max(0.0);
            frame_energy += power;
        }
        frame_energy = sanitize_sample(frame_energy).max(0.0);

        self.smoothed_energy = sanitize_sample(if self.initialized_power {
            ENERGY_SMOOTH_ALPHA * self.smoothed_energy + (1.0 - ENERGY_SMOOTH_ALPHA) * frame_energy
        } else {
            frame_energy
        })
        .max(0.0);
        self.cur_energy_min = self.cur_energy_min.min(self.smoothed_energy);
        self.cur_energy_max = self.cur_energy_max.max(self.smoothed_energy);

        let energy_min = self.prev_energy_min.min(self.cur_energy_min);
        let energy_max = self.prev_energy_max.max(self.cur_energy_max);
        let is_stationary_noise = self.windows_completed >= 1
            && energy_min > POWER_EPS
            && energy_max <= STATIONARY_ENERGY_RATIO_MAX * energy_min;

        for bin_idx in 0..NUM_BINS {
            let inst_power = sanitize_sample(self.fft_buf[bin_idx].norm_sqr()).max(0.0);

            // Smooth bin power (unbiased on hop 0 so initial cur_min is not underestimated).
            let smooth = sanitize_sample(if self.initialized_power {
                POWER_SMOOTH_ALPHA * self.smoothed_power[bin_idx]
                    + (1.0 - POWER_SMOOTH_ALPHA) * inst_power
            } else {
                inst_power
            })
            .max(0.0);
            self.smoothed_power[bin_idx] = smooth;
            self.cur_min[bin_idx] = self.cur_min[bin_idx].min(smooth);

            // Update stationary noise PSD once at least one full sub-window has elapsed.
            if self.windows_completed >= 1 {
                let min_est = self.prev_min[bin_idx].min(self.cur_min[bin_idx]);
                if min_est.is_finite() {
                    let candidate = (MIN_STAT_BIAS * min_est).max(0.0);
                    if candidate.is_finite() {
                        let current_noise = self.noise_psd[bin_idx];
                        let updated_noise = if candidate < current_noise {
                            NOISE_FALL_ALPHA * current_noise + (1.0 - NOISE_FALL_ALPHA) * candidate
                        } else if is_stationary_noise
                            && smooth <= BIN_STATIONARY_RATIO_MAX * candidate.max(POWER_EPS)
                        {
                            NOISE_RISE_ALPHA * current_noise + (1.0 - NOISE_RISE_ALPHA) * candidate
                        } else {
                            current_noise
                        };
                        if updated_noise.is_finite() {
                            self.noise_psd[bin_idx] = updated_noise.max(0.0);
                        }
                    }
                }
            }

            // Compute Decision-Directed oversubtracted Wiener gain.
            let noise = self.noise_psd[bin_idx];
            let target_gain = if noise <= POWER_EPS {
                1.0
            } else {
                let denom = (OVERSUBTRACTION * noise).max(POWER_EPS);
                let post_snr = inst_power / denom;
                let prior_snr = DD_ALPHA * (self.prev_clean_power[bin_idx] / denom)
                    + (1.0 - DD_ALPHA) * (post_snr - 1.0).max(0.0);
                let wiener = prior_snr / (1.0 + prior_snr);
                sanitize_sample(wiener).clamp(MIN_SPECTRAL_GAIN, 1.0)
            };

            let prev = self.prev_gain[bin_idx];
            let alpha = if target_gain > prev {
                GAIN_ATTACK_ALPHA
            } else {
                GAIN_RELEASE_ALPHA
            };
            let gain = (alpha * prev + (1.0 - alpha) * target_gain).clamp(MIN_SPECTRAL_GAIN, 1.0);

            self.prev_gain[bin_idx] = gain;
            self.prev_clean_power[bin_idx] = (gain * gain) * inst_power;

            // Apply real gain symmetrically to preserve Hermitian symmetry for real IFFT output.
            self.fft_buf[bin_idx] *= gain;
            if bin_idx > 0 && bin_idx < NOISE_FILTER_HOP_SIZE {
                self.fft_buf[NOISE_FILTER_FFT_SIZE - bin_idx] *= gain;
            }
        }

        self.initialized_power = true;
        self.hop_in_window += 1;
        if self.hop_in_window >= SUB_WINDOW_HOPS {
            self.hop_in_window = 0;
            self.windows_completed = self.windows_completed.saturating_add(1);
            self.prev_min.copy_from_slice(&self.cur_min);
            self.cur_min.fill(f32::INFINITY);
            self.prev_energy_min = self.cur_energy_min;
            self.prev_energy_max = self.cur_energy_max;
            self.cur_energy_min = f32::INFINITY;
            self.cur_energy_max = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;
    use crate::resampler::{VAD_FRAME_DURATION_MS, VAD_FRAME_SAMPLES};

    fn generate_sine(frequency_hz: f32, amplitude: f32, num_samples: usize) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        let sr = NOISE_FILTER_SAMPLE_RATE_HZ as f32;
        (0..num_samples)
            .map(|idx| {
                #[allow(clippy::cast_precision_loss)]
                let t = (idx as f32) / sr;
                amplitude * (TAU * frequency_hz * t).sin()
            })
            .collect()
    }

    /// Deterministic stationary pink/low-mid broadband fan-like noise generator.
    fn generate_stationary_fan_noise(num_samples: usize, seed: u64, amplitude: f32) -> Vec<f32> {
        let mut state = seed.max(1);
        // Simple 3-pole pink/fan spectral shaping (emphasizes low-mid rumble + steady broadband hiss).
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        let mut b2 = 0.0_f32;
        let mut out = Vec::with_capacity(num_samples);

        for _ in 0..num_samples {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            #[allow(clippy::cast_precision_loss)]
            let white = ((raw >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;

            b0 = 0.997 * b0 + white * 0.029;
            b1 = 0.985 * b1 + white * 0.065;
            b2 = 0.950 * b2 + white * 0.140;
            let shaped = (b0 + b1 + b2 + white * 0.18) * amplitude;
            out.push(shaped.clamp(-0.95, 0.95));
        }
        out
    }

    /// Deterministic speech-like modulated broadband signal (`300..3400 Hz` speech band with
    /// syllable-rate amplitude modulation and brief inter-word troughs).
    fn generate_speech_like_signal(num_samples: usize, seed: u64, amplitude: f32) -> Vec<f32> {
        let mut state = seed.max(1);
        let mut lp_state = 0.0_f32;
        let mut hp_prev_in = 0.0_f32;
        let mut hp_prev_out = 0.0_f32;
        let mut out = Vec::with_capacity(num_samples);
        #[allow(clippy::cast_precision_loss)]
        let sr = NOISE_FILTER_SAMPLE_RATE_HZ as f32;

        for idx in 0..num_samples {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let raw = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            #[allow(clippy::cast_precision_loss)]
            let white = ((raw >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;

            lp_state += 0.55 * (white - lp_state);
            let hp_out = 0.90 * (hp_prev_out + lp_state - hp_prev_in);
            hp_prev_in = lp_state;
            hp_prev_out = hp_out;

            #[allow(clippy::cast_precision_loss)]
            let t = (idx as f32) / sr;
            // Speech-like syllable envelope (3.5 Hz + 7.2 Hz modulation, floor ~0.20).
            let env =
                (0.58 + 0.30 * (TAU * 3.5 * t).sin() + 0.12 * (TAU * 7.2 * t).cos()).max(0.18);
            out.push((hp_out * env * amplitude).clamp(-0.95, 0.95));
        }
        out
    }

    fn process_in_vad_frames(filter: &mut MicNoiseFilter, input: &[f32]) -> Vec<f32> {
        let mut output = Vec::with_capacity(input.len());
        for chunk in input.chunks(VAD_FRAME_SAMPLES) {
            let mut buf = chunk.to_vec();
            filter.process_samples_in_place(&mut buf);
            output.extend_from_slice(&buf);
        }
        output
    }

    #[test]
    fn root_hann_window_satisfies_exact_cola_property() {
        let win = build_root_hann_window();
        for idx in 0..NOISE_FILTER_HOP_SIZE {
            let sum_sq = win[idx] * win[idx]
                + win[idx + NOISE_FILTER_HOP_SIZE] * win[idx + NOISE_FILTER_HOP_SIZE];
            assert!(
                (sum_sq - 1.0).abs() < 1e-6,
                "COLA violated at idx={idx}: sum_sq={sum_sq}"
            );
        }
    }

    #[test]
    fn attenuates_dc_offset_and_low_frequency_40hz_and_60hz_rumble() {
        // 1. Pure DC offset settles to near-zero.
        let mut dc_filter = MicNoiseFilter::new();
        let dc_input = vec![0.4_f32; VAD_FRAME_SAMPLES * 20]; // 640 ms
        let dc_output = process_in_vad_frames(&mut dc_filter, &dc_input);
        let tail_start = VAD_FRAME_SAMPLES * 6;
        let dc_in_db = compute_rms_dbfs(&dc_input[tail_start..]);
        let dc_out_db = compute_rms_dbfs(&dc_output[tail_start..]);
        assert!(
            dc_in_db - dc_out_db >= 45.0,
            "expected near-zero DC after HPF; in={dc_in_db:.2} dBFS, out={dc_out_db:.2} dBFS"
        );

        // 2. 40 Hz rumble: Stage-1 85 Hz Butterworth HPF alone must attenuate >= 10 dB immediately
        //    (measured during the first 384 ms before Stage 2 even finishes its first sub-window).
        let mut f40 = MicNoiseFilter::new();
        let rumble_40 = generate_sine(40.0, 0.5, VAD_FRAME_SAMPLES * 12); // 384 ms
        let out_40 = process_in_vad_frames(&mut f40, &rumble_40);
        let in_40_db = compute_rms_dbfs(&rumble_40[VAD_FRAME_SAMPLES * 4..]);
        let out_40_db = compute_rms_dbfs(&out_40[VAD_FRAME_SAMPLES * 4..]);
        let atten_40_db = in_40_db - out_40_db;
        assert!(
            atten_40_db >= 10.0,
            "expected >= 10 dB immediate attenuation at 40 Hz; in={in_40_db:.2}, out={out_40_db:.2}, atten={atten_40_db:.2} dB"
        );

        // 3. 60 Hz mains hum: strong attenuation from HPF + stationary spectral suppressor.
        let mut f60 = MicNoiseFilter::new();
        let hum_60 = generate_sine(60.0, 0.5, VAD_FRAME_SAMPLES * 80); // 2.56 s
        let out_60 = process_in_vad_frames(&mut f60, &hum_60);
        let steady = VAD_FRAME_SAMPLES * 50;
        let in_60_db = compute_rms_dbfs(&hum_60[steady..]);
        let out_60_db = compute_rms_dbfs(&out_60[steady..]);
        let atten_60_db = in_60_db - out_60_db;
        assert!(
            atten_60_db >= 18.0,
            "expected strong steady-state attenuation at 60 Hz; in={in_60_db:.2}, out={out_60_db:.2}, atten={atten_60_db:.2} dB"
        );
    }

    #[test]
    fn suppresses_continuous_stationary_broadband_fan_noise_by_at_least_12_db() {
        let mut filter = MicNoiseFilter::new();
        // 2.56 s (80 frames) of continuous stationary pink/low-mid broadband fan noise.
        let total_samples = VAD_FRAME_SAMPLES * 80;
        let fan_noise = generate_stationary_fan_noise(total_samples, 0xFA00_0029, 0.35);
        let filtered = process_in_vad_frames(&mut filter, &fan_noise);

        // Measure steady-state attenuation over the final 1.0 s (after ~1.5 s adaptation).
        let steady_start = VAD_FRAME_SAMPLES * 48;
        let raw_db = compute_rms_dbfs(&fan_noise[steady_start..]);
        let post_db = compute_rms_dbfs(&filtered[steady_start..]);
        let attenuation_db = raw_db - post_db;

        assert!(
            attenuation_db >= 12.0,
            "expected >= 12 dB steady-state fan attenuation; raw={raw_db:.2} dBFS, post={post_db:.2} dBFS, atten={attenuation_db:.2} dB"
        );
    }

    #[test]
    fn preserves_immediate_frame_zero_speech_and_improves_snr_in_adapted_fan_noise() {
        // 1. Speech starting immediately on frame 0 must suffer <= 3.5 dB loss across 2.0 s.
        let mut clean_filter = MicNoiseFilter::new();
        let speech_frames = 64_usize; // ~2.05 s
        let speech =
            generate_speech_like_signal(speech_frames * VAD_FRAME_SAMPLES, 0x5EE0_0001, 0.55);
        let speech_out = process_in_vad_frames(&mut clean_filter, &speech);

        // Account for the 256-sample (16 ms) STFT framing delay when measuring energy preservation.
        let raw_speech_db = compute_rms_dbfs(&speech[..speech.len() - NOISE_FILTER_HOP_SIZE]);
        let post_speech_db = compute_rms_dbfs(&speech_out[NOISE_FILTER_HOP_SIZE..]);
        let speech_loss_db = raw_speech_db - post_speech_db;
        assert!(
            speech_loss_db <= 3.5,
            "immediate speech must be preserved within <= 3.5 dB; raw={raw_speech_db:.2} dBFS, post={post_speech_db:.2} dBFS, loss={speech_loss_db:.2} dB"
        );

        // Onset preservation: first 64 ms (2 frames) after 16 ms framing delay must not be clipped.
        let raw_onset_db =
            compute_rms_dbfs(&speech[..VAD_FRAME_SAMPLES * 2 - NOISE_FILTER_HOP_SIZE]);
        let post_onset_db =
            compute_rms_dbfs(&speech_out[NOISE_FILTER_HOP_SIZE..VAD_FRAME_SAMPLES * 2]);
        assert!(
            raw_onset_db - post_onset_db <= 2.5,
            "speech onset on frame 0 must not be clipped; raw_onset={raw_onset_db:.2} dBFS, post_onset={post_onset_db:.2} dBFS"
        );

        // 2. Speech mixed into steady fan noise after 1.6 s of fan adaptation improves SNR
        //    meaningfully without clipping speech onset.
        let mut noisy_filter = MicNoiseFilter::new();
        let fan_only_frames = 50_usize; // 1.6 s fan-only adaptation
        let burst_frames = 40_usize; // 1.28 s speech + fan
        let total_frames = fan_only_frames + burst_frames;
        let total_samples = total_frames * VAD_FRAME_SAMPLES;

        let fan = generate_stationary_fan_noise(total_samples, 0xFA00_BEEF, 0.20);
        let burst_start = fan_only_frames * VAD_FRAME_SAMPLES;
        let burst_speech =
            generate_speech_like_signal(burst_frames * VAD_FRAME_SAMPLES, 0xCAFE_0029, 0.55);

        let mut mixed = fan.clone();
        for (idx, &s) in burst_speech.iter().enumerate() {
            mixed[burst_start + idx] = (mixed[burst_start + idx] + s).clamp(-0.98, 0.98);
        }

        let cleaned = process_in_vad_frames(&mut noisy_filter, &mixed);

        // Fan-only window right before speech (1.0 s..1.55 s).
        let noise_win_start = VAD_FRAME_SAMPLES * 32;
        let noise_win_end = burst_start;
        let raw_noise_db = compute_rms_dbfs(&mixed[noise_win_start..noise_win_end]);
        let post_noise_db = compute_rms_dbfs(&cleaned[noise_win_start..noise_win_end]);

        // Speech+fan window (skipping 16 ms framing delay).
        let speech_win_start = burst_start + NOISE_FILTER_HOP_SIZE;
        let speech_win_end = total_samples;
        let raw_mix_db =
            compute_rms_dbfs(&mixed[burst_start..total_samples - NOISE_FILTER_HOP_SIZE]);
        let post_mix_db = compute_rms_dbfs(&cleaned[speech_win_start..speech_win_end]);

        let raw_snr_db = raw_mix_db - raw_noise_db;
        let post_snr_db = post_mix_db - post_noise_db;
        let snr_gain_db = post_snr_db - raw_snr_db;

        assert!(
            snr_gain_db >= 8.0,
            "expected >= 8 dB SNR improvement in adapted fan noise; raw_snr={raw_snr_db:.2} dB, post_snr={post_snr_db:.2} dB, gain={snr_gain_db:.2} dB"
        );

        // Verify speech onset (first 128 ms of burst) is preserved cleanly above the noise floor.
        let onset_end = speech_win_start + VAD_FRAME_SAMPLES * 4;
        let post_burst_onset_db = compute_rms_dbfs(&cleaned[speech_win_start..onset_end]);
        assert!(
            post_burst_onset_db - post_noise_db >= 12.0,
            "speech onset after fan adaptation must stand >= 12 dB above suppressed fan floor; onset={post_burst_onset_db:.2}, noise={post_noise_db:.2}"
        );
    }

    #[test]
    fn system_frames_pass_through_bit_for_bit_untouched_while_mic_updates_rms() {
        let mut filter = MicNoiseFilter::new();

        let sys_samples = vec![0.42_f32; VAD_FRAME_SAMPLES];
        let mut sys_frame = DualAudioFrame {
            source: AudioSource::System,
            samples: sys_samples.clone(),
            sample_rate_hz: NOISE_FILTER_SAMPLE_RATE_HZ,
            rms_dbfs: compute_rms_dbfs(&sys_samples),
            timestamp_ms: 128,
        };
        let sys_before = sys_frame.clone();
        filter.process_frame(&mut sys_frame);
        assert_eq!(
            sys_frame, sys_before,
            "System frames must bypass MicNoiseFilter bit-for-bit untouched"
        );

        // Feed several DC Mic frames and confirm rms_dbfs is recomputed from filtered samples.
        let mut last_rms = 0.0_f32;
        for idx in 0..8_u64 {
            let mut mic_frame = DualAudioFrame {
                source: AudioSource::Mic,
                samples: vec![0.42_f32; VAD_FRAME_SAMPLES],
                sample_rate_hz: NOISE_FILTER_SAMPLE_RATE_HZ,
                rms_dbfs: -7.5,
                timestamp_ms: idx * VAD_FRAME_DURATION_MS,
            };
            filter.process_frame(&mut mic_frame);
            assert!(
                (mic_frame.rms_dbfs - compute_rms_dbfs(&mic_frame.samples)).abs() < 1e-4,
                "post-filter Mic rms_dbfs must match filtered samples"
            );
            last_rms = mic_frame.rms_dbfs;
        }
        assert!(
            last_rms < -40.0,
            "DC Mic frames should drop well below -40 dBFS after HPF, got {last_rms:.2}"
        );
    }

    #[test]
    fn non_finite_inputs_produce_finite_clamped_outputs_and_do_not_poison_state() {
        let mut filter = MicNoiseFilter::new();

        let mut toxic = vec![0.0_f32; VAD_FRAME_SAMPLES];
        toxic[0] = f32::NAN;
        toxic[1] = f32::INFINITY;
        toxic[2] = f32::NEG_INFINITY;
        toxic[255] = f32::NAN;
        toxic[256] = 10.0; // over-range finite input should clamp safely
        toxic[511] = -10.0;

        filter.process_samples_in_place(&mut toxic);
        assert!(
            toxic
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "all output samples from toxic input must be finite and within [-1.0, 1.0]"
        );

        // Subsequent normal speech frames must process cleanly without NaN/Inf contamination.
        let speech = generate_speech_like_signal(VAD_FRAME_SAMPLES * 6, 0x1234_5678, 0.45);
        let out = process_in_vad_frames(&mut filter, &speech);
        assert!(
            out.iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "subsequent frames must remain finite after toxic input"
        );
        let rms = compute_rms_dbfs(&out[VAD_FRAME_SAMPLES..]);
        assert!(
            rms > -30.0,
            "filter must recover cleanly to pass subsequent speech, got {rms:.2} dBFS"
        );
    }

    #[test]
    fn reset_clears_biquad_overlap_add_and_learned_noise_floor_cleanly() {
        let mut filter = MicNoiseFilter::new();

        // Adapt onto loud stationary fan noise for 2.0 s.
        let fan = generate_stationary_fan_noise(VAD_FRAME_SAMPLES * 64, 0xABCD_0001, 0.40);
        let _ = process_in_vad_frames(&mut filter, &fan);
        assert!(
            filter.windows_completed >= 2,
            "expected noise tracker to complete multiple sub-windows before reset"
        );
        assert!(
            filter.noise_psd.iter().any(|&p| p > 0.0),
            "expected non-zero learned noise PSD before reset"
        );

        filter.reset();

        assert_eq!(filter.windows_completed, 0);
        assert_eq!(filter.in_len, 0);
        assert_eq!(filter.hop_out_read, NOISE_FILTER_HOP_SIZE);
        assert!(filter.noise_psd.iter().all(|&p| p == 0.0));
        assert!(
            filter
                .prev_gain
                .iter()
                .all(|&g| (g - 1.0).abs() < f32::EPSILON)
        );

        // Output after reset must match a brand-new MicNoiseFilter bit-for-bit.
        let mut fresh = MicNoiseFilter::new();
        let probe = generate_speech_like_signal(VAD_FRAME_SAMPLES * 4, 0x9999_1111, 0.4);
        let mut after_reset = probe.clone();
        let mut from_fresh = probe;
        filter.process_samples_in_place(&mut after_reset);
        fresh.process_samples_in_place(&mut from_fresh);
        assert_eq!(
            after_reset, from_fresh,
            "reset() must restore MicNoiseFilter to identical initial state"
        );
    }

    #[test]
    fn handles_arbitrary_and_empty_frame_lengths_without_panicking_or_losing_energy() {
        let mut filter = MicNoiseFilter::new();
        // Empty slice must be a no-op.
        let mut empty: Vec<f32> = Vec::new();
        filter.process_samples_in_place(&mut empty);

        // Odd chunk sizes across a 1.0 s speech-like stream must produce finite output with
        // preserved speech energy.
        let speech = generate_speech_like_signal(16_000, 0x7777_8888, 0.5);
        let chunk_sizes = [1_usize, 17, 100, 255, 256, 300, 513, 777];
        let mut output = Vec::with_capacity(speech.len());
        let mut cursor = 0_usize;
        let mut step_idx = 0_usize;
        while cursor < speech.len() {
            let take = chunk_sizes[step_idx % chunk_sizes.len()].min(speech.len() - cursor);
            let mut chunk = speech[cursor..cursor + take].to_vec();
            filter.process_samples_in_place(&mut chunk);
            assert!(
                chunk
                    .iter()
                    .all(|s| s.is_finite() && (-1.0..=1.0).contains(s))
            );
            output.extend_from_slice(&chunk);
            cursor += take;
            step_idx += 1;
        }
        assert_eq!(output.len(), speech.len());

        let in_db = compute_rms_dbfs(&speech[1_024..]);
        let out_db = compute_rms_dbfs(&output[1_024..]);
        assert!(
            (in_db - out_db).abs() <= 3.5,
            "arbitrary chunk sizes must preserve speech energy; in={in_db:.2} dBFS, out={out_db:.2} dBFS"
        );
    }

    #[test]
    fn extreme_finite_sine_burst_never_latches_noise_psd_to_infinity_and_speech_recovers() {
        let mut filter = MicNoiseFilter::new();

        // Feed 20 frames (40 hops > SUB_WINDOW_HOPS = 28) of huge finite 6.2e16 sine so the
        // minimum-statistics tracker completes a sub-window and updates `noise_psd`.
        let huge_sine = generate_sine(440.0, 6.2e16_f32, VAD_FRAME_SAMPLES * 20);
        let huge_out = process_in_vad_frames(&mut filter, &huge_sine);
        assert!(
            huge_out
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "outputs from huge finite sine must remain finite and clamped to [-1.0, 1.0]"
        );
        assert!(
            filter.windows_completed >= 1,
            "expected at least one completed sub-window during huge finite burst"
        );
        assert!(
            filter.noise_psd.iter().all(|p| p.is_finite()),
            "noise_psd must never latch to +Inf on huge finite inputs"
        );

        // Follow with normal 0.3 amplitude speech-like frames (no reset) and verify the noise
        // floor decays cleanly rather than remaining pinned to the -20 dB gain floor.
        let speech = generate_speech_like_signal(VAD_FRAME_SAMPLES * 160, 0xBEEF_2929, 0.3);
        let speech_out = process_in_vad_frames(&mut filter, &speech);
        assert!(
            speech_out
                .iter()
                .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
            "recovered speech must remain finite and within [-1.0, 1.0]"
        );
        assert!(filter.noise_psd.iter().all(|p| p.is_finite()));

        let tail_start = VAD_FRAME_SAMPLES * 120;
        let raw_db = compute_rms_dbfs(&speech[tail_start..speech.len() - NOISE_FILTER_HOP_SIZE]);
        let post_db = compute_rms_dbfs(&speech_out[tail_start + NOISE_FILTER_HOP_SIZE..]);
        let loss_db = raw_db - post_db;
        assert!(
            loss_db < 10.0,
            "normal speech must recover cleanly after huge finite burst (not pinned to -20 dB); raw={raw_db:.2} dBFS, post={post_db:.2} dBFS, loss={loss_db:.2} dB"
        );

        // After a brief quiet pause, the tracked noise floor decays back to silence so subsequent
        // speech passes through at near-unity gain (<= 3.5 dB loss).
        let silence = vec![0.0_f32; VAD_FRAME_SAMPLES * 40];
        let _ = process_in_vad_frames(&mut filter, &silence);
        let post_pause_speech =
            generate_speech_like_signal(VAD_FRAME_SAMPLES * 40, 0xBEEF_2930, 0.3);
        let post_pause_out = process_in_vad_frames(&mut filter, &post_pause_speech);
        let pause_raw_db =
            compute_rms_dbfs(&post_pause_speech[..post_pause_speech.len() - NOISE_FILTER_HOP_SIZE]);
        let pause_post_db = compute_rms_dbfs(&post_pause_out[NOISE_FILTER_HOP_SIZE..]);
        let pause_loss_db = pause_raw_db - pause_post_db;
        assert!(
            pause_loss_db <= 3.5,
            "speech after quiet pause must recover to near-unity gain; raw={pause_raw_db:.2} dBFS, post={pause_post_db:.2} dBFS, loss={pause_loss_db:.2} dB"
        );
    }
}
