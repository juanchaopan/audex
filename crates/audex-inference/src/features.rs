//! Pure-Rust DSP feature extractors (`rustfft`) and model text tokenizers.
//!
//! Provides:
//! - Kaldi-compatible 80-bin log-Mel filterbanks (`extract_kaldi_fbank` / `extract_kaldi_fbank_flat`)
//!   with pre-emphasis, POVEY/Hamming/Hann windowing, cached 512-point FFT + sparse Mel filterbanks,
//!   optional `SenseVoice` LFR frame stacking, and CMVN.
//! - Whisper 30 s / 3000-frame log-Mel spectrogram extraction (`extract_whisper_log_mel`).
//! - Unified [`TextTokenizer`] supporting both `tokens.txt` / `vocab.txt` (Zipformer,
//!   `SenseVoice`, Parakeet) and Hugging Face `tokenizer.json` (Moonshine, Whisper).

use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde_json::Value;

use crate::runtime::InferenceError;

/// Standard Whisper STFT FFT window length (25 ms at 16 kHz).
pub const WHISPER_N_FFT: usize = 400;

/// Standard Whisper STFT hop length (10 ms at 16 kHz).
pub const WHISPER_HOP_LENGTH: usize = 160;

/// Standard Whisper 30-second spectrogram frame count.
pub const WHISPER_N_FRAMES: usize = 3000;

/// Standard Whisper 30-second audio sample count at 16 kHz.
pub const WHISPER_CHUNK_SAMPLES: usize = WHISPER_N_FRAMES * WHISPER_HOP_LENGTH;

const KALDI_LOG_FLOOR: f32 = 1.192_092_9e-7;
const WHISPER_LOG_FLOOR: f32 = 1e-10;
const GPT2_BYTE_TABLE_LEN: usize = 324;

/// Analysis window function used in Kaldi-compatible log-Mel filterbank extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WindowKind {
    /// Kaldi POVEY window (`hann^0.85`).
    #[default]
    Povey,
    /// Hamming window (`0.54 - 0.46 * cos(...)`, used by `SenseVoice` / `FunASR`).
    Hamming,
    /// Symmetric Hann window (`0.5 - 0.5 * cos(...)`).
    Hann,
}

/// Configuration for Kaldi-compatible log-Mel filterbank extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FbankConfig {
    /// Input audio sample rate in Hz (default `16_000`).
    pub sample_rate: u32,
    /// Number of triangular Mel filterbank bins (default `80`).
    pub num_mel_bins: usize,
    /// Analysis window length in milliseconds (default `25.0`, 400 samples at 16 kHz).
    pub frame_length_ms: f32,
    /// Frame hop/shift in milliseconds (default `10.0`, 160 samples at 16 kHz).
    pub frame_shift_ms: f32,
    /// First-order high-pass pre-emphasis coefficient (default `0.97`).
    pub preemphasis: f32,
    /// Lower Mel filterbank cutoff frequency in Hz (default `20.0`).
    pub low_freq_hz: f32,
    /// Upper Mel filterbank cutoff frequency in Hz (default `7_600.0`).
    pub high_freq_hz: f32,
    /// Analysis window function (`Povey` default; `Hamming` for `SenseVoice`).
    pub window_kind: WindowKind,
    /// Scalar multiplier applied to PCM samples before windowing (`1.0` default; `32768.0` for
    /// `SenseVoice` when `normalize_samples = 0`).
    pub sample_scale: f32,
    /// When `true`, only extracts complete frames without zero-padding short tails.
    pub snip_edges: bool,
    /// Low-frame-rate (LFR) stacking window size (`1` = disabled; `7` for `SenseVoice`).
    pub lfr_m: usize,
    /// Low-frame-rate (LFR) stacking stride (`1` = disabled; `6` for `SenseVoice`).
    pub lfr_n: usize,
}

impl Default for FbankConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            num_mel_bins: 80,
            frame_length_ms: 25.0,
            frame_shift_ms: 10.0,
            preemphasis: 0.97,
            low_freq_hz: 20.0,
            high_freq_hz: 7_600.0,
            window_kind: WindowKind::Povey,
            sample_scale: 1.0,
            snip_edges: true,
            lfr_m: 1,
            lfr_n: 1,
        }
    }
}

impl FbankConfig {
    /// Returns the `SenseVoice` 80-bin fbank configuration matching `sherpa-onnx`
    /// (`Hamming` window, `32768.0` PCM scale for `normalize_samples = 0`, `snip_edges = true`,
    /// LFR stacking `m = 7`, `n = 6` yielding 560-dimensional stacked frames).
    pub fn sense_voice() -> Self {
        Self {
            high_freq_hz: 8_000.0,
            window_kind: WindowKind::Hamming,
            sample_scale: 32_768.0,
            snip_edges: true,
            lfr_m: 7,
            lfr_n: 6,
            ..Self::default()
        }
    }
}

struct SparseMelFilter {
    start_bin: usize,
    weights: Vec<f32>,
}

impl SparseMelFilter {
    fn from_dense(dense: &[f32]) -> Self {
        let Some(first) = dense.iter().position(|&w| w > 0.0) else {
            return Self {
                start_bin: 0,
                weights: Vec::new(),
            };
        };
        let last = dense.iter().rposition(|&w| w > 0.0).unwrap_or(first);
        Self {
            start_bin: first,
            weights: dense[first..=last].to_vec(),
        }
    }

    #[inline]
    fn dot(&self, power: &[f32]) -> f32 {
        let end = (self.start_bin + self.weights.len()).min(power.len());
        if self.start_bin >= end {
            return 0.0;
        }
        self.weights
            .iter()
            .zip(power[self.start_bin..end].iter())
            .map(|(&w, &p)| w * p)
            .sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KaldiPlanKey {
    win_len: usize,
    fft_len: usize,
    num_mel_bins: usize,
    sample_rate: u32,
    low_freq_bits: u32,
    high_freq_bits: u32,
    window_kind: WindowKind,
}

struct KaldiPlan {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mel_filters: Vec<SparseMelFilter>,
}

struct WhisperPlan {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mel_filters: Vec<SparseMelFilter>,
}

fn get_or_build_kaldi_plan(key: KaldiPlanKey) -> Arc<KaldiPlan> {
    static CACHE: OnceLock<Mutex<HashMap<KaldiPlanKey, Arc<KaldiPlan>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(plan) = guard.get(&key) {
        return Arc::clone(plan);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(key.fft_len);
    let window = build_kaldi_window(key.win_len, key.window_kind);
    #[allow(clippy::cast_precision_loss)]
    let mel_filters = build_kaldi_mel_filterbank(
        key.num_mel_bins,
        key.fft_len,
        key.sample_rate as f32,
        f32::from_bits(key.low_freq_bits),
        f32::from_bits(key.high_freq_bits),
    );
    let plan = Arc::new(KaldiPlan {
        fft,
        window,
        mel_filters,
    });
    guard.insert(key, Arc::clone(&plan));
    plan
}

fn get_or_build_whisper_plan(n_mels: usize) -> Arc<WhisperPlan> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<WhisperPlan>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(plan) = guard.get(&n_mels) {
        return Arc::clone(plan);
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(WHISPER_N_FFT);
    let window = build_periodic_hann_window(WHISPER_N_FFT);
    let mel_filters = build_slaney_mel_filterbank(n_mels, WHISPER_N_FFT, 16_000.0);
    let plan = Arc::new(WhisperPlan {
        fft,
        window,
        mel_filters,
    });
    guard.insert(n_mels, Arc::clone(&plan));
    plan
}

/// Extracts Kaldi-compatible log-Mel filterbank features in a single contiguous row-major buffer
/// `(flat_data, num_frames, feat_dim)` with zero intermediate per-frame `Vec` allocations.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn extract_kaldi_fbank_flat(
    samples_16k: &[f32],
    cfg: &FbankConfig,
) -> (Vec<f32>, usize, usize) {
    if samples_16k.is_empty() || cfg.num_mel_bins == 0 || cfg.sample_rate == 0 {
        return (Vec::new(), 0, 0);
    }

    let sample_rate = cfg.sample_rate as f32;
    let win_len = ((sample_rate * cfg.frame_length_ms) / 1000.0)
        .round()
        .max(1.0) as usize;
    let hop_len = ((sample_rate * cfg.frame_shift_ms) / 1000.0)
        .round()
        .max(1.0) as usize;
    let fft_len = win_len.next_power_of_two().max(512);
    let num_fft_bins = fft_len / 2 + 1;

    let frame_count = if cfg.snip_edges {
        if samples_16k.len() < win_len {
            return (Vec::new(), 0, 0);
        }
        1 + (samples_16k.len() - win_len) / hop_len
    } else {
        samples_16k.len().div_ceil(hop_len)
    };

    let high_freq = cfg.high_freq_hz.min(sample_rate * 0.5);
    let plan = get_or_build_kaldi_plan(KaldiPlanKey {
        win_len,
        fft_len,
        num_mel_bins: cfg.num_mel_bins,
        sample_rate: cfg.sample_rate,
        low_freq_bits: cfg.low_freq_hz.to_bits(),
        high_freq_bits: high_freq.to_bits(),
        window_kind: cfg.window_kind,
    });

    let sample_scale = if cfg.sample_scale.is_finite() {
        cfg.sample_scale
    } else {
        1.0
    };

    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); plan.fft.get_inplace_scratch_len()];
    let mut power = vec![0.0_f32; num_fft_bins];
    let mut frame_buf = vec![0.0_f32; win_len];

    let mut base_flat = Vec::with_capacity(frame_count * cfg.num_mel_bins);
    for frame_idx in 0..frame_count {
        let start = frame_idx * hop_len;
        extract_sanitized_slice(samples_16k, start, sample_scale, &mut frame_buf);
        prepare_kaldi_frame(&mut frame_buf, cfg.preemphasis, &plan.window);

        for (i, slot) in fft_buf.iter_mut().enumerate() {
            let re = if i < win_len { frame_buf[i] } else { 0.0 };
            *slot = Complex::new(re, 0.0);
        }
        plan.fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (bin, p) in power.iter_mut().enumerate() {
            let c = fft_buf[bin];
            *p = c.re.mul_add(c.re, c.im * c.im);
        }

        for filter in &plan.mel_filters {
            let energy = filter.dot(&power);
            base_flat.push(energy.max(KALDI_LOG_FLOOR).ln());
        }
    }

    if cfg.lfr_m > 1 {
        apply_lfr_flat(
            &base_flat,
            frame_count,
            cfg.num_mel_bins,
            cfg.lfr_m,
            cfg.lfr_n.max(1),
        )
    } else {
        (base_flat, frame_count, cfg.num_mel_bins)
    }
}

/// Extracts Kaldi-compatible log-Mel filterbank frames from 16 kHz mono PCM samples.
///
/// Each returned inner vector has length `cfg.num_mel_bins * cfg.lfr_m.max(1)`.
pub fn extract_kaldi_fbank(samples_16k: &[f32], cfg: &FbankConfig) -> Vec<Vec<f32>> {
    let (flat, num_frames, feat_dim) = extract_kaldi_fbank_flat(samples_16k, cfg);
    if num_frames == 0 || feat_dim == 0 {
        return Vec::new();
    }
    flat.chunks_exact(feat_dim).map(<[f32]>::to_vec).collect()
}

/// Applies per-dimension Cepstral Mean and Variance Normalization in place on a flat
/// `[num_frames, feat_dim]` buffer: `x[d] = (x[d] + neg_mean[d]) * inv_stddev[d]`.
pub fn apply_cmvn_flat(flat: &mut [f32], feat_dim: usize, neg_mean: &[f32], inv_stddev: &[f32]) {
    if feat_dim == 0 {
        return;
    }
    let dims = feat_dim.min(neg_mean.len()).min(inv_stddev.len());
    for frame in flat.chunks_exact_mut(feat_dim) {
        for (val, (&mean_shift, &scale)) in frame
            .iter_mut()
            .zip(neg_mean.iter().zip(inv_stddev.iter()))
            .take(dims)
        {
            *val = (*val + mean_shift) * scale;
        }
    }
}

/// Applies per-dimension Cepstral Mean and Variance Normalization in place:
/// `x[d] = (x[d] + neg_mean[d]) * inv_stddev[d]`.
pub fn apply_cmvn(frames: &mut [Vec<f32>], neg_mean: &[f32], inv_stddev: &[f32]) {
    let dims = neg_mean.len().min(inv_stddev.len());
    for frame in frames {
        for (val, (&mean_shift, &scale)) in frame
            .iter_mut()
            .zip(neg_mean.iter().zip(inv_stddev.iter()))
            .take(dims)
        {
            *val = (*val + mean_shift) * scale;
        }
    }
}

/// Extracts a Whisper-compatible 30-second log-Mel spectrogram in flat row-major layout
/// `[1, n_mels, 3000]` (length `n_mels * 3000`).
pub fn extract_whisper_log_mel(samples_16k: &[f32], n_mels: usize) -> Vec<f32> {
    if n_mels == 0 {
        return Vec::new();
    }

    let pad = WHISPER_N_FFT / 2;
    let mut reflected = vec![0.0_f32; WHISPER_CHUNK_SAMPLES + 2 * pad];
    let copy_len = samples_16k.len().min(WHISPER_CHUNK_SAMPLES);
    for (dst, &src) in reflected[pad..pad + copy_len]
        .iter_mut()
        .zip(samples_16k.iter())
    {
        *dst = if src.is_finite() { src } else { 0.0 };
    }
    // In-place reflect padding at left and right edges without a second 1.92 MB buffer.
    for i in 0..pad {
        let src_offset = (pad - i).min(WHISPER_CHUNK_SAMPLES - 1);
        reflected[i] = reflected[pad + src_offset];
    }
    let right_start = pad + WHISPER_CHUNK_SAMPLES;
    for i in 0..pad {
        let src_offset = WHISPER_CHUNK_SAMPLES.saturating_sub(2 + i);
        reflected[right_start + i] = reflected[pad + src_offset];
    }

    let plan = get_or_build_whisper_plan(n_mels);
    let num_fft_bins = WHISPER_N_FFT / 2 + 1;
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); WHISPER_N_FFT];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); plan.fft.get_inplace_scratch_len()];
    let mut magnitudes = vec![0.0_f32; num_fft_bins];

    let mut log_mel = vec![0.0_f32; n_mels * WHISPER_N_FRAMES];
    let mut max_val = f32::NEG_INFINITY;

    for frame_idx in 0..WHISPER_N_FRAMES {
        let start = frame_idx * WHISPER_HOP_LENGTH;
        for i in 0..WHISPER_N_FFT {
            fft_buf[i] = Complex::new(reflected[start + i] * plan.window[i], 0.0);
        }
        plan.fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (bin, mag) in magnitudes.iter_mut().enumerate() {
            let c = fft_buf[bin];
            *mag = c.re.mul_add(c.re, c.im * c.im);
        }

        for (mel_idx, filter) in plan.mel_filters.iter().enumerate() {
            let energy = filter.dot(&magnitudes);
            let val = energy.max(WHISPER_LOG_FLOOR).log10();
            if val > max_val {
                max_val = val;
            }
            log_mel[mel_idx * WHISPER_N_FRAMES + frame_idx] = val;
        }
    }

    let min_val = max_val - 8.0;
    for val in &mut log_mel {
        *val = (val.max(min_val) + 4.0) * 0.25;
    }

    log_mel
}

fn extract_sanitized_slice(samples: &[f32], start: usize, scale: f32, out: &mut [f32]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let raw = samples.get(start + i).copied().unwrap_or(0.0);
        *slot = if raw.is_finite() { raw * scale } else { 0.0 };
    }
}

#[allow(clippy::cast_precision_loss)]
fn prepare_kaldi_frame(frame: &mut [f32], preemphasis: f32, window: &[f32]) {
    let mean = frame.iter().copied().sum::<f32>() / frame.len().max(1) as f32;
    for sample in frame.iter_mut() {
        *sample -= mean;
    }

    if preemphasis > 0.0 {
        for i in (1..frame.len()).rev() {
            frame[i] -= preemphasis * frame[i - 1];
        }
        if let Some(first) = frame.first_mut() {
            *first *= 1.0 - preemphasis;
        }
    }

    for (sample, &w) in frame.iter_mut().zip(window.iter()) {
        *sample *= w;
    }
}

#[allow(clippy::cast_precision_loss)]
fn build_kaldi_window(len: usize, kind: WindowKind) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f32;
    (0..len)
        .map(|i| {
            let cos_val = (2.0 * PI * i as f32 / denom).cos();
            match kind {
                WindowKind::Povey => (0.5 - 0.5 * cos_val).max(0.0).powf(0.85),
                WindowKind::Hamming => 0.54 - 0.46 * cos_val,
                WindowKind::Hann => 0.5 - 0.5 * cos_val,
            }
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
fn build_periodic_hann_window(len: usize) -> Vec<f32> {
    let denom = len.max(1) as f32;
    (0..len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / denom).cos()))
        .collect()
}

fn hz_to_kaldi_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

#[allow(clippy::cast_precision_loss)]
fn build_kaldi_mel_filterbank(
    num_mel_bins: usize,
    fft_len: usize,
    sample_rate: f32,
    low_freq_hz: f32,
    high_freq_hz: f32,
) -> Vec<SparseMelFilter> {
    let num_fft_bins = fft_len / 2 + 1;
    let low_mel = hz_to_kaldi_mel(low_freq_hz.max(0.0));
    let high_mel = hz_to_kaldi_mel(high_freq_hz.max(low_freq_hz + 1.0));
    let mel_step = (high_mel - low_mel) / (num_mel_bins + 1) as f32;
    let fft_bin_width = sample_rate / fft_len as f32;

    let mut dense = vec![0.0_f32; num_fft_bins];
    let mut filters = Vec::with_capacity(num_mel_bins);
    for bin_idx in 0..num_mel_bins {
        dense.fill(0.0);
        let left_mel = low_mel + mel_step * bin_idx as f32;
        let center_mel = low_mel + mel_step * (bin_idx + 1) as f32;
        let right_mel = low_mel + mel_step * (bin_idx + 2) as f32;

        for (fft_bin, weight) in dense.iter_mut().enumerate() {
            let mel = hz_to_kaldi_mel(fft_bin as f32 * fft_bin_width);
            if mel > left_mel && mel < right_mel {
                let slope = if mel <= center_mel {
                    (mel - left_mel) / (center_mel - left_mel)
                } else {
                    (right_mel - mel) / (right_mel - center_mel)
                };
                *weight = slope.max(0.0);
            }
        }
        filters.push(SparseMelFilter::from_dense(&dense));
    }
    filters
}

fn hz_to_slaney_mel(hz: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4_f32).ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        hz / f_sp
    }
}

fn slaney_mel_to_hz(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4_f32).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

#[allow(clippy::cast_precision_loss)]
fn build_slaney_mel_filterbank(
    n_mels: usize,
    n_fft: usize,
    sample_rate: f32,
) -> Vec<SparseMelFilter> {
    let num_fft_bins = n_fft / 2 + 1;
    let min_mel = hz_to_slaney_mel(0.0);
    let max_mel = hz_to_slaney_mel(sample_rate * 0.5);

    let mel_pts: Vec<f32> = (0..=(n_mels + 1))
        .map(|i| {
            let frac = i as f32 / (n_mels + 1) as f32;
            slaney_mel_to_hz(min_mel + frac * (max_mel - min_mel))
        })
        .collect();

    let fft_freqs: Vec<f32> = (0..num_fft_bins)
        .map(|i| i as f32 * (sample_rate * 0.5) / (num_fft_bins - 1) as f32)
        .collect();

    let mut dense = vec![0.0_f32; num_fft_bins];
    let mut filters = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        dense.fill(0.0);
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left).max(1e-6);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-6);
            dense[k] = lower.min(upper).max(0.0) * enorm;
        }
        filters.push(SparseMelFilter::from_dense(&dense));
    }
    filters
}

/// Zero-clone flat LFR frame stacking with boundary clamping on left and right edges.
fn apply_lfr_flat(
    base_flat: &[f32],
    num_frames: usize,
    feat_dim: usize,
    lfr_m: usize,
    lfr_n: usize,
) -> (Vec<f32>, usize, usize) {
    if num_frames == 0 || feat_dim == 0 {
        return (Vec::new(), 0, 0);
    }
    let pad_left = (lfr_m - 1) / 2;
    let out_frames = num_frames.div_ceil(lfr_n);
    let out_dim = feat_dim * lfr_m;
    let mut stacked = Vec::with_capacity(out_frames * out_dim);

    for i in 0..out_frames {
        let base = i * lfr_n;
        for offset in 0..lfr_m {
            let src_idx = (base + offset).saturating_sub(pad_left).min(num_frames - 1);
            let start = src_idx * feat_dim;
            stacked.extend_from_slice(&base_flat[start..start + feat_dim]);
        }
    }

    (stacked, out_frames, out_dim)
}

/// Unified text tokenizer supporting both Sherpa/Kaldi `tokens.txt` (`vocab.txt`)
/// and Hugging Face `tokenizer.json` vocabularies.
#[derive(Debug, Clone)]
pub struct TextTokenizer {
    id_to_piece: HashMap<i64, String>,
    piece_to_id: HashMap<String, i64>,
    special_ids: HashSet<i64>,
    byte_level_bpe: bool,
}

impl TextTokenizer {
    /// Loads either a `.json` Hugging Face tokenizer or a plain-text `tokens.txt` / `vocab.txt`.
    pub fn from_file(path: &Path) -> Result<Self, InferenceError> {
        let is_json = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        if is_json {
            Self::from_hf_tokenizer_json(path)
        } else {
            Self::from_tokens_txt(path)
        }
    }

    /// Loads a Sherpa / Zipformer / `SenseVoice` / Parakeet `tokens.txt` or `vocab.txt` file.
    pub fn from_tokens_txt(path: &Path) -> Result<Self, InferenceError> {
        let raw = fs::read_to_string(path).map_err(|source| InferenceError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_tokens_str(&raw).map_err(|reason| InferenceError::Tokenizer {
            path: path.to_path_buf(),
            reason,
        })
    }

    /// Parses a `tokens.txt` / `vocab.txt` string (`<piece> <id>` per line), stripping any UTF-8 BOM.
    pub fn from_tokens_str(contents: &str) -> Result<Self, String> {
        let mut id_to_piece = HashMap::new();
        let mut piece_to_id = HashMap::new();
        let mut special_ids = HashSet::new();

        let cleaned = contents.strip_prefix('\u{FEFF}').unwrap_or(contents);
        for (line_no, raw_line) in cleaned.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let Some((piece, id_str)) = split_token_line(line) else {
                return Err(format!(
                    "malformed tokens.txt entry at line {}",
                    line_no + 1
                ));
            };
            let id: i64 = id_str.parse().map_err(|err| {
                format!("invalid token id '{id_str}' at line {}: {err}", line_no + 1)
            })?;
            if is_special_piece(piece) {
                special_ids.insert(id);
            }
            piece_to_id.entry(piece.to_owned()).or_insert(id);
            id_to_piece.insert(id, piece.to_owned());
        }

        if id_to_piece.is_empty() {
            return Err("token table is empty".to_owned());
        }

        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
            byte_level_bpe: false,
        })
    }

    /// Loads a Hugging Face `tokenizer.json` file (used by Moonshine and Whisper).
    pub fn from_hf_tokenizer_json(path: &Path) -> Result<Self, InferenceError> {
        let raw = fs::read_to_string(path).map_err(|source| InferenceError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_hf_json_str(&raw).map_err(|reason| InferenceError::Tokenizer {
            path: path.to_path_buf(),
            reason,
        })
    }

    /// Parses a Hugging Face `tokenizer.json` document from a JSON string.
    pub fn from_hf_json_str(contents: &str) -> Result<Self, String> {
        let cleaned = contents.strip_prefix('\u{FEFF}').unwrap_or(contents);
        let root: Value = serde_json::from_str(cleaned)
            .map_err(|err| format!("invalid tokenizer JSON: {err}"))?;

        let mut id_to_piece = HashMap::new();
        let mut piece_to_id = HashMap::new();
        let mut special_ids = HashSet::new();

        if let Some(vocab) = root.pointer("/model/vocab") {
            match vocab {
                Value::Object(map) => {
                    for (piece, id_val) in map {
                        if let Some(id) = id_val.as_i64() {
                            if is_special_piece(piece) {
                                special_ids.insert(id);
                            }
                            piece_to_id.entry(piece.clone()).or_insert(id);
                            id_to_piece.insert(id, piece.clone());
                        }
                    }
                }
                Value::Array(items) => {
                    for (idx, item) in items.iter().enumerate() {
                        if let Some(piece) = item.get(0).and_then(Value::as_str) {
                            let id = i64::try_from(idx).unwrap_or(i64::MAX);
                            if is_special_piece(piece) {
                                special_ids.insert(id);
                            }
                            piece_to_id.entry(piece.to_owned()).or_insert(id);
                            id_to_piece.insert(id, piece.to_owned());
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                let Some(id) = entry.get("id").and_then(Value::as_i64) else {
                    continue;
                };
                let Some(content) = entry.get("content").and_then(Value::as_str) else {
                    continue;
                };
                let special = entry
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| is_special_piece(content));
                if special {
                    special_ids.insert(id);
                }
                piece_to_id.entry(content.to_owned()).or_insert(id);
                id_to_piece.insert(id, content.to_owned());
            }
        }

        if id_to_piece.is_empty() {
            return Err("tokenizer.json contained no vocabulary entries".to_owned());
        }

        let byte_level_bpe = detect_byte_level_bpe(&root, &id_to_piece);

        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
            byte_level_bpe,
        })
    }

    /// Looks up the numeric token ID for an exact vocabulary piece.
    pub fn token_id(&self, piece: &str) -> Option<i64> {
        self.piece_to_id.get(piece).copied()
    }

    /// Looks up the raw vocabulary piece for a numeric token ID.
    pub fn token_piece(&self, id: i64) -> Option<&str> {
        self.id_to_piece.get(&id).map(String::as_str)
    }

    /// Returns `true` when `id` is a special/control token (registered in `special_ids` or
    /// matching a special token piece such as `<|...|>` or `<blk>`).
    pub fn is_special_id(&self, id: i64) -> bool {
        self.special_ids.contains(&id)
            || self
                .id_to_piece
                .get(&id)
                .is_some_and(|piece| is_special_piece(piece))
    }

    /// Returns the number of vocabulary entries loaded.
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Lists sorted Whisper language token IDs in `(sot_id + 1)..stop_id` whose vocabulary piece
    /// uses the `<|...|>` format with 2–3 ASCII alphabetic letters (matching Whisper's 99+
    /// language tokens `<|en|>`..`<|su|>` without hardcoding them).
    pub fn whisper_language_token_ids(&self, sot_id: i64, stop_id: i64) -> Vec<i64> {
        let start_id = sot_id.saturating_add(1);
        if start_id >= stop_id {
            return Vec::new();
        }
        let mut ids: Vec<i64> = self
            .id_to_piece
            .iter()
            .filter_map(|(&id, piece)| {
                if id >= start_id && id < stop_id && is_whisper_language_piece(piece) {
                    Some(id)
                } else {
                    None
                }
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Decodes a sequence of token IDs into normalized UTF-8 text, filtering special tokens
    /// and normalizing `SentencePiece` `▁` / `<0xXX>` byte-fallback tokens or GPT-2 byte-level BPE.
    pub fn decode_ids(&self, ids: &[i64]) -> String {
        if self.byte_level_bpe {
            let mut raw = String::new();
            for &id in ids {
                if self.special_ids.contains(&id) {
                    continue;
                }
                let Some(piece) = self.id_to_piece.get(&id) else {
                    continue;
                };
                if is_special_piece(piece) {
                    continue;
                }
                raw.push_str(piece);
            }
            return normalize_whitespace(&decode_gpt2_byte_level(&raw));
        }

        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(&id) else {
                continue;
            };
            if is_special_piece(piece) {
                continue;
            }
            if let Some(byte) = parse_sentencepiece_byte_token(piece) {
                byte_buf.push(byte);
            } else {
                flush_bytes(&mut byte_buf, &mut out);
                for ch in piece.chars() {
                    if ch == '\u{2581}' {
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        normalize_whitespace(&out)
    }
}

fn parse_sentencepiece_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn split_token_line(line: &str) -> Option<(&str, &str)> {
    let trimmed_end = line.trim_end();
    let split_idx = trimmed_end.rfind(|c: char| c.is_ascii_whitespace())?;
    let piece = &trimmed_end[..split_idx];
    let id_str = trimmed_end[split_idx..].trim();
    if id_str.is_empty() {
        return None;
    }
    Some((piece, id_str))
}

fn is_whisper_language_piece(piece: &str) -> bool {
    let Some(inner) = piece.strip_prefix("<|").and_then(|s| s.strip_suffix("|>")) else {
        return false;
    };
    (2..=3).contains(&inner.len()) && inner.bytes().all(|b| b.is_ascii_alphabetic())
}

fn is_special_piece(piece: &str) -> bool {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return false;
    }
    (trimmed.starts_with("<|") && trimmed.ends_with("|>"))
        || matches!(
            trimmed,
            "<blk>"
                | "<blank>"
                | "<unk>"
                | "<s>"
                | "</s>"
                | "<pad>"
                | "<sos/eos>"
                | "<eps>"
                | "[BLANK]"
                | "[UNK]"
                | "[PAD]"
        )
}

fn node_contains_type(node: &Value, target: &str) -> bool {
    if node
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case(target))
    {
        return true;
    }
    for key in ["decoders", "pretokenizers"] {
        if let Some(items) = node.get(key).and_then(Value::as_array)
            && items.iter().any(|child| node_contains_type(child, target))
        {
            return true;
        }
    }
    false
}

fn detect_byte_level_bpe(root: &Value, id_to_piece: &HashMap<i64, String>) -> bool {
    if let Some(decoder) = root.get("decoder") {
        if node_contains_type(decoder, "ByteLevel") {
            return true;
        }
        if node_contains_type(decoder, "Metaspace") || node_contains_type(decoder, "ByteFallback") {
            return false;
        }
    }
    if let Some(pre) = root.get("pre_tokenizer") {
        if node_contains_type(pre, "ByteLevel") {
            return true;
        }
        if node_contains_type(pre, "Metaspace") {
            return false;
        }
    }
    let has_gpt2_space = id_to_piece.values().any(|p| p.contains('\u{0120}'));
    let has_sp_space = id_to_piece.values().any(|p| p.contains('\u{2581}'));
    has_gpt2_space && !has_sp_space
}

fn decode_gpt2_byte_level(input: &str) -> String {
    let table = gpt2_unicode_to_byte_table();
    let mut bytes = Vec::with_capacity(input.len());
    let mut out = String::with_capacity(input.len());

    let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
        if !buf.is_empty() {
            dst.push_str(&String::from_utf8_lossy(buf));
            buf.clear();
        }
    };

    for ch in input.chars() {
        let code = ch as usize;
        if let Some(Some(b)) = table.get(code) {
            bytes.push(*b);
        } else {
            flush_bytes(&mut bytes, &mut out);
            if ch == '\u{2581}' {
                out.push(' ');
            } else {
                out.push(ch);
            }
        }
    }
    flush_bytes(&mut bytes, &mut out);
    out
}

fn gpt2_unicode_to_byte_table() -> &'static [Option<u8>; GPT2_BYTE_TABLE_LEN] {
    static TABLE: OnceLock<[Option<u8>; GPT2_BYTE_TABLE_LEN]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut direct_flags = [false; 256];
        let mut table = [None; GPT2_BYTE_TABLE_LEN];

        for b in (b'!'..=b'~')
            .chain(0xA1_u8..=0xAC_u8)
            .chain(0xAE_u8..=0xFF_u8)
        {
            direct_flags[usize::from(b)] = true;
            table[usize::from(b)] = Some(b);
        }

        let mut extra = 0_usize;
        for b in 0_u8..=u8::MAX {
            if !direct_flags[usize::from(b)] {
                table[256 + extra] = Some(b);
                extra += 1;
            }
        }
        table
    })
}

fn normalize_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Returns the index of the maximum finite element in `values` (`0` when empty).
pub(crate) fn argmax_f32(values: &[f32]) -> usize {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, amplitude: f32, samples: usize) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                amplitude * (2.0 * PI * freq_hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn kaldi_fbank_produces_expected_shape_finite_values_and_energy_sensitivity() {
        let cfg = FbankConfig::default();
        let silence = vec![0.0_f32; 16_000];
        let tone = sine_wave(440.0, 0.4, 16_000);

        let silent_feats = extract_kaldi_fbank(&silence, &cfg);
        let tone_feats = extract_kaldi_fbank(&tone, &cfg);

        assert_eq!(silent_feats.len(), 98);
        assert_eq!(tone_feats.len(), 98);
        for frame in &tone_feats {
            assert_eq!(frame.len(), 80);
            assert!(frame.iter().all(|v| v.is_finite()));
        }

        let silent_mean: f32 = silent_feats.iter().flatten().copied().sum::<f32>() / (98.0 * 80.0);
        let tone_mean: f32 = tone_feats.iter().flatten().copied().sum::<f32>() / (98.0 * 80.0);
        let silent_peak = silent_feats
            .iter()
            .flatten()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let tone_peak = tone_feats
            .iter()
            .flatten()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            tone_mean > silent_mean + 2.0 && tone_peak > silent_peak + 15.0,
            "expected higher log-Mel energy for tone (mean={tone_mean}, peak={tone_peak}) vs silence (mean={silent_mean}, peak={silent_peak})"
        );
    }

    #[test]
    fn sense_voice_fbank_uses_hamming_32768_scale_snip_edges_and_lfr_560() {
        let cfg = FbankConfig::sense_voice();
        assert_eq!(cfg.window_kind, WindowKind::Hamming);
        assert!((cfg.sample_scale - 32_768.0).abs() < f32::EPSILON);
        assert!(cfg.snip_edges);

        let audio = sine_wave(600.0, 0.25, 16_000);
        let (flat, num_frames, feat_dim) = extract_kaldi_fbank_flat(&audio, &cfg);
        // 98 base frames (snip_edges = true) with stride 6 -> 17 LFR frames of 80 * 7 = 560 dims.
        assert_eq!(num_frames, 17);
        assert_eq!(feat_dim, 560);
        assert_eq!(flat.len(), 17 * 560);
        assert!(flat.iter().all(|v| v.is_finite()));

        // Scaling by 32768 increases power by 32768^2 -> ln(power) shifts by ~2 * ln(32768) ~= 20.79.
        let unscaled_cfg = FbankConfig {
            sample_scale: 1.0,
            ..cfg
        };
        let (unscaled_flat, _, _) = extract_kaldi_fbank_flat(&audio, &unscaled_cfg);
        let scaled_max = flat.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let unscaled_max = unscaled_flat
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (scaled_max - unscaled_max - 2.0 * 32_768.0_f32.ln()).abs() < 0.25,
            "expected ~20.79 log-energy delta from 32768x scale, got {}",
            scaled_max - unscaled_max
        );

        let mut nested = extract_kaldi_fbank(&audio, &cfg);
        let neg_mean = vec![-1.0_f32; 560];
        let inv_std = vec![0.5_f32; 560];
        let mut flat_cmvn = flat;
        apply_cmvn_flat(&mut flat_cmvn, feat_dim, &neg_mean, &inv_std);
        apply_cmvn(&mut nested, &neg_mean, &inv_std);
        let nested_flat: Vec<f32> = nested.into_iter().flatten().collect();
        assert_eq!(flat_cmvn, nested_flat);
    }

    #[test]
    fn fbank_and_whisper_log_mel_sanitize_non_finite_samples() {
        let mut dirty = sine_wave(440.0, 0.2, 16_000);
        dirty[0] = f32::NAN;
        dirty[123] = f32::INFINITY;
        dirty[9_999] = f32::NEG_INFINITY;

        let (flat, frames, dim) = extract_kaldi_fbank_flat(&dirty, &FbankConfig::default());
        assert_eq!(frames, 98);
        assert_eq!(dim, 80);
        assert!(flat.iter().all(|v| v.is_finite()));

        let mel = extract_whisper_log_mel(&dirty, 80);
        assert_eq!(mel.len(), 80 * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn whisper_log_mel_has_exact_shape_and_spec_normalization() {
        let tone = sine_wave(1_000.0, 0.3, 16_000);
        let mel = extract_whisper_log_mel(&tone, 80);
        assert_eq!(mel.len(), 80 * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));

        let max_v = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = mel.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(
            (max_v - min_v) <= 2.001,
            "expected normalized spread <= 2.0, got min={min_v}, max={max_v}"
        );
        assert!(max_v > min_v + 0.5);
    }

    #[test]
    fn tokenizer_strips_bom_and_decodes_sentencepiece_byte_fallback_and_cjk() {
        let raw = "\u{FEFF}<blk> 0
<sos/eos> 1
▁Hello 2
▁world 3
你 4
好 5
<|en|> 6
<0xE4> 7
<0xBD> 8
<0xA0> 9
";
        let tok = TextTokenizer::from_tokens_str(raw).expect("parse tokens.txt with BOM");
        assert_eq!(tok.vocab_size(), 10);
        assert_eq!(tok.token_id("<blk>"), Some(0));
        assert_eq!(tok.token_id("▁Hello"), Some(2));
        assert_eq!(tok.decode_ids(&[0, 6, 2, 3, 1]), "Hello world");
        assert_eq!(tok.decode_ids(&[2, 4, 5]), "Hello你好");
        // UTF-8 byte-fallback sequence <0xE4><0xBD><0xA0> decodes to "你".
        assert_eq!(tok.decode_ids(&[2, 7, 8, 9]), "Hello你");
    }

    #[test]
    fn tokenizer_detects_sequence_byte_level_without_misclassifying_sentencepiece() {
        let table = gpt2_unicode_to_byte_table();
        let mut byte_to_char = HashMap::new();
        for (code, slot) in table.iter().enumerate() {
            if let Some(b) = *slot {
                byte_to_char.insert(b, char::from_u32(u32::try_from(code).unwrap()).unwrap());
            }
        }
        let encoded_cjk: String = "你好".as_bytes().iter().map(|b| byte_to_char[b]).collect();

        let byte_level_seq = serde_json::json!({
            "model": {
                "vocab": {
                    "<|startoftranscript|>": 50258,
                    "Hello": 10,
                    "ĠAudex": 11,
                    "Ġ": 12,
                    encoded_cjk: 13
                }
            },
            "added_tokens": [
                { "id": 50258, "content": "<|startoftranscript|>", "special": true },
                { "id": 50257, "content": "<|endoftext|>", "special": true }
            ],
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "ByteLevel" }
                ]
            }
        })
        .to_string();

        let bpe_tok =
            TextTokenizer::from_hf_json_str(&byte_level_seq).expect("parse Sequence ByteLevel");
        assert_eq!(
            bpe_tok.decode_ids(&[50258, 10, 11, 12, 13, 50257]),
            "Hello Audex 你好"
        );

        let sp_seq = serde_json::json!({
            "model": {
                "vocab": {
                    "▁Hello": 1,
                    "▁world": 2,
                    "<0xE4>": 3,
                    "<0xBD>": 4,
                    "<0xA0>": 5
                }
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
                    { "type": "ByteFallback" },
                    { "type": "Metaspace" }
                ]
            }
        })
        .to_string();
        let sp_tok =
            TextTokenizer::from_hf_json_str(&sp_seq).expect("parse SentencePiece Sequence");
        assert!(!sp_tok.byte_level_bpe);
        assert_eq!(sp_tok.decode_ids(&[1, 2, 3, 4, 5]), "Hello world你");
    }

    #[test]
    fn whisper_language_token_ids_collects_iso_language_tokens_and_excludes_control_tokens() {
        let json = serde_json::json!({
            "model": {
                "vocab": {
                    "<|endoftext|>": 50257,
                    "<|startoftranscript|>": 50258,
                    "<|en|>": 50259,
                    "<|zh|>": 50260,
                    "<|fr|>": 50265,
                    "<|ja|>": 50266,
                    "<|yue|>": 50357,
                    "<|translate|>": 50358,
                    "<|transcribe|>": 50359,
                    "<|nospeech|>": 50362,
                    "<|notimestamps|>": 50363,
                    "<|0.00|>": 50364,
                    "<|a|>": 50270,
                    "<|toolong|>": 50271,
                    "<|12|>": 50272,
                    "plain": 50273,
                    "<|zz|>": 50365
                }
            },
            "added_tokens": [
                { "id": 50258, "content": "<|startoftranscript|>", "special": true },
                { "id": 50259, "content": "<|en|>", "special": true },
                { "id": 50260, "content": "<|zh|>", "special": true },
                { "id": 50265, "content": "<|fr|>", "special": true },
                { "id": 50266, "content": "<|ja|>", "special": true },
                { "id": 50357, "content": "<|yue|>", "special": true },
                { "id": 50358, "content": "<|translate|>", "special": true },
                { "id": 50359, "content": "<|transcribe|>", "special": true },
                { "id": 50362, "content": "<|nospeech|>", "special": true },
                { "id": 50363, "content": "<|notimestamps|>", "special": true }
            ]
        })
        .to_string();

        let tok = TextTokenizer::from_hf_json_str(&json).expect("parse whisper tokenizer");
        let lang_ids = tok.whisper_language_token_ids(50_258, 50_358);
        assert_eq!(lang_ids, vec![50_259, 50_260, 50_265, 50_266, 50_357]);

        // Degenerate or empty range yields empty list.
        assert_eq!(
            tok.whisper_language_token_ids(50_258, 50_259),
            Vec::<i64>::new()
        );
        assert_eq!(
            tok.whisper_language_token_ids(50_358, 50_258),
            Vec::<i64>::new()
        );
    }

    #[test]
    fn whisper_log_mel_128_bins_has_exact_shape_dynamic_range_frequency_selectivity_and_sanitization()
     {
        let silence = vec![0.0_f32; 16_000];
        let tone_440 = sine_wave(440.0, 0.35, 16_000);
        let tone_4000 = sine_wave(4_000.0, 0.35, 16_000);

        let mel_silence = extract_whisper_log_mel(&silence, 128);
        let mel_440 = extract_whisper_log_mel(&tone_440, 128);
        let mel_4000 = extract_whisper_log_mel(&tone_4000, 128);

        assert_eq!(mel_silence.len(), 128 * WHISPER_N_FRAMES);
        assert_eq!(mel_440.len(), 128 * WHISPER_N_FRAMES);
        assert_eq!(mel_4000.len(), 128 * WHISPER_N_FRAMES);
        assert!(mel_silence.iter().all(|v| v.is_finite()));
        assert!(mel_440.iter().all(|v| v.is_finite()));
        assert!(mel_4000.iter().all(|v| v.is_finite()));

        // Cached 128-bin WhisperPlan produces deterministic identical output on repeated calls.
        assert_eq!(mel_440, extract_whisper_log_mel(&tone_440, 128));

        // Silence has flat normalized energy across all bins; tones span <= 2.0 (8 dB / 4).
        let silence_min = mel_silence.iter().copied().fold(f32::INFINITY, f32::min);
        let silence_max = mel_silence
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (silence_max - silence_min) < 1e-4,
            "expected flat silence spectrogram, got min={silence_min}, max={silence_max}"
        );

        for (label, mel) in [("440 Hz", &mel_440), ("4000 Hz", &mel_4000)] {
            let max_v = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let min_v = mel.iter().copied().fold(f32::INFINITY, f32::min);
            assert!(
                (max_v - min_v) <= 2.001,
                "{label}: expected normalized spread <= 2.0, got min={min_v}, max={max_v}"
            );
            assert!(
                max_v > min_v + 0.5,
                "{label}: expected distinct energy above floor, got min={min_v}, max={max_v}"
            );
        }

        // Row-major [128, 3000] layout: average active frames (frames 10..90 of the 1 s tone)
        // per Mel bin and verify 440 Hz peaks in a low Mel band while 4000 Hz peaks much higher.
        let peak_mel_band = |mel: &[f32]| -> usize {
            (0..128)
                .map(|band| {
                    let row_start = band * WHISPER_N_FRAMES;
                    let mean: f32 = mel[row_start + 10..row_start + 90]
                        .iter()
                        .copied()
                        .sum::<f32>()
                        / 80.0;
                    (band, mean)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(band, _)| band)
        };
        let band_440 = peak_mel_band(&mel_440);
        let band_4000 = peak_mel_band(&mel_4000);
        assert!(
            band_440 < 40,
            "expected 440 Hz peak in lower Mel bands (< 40), got band {band_440}"
        );
        assert!(
            band_4000 > 80,
            "expected 4000 Hz peak in upper Mel bands (> 80), got band {band_4000}"
        );
        assert!(
            band_4000 > band_440 + 50,
            "expected wide separation between 440 Hz (band {band_440}) and 4000 Hz (band {band_4000})"
        );

        // NaN and Inf inputs are sanitized cleanly to finite 128-bin features.
        let mut dirty = tone_440;
        dirty[0] = f32::NAN;
        dirty[512] = f32::INFINITY;
        dirty[12_345] = f32::NEG_INFINITY;
        let mel_dirty = extract_whisper_log_mel(&dirty, 128);
        assert_eq!(mel_dirty.len(), 128 * WHISPER_N_FRAMES);
        assert!(mel_dirty.iter().all(|v| v.is_finite()));
        let dirty_max = mel_dirty.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let dirty_min = mel_dirty.iter().copied().fold(f32::INFINITY, f32::min);
        assert!((dirty_max - dirty_min) <= 2.001);
    }

    #[test]
    fn whisper_language_token_ids_discovers_all_100_whisper_large_v3_languages_including_yue() {
        // Whisper Large v3 (51,866-token vocabulary) layout:
        // <|startoftranscript|> = 50258, 100 languages 50259..=50358 (<|en|>..=<|yue|>),
        // <|translate|> = 50359, <|transcribe|> = 50360, <|startoflm|> = 50361,
        // <|startofprev|> = 50362, <|nospeech|> = 50363, <|notimestamps|> = 50364.
        let mut vocab = serde_json::Map::new();
        let mut added = Vec::new();
        let mut push_special = |content: String, id: i64| {
            vocab.insert(content.clone(), serde_json::json!(id));
            added.push(serde_json::json!({
                "id": id,
                "content": content,
                "special": true
            }));
        };

        push_special("<|endoftext|>".to_owned(), 50_257);
        push_special("<|startoftranscript|>".to_owned(), 50_258);
        for offset in 0_i64..100 {
            let id = 50_259 + offset;
            let piece = match offset {
                0 => "<|en|>".to_owned(),
                1 => "<|zh|>".to_owned(),
                98 => "<|su|>".to_owned(),
                99 => "<|yue|>".to_owned(),
                _ => {
                    let a = char::from(b'a' + u8::try_from(offset / 26).unwrap());
                    let b = char::from(b'a' + u8::try_from(offset % 26).unwrap());
                    format!("<|{a}{b}|>")
                }
            };
            push_special(piece, id);
        }
        push_special("<|translate|>".to_owned(), 50_359);
        push_special("<|transcribe|>".to_owned(), 50_360);
        push_special("<|startoflm|>".to_owned(), 50_361);
        push_special("<|startofprev|>".to_owned(), 50_362);
        push_special("<|nospeech|>".to_owned(), 50_363);
        push_special("<|notimestamps|>".to_owned(), 50_364);
        push_special("<|0.00|>".to_owned(), 50_365);

        let json = serde_json::json!({
            "model": { "vocab": vocab },
            "added_tokens": added
        })
        .to_string();

        let tok = TextTokenizer::from_hf_json_str(&json).expect("parse whisper large v3 tokenizer");
        let sot_id = tok
            .token_id("<|startoftranscript|>")
            .expect("sot token present");
        let translate_id = tok
            .token_id("<|translate|>")
            .expect("translate token present");
        let transcribe_id = tok
            .token_id("<|transcribe|>")
            .expect("transcribe token present");
        assert_eq!(sot_id, 50_258);
        assert_eq!(tok.token_id("<|en|>"), Some(50_259));
        assert_eq!(tok.token_id("<|yue|>"), Some(50_358));
        assert_eq!(translate_id, 50_359);
        assert_eq!(transcribe_id, 50_360);
        assert_eq!(tok.token_id("<|nospeech|>"), Some(50_363));
        assert_eq!(tok.token_id("<|notimestamps|>"), Some(50_364));

        let lang_stop_id = translate_id.min(transcribe_id);
        let lang_ids = tok.whisper_language_token_ids(sot_id, lang_stop_id);
        let expected: Vec<i64> = (50_259..=50_358).collect();
        assert_eq!(lang_ids.len(), 100);
        assert_eq!(lang_ids, expected);
        assert!(lang_ids.contains(&50_259));
        assert!(lang_ids.contains(&50_358));
        assert!(!lang_ids.contains(&50_359));
        assert!(!lang_ids.contains(&50_360));
        assert!(!lang_ids.contains(&50_363));
        assert!(!lang_ids.contains(&50_364));
    }
}
