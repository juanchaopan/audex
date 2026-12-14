//! Pure-Rust DSP feature extractors (`rustfft`) and model text tokenizers.
//!
//! Provides:
//! - Kaldi-compatible 80-bin log-Mel filterbanks (`extract_kaldi_fbank`) with pre-emphasis,
//!   POVEY/Hann windowing, 512-point FFT, optional `SenseVoice` LFR frame stacking, and CMVN.
//! - Whisper 30 s / 3000-frame log-Mel spectrogram extraction (`extract_whisper_log_mel`).
//! - Unified [`TextTokenizer`] supporting both `tokens.txt` / `vocab.txt` (Zipformer,
//!   `SenseVoice`, Parakeet) and Hugging Face `tokenizer.json` (Moonshine, Whisper).

use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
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
    /// Uses Kaldi POVEY window (`hann^0.85`) when `true`, or Hann window when `false`.
    pub use_povey_window: bool,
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
            use_povey_window: true,
            snip_edges: true,
            lfr_m: 1,
            lfr_n: 1,
        }
    }
}

impl FbankConfig {
    /// Returns the `SenseVoice` 80-bin fbank configuration with LFR stacking (`m = 7`, `n = 6`,
    /// yielding 560-dimensional stacked frames).
    pub fn sense_voice() -> Self {
        Self {
            high_freq_hz: 8_000.0,
            snip_edges: false,
            lfr_m: 7,
            lfr_n: 6,
            ..Self::default()
        }
    }
}

/// Extracts Kaldi-compatible log-Mel filterbank frames from 16 kHz mono PCM samples.
///
/// Each returned inner vector has length `cfg.num_mel_bins * cfg.lfr_m.max(1)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn extract_kaldi_fbank(samples_16k: &[f32], cfg: &FbankConfig) -> Vec<Vec<f32>> {
    if samples_16k.is_empty() || cfg.num_mel_bins == 0 || cfg.sample_rate == 0 {
        return Vec::new();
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
            return Vec::new();
        }
        1 + (samples_16k.len() - win_len) / hop_len
    } else {
        samples_16k.len().div_ceil(hop_len)
    };

    let window = build_kaldi_window(win_len, cfg.use_povey_window);
    let mel_filters = build_kaldi_mel_filterbank(
        cfg.num_mel_bins,
        fft_len,
        sample_rate,
        cfg.low_freq_hz,
        cfg.high_freq_hz.min(sample_rate * 0.5),
    );

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_len);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); fft_len];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); fft.get_inplace_scratch_len()];
    let mut power = vec![0.0_f32; num_fft_bins];
    let mut frame_buf = vec![0.0_f32; win_len];

    let mut frames = Vec::with_capacity(frame_count);
    for frame_idx in 0..frame_count {
        let start = frame_idx * hop_len;
        extract_padded_slice(samples_16k, start, &mut frame_buf);
        prepare_kaldi_frame(&mut frame_buf, cfg.preemphasis, &window);

        for (i, slot) in fft_buf.iter_mut().enumerate() {
            let re = if i < win_len { frame_buf[i] } else { 0.0 };
            *slot = Complex::new(re, 0.0);
        }
        fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (bin, p) in power.iter_mut().enumerate() {
            let c = fft_buf[bin];
            *p = c.re.mul_add(c.re, c.im * c.im);
        }

        let mut mel_frame = Vec::with_capacity(cfg.num_mel_bins);
        for filter in &mel_filters {
            let energy: f32 = filter.iter().zip(power.iter()).map(|(&w, &p)| w * p).sum();
            mel_frame.push(energy.max(KALDI_LOG_FLOOR).ln());
        }
        frames.push(mel_frame);
    }

    if cfg.lfr_m > 1 {
        apply_lfr(&frames, cfg.lfr_m, cfg.lfr_n.max(1))
    } else {
        frames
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
#[allow(clippy::cast_precision_loss)]
pub fn extract_whisper_log_mel(samples_16k: &[f32], n_mels: usize) -> Vec<f32> {
    if n_mels == 0 {
        return Vec::new();
    }

    let mut padded_audio = vec![0.0_f32; WHISPER_CHUNK_SAMPLES];
    let copy_len = samples_16k.len().min(WHISPER_CHUNK_SAMPLES);
    padded_audio[..copy_len].copy_from_slice(&samples_16k[..copy_len]);

    let pad = WHISPER_N_FFT / 2;
    let reflected = reflect_pad(&padded_audio, pad);

    let window = build_periodic_hann_window(WHISPER_N_FFT);
    let num_fft_bins = WHISPER_N_FFT / 2 + 1;
    let mel_filters = build_slaney_mel_filterbank(n_mels, WHISPER_N_FFT, 16_000.0);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(WHISPER_N_FFT);
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); WHISPER_N_FFT];
    let mut scratch = vec![Complex::new(0.0_f32, 0.0_f32); fft.get_inplace_scratch_len()];
    let mut magnitudes = vec![0.0_f32; num_fft_bins];

    let mut log_mel = vec![0.0_f32; n_mels * WHISPER_N_FRAMES];
    let mut max_val = f32::NEG_INFINITY;

    for frame_idx in 0..WHISPER_N_FRAMES {
        let start = frame_idx * WHISPER_HOP_LENGTH;
        for i in 0..WHISPER_N_FFT {
            fft_buf[i] = Complex::new(reflected[start + i] * window[i], 0.0);
        }
        fft.process_with_scratch(&mut fft_buf, &mut scratch);

        for (bin, mag) in magnitudes.iter_mut().enumerate() {
            let c = fft_buf[bin];
            *mag = c.re.mul_add(c.re, c.im * c.im);
        }

        for (mel_idx, filter) in mel_filters.iter().enumerate() {
            let energy: f32 = filter
                .iter()
                .zip(magnitudes.iter())
                .map(|(&w, &m)| w * m)
                .sum();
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

fn extract_padded_slice(samples: &[f32], start: usize, out: &mut [f32]) {
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = samples.get(start + i).copied().unwrap_or(0.0);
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
fn build_kaldi_window(len: usize, povey: bool) -> Vec<f32> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f32;
    (0..len)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f32 / denom).cos();
            if povey {
                hann.max(0.0).powf(0.85)
            } else {
                hann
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

fn reflect_pad(samples: &[f32], pad: usize) -> Vec<f32> {
    let len = samples.len();
    let mut out = Vec::with_capacity(len + 2 * pad);
    for i in (1..=pad).rev() {
        let idx = i.min(len.saturating_sub(1));
        out.push(samples[idx]);
    }
    out.extend_from_slice(samples);
    for i in 1..=pad {
        let idx = len.saturating_sub(1 + i);
        out.push(samples[idx]);
    }
    out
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
) -> Vec<Vec<f32>> {
    let num_fft_bins = fft_len / 2 + 1;
    let low_mel = hz_to_kaldi_mel(low_freq_hz.max(0.0));
    let high_mel = hz_to_kaldi_mel(high_freq_hz.max(low_freq_hz + 1.0));
    let mel_step = (high_mel - low_mel) / (num_mel_bins + 1) as f32;
    let fft_bin_width = sample_rate / fft_len as f32;

    let mut filters = vec![vec![0.0_f32; num_fft_bins]; num_mel_bins];
    for (bin_idx, filter) in filters.iter_mut().enumerate() {
        let left_mel = low_mel + mel_step * bin_idx as f32;
        let center_mel = low_mel + mel_step * (bin_idx + 1) as f32;
        let right_mel = low_mel + mel_step * (bin_idx + 2) as f32;

        for (fft_bin, weight) in filter.iter_mut().enumerate() {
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
fn build_slaney_mel_filterbank(n_mels: usize, n_fft: usize, sample_rate: f32) -> Vec<Vec<f32>> {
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

    let mut filters = vec![vec![0.0_f32; num_fft_bins]; n_mels];
    for m in 0..n_mels {
        let f_left = mel_pts[m];
        let f_center = mel_pts[m + 1];
        let f_right = mel_pts[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left).max(1e-6);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-6);
            filters[m][k] = lower.min(upper).max(0.0) * enorm;
        }
    }
    filters
}

fn apply_lfr(frames: &[Vec<f32>], lfr_m: usize, lfr_n: usize) -> Vec<Vec<f32>> {
    if frames.is_empty() {
        return Vec::new();
    }
    let feat_dim = frames[0].len();
    let pad_left = (lfr_m - 1) / 2;
    let mut padded = Vec::with_capacity(frames.len() + pad_left);
    for _ in 0..pad_left {
        padded.push(frames[0].clone());
    }
    padded.extend_from_slice(frames);

    let out_frames = frames.len().div_ceil(lfr_n);
    let mut stacked = Vec::with_capacity(out_frames);
    let last_frame = &padded[padded.len() - 1];

    for i in 0..out_frames {
        let base = i * lfr_n;
        let mut row = Vec::with_capacity(feat_dim * lfr_m);
        for offset in 0..lfr_m {
            let src = padded.get(base + offset).unwrap_or(last_frame);
            row.extend_from_slice(src);
        }
        stacked.push(row);
    }
    stacked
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

    /// Parses a `tokens.txt` / `vocab.txt` string (`<piece> <id>` per line).
    pub fn from_tokens_str(contents: &str) -> Result<Self, String> {
        let mut id_to_piece = HashMap::new();
        let mut piece_to_id = HashMap::new();
        let mut special_ids = HashSet::new();

        for (line_no, raw_line) in contents.lines().enumerate() {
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
        let root: Value = serde_json::from_str(contents)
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

    /// Returns the number of vocabulary entries loaded.
    pub fn vocab_size(&self) -> usize {
        self.id_to_piece.len()
    }

    /// Decodes a sequence of token IDs into normalized UTF-8 text, filtering special tokens
    /// and normalizing `SentencePiece` `▁` or GPT-2 byte-level BPE pieces.
    pub fn decode_ids(&self, ids: &[i64]) -> String {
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

        let decoded = if self.byte_level_bpe {
            decode_gpt2_byte_level(&raw)
        } else {
            raw.replace('\u{2581}', " ")
        };

        normalize_whitespace(&decoded)
    }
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

fn detect_byte_level_bpe(root: &Value, id_to_piece: &HashMap<i64, String>) -> bool {
    let decoder_is_byte_level = root
        .pointer("/decoder/type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("ByteLevel"));
    let pre_is_byte_level = root
        .pointer("/pre_tokenizer/type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("ByteLevel"));
    decoder_is_byte_level
        || pre_is_byte_level
        || id_to_piece.values().any(|p| p.contains('\u{0120}'))
}

fn decode_gpt2_byte_level(input: &str) -> String {
    let char_to_byte = gpt2_unicode_to_byte();
    let mut bytes = Vec::with_capacity(input.len());
    let mut out = String::with_capacity(input.len());

    let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
        if !buf.is_empty() {
            dst.push_str(&String::from_utf8_lossy(buf));
            buf.clear();
        }
    };

    for ch in input.chars() {
        if let Some(&b) = char_to_byte.get(&ch) {
            bytes.push(b);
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

fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut direct: Vec<u8> = Vec::with_capacity(256);
    direct.extend(b'!'..=b'~');
    direct.extend(0xA1_u8..=0xAC_u8);
    direct.extend(0xAE_u8..=0xFF_u8);

    let mut map = HashMap::with_capacity(256);
    for &b in &direct {
        map.insert(char::from(b), b);
    }

    let mut extra = 0_u32;
    for b in 0_u8..=u8::MAX {
        if !direct.contains(&b) {
            if let Some(ch) = char::from_u32(256 + extra) {
                map.insert(ch, b);
            }
            extra += 1;
        }
    }
    map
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
        if v > best_val {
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

        // (16000 - 400) / 160 + 1 = 98 frames.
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
    fn sense_voice_lfr_fbank_stacks_seven_frames_to_560_dims() {
        let cfg = FbankConfig::sense_voice();
        let audio = sine_wave(600.0, 0.25, 16_000);
        let feats = extract_kaldi_fbank(&audio, &cfg);

        // 100 base frames with stride 6 -> 17 LFR frames of 80 * 7 = 560 dims.
        assert_eq!(feats.len(), 17);
        assert!(feats.iter().all(|row| row.len() == 560));
        assert!(feats.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn whisper_log_mel_has_exact_shape_and_spec_normalization() {
        let tone = sine_wave(1_000.0, 0.3, 16_000);
        let mel = extract_whisper_log_mel(&tone, 80);
        assert_eq!(mel.len(), 80 * WHISPER_N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite()));

        let max_v = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_v = mel.iter().copied().fold(f32::INFINITY, f32::min);
        // After dynamic range clamp of 8.0 and division by 4.0, spread must be <= 2.0.
        assert!(
            (max_v - min_v) <= 2.001,
            "expected normalized spread <= 2.0, got min={min_v}, max={max_v}"
        );
        assert!(max_v > min_v + 0.5);
    }

    #[test]
    fn tokenizer_decodes_tokens_txt_sentencepiece_and_cjk() {
        let raw = "\
<blk> 0
<sos/eos> 1
▁Hello 2
▁world 3
你 4
好 5
<|en|> 6
";
        let tok = TextTokenizer::from_tokens_str(raw).expect("parse tokens.txt");
        assert_eq!(tok.vocab_size(), 7);
        assert_eq!(tok.token_id("▁Hello"), Some(2));
        assert_eq!(tok.decode_ids(&[0, 6, 2, 3, 1]), "Hello world");
        assert_eq!(tok.decode_ids(&[2, 4, 5]), "Hello你好");
    }

    #[test]
    fn tokenizer_decodes_hf_json_byte_level_bpe_including_utf8_cjk() {
        // UTF-8 bytes for "你好": [0xE4, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD]
        // In GPT-2 byte-to-unicode, 0xE4='ä', 0xBD='½', 0xA0=U+0120('Ġ' is 0x20; 0xA0 is mapped!).
        // Build byte-level string programmatically to verify round-trip decoding.
        let byte_to_char: HashMap<u8, char> = gpt2_unicode_to_byte()
            .into_iter()
            .map(|(ch, b)| (b, ch))
            .collect();
        let encoded_cjk: String = "你好".as_bytes().iter().map(|b| byte_to_char[b]).collect();

        let json = serde_json::json!({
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
            "decoder": { "type": "ByteLevel" }
        })
        .to_string();

        let tok = TextTokenizer::from_hf_json_str(&json).expect("parse tokenizer.json");
        assert_eq!(
            tok.decode_ids(&[50258, 10, 11, 12, 13, 50257]),
            "Hello Audex 你好"
        );
    }
}
