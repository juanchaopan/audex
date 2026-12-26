//! Two-stage dual-channel speaker diarization (`pyannote-segmentation-3-0` +
//! `3dspeaker_eres2net_base`) and overlap-gated 2-speaker speech separation (`Conv-TasNet`).
//!
//! Processing rules (`.docs/design/rules.md` Section 4):
//! - Disabled/uninstalled diarization -> single channel-fallback segment (`SpeakerLabel::Mic`
//!   or `SpeakerLabel::System`, `overlap: false`).
//! - Single active speaker on either `Mic` or `System` -> `3dspeaker` embedding clustered into
//!   unified session-local `Speaker 1`, `Speaker 2`, ... (falling back to the channel label on
//!   extraction error or invalid vector without polluting centroids).
//! - 2-speaker overlap + `Conv-TasNet` loaded -> separates 4 s (`64_000`-sample) overlap-add
//!   chunks with cross-correlation permutation alignment into 2 streams, clusters each stream,
//!   and returns both marked `overlap: true`.
//! - 2-speaker overlap without `Conv-TasNet` (or if `Conv-TasNet` errors), OR >2 simultaneous
//!   speakers -> degrades cleanly to a single channel-fallback segment (`Mic` or `System`)
//!   marked `overlap: true` (`[Overlap]`) without polluting speaker centroids.

use std::path::Path;

use audex_core::catalog::{ExecutionProvider, REMOTE_DIARIZATION_PROFILE_ID};
use audex_core::ports::{AudioSource, SpeakerLabel};
use ort::session::Session;
use ort::value::{Outlet, TensorRef, ValueType};
use tracing::{debug, info, warn};

use crate::features::{FbankConfig, argmax_f32, extract_kaldi_fbank_flat};
use crate::runtime::{
    InferenceError, build_session, build_session_with_fallback_chain,
    resolve_convtasnet_ep_plan_live, resolve_execution_provider, session_run_err,
};

/// Default cosine-similarity threshold for assigning an embedding to an existing speaker cluster.
pub const DEFAULT_SPEAKER_SIMILARITY_THRESHOLD: f32 = 0.65;

/// Chunk size (4 seconds at 16 kHz) used when invoking `Conv-TasNet` on 2-speaker overlap windows.
pub const CONVTASNET_CHUNK_SAMPLES: usize = 64_000;

/// Overlap collar (`0.5 s` at 16 kHz) used for cross-correlation permutation alignment and
/// linear cross-fade across consecutive 4 s `Conv-TasNet` chunks.
pub const CONVTASNET_OVERLAP_SAMPLES: usize = 8_000;

/// Default `pyannote-segmentation-3-0` analysis window size (`10 s` at 16 kHz).
pub const PYANNOTE_WINDOW_SAMPLES: usize = 160_000;

const CONVTASNET_MIN_SAMPLES: usize = 16;
const PYANNOTE_MODEL_FILE: &str = "model.int8.onnx";
const SPEAKER_EMBED_MODEL_FILE: &str = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";
const CONVTASNET_MODEL_FILE: &str = "convtasnet_16k.onnx";

/// One speaker-attributed segment extracted from a `Mic` or `System` audio window.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerSegment {
    /// Start sample offset relative to the start of the session/stream.
    pub start_sample: usize,
    /// Exclusive end sample offset relative to the start of the session/stream.
    pub end_sample: usize,
    /// Assigned session-local speaker label (`Mic`, `System`, `Speaker 1`, `Speaker 2`, ...).
    pub speaker: SpeakerLabel,
    /// `true` when overlapping speakers were detected in this window (`[Overlap]`).
    pub overlap: bool,
    /// 16 kHz mono PCM waveform ready for ASR transcription.
    pub audio: Vec<f32>,
}

/// Speaker overlap classification produced by a segmentation model for an audio window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapState {
    /// Zero active speech frames detected across the window (silence or non-speech noise).
    NoSpeech,
    /// One speaker active across the window.
    SingleSpeaker,
    /// Exactly two speakers overlap simultaneously.
    TwoSpeakerOverlap,
    /// Three or more speakers overlap simultaneously (exceeds 2-speaker separator).
    MultiSpeakerOverlap,
}

/// Segmentation model interface detecting speaker overlap windows.
pub trait SpeakerSegmenter: Send {
    /// Analyzes a 16 kHz mono audio window and classifies its overlap state.
    fn detect_overlap(&mut self, audio_16k: &[f32]) -> Result<OverlapState, InferenceError>;
}

/// Speaker embedding extractor interface (`3dspeaker_eres2net_base`).
pub trait SpeakerEmbedder: Send {
    /// Extracts a speaker embedding vector from 16 kHz mono audio.
    fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError>;
}

/// Two-speaker overlap separation interface (`Conv-TasNet`).
pub trait OverlapSeparator: Send {
    /// Separates a 2-speaker overlapping 16 kHz chunk (up to 4 s / `64_000` samples) into
    /// two mono PCM tracks of equal length.
    fn separate_two_speakers(&mut self, chunk_16k: &[f32])
    -> Result<[Vec<f32>; 2], InferenceError>;
}

/// Computes cosine similarity between two equal-length vectors (`0.0` if mismatched, zero-norm,
/// or containing non-finite values).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return 0.0;
        }
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        norm_a += fx * fx;
        norm_b += fy * fy;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if !denom.is_finite() || denom <= 1e-12 {
        0.0
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let sim = (dot / denom).clamp(-1.0, 1.0) as f32;
        sim
    }
}

fn l2_normalize(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() || vec.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let norm = vec
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let inv = (1.0 / norm) as f32;
    Some(vec.iter().map(|&x| x * inv).collect())
}

/// Pure-Rust cosine-similarity speaker clusterer assigning deterministic session-local
/// `Speaker 1`, `Speaker 2`, ... labels across both `Mic` and `System` channels.
#[derive(Debug, Clone)]
pub struct SpeakerClusterer {
    similarity_threshold: f32,
    centroids: Vec<Vec<f32>>,
    counts: Vec<usize>,
}

impl Default for SpeakerClusterer {
    fn default() -> Self {
        Self::new(DEFAULT_SPEAKER_SIMILARITY_THRESHOLD)
    }
}

impl SpeakerClusterer {
    /// Creates a new empty clusterer with cosine-similarity threshold in `0.0..=1.0`.
    /// Non-finite thresholds fall back to [`DEFAULT_SPEAKER_SIMILARITY_THRESHOLD`].
    pub fn new(similarity_threshold: f32) -> Self {
        let clamped = if similarity_threshold.is_finite() {
            similarity_threshold.clamp(0.0, 1.0)
        } else {
            DEFAULT_SPEAKER_SIMILARITY_THRESHOLD
        };
        Self {
            similarity_threshold: clamped,
            centroids: Vec::new(),
            counts: Vec::new(),
        }
    }

    /// Returns the number of distinct speakers discovered in the current session.
    pub fn speaker_count(&self) -> usize {
        self.centroids.len()
    }

    /// Clears all session-local speaker centroids.
    pub fn reset(&mut self) {
        self.centroids.clear();
        self.counts.clear();
    }

    /// Assigns `embedding` to the closest matching speaker cluster or opens a new cluster,
    /// returning unified session-local `SpeakerLabel::Speaker(1..=255)`.
    ///
    /// If `embedding` is empty, zero-norm, or contains non-finite values, returns `fallback`
    /// (`SpeakerLabel::Mic` or `SpeakerLabel::System`) without polluting centroids.
    pub fn assign_speaker(&mut self, embedding: &[f32], fallback: SpeakerLabel) -> SpeakerLabel {
        let Some(unit) = l2_normalize(embedding) else {
            return fallback;
        };

        let mut best_idx: Option<usize> = None;
        let mut best_sim = f32::NEG_INFINITY;
        for (idx, centroid) in self.centroids.iter().enumerate() {
            let sim = cosine_similarity(&unit, centroid);
            if sim > best_sim {
                best_sim = sim;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx
            && best_sim >= self.similarity_threshold
        {
            self.update_centroid(idx, &unit);
            return speaker_label_from_index(idx);
        }

        if self.centroids.len() >= usize::from(u8::MAX) {
            return best_idx.map_or(fallback, speaker_label_from_index);
        }

        let new_idx = self.centroids.len();
        self.centroids.push(unit);
        self.counts.push(1);
        speaker_label_from_index(new_idx)
    }

    #[allow(clippy::cast_precision_loss)]
    fn update_centroid(&mut self, idx: usize, unit: &[f32]) {
        let count = self.counts[idx] as f32;
        let centroid = &mut self.centroids[idx];
        for (c, &u) in centroid.iter_mut().zip(unit.iter()) {
            *c = (*c * count + u) / (count + 1.0);
        }
        if let Some(renorm) = l2_normalize(centroid) {
            *centroid = renorm;
        }
        self.counts[idx] = self.counts[idx].saturating_add(1);
    }
}

fn speaker_label_from_index(idx: usize) -> SpeakerLabel {
    let id = u8::try_from(idx.saturating_add(1)).unwrap_or(u8::MAX);
    SpeakerLabel::Speaker(id)
}

#[derive(Debug, Default, Clone, Copy)]
struct PyannoteCounts {
    speech_frames: usize,
    two_overlap_frames: usize,
    multi_overlap_frames: usize,
    active_pairs: [bool; 3],
    powerset_mode: bool,
}

impl PyannoteCounts {
    fn accumulate(&mut self, shape: &[i64], logits: &[f32]) {
        let classes = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
        if classes == 0 || logits.len() < classes {
            return;
        }

        if classes == 7 {
            self.powerset_mode = true;
            // Pyannote 3.0 powerset mapping:
            // 0 = silence, 1..=3 = single speaker (s0, s1, s2), 4..=6 = 2-speaker pairs.
            for frame in logits.as_chunks::<7>().0 {
                let best_cls = argmax_f32(frame);
                if best_cls >= 1 {
                    self.speech_frames += 1;
                }
                if best_cls >= 4 {
                    self.two_overlap_frames += 1;
                    self.active_pairs[best_cls - 4] = true;
                }
            }
        } else {
            // Multi-label activation fallback: count frames with 1, 2, or >=3 active speakers (> 0.5).
            for frame in logits.chunks_exact(classes) {
                let active = frame.iter().filter(|&&v| v.is_finite() && v > 0.5).count();
                if active >= 1 {
                    self.speech_frames += 1;
                }
                if active >= 3 {
                    self.multi_overlap_frames += 1;
                } else if active == 2 {
                    self.two_overlap_frames += 1;
                }
            }
        }
    }

    fn classify(&self) -> OverlapState {
        if self.speech_frames == 0 {
            return OverlapState::NoSpeech;
        }
        if self.powerset_mode {
            let overlap_ratio = self.two_overlap_frames * 100 / self.speech_frames;
            let distinct_pairs = self.active_pairs.iter().filter(|&&b| b).count();
            if overlap_ratio >= 15 && distinct_pairs >= 3 {
                OverlapState::MultiSpeakerOverlap
            } else if overlap_ratio >= 15 {
                OverlapState::TwoSpeakerOverlap
            } else {
                OverlapState::SingleSpeaker
            }
        } else if self.multi_overlap_frames * 100 / self.speech_frames >= 10 {
            OverlapState::MultiSpeakerOverlap
        } else if self.two_overlap_frames * 100 / self.speech_frames >= 15 {
            OverlapState::TwoSpeakerOverlap
        } else {
            OverlapState::SingleSpeaker
        }
    }
}

/// ONNX Runtime `pyannote-segmentation-3-0` int8 segmenter (strictly CPU).
#[derive(Debug)]
pub struct OnnxPyannoteSegmenter {
    session: Session,
    input_name: String,
    window_samples: usize,
}

impl OnnxPyannoteSegmenter {
    /// Loads `model.int8.onnx` on CPU per the execution provider policy.
    pub fn load(model_path: &Path) -> Result<Self, InferenceError> {
        let plan =
            resolve_execution_provider(REMOTE_DIARIZATION_PROFILE_ID, ExecutionProvider::Auto);
        let built = build_session(model_path, &plan)?;
        let input_name = built
            .session
            .inputs()
            .first()
            .map_or("x", Outlet::name)
            .to_owned();
        let window_samples = built
            .session
            .inputs()
            .first()
            .and_then(|o| match o.dtype() {
                ValueType::Tensor { shape, .. } => shape
                    .last()
                    .copied()
                    .and_then(|d| usize::try_from(d).ok())
                    .filter(|&n| n >= 1_600),
                _ => None,
            })
            .unwrap_or(PYANNOTE_WINDOW_SAMPLES);
        Ok(Self {
            session: built.session,
            input_name,
            window_samples,
        })
    }
}

impl SpeakerSegmenter for OnnxPyannoteSegmenter {
    fn detect_overlap(&mut self, audio_16k: &[f32]) -> Result<OverlapState, InferenceError> {
        if audio_16k.len() < 1_600 {
            return Ok(OverlapState::SingleSpeaker);
        }

        let mut window_buf = vec![0.0_f32; self.window_samples];
        let mut counts = PyannoteCounts::default();

        for chunk in audio_16k.chunks(self.window_samples) {
            window_buf.fill(0.0);
            for (dst, &src) in window_buf.iter_mut().zip(chunk.iter()) {
                *dst = if src.is_finite() { src } else { 0.0 };
            }

            let tensor = TensorRef::from_array_view((
                [1_usize, 1_usize, self.window_samples],
                &window_buf[..],
            ))
            .map_err(session_run_err("pyannote_input"))?;
            let outputs = self
                .session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(session_run_err("pyannote_run"))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(session_run_err("pyannote_output"))?;

            counts.accumulate(shape, data);
        }

        Ok(counts.classify())
    }
}

/// Applies per-utterance Cepstral Mean Normalization (CMN) in place over a flat
/// `[num_frames, feat_dim]` fbank tensor, subtracting each bin's mean across frames.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn apply_utterance_cmn(flat: &mut [f32], num_frames: usize, feat_dim: usize) {
    if num_frames == 0 || feat_dim == 0 || flat.len() < num_frames * feat_dim {
        return;
    }
    let inv_n = 1.0_f64 / num_frames as f64;
    let mut means = vec![0.0_f64; feat_dim];
    for frame in flat.chunks_exact(feat_dim).take(num_frames) {
        for (m, &v) in means.iter_mut().zip(frame.iter()) {
            *m += f64::from(v);
        }
    }
    for m in &mut means {
        *m *= inv_n;
    }
    for frame in flat.chunks_exact_mut(feat_dim).take(num_frames) {
        for (v, &m) in frame.iter_mut().zip(means.iter()) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *v -= m as f32;
            }
        }
    }
}

/// ONNX Runtime `3dspeaker_eres2net_base` speaker embedding extractor (strictly CPU).
#[derive(Debug)]
pub struct OnnxSpeakerEmbedder {
    session: Session,
    input_name: String,
}

impl OnnxSpeakerEmbedder {
    /// Loads `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` on CPU.
    pub fn load(model_path: &Path) -> Result<Self, InferenceError> {
        let plan =
            resolve_execution_provider(REMOTE_DIARIZATION_PROFILE_ID, ExecutionProvider::Auto);
        let built = build_session(model_path, &plan)?;
        let input_name = built
            .session
            .inputs()
            .first()
            .map_or("fbank", Outlet::name)
            .to_owned();
        Ok(Self {
            session: built.session,
            input_name,
        })
    }
}

impl SpeakerEmbedder for OnnxSpeakerEmbedder {
    fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let (mut flat, num_frames, feat_dim) =
            extract_kaldi_fbank_flat(audio_16k, &FbankConfig::default());
        if num_frames == 0 || feat_dim == 0 {
            return Ok(Vec::new());
        }
        apply_utterance_cmn(&mut flat, num_frames, feat_dim);

        let tensor = TensorRef::from_array_view(([1_usize, num_frames, feat_dim], &flat[..]))
            .map_err(session_run_err("speaker_embed_input"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(session_run_err("speaker_embed_run"))?;
        let (_, emb) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("speaker_embed_output"))?;

        Ok(l2_normalize(emb).unwrap_or_default())
    }
}

/// ONNX Runtime `Conv-TasNet` 2-speaker overlap separator (`CUDA` / `DirectML` -> `CPU` fallback).
#[derive(Debug)]
pub struct OnnxConvTasNetSeparator {
    session: Session,
    input_name: String,
    active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
}

impl OnnxConvTasNetSeparator {
    /// Loads `convtasnet_16k.onnx` using the live overlap-separation execution provider policy
    /// ([`crate::runtime::resolve_convtasnet_ep_plan_live`]).
    ///
    /// In `Auto` mode selects `CUDA` if CUDA pre-flight passes, else `DirectML` if available, else
    /// `CPU`. When `CUDA` is primary and `DirectML` is available, attempts `CUDA -> DirectML -> CPU`
    /// per `.docs/design/rules.md`.
    pub fn load(
        model_path: &Path,
        requested_ep: ExecutionProvider,
    ) -> Result<Self, InferenceError> {
        if !model_path.is_file() {
            return Err(InferenceError::ModelFileMissing {
                path: model_path.to_path_buf(),
            });
        }
        let (plan, secondary_ep) = resolve_convtasnet_ep_plan_live(requested_ep)?;
        let built = build_session_with_fallback_chain(model_path, &plan, secondary_ep)?;
        let input_name = built
            .session
            .inputs()
            .first()
            .map_or("mix", Outlet::name)
            .to_owned();
        Ok(Self {
            session: built.session,
            input_name,
            active_ep: built.active_ep,
            fallback_reason: built.fallback_reason,
        })
    }

    /// Returns the actually active ONNX Runtime execution provider for this separator.
    pub const fn active_ep(&self) -> ExecutionProvider {
        self.active_ep
    }

    /// Returns the GPU->CPU fallback reason if `DirectML`/`CUDA` initialization failed.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }
}

impl OverlapSeparator for OnnxConvTasNetSeparator {
    fn separate_two_speakers(
        &mut self,
        chunk_16k: &[f32],
    ) -> Result<[Vec<f32>; 2], InferenceError> {
        if chunk_16k.is_empty() {
            return Ok([Vec::new(), Vec::new()]);
        }

        let orig_len = chunk_16k.len();
        let padded_len = orig_len.max(CONVTASNET_MIN_SAMPLES);
        let mut sanitized = vec![0.0_f32; padded_len];
        for (dst, &src) in sanitized.iter_mut().zip(chunk_16k.iter()) {
            *dst = if src.is_finite() { src } else { 0.0 };
        }

        let tensor = TensorRef::from_array_view(([1_usize, padded_len], &sanitized[..]))
            .map_err(session_run_err("convtasnet_input"))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(session_run_err("convtasnet_run"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("convtasnet_output"))?;

        let [mut ch0, mut ch1] = split_two_channel_output(shape, data, padded_len)?;
        ch0.truncate(orig_len);
        ch1.truncate(orig_len);
        Ok([ch0, ch1])
    }
}

fn split_two_channel_output(
    shape: &[i64],
    data: &[f32],
    expected_len: usize,
) -> Result<[Vec<f32>; 2], InferenceError> {
    match shape {
        [1, 2, t] | [2, t] => {
            let samples = usize::try_from(*t).unwrap_or(expected_len);
            let required = samples.saturating_mul(2);
            if data.len() < required {
                return Err(InferenceError::SessionRun {
                    stage: "convtasnet_output_len",
                    reason: format!(
                        "expected at least {required} samples for 2 channels, got {}",
                        data.len()
                    ),
                });
            }
            let ch0 = peak_normalize(data[..samples].to_vec());
            let ch1 = peak_normalize(data[samples..required].to_vec());
            Ok([ch0, ch1])
        }
        [1, t, 2] | [t, 2] => {
            let t_len = usize::try_from(*t).unwrap_or(expected_len);
            let required = t_len.saturating_mul(2);
            if data.len() < required {
                return Err(InferenceError::SessionRun {
                    stage: "convtasnet_output_len",
                    reason: format!(
                        "expected at least {required} interleaved samples for 2 channels, got {}",
                        data.len()
                    ),
                });
            }
            let mut ch0 = Vec::with_capacity(t_len);
            let mut ch1 = Vec::with_capacity(t_len);
            for pair in data.as_chunks::<2>().0.iter().take(t_len) {
                ch0.push(pair[0]);
                ch1.push(pair[1]);
            }
            Ok([peak_normalize(ch0), peak_normalize(ch1)])
        }
        _ => Err(InferenceError::SessionRun {
            stage: "convtasnet_output_shape",
            reason: format!("unexpected Conv-TasNet output shape {shape:?}"),
        }),
    }
}

fn peak_normalize(mut audio: Vec<f32>) -> Vec<f32> {
    let mut peak = 0.0_f32;
    for sample in &mut audio {
        if sample.is_finite() {
            let abs = sample.abs();
            if abs > peak {
                peak = abs;
            }
        } else {
            *sample = 0.0;
        }
    }
    if peak > 1e-4 {
        let gain = 0.5 / peak;
        for sample in &mut audio {
            *sample *= gain;
        }
    }
    audio
}

fn cross_dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let fx = if x.is_finite() { f64::from(x) } else { 0.0 };
            let fy = if y.is_finite() { f64::from(y) } else { 0.0 };
            fx * fy
        })
        .sum()
}

/// Two-stage dual-channel speaker diarizer (`Mic` and `System`) with optional overlap-gated
/// `Conv-TasNet` separation.
pub struct SpeakerDiarizer {
    segmenter: Option<Box<dyn SpeakerSegmenter>>,
    embedder: Option<Box<dyn SpeakerEmbedder>>,
    separator: Option<Box<dyn OverlapSeparator>>,
    clusterer: SpeakerClusterer,
    separation_ep: Option<ExecutionProvider>,
    fallback_reason: Option<String>,
}

impl std::fmt::Debug for SpeakerDiarizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeakerDiarizer")
            .field("diarization_active", &self.is_diarization_active())
            .field("separation_active", &self.is_separation_active())
            .field("separation_ep", &self.separation_ep)
            .field("speaker_count", &self.clusterer.speaker_count())
            .field("fallback_reason", &self.fallback_reason)
            .finish_non_exhaustive()
    }
}

impl SpeakerDiarizer {
    /// Creates a disabled diarizer that passes audio through as `SpeakerLabel::Mic` or
    /// `SpeakerLabel::System`.
    pub fn disabled() -> Self {
        Self {
            segmenter: None,
            embedder: None,
            separator: None,
            clusterer: SpeakerClusterer::default(),
            separation_ep: None,
            fallback_reason: None,
        }
    }

    /// Constructs a [`SpeakerDiarizer`] from explicit pluggable components (ideal for unit tests).
    pub fn with_components(
        segmenter: Option<Box<dyn SpeakerSegmenter>>,
        embedder: Option<Box<dyn SpeakerEmbedder>>,
        separator: Option<Box<dyn OverlapSeparator>>,
        clusterer: SpeakerClusterer,
    ) -> Self {
        Self {
            segmenter,
            embedder,
            separator,
            clusterer,
            separation_ep: None,
            fallback_reason: None,
        }
    }

    /// Loads optional ONNX diarization (`pyannote` + `3dspeaker`) and `Conv-TasNet` separation
    /// sessions from installed model directories. Missing or disabled packs degrade cleanly.
    pub fn from_dirs(
        enable_diarization: bool,
        diarization_dir: Option<&Path>,
        enable_separation: bool,
        separation_dir: Option<&Path>,
        requested_ep: ExecutionProvider,
    ) -> Result<Self, InferenceError> {
        let mut segmenter: Option<Box<dyn SpeakerSegmenter>> = None;
        let mut embedder: Option<Box<dyn SpeakerEmbedder>> = None;

        if enable_diarization && let Some(dir) = diarization_dir {
            let seg_path = dir.join(PYANNOTE_MODEL_FILE);
            let emb_path = dir.join(SPEAKER_EMBED_MODEL_FILE);
            if seg_path.is_file() && emb_path.is_file() {
                segmenter = Some(Box::new(OnnxPyannoteSegmenter::load(&seg_path)?));
                embedder = Some(Box::new(OnnxSpeakerEmbedder::load(&emb_path)?));
                info!(dir = %dir.display(), "loaded dual-channel speaker diarization pack on CPU");
            } else {
                warn!(
                    dir = %dir.display(),
                    "speaker diarization pack directory incomplete; continuing without diarization"
                );
            }
        }

        let mut separator: Option<Box<dyn OverlapSeparator>> = None;
        let mut separation_ep: Option<ExecutionProvider> = None;
        let mut fallback_reason: Option<String> = None;

        if enable_separation
            && segmenter.is_some()
            && let Some(dir) = separation_dir
        {
            let sep_path = dir.join(CONVTASNET_MODEL_FILE);
            if sep_path.is_file() {
                match OnnxConvTasNetSeparator::load(&sep_path, requested_ep) {
                    Ok(sep) => {
                        separation_ep = Some(sep.active_ep());
                        fallback_reason = sep.fallback_reason().map(str::to_owned);
                        info!(
                            dir = %dir.display(),
                            active_ep = %sep.active_ep(),
                            "loaded Conv-TasNet overlap separator"
                        );
                        separator = Some(Box::new(sep));
                    }
                    Err(err) => {
                        warn!(
                            error = %err,
                            "failed to load Conv-TasNet separator; overlaps will degrade to [Overlap]"
                        );
                        fallback_reason = Some(format!(
                            "Overlap separation unavailable ({err}); overlaps will be labeled [Overlap]"
                        ));
                    }
                }
            } else {
                debug!(
                    dir = %dir.display(),
                    "Conv-TasNet model file not present; overlap separation disabled"
                );
            }
        }

        Ok(Self {
            segmenter,
            embedder,
            separator,
            clusterer: SpeakerClusterer::default(),
            separation_ep,
            fallback_reason,
        })
    }

    /// Returns `true` when dual-channel speaker diarization (`pyannote` + `3dspeaker`) is active.
    pub fn is_diarization_active(&self) -> bool {
        self.segmenter.is_some() && self.embedder.is_some()
    }

    /// Returns `true` when overlap-gated 2-speaker `Conv-TasNet` separation is active.
    pub fn is_separation_active(&self) -> bool {
        self.is_diarization_active() && self.separator.is_some()
    }

    /// Returns the GPU->CPU fallback reason from loading `Conv-TasNet`, if any.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Resets session-local speaker clusters between sessions.
    pub fn reset(&mut self) {
        self.clusterer.reset();
    }

    #[cfg(test)]
    pub(crate) fn speaker_count(&self) -> usize {
        self.clusterer.speaker_count()
    }

    /// Processes a `Mic` or `System` 16 kHz speech window starting at `start_sample` and returns
    /// one or two attributed [`SpeakerSegment`]s.
    pub fn process_window(
        &mut self,
        source: AudioSource,
        start_sample: usize,
        audio_16k: &[f32],
    ) -> Result<Vec<SpeakerSegment>, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(Vec::new());
        }

        let fallback = source.default_speaker();
        let end_sample = start_sample.saturating_add(audio_16k.len());

        if !self.is_diarization_active() {
            return Ok(vec![SpeakerSegment {
                start_sample,
                end_sample,
                speaker: fallback,
                overlap: false,
                audio: audio_16k.to_vec(),
            }]);
        }

        let overlap_state = self
            .segmenter
            .as_mut()
            .expect("checked active")
            .detect_overlap(audio_16k)?;

        match overlap_state {
            OverlapState::NoSpeech => Ok(vec![SpeakerSegment {
                start_sample,
                end_sample,
                speaker: fallback,
                overlap: false,
                audio: audio_16k.to_vec(),
            }]),
            OverlapState::SingleSpeaker => {
                let speaker = self.identify_speaker(audio_16k, fallback);
                Ok(vec![SpeakerSegment {
                    start_sample,
                    end_sample,
                    speaker,
                    overlap: false,
                    audio: audio_16k.to_vec(),
                }])
            }
            OverlapState::TwoSpeakerOverlap => {
                if self.separator.is_some() {
                    match self.separate_in_chunks(audio_16k) {
                        Ok([track_a, track_b]) => {
                            let speaker_a = self.identify_speaker(&track_a, fallback);
                            let speaker_b = self.identify_speaker(&track_b, fallback);
                            return Ok(vec![
                                SpeakerSegment {
                                    start_sample,
                                    end_sample,
                                    speaker: speaker_a,
                                    overlap: true,
                                    audio: track_a,
                                },
                                SpeakerSegment {
                                    start_sample,
                                    end_sample,
                                    speaker: speaker_b,
                                    overlap: true,
                                    audio: track_b,
                                },
                            ]);
                        }
                        Err(err) => {
                            warn!(
                                source = %source,
                                error = %err,
                                "Conv-TasNet overlap separation failed; degrading cleanly to single-stream [Overlap]"
                            );
                        }
                    }
                }
                // Never run mutating speaker clustering on an unseparated 2-speaker mixture,
                // so single-speaker centroids remain unpolluted.
                Ok(vec![SpeakerSegment {
                    start_sample,
                    end_sample,
                    speaker: fallback,
                    overlap: true,
                    audio: audio_16k.to_vec(),
                }])
            }
            OverlapState::MultiSpeakerOverlap => Ok(vec![SpeakerSegment {
                start_sample,
                end_sample,
                speaker: fallback,
                overlap: true,
                audio: audio_16k.to_vec(),
            }]),
        }
    }

    fn identify_speaker(&mut self, audio_16k: &[f32], fallback: SpeakerLabel) -> SpeakerLabel {
        let Some(embedder) = self.embedder.as_mut() else {
            return fallback;
        };
        match embedder.extract_embedding(audio_16k) {
            Ok(emb) => self.clusterer.assign_speaker(&emb, fallback),
            Err(err) => {
                warn!(
                    error = %err,
                    fallback = %fallback,
                    "speaker embedding extraction failed; falling back to channel label without updating centroids"
                );
                fallback
            }
        }
    }

    /// Separates arbitrarily long overlapping audio in `<= 4 s` (`CONVTASNET_CHUNK_SAMPLES`)
    /// chunks with a `0.5 s` (`CONVTASNET_OVERLAP_SAMPLES`) overlap collar, using
    /// cross-correlation permutation alignment and linear cross-fade so speakers do not swap
    /// across chunk boundaries.
    #[allow(clippy::cast_precision_loss)]
    fn separate_in_chunks(&mut self, audio_16k: &[f32]) -> Result<[Vec<f32>; 2], InferenceError> {
        let separator = self
            .separator
            .as_mut()
            .expect("separator checked before calling");

        if audio_16k.len() <= CONVTASNET_CHUNK_SAMPLES {
            return separator.separate_two_speakers(audio_16k);
        }

        let hop = CONVTASNET_CHUNK_SAMPLES.saturating_sub(CONVTASNET_OVERLAP_SAMPLES);
        let mut track_a = Vec::with_capacity(audio_16k.len());
        let mut track_b = Vec::with_capacity(audio_16k.len());

        let mut offset = 0_usize;
        while offset < audio_16k.len() {
            let end = (offset + CONVTASNET_CHUNK_SAMPLES).min(audio_16k.len());
            let chunk = &audio_16k[offset..end];
            let [mut part_a, mut part_b] = separator.separate_two_speakers(chunk)?;

            if offset == 0 {
                track_a.extend_from_slice(&part_a);
                track_b.extend_from_slice(&part_b);
            } else {
                let overlap_len = track_a
                    .len()
                    .saturating_sub(offset)
                    .min(part_a.len())
                    .min(part_b.len());
                if overlap_len > 0 {
                    let prev_a = &track_a[offset..offset + overlap_len];
                    let prev_b = &track_b[offset..offset + overlap_len];
                    let direct_corr = cross_dot(prev_a, &part_a[..overlap_len])
                        + cross_dot(prev_b, &part_b[..overlap_len]);
                    let swapped_corr = cross_dot(prev_a, &part_b[..overlap_len])
                        + cross_dot(prev_b, &part_a[..overlap_len]);
                    if swapped_corr > direct_corr {
                        std::mem::swap(&mut part_a, &mut part_b);
                    }

                    let denom = overlap_len as f32;
                    for i in 0..overlap_len {
                        let w_new = (i + 1) as f32 / (denom + 1.0);
                        let w_old = 1.0 - w_new;
                        track_a[offset + i] = track_a[offset + i] * w_old + part_a[i] * w_new;
                        track_b[offset + i] = track_b[offset + i] * w_old + part_b[i] * w_new;
                    }
                }
                if overlap_len < part_a.len() {
                    track_a.extend_from_slice(&part_a[overlap_len..]);
                }
                if overlap_len < part_b.len() {
                    track_b.extend_from_slice(&part_b[overlap_len..]);
                }
            }

            if end == audio_16k.len() {
                break;
            }
            offset += hop;
        }

        track_a.truncate(audio_16k.len());
        track_b.truncate(audio_16k.len());
        Ok([track_a, track_b])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FixedSegmenter(OverlapState);
    impl SpeakerSegmenter for FixedSegmenter {
        fn detect_overlap(&mut self, _audio_16k: &[f32]) -> Result<OverlapState, InferenceError> {
            Ok(self.0)
        }
    }

    /// Maps positive mean audio -> orthogonal vector [1, 0, 0, 0] and negative mean -> [0, 1, 0, 0].
    struct PolarityEmbedder;
    impl SpeakerEmbedder for PolarityEmbedder {
        fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
            let sum: f32 = audio_16k.iter().copied().sum();
            if sum >= 0.0 {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            } else {
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            }
        }
    }

    /// Maps 4 distinct audio amplitude signatures to 4 orthogonal speaker embeddings so tests can
    /// exercise 2 distinct `Mic` speakers and 2 distinct `System` speakers in a single session.
    struct FourVoiceEmbedder;
    impl SpeakerEmbedder for FourVoiceEmbedder {
        #[allow(clippy::cast_precision_loss)]
        fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
            let mean = audio_16k.iter().copied().sum::<f32>() / audio_16k.len().max(1) as f32;
            if mean > 0.3 {
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            } else if mean > 0.0 {
                Ok(vec![0.0, 1.0, 0.0, 0.0])
            } else if mean > -0.3 {
                Ok(vec![0.0, 0.0, 1.0, 0.0])
            } else {
                Ok(vec![0.0, 0.0, 0.0, 1.0])
            }
        }
    }

    struct FailingEmbedder;
    impl SpeakerEmbedder for FailingEmbedder {
        fn extract_embedding(&mut self, _audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
            Err(InferenceError::SessionRun {
                stage: "speaker_embed_run",
                reason: "simulated ultra-short utterance failure".to_owned(),
            })
        }
    }

    struct InvalidVectorEmbedder(Vec<f32>);
    impl SpeakerEmbedder for InvalidVectorEmbedder {
        fn extract_embedding(&mut self, _audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
            Ok(self.0.clone())
        }
    }

    struct StubTwoSpeakerSeparator {
        calls: usize,
        swap_on_odd_chunk: bool,
    }
    impl OverlapSeparator for StubTwoSpeakerSeparator {
        fn separate_two_speakers(
            &mut self,
            chunk_16k: &[f32],
        ) -> Result<[Vec<f32>; 2], InferenceError> {
            let call_idx = self.calls;
            self.calls += 1;
            let len = chunk_16k.len();
            assert!(
                len <= CONVTASNET_CHUNK_SAMPLES,
                "separator must be fed <= 4s chunks"
            );
            let pos = vec![0.25_f32; len];
            let neg = vec![-0.25_f32; len];
            if self.swap_on_odd_chunk && call_idx % 2 == 1 {
                Ok([neg, pos])
            } else {
                Ok([pos, neg])
            }
        }
    }

    struct FailingSeparator;
    impl OverlapSeparator for FailingSeparator {
        fn separate_two_speakers(
            &mut self,
            _chunk_16k: &[f32],
        ) -> Result<[Vec<f32>; 2], InferenceError> {
            Err(InferenceError::SessionRun {
                stage: "convtasnet_run",
                reason: "simulated DirectML device removal".to_owned(),
            })
        }
    }

    #[test]
    fn sanitizes_non_finite_values_in_similarity_clusterer_and_peak_normalize() {
        assert!((cosine_similarity(&[1.0, f32::NAN], &[1.0, 0.0]) - 0.0).abs() < f32::EPSILON);
        assert!((cosine_similarity(&[1.0, 0.0], &[f32::INFINITY, 0.0]) - 0.0).abs() < f32::EPSILON);

        let mut clusterer = SpeakerClusterer::new(f32::NAN);
        assert_eq!(
            clusterer.assign_speaker(&[f32::NAN, 1.0], SpeakerLabel::Mic),
            SpeakerLabel::Mic
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.0, 0.0], SpeakerLabel::System),
            SpeakerLabel::System
        );
        assert_eq!(clusterer.speaker_count(), 0);
        assert_eq!(
            clusterer.assign_speaker(&[1.0, 0.0], SpeakerLabel::Mic),
            SpeakerLabel::Speaker(1)
        );

        let norm = peak_normalize(vec![f32::NAN, f32::INFINITY, -0.25, 0.5]);
        assert!(norm.iter().all(|v| v.is_finite()));
        assert!((norm[3] - 0.5).abs() < 1e-6);

        // Silent chunk below 1e-4 must not be amplified.
        let silent = peak_normalize(vec![1e-6, -1e-6, f32::NAN]);
        assert!((silent[0] - 1e-6).abs() < 1e-9);
        assert!((silent[2] - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn pyannote_overlap_ratio_uses_active_speech_frames_not_padded_silence() {
        // Simulate a 10 s window where 90% of frames are padded silence (class 0),
        // and of the 10% active speech frames, 50% are 2-speaker overlap (class 4).
        let mut logits = Vec::with_capacity(100 * 7);
        for _ in 0..90 {
            logits.extend_from_slice(&[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        for _ in 0..5 {
            logits.extend_from_slice(&[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        for _ in 0..5 {
            logits.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0]);
        }

        let mut counts = PyannoteCounts::default();
        counts.accumulate(&[1, 100, 7], &logits);
        assert_eq!(counts.speech_frames, 10);
        assert_eq!(counts.two_overlap_frames, 5);
        assert_eq!(counts.classify(), OverlapState::TwoSpeakerOverlap);
    }

    #[test]
    fn utterance_cmn_centers_every_fbank_bin_to_zero_mean() {
        let mut flat = vec![
            1.0, 10.0, 100.0, // frame 0
            3.0, 14.0, 102.0, // frame 1
            5.0, 18.0, 104.0, // frame 2
        ];
        apply_utterance_cmn(&mut flat, 3, 3);
        for bin in 0..3 {
            let mean = (flat[bin] + flat[3 + bin] + flat[6 + bin]) / 3.0;
            assert!(mean.abs() < 1e-5, "bin {bin} mean not zero: {mean}");
        }
    }

    #[test]
    fn split_two_channel_output_validates_channel_last_buffer_length() {
        let err = split_two_channel_output(&[1, 10, 2], &[0.0_f32; 8], 10)
            .expect_err("truncated channel-last output must error");
        assert!(matches!(
            err,
            InferenceError::SessionRun {
                stage: "convtasnet_output_len",
                ..
            }
        ));
    }

    #[test]
    fn speaker_clusterer_assigns_deterministic_unified_speaker_ids() {
        let mut clusterer = SpeakerClusterer::new(0.75);
        assert_eq!(
            clusterer.assign_speaker(&[1.0, 0.0, 0.0], SpeakerLabel::Mic),
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.0, 1.0, 0.0], SpeakerLabel::System),
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.98, 0.05, 0.0], SpeakerLabel::Mic),
            SpeakerLabel::Speaker(1)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.05, 0.99, 0.0], SpeakerLabel::System),
            SpeakerLabel::Speaker(2)
        );
        assert_eq!(clusterer.speaker_count(), 2);

        clusterer.reset();
        assert_eq!(clusterer.speaker_count(), 0);
    }

    #[test]
    fn disabled_diarizer_returns_neutral_mic_and_system_channel_labels() {
        let mut diarizer = SpeakerDiarizer::disabled();
        assert!(!diarizer.is_diarization_active());
        assert!(!diarizer.is_separation_active());

        let audio = vec![0.1_f32; 3_200];
        let mic_segs = diarizer
            .process_window(AudioSource::Mic, 1_000, &audio)
            .expect("process mic");
        assert_eq!(mic_segs.len(), 1);
        assert_eq!(mic_segs[0].start_sample, 1_000);
        assert_eq!(mic_segs[0].end_sample, 4_200);
        assert_eq!(mic_segs[0].speaker, SpeakerLabel::Mic);
        assert!(!mic_segs[0].overlap);

        let sys_segs = diarizer
            .process_window(AudioSource::System, 2_000, &audio)
            .expect("process system");
        assert_eq!(sys_segs.len(), 1);
        assert_eq!(sys_segs[0].start_sample, 2_000);
        assert_eq!(sys_segs[0].end_sample, 5_200);
        assert_eq!(sys_segs[0].speaker, SpeakerLabel::System);
        assert!(!sys_segs[0].overlap);
    }

    #[test]
    fn dual_channel_diarizer_assigns_unified_speakers_across_mic_and_system() {
        let mut diarizer = SpeakerDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::SingleSpeaker))),
            Some(Box::new(FourVoiceEmbedder)),
            None,
            SpeakerClusterer::default(),
        );
        assert!(diarizer.is_diarization_active());
        assert!(!diarizer.is_separation_active());

        // 2 distinct voices near Mic + 2 distinct voices on System -> unified Speaker 1..=4.
        let mic_a = diarizer
            .process_window(AudioSource::Mic, 0, &vec![0.5_f32; 4_000])
            .expect("mic voice A");
        let mic_b = diarizer
            .process_window(AudioSource::Mic, 4_000, &vec![0.15_f32; 4_000])
            .expect("mic voice B");
        let sys_c = diarizer
            .process_window(AudioSource::System, 8_000, &vec![-0.15_f32; 4_000])
            .expect("system voice C");
        let sys_d = diarizer
            .process_window(AudioSource::System, 12_000, &vec![-0.5_f32; 4_000])
            .expect("system voice D");

        assert_eq!(mic_a[0].speaker, SpeakerLabel::Speaker(1));
        assert_eq!(mic_b[0].speaker, SpeakerLabel::Speaker(2));
        assert_eq!(sys_c[0].speaker, SpeakerLabel::Speaker(3));
        assert_eq!(sys_d[0].speaker, SpeakerLabel::Speaker(4));
        assert_eq!(diarizer.clusterer.speaker_count(), 4);

        // Repeated utterances map back to the exact same Speaker N across both channels.
        let first_mic_repeat = diarizer
            .process_window(AudioSource::Mic, 16_000, &vec![0.45_f32; 4_000])
            .expect("mic voice A again");
        let second_sys_repeat = diarizer
            .process_window(AudioSource::System, 20_000, &vec![-0.45_f32; 4_000])
            .expect("system voice D again");
        let second_mic_repeat = diarizer
            .process_window(AudioSource::Mic, 24_000, &vec![0.1_f32; 4_000])
            .expect("mic voice B again");

        assert_eq!(first_mic_repeat[0].speaker, SpeakerLabel::Speaker(1));
        assert_eq!(second_sys_repeat[0].speaker, SpeakerLabel::Speaker(4));
        assert_eq!(second_mic_repeat[0].speaker, SpeakerLabel::Speaker(2));
        assert_eq!(diarizer.clusterer.speaker_count(), 4);
        assert!(!first_mic_repeat[0].overlap);
        assert!(!second_sys_repeat[0].overlap);
    }

    #[test]
    fn embedding_error_or_invalid_vector_falls_back_to_channel_label_without_polluting_centroids() {
        let embedders: Vec<Box<dyn SpeakerEmbedder>> = vec![
            Box::new(FailingEmbedder),
            Box::new(InvalidVectorEmbedder(Vec::new())),
            Box::new(InvalidVectorEmbedder(vec![0.0, 0.0, 0.0])),
            Box::new(InvalidVectorEmbedder(vec![f32::NAN, 1.0, 0.0])),
            Box::new(InvalidVectorEmbedder(vec![f32::INFINITY, 0.0, 0.0])),
        ];

        for embedder in embedders {
            let mut diarizer = SpeakerDiarizer::with_components(
                Some(Box::new(FixedSegmenter(OverlapState::SingleSpeaker))),
                Some(embedder),
                None,
                SpeakerClusterer::default(),
            );

            let mic_segs = diarizer
                .process_window(AudioSource::Mic, 0, &vec![0.2_f32; 4_000])
                .expect("mic fallback");
            assert_eq!(mic_segs.len(), 1);
            assert_eq!(mic_segs[0].speaker, SpeakerLabel::Mic);
            assert!(!mic_segs[0].overlap);

            let sys_segs = diarizer
                .process_window(AudioSource::System, 4_000, &vec![-0.2_f32; 4_000])
                .expect("system fallback");
            assert_eq!(sys_segs.len(), 1);
            assert_eq!(sys_segs[0].speaker, SpeakerLabel::System);
            assert!(!sys_segs[0].overlap);

            assert_eq!(
                diarizer.clusterer.speaker_count(),
                0,
                "failed or invalid embeddings must not pollute centroids"
            );
        }
    }

    #[test]
    fn two_speaker_overlap_aligns_swapped_chunk_permutations_on_both_mic_and_system() {
        for source in [AudioSource::Mic, AudioSource::System] {
            let mut diarizer = SpeakerDiarizer::with_components(
                Some(Box::new(FixedSegmenter(OverlapState::TwoSpeakerOverlap))),
                Some(Box::new(PolarityEmbedder)),
                Some(Box::new(StubTwoSpeakerSeparator {
                    calls: 0,
                    swap_on_odd_chunk: true,
                })),
                SpeakerClusterer::default(),
            );
            assert!(diarizer.is_separation_active());

            // 5 seconds -> 2 overlapping chunks; chunk 1 intentionally swaps channels,
            // and cross-correlation alignment must un-swap them seamlessly!
            let overlap_audio = vec![0.1_f32; 80_000];
            let segs = diarizer
                .process_window(source, 16_000, &overlap_audio)
                .expect("separate 2-speaker overlap");

            assert_eq!(segs.len(), 2);
            assert_eq!(segs[0].speaker, SpeakerLabel::Speaker(1));
            assert_eq!(segs[1].speaker, SpeakerLabel::Speaker(2));
            assert!(segs[0].overlap);
            assert!(segs[1].overlap);
            assert_eq!(segs[0].audio.len(), 80_000);
            assert_eq!(segs[1].audio.len(), 80_000);
            assert!(
                segs[0].audio.iter().all(|&v| v > 0.2),
                "track 0 must remain positive across chunk boundary for {source}"
            );
            assert!(
                segs[1].audio.iter().all(|&v| v < -0.2),
                "track 1 must remain negative across chunk boundary for {source}"
            );
            assert_eq!(segs[0].start_sample, 16_000);
            assert_eq!(segs[0].end_sample, 96_000);
        }
    }

    #[test]
    fn two_speaker_overlap_without_separator_or_on_separator_error_degrades_without_polluting_clusters()
     {
        for (source, expected_fallback) in [
            (AudioSource::Mic, SpeakerLabel::Mic),
            (AudioSource::System, SpeakerLabel::System),
        ] {
            for separator in [
                None,
                Some(Box::new(FailingSeparator) as Box<dyn OverlapSeparator>),
            ] {
                let mut diarizer = SpeakerDiarizer::with_components(
                    Some(Box::new(FixedSegmenter(OverlapState::TwoSpeakerOverlap))),
                    Some(Box::new(PolarityEmbedder)),
                    separator,
                    SpeakerClusterer::default(),
                );

                let segs = diarizer
                    .process_window(source, 0, &vec![0.1_f32; 16_000])
                    .expect("degrade 2-speaker overlap cleanly");
                assert_eq!(segs.len(), 1);
                assert!(segs[0].overlap);
                assert_eq!(segs[0].speaker, expected_fallback);
                assert_eq!(
                    diarizer.clusterer.speaker_count(),
                    0,
                    "unseparated 2-speaker mixture on {source} must not pollute speaker centroids"
                );
            }
        }
    }

    #[test]
    fn three_speaker_overlap_degrades_cleanly_on_both_channels_even_when_separator_installed() {
        for (source, expected_fallback) in [
            (AudioSource::Mic, SpeakerLabel::Mic),
            (AudioSource::System, SpeakerLabel::System),
        ] {
            let mut diarizer = SpeakerDiarizer::with_components(
                Some(Box::new(FixedSegmenter(OverlapState::MultiSpeakerOverlap))),
                Some(Box::new(PolarityEmbedder)),
                Some(Box::new(StubTwoSpeakerSeparator {
                    calls: 0,
                    swap_on_odd_chunk: false,
                })),
                SpeakerClusterer::default(),
            );

            let segs = diarizer
                .process_window(source, 500, &vec![0.1_f32; 16_000])
                .expect("degrade 3+ speaker overlap");
            assert_eq!(segs.len(), 1);
            assert!(segs[0].overlap);
            assert_eq!(segs[0].speaker, expected_fallback);
            assert_eq!(
                diarizer.clusterer.speaker_count(),
                0,
                "3+ speaker mixture on {source} must not pollute speaker centroids"
            );
        }
    }

    #[test]
    fn no_speech_classification_returns_channel_fallback_without_mutating_clusterer() {
        struct PanickingEmbedder;
        impl SpeakerEmbedder for PanickingEmbedder {
            fn extract_embedding(
                &mut self,
                _audio_16k: &[f32],
            ) -> Result<Vec<f32>, InferenceError> {
                panic!("embedder must not be called on OverlapState::NoSpeech windows");
            }
        }

        // Powerset 7-class silence-only logits (class 0 wins every frame).
        let mut powerset_counts = PyannoteCounts::default();
        let mut silence_logits = Vec::with_capacity(20 * 7);
        for _ in 0..20 {
            silence_logits.extend_from_slice(&[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        powerset_counts.accumulate(&[1, 20, 7], &silence_logits);
        assert_eq!(powerset_counts.speech_frames, 0);
        assert_eq!(powerset_counts.classify(), OverlapState::NoSpeech);

        // Multi-label zero-activation logits also classify as NoSpeech.
        let mut multilabel_counts = PyannoteCounts::default();
        multilabel_counts.accumulate(&[1, 10, 3], &[0.1_f32; 30]);
        assert_eq!(multilabel_counts.speech_frames, 0);
        assert_eq!(multilabel_counts.classify(), OverlapState::NoSpeech);

        // SpeakerDiarizer::process_window must return neutral channel fallback and never mutate
        // SpeakerClusterer (or even invoke the embedder) on NoSpeech windows.
        let mut diarizer = SpeakerDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::NoSpeech))),
            Some(Box::new(PanickingEmbedder)),
            None,
            SpeakerClusterer::default(),
        );

        for (source, expected_fallback) in [
            (AudioSource::Mic, SpeakerLabel::Mic),
            (AudioSource::System, SpeakerLabel::System),
        ] {
            let segs = diarizer
                .process_window(source, 128, &vec![0.02_f32; 4_000])
                .expect("process NoSpeech window");
            assert_eq!(segs.len(), 1);
            assert_eq!(segs[0].speaker, expected_fallback);
            assert!(!segs[0].overlap);
            assert_eq!(segs[0].start_sample, 128);
            assert_eq!(segs[0].end_sample, 4_128);
            assert_eq!(
                diarizer.clusterer.speaker_count(),
                0,
                "NoSpeech window on {source} must leave SpeakerClusterer empty"
            );
        }
    }

    #[test]
    fn convtasnet_cuda_uses_directml_secondary_fallback_when_available() {
        use crate::runtime::resolve_convtasnet_ep_plan;

        assert_eq!(
            resolve_convtasnet_ep_plan(ExecutionProvider::Cuda, false, true).1,
            Some(ExecutionProvider::DirectMl)
        );
        assert_eq!(
            resolve_convtasnet_ep_plan(ExecutionProvider::Cuda, false, false).1,
            None
        );
        assert_eq!(
            resolve_convtasnet_ep_plan(ExecutionProvider::Auto, true, false)
                .0
                .primary_ep,
            ExecutionProvider::Cuda
        );
        assert_eq!(
            resolve_convtasnet_ep_plan(ExecutionProvider::Auto, false, true)
                .0
                .primary_ep,
            ExecutionProvider::DirectMl
        );
        assert_eq!(
            resolve_convtasnet_ep_plan(ExecutionProvider::Auto, false, false)
                .0
                .primary_ep,
            ExecutionProvider::Cpu
        );

        let err = OnnxConvTasNetSeparator::load(
            Path::new("C:/nonexistent_audex_dir/convtasnet_16k.onnx"),
            ExecutionProvider::Cuda,
        )
        .expect_err("missing Conv-TasNet file must return ModelFileMissing");
        assert!(matches!(err, InferenceError::ModelFileMissing { .. }));
    }
}
