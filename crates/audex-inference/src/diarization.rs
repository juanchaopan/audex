//! Two-stage remote speaker diarization (`pyannote-segmentation-3-0` + `3dspeaker_eres2net_base`)
//! and overlap-gated 2-speaker speech separation (`Conv-TasNet`).
//!
//! Processing rules (`.docs/design/rules.md` Section 4):
//! - Disabled/uninstalled diarization -> single `SpeakerLabel::Remote` segment (`overlap: false`).
//! - Single active remote speaker -> 3dspeaker embedding clustered into `Remote 1`, `Remote 2`, ...
//! - 2-speaker overlap + `Conv-TasNet` loaded -> separates 4 s (`64_000`-sample) chunks into
//!   2 streams, clusters each stream, and returns both marked `overlap: true`.
//! - 2-speaker overlap without `Conv-TasNet`, OR >2 simultaneous remote speakers -> degrades
//!   cleanly to a single segment marked `overlap: true` (`[Overlap]`).

use std::path::Path;

use audex_core::catalog::{
    ExecutionProvider, OVERLAP_SEPARATION_PROFILE_ID, REMOTE_DIARIZATION_PROFILE_ID,
};
use audex_core::ports::SpeakerLabel;
use ort::session::Session;
use ort::value::Tensor;
use tracing::{debug, info, warn};

use crate::features::{FbankConfig, argmax_f32, extract_kaldi_fbank};
use crate::runtime::{InferenceError, build_session, resolve_execution_provider};

/// Default cosine-similarity threshold for assigning an embedding to an existing remote speaker.
pub const DEFAULT_SPEAKER_SIMILARITY_THRESHOLD: f32 = 0.65;

/// Chunk size (4 seconds at 16 kHz) used when invoking `Conv-TasNet` on 2-speaker overlap windows.
pub const CONVTASNET_CHUNK_SAMPLES: usize = 64_000;

const PYANNOTE_MODEL_FILE: &str = "model.int8.onnx";
const SPEAKER_EMBED_MODEL_FILE: &str = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx";
const CONVTASNET_MODEL_FILE: &str = "convtasnet_16k.onnx";

/// One speaker-attributed segment extracted from a remote playback audio window.
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteSegment {
    /// Start sample offset relative to the start of the session/stream.
    pub start_sample: usize,
    /// Exclusive end sample offset relative to the start of the session/stream.
    pub end_sample: usize,
    /// Assigned session-local speaker label (`Remote`, `Remote 1`, `Remote 2`, ...).
    pub speaker: SpeakerLabel,
    /// `true` when overlapping remote speakers were detected in this window (`[Overlap]`).
    pub overlap: bool,
    /// 16 kHz mono PCM waveform ready for ASR transcription.
    pub audio: Vec<f32>,
}

/// Speaker overlap classification produced by a segmentation model for a remote audio window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapState {
    /// Zero or one remote speaker active across the window.
    SingleSpeaker,
    /// Exactly two remote speakers overlap simultaneously.
    TwoSpeakerOverlap,
    /// Three or more remote speakers overlap simultaneously (exceeds 2-speaker separator).
    MultiSpeakerOverlap,
}

/// Segmentation model interface detecting remote speaker overlap windows.
pub trait SpeakerSegmenter: Send {
    /// Analyzes a 16 kHz mono remote audio window and classifies its overlap state.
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

/// Computes cosine similarity between two equal-length vectors (`0.0` if mismatched or zero-norm).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        norm_a += fx * fx;
        norm_b += fy * fy;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let sim = (dot / denom).clamp(-1.0, 1.0) as f32;
        sim
    }
}

fn l2_normalize(vec: &[f32]) -> Option<Vec<f32>> {
    if vec.is_empty() {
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
/// `Remote 1`, `Remote 2`, ... labels.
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
    pub fn new(similarity_threshold: f32) -> Self {
        Self {
            similarity_threshold: similarity_threshold.clamp(0.0, 1.0),
            centroids: Vec::new(),
            counts: Vec::new(),
        }
    }

    /// Returns the number of distinct remote speakers discovered in the current session.
    pub fn speaker_count(&self) -> usize {
        self.centroids.len()
    }

    /// Clears all session-local speaker centroids.
    pub fn reset(&mut self) {
        self.centroids.clear();
        self.counts.clear();
    }

    /// Assigns `embedding` to the closest matching speaker cluster or opens a new cluster,
    /// returning `SpeakerLabel::RemoteSpeaker(1..=255)`.
    pub fn assign_speaker(&mut self, embedding: &[f32]) -> SpeakerLabel {
        let Some(unit) = l2_normalize(embedding) else {
            return SpeakerLabel::Remote;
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
            return best_idx.map_or(SpeakerLabel::Remote, speaker_label_from_index);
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
    SpeakerLabel::RemoteSpeaker(id)
}

/// ONNX Runtime `pyannote-segmentation-3-0` int8 segmenter (strictly CPU).
#[derive(Debug)]
pub struct OnnxPyannoteSegmenter {
    session: Session,
}

impl OnnxPyannoteSegmenter {
    /// Loads `model.int8.onnx` on CPU per the execution provider policy.
    pub fn load(model_path: &Path) -> Result<Self, InferenceError> {
        let plan =
            resolve_execution_provider(REMOTE_DIARIZATION_PROFILE_ID, ExecutionProvider::Auto);
        let (session, _) = build_session(model_path, &plan)?;
        Ok(Self { session })
    }
}

impl SpeakerSegmenter for OnnxPyannoteSegmenter {
    fn detect_overlap(&mut self, audio_16k: &[f32]) -> Result<OverlapState, InferenceError> {
        if audio_16k.len() < 1_600 {
            return Ok(OverlapState::SingleSpeaker);
        }

        let input_name = self
            .session
            .inputs()
            .first()
            .map_or("x", ort::value::Outlet::name)
            .to_owned();
        let tensor = Tensor::from_array(([1_usize, 1_usize, audio_16k.len()], audio_16k.to_vec()))
            .map_err(|err| InferenceError::SessionRun {
                stage: "pyannote_input",
                reason: err.to_string(),
            })?;

        let outputs = self
            .session
            .run(ort::inputs![input_name => tensor])
            .map_err(|err| InferenceError::SessionRun {
                stage: "pyannote_run",
                reason: err.to_string(),
            })?;

        let (shape, data) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "pyannote_output",
                    reason: err.to_string(),
                })?;

        Ok(classify_pyannote_logits(shape, data))
    }
}

/// Interprets `pyannote-segmentation-3-0` powerset logits (`[1, T, 7]`) or multi-label outputs.
fn classify_pyannote_logits(shape: &[i64], logits: &[f32]) -> OverlapState {
    let classes = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
    if classes == 0 || logits.len() < classes {
        return OverlapState::SingleSpeaker;
    }

    let num_frames = logits.len() / classes;
    if classes == 7 {
        // Pyannote 3.0 powerset mapping:
        // 0 = silence, 1..=3 = single speaker (s0, s1, s2), 4..=6 = 2-speaker pairs.
        let mut two_overlap_frames = 0_usize;
        let mut active_pairs = [false; 3];
        for frame in logits.as_chunks::<7>().0 {
            let best_cls = argmax_f32(frame);
            if best_cls >= 4 {
                two_overlap_frames += 1;
                active_pairs[best_cls - 4] = true;
            }
        }
        let overlap_ratio = two_overlap_frames * 100 / num_frames.max(1);
        let distinct_pairs = active_pairs.iter().filter(|&&b| b).count();
        if overlap_ratio >= 15 && distinct_pairs >= 3 {
            OverlapState::MultiSpeakerOverlap
        } else if overlap_ratio >= 15 {
            OverlapState::TwoSpeakerOverlap
        } else {
            OverlapState::SingleSpeaker
        }
    } else {
        // Multi-label activation fallback: count frames with 2 vs >=3 active speakers (> 0.5).
        let mut two_frames = 0_usize;
        let mut multi_frames = 0_usize;
        for frame in logits.chunks_exact(classes) {
            let active = frame.iter().filter(|&&v| v > 0.5).count();
            if active >= 3 {
                multi_frames += 1;
            } else if active == 2 {
                two_frames += 1;
            }
        }
        if multi_frames * 100 / num_frames.max(1) >= 10 {
            OverlapState::MultiSpeakerOverlap
        } else if two_frames * 100 / num_frames.max(1) >= 15 {
            OverlapState::TwoSpeakerOverlap
        } else {
            OverlapState::SingleSpeaker
        }
    }
}

/// ONNX Runtime `3dspeaker_eres2net_base` speaker embedding extractor (strictly CPU).
#[derive(Debug)]
pub struct OnnxSpeakerEmbedder {
    session: Session,
}

impl OnnxSpeakerEmbedder {
    /// Loads `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` on CPU.
    pub fn load(model_path: &Path) -> Result<Self, InferenceError> {
        let plan =
            resolve_execution_provider(REMOTE_DIARIZATION_PROFILE_ID, ExecutionProvider::Auto);
        let (session, _) = build_session(model_path, &plan)?;
        Ok(Self { session })
    }
}

impl SpeakerEmbedder for OnnxSpeakerEmbedder {
    fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let frames = extract_kaldi_fbank(audio_16k, &FbankConfig::default());
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let num_frames = frames.len();
        let feat_dim = frames[0].len();
        let mut flat = Vec::with_capacity(num_frames * feat_dim);
        for frame in &frames {
            flat.extend_from_slice(frame);
        }

        let input_name = self
            .session
            .inputs()
            .first()
            .map_or("fbank", ort::value::Outlet::name)
            .to_owned();
        let tensor =
            Tensor::from_array(([1_usize, num_frames, feat_dim], flat)).map_err(|err| {
                InferenceError::SessionRun {
                    stage: "speaker_embed_input",
                    reason: err.to_string(),
                }
            })?;

        let outputs = self
            .session
            .run(ort::inputs![input_name => tensor])
            .map_err(|err| InferenceError::SessionRun {
                stage: "speaker_embed_run",
                reason: err.to_string(),
            })?;

        let (_, emb) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "speaker_embed_output",
                    reason: err.to_string(),
                })?;

        Ok(l2_normalize(emb).unwrap_or_else(|| emb.to_vec()))
    }
}

/// ONNX Runtime `Conv-TasNet` 2-speaker overlap separator (`DirectML` / `CUDA` -> `CPU` fallback).
#[derive(Debug)]
pub struct OnnxConvTasNetSeparator {
    session: Session,
    active_ep: ExecutionProvider,
}

impl OnnxConvTasNetSeparator {
    /// Loads `convtasnet_16k.onnx` using the overlap-separation execution provider policy.
    pub fn load(
        model_path: &Path,
        requested_ep: ExecutionProvider,
    ) -> Result<Self, InferenceError> {
        let plan = resolve_execution_provider(OVERLAP_SEPARATION_PROFILE_ID, requested_ep);
        let (session, active_ep) = build_session(model_path, &plan)?;
        Ok(Self { session, active_ep })
    }

    /// Returns the actually active ONNX Runtime execution provider for this separator.
    pub const fn active_ep(&self) -> ExecutionProvider {
        self.active_ep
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

        let input_name = self
            .session
            .inputs()
            .first()
            .map_or("mix", ort::value::Outlet::name)
            .to_owned();
        let tensor = Tensor::from_array(([1_usize, chunk_16k.len()], chunk_16k.to_vec())).map_err(
            |err| InferenceError::SessionRun {
                stage: "convtasnet_input",
                reason: err.to_string(),
            },
        )?;

        let outputs = self
            .session
            .run(ort::inputs![input_name => tensor])
            .map_err(|err| InferenceError::SessionRun {
                stage: "convtasnet_run",
                reason: err.to_string(),
            })?;

        let (shape, data) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "convtasnet_output",
                    reason: err.to_string(),
                })?;

        split_two_channel_output(shape, data, chunk_16k.len())
    }
}

fn split_two_channel_output(
    shape: &[i64],
    data: &[f32],
    expected_len: usize,
) -> Result<[Vec<f32>; 2], InferenceError> {
    // Expected Conv-TasNet output shape: [1, 2, T] or [2, T].
    let (channels, samples) = match shape {
        [1, 2, t] | [2, t] => (2_usize, usize::try_from(*t).unwrap_or(expected_len)),
        [1, t, 2] | [t, 2] => {
            let t_len = usize::try_from(*t).unwrap_or(expected_len);
            let mut ch0 = Vec::with_capacity(t_len);
            let mut ch1 = Vec::with_capacity(t_len);
            for pair in data.as_chunks::<2>().0.iter().take(t_len) {
                ch0.push(pair[0]);
                ch1.push(pair[1]);
            }
            return Ok([peak_normalize(ch0), peak_normalize(ch1)]);
        }
        _ => {
            return Err(InferenceError::SessionRun {
                stage: "convtasnet_output_shape",
                reason: format!("unexpected Conv-TasNet output shape {shape:?}"),
            });
        }
    };

    if channels != 2 || data.len() < 2 * samples {
        return Err(InferenceError::SessionRun {
            stage: "convtasnet_output_len",
            reason: format!(
                "expected at least {} samples for 2 channels, got {}",
                2 * samples,
                data.len()
            ),
        });
    }

    let ch0 = peak_normalize(data[..samples].to_vec());
    let ch1 = peak_normalize(data[samples..2 * samples].to_vec());
    Ok([ch0, ch1])
}

fn peak_normalize(mut audio: Vec<f32>) -> Vec<f32> {
    let peak = audio.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    if peak > 1e-4 {
        let gain = 0.5 / peak;
        for sample in &mut audio {
            *sample *= gain;
        }
    }
    audio
}

/// Two-stage remote speaker diarizer with optional overlap-gated `Conv-TasNet` separation.
pub struct RemoteDiarizer {
    segmenter: Option<Box<dyn SpeakerSegmenter>>,
    embedder: Option<Box<dyn SpeakerEmbedder>>,
    separator: Option<Box<dyn OverlapSeparator>>,
    clusterer: SpeakerClusterer,
    separation_ep: Option<ExecutionProvider>,
}

impl std::fmt::Debug for RemoteDiarizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteDiarizer")
            .field("diarization_active", &self.is_diarization_active())
            .field("separation_active", &self.is_separation_active())
            .field("separation_ep", &self.separation_ep)
            .field("speaker_count", &self.clusterer.speaker_count())
            .finish_non_exhaustive()
    }
}

impl RemoteDiarizer {
    /// Creates a disabled diarizer that passes remote audio through as `SpeakerLabel::Remote`.
    pub fn disabled() -> Self {
        Self {
            segmenter: None,
            embedder: None,
            separator: None,
            clusterer: SpeakerClusterer::default(),
            separation_ep: None,
        }
    }

    /// Constructs a [`RemoteDiarizer`] from explicit pluggable components (ideal for unit tests).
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
                info!(dir = %dir.display(), "loaded remote diarization pack on CPU");
            } else {
                warn!(
                    dir = %dir.display(),
                    "remote diarization pack directory incomplete; continuing without diarization"
                );
            }
        }

        let mut separator: Option<Box<dyn OverlapSeparator>> = None;
        let mut separation_ep: Option<ExecutionProvider> = None;

        if enable_separation
            && segmenter.is_some()
            && let Some(dir) = separation_dir
        {
            let sep_path = dir.join(CONVTASNET_MODEL_FILE);
            if sep_path.is_file() {
                match OnnxConvTasNetSeparator::load(&sep_path, requested_ep) {
                    Ok(sep) => {
                        separation_ep = Some(sep.active_ep());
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
        })
    }

    /// Returns `true` when remote speaker diarization (`pyannote` + `3dspeaker`) is active.
    pub fn is_diarization_active(&self) -> bool {
        self.segmenter.is_some() && self.embedder.is_some()
    }

    /// Returns `true` when overlap-gated 2-speaker `Conv-TasNet` separation is active.
    pub fn is_separation_active(&self) -> bool {
        self.is_diarization_active() && self.separator.is_some()
    }

    /// Resets session-local speaker clusters between sessions.
    pub fn reset(&mut self) {
        self.clusterer.reset();
    }

    /// Processes a remote 16 kHz speech window starting at `start_sample` and returns
    /// one or two attributed [`RemoteSegment`]s.
    pub fn process_window(
        &mut self,
        start_sample: usize,
        audio_16k: &[f32],
    ) -> Result<Vec<RemoteSegment>, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(Vec::new());
        }

        let end_sample = start_sample.saturating_add(audio_16k.len());

        if !self.is_diarization_active() {
            return Ok(vec![RemoteSegment {
                start_sample,
                end_sample,
                speaker: SpeakerLabel::Remote,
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
            OverlapState::SingleSpeaker => {
                let speaker = self.identify_speaker(audio_16k)?;
                Ok(vec![RemoteSegment {
                    start_sample,
                    end_sample,
                    speaker,
                    overlap: false,
                    audio: audio_16k.to_vec(),
                }])
            }
            OverlapState::TwoSpeakerOverlap => {
                if self.separator.is_some() {
                    let [track_a, track_b] = self.separate_in_chunks(audio_16k)?;
                    let speaker_a = self.identify_speaker(&track_a)?;
                    let speaker_b = self.identify_speaker(&track_b)?;
                    Ok(vec![
                        RemoteSegment {
                            start_sample,
                            end_sample,
                            speaker: speaker_a,
                            overlap: true,
                            audio: track_a,
                        },
                        RemoteSegment {
                            start_sample,
                            end_sample,
                            speaker: speaker_b,
                            overlap: true,
                            audio: track_b,
                        },
                    ])
                } else {
                    let speaker = self
                        .identify_speaker(audio_16k)
                        .unwrap_or(SpeakerLabel::Remote);
                    Ok(vec![RemoteSegment {
                        start_sample,
                        end_sample,
                        speaker,
                        overlap: true,
                        audio: audio_16k.to_vec(),
                    }])
                }
            }
            OverlapState::MultiSpeakerOverlap => Ok(vec![RemoteSegment {
                start_sample,
                end_sample,
                speaker: SpeakerLabel::Remote,
                overlap: true,
                audio: audio_16k.to_vec(),
            }]),
        }
    }

    fn identify_speaker(&mut self, audio_16k: &[f32]) -> Result<SpeakerLabel, InferenceError> {
        let Some(embedder) = self.embedder.as_mut() else {
            return Ok(SpeakerLabel::Remote);
        };
        let emb = embedder.extract_embedding(audio_16k)?;
        Ok(self.clusterer.assign_speaker(&emb))
    }

    fn separate_in_chunks(&mut self, audio_16k: &[f32]) -> Result<[Vec<f32>; 2], InferenceError> {
        let separator = self
            .separator
            .as_mut()
            .expect("separator checked before calling");
        let mut track_a = Vec::with_capacity(audio_16k.len());
        let mut track_b = Vec::with_capacity(audio_16k.len());

        for chunk in audio_16k.chunks(CONVTASNET_CHUNK_SAMPLES) {
            let [part_a, part_b] = separator.separate_two_speakers(chunk)?;
            track_a.extend_from_slice(&part_a);
            track_b.extend_from_slice(&part_b);
        }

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

    struct StubTwoSpeakerSeparator {
        calls: usize,
    }
    impl OverlapSeparator for StubTwoSpeakerSeparator {
        fn separate_two_speakers(
            &mut self,
            chunk_16k: &[f32],
        ) -> Result<[Vec<f32>; 2], InferenceError> {
            self.calls += 1;
            let len = chunk_16k.len();
            assert!(
                len <= CONVTASNET_CHUNK_SAMPLES,
                "separator must be fed <= 4s chunks"
            );
            Ok([vec![0.25_f32; len], vec![-0.25_f32; len]])
        }
    }

    #[test]
    fn speaker_clusterer_assigns_deterministic_remote_speaker_ids() {
        let mut clusterer = SpeakerClusterer::new(0.75);
        assert_eq!(
            clusterer.assign_speaker(&[1.0, 0.0, 0.0]),
            SpeakerLabel::RemoteSpeaker(1)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.0, 1.0, 0.0]),
            SpeakerLabel::RemoteSpeaker(2)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.98, 0.05, 0.0]),
            SpeakerLabel::RemoteSpeaker(1)
        );
        assert_eq!(
            clusterer.assign_speaker(&[0.05, 0.99, 0.0]),
            SpeakerLabel::RemoteSpeaker(2)
        );
        assert_eq!(clusterer.speaker_count(), 2);

        clusterer.reset();
        assert_eq!(clusterer.speaker_count(), 0);
    }

    #[test]
    fn disabled_diarizer_returns_single_remote_segment() {
        let mut diarizer = RemoteDiarizer::disabled();
        assert!(!diarizer.is_diarization_active());
        assert!(!diarizer.is_separation_active());

        let audio = vec![0.1_f32; 3_200];
        let segs = diarizer.process_window(1_000, &audio).expect("process");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].start_sample, 1_000);
        assert_eq!(segs[0].end_sample, 4_200);
        assert_eq!(segs[0].speaker, SpeakerLabel::Remote);
        assert!(!segs[0].overlap);
    }

    #[test]
    fn single_speaker_diarizer_clusters_two_distinct_remote_speakers() {
        let mut diarizer = RemoteDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::SingleSpeaker))),
            Some(Box::new(PolarityEmbedder)),
            None,
            SpeakerClusterer::default(),
        );
        assert!(diarizer.is_diarization_active());
        assert!(!diarizer.is_separation_active());

        let spk1 = diarizer
            .process_window(0, &vec![0.2_f32; 4_000])
            .expect("spk1");
        let spk2 = diarizer
            .process_window(4_000, &vec![-0.2_f32; 4_000])
            .expect("spk2");
        let spk1_again = diarizer
            .process_window(8_000, &vec![0.3_f32; 4_000])
            .expect("spk1 again");

        assert_eq!(spk1[0].speaker, SpeakerLabel::RemoteSpeaker(1));
        assert!(!spk1[0].overlap);
        assert_eq!(spk2[0].speaker, SpeakerLabel::RemoteSpeaker(2));
        assert!(!spk2[0].overlap);
        assert_eq!(spk1_again[0].speaker, SpeakerLabel::RemoteSpeaker(1));
    }

    #[test]
    fn two_speaker_overlap_with_separator_chunks_at_4s_and_yields_two_overlap_segments() {
        let mut diarizer = RemoteDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::TwoSpeakerOverlap))),
            Some(Box::new(PolarityEmbedder)),
            Some(Box::new(StubTwoSpeakerSeparator { calls: 0 })),
            SpeakerClusterer::default(),
        );
        assert!(diarizer.is_separation_active());

        // 5 seconds of overlapping audio -> forces two Conv-TasNet chunks (4 s + 1 s).
        let overlap_audio = vec![0.1_f32; 80_000];
        let segs = diarizer
            .process_window(16_000, &overlap_audio)
            .expect("separate 2-speaker overlap");

        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].speaker, SpeakerLabel::RemoteSpeaker(1));
        assert_eq!(segs[1].speaker, SpeakerLabel::RemoteSpeaker(2));
        assert!(segs[0].overlap);
        assert!(segs[1].overlap);
        assert_eq!(segs[0].audio.len(), 80_000);
        assert_eq!(segs[1].audio.len(), 80_000);
        assert_eq!(segs[0].start_sample, 16_000);
        assert_eq!(segs[0].end_sample, 96_000);
    }

    #[test]
    fn two_speaker_overlap_without_separator_degrades_to_single_overlap_segment() {
        let mut diarizer = RemoteDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::TwoSpeakerOverlap))),
            Some(Box::new(PolarityEmbedder)),
            None,
            SpeakerClusterer::default(),
        );

        let segs = diarizer
            .process_window(0, &vec![0.1_f32; 16_000])
            .expect("degrade 2-speaker overlap");
        assert_eq!(segs.len(), 1);
        assert!(segs[0].overlap);
        assert_eq!(segs[0].speaker, SpeakerLabel::RemoteSpeaker(1));
    }

    #[test]
    fn three_speaker_overlap_degrades_cleanly_even_when_separator_installed() {
        let mut diarizer = RemoteDiarizer::with_components(
            Some(Box::new(FixedSegmenter(OverlapState::MultiSpeakerOverlap))),
            Some(Box::new(PolarityEmbedder)),
            Some(Box::new(StubTwoSpeakerSeparator { calls: 0 })),
            SpeakerClusterer::default(),
        );

        let segs = diarizer
            .process_window(500, &vec![0.1_f32; 16_000])
            .expect("degrade 3+ speaker overlap");
        assert_eq!(segs.len(), 1);
        assert!(segs[0].overlap);
        assert_eq!(segs[0].speaker, SpeakerLabel::Remote);
    }
}
