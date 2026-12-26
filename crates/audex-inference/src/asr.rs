//! Multi-profile ONNX Runtime ASR engine supporting all 11 pinned catalog profiles:
//! - Streaming Zipformer transducers (`streaming-bilingual-zh-en`, `streaming-en`)
//! - `SenseVoice` CTC (`sense-voice-cjk-en`)
//! - Moonshine Base seq2seq (`moonshine-base-en`)
//! - Whisper Base INT8 & FP32 (`whisper-base-int8`, `whisper-base-fp32-gpu`)
//! - Distil-Whisper Large v3.5 FP32 (`distil-whisper-large-v3.5-fp32-gpu`)
//! - Whisper Large v3 FP32 (`whisper-large-v3-fp32-gpu`)
//! - Parakeet-TDT 0.6B v2 & v3 (`parakeet-tdt-0.6b-v2-int8`, `parakeet-tdt-0.6b-v3-int8`)
//! - NVIDIA Canary 1B v2 `FastConformer` + Transformer AED (`canary-1b-v2-int8`)
//!
//! Maintains strictly independent per-source (`Mic` vs `System`) streaming/chunked state
//! and routes both `Mic` and `System` utterances through [`SpeakerDiarizer`] when enabled.

use std::borrow::Cow;
use std::fs;
use std::path::Path;

use audex_core::catalog::{ExecutionProvider, ModelKind, find_profile};
use audex_core::pipeline::{
    VAD_ONSET_CONSECUTIVE_FRAMES, VAD_ONSET_PROB_THRESHOLD, VAD_SUSTAIN_PROB_THRESHOLD,
    is_non_speech_or_degenerate_repetition,
};
use audex_core::ports::AudioSource;
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorElementType, TensorRef, ValueType};
use serde_json::Value;
use tracing::{debug, warn};

use crate::diarization::SpeakerDiarizer;
use crate::features::{
    FbankConfig, TextTokenizer, WindowKind, apply_cmvn_flat, argmax_f32, extract_kaldi_fbank_flat,
    extract_whisper_log_mel,
};
use crate::ipc::{IpcAudioChunk, WorkerResponse};
use crate::runtime::{
    CANARY_1B_V2_PROFILE_ID, DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID, InferenceError,
    PARAKEET_TDT_V2_PROFILE_ID, PARAKEET_TDT_V3_PROFILE_ID, ResolvedEpPlan,
    WHISPER_FP32_PROFILE_ID, WHISPER_LARGE_V3_FP32_PROFILE_ID, build_session,
    build_session_with_fallback_chain, resolve_execution_provider,
    resolve_whisper_fp32_ep_plan_live, session_run_err,
};
use crate::vad::compute_rms;

/// Streaming increment size for Zipformer profiles (`160 ms` at 16 kHz).
pub const STREAMING_CHUNK_SAMPLES: usize = 2_560;

/// Rolling partial cadence for chunked ASR profiles (`800 ms` at 16 kHz).
pub const CHUNKED_PARTIAL_STRIDE_SAMPLES: usize = 12_800;

/// Trailing silence duration (`640 ms` at 16 kHz) that triggers utterance finalization.
pub const ENDPOINT_SILENCE_SAMPLES: usize = 10_240;

/// Maximum buffered utterance length (`15 s` at 16 kHz) before forced finalization.
pub const MAX_UTTERANCE_SAMPLES: usize = 240_000;

/// Minimum speech duration (`160 ms` at 16 kHz) required to run chunked ASR.
const MIN_UTTERANCE_SAMPLES: usize = 2_560;

/// Rolling pre-roll buffer retained immediately before confirmed VAD onset (`3 * 512` = `96 ms`
/// at 16 kHz) so opening consonants and syllables are preserved without pulling in earlier fan noise.
const PRE_ROLL_MAX_SAMPLES: usize = 3 * 512;

/// Minimum consecutive VAD-onset samples (`4 * 512` = `128 ms` at 16 kHz) required to confirm
/// speech onset and open an utterance on a channel.
const SPEECH_ONSET_MIN_SAMPLES: usize = VAD_ONSET_CONSECUTIVE_FRAMES * 512;

/// Minimum RMS energy sanity floor preventing digital silence with bogus VAD flags from
/// opening or sustaining an utterance.
const MIN_SPEECH_RMS_SANITY: f32 = 0.002;

/// Minimum consecutive identical non-special tokens that trigger autoregressive decoder early-stop.
const TOKEN_LOOP_SINGLE_REPEAT: usize = 6;

/// Token n-gram length bounds (`2..=8`) and repetition count (`>= 4`) for decoder early-stop.
const TOKEN_LOOP_MIN_NGRAM: usize = 2;
const TOKEN_LOOP_MAX_NGRAM: usize = 8;
const TOKEN_LOOP_NGRAM_REPEATS: usize = 4;

/// Softmax probability threshold on Whisper's `<|nospeech|>` token at decoder step 0 above
/// which decoding aborts immediately to suppress non-speech hallucinations.
pub const WHISPER_NOSPEECH_THRESHOLD: f32 = 0.60;

const KALDI_HOP_SAMPLES: usize = 160;
const KALDI_WIN_SAMPLES: usize = 400;
const KALDI_FEAT_DIM: usize = 80;
const DEFAULT_ZIPFORMER_T: usize = 39;
const DEFAULT_ZIPFORMER_DECODE_CHUNK_LEN: usize = 32;
const DEFAULT_ZIPFORMER_PAD_LENGTH: usize = 7;
const MAX_TDT_SYMBOLS_PER_STEP: usize = 8;

/// Cached dynamic tensor value held across streaming encoder or autoregressive decoder steps.
#[derive(Debug, Clone, PartialEq)]
enum TensorState {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
}

impl TensorState {
    fn from_shape_and_type(shape: Vec<usize>, ty: TensorElementType) -> Option<Self> {
        let numel: usize = shape.iter().copied().product();
        match ty {
            TensorElementType::Float32 => Some(Self::F32 {
                shape,
                data: vec![0.0_f32; numel],
            }),
            TensorElementType::Int64 => Some(Self::I64 {
                shape,
                data: vec![0_i64; numel],
            }),
            _ => None,
        }
    }

    fn zeros_for_outlet(outlet: &Outlet, dynamic_dim: usize) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
        let dims: Vec<usize> = shape
            .iter()
            .map(|&d| {
                if d < 0 {
                    dynamic_dim
                } else {
                    usize::try_from(d).unwrap_or(1)
                }
            })
            .collect();
        Self::from_shape_and_type(dims, *ty)
    }

    fn zeros_for_kv_cache_outlet(outlet: &Outlet) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
        let dims = resolve_kv_cache_shape(shape);
        Self::from_shape_and_type(dims, *ty)
    }

    fn zeros_for_zipformer_outlet(
        outlet: &Outlet,
        left_context_len: Option<usize>,
    ) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
        let dims = resolve_zipformer_state_shape(outlet.name(), shape, left_context_len);
        Self::from_shape_and_type(dims, *ty)
    }

    /// Borrows this tensor state as a zero-copy [`SessionInputValue`] view.
    fn as_input_value(&self) -> Result<SessionInputValue<'_>, InferenceError> {
        match self {
            Self::F32 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(session_run_err("state_tensor_f32"))
            }
            Self::I64 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(session_run_err("state_tensor_i64"))
            }
        }
    }

    /// Creates an owned [`DynValue`] copy of this initial tensor state for ORT [`IoBinding`].
    fn to_owned_dyn_value(&self) -> Result<DynValue, InferenceError> {
        match self {
            Self::F32 { shape, data } => Tensor::from_array((shape.clone(), data.clone()))
                .map(ort::value::Value::into_dyn)
                .map_err(session_run_err("iobinding_init_kv_f32")),
            Self::I64 { shape, data } => Tensor::from_array((shape.clone(), data.clone()))
                .map(ort::value::Value::into_dyn)
                .map_err(session_run_err("iobinding_init_kv_i64")),
        }
    }

    /// Updates shape and data in place, reusing existing `Vec` capacity across decoder steps.
    fn update_from_output(&mut self, output: &ort::value::DynValue) -> Result<(), InferenceError> {
        match self {
            Self::F32 { shape, data } => {
                let (out_shape, slice) = output
                    .try_extract_tensor::<f32>()
                    .map_err(session_run_err("extract_state_f32"))?;
                shape.clear();
                shape.extend(out_shape.iter().map(|&d| usize::try_from(d).unwrap_or(0)));
                data.clear();
                data.extend_from_slice(slice);
            }
            Self::I64 { shape, data } => {
                let (out_shape, slice) = output
                    .try_extract_tensor::<i64>()
                    .map_err(session_run_err("extract_state_i64"))?;
                shape.clear();
                shape.extend(out_shape.iter().map(|&d| usize::try_from(d).unwrap_or(0)));
                data.clear();
                data.extend_from_slice(slice);
            }
        }
        Ok(())
    }
}

/// Resolves initial KV-cache tensor dimensions from an ONNX outlet shape:
/// axis `0` (batch) always resolves dynamic dims to `1`, while dynamic sequence axes (`>= 1`)
/// resolve to `0` so 4D KV caches initialize to `[1, num_heads, 0, head_dim]`.
fn resolve_kv_cache_shape(shape: &[i64]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .map(|(axis, &d)| {
            if d < 0 {
                usize::from(axis == 0)
            } else {
                usize::try_from(d).unwrap_or(1)
            }
        })
        .collect()
}

/// Resolves initial streaming Zipformer encoder state dimensions from an ONNX outlet shape
/// and optional `left_context_len` metadata.
fn resolve_zipformer_state_shape(
    name: &str,
    shape: &[i64],
    left_context_len: Option<usize>,
) -> Vec<usize> {
    let is_kv_cache = name.contains("cached_key") || name.contains("cached_val");
    shape
        .iter()
        .enumerate()
        .map(|(axis, &d)| {
            if d >= 0 {
                usize::try_from(d).unwrap_or(1)
            } else if is_kv_cache && shape.len() == 4 && axis == 1 {
                left_context_len.unwrap_or(0)
            } else {
                1
            }
        })
        .collect()
}

/// Extracts complete Kaldi fbank frames (`snip_edges = true`) from `fbank_tail + new_samples`,
/// draining exact `num_frames * hop_len` samples so zero frames are duplicated or skipped
/// across consecutive streaming chunks.
fn extract_streaming_fbank_frames(
    fbank_tail: &mut Vec<f32>,
    new_samples: &[f32],
) -> (Vec<f32>, usize, usize) {
    if !new_samples.is_empty() {
        fbank_tail.extend_from_slice(new_samples);
    }
    let cfg = FbankConfig {
        snip_edges: true,
        ..FbankConfig::default()
    };
    let (flat, num_frames, feat_dim) = extract_kaldi_fbank_flat(fbank_tail, &cfg);
    if num_frames > 0 {
        let consume = (num_frames * KALDI_HOP_SAMPLES).min(fbank_tail.len());
        fbank_tail.drain(..consume);
    }
    (flat, num_frames, feat_dim)
}

const fn is_sentence_terminator(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '。' | '！' | '？')
}

fn is_sentence_start_passthrough(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\''
                | '\u{2018}'
                | '\u{2019}'
                | '\u{201C}'
                | '\u{201D}'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '<'
                | '>'
                | '「'
                | '」'
                | '『'
                | '』'
                | '（'
                | '）'
                | '【'
                | '】'
                | '《'
                | '》'
                | '〈'
                | '〉'
        )
}

const fn is_apostrophe(ch: char) -> bool {
    matches!(ch, '\'' | '\u{2019}')
}

const fn is_word_boundary_blocker(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn is_pronoun_i_word(word: &str) -> bool {
    if word.eq_ignore_ascii_case("i") {
        return true;
    }
    let Some(rest) = word
        .strip_prefix(['I', 'i'])
        .and_then(|s| s.strip_prefix(['\'', '\u{2019}']))
    else {
        return false;
    };
    rest.eq_ignore_ascii_case("m")
        || rest.eq_ignore_ascii_case("ll")
        || rest.eq_ignore_ascii_case("ve")
        || rest.eq_ignore_ascii_case("d")
}

/// Normalizes all-uppercase ASCII English tokens emitted by streaming Zipformer BPE models
/// (`streaming-bilingual-zh-en` and `streaming-en`) into natural sentence case.
///
/// Capitalizes the first ASCII alphabetic letter at utterance start and after sentence-ending
/// punctuation (`.`, `!`, `?`, `。`, `！`, `？`), capitalizes the standalone pronoun `I` and
/// contractions (`I'm`, `I'll`, `I've`, `I'd`), and lowercases ordinary all-caps English words
/// while preserving CJK characters, digits, spacing, and punctuation verbatim.
pub fn normalize_zipformer_english_casing(text: &str) -> String {
    if !text.bytes().any(|b| b.is_ascii_uppercase()) {
        return text.to_owned();
    }

    let mut out = String::with_capacity(text.len());
    let mut at_sentence_start = true;
    let mut prev_char: Option<char> = None;
    let mut idx = 0_usize;

    while let Some(ch) = text[idx..].chars().next() {
        if ch.is_ascii_alphabetic() {
            let start = idx;
            let mut end = idx + ch.len_utf8();
            while let Some(next) = text[end..].chars().next() {
                if next.is_ascii_alphabetic() {
                    end += next.len_utf8();
                } else if is_apostrophe(next) {
                    let after_apos = end + next.len_utf8();
                    if text[after_apos..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphabetic())
                    {
                        end = after_apos;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            let word = &text[start..end];
            let next_char = text[end..].chars().next();
            let standalone = !prev_char.is_some_and(is_word_boundary_blocker)
                && !next_char.is_some_and(is_word_boundary_blocker);
            let capitalize_first = at_sentence_start || (standalone && is_pronoun_i_word(word));

            for (pos, wc) in word.chars().enumerate() {
                if pos == 0 && capitalize_first {
                    out.push(wc.to_ascii_uppercase());
                } else {
                    out.push(wc.to_ascii_lowercase());
                }
            }

            at_sentence_start = false;
            prev_char = word.chars().last();
            idx = end;
        } else {
            out.push(ch);
            if is_sentence_terminator(ch) {
                at_sentence_start = true;
            } else if !is_sentence_start_passthrough(ch) {
                at_sentence_start = false;
            }
            prev_char = Some(ch);
            idx += ch.len_utf8();
        }
    }

    out
}

fn decode_zipformer_tokens(tokenizer: &TextTokenizer, tokens: &[i64]) -> String {
    normalize_zipformer_english_casing(&tokenizer.decode_ids(tokens))
}

#[derive(Debug, Clone)]
struct ZipformerStateSpec {
    input_name: String,
    output_index: usize,
    initial: TensorState,
}

/// Per-stream recurrent transducer state for streaming Zipformer models.
#[derive(Debug, Clone)]
struct ZipformerStreamState {
    encoder_states: Vec<TensorState>,
    hyp_tokens: Vec<i64>,
    context_size: usize,
    blank_id: i64,
    fbank_tail: Vec<f32>,
    feature_queue: Vec<f32>,
}

impl ZipformerStreamState {
    fn from_model(model: &ZipformerModel) -> Self {
        Self {
            encoder_states: model
                .state_specs
                .iter()
                .map(|s| s.initial.clone())
                .collect(),
            hyp_tokens: Vec::new(),
            context_size: model.context_size,
            blank_id: 0,
            fbank_tail: Vec::new(),
            feature_queue: Vec::new(),
        }
    }

    fn reset(&mut self, model: &ZipformerModel) {
        self.encoder_states.clear();
        self.encoder_states
            .extend(model.state_specs.iter().map(|s| s.initial.clone()));
        self.hyp_tokens.clear();
        self.fbank_tail.clear();
        self.feature_queue.clear();
    }

    fn decoder_context(&self) -> Vec<i64> {
        let mut ctx = vec![self.blank_id; self.context_size];
        let take = self.hyp_tokens.len().min(self.context_size);
        let start_src = self.hyp_tokens.len() - take;
        let start_dst = self.context_size - take;
        ctx[start_dst..].copy_from_slice(&self.hyp_tokens[start_src..]);
        ctx
    }
}

struct ZipformerModel {
    encoder: Session,
    decoder: Session,
    joiner: Session,
    tokenizer: TextTokenizer,
    active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
    chunk_t: usize,
    decode_chunk_len: usize,
    pad_length: usize,
    context_size: usize,
    encoder_has_x_lens: bool,
    state_specs: Vec<ZipformerStateSpec>,
    decoder_in_name: String,
    joiner_in0_name: String,
    joiner_in1_name: String,
}

impl ZipformerModel {
    fn load(
        model_dir: &Path,
        encoder_file: &str,
        decoder_file: &str,
        joiner_file: &str,
        tokens_file: &str,
        plan: &ResolvedEpPlan,
    ) -> Result<Self, InferenceError> {
        let single_thread_plan = plan.clone().with_intra_threads(1);
        let enc_built = build_session(&model_dir.join(encoder_file), plan)?;
        let dec_built = build_session(&model_dir.join(decoder_file), &single_thread_plan)?;
        let join_built = build_session(&model_dir.join(joiner_file), &single_thread_plan)?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join(tokens_file))?;

        let fallback_reason = enc_built
            .fallback_reason
            .or(dec_built.fallback_reason)
            .or(join_built.fallback_reason);

        let encoder = enc_built.session;
        let decoder = dec_built.session;
        let joiner = join_built.session;

        let meta_usize = |key: &str| -> Option<usize> {
            encoder
                .metadata()
                .ok()
                .and_then(|m| m.custom(key))
                .and_then(|raw| raw.trim().parse::<usize>().ok())
        };
        let static_x_t = encoder
            .inputs()
            .iter()
            .find(|o| o.name() == "x")
            .and_then(|o| match o.dtype() {
                ValueType::Tensor { shape, .. } => shape
                    .get(1)
                    .copied()
                    .and_then(|d| usize::try_from(d).ok())
                    .filter(|&n| n > 0),
                _ => None,
            });
        let left_context_len = meta_usize("left_context_len");
        let pad_length = meta_usize("pad_length").unwrap_or(DEFAULT_ZIPFORMER_PAD_LENGTH);
        let chunk_t = meta_usize("T")
            .or(static_x_t)
            .unwrap_or(DEFAULT_ZIPFORMER_T)
            .max(1);
        let decode_chunk_len = meta_usize("decode_chunk_len")
            .unwrap_or_else(|| {
                chunk_t
                    .saturating_sub(pad_length)
                    .max(1)
                    .min(DEFAULT_ZIPFORMER_DECODE_CHUNK_LEN.min(chunk_t))
            })
            .clamp(1, chunk_t);

        let encoder_has_x_lens = encoder.inputs().iter().any(|o| o.name() == "x_lens");
        let enc_out_names: Vec<String> = encoder
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut state_specs = Vec::new();
        let mut positional_idx = 0_usize;
        for outlet in encoder.inputs() {
            let name = outlet.name();
            if name == "x" || name == "x_lens" {
                continue;
            }
            if let Some(initial) = TensorState::zeros_for_zipformer_outlet(outlet, left_context_len)
            {
                let new_name = format!("new_{name}");
                let out_name = format!("{name}_out");
                let output_index = enc_out_names
                    .iter()
                    .position(|n| n == &new_name || n == &out_name || n == name)
                    .unwrap_or_else(|| {
                        (positional_idx + 1).min(enc_out_names.len().saturating_sub(1))
                    });
                state_specs.push(ZipformerStateSpec {
                    input_name: name.to_owned(),
                    output_index,
                    initial,
                });
                positional_idx += 1;
            }
        }

        let context_size = decoder
            .inputs()
            .first()
            .and_then(|o| match o.dtype() {
                ValueType::Tensor { shape, .. } => {
                    shape.last().copied().and_then(|d| usize::try_from(d).ok())
                }
                _ => None,
            })
            .filter(|&n| n > 0)
            .unwrap_or(2);
        let decoder_in_name = decoder
            .inputs()
            .first()
            .map_or("y", Outlet::name)
            .to_owned();
        let joiner_in0_name = joiner
            .inputs()
            .first()
            .map_or("encoder_out", Outlet::name)
            .to_owned();
        let joiner_in1_name = joiner
            .inputs()
            .get(1)
            .map_or("decoder_out", Outlet::name)
            .to_owned();

        Ok(Self {
            encoder,
            decoder,
            joiner,
            tokenizer,
            active_ep: enc_built.active_ep,
            fallback_reason,
            chunk_t,
            decode_chunk_len,
            pad_length,
            context_size,
            encoder_has_x_lens,
            state_specs,
            decoder_in_name,
            joiner_in0_name,
            joiner_in1_name,
        })
    }

    fn new_stream_state(&self) -> ZipformerStreamState {
        ZipformerStreamState::from_model(self)
    }

    fn decode_chunk(
        &mut self,
        state: &mut ZipformerStreamState,
        samples_16k: &[f32],
    ) -> Result<String, InferenceError> {
        if !samples_16k.is_empty() {
            let (flat, num_frames, feat_dim) =
                extract_streaming_fbank_frames(&mut state.fbank_tail, samples_16k);
            if num_frames > 0 && feat_dim == KALDI_FEAT_DIM {
                state.feature_queue.extend_from_slice(&flat);
            }
        }

        self.drain_ready_windows(state)?;
        Ok(decode_zipformer_tokens(&self.tokenizer, &state.hyp_tokens))
    }

    fn finalize_stream(
        &mut self,
        state: &mut ZipformerStreamState,
        tail_samples: &[f32],
    ) -> Result<String, InferenceError> {
        if !tail_samples.is_empty() {
            let (flat, num_frames, feat_dim) =
                extract_streaming_fbank_frames(&mut state.fbank_tail, tail_samples);
            if num_frames > 0 && feat_dim == KALDI_FEAT_DIM {
                state.feature_queue.extend_from_slice(&flat);
            }
        }

        // Append trailing silence so final syllables are flushed through the lookahead window.
        let tail_zeros = vec![0.0_f32; self.pad_length * KALDI_HOP_SAMPLES + KALDI_WIN_SAMPLES];
        let (flat, num_frames, feat_dim) =
            extract_streaming_fbank_frames(&mut state.fbank_tail, &tail_zeros);
        if num_frames > 0 && feat_dim == KALDI_FEAT_DIM {
            state.feature_queue.extend_from_slice(&flat);
        }

        self.drain_ready_windows(state)?;

        let rem_frames = state.feature_queue.len() / KALDI_FEAT_DIM;
        if rem_frames > 0 {
            let needed = self.chunk_t * KALDI_FEAT_DIM;
            state.feature_queue.resize(needed, 0.0);
            let window = std::mem::take(&mut state.feature_queue);
            self.run_encoder_window(state, &window, self.chunk_t)?;
        }

        Ok(decode_zipformer_tokens(&self.tokenizer, &state.hyp_tokens))
    }

    fn drain_ready_windows(
        &mut self,
        state: &mut ZipformerStreamState,
    ) -> Result<(), InferenceError> {
        let window_floats = self.chunk_t * KALDI_FEAT_DIM;
        let stride_floats = self.decode_chunk_len * KALDI_FEAT_DIM;
        let mut offset = 0_usize;

        while offset + window_floats <= state.feature_queue.len() {
            let window = state.feature_queue[offset..offset + window_floats].to_vec();
            if let Err(err) = self.run_encoder_window(state, &window, self.chunk_t) {
                if offset > 0 {
                    state.feature_queue.drain(..offset);
                }
                return Err(err);
            }
            offset += stride_floats;
        }

        if offset > 0 {
            state.feature_queue.drain(..offset);
        }
        Ok(())
    }

    fn run_encoder_window(
        &mut self,
        state: &mut ZipformerStreamState,
        window_flat: &[f32],
        num_frames: usize,
    ) -> Result<(), InferenceError> {
        let x_lens_arr = [i64::try_from(num_frames).unwrap_or(0)];
        let mut enc_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(self.state_specs.len() + 2);
        enc_inputs.push((
            Cow::Borrowed("x"),
            TensorRef::from_array_view(([1_usize, num_frames, KALDI_FEAT_DIM], window_flat))
                .map_err(session_run_err("zipformer_x"))?
                .into(),
        ));
        if self.encoder_has_x_lens {
            enc_inputs.push((
                Cow::Borrowed("x_lens"),
                TensorRef::from_array_view(([1_usize], &x_lens_arr[..]))
                    .map_err(session_run_err("zipformer_x_lens"))?
                    .into(),
            ));
        }
        for (spec, cached) in self.state_specs.iter().zip(state.encoder_states.iter()) {
            enc_inputs.push((
                Cow::Borrowed(spec.input_name.as_str()),
                cached.as_input_value()?,
            ));
        }

        let enc_outputs = self
            .encoder
            .run(enc_inputs)
            .map_err(session_run_err("zipformer_encoder"))?;

        let (enc_shape, enc_data) = enc_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("zipformer_encoder_out"))?;
        let enc_frames = usize::try_from(enc_shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
        let enc_dim = usize::try_from(enc_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
        let enc_owned = enc_data.to_vec();

        for (spec, cached) in self.state_specs.iter().zip(state.encoder_states.iter_mut()) {
            if let Some((_, out_val)) = enc_outputs.iter().nth(spec.output_index) {
                cached.update_from_output(&out_val)?;
            }
        }
        drop(enc_outputs);

        if enc_frames > 0 && enc_dim > 0 {
            self.greedy_transducer_decode(state, &enc_owned, enc_frames, enc_dim)?;
        }

        Ok(())
    }

    fn greedy_transducer_decode(
        &mut self,
        state: &mut ZipformerStreamState,
        enc_out: &[f32],
        enc_frames: usize,
        enc_dim: usize,
    ) -> Result<(), InferenceError> {
        let required = enc_frames.saturating_mul(enc_dim);
        if enc_out.len() < required {
            return Err(InferenceError::SessionRun {
                stage: "zipformer_encoder_out",
                reason: format!(
                    "Zipformer encoder output length {} smaller than required {} ({enc_frames}x{enc_dim})",
                    enc_out.len(),
                    required
                ),
            });
        }

        let mut decoder_out = self.run_decoder(&state.decoder_context())?;

        for t in 0..enc_frames {
            let start = t * enc_dim;
            let frame_slice = &enc_out[start..start + enc_dim];
            let enc_tensor = TensorRef::from_array_view(([1_usize, enc_dim], frame_slice))
                .map_err(session_run_err("zipformer_joiner_enc"))?;
            let dec_tensor =
                TensorRef::from_array_view(([1_usize, decoder_out.len()], decoder_out.as_slice()))
                    .map_err(session_run_err("zipformer_joiner_dec"))?;

            let join_out = self
                .joiner
                .run(ort::inputs![
                    self.joiner_in0_name.as_str() => enc_tensor,
                    self.joiner_in1_name.as_str() => dec_tensor,
                ])
                .map_err(session_run_err("zipformer_joiner"))?;
            let (_, logits) = join_out[0]
                .try_extract_tensor::<f32>()
                .map_err(session_run_err("zipformer_joiner_out"))?;

            let token_id = i64::try_from(argmax_f32(logits)).unwrap_or(0);
            drop(join_out);
            if token_id != state.blank_id {
                state.hyp_tokens.push(token_id);
                decoder_out = self.run_decoder(&state.decoder_context())?;
            }
        }
        Ok(())
    }

    fn run_decoder(&mut self, context: &[i64]) -> Result<Vec<f32>, InferenceError> {
        let tensor = TensorRef::from_array_view(([1_usize, context.len()], context))
            .map_err(session_run_err("zipformer_decoder_in"))?;
        let outputs = self
            .decoder
            .run(ort::inputs![self.decoder_in_name.as_str() => tensor])
            .map_err(session_run_err("zipformer_decoder"))?;
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("zipformer_decoder_out"))?;
        Ok(slice.to_vec())
    }

    fn transcribe_standalone(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        let mut temp_state = self.new_stream_state();
        self.finalize_stream(&mut temp_state, audio_16k)
    }
}

struct SenseVoiceModel {
    session: Session,
    tokenizer: TextTokenizer,
    fbank_cfg: FbankConfig,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    input_specs: Vec<(String, TensorElementType)>,
    active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
}

impl SenseVoiceModel {
    fn load(model_dir: &Path, plan: &ResolvedEpPlan) -> Result<Self, InferenceError> {
        let built = build_session(&model_dir.join("model.int8.onnx"), plan)?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join("tokens.txt"))?;
        let (neg_mean, inv_stddev, fbank_cfg) = read_sensevoice_metadata(&built.session);
        let input_specs = built
            .session
            .inputs()
            .iter()
            .map(|o| {
                let ty = match o.dtype() {
                    ValueType::Tensor { ty, .. } => *ty,
                    _ => TensorElementType::Float32,
                };
                (o.name().to_owned(), ty)
            })
            .collect();

        Ok(Self {
            session: built.session,
            tokenizer,
            fbank_cfg,
            neg_mean,
            inv_stddev,
            input_specs,
            active_ep: built.active_ep,
            fallback_reason: built.fallback_reason,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        let (mut flat, num_frames, feat_dim) = extract_kaldi_fbank_flat(audio_16k, &self.fbank_cfg);
        if num_frames == 0 || feat_dim == 0 {
            return Ok(String::new());
        }
        if !self.neg_mean.is_empty() && !self.inv_stddev.is_empty() {
            apply_cmvn_flat(&mut flat, feat_dim, &self.neg_mean, &self.inv_stddev);
        }

        let x_len_i64 = [i64::try_from(num_frames).unwrap_or(0)];
        let x_len_i32 = [i32::try_from(num_frames).unwrap_or(0)];
        let lang_i64 = [0_i64];
        let lang_i32 = [0_i32];
        let norm_i64 = [14_i64];
        let norm_i32 = [14_i32];

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(self.input_specs.len());
        for (name, ty) in &self.input_specs {
            let val: SessionInputValue<'_> = match name.as_str() {
                "x" => TensorRef::from_array_view(([1_usize, num_frames, feat_dim], &flat[..]))
                    .map_err(session_run_err("sensevoice_x"))?
                    .into(),
                "x_length" => int1_view(&x_len_i32, &x_len_i64, *ty, "sensevoice_x_length")?,
                "language" => int1_view(&lang_i32, &lang_i64, *ty, "sensevoice_language")?,
                "text_norm" => int1_view(&norm_i32, &norm_i64, *ty, "sensevoice_text_norm")?,
                _ => int1_view(&lang_i32, &lang_i64, *ty, "sensevoice_aux")?,
            };
            inputs.push((Cow::Borrowed(name.as_str()), val));
        }

        let outputs = self
            .session
            .run(inputs)
            .map_err(session_run_err("sensevoice_run"))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("sensevoice_logits"))?;

        let vocab = usize::try_from(*shape.last().unwrap_or(&0)).unwrap_or(0);
        if vocab == 0 {
            return Ok(String::new());
        }

        let mut ctc_ids = Vec::new();
        let mut prev_id = -1_i64;
        for frame in logits.chunks_exact(vocab) {
            let id = i64::try_from(argmax_f32(frame)).unwrap_or(0);
            if id != 0 && id != prev_id {
                ctc_ids.push(id);
            }
            prev_id = id;
        }

        Ok(decode_sensevoice_ctc_ids(&self.tokenizer, &ctc_ids))
    }
}

fn is_sensevoice_non_speech_event_tag(piece: &str) -> bool {
    let trimmed = piece.trim();
    trimmed.eq_ignore_ascii_case("<|BGM|>")
        || trimmed.eq_ignore_ascii_case("<|Applause|>")
        || trimmed.eq_ignore_ascii_case("<|Laughter|>")
        || trimmed.eq_ignore_ascii_case("<|Crying|>")
        || trimmed.eq_ignore_ascii_case("<|Sneeze|>")
        || trimmed.eq_ignore_ascii_case("<|Cough|>")
}

/// Inspects `SenseVoice` CTC collapsed token IDs before stripping `<|...|>` control tags.
///
/// Suppresses `<|nospeech|>` unconditionally (case-insensitive) and suppresses non-speech event
/// tags (`<|BGM|>`, `<|Applause|>`, `<|Laughter|>`, `<|Crying|>`, `<|Sneeze|>`, `<|Cough|>`)
/// when no genuine spoken text accompanies them.
pub fn decode_sensevoice_ctc_ids(tokenizer: &TextTokenizer, ctc_ids: &[i64]) -> String {
    let mut has_non_speech_event = false;
    for &id in ctc_ids {
        let Some(piece) = tokenizer.token_piece(id) else {
            continue;
        };
        let trimmed = piece.trim();
        if trimmed.eq_ignore_ascii_case("<|nospeech|>") {
            return String::new();
        }
        if is_sensevoice_non_speech_event_tag(trimmed) {
            has_non_speech_event = true;
        }
    }

    let text = tokenizer.decode_ids(ctc_ids);
    if (has_non_speech_event && !text.chars().any(char::is_alphanumeric))
        || is_non_speech_or_degenerate_repetition(&text)
    {
        return String::new();
    }
    text
}

fn read_sensevoice_metadata(session: &Session) -> (Vec<f32>, Vec<f32>, FbankConfig) {
    let mut cfg = FbankConfig::sense_voice();
    let Ok(meta) = session.metadata() else {
        return (Vec::new(), Vec::new(), cfg);
    };
    let parse_csv = |key: &str| -> Vec<f32> {
        meta.custom(key).map_or_default(|raw| {
            raw.split(',')
                .filter_map(|part| part.trim().parse::<f32>().ok())
                .collect()
        })
    };
    if let Some(norm) = meta.custom("normalize_samples") {
        cfg.sample_scale = if norm.trim() == "1" { 1.0 } else { 32_768.0 };
    }
    if let Some(win) = meta.custom("window_type") {
        cfg.window_kind = match win.trim().to_ascii_lowercase().as_str() {
            "povey" => WindowKind::Povey,
            "hann" | "hanning" => WindowKind::Hann,
            _ => WindowKind::Hamming,
        };
    }
    if let Some(m) = meta
        .custom("lfr_window_size")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        cfg.lfr_m = m;
    }
    if let Some(n) = meta
        .custom("lfr_window_shift")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        cfg.lfr_n = n;
    }
    (parse_csv("neg_mean"), parse_csv("inv_stddev"), cfg)
}

#[derive(Debug, Clone)]
struct WhisperMeta {
    n_mels: usize,
    language_token_ids: Vec<i64>,
    forced_language_token_id: Option<i64>,
    transcribe_token_id: Option<i64>,
    notimestamps_token_id: Option<i64>,
    nospeech_token_id: Option<i64>,
}

#[derive(Debug, Clone)]
enum Seq2SeqKind {
    Moonshine,
    Whisper(WhisperMeta),
}

#[derive(Debug, Clone)]
enum Seq2SeqInputSlot {
    InputIds(String),
    EncoderHiddenStates(String),
    EncoderAttentionMask(String),
    UseCacheBranch(String),
    PastKv { name: String, kv_idx: usize },
}

#[derive(Debug, Clone)]
struct KvSlotSpec {
    past_name: String,
    present_name: Option<String>,
    initial: TensorState,
    is_decoder_kv: bool,
    present_out_idx: Option<usize>,
}

/// Maps a merged Whisper decoder `past_key_values.*` input name to its paired `present.*` output
/// name, returning `None` for non-KV inputs.
fn map_past_kv_to_present_name(past_input_name: &str) -> Option<String> {
    past_input_name
        .strip_prefix("past_key_values.")
        .map(|suffix| format!("present.{suffix}"))
}

/// Returns `true` for decoder self-attention KV tensors (`*.decoder.*`) whose sequence length
/// grows on every decoding step, and `false` for encoder cross-attention KV tensors (`*.encoder.*`)
/// populated once at step 0 and reused unchanged across all cached steps (`use_cache == true`).
fn is_decoder_self_attention_kv(kv_name: &str) -> bool {
    kv_name.contains(".decoder.")
}

/// Returns whether a KV-cache slot must be updated/re-bound after a decoder step:
/// - At step 0 (`use_cache == false`), BOTH decoder and encoder KV caches are populated.
/// - At cached steps (`use_cache == true`), ONLY decoder self-attention KV slots are updated while
///   encoder cross-attention KV tensors remain bound to the step-0 values without copying.
const fn should_update_kv_slot(use_cache: bool, is_decoder_kv: bool) -> bool {
    !use_cache || is_decoder_kv
}

/// Returns `use_cache_branch` for Whisper decoder step `step_index`: `false` for step 0
/// (`<|startoftranscript|>`) and `true` for all subsequent prompt and autoregressive steps.
const fn resolve_whisper_decoder_step_use_cache(step_index: usize) -> bool {
    step_index > 0
}

/// Returns `true` when a Whisper model should execute with ORT [`IoBinding`] GPU-resident
/// KV-cache (both encoder and merged decoder bound to `ExecutionProvider::Cuda`).
const fn should_use_cuda_iobinding(
    is_whisper: bool,
    encoder_ep: ExecutionProvider,
    decoder_ep: ExecutionProvider,
) -> bool {
    is_whisper
        && matches!(encoder_ep, ExecutionProvider::Cuda)
        && matches!(decoder_ep, ExecutionProvider::Cuda)
}

trait WhisperStepRunner {
    fn step<T>(
        &mut self,
        step_tokens: &[i64],
        use_cache: bool,
        on_logits: impl FnOnce(&[f32]) -> T,
    ) -> Result<Option<T>, InferenceError>;
}

struct CpuWhisperStepRunner<'a> {
    decoder: &'a mut Seq2SeqDecoder,
    enc: &'a Seq2SeqEncoderCtx<'a>,
    kv_cache: &'a mut [TensorState],
}

impl WhisperStepRunner for CpuWhisperStepRunner<'_> {
    fn step<T>(
        &mut self,
        step_tokens: &[i64],
        use_cache: bool,
        on_logits: impl FnOnce(&[f32]) -> T,
    ) -> Result<Option<T>, InferenceError> {
        self.decoder
            .run_step(self.enc, self.kv_cache, step_tokens, use_cache, on_logits)
    }
}

struct CudaIoBindingWhisperStepRunner<'a> {
    session: &'a mut Session,
    binding: IoBinding,
    input_ids_name: &'a str,
    use_cache_name: Option<&'a str>,
    logits_out_name: &'a str,
    kv_specs: &'a [KvSlotSpec],
    cuda_mem: MemoryInfo<'static>,
    cpu_mem: MemoryInfo<'static>,
}

impl WhisperStepRunner for CudaIoBindingWhisperStepRunner<'_> {
    fn step<T>(
        &mut self,
        step_tokens: &[i64],
        use_cache: bool,
        on_logits: impl FnOnce(&[f32]) -> T,
    ) -> Result<Option<T>, InferenceError> {
        let ids_tensor = Tensor::from_array(([1_usize, step_tokens.len()], step_tokens.to_vec()))
            .map_err(session_run_err("cuda_iobinding_input_ids"))?;
        self.binding
            .bind_input(self.input_ids_name, &ids_tensor)
            .map_err(session_run_err("cuda_iobinding_bind_input_ids"))?;

        if let Some(uc_name) = self.use_cache_name {
            let uc_tensor = Tensor::from_array(([1_usize], vec![use_cache]))
                .map_err(session_run_err("cuda_iobinding_use_cache"))?;
            self.binding
                .bind_input(uc_name, &uc_tensor)
                .map_err(session_run_err("cuda_iobinding_bind_use_cache"))?;
        }

        self.binding.clear_outputs();
        self.binding
            .bind_output_to_device(self.logits_out_name, &self.cpu_mem)
            .map_err(session_run_err("cuda_iobinding_bind_logits"))?;
        for spec in self.kv_specs {
            if let Some(present_name) = &spec.present_name {
                self.binding
                    .bind_output_to_device(present_name.as_str(), &self.cuda_mem)
                    .map_err(session_run_err("cuda_iobinding_bind_present_kv"))?;
            }
        }

        let (result, next_kv_bindings) = {
            let mut outputs = self
                .session
                .run_binding(&self.binding)
                .map_err(session_run_err("cuda_iobinding_decoder"))?;

            let logits_val =
                outputs
                    .remove(self.logits_out_name)
                    .ok_or_else(|| InferenceError::SessionRun {
                        stage: "cuda_iobinding_logits",
                        reason: format!("missing decoder output '{}'", self.logits_out_name),
                    })?;
            let (logits_shape, logits) = logits_val
                .try_extract_tensor::<f32>()
                .map_err(session_run_err("cuda_iobinding_logits"))?;
            let vocab = usize::try_from(*logits_shape.last().unwrap_or(&0)).unwrap_or(0);
            if vocab == 0 || logits.len() < vocab {
                return Ok(None);
            }
            let step_result = on_logits(&logits[logits.len() - vocab..]);

            let mut to_bind: Vec<(&str, DynValue)> = Vec::with_capacity(self.kv_specs.len());
            for spec in self.kv_specs {
                if let Some(present_name) = &spec.present_name
                    && should_update_kv_slot(use_cache, spec.is_decoder_kv)
                {
                    let present_val = outputs.remove(present_name.as_str()).ok_or_else(|| {
                        InferenceError::SessionRun {
                            stage: "cuda_iobinding_present_kv",
                            reason: format!("missing KV-cache output '{present_name}'"),
                        }
                    })?;
                    to_bind.push((spec.past_name.as_str(), present_val));
                }
            }
            (step_result, to_bind)
        };

        for (past_name, present_val) in next_kv_bindings {
            self.binding
                .bind_input(past_name, &present_val)
                .map_err(session_run_err("cuda_iobinding_rebind_kv"))?;
        }

        Ok(Some(result))
    }
}

fn greedy_decode_whisper_with_runner(
    runner: &mut impl WhisperStepRunner,
    params: &Seq2SeqDecodeParams<'_>,
    meta: &WhisperMeta,
) -> Result<Vec<i64>, InferenceError> {
    let mut step_index = 0_usize;
    let step0_use_cache = resolve_whisper_decoder_step_use_cache(step_index);

    // Step 0: feed [<|startoftranscript|>] with use_cache_branch = false to populate
    // decoder + encoder cross-attention KV caches and evaluate <|nospeech|> / language
    // logits directly from the borrowed ORT output slice (zero allocation).
    let Some((suppressed, detected_lang, step0_next)) =
        runner.step(params.prompt_tokens, step0_use_cache, |logits| {
            let suppressed = should_suppress_whisper_nospeech(logits, meta.nospeech_token_id);
            if suppressed {
                return (true, None, None);
            }
            let lang = resolve_whisper_step0_language(
                logits,
                meta.forced_language_token_id,
                &meta.language_token_ids,
            );
            let has_suffix = lang.is_some()
                || meta.transcribe_token_id.is_some()
                || meta.notimestamps_token_id.is_some();
            let next = if has_suffix {
                None
            } else {
                argmax_finite_token(logits)
            };
            (false, lang, next)
        })?
    else {
        return Ok(Vec::new());
    };
    if suppressed {
        return Ok(Vec::new());
    }
    step_index += 1;

    let mut suffix_tokens = Vec::with_capacity(3);
    if let Some(lang_id) = detected_lang {
        suffix_tokens.push(lang_id);
    }
    if let Some(transcribe_id) = meta.transcribe_token_id {
        suffix_tokens.push(transcribe_id);
    }
    if let Some(notimestamps_id) = meta.notimestamps_token_id {
        suffix_tokens.push(notimestamps_id);
    }

    // Feed each suffix prompt token sequentially with use_cache_branch = true so causal
    // attention and decoder KV cache stay exact on decoder_model_merged.onnx.
    // Non-final suffix steps pass a no-op closure so discarded logits cost zero work.
    let mut next_token = step0_next;
    let last_suffix_idx = suffix_tokens.len().saturating_sub(1);
    for (idx, prompt_token) in suffix_tokens.into_iter().enumerate() {
        let use_cache = resolve_whisper_decoder_step_use_cache(step_index);
        step_index += 1;
        if idx < last_suffix_idx {
            if runner.step(&[prompt_token], use_cache, |_| ())?.is_none() {
                return Ok(Vec::new());
            }
        } else {
            let Some(tok) = runner.step(&[prompt_token], use_cache, argmax_finite_token)? else {
                return Ok(Vec::new());
            };
            next_token = tok;
        }
    }

    let mut generated = Vec::new();
    let mut non_special = Vec::new();
    while let Some(tok) = next_token {
        if tok == params.eos_token_id {
            break;
        }
        if record_token_and_check_loop(
            &mut generated,
            &mut non_special,
            params.tokenizer,
            tok,
            "Whisper",
        ) {
            return Ok(Vec::new());
        }
        if generated.len() >= params.max_tokens {
            break;
        }
        let use_cache = resolve_whisper_decoder_step_use_cache(step_index);
        step_index += 1;
        let Some(next) = runner.step(&[tok], use_cache, argmax_finite_token)? else {
            break;
        };
        next_token = next;
    }

    Ok(generated)
}

struct Seq2SeqEncoderCtx<'a> {
    shape: &'a [usize],
    hidden: &'a [f32],
    attn_mask: &'a [i64],
}

struct Seq2SeqDecodeParams<'a> {
    prompt_tokens: &'a [i64],
    eos_token_id: i64,
    max_tokens: usize,
    tokenizer: &'a TextTokenizer,
}

/// Returns `true` when the tail of `tokens` has entered a degenerate autoregressive repetition
/// loop: at least `6` consecutive identical tokens or at least `4` consecutive copies of any
/// `2..=8`-token n-gram.
pub fn has_token_repetition_loop(tokens: &[i64]) -> bool {
    let len = tokens.len();
    if len >= TOKEN_LOOP_SINGLE_REPEAT {
        let tail = &tokens[len - TOKEN_LOOP_SINGLE_REPEAT..];
        if tail.iter().all(|&tok| tok == tail[0]) {
            return true;
        }
    }
    for n in TOKEN_LOOP_MIN_NGRAM..=TOKEN_LOOP_MAX_NGRAM {
        let span = n * TOKEN_LOOP_NGRAM_REPEATS;
        if len < span {
            break;
        }
        let window = &tokens[len - span..];
        let pattern = &window[..n];
        if window.chunks_exact(n).skip(1).all(|chunk| chunk == pattern) {
            return true;
        }
    }
    false
}

struct Seq2SeqDecoder {
    session: Session,
    logits_out_name: String,
    inputs: Vec<Seq2SeqInputSlot>,
    kv_specs: Vec<KvSlotSpec>,
}

impl Seq2SeqDecoder {
    fn from_session(session: Session) -> Self {
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();
        let logits_out_name = output_names
            .first()
            .cloned()
            .unwrap_or_else(|| "logits".to_owned());

        let mut inputs = Vec::with_capacity(session.inputs().len());
        let mut kv_specs = Vec::new();

        for outlet in session.inputs() {
            let name = outlet.name();
            if name == "input_ids" {
                inputs.push(Seq2SeqInputSlot::InputIds(name.to_owned()));
            } else if name == "encoder_hidden_states" {
                inputs.push(Seq2SeqInputSlot::EncoderHiddenStates(name.to_owned()));
            } else if name == "encoder_attention_mask" {
                inputs.push(Seq2SeqInputSlot::EncoderAttentionMask(name.to_owned()));
            } else if name == "use_cache_branch" {
                inputs.push(Seq2SeqInputSlot::UseCacheBranch(name.to_owned()));
            } else if let Some(present_name) = map_past_kv_to_present_name(name)
                && let Some(initial) = TensorState::zeros_for_kv_cache_outlet(outlet)
            {
                let present_out_idx = output_names.iter().position(|n| n == &present_name);
                let kv_idx = kv_specs.len();
                kv_specs.push(KvSlotSpec {
                    past_name: name.to_owned(),
                    present_name: present_out_idx.map(|_| present_name),
                    initial,
                    is_decoder_kv: is_decoder_self_attention_kv(name),
                    present_out_idx,
                });
                inputs.push(Seq2SeqInputSlot::PastKv {
                    name: name.to_owned(),
                    kv_idx,
                });
            }
        }

        Self {
            session,
            logits_out_name,
            inputs,
            kv_specs,
        }
    }

    fn init_kv_cache(&self) -> Vec<TensorState> {
        self.kv_specs
            .iter()
            .map(|spec| spec.initial.clone())
            .collect()
    }

    fn run_step<T>(
        &mut self,
        enc: &Seq2SeqEncoderCtx<'_>,
        kv_cache: &mut [TensorState],
        step_tokens: &[i64],
        use_cache: bool,
        on_logits: impl FnOnce(&[f32]) -> T,
    ) -> Result<Option<T>, InferenceError> {
        let use_cache_arr = [use_cache];
        let mut dec_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(self.inputs.len());

        for slot in &self.inputs {
            match slot {
                Seq2SeqInputSlot::InputIds(name) => {
                    dec_inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize, step_tokens.len()], step_tokens))
                            .map_err(session_run_err("seq2seq_input_ids"))?
                            .into(),
                    ));
                }
                Seq2SeqInputSlot::EncoderHiddenStates(name) => {
                    dec_inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view((enc.shape, enc.hidden))
                            .map_err(session_run_err("seq2seq_enc_hidden"))?
                            .into(),
                    ));
                }
                Seq2SeqInputSlot::EncoderAttentionMask(name) => {
                    dec_inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize, enc.attn_mask.len()], enc.attn_mask))
                            .map_err(session_run_err("seq2seq_enc_mask"))?
                            .into(),
                    ));
                }
                Seq2SeqInputSlot::UseCacheBranch(name) => {
                    dec_inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize], &use_cache_arr[..]))
                            .map_err(session_run_err("seq2seq_use_cache"))?
                            .into(),
                    ));
                }
                Seq2SeqInputSlot::PastKv { name, kv_idx } => {
                    dec_inputs.push((
                        Cow::Borrowed(name.as_str()),
                        kv_cache[*kv_idx].as_input_value()?,
                    ));
                }
            }
        }

        let outputs = self
            .session
            .run(dec_inputs)
            .map_err(session_run_err("seq2seq_decoder"))?;

        let (logits_shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("seq2seq_logits"))?;
        let vocab = usize::try_from(*logits_shape.last().unwrap_or(&0)).unwrap_or(0);
        if vocab == 0 || logits.len() < vocab {
            return Ok(None);
        }
        let result = on_logits(&logits[logits.len() - vocab..]);

        for (spec, cached) in self.kv_specs.iter().zip(kv_cache.iter_mut()) {
            if let Some(out_idx) = spec.present_out_idx
                && should_update_kv_slot(use_cache, spec.is_decoder_kv)
            {
                cached.update_from_output(&outputs[out_idx])?;
            }
        }

        Ok(Some(result))
    }

    fn greedy_decode_whisper(
        &mut self,
        enc: &Seq2SeqEncoderCtx<'_>,
        kv_cache: &mut [TensorState],
        params: &Seq2SeqDecodeParams<'_>,
        meta: &WhisperMeta,
    ) -> Result<Vec<i64>, InferenceError> {
        let mut runner = CpuWhisperStepRunner {
            decoder: self,
            enc,
            kv_cache,
        };
        greedy_decode_whisper_with_runner(&mut runner, params, meta)
    }

    fn greedy_decode_whisper_cuda_iobinding(
        &mut self,
        enc_hidden_gpu: &DynValue,
        params: &Seq2SeqDecodeParams<'_>,
        meta: &WhisperMeta,
        cuda_mem: MemoryInfo<'static>,
        cpu_mem: MemoryInfo<'static>,
    ) -> Result<Vec<i64>, InferenceError> {
        let mut input_ids_name: Option<&str> = None;
        let mut enc_hidden_name: Option<&str> = None;
        let mut enc_attn_mask_name: Option<&str> = None;
        let mut use_cache_name: Option<&str> = None;

        for slot in &self.inputs {
            match slot {
                Seq2SeqInputSlot::InputIds(name) => input_ids_name = Some(name.as_str()),
                Seq2SeqInputSlot::EncoderHiddenStates(name) => {
                    enc_hidden_name = Some(name.as_str());
                }
                Seq2SeqInputSlot::EncoderAttentionMask(name) => {
                    enc_attn_mask_name = Some(name.as_str());
                }
                Seq2SeqInputSlot::UseCacheBranch(name) => use_cache_name = Some(name.as_str()),
                Seq2SeqInputSlot::PastKv { .. } => {}
            }
        }

        let input_ids_name = input_ids_name.ok_or_else(|| InferenceError::SessionRun {
            stage: "cuda_iobinding_setup",
            reason: "decoder session missing 'input_ids' input".to_owned(),
        })?;
        let enc_hidden_name = enc_hidden_name.ok_or_else(|| InferenceError::SessionRun {
            stage: "cuda_iobinding_setup",
            reason: "decoder session missing 'encoder_hidden_states' input".to_owned(),
        })?;

        let mut binding = self
            .session
            .create_binding()
            .map_err(session_run_err("cuda_iobinding_create"))?;
        binding
            .bind_input(enc_hidden_name, enc_hidden_gpu)
            .map_err(session_run_err("cuda_iobinding_bind_enc_hidden"))?;

        if let Some(mask_name) = enc_attn_mask_name {
            let enc_frames = match enc_hidden_gpu.dtype() {
                ValueType::Tensor { shape, .. } => shape
                    .get(1)
                    .copied()
                    .and_then(|d| usize::try_from(d).ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(1),
                _ => 1,
            };
            let mask_tensor = Tensor::from_array(([1_usize, enc_frames], vec![1_i64; enc_frames]))
                .map_err(session_run_err("cuda_iobinding_enc_mask"))?;
            binding
                .bind_input(mask_name, &mask_tensor)
                .map_err(session_run_err("cuda_iobinding_bind_enc_mask"))?;
        }

        for spec in &self.kv_specs {
            let init_val = spec.initial.to_owned_dyn_value()?;
            binding
                .bind_input(spec.past_name.as_str(), &init_val)
                .map_err(session_run_err("cuda_iobinding_bind_init_kv"))?;
        }

        let mut runner = CudaIoBindingWhisperStepRunner {
            session: &mut self.session,
            binding,
            input_ids_name,
            use_cache_name,
            logits_out_name: self.logits_out_name.as_str(),
            kv_specs: &self.kv_specs,
            cuda_mem,
            cpu_mem,
        };
        greedy_decode_whisper_with_runner(&mut runner, params, meta)
    }

    fn greedy_decode_moonshine(
        &mut self,
        enc: &Seq2SeqEncoderCtx<'_>,
        kv_cache: &mut [TensorState],
        params: &Seq2SeqDecodeParams<'_>,
    ) -> Result<Vec<i64>, InferenceError> {
        let mut generated = Vec::new();
        let mut non_special = Vec::new();
        let mut prev_token = [0_i64; 1];

        for step in 0..params.max_tokens {
            let step_tokens: &[i64] = if step == 0 {
                params.prompt_tokens
            } else {
                &prev_token
            };
            let Some(next_token) =
                self.run_step(enc, kv_cache, step_tokens, step > 0, |logits| {
                    i64::try_from(argmax_f32(logits)).unwrap_or(params.eos_token_id)
                })?
            else {
                break;
            };
            if next_token == params.eos_token_id {
                break;
            }
            if record_token_and_check_loop(
                &mut generated,
                &mut non_special,
                params.tokenizer,
                next_token,
                "Moonshine",
            ) {
                return Ok(Vec::new());
            }
            prev_token[0] = next_token;
        }

        Ok(generated)
    }
}

fn record_token_and_check_loop(
    generated: &mut Vec<i64>,
    non_special: &mut Vec<i64>,
    tokenizer: &TextTokenizer,
    token: i64,
    decoder_name: &'static str,
) -> bool {
    generated.push(token);
    if !tokenizer.is_special_id(token) {
        non_special.push(token);
        if has_token_repetition_loop(non_special) {
            debug!(
                decoder = decoder_name,
                steps = generated.len(),
                "aborting greedy decode due to token repetition loop"
            );
            return true;
        }
    }
    false
}

struct Seq2SeqModel {
    kind: Seq2SeqKind,
    encoder: Session,
    decoder: Seq2SeqDecoder,
    tokenizer: TextTokenizer,
    prompt_tokens: Vec<i64>,
    eos_token_id: i64,
    max_decode_tokens: usize,
    encoder_in_name: String,
    encoder_out_name: String,
    active_ep: ExecutionProvider,
    decoder_active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
}

/// Builds the initial step-0 Whisper decoder prompt token sequence: `[<|startoftranscript|>]`.
///
/// Never hardcodes `<|en|>` into step 0: `<|nospeech|>` thresholding is always evaluated from
/// step-0 logits first, after which multilingual profiles auto-detect across Whisper's 99/100
/// supported languages while English-distilled profiles (`distil-whisper-large-v3.5-fp32-gpu`)
/// select `<|en|>` via [`resolve_whisper_step0_language`] before feeding
/// `[<lang>, <|transcribe|>, <|notimestamps|>]`.
fn build_whisper_prompt_tokens(tokenizer: &TextTokenizer, cfg: Option<&Value>) -> Vec<i64> {
    let sot = tokenizer
        .token_id("<|startoftranscript|>")
        .or_else(|| json_i64(cfg, "decoder_start_token_id"))
        .unwrap_or(50_258);
    vec![sot]
}

/// Computes the numerically stable softmax probability of `token_id` over `logits`,
/// safely ignoring non-finite (`NaN`/`±Inf`) entries.
pub fn softmax_prob(logits: &[f32], token_id: usize) -> f32 {
    let Some(&target) = logits.get(token_id) else {
        return 0.0;
    };
    if !target.is_finite() {
        return 0.0;
    }
    let max_v = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return 0.0;
    }
    let mut denom = 0.0_f64;
    for &v in logits {
        if v.is_finite() {
            denom += f64::from(v - max_v).exp();
        }
    }
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let prob = (f64::from(target - max_v).exp() / denom) as f32;
    if prob.is_finite() { prob } else { 0.0 }
}

/// Selects the highest-scoring Whisper language token ID from step-0 `logits` restricted to
/// `language_token_ids`, ignoring out-of-bounds IDs and non-finite logits.
pub fn select_whisper_language_token(logits: &[f32], language_token_ids: &[i64]) -> Option<i64> {
    let mut best: Option<(i64, f32)> = None;
    for &token_id in language_token_ids {
        let Ok(idx) = usize::try_from(token_id) else {
            continue;
        };
        let Some(&score) = logits.get(idx) else {
            continue;
        };
        if !score.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((token_id, score));
        }
    }
    best.map(|(id, _)| id)
}

/// Resolves the Whisper language token ID to feed after step-0 `<|startoftranscript|>`:
/// returns `forced_language_token_id` when configured (for English-only distilled models such as
/// `distil-whisper-large-v3.5-fp32-gpu`), or delegates to [`select_whisper_language_token`] for
/// multilingual auto-detection across Whisper's 99/100 language tokens.
pub fn resolve_whisper_step0_language(
    logits: &[f32],
    forced_language_token_id: Option<i64>,
    language_token_ids: &[i64],
) -> Option<i64> {
    forced_language_token_id.or_else(|| select_whisper_language_token(logits, language_token_ids))
}

/// Resolves Whisper's Mel bin count from optional `config.json` (`num_mel_bins`), falling back
/// to `128` for 128-bin Large v3 profiles (`distil-whisper-large-v3.5-fp32-gpu`,
/// `whisper-large-v3-fp32-gpu`) and `80` otherwise.
pub fn resolve_whisper_n_mels(profile_id: &str, cfg: Option<&Value>) -> usize {
    json_positive_usize(cfg, "num_mel_bins").unwrap_or(match profile_id {
        DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID | WHISPER_LARGE_V3_FP32_PROFILE_ID => 128,
        _ => 80,
    })
}

fn should_suppress_whisper_nospeech(logits: &[f32], nospeech_token_id: Option<i64>) -> bool {
    let Some(token_id) = nospeech_token_id else {
        return false;
    };
    let Ok(idx) = usize::try_from(token_id) else {
        return false;
    };
    softmax_prob(logits, idx) >= WHISPER_NOSPEECH_THRESHOLD
}

fn argmax_finite_token(values: &[f32]) -> Option<i64> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(idx);
        }
    }
    best_idx.and_then(|idx| i64::try_from(idx).ok())
}

/// Scales Moonshine's maximum generated tokens with audio duration (`10 tok/s`, clamped to
/// `16..=192`) to prevent autoregressive repetition loops on short utterances.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn moonshine_max_decode_tokens(audio_samples: usize) -> usize {
    let duration_secs = audio_samples as f32 / 16_000.0;
    (duration_secs * 10.0).clamp(16.0, 192.0).round() as usize
}

/// Combines any pre-flight or runtime GPU fallback notices from loading FP32 Whisper GPU profiles
/// into a single concise user-facing English message without duplicating errors.
fn combine_whisper_fp32_fallback_reason(
    preflight_notice: Option<String>,
    enc_planned_ep: ExecutionProvider,
    enc_active_ep: ExecutionProvider,
    enc_fallback: Option<String>,
    dec_active_ep: ExecutionProvider,
    dec_fallback: Option<String>,
) -> Option<String> {
    if let Some(notice) = preflight_notice {
        if enc_planned_ep == ExecutionProvider::DirectMl && enc_active_ep == ExecutionProvider::Cpu
        {
            const HYBRID_SUFFIX: &str = "; continuing with DirectML Encoder + CPU Decoder.";
            let updated = notice.strip_suffix(HYBRID_SUFFIX).map_or_else(
                || format!("{notice} DirectML also unavailable; continuing on CPU."),
                |cause| format!("{cause}; DirectML also unavailable; continuing on CPU."),
            );
            return Some(updated);
        }
        return Some(notice);
    }

    if let Some(enc_msg) = enc_fallback {
        if enc_active_ep == ExecutionProvider::DirectMl && dec_active_ep == ExecutionProvider::Cpu {
            const DML_SUFFIX: &str = "; continuing with DirectML.";
            if let Some(cause) = enc_msg.strip_suffix(DML_SUFFIX) {
                return Some(format!(
                    "{cause}; continuing with DirectML Encoder + CPU Decoder."
                ));
            }
        }
        return Some(enc_msg);
    }

    dec_fallback
}

impl Seq2SeqModel {
    fn load_moonshine(model_dir: &Path, plan: &ResolvedEpPlan) -> Result<Self, InferenceError> {
        let enc_built = build_session(&model_dir.join("encoder_model_int8.onnx"), plan)?;
        let dec_built = build_session(&model_dir.join("decoder_model_merged_int8.onnx"), plan)?;
        let tokenizer = TextTokenizer::from_hf_tokenizer_json(&model_dir.join("tokenizer.json"))?;
        let cfg = read_json_optional(&model_dir.join("config.json"));
        let bos = json_i64(cfg.as_ref(), "decoder_start_token_id")
            .or_else(|| json_i64(cfg.as_ref(), "bos_token_id"))
            .unwrap_or(1);
        let eos = json_i64(cfg.as_ref(), "eos_token_id").unwrap_or(2);
        let encoder_in_name = enc_built
            .session
            .inputs()
            .first()
            .map_or("input_values", Outlet::name)
            .to_owned();
        let encoder_out_name = enc_built
            .session
            .outputs()
            .first()
            .map_or("last_hidden_state", Outlet::name)
            .to_owned();
        let decoder_active_ep = dec_built.active_ep;
        let decoder = Seq2SeqDecoder::from_session(dec_built.session);
        let fallback_reason = enc_built.fallback_reason.or(dec_built.fallback_reason);

        Ok(Self {
            kind: Seq2SeqKind::Moonshine,
            encoder: enc_built.session,
            decoder,
            tokenizer,
            prompt_tokens: vec![bos],
            eos_token_id: eos,
            max_decode_tokens: 192,
            encoder_in_name,
            encoder_out_name,
            active_ep: enc_built.active_ep,
            decoder_active_ep,
            fallback_reason,
        })
    }

    fn load_whisper(
        profile_id: &str,
        model_dir: &Path,
        int8: bool,
        forced_language_token: Option<&str>,
        plan: &ResolvedEpPlan,
        requested_ep: ExecutionProvider,
    ) -> Result<Self, InferenceError> {
        let (enc_name, dec_name) = if int8 {
            ("encoder_model_int8.onnx", "decoder_model_merged_int8.onnx")
        } else {
            ("encoder_model.onnx", "decoder_model_merged.onnx")
        };

        let enc_path = model_dir.join(enc_name);
        if !enc_path.is_file() {
            return Err(InferenceError::ModelFileMissing { path: enc_path });
        }
        let dec_path = model_dir.join(dec_name);
        if !dec_path.is_file() {
            return Err(InferenceError::ModelFileMissing { path: dec_path });
        }
        if let Some(spec) = find_profile(profile_id) {
            for file in spec.files {
                if file.relative_path.ends_with(".onnx_data") {
                    let data_path = model_dir.join(file.relative_path);
                    if !data_path.is_file() {
                        return Err(InferenceError::ModelFileMissing { path: data_path });
                    }
                }
            }
        }
        let tokenizer_path = model_dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(InferenceError::ModelFileMissing {
                path: tokenizer_path,
            });
        }

        let (enc_built, dec_built, fallback_reason) = if int8 {
            let enc_built = build_session(&enc_path, plan)?;
            let dec_built = build_session(&dec_path, plan)?;
            let fallback_reason = enc_built
                .fallback_reason
                .clone()
                .or_else(|| dec_built.fallback_reason.clone());
            (enc_built, dec_built, fallback_reason)
        } else {
            let fp32_plan = resolve_whisper_fp32_ep_plan_live(profile_id, requested_ep)?;
            let enc_built = build_session_with_fallback_chain(
                &enc_path,
                &fp32_plan.encoder,
                fp32_plan.encoder_secondary_ep,
            )?;
            // Only bind Whisper's merged KV-cache decoder to CUDA when the encoder actually bound
            // to CUDA and the resolved plan requested CUDA; never route decoder_model_merged.onnx
            // to DirectML.
            let dec_plan = if enc_built.active_ep == ExecutionProvider::Cuda
                && fp32_plan.decoder.primary_ep == ExecutionProvider::Cuda
            {
                fp32_plan.decoder.clone()
            } else {
                ResolvedEpPlan::cpu_default(profile_id)
            };
            let dec_built = build_session(&dec_path, &dec_plan)?;
            let fallback_reason = combine_whisper_fp32_fallback_reason(
                fp32_plan.preflight_notice,
                fp32_plan.encoder.primary_ep,
                enc_built.active_ep,
                enc_built.fallback_reason.clone(),
                dec_built.active_ep,
                dec_built.fallback_reason.clone(),
            );
            (enc_built, dec_built, fallback_reason)
        };

        let tokenizer = TextTokenizer::from_hf_tokenizer_json(&tokenizer_path)?;
        let cfg = read_json_optional(&model_dir.join("config.json"));

        let n_mels = resolve_whisper_n_mels(profile_id, cfg.as_ref());
        let eos = tokenizer
            .token_id("<|endoftext|>")
            .or_else(|| json_i64(cfg.as_ref(), "eos_token_id"))
            .unwrap_or(50_257);
        let prompt_tokens = build_whisper_prompt_tokens(&tokenizer, cfg.as_ref());
        let sot_id = prompt_tokens.first().copied().unwrap_or(50_258);
        let translate_token_id = tokenizer.token_id("<|translate|>");
        let transcribe_token_id = tokenizer.token_id("<|transcribe|>");
        let notimestamps_token_id = tokenizer.token_id("<|notimestamps|>");
        let nospeech_token_id = tokenizer.token_id("<|nospeech|>");
        let forced_language_token_id =
            forced_language_token.and_then(|tok| tokenizer.token_id(tok));
        let lang_stop_id = match (translate_token_id, transcribe_token_id) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => sot_id.saturating_add(101),
        };
        let language_token_ids = tokenizer.whisper_language_token_ids(sot_id, lang_stop_id);
        let encoder_in_name = enc_built
            .session
            .inputs()
            .first()
            .map_or("input_features", Outlet::name)
            .to_owned();
        let encoder_out_name = enc_built
            .session
            .outputs()
            .first()
            .map_or("last_hidden_state", Outlet::name)
            .to_owned();
        let decoder_active_ep = dec_built.active_ep;
        let decoder = Seq2SeqDecoder::from_session(dec_built.session);

        Ok(Self {
            kind: Seq2SeqKind::Whisper(WhisperMeta {
                n_mels,
                language_token_ids,
                forced_language_token_id,
                transcribe_token_id,
                notimestamps_token_id,
                nospeech_token_id,
            }),
            encoder: enc_built.session,
            decoder,
            tokenizer,
            prompt_tokens,
            eos_token_id: eos,
            max_decode_tokens: 224,
            encoder_in_name,
            encoder_out_name,
            active_ep: enc_built.active_ep,
            decoder_active_ep,
            fallback_reason,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(String::new());
        }

        if should_use_cuda_iobinding(
            matches!(self.kind, Seq2SeqKind::Whisper(_)),
            self.active_ep,
            self.decoder_active_ep,
        ) {
            return self.transcribe_whisper_cuda_iobinding(audio_16k);
        }

        let max_tokens = match self.kind {
            Seq2SeqKind::Moonshine => moonshine_max_decode_tokens(audio_16k.len()),
            Seq2SeqKind::Whisper(_) => self.max_decode_tokens,
        };
        let (enc_shape, enc_hidden) = self.run_encoder(audio_16k)?;
        let generated = self.greedy_decode(&enc_shape, &enc_hidden, max_tokens)?;
        Ok(self.finalize_decoded_tokens(&generated))
    }

    fn finalize_decoded_tokens(&self, generated: &[i64]) -> String {
        if generated.is_empty() {
            return String::new();
        }
        let text = self.tokenizer.decode_ids(generated);
        if is_non_speech_or_degenerate_repetition(&text) {
            return String::new();
        }
        text
    }

    fn transcribe_whisper_cuda_iobinding(
        &mut self,
        audio_16k: &[f32],
    ) -> Result<String, InferenceError> {
        let Seq2SeqKind::Whisper(meta) = &self.kind else {
            return Ok(String::new());
        };
        if self.max_decode_tokens == 0 {
            return Ok(String::new());
        }

        let cuda_mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(session_run_err("cuda_iobinding_cuda_mem"))?;
        let cpu_mem = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Arena,
            MemoryType::Default,
        )
        .map_err(session_run_err("cuda_iobinding_cpu_mem"))?;

        let n_mels = meta.n_mels;
        let mel = extract_whisper_log_mel(audio_16k, n_mels);
        let enc_tensor =
            Tensor::from_array(([1_usize, n_mels, crate::features::WHISPER_N_FRAMES], mel))
                .map_err(session_run_err("cuda_iobinding_enc_in"))?;
        let mut enc_binding = self
            .encoder
            .create_binding()
            .map_err(session_run_err("cuda_iobinding_enc_create"))?;
        enc_binding
            .bind_input(self.encoder_in_name.as_str(), &enc_tensor)
            .map_err(session_run_err("cuda_iobinding_enc_bind_in"))?;
        enc_binding
            .bind_output_to_device(self.encoder_out_name.as_str(), &cuda_mem)
            .map_err(session_run_err("cuda_iobinding_enc_bind_out"))?;
        let mut enc_outputs = self
            .encoder
            .run_binding(&enc_binding)
            .map_err(session_run_err("cuda_iobinding_encoder"))?;
        let enc_hidden_gpu = enc_outputs
            .remove(self.encoder_out_name.as_str())
            .ok_or_else(|| InferenceError::SessionRun {
                stage: "cuda_iobinding_encoder_out",
                reason: format!("missing encoder output '{}'", self.encoder_out_name),
            })?;
        drop(enc_outputs);
        drop(enc_binding);

        let params = Seq2SeqDecodeParams {
            prompt_tokens: &self.prompt_tokens,
            eos_token_id: self.eos_token_id,
            max_tokens: self.max_decode_tokens,
            tokenizer: &self.tokenizer,
        };
        let generated = self.decoder.greedy_decode_whisper_cuda_iobinding(
            &enc_hidden_gpu,
            &params,
            meta,
            cuda_mem,
            cpu_mem,
        )?;
        Ok(self.finalize_decoded_tokens(&generated))
    }

    fn run_encoder(&mut self, audio_16k: &[f32]) -> Result<(Vec<usize>, Vec<f32>), InferenceError> {
        let outputs = match &self.kind {
            Seq2SeqKind::Moonshine => {
                let sanitized: Vec<f32> = audio_16k
                    .iter()
                    .map(|&s| if s.is_finite() { s } else { 0.0 })
                    .collect();
                let tensor =
                    TensorRef::from_array_view(([1_usize, sanitized.len()], &sanitized[..]))
                        .map_err(session_run_err("seq2seq_encoder_in"))?;
                self.encoder
                    .run(ort::inputs![self.encoder_in_name.as_str() => tensor])
                    .map_err(session_run_err("seq2seq_encoder"))?
            }
            Seq2SeqKind::Whisper(meta) => {
                let n_mels = meta.n_mels;
                let mel = extract_whisper_log_mel(audio_16k, n_mels);
                let tensor = TensorRef::from_array_view((
                    [1_usize, n_mels, crate::features::WHISPER_N_FRAMES],
                    &mel[..],
                ))
                .map_err(session_run_err("seq2seq_encoder_in"))?;
                self.encoder
                    .run(ort::inputs![self.encoder_in_name.as_str() => tensor])
                    .map_err(session_run_err("seq2seq_encoder"))?
            }
        };

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("seq2seq_encoder_out"))?;
        let dims = shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(1))
            .collect();
        Ok((dims, data.to_vec()))
    }

    fn greedy_decode(
        &mut self,
        enc_shape: &[usize],
        enc_hidden: &[f32],
        max_tokens: usize,
    ) -> Result<Vec<i64>, InferenceError> {
        if max_tokens == 0 {
            return Ok(Vec::new());
        }

        let mut kv_cache = self.decoder.init_kv_cache();
        let enc_frames = enc_shape.get(1).copied().unwrap_or(1).max(1);
        let enc_attn_mask = vec![1_i64; enc_frames];
        let enc = Seq2SeqEncoderCtx {
            shape: enc_shape,
            hidden: enc_hidden,
            attn_mask: &enc_attn_mask,
        };

        let params = Seq2SeqDecodeParams {
            prompt_tokens: &self.prompt_tokens,
            eos_token_id: self.eos_token_id,
            max_tokens,
            tokenizer: &self.tokenizer,
        };

        match &self.kind {
            Seq2SeqKind::Whisper(meta) => {
                self.decoder
                    .greedy_decode_whisper(&enc, &mut kv_cache, &params, meta)
            }
            Seq2SeqKind::Moonshine => {
                self.decoder
                    .greedy_decode_moonshine(&enc, &mut kv_cache, &params)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum ParakeetJointSlot {
    Encoder(String),
    Targets {
        name: String,
        dtype: TensorElementType,
    },
    TargetLength {
        name: String,
        dtype: TensorElementType,
    },
    State {
        name: String,
        state_idx: usize,
    },
}

#[derive(Debug, Clone)]
struct ParakeetStateSpec {
    initial: TensorState,
    output_index: usize,
}

/// Computes one Token-and-Duration Transducer (TDT) greedy decoding transition.
///
/// Returns `(emit_token, next_t, next_emitted_at_t)`:
/// - Blank prediction advances `t += dur_step.max(1)` and resets `emitted_at_t = 0`.
/// - Non-blank prediction always emits the token; when `dur_step > 0` it advances `t += dur_step`
///   and resets `emitted_at_t = 0`; when `dur_step == 0` it stays on `t` up to
///   `MAX_TDT_SYMBOLS_PER_STEP` before forcing `t += 1`.
fn tdt_step_transition(
    pred_token: i64,
    blank_id: i64,
    dur_step: usize,
    t: usize,
    emitted_at_t: usize,
) -> (bool, usize, usize) {
    if pred_token == blank_id {
        (false, t.saturating_add(dur_step.max(1)), 0)
    } else if dur_step > 0 {
        (true, t.saturating_add(dur_step), 0)
    } else {
        let next_emitted = emitted_at_t + 1;
        if next_emitted >= MAX_TDT_SYMBOLS_PER_STEP {
            (true, t.saturating_add(1), 0)
        } else {
            (true, t, next_emitted)
        }
    }
}

fn find_parakeet_state_output_index(
    input_name: &str,
    output_names: &[String],
    fallback_idx: usize,
) -> usize {
    let candidates = [
        input_name.replace("input_states", "output_states"),
        input_name.replace("in_states", "out_states"),
        input_name.replace("input_state", "output_state"),
        format!("output_{input_name}"),
        format!("out_{input_name}"),
        format!("{input_name}_out"),
    ];
    for candidate in &candidates {
        if let Some(pos) = output_names.iter().position(|n| n == candidate) {
            return pos;
        }
    }
    fallback_idx.min(output_names.len().saturating_sub(1))
}

struct Nemo128Features {
    dims: Vec<usize>,
    data: Vec<f32>,
    len: [i64; 1],
}

fn run_nemo128_preprocessor(
    preprocessor: &mut Session,
    pre_in0: &str,
    pre_in1: &str,
    audio_16k: &[f32],
) -> Result<Nemo128Features, InferenceError> {
    let sanitized: Vec<f32> = audio_16k
        .iter()
        .map(|&s| if s.is_finite() { s } else { 0.0 })
        .collect();
    let wav_len = [i64::try_from(sanitized.len()).unwrap_or(0)];
    let pre_out = preprocessor
        .run(ort::inputs![
            pre_in0 => TensorRef::from_array_view(([1_usize, sanitized.len()], &sanitized[..]))
                .map_err(session_run_err("nemo128_wav"))?,
            pre_in1 => TensorRef::from_array_view(([1_usize], &wav_len[..]))
                .map_err(session_run_err("nemo128_wav_len"))?,
        ])
        .map_err(session_run_err("nemo128_preprocessor"))?;

    let (feat_shape, feat_data) = pre_out[0]
        .try_extract_tensor::<f32>()
        .map_err(session_run_err("nemo128_features"))?;
    let dims: Vec<usize> = feat_shape
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1))
        .collect();
    let data = feat_data.to_vec();
    let len = [pre_out
        .iter()
        .nth(1)
        .and_then(|(_, val)| {
            val.try_extract_tensor::<i64>()
                .ok()
                .and_then(|(_, s)| s.first().copied())
        })
        .unwrap_or_else(|| i64::try_from(*dims.last().unwrap_or(&0)).unwrap_or(0))];
    Ok(Nemo128Features { dims, data, len })
}

/// Aligns a companion decoder/joint session plan with the encoder's resolved EP so a GPU->CPU
/// encoder fallback never leaves the decoder on GPU while `active_ep` reports `Cpu`.
fn aligned_decoder_plan(
    profile_id: &str,
    encoder_active_ep: ExecutionProvider,
    requested_plan: &ResolvedEpPlan,
    single_thread: bool,
) -> ResolvedEpPlan {
    let base = if encoder_active_ep == ExecutionProvider::Cpu {
        ResolvedEpPlan::cpu_default(profile_id)
    } else {
        requested_plan.clone()
    };
    if single_thread {
        base.with_intra_threads(1)
    } else {
        base
    }
}

struct ParakeetTdtModel {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    tokenizer: TextTokenizer,
    pre_in0: String,
    pre_in1: String,
    enc_in0: String,
    enc_in1: String,
    joint_slots: Vec<ParakeetJointSlot>,
    state_specs: Vec<ParakeetStateSpec>,
    active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
}

impl ParakeetTdtModel {
    fn load(
        profile_id: &str,
        model_dir: &Path,
        plan: &ResolvedEpPlan,
    ) -> Result<Self, InferenceError> {
        let cpu_plan = ResolvedEpPlan::cpu_default(profile_id).with_intra_threads(1);
        let pre_built = build_session(&model_dir.join("nemo128.onnx"), &cpu_plan)?;
        let enc_built = build_session(&model_dir.join("encoder-model.int8.onnx"), plan)?;
        let joint_plan = aligned_decoder_plan(profile_id, enc_built.active_ep, plan, true);
        let joint_built = build_session(
            &model_dir.join("decoder_joint-model.int8.onnx"),
            &joint_plan,
        )?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join("vocab.txt"))?;

        let pre_in0 = pre_built
            .session
            .inputs()
            .first()
            .map_or("waveforms", Outlet::name)
            .to_owned();
        let pre_in1 = pre_built
            .session
            .inputs()
            .get(1)
            .map_or("waveforms_lens", Outlet::name)
            .to_owned();
        let enc_in0 = enc_built
            .session
            .inputs()
            .first()
            .map_or("audio_signal", Outlet::name)
            .to_owned();
        let enc_in1 = enc_built
            .session
            .inputs()
            .get(1)
            .map_or("length", Outlet::name)
            .to_owned();

        let joint_out_names: Vec<String> = joint_built
            .session
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();
        let mut joint_slots = Vec::with_capacity(joint_built.session.inputs().len());
        let mut state_specs = Vec::new();
        for outlet in joint_built.session.inputs() {
            let name = outlet.name();
            let dtype = match outlet.dtype() {
                ValueType::Tensor { ty, .. } => *ty,
                _ => TensorElementType::Int64,
            };
            if name.contains("encoder") {
                joint_slots.push(ParakeetJointSlot::Encoder(name.to_owned()));
            } else if name == "targets" {
                joint_slots.push(ParakeetJointSlot::Targets {
                    name: name.to_owned(),
                    dtype,
                });
            } else if name == "target_length" {
                joint_slots.push(ParakeetJointSlot::TargetLength {
                    name: name.to_owned(),
                    dtype,
                });
            } else if name.contains("state")
                && let Some(initial) = TensorState::zeros_for_outlet(outlet, 1)
            {
                let state_idx = state_specs.len();
                let output_index =
                    find_parakeet_state_output_index(name, &joint_out_names, state_idx + 2);
                state_specs.push(ParakeetStateSpec {
                    initial,
                    output_index,
                });
                joint_slots.push(ParakeetJointSlot::State {
                    name: name.to_owned(),
                    state_idx,
                });
            }
        }

        let fallback_reason = enc_built.fallback_reason.or(joint_built.fallback_reason);

        Ok(Self {
            preprocessor: pre_built.session,
            encoder: enc_built.session,
            decoder_joint: joint_built.session,
            tokenizer,
            pre_in0,
            pre_in1,
            enc_in0,
            enc_in1,
            joint_slots,
            state_specs,
            active_ep: enc_built.active_ep,
            fallback_reason,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(String::new());
        }

        let features = run_nemo128_preprocessor(
            &mut self.preprocessor,
            &self.pre_in0,
            &self.pre_in1,
            audio_16k,
        )?;

        let enc_out = self
            .encoder
            .run(ort::inputs![
                self.enc_in0.as_str() => TensorRef::from_array_view((features.dims.as_slice(), &features.data[..]))
                    .map_err(session_run_err("parakeet_enc_in"))?,
                self.enc_in1.as_str() => TensorRef::from_array_view(([1_usize], &features.len[..]))
                    .map_err(session_run_err("parakeet_enc_len"))?,
            ])
            .map_err(session_run_err("parakeet_encoder"))?;

        let (enc_shape, enc_data) = enc_out[0]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("parakeet_enc_out"))?;
        // Encoder outputs [1, D, T].
        let enc_dim = usize::try_from(enc_shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
        let enc_frames = usize::try_from(enc_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
        let enc_owned = enc_data.to_vec();
        drop(enc_out);

        if enc_dim == 0 || enc_frames == 0 {
            return Ok(String::new());
        }

        let tokens = self.greedy_tdt_decode(&enc_owned, enc_dim, enc_frames)?;
        Ok(self.tokenizer.decode_ids(&tokens))
    }

    fn greedy_tdt_decode(
        &mut self,
        enc_out: &[f32],
        enc_dim: usize,
        enc_frames: usize,
    ) -> Result<Vec<i64>, InferenceError> {
        let required = enc_dim.saturating_mul(enc_frames);
        if enc_out.len() < required {
            return Err(InferenceError::SessionRun {
                stage: "parakeet_enc_out",
                reason: format!(
                    "Parakeet encoder output length {} smaller than required {} ({enc_dim}x{enc_frames})",
                    enc_out.len(),
                    required
                ),
            });
        }

        let vocab_size = self.tokenizer.vocab_size();
        let blank_id = i64::try_from(vocab_size.saturating_sub(1)).unwrap_or(0);
        let mut states: Vec<TensorState> = self
            .state_specs
            .iter()
            .map(|spec| spec.initial.clone())
            .collect();

        let mut tokens = Vec::new();
        let mut last_token = blank_id;
        let mut t = 0_usize;
        let mut emitted_at_t = 0_usize;
        let mut frame = vec![0.0_f32; enc_dim];

        while t < enc_frames {
            for (d, slot) in frame.iter_mut().enumerate() {
                *slot = enc_out[d * enc_frames + t];
            }

            let target_i32 = [i32::try_from(last_token).unwrap_or(0)];
            let target_i64 = [last_token];
            let tlen_i32 = [1_i32];
            let tlen_i64 = [1_i64];

            let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(self.joint_slots.len());
            for slot in &self.joint_slots {
                match slot {
                    ParakeetJointSlot::Encoder(name) => {
                        inputs.push((
                            Cow::Borrowed(name.as_str()),
                            TensorRef::from_array_view(([1_usize, enc_dim, 1_usize], &frame[..]))
                                .map_err(session_run_err("parakeet_joint_enc"))?
                                .into(),
                        ));
                    }
                    ParakeetJointSlot::Targets { name, dtype } => {
                        let val: SessionInputValue<'_> = match dtype {
                            TensorElementType::Int32 => {
                                TensorRef::from_array_view(([1_usize, 1_usize], &target_i32[..]))
                                    .map_err(session_run_err("parakeet_targets"))?
                                    .into()
                            }
                            _ => TensorRef::from_array_view(([1_usize, 1_usize], &target_i64[..]))
                                .map_err(session_run_err("parakeet_targets"))?
                                .into(),
                        };
                        inputs.push((Cow::Borrowed(name.as_str()), val));
                    }
                    ParakeetJointSlot::TargetLength { name, dtype } => {
                        let val = int1_view(&tlen_i32, &tlen_i64, *dtype, "parakeet_target_len")?;
                        inputs.push((Cow::Borrowed(name.as_str()), val));
                    }
                    ParakeetJointSlot::State { name, state_idx } => {
                        inputs.push((
                            Cow::Borrowed(name.as_str()),
                            states[*state_idx].as_input_value()?,
                        ));
                    }
                }
            }

            let outputs = self
                .decoder_joint
                .run(inputs)
                .map_err(session_run_err("parakeet_joint_run"))?;
            let (_, logits) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(session_run_err("parakeet_joint_out"))?;

            let token_logits_len = vocab_size.min(logits.len());
            let pred_token =
                i64::try_from(argmax_f32(&logits[..token_logits_len])).unwrap_or(blank_id);
            let dur_step = if logits.len() > token_logits_len {
                argmax_f32(&logits[token_logits_len..])
            } else {
                1
            };

            let (emit, next_t, next_emitted) =
                tdt_step_transition(pred_token, blank_id, dur_step, t, emitted_at_t);
            if emit {
                tokens.push(pred_token);
                last_token = pred_token;
                for (spec, st) in self.state_specs.iter().zip(states.iter_mut()) {
                    if let Some((_, val)) = outputs.iter().nth(spec.output_index) {
                        st.update_from_output(&val)?;
                    }
                }
            }
            t = next_t;
            emitted_at_t = next_emitted;
        }

        Ok(tokens)
    }
}

const CANARY_ENGLISH_PROMPT_PIECES: [&str; 9] = [
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|emo:undefined|>",
    "<|en|>",
    "<|en|>",
    "<|pnc|>",
    "<|noitn|>",
    "<|notimestamp|>",
    "<|nodiarize|>",
];

const CANARY_EOS_TOKEN: &str = "<|endoftext|>";
const CANARY_DEFAULT_MAX_SEQ_LEN: usize = 1024;
const CANARY_DEFAULT_DECODER_LAYERS: usize = 8;
const CANARY_DEFAULT_DECODER_HIDDEN_SIZE: usize = 1024;
const CANARY_MAX_DECODE_CAP: usize = 256;

/// Builds the English ASR prompt token sequence (with punctuation & capitalization) and EOS token
/// ID for NVIDIA Canary 1B v2 (`NemoConformerAED`).
///
/// Prepends the `SentencePiece` space token (`▁`, fallback `" "`) when present in `vocab.txt`,
/// followed by `<|startofcontext|>`, `<|startoftranscript|>`, `<|emo:undefined|>`, `<|en|>`,
/// `<|en|>`, `<|pnc|>`, `<|noitn|>`, `<|notimestamp|>`, and `<|nodiarize|>`.
pub fn build_canary_english_prompt_tokens(
    tokenizer: &TextTokenizer,
) -> Result<(Vec<i64>, i64), String> {
    let mut prompt = Vec::with_capacity(CANARY_ENGLISH_PROMPT_PIECES.len() + 1);
    if let Some(space_id) = tokenizer
        .token_id("\u{2581}")
        .or_else(|| tokenizer.token_id(" "))
    {
        prompt.push(space_id);
    }
    for piece in CANARY_ENGLISH_PROMPT_PIECES {
        let Some(id) = tokenizer.token_id(piece) else {
            return Err(format!("missing required Canary prompt token '{piece}'"));
        };
        prompt.push(id);
    }
    let Some(eos_id) = tokenizer.token_id(CANARY_EOS_TOKEN) else {
        return Err(format!(
            "missing required Canary EOS token '{CANARY_EOS_TOKEN}'"
        ));
    };
    Ok((prompt, eos_id))
}

/// Resolves the initial `decoder_mems` KV-cache shape `[slots, 1, 0, kv_size]` for Canary 1B v2
/// from the ONNX `decoder_mems` input outlet shape and `config.json` decoder dimensions.
///
/// `onnx-asr >= 0.14` Canary exports (`istupakov/canary-1b-v2-onnx` rev
/// `dde2d9c2f15edb274b8751790c1437e361594838`) use packed self-attention KV caching
/// (`2 * decoder_layers` slots) rather than legacy `NeMo` hidden-state caches.
/// Axis 0 (`slots`) falls back to `2 * decoder_layers` (default `16`), axis 1 (`batch`) is `1`,
/// axis 2 (`history`) is `0`, and axis 3 (`kv_size`) falls back to `decoder_hidden_size`
/// (default `1024`).
pub fn resolve_canary_mems_shape(
    outlet_shape: &[i64],
    decoder_layers: usize,
    decoder_hidden_size: usize,
) -> Vec<usize> {
    let fallback_slots = if decoder_layers > 0 {
        decoder_layers.saturating_mul(2)
    } else {
        CANARY_DEFAULT_DECODER_LAYERS * 2
    };
    let fallback_kv_size = if decoder_hidden_size > 0 {
        decoder_hidden_size
    } else {
        CANARY_DEFAULT_DECODER_HIDDEN_SIZE
    };
    let slots = outlet_shape
        .first()
        .copied()
        .and_then(|d| usize::try_from(d).ok())
        .filter(|&n| n > 0)
        .unwrap_or(fallback_slots);
    let kv_size = outlet_shape
        .get(3)
        .copied()
        .and_then(|d| usize::try_from(d).ok())
        .filter(|&n| n > 0)
        .unwrap_or(fallback_kv_size);
    vec![slots, 1, 0, kv_size]
}

/// Filters Canary control tokens (`tokenizer.is_special_id(id)` or pieces starting with `"<|"`)
/// from generated decoder token IDs while preserving normal `SentencePiece` tokens.
pub fn filter_canary_output_tokens(tokenizer: &TextTokenizer, tokens: &[i64]) -> Vec<i64> {
    tokens
        .iter()
        .copied()
        .filter(|&id| {
            if tokenizer.is_special_id(id) {
                return false;
            }
            !tokenizer
                .token_piece(id)
                .is_some_and(|piece| piece.trim_start().starts_with("<|"))
        })
        .collect()
}

enum CanaryMaskTensor {
    I64 { shape: Vec<usize>, data: Vec<i64> },
    F32 { shape: Vec<usize>, data: Vec<f32> },
    Bool { shape: Vec<usize>, data: Vec<bool> },
}

impl CanaryMaskTensor {
    fn from_flags(
        shape: Vec<usize>,
        flags: impl Iterator<Item = bool>,
        target_dtype: TensorElementType,
    ) -> Self {
        match target_dtype {
            TensorElementType::Float32 => Self::F32 {
                shape,
                data: flags.map(|b| if b { 1.0_f32 } else { 0.0_f32 }).collect(),
            },
            TensorElementType::Bool => Self::Bool {
                shape,
                data: flags.collect(),
            },
            _ => Self::I64 {
                shape,
                data: flags.map(i64::from).collect(),
            },
        }
    }

    fn extract_for_dtype(
        output: &ort::value::DynValue,
        target_dtype: TensorElementType,
    ) -> Result<Self, InferenceError> {
        let to_dims = |shape: &[i64]| -> Vec<usize> {
            shape
                .iter()
                .map(|&d| usize::try_from(d).unwrap_or(0))
                .collect()
        };
        if let Ok((shape, data)) = output.try_extract_tensor::<i64>() {
            let dims = to_dims(shape);
            return Ok(match target_dtype {
                TensorElementType::Float32 | TensorElementType::Bool => {
                    Self::from_flags(dims, data.iter().map(|&v| v != 0), target_dtype)
                }
                _ => Self::I64 {
                    shape: dims,
                    data: data.to_vec(),
                },
            });
        }
        if let Ok((shape, data)) = output.try_extract_tensor::<f32>() {
            let dims = to_dims(shape);
            return Ok(if target_dtype == TensorElementType::Float32 {
                Self::F32 {
                    shape: dims,
                    data: data.to_vec(),
                }
            } else {
                Self::from_flags(dims, data.iter().map(|&v| v != 0.0), target_dtype)
            });
        }
        if let Ok((shape, data)) = output.try_extract_tensor::<bool>() {
            let dims = to_dims(shape);
            return Ok(if target_dtype == TensorElementType::Bool {
                Self::Bool {
                    shape: dims,
                    data: data.to_vec(),
                }
            } else {
                Self::from_flags(dims, data.iter().copied(), target_dtype)
            });
        }
        Err(InferenceError::SessionRun {
            stage: "canary_enc_mask",
            reason:
                "unsupported Canary encoder_mask tensor element type (expected i64, f32, or bool)"
                    .to_owned(),
        })
    }

    fn ones_for_frames(frames: usize, target_dtype: TensorElementType) -> Self {
        Self::from_flags(
            vec![1, frames],
            std::iter::repeat_n(true, frames),
            target_dtype,
        )
    }

    fn as_input_value(&self) -> Result<SessionInputValue<'_>, InferenceError> {
        match self {
            Self::I64 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(session_run_err("canary_dec_enc_mask"))
            }
            Self::F32 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(session_run_err("canary_dec_enc_mask"))
            }
            Self::Bool { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(session_run_err("canary_dec_enc_mask"))
            }
        }
    }
}

fn resolve_outlet_name(
    outlets: &[Outlet],
    exact: &str,
    substring: &str,
    fallback_idx: usize,
    default_name: &str,
) -> String {
    outlets
        .iter()
        .find(|o| o.name() == exact)
        .or_else(|| outlets.iter().find(|o| o.name().contains(substring)))
        .or_else(|| outlets.get(fallback_idx))
        .map_or(default_name, Outlet::name)
        .to_owned()
}

fn resolve_outlet_index(
    outlets: &[Outlet],
    exact: &str,
    substrings: &[&str],
    fallback_idx: usize,
) -> usize {
    outlets
        .iter()
        .position(|o| o.name() == exact)
        .or_else(|| {
            substrings
                .iter()
                .find_map(|sub| outlets.iter().position(|o| o.name().contains(sub)))
        })
        .unwrap_or_else(|| fallback_idx.min(outlets.len().saturating_sub(1)))
}

struct CanaryAedModel {
    preprocessor: Session,
    encoder: Session,
    decoder: Session,
    tokenizer: TextTokenizer,
    prompt_tokens: Vec<i64>,
    eos_token_id: i64,
    max_decode_tokens: usize,
    mems_initial: TensorState,
    pre_in0: String,
    pre_in1: String,
    enc_in0: String,
    enc_in1: String,
    enc_emb_out_idx: usize,
    enc_mask_out_idx: usize,
    dec_input_ids_name: String,
    dec_enc_emb_name: String,
    dec_enc_mask_name: String,
    dec_mems_name: String,
    dec_logits_out_idx: usize,
    dec_mems_out_idx: usize,
    dec_mask_dtype: TensorElementType,
    active_ep: ExecutionProvider,
    fallback_reason: Option<String>,
}

impl CanaryAedModel {
    fn load(
        profile_id: &str,
        model_dir: &Path,
        plan: &ResolvedEpPlan,
    ) -> Result<Self, InferenceError> {
        const REQUIRED_FILES: [&str; 5] = [
            "nemo128.onnx",
            "encoder-model.int8.onnx",
            "decoder-model.int8.onnx",
            "vocab.txt",
            "config.json",
        ];
        for file in REQUIRED_FILES {
            let path = model_dir.join(file);
            if !path.is_file() {
                return Err(InferenceError::ModelFileMissing { path });
            }
        }

        let cpu_plan = ResolvedEpPlan::cpu_default(profile_id).with_intra_threads(1);
        let pre_built = build_session(&model_dir.join("nemo128.onnx"), &cpu_plan)?;
        let enc_built = build_session(&model_dir.join("encoder-model.int8.onnx"), plan)?;
        let dec_plan = aligned_decoder_plan(profile_id, enc_built.active_ep, plan, false);
        let dec_built = build_session(&model_dir.join("decoder-model.int8.onnx"), &dec_plan)?;

        let vocab_path = model_dir.join("vocab.txt");
        let tokenizer = TextTokenizer::from_tokens_txt(&vocab_path)?;
        let cfg = read_json_optional(&model_dir.join("config.json"));
        let max_sequence_length = json_positive_usize(cfg.as_ref(), "max_sequence_length")
            .unwrap_or(CANARY_DEFAULT_MAX_SEQ_LEN);
        let decoder_layers = json_positive_usize(cfg.as_ref(), "decoder_layers")
            .unwrap_or(CANARY_DEFAULT_DECODER_LAYERS);
        let decoder_hidden_size = json_positive_usize(cfg.as_ref(), "decoder_hidden_size")
            .unwrap_or(CANARY_DEFAULT_DECODER_HIDDEN_SIZE);

        let (prompt_tokens, eos_token_id) = build_canary_english_prompt_tokens(&tokenizer)
            .map_err(|reason| InferenceError::Tokenizer {
                path: vocab_path,
                reason,
            })?;
        let max_decode_tokens = max_sequence_length
            .saturating_sub(prompt_tokens.len())
            .clamp(1, CANARY_MAX_DECODE_CAP);

        let pre_inputs = pre_built.session.inputs();
        let pre_in0 = resolve_outlet_name(pre_inputs, "waveforms", "wave", 0, "waveforms");
        let pre_in1 = resolve_outlet_name(pre_inputs, "waveforms_lens", "len", 1, "waveforms_lens");

        let enc_inputs = enc_built.session.inputs();
        let enc_in0 = resolve_outlet_name(enc_inputs, "audio_signal", "audio", 0, "audio_signal");
        let enc_in1 = resolve_outlet_name(enc_inputs, "length", "len", 1, "length");
        let enc_outputs = enc_built.session.outputs();
        let enc_emb_out_idx = resolve_outlet_index(enc_outputs, "encoder_embeddings", &["emb"], 0);
        let enc_mask_out_idx = resolve_outlet_index(enc_outputs, "encoder_mask", &["mask"], 1);

        let dec_inputs = dec_built.session.inputs();
        let dec_input_ids_name =
            resolve_outlet_name(dec_inputs, "input_ids", "input_id", 0, "input_ids");
        let dec_enc_emb_name = resolve_outlet_name(
            dec_inputs,
            "encoder_embeddings",
            "emb",
            1,
            "encoder_embeddings",
        );
        let dec_enc_mask_name =
            resolve_outlet_name(dec_inputs, "encoder_mask", "mask", 2, "encoder_mask");
        let dec_mems_name =
            resolve_outlet_name(dec_inputs, "decoder_mems", "mem", 3, "decoder_mems");

        let dec_mask_dtype = dec_inputs
            .iter()
            .find(|o| o.name() == dec_enc_mask_name)
            .and_then(|o| match o.dtype() {
                ValueType::Tensor { ty, .. } => Some(*ty),
                _ => None,
            })
            .unwrap_or(TensorElementType::Int64);

        let mems_outlet_shape: Vec<i64> = dec_inputs
            .iter()
            .find(|o| o.name() == dec_mems_name)
            .and_then(|o| match o.dtype() {
                ValueType::Tensor { shape, .. } => Some(shape.iter().copied().collect()),
                _ => None,
            })
            .unwrap_or_default();
        let mems_shape =
            resolve_canary_mems_shape(&mems_outlet_shape, decoder_layers, decoder_hidden_size);
        let mems_initial = TensorState::F32 {
            shape: mems_shape,
            data: Vec::new(),
        };

        let dec_outputs = dec_built.session.outputs();
        let dec_logits_out_idx = resolve_outlet_index(dec_outputs, "logits", &["logit"], 0);
        let dec_mems_out_idx =
            resolve_outlet_index(dec_outputs, "decoder_hidden_states", &["hidden", "mem"], 1);

        let active_ep = enc_built.active_ep;
        let fallback_reason = enc_built.fallback_reason.or(dec_built.fallback_reason);

        Ok(Self {
            preprocessor: pre_built.session,
            encoder: enc_built.session,
            decoder: dec_built.session,
            tokenizer,
            prompt_tokens,
            eos_token_id,
            max_decode_tokens,
            mems_initial,
            pre_in0,
            pre_in1,
            enc_in0,
            enc_in1,
            enc_emb_out_idx,
            enc_mask_out_idx,
            dec_input_ids_name,
            dec_enc_emb_name,
            dec_enc_mask_name,
            dec_mems_name,
            dec_logits_out_idx,
            dec_mems_out_idx,
            dec_mask_dtype,
            active_ep,
            fallback_reason,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(String::new());
        }

        let features = run_nemo128_preprocessor(
            &mut self.preprocessor,
            &self.pre_in0,
            &self.pre_in1,
            audio_16k,
        )?;
        if features.data.is_empty() || features.len[0] <= 0 {
            return Ok(String::new());
        }

        let enc_out = self
            .encoder
            .run(ort::inputs![
                self.enc_in0.as_str() => TensorRef::from_array_view((features.dims.as_slice(), &features.data[..]))
                    .map_err(session_run_err("canary_enc_in"))?,
                self.enc_in1.as_str() => TensorRef::from_array_view(([1_usize], &features.len[..]))
                    .map_err(session_run_err("canary_enc_len"))?,
            ])
            .map_err(session_run_err("canary_encoder"))?;

        let (emb_shape, emb_data) = enc_out[self.enc_emb_out_idx]
            .try_extract_tensor::<f32>()
            .map_err(session_run_err("canary_enc_emb"))?;
        let emb_dims: Vec<usize> = emb_shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0))
            .collect();
        let emb_vec = emb_data.to_vec();
        if emb_vec.is_empty() || emb_dims.contains(&0) {
            return Ok(String::new());
        }

        let enc_mask = if self.enc_mask_out_idx != self.enc_emb_out_idx
            && let Some((_, mask_val)) = enc_out.iter().nth(self.enc_mask_out_idx)
        {
            CanaryMaskTensor::extract_for_dtype(&mask_val, self.dec_mask_dtype)?
        } else {
            let enc_frames = emb_dims.get(1).copied().unwrap_or(1).max(1);
            CanaryMaskTensor::ones_for_frames(enc_frames, self.dec_mask_dtype)
        };
        drop(enc_out);

        let mut mems = self.mems_initial.clone();
        let mut generated = Vec::new();
        let mut non_special = Vec::new();
        let mut prev_token = [0_i64; 1];

        for step in 0..self.max_decode_tokens {
            let step_tokens: &[i64] = if step == 0 {
                &self.prompt_tokens
            } else {
                &prev_token
            };
            let outputs = self
                .decoder
                .run(ort::inputs![
                    self.dec_input_ids_name.as_str() => TensorRef::from_array_view(([1_usize, step_tokens.len()], step_tokens))
                        .map_err(session_run_err("canary_dec_input_ids"))?,
                    self.dec_enc_emb_name.as_str() => TensorRef::from_array_view((emb_dims.as_slice(), emb_vec.as_slice()))
                        .map_err(session_run_err("canary_dec_enc_emb"))?,
                    self.dec_enc_mask_name.as_str() => enc_mask.as_input_value()?,
                    self.dec_mems_name.as_str() => mems.as_input_value()?,
                ])
                .map_err(session_run_err("canary_decoder"))?;

            let (logits_shape, logits) = outputs[self.dec_logits_out_idx]
                .try_extract_tensor::<f32>()
                .map_err(session_run_err("canary_dec_logits"))?;
            let vocab = usize::try_from(*logits_shape.last().unwrap_or(&0)).unwrap_or(0);
            if vocab == 0 || logits.len() < vocab {
                break;
            }
            let next_tok = argmax_finite_token(&logits[logits.len() - vocab..]);
            if self.dec_mems_out_idx != self.dec_logits_out_idx
                && let Some((_, mems_val)) = outputs.iter().nth(self.dec_mems_out_idx)
            {
                mems.update_from_output(&mems_val)?;
            }
            drop(outputs);

            let Some(tok) = next_tok else {
                break;
            };
            if tok == self.eos_token_id {
                break;
            }
            if record_token_and_check_loop(
                &mut generated,
                &mut non_special,
                &self.tokenizer,
                tok,
                "Canary",
            ) {
                return Ok(String::new());
            }
            prev_token[0] = tok;
        }

        if generated.is_empty() {
            return Ok(String::new());
        }
        let filtered = filter_canary_output_tokens(&self.tokenizer, &generated);
        if filtered.is_empty() {
            return Ok(String::new());
        }
        let text = self.tokenizer.decode_ids(&filtered);
        if is_non_speech_or_degenerate_repetition(&text) {
            return Ok(String::new());
        }
        Ok(text)
    }
}

enum AsrModel {
    Zipformer(Box<ZipformerModel>),
    SenseVoice(Box<SenseVoiceModel>),
    Moonshine(Box<Seq2SeqModel>),
    Whisper(Box<Seq2SeqModel>),
    Parakeet(Box<ParakeetTdtModel>),
    Canary(Box<CanaryAedModel>),
    #[cfg(test)]
    TestStub {
        streaming: bool,
        empty_streaming: bool,
        empty_chunked: bool,
        empty_chunked_after_first: bool,
        scripted_streaming: std::collections::VecDeque<String>,
        scripted_chunked: std::collections::VecDeque<String>,
        chunked_decode_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    },
}

impl AsrModel {
    const fn active_ep(&self) -> ExecutionProvider {
        match self {
            Self::Zipformer(m) => m.active_ep,
            Self::SenseVoice(m) => m.active_ep,
            Self::Moonshine(m) | Self::Whisper(m) => m.active_ep,
            Self::Parakeet(m) => m.active_ep,
            Self::Canary(m) => m.active_ep,
            #[cfg(test)]
            Self::TestStub { .. } => ExecutionProvider::Cpu,
        }
    }

    fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::Zipformer(m) => m.fallback_reason.as_deref(),
            Self::SenseVoice(m) => m.fallback_reason.as_deref(),
            Self::Moonshine(m) | Self::Whisper(m) => m.fallback_reason.as_deref(),
            Self::Parakeet(m) => m.fallback_reason.as_deref(),
            Self::Canary(m) => m.fallback_reason.as_deref(),
            #[cfg(test)]
            Self::TestStub { .. } => None,
        }
    }

    const fn is_streaming(&self) -> bool {
        match self {
            Self::Zipformer(_) => true,
            #[cfg(test)]
            Self::TestStub { streaming, .. } => *streaming,
            _ => false,
        }
    }

    fn decode_streaming_chunk(
        &mut self,
        zipformer_state: &mut Option<ZipformerStreamState>,
        samples_16k: &[f32],
    ) -> Result<Option<String>, InferenceError> {
        match self {
            Self::Zipformer(z) => {
                let Some(z_state) = zipformer_state.as_mut() else {
                    return Ok(None);
                };
                Ok(Some(z.decode_chunk(z_state, samples_16k)?))
            }
            #[cfg(test)]
            Self::TestStub {
                streaming: true,
                empty_streaming,
                scripted_streaming,
                ..
            } => {
                if let Some(scripted) = scripted_streaming.pop_front() {
                    return Ok(Some(scripted));
                }
                if *empty_streaming {
                    return Ok(Some(String::new()));
                }
                let text = if samples_16k.iter().copied().sum::<f32>() >= 0.0 {
                    "streaming positive"
                } else {
                    "streaming negative"
                };
                Ok(Some(text.to_owned()))
            }
            _ => Ok(None),
        }
    }

    fn finalize_streaming(
        &mut self,
        zipformer_state: &mut Option<ZipformerStreamState>,
        tail_samples: &[f32],
        fallback_partial: String,
    ) -> Result<String, InferenceError> {
        match self {
            Self::Zipformer(z) => {
                let Some(z_state) = zipformer_state.as_mut() else {
                    return Ok(fallback_partial);
                };
                z.finalize_stream(z_state, tail_samples)
            }
            #[cfg(test)]
            Self::TestStub {
                streaming: true,
                empty_streaming,
                scripted_streaming,
                ..
            } => {
                if let Some(scripted) = scripted_streaming.pop_front() {
                    return Ok(scripted);
                }
                if *empty_streaming {
                    Ok(String::new())
                } else if fallback_partial.is_empty() {
                    Ok("streaming final".to_owned())
                } else {
                    Ok(fallback_partial)
                }
            }
            _ => Ok(fallback_partial),
        }
    }

    fn transcribe_chunked(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        match self {
            Self::Zipformer(m) => m.transcribe_standalone(audio_16k),
            Self::SenseVoice(m) => m.transcribe(audio_16k),
            Self::Moonshine(m) | Self::Whisper(m) => m.transcribe(audio_16k),
            Self::Parakeet(m) => m.transcribe(audio_16k),
            Self::Canary(m) => m.transcribe(audio_16k),
            #[cfg(test)]
            Self::TestStub {
                empty_chunked,
                empty_chunked_after_first,
                scripted_chunked,
                chunked_decode_calls,
                ..
            } => {
                let call_idx =
                    chunked_decode_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Some(scripted) = scripted_chunked.pop_front() {
                    return Ok(scripted);
                }
                if *empty_chunked || (*empty_chunked_after_first && call_idx > 0) {
                    return Ok(String::new());
                }
                let text = if audio_16k.iter().copied().sum::<f32>() >= 0.0 {
                    "chunked positive"
                } else {
                    "chunked negative"
                };
                Ok(text.to_owned())
            }
        }
    }
}

fn samples_to_ms(samples: usize) -> u64 {
    u64::try_from(samples).unwrap_or(u64::MAX) / 16
}

#[derive(Default)]
struct AudioWindow {
    samples: Vec<f32>,
    start_ms: Option<u64>,
    start_sample: usize,
}

impl AudioWindow {
    fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn clear(&mut self) {
        self.samples.clear();
        self.start_ms = None;
        self.start_sample = 0;
    }

    fn push(&mut self, samples: &[f32], timestamp_ms: u64, start_sample: usize) {
        if samples.is_empty() {
            return;
        }
        if self.samples.is_empty() {
            self.start_ms = Some(timestamp_ms);
            self.start_sample = start_sample;
        }
        self.samples.extend_from_slice(samples);
    }

    fn push_capped(
        &mut self,
        samples: &[f32],
        timestamp_ms: u64,
        start_sample: usize,
        max_samples: usize,
    ) {
        if samples.is_empty() || max_samples == 0 {
            return;
        }
        let end_sample = start_sample.saturating_add(samples.len());
        let end_ms = timestamp_ms.saturating_add(samples_to_ms(samples.len()));
        if samples.len() >= max_samples {
            let skip = samples.len() - max_samples;
            self.samples.clear();
            self.samples.extend_from_slice(&samples[skip..]);
            self.start_sample = end_sample.saturating_sub(self.samples.len());
            self.start_ms = Some(end_ms.saturating_sub(samples_to_ms(self.samples.len())));
            return;
        }
        self.push(samples, timestamp_ms, start_sample);
        if self.samples.len() > max_samples {
            let excess = self.samples.len() - max_samples;
            self.samples.drain(..excess);
            self.start_sample = end_sample.saturating_sub(self.samples.len());
            self.start_ms = Some(end_ms.saturating_sub(samples_to_ms(self.samples.len())));
        }
    }
}

/// Independent per-source (`Mic` or `System`) buffering and streaming state.
struct SourceChannelState {
    source: AudioSource,
    buffer: Vec<f32>,
    pending_stream: Vec<f32>,
    pre_roll: AudioWindow,
    onset: AudioWindow,
    zipformer: Option<ZipformerStreamState>,
    utterance_start_ms: Option<u64>,
    utterance_start_sample: usize,
    utterance_samples: usize,
    total_samples_seen: usize,
    trailing_silence_samples: usize,
    samples_since_partial: usize,
    has_speech: bool,
    last_partial_text: String,
}

impl SourceChannelState {
    fn new(source: AudioSource, zipformer: Option<ZipformerStreamState>) -> Self {
        Self {
            source,
            buffer: Vec::new(),
            pending_stream: Vec::new(),
            pre_roll: AudioWindow::default(),
            onset: AudioWindow::default(),
            zipformer,
            utterance_start_ms: None,
            utterance_start_sample: 0,
            utterance_samples: 0,
            total_samples_seen: 0,
            trailing_silence_samples: 0,
            samples_since_partial: 0,
            has_speech: false,
            last_partial_text: String::new(),
        }
    }

    /// Applies per-channel VAD hysteresis gating with a rolling `96 ms` pre-roll buffer and
    /// `128 ms` (`4 * 512`) consecutive onset confirmation.
    ///
    /// Returns `true` when the channel has an active speech utterance ready for endpointing or
    /// partial decoding, or `false` when the chunk was retained in pre-roll or is awaiting onset.
    fn ingest_chunk(
        &mut self,
        chunk: &IpcAudioChunk,
        rms: f32,
        is_streaming: bool,
        buffer_audio: bool,
    ) -> bool {
        let samples = &chunk.samples;
        let timestamp_ms = chunk.timestamp_ms;
        let chunk_start_sample = self.total_samples_seen;
        self.total_samples_seen = self.total_samples_seen.saturating_add(samples.len());

        let mut append_active = |slice: &[f32]| {
            self.utterance_samples = self.utterance_samples.saturating_add(slice.len());
            if buffer_audio {
                self.buffer.extend_from_slice(slice);
            }
            self.samples_since_partial = self.samples_since_partial.saturating_add(slice.len());
            if is_streaming {
                self.pending_stream.extend_from_slice(slice);
            }
        };

        if self.has_speech {
            let is_sustained = (chunk.vad_probability >= VAD_SUSTAIN_PROB_THRESHOLD
                || chunk.vad_speech)
                && rms >= MIN_SPEECH_RMS_SANITY;
            if is_sustained {
                self.trailing_silence_samples = 0;
            } else {
                self.trailing_silence_samples =
                    self.trailing_silence_samples.saturating_add(samples.len());
            }
            append_active(samples);
            return true;
        }

        let is_onset_candidate = (chunk.vad_probability >= VAD_ONSET_PROB_THRESHOLD
            || chunk.vad_speech)
            && rms >= MIN_SPEECH_RMS_SANITY;
        if !is_onset_candidate {
            if !self.onset.is_empty() {
                let onset_ts = self.onset.start_ms.unwrap_or(timestamp_ms);
                self.pre_roll.push_capped(
                    &self.onset.samples,
                    onset_ts,
                    self.onset.start_sample,
                    PRE_ROLL_MAX_SAMPLES,
                );
                self.onset.clear();
            }
            self.pre_roll.push_capped(
                samples,
                timestamp_ms,
                chunk_start_sample,
                PRE_ROLL_MAX_SAMPLES,
            );
            return false;
        }

        self.onset.push(samples, timestamp_ms, chunk_start_sample);
        if self.onset.len() < SPEECH_ONSET_MIN_SAMPLES {
            return false;
        }

        self.has_speech = true;
        self.trailing_silence_samples = 0;

        if self.pre_roll.is_empty() {
            self.utterance_start_ms = self.onset.start_ms;
            self.utterance_start_sample = self.onset.start_sample;
        } else {
            self.utterance_start_ms = self.pre_roll.start_ms.or(self.onset.start_ms);
            self.utterance_start_sample = self.pre_roll.start_sample;
            append_active(&self.pre_roll.samples);
            self.pre_roll.clear();
        }

        append_active(&self.onset.samples);
        self.onset.clear();
        true
    }

    fn reset_utterance(&mut self, model: &AsrModel) {
        self.buffer.clear();
        self.pending_stream.clear();
        self.pre_roll.clear();
        self.onset.clear();
        self.utterance_start_ms = None;
        self.utterance_samples = 0;
        self.trailing_silence_samples = 0;
        self.samples_since_partial = 0;
        self.has_speech = false;
        self.last_partial_text.clear();
        if let (AsrModel::Zipformer(z), Some(st)) = (model, self.zipformer.as_mut()) {
            st.reset(z);
        }
    }
}

fn combine_engine_fallback_reason(
    model_fallback: Option<&str>,
    diarizer_fallback: Option<&str>,
) -> Option<String> {
    let primary = model_fallback.map(str::trim).filter(|s| !s.is_empty());
    let secondary = diarizer_fallback.map(str::trim).filter(|s| !s.is_empty());
    match (primary, secondary) {
        (Some(a), Some(b)) => {
            warn!(
                primary_fallback = %a,
                diarizer_fallback = %b,
                "both primary ASR model and overlap separator reported fallback; preferring primary ASR notice"
            );
            Some(a.to_owned())
        }
        (Some(a), None) => Some(a.to_owned()),
        (None, Some(b)) => Some(b.to_owned()),
        (None, None) => None,
    }
}

/// Multi-profile ONNX Runtime ASR engine handling dual-source (`Mic` and `System`) audio streams,
/// optional dual-channel speaker diarization (`Speaker 1`, `Speaker 2`, ...), and overlap-gated
/// `Conv-TasNet`.
pub struct ProfileAsrEngine {
    profile_id: String,
    model: AsrModel,
    diarizer: SpeakerDiarizer,
    mic_channel: SourceChannelState,
    system_channel: SourceChannelState,
    fallback_reason: Option<String>,
}

impl ProfileAsrEngine {
    /// Loads the catalog ASR profile from `model_dir` using the resolved execution provider policy.
    pub fn load(
        profile_id: &str,
        model_dir: &Path,
        requested_ep: ExecutionProvider,
        diarizer: SpeakerDiarizer,
    ) -> Result<Self, InferenceError> {
        let Some(spec) = find_profile(profile_id) else {
            return Err(InferenceError::UnknownProfile {
                profile_id: profile_id.to_owned(),
            });
        };
        if spec.kind != ModelKind::Asr {
            return Err(InferenceError::UnknownProfile {
                profile_id: profile_id.to_owned(),
            });
        }

        let plan = resolve_execution_provider(profile_id, requested_ep);
        let model = match profile_id {
            "streaming-bilingual-zh-en" => AsrModel::Zipformer(Box::new(ZipformerModel::load(
                model_dir,
                "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.int8.onnx",
                "joiner-epoch-99-avg-1.int8.onnx",
                "tokens.txt",
                &plan,
            )?)),
            "streaming-en" => AsrModel::Zipformer(Box::new(ZipformerModel::load(
                model_dir,
                "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
                "tokens.txt",
                &plan,
            )?)),
            "sense-voice-cjk-en" => {
                AsrModel::SenseVoice(Box::new(SenseVoiceModel::load(model_dir, &plan)?))
            }
            "moonshine-base-en" => {
                AsrModel::Moonshine(Box::new(Seq2SeqModel::load_moonshine(model_dir, &plan)?))
            }
            "whisper-base-int8"
            | WHISPER_FP32_PROFILE_ID
            | DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID
            | WHISPER_LARGE_V3_FP32_PROFILE_ID => {
                let int8 = profile_id == "whisper-base-int8";
                let forced_lang =
                    (profile_id == DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID).then_some("<|en|>");
                AsrModel::Whisper(Box::new(Seq2SeqModel::load_whisper(
                    profile_id,
                    model_dir,
                    int8,
                    forced_lang,
                    &plan,
                    requested_ep,
                )?))
            }
            PARAKEET_TDT_V2_PROFILE_ID | PARAKEET_TDT_V3_PROFILE_ID => AsrModel::Parakeet(
                Box::new(ParakeetTdtModel::load(profile_id, model_dir, &plan)?),
            ),
            CANARY_1B_V2_PROFILE_ID => AsrModel::Canary(Box::new(CanaryAedModel::load(
                profile_id, model_dir, &plan,
            )?)),
            _ => {
                return Err(InferenceError::UnknownProfile {
                    profile_id: profile_id.to_owned(),
                });
            }
        };

        let mic_zip = match &model {
            AsrModel::Zipformer(z) => Some(z.new_stream_state()),
            _ => None,
        };
        let system_zip = match &model {
            AsrModel::Zipformer(z) => Some(z.new_stream_state()),
            _ => None,
        };

        let fallback_reason =
            combine_engine_fallback_reason(model.fallback_reason(), diarizer.fallback_reason());

        debug!(
            profile_id,
            active_ep = %model.active_ep(),
            streaming = model.is_streaming(),
            diarization = diarizer.is_diarization_active(),
            separation = diarizer.is_separation_active(),
            fallback_reason = ?fallback_reason,
            "ProfileAsrEngine initialized"
        );

        Ok(Self {
            profile_id: profile_id.to_owned(),
            model,
            diarizer,
            mic_channel: SourceChannelState::new(AudioSource::Mic, mic_zip),
            system_channel: SourceChannelState::new(AudioSource::System, system_zip),
            fallback_reason,
        })
    }

    /// Returns the loaded catalog ASR profile ID.
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// Returns the actually active ONNX Runtime execution provider.
    pub const fn active_ep(&self) -> ExecutionProvider {
        self.model.active_ep()
    }

    /// Returns `true` when dual-channel multi-speaker diarization is active.
    pub fn diarization_active(&self) -> bool {
        self.diarizer.is_diarization_active()
    }

    /// Returns `true` when overlap-gated 2-speaker `Conv-TasNet` separation is active.
    pub fn separation_active(&self) -> bool {
        self.diarizer.is_separation_active()
    }

    /// Returns any GPU->CPU fallback explanation recorded while loading this engine.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    fn needs_audio_buffer(&self) -> bool {
        !self.model.is_streaming() || self.diarizer.is_diarization_active()
    }

    /// Processes a single tagged 16 kHz mono audio chunk and returns any `Partial` or `Final` events.
    pub fn process_audio(
        &mut self,
        chunk: &IpcAudioChunk,
    ) -> Result<Vec<WorkerResponse>, InferenceError> {
        if chunk.samples.is_empty() {
            return Ok(Vec::new());
        }

        let is_streaming = self.model.is_streaming();
        let buffer_audio = self.needs_audio_buffer();
        let rms = compute_rms(&chunk.samples);

        let channel = match chunk.source {
            AudioSource::Mic => &mut self.mic_channel,
            AudioSource::System => &mut self.system_channel,
        };

        if !channel.ingest_chunk(chunk, rms, is_streaming, buffer_audio) {
            return Ok(Vec::new());
        }

        let should_finalize = channel.trailing_silence_samples >= ENDPOINT_SILENCE_SAMPLES
            || channel.utterance_samples >= MAX_UTTERANCE_SAMPLES;

        // Check finalization BEFORE running rolling partial so chunked models never run
        // duplicate full inference on the same utterance boundary chunk.
        if should_finalize {
            return self.finalize_source(chunk.source);
        }

        let mut events = Vec::new();
        let model = &mut self.model;
        let channel = match chunk.source {
            AudioSource::Mic => &mut self.mic_channel,
            AudioSource::System => &mut self.system_channel,
        };

        if is_streaming {
            if channel.pending_stream.len() >= STREAMING_CHUNK_SAMPLES {
                let to_decode = std::mem::take(&mut channel.pending_stream);
                let source = channel.source;
                let default_speaker = source.default_speaker();
                let ts = channel.utterance_start_ms.unwrap_or(chunk.timestamp_ms);

                match model.decode_streaming_chunk(&mut channel.zipformer, &to_decode) {
                    Ok(Some(text)) => {
                        if !is_non_speech_or_degenerate_repetition(&text)
                            && text != channel.last_partial_text
                        {
                            channel.last_partial_text.clone_from(&text);
                            events.push(WorkerResponse::Partial {
                                source,
                                speaker_label: default_speaker,
                                text,
                                timestamp_ms: ts,
                                overlap: false,
                            });
                        }
                    }
                    Ok(None) => {}
                    Err(err) => {
                        channel.reset_utterance(&self.model);
                        return Err(err);
                    }
                }
            }
        } else if channel.samples_since_partial >= CHUNKED_PARTIAL_STRIDE_SAMPLES
            && channel.buffer.len() >= MIN_UTTERANCE_SAMPLES
        {
            channel.samples_since_partial = 0;
            let source = channel.source;
            let speaker = source.default_speaker();
            let ts = channel.utterance_start_ms.unwrap_or(chunk.timestamp_ms);
            match model.transcribe_chunked(&channel.buffer) {
                Ok(text) => {
                    if !is_non_speech_or_degenerate_repetition(&text)
                        && text != channel.last_partial_text
                    {
                        channel.last_partial_text.clone_from(&text);
                        events.push(WorkerResponse::Partial {
                            source,
                            speaker_label: speaker,
                            text,
                            timestamp_ms: ts,
                            overlap: false,
                        });
                    }
                }
                Err(err) => {
                    if channel.buffer.len() >= MAX_UTTERANCE_SAMPLES {
                        channel.reset_utterance(&self.model);
                    }
                    return Err(err);
                }
            }
        }

        Ok(events)
    }

    /// Flushes any buffered partial utterances on BOTH `Mic` and `System` channels and resets
    /// session diarization state unconditionally, returning the first error only after both finish.
    pub fn flush_session(&mut self) -> Result<Vec<WorkerResponse>, InferenceError> {
        let mut events = Vec::new();
        let mut first_err: Option<InferenceError> = None;

        match self.finalize_source(AudioSource::Mic) {
            Ok(mut mic_events) => events.append(&mut mic_events),
            Err(err) => first_err = Some(err),
        }
        match self.finalize_source(AudioSource::System) {
            Ok(mut system_events) => events.append(&mut system_events),
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
        }
        self.diarizer.reset();

        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(events)
        }
    }

    fn finalize_source(
        &mut self,
        source: AudioSource,
    ) -> Result<Vec<WorkerResponse>, InferenceError> {
        let is_streaming = self.model.is_streaming();
        let (audio, start_sample, timestamp_ms, streaming_text, had_partial) = {
            let model = &mut self.model;
            let ch = match source {
                AudioSource::Mic => &mut self.mic_channel,
                AudioSource::System => &mut self.system_channel,
            };
            if !ch.has_speech || ch.utterance_samples == 0 {
                ch.reset_utterance(model);
                return Ok(Vec::new());
            }

            let had_partial = !ch.last_partial_text.is_empty();
            let mut final_stream_text = String::new();
            let mut stream_err: Option<InferenceError> = None;
            if is_streaming {
                let fallback_partial = std::mem::take(&mut ch.last_partial_text);
                let rem = std::mem::take(&mut ch.pending_stream);
                match model.finalize_streaming(&mut ch.zipformer, &rem, fallback_partial) {
                    Ok(text) => final_stream_text = text,
                    Err(err) => stream_err = Some(err),
                }
            }

            let audio = std::mem::take(&mut ch.buffer);
            let start_sample = ch.utterance_start_sample;
            let timestamp_ms = ch.utterance_start_ms.unwrap_or(0);
            ch.reset_utterance(&self.model);

            if let Some(err) = stream_err {
                return Err(err);
            }
            (
                audio,
                start_sample,
                timestamp_ms,
                final_stream_text,
                had_partial,
            )
        };

        let clear_partial_if_needed = || {
            if had_partial {
                vec![WorkerResponse::Final {
                    source,
                    speaker_label: source.default_speaker(),
                    text: String::new(),
                    timestamp_ms,
                    overlap: false,
                }]
            } else {
                Vec::new()
            }
        };

        if is_streaming && is_non_speech_or_degenerate_repetition(&streaming_text) {
            return Ok(clear_partial_if_needed());
        }

        if self.diarizer.is_diarization_active() {
            let segments = self.diarizer.process_window(source, start_sample, &audio)?;
            let reuse_streaming_text =
                is_streaming && segments.len() == 1 && !streaming_text.is_empty();
            let mut out = Vec::with_capacity(segments.len());
            for seg in segments {
                let text = if reuse_streaming_text {
                    streaming_text.clone()
                } else if seg.audio.len() >= MIN_UTTERANCE_SAMPLES {
                    self.model.transcribe_chunked(&seg.audio)?
                } else {
                    String::new()
                };
                if !is_non_speech_or_degenerate_repetition(&text) {
                    out.push(WorkerResponse::Final {
                        source,
                        speaker_label: seg.speaker,
                        text,
                        timestamp_ms,
                        overlap: seg.overlap,
                    });
                }
            }
            if out.is_empty() {
                return Ok(clear_partial_if_needed());
            }
            return Ok(out);
        }

        let text = if is_streaming {
            streaming_text
        } else if audio.len() >= MIN_UTTERANCE_SAMPLES {
            self.model.transcribe_chunked(&audio)?
        } else {
            String::new()
        };

        if is_non_speech_or_degenerate_repetition(&text) {
            return Ok(clear_partial_if_needed());
        }

        let speaker_label = source.default_speaker();
        Ok(vec![WorkerResponse::Final {
            source,
            speaker_label,
            text,
            timestamp_ms,
            overlap: false,
        }])
    }
}

fn int1_view<'a>(
    val_i32: &'a [i32; 1],
    val_i64: &'a [i64; 1],
    ty: TensorElementType,
    stage: &'static str,
) -> Result<SessionInputValue<'a>, InferenceError> {
    match ty {
        TensorElementType::Int32 => TensorRef::from_array_view(([1_usize], &val_i32[..]))
            .map(Into::into)
            .map_err(session_run_err(stage)),
        _ => TensorRef::from_array_view(([1_usize], &val_i64[..]))
            .map(Into::into)
            .map_err(session_run_err(stage)),
    }
}

fn read_json_optional(path: &Path) -> Option<Value> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn json_i64(root: Option<&Value>, key: &str) -> Option<i64> {
    root?.get(key)?.as_i64()
}

fn json_positive_usize(root: Option<&Value>, key: &str) -> Option<usize> {
    json_i64(root, key)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_shape_initializes_batch_to_one_and_past_seq_to_zero() {
        // Standard Whisper / Moonshine 4D KV cache: [batch, num_heads, past_seq_len, head_dim]
        assert_eq!(resolve_kv_cache_shape(&[-1, 8, -1, 64]), vec![1, 8, 0, 64]);
        assert_eq!(resolve_kv_cache_shape(&[-1, 6, -1, 64]), vec![1, 6, 0, 64]);
        // 3D dynamic cache [batch, past_seq, dim]
        assert_eq!(resolve_kv_cache_shape(&[-1, -1, 512]), vec![1, 0, 512]);
    }

    #[test]
    fn whisper_prompt_tokens_starts_with_sot_only_without_hardcoding_language() {
        let json = serde_json::json!({
            "model": {
                "vocab": {
                    "<|startoftranscript|>": 50258,
                    "<|en|>": 50259,
                    "<|zh|>": 50260,
                    "<|transcribe|>": 50359,
                    "<|notimestamps|>": 50363
                }
            }
        })
        .to_string();
        let tok = TextTokenizer::from_hf_json_str(&json).expect("parse whisper vocab");
        assert_eq!(build_whisper_prompt_tokens(&tok, None), vec![50_258]);

        // Falls back to config.json decoder_start_token_id when SOT is absent from vocab.
        let minimal_json = serde_json::json!({
            "model": { "vocab": { "hello": 1 } }
        })
        .to_string();
        let minimal_tok = TextTokenizer::from_hf_json_str(&minimal_json).expect("parse minimal");
        let cfg = serde_json::json!({ "decoder_start_token_id": 50_258 });
        assert_eq!(
            build_whisper_prompt_tokens(&minimal_tok, Some(&cfg)),
            vec![50_258]
        );
    }

    #[test]
    fn select_whisper_language_token_picks_highest_language_and_ignores_non_language_and_nans() {
        let lang_ids = vec![50_259, 50_260, 50_265, 50_266]; // en, zh, fr, ja
        let mut logits = vec![-5.0_f32; 50_400];
        // A non-language token has a much higher logit and must be ignored.
        logits[100] = 99.0;
        logits[50_359] = 50.0;

        // Mandarin (<|zh|>) highest among language tokens.
        logits[50_259] = 1.0;
        logits[50_260] = 4.2;
        logits[50_265] = 0.5;
        logits[50_266] = 2.0;
        assert_eq!(
            select_whisper_language_token(&logits, &lang_ids),
            Some(50_260)
        );

        // Japanese (<|ja|>) highest while another language logit is NaN.
        logits[50_260] = f32::NAN;
        logits[50_266] = 6.5;
        assert_eq!(
            select_whisper_language_token(&logits, &lang_ids),
            Some(50_266)
        );

        // English (<|en|>) highest while another is +Inf (ignored as non-finite).
        logits[50_266] = f32::INFINITY;
        logits[50_259] = 3.1;
        assert_eq!(
            select_whisper_language_token(&logits, &lang_ids),
            Some(50_259)
        );

        // French (<|fr|>) highest.
        logits[50_265] = 7.25;
        assert_eq!(
            select_whisper_language_token(&logits, &lang_ids),
            Some(50_265)
        );

        // Empty candidates or all non-finite returns None.
        assert_eq!(select_whisper_language_token(&logits, &[]), None);
        let nan_logits = vec![f32::NAN; 10];
        assert_eq!(select_whisper_language_token(&nan_logits, &[1, 2, 3]), None);
    }

    #[test]
    fn softmax_prob_and_whisper_nospeech_threshold_behave_accurately() {
        // Two-element softmax: p = e^a / (e^a + e^0) => a = ln(p / (1 - p)).
        let logit_for_prob = |p: f32| (p / (1.0 - p)).ln();

        // 0.59 passes (< 0.60).
        let logits_pass = [0.0_f32, logit_for_prob(0.59)];
        let prob_pass = softmax_prob(&logits_pass, 1);
        assert!((prob_pass - 0.59).abs() < 1e-4, "got {prob_pass}");
        assert!(!should_suppress_whisper_nospeech(&logits_pass, Some(1)));

        // 0.60 suppresses (>= 0.60).
        let logits_boundary = [0.0_f32, logit_for_prob(0.6001)];
        let prob_boundary = softmax_prob(&logits_boundary, 1);
        assert!(prob_boundary >= WHISPER_NOSPEECH_THRESHOLD);
        assert!(should_suppress_whisper_nospeech(&logits_boundary, Some(1)));

        // 0.932 suppresses (observed in Spike #21 on synthetic silence).
        let logits_silence = [0.0_f32, logit_for_prob(0.932)];
        let prob_silence = softmax_prob(&logits_silence, 1);
        assert!((prob_silence - 0.932).abs() < 1e-3, "got {prob_silence}");
        assert!(should_suppress_whisper_nospeech(&logits_silence, Some(1)));

        // Exact threshold 0.60: e^ln(1.5) / (1 + 1.5) = 1.5 / 2.5 = 0.60.
        let logits_exact = [0.0_f32, 1.5_f32.ln()];
        let prob_exact = softmax_prob(&logits_exact, 1);
        assert!(
            (prob_exact - WHISPER_NOSPEECH_THRESHOLD).abs() < 1e-6,
            "got {prob_exact}"
        );
        assert!(should_suppress_whisper_nospeech(&logits_exact, Some(1)));

        // Large-magnitude logits remain numerically stable (no exp overflow).
        let large_logits = [1_000.0_f32, 1_000.0_f32];
        assert!((softmax_prob(&large_logits, 1) - 0.5).abs() < 1e-6);

        // NaN entries and out-of-bounds indices are handled safely without propagating NaN.
        let dirty = [f32::NAN, 10.0, 10.0];
        assert!((softmax_prob(&dirty, 1) - 0.5).abs() < 1e-5);
        assert_eq!(softmax_prob(&dirty, 0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(softmax_prob(&dirty, 99).to_bits(), 0.0_f32.to_bits());
        assert!(!should_suppress_whisper_nospeech(&dirty, None));
    }

    #[test]
    fn cross_profile_suppression_filters_non_speech_and_repetitions_while_preserving_real_speech() {
        let suppressed = [
            "",
            "   \t\n ",
            "[MUSIC]",
            "[Music]",
            "(gentle music)",
            "[BLANK_AUDIO]",
            "[APPLAUSE]",
            "(applause)",
            "(laughter)",
            "[SILENCE]",
            "(upbeat music)",
            "[Music] [Applause]",
            "♪",
            "♪ ♫",
            "♬ ♩",
            "（音乐）",
            "【音乐】",
            "...",
            "[Music].",
            "♪ (gentle music) ♫!",
            "the the the the",
            "Thank you. Thank you. Thank you.",
            "谢谢观看谢谢观看谢谢观看",
            "啊啊啊啊啊啊",
        ];
        for sample in suppressed {
            assert!(
                is_non_speech_or_degenerate_repetition(sample),
                "expected suppression for {sample:?}"
            );
        }

        let real_speech = [
            "Hello world",
            "Let's check item (2) today",
            "Let's review item (2) today",
            "你好世界",
            "Hello [Music]",
            "[Music] Hello",
            "[unclosed real words",
            "(unclosed speech",
            "OK",
            "Yes",
            "no, no",
            "wait, wait, what did you say?",
            "好，好",
            "谢谢",
            "哈哈",
            "1",
        ];
        for sample in real_speech {
            assert!(
                !is_non_speech_or_degenerate_repetition(sample),
                "must preserve real speech for {sample:?}"
            );
        }
    }

    #[test]
    fn token_repetition_loop_detects_single_token_and_ngram_loops_without_false_positives() {
        // Single-token repetition: 5 identical passes, 6 identical triggers.
        assert!(!has_token_repetition_loop(&[42, 42, 42, 42, 42]));
        assert!(has_token_repetition_loop(&[42, 42, 42, 42, 42, 42]));
        assert!(has_token_repetition_loop(&[1, 2, 3, 9, 9, 9, 9, 9, 9]));

        // 2..=8-token n-grams: 3 copies pass, 4 consecutive copies trigger.
        for n in 2_usize..=8 {
            let pattern: Vec<i64> = (0..n).map(|i| 100 + i64::try_from(i).unwrap()).collect();
            let mut three_copies = vec![7, 8];
            for _ in 0..3 {
                three_copies.extend_from_slice(&pattern);
            }
            assert!(
                !has_token_repetition_loop(&three_copies),
                "3 copies of {n}-gram must not trigger"
            );

            let mut four_copies = three_copies;
            four_copies.extend_from_slice(&pattern);
            assert!(
                has_token_repetition_loop(&four_copies),
                "4 copies of {n}-gram must trigger"
            );
        }

        // Normal varied or mildly emphatic token sequences stay unflagged.
        assert!(!has_token_repetition_loop(&[]));
        assert!(!has_token_repetition_loop(&[10, 20, 30, 40, 50, 60]));
        assert!(!has_token_repetition_loop(&[10, 10, 20, 30, 10, 10, 40]));
    }

    #[test]
    fn sensevoice_ctc_decoder_suppresses_nospeech_and_event_only_tags_while_keeping_speech() {
        let tokens = "\
<blk> 0
<|en|> 1
<|zh|> 2
<|NEUTRAL|> 3
<|Speech|> 4
<|nospeech|> 5
<|BGM|> 6
<|Applause|> 7
<|Laughter|> 8
<|Crying|> 9
<|Sneeze|> 10
<|Cough|> 11
▁Hello 12
▁world 13
. 14
▁the 15
";
        let tok = TextTokenizer::from_tokens_str(tokens).expect("parse sensevoice tokens");

        // <|nospeech|> suppresses unconditionally even if a stray token follows.
        assert_eq!(decode_sensevoice_ctc_ids(&tok, &[5]), "");
        assert_eq!(decode_sensevoice_ctc_ids(&tok, &[5, 12, 13]), "");

        // Non-speech event tags with no spoken text (or only punctuation) suppress.
        for event_id in [6_i64, 7, 8, 9, 10, 11] {
            assert_eq!(
                decode_sensevoice_ctc_ids(&tok, &[1, 3, event_id]),
                "",
                "event-only token id {event_id} must suppress"
            );
            assert_eq!(
                decode_sensevoice_ctc_ids(&tok, &[1, 3, event_id, 14]),
                "",
                "event + punctuation for token id {event_id} must suppress"
            );
        }

        // Normal speech with <|Speech|> or speech over <|BGM|> passes through.
        assert_eq!(
            decode_sensevoice_ctc_ids(&tok, &[1, 3, 4, 12, 13]),
            "Hello world"
        );
        assert_eq!(
            decode_sensevoice_ctc_ids(&tok, &[1, 3, 6, 12, 13]),
            "Hello world"
        );

        // Degenerate repetition under <|Speech|> is still suppressed.
        assert_eq!(
            decode_sensevoice_ctc_ids(&tok, &[1, 3, 4, 15, 15, 15, 15]),
            ""
        );
    }

    #[test]
    fn moonshine_max_decode_tokens_scales_with_audio_duration() {
        // Short 0.5 s audio clamps to floor 16 (prevents repetition loops).
        assert_eq!(moonshine_max_decode_tokens(8_000), 16);
        // 5 s audio -> 50 tokens.
        assert_eq!(moonshine_max_decode_tokens(80_000), 50);
        // 30 s audio clamps to 192.
        assert_eq!(moonshine_max_decode_tokens(480_000), 192);
    }

    #[test]
    fn parakeet_tdt_duration_stepping_handles_blank_zero_dur_positive_dur_and_cap() {
        let blank_id = 1024;
        // Blank with dur=0 must still advance by 1 (never stall).
        assert_eq!(
            tdt_step_transition(blank_id, blank_id, 0, 5, 2),
            (false, 6, 0)
        );
        // Blank with dur=3 skips 3 encoder frames.
        assert_eq!(
            tdt_step_transition(blank_id, blank_id, 3, 5, 1),
            (false, 8, 0)
        );
        // Non-blank with dur=0 emits token and stays at t (allows multi-token per frame).
        assert_eq!(tdt_step_transition(42, blank_id, 0, 5, 0), (true, 5, 1));
        // Non-blank with dur=2 emits token AND advances t by 2, resetting emitted_at_t.
        assert_eq!(tdt_step_transition(42, blank_id, 2, 5, 3), (true, 7, 0));
        // Non-blank with dur=0 hitting MAX_TDT_SYMBOLS_PER_STEP forces advance by 1.
        assert_eq!(
            tdt_step_transition(42, blank_id, 0, 5, MAX_TDT_SYMBOLS_PER_STEP - 1),
            (true, 6, 0)
        );
    }

    #[test]
    fn parakeet_state_output_mapping_prefers_named_outputs() {
        let outs = vec![
            "outputs".to_owned(),
            "prednet_lengths".to_owned(),
            "output_states_1".to_owned(),
            "output_states_2".to_owned(),
        ];
        assert_eq!(
            find_parakeet_state_output_index("input_states_1", &outs, 99),
            2
        );
        assert_eq!(
            find_parakeet_state_output_index("input_states_2", &outs, 99),
            3
        );
    }

    #[test]
    fn zipformer_streaming_fbank_slicing_matches_batch_without_duplicate_frames() {
        let audio: Vec<f32> = (0..16_000)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
            })
            .collect();

        let (batch_flat, batch_frames, batch_dim) = extract_kaldi_fbank_flat(
            &audio,
            &FbankConfig {
                snip_edges: true,
                ..FbankConfig::default()
            },
        );

        let mut tail = Vec::new();
        let mut streamed_flat = Vec::new();
        let mut streamed_frames = 0_usize;
        for chunk in audio.chunks(2_560) {
            let (chunk_flat, n, dim) = extract_streaming_fbank_frames(&mut tail, chunk);
            if n > 0 {
                assert_eq!(dim, KALDI_FEAT_DIM);
                streamed_flat.extend_from_slice(&chunk_flat);
                streamed_frames += n;
            }
        }

        assert_eq!(streamed_frames, batch_frames);
        assert_eq!(batch_dim, KALDI_FEAT_DIM);
        assert_eq!(streamed_flat.len(), batch_flat.len());
        for (a, b) in streamed_flat.iter().zip(batch_flat.iter()) {
            assert!((a - b).abs() < 1e-5, "frame drift: {a} vs {b}");
        }
    }

    #[test]
    fn profile_asr_engine_rejects_unknown_and_non_asr_profiles() {
        let err = ProfileAsrEngine::load(
            "nonexistent-profile",
            Path::new("C:/nonexistent"),
            ExecutionProvider::Auto,
            SpeakerDiarizer::disabled(),
        )
        .err()
        .expect("unknown profile must fail");
        assert!(matches!(err, InferenceError::UnknownProfile { .. }));

        let vad_err = ProfileAsrEngine::load(
            "silero-vad-v6.3",
            Path::new("C:/nonexistent"),
            ExecutionProvider::Auto,
            SpeakerDiarizer::disabled(),
        )
        .err()
        .expect("VAD profile is not an ASR profile");
        assert!(matches!(vad_err, InferenceError::UnknownProfile { .. }));
    }

    #[test]
    fn resolve_whisper_n_mels_reads_config_and_applies_profile_aware_fallback() {
        let cfg_128 = serde_json::json!({ "num_mel_bins": 128 });
        let cfg_80 = serde_json::json!({ "num_mel_bins": 80 });
        let cfg_missing = serde_json::json!({ "d_model": 1280 });
        let cfg_zero = serde_json::json!({ "num_mel_bins": 0 });

        // Explicit config.json num_mel_bins takes precedence.
        assert_eq!(
            resolve_whisper_n_mels(WHISPER_FP32_PROFILE_ID, Some(&cfg_128)),
            128
        );
        assert_eq!(
            resolve_whisper_n_mels(WHISPER_LARGE_V3_FP32_PROFILE_ID, Some(&cfg_128)),
            128
        );
        assert_eq!(
            resolve_whisper_n_mels(DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID, Some(&cfg_128)),
            128
        );
        assert_eq!(
            resolve_whisper_n_mels(WHISPER_LARGE_V3_FP32_PROFILE_ID, Some(&cfg_80)),
            80
        );

        // Missing or invalid num_mel_bins falls back to 128 for Large v3 / Distil v3.5 and 80 otherwise.
        for cfg in [None, Some(&cfg_missing), Some(&cfg_zero)] {
            assert_eq!(
                resolve_whisper_n_mels(DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID, cfg),
                128
            );
            assert_eq!(
                resolve_whisper_n_mels(WHISPER_LARGE_V3_FP32_PROFILE_ID, cfg),
                128
            );
            assert_eq!(resolve_whisper_n_mels(WHISPER_FP32_PROFILE_ID, cfg), 80);
            assert_eq!(resolve_whisper_n_mels("whisper-base-int8", cfg), 80);
        }
    }

    #[test]
    fn resolve_whisper_step0_language_honors_forced_english_and_multilingual_v3_100_tokens() {
        let v3_lang_ids: Vec<i64> = (50_259..=50_358).collect();
        assert_eq!(v3_lang_ids.len(), 100);
        let en_id = 50_259_i64;
        let zh_id = 50_260_i64;
        let yue_id = 50_358_i64;

        let mut logits = vec![-6.0_f32; 51_866];
        logits[usize::try_from(en_id).unwrap()] = 1.2;
        logits[usize::try_from(zh_id).unwrap()] = 4.5;
        logits[usize::try_from(yue_id).unwrap()] = 8.75;
        // Higher non-language control token must never be selected.
        logits[50_360] = 50.0;

        // Multilingual Whisper Large v3 (forced_language_token_id = None) picks highest of all 100 languages (<|yue|>).
        assert_eq!(
            resolve_whisper_step0_language(&logits, None, &v3_lang_ids),
            Some(yue_id)
        );

        // English-forced Distil-Whisper Large v3.5 always keeps <|en|> even when non-English logits score higher.
        assert_eq!(
            resolve_whisper_step0_language(&logits, Some(en_id), &v3_lang_ids),
            Some(en_id)
        );
        assert_eq!(
            resolve_whisper_step0_language(&[], Some(en_id), &[]),
            Some(en_id)
        );
    }

    #[test]
    fn whisper_large_v3_nospeech_token_50363_suppresses_at_or_above_threshold() {
        // Whisper Large v3 51,866-token vocab places <|nospeech|> at 50,363.
        let nospeech_id = 50_363_i64;
        let nospeech_idx = usize::try_from(nospeech_id).unwrap();
        let en_idx = 50_259_usize;
        let mut logits = vec![-100.0_f32; 51_866];

        // Below threshold: p(<|nospeech|>) = 1 / (1 + e^0.2) ~= 0.45 < 0.60.
        logits[en_idx] = 0.2;
        logits[nospeech_idx] = 0.0;
        assert!(softmax_prob(&logits, nospeech_idx) < WHISPER_NOSPEECH_THRESHOLD);
        assert!(!should_suppress_whisper_nospeech(
            &logits,
            Some(nospeech_id)
        ));

        // At/above threshold: p(<|nospeech|>) = 1.5 / 2.5 = 0.60 >= 0.60 -> suppressed.
        logits[en_idx] = 0.0;
        logits[nospeech_idx] = 1.5_f32.ln();
        assert!(softmax_prob(&logits, nospeech_idx) >= WHISPER_NOSPEECH_THRESHOLD - 1e-6);
        assert!(should_suppress_whisper_nospeech(&logits, Some(nospeech_id)));

        // High non-speech probability (~0.92) -> suppressed even before any forced <|en|> selection.
        logits[en_idx] = 0.0;
        logits[nospeech_idx] = 2.5;
        assert!(should_suppress_whisper_nospeech(&logits, Some(nospeech_id)));
    }

    #[test]
    fn profile_asr_engine_reports_missing_model_files_for_all_supported_asr_profiles() {
        let profiles = [
            "streaming-bilingual-zh-en",
            "streaming-en",
            "sense-voice-cjk-en",
            "moonshine-base-en",
            "whisper-base-int8",
            PARAKEET_TDT_V2_PROFILE_ID,
            PARAKEET_TDT_V3_PROFILE_ID,
            CANARY_1B_V2_PROFILE_ID,
            WHISPER_FP32_PROFILE_ID,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
        ];
        assert_eq!(profiles.len(), 11);
        for profile_id in profiles {
            let err = ProfileAsrEngine::load(
                profile_id,
                Path::new("C:/nonexistent_audex_models_dir"),
                ExecutionProvider::Auto,
                SpeakerDiarizer::disabled(),
            )
            .err()
            .unwrap_or_else(|| panic!("expected missing file error for {profile_id}"));
            assert!(
                matches!(err, InferenceError::ModelFileMissing { .. }),
                "profile {profile_id} returned unexpected error: {err}"
            );
        }
    }

    fn canary_sample_vocab(include_sp_space: bool) -> String {
        let mut vocab = String::from(
            "\
<unk> 0
<|endoftext|> 3
<|startoftranscript|> 4
<|pnc|> 5
<|nopnc|> 6
<|itn|> 7
<|noitn|> 8
<|timestamp|> 9
<|notimestamp|> 10
<|diarize|> 11
<|nodiarize|> 12
<|startofcontext|> 13
<|emo:undefined|> 16
<|en|> 64
<|de|> 65
▁Hello 200
, 201
▁world 202
. 203
",
        );
        if include_sp_space {
            vocab.push_str("\u{2581} 16053\n");
        }
        vocab
    }

    #[test]
    fn build_canary_english_prompt_tokens_handles_space_prefix_and_missing_required_tokens() {
        // With SentencePiece ▁ prefix (16053, matching istupakov/canary-1b-v2-onnx/vocab.txt).
        let tok_with_space =
            TextTokenizer::from_tokens_str(&canary_sample_vocab(true)).expect("parse canary vocab");
        let (prompt, eos) =
            build_canary_english_prompt_tokens(&tok_with_space).expect("canary prompt with space");
        assert_eq!(prompt, vec![16_053, 13, 4, 16, 64, 64, 5, 8, 10, 12]);
        assert_eq!(eos, 3);

        // Without space prefix: 9 required prompt tokens in exact order.
        let tok_no_space = TextTokenizer::from_tokens_str(&canary_sample_vocab(false))
            .expect("parse canary vocab without space");
        let (prompt_no_space, eos_no_space) =
            build_canary_english_prompt_tokens(&tok_no_space).expect("canary prompt without space");
        assert_eq!(prompt_no_space, vec![13, 4, 16, 64, 64, 5, 8, 10, 12]);
        assert_eq!(eos_no_space, 3);

        // Missing required prompt token (<|en|>) fails cleanly naming the token.
        let missing_en = canary_sample_vocab(true).replace("<|en|> 64\n", "");
        let tok_missing_en =
            TextTokenizer::from_tokens_str(&missing_en).expect("parse vocab missing <|en|>");
        let err_en = build_canary_english_prompt_tokens(&tok_missing_en)
            .expect_err("missing <|en|> must error");
        assert!(
            err_en.contains("<|en|>"),
            "error must name missing <|en|> token: {err_en}"
        );

        // Missing EOS token (<|endoftext|>) fails cleanly naming the token.
        let missing_eos = canary_sample_vocab(true).replace("<|endoftext|> 3\n", "");
        let tok_missing_eos =
            TextTokenizer::from_tokens_str(&missing_eos).expect("parse vocab missing EOS");
        let err_eos = build_canary_english_prompt_tokens(&tok_missing_eos)
            .expect_err("missing <|endoftext|> must error");
        assert!(
            err_eos.contains("<|endoftext|>"),
            "error must name missing <|endoftext|> token: {err_eos}"
        );
    }

    #[test]
    fn resolve_canary_mems_shape_handles_dynamic_and_explicit_dimensions() {
        // Static slots/kv_size with dynamic batch & history axes.
        assert_eq!(
            resolve_canary_mems_shape(&[16, -1, -1, 1024], 8, 1024),
            vec![16, 1, 0, 1024]
        );
        // Fully dynamic shape falls back to 2 * decoder_layers and decoder_hidden_size.
        assert_eq!(
            resolve_canary_mems_shape(&[-1, -1, -1, -1], 8, 1024),
            vec![16, 1, 0, 1024]
        );
        assert_eq!(
            resolve_canary_mems_shape(&[-1, -1, -1, -1], 6, 768),
            vec![12, 1, 0, 768]
        );
        // Zero/missing config dims fall back to Canary defaults (16, 1024).
        assert_eq!(
            resolve_canary_mems_shape(&[-1, -1, -1, -1], 0, 0),
            vec![16, 1, 0, 1024]
        );
        // Explicit positive slots and kv_size override config fallbacks while keeping [slots, 1, 0, kv_size].
        assert_eq!(
            resolve_canary_mems_shape(&[20, 1, 0, 512], 8, 1024),
            vec![20, 1, 0, 512]
        );
    }

    #[test]
    fn filter_canary_output_tokens_strips_control_tokens_and_preserves_sentencepiece_text() {
        let mut vocab = canary_sample_vocab(true);
        vocab.push_str("<|unclosed_ctrl 999\n");
        let tok = TextTokenizer::from_tokens_str(&vocab).expect("parse canary vocab");

        let raw = vec![13, 4, 16, 64, 5, 200, 201, 999, 202, 203, 0, 3];
        let filtered = filter_canary_output_tokens(&tok, &raw);
        assert_eq!(filtered, vec![200, 201, 202, 203]);
        assert_eq!(tok.decode_ids(&filtered), "Hello, world.");
    }

    #[test]
    fn canary_token_loop_early_stop_triggers_on_single_token_and_ngram_repetition() {
        let tok =
            TextTokenizer::from_tokens_str(&canary_sample_vocab(true)).expect("parse canary vocab");

        // 6 consecutive identical non-special tokens trigger early-stop (even with special token mixed in).
        let mut generated = Vec::new();
        let mut non_special = Vec::new();
        for step in 0..5 {
            assert!(
                !record_token_and_check_loop(&mut generated, &mut non_special, &tok, 200, "Canary"),
                "must not trigger at step {step}"
            );
        }
        assert!(!record_token_and_check_loop(
            &mut generated,
            &mut non_special,
            &tok,
            4,
            "Canary"
        ));
        assert!(record_token_and_check_loop(
            &mut generated,
            &mut non_special,
            &tok,
            200,
            "Canary"
        ));

        // 4 consecutive copies of a 2-token pattern trigger early-stop.
        let mut gen_ngram = Vec::new();
        let mut non_spec_ngram = Vec::new();
        let seq = [200, 202, 200, 202, 200, 202, 200];
        for &id in &seq {
            assert!(!record_token_and_check_loop(
                &mut gen_ngram,
                &mut non_spec_ngram,
                &tok,
                id,
                "Canary"
            ));
        }
        assert!(record_token_and_check_loop(
            &mut gen_ngram,
            &mut non_spec_ngram,
            &tok,
            202,
            "Canary"
        ));
    }

    #[test]
    fn canary_load_reports_model_file_missing_for_each_required_artifact() {
        let required = [
            "nemo128.onnx",
            "encoder-model.int8.onnx",
            "decoder-model.int8.onnx",
            "vocab.txt",
            "config.json",
        ];
        let plan = resolve_execution_provider(CANARY_1B_V2_PROFILE_ID, ExecutionProvider::Auto);
        for missing in required {
            let dir = tempfile::tempdir().expect("tempdir for canary missing file test");
            for file in required {
                if file != missing {
                    fs::write(dir.path().join(file), b"{}").expect("write dummy canary artifact");
                }
            }
            let err = CanaryAedModel::load(CANARY_1B_V2_PROFILE_ID, dir.path(), &plan)
                .err()
                .unwrap_or_else(|| panic!("missing {missing} must fail"));
            assert!(
                matches!(
                    &err,
                    InferenceError::ModelFileMissing { path }
                        if path.file_name().and_then(|n| n.to_str()) == Some(missing)
                ),
                "expected ModelFileMissing for {missing}, got: {err}"
            );
        }
    }

    #[test]
    fn profile_asr_engine_reports_missing_external_onnx_data_for_large_whisper_and_parakeet_v2() {
        // Parakeet-TDT v2 missing nemo128.onnx reports ModelFileMissing cleanly before ORT.
        let parakeet_dir = tempfile::tempdir().expect("tempdir for parakeet v2");
        let parakeet_err = ProfileAsrEngine::load(
            PARAKEET_TDT_V2_PROFILE_ID,
            parakeet_dir.path(),
            ExecutionProvider::Auto,
            SpeakerDiarizer::disabled(),
        )
        .err()
        .expect("missing parakeet v2 files must fail");
        assert!(
            matches!(
                &parakeet_err,
                InferenceError::ModelFileMissing { path }
                    if path.file_name().and_then(|n| n.to_str()) == Some("nemo128.onnx")
            ),
            "unexpected parakeet v2 error: {parakeet_err}"
        );

        // Distil-Whisper Large v3.5 with .onnx present but encoder_model.onnx_data missing.
        let distil_dir = tempfile::tempdir().expect("tempdir for distil whisper");
        for name in [
            "encoder_model.onnx",
            "decoder_model_merged.onnx",
            "tokenizer.json",
            "config.json",
        ] {
            fs::write(distil_dir.path().join(name), b"{}").expect("write dummy distil file");
        }
        let distil_err = ProfileAsrEngine::load(
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            distil_dir.path(),
            ExecutionProvider::Auto,
            SpeakerDiarizer::disabled(),
        )
        .err()
        .expect("missing encoder_model.onnx_data must fail");
        assert!(
            matches!(
                &distil_err,
                InferenceError::ModelFileMissing { path }
                    if path.file_name().and_then(|n| n.to_str()) == Some("encoder_model.onnx_data")
            ),
            "unexpected distil whisper error: {distil_err}"
        );

        // Whisper Large v3 with encoder_model.onnx_data present but decoder_model_merged.onnx_data missing.
        let large_v3_dir = tempfile::tempdir().expect("tempdir for whisper large v3");
        for name in [
            "encoder_model.onnx",
            "encoder_model.onnx_data",
            "decoder_model_merged.onnx",
            "tokenizer.json",
            "config.json",
        ] {
            fs::write(large_v3_dir.path().join(name), b"{}").expect("write dummy large v3 file");
        }
        let large_v3_err = ProfileAsrEngine::load(
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
            large_v3_dir.path(),
            ExecutionProvider::Auto,
            SpeakerDiarizer::disabled(),
        )
        .err()
        .expect("missing decoder_model_merged.onnx_data must fail");
        assert!(
            matches!(
                &large_v3_err,
                InferenceError::ModelFileMissing { path }
                    if path.file_name().and_then(|n| n.to_str())
                        == Some("decoder_model_merged.onnx_data")
            ),
            "unexpected whisper large v3 error: {large_v3_err}"
        );
    }

    #[test]
    fn zipformer_casing_normalizes_single_and_multi_sentence_english() {
        assert_eq!(
            normalize_zipformer_english_casing("HELLO WORLD THIS IS AUDEX"),
            "Hello world this is audex"
        );
        assert_eq!(
            normalize_zipformer_english_casing(
                "HELLO WORLD. HOW ARE YOU? EVERYTHING WORKS! GREAT."
            ),
            "Hello world. How are you? Everything works! Great."
        );
        assert_eq!(
            normalize_zipformer_english_casing("  \"HELLO WORLD!\" (NEXT SENTENCE.)"),
            "  \"Hello world!\" (Next sentence.)"
        );
    }

    #[test]
    fn zipformer_casing_preserves_pronoun_i_and_contractions() {
        assert_eq!(normalize_zipformer_english_casing("I"), "I");
        assert_eq!(normalize_zipformer_english_casing("I."), "I.");
        assert_eq!(normalize_zipformer_english_casing("I, I? I!"), "I, I? I!");
        assert_eq!(
            normalize_zipformer_english_casing(
                "SO I WENT AND I'M SURE I'LL FINISH BECAUSE I'VE TRIED AND I'D HELP."
            ),
            "So I went and I'm sure I'll finish because I've tried and I'd help."
        );
        assert_eq!(
            normalize_zipformer_english_casing("I’M READY, I’LL GO, I’VE SEEN IT, I’D LOVE TO."),
            "I’m ready, I’ll go, I’ve seen it, I’d love to."
        );
        assert_eq!(
            normalize_zipformer_english_casing("HE SAID 'I'M HERE' AND LEFT."),
            "He said 'I'm here' and left."
        );
    }

    #[test]
    fn zipformer_casing_handles_other_contractions_and_word_internal_apostrophes() {
        assert_eq!(
            normalize_zipformer_english_casing("DON'T WORRY, WE'RE SURE IT'S FINE."),
            "Don't worry, we're sure it's fine."
        );
        assert_eq!(
            normalize_zipformer_english_casing("I DON'T THINK WE'RE DONE AND IT'S LATE."),
            "I don't think we're done and it's late."
        );
        assert_eq!(
            normalize_zipformer_english_casing("FOO'I BAR AND 3I OR I2C BUS"),
            "Foo'i bar and 3i or i2c bus"
        );
    }

    #[test]
    fn zipformer_casing_handles_bilingual_cjk_english_and_punctuation() {
        assert_eq!(
            normalize_zipformer_english_casing("今天我们测试 AUDIO PIPELINE"),
            "今天我们测试 audio pipeline"
        );
        assert_eq!(
            normalize_zipformer_english_casing("AUDIO PIPELINE 今天测试"),
            "Audio pipeline 今天测试"
        );
        assert_eq!(
            normalize_zipformer_english_casing("今天测试。AUDIO IS READY"),
            "今天测试。Audio is ready"
        );
        assert_eq!(
            normalize_zipformer_english_casing("太棒了！WHAT A DEMO？YES I'M READY"),
            "太棒了！What a demo？Yes I'm ready"
        );
        assert_eq!(
            normalize_zipformer_english_casing("“今天测试。”AUDIO IS READY"),
            "“今天测试。”Audio is ready"
        );
    }

    #[test]
    fn zipformer_casing_handles_empty_whitespace_cjk_digits_and_multibyte_safely() {
        assert_eq!(normalize_zipformer_english_casing(""), "");
        assert_eq!(normalize_zipformer_english_casing("   \t\n "), "   \t\n ");
        assert_eq!(
            normalize_zipformer_english_casing("今天天气不错，没有英文。"),
            "今天天气不错，没有英文。"
        );
        assert_eq!(normalize_zipformer_english_casing("12345 !@#"), "12345 !@#");
        assert_eq!(
            normalize_zipformer_english_casing("VERSION 2.0 IS READY"),
            "Version 2.0 is ready"
        );
        assert_eq!(
            normalize_zipformer_english_casing("HELLO 😀 WORLD"),
            "Hello 😀 world"
        );
    }

    #[test]
    fn zipformer_decode_boundary_normalizes_while_non_zipformer_tokenizers_stay_untouched() {
        // Streaming Zipformer tokens.txt emits uppercase SentencePiece pieces.
        let zipformer_tok = TextTokenizer::from_tokens_str(
            "<blk> 0\n\u{2581}HELLO 1\n\u{2581}WORLD 2\n\u{2581}I'M 3\n\u{2581}READY 4\n",
        )
        .expect("parse zipformer tokens");
        assert_eq!(
            decode_zipformer_tokens(&zipformer_tok, &[1, 2, 3, 4]),
            "Hello world I'm ready"
        );

        // SenseVoice / Parakeet tokens.txt naturally carry mixed case and pass through untouched.
        let sensevoice_tok = TextTokenizer::from_tokens_str(
            "<blk> 0\n\u{2581}Audex 1\n\u{2581}uses 2\n\u{2581}CUDA 3\n\u{2581}API 4\n",
        )
        .expect("parse sensevoice tokens");
        assert_eq!(
            sensevoice_tok.decode_ids(&[1, 2, 3, 4]),
            "Audex uses CUDA API"
        );

        // Moonshine / Whisper tokenizer.json naturally carry mixed case and pass through untouched.
        let hf_json = serde_json::json!({
            "model": {
                "vocab": {
                    "\u{2581}Hello": 1,
                    "\u{2581}CUDA": 2,
                    "\u{2581}DirectML": 3
                }
            }
        })
        .to_string();
        let seq2seq_tok =
            TextTokenizer::from_hf_json_str(&hf_json).expect("parse hf tokenizer json");
        assert_eq!(seq2seq_tok.decode_ids(&[1, 2, 3]), "Hello CUDA DirectML");
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use audex_core::ports::SpeakerLabel;

    use crate::diarization::{
        OverlapSeparator, OverlapState, SpeakerClusterer, SpeakerEmbedder, SpeakerSegmenter,
    };

    struct TestSegmenter(OverlapState);
    impl SpeakerSegmenter for TestSegmenter {
        fn detect_overlap(&mut self, _audio_16k: &[f32]) -> Result<OverlapState, InferenceError> {
            Ok(self.0)
        }
    }

    struct TestFourVoiceEmbedder;
    impl SpeakerEmbedder for TestFourVoiceEmbedder {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        fn extract_embedding(&mut self, audio_16k: &[f32]) -> Result<Vec<f32>, InferenceError> {
            let mut active_sum = 0.0_f64;
            let mut active_count = 0_usize;
            for &sample in audio_16k {
                if sample.abs() > 1e-4 {
                    active_sum += f64::from(sample);
                    active_count += 1;
                }
            }
            let mean = if active_count > 0 {
                (active_sum / active_count as f64) as f32
            } else {
                0.0
            };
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

    struct TestTwoSpeakerSeparator;
    impl OverlapSeparator for TestTwoSpeakerSeparator {
        fn separate_two_speakers(
            &mut self,
            chunk_16k: &[f32],
        ) -> Result<[Vec<f32>; 2], InferenceError> {
            Ok([
                vec![0.45_f32; chunk_16k.len()],
                vec![-0.45_f32; chunk_16k.len()],
            ])
        }
    }

    fn make_stub_engine(streaming: bool, diarizer: SpeakerDiarizer) -> ProfileAsrEngine {
        make_stub_engine_with_options(streaming, false, diarizer, Arc::new(AtomicUsize::new(0)))
    }

    fn make_stub_engine_with_options(
        streaming: bool,
        empty_streaming: bool,
        diarizer: SpeakerDiarizer,
        chunked_decode_calls: Arc<AtomicUsize>,
    ) -> ProfileAsrEngine {
        make_stub_engine_full(
            streaming,
            empty_streaming,
            false,
            diarizer,
            chunked_decode_calls,
        )
    }

    fn make_stub_engine_full(
        streaming: bool,
        empty_streaming: bool,
        empty_chunked: bool,
        diarizer: SpeakerDiarizer,
        chunked_decode_calls: Arc<AtomicUsize>,
    ) -> ProfileAsrEngine {
        ProfileAsrEngine {
            profile_id: if streaming {
                "streaming-bilingual-zh-en".to_owned()
            } else {
                "sense-voice-cjk-en".to_owned()
            },
            model: AsrModel::TestStub {
                streaming,
                empty_streaming,
                empty_chunked,
                empty_chunked_after_first: false,
                scripted_streaming: std::collections::VecDeque::new(),
                scripted_chunked: std::collections::VecDeque::new(),
                chunked_decode_calls,
            },
            diarizer,
            mic_channel: SourceChannelState::new(AudioSource::Mic, None),
            system_channel: SourceChannelState::new(AudioSource::System, None),
            fallback_reason: None,
        }
    }

    fn make_scripted_engine(
        streaming: bool,
        scripted_streaming: &[&str],
        scripted_chunked: &[&str],
        diarizer: SpeakerDiarizer,
    ) -> ProfileAsrEngine {
        ProfileAsrEngine {
            profile_id: if streaming {
                "streaming-bilingual-zh-en".to_owned()
            } else {
                "moonshine-base-en".to_owned()
            },
            model: AsrModel::TestStub {
                streaming,
                empty_streaming: false,
                empty_chunked: false,
                empty_chunked_after_first: false,
                scripted_streaming: scripted_streaming.iter().map(|s| (*s).to_owned()).collect(),
                scripted_chunked: scripted_chunked.iter().map(|s| (*s).to_owned()).collect(),
                chunked_decode_calls: Arc::new(AtomicUsize::new(0)),
            },
            diarizer,
            mic_channel: SourceChannelState::new(AudioSource::Mic, None),
            system_channel: SourceChannelState::new(AudioSource::System, None),
            fallback_reason: None,
        }
    }

    fn constant_chunk_with_vad(
        source: AudioSource,
        timestamp_ms: u64,
        value: f32,
        len: usize,
        vad_probability: f32,
        vad_speech: bool,
    ) -> IpcAudioChunk {
        IpcAudioChunk {
            source,
            timestamp_ms,
            vad_probability,
            vad_speech,
            samples: vec![value; len],
        }
    }

    fn constant_chunk(
        source: AudioSource,
        timestamp_ms: u64,
        value: f32,
        len: usize,
    ) -> IpcAudioChunk {
        let is_speech = value.abs() >= 0.01;
        let vad_probability = if is_speech { 0.90 } else { 0.05 };
        constant_chunk_with_vad(source, timestamp_ms, value, len, vad_probability, is_speech)
    }

    #[test]
    fn asr_engine_routes_both_mic_and_system_through_diarizer_and_resets_on_flush() {
        for streaming in [true, false] {
            let diarizer = SpeakerDiarizer::with_components(
                Some(Box::new(TestSegmenter(OverlapState::SingleSpeaker))),
                Some(Box::new(TestFourVoiceEmbedder)),
                None,
                SpeakerClusterer::default(),
            );
            let mut engine = make_stub_engine(streaming, diarizer);
            assert!(engine.diarization_active());
            assert!(engine.needs_audio_buffer());

            // Live partial on Mic uses neutral SpeakerLabel::Mic without blocking on diarization.
            let partial_len = if streaming {
                STREAMING_CHUNK_SAMPLES
            } else {
                CHUNKED_PARTIAL_STRIDE_SAMPLES
            };
            let mic_partials = engine
                .process_audio(&constant_chunk(AudioSource::Mic, 100, 0.5, partial_len))
                .expect("mic partial");
            assert_eq!(mic_partials.len(), 1);
            assert!(matches!(
                &mic_partials[0],
                WorkerResponse::Partial {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Mic,
                    overlap: false,
                    ..
                }
            ));

            // Silence finalizes first Mic voice -> SpeakerLabel::Speaker(1).
            let first_mic_final = engine
                .process_audio(&constant_chunk(
                    AudioSource::Mic,
                    500,
                    0.0,
                    ENDPOINT_SILENCE_SAMPLES,
                ))
                .expect("mic speaker 1 final");
            assert_eq!(first_mic_final.len(), 1);
            assert!(matches!(
                &first_mic_final[0],
                WorkerResponse::Final {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Speaker(1),
                    overlap: false,
                    ..
                }
            ));

            // Second distinct voice on Mic -> SpeakerLabel::Speaker(2).
            let _ = engine
                .process_audio(&constant_chunk(AudioSource::Mic, 1_000, 0.15, 3_200))
                .expect("mic speaker 2 audio");
            let second_mic_final = engine
                .process_audio(&constant_chunk(
                    AudioSource::Mic,
                    1_500,
                    0.0,
                    ENDPOINT_SILENCE_SAMPLES,
                ))
                .expect("mic speaker 2 final");
            assert!(matches!(
                second_mic_final.as_slice(),
                [WorkerResponse::Final {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Speaker(2),
                    overlap: false,
                    ..
                }]
            ));

            // Distinct voice on System -> SpeakerLabel::Speaker(3) (unified numbering!).
            let sys_partials = engine
                .process_audio(&constant_chunk(
                    AudioSource::System,
                    2_000,
                    -0.15,
                    partial_len,
                ))
                .expect("system partial");
            assert!(matches!(
                sys_partials.as_slice(),
                [WorkerResponse::Partial {
                    source: AudioSource::System,
                    speaker_label: SpeakerLabel::System,
                    overlap: false,
                    ..
                }]
            ));

            // Pending Mic voice (same as Speaker 1) + pending System voice (Speaker 3) flushed together.
            let _ = engine
                .process_audio(&constant_chunk(AudioSource::Mic, 2_100, 0.5, 3_200))
                .expect("mic speaker 1 repeat");
            let flushed = engine.flush_session().expect("flush session");
            assert_eq!(flushed.len(), 2);
            assert!(matches!(
                &flushed[0],
                WorkerResponse::Final {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Speaker(1),
                    overlap: false,
                    ..
                }
            ));
            assert!(matches!(
                &flushed[1],
                WorkerResponse::Final {
                    source: AudioSource::System,
                    speaker_label: SpeakerLabel::Speaker(3),
                    overlap: false,
                    ..
                }
            ));

            // After flush_session(), session centroids are reset so the next voice starts at Speaker 1.
            let _ = engine
                .process_audio(&constant_chunk(AudioSource::System, 3_000, -0.5, 3_200))
                .expect("new session system voice");
            let next_session_final = engine.flush_session().expect("flush new session");
            assert!(matches!(
                next_session_final.as_slice(),
                [WorkerResponse::Final {
                    source: AudioSource::System,
                    speaker_label: SpeakerLabel::Speaker(1),
                    overlap: false,
                    ..
                }]
            ));
        }
    }

    #[test]
    fn asr_engine_separates_two_speaker_overlap_on_mic_and_system_channels() {
        for source in [AudioSource::Mic, AudioSource::System] {
            let diarizer = SpeakerDiarizer::with_components(
                Some(Box::new(TestSegmenter(OverlapState::TwoSpeakerOverlap))),
                Some(Box::new(TestFourVoiceEmbedder)),
                Some(Box::new(TestTwoSpeakerSeparator)),
                SpeakerClusterer::default(),
            );
            let mut engine = make_stub_engine(true, diarizer);
            assert!(engine.separation_active());

            let _ = engine
                .process_audio(&constant_chunk(source, 100, 0.2, 4_000))
                .expect("overlap speech");
            let finals = engine.flush_session().expect("flush overlap");
            assert_eq!(finals.len(), 2);
            assert!(matches!(
                &finals[0],
                WorkerResponse::Final {
                    source: s,
                    speaker_label: SpeakerLabel::Speaker(1),
                    text,
                    overlap: true,
                    ..
                } if *s == source && text == "chunked positive"
            ));
            assert!(matches!(
                &finals[1],
                WorkerResponse::Final {
                    source: s,
                    speaker_label: SpeakerLabel::Speaker(2),
                    text,
                    overlap: true,
                    ..
                } if *s == source && text == "chunked negative"
            ));
        }
    }

    #[test]
    fn asr_engine_with_disabled_diarization_emits_neutral_mic_and_system_labels() {
        let mut engine = make_stub_engine(true, SpeakerDiarizer::disabled());
        assert!(!engine.diarization_active());
        assert!(!engine.needs_audio_buffer());

        let _ = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                100,
                0.3,
                STREAMING_CHUNK_SAMPLES,
            ))
            .expect("mic chunk");
        let _ = engine
            .process_audio(&constant_chunk(
                AudioSource::System,
                200,
                -0.3,
                STREAMING_CHUNK_SAMPLES,
            ))
            .expect("system chunk");
        assert_eq!(engine.mic_channel.buffer.len(), 0);
        assert_eq!(engine.system_channel.buffer.len(), 0);

        let flushed = engine.flush_session().expect("flush disabled diarization");
        assert_eq!(flushed.len(), 2);
        assert!(matches!(
            &flushed[0],
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                overlap: false,
                ..
            }
        ));
        assert!(matches!(
            &flushed[1],
            WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::System,
                overlap: false,
                ..
            }
        ));
    }

    #[test]
    fn streaming_empty_noise_window_skips_diarization_and_redundant_chunked_decode() {
        struct CountingSegmenter(Arc<AtomicUsize>);
        impl SpeakerSegmenter for CountingSegmenter {
            fn detect_overlap(
                &mut self,
                _audio_16k: &[f32],
            ) -> Result<OverlapState, InferenceError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(OverlapState::SingleSpeaker)
            }
        }

        struct CountingEmbedder(Arc<AtomicUsize>);
        impl SpeakerEmbedder for CountingEmbedder {
            fn extract_embedding(
                &mut self,
                _audio_16k: &[f32],
            ) -> Result<Vec<f32>, InferenceError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(vec![1.0, 0.0, 0.0, 0.0])
            }
        }

        let diarizer_calls = Arc::new(AtomicUsize::new(0));
        let embedder_calls = Arc::new(AtomicUsize::new(0));
        let chunked_calls = Arc::new(AtomicUsize::new(0));

        let diarizer = SpeakerDiarizer::with_components(
            Some(Box::new(CountingSegmenter(Arc::clone(&diarizer_calls)))),
            Some(Box::new(CountingEmbedder(Arc::clone(&embedder_calls)))),
            None,
            SpeakerClusterer::default(),
        );
        let mut engine =
            make_stub_engine_with_options(true, true, diarizer, Arc::clone(&chunked_calls));

        // Feed Mic room-noise / residual-echo burst above SPEECH_ONSET_RMS_THRESHOLD that
        // streaming Zipformer decodes as empty text, then finalize via trailing silence.
        let partials = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                100,
                0.05,
                STREAMING_CHUNK_SAMPLES * 2,
            ))
            .expect("process noise chunk");
        assert!(
            partials.is_empty(),
            "empty streaming text must emit no partial"
        );

        let finals = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                500,
                0.0,
                ENDPOINT_SILENCE_SAMPLES,
            ))
            .expect("finalize noise window");
        assert!(
            finals.is_empty(),
            "empty streaming Mic noise window must produce zero Final events"
        );
        assert_eq!(
            engine.diarizer.speaker_count(),
            0,
            "empty streaming noise window must not pollute SpeakerClusterer"
        );
        assert_eq!(
            diarizer_calls.load(Ordering::Relaxed),
            0,
            "segmenter must be skipped when streaming text is empty"
        );
        assert_eq!(
            embedder_calls.load(Ordering::Relaxed),
            0,
            "embedder must be skipped when streaming text is empty"
        );
        assert_eq!(
            chunked_calls.load(Ordering::Relaxed),
            0,
            "redundant standalone chunked decode must not run when streaming text is empty"
        );
    }

    #[test]
    fn whisper_fp32_fallback_reason_combines_preflight_and_runtime_notices_concisely() {
        // Explicit CUDA preflight failed, DirectML encoder succeeded -> keep hybrid notice.
        let hybrid = combine_whisper_fp32_fallback_reason(
            Some(
                "CUDA provider is not included in the bundled ONNX Runtime; continuing with DirectML Encoder + CPU Decoder.".to_owned(),
            ),
            ExecutionProvider::DirectMl,
            ExecutionProvider::DirectMl,
            None,
            ExecutionProvider::Cpu,
            None,
        );
        assert_eq!(
            hybrid.as_deref(),
            Some(
                "CUDA provider is not included in the bundled ONNX Runtime; continuing with DirectML Encoder + CPU Decoder."
            )
        );

        // Explicit CUDA preflight failed, AND DirectML encoder also failed -> update to CPU.
        let double_fallback = combine_whisper_fp32_fallback_reason(
            Some(
                "CUDA provider is not included in the bundled ONNX Runtime; continuing with DirectML Encoder + CPU Decoder.".to_owned(),
            ),
            ExecutionProvider::DirectMl,
            ExecutionProvider::Cpu,
            Some("DirectML unavailable (adapter lost); continuing on CPU.".to_owned()),
            ExecutionProvider::Cpu,
            None,
        );
        assert_eq!(
            double_fallback.as_deref(),
            Some(
                "CUDA provider is not included in the bundled ONNX Runtime; DirectML also unavailable; continuing on CPU."
            )
        );

        // CUDA runtime encoder init failed -> fell back to DirectML encoder + CPU decoder.
        let runtime_hybrid = combine_whisper_fp32_fallback_reason(
            None,
            ExecutionProvider::Cuda,
            ExecutionProvider::DirectMl,
            Some("CUDA unavailable (out of memory); continuing with DirectML.".to_owned()),
            ExecutionProvider::Cpu,
            None,
        );
        assert_eq!(
            runtime_hybrid.as_deref(),
            Some(
                "CUDA unavailable (out of memory); continuing with DirectML Encoder + CPU Decoder."
            )
        );

        // No fallback -> None.
        assert!(
            combine_whisper_fp32_fallback_reason(
                None,
                ExecutionProvider::DirectMl,
                ExecutionProvider::DirectMl,
                None,
                ExecutionProvider::Cpu,
                None,
            )
            .is_none()
        );
    }

    #[test]
    fn repro_whisper_prompt_does_not_hardcode_english_token() {
        let json = serde_json::json!({
            "model": {
                "vocab": {
                    "<|startoftranscript|>": 50258,
                    "<|en|>": 50259,
                    "<|zh|>": 50260,
                    "<|transcribe|>": 50359,
                    "<|notimestamps|>": 50363
                }
            }
        })
        .to_string();
        let tok = TextTokenizer::from_hf_json_str(&json).expect("parse whisper vocab");
        let prompt = build_whisper_prompt_tokens(&tok, None);
        assert!(
            !prompt.contains(&50_259),
            "Whisper prompt must not hardcode <|en|> (50259): {prompt:?}"
        );
        assert_eq!(prompt.first(), Some(&50_258));
    }

    #[test]
    fn repro_worker_gating_rejects_ambient_noise_floor_and_single_frame_spike() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = make_stub_engine_with_options(
            false,
            false,
            SpeakerDiarizer::disabled(),
            Arc::clone(&calls),
        );

        let mut emitted = Vec::new();
        let mut timestamp_ms = 0_u64;

        // 60 chunks (~1.92 s) of ambient -52 dBFS noise floor.
        for _ in 0..60 {
            emitted.extend(
                engine
                    .process_audio(&constant_chunk(AudioSource::Mic, timestamp_ms, 0.0025, 512))
                    .expect("process ambient noise chunk"),
            );
            timestamp_ms += 32;
        }
        // 30 silent chunks (~0.96 s).
        for _ in 0..30 {
            emitted.extend(
                engine
                    .process_audio(&constant_chunk(AudioSource::Mic, timestamp_ms, 0.0, 512))
                    .expect("process silence chunk after ambient noise"),
            );
            timestamp_ms += 32;
        }
        // 1 single-frame spike chunk surrounded by silence.
        emitted.extend(
            engine
                .process_audio(&constant_chunk(AudioSource::Mic, timestamp_ms, 0.02, 512))
                .expect("process single-frame spike chunk"),
        );
        timestamp_ms += 32;
        for _ in 0..30 {
            emitted.extend(
                engine
                    .process_audio(&constant_chunk(AudioSource::Mic, timestamp_ms, 0.0, 512))
                    .expect("process silence chunk after spike"),
            );
            timestamp_ms += 32;
        }
        emitted.extend(engine.flush_session().expect("flush session"));

        assert!(
            emitted.is_empty(),
            "ambient noise floor and single-frame spike must emit zero Partial/Final events, got: {emitted:?}"
        );
        assert_eq!(
            calls.load(Ordering::Relaxed),
            0,
            "ambient noise floor and single-frame spike must not invoke chunked ASR decode"
        );
    }

    fn feed_vad_frames(
        engine: &mut ProfileAsrEngine,
        source: AudioSource,
        ts: &mut u64,
        value: f32,
        vad: (f32, bool),
        count: usize,
    ) -> Vec<WorkerResponse> {
        let mut out = Vec::new();
        for _ in 0..count {
            out.extend(
                engine
                    .process_audio(&constant_chunk_with_vad(
                        source, *ts, value, 512, vad.0, vad.1,
                    ))
                    .expect("process VAD frame"),
            );
            *ts += 32;
        }
        out
    }

    #[test]
    fn worker_vad_gating_rejects_stationary_fan_noise_chimes_and_bogus_digital_silence() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = make_stub_engine_with_options(
            false,
            false,
            SpeakerDiarizer::disabled(),
            Arc::clone(&calls),
        );

        let mut ts = 0_u64;
        // 1. Loud stationary fan noise (RMS = 0.03) with low VAD (0.05, false) never opens speech
        //    and caps rolling pre-roll to 96 ms (1,536 samples).
        assert_eq!(
            feed_vad_frames(
                &mut engine,
                AudioSource::Mic,
                &mut ts,
                0.03,
                (0.05, false),
                10
            ),
            Vec::new()
        );
        assert!(!engine.mic_channel.has_speech);
        assert_eq!(engine.mic_channel.pre_roll.len(), PRE_ROLL_MAX_SAMPLES);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // 2. Brief 3-frame chime (96 ms, prob = 0.85) followed by fan noise never opens speech.
        assert_eq!(
            feed_vad_frames(
                &mut engine,
                AudioSource::Mic,
                &mut ts,
                0.04,
                (0.85, false),
                3
            ),
            Vec::new()
        );
        assert!(!engine.mic_channel.has_speech);
        assert_eq!(engine.mic_channel.onset.len(), 3 * 512);

        assert_eq!(
            feed_vad_frames(
                &mut engine,
                AudioSource::Mic,
                &mut ts,
                0.03,
                (0.05, false),
                5
            ),
            Vec::new()
        );
        assert!(!engine.mic_channel.has_speech);
        assert_eq!(engine.mic_channel.onset.len(), 0);
        assert_eq!(engine.mic_channel.pre_roll.len(), PRE_ROLL_MAX_SAMPLES);

        // 3. Digital silence (RMS = 0.0) with bogus vad_speech = true never opens speech.
        assert_eq!(
            feed_vad_frames(&mut engine, AudioSource::Mic, &mut ts, 0.0, (0.95, true), 5),
            Vec::new()
        );
        assert!(!engine.mic_channel.has_speech);
        assert_eq!(engine.flush_session().expect("flush"), Vec::new());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn worker_vad_gating_opens_on_four_frames_prepends_preroll_and_endpoints_on_fan_hangover() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = make_stub_engine_with_options(
            false,
            false,
            SpeakerDiarizer::disabled(),
            Arc::clone(&calls),
        );

        let mut ts = 0_u64;
        // Earlier fan noise (0.03) should be evicted by the 3 immediately preceding pre-roll frames.
        assert_eq!(
            feed_vad_frames(
                &mut engine,
                AudioSource::Mic,
                &mut ts,
                0.03,
                (0.05, false),
                6
            ),
            Vec::new()
        );

        let expected_preroll_start_ts = ts;
        assert_eq!(
            feed_vad_frames(
                &mut engine,
                AudioSource::Mic,
                &mut ts,
                0.011,
                (0.10, false),
                3
            ),
            Vec::new()
        );

        // 4 consecutive speech frames (128 ms, prob = 0.75) confirm onset on Mic while System
        // receives loud fan noise (0.03, prob = 0.05) and remains isolated/closed.
        for frame_idx in 0..4 {
            let mut sys_ts = ts;
            assert_eq!(
                feed_vad_frames(
                    &mut engine,
                    AudioSource::Mic,
                    &mut ts,
                    0.05,
                    (0.75, false),
                    1
                ),
                Vec::new()
            );
            assert_eq!(
                feed_vad_frames(
                    &mut engine,
                    AudioSource::System,
                    &mut sys_ts,
                    0.03,
                    (0.05, false),
                    1
                ),
                Vec::new()
            );
            assert_eq!(engine.mic_channel.has_speech, frame_idx == 3);
            assert!(!engine.system_channel.has_speech);
        }

        assert_eq!(
            engine.mic_channel.buffer.len(),
            PRE_ROLL_MAX_SAMPLES + SPEECH_ONSET_MIN_SAMPLES
        );
        assert_eq!(
            engine.mic_channel.utterance_start_ms,
            Some(expected_preroll_start_ts)
        );
        assert!(
            engine.mic_channel.buffer[..PRE_ROLL_MAX_SAMPLES]
                .iter()
                .all(|&s| (s - 0.011).abs() < 1e-6),
            "pre-roll must contain the last 96 ms before onset and discard earlier fan noise"
        );
        assert!(
            engine.mic_channel.buffer[PRE_ROLL_MAX_SAMPLES..]
                .iter()
                .all(|&s| (s - 0.05).abs() < 1e-6),
            "onset samples must follow pre-roll intact"
        );
        assert_eq!(engine.mic_channel.pre_roll.len(), 0);
        assert_eq!(engine.mic_channel.onset.len(), 0);

        // Sustain frames (prob = 0.40 >= 0.35) keep Mic active past 640 ms.
        let sustain_ev = feed_vad_frames(
            &mut engine,
            AudioSource::Mic,
            &mut ts,
            0.01,
            (0.40, false),
            22,
        );
        assert!(
            sustain_ev
                .iter()
                .all(|e| !matches!(e, WorkerResponse::Final { .. }))
        );
        assert!(engine.mic_channel.has_speech);
        assert_eq!(engine.mic_channel.trailing_silence_samples, 0);

        // Loud stationary fan noise (RMS = 0.03, prob = 0.05) does NOT sustain the active utterance
        // and finalizes cleanly at 640 ms (20 * 512 = 10,240 samples).
        let finals = feed_vad_frames(
            &mut engine,
            AudioSource::Mic,
            &mut ts,
            0.03,
            (0.05, false),
            20,
        );
        assert_eq!(
            finals.len(),
            1,
            "expected clean finalization at 640 ms: {finals:?}"
        );
        assert!(matches!(
            &finals[0],
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                timestamp_ms,
                ..
            } if *timestamp_ms == expected_preroll_start_ts
        ));
        assert!(!engine.mic_channel.has_speech);
        assert_eq!(engine.mic_channel.pre_roll.len(), 0);
        assert_eq!(engine.flush_session().expect("flush"), Vec::new());
    }

    #[test]
    fn profile_engine_suppresses_streaming_hallucinations_and_clears_stale_partial() {
        let mut stream_suppressed = make_scripted_engine(
            true,
            &["the the the the", "Thank you. Thank you. Thank you."],
            &[],
            SpeakerDiarizer::disabled(),
        );
        assert_eq!(
            stream_suppressed
                .process_audio(&constant_chunk(
                    AudioSource::Mic,
                    100,
                    0.2,
                    STREAMING_CHUNK_SAMPLES,
                ))
                .expect("streaming suppressed partial"),
            Vec::new()
        );
        assert_eq!(
            stream_suppressed
                .process_audio(&constant_chunk(
                    AudioSource::Mic,
                    500,
                    0.0,
                    ENDPOINT_SILENCE_SAMPLES,
                ))
                .expect("streaming suppressed final"),
            Vec::new()
        );

        let mut stream_clear = make_scripted_engine(
            true,
            &["Hello team", "谢谢观看谢谢观看谢谢观看"],
            &[],
            SpeakerDiarizer::disabled(),
        );
        let p = stream_clear
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                200,
                0.2,
                STREAMING_CHUNK_SAMPLES,
            ))
            .expect("valid streaming partial");
        assert_eq!(p.len(), 1);
        let f = stream_clear
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                600,
                0.0,
                ENDPOINT_SILENCE_SAMPLES,
            ))
            .expect("cleared streaming final");
        assert_eq!(
            f,
            vec![WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                text: String::new(),
                timestamp_ms: 200,
                overlap: false,
            }]
        );
    }

    #[test]
    fn profile_engine_suppresses_diarized_segment_hallucinations_and_preserves_valid_segments() {
        let make_two_speaker_diarizer = || {
            SpeakerDiarizer::with_components(
                Some(Box::new(TestSegmenter(OverlapState::TwoSpeakerOverlap))),
                Some(Box::new(TestFourVoiceEmbedder)),
                Some(Box::new(TestTwoSpeakerSeparator)),
                SpeakerClusterer::default(),
            )
        };

        let mut all_suppressed = make_scripted_engine(
            false,
            &[],
            &["Opening draft", "[MUSIC]", "the the the the"],
            make_two_speaker_diarizer(),
        );
        let cp = all_suppressed
            .process_audio(&constant_chunk(
                AudioSource::System,
                300,
                0.2,
                CHUNKED_PARTIAL_STRIDE_SAMPLES,
            ))
            .expect("chunked partial");
        assert_eq!(cp.len(), 1);
        let cf = all_suppressed
            .process_audio(&constant_chunk(
                AudioSource::System,
                1_200,
                0.0,
                ENDPOINT_SILENCE_SAMPLES,
            ))
            .expect("chunked diarized cleared final");
        assert_eq!(
            cf,
            vec![WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::System,
                text: String::new(),
                timestamp_ms: 300,
                overlap: false,
            }]
        );

        let mut mixed_engine = make_scripted_engine(
            false,
            &[],
            &["[BLANK_AUDIO]", "Let's finalize the schedule."],
            make_two_speaker_diarizer(),
        );
        let _ = mixed_engine
            .process_audio(&constant_chunk(AudioSource::Mic, 400, 0.2, 4_000))
            .expect("mixed speech");
        let mixed_finals = mixed_engine.flush_session().expect("flush mixed");
        assert_eq!(mixed_finals.len(), 1);
        assert!(matches!(
            &mixed_finals[0],
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Speaker(2),
                text,
                overlap: true,
                ..
            } if text == "Let's finalize the schedule."
        ));
    }

    #[test]
    fn chunked_empty_decode_emits_neither_partial_nor_final() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = make_stub_engine_full(
            false,
            false,
            true,
            SpeakerDiarizer::disabled(),
            Arc::clone(&calls),
        );

        let partials = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                100,
                0.2,
                CHUNKED_PARTIAL_STRIDE_SAMPLES,
            ))
            .expect("empty chunked partial");
        assert!(
            partials.is_empty(),
            "empty decode must emit no partial: {partials:?}"
        );

        let finals = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                1_000,
                0.0,
                ENDPOINT_SILENCE_SAMPLES,
            ))
            .expect("empty chunked final");
        assert!(
            finals.is_empty(),
            "empty decode must emit no final: {finals:?}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn rolling_partial_followed_by_suppressed_final_emits_single_empty_final_to_clear_overlay() {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut engine = ProfileAsrEngine {
            profile_id: "whisper-base-fp32-gpu".to_owned(),
            model: AsrModel::TestStub {
                streaming: false,
                empty_streaming: false,
                empty_chunked: false,
                empty_chunked_after_first: true,
                scripted_streaming: std::collections::VecDeque::new(),
                scripted_chunked: std::collections::VecDeque::new(),
                chunked_decode_calls: Arc::clone(&calls),
            },
            diarizer: SpeakerDiarizer::disabled(),
            mic_channel: SourceChannelState::new(AudioSource::Mic, None),
            system_channel: SourceChannelState::new(AudioSource::System, None),
            fallback_reason: None,
        };

        // First rolling partial emits visible draft text on Mic.
        let partials = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                100,
                0.2,
                CHUNKED_PARTIAL_STRIDE_SAMPLES,
            ))
            .expect("rolling partial");
        assert!(matches!(
            partials.as_slice(),
            [WorkerResponse::Partial {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                text,
                timestamp_ms: 100,
                overlap: false,
            }] if text == "chunked positive"
        ));

        // Finalization returns suppressed empty decode -> must emit one empty Final so
        // SessionCoordinator clears the stale partial from the overlay without saving a file.
        let finals = engine
            .process_audio(&constant_chunk(
                AudioSource::Mic,
                1_000,
                0.0,
                ENDPOINT_SILENCE_SAMPLES,
            ))
            .expect("suppressed empty final");
        assert_eq!(
            finals,
            vec![WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                text: String::new(),
                timestamp_ms: 100,
                overlap: false,
            }]
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn combine_engine_fallback_reason_preserves_whisper_hybrid_and_avoids_duplicating_cuda_error() {
        let whisper_hybrid = "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML Encoder + CPU Decoder.";
        let convtasnet_cpu =
            "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing on CPU.";
        let convtasnet_dml = "CUDA provider requires missing runtime libraries: cudnn64_9.dll; continuing with DirectML.";

        for diarizer_notice in [convtasnet_cpu, convtasnet_dml] {
            let combined =
                combine_engine_fallback_reason(Some(whisper_hybrid), Some(diarizer_notice))
                    .expect("combined notice present");
            assert_eq!(combined, whisper_hybrid);
            assert_eq!(
                combined.matches("cudnn64_9.dll").count(),
                1,
                "CUDA error must not be duplicated: {combined}"
            );

            let (title, body) =
                audex_core::pipeline::format_concise_gpu_fallback_notification(&combined);
            assert_eq!(title, "Switched Inference to DirectML");
            assert!(
                body.ends_with("Continuing with DirectML encoder + CPU decoder."),
                "must never misclassify Whisper hybrid DirectML mode as CPU: {body}"
            );
            assert_eq!(body.matches("cudnn64_9.dll").count(), 1);
        }

        // When primary ASR is CPU-only (None) and Conv-TasNet fell back, keep Conv-TasNet's notice.
        assert_eq!(
            combine_engine_fallback_reason(None, Some(convtasnet_dml)).as_deref(),
            Some(convtasnet_dml)
        );
        assert_eq!(combine_engine_fallback_reason(None, None), None);
    }

    #[test]
    fn aligned_decoder_plan_forces_cpu_when_encoder_fell_back_to_cpu() {
        for requested_ep in [ExecutionProvider::Cuda, ExecutionProvider::DirectMl] {
            let canary_req = resolve_execution_provider(CANARY_1B_V2_PROFILE_ID, requested_ep);
            let canary_on_cpu = aligned_decoder_plan(
                CANARY_1B_V2_PROFILE_ID,
                ExecutionProvider::Cpu,
                &canary_req,
                false,
            );
            assert_eq!(canary_on_cpu.primary_ep, ExecutionProvider::Cpu);
            assert!(!canary_on_cpu.fallback_to_cpu);
            assert!(!canary_on_cpu.disable_mem_pattern);
            assert!(!canary_on_cpu.sequential_execution);

            let canary_preserved =
                aligned_decoder_plan(CANARY_1B_V2_PROFILE_ID, requested_ep, &canary_req, false);
            assert_eq!(canary_preserved, canary_req);

            let parakeet_req = resolve_execution_provider(PARAKEET_TDT_V2_PROFILE_ID, requested_ep);
            let parakeet_on_cpu = aligned_decoder_plan(
                PARAKEET_TDT_V2_PROFILE_ID,
                ExecutionProvider::Cpu,
                &parakeet_req,
                true,
            );
            assert_eq!(parakeet_on_cpu.primary_ep, ExecutionProvider::Cpu);
            assert!(!parakeet_on_cpu.fallback_to_cpu);
            assert!(!parakeet_on_cpu.disable_mem_pattern);
            assert!(!parakeet_on_cpu.sequential_execution);
            assert_eq!(parakeet_on_cpu.intra_threads, Some(1));

            let parakeet_preserved = aligned_decoder_plan(
                PARAKEET_TDT_V2_PROFILE_ID,
                requested_ep,
                &parakeet_req,
                true,
            );
            assert_eq!(parakeet_preserved.primary_ep, requested_ep);
            assert!(parakeet_preserved.fallback_to_cpu);
            assert_eq!(parakeet_preserved.intra_threads, Some(1));
        }
    }

    #[test]
    fn cuda_iobinding_kv_mapping_encoder_reuse_and_step_cache_logic() {
        // 1. past_key_values.* <-> present.* mapping.
        assert_eq!(
            map_past_kv_to_present_name("past_key_values.0.decoder.key").as_deref(),
            Some("present.0.decoder.key")
        );
        assert_eq!(
            map_past_kv_to_present_name("past_key_values.31.encoder.value").as_deref(),
            Some("present.31.encoder.value")
        );
        assert_eq!(map_past_kv_to_present_name("input_ids"), None);
        assert_eq!(map_past_kv_to_present_name("encoder_hidden_states"), None);
        assert_eq!(map_past_kv_to_present_name("use_cache_branch"), None);

        // 2. Decoder self-attention vs encoder cross-attention classification.
        assert!(is_decoder_self_attention_kv(
            "past_key_values.0.decoder.key"
        ));
        assert!(is_decoder_self_attention_kv("present.12.decoder.value"));
        assert!(!is_decoder_self_attention_kv(
            "past_key_values.0.encoder.key"
        ));
        assert!(!is_decoder_self_attention_kv("present.12.encoder.value"));

        // 3. Step 0 vs cached step KV update policy (encoder KV reused unchanged at step >= 1).
        assert!(!resolve_whisper_decoder_step_use_cache(0));
        assert!(resolve_whisper_decoder_step_use_cache(1));
        assert!(resolve_whisper_decoder_step_use_cache(42));

        // Step 0 (use_cache = false): populate BOTH decoder and encoder KV slots.
        assert!(should_update_kv_slot(false, true));
        assert!(should_update_kv_slot(false, false));

        // Step >= 1 (use_cache = true): update decoder KV only; keep encoder KV bound on GPU.
        assert!(should_update_kv_slot(true, true));
        assert!(!should_update_kv_slot(true, false));

        // 4. CUDA IoBinding activation guard: ONLY Whisper with BOTH encoder & decoder on CUDA.
        assert!(should_use_cuda_iobinding(
            true,
            ExecutionProvider::Cuda,
            ExecutionProvider::Cuda
        ));
        assert!(!should_use_cuda_iobinding(
            true,
            ExecutionProvider::DirectMl,
            ExecutionProvider::Cpu
        ));
        assert!(!should_use_cuda_iobinding(
            true,
            ExecutionProvider::Cuda,
            ExecutionProvider::Cpu
        ));
        assert!(!should_use_cuda_iobinding(
            true,
            ExecutionProvider::Cpu,
            ExecutionProvider::Cpu
        ));
        assert!(!should_use_cuda_iobinding(
            false,
            ExecutionProvider::Cuda,
            ExecutionProvider::Cuda
        ));
    }

    fn make_whisper_step_test_tokenizer() -> TextTokenizer {
        let dir = tempfile::tempdir().expect("tempdir");
        let tok_path = dir.path().join("tokenizer.json");
        fs::write(
            &tok_path,
            r#"{
                "model": {
                    "vocab": {
                        "hello": 0, "world": 1, "<|endoftext|>": 2,
                        "<|startoftranscript|>": 3, "<|en|>": 4, "<|zh|>": 5,
                        "<|transcribe|>": 6, "<|notimestamps|>": 7, "<|nospeech|>": 8
                    }
                },
                "added_tokens": [
                    {"id": 2, "content": "<|endoftext|>", "special": true},
                    {"id": 3, "content": "<|startoftranscript|>", "special": true},
                    {"id": 4, "content": "<|en|>", "special": true},
                    {"id": 5, "content": "<|zh|>", "special": true},
                    {"id": 6, "content": "<|transcribe|>", "special": true},
                    {"id": 7, "content": "<|notimestamps|>", "special": true},
                    {"id": 8, "content": "<|nospeech|>", "special": true}
                ]
            }"#,
        )
        .expect("write tokenizer");
        TextTokenizer::from_hf_tokenizer_json(&tok_path).expect("load tokenizer")
    }

    #[test]
    fn shared_whisper_step_runner_enforces_nospeech_language_suffix_and_repetition_stop() {
        struct ScriptedStepRunner {
            steps: std::collections::VecDeque<(Vec<i64>, bool, Vec<f32>)>,
            observed: Vec<(Vec<i64>, bool)>,
        }

        impl WhisperStepRunner for ScriptedStepRunner {
            fn step<T>(
                &mut self,
                step_tokens: &[i64],
                use_cache: bool,
                on_logits: impl FnOnce(&[f32]) -> T,
            ) -> Result<Option<T>, InferenceError> {
                self.observed.push((step_tokens.to_vec(), use_cache));
                let Some((expected_tokens, expected_use_cache, logits)) = self.steps.pop_front()
                else {
                    return Ok(None);
                };
                assert_eq!(step_tokens, expected_tokens.as_slice());
                assert_eq!(use_cache, expected_use_cache);
                Ok(Some(on_logits(&logits)))
            }
        }

        let tokenizer = make_whisper_step_test_tokenizer();
        let meta = WhisperMeta {
            n_mels: 80,
            language_token_ids: vec![4, 5],
            forced_language_token_id: None,
            transcribe_token_id: Some(6),
            notimestamps_token_id: Some(7),
            nospeech_token_id: Some(8),
        };
        let params = Seq2SeqDecodeParams {
            prompt_tokens: &[3],
            eos_token_id: 2,
            max_tokens: 16,
            tokenizer: &tokenizer,
        };

        // Case 1: High <|nospeech|> probability at step 0 aborts immediately (no suffix steps).
        let mut nospeech_logits = vec![-10.0_f32; 9];
        nospeech_logits[8] = 10.0;
        let mut nospeech_runner = ScriptedStepRunner {
            steps: std::collections::VecDeque::from([(vec![3], false, nospeech_logits)]),
            observed: Vec::new(),
        };
        let nospeech_out = greedy_decode_whisper_with_runner(&mut nospeech_runner, &params, &meta)
            .expect("nospeech decode");
        assert_eq!(nospeech_out, Vec::<i64>::new());
        assert_eq!(nospeech_runner.observed, vec![(vec![3], false)]);

        // Case 2: Multilingual auto-detect picks <|zh|> (5), feeds suffix with use_cache=true,
        // generates tokens [0, 1], and stops cleanly at EOS (2).
        let mut step0_logits = vec![0.0_f32; 9];
        step0_logits[5] = 8.0;
        step0_logits[8] = -8.0;
        let mut emit_0 = vec![0.0_f32; 9];
        emit_0[0] = 5.0;
        let mut emit_1 = vec![0.0_f32; 9];
        emit_1[1] = 5.0;
        let mut emit_eos = vec![0.0_f32; 9];
        emit_eos[2] = 5.0;

        let mut ok_runner = ScriptedStepRunner {
            steps: std::collections::VecDeque::from([
                (vec![3], false, step0_logits),
                (vec![5], true, vec![0.0; 9]),
                (vec![6], true, vec![0.0; 9]),
                (vec![7], true, emit_0.clone()),
                (vec![0], true, emit_1),
                (vec![1], true, emit_eos),
            ]),
            observed: Vec::new(),
        };
        let ok_out =
            greedy_decode_whisper_with_runner(&mut ok_runner, &params, &meta).expect("ok decode");
        assert_eq!(ok_out, vec![0, 1]);
        assert_eq!(
            ok_runner.observed,
            vec![
                (vec![3], false),
                (vec![5], true),
                (vec![6], true),
                (vec![7], true),
                (vec![0], true),
                (vec![1], true),
            ]
        );

        // Case 3: Forced <|en|> (Distil-Whisper) + autoregressive repetition early-stop (>= 6 repeats).
        let distil_meta = WhisperMeta {
            forced_language_token_id: Some(4),
            ..meta
        };
        let mut step0_zh_higher = vec![0.0_f32; 9];
        step0_zh_higher[5] = 8.0;
        step0_zh_higher[8] = -8.0;
        let mut loop_steps = std::collections::VecDeque::from([
            (vec![3], false, step0_zh_higher),
            (vec![4], true, vec![0.0; 9]),
            (vec![6], true, vec![0.0; 9]),
            (vec![7], true, emit_0.clone()),
        ]);
        for _ in 0..8 {
            loop_steps.push_back((vec![0], true, emit_0.clone()));
        }
        let mut loop_runner = ScriptedStepRunner {
            steps: loop_steps,
            observed: Vec::new(),
        };
        let loop_out = greedy_decode_whisper_with_runner(&mut loop_runner, &params, &distil_meta)
            .expect("loop decode");
        assert_eq!(
            loop_out,
            Vec::<i64>::new(),
            "6x identical token loop must abort as empty"
        );
        // Step 0 + 3 suffix steps + 5 feedback steps (6th emitted token triggers early stop).
        assert_eq!(loop_runner.observed.len(), 9);
    }
}
