//! Multi-profile ONNX Runtime ASR engine supporting all 7 pinned catalog profiles:
//! - Streaming Zipformer transducers (`streaming-bilingual-zh-en`, `streaming-en`)
//! - `SenseVoice` CTC (`sense-voice-cjk-en`)
//! - Moonshine Base seq2seq (`moonshine-base-en`)
//! - Whisper Base INT8 & FP32 (`whisper-base-int8`, `whisper-base-fp32-gpu`)
//! - Parakeet-TDT 0.6B v3 (`parakeet-tdt-0.6b-v3-int8`)
//!
//! Maintains strictly independent per-source (`Me` vs `Remote`) streaming/chunked state
//! and routes `Remote` utterances through [`RemoteDiarizer`] when enabled.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use audex_core::catalog::{ExecutionProvider, ModelKind, find_profile};
use audex_core::ports::{AudioSource, SpeakerLabel};
use ort::session::{Session, SessionInputValue};
use ort::value::{Outlet, Tensor, TensorElementType, ValueType};
use serde_json::Value;
use tracing::debug;

use crate::diarization::RemoteDiarizer;
use crate::features::{
    FbankConfig, TextTokenizer, apply_cmvn, argmax_f32, extract_kaldi_fbank,
    extract_whisper_log_mel,
};
use crate::ipc::{IpcAudioChunk, WorkerResponse};
use crate::runtime::{InferenceError, ResolvedEpPlan, build_session, resolve_execution_provider};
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

/// Simple energy activity threshold used inside the worker to detect trailing pauses.
const SPEECH_ACTIVITY_RMS_THRESHOLD: f32 = 0.012;

/// Cached dynamic tensor value held across streaming encoder or autoregressive decoder steps.
#[derive(Debug, Clone)]
enum TensorState {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
}

impl TensorState {
    fn zeros_for_outlet(outlet: &Outlet, zero_dynamic_dim: usize) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
        let dims: Vec<usize> = shape
            .iter()
            .map(|&d| {
                if d < 0 {
                    zero_dynamic_dim
                } else {
                    usize::try_from(d).unwrap_or(1)
                }
            })
            .collect();
        let numel: usize = dims.iter().copied().product();
        match ty {
            TensorElementType::Float32 => Some(Self::F32 {
                shape: dims,
                data: vec![0.0_f32; numel],
            }),
            TensorElementType::Int64 => Some(Self::I64 {
                shape: dims,
                data: vec![0_i64; numel],
            }),
            _ => None,
        }
    }

    fn to_input_value(&self) -> Result<SessionInputValue<'static>, InferenceError> {
        match self {
            Self::F32 { shape, data } => Tensor::from_array((shape.clone(), data.clone()))
                .map(Into::into)
                .map_err(|err| InferenceError::SessionRun {
                    stage: "state_tensor_f32",
                    reason: err.to_string(),
                }),
            Self::I64 { shape, data } => Tensor::from_array((shape.clone(), data.clone()))
                .map(Into::into)
                .map_err(|err| InferenceError::SessionRun {
                    stage: "state_tensor_i64",
                    reason: err.to_string(),
                }),
        }
    }

    fn update_from_output(&mut self, output: &ort::value::DynValue) -> Result<(), InferenceError> {
        match self {
            Self::F32 { shape, data } => {
                let (out_shape, slice) = output.try_extract_tensor::<f32>().map_err(|err| {
                    InferenceError::SessionRun {
                        stage: "extract_state_f32",
                        reason: err.to_string(),
                    }
                })?;
                *shape = out_shape
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(0))
                    .collect();
                *data = slice.to_vec();
            }
            Self::I64 { shape, data } => {
                let (out_shape, slice) = output.try_extract_tensor::<i64>().map_err(|err| {
                    InferenceError::SessionRun {
                        stage: "extract_state_i64",
                        reason: err.to_string(),
                    }
                })?;
                *shape = out_shape
                    .iter()
                    .map(|&d| usize::try_from(d).unwrap_or(0))
                    .collect();
                *data = slice.to_vec();
            }
        }
        Ok(())
    }
}

/// Per-stream recurrent transducer state for streaming Zipformer models.
#[derive(Debug, Clone)]
struct ZipformerStreamState {
    encoder_states: Vec<(String, TensorState)>,
    hyp_tokens: Vec<i64>,
    context_size: usize,
    blank_id: i64,
    last_emitted_text: String,
    fbank_tail: Vec<f32>,
}

impl ZipformerStreamState {
    fn new(encoder: &Session, decoder: &Session) -> Self {
        let mut encoder_states = Vec::new();
        for outlet in encoder.inputs() {
            let name = outlet.name();
            if name == "x" || name == "x_lens" {
                continue;
            }
            if let Some(state) = TensorState::zeros_for_outlet(outlet, 1) {
                encoder_states.push((name.to_owned(), state));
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

        Self {
            encoder_states,
            hyp_tokens: Vec::new(),
            context_size,
            blank_id: 0,
            last_emitted_text: String::new(),
            fbank_tail: Vec::new(),
        }
    }

    fn reset(&mut self, encoder: &Session, decoder: &Session) {
        *self = Self::new(encoder, decoder);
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
        let (encoder, active_ep) = build_session(&model_dir.join(encoder_file), plan)?;
        let (decoder, _) = build_session(&model_dir.join(decoder_file), plan)?;
        let (joiner, _) = build_session(&model_dir.join(joiner_file), plan)?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join(tokens_file))?;
        Ok(Self {
            encoder,
            decoder,
            joiner,
            tokenizer,
            active_ep,
        })
    }

    fn new_stream_state(&self) -> ZipformerStreamState {
        ZipformerStreamState::new(&self.encoder, &self.decoder)
    }

    fn decode_chunk(
        &mut self,
        state: &mut ZipformerStreamState,
        samples_16k: &[f32],
    ) -> Result<String, InferenceError> {
        if samples_16k.is_empty() {
            return Ok(self.tokenizer.decode_ids(&state.hyp_tokens));
        }

        state.fbank_tail.extend_from_slice(samples_16k);
        let fbank_cfg = FbankConfig {
            snip_edges: false,
            ..FbankConfig::default()
        };
        let frames = extract_kaldi_fbank(&state.fbank_tail, &fbank_cfg);
        let keep_tail = 400.min(state.fbank_tail.len());
        let drain_len = state.fbank_tail.len() - keep_tail;
        state.fbank_tail.drain(..drain_len);

        if frames.is_empty() {
            return Ok(self.tokenizer.decode_ids(&state.hyp_tokens));
        }

        let num_frames = frames.len();
        let feat_dim = frames[0].len();
        let mut flat = Vec::with_capacity(num_frames * feat_dim);
        for frame in &frames {
            flat.extend_from_slice(frame);
        }

        let mut enc_inputs: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(state.encoder_states.len() + 2);
        enc_inputs.push((
            "x".into(),
            Tensor::from_array(([1_usize, num_frames, feat_dim], flat))
                .map_err(|err| InferenceError::SessionRun {
                    stage: "zipformer_x",
                    reason: err.to_string(),
                })?
                .into(),
        ));
        if self.encoder.inputs().iter().any(|o| o.name() == "x_lens") {
            let x_lens = i64::try_from(num_frames).unwrap_or(0);
            enc_inputs.push((
                "x_lens".into(),
                Tensor::from_array(([1_usize], vec![x_lens]))
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "zipformer_x_lens",
                        reason: err.to_string(),
                    })?
                    .into(),
            ));
        }
        for (name, cached) in &state.encoder_states {
            enc_inputs.push((name.as_str().into(), cached.to_input_value()?));
        }

        let enc_outputs =
            self.encoder
                .run(enc_inputs)
                .map_err(|err| InferenceError::SessionRun {
                    stage: "zipformer_encoder",
                    reason: err.to_string(),
                })?;

        let (enc_shape, enc_data) = enc_outputs[0].try_extract_tensor::<f32>().map_err(|err| {
            InferenceError::SessionRun {
                stage: "zipformer_encoder_out",
                reason: err.to_string(),
            }
        })?;
        let enc_frames = usize::try_from(enc_shape.get(1).copied().unwrap_or(0)).unwrap_or(0);
        let enc_dim = usize::try_from(enc_shape.get(2).copied().unwrap_or(0)).unwrap_or(0);
        let enc_owned = enc_data.to_vec();

        // Update cached states from encoder outputs [1..].
        for (idx, (_, cached)) in state.encoder_states.iter_mut().enumerate() {
            if let Some((_, out_val)) = enc_outputs.iter().nth(idx + 1) {
                cached.update_from_output(&out_val)?;
            }
        }
        drop(enc_outputs);

        if enc_frames > 0 && enc_dim > 0 {
            self.greedy_transducer_decode(state, &enc_owned, enc_frames, enc_dim)?;
        }

        Ok(self.tokenizer.decode_ids(&state.hyp_tokens))
    }

    fn greedy_transducer_decode(
        &mut self,
        state: &mut ZipformerStreamState,
        enc_out: &[f32],
        enc_frames: usize,
        enc_dim: usize,
    ) -> Result<(), InferenceError> {
        let mut decoder_out = self.run_decoder(&state.decoder_context())?;
        let joiner_in0 = self
            .joiner
            .inputs()
            .first()
            .map_or("encoder_out", Outlet::name)
            .to_owned();
        let joiner_in1 = self
            .joiner
            .inputs()
            .get(1)
            .map_or("decoder_out", Outlet::name)
            .to_owned();

        for t in 0..enc_frames {
            let start = t * enc_dim;
            let frame_slice = &enc_out[start..start + enc_dim];
            let enc_tensor = Tensor::from_array(([1_usize, enc_dim], frame_slice.to_vec()))
                .map_err(|err| InferenceError::SessionRun {
                    stage: "zipformer_joiner_enc",
                    reason: err.to_string(),
                })?;
            let dec_tensor =
                Tensor::from_array(([1_usize, decoder_out.len()], decoder_out.clone())).map_err(
                    |err| InferenceError::SessionRun {
                        stage: "zipformer_joiner_dec",
                        reason: err.to_string(),
                    },
                )?;

            let join_out = self
                .joiner
                .run(ort::inputs![
                    joiner_in0.as_str() => enc_tensor,
                    joiner_in1.as_str() => dec_tensor,
                ])
                .map_err(|err| InferenceError::SessionRun {
                    stage: "zipformer_joiner",
                    reason: err.to_string(),
                })?;
            let (_, logits) = join_out[0].try_extract_tensor::<f32>().map_err(|err| {
                InferenceError::SessionRun {
                    stage: "zipformer_joiner_out",
                    reason: err.to_string(),
                }
            })?;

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
        let dec_in = self
            .decoder
            .inputs()
            .first()
            .map_or("y", Outlet::name)
            .to_owned();
        let tensor =
            Tensor::from_array(([1_usize, context.len()], context.to_vec())).map_err(|err| {
                InferenceError::SessionRun {
                    stage: "zipformer_decoder_in",
                    reason: err.to_string(),
                }
            })?;
        let outputs = self
            .decoder
            .run(ort::inputs![dec_in.as_str() => tensor])
            .map_err(|err| InferenceError::SessionRun {
                stage: "zipformer_decoder",
                reason: err.to_string(),
            })?;
        let (_, slice) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "zipformer_decoder_out",
                    reason: err.to_string(),
                })?;
        Ok(slice.to_vec())
    }

    fn transcribe_standalone(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        let mut temp_state = self.new_stream_state();
        self.decode_chunk(&mut temp_state, audio_16k)
    }
}

struct SenseVoiceModel {
    session: Session,
    tokenizer: TextTokenizer,
    neg_mean: Vec<f32>,
    inv_stddev: Vec<f32>,
    active_ep: ExecutionProvider,
}

impl SenseVoiceModel {
    fn load(model_dir: &Path, plan: &ResolvedEpPlan) -> Result<Self, InferenceError> {
        let (session, active_ep) = build_session(&model_dir.join("model.int8.onnx"), plan)?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join("tokens.txt"))?;
        let (neg_mean, inv_stddev) = read_cmvn_metadata(&session);
        Ok(Self {
            session,
            tokenizer,
            neg_mean,
            inv_stddev,
            active_ep,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        let mut frames = extract_kaldi_fbank(audio_16k, &FbankConfig::sense_voice());
        if frames.is_empty() {
            return Ok(String::new());
        }
        if !self.neg_mean.is_empty() && !self.inv_stddev.is_empty() {
            apply_cmvn(&mut frames, &self.neg_mean, &self.inv_stddev);
        }

        let num_frames = frames.len();
        let feat_dim = frames[0].len();
        let mut flat = Vec::with_capacity(num_frames * feat_dim);
        for row in &frames {
            flat.extend_from_slice(row);
        }

        let input_specs: Vec<(String, TensorElementType)> = self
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

        let mut inputs: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(input_specs.len());
        for (name, ty) in &input_specs {
            let val: SessionInputValue<'_> = match name.as_str() {
                "x" => Tensor::from_array(([1_usize, num_frames, feat_dim], flat.clone()))
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "sensevoice_x",
                        reason: err.to_string(),
                    })?
                    .into(),
                "x_length" => scalar_int_tensor(
                    i64::try_from(num_frames).unwrap_or(0),
                    *ty,
                    "sensevoice_x_length",
                )?,
                "language" => scalar_int_tensor(0, *ty, "sensevoice_language")?,
                "text_norm" => scalar_int_tensor(14, *ty, "sensevoice_text_norm")?,
                _ => scalar_int_tensor(0, *ty, "sensevoice_aux")?,
            };
            inputs.push((name.as_str().into(), val));
        }

        let outputs = self
            .session
            .run(inputs)
            .map_err(|err| InferenceError::SessionRun {
                stage: "sensevoice_run",
                reason: err.to_string(),
            })?;
        let (shape, logits) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "sensevoice_logits",
                    reason: err.to_string(),
                })?;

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

        Ok(self.tokenizer.decode_ids(&ctc_ids))
    }
}

fn read_cmvn_metadata(session: &Session) -> (Vec<f32>, Vec<f32>) {
    let Ok(meta) = session.metadata() else {
        return (Vec::new(), Vec::new());
    };
    let parse_csv = |key: &str| -> Vec<f32> {
        meta.custom(key).map_or_default(|raw| {
            raw.split(',')
                .filter_map(|part| part.trim().parse::<f32>().ok())
                .collect()
        })
    };
    (parse_csv("neg_mean"), parse_csv("inv_stddev"))
}

#[derive(Debug, Clone, Copy)]
enum Seq2SeqKind {
    Moonshine,
    Whisper { n_mels: usize },
}

struct Seq2SeqModel {
    kind: Seq2SeqKind,
    encoder: Session,
    decoder: Session,
    tokenizer: TextTokenizer,
    prompt_tokens: Vec<i64>,
    eos_token_id: i64,
    max_decode_tokens: usize,
    active_ep: ExecutionProvider,
}

impl Seq2SeqModel {
    fn load_moonshine(model_dir: &Path, plan: &ResolvedEpPlan) -> Result<Self, InferenceError> {
        let (encoder, active_ep) = build_session(&model_dir.join("encoder_model_int8.onnx"), plan)?;
        let (decoder, _) = build_session(&model_dir.join("decoder_model_merged_int8.onnx"), plan)?;
        let tokenizer = TextTokenizer::from_hf_tokenizer_json(&model_dir.join("tokenizer.json"))?;
        let cfg = read_json_optional(&model_dir.join("config.json"));
        let bos = json_i64(cfg.as_ref(), "decoder_start_token_id")
            .or_else(|| json_i64(cfg.as_ref(), "bos_token_id"))
            .unwrap_or(1);
        let eos = json_i64(cfg.as_ref(), "eos_token_id").unwrap_or(2);
        Ok(Self {
            kind: Seq2SeqKind::Moonshine,
            encoder,
            decoder,
            tokenizer,
            prompt_tokens: vec![bos],
            eos_token_id: eos,
            max_decode_tokens: 192,
            active_ep,
        })
    }

    fn load_whisper(
        model_dir: &Path,
        int8: bool,
        plan: &ResolvedEpPlan,
    ) -> Result<Self, InferenceError> {
        let (enc_name, dec_name) = if int8 {
            ("encoder_model_int8.onnx", "decoder_model_merged_int8.onnx")
        } else {
            ("encoder_model.onnx", "decoder_model_merged.onnx")
        };
        let (encoder, active_ep) = build_session(&model_dir.join(enc_name), plan)?;
        let (decoder, _) = build_session(&model_dir.join(dec_name), plan)?;
        let tokenizer = TextTokenizer::from_hf_tokenizer_json(&model_dir.join("tokenizer.json"))?;
        let cfg = read_json_optional(&model_dir.join("config.json"));

        let n_mels = json_i64(cfg.as_ref(), "num_mel_bins")
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(80);
        let sot = tokenizer
            .token_id("<|startoftranscript|>")
            .or_else(|| json_i64(cfg.as_ref(), "decoder_start_token_id"))
            .unwrap_or(50_258);
        let eos = tokenizer
            .token_id("<|endoftext|>")
            .or_else(|| json_i64(cfg.as_ref(), "eos_token_id"))
            .unwrap_or(50_257);
        let mut prompt_tokens = vec![sot];
        if let Some(notimestamps) = tokenizer.token_id("<|notimestamps|>") {
            prompt_tokens.push(notimestamps);
        }

        Ok(Self {
            kind: Seq2SeqKind::Whisper { n_mels },
            encoder,
            decoder,
            tokenizer,
            prompt_tokens,
            eos_token_id: eos,
            max_decode_tokens: 224,
            active_ep,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(String::new());
        }

        let (enc_shape, enc_hidden) = self.run_encoder(audio_16k)?;
        let generated = self.greedy_decode(&enc_shape, &enc_hidden)?;
        Ok(self.tokenizer.decode_ids(&generated))
    }

    fn run_encoder(&mut self, audio_16k: &[f32]) -> Result<(Vec<usize>, Vec<f32>), InferenceError> {
        let in_name = self
            .encoder
            .inputs()
            .first()
            .map_or("input_features", Outlet::name)
            .to_owned();

        let input_tensor = match self.kind {
            Seq2SeqKind::Moonshine => {
                Tensor::from_array(([1_usize, audio_16k.len()], audio_16k.to_vec()))
            }
            Seq2SeqKind::Whisper { n_mels } => {
                let mel = extract_whisper_log_mel(audio_16k, n_mels);
                Tensor::from_array(([1_usize, n_mels, crate::features::WHISPER_N_FRAMES], mel))
            }
        }
        .map_err(|err| InferenceError::SessionRun {
            stage: "seq2seq_encoder_in",
            reason: err.to_string(),
        })?;

        let outputs = self
            .encoder
            .run(ort::inputs![in_name.as_str() => input_tensor])
            .map_err(|err| InferenceError::SessionRun {
                stage: "seq2seq_encoder",
                reason: err.to_string(),
            })?;
        let (shape, data) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "seq2seq_encoder_out",
                    reason: err.to_string(),
                })?;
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
    ) -> Result<Vec<i64>, InferenceError> {
        let mut kv_cache: HashMap<String, TensorState> = HashMap::new();
        for outlet in self.decoder.inputs() {
            if outlet.name().starts_with("past_key_values.")
                && let Some(empty) = TensorState::zeros_for_outlet(outlet, 0)
            {
                kv_cache.insert(outlet.name().to_owned(), empty);
            }
        }

        let input_names: Vec<String> = self
            .decoder
            .inputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();
        let output_names: Vec<String> = self
            .decoder
            .outputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut generated = Vec::new();
        let mut step_tokens = self.prompt_tokens.clone();

        for step in 0..self.max_decode_tokens {
            let use_cache = step > 0;
            let mut dec_inputs: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(input_names.len());

            for name in &input_names {
                if name == "input_ids" {
                    dec_inputs.push((
                        name.as_str().into(),
                        Tensor::from_array(([1_usize, step_tokens.len()], step_tokens.clone()))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "seq2seq_input_ids",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if name == "encoder_hidden_states" {
                    dec_inputs.push((
                        name.as_str().into(),
                        Tensor::from_array((enc_shape.to_vec(), enc_hidden.to_vec()))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "seq2seq_enc_hidden",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if name == "use_cache_branch" {
                    dec_inputs.push((
                        name.as_str().into(),
                        Tensor::from_array(([1_usize], vec![use_cache]))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "seq2seq_use_cache",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if let Some(cached) = kv_cache.get(name) {
                    dec_inputs.push((name.as_str().into(), cached.to_input_value()?));
                }
            }

            let outputs =
                self.decoder
                    .run(dec_inputs)
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "seq2seq_decoder",
                        reason: err.to_string(),
                    })?;

            let (logits_shape, logits) = outputs[0].try_extract_tensor::<f32>().map_err(|err| {
                InferenceError::SessionRun {
                    stage: "seq2seq_logits",
                    reason: err.to_string(),
                }
            })?;
            let vocab = usize::try_from(*logits_shape.last().unwrap_or(&0)).unwrap_or(0);
            if vocab == 0 || logits.len() < vocab {
                break;
            }
            let last_logits = &logits[logits.len() - vocab..];
            let next_token = i64::try_from(argmax_f32(last_logits)).unwrap_or(self.eos_token_id);

            // Update KV cache outputs (`present.*` -> `past_key_values.*`).
            for (idx, out_name) in output_names.iter().enumerate().skip(1) {
                if let Some(suffix) = out_name.strip_prefix("present.") {
                    let past_key = format!("past_key_values.{suffix}");
                    if let Some(entry) = kv_cache.get_mut(&past_key) {
                        // On cached steps, encoder cross-attention KV stays fixed if empty.
                        if !use_cache || suffix.contains(".decoder.") {
                            entry.update_from_output(&outputs[idx])?;
                        }
                    }
                }
            }

            if next_token == self.eos_token_id {
                break;
            }
            generated.push(next_token);
            step_tokens = vec![next_token];
        }

        Ok(generated)
    }
}

struct ParakeetTdtModel {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
    tokenizer: TextTokenizer,
    active_ep: ExecutionProvider,
}

impl ParakeetTdtModel {
    fn load(model_dir: &Path, plan: &ResolvedEpPlan) -> Result<Self, InferenceError> {
        let cpu_plan = resolve_execution_provider("streaming-en", ExecutionProvider::Cpu);
        let (preprocessor, _) = build_session(&model_dir.join("nemo128.onnx"), &cpu_plan)?;
        let (encoder, active_ep) = build_session(&model_dir.join("encoder-model.int8.onnx"), plan)?;
        let (decoder_joint, _) =
            build_session(&model_dir.join("decoder_joint-model.int8.onnx"), plan)?;
        let tokenizer = TextTokenizer::from_tokens_txt(&model_dir.join("vocab.txt"))?;
        Ok(Self {
            preprocessor,
            encoder,
            decoder_joint,
            tokenizer,
            active_ep,
        })
    }

    fn transcribe(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        if audio_16k.is_empty() {
            return Ok(String::new());
        }

        let wav_len = i64::try_from(audio_16k.len()).unwrap_or(0);
        let pre_in0 = self
            .preprocessor
            .inputs()
            .first()
            .map_or("waveforms", Outlet::name)
            .to_owned();
        let pre_in1 = self
            .preprocessor
            .inputs()
            .get(1)
            .map_or("waveforms_lens", Outlet::name)
            .to_owned();
        let pre_out = self
            .preprocessor
            .run(ort::inputs![
                pre_in0.as_str() => Tensor::from_array(([1_usize, audio_16k.len()], audio_16k.to_vec()))
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "parakeet_wav",
                        reason: err.to_string(),
                    })?,
                pre_in1.as_str() => Tensor::from_array(([1_usize], vec![wav_len]))
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "parakeet_wav_len",
                        reason: err.to_string(),
                    })?,
            ])
            .map_err(|err| InferenceError::SessionRun {
                stage: "parakeet_preprocessor",
                reason: err.to_string(),
            })?;

        let (feat_shape, feat_data) =
            pre_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "parakeet_features",
                    reason: err.to_string(),
                })?;
        let feat_dims: Vec<usize> = feat_shape
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(1))
            .collect();
        let feat_vec = feat_data.to_vec();
        let feat_len = pre_out[1]
            .try_extract_tensor::<i64>()
            .ok()
            .and_then(|(_, s)| s.first().copied())
            .unwrap_or_else(|| i64::try_from(*feat_dims.last().unwrap_or(&0)).unwrap_or(0));
        drop(pre_out);

        let enc_in0 = self
            .encoder
            .inputs()
            .first()
            .map_or("audio_signal", Outlet::name)
            .to_owned();
        let enc_in1 = self
            .encoder
            .inputs()
            .get(1)
            .map_or("length", Outlet::name)
            .to_owned();
        let enc_out = self
            .encoder
            .run(ort::inputs![
                enc_in0.as_str() => Tensor::from_array((feat_dims, feat_vec)).map_err(|err| {
                    InferenceError::SessionRun {
                        stage: "parakeet_enc_in",
                        reason: err.to_string(),
                    }
                })?,
                enc_in1.as_str() => Tensor::from_array(([1_usize], vec![feat_len])).map_err(|err| {
                    InferenceError::SessionRun {
                        stage: "parakeet_enc_len",
                        reason: err.to_string(),
                    }
                })?,
            ])
            .map_err(|err| InferenceError::SessionRun {
                stage: "parakeet_encoder",
                reason: err.to_string(),
            })?;

        let (enc_shape, enc_data) =
            enc_out[0]
                .try_extract_tensor::<f32>()
                .map_err(|err| InferenceError::SessionRun {
                    stage: "parakeet_enc_out",
                    reason: err.to_string(),
                })?;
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
        let vocab_size = self.tokenizer.vocab_size();
        let blank_id = i64::try_from(vocab_size.saturating_sub(1)).unwrap_or(0);
        let mut states: Vec<(String, TensorState)> = Vec::new();
        for outlet in self.decoder_joint.inputs() {
            let name = outlet.name();
            if name.contains("state")
                && let Some(st) = TensorState::zeros_for_outlet(outlet, 1)
            {
                states.push((name.to_owned(), st));
            }
        }
        let input_names: Vec<String> = self
            .decoder_joint
            .inputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut tokens = Vec::new();
        let mut last_token = blank_id;
        let mut t = 0_usize;
        let mut emitted_at_t = 0_usize;

        while t < enc_frames {
            let mut frame = Vec::with_capacity(enc_dim);
            for d in 0..enc_dim {
                frame.push(enc_out[d * enc_frames + t]);
            }

            let mut inputs: Vec<(std::borrow::Cow<'_, str>, SessionInputValue<'_>)> =
                Vec::with_capacity(input_names.len());
            for name in &input_names {
                if name.contains("encoder") {
                    inputs.push((
                        name.as_str().into(),
                        Tensor::from_array(([1_usize, enc_dim, 1_usize], frame.clone()))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "parakeet_joint_enc",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if name == "targets" {
                    inputs.push((
                        name.as_str().into(),
                        Tensor::from_array(([1_usize, 1_usize], vec![last_token]))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "parakeet_targets",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if name == "target_length" {
                    inputs.push((
                        name.as_str().into(),
                        Tensor::from_array(([1_usize], vec![1_i32]))
                            .map_err(|err| InferenceError::SessionRun {
                                stage: "parakeet_target_len",
                                reason: err.to_string(),
                            })?
                            .into(),
                    ));
                } else if let Some((_, st)) = states.iter().find(|(n, _)| n == name) {
                    inputs.push((name.as_str().into(), st.to_input_value()?));
                }
            }

            let outputs =
                self.decoder_joint
                    .run(inputs)
                    .map_err(|err| InferenceError::SessionRun {
                        stage: "parakeet_joint_run",
                        reason: err.to_string(),
                    })?;
            let (_, logits) = outputs[0].try_extract_tensor::<f32>().map_err(|err| {
                InferenceError::SessionRun {
                    stage: "parakeet_joint_out",
                    reason: err.to_string(),
                }
            })?;

            let token_logits_len = vocab_size.min(logits.len());
            let pred_token =
                i64::try_from(argmax_f32(&logits[..token_logits_len])).unwrap_or(blank_id);
            let dur_step = if logits.len() > token_logits_len {
                argmax_f32(&logits[token_logits_len..]).max(1)
            } else {
                1
            };

            if pred_token != blank_id && emitted_at_t < 8 {
                tokens.push(pred_token);
                last_token = pred_token;
                emitted_at_t += 1;
                for (idx, (_, st)) in states.iter_mut().enumerate() {
                    if let Some((_, val)) = outputs.iter().nth(idx + 2) {
                        st.update_from_output(&val)?;
                    }
                }
            } else {
                t = t.saturating_add(dur_step);
                emitted_at_t = 0;
            }
        }

        Ok(tokens)
    }
}

enum AsrModel {
    Zipformer(Box<ZipformerModel>),
    SenseVoice(Box<SenseVoiceModel>),
    Moonshine(Box<Seq2SeqModel>),
    Whisper(Box<Seq2SeqModel>),
    Parakeet(Box<ParakeetTdtModel>),
}

impl AsrModel {
    const fn active_ep(&self) -> ExecutionProvider {
        match self {
            Self::Zipformer(m) => m.active_ep,
            Self::SenseVoice(m) => m.active_ep,
            Self::Moonshine(m) | Self::Whisper(m) => m.active_ep,
            Self::Parakeet(m) => m.active_ep,
        }
    }

    const fn is_streaming(&self) -> bool {
        matches!(self, Self::Zipformer(_))
    }

    fn transcribe_chunked(&mut self, audio_16k: &[f32]) -> Result<String, InferenceError> {
        match self {
            Self::Zipformer(m) => m.transcribe_standalone(audio_16k),
            Self::SenseVoice(m) => m.transcribe(audio_16k),
            Self::Moonshine(m) | Self::Whisper(m) => m.transcribe(audio_16k),
            Self::Parakeet(m) => m.transcribe(audio_16k),
        }
    }
}

/// Independent per-source (`Me` or `Remote`) buffering and streaming state.
struct SourceChannelState {
    source: AudioSource,
    buffer: Vec<f32>,
    pending_stream: Vec<f32>,
    zipformer: Option<ZipformerStreamState>,
    utterance_start_ms: Option<u64>,
    utterance_start_sample: usize,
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
            zipformer,
            utterance_start_ms: None,
            utterance_start_sample: 0,
            total_samples_seen: 0,
            trailing_silence_samples: 0,
            samples_since_partial: 0,
            has_speech: false,
            last_partial_text: String::new(),
        }
    }

    fn default_speaker(&self) -> SpeakerLabel {
        match self.source {
            AudioSource::Me => SpeakerLabel::Me,
            AudioSource::Remote => SpeakerLabel::Remote,
        }
    }

    fn reset_utterance(&mut self, model: &AsrModel) {
        self.buffer.clear();
        self.pending_stream.clear();
        self.utterance_start_ms = None;
        self.trailing_silence_samples = 0;
        self.samples_since_partial = 0;
        self.has_speech = false;
        self.last_partial_text.clear();
        if let (AsrModel::Zipformer(z), Some(st)) = (model, self.zipformer.as_mut()) {
            st.reset(&z.encoder, &z.decoder);
        }
    }
}

/// Multi-profile ONNX Runtime ASR engine handling dual-source (`Me` and `Remote`) audio streams,
/// optional remote diarization (`Remote 1`, `Remote 2`), and overlap-gated `Conv-TasNet`.
pub struct ProfileAsrEngine {
    profile_id: String,
    model: AsrModel,
    diarizer: RemoteDiarizer,
    me_channel: SourceChannelState,
    remote_channel: SourceChannelState,
}

impl ProfileAsrEngine {
    /// Loads the catalog ASR profile from `model_dir` using the resolved execution provider policy.
    pub fn load(
        profile_id: &str,
        model_dir: &Path,
        requested_ep: ExecutionProvider,
        diarizer: RemoteDiarizer,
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
            "whisper-base-int8" => AsrModel::Whisper(Box::new(Seq2SeqModel::load_whisper(
                model_dir, true, &plan,
            )?)),
            "whisper-base-fp32-gpu" => AsrModel::Whisper(Box::new(Seq2SeqModel::load_whisper(
                model_dir, false, &plan,
            )?)),
            "parakeet-tdt-0.6b-v3-int8" => {
                AsrModel::Parakeet(Box::new(ParakeetTdtModel::load(model_dir, &plan)?))
            }
            _ => {
                return Err(InferenceError::UnknownProfile {
                    profile_id: profile_id.to_owned(),
                });
            }
        };

        let me_zip = match &model {
            AsrModel::Zipformer(z) => Some(z.new_stream_state()),
            _ => None,
        };
        let remote_zip = match &model {
            AsrModel::Zipformer(z) => Some(z.new_stream_state()),
            _ => None,
        };

        debug!(
            profile_id,
            active_ep = %model.active_ep(),
            streaming = model.is_streaming(),
            diarization = diarizer.is_diarization_active(),
            separation = diarizer.is_separation_active(),
            "ProfileAsrEngine initialized"
        );

        Ok(Self {
            profile_id: profile_id.to_owned(),
            model,
            diarizer,
            me_channel: SourceChannelState::new(AudioSource::Me, me_zip),
            remote_channel: SourceChannelState::new(AudioSource::Remote, remote_zip),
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

    /// Returns `true` when remote multi-speaker diarization is active.
    pub fn diarization_active(&self) -> bool {
        self.diarizer.is_diarization_active()
    }

    /// Returns `true` when overlap-gated 2-speaker `Conv-TasNet` separation is active.
    pub fn separation_active(&self) -> bool {
        self.diarizer.is_separation_active()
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
        let active_speech = compute_rms(&chunk.samples) >= SPEECH_ACTIVITY_RMS_THRESHOLD;

        let channel = match chunk.source {
            AudioSource::Me => &mut self.me_channel,
            AudioSource::Remote => &mut self.remote_channel,
        };

        if active_speech {
            if !channel.has_speech {
                channel.utterance_start_ms = Some(chunk.timestamp_ms);
                channel.utterance_start_sample = channel.total_samples_seen;
                channel.has_speech = true;
            }
            channel.trailing_silence_samples = 0;
        } else if channel.has_speech {
            channel.trailing_silence_samples = channel
                .trailing_silence_samples
                .saturating_add(chunk.samples.len());
        }

        channel.total_samples_seen = channel
            .total_samples_seen
            .saturating_add(chunk.samples.len());

        if !channel.has_speech {
            return Ok(Vec::new());
        }

        channel.buffer.extend_from_slice(&chunk.samples);
        channel.samples_since_partial = channel
            .samples_since_partial
            .saturating_add(chunk.samples.len());

        let mut events = Vec::new();

        if is_streaming {
            channel.pending_stream.extend_from_slice(&chunk.samples);
            if channel.pending_stream.len() >= STREAMING_CHUNK_SAMPLES {
                let to_decode = std::mem::take(&mut channel.pending_stream);
                let source = channel.source;
                let default_speaker = channel.default_speaker();
                let ts = channel.utterance_start_ms.unwrap_or(chunk.timestamp_ms);

                if let (AsrModel::Zipformer(z), Some(z_state)) =
                    (&mut self.model, channel.zipformer.as_mut())
                {
                    let text = z.decode_chunk(z_state, &to_decode)?;
                    if !text.is_empty() && text != z_state.last_emitted_text {
                        z_state.last_emitted_text.clone_from(&text);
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
            }
        } else if channel.samples_since_partial >= CHUNKED_PARTIAL_STRIDE_SAMPLES
            && channel.buffer.len() >= MIN_UTTERANCE_SAMPLES
        {
            channel.samples_since_partial = 0;
            let audio_snapshot = channel.buffer.clone();
            let source = channel.source;
            let speaker = channel.default_speaker();
            let ts = channel.utterance_start_ms.unwrap_or(chunk.timestamp_ms);
            let text = self.model.transcribe_chunked(&audio_snapshot)?;
            let channel_ref = match source {
                AudioSource::Me => &mut self.me_channel,
                AudioSource::Remote => &mut self.remote_channel,
            };
            if !text.is_empty() && text != channel_ref.last_partial_text {
                channel_ref.last_partial_text.clone_from(&text);
                events.push(WorkerResponse::Partial {
                    source,
                    speaker_label: speaker,
                    text,
                    timestamp_ms: ts,
                    overlap: false,
                });
            }
        }

        let should_finalize = {
            let ch = match chunk.source {
                AudioSource::Me => &self.me_channel,
                AudioSource::Remote => &self.remote_channel,
            };
            ch.trailing_silence_samples >= ENDPOINT_SILENCE_SAMPLES
                || ch.buffer.len() >= MAX_UTTERANCE_SAMPLES
        };

        if should_finalize {
            let mut finalized = self.finalize_source(chunk.source)?;
            events.append(&mut finalized);
        }

        Ok(events)
    }

    /// Flushes any buffered partial utterances on both `Me` and `Remote` channels and resets
    /// session state.
    pub fn flush_session(&mut self) -> Result<Vec<WorkerResponse>, InferenceError> {
        let mut events = self.finalize_source(AudioSource::Me)?;
        events.extend(self.finalize_source(AudioSource::Remote)?);
        self.diarizer.reset();
        Ok(events)
    }

    fn finalize_source(
        &mut self,
        source: AudioSource,
    ) -> Result<Vec<WorkerResponse>, InferenceError> {
        let (audio, start_sample, timestamp_ms, streaming_text) = {
            let ch = match source {
                AudioSource::Me => &mut self.me_channel,
                AudioSource::Remote => &mut self.remote_channel,
            };
            if !ch.has_speech || ch.buffer.is_empty() {
                ch.reset_utterance(&self.model);
                return Ok(Vec::new());
            }

            let mut final_stream_text = ch.last_partial_text.clone();
            if self.model.is_streaming()
                && !ch.pending_stream.is_empty()
                && let (AsrModel::Zipformer(z), Some(z_state)) =
                    (&mut self.model, ch.zipformer.as_mut())
            {
                let rem = std::mem::take(&mut ch.pending_stream);
                final_stream_text = z.decode_chunk(z_state, &rem)?;
            }

            let audio = ch.buffer.clone();
            let start_sample = ch.utterance_start_sample;
            let timestamp_ms = ch.utterance_start_ms.unwrap_or(0);
            ch.reset_utterance(&self.model);
            (audio, start_sample, timestamp_ms, final_stream_text)
        };

        if source == AudioSource::Remote && self.diarizer.is_diarization_active() {
            let segments = self.diarizer.process_window(start_sample, &audio)?;
            let mut out = Vec::with_capacity(segments.len());
            for seg in segments {
                let text =
                    if self.model.is_streaming() && !seg.overlap && !streaming_text.is_empty() {
                        streaming_text.clone()
                    } else {
                        self.model.transcribe_chunked(&seg.audio)?
                    };
                if !text.is_empty() {
                    out.push(WorkerResponse::Final {
                        source: AudioSource::Remote,
                        speaker_label: seg.speaker,
                        text,
                        timestamp_ms,
                        overlap: seg.overlap,
                    });
                }
            }
            return Ok(out);
        }

        let text = if self.model.is_streaming() {
            streaming_text
        } else if audio.len() >= MIN_UTTERANCE_SAMPLES {
            self.model.transcribe_chunked(&audio)?
        } else {
            String::new()
        };

        if text.is_empty() {
            return Ok(Vec::new());
        }

        let speaker_label = match source {
            AudioSource::Me => SpeakerLabel::Me,
            AudioSource::Remote => SpeakerLabel::Remote,
        };
        Ok(vec![WorkerResponse::Final {
            source,
            speaker_label,
            text,
            timestamp_ms,
            overlap: false,
        }])
    }
}

fn scalar_int_tensor(
    value: i64,
    ty: TensorElementType,
    stage: &'static str,
) -> Result<SessionInputValue<'static>, InferenceError> {
    match ty {
        TensorElementType::Int32 => {
            let v = i32::try_from(value).unwrap_or(0);
            Tensor::from_array(([1_usize], vec![v]))
                .map(Into::into)
                .map_err(|err| InferenceError::SessionRun {
                    stage,
                    reason: err.to_string(),
                })
        }
        _ => Tensor::from_array(([1_usize], vec![value]))
            .map(Into::into)
            .map_err(|err| InferenceError::SessionRun {
                stage,
                reason: err.to_string(),
            }),
    }
}

fn read_json_optional(path: &Path) -> Option<Value> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn json_i64(root: Option<&Value>, key: &str) -> Option<i64> {
    root?.get(key)?.as_i64()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_asr_engine_rejects_unknown_and_non_asr_profiles() {
        let err = ProfileAsrEngine::load(
            "nonexistent-profile",
            Path::new("C:/nonexistent"),
            ExecutionProvider::Auto,
            RemoteDiarizer::disabled(),
        )
        .err()
        .expect("unknown profile must fail");
        assert!(matches!(err, InferenceError::UnknownProfile { .. }));

        let vad_err = ProfileAsrEngine::load(
            "silero-vad-v6.3",
            Path::new("C:/nonexistent"),
            ExecutionProvider::Auto,
            RemoteDiarizer::disabled(),
        )
        .err()
        .expect("VAD profile is not an ASR profile");
        assert!(matches!(vad_err, InferenceError::UnknownProfile { .. }));
    }

    #[test]
    fn profile_asr_engine_reports_missing_model_files_for_all_seven_asr_profiles() {
        let profiles = [
            "streaming-bilingual-zh-en",
            "streaming-en",
            "sense-voice-cjk-en",
            "moonshine-base-en",
            "whisper-base-int8",
            "parakeet-tdt-0.6b-v3-int8",
            "whisper-base-fp32-gpu",
        ];
        for profile_id in profiles {
            let err = ProfileAsrEngine::load(
                profile_id,
                Path::new("C:/nonexistent_audex_models_dir"),
                ExecutionProvider::Auto,
                RemoteDiarizer::disabled(),
            )
            .err()
            .unwrap_or_else(|| panic!("expected missing file error for {profile_id}"));
            assert!(
                matches!(err, InferenceError::ModelFileMissing { .. }),
                "profile {profile_id} returned unexpected error: {err}"
            );
        }
    }
}
