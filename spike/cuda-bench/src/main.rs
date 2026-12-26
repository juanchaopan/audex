use std::fs;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use audex_core::catalog::ExecutionProvider;
use audex_core::ports::{AudioSource, VadFrameDecision};
use audex_inference::ipc::{
    WorkerInitConfig, WorkerRequest, WorkerResponse, read_worker_response, write_audio_samples,
    write_request,
};
use audex_inference::{
    DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID, TextTokenizer, WHISPER_LARGE_V3_FP32_PROFILE_ID,
    WHISPER_N_FRAMES, WHISPER_NOSPEECH_THRESHOLD, build_session, build_session_with_fallback_chain,
    cuda_preflight_status, ensure_ort_initialized, extract_whisper_log_mel,
    resolve_whisper_fp32_ep_plan_live, select_whisper_language_token, softmax_prob,
};
use ort::ep::{CPU, CUDA, DirectML, ExecutionProvider as _};
use ort::memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Outlet, Tensor, TensorElementType, TensorRef, ValueType};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct ClipResult {
    clip: String,
    duration_secs: f64,
    pass: usize,
    encoder_ms: f64,
    decoder_ms: f64,
    total_ms: f64,
    rtf: f64,
    tokens: usize,
    ms_per_token: f64,
    nospeech_prob: Option<f32>,
    language_token: Option<String>,
    token_ids: Vec<i64>,
    text: String,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    profile_id: String,
    requested_ep: String,
    resolved_ort_dll: String,
    cpu_available: bool,
    directml_available: bool,
    cuda_available: bool,
    cuda_preflight: String,
    encoder_active_ep: String,
    decoder_active_ep: String,
    fallback_reason: Option<String>,
    encoder_load_ms: f64,
    decoder_load_ms: f64,
    loaded_runtime_dlls: Vec<String>,
    clips: Vec<ClipResult>,
}

fn parse_ep(raw: &str) -> Result<ExecutionProvider> {
    match raw.to_ascii_lowercase().as_str() {
        "auto" => Ok(ExecutionProvider::Auto),
        "cuda" => Ok(ExecutionProvider::Cuda),
        "directml" | "dml" => Ok(ExecutionProvider::DirectMl),
        "cpu" => Ok(ExecutionProvider::Cpu),
        other => bail!("unsupported EP '{other}'"),
    }
}

fn load_wav_16k_mono(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("read WAV {}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("invalid WAV header in {}", path.display());
    }
    let mut pos = 12_usize;
    let mut channels = 1_u16;
    let mut bits_per_sample = 16_u16;
    let mut audio_format = 1_u16;
    let mut sample_rate = 16_000_u32;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = (payload_start + size).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];
        if id == b"fmt " && payload.len() >= 16 {
            audio_format = u16::from_le_bytes(payload[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(payload[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(payload[14..16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = Some(payload);
            break;
        }
        pos = payload_start + size + (size % 2);
    }

    let raw = data_slice.context("WAV missing data chunk")?;
    if sample_rate != 16_000 {
        bail!("expected 16000 Hz WAV, got {sample_rate} Hz in {}", path.display());
    }
    let ch = usize::from(channels.max(1));
    let mut out = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                    acc += f32::from(s) / 32_768.0;
                }
                out.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut acc = 0.0_f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[4 * c..4 * c + 4].try_into().unwrap());
                    acc += s;
                }
                out.push(acc / ch as f32);
            }
        }
        _ => bail!("unsupported WAV format={audio_format} bits={bits_per_sample}"),
    }
    Ok(out)
}

#[cfg(windows)]
fn list_loaded_dlls_in_dir(dir: &Path) -> Vec<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::core::PCWSTR;

    let mut loaded = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return loaded;
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name.to_ascii_lowercase().ends_with(".dll").then_some(name)
        })
        .collect();
    names.sort();

    for name in names {
        let wide: Vec<u16> = std::ffi::OsStr::new(&name)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name; `GetModuleHandleW` only
        // queries whether the module is currently mapped into this process without incrementing
        // its reference count.
        if unsafe { GetModuleHandleW(PCWSTR(wide.as_ptr())) }.is_ok() {
            loaded.push(name);
        }
    }
    loaded
}

#[cfg(not(windows))]
fn list_loaded_dlls_in_dir(_dir: &Path) -> Vec<String> {
    Vec::new()
}

struct KvState {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl KvState {
    fn from_outlet(outlet: &Outlet) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
        if *ty != TensorElementType::Float32 {
            return None;
        }
        let dims: Vec<usize> = shape
            .iter()
            .enumerate()
            .map(|(axis, &d)| {
                if d < 0 {
                    usize::from(axis == 0)
                } else {
                    usize::try_from(d).unwrap_or(1)
                }
            })
            .collect();
        let numel: usize = dims.iter().copied().product();
        Some(Self {
            shape: dims,
            data: vec![0.0_f32; numel],
        })
    }

    fn as_input(&self) -> Result<SessionInputValue<'_>> {
        Ok(TensorRef::from_array_view((self.shape.as_slice(), self.data.as_slice()))?.into())
    }

    fn update(&mut self, output: &ort::value::DynValue) -> Result<()> {
        let (out_shape, slice) = output.try_extract_tensor::<f32>()?;
        self.shape.clear();
        self.shape
            .extend(out_shape.iter().map(|&d| usize::try_from(d).unwrap_or(0)));
        self.data.clear();
        self.data.extend_from_slice(slice);
        Ok(())
    }
}

fn run_whisper_clip(
    encoder: &mut Session,
    decoder: &mut Session,
    tokenizer: &TextTokenizer,
    n_mels: usize,
    sot_id: i64,
    eos_id: i64,
    language_token_ids: &[i64],
    transcribe_id: Option<i64>,
    notimestamps_id: Option<i64>,
    nospeech_id: Option<i64>,
    samples: &[f32],
) -> Result<(f64, f64, Vec<i64>, Option<f32>, Option<String>, String)> {
    let t_enc = Instant::now();
    let mel = extract_whisper_log_mel(samples, n_mels);
    let frames = WHISPER_N_FRAMES;
    let enc_in_name = encoder.inputs()[0].name().to_owned();
    let enc_tensor = TensorRef::from_array_view(([1_usize, n_mels, frames], mel.as_slice()))?;
    let enc_out = encoder.run(ort::inputs![enc_in_name.as_str() => enc_tensor])?;
    let (enc_shape_raw, enc_hidden_slice) = enc_out[0].try_extract_tensor::<f32>()?;
    let enc_shape: Vec<usize> = enc_shape_raw
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(1))
        .collect();
    let enc_hidden = enc_hidden_slice.to_vec();
    let encoder_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let input_names: Vec<String> = decoder.inputs().iter().map(|o| o.name().to_owned()).collect();
    let input_ids_name = input_names[0].clone();
    let enc_hidden_name = input_names[1].clone();
    let use_cache_name = input_names
        .iter()
        .find(|n| n.contains("use_cache"))
        .cloned();
    let kv_inputs: Vec<(String, usize, bool, KvState)> = decoder
        .inputs()
        .iter()
        .enumerate()
        .filter(|(_, o)| o.name().contains("past_key_values"))
        .filter_map(|(_, o)| {
            let out_idx = decoder
                .outputs()
                .iter()
                .position(|out| out.name() == o.name().replace("past_key_values", "present"))?;
            let is_encoder_kv = decoder.outputs()[out_idx].name().contains(".encoder.");
            let st = KvState::from_outlet(o)?;
            Some((o.name().to_owned(), out_idx, is_encoder_kv, st))
        })
        .collect();

    let mut kv = kv_inputs;
    let mut step_decode = |tokens: &[i64], use_cache: bool| -> Result<(Vec<f32>, usize)> {
        let mut inputs: Vec<(String, SessionInputValue<'_>)> = Vec::with_capacity(kv.len() + 3);
        let ids_t = TensorRef::from_array_view(([1_usize, tokens.len()], tokens))?;
        inputs.push((input_ids_name.clone(), ids_t.into()));
        let enc_t = TensorRef::from_array_view((enc_shape.as_slice(), enc_hidden.as_slice()))?;
        inputs.push((enc_hidden_name.clone(), enc_t.into()));
        for (name, _, _, st) in &kv {
            inputs.push((name.clone(), st.as_input()?));
        }
        let flag = [use_cache];
        if let Some(uc) = &use_cache_name {
            let uc_t = TensorRef::from_array_view(([1_usize], flag.as_slice()))?;
            inputs.push((uc.clone(), uc_t.into()));
        }

        let outputs = decoder.run(inputs)?;
        let (logit_shape, logit_data) = outputs[0].try_extract_tensor::<f32>()?;
        let vocab = usize::try_from(*logit_shape.last().unwrap_or(&0)).unwrap_or(0);
        let seq = if vocab > 0 { logit_data.len() / vocab } else { 0 };
        let last_logits = if seq > 0 {
            logit_data[(seq - 1) * vocab..seq * vocab].to_vec()
        } else {
            Vec::new()
        };

        for (_, out_idx, is_encoder_kv, st) in &mut kv {
            if !use_cache || !*is_encoder_kv {
                st.update(&outputs[*out_idx])?;
            }
        }
        Ok((last_logits, vocab))
    };

    // Step 0: feed <|startoftranscript|>
    let (logits0, _) = step_decode(&[sot_id], false)?;
    let nospeech_prob = nospeech_id
        .and_then(|id| usize::try_from(id).ok())
        .map(|id| softmax_prob(&logits0, id));
    if let Some(prob) = nospeech_prob
        && prob >= WHISPER_NOSPEECH_THRESHOLD
    {
        let decoder_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        return Ok((
            encoder_ms,
            decoder_ms,
            Vec::new(),
            Some(prob),
            None,
            String::new(),
        ));
    }

    let lang_id = select_whisper_language_token(&logits0, language_token_ids);
    let lang_str = lang_id.map(|id| tokenizer.decode_ids(&[id]));

    let mut prompt_tail = Vec::new();
    if let Some(l) = lang_id {
        prompt_tail.push(l);
    }
    if let Some(t) = transcribe_id {
        prompt_tail.push(t);
    }
    if let Some(nt) = notimestamps_id {
        prompt_tail.push(nt);
    }

    let mut next_logits = logits0;
    for tok in prompt_tail {
        let (l, _) = step_decode(&[tok], true)?;
        next_logits = l;
    }

    let mut generated = Vec::new();
    for _ in 0..224 {
        let (best_idx, _) = next_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap_or((eos_id as usize, &0.0));
        let tok = best_idx as i64;
        if tok == eos_id {
            break;
        }
        generated.push(tok);
        let (l, _) = step_decode(&[tok], true)?;
        next_logits = l;
    }

    let decoder_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = tokenizer.decode_ids(&generated).trim().to_owned();
    Ok((
        encoder_ms,
        decoder_ms,
        generated,
        nospeech_prob,
        lang_str,
        text,
    ))
}

fn run_whisper_clip_gpu_iobinding(
    encoder: &mut Session,
    decoder: &mut Session,
    tokenizer: &TextTokenizer,
    n_mels: usize,
    sot_id: i64,
    eos_id: i64,
    language_token_ids: &[i64],
    transcribe_id: Option<i64>,
    notimestamps_id: Option<i64>,
    nospeech_id: Option<i64>,
    samples: &[f32],
) -> Result<(f64, f64, Vec<i64>, Option<f32>, Option<String>, String)> {
    let cuda_mem = MemoryInfo::new(
        AllocationDevice::CUDA,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )?;
    let cpu_mem = MemoryInfo::new(
        AllocationDevice::CPU,
        0,
        AllocatorType::Arena,
        MemoryType::Default,
    )?;

    let t_enc = Instant::now();
    let mel = extract_whisper_log_mel(samples, n_mels);
    let frames = WHISPER_N_FRAMES;
    let enc_in_name = encoder.inputs()[0].name().to_owned();
    let enc_out_name = encoder.outputs()[0].name().to_owned();
    let enc_tensor = Tensor::from_array(([1_usize, n_mels, frames], mel))?;
    let mut enc_binding = encoder.create_binding()?;
    enc_binding.bind_input(enc_in_name.as_str(), &enc_tensor)?;
    enc_binding.bind_output_to_device(enc_out_name.as_str(), &cuda_mem)?;
    let mut enc_outputs = encoder.run_binding(&enc_binding)?;
    let enc_hidden_gpu: DynValue = enc_outputs
        .remove(enc_out_name.as_str())
        .context("missing encoder output")?;
    let encoder_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let input_names: Vec<String> = decoder.inputs().iter().map(|o| o.name().to_owned()).collect();
    let output_names: Vec<String> = decoder.outputs().iter().map(|o| o.name().to_owned()).collect();
    let input_ids_name = input_names[0].clone();
    let enc_hidden_name = input_names[1].clone();
    let logits_out_name = output_names[0].clone();
    let use_cache_name = input_names
        .iter()
        .find(|n| n.contains("use_cache"))
        .cloned();

    // (past_input_name, present_output_name, is_encoder_kv, initial_empty_tensor)
    let mut kv_meta: Vec<(String, String, bool, Tensor<f32>)> = Vec::new();
    for o in decoder.inputs() {
        if !o.name().contains("past_key_values") {
            continue;
        }
        let present_name = o.name().replace("past_key_values", "present");
        let is_enc = present_name.contains(".encoder.");
        let st = KvState::from_outlet(o).context("kv outlet")?;
        let init_t = Tensor::from_array((st.shape, st.data))?;
        kv_meta.push((o.name().to_owned(), present_name, is_enc, init_t));
    }

    let mut binding = decoder.create_binding()?;
    binding.bind_input(enc_hidden_name.as_str(), &enc_hidden_gpu)?;
    for (past_name, _, _, init_t) in &kv_meta {
        binding.bind_input(past_name.as_str(), init_t)?;
    }

    let mut step_decode = |token: i64, use_cache: bool| -> Result<Vec<f32>> {
        let ids_t = Tensor::from_array(([1_usize, 1_usize], vec![token]))?;
        binding.bind_input(input_ids_name.as_str(), &ids_t)?;
        if let Some(uc) = &use_cache_name {
            let uc_t = Tensor::from_array(([1_usize], vec![use_cache]))?;
            binding.bind_input(uc.as_str(), &uc_t)?;
        }
        binding.clear_outputs();
        binding.bind_output_to_device(logits_out_name.as_str(), &cpu_mem)?;
        for (_, present_name, _, _) in &kv_meta {
            binding.bind_output_to_device(present_name.as_str(), &cuda_mem)?;
        }

        let (last_logits, next_kv_bindings) = {
            let mut outputs = decoder.run_binding(&binding)?;
            let logits_val = outputs
                .remove(logits_out_name.as_str())
                .context("missing logits")?;
            let (logit_shape, logit_data) = logits_val.try_extract_tensor::<f32>()?;
            let vocab = usize::try_from(*logit_shape.last().unwrap_or(&0)).unwrap_or(0);
            let seq = if vocab > 0 { logit_data.len() / vocab } else { 0 };
            let last_logits = if seq > 0 {
                logit_data[(seq - 1) * vocab..seq * vocab].to_vec()
            } else {
                Vec::new()
            };

            let mut to_bind = Vec::new();
            for (past_name, present_name, is_enc, _) in &kv_meta {
                if !use_cache || !*is_enc {
                    let present_val = outputs
                        .remove(present_name.as_str())
                        .with_context(|| format!("missing {present_name}"))?;
                    to_bind.push((past_name.as_str(), present_val));
                }
            }
            (last_logits, to_bind)
        };

        for (past_name, present_val) in next_kv_bindings {
            binding.bind_input(past_name, &present_val)?;
        }
        Ok(last_logits)
    };

    let logits0 = step_decode(sot_id, false)?;
    let nospeech_prob = nospeech_id
        .and_then(|id| usize::try_from(id).ok())
        .map(|id| softmax_prob(&logits0, id));
    if let Some(prob) = nospeech_prob
        && prob >= WHISPER_NOSPEECH_THRESHOLD
    {
        let decoder_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        return Ok((
            encoder_ms,
            decoder_ms,
            Vec::new(),
            Some(prob),
            None,
            String::new(),
        ));
    }

    let lang_id = select_whisper_language_token(&logits0, language_token_ids);
    let lang_str = lang_id.map(|id| tokenizer.decode_ids(&[id]));

    let mut prompt_tail = Vec::new();
    if let Some(l) = lang_id {
        prompt_tail.push(l);
    }
    if let Some(t) = transcribe_id {
        prompt_tail.push(t);
    }
    if let Some(nt) = notimestamps_id {
        prompt_tail.push(nt);
    }

    let mut next_logits = logits0;
    for tok in prompt_tail {
        next_logits = step_decode(tok, true)?;
    }

    let mut generated = Vec::new();
    for _ in 0..224 {
        let (best_idx, _) = next_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap_or((eos_id as usize, &0.0));
        let tok = best_idx as i64;
        if tok == eos_id {
            break;
        }
        generated.push(tok);
        next_logits = step_decode(tok, true)?;
    }

    let decoder_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let text = tokenizer.decode_ids(&generated).trim().to_owned();
    Ok((
        encoder_ms,
        decoder_ms,
        generated,
        nospeech_prob,
        lang_str,
        text,
    ))
}

fn run_whisper_bench(args: &[String]) -> Result<()> {
    let mut profile_id = "whisper-base-fp32-gpu".to_owned();
    let mut ep_str = "auto".to_owned();
    let mut ort_dir: Option<PathBuf> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut audio_dir = PathBuf::from("spike/audio_cache");
    let mut json_out: Option<PathBuf> = None;
    let mut passes = 2_usize;
    let mut gpu_kv_cache = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => {
                i += 1;
                profile_id = args[i].clone();
            }
            "--ep" => {
                i += 1;
                ep_str = args[i].clone();
            }
            "--ort-dir" => {
                i += 1;
                ort_dir = Some(PathBuf::from(&args[i]));
            }
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(&args[i]));
            }
            "--audio-dir" => {
                i += 1;
                audio_dir = PathBuf::from(&args[i]);
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(&args[i]));
            }
            "--passes" => {
                i += 1;
                passes = args[i].parse()?;
            }
            "--gpu-kv-cache" => {
                gpu_kv_cache = true;
            }
            other => bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    let requested_ep = parse_ep(&ep_str)?;
    let local_app_data = std::env::var("LOCALAPPDATA").context("LOCALAPPDATA unset")?;
    let model_dir = model_dir.unwrap_or_else(|| {
        PathBuf::from(&local_app_data)
            .join("Audex")
            .join("models")
            .join(&profile_id)
    });

    let search_dirs: Vec<PathBuf> = ort_dir.iter().cloned().collect();
    let resolved_dll = ensure_ort_initialized(&search_dirs)?;
    let cpu_avail = CPU::is_available().unwrap_or(false);
    let dml_avail = DirectML::is_available().unwrap_or(false);
    let cuda_avail = CUDA::is_available().unwrap_or(false);
    let preflight = cuda_preflight_status();

    let fp32_plan = resolve_whisper_fp32_ep_plan_live(&profile_id, requested_ep)?;
    let enc_path = model_dir.join("encoder_model.onnx");
    let dec_path = model_dir.join("decoder_model_merged.onnx");
    let tok_path = model_dir.join("tokenizer.json");

    let t_enc_load = Instant::now();
    let mut enc_built = build_session_with_fallback_chain(
        &enc_path,
        &fp32_plan.encoder,
        fp32_plan.encoder_secondary_ep,
    )?;
    let encoder_load_ms = t_enc_load.elapsed().as_secs_f64() * 1000.0;

    let dec_plan = if enc_built.active_ep == ExecutionProvider::Cuda
        && fp32_plan.decoder.primary_ep == ExecutionProvider::Cuda
    {
        fp32_plan.decoder.clone()
    } else {
        audex_inference::resolve_execution_provider("streaming-en", ExecutionProvider::Cpu)
    };
    let t_dec_load = Instant::now();
    let mut dec_built = build_session(&dec_path, &dec_plan)?;
    let decoder_load_ms = t_dec_load.elapsed().as_secs_f64() * 1000.0;

    let fallback_reason = fp32_plan
        .preflight_notice
        .or(enc_built.fallback_reason)
        .or(dec_built.fallback_reason);

    let tokenizer = TextTokenizer::from_hf_tokenizer_json(&tok_path)?;
    let n_mels = match profile_id.as_str() {
        WHISPER_LARGE_V3_FP32_PROFILE_ID | DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID => 128,
        _ => 80,
    };
    let sot_id = tokenizer.token_id("<|startoftranscript|>").unwrap_or(50_258);
    let eos_id = tokenizer.token_id("<|endoftext|>").unwrap_or(50_257);
    let transcribe_id = tokenizer.token_id("<|transcribe|>");
    let translate_id = tokenizer.token_id("<|translate|>");
    let notimestamps_id = tokenizer.token_id("<|notimestamps|>");
    let nospeech_id = tokenizer.token_id("<|nospeech|>");
    let lang_stop = match (translate_id, transcribe_id) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => sot_id + 101,
    };
    let language_token_ids = tokenizer.whisper_language_token_ids(sot_id, lang_stop);

    let clip_names = [
        "real_en_1.wav",
        "real_en_2.wav",
        "real_zh_1.wav",
        "real_ja_1.wav",
        "sapi_en_short.wav",
        "sapi_en_medium.wav",
    ];
    let mut clip_audio: Vec<(String, Vec<f32>)> = Vec::new();
    for name in clip_names {
        let p = audio_dir.join(name);
        clip_audio.push((name.to_owned(), load_wav_16k_mono(&p)?));
    }
    clip_audio.push(("silence_2s".to_owned(), vec![0.0_f32; 32_000]));

    let mut results = Vec::new();
    for pass in 1..=passes {
        for (name, samples) in &clip_audio {
            let duration_secs = samples.len() as f64 / 16_000.0;
            let (enc_ms, dec_ms, token_ids, nospeech, lang, text) = if gpu_kv_cache {
                run_whisper_clip_gpu_iobinding(
                    &mut enc_built.session,
                    &mut dec_built.session,
                    &tokenizer,
                    n_mels,
                    sot_id,
                    eos_id,
                    &language_token_ids,
                    transcribe_id,
                    notimestamps_id,
                    nospeech_id,
                    samples,
                )?
            } else {
                run_whisper_clip(
                    &mut enc_built.session,
                    &mut dec_built.session,
                    &tokenizer,
                    n_mels,
                    sot_id,
                    eos_id,
                    &language_token_ids,
                    transcribe_id,
                    notimestamps_id,
                    nospeech_id,
                    samples,
                )?
            };
            let total_ms = enc_ms + dec_ms;
            let tokens = token_ids.len();
            let ms_per_token = if tokens > 0 {
                dec_ms / tokens as f64
            } else {
                0.0
            };
            let rtf = if duration_secs > 0.0 {
                (total_ms / 1000.0) / duration_secs
            } else {
                0.0
            };
            eprintln!(
                "[pass={pass}] {name:<18} enc={enc_ms:7.1}ms dec={dec_ms:7.1}ms ({tokens:3} tok, {ms_per_token:5.1}ms/tok) total={total_ms:7.1}ms RTF={rtf:.3} lang={lang:?} nospeech={nospeech:?} text={text:?}"
            );
            results.push(ClipResult {
                clip: name.clone(),
                duration_secs,
                pass,
                encoder_ms: enc_ms,
                decoder_ms: dec_ms,
                total_ms,
                rtf,
                tokens,
                ms_per_token,
                nospeech_prob: nospeech,
                language_token: lang,
                token_ids,
                text,
            });
        }
    }

    let loaded_runtime_dlls = resolved_dll
        .parent()
        .map(list_loaded_dlls_in_dir)
        .unwrap_or_default();

    let report = BenchReport {
        profile_id,
        requested_ep: ep_str,
        resolved_ort_dll: resolved_dll.display().to_string(),
        cpu_available: cpu_avail,
        directml_available: dml_avail,
        cuda_available: cuda_avail,
        cuda_preflight: match &preflight {
            Ok(()) => "OK".to_owned(),
            Err(e) => format!("ERR: {e}"),
        },
        encoder_active_ep: enc_built.active_ep.display_name().to_owned(),
        decoder_active_ep: dec_built.active_ep.display_name().to_owned(),
        fallback_reason,
        encoder_load_ms,
        decoder_load_ms,
        loaded_runtime_dlls,
        clips: results,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&out_path, &json)?;
    }
    println!("{json}");
    Ok(())
}

fn run_worker_e2e(args: &[String]) -> Result<()> {
    let mut worker_exe = PathBuf::from("spike/runtime_staging/app_sim/audex.exe");
    let mut profile_id = "whisper-base-fp32-gpu".to_owned();
    let mut ep_str = "auto".to_owned();
    let mut audio_file = PathBuf::from("spike/audio_cache/real_en_1.wav");
    let mut extra_env: Vec<(String, String)> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--worker-exe" => {
                i += 1;
                worker_exe = PathBuf::from(&args[i]);
            }
            "--profile" => {
                i += 1;
                profile_id = args[i].clone();
            }
            "--ep" => {
                i += 1;
                ep_str = args[i].clone();
            }
            "--audio" => {
                i += 1;
                audio_file = PathBuf::from(&args[i]);
            }
            "--env" => {
                i += 1;
                let (k, v) = args[i].split_once('=').context("--env expects KEY=VALUE")?;
                extra_env.push((k.to_owned(), v.to_owned()));
            }
            other => bail!("unknown worker-e2e arg: {other}"),
        }
        i += 1;
    }

    let requested_ep = parse_ep(&ep_str)?;
    let local_app_data = std::env::var("LOCALAPPDATA").context("LOCALAPPDATA unset")?;
    let model_dir = PathBuf::from(&local_app_data)
        .join("Audex")
        .join("models")
        .join(&profile_id);
    let samples = load_wav_16k_mono(&audio_file)?;

    // Build a clean PATH with all NVIDIA CUDA Toolkit directories removed!
    let raw_path = std::env::var("PATH").unwrap_or_default();
    let clean_path: String = raw_path
        .split(';')
        .filter(|entry| {
            let lower = entry.to_ascii_lowercase();
            !lower.contains("nvidia gpu computing toolkit") && !lower.contains("\\cuda\\")
        })
        .collect::<Vec<_>>()
        .join(";");

    let mut cmd = Command::new(&worker_exe);
    cmd.arg("--inference-worker")
        .env_remove("CUDA_PATH")
        .env_remove("CUDA_PATH_V12_0")
        .env_remove("AUDEX_ORT_DYLIB_PATH")
        .env_remove("ORT_DYLIB_PATH")
        .env("PATH", &clean_path)
        .env("RUST_LOG", "info")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    for (k, v) in &extra_env {
        cmd.env(k, v);
    }

    let t0 = Instant::now();
    let mut child = cmd.spawn().with_context(|| format!("spawn {}", worker_exe.display()))?;
    let pid = child.id();
    let mut stdin = BufWriter::new(child.stdin.take().context("stdin")?);
    let mut stdout = BufReader::new(child.stdout.take().context("stdout")?);

    write_request(
        &mut stdin,
        &WorkerRequest::Init(WorkerInitConfig {
            profile_id: profile_id.clone(),
            model_dir,
            execution_provider: requested_ep,
            enable_remote_diarization: false,
            enable_overlap_separation: false,
            diarization_dir: None,
            separation_dir: None,
        }),
    )?;

    let ready = read_worker_response(&mut stdout)?.context("EOF waiting for Ready")?;
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("WORKER_PID={pid}");
    println!("INIT_MS={init_ms:.1}");
    println!("READY={ready:?}");

    if let WorkerResponse::Error { .. } = &ready {
        let _ = child.kill();
        let _ = child.wait();
        bail!("worker Init returned error: {ready:?}");
    }

    // Stream 512-sample chunks with vad_speech=true followed by 25 silence chunks
    let t_stream = Instant::now();
    let mut ts_ms = 0_u64;
    for chunk in samples.chunks(512) {
        write_audio_samples(
            &mut stdin,
            AudioSource::Mic,
            ts_ms,
            VadFrameDecision {
                probability: 0.95,
                is_speech: true,
            },
            chunk,
        )?;
        ts_ms += 32;
    }
    let silence = vec![0.0_f32; 512];
    for _ in 0..30 {
        write_audio_samples(
            &mut stdin,
            AudioSource::Mic,
            ts_ms,
            VadFrameDecision {
                probability: 0.01,
                is_speech: false,
            },
            &silence,
        )?;
        ts_ms += 32;
    }
    write_request(&mut stdin, &WorkerRequest::FlushSession)?;

    let mut finals = Vec::new();
    while let Some(resp) = read_worker_response(&mut stdout)? {
        match resp {
            WorkerResponse::FlushAck => break,
            WorkerResponse::Final { text, .. } => {
                println!("FINAL={text:?}");
                finals.push(text);
            }
            WorkerResponse::Partial { text, .. } => {
                eprintln!("PARTIAL={text:?}");
            }
            other => {
                println!("EVENT={other:?}");
            }
        }
    }
    let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
    println!("STREAM_AND_FLUSH_MS={stream_ms:.1}");

    // Pause briefly so external VRAM monitor can observe peak active VRAM if needed
    std::thread::sleep(Duration::from_millis(250));

    write_request(&mut stdin, &WorkerRequest::Shutdown)?;
    while let Some(resp) = read_worker_response(&mut stdout)? {
        if matches!(resp, WorkerResponse::ShutdownAck) {
            break;
        }
    }
    let status = child.wait()?;
    println!("WORKER_EXIT={status}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!("usage: cuda-bench <whisper-bench|worker-e2e> [args...]");
    }
    match args[0].as_str() {
        "whisper-bench" => run_whisper_bench(&args[1..]),
        "worker-e2e" => run_worker_e2e(&args[1..]),
        other => bail!("unknown subcommand '{other}'"),
    }
}
