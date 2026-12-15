use std::borrow::Cow;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use audex_inference::features::{TextTokenizer, WHISPER_N_FRAMES, extract_whisper_log_mel};
use ort::environment::Environment;
use ort::ep::directml::PerformancePreference;
use ort::ep::{CPU, CUDA, DirectML, ExecutionProvider as OrtEp};
use ort::session::{Session, SessionInputValue};
use ort::value::{Outlet, TensorElementType, TensorRef, ValueType};
use serde::Serialize;
use windows::Win32::Foundation::FreeLibrary;
use windows::Win32::System::LibraryLoader::{
    DONT_RESOLVE_DLL_REFERENCES, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
};
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
use windows::Win32::System::Threading::GetCurrentProcess;
use windows::core::PCWSTR;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpKind {
    Cpu,
    DirectMlDefault,
    DirectMlHighPerf,
    Cuda,
}

impl EpKind {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "dml" | "directml" => Ok(Self::DirectMlDefault),
            "dml-hp" | "directml-hp" => Ok(Self::DirectMlHighPerf),
            "cuda" => Ok(Self::Cuda),
            other => Err(format!("unknown EP '{other}' (expected cpu|dml|dml-hp|cuda)")),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::DirectMlDefault => "DirectML(Default)",
            Self::DirectMlHighPerf => "DirectML(HighPerf)",
            Self::Cuda => "CUDA",
        }
    }
}

#[derive(Debug, Clone)]
enum TensorState {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I64 { shape: Vec<usize>, data: Vec<i64> },
}

impl TensorState {
    fn zeros_for_kv_cache_outlet(outlet: &Outlet) -> Option<Self> {
        let ValueType::Tensor { ty, shape, .. } = outlet.dtype() else {
            return None;
        };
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

    fn as_input_value(&self) -> Result<SessionInputValue<'_>, String> {
        match self {
            Self::F32 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(|e| format!("f32 tensor view: {e}"))
            }
            Self::I64 { shape, data } => {
                TensorRef::from_array_view((shape.as_slice(), data.as_slice()))
                    .map(Into::into)
                    .map_err(|e| format!("i64 tensor view: {e}"))
            }
        }
    }

    fn update_from_output(&mut self, output: &ort::value::DynValue) -> Result<(), String> {
        match self {
            Self::F32 { shape, data } => {
                let (out_shape, slice) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("extract f32 state: {e}"))?;
                shape.clear();
                shape.extend(out_shape.iter().map(|&d| usize::try_from(d).unwrap_or(0)));
                data.clear();
                data.extend_from_slice(slice);
            }
            Self::I64 { shape, data } => {
                let (out_shape, slice) = output
                    .try_extract_tensor::<i64>()
                    .map_err(|e| format!("extract i64 state: {e}"))?;
                shape.clear();
                shape.extend(out_shape.iter().map(|&d| usize::try_from(d).unwrap_or(0)));
                data.clear();
                data.extend_from_slice(slice);
            }
        }
        Ok(())
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::F32 { shape, .. } | Self::I64 { shape, .. } => shape,
        }
    }
}

#[derive(Debug, Clone)]
enum DecoderSlot {
    InputIds(String),
    EncoderHiddenStates(String),
    EncoderAttentionMask(String),
    UseCacheBranch(String),
    PastKv { name: String, kv_idx: usize },
}

#[derive(Debug, Clone)]
struct KvSpec {
    initial: TensorState,
    is_decoder_kv: bool,
    present_out_idx: Option<usize>,
}

#[derive(Debug, Serialize)]
struct ClipResult {
    clip: String,
    duration_s: f64,
    mel_ms: f64,
    enc_ms: f64,
    dec_ms: f64,
    total_ms: f64,
    rtf: f64,
    enc_shape: Vec<usize>,
    enc_has_non_finite: bool,
    enc_l2_norm: f64,
    enc_first4: Vec<f32>,
    dec_steps: usize,
    ms_per_token: f64,
    dec_has_non_finite: bool,
    detected_lang_token: Option<String>,
    nospeech_prob: Option<f32>,
    initial_dec_kv_shape: Vec<usize>,
    final_dec_kv_shape: Vec<usize>,
    tokens: Vec<i64>,
    text: String,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    ort_dll: String,
    enc_ep: String,
    dec_ep: String,
    auto_lang: bool,
    no_kv_cache: bool,
    repeat: usize,
    enc_load_ms: f64,
    dec_load_ms: f64,
    rss_mb_before_load: f64,
    rss_mb_after_load: f64,
    rss_mb_after_run: f64,
    private_mb_after_run: f64,
    clips: Vec<ClipResult>,
}

fn process_memory_mb() -> (f64, f64) {
    let mut counters = PROCESS_MEMORY_COUNTERS_EX::default();
    let cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: GetCurrentProcess returns a pseudo-handle valid for the current process,
    // and counters is properly sized and initialized.
    let ok = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&mut counters as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
            cb,
        )
    };
    if ok.is_ok() {
        let ws = counters.WorkingSetSize as f64 / (1024.0 * 1024.0);
        let priv_mb = counters.PrivateUsage as f64 / (1024.0 * 1024.0);
        (ws, priv_mb)
    } else {
        (0.0, 0.0)
    }
}

fn init_ort(ort_dll: &Path) -> Result<Environment, String> {
    if let Some(dir) = ort_dll.parent() {
        let dml = dir.join("DirectML.dll");
        if dml.is_file() {
            let _ = ort::util::preload_dylib(&dml);
        }
    }
    ort::init_from(ort_dll)
        .map_err(|e| format!("ort::init_from failed: {e}"))?
        .with_name("whisper-dml-probe")
        .build()
        .map_err(|e| format!("ort env build failed: {e}"))
}

fn build_ep_session(env: &Environment, model_path: &Path, ep: EpKind) -> Result<Session, String> {
    let mut builder = Session::builder(env).map_err(|e| format!("Session::builder: {e}"))?;
    builder = builder
        .with_inter_threads(1)
        .map_err(|e| format!("with_inter_threads: {e}"))?;

    match ep {
        EpKind::Cpu => {
            builder = builder
                .with_execution_providers([CPU::default().build()])
                .map_err(|e| format!("CPU EP: {e}"))?;
        }
        EpKind::DirectMlDefault => {
            builder = builder
                .with_parallel_execution(false)
                .map_err(|e| format!("parallel_execution(false): {e}"))?
                .with_memory_pattern(false)
                .map_err(|e| format!("memory_pattern(false): {e}"))?
                .with_execution_providers([DirectML::default().build().error_on_failure()])
                .map_err(|e| format!("DirectML(Default) EP: {e}"))?;
        }
        EpKind::DirectMlHighPerf => {
            builder = builder
                .with_parallel_execution(false)
                .map_err(|e| format!("parallel_execution(false): {e}"))?
                .with_memory_pattern(false)
                .map_err(|e| format!("memory_pattern(false): {e}"))?
                .with_execution_providers([DirectML::default()
                    .with_performance_preference(PerformancePreference::HighPerformance)
                    .build()
                    .error_on_failure()])
                .map_err(|e| format!("DirectML(HighPerf) EP: {e}"))?;
        }
        EpKind::Cuda => {
            builder = builder
                .with_execution_providers([CUDA::default().build().error_on_failure()])
                .map_err(|e| format!("CUDA EP: {e}"))?;
        }
    }

    builder
        .commit_from_file(model_path)
        .map_err(|e| format!("commit_from_file({}): {e}", model_path.display()))
}

fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("not a valid RIFF/WAVE file: {}", path.display()));
    }
    let mut pos = 12_usize;
    let mut audio_format = 1_u16;
    let mut channels = 1_u16;
    let mut sample_rate = 16_000_u32;
    let mut bits_per_sample = 16_u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = (pos + chunk_size).min(bytes.len());
        if chunk_id == b"fmt " && chunk_size >= 16 {
            audio_format = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..end]);
            break;
        }
        pos = end + (chunk_size % 2);
    }

    let raw = data_slice.ok_or_else(|| format!("missing data chunk in {}", path.display()))?;
    let mut mono = Vec::new();
    let ch = channels.max(1) as usize;
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                    sum += f32::from(s) / 32_768.0;
                }
                mono.push(sum / ch as f32);
            }
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap());
                    sum += s;
                }
                mono.push(sum / ch as f32);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV format={audio_format} bits={bits_per_sample} in {}",
                path.display()
            ));
        }
    }

    if sample_rate != 16_000 {
        // Simple linear resampler for spike test fixtures (if any WAV isn't 16 kHz)
        let ratio = 16_000.0 / f64::from(sample_rate);
        let out_len = ((mono.len() as f64) * ratio).round() as usize;
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src_pos = i as f64 / ratio;
            let idx = (src_pos.floor() as usize).min(mono.len().saturating_sub(1));
            let next = (idx + 1).min(mono.len().saturating_sub(1));
            let frac = (src_pos - idx as f64) as f32;
            resampled.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
        }
        return Ok(resampled);
    }

    Ok(mono)
}

fn argmax_f32(slice: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

fn softmax_prob(logits: &[f32], idx: usize) -> f32 {
    if idx >= logits.len() {
        return 0.0;
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut denom = 0.0_f64;
    for &v in logits {
        denom += f64::from((v - max_v).exp());
    }
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    (f64::from((logits[idx] - max_v).exp()) / denom) as f32
}

fn build_decoder_slots(decoder: &Session) -> (Vec<DecoderSlot>, Vec<KvSpec>) {
    let out_names: Vec<String> = decoder
        .outputs()
        .iter()
        .map(|o| o.name().to_owned())
        .collect();
    let mut slots = Vec::with_capacity(decoder.inputs().len());
    let mut kv_specs = Vec::new();
    for outlet in decoder.inputs() {
        let name = outlet.name();
        if name == "input_ids" {
            slots.push(DecoderSlot::InputIds(name.to_owned()));
        } else if name == "encoder_hidden_states" {
            slots.push(DecoderSlot::EncoderHiddenStates(name.to_owned()));
        } else if name == "encoder_attention_mask" {
            slots.push(DecoderSlot::EncoderAttentionMask(name.to_owned()));
        } else if name == "use_cache_branch" {
            slots.push(DecoderSlot::UseCacheBranch(name.to_owned()));
        } else if let Some(suffix) = name.strip_prefix("past_key_values.") {
            if let Some(initial) = TensorState::zeros_for_kv_cache_outlet(outlet) {
                let present_name = format!("present.{suffix}");
                let present_out_idx = out_names.iter().position(|n| n == &present_name);
                let kv_idx = kv_specs.len();
                kv_specs.push(KvSpec {
                    initial,
                    is_decoder_kv: suffix.contains(".decoder."),
                    present_out_idx,
                });
                slots.push(DecoderSlot::PastKv {
                    name: name.to_owned(),
                    kv_idx,
                });
            }
        }
    }
    (slots, kv_specs)
}

fn to_wide_null(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain(Some(0)).collect()
}

fn canonical_win_path(path: &Path) -> PathBuf {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    // Strip verbatim \\?\ prefix if present so LoadLibraryExW accepts it cleanly across all Win32 flags.
    let s = abs.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        abs
    }
}

fn probe_load_library_ex(path: &Path) -> Result<(), String> {
    let abs = canonical_win_path(path);
    let wide = to_wide_null(&abs);
    // SAFETY: wide is NUL-terminated UTF-16 pointing to an absolute path.
    // LOAD_WITH_ALTERED_SEARCH_PATH searches the DLL's directory first, then standard system & PATH dirs (including CUDA_PATH\bin).
    let res = unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) };
    match res {
        Ok(hmod) => {
            // SAFETY: hmod was just loaded by LoadLibraryExW.
            let _ = unsafe { FreeLibrary(hmod) };
            Ok(())
        }
        Err(err) => Err(format!("path='{}' err={err}", abs.display())),
    }
}

fn probe_load_library_search_dirs(path: &Path) -> Result<(), String> {
    let abs = canonical_win_path(path);
    let wide = to_wide_null(&abs);
    // SAFETY: wide is NUL-terminated UTF-16 pointing to an absolute path.
    let res = unsafe {
        LoadLibraryExW(
            PCWSTR(wide.as_ptr()),
            None,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    };
    match res {
        Ok(hmod) => {
            // SAFETY: hmod was just loaded by LoadLibraryExW.
            let _ = unsafe { FreeLibrary(hmod) };
            Ok(())
        }
        Err(err) => Err(format!("path='{}' err={err}", abs.display())),
    }
}

fn check_dll_in_search_dirs(dll_name: &str, ort_dir: &Path) -> Option<PathBuf> {
    let sibling = ort_dir.join(dll_name);
    if sibling.is_file() {
        return Some(sibling);
    }
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let p = PathBuf::from(cuda_path).join("bin").join(dll_name);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let p = dir.join(dll_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(sys_root) = env::var("SystemRoot") {
        let p = PathBuf::from(sys_root).join("System32").join(dll_name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn read_pe_imported_dlls(path: &Path) -> Result<Vec<String>, String> {
    use std::io::{Read, Seek, SeekFrom};

    let mut f = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let read_exact_at = |file: &mut fs::File, off: u64, buf: &mut [u8]| -> Result<(), String> {
        file.seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek {off}: {e}"))?;
        file.read_exact(buf)
            .map_err(|e| format!("read at {off}: {e}"))
    };

    let mut dos = [0_u8; 0x40];
    read_exact_at(&mut f, 0, &mut dos)?;
    if &dos[0..2] != b"MZ" {
        return Err("not a PE file".to_owned());
    }
    let pe_off = u64::from(u32::from_le_bytes(dos[0x3C..0x40].try_into().unwrap()));

    let mut coff = [0_u8; 24];
    read_exact_at(&mut f, pe_off, &mut coff)?;
    if &coff[0..4] != b"PE\0\0" {
        return Err("missing PE signature".to_owned());
    }
    let num_sections = usize::from(u16::from_le_bytes(coff[6..8].try_into().unwrap()));
    let opt_hdr_size = u64::from(u16::from_le_bytes(coff[20..22].try_into().unwrap()));
    let opt_off = pe_off + 24;

    let mut magic_buf = [0_u8; 2];
    read_exact_at(&mut f, opt_off, &mut magic_buf)?;
    let magic = u16::from_le_bytes(magic_buf);
    let import_rva_off = if magic == 0x20B { opt_off + 120 } else { opt_off + 104 };
    let mut rva_buf = [0_u8; 4];
    read_exact_at(&mut f, import_rva_off, &mut rva_buf)?;
    let import_rva = u32::from_le_bytes(rva_buf);
    if import_rva == 0 {
        return Ok(vec![]);
    }

    let sec_off = opt_off + opt_hdr_size;
    let mut sec_table = vec![0_u8; num_sections * 40];
    read_exact_at(&mut f, sec_off, &mut sec_table)?;
    let mut sections = Vec::with_capacity(num_sections);
    for s in 0..num_sections {
        let o = s * 40;
        let va = u32::from_le_bytes(sec_table[o + 12..o + 16].try_into().unwrap());
        let raw_sz = u32::from_le_bytes(sec_table[o + 16..o + 20].try_into().unwrap());
        let raw_ptr = u32::from_le_bytes(sec_table[o + 20..o + 24].try_into().unwrap());
        sections.push((va, raw_ptr, raw_sz));
    }
    let rva_to_off = |rva: u32| -> Option<u64> {
        for &(va, raw_ptr, raw_sz) in &sections {
            if rva >= va && rva < va.saturating_add(raw_sz) {
                return Some(u64::from(raw_ptr + (rva - va)));
            }
        }
        None
    };

    let mut out = Vec::new();
    let Some(mut desc_off) = rva_to_off(import_rva) else {
        return Ok(out);
    };
    let mut desc = [0_u8; 20];
    let mut name_buf = [0_u8; 256];
    for _ in 0..512 {
        if read_exact_at(&mut f, desc_off, &mut desc).is_err() {
            break;
        }
        let name_rva = u32::from_le_bytes(desc[12..16].try_into().unwrap());
        if name_rva == 0 {
            break;
        }
        if let Some(name_off) = rva_to_off(name_rva) {
            if f.seek(SeekFrom::Start(name_off)).is_ok() {
                let n = f.read(&mut name_buf).unwrap_or(0);
                let end = name_buf[..n].iter().position(|&b| b == 0).unwrap_or(n);
                if end > 0 {
                    out.push(String::from_utf8_lossy(&name_buf[..end]).into_owned());
                }
            }
        }
        desc_off += 20;
    }
    Ok(out)
}

fn preflight_cuda(ort_dll: &Path) -> Result<String, String> {
    // Stage 1: Check ORT's compiled-in provider list without triggering provider_bridge_ort.cc
    let compiled = CUDA::is_available().unwrap_or(false);
    if !compiled {
        return Err("Bundled ONNX Runtime build does not include CUDAExecutionProvider (DirectML/CPU build).".to_owned());
    }

    // Stage 2: Check sibling provider DLLs next to onnxruntime.dll
    let dir = ort_dll.parent().unwrap_or_else(|| Path::new("."));
    let shared_dll = dir.join("onnxruntime_providers_shared.dll");
    let cuda_dll = dir.join("onnxruntime_providers_cuda.dll");
    if !shared_dll.is_file() {
        return Err("Missing onnxruntime_providers_shared.dll alongside onnxruntime.dll.".to_owned());
    }
    if !cuda_dll.is_file() {
        return Err("Missing onnxruntime_providers_cuda.dll alongside onnxruntime.dll.".to_owned());
    }

    // Stage 3: Verify NVIDIA driver (nvcuda.dll) is present
    if check_dll_in_search_dirs("nvcuda.dll", dir).is_none() {
        return Err("NVIDIA display driver (nvcuda.dll) not found.".to_owned());
    }

    // Stage 4: Check PE imports of onnxruntime_providers_cuda.dll (CUDA/cuDNN version-agnostic!)
    if let Ok(imports) = read_pe_imported_dlls(&cuda_dll) {
        let mut missing = Vec::new();
        for dll in imports {
            let lower = dll.to_ascii_lowercase();
            let is_cuda_dep = lower.starts_with("cudart")
                || lower.starts_with("cublas")
                || lower.starts_with("cufft")
                || lower.starts_with("cudnn")
                || lower.starts_with("nvrtc");
            if is_cuda_dep && check_dll_in_search_dirs(&dll, dir).is_none() {
                missing.push(dll);
            }
        }
        if !missing.is_empty() {
            return Err(format!(
                "CUDA provider requires missing runtime libraries: {}",
                missing.join(", ")
            ));
        }
    }

    // Stage 5: Final OS loader verification (catches ABI/architecture/broken DLL issues)
    probe_load_library_ex(&cuda_dll)
        .map_err(|e| format!("Failed to load onnxruntime_providers_cuda.dll: {e}"))?;

    Ok("CUDA provider pre-flight passed".to_owned())
}

fn run_inspect(ort_dll: &Path, model_dir: &Path) -> Result<(), String> {
    let env = init_ort(ort_dll)?;
    println!("=== ORT DLL ===");
    println!("ort_dll: {}", ort_dll.display());
    println!("CPU::is_available():      {:?}", CPU::is_available());
    println!("DirectML::is_available(): {:?}", DirectML::is_available());
    println!("CUDA::is_available():     {:?}", CUDA::is_available());

    let dir = ort_dll.parent().unwrap_or_else(|| Path::new("."));
    let cuda_provider_dll = dir.join("onnxruntime_providers_cuda.dll");
    let shared_provider_dll = dir.join("onnxruntime_providers_shared.dll");
    let dml_dll = dir.join("DirectML.dll");
    println!("\n=== Sibling DLL Presence ===");
    println!("DirectML.dll:                   {}", dml_dll.is_file());
    println!("onnxruntime_providers_shared:   {}", shared_provider_dll.is_file());
    println!("onnxruntime_providers_cuda.dll: {}", cuda_provider_dll.is_file());

    if cuda_provider_dll.is_file() {
        let _ = DONT_RESOLVE_DLL_REFERENCES;
        println!(
            "LoadLibraryExW(LOAD_WITH_ALTERED_SEARCH_PATH): {:?}",
            probe_load_library_ex(&cuda_provider_dll)
        );
        println!(
            "LoadLibraryExW(DLL_LOAD_DIR|DEFAULT_DIRS):     {:?}",
            probe_load_library_search_dirs(&cuda_provider_dll)
        );
    }

    println!("\n=== Pre-Flight CUDA Check Result ===");
    println!("{:?}", preflight_cuda(ort_dll));

    println!("\n=== Raw CUDA Session Build Error Check ===");
    let enc_path = model_dir.join("encoder_model.onnx");
    let cuda_res = build_ep_session(&env, &enc_path, EpKind::Cuda);
    match cuda_res {
        Ok(_) => println!("CUDA session build: SUCCEEDED"),
        Err(e) => println!("CUDA session build FAILED:\n{e}"),
    }

    println!("\n=== Model IO Signatures (CPU Session) ===");
    let enc = build_ep_session(&env, &enc_path, EpKind::Cpu)?;
    println!("Encoder inputs:");
    for o in enc.inputs() {
        println!("  - {} : {:?}", o.name(), o.dtype());
    }
    println!("Encoder outputs:");
    for o in enc.outputs() {
        println!("  - {} : {:?}", o.name(), o.dtype());
    }

    let dec_path = model_dir.join("decoder_model_merged.onnx");
    let dec = build_ep_session(&env, &dec_path, EpKind::Cpu)?;
    println!("Decoder inputs ({}):", dec.inputs().len());
    for (i, o) in dec.inputs().iter().enumerate() {
        if i < 8 || i + 2 >= dec.inputs().len() {
            println!("  [{i}] {} : {:?}", o.name(), o.dtype());
        } else if i == 8 {
            println!("  ... ({} more past_key_values inputs) ...", dec.inputs().len() - 10);
        }
    }
    println!("Decoder outputs ({}):", dec.outputs().len());
    for (i, o) in dec.outputs().iter().enumerate() {
        if i < 6 || i + 2 >= dec.outputs().len() {
            println!("  [{i}] {} : {:?}", o.name(), o.dtype());
        } else if i == 6 {
            println!("  ... ({} more present outputs) ...", dec.outputs().len() - 8);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_clip(
    clip_name: &str,
    samples: &[f32],
    encoder: &mut Session,
    decoder: &mut Session,
    tokenizer: &TextTokenizer,
    slots: &[DecoderSlot],
    kv_specs: &[KvSpec],
    auto_lang: bool,
    no_kv_cache: bool,
) -> ClipResult {
    let duration_s = samples.len() as f64 / 16_000.0;
    let t_mel = Instant::now();
    let mel = extract_whisper_log_mel(samples, 80);
    let mel_ms = t_mel.elapsed().as_secs_f64() * 1000.0;

    let t_enc = Instant::now();
    let enc_res = (|| -> Result<(Vec<usize>, Vec<f32>), String> {
        let tensor = TensorRef::from_array_view(([1_usize, 80, WHISPER_N_FRAMES], &mel[..]))
            .map_err(|e| format!("encoder tensor: {e}"))?;
        let enc_in = encoder.inputs().first().map_or("input_features", Outlet::name).to_owned();
        let outputs = encoder
            .run(ort::inputs![enc_in.as_str() => tensor])
            .map_err(|e| format!("encoder.run: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("encoder extract: {e}"))?;
        let dims = shape.iter().map(|&d| usize::try_from(d).unwrap_or(1)).collect();
        Ok((dims, data.to_vec()))
    })();
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let (enc_shape, enc_hidden) = match enc_res {
        Ok(v) => v,
        Err(err) => {
            return ClipResult {
                clip: clip_name.to_owned(),
                duration_s,
                mel_ms,
                enc_ms,
                dec_ms: 0.0,
                total_ms: mel_ms + enc_ms,
                rtf: (mel_ms + enc_ms) / 1000.0 / duration_s.max(0.001),
                enc_shape: vec![],
                enc_has_non_finite: false,
                enc_l2_norm: 0.0,
                enc_first4: vec![],
                dec_steps: 0,
                ms_per_token: 0.0,
                dec_has_non_finite: false,
                detected_lang_token: None,
                nospeech_prob: None,
                initial_dec_kv_shape: vec![],
                final_dec_kv_shape: vec![],
                tokens: vec![],
                text: String::new(),
                error: Some(err),
            };
        }
    };

    let enc_has_non_finite = enc_hidden.iter().any(|v| !v.is_finite());
    let enc_l2_norm = enc_hidden.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    let enc_first4 = enc_hidden.iter().take(4).copied().collect();

    let sot = tokenizer.token_id("<|startoftranscript|>").unwrap_or(50_258);
    let eos = tokenizer.token_id("<|endoftext|>").unwrap_or(50_257);
    let transcribe = tokenizer.token_id("<|transcribe|>").unwrap_or(50_359);
    let notimestamps = tokenizer.token_id("<|notimestamps|>").unwrap_or(50_363);
    let nospeech_id = tokenizer.token_id("<|nospeech|>").unwrap_or(50_362);
    let en_id = tokenizer.token_id("<|en|>").unwrap_or(50_259);
    let lang_start = 50_259_usize;
    let lang_end = 50_358_usize; // exclusive upper bound (<|translate|>=50358)

    let mut kv_cache: Vec<TensorState> = kv_specs.iter().map(|s| s.initial.clone()).collect();
    let initial_dec_kv_shape = kv_specs
        .iter()
        .find(|s| s.is_decoder_kv)
        .map(|s| s.initial.shape().to_vec())
        .unwrap_or_default();

    let enc_frames = enc_shape.get(1).copied().unwrap_or(1).max(1);
    let enc_attn_mask = vec![1_i64; enc_frames];

    let t_dec = Instant::now();
    let mut dec_steps = 0_usize;
    let mut dec_has_non_finite = false;
    let mut detected_lang_token = None;
    let mut nospeech_prob = None;
    let mut generated: Vec<i64> = Vec::new();
    let mut dec_error: Option<String> = None;

    let run_dec_step = |decoder: &mut Session,
                        kv_cache: &mut [TensorState],
                        step_tokens: &[i64],
                        use_cache: bool|
     -> Result<Vec<f32>, String> {
        let use_cache_arr = [use_cache];
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(slots.len());
        for slot in slots {
            match slot {
                DecoderSlot::InputIds(name) => {
                    inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize, step_tokens.len()], step_tokens))
                            .map_err(|e| format!("input_ids: {e}"))?
                            .into(),
                    ));
                }
                DecoderSlot::EncoderHiddenStates(name) => {
                    inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view((enc_shape.as_slice(), enc_hidden.as_slice()))
                            .map_err(|e| format!("encoder_hidden_states: {e}"))?
                            .into(),
                    ));
                }
                DecoderSlot::EncoderAttentionMask(name) => {
                    inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize, enc_attn_mask.len()], enc_attn_mask.as_slice()))
                            .map_err(|e| format!("encoder_attention_mask: {e}"))?
                            .into(),
                    ));
                }
                DecoderSlot::UseCacheBranch(name) => {
                    inputs.push((
                        Cow::Borrowed(name.as_str()),
                        TensorRef::from_array_view(([1_usize], &use_cache_arr[..]))
                            .map_err(|e| format!("use_cache_branch: {e}"))?
                            .into(),
                    ));
                }
                DecoderSlot::PastKv { name, kv_idx } => {
                    inputs.push((
                        Cow::Borrowed(name.as_str()),
                        kv_cache[*kv_idx].as_input_value()?,
                    ));
                }
            }
        }
        let outputs = decoder
            .run(inputs)
            .map_err(|e| format!("decoder.run(use_cache={use_cache}): {e}"))?;
        let (logits_shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("decoder logits: {e}"))?;
        let vocab = usize::try_from(*logits_shape.last().unwrap_or(&0)).unwrap_or(0);
        if vocab == 0 || logits.len() < vocab {
            return Err("empty logits".to_owned());
        }
        let last_logits = logits[logits.len() - vocab..].to_vec();
        if !no_kv_cache {
            for (spec, cached) in kv_specs.iter().zip(kv_cache.iter_mut()) {
                if let Some(out_idx) = spec.present_out_idx {
                    if !use_cache || spec.is_decoder_kv {
                        cached.update_from_output(&outputs[out_idx])?;
                    }
                }
            }
        }
        Ok(last_logits)
    };

    let mut prompt = if auto_lang {
        // Step 0: feed [<|startoftranscript|>] to predict language token & <|nospeech|> prob
        let lang_step = run_dec_step(decoder, &mut kv_cache, &[sot], false);
        dec_steps += 1;
        match lang_step {
            Ok(logits) => {
                if logits.iter().any(|v| !v.is_finite()) {
                    dec_has_non_finite = true;
                }
                nospeech_prob = Some(softmax_prob(&logits, nospeech_id as usize));
                let lang_slice = &logits[lang_start..lang_end.min(logits.len())];
                let lang_id = (lang_start + argmax_f32(lang_slice)) as i64;
                detected_lang_token = Some(format!("id={lang_id}"));
                if no_kv_cache {
                    vec![sot, lang_id, transcribe, notimestamps]
                } else {
                    vec![lang_id, transcribe, notimestamps]
                }
            }
            Err(e) => {
                dec_error = Some(e);
                vec![]
            }
        }
    } else {
        vec![sot, en_id, transcribe, notimestamps]
    };

    if dec_error.is_none() {
        let mut full_seq = if auto_lang && no_kv_cache {
            prompt.clone()
        } else {
            prompt.clone()
        };
        let mut step_tokens = std::mem::take(&mut prompt);
        let max_tokens = 224_usize;

        for step in 0..max_tokens {
            let use_cache = if no_kv_cache {
                false
            } else if auto_lang {
                true // Step 0 already populated KV cache for <|startoftranscript|>
            } else {
                step > 0
            };
            let feed: &[i64] = if no_kv_cache { &full_seq } else { &step_tokens };
            match run_dec_step(decoder, &mut kv_cache, feed, use_cache) {
                Ok(logits) => {
                    dec_steps += 1;
                    if logits.iter().any(|v| !v.is_finite()) {
                        dec_has_non_finite = true;
                    }
                    let next_token = argmax_f32(&logits) as i64;
                    if next_token == eos {
                        break;
                    }
                    generated.push(next_token);
                    if no_kv_cache {
                        full_seq.push(next_token);
                    } else {
                        step_tokens.clear();
                        step_tokens.push(next_token);
                    }
                }
                Err(e) => {
                    dec_error = Some(format!("step {step}: {e}"));
                    break;
                }
            }
        }
    }

    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let total_ms = mel_ms + enc_ms + dec_ms;
    let final_dec_kv_shape = kv_specs
        .iter()
        .enumerate()
        .find(|(_, s)| s.is_decoder_kv)
        .map(|(idx, _)| kv_cache[idx].shape().to_vec())
        .unwrap_or_default();
    let text = tokenizer.decode_ids(&generated);

    ClipResult {
        clip: clip_name.to_owned(),
        duration_s,
        mel_ms,
        enc_ms,
        dec_ms,
        total_ms,
        rtf: (total_ms / 1000.0) / duration_s.max(0.001),
        enc_shape,
        enc_has_non_finite,
        enc_l2_norm,
        enc_first4,
        dec_steps,
        ms_per_token: if dec_steps > 0 {
            dec_ms / dec_steps as f64
        } else {
            0.0
        },
        dec_has_non_finite,
        detected_lang_token,
        nospeech_prob,
        initial_dec_kv_shape,
        final_dec_kv_shape,
        tokens: generated,
        text,
        error: dec_error,
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut mode = "bench".to_owned();
    let mut ort_dll = PathBuf::from("target/ort-runtime/onnxruntime.dll");
    let mut model_dir = PathBuf::from(
        env::var("LOCALAPPDATA").unwrap_or_default(),
    )
    .join("Audex")
    .join("models")
    .join("whisper-base-fp32-gpu");
    let mut audio_dir = PathBuf::from("spike/audio_cache");
    let mut enc_ep = EpKind::Cpu;
    let mut dec_ep = EpKind::Cpu;
    let mut auto_lang = false;
    let mut no_kv_cache = false;
    let mut repeat = 1_usize;
    let mut hold_ms = 0_u64;
    let mut clip_filter: Option<String> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).cloned().ok_or("missing --mode value")?;
            }
            "--ort-dll" => {
                i += 1;
                ort_dll = PathBuf::from(args.get(i).ok_or("missing --ort-dll value")?);
            }
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(args.get(i).ok_or("missing --model-dir value")?);
            }
            "--audio-dir" => {
                i += 1;
                audio_dir = PathBuf::from(args.get(i).ok_or("missing --audio-dir value")?);
            }
            "--enc-ep" => {
                i += 1;
                enc_ep = EpKind::parse(args.get(i).ok_or("missing --enc-ep value")?)?;
            }
            "--dec-ep" => {
                i += 1;
                dec_ep = EpKind::parse(args.get(i).ok_or("missing --dec-ep value")?)?;
            }
            "--auto-lang" => {
                auto_lang = true;
            }
            "--no-kv-cache" => {
                no_kv_cache = true;
            }
            "--repeat" => {
                i += 1;
                repeat = args
                    .get(i)
                    .ok_or("missing --repeat value")?
                    .parse()
                    .map_err(|_| "invalid --repeat")?;
            }
            "--hold-ms" => {
                i += 1;
                hold_ms = args
                    .get(i)
                    .ok_or("missing --hold-ms value")?
                    .parse()
                    .map_err(|_| "invalid --hold-ms")?;
            }
            "--clip" => {
                i += 1;
                clip_filter = Some(args.get(i).cloned().ok_or("missing --clip value")?);
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(args.get(i).ok_or("missing --json-out value")?));
            }
            other => return Err(format!("unknown arg: {other}")),
        }
        i += 1;
    }

    if mode == "inspect" {
        return run_inspect(&ort_dll, &model_dir);
    }

    let (rss_before, _) = process_memory_mb();
    let env = init_ort(&ort_dll)?;
    let tokenizer = TextTokenizer::from_hf_tokenizer_json(&model_dir.join("tokenizer.json"))
        .map_err(|e| format!("tokenizer: {e}"))?;

    let t_enc_load = Instant::now();
    let mut encoder = build_ep_session(&env, &model_dir.join("encoder_model.onnx"), enc_ep)?;
    let enc_load_ms = t_enc_load.elapsed().as_secs_f64() * 1000.0;

    let t_dec_load = Instant::now();
    let mut decoder = build_ep_session(&env, &model_dir.join("decoder_model_merged.onnx"), dec_ep)?;
    let dec_load_ms = t_dec_load.elapsed().as_secs_f64() * 1000.0;
    let (rss_after_load, _) = process_memory_mb();

    let (slots, kv_specs) = build_decoder_slots(&decoder);

    let mut wav_files: Vec<PathBuf> = fs::read_dir(&audio_dir)
        .map_err(|e| format!("read_dir {}: {e}", audio_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("wav"))
        .collect();
    wav_files.sort();

    let mut loaded_clips: Vec<(String, Vec<f32>)> = Vec::new();
    for wav in &wav_files {
        let name = wav
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("clip.wav")
            .to_owned();
        if let Some(ref filter) = clip_filter {
            if !name.contains(filter.as_str()) {
                continue;
            }
        }
        let samples = read_wav_16k_mono(wav)?;
        loaded_clips.push((name, samples));
    }
    // Also add 2.0s synthetic silence unless filtering to a specific WAV.
    if clip_filter.is_none() {
        loaded_clips.push(("synthetic_silence_2s".to_owned(), vec![0.0_f32; 32_000]));
    }

    let mut results = Vec::new();
    for r in 0..repeat {
        for (name, samples) in &loaded_clips {
            let label = if repeat > 1 {
                format!("{name}#r{}", r + 1)
            } else {
                name.clone()
            };
            let res = run_whisper_clip(
                &label,
                samples,
                &mut encoder,
                &mut decoder,
                &tokenizer,
                &slots,
                &kv_specs,
                auto_lang,
                no_kv_cache,
            );
            results.push(res);
        }
    }

    let (rss_after_run, priv_after_run) = process_memory_mb();
    let report = BenchReport {
        ort_dll: ort_dll.display().to_string(),
        enc_ep: enc_ep.label().to_owned(),
        dec_ep: dec_ep.label().to_owned(),
        auto_lang,
        no_kv_cache,
        repeat,
        enc_load_ms,
        dec_load_ms,
        rss_mb_before_load: rss_before,
        rss_mb_after_load: rss_after_load,
        rss_mb_after_run: rss_after_run,
        private_mb_after_run: priv_after_run,
        clips: results,
    };

    let pretty = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    if let Some(out) = json_out {
        fs::write(&out, &pretty).map_err(|e| format!("write {}: {e}", out.display()))?;
    }
    println!("{pretty}");

    if hold_ms > 0 {
        eprintln!("READY_FOR_VRAM_SAMPLE (holding {hold_ms} ms)");
        thread::sleep(Duration::from_millis(hold_ms));
    }

    Ok(())
}
