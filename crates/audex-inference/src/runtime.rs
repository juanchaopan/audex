//! Dynamic ONNX Runtime (`ort`) loader, cached 5-step CUDA pre-flight check, and
//! per-profile execution provider (EP) router.
//!
//! Enforces the Spike #3 / Spike #21 / `.docs/design/rules.md` Section 4 execution provider policy:
//! - All worker sessions disable ONNX Runtime threadpool spin-waiting
//!   (`session.intra_op.allow_spinning = "0"`, `session.inter_op.allow_spinning = "0"`) and bound
//!   their intra-op thread count (`1..=MAX_WORKER_INTRA_THREADS`, capped to
//!   `MAX_GPU_HOST_INTRA_THREADS` for GPU host pools) with `inter_threads = 1`.
//! - `silero-vad-v6.3`: always CPU with 1 intra/inter thread, sequential execution, and spin-wait
//!   disabled.
//! - Dynamic INT8 ASR profiles and `remote-diarization-pack`: always CPU (`0 MB` VRAM).
//! - `parakeet-tdt-0.6b-v2-int8`, `parakeet-tdt-0.6b-v3-int8`, and `canary-1b-v2-int8`: CPU in
//!   `Auto` mode; honor explicit `CUDA` or `DirectML` override with automatic CPU fallback.
//! - `overlap-convtasnet`: `DirectML (HighPerformance)` (or opt-in `CUDA` if requested) with CPU
//!   fallback.
//! - FP32 Whisper GPU profiles (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, and
//!   `whisper-large-v3-fp32-gpu`): Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder on
//!   bundled `onnxruntime-directml`, full `CUDA` Encoder + Decoder when the cached 5-step CUDA
//!   pre-flight passes, or `CPU` fallback (never routes `decoder_model_merged.onnx` to `DirectML`).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use audex_core::catalog::{
    DEFAULT_ASR_PROFILE_ID, ExecutionProvider, OVERLAP_SEPARATION_PROFILE_ID,
    REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID,
};
use audex_core::pipeline::{is_ort_cpp_diagnostic_noise, strip_onnxruntime_error_tags};
use audex_core::ports::PortError;
use ort::environment::Environment;
use ort::ep::directml::PerformancePreference;
use ort::ep::{CPU, CUDA, DirectML, ExecutionProvider as _};
use ort::session::Session;
use thiserror::Error;
use tracing::{debug, info, warn};

/// Primary environment variable overriding the `onnxruntime.dll` file or directory path.
pub const ENV_AUDEX_ORT_DYLIB_PATH: &str = "AUDEX_ORT_DYLIB_PATH";

/// Standard `ort` environment variable overriding the `onnxruntime.dll` path.
pub const ENV_ORT_DYLIB_PATH: &str = "ORT_DYLIB_PATH";

/// Maximum intra-op worker threads assigned to CPU ASR and diarization sessions.
pub const MAX_WORKER_INTRA_THREADS: usize = 4;

/// Maximum host CPU intra-op threads assigned to GPU (`DirectML` / `CUDA`) sessions.
pub const MAX_GPU_HOST_INTRA_THREADS: usize = 2;

/// Pinned catalog ID for NVIDIA Parakeet-TDT 0.6B v2 (English, INT8).
pub const PARAKEET_TDT_V2_PROFILE_ID: &str = "parakeet-tdt-0.6b-v2-int8";

/// Pinned catalog ID for NVIDIA Parakeet-TDT 0.6B v3 (Multilingual EU+EN, INT8).
pub const PARAKEET_TDT_V3_PROFILE_ID: &str = "parakeet-tdt-0.6b-v3-int8";

/// Pinned catalog ID for NVIDIA Canary 1B v2 (English + EU, INT8).
pub const CANARY_1B_V2_PROFILE_ID: &str = "canary-1b-v2-int8";

/// Pinned catalog ID for Whisper Base FP32 GPU (99 languages).
pub const WHISPER_FP32_PROFILE_ID: &str = "whisper-base-fp32-gpu";

/// Pinned catalog ID for Distil-Whisper Large v3.5 FP32 GPU (English).
pub const DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID: &str = "distil-whisper-large-v3.5-fp32-gpu";

/// Pinned catalog ID for Whisper Large v3 FP32 GPU (100 languages).
pub const WHISPER_LARGE_V3_FP32_PROFILE_ID: &str = "whisper-large-v3-fp32-gpu";

const ORT_DLL_NAME: &str = "onnxruntime.dll";
const DIRECTML_DLL_NAME: &str = "DirectML.dll";
const ORT_PROVIDERS_SHARED_DLL_NAME: &str = "onnxruntime_providers_shared.dll";
const ORT_PROVIDERS_CUDA_DLL_NAME: &str = "onnxruntime_providers_cuda.dll";
const NVCUDA_DLL_NAME: &str = "nvcuda.dll";
const CUDA_IMPORT_PREFIXES: [&str; 5] = ["cudart", "cublas", "cufft", "cudnn", "nvrtc"];
const MAX_PE_SECTIONS: usize = 256;
const MAX_PE_IMPORT_DESCRIPTORS: usize = 512;
const MAX_ORT_ERROR_SUMMARY_CHARS: usize = 100;

/// Errors produced by local ONNX Runtime initialization, DSP, VAD, diarization, ASR,
/// or the `--inference-worker` stdio server loop.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// `onnxruntime.dll` could not be located in any configured search location.
    #[error(
        "ONNX Runtime library ({ORT_DLL_NAME}) was not found. Place {ORT_DLL_NAME} next to audex.exe or set {ENV_AUDEX_ORT_DYLIB_PATH}. Searched: {searched_summary}"
    )]
    OrtRuntimeMissing {
        searched: Vec<PathBuf>,
        searched_summary: String,
    },
    /// Failed to dynamically load or initialize the ONNX Runtime environment.
    #[error("Failed to initialize ONNX Runtime from '{}': {reason}", path.display())]
    OrtInit { path: PathBuf, reason: String },
    /// Failed to create an ONNX Runtime session for a model file.
    #[error(
        "Failed to load ONNX model '{}' on {}: {reason}",
        model_path.display(),
        ep.display_name()
    )]
    SessionBuild {
        model_path: PathBuf,
        ep: ExecutionProvider,
        reason: String,
    },
    /// Failed while executing an ONNX Runtime session or extracting its outputs.
    #[error("Inference failed during {stage}: {reason}")]
    SessionRun { stage: &'static str, reason: String },
    /// Expected model artifact file was not found on disk.
    #[error("Required model file not found: '{}'.", path.display())]
    ModelFileMissing { path: PathBuf },
    /// Installed model file failed SHA-256 or manifest integrity verification before loading.
    #[error("Model integrity check failed at '{}': {reason}", path.display())]
    IntegrityCheck { path: PathBuf, reason: String },
    /// Requested catalog profile identifier is unknown or unsupported for ASR.
    #[error("Unknown or unsupported model profile '{profile_id}'.")]
    UnknownProfile { profile_id: String },
    /// Caller provided invalid audio, shape, or configuration input.
    #[error("Invalid inference input: {reason}")]
    InvalidInput { reason: String },
    /// Failed to load or parse a model tokenizer file.
    #[error("Failed to load tokenizer '{}': {reason}", path.display())]
    Tokenizer { path: PathBuf, reason: String },
    /// Underlying worker stdio IPC framing or serialization error.
    #[error("Worker IPC error: {0}")]
    Ipc(#[from] crate::ipc::IpcError),
    /// Filesystem I/O failure while reading local model metadata or tokenizer files.
    #[error("Model I/O error at '{}': {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl From<InferenceError> for PortError {
    fn from(value: InferenceError) -> Self {
        Self::Inference(value.to_string())
    }
}

/// Builds a concise closure converting an [`ort::Error`] into [`InferenceError::SessionRun`].
pub(crate) fn session_run_err(stage: &'static str) -> impl FnOnce(ort::Error) -> InferenceError {
    move |err| InferenceError::SessionRun {
        stage,
        reason: err.to_string(),
    }
}

/// Computes a bounded intra-op thread count for CPU ASR and diarization worker sessions:
/// `(available_parallelism / 2)` clamped to `1..=MAX_WORKER_INTRA_THREADS`.
pub const fn resolve_worker_intra_threads(available_parallelism: usize) -> usize {
    let half = available_parallelism / 2;
    if half < 1 {
        1
    } else if half > MAX_WORKER_INTRA_THREADS {
        MAX_WORKER_INTRA_THREADS
    } else {
        half
    }
}

fn default_worker_intra_threads() -> usize {
    let parallelism = std::thread::available_parallelism().map_or(2, std::num::NonZeroUsize::get);
    resolve_worker_intra_threads(parallelism)
}

/// Concrete ONNX Runtime session configuration resolved for a catalog profile and EP preference.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEpPlan {
    /// Catalog profile ID this plan applies to.
    pub profile_id: String,
    /// Primary execution provider to attempt first (never `Auto`).
    pub primary_ep: ExecutionProvider,
    /// Whether recoverable GPU initialization failures should automatically retry on CPU.
    pub fallback_to_cpu: bool,
    /// Bounded intra-op thread count (`1..=MAX_WORKER_INTRA_THREADS`, `Some(1)` for Silero VAD
    /// and lightweight per-token auxiliary sessions).
    pub intra_threads: Option<usize>,
    /// Inter-op thread count (`Some(1)` for all worker sessions).
    pub inter_threads: Option<usize>,
    /// When `true` (all worker sessions), sets `session.intra_op.allow_spinning = "0"` and
    /// `session.inter_op.allow_spinning = "0"` so idle worker pools never burn CPU spin-waiting.
    pub disable_spinning: bool,
    /// Disables memory pattern optimization (required for `DirectML`).
    pub disable_mem_pattern: bool,
    /// Forces sequential execution mode (required for `DirectML` and single-thread VAD).
    pub sequential_execution: bool,
}

impl ResolvedEpPlan {
    /// Overrides `intra_threads`, clamped to `1..=MAX_WORKER_INTRA_THREADS`.
    #[must_use]
    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = Some(threads.clamp(1, MAX_WORKER_INTRA_THREADS));
        self
    }

    pub(crate) fn cpu_default(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_owned(),
            primary_ep: ExecutionProvider::Cpu,
            fallback_to_cpu: false,
            intra_threads: Some(default_worker_intra_threads()),
            inter_threads: Some(1),
            disable_spinning: true,
            disable_mem_pattern: false,
            sequential_execution: false,
        }
    }

    fn cpu_silero_vad() -> Self {
        Self {
            profile_id: SILERO_VAD_PROFILE_ID.to_owned(),
            primary_ep: ExecutionProvider::Cpu,
            fallback_to_cpu: false,
            intra_threads: Some(1),
            inter_threads: Some(1),
            disable_spinning: true,
            disable_mem_pattern: false,
            sequential_execution: true,
        }
    }

    fn cuda_with_cpu_fallback(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_owned(),
            primary_ep: ExecutionProvider::Cuda,
            fallback_to_cpu: true,
            intra_threads: Some(default_worker_intra_threads()),
            inter_threads: Some(1),
            disable_spinning: true,
            disable_mem_pattern: false,
            sequential_execution: false,
        }
    }

    fn directml_with_cpu_fallback(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_owned(),
            primary_ep: ExecutionProvider::DirectMl,
            fallback_to_cpu: true,
            intra_threads: Some(default_worker_intra_threads()),
            inter_threads: Some(1),
            disable_spinning: true,
            disable_mem_pattern: true,
            sequential_execution: true,
        }
    }
}

/// Result of creating an ONNX Runtime [`Session`], including any GPU->CPU fallback explanation.
#[derive(Debug)]
pub struct SessionBuildResult {
    /// Initialized ONNX Runtime session.
    pub session: Session,
    /// Execution provider actually bound to `session`.
    pub active_ep: ExecutionProvider,
    /// Human-readable English explanation when GPU initialization failed and fell back to CPU.
    pub fallback_reason: Option<String>,
}

/// Resolved per-session execution provider plan for FP32 Whisper GPU profiles
/// (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, and
/// `whisper-large-v3-fp32-gpu`: `encoder_model.onnx` and `decoder_model_merged.onnx`) per
/// Spike #21 and `.docs/design/rules.md` Section 4.
///
/// Invariant: `decoder.primary_ep` is never [`ExecutionProvider::DirectMl`], because `DirectML`
/// corrupts the merged KV-cache `If` subgraph in `decoder_model_merged.onnx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhisperFp32EpPlan {
    /// Execution provider plan for `encoder_model.onnx`.
    pub encoder: ResolvedEpPlan,
    /// Optional secondary GPU fallback for `encoder_model.onnx` when `encoder.primary_ep` is
    /// `CUDA` and unexpectedly fails at runtime while `DirectML` is available.
    pub encoder_secondary_ep: Option<ExecutionProvider>,
    /// Execution provider plan for `decoder_model_merged.onnx` (`CUDA` or `CPU` only).
    pub decoder: ResolvedEpPlan,
    /// Concise English notice emitted when the user explicitly requested `CUDA` and pre-flight
    /// failed before session creation. Always `None` for `Auto`, `DirectML`, and `CPU`.
    pub preflight_notice: Option<String>,
}

impl WhisperFp32EpPlan {
    fn cuda(profile_id: &str, directml_available: bool) -> Self {
        Self {
            encoder: ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
            encoder_secondary_ep: directml_available.then_some(ExecutionProvider::DirectMl),
            decoder: ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
            preflight_notice: None,
        }
    }

    fn hybrid_directml(profile_id: &str, preflight_notice: Option<String>) -> Self {
        Self {
            encoder: ResolvedEpPlan::directml_with_cpu_fallback(profile_id),
            encoder_secondary_ep: None,
            // Never route Whisper's merged KV-cache decoder to DirectML.
            decoder: ResolvedEpPlan::cpu_default(profile_id),
            preflight_notice,
        }
    }

    fn cpu(profile_id: &str, preflight_notice: Option<String>) -> Self {
        Self {
            encoder: ResolvedEpPlan::cpu_default(profile_id),
            encoder_secondary_ep: None,
            decoder: ResolvedEpPlan::cpu_default(profile_id),
            preflight_notice,
        }
    }
}

/// Resolves the per-profile ONNX Runtime execution provider and session options per
/// `.docs/design/rules.md` Section 4.
pub fn resolve_execution_provider(
    profile_id: &str,
    requested: ExecutionProvider,
) -> ResolvedEpPlan {
    match profile_id {
        SILERO_VAD_PROFILE_ID => ResolvedEpPlan::cpu_silero_vad(),
        DEFAULT_ASR_PROFILE_ID
        | "streaming-en"
        | "sense-voice-cjk-en"
        | "moonshine-base-en"
        | "whisper-base-int8"
        | REMOTE_DIARIZATION_PROFILE_ID => ResolvedEpPlan::cpu_default(profile_id),
        PARAKEET_TDT_V2_PROFILE_ID | PARAKEET_TDT_V3_PROFILE_ID | CANARY_1B_V2_PROFILE_ID => {
            match requested {
                ExecutionProvider::Auto | ExecutionProvider::Cpu => {
                    ResolvedEpPlan::cpu_default(profile_id)
                }
                ExecutionProvider::Cuda => ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
                ExecutionProvider::DirectMl => {
                    ResolvedEpPlan::directml_with_cpu_fallback(profile_id)
                }
            }
        }
        OVERLAP_SEPARATION_PROFILE_ID
        | WHISPER_FP32_PROFILE_ID
        | DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID
        | WHISPER_LARGE_V3_FP32_PROFILE_ID => match requested {
            ExecutionProvider::Auto | ExecutionProvider::DirectMl => {
                ResolvedEpPlan::directml_with_cpu_fallback(profile_id)
            }
            ExecutionProvider::Cuda => ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
            ExecutionProvider::Cpu => ResolvedEpPlan::cpu_default(profile_id),
        },
        _ => ResolvedEpPlan::cpu_default(profile_id),
    }
}

/// Pure, deterministic execution provider router for any FP32 Whisper GPU profile
/// (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, or
/// `whisper-large-v3-fp32-gpu`) implementing the Spike #21 / `.docs/design/rules.md` Section 4
/// matrix.
///
/// Invariant: `decoder.primary_ep` is never [`ExecutionProvider::DirectMl`].
pub fn resolve_whisper_fp32_ep_plan_for_profile(
    profile_id: &str,
    requested: ExecutionProvider,
    cuda_preflight: Result<(), &str>,
    directml_available: bool,
) -> WhisperFp32EpPlan {
    match requested {
        ExecutionProvider::Auto | ExecutionProvider::Cuda => match cuda_preflight {
            Ok(()) => WhisperFp32EpPlan::cuda(profile_id, directml_available),
            Err(reason) => {
                let explicit_cuda = requested == ExecutionProvider::Cuda;
                if directml_available {
                    // Silent best-provider selection on Auto; concise notice on explicit CUDA.
                    let notice = explicit_cuda.then(|| {
                        let clean = sanitize_ort_error_summary(reason);
                        format!("{clean}; continuing with DirectML Encoder + CPU Decoder.")
                    });
                    WhisperFp32EpPlan::hybrid_directml(profile_id, notice)
                } else {
                    let notice = explicit_cuda.then(|| {
                        let clean = sanitize_ort_error_summary(reason);
                        format!("{clean}; continuing on CPU.")
                    });
                    WhisperFp32EpPlan::cpu(profile_id, notice)
                }
            }
        },
        ExecutionProvider::DirectMl => WhisperFp32EpPlan::hybrid_directml(profile_id, None),
        ExecutionProvider::Cpu => WhisperFp32EpPlan::cpu(profile_id, None),
    }
}

/// Pure, deterministic execution provider router for `whisper-base-fp32-gpu` implementing the
/// Spike #21 / `.docs/design/rules.md` Section 4 matrix.
pub fn resolve_whisper_fp32_ep_plan(
    requested: ExecutionProvider,
    cuda_preflight: Result<(), &str>,
    directml_available: bool,
) -> WhisperFp32EpPlan {
    resolve_whisper_fp32_ep_plan_for_profile(
        WHISPER_FP32_PROFILE_ID,
        requested,
        cuda_preflight,
        directml_available,
    )
}

/// Returns whether the `DirectML` execution provider is available in the initialized ONNX Runtime.
pub(crate) fn is_directml_available() -> Result<bool, InferenceError> {
    let _rt = ensure_ort_runtime(&[])?;
    Ok(DirectML::is_available().unwrap_or(false))
}

/// Resolves the live [`WhisperFp32EpPlan`] for `profile_id` using the cached 5-step CUDA
/// pre-flight check and `DirectML::is_available()`.
pub fn resolve_whisper_fp32_ep_plan_live_for_profile(
    profile_id: &str,
    requested: ExecutionProvider,
) -> Result<WhisperFp32EpPlan, InferenceError> {
    let rt = ensure_ort_runtime(&[])?;
    let cuda_preflight = cuda_preflight_for_runtime(rt);
    let directml_available = DirectML::is_available().unwrap_or(false);
    Ok(resolve_whisper_fp32_ep_plan_for_profile(
        profile_id,
        requested,
        cuda_preflight
            .as_ref()
            .map(|&()| ())
            .map_err(String::as_str),
        directml_available,
    ))
}

/// Resolves the live [`WhisperFp32EpPlan`] for `whisper-base-fp32-gpu` using the cached 5-step
/// CUDA pre-flight check and `DirectML::is_available()`.
pub fn resolve_whisper_fp32_ep_plan_live(
    requested: ExecutionProvider,
) -> Result<WhisperFp32EpPlan, InferenceError> {
    resolve_whisper_fp32_ep_plan_live_for_profile(WHISPER_FP32_PROFILE_ID, requested)
}

struct InitializedOrtRuntime {
    env: Environment,
    dll_path: PathBuf,
}

static ORT_RUNTIME: OnceLock<InitializedOrtRuntime> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());
static CUDA_PREFLIGHT: OnceLock<Result<(), String>> = OnceLock::new();

fn ensure_ort_runtime(
    dll_search_dirs: &[PathBuf],
) -> Result<&'static InitializedOrtRuntime, InferenceError> {
    if let Some(rt) = ORT_RUNTIME.get() {
        return Ok(rt);
    }

    let _guard = ORT_INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(rt) = ORT_RUNTIME.get() {
        return Ok(rt);
    }

    let candidates = collect_ort_dylib_candidates(dll_search_dirs);
    let Some(dll_path) = candidates.iter().find(|p| p.is_file()).cloned() else {
        let searched_summary = format_searched_paths(&candidates);
        return Err(InferenceError::OrtRuntimeMissing {
            searched: candidates,
            searched_summary,
        });
    };

    #[cfg(windows)]
    harden_dll_search_order();

    if let Some(dir) = dll_path.parent() {
        let dml_path = dir.join(DIRECTML_DLL_NAME);
        if dml_path.is_file() {
            match ort::util::preload_dylib(&dml_path) {
                Ok(()) => debug!(path = %dml_path.display(), "preloaded DirectML runtime"),
                Err(err) => {
                    warn!(path = %dml_path.display(), error = %err, "failed to preload sibling DirectML.dll");
                }
            }
        }
    }

    let env = ort::init_from(&dll_path)
        .map_err(|err| InferenceError::OrtInit {
            path: dll_path.clone(),
            reason: err.to_string(),
        })?
        .with_name("audex")
        .build()
        .map_err(|err| InferenceError::OrtInit {
            path: dll_path.clone(),
            reason: err.to_string(),
        })?;

    info!(dll_path = %dll_path.display(), "ONNX Runtime dynamically initialized");
    let _ = ORT_RUNTIME.set(InitializedOrtRuntime { env, dll_path });
    ORT_RUNTIME.get().ok_or_else(|| InferenceError::OrtInit {
        path: PathBuf::from(ORT_DLL_NAME),
        reason: "ONNX Runtime environment was not stored after initialization".to_owned(),
    })
}

/// Idempotently initializes the dynamic ONNX Runtime library (`onnxruntime.dll`).
///
/// Search order:
/// 1. `AUDEX_ORT_DYLIB_PATH`
/// 2. `ORT_DYLIB_PATH`
/// 3. Sibling `onnxruntime.dll` next to `std::env::current_exe()`
/// 4. Caller-supplied `dll_search_dirs`
/// 5. Directories on the system `PATH`
///
/// Returns the resolved `onnxruntime.dll` path once initialized.
pub fn ensure_ort_initialized(dll_search_dirs: &[PathBuf]) -> Result<PathBuf, InferenceError> {
    Ok(ensure_ort_runtime(dll_search_dirs)?.dll_path.clone())
}

/// Runs (and caches for the lifetime of the initialized ONNX Runtime) the 5-step CUDA
/// execution provider pre-flight check per ADR 0017.
pub fn cuda_preflight_status() -> Result<(), String> {
    let rt = ensure_ort_runtime(&[]).map_err(|err| err.to_string())?;
    cuda_preflight_for_runtime(rt).clone()
}

fn cuda_preflight_for_runtime(rt: &InitializedOrtRuntime) -> &'static Result<(), String> {
    CUDA_PREFLIGHT.get_or_init(|| run_cuda_preflight_live(&rt.dll_path))
}

fn run_cuda_preflight_live(ort_dll_path: &Path) -> Result<(), String> {
    let cuda_available = CUDA::is_available().unwrap_or(false);
    let ort_dir = ort_dll_path.parent().unwrap_or_else(|| Path::new("."));
    let search_dirs = collect_cuda_dll_search_dirs(ort_dir);
    run_cuda_preflight_with(
        ort_dll_path,
        cuda_available,
        &search_dirs,
        probe_cuda_provider_dll,
    )
}

fn run_cuda_preflight_with<F>(
    ort_dll_path: &Path,
    cuda_compiled_available: bool,
    search_dirs: &[PathBuf],
    loader_probe: F,
) -> Result<(), String>
where
    F: FnOnce(&Path) -> Result<(), String>,
{
    // Step 1: Check ORT's compiled-in provider list without invoking provider_bridge_ort.
    if !cuda_compiled_available {
        return Err("CUDA provider is not included in the bundled ONNX Runtime".to_owned());
    }

    // Step 2: Verify sibling provider DLLs exist beside the resolved onnxruntime.dll.
    let ort_dir = ort_dll_path.parent().unwrap_or_else(|| Path::new("."));
    let shared_dll = ort_dir.join(ORT_PROVIDERS_SHARED_DLL_NAME);
    let cuda_dll = ort_dir.join(ORT_PROVIDERS_CUDA_DLL_NAME);
    let mut missing_siblings = Vec::new();
    if !shared_dll.is_file() {
        missing_siblings.push(ORT_PROVIDERS_SHARED_DLL_NAME);
    }
    if !cuda_dll.is_file() {
        missing_siblings.push(ORT_PROVIDERS_CUDA_DLL_NAME);
    }
    if !missing_siblings.is_empty() {
        return Err(format!(
            "Missing CUDA provider DLL(s): {}",
            missing_siblings.join(", ")
        ));
    }

    // Step 3: Verify NVIDIA CUDA driver (nvcuda.dll) is present in standard search paths.
    if find_dll_in_dirs(NVCUDA_DLL_NAME, search_dirs).is_none() {
        return Err("NVIDIA CUDA driver (nvcuda.dll) not found".to_owned());
    }

    // Step 4: Seek-based (~4 KB) PE Import Directory check for CUDA/cuDNN runtime libraries.
    match read_pe_imported_dlls(&cuda_dll) {
        Ok(imports) => {
            let missing = find_missing_cuda_imports(&imports, search_dirs);
            if !missing.is_empty() {
                return Err(format!(
                    "CUDA provider requires missing runtime libraries: {}",
                    missing.join(", ")
                ));
            }
        }
        Err(err) => {
            warn!(
                path = %cuda_dll.display(),
                error = %err,
                "failed to inspect PE imports of CUDA provider DLL; continuing to loader probe"
            );
        }
    }

    // Step 5: Final OS loader verification.
    loader_probe(&cuda_dll)
}

fn collect_cuda_dll_search_dirs(ort_dir: &Path) -> Vec<PathBuf> {
    let cuda_path = env::var_os("CUDA_PATH").map(PathBuf::from);
    let path_dirs: Vec<PathBuf> =
        env::var_os("PATH").map_or_default(|raw| env::split_paths(&raw).collect());
    let system_root = env::var_os("SystemRoot").map(PathBuf::from);
    collect_cuda_dll_search_dirs_from(
        ort_dir,
        cuda_path.as_deref(),
        &path_dirs,
        system_root.as_deref(),
    )
}

fn collect_cuda_dll_search_dirs_from(
    ort_dir: &Path,
    cuda_path: Option<&Path>,
    path_dirs: &[PathBuf],
    system_root: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !is_blank_path(&dir) && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };

    push_unique(ort_dir.to_path_buf());
    if let Some(cuda_root) = cuda_path
        && !is_blank_path(cuda_root)
    {
        push_unique(cuda_root.join("bin"));
    }
    for dir in path_dirs {
        push_unique(dir.clone());
    }
    if let Some(sys_root) = system_root
        && !is_blank_path(sys_root)
    {
        push_unique(sys_root.join("System32"));
    }

    dirs
}

fn find_dll_in_dirs(dll_name: &str, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    for dir in search_dirs {
        let candidate = dir.join(dll_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_missing_cuda_imports(imported_dlls: &[String], search_dirs: &[PathBuf]) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut missing = Vec::new();
    for dll in imported_dlls {
        let lower = dll.to_ascii_lowercase();
        let is_cuda_dep = CUDA_IMPORT_PREFIXES
            .iter()
            .any(|prefix| lower.starts_with(prefix));
        if is_cuda_dep && seen.insert(lower) && find_dll_in_dirs(dll, search_dirs).is_none() {
            missing.push(dll.clone());
        }
    }
    missing
}

fn read_exact_at(file: &mut fs::File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|err| format!("PE seek to offset {offset} failed: {err}"))?;
    file.read_exact(buf)
        .map_err(|err| format!("PE read at offset {offset} failed: {err}"))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| format!("PE buffer too short for u16 at {offset}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("PE buffer too short for u32 at {offset}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_pe_cstring_at(file: &mut fs::File, offset: u64) -> Result<String, String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|err| format!("PE seek to import name offset {offset} failed: {err}"))?;
    let mut buf = [0_u8; 256];
    let mut filled = 0_usize;
    while filled < buf.len() {
        let n = file
            .read(&mut buf[filled..])
            .map_err(|err| format!("PE read import name at {offset} failed: {err}"))?;
        if n == 0 {
            break;
        }
        let chunk_end = filled + n;
        if let Some(nul_pos) = buf[filled..chunk_end].iter().position(|&b| b == 0) {
            let end = filled + nul_pos;
            return Ok(String::from_utf8_lossy(&buf[..end]).into_owned());
        }
        filled = chunk_end;
    }
    if filled == 0 {
        return Err(format!("truncated PE import name at offset {offset}"));
    }
    Ok(String::from_utf8_lossy(&buf[..filled]).into_owned())
}

/// Pure-Rust seek-based PE32/PE32+ Import Directory parser.
///
/// Reads only the DOS/COFF/Optional headers, section table, and import descriptors (~4 KB total)
/// via [`fs::File::seek`], never loading the full DLL binary into memory.
pub(crate) fn read_pe_imported_dlls(path: &Path) -> Result<Vec<String>, String> {
    let mut file = fs::File::open(path).map_err(|err| format!("open PE file failed: {err}"))?;

    let mut dos = [0_u8; 0x40];
    read_exact_at(&mut file, 0, &mut dos)?;
    if &dos[0..2] != b"MZ" {
        return Err("missing MZ DOS header signature".to_owned());
    }
    let pe_off = u64::from(read_u32_le(&dos, 0x3C)?);

    let mut coff = [0_u8; 24];
    read_exact_at(&mut file, pe_off, &mut coff)?;
    if &coff[0..4] != b"PE\0\0" {
        return Err("missing PE signature".to_owned());
    }
    let num_sections = usize::from(read_u16_le(&coff, 6)?);
    if num_sections > MAX_PE_SECTIONS {
        return Err(format!("excessive PE section count: {num_sections}"));
    }
    let opt_hdr_size = u64::from(read_u16_le(&coff, 20)?);
    let opt_off = pe_off
        .checked_add(24)
        .ok_or_else(|| "PE optional header offset overflow".to_owned())?;

    let mut magic_buf = [0_u8; 2];
    read_exact_at(&mut file, opt_off, &mut magic_buf)?;
    let magic = u16::from_le_bytes(magic_buf);
    let (num_rva_rel, import_rva_rel, min_opt_size) = match magic {
        0x010B => (92_u64, 104_u64, 112_u64),  // PE32
        0x020B => (108_u64, 120_u64, 128_u64), // PE32+
        other => {
            return Err(format!(
                "unsupported PE optional header magic 0x{other:04X}"
            ));
        }
    };
    if opt_hdr_size < min_opt_size {
        return Err(format!(
            "PE optional header too small ({opt_hdr_size} < {min_opt_size})"
        ));
    }

    let mut count_buf = [0_u8; 4];
    let count_off = opt_off
        .checked_add(num_rva_rel)
        .ok_or_else(|| "PE data directory count offset overflow".to_owned())?;
    read_exact_at(&mut file, count_off, &mut count_buf)?;
    if u32::from_le_bytes(count_buf) < 2 {
        return Ok(Vec::new());
    }

    let mut import_rva_buf = [0_u8; 4];
    let import_off = opt_off
        .checked_add(import_rva_rel)
        .ok_or_else(|| "PE import directory offset overflow".to_owned())?;
    read_exact_at(&mut file, import_off, &mut import_rva_buf)?;
    let import_rva = u32::from_le_bytes(import_rva_buf);
    if import_rva == 0 {
        return Ok(Vec::new());
    }

    let sec_off = opt_off
        .checked_add(opt_hdr_size)
        .ok_or_else(|| "PE section table offset overflow".to_owned())?;
    let mut sec_table = vec![0_u8; num_sections * 40];
    read_exact_at(&mut file, sec_off, &mut sec_table)?;

    let mut sections = Vec::with_capacity(num_sections);
    for idx in 0..num_sections {
        let base = idx * 40;
        let va = read_u32_le(&sec_table, base + 12)?;
        let raw_sz = read_u32_le(&sec_table, base + 16)?;
        let raw_ptr = read_u32_le(&sec_table, base + 20)?;
        sections.push((va, raw_ptr, raw_sz));
    }

    let rva_to_off = |rva: u32| -> Option<u64> {
        for &(va, raw_ptr, raw_sz) in &sections {
            if rva >= va {
                let delta = rva - va;
                if delta < raw_sz {
                    return u64::from(raw_ptr).checked_add(u64::from(delta));
                }
            }
        }
        None
    };

    let mut desc_off = rva_to_off(import_rva)
        .ok_or_else(|| format!("PE import directory RVA 0x{import_rva:08X} outside sections"))?;
    let mut out = Vec::new();
    let mut desc = [0_u8; 20];
    for _ in 0..MAX_PE_IMPORT_DESCRIPTORS {
        read_exact_at(&mut file, desc_off, &mut desc)?;
        let name_rva = read_u32_le(&desc, 12)?;
        if name_rva == 0 {
            break;
        }
        let name_off = rva_to_off(name_rva)
            .ok_or_else(|| format!("PE import name RVA 0x{name_rva:08X} outside sections"))?;
        let dll_name = read_pe_cstring_at(&mut file, name_off)?;
        if !dll_name.is_empty() {
            out.push(dll_name);
        }
        desc_off = desc_off
            .checked_add(20)
            .ok_or_else(|| "PE import descriptor offset overflow".to_owned())?;
    }

    Ok(out)
}

/// Strips a Windows verbatim local-drive prefix (`\\?\<Drive>:\...`) while leaving UNC
/// (`\\?\UNC\...`), volume-GUID (`\\?\Volume{...}\...`), and non-verbatim paths untouched.
fn strip_verbatim_local_drive_prefix(path: &Path) -> PathBuf {
    let is_verbatim_disk = matches!(
        path.components().next(),
        Some(std::path::Component::Prefix(prefix))
            if matches!(prefix.kind(), std::path::Prefix::VerbatimDisk(_))
    );
    if is_verbatim_disk
        && let Some(raw) = path.to_str()
        && let Some(stripped) = raw.strip_prefix(r"\\?\")
        && let [drive, b':', b'\\', ..] = stripped.as_bytes()
        && drive.is_ascii_alphabetic()
    {
        return PathBuf::from(stripped);
    }
    path.to_path_buf()
}

#[cfg(windows)]
fn harden_dll_search_order() {
    use std::sync::Once;
    use windows::Win32::System::LibraryLoader::SetDllDirectoryW;
    use windows::core::w;

    static HARDENED: Once = Once::new();
    HARDENED.call_once(|| {
        // SAFETY: `w!("")` is a valid static NUL-terminated UTF-16 empty string; calling
        // `SetDllDirectoryW("")` removes the Current Working Directory (CWD) from the default
        // Win32 DLL search order for this process to prevent CWD DLL hijacking.
        if let Err(err) = unsafe { SetDllDirectoryW(w!("")) } {
            warn!(
                error = %err,
                "SetDllDirectoryW(\"\") failed while removing CWD from DLL search order"
            );
        }
    });
}

#[cfg(windows)]
fn probe_cuda_provider_dll(path: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::FreeLibrary;
    use windows::Win32::System::LibraryLoader::{LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW};
    use windows::core::PCWSTR;

    let canonical = fs::canonicalize(path).map_err(|err| {
        format!(
            "Failed to resolve {ORT_PROVIDERS_CUDA_DLL_NAME} path '{}': {err}",
            path.display()
        )
    })?;
    let abs = strip_verbatim_local_drive_prefix(&canonical);
    if !abs.is_absolute() {
        return Err(format!(
            "Refusing to load {ORT_PROVIDERS_CUDA_DLL_NAME} from non-absolute path '{}'",
            abs.display()
        ));
    }

    harden_dll_search_order();

    let wide: Vec<u16> = abs
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    // SAFETY: `wide` is a NUL-terminated UTF-16 buffer that remains alive for the full
    // `LoadLibraryExW` call, `hfile` is reserved and passed as `None`, CWD has been removed from
    // the Win32 DLL search order via `SetDllDirectoryW("")`, and `LOAD_WITH_ALTERED_SEARCH_PATH`
    // is valid because `abs` was canonicalized and verified `abs.is_absolute()` above.
    let module =
        unsafe { LoadLibraryExW(PCWSTR(wide.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map_err(|err| {
                let msg = err.message();
                if msg.trim().is_empty() {
                    format!(
                        "Failed to load {ORT_PROVIDERS_CUDA_DLL_NAME} (Win32 error 0x{:08X})",
                        err.code().0.cast_unsigned()
                    )
                } else {
                    format!(
                        "Failed to load {ORT_PROVIDERS_CUDA_DLL_NAME}: {}",
                        msg.trim()
                    )
                }
            })?;

    // SAFETY: `module` is a valid non-null `HMODULE` returned by `LoadLibraryExW` above and is
    // freed exactly once here to balance the OS loader reference count.
    if let Err(err) = unsafe { FreeLibrary(module) } {
        warn!(
            path = %abs.display(),
            error = %err,
            "FreeLibrary failed after CUDA provider DLL pre-flight probe"
        );
    }

    Ok(())
}

#[cfg(not(windows))]
fn probe_cuda_provider_dll(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Sanitizes an ONNX Runtime error message into a concise, user-safe English summary, stripping
/// raw C++ source paths (`E:\_work\...`), `provider_bridge_ort`, and `[ONNXRuntimeError]` frames.
pub fn sanitize_ort_error_summary(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let untagged = strip_onnxruntime_error_tags(&collapsed);
    let mut text = untagged.as_str();
    if let Some(after_prefix) = text.strip_prefix("Failed to load ONNX model '")
        && let Some((_, after_model)) = after_prefix.split_once("' on ")
        && let Some((_, detail)) = after_model.split_once(": ")
    {
        text = detail.trim();
    }

    let cleaned_tokens: Vec<&str> = text
        .split_whitespace()
        .filter(|token| !is_ort_cpp_diagnostic_noise(token))
        .collect();
    let cleaned = cleaned_tokens
        .join(" ")
        .trim_matches(|ch: char| ch.is_whitespace() || matches!(ch, ':' | ';'))
        .to_owned();

    if cleaned.is_empty() {
        return "GPU provider unavailable".to_owned();
    }

    if cleaned.chars().count() <= MAX_ORT_ERROR_SUMMARY_CHARS {
        cleaned
    } else {
        let mut truncated: String = cleaned
            .chars()
            .take(MAX_ORT_ERROR_SUMMARY_CHARS.saturating_sub(3))
            .collect();
        while truncated.ends_with(' ') {
            truncated.pop();
        }
        truncated.push_str("...");
        truncated
    }
}

/// Builds an ONNX Runtime [`Session`] for `model_path` using `plan`.
///
/// Guards `ExecutionProvider::Cuda` behind the cached 5-step CUDA pre-flight check so missing
/// CUDA providers or runtime DLLs fall back cleanly without invoking raw C++ `provider_bridge_ort`
/// load errors.
pub fn build_session(
    model_path: &Path,
    plan: &ResolvedEpPlan,
) -> Result<SessionBuildResult, InferenceError> {
    build_session_with_fallback_chain(model_path, plan, None)
}

/// Builds an ONNX Runtime [`Session`] attempting `plan.primary_ep`, then an optional
/// `secondary_ep` (for example `DirectML` when `CUDA` runtime initialization fails on an
/// FP32 Whisper GPU encoder), and finally `CPU` when `plan.fallback_to_cpu` is enabled.
pub fn build_session_with_fallback_chain(
    model_path: &Path,
    plan: &ResolvedEpPlan,
    secondary_ep: Option<ExecutionProvider>,
) -> Result<SessionBuildResult, InferenceError> {
    if !model_path.is_file() {
        return Err(InferenceError::ModelFileMissing {
            path: model_path.to_path_buf(),
        });
    }

    let rt = ensure_ort_runtime(&[])?;

    let mut attempts = Vec::with_capacity(3);
    attempts.push(plan.primary_ep);
    if let Some(sec) = secondary_ep
        && !matches!(sec, ExecutionProvider::Auto | ExecutionProvider::Cpu)
        && sec != plan.primary_ep
    {
        attempts.push(sec);
    }
    if plan.fallback_to_cpu && plan.primary_ep != ExecutionProvider::Cpu {
        attempts.push(ExecutionProvider::Cpu);
    }

    let mut first_failure: Option<String> = None;

    for (idx, &ep) in attempts.iter().enumerate() {
        let has_more_attempts = idx + 1 < attempts.len();

        if ep == ExecutionProvider::Cuda
            && let Err(preflight_reason) = cuda_preflight_for_runtime(rt)
        {
            if has_more_attempts {
                warn!(
                    profile_id = %plan.profile_id,
                    reason = %preflight_reason,
                    "CUDA pre-flight failed; skipping CUDA provider registration"
                );
                first_failure.get_or_insert_with(|| preflight_reason.clone());
                continue;
            }
            return Err(InferenceError::SessionBuild {
                model_path: model_path.to_path_buf(),
                ep,
                reason: preflight_reason.clone(),
            });
        }

        match build_session_with_ep(&rt.env, model_path, plan, ep) {
            Ok(session) => {
                let fallback_reason = first_failure.map(|cause| match ep {
                    ExecutionProvider::DirectMl => format!("{cause}; continuing with DirectML."),
                    _ => format!("{cause}; continuing on {}.", ep.display_name()),
                });
                return Ok(SessionBuildResult {
                    session,
                    active_ep: ep,
                    fallback_reason,
                });
            }
            Err(primary_err) if has_more_attempts => {
                let raw_detail = match &primary_err {
                    InferenceError::SessionBuild { reason, .. } => reason.as_str(),
                    _ => "",
                };
                let summary = if raw_detail.is_empty() {
                    sanitize_ort_error_summary(&primary_err.to_string())
                } else {
                    sanitize_ort_error_summary(raw_detail)
                };
                warn!(
                    profile_id = %plan.profile_id,
                    requested_ep = %ep,
                    error = %primary_err,
                    "GPU execution provider initialization failed; trying fallback provider"
                );
                first_failure.get_or_insert_with(|| {
                    format!("{} unavailable ({summary})", ep.display_name())
                });
            }
            Err(err) => return Err(err),
        }
    }

    Err(InferenceError::SessionBuild {
        model_path: model_path.to_path_buf(),
        ep: plan.primary_ep,
        reason: "no execution provider attempts succeeded".to_owned(),
    })
}

/// Computes the concrete intra-op thread count for `ep`: GPU sessions cap their host CPU
/// threadpool to `MAX_GPU_HOST_INTRA_THREADS`, while CPU sessions (including GPU->CPU fallback)
/// keep the full bounded `plan.intra_threads` (`1..=MAX_WORKER_INTRA_THREADS`).
const fn effective_intra_threads(plan: &ResolvedEpPlan, ep: ExecutionProvider) -> usize {
    let requested = match plan.intra_threads {
        Some(n) if n > MAX_WORKER_INTRA_THREADS => MAX_WORKER_INTRA_THREADS,
        Some(n) if n > 0 => n,
        _ => 1,
    };
    match ep {
        ExecutionProvider::DirectMl | ExecutionProvider::Cuda => {
            if requested > MAX_GPU_HOST_INTRA_THREADS {
                MAX_GPU_HOST_INTRA_THREADS
            } else {
                requested
            }
        }
        ExecutionProvider::Cpu | ExecutionProvider::Auto => requested,
    }
}

/// Computes `(force_sequential, disable_mem_pattern)` for a concrete target EP so DirectML-only
/// restrictions never leak onto CPU fallback sessions.
const fn effective_session_flags(plan: &ResolvedEpPlan, ep: ExecutionProvider) -> (bool, bool) {
    if matches!(ep, ExecutionProvider::DirectMl) {
        (true, true)
    } else if matches!(ep, ExecutionProvider::Cpu)
        && matches!(plan.primary_ep, ExecutionProvider::Cpu)
    {
        (plan.sequential_execution, plan.disable_mem_pattern)
    } else {
        (false, false)
    }
}

fn build_session_with_ep(
    env: &Environment,
    model_path: &Path,
    plan: &ResolvedEpPlan,
    ep: ExecutionProvider,
) -> Result<Session, InferenceError> {
    let session_err = |err: ort::Error| InferenceError::SessionBuild {
        model_path: model_path.to_path_buf(),
        ep,
        reason: err.to_string(),
    };
    let builder_err =
        |err: ort::Error<ort::session::builder::SessionBuilder>| InferenceError::SessionBuild {
            model_path: model_path.to_path_buf(),
            ep,
            reason: err.to_string(),
        };

    let mut builder = Session::builder(env).map_err(session_err)?;

    builder = builder
        .with_intra_threads(effective_intra_threads(plan, ep))
        .map_err(builder_err)?;
    if let Some(inter) = plan.inter_threads {
        builder = builder.with_inter_threads(inter).map_err(builder_err)?;
    }
    if plan.disable_spinning {
        builder = builder
            .with_config_entry("session.intra_op.allow_spinning", "0")
            .map_err(builder_err)?
            .with_config_entry("session.inter_op.allow_spinning", "0")
            .map_err(builder_err)?;
    }

    let (force_sequential, disable_mem_pattern) = effective_session_flags(plan, ep);
    if force_sequential {
        builder = builder
            .with_parallel_execution(false)
            .map_err(builder_err)?;
    }
    if disable_mem_pattern {
        builder = builder.with_memory_pattern(false).map_err(builder_err)?;
    }

    let providers = match ep {
        ExecutionProvider::Auto | ExecutionProvider::Cpu => vec![CPU::default().build()],
        ExecutionProvider::DirectMl => vec![
            DirectML::default()
                .with_performance_preference(PerformancePreference::HighPerformance)
                .build()
                .error_on_failure(),
        ],
        ExecutionProvider::Cuda => vec![CUDA::default().build().error_on_failure()],
    };
    builder = builder
        .with_execution_providers(providers)
        .map_err(builder_err)?;

    builder.commit_from_file(model_path).map_err(session_err)
}

fn collect_ort_dylib_candidates(dll_search_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    let path_dirs: Vec<PathBuf> =
        env::var_os("PATH").map_or_default(|raw| env::split_paths(&raw).collect());

    collect_ort_dylib_candidates_from(
        env::var_os(ENV_AUDEX_ORT_DYLIB_PATH).map(PathBuf::from),
        env::var_os(ENV_ORT_DYLIB_PATH).map(PathBuf::from),
        exe_dir,
        dll_search_dirs,
        &path_dirs,
    )
}

fn is_blank_path(path: &Path) -> bool {
    path.as_os_str().is_empty() || path.to_str().is_some_and(|raw| raw.trim().is_empty())
}

fn collect_ort_dylib_candidates_from(
    audex_env: Option<PathBuf>,
    ort_env: Option<PathBuf>,
    exe_dir: Option<PathBuf>,
    explicit_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let mut push_unique = |candidate: PathBuf| {
        if !candidate.as_os_str().is_empty() && !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    };

    for env_path in [audex_env, ort_env].into_iter().flatten() {
        if !is_blank_path(&env_path) {
            push_unique(normalize_dll_candidate(&env_path));
        }
    }
    if let Some(dir) = exe_dir
        && !is_blank_path(&dir)
    {
        push_unique(dir.join(ORT_DLL_NAME));
    }
    for dir in explicit_dirs {
        if !is_blank_path(dir) {
            push_unique(normalize_dll_candidate(dir));
        }
    }
    for dir in path_dirs {
        if !is_blank_path(dir) {
            push_unique(dir.join(ORT_DLL_NAME));
        }
    }

    candidates
}

fn normalize_dll_candidate(path: &Path) -> PathBuf {
    let is_dll_file = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"));
    if is_dll_file {
        path.to_path_buf()
    } else {
        path.join(ORT_DLL_NAME)
    }
}

fn format_searched_paths(paths: &[PathBuf]) -> String {
    if paths.is_empty() {
        return "(no candidate directories)".to_owned();
    }
    let preview: Vec<String> = paths
        .iter()
        .take(6)
        .map(|p| p.display().to_string())
        .collect();
    if paths.len() > 6 {
        format!("{} (and {} more)", preview.join(", "), paths.len() - 6)
    } else {
        preview.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use audex_core::catalog::default_catalog;
    use rstest::rstest;

    use super::*;

    const ALL_EPS: [ExecutionProvider; 4] = [
        ExecutionProvider::Auto,
        ExecutionProvider::DirectMl,
        ExecutionProvider::Cuda,
        ExecutionProvider::Cpu,
    ];

    #[test]
    fn silero_vad_always_routes_to_single_thread_no_spin_cpu() {
        for ep in ALL_EPS {
            let plan = resolve_execution_provider(SILERO_VAD_PROFILE_ID, ep);
            assert_eq!(plan.primary_ep, ExecutionProvider::Cpu);
            assert!(!plan.fallback_to_cpu);
            assert_eq!(plan.intra_threads, Some(1));
            assert_eq!(plan.inter_threads, Some(1));
            assert!(plan.disable_spinning);
            assert!(plan.sequential_execution);
        }
    }

    #[test]
    fn dynamic_int8_asr_and_diarization_always_route_to_cpu() {
        let cpu_only_profiles = [
            "streaming-bilingual-zh-en",
            "streaming-en",
            "sense-voice-cjk-en",
            "moonshine-base-en",
            "whisper-base-int8",
            "remote-diarization-pack",
        ];

        for profile_id in cpu_only_profiles {
            for ep in ALL_EPS {
                let plan = resolve_execution_provider(profile_id, ep);
                assert_eq!(
                    plan.primary_ep,
                    ExecutionProvider::Cpu,
                    "profile {profile_id} with {ep:?} must stay on CPU"
                );
                assert!(!plan.fallback_to_cpu);
                assert!(plan.disable_spinning);
            }
        }
    }

    #[test]
    fn parakeet_tdt_uses_cpu_on_auto_and_honors_explicit_gpu_overrides() {
        let auto = resolve_execution_provider("parakeet-tdt-0.6b-v3-int8", ExecutionProvider::Auto);
        assert_eq!(auto.primary_ep, ExecutionProvider::Cpu);
        assert!(!auto.fallback_to_cpu);

        let cpu = resolve_execution_provider("parakeet-tdt-0.6b-v3-int8", ExecutionProvider::Cpu);
        assert_eq!(cpu.primary_ep, ExecutionProvider::Cpu);
        assert!(!cpu.fallback_to_cpu);

        let cuda = resolve_execution_provider("parakeet-tdt-0.6b-v3-int8", ExecutionProvider::Cuda);
        assert_eq!(cuda.primary_ep, ExecutionProvider::Cuda);
        assert!(cuda.fallback_to_cpu);

        let dml =
            resolve_execution_provider("parakeet-tdt-0.6b-v3-int8", ExecutionProvider::DirectMl);
        assert_eq!(dml.primary_ep, ExecutionProvider::DirectMl);
        assert!(dml.fallback_to_cpu);
        assert!(dml.disable_mem_pattern);
        assert!(dml.sequential_execution);
    }

    #[test]
    fn convtasnet_routes_to_directml_or_opt_in_cuda_with_cpu_fallback() {
        let auto = resolve_execution_provider("overlap-convtasnet", ExecutionProvider::Auto);
        assert_eq!(auto.primary_ep, ExecutionProvider::DirectMl);
        assert!(auto.fallback_to_cpu);
        assert!(auto.disable_mem_pattern);
        assert!(auto.sequential_execution);

        let dml = resolve_execution_provider("overlap-convtasnet", ExecutionProvider::DirectMl);
        assert_eq!(dml.primary_ep, ExecutionProvider::DirectMl);
        assert!(dml.fallback_to_cpu);

        let cuda = resolve_execution_provider("overlap-convtasnet", ExecutionProvider::Cuda);
        assert_eq!(cuda.primary_ep, ExecutionProvider::Cuda);
        assert!(cuda.fallback_to_cpu);

        let cpu = resolve_execution_provider("overlap-convtasnet", ExecutionProvider::Cpu);
        assert_eq!(cpu.primary_ep, ExecutionProvider::Cpu);
        assert!(!cpu.fallback_to_cpu);
    }

    #[test]
    fn whisper_fp32_routes_encoder_to_directml_on_auto_and_directml_settings() {
        let auto = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Auto);
        assert_eq!(auto.primary_ep, ExecutionProvider::DirectMl);
        assert!(auto.fallback_to_cpu);
        assert!(auto.disable_mem_pattern);
        assert!(auto.sequential_execution);

        let dml = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::DirectMl);
        assert_eq!(dml.primary_ep, ExecutionProvider::DirectMl);
        assert!(dml.fallback_to_cpu);
        assert!(dml.disable_mem_pattern);
        assert!(dml.sequential_execution);

        let cuda = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Cuda);
        assert_eq!(cuda.primary_ep, ExecutionProvider::Cuda);
        assert!(cuda.fallback_to_cpu);

        let cpu = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Cpu);
        assert_eq!(cpu.primary_ep, ExecutionProvider::Cpu);
        assert!(!cpu.fallback_to_cpu);
    }

    #[test]
    fn every_catalog_profile_resolves_to_concrete_non_auto_ep() {
        let catalog = default_catalog();
        assert_eq!(catalog.len(), 14);

        for profile in catalog {
            for ep in ALL_EPS {
                let plan = resolve_execution_provider(profile.id, ep);
                assert_ne!(
                    plan.primary_ep,
                    ExecutionProvider::Auto,
                    "profile {} resolved to Auto for {ep:?}",
                    profile.id
                );
            }
        }
    }

    #[test]
    fn dll_search_order_prioritizes_env_then_exe_then_explicit_then_path() {
        let candidates = collect_ort_dylib_candidates_from(
            Some(PathBuf::from("C:/env/audex/onnxruntime.dll")),
            Some(PathBuf::from("C:/env/ort_dir")),
            Some(PathBuf::from("C:/Program Files/Audex")),
            &[PathBuf::from("C:/extra/runtime")],
            &[PathBuf::from("C:/Windows/System32")],
        );

        assert_eq!(
            candidates,
            vec![
                PathBuf::from("C:/env/audex/onnxruntime.dll"),
                PathBuf::from("C:/env/ort_dir/onnxruntime.dll"),
                PathBuf::from("C:/Program Files/Audex/onnxruntime.dll"),
                PathBuf::from("C:/extra/runtime/onnxruntime.dll"),
                PathBuf::from("C:/Windows/System32/onnxruntime.dll"),
            ]
        );
    }

    #[test]
    fn empty_or_whitespace_ort_env_vars_are_ignored_to_prevent_cwd_hijacking() {
        let candidates = collect_ort_dylib_candidates_from(
            Some(PathBuf::from("")),
            Some(PathBuf::from("   \t  ")),
            Some(PathBuf::from("C:/Program Files/Audex")),
            &[PathBuf::from(""), PathBuf::from("   ")],
            &[PathBuf::from(""), PathBuf::from("C:/Windows/System32")],
        );

        assert_eq!(
            candidates,
            vec![
                PathBuf::from("C:/Program Files/Audex/onnxruntime.dll"),
                PathBuf::from("C:/Windows/System32/onnxruntime.dll"),
            ]
        );
        assert!(
            !candidates.contains(&PathBuf::from(ORT_DLL_NAME)),
            "must never generate a bare CWD onnxruntime.dll candidate"
        );
    }

    #[test]
    fn directml_session_flags_do_not_leak_onto_cpu_fallback_sessions() {
        let dml_plan =
            resolve_execution_provider("overlap-convtasnet", ExecutionProvider::DirectMl);
        assert_eq!(
            effective_session_flags(&dml_plan, ExecutionProvider::DirectMl),
            (true, true)
        );
        assert_eq!(
            effective_session_flags(&dml_plan, ExecutionProvider::Cpu),
            (false, false)
        );

        let vad_plan = resolve_execution_provider(SILERO_VAD_PROFILE_ID, ExecutionProvider::Auto);
        assert_eq!(
            effective_session_flags(&vad_plan, ExecutionProvider::Cpu),
            (true, false)
        );
    }

    #[test]
    fn build_session_reports_missing_model_file_cleanly() {
        let plan = resolve_execution_provider(SILERO_VAD_PROFILE_ID, ExecutionProvider::Auto);
        let err = build_session(Path::new("C:/nonexistent/audex_missing_model.onnx"), &plan)
            .expect_err("missing file must error");
        assert!(matches!(err, InferenceError::ModelFileMissing { .. }));
        assert!(err.to_string().contains("Required model file not found"));
    }

    #[test]
    fn repro_whisper_fp32_directml_setting_routes_encoder_to_directml() {
        let plan = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::DirectMl);
        assert_eq!(plan.primary_ep, ExecutionProvider::DirectMl);
        assert!(plan.fallback_to_cpu);
        assert!(plan.disable_mem_pattern);
        assert!(plan.sequential_execution);
    }

    fn build_synthetic_pe(is_pe64: bool, imported_dlls: &[&str]) -> Vec<u8> {
        let pe_off = 0x80_usize;
        let opt_off = pe_off + 24;
        let opt_size = if is_pe64 { 0xF0_usize } else { 0xE0_usize };
        let sec_off = opt_off + opt_size;
        let raw_ptr = 0x200_usize;
        let section_va = 0x2000_u32;

        // Build .idata payload: (N + 1) * 20 bytes of import descriptors followed by NUL strings.
        let desc_table_len = (imported_dlls.len() + 1) * 20;
        let mut idata = vec![0_u8; desc_table_len];
        let mut name_offsets = Vec::with_capacity(imported_dlls.len());
        for dll in imported_dlls {
            let name_rel = idata.len();
            name_offsets.push(name_rel);
            idata.extend_from_slice(dll.as_bytes());
            idata.push(0);
        }
        for (idx, name_rel) in name_offsets.into_iter().enumerate() {
            let desc_base = idx * 20;
            let name_rva = section_va + u32::try_from(name_rel).expect("small test offset");
            idata[desc_base + 12..desc_base + 16].copy_from_slice(&name_rva.to_le_bytes());
        }

        let mut image = vec![0_u8; raw_ptr + idata.len()];
        // DOS header
        image[0..2].copy_from_slice(b"MZ");
        image[0x3C..0x40].copy_from_slice(&u32::try_from(pe_off).expect("pe_off").to_le_bytes());

        // PE signature + COFF header
        image[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        image[pe_off + 6..pe_off + 8].copy_from_slice(&1_u16.to_le_bytes()); // NumberOfSections
        image[pe_off + 20..pe_off + 22]
            .copy_from_slice(&u16::try_from(opt_size).expect("opt_size").to_le_bytes());

        // Optional header
        let (magic, num_rva_rel, import_rva_rel): (u16, usize, usize) = if is_pe64 {
            (0x020B, 108, 120)
        } else {
            (0x010B, 92, 104)
        };
        image[opt_off..opt_off + 2].copy_from_slice(&magic.to_le_bytes());
        image[opt_off + num_rva_rel..opt_off + num_rva_rel + 4]
            .copy_from_slice(&16_u32.to_le_bytes());
        let import_rva = if imported_dlls.is_empty() {
            0_u32
        } else {
            section_va
        };
        image[opt_off + import_rva_rel..opt_off + import_rva_rel + 4]
            .copy_from_slice(&import_rva.to_le_bytes());

        // Section header (.idata)
        image[sec_off..sec_off + 6].copy_from_slice(b".idata");
        let raw_sz = u32::try_from(idata.len()).expect("idata len");
        image[sec_off + 8..sec_off + 12].copy_from_slice(&raw_sz.to_le_bytes());
        image[sec_off + 12..sec_off + 16].copy_from_slice(&section_va.to_le_bytes());
        image[sec_off + 16..sec_off + 20].copy_from_slice(&raw_sz.to_le_bytes());
        image[sec_off + 20..sec_off + 24]
            .copy_from_slice(&u32::try_from(raw_ptr).expect("raw_ptr").to_le_bytes());

        // Section data
        image[raw_ptr..raw_ptr + idata.len()].copy_from_slice(&idata);
        image
    }

    #[test]
    fn pe_import_parser_reads_valid_pe32_plus_and_pe32_imports() {
        let dir = tempfile::tempdir().expect("tempdir");

        let pe64_path = dir.path().join("cuda_provider_64.dll");
        let pe64_imports = [
            "KERNEL32.dll",
            "cudart64_12.dll",
            "cublas64_12.dll",
            "cudnn64_9.dll",
        ];
        fs::write(&pe64_path, build_synthetic_pe(true, &pe64_imports)).expect("write pe64");
        let parsed64 = read_pe_imported_dlls(&pe64_path).expect("parse pe64");
        assert_eq!(parsed64, pe64_imports);

        let pe32_path = dir.path().join("cuda_provider_32.dll");
        let pe32_imports = ["KERNEL32.dll", "cudart32_12.dll", "cufft32_11.dll"];
        fs::write(&pe32_path, build_synthetic_pe(false, &pe32_imports)).expect("write pe32");
        let parsed32 = read_pe_imported_dlls(&pe32_path).expect("parse pe32");
        assert_eq!(parsed32, pe32_imports);

        let empty_imports_path = dir.path().join("no_imports.dll");
        fs::write(&empty_imports_path, build_synthetic_pe(true, &[])).expect("write no-imports");
        let parsed_empty = read_pe_imported_dlls(&empty_imports_path).expect("parse empty");
        assert_eq!(parsed_empty, Vec::<String>::new());
    }

    #[test]
    fn pe_import_parser_rejects_corrupt_truncated_and_non_pe_files() {
        let dir = tempfile::tempdir().expect("tempdir");

        let empty = dir.path().join("empty.dll");
        fs::write(&empty, b"").expect("write empty");
        assert!(read_pe_imported_dlls(&empty).is_err());

        let non_pe = dir.path().join("non_pe.dll");
        fs::write(&non_pe, b"not a portable executable at all").expect("write non_pe");
        assert!(read_pe_imported_dlls(&non_pe).is_err());

        let bad_pe_sig = dir.path().join("bad_sig.dll");
        let mut bytes = build_synthetic_pe(true, &["cudnn64_9.dll"]);
        bytes[0x80..0x84].copy_from_slice(b"NOPE");
        fs::write(&bad_pe_sig, &bytes).expect("write bad_sig");
        assert!(read_pe_imported_dlls(&bad_pe_sig).is_err());

        let bad_magic = dir.path().join("bad_magic.dll");
        let mut bytes = build_synthetic_pe(true, &["cudnn64_9.dll"]);
        bytes[0x98..0x9A].copy_from_slice(&0x0107_u16.to_le_bytes());
        fs::write(&bad_magic, &bytes).expect("write bad_magic");
        assert!(read_pe_imported_dlls(&bad_magic).is_err());

        let truncated = dir.path().join("truncated.dll");
        let bytes = build_synthetic_pe(true, &["cudnn64_9.dll"]);
        fs::write(&truncated, &bytes[..0x205]).expect("write truncated");
        assert!(read_pe_imported_dlls(&truncated).is_err());
    }

    #[test]
    fn cuda_preflight_checks_all_five_steps_and_formats_concise_diagnostics() {
        let root = tempfile::tempdir().expect("tempdir");
        let ort_dir = root.path().join("ort");
        let cuda_bin = root.path().join("cuda_bin");
        let sys32 = root.path().join("sys32");
        fs::create_dir_all(&ort_dir).expect("ort dir");
        fs::create_dir_all(&cuda_bin).expect("cuda_bin");
        fs::create_dir_all(&sys32).expect("sys32");
        let ort_dll = ort_dir.join(ORT_DLL_NAME);
        fs::write(&ort_dll, b"stub").expect("write ort");
        let search_dirs = vec![ort_dir.clone(), cuda_bin.clone(), sys32.clone()];

        // Step 1: CUDA EP not compiled into bundled ORT.
        let step1 = run_cuda_preflight_with(&ort_dll, false, &search_dirs, |_| {
            panic!("loader probe must never run when step 1 fails")
        })
        .expect_err("step 1 should fail");
        assert_eq!(
            step1,
            "CUDA provider is not included in the bundled ONNX Runtime"
        );
        assert!(!step1.contains("provider_bridge_ort"));

        // Step 2: Missing sibling provider DLLs.
        let step2 = run_cuda_preflight_with(&ort_dll, true, &search_dirs, |_| {
            panic!("loader probe must never run when step 2 fails")
        })
        .expect_err("step 2 should fail");
        assert!(step2.contains(ORT_PROVIDERS_SHARED_DLL_NAME));
        assert!(step2.contains(ORT_PROVIDERS_CUDA_DLL_NAME));

        // Add sibling DLLs (CUDA provider DLL imports cudart + cudnn + duplicate cudnn + kernel32).
        fs::write(ort_dir.join(ORT_PROVIDERS_SHARED_DLL_NAME), b"stub").expect("shared");
        fs::write(
            ort_dir.join(ORT_PROVIDERS_CUDA_DLL_NAME),
            build_synthetic_pe(
                true,
                &[
                    "KERNEL32.dll",
                    "cudart64_12.dll",
                    "cudnn64_9.dll",
                    "CUDNN64_9.dll",
                ],
            ),
        )
        .expect("cuda provider pe");

        // Step 3: Missing nvcuda.dll driver.
        let step3 = run_cuda_preflight_with(&ort_dll, true, &search_dirs, |_| {
            panic!("loader probe must never run when step 3 fails")
        })
        .expect_err("step 3 should fail");
        assert_eq!(step3, "NVIDIA CUDA driver (nvcuda.dll) not found");

        // Step 4: nvcuda.dll + cudart64_12.dll present, cudnn64_9.dll missing.
        fs::write(sys32.join(NVCUDA_DLL_NAME), b"stub").expect("nvcuda");
        fs::write(cuda_bin.join("cudart64_12.dll"), b"stub").expect("cudart");
        let step4 = run_cuda_preflight_with(&ort_dll, true, &search_dirs, |_| {
            panic!("loader probe must never run when step 4 fails")
        })
        .expect_err("step 4 should fail");
        assert_eq!(
            step4,
            "CUDA provider requires missing runtime libraries: cudnn64_9.dll"
        );
        assert!(!step4.contains("KERNEL32"));
        assert!(!step4.contains("cudart64_12"));
        assert!(!step4.contains("provider_bridge_ort"));

        // Step 5: All DLLs present -> reaches loader probe.
        fs::write(cuda_bin.join("cudnn64_9.dll"), b"stub").expect("cudnn");
        let mut probed = false;
        let step5_ok = run_cuda_preflight_with(&ort_dll, true, &search_dirs, |dll| {
            probed = true;
            assert_eq!(dll, ort_dir.join(ORT_PROVIDERS_CUDA_DLL_NAME));
            Ok(())
        });
        assert!(step5_ok.is_ok());
        assert!(probed);

        let step5_err = run_cuda_preflight_with(&ort_dll, true, &search_dirs, |_| {
            Err("Failed to load onnxruntime_providers_cuda.dll: bad image".to_owned())
        })
        .expect_err("step 5 failure must propagate");
        assert!(step5_err.contains("onnxruntime_providers_cuda.dll"));
    }

    #[test]
    fn cuda_dll_search_dirs_follow_expected_priority_and_ignore_blanks() {
        let dirs = collect_cuda_dll_search_dirs_from(
            Path::new("C:/Audex"),
            Some(Path::new("C:/CUDA/v12.6")),
            &[
                PathBuf::from(""),
                PathBuf::from("   "),
                PathBuf::from("C:/Audex"),
                PathBuf::from("C:/Tools/cuDNN/bin"),
            ],
            Some(Path::new("C:/Windows")),
        );
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("C:/Audex"),
                PathBuf::from("C:/CUDA/v12.6/bin"),
                PathBuf::from("C:/Tools/cuDNN/bin"),
                PathBuf::from("C:/Windows/System32"),
            ]
        );
    }

    #[test]
    fn whisper_fp32_ep_plan_matrix_covers_all_settings_and_invariants() {
        let cuda_err = "CUDA provider requires missing runtime libraries: cudnn64_9.dll";

        for requested in ALL_EPS {
            for cuda_ok in [false, true] {
                for directml_avail in [false, true] {
                    let cuda_res = if cuda_ok { Ok(()) } else { Err(cuda_err) };
                    let plan = resolve_whisper_fp32_ep_plan(requested, cuda_res, directml_avail);

                    // Core invariant from Spike #21: NEVER route merged KV-cache decoder to DML.
                    assert_ne!(
                        plan.decoder.primary_ep,
                        ExecutionProvider::DirectMl,
                        "decoder must NEVER route to DirectML ({requested:?}, cuda_ok={cuda_ok}, dml={directml_avail})"
                    );
                    assert_ne!(plan.encoder.primary_ep, ExecutionProvider::Auto);
                    assert_ne!(plan.decoder.primary_ep, ExecutionProvider::Auto);

                    match (requested, cuda_ok, directml_avail) {
                        (ExecutionProvider::Auto | ExecutionProvider::Cuda, true, _) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cuda);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cuda);
                            assert_eq!(
                                plan.encoder_secondary_ep,
                                directml_avail.then_some(ExecutionProvider::DirectMl)
                            );
                            assert!(plan.preflight_notice.is_none());
                        }
                        (ExecutionProvider::Auto, false, true) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                            assert!(plan.encoder.disable_mem_pattern);
                            assert!(plan.encoder.sequential_execution);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                            // Silent best-provider selection on DirectML-only installs.
                            assert!(plan.preflight_notice.is_none());
                        }
                        (ExecutionProvider::Auto, false, false)
                        | (ExecutionProvider::Cpu, _, _) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cpu);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                            assert!(plan.preflight_notice.is_none());
                        }
                        (ExecutionProvider::DirectMl, _, _) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                            assert!(plan.encoder.fallback_to_cpu);
                            assert!(plan.encoder.disable_mem_pattern);
                            assert!(plan.encoder.sequential_execution);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                            assert!(plan.preflight_notice.is_none());
                        }
                        (ExecutionProvider::Cuda, false, true) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                            let notice = plan
                                .preflight_notice
                                .as_deref()
                                .expect("explicit CUDA failure must emit preflight notice");
                            assert!(notice.len() <= 160, "notice too long: {notice}");
                            assert!(notice.contains("cudnn64_9.dll"));
                            assert!(notice.contains("DirectML Encoder + CPU Decoder"));
                            assert!(!notice.contains("provider_bridge_ort"));
                            assert!(!notice.contains(r"\_work\"));
                        }
                        (ExecutionProvider::Cuda, false, false) => {
                            assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cpu);
                            assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                            let notice = plan
                                .preflight_notice
                                .as_deref()
                                .expect("explicit CUDA failure must emit preflight notice");
                            assert!(notice.len() <= 160, "notice too long: {notice}");
                            assert!(notice.contains("cudnn64_9.dll"));
                            assert!(notice.contains("CPU"));
                            assert!(!notice.contains("provider_bridge_ort"));
                            assert!(!notice.contains(r"\_work\"));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sanitize_ort_error_summary_strips_raw_cpp_paths_and_frames() {
        let raw_bridge = r#"E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548 onnxruntime::ProviderLibrary::Get [ONNXRuntimeError] : 1 : FAIL : LoadLibrary failed with error 126 "" when trying to load "onnxruntime_providers_cuda.dll""#;
        let sanitized = sanitize_ort_error_summary(raw_bridge);
        assert!(!sanitized.contains(r"E:\_work"));
        assert!(!sanitized.contains("provider_bridge_ort"));
        assert!(!sanitized.contains(".cc:"));
        assert!(!sanitized.contains("[ONNXRuntimeError]"));
        assert!(!sanitized.contains("onnxruntime::"));
        assert!(sanitized.contains("onnxruntime_providers_cuda.dll"));
        assert!(sanitized.chars().count() <= MAX_ORT_ERROR_SUMMARY_CHARS);

        let wrapped_model = r"Failed to load ONNX model 'C:\Users\alice\encoder_model.onnx' on DirectML: DXGI device removed";
        assert_eq!(
            sanitize_ort_error_summary(wrapped_model),
            "DXGI device removed"
        );

        let cpp_without_tag = r"E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548 onnxruntime::ProviderLibrary::Get CUDA driver too old";
        assert_eq!(
            sanitize_ort_error_summary(cpp_without_tag),
            "CUDA driver too old"
        );

        assert_eq!(
            sanitize_ort_error_summary(
                r"E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548"
            ),
            "GPU provider unavailable"
        );
    }

    #[cfg(windows)]
    #[test]
    fn probe_cuda_provider_dll_rejects_nonexistent_and_relative_paths_cleanly() {
        let missing_abs = probe_cuda_provider_dll(Path::new(
            r"C:\nonexistent_audex_dir\onnxruntime_providers_cuda.dll",
        ));
        assert!(
            missing_abs.is_err(),
            "nonexistent absolute path must return Err cleanly"
        );

        let missing_rel = probe_cuda_provider_dll(Path::new(
            r"relative_nonexistent\onnxruntime_providers_cuda.dll",
        ));
        assert!(
            missing_rel.is_err(),
            "relative path must return Err cleanly before LoadLibraryExW"
        );

        // Local-drive verbatim paths are stripped; UNC and volume-GUID verbatim paths stay intact.
        assert_eq!(
            strip_verbatim_local_drive_prefix(Path::new(
                r"\\?\C:\Program Files\Audex\onnxruntime_providers_cuda.dll"
            )),
            PathBuf::from(r"C:\Program Files\Audex\onnxruntime_providers_cuda.dll")
        );
        assert_eq!(
            strip_verbatim_local_drive_prefix(Path::new(
                r"\\?\UNC\server\share\onnxruntime_providers_cuda.dll"
            )),
            PathBuf::from(r"\\?\UNC\server\share\onnxruntime_providers_cuda.dll")
        );
        assert_eq!(
            strip_verbatim_local_drive_prefix(Path::new(
                r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\onnxruntime_providers_cuda.dll"
            )),
            PathBuf::from(
                r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\onnxruntime_providers_cuda.dll"
            )
        );
    }

    #[test]
    fn repro_all_catalog_profiles_disable_spinning_and_bound_intra_threads() {
        let assert_bounded_no_spin = |label: &str, plan: &ResolvedEpPlan| {
            assert!(
                plan.disable_spinning,
                "{label}: expected disable_spinning == true"
            );
            assert_eq!(
                plan.inter_threads,
                Some(1),
                "{label}: expected inter_threads == Some(1)"
            );
            assert!(
                plan.intra_threads
                    .is_some_and(|n| (1..=MAX_WORKER_INTRA_THREADS).contains(&n)),
                "{label}: expected intra_threads in Some(1..={MAX_WORKER_INTRA_THREADS}), got {:?}",
                plan.intra_threads
            );
        };

        for profile in default_catalog() {
            for ep in ALL_EPS {
                let plan = resolve_execution_provider(profile.id, ep);
                assert_bounded_no_spin(&format!("{} ({ep:?})", profile.id), &plan);
            }
        }

        for profile_id in [
            WHISPER_FP32_PROFILE_ID,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
        ] {
            for ep in ALL_EPS {
                for cuda_preflight in [Ok(()), Err("missing")] {
                    for directml_available in [true, false] {
                        let fp32 = resolve_whisper_fp32_ep_plan_for_profile(
                            profile_id,
                            ep,
                            cuda_preflight,
                            directml_available,
                        );
                        let ctx = format!(
                            "{profile_id} ({ep:?}, cuda_ok={}, dml={directml_available})",
                            cuda_preflight.is_ok()
                        );
                        assert_bounded_no_spin(&format!("{ctx} encoder"), &fp32.encoder);
                        assert_bounded_no_spin(&format!("{ctx} decoder"), &fp32.decoder);
                    }
                }
            }
        }
    }

    #[rstest]
    fn parakeet_and_canary_int8_profiles_default_to_cpu_and_honor_gpu_overrides(
        #[values(
            PARAKEET_TDT_V2_PROFILE_ID,
            PARAKEET_TDT_V3_PROFILE_ID,
            CANARY_1B_V2_PROFILE_ID
        )]
        profile_id: &str,
        #[values(
            ExecutionProvider::Auto,
            ExecutionProvider::Cpu,
            ExecutionProvider::Cuda,
            ExecutionProvider::DirectMl
        )]
        requested: ExecutionProvider,
    ) {
        let plan = resolve_execution_provider(profile_id, requested);
        assert_eq!(plan.profile_id, profile_id);
        assert!(plan.disable_spinning);
        assert_eq!(plan.inter_threads, Some(1));
        assert!(
            plan.intra_threads
                .is_some_and(|n| (1..=MAX_WORKER_INTRA_THREADS).contains(&n)),
            "{profile_id} ({requested:?}) must bound intra_threads to 1..={MAX_WORKER_INTRA_THREADS}"
        );

        match requested {
            ExecutionProvider::Auto | ExecutionProvider::Cpu => {
                assert_eq!(plan.primary_ep, ExecutionProvider::Cpu);
                assert!(!plan.fallback_to_cpu);
                assert!(!plan.disable_mem_pattern);
                assert!(!plan.sequential_execution);
            }
            ExecutionProvider::Cuda => {
                assert_eq!(plan.primary_ep, ExecutionProvider::Cuda);
                assert!(plan.fallback_to_cpu);
                assert!(!plan.disable_mem_pattern);
                assert!(!plan.sequential_execution);
            }
            ExecutionProvider::DirectMl => {
                assert_eq!(plan.primary_ep, ExecutionProvider::DirectMl);
                assert!(plan.fallback_to_cpu);
                assert!(plan.disable_mem_pattern);
                assert!(plan.sequential_execution);
            }
        }
    }

    #[rstest]
    fn whisper_fp32_profiles_resolve_execution_provider_across_all_settings(
        #[values(
            WHISPER_FP32_PROFILE_ID,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            WHISPER_LARGE_V3_FP32_PROFILE_ID
        )]
        profile_id: &str,
        #[values(
            ExecutionProvider::Auto,
            ExecutionProvider::DirectMl,
            ExecutionProvider::Cuda,
            ExecutionProvider::Cpu
        )]
        requested: ExecutionProvider,
    ) {
        let plan = resolve_execution_provider(profile_id, requested);
        assert_eq!(plan.profile_id, profile_id);
        assert!(plan.disable_spinning);
        assert_eq!(plan.inter_threads, Some(1));
        assert!(
            plan.intra_threads
                .is_some_and(|n| (1..=MAX_WORKER_INTRA_THREADS).contains(&n)),
            "{profile_id} ({requested:?}) must bound intra_threads to 1..={MAX_WORKER_INTRA_THREADS}"
        );

        match requested {
            ExecutionProvider::Auto | ExecutionProvider::DirectMl => {
                assert_eq!(plan.primary_ep, ExecutionProvider::DirectMl);
                assert!(plan.fallback_to_cpu);
                assert!(plan.disable_mem_pattern);
                assert!(plan.sequential_execution);
            }
            ExecutionProvider::Cuda => {
                assert_eq!(plan.primary_ep, ExecutionProvider::Cuda);
                assert!(plan.fallback_to_cpu);
                assert!(!plan.disable_mem_pattern);
                assert!(!plan.sequential_execution);
            }
            ExecutionProvider::Cpu => {
                assert_eq!(plan.primary_ep, ExecutionProvider::Cpu);
                assert!(!plan.fallback_to_cpu);
                assert!(!plan.disable_mem_pattern);
                assert!(!plan.sequential_execution);
            }
        }
    }

    #[rstest]
    fn whisper_fp32_ep_plan_for_profile_enforces_routing_matrix_and_decoder_invariant(
        #[values(
            WHISPER_FP32_PROFILE_ID,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            WHISPER_LARGE_V3_FP32_PROFILE_ID
        )]
        profile_id: &str,
        #[values(
            ExecutionProvider::Auto,
            ExecutionProvider::DirectMl,
            ExecutionProvider::Cuda,
            ExecutionProvider::Cpu
        )]
        requested: ExecutionProvider,
        #[values(false, true)] cuda_ok: bool,
        #[values(false, true)] directml_avail: bool,
    ) {
        let raw_cuda_err = r"E:\_work\1\s\onnxruntime\core\session\provider_bridge_ort.cc:1548 onnxruntime::ProviderLibrary::Get [ONNXRuntimeError] : 1 : FAIL : CUDA provider requires missing runtime libraries: cudnn64_9.dll";
        let cuda_res = if cuda_ok { Ok(()) } else { Err(raw_cuda_err) };
        let plan = resolve_whisper_fp32_ep_plan_for_profile(
            profile_id,
            requested,
            cuda_res,
            directml_avail,
        );

        assert_eq!(plan.encoder.profile_id, profile_id);
        assert_eq!(plan.decoder.profile_id, profile_id);

        // Invariant across ALL FP32 Whisper profiles: NEVER route merged KV-cache decoder to DirectML.
        assert_ne!(
            plan.decoder.primary_ep,
            ExecutionProvider::DirectMl,
            "decoder for {profile_id} must NEVER route to DirectML ({requested:?}, cuda_ok={cuda_ok}, dml={directml_avail})"
        );
        assert_ne!(plan.encoder.primary_ep, ExecutionProvider::Auto);
        assert_ne!(plan.decoder.primary_ep, ExecutionProvider::Auto);
        assert!(plan.encoder.disable_spinning);
        assert!(plan.decoder.disable_spinning);

        match (requested, cuda_ok, directml_avail) {
            (ExecutionProvider::Auto | ExecutionProvider::Cuda, true, _) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cuda);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cuda);
                assert_eq!(
                    plan.encoder_secondary_ep,
                    directml_avail.then_some(ExecutionProvider::DirectMl)
                );
                assert!(plan.preflight_notice.is_none());
            }
            (ExecutionProvider::Auto, false, true) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                assert!(plan.encoder.disable_mem_pattern);
                assert!(plan.encoder.sequential_execution);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                assert!(plan.preflight_notice.is_none());
            }
            (ExecutionProvider::Auto, false, false) | (ExecutionProvider::Cpu, _, _) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cpu);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                assert!(plan.preflight_notice.is_none());
            }
            (ExecutionProvider::DirectMl, _, _) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                assert!(plan.encoder.fallback_to_cpu);
                assert!(plan.encoder.disable_mem_pattern);
                assert!(plan.encoder.sequential_execution);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                assert!(plan.preflight_notice.is_none());
            }
            (ExecutionProvider::Cuda, false, true) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::DirectMl);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                let notice = plan
                    .preflight_notice
                    .as_deref()
                    .expect("explicit CUDA failure must emit preflight notice");
                assert!(notice.len() <= 160, "notice too long: {notice}");
                assert!(notice.contains("cudnn64_9.dll"));
                assert!(notice.contains("DirectML Encoder + CPU Decoder"));
                assert!(!notice.contains("provider_bridge_ort"));
                assert!(!notice.contains(r"\_work\"));
                assert!(!notice.contains("[ONNXRuntimeError]"));
                assert!(!notice.contains("onnxruntime::"));
            }
            (ExecutionProvider::Cuda, false, false) => {
                assert_eq!(plan.encoder.primary_ep, ExecutionProvider::Cpu);
                assert_eq!(plan.decoder.primary_ep, ExecutionProvider::Cpu);
                let notice = plan
                    .preflight_notice
                    .as_deref()
                    .expect("explicit CUDA failure must emit preflight notice");
                assert!(notice.len() <= 160, "notice too long: {notice}");
                assert!(notice.contains("cudnn64_9.dll"));
                assert!(notice.contains("CPU"));
                assert!(!notice.contains("provider_bridge_ort"));
                assert!(!notice.contains(r"\_work\"));
                assert!(!notice.contains("[ONNXRuntimeError]"));
                assert!(!notice.contains("onnxruntime::"));
            }
        }
    }

    #[test]
    fn worker_intra_threads_scales_and_clamps_across_core_counts() {
        let cases = [
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 2),
            (6, 3),
            (8, 4),
            (16, 4),
            (64, 4),
        ];
        for (cores, expected) in cases {
            assert_eq!(
                resolve_worker_intra_threads(cores),
                expected,
                "cores={cores} should resolve to {expected} intra threads"
            );
        }
    }

    #[test]
    fn effective_intra_threads_caps_gpu_host_pool_while_preserving_cpu_fallback_and_single_thread_override()
     {
        let four_thread_dml =
            ResolvedEpPlan::directml_with_cpu_fallback("overlap-convtasnet").with_intra_threads(4);
        assert_eq!(
            effective_intra_threads(&four_thread_dml, ExecutionProvider::DirectMl),
            MAX_GPU_HOST_INTRA_THREADS
        );
        assert_eq!(
            effective_intra_threads(&four_thread_dml, ExecutionProvider::Cuda),
            MAX_GPU_HOST_INTRA_THREADS
        );
        assert_eq!(
            effective_intra_threads(&four_thread_dml, ExecutionProvider::Cpu),
            MAX_WORKER_INTRA_THREADS
        );
        assert_eq!(
            effective_intra_threads(&four_thread_dml, ExecutionProvider::Auto),
            MAX_WORKER_INTRA_THREADS
        );

        let single_thread = four_thread_dml.with_intra_threads(1);
        for ep in ALL_EPS {
            assert_eq!(
                effective_intra_threads(&single_thread, ep),
                1,
                "single-thread override must stay 1 on {ep:?}"
            );
        }

        // Clamping guard on with_intra_threads: 0 -> 1, excessive -> MAX_WORKER_INTRA_THREADS.
        let clamped_low = ResolvedEpPlan::cpu_default("streaming-en").with_intra_threads(0);
        assert_eq!(clamped_low.intra_threads, Some(1));
        let clamped_high = ResolvedEpPlan::cpu_default("streaming-en").with_intra_threads(32);
        assert_eq!(clamped_high.intra_threads, Some(MAX_WORKER_INTRA_THREADS));
    }
}
