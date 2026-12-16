//! Dynamic ONNX Runtime (`ort`) loader and per-profile execution provider (EP) router.
//!
//! Enforces the Spike #3 / `.docs/design/rules.md` Section 4 execution provider policy:
//! - `silero-vad-v6.3`: always CPU with 1 intra/inter thread and spin-wait disabled.
//! - Dynamic INT8 ASR profiles and `remote-diarization-pack`: always CPU (`0 MB` VRAM).
//! - `parakeet-tdt-0.6b-v3-int8`: CPU in `Auto` mode; honors explicit `CUDA` or `DirectML`
//!   override with automatic CPU fallback.
//! - `overlap-convtasnet`: `DirectML` (or opt-in `CUDA` if requested) with CPU fallback.
//! - `whisper-base-fp32-gpu`: opt-in `CUDA` with CPU fallback (never routed to `DirectML`).

use std::env;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use audex_core::catalog::{
    DEFAULT_ASR_PROFILE_ID, ExecutionProvider, OVERLAP_SEPARATION_PROFILE_ID,
    REMOTE_DIARIZATION_PROFILE_ID, SILERO_VAD_PROFILE_ID,
};
use audex_core::ports::PortError;
use ort::environment::Environment;
use ort::ep::{CPU, CUDA, DirectML};
use ort::session::Session;
use thiserror::Error;
use tracing::{debug, info, warn};

/// Primary environment variable overriding the `onnxruntime.dll` file or directory path.
pub const ENV_AUDEX_ORT_DYLIB_PATH: &str = "AUDEX_ORT_DYLIB_PATH";

/// Standard `ort` environment variable overriding the `onnxruntime.dll` path.
pub const ENV_ORT_DYLIB_PATH: &str = "ORT_DYLIB_PATH";

const ORT_DLL_NAME: &str = "onnxruntime.dll";
const DIRECTML_DLL_NAME: &str = "DirectML.dll";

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
    /// Optional intra-op thread count override (`Some(1)` for Silero VAD).
    pub intra_threads: Option<usize>,
    /// Optional inter-op thread count override (`Some(1)` for Silero VAD).
    pub inter_threads: Option<usize>,
    /// When `true`, sets `session.intra_op.allow_spinning = "0"` and
    /// `session.inter_op.allow_spinning = "0"` to keep idle CPU <= 2%.
    pub disable_spinning: bool,
    /// Disables memory pattern optimization (required for `DirectML`).
    pub disable_mem_pattern: bool,
    /// Forces sequential execution mode (required for `DirectML` and single-thread VAD).
    pub sequential_execution: bool,
}

impl ResolvedEpPlan {
    pub(crate) fn cpu_default(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_owned(),
            primary_ep: ExecutionProvider::Cpu,
            fallback_to_cpu: false,
            intra_threads: None,
            inter_threads: Some(1),
            disable_spinning: false,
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
            intra_threads: None,
            inter_threads: Some(1),
            disable_spinning: false,
            disable_mem_pattern: false,
            sequential_execution: false,
        }
    }

    fn directml_with_cpu_fallback(profile_id: &str) -> Self {
        Self {
            profile_id: profile_id.to_owned(),
            primary_ep: ExecutionProvider::DirectMl,
            fallback_to_cpu: true,
            intra_threads: None,
            inter_threads: Some(1),
            disable_spinning: false,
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
        "parakeet-tdt-0.6b-v3-int8" => match requested {
            ExecutionProvider::Auto | ExecutionProvider::Cpu => {
                ResolvedEpPlan::cpu_default(profile_id)
            }
            ExecutionProvider::Cuda => ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
            ExecutionProvider::DirectMl => ResolvedEpPlan::directml_with_cpu_fallback(profile_id),
        },
        OVERLAP_SEPARATION_PROFILE_ID => match requested {
            ExecutionProvider::Auto | ExecutionProvider::DirectMl => {
                ResolvedEpPlan::directml_with_cpu_fallback(profile_id)
            }
            ExecutionProvider::Cuda => ResolvedEpPlan::cuda_with_cpu_fallback(profile_id),
            ExecutionProvider::Cpu => ResolvedEpPlan::cpu_default(profile_id),
        },
        "whisper-base-fp32-gpu" => match requested {
            ExecutionProvider::Auto | ExecutionProvider::Cuda => {
                ResolvedEpPlan::cuda_with_cpu_fallback(profile_id)
            }
            // WhisperBeamSearch / autoregressive decoder fails on DirectML; never route to DML.
            ExecutionProvider::DirectMl | ExecutionProvider::Cpu => {
                ResolvedEpPlan::cpu_default(profile_id)
            }
        },
        _ => ResolvedEpPlan::cpu_default(profile_id),
    }
}

struct InitializedOrtRuntime {
    env: Environment,
    dll_path: PathBuf,
}

static ORT_RUNTIME: OnceLock<InitializedOrtRuntime> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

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

/// Returns the initialized shared ONNX Runtime [`Environment`], initializing on demand.
pub(crate) fn ort_environment(dll_search_dirs: &[PathBuf]) -> Result<Environment, InferenceError> {
    Ok(ensure_ort_runtime(dll_search_dirs)?.env.clone())
}

/// Builds an ONNX Runtime [`Session`] for `model_path` using `plan`.
///
/// Attempts `plan.primary_ep` first; if GPU EP initialization fails and `plan.fallback_to_cpu`
/// is enabled, logs a warning and retries on `CPUExecutionProvider`, returning the actually
/// active [`ExecutionProvider`] and a non-empty `fallback_reason` so GPU->CPU fallbacks are
/// never silently swallowed.
pub fn build_session(
    model_path: &Path,
    plan: &ResolvedEpPlan,
) -> Result<SessionBuildResult, InferenceError> {
    if !model_path.is_file() {
        return Err(InferenceError::ModelFileMissing {
            path: model_path.to_path_buf(),
        });
    }

    let env = ort_environment(&[])?;
    match build_session_with_ep(&env, model_path, plan, plan.primary_ep) {
        Ok(session) => Ok(SessionBuildResult {
            session,
            active_ep: plan.primary_ep,
            fallback_reason: None,
        }),
        Err(primary_err) if plan.primary_ep != ExecutionProvider::Cpu && plan.fallback_to_cpu => {
            let reason = format!(
                "{} initialization failed for '{}' ({primary_err}); fell back to CPU",
                plan.primary_ep.display_name(),
                plan.profile_id
            );
            warn!(
                profile_id = %plan.profile_id,
                requested_ep = %plan.primary_ep,
                error = %primary_err,
                "GPU execution provider initialization failed; falling back to CPU"
            );
            let cpu_session =
                build_session_with_ep(&env, model_path, plan, ExecutionProvider::Cpu)?;
            Ok(SessionBuildResult {
                session: cpu_session,
                active_ep: ExecutionProvider::Cpu,
                fallback_reason: Some(reason),
            })
        }
        Err(err) => Err(err),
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

    if let Some(intra) = plan.intra_threads {
        builder = builder.with_intra_threads(intra).map_err(builder_err)?;
    }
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
        ExecutionProvider::DirectMl => vec![DirectML::default().build().error_on_failure()],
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
                assert!(!plan.disable_spinning);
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
    fn whisper_fp32_uses_cuda_on_auto_and_never_routes_to_directml() {
        let auto = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Auto);
        assert_eq!(auto.primary_ep, ExecutionProvider::Cuda);
        assert!(auto.fallback_to_cpu);

        let cuda = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Cuda);
        assert_eq!(cuda.primary_ep, ExecutionProvider::Cuda);
        assert!(cuda.fallback_to_cpu);

        let dml = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::DirectMl);
        assert_eq!(dml.primary_ep, ExecutionProvider::Cpu);
        assert!(!dml.fallback_to_cpu);

        let cpu = resolve_execution_provider("whisper-base-fp32-gpu", ExecutionProvider::Cpu);
        assert_eq!(cpu.primary_ep, ExecutionProvider::Cpu);
        assert!(!cpu.fallback_to_cpu);
    }

    #[test]
    fn every_catalog_profile_resolves_to_concrete_non_auto_ep() {
        let catalog = default_catalog();
        assert_eq!(catalog.len(), 10);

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
}
