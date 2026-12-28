//! Local speech-to-text inference adapter crate (ONNX Runtime: CUDA / `DirectML` / CPU).
//!
//! Houses dynamic ONNX Runtime initialization and per-profile EP routing ([`runtime`]),
//! pure-Rust DSP feature extraction and tokenizers ([`features`]), CPU Silero VAD v6.3
//! and deterministic energy VAD ([`vad`]), two-stage dual-channel speaker diarization and
//! overlap-gated `Conv-TasNet` ([`diarization`]), multi-profile ONNX ASR runners ([`asr`]),
//! the `--inference-worker` stdio server loop ([`worker_server`]), parent↔worker stdio IPC
//! protocol ([`ipc`]), parent-side child worker supervisor ([`worker_client`]), and the
//! isolated user-initiated [`downloader`] module.

pub mod asr;
#[cfg(test)]
mod cuda_archive_sizes;
pub mod cuda_runtime;
pub mod diarization;
pub mod downloader;
pub mod features;
pub mod ipc;
mod proxy;
pub mod runtime;
pub mod vad;
pub mod worker_client;
pub mod worker_server;

use std::sync::Arc;

use audex_core::ports::{AudioFrame, PortError, SpeechRecognizer, TranscriptChunk};
use ort::ep::{CPU, CUDA, DirectML, ExecutionProviderDispatch};
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

pub use asr::{
    ProfileAsrEngine, WHISPER_NOSPEECH_THRESHOLD, decode_sensevoice_ctc_ids,
    has_token_repetition_loop, normalize_zipformer_english_casing, select_whisper_language_token,
    softmax_prob,
};
pub use cuda_runtime::{
    CudaInstallProgress, CudaRuntimeError, CudaRuntimeInstaller, CudaRuntimePackSpec,
    cuda_runtime_dir, delete_cuda_runtime, detect_directml_available, detect_nvidia_driver,
    enumerate_dxgi_adapters, inspect_cuda_runtime_state, inspect_cuda_runtime_state_with_spec,
    is_cuda_runtime_installed, open_runtime_archive, probe_hardware_from_parts,
    probe_local_hardware, verify_cuda_runtime_dir_full, verify_cuda_runtime_dir_full_with_spec,
};
pub use diarization::{
    CONVTASNET_CHUNK_SAMPLES, CONVTASNET_OVERLAP_SAMPLES, DEFAULT_SPEAKER_SIMILARITY_THRESHOLD,
    OverlapSeparator, OverlapState, PYANNOTE_WINDOW_SAMPLES, SpeakerClusterer, SpeakerDiarizer,
    SpeakerEmbedder, SpeakerSegment, SpeakerSegmenter, cosine_similarity,
};
pub use downloader::{
    DownloadError, DownloadProgress, ModelDownloader, delete_installed_profile,
    import_offline_profile, is_profile_installed, is_profile_spec_installed,
    list_installed_profiles, verify_installed_profile, verify_installed_profile_dir,
};
pub use features::{
    FbankConfig, TextTokenizer, WHISPER_CHUNK_SAMPLES, WHISPER_HOP_LENGTH, WHISPER_N_FFT,
    WHISPER_N_FRAMES, WindowKind, apply_cmvn, apply_cmvn_flat, extract_kaldi_fbank,
    extract_kaldi_fbank_flat, extract_whisper_log_mel,
};
pub use ipc::{
    FRAME_KIND_JSON, FRAME_KIND_PCM_AUDIO, IpcAudioChunk, IpcError, MAX_IPC_FRAME_BYTES,
    ParentMessage, WorkerInitConfig, WorkerRequest, WorkerResponse, write_audio_samples,
};
pub use runtime::{
    CANARY_1B_V2_PROFILE_ID, DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID, ENV_AUDEX_ORT_DYLIB_PATH,
    ENV_ORT_DYLIB_PATH, InferenceError, OrtRuntimeLoadInfo, PARAKEET_TDT_V2_PROFILE_ID,
    PARAKEET_TDT_V3_PROFILE_ID, ResolvedEpPlan, SessionBuildResult, WHISPER_FP32_PROFILE_ID,
    WHISPER_LARGE_V3_FP32_PROFILE_ID, WhisperFp32EpPlan, build_session,
    build_session_with_fallback_chain, cuda_preflight_status, ensure_ort_initialized,
    init_ort_for_worker, resolve_convtasnet_ep_plan, resolve_convtasnet_ep_plan_live,
    resolve_execution_provider, resolve_whisper_fp32_ep_plan, resolve_whisper_fp32_ep_plan_live,
    resolve_worker_ort_runtime_path, resolve_worker_ort_runtime_path_with_spec,
    sanitize_ort_error_summary,
};
pub use vad::{EnergyVad, RuntimeVad, SILERO_CONTEXT_SAMPLES, SILERO_FRAME_SAMPLES, SileroVad};
pub use worker_client::{
    ActiveWorkerInfo, AutoCudaInitOutcome, ChildWorkerBackend, WorkerLaunchSpec,
    should_respawn_auto_cuda_worker_on_directml,
};
pub use worker_server::{
    ENV_SYNTHETIC_WORKER, ProductionWorkerFactory, SyntheticWorkerFactory, WorkerEngineFactory,
    WorkerSession, run_stdio_worker_from_env, run_worker_stdio_loop,
};

/// Execution provider preference for ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderKind {
    /// CPU execution provider (default for dynamic INT8 models and Silero VAD).
    #[default]
    Cpu,
    /// Vendor-neutral Windows `DirectML` GPU execution provider.
    DirectMl,
    /// Opt-in user-installed NVIDIA CUDA execution provider.
    Cuda,
}

/// Builds the ordered ONNX Runtime execution provider list for a given preference.
pub fn execution_providers_for(kind: ExecutionProviderKind) -> Vec<ExecutionProviderDispatch> {
    match kind {
        ExecutionProviderKind::Cpu => vec![CPU::default().build()],
        ExecutionProviderKind::DirectMl => {
            vec![DirectML::default().build(), CPU::default().build()]
        }
        ExecutionProviderKind::Cuda => vec![CUDA::default().build(), CPU::default().build()],
    }
}

/// Plans a reusable forward FFT of length `fft_len` for Mel/STFT feature extraction.
pub fn plan_forward_fft(fft_len: usize) -> Arc<dyn Fft<f32>> {
    let mut planner = FftPlanner::<f32>::new();
    planner.plan_fft_forward(fft_len)
}

/// Minimal JSON control envelope retained for lightweight diagnostics and backward compatibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerEnvelope {
    /// Monotonic request identifier.
    pub id: u64,
    /// Command or response kind tag.
    pub kind: String,
}

impl WorkerEnvelope {
    /// Encodes this envelope as a single-line JSON string.
    pub fn to_json_line(&self) -> Result<String, IpcError> {
        Ok(serde_json::to_string(self)?)
    }

    /// Decodes an envelope from a single-line JSON string.
    pub fn from_json_line(line: &str) -> Result<Self, IpcError> {
        Ok(serde_json::from_str(line)?)
    }
}

/// Deterministic in-memory stub implementing [`SpeechRecognizer`].
#[derive(Debug, Clone)]
pub struct StubSpeechRecognizer {
    canned_text: String,
}

impl Default for StubSpeechRecognizer {
    fn default() -> Self {
        Self::new("Audex — Ready")
    }
}

impl StubSpeechRecognizer {
    /// Creates a stub recognizer that emits `canned_text` for every non-empty frame.
    pub fn new(canned_text: impl Into<String>) -> Self {
        Self {
            canned_text: canned_text.into(),
        }
    }
}

impl SpeechRecognizer for StubSpeechRecognizer {
    fn recognize(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, PortError> {
        if frame.samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(TranscriptChunk {
            text: self.canned_text.clone(),
            is_final: true,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_recognizer_handles_empty_and_non_empty_frames() {
        let mut recognizer = StubSpeechRecognizer::new("Hello Audex");

        let empty = AudioFrame {
            samples: Vec::new(),
            sample_rate_hz: 16_000,
        };
        assert!(recognizer.recognize(&empty).expect("empty frame").is_none());

        let populated = AudioFrame {
            samples: vec![0.1_f32; 160],
            sample_rate_hz: 16_000,
        };
        let chunk = recognizer
            .recognize(&populated)
            .expect("populated frame")
            .expect("expected chunk");
        assert_eq!(chunk.text, "Hello Audex");
        assert!(chunk.is_final);
    }

    #[test]
    fn scaffolds_ort_ep_list_fft_planner_and_ipc_json() {
        assert_eq!(execution_providers_for(ExecutionProviderKind::Cpu).len(), 1);
        assert_eq!(
            execution_providers_for(ExecutionProviderKind::DirectMl).len(),
            2
        );
        assert_eq!(
            execution_providers_for(ExecutionProviderKind::Cuda).len(),
            2
        );

        let fft = plan_forward_fft(512);
        assert_eq!(fft.len(), 512);

        let env = WorkerEnvelope {
            id: 1,
            kind: "ping".to_owned(),
        };
        let raw = env.to_json_line().expect("encode worker envelope");
        assert_eq!(
            WorkerEnvelope::from_json_line(&raw).expect("decode worker envelope"),
            env
        );
    }
}
