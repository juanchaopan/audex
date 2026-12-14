//! Local speech-to-text inference adapter crate (ONNX Runtime: CUDA / `DirectML` / CPU).
//!
//! Houses the CPU Silero VAD runtime, parent↔worker stdio IPC protocol ([`ipc`]),
//! parent-side child worker supervisor ([`worker_client`]), FFT spectrogram feature
//! utilities, and the isolated user-initiated [`downloader`] module.

pub mod downloader;
pub mod ipc;
pub mod worker_client;

use std::sync::Arc;

use audex_core::ports::{AudioFrame, PortError, SpeechRecognizer, TranscriptChunk};
use ort::ep::{CPU, CUDA, DirectML, ExecutionProviderDispatch};
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};

pub use downloader::{
    DownloadError, DownloadProgress, ModelDownloader, delete_installed_profile,
    import_offline_profile, is_profile_installed, list_installed_profiles,
};
pub use ipc::{
    FRAME_KIND_JSON, FRAME_KIND_PCM_AUDIO, IpcAudioChunk, IpcError, MAX_IPC_FRAME_BYTES,
    ParentMessage, WorkerRequest, WorkerResponse,
};
pub use worker_client::{ActiveWorkerInfo, ChildWorkerBackend, WorkerLaunchSpec};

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
