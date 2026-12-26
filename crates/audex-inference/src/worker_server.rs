//! `--inference-worker` stdio server loop and engine factories.
//!
//! Reads length-prefixed [`WorkerRequest`] (`0x01`) and [`IpcAudioChunk`] (`0x02`) frames
//! from `stdin` and writes [`WorkerResponse`] (`0x01`) frames to `stdout`.
//!
//! Supports:
//! - [`ProductionWorkerFactory`]: verifies installed model SHA-256 manifests and loads real
//!   ONNX Runtime sessions via [`ProfileAsrEngine`] and [`SpeakerDiarizer`].
//! - [`SyntheticWorkerFactory`]: deterministic zero-download test double activated when
//!   `AUDEX_SYNTHETIC_WORKER=1` or directly in unit/integration/E2E tests.

use std::env;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use audex_core::catalog::{
    ExecutionProvider, MANIFEST_FILE_NAME, ModelKind, OVERLAP_SEPARATION_PROFILE_ID,
    REMOTE_DIARIZATION_PROFILE_ID, find_profile,
};
use audex_core::pipeline::VAD_SUSTAIN_PROB_THRESHOLD;
use audex_core::ports::{AudioSource, SpeakerLabel};
use tracing::{debug, info, warn};

use crate::asr::ProfileAsrEngine;
use crate::cuda_runtime::is_cuda_runtime_installed;
use crate::diarization::SpeakerDiarizer;
use crate::downloader::verify_installed_profile_dir;
use crate::ipc::{
    IpcAudioChunk, ParentMessage, WorkerRequest, WorkerResponse, read_parent_message,
    write_response,
};
use crate::runtime::{
    InferenceError, init_ort_for_worker_with_search_dirs, resolve_execution_provider,
};
use crate::vad::compute_rms;

pub use crate::ipc::WorkerInitConfig;

/// Environment variable that switches [`run_stdio_worker_from_env`] to [`SyntheticWorkerFactory`]
/// for headless integration and E2E tests without multi-hundred-MB model downloads.
pub const ENV_SYNTHETIC_WORKER: &str = "AUDEX_SYNTHETIC_WORKER";

/// Active ASR session running inside the `--inference-worker` process.
pub trait WorkerSession: Send {
    /// Returns the actually active ONNX Runtime execution provider.
    fn active_ep(&self) -> ExecutionProvider;

    /// Returns `true` when dual-channel multi-speaker diarization is active.
    fn diarization_active(&self) -> bool;

    /// Returns `true` when 2-speaker overlap separation (`Conv-TasNet`) is active.
    fn separation_active(&self) -> bool;

    /// Returns an optional English explanation when a GPU execution provider fell back to CPU.
    fn fallback_reason(&self) -> Option<&str> {
        None
    }

    /// Processes a single tagged 16 kHz mono audio chunk and returns zero or more events.
    fn process_audio(
        &mut self,
        chunk: &IpcAudioChunk,
    ) -> Result<Vec<WorkerResponse>, InferenceError>;

    /// Finalizes any buffered partial utterances and resets session state.
    fn flush(&mut self) -> Result<Vec<WorkerResponse>, InferenceError>;
}

/// Factory that constructs a [`WorkerSession`] upon receiving [`WorkerRequest::Init`].
pub trait WorkerEngineFactory: Send {
    /// Creates and initializes a session for `init`.
    fn create_session(
        &mut self,
        init: &WorkerInitConfig,
    ) -> Result<Box<dyn WorkerSession>, InferenceError>;
}

impl WorkerSession for ProfileAsrEngine {
    fn active_ep(&self) -> ExecutionProvider {
        Self::active_ep(self)
    }

    fn diarization_active(&self) -> bool {
        Self::diarization_active(self)
    }

    fn separation_active(&self) -> bool {
        Self::separation_active(self)
    }

    fn fallback_reason(&self) -> Option<&str> {
        Self::fallback_reason(self)
    }

    fn process_audio(
        &mut self,
        chunk: &IpcAudioChunk,
    ) -> Result<Vec<WorkerResponse>, InferenceError> {
        Self::process_audio(self, chunk)
    }

    fn flush(&mut self) -> Result<Vec<WorkerResponse>, InferenceError> {
        Self::flush_session(self)
    }
}

/// Production [`WorkerEngineFactory`] backed by dynamic ONNX Runtime (`ort`),
/// [`ProfileAsrEngine`], and [`SpeakerDiarizer`].
#[derive(Debug, Default, Clone)]
pub struct ProductionWorkerFactory {
    dll_search_dirs: Vec<PathBuf>,
}

impl ProductionWorkerFactory {
    /// Creates a production factory with optional extra directories to search for `onnxruntime.dll`.
    pub fn new(dll_search_dirs: Vec<PathBuf>) -> Self {
        Self { dll_search_dirs }
    }
}

fn verify_dir_if_manifest_present(dir: &Path, profile_id: &str) -> Result<(), InferenceError> {
    let manifest_path = dir.join(MANIFEST_FILE_NAME);
    if !manifest_path.exists() {
        return Ok(());
    }
    let Some(profile) = find_profile(profile_id) else {
        return Err(InferenceError::UnknownProfile {
            profile_id: profile_id.to_owned(),
        });
    };
    verify_installed_profile_dir(dir, profile).map_err(|err| InferenceError::IntegrityCheck {
        path: dir.to_path_buf(),
        reason: err.to_string(),
    })?;
    Ok(())
}

impl WorkerEngineFactory for ProductionWorkerFactory {
    fn create_session(
        &mut self,
        init: &WorkerInitConfig,
    ) -> Result<Box<dyn WorkerSession>, InferenceError> {
        verify_dir_if_manifest_present(&init.model_dir, &init.profile_id)?;
        if init.enable_remote_diarization
            && let Some(dir) = init.diarization_dir.as_deref()
        {
            verify_dir_if_manifest_present(dir, REMOTE_DIARIZATION_PROFILE_ID)?;
        }
        if init.enable_overlap_separation
            && let Some(dir) = init.separation_dir.as_deref()
        {
            verify_dir_if_manifest_present(dir, OVERLAP_SEPARATION_PROFILE_ID)?;
        }

        let load_info = init_ort_for_worker_with_search_dirs(
            init.execution_provider,
            init.runtimes_dir.as_deref(),
            &self.dll_search_dirs,
        )?;
        if load_info.isolated_cuda_runtime {
            info!(
                dll_path = %load_info.dll_path.display(),
                requested_ep = ?init.execution_provider,
                "inference worker loaded isolated CUDA ONNX Runtime"
            );
        }
        let diarizer = SpeakerDiarizer::from_dirs(
            init.enable_remote_diarization,
            init.diarization_dir.as_deref(),
            init.enable_overlap_separation,
            init.separation_dir.as_deref(),
            init.execution_provider,
        )?;
        let engine = ProfileAsrEngine::load(
            &init.profile_id,
            &init.model_dir,
            init.execution_provider,
            diarizer,
        )?;
        Ok(Box::new(engine))
    }
}

/// Deterministic zero-download worker factory for CI, integration, and E2E tests.
#[derive(Debug, Default, Clone)]
pub struct SyntheticWorkerFactory;

impl WorkerEngineFactory for SyntheticWorkerFactory {
    fn create_session(
        &mut self,
        init: &WorkerInitConfig,
    ) -> Result<Box<dyn WorkerSession>, InferenceError> {
        let Some(spec) = find_profile(&init.profile_id) else {
            return Err(InferenceError::UnknownProfile {
                profile_id: init.profile_id.clone(),
            });
        };
        if spec.kind != ModelKind::Asr {
            return Err(InferenceError::UnknownProfile {
                profile_id: init.profile_id.clone(),
            });
        }

        let plan = resolve_execution_provider(&init.profile_id, init.execution_provider);
        let diarization_active = init.enable_remote_diarization && init.diarization_dir.is_some();
        let separation_active =
            diarization_active && init.enable_overlap_separation && init.separation_dir.is_some();

        Ok(Box::new(SyntheticWorkerSession {
            active_ep: plan.primary_ep,
            diarization_active,
            separation_active,
            mic_state: SyntheticSourceState::default(),
            system_state: SyntheticSourceState::default(),
        }))
    }
}

#[derive(Debug, Default)]
struct SyntheticSourceState {
    speech_chunks: usize,
    utterance_index: usize,
    start_timestamp_ms: Option<u64>,
    silent_chunks: usize,
}

struct SyntheticWorkerSession {
    active_ep: ExecutionProvider,
    diarization_active: bool,
    separation_active: bool,
    mic_state: SyntheticSourceState,
    system_state: SyntheticSourceState,
}

impl SyntheticWorkerSession {
    fn speaker_for(&self, source: AudioSource) -> SpeakerLabel {
        if self.diarization_active {
            match source {
                AudioSource::Mic => SpeakerLabel::Speaker(1),
                AudioSource::System => SpeakerLabel::Speaker(2),
            }
        } else {
            source.default_speaker()
        }
    }

    fn flush_source(&mut self, source: AudioSource) -> Option<WorkerResponse> {
        let speaker_label = self.speaker_for(source);
        let state = match source {
            AudioSource::Mic => &mut self.mic_state,
            AudioSource::System => &mut self.system_state,
        };
        if state.speech_chunks == 0 {
            return None;
        }
        state.utterance_index += 1;
        let ts = state.start_timestamp_ms.unwrap_or(0);
        let chunks = state.speech_chunks;
        let idx = state.utterance_index;
        state.speech_chunks = 0;
        state.start_timestamp_ms = None;
        state.silent_chunks = 0;

        let text = match source {
            AudioSource::Mic => format!("Synthetic mic utterance {idx} ({chunks} chunks)."),
            AudioSource::System => format!("Synthetic system utterance {idx} ({chunks} chunks)."),
        };

        Some(WorkerResponse::Final {
            source,
            speaker_label,
            text,
            timestamp_ms: ts,
            overlap: false,
        })
    }
}

impl WorkerSession for SyntheticWorkerSession {
    fn active_ep(&self) -> ExecutionProvider {
        self.active_ep
    }

    fn diarization_active(&self) -> bool {
        self.diarization_active
    }

    fn separation_active(&self) -> bool {
        self.separation_active
    }

    fn process_audio(
        &mut self,
        chunk: &IpcAudioChunk,
    ) -> Result<Vec<WorkerResponse>, InferenceError> {
        if chunk.samples.is_empty() {
            return Ok(Vec::new());
        }

        let rms = compute_rms(&chunk.samples);
        let is_speech = (chunk.vad_speech || chunk.vad_probability >= VAD_SUSTAIN_PROB_THRESHOLD)
            && rms >= 0.015;
        let speaker_label = self.speaker_for(chunk.source);

        let mut responses = Vec::new();
        let should_finalize = {
            let state = match chunk.source {
                AudioSource::Mic => &mut self.mic_state,
                AudioSource::System => &mut self.system_state,
            };
            if is_speech {
                if state.speech_chunks == 0 {
                    state.start_timestamp_ms = Some(chunk.timestamp_ms);
                }
                state.speech_chunks += 1;
                state.silent_chunks = 0;
                let partial_text = match chunk.source {
                    AudioSource::Mic => {
                        format!("Synthetic mic partial ({})", state.speech_chunks)
                    }
                    AudioSource::System => {
                        format!("Synthetic system partial ({})", state.speech_chunks)
                    }
                };
                responses.push(WorkerResponse::Partial {
                    source: chunk.source,
                    speaker_label,
                    text: partial_text,
                    timestamp_ms: state.start_timestamp_ms.unwrap_or(chunk.timestamp_ms),
                    overlap: false,
                });
                false
            } else if state.speech_chunks > 0 {
                state.silent_chunks += 1;
                state.silent_chunks >= 2
            } else {
                false
            }
        };

        if should_finalize && let Some(fin) = self.flush_source(chunk.source) {
            responses.push(fin);
        }

        Ok(responses)
    }

    fn flush(&mut self) -> Result<Vec<WorkerResponse>, InferenceError> {
        let mut responses = Vec::new();
        if let Some(mic) = self.flush_source(AudioSource::Mic) {
            responses.push(mic);
        }
        if let Some(system) = self.flush_source(AudioSource::System) {
            responses.push(system);
        }
        Ok(responses)
    }
}

/// Runs the `--inference-worker` stdin/stdout protocol loop until `Shutdown` or clean parent EOF.
pub fn run_worker_stdio_loop(
    reader: &mut dyn Read,
    writer: &mut dyn Write,
    factory: &mut dyn WorkerEngineFactory,
) -> Result<(), InferenceError> {
    let mut active_session: Option<Box<dyn WorkerSession>> = None;

    while let Some(message) = read_parent_message(reader)? {
        match message {
            ParentMessage::Request(WorkerRequest::Init(init)) => {
                match factory.create_session(&init) {
                    Ok(session) => {
                        let ready = WorkerResponse::Ready {
                            profile_id: init.profile_id,
                            active_ep: session.active_ep(),
                            diarization_active: session.diarization_active(),
                            separation_active: session.separation_active(),
                            fallback_reason: session.fallback_reason().map(str::to_owned),
                        };
                        active_session = Some(session);
                        write_response(writer, &ready)?;
                    }
                    Err(err) => {
                        warn!(error = %err, "worker Init failed");
                        let attempted_isolated_cuda = matches!(
                            init.execution_provider,
                            ExecutionProvider::Auto | ExecutionProvider::Cuda
                        ) && init
                            .runtimes_dir
                            .as_deref()
                            .is_some_and(is_cuda_runtime_installed);
                        let error_resp = error_response_for_init(
                            &err,
                            init.execution_provider,
                            attempted_isolated_cuda,
                        );
                        write_response(writer, &error_resp)?;
                    }
                }
            }
            ParentMessage::Audio(chunk) => {
                let Some(session) = active_session.as_mut() else {
                    write_response(
                        writer,
                        &WorkerResponse::Error {
                            code: "not_initialized".to_owned(),
                            message: "Inference worker received audio before Init.".to_owned(),
                            recoverable: false,
                            fallback_ep: None,
                        },
                    )?;
                    continue;
                };
                match session.process_audio(&chunk) {
                    Ok(events) => {
                        for resp in &events {
                            write_response(writer, resp)?;
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "worker audio processing error");
                        let ep = session.active_ep();
                        let recoverable = ep != ExecutionProvider::Cpu;
                        write_response(
                            writer,
                            &WorkerResponse::Error {
                                code: "inference_error".to_owned(),
                                message: err.to_string(),
                                recoverable,
                                fallback_ep: recoverable.then_some(ExecutionProvider::Cpu),
                            },
                        )?;
                    }
                }
            }
            ParentMessage::Request(WorkerRequest::FlushSession) => {
                if let Some(session) = active_session.as_mut() {
                    match session.flush() {
                        Ok(events) => {
                            for resp in &events {
                                write_response(writer, resp)?;
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "worker flush error");
                            let ep = session.active_ep();
                            let fallback_ep =
                                (ep != ExecutionProvider::Cpu).then_some(ExecutionProvider::Cpu);
                            write_response(
                                writer,
                                &WorkerResponse::Error {
                                    code: "flush_error".to_owned(),
                                    message: err.to_string(),
                                    recoverable: true,
                                    fallback_ep,
                                },
                            )?;
                        }
                    }
                }
                write_response(writer, &WorkerResponse::FlushAck)?;
            }
            ParentMessage::Request(WorkerRequest::Shutdown) => {
                if let Some(mut session) = active_session.take() {
                    match session.flush() {
                        Ok(events) => {
                            for resp in &events {
                                write_response(writer, resp)?;
                            }
                        }
                        Err(err) => {
                            debug!(error = %err, "ignoring flush error during shutdown");
                        }
                    }
                }
                write_response(writer, &WorkerResponse::ShutdownAck)?;
                info!("inference worker shutting down cleanly");
                return Ok(());
            }
        }
    }

    // Parent closed stdin pipe (EOF): exit promptly without running slow ONNX flush
    // into a potentially broken stdout pipe.
    debug!("parent closed stdin pipe; inference worker exiting cleanly");
    Ok(())
}

/// Entrypoint helper for `audex.exe --inference-worker`, locking standard I/O and choosing
/// [`SyntheticWorkerFactory`] when `AUDEX_SYNTHETIC_WORKER=1` or [`ProductionWorkerFactory`] otherwise.
pub fn run_stdio_worker_from_env() -> Result<(), InferenceError> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();

    let use_synthetic = env::var(ENV_SYNTHETIC_WORKER).is_ok_and(|v| v == "1");
    if use_synthetic {
        let mut factory = SyntheticWorkerFactory;
        run_worker_stdio_loop(&mut reader, &mut writer, &mut factory)
    } else {
        let mut factory = ProductionWorkerFactory::default();
        run_worker_stdio_loop(&mut reader, &mut writer, &mut factory)
    }
}

fn error_response_for_init(
    err: &InferenceError,
    requested_ep: ExecutionProvider,
    attempted_isolated_cuda: bool,
) -> WorkerResponse {
    let (code, recoverable) = match err {
        InferenceError::UnknownProfile { .. } => ("unknown_profile", false),
        InferenceError::ModelFileMissing { .. } => ("model_file_missing", false),
        InferenceError::IntegrityCheck { .. } => ("integrity_check_failed", false),
        InferenceError::OrtRuntimeMissing { .. } => ("ort_runtime_missing", false),
        InferenceError::OrtInit { .. } if attempted_isolated_cuda => ("cuda_ort_init_failed", true),
        InferenceError::SessionBuild { ep, .. } if *ep != ExecutionProvider::Cpu => {
            ("ep_init_failed", true)
        }
        _ => (
            "init_failed",
            attempted_isolated_cuda
                || matches!(
                    requested_ep,
                    ExecutionProvider::Cuda | ExecutionProvider::DirectMl
                ),
        ),
    };

    WorkerResponse::Error {
        code: code.to_owned(),
        message: err.to_string(),
        recoverable,
        fallback_ep: recoverable.then_some(ExecutionProvider::Cpu),
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;
    use std::fs;
    use std::io::Cursor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::ipc::{read_worker_response, write_audio_chunk, write_request};

    use super::*;

    fn tone_chunk(source: AudioSource, timestamp_ms: u64) -> IpcAudioChunk {
        let samples: Vec<f32> = (0..1_600)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32 / 16_000.0;
                0.25 * (2.0 * PI * 440.0 * t).sin()
            })
            .collect();
        IpcAudioChunk {
            source,
            timestamp_ms,
            vad_probability: 0.90,
            vad_speech: true,
            samples,
        }
    }

    fn drain_responses(wire: &[u8]) -> Vec<WorkerResponse> {
        let mut cursor = Cursor::new(wire);
        let mut out = Vec::new();
        while let Some(resp) = read_worker_response(&mut cursor).expect("decode response") {
            out.push(resp);
        }
        out
    }

    struct FailingFlushSession {
        flush_called: Arc<AtomicBool>,
    }

    impl WorkerSession for FailingFlushSession {
        fn active_ep(&self) -> ExecutionProvider {
            ExecutionProvider::Cpu
        }
        fn diarization_active(&self) -> bool {
            false
        }
        fn separation_active(&self) -> bool {
            false
        }
        fn process_audio(
            &mut self,
            _chunk: &IpcAudioChunk,
        ) -> Result<Vec<WorkerResponse>, InferenceError> {
            Ok(Vec::new())
        }
        fn flush(&mut self) -> Result<Vec<WorkerResponse>, InferenceError> {
            self.flush_called.store(true, Ordering::Release);
            Err(InferenceError::SessionRun {
                stage: "test_flush",
                reason: "simulated flush failure".to_owned(),
            })
        }
    }

    struct FailingFlushFactory {
        flush_called: Arc<AtomicBool>,
    }

    impl WorkerEngineFactory for FailingFlushFactory {
        fn create_session(
            &mut self,
            _init: &WorkerInitConfig,
        ) -> Result<Box<dyn WorkerSession>, InferenceError> {
            Ok(Box::new(FailingFlushSession {
                flush_called: Arc::clone(&self.flush_called),
            }))
        }
    }

    #[test]
    fn stdio_loop_round_trips_init_mic_system_diarized_flush_ack_and_shutdown() {
        let mut stdin_wire = Vec::new();
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init(WorkerInitConfig {
                profile_id: "streaming-bilingual-zh-en".to_owned(),
                model_dir: PathBuf::from("C:/Models/streaming-bilingual-zh-en"),
                execution_provider: ExecutionProvider::Auto,
                enable_remote_diarization: true,
                enable_overlap_separation: false,
                diarization_dir: Some(PathBuf::from("C:/Models/remote-diarization-pack")),
                separation_dir: None,
                runtimes_dir: None,
            }),
        )
        .expect("write init");

        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Mic, 100)).expect("mic audio");
        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::System, 200))
            .expect("system audio");
        write_request(&mut stdin_wire, &WorkerRequest::FlushSession).expect("write flush");
        write_request(&mut stdin_wire, &WorkerRequest::Shutdown).expect("write shutdown");

        let mut stdout_wire = Vec::new();
        let mut factory = SyntheticWorkerFactory;
        run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
            .expect("stdio loop succeeds");

        let responses = drain_responses(&stdout_wire);
        assert!(matches!(
            &responses[0],
            WorkerResponse::Ready {
                profile_id,
                active_ep: ExecutionProvider::Cpu,
                diarization_active: true,
                separation_active: false,
                fallback_reason: None,
            } if profile_id == "streaming-bilingual-zh-en"
        ));

        assert!(responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Partial {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Speaker(1),
                text,
                ..
            } if text.starts_with("Synthetic mic partial")
        )));
        assert!(responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Partial {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::Speaker(2),
                text,
                ..
            } if text.starts_with("Synthetic system partial")
        )));
        assert!(responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Speaker(1),
                text,
                ..
            } if text.starts_with("Synthetic mic utterance")
        )));
        assert!(responses.iter().any(|r| matches!(
            r,
            WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::Speaker(2),
                text,
                ..
            } if text.starts_with("Synthetic system utterance")
        )));
        assert!(
            responses.contains(&WorkerResponse::FlushAck),
            "expected FlushAck after FlushSession: {responses:?}"
        );
        assert_eq!(responses.last(), Some(&WorkerResponse::ShutdownAck));
    }

    #[test]
    fn synthetic_worker_without_diarization_emits_neutral_mic_and_system_labels() {
        for (enable_remote_diarization, diarization_dir) in [
            (
                false,
                Some(PathBuf::from("C:/Models/remote-diarization-pack")),
            ),
            (true, None),
        ] {
            let mut stdin_wire = Vec::new();
            write_request(
                &mut stdin_wire,
                &WorkerRequest::Init(WorkerInitConfig {
                    profile_id: "streaming-bilingual-zh-en".to_owned(),
                    model_dir: PathBuf::from("C:/Models/streaming-bilingual-zh-en"),
                    execution_provider: ExecutionProvider::Auto,
                    enable_remote_diarization,
                    enable_overlap_separation: false,
                    diarization_dir,
                    separation_dir: None,
                    runtimes_dir: None,
                }),
            )
            .expect("write init");

            write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Mic, 100))
                .expect("mic audio");
            write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::System, 200))
                .expect("system audio");
            write_request(&mut stdin_wire, &WorkerRequest::FlushSession).expect("write flush");
            write_request(&mut stdin_wire, &WorkerRequest::Shutdown).expect("write shutdown");

            let mut stdout_wire = Vec::new();
            let mut factory = SyntheticWorkerFactory;
            run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
                .expect("stdio loop succeeds");

            let responses = drain_responses(&stdout_wire);
            assert!(matches!(
                &responses[0],
                WorkerResponse::Ready {
                    diarization_active: false,
                    separation_active: false,
                    ..
                }
            ));
            assert!(responses.iter().any(|r| matches!(
                r,
                WorkerResponse::Partial {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Mic,
                    text,
                    ..
                } if text.starts_with("Synthetic mic partial")
            )));
            assert!(responses.iter().any(|r| matches!(
                r,
                WorkerResponse::Partial {
                    source: AudioSource::System,
                    speaker_label: SpeakerLabel::System,
                    text,
                    ..
                } if text.starts_with("Synthetic system partial")
            )));
            assert!(responses.iter().any(|r| matches!(
                r,
                WorkerResponse::Final {
                    source: AudioSource::Mic,
                    speaker_label: SpeakerLabel::Mic,
                    text,
                    ..
                } if text.starts_with("Synthetic mic utterance")
            )));
            assert!(responses.iter().any(|r| matches!(
                r,
                WorkerResponse::Final {
                    source: AudioSource::System,
                    speaker_label: SpeakerLabel::System,
                    text,
                    ..
                } if text.starts_with("Synthetic system utterance")
            )));
        }
    }

    #[test]
    fn flush_error_emits_recoverable_error_and_flush_ack_without_killing_worker() {
        let flush_called = Arc::new(AtomicBool::new(false));
        let mut stdin_wire = Vec::new();
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init(WorkerInitConfig {
                profile_id: "streaming-en".to_owned(),
                model_dir: PathBuf::from("C:/Models/streaming-en"),
                execution_provider: ExecutionProvider::Cpu,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            }),
        )
        .expect("init");
        write_request(&mut stdin_wire, &WorkerRequest::FlushSession).expect("flush");
        write_request(&mut stdin_wire, &WorkerRequest::Shutdown).expect("shutdown");

        let mut stdout_wire = Vec::new();
        let mut factory = FailingFlushFactory {
            flush_called: Arc::clone(&flush_called),
        };
        run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
            .expect("worker survives flush error");

        let responses = drain_responses(&stdout_wire);
        assert!(flush_called.load(Ordering::Acquire));
        assert!(matches!(&responses[0], WorkerResponse::Ready { .. }));
        assert!(matches!(
            &responses[1],
            WorkerResponse::Error {
                code,
                recoverable: true,
                ..
            } if code == "flush_error"
        ));
        assert_eq!(responses[2], WorkerResponse::FlushAck);
        assert_eq!(responses[3], WorkerResponse::ShutdownAck);
    }

    #[test]
    fn stdin_eof_exits_cleanly_without_running_flush() {
        let flush_called = Arc::new(AtomicBool::new(false));
        let mut stdin_wire = Vec::new();
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init(WorkerInitConfig {
                profile_id: "streaming-en".to_owned(),
                model_dir: PathBuf::from("C:/Models/streaming-en"),
                execution_provider: ExecutionProvider::Cpu,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            }),
        )
        .expect("init");

        let mut stdout_wire = Vec::new();
        let mut factory = FailingFlushFactory {
            flush_called: Arc::clone(&flush_called),
        };
        run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
            .expect("clean EOF exit");

        assert!(
            !flush_called.load(Ordering::Acquire),
            "parent EOF must not trigger slow session.flush()"
        );
    }

    #[test]
    fn production_factory_rejects_tampered_manifest_directory_before_loading_onnx() {
        let temp = tempfile::tempdir().expect("tempdir");
        let model_dir = temp.path().join("sense-voice-cjk-en");
        fs::create_dir_all(&model_dir).expect("create dir");
        fs::write(model_dir.join(MANIFEST_FILE_NAME), "{ invalid json")
            .expect("write bad manifest");

        let mut factory = ProductionWorkerFactory::default();
        let err = factory
            .create_session(&WorkerInitConfig {
                profile_id: "sense-voice-cjk-en".to_owned(),
                model_dir,
                execution_provider: ExecutionProvider::Cpu,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            })
            .err()
            .expect("corrupt manifest must fail integrity check");
        assert!(matches!(err, InferenceError::IntegrityCheck { .. }));
    }

    #[test]
    fn stdio_loop_reports_structured_error_on_invalid_init_and_audio_before_init() {
        let mut stdin_wire = Vec::new();
        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Mic, 10)).expect("audio");
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init(WorkerInitConfig {
                profile_id: "does-not-exist".to_owned(),
                model_dir: PathBuf::from("C:/Models/none"),
                execution_provider: ExecutionProvider::Auto,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            }),
        )
        .expect("invalid init");
        write_request(&mut stdin_wire, &WorkerRequest::Shutdown).expect("shutdown");

        let mut stdout_wire = Vec::new();
        let mut factory = SyntheticWorkerFactory;
        run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
            .expect("loop handles errors cleanly");

        let responses = drain_responses(&stdout_wire);
        assert_eq!(responses.len(), 3);
        assert!(matches!(
            &responses[0],
            WorkerResponse::Error {
                code,
                recoverable: false,
                ..
            } if code == "not_initialized"
        ));
        assert!(matches!(
            &responses[1],
            WorkerResponse::Error {
                code,
                recoverable: false,
                ..
            } if code == "unknown_profile"
        ));
        assert_eq!(responses[2], WorkerResponse::ShutdownAck);
    }

    #[test]
    fn synthetic_worker_ignores_loud_non_speech_chunks_with_low_vad() {
        let mut factory = SyntheticWorkerFactory;
        let mut session = factory
            .create_session(&WorkerInitConfig {
                profile_id: "streaming-en".to_owned(),
                model_dir: PathBuf::from("C:/Models/streaming-en"),
                execution_provider: ExecutionProvider::Cpu,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            })
            .expect("create synthetic session");

        let mut noise = tone_chunk(AudioSource::Mic, 100);
        noise.vad_probability = 0.05;
        noise.vad_speech = false;
        assert_eq!(
            session
                .process_audio(&noise)
                .expect("process non-speech noise"),
            Vec::new()
        );
        assert_eq!(session.flush().expect("flush"), Vec::new());
    }

    #[test]
    fn synthetic_worker_initializes_and_processes_audio_for_all_four_new_asr_profiles() {
        let cases = [
            ("parakeet-tdt-0.6b-v2-int8", ExecutionProvider::Cpu),
            ("canary-1b-v2-int8", ExecutionProvider::Cpu),
            (
                "distil-whisper-large-v3.5-fp32-gpu",
                ExecutionProvider::DirectMl,
            ),
            ("whisper-large-v3-fp32-gpu", ExecutionProvider::DirectMl),
        ];

        for (profile_id, expected_ep) in cases {
            let mut stdin_wire = Vec::new();
            write_request(
                &mut stdin_wire,
                &WorkerRequest::Init(WorkerInitConfig {
                    profile_id: profile_id.to_owned(),
                    model_dir: PathBuf::from(format!("C:/Models/{profile_id}")),
                    execution_provider: ExecutionProvider::Auto,
                    enable_remote_diarization: false,
                    enable_overlap_separation: false,
                    diarization_dir: None,
                    separation_dir: None,
                    runtimes_dir: None,
                }),
            )
            .expect("write init");
            write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Mic, 100))
                .expect("write mic chunk");
            write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::System, 200))
                .expect("write system chunk");
            write_request(&mut stdin_wire, &WorkerRequest::FlushSession).expect("write flush");
            write_request(&mut stdin_wire, &WorkerRequest::Shutdown).expect("write shutdown");

            let mut stdout_wire = Vec::new();
            let mut factory = SyntheticWorkerFactory;
            run_worker_stdio_loop(&mut Cursor::new(stdin_wire), &mut stdout_wire, &mut factory)
                .expect("stdio loop succeeds");

            let responses = drain_responses(&stdout_wire);
            assert!(
                matches!(
                    &responses[0],
                    WorkerResponse::Ready {
                        profile_id: ready_id,
                        active_ep,
                        diarization_active: false,
                        separation_active: false,
                        fallback_reason: None,
                    } if ready_id == profile_id && *active_ep == expected_ep
                ),
                "unexpected Ready response for {profile_id}: {:?}",
                responses[0]
            );
            assert!(
                responses.iter().any(|r| matches!(
                    r,
                    WorkerResponse::Final {
                        source: AudioSource::Mic,
                        speaker_label: SpeakerLabel::Mic,
                        ..
                    }
                )),
                "expected finalized Mic utterance for {profile_id}: {responses:?}"
            );
            assert!(
                responses.iter().any(|r| matches!(
                    r,
                    WorkerResponse::Final {
                        source: AudioSource::System,
                        speaker_label: SpeakerLabel::System,
                        ..
                    }
                )),
                "expected finalized System utterance for {profile_id}: {responses:?}"
            );
            assert!(responses.contains(&WorkerResponse::FlushAck));
            assert_eq!(responses.last(), Some(&WorkerResponse::ShutdownAck));
        }
    }
}
