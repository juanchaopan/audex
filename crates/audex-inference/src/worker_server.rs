//! `--inference-worker` stdio server loop and engine factories.
//!
//! Reads length-prefixed [`WorkerRequest`] (`0x01`) and [`IpcAudioChunk`] (`0x02`) frames
//! from `stdin` and writes [`WorkerResponse`] (`0x01`) frames to `stdout`.
//!
//! Supports:
//! - [`ProductionWorkerFactory`]: loads real ONNX Runtime sessions via [`ProfileAsrEngine`]
//!   and [`RemoteDiarizer`].
//! - [`SyntheticWorkerFactory`]: deterministic zero-download test double activated when
//!   `AUDEX_SYNTHETIC_WORKER=1` or directly in unit/integration/E2E tests.

use std::env;
use std::io::{self, Read, Write};
use std::path::PathBuf;

use audex_core::catalog::{ExecutionProvider, ModelKind, find_profile};
use audex_core::ports::{AudioSource, SpeakerLabel};
use tracing::{debug, info, warn};

use crate::asr::ProfileAsrEngine;
use crate::diarization::RemoteDiarizer;
use crate::ipc::{
    IpcAudioChunk, ParentMessage, WorkerRequest, WorkerResponse, read_parent_message,
    write_response,
};
use crate::runtime::{InferenceError, ensure_ort_initialized, resolve_execution_provider};
use crate::vad::compute_rms;

/// Environment variable that switches [`run_stdio_worker_from_env`] to [`SyntheticWorkerFactory`]
/// for headless integration and E2E tests without multi-hundred-MB model downloads.
pub const ENV_SYNTHETIC_WORKER: &str = "AUDEX_SYNTHETIC_WORKER";

/// Unpacked worker initialization parameters received in [`WorkerRequest::Init`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerInitConfig {
    pub profile_id: String,
    pub model_dir: PathBuf,
    pub execution_provider: ExecutionProvider,
    pub enable_remote_diarization: bool,
    pub enable_overlap_separation: bool,
    pub diarization_dir: Option<PathBuf>,
    pub separation_dir: Option<PathBuf>,
}

/// Active ASR session running inside the `--inference-worker` process.
pub trait WorkerSession: Send {
    /// Returns the actually active ONNX Runtime execution provider.
    fn active_ep(&self) -> ExecutionProvider;

    /// Returns `true` when remote multi-speaker diarization is active.
    fn diarization_active(&self) -> bool;

    /// Returns `true` when 2-speaker overlap separation (`Conv-TasNet`) is active.
    fn separation_active(&self) -> bool;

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
/// [`ProfileAsrEngine`], and [`RemoteDiarizer`].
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

impl WorkerEngineFactory for ProductionWorkerFactory {
    fn create_session(
        &mut self,
        init: &WorkerInitConfig,
    ) -> Result<Box<dyn WorkerSession>, InferenceError> {
        let _ = ensure_ort_initialized(&self.dll_search_dirs)?;
        let diarizer = RemoteDiarizer::from_dirs(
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
            me_state: SyntheticSourceState::default(),
            remote_state: SyntheticSourceState::default(),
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
    me_state: SyntheticSourceState,
    remote_state: SyntheticSourceState,
}

impl SyntheticWorkerSession {
    fn speaker_for(&self, source: AudioSource) -> SpeakerLabel {
        match source {
            AudioSource::Me => SpeakerLabel::Me,
            AudioSource::Remote if self.diarization_active => SpeakerLabel::RemoteSpeaker(1),
            AudioSource::Remote => SpeakerLabel::Remote,
        }
    }

    fn flush_source(&mut self, source: AudioSource) -> Option<WorkerResponse> {
        let speaker_label = self.speaker_for(source);
        let state = match source {
            AudioSource::Me => &mut self.me_state,
            AudioSource::Remote => &mut self.remote_state,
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
            AudioSource::Me => format!("Synthetic local utterance {idx} ({chunks} chunks)."),
            AudioSource::Remote => format!("Synthetic remote utterance {idx} ({chunks} chunks)."),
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
        let is_speech = rms >= 0.015;
        let speaker_label = self.speaker_for(chunk.source);

        let mut responses = Vec::new();
        let should_finalize = {
            let state = match chunk.source {
                AudioSource::Me => &mut self.me_state,
                AudioSource::Remote => &mut self.remote_state,
            };
            if is_speech {
                if state.speech_chunks == 0 {
                    state.start_timestamp_ms = Some(chunk.timestamp_ms);
                }
                state.speech_chunks += 1;
                state.silent_chunks = 0;
                let partial_text = match chunk.source {
                    AudioSource::Me => format!("Synthetic local partial ({})", state.speech_chunks),
                    AudioSource::Remote => {
                        format!("Synthetic remote partial ({})", state.speech_chunks)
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
        if let Some(me) = self.flush_source(AudioSource::Me) {
            responses.push(me);
        }
        if let Some(remote) = self.flush_source(AudioSource::Remote) {
            responses.push(remote);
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
            ParentMessage::Request(WorkerRequest::Init {
                profile_id,
                model_dir,
                execution_provider,
                enable_remote_diarization,
                enable_overlap_separation,
                diarization_dir,
                separation_dir,
            }) => {
                let init = WorkerInitConfig {
                    profile_id: profile_id.clone(),
                    model_dir,
                    execution_provider,
                    enable_remote_diarization,
                    enable_overlap_separation,
                    diarization_dir,
                    separation_dir,
                };
                match factory.create_session(&init) {
                    Ok(session) => {
                        let ready = WorkerResponse::Ready {
                            profile_id,
                            active_ep: session.active_ep(),
                            diarization_active: session.diarization_active(),
                            separation_active: session.separation_active(),
                        };
                        active_session = Some(session);
                        write_response(writer, &ready)?;
                    }
                    Err(err) => {
                        warn!(error = %err, "worker Init failed");
                        let error_resp = error_response_for_init(&err, execution_provider);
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
                    let events = session.flush()?;
                    for resp in &events {
                        write_response(writer, resp)?;
                    }
                }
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

    // Parent closed stdin pipe (EOF): flush best-effort and exit cleanly.
    if let Some(mut session) = active_session.take()
        && let Ok(events) = session.flush()
    {
        for resp in &events {
            let _ = write_response(writer, resp);
        }
    }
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
) -> WorkerResponse {
    let (code, recoverable) = match err {
        InferenceError::UnknownProfile { .. } => ("unknown_profile", false),
        InferenceError::ModelFileMissing { .. } => ("model_file_missing", false),
        InferenceError::OrtRuntimeMissing { .. } => ("ort_runtime_missing", false),
        InferenceError::SessionBuild { ep, .. } if *ep != ExecutionProvider::Cpu => {
            ("ep_init_failed", true)
        }
        _ => (
            "init_failed",
            matches!(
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
    use std::io::Cursor;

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

    #[test]
    fn stdio_loop_round_trips_init_me_remote_flush_and_shutdown() {
        let mut stdin_wire = Vec::new();
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init {
                profile_id: "streaming-bilingual-zh-en".to_owned(),
                model_dir: PathBuf::from("C:/Models/streaming-bilingual-zh-en"),
                execution_provider: ExecutionProvider::Auto,
                enable_remote_diarization: true,
                enable_overlap_separation: false,
                diarization_dir: Some(PathBuf::from("C:/Models/remote-diarization-pack")),
                separation_dir: None,
            },
        )
        .expect("write init");

        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Me, 100)).expect("me audio");
        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Remote, 200))
            .expect("remote audio");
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
            } if profile_id == "streaming-bilingual-zh-en"
        ));

        let has_me_partial = responses.iter().any(|r| {
            matches!(
                r,
                WorkerResponse::Partial {
                    source: AudioSource::Me,
                    speaker_label: SpeakerLabel::Me,
                    ..
                }
            )
        });
        let has_remote_partial = responses.iter().any(|r| {
            matches!(
                r,
                WorkerResponse::Partial {
                    source: AudioSource::Remote,
                    speaker_label: SpeakerLabel::RemoteSpeaker(1),
                    ..
                }
            )
        });
        let has_me_final = responses.iter().any(|r| {
            matches!(
                r,
                WorkerResponse::Final {
                    source: AudioSource::Me,
                    speaker_label: SpeakerLabel::Me,
                    ..
                }
            )
        });
        let has_remote_final = responses.iter().any(|r| {
            matches!(
                r,
                WorkerResponse::Final {
                    source: AudioSource::Remote,
                    speaker_label: SpeakerLabel::RemoteSpeaker(1),
                    ..
                }
            )
        });

        assert!(has_me_partial, "expected Me partial: {responses:?}");
        assert!(has_remote_partial, "expected Remote partial: {responses:?}");
        assert!(has_me_final, "expected Me final: {responses:?}");
        assert!(has_remote_final, "expected Remote final: {responses:?}");
        assert_eq!(responses.last(), Some(&WorkerResponse::ShutdownAck));
    }

    #[test]
    fn stdio_loop_reports_structured_error_on_invalid_init_and_audio_before_init() {
        let mut stdin_wire = Vec::new();
        // Audio before Init.
        write_audio_chunk(&mut stdin_wire, &tone_chunk(AudioSource::Me, 10)).expect("audio");
        // Invalid profile Init.
        write_request(
            &mut stdin_wire,
            &WorkerRequest::Init {
                profile_id: "does-not-exist".to_owned(),
                model_dir: PathBuf::from("C:/Models/none"),
                execution_provider: ExecutionProvider::Auto,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
            },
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
}
