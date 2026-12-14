//! Parent-side supervisor for the on-demand `audex.exe --inference-worker` child process.
//!
//! Spawns the inference worker over anonymous stdin/stdout pipes, performs the `Init` -> `Ready`
//! handshake, streams binary PCM audio chunks without blocking indefinitely, handles recoverable
//! GPU/crash fallback to CPU, and guarantees process termination on shutdown or `Drop` so GPU
//! VRAM returns to `0 MB`.

use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audex_core::catalog::{
    ExecutionProvider, OVERLAP_SEPARATION_PROFILE_ID, REMOTE_DIARIZATION_PROFILE_ID,
};
use audex_core::config::AppConfig;
use audex_core::ports::{DualAudioFrame, InferenceBackend, PortError, UtteranceEvent};
use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError};
use tracing::{debug, info, warn};

use crate::downloader::is_profile_installed;
use crate::ipc::{
    IpcAudioChunk, WorkerRequest, WorkerResponse, read_worker_response, write_audio_chunk,
    write_request,
};

/// Default timeout waiting for the child worker's initial `Ready` handshake.
pub const DEFAULT_WORKER_STARTUP_TIMEOUT: Duration = Duration::from_secs(15);

/// Default timeout waiting for graceful `ShutdownAck` + process exit before force-killing.
pub const DEFAULT_WORKER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Default response drain window after sending `FlushSession`.
pub const DEFAULT_WORKER_FLUSH_TIMEOUT: Duration = Duration::from_millis(250);

const RESPONSE_CHANNEL_CAPACITY: usize = 256;
const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(10);
const FLUSH_SETTLE_INTERVAL: Duration = Duration::from_millis(25);

/// Configuration describing how to launch the `--inference-worker` child process.
#[derive(Debug, Clone)]
pub struct WorkerLaunchSpec {
    /// Executable path to spawn (defaults to `std::env::current_exe()`).
    pub executable: PathBuf,
    /// Arguments passed to the executable (defaults to `["--inference-worker"]`).
    pub args: Vec<String>,
    /// Local model cache directory (`%LOCALAPPDATA%\Audex\models`).
    pub cache_dir: PathBuf,
    /// Maximum wait time for the `Init` -> `Ready` handshake.
    pub startup_timeout: Duration,
    /// Maximum wait time for graceful shutdown before force-killing the worker.
    pub shutdown_timeout: Duration,
    /// Maximum wait time draining flushed utterances after `FlushSession`.
    pub flush_timeout: Duration,
    /// Whether child `stderr` inherits the parent's `stderr` (`false` redirects to null).
    pub inherit_stderr: bool,
    /// Additional environment variables passed exclusively to the spawned child process.
    pub env_vars: Vec<(String, String)>,
}

impl WorkerLaunchSpec {
    /// Builds a launch spec targeting the current `audex.exe` executable with `--inference-worker`.
    pub fn current_exe(cache_dir: impl Into<PathBuf>) -> Result<Self, PortError> {
        let executable = std::env::current_exe().map_err(|err| {
            PortError::Inference(format!("failed to resolve current executable path: {err}"))
        })?;
        Ok(Self::custom(
            executable,
            vec!["--inference-worker".to_owned()],
            cache_dir,
        ))
    }

    /// Builds a launch spec targeting an explicit executable and argument list (useful for tests).
    pub fn custom(
        executable: impl Into<PathBuf>,
        args: Vec<String>,
        cache_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            executable: executable.into(),
            args,
            cache_dir: cache_dir.into(),
            startup_timeout: DEFAULT_WORKER_STARTUP_TIMEOUT,
            shutdown_timeout: DEFAULT_WORKER_SHUTDOWN_TIMEOUT,
            flush_timeout: DEFAULT_WORKER_FLUSH_TIMEOUT,
            inherit_stderr: true,
            env_vars: Vec::new(),
        }
    }

    /// Appends an environment variable override for the spawned worker child process.
    #[must_use]
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_vars.push((key.into(), value.into()));
        self
    }

    /// Overrides the startup handshake timeout.
    #[must_use]
    pub fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }

    /// Overrides the graceful shutdown timeout before force-kill.
    #[must_use]
    pub fn with_shutdown_timeout(mut self, timeout: Duration) -> Self {
        self.shutdown_timeout = timeout;
        self
    }

    /// Overrides the `FlushSession` drain window.
    #[must_use]
    pub fn with_flush_timeout(mut self, timeout: Duration) -> Self {
        self.flush_timeout = timeout;
        self
    }

    /// Controls whether child `stderr` is inherited (`true`) or discarded (`false`).
    #[must_use]
    pub fn with_inherit_stderr(mut self, inherit: bool) -> Self {
        self.inherit_stderr = inherit;
        self
    }
}

/// Active worker metadata reported in `WorkerResponse::Ready`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveWorkerInfo {
    /// Loaded ASR profile ID.
    pub profile_id: String,
    /// Effective ONNX Runtime execution provider reported by the worker.
    pub active_ep: ExecutionProvider,
    /// Whether remote multi-speaker diarization is active in the worker.
    pub diarization_active: bool,
    /// Whether 2-speaker overlap separation (`Conv-TasNet`) is active in the worker.
    pub separation_active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerConfigKey {
    profile_id: String,
    requested_ep: ExecutionProvider,
    enable_remote_diarization: bool,
    enable_overlap_separation: bool,
}

impl WorkerConfigKey {
    fn from_config(config: &AppConfig, ep_override: Option<ExecutionProvider>) -> Self {
        Self {
            profile_id: config.active_model_profile.clone(),
            requested_ep: ep_override.unwrap_or(config.execution_provider),
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
        }
    }
}

enum ReaderEvent {
    Response(WorkerResponse),
    Eof,
    Error(String),
}

struct SpawnedProcess {
    handle: Box<dyn ProcessHandle>,
    stdin: Box<dyn Write + Send>,
    stdout: Box<dyn Read + Send>,
}

trait ProcessHandle: Send {
    fn try_wait(&mut self) -> io::Result<bool>;
    fn kill(&mut self) -> io::Result<()>;
    fn wait(&mut self) -> io::Result<()>;
}

trait ProcessLauncher: Send {
    fn spawn(&mut self, spec: &WorkerLaunchSpec) -> Result<SpawnedProcess, PortError>;
}

struct OsProcessHandle {
    child: Child,
}

impl ProcessHandle for OsProcessHandle {
    fn try_wait(&mut self) -> io::Result<bool> {
        Ok(self.child.try_wait()?.is_some())
    }

    fn kill(&mut self) -> io::Result<()> {
        self.child.kill()
    }

    fn wait(&mut self) -> io::Result<()> {
        let _ = self.child.wait()?;
        Ok(())
    }
}

struct OsProcessLauncher;

impl ProcessLauncher for OsProcessLauncher {
    fn spawn(&mut self, spec: &WorkerLaunchSpec) -> Result<SpawnedProcess, PortError> {
        let stderr_cfg = if spec.inherit_stderr {
            Stdio::inherit()
        } else {
            Stdio::null()
        };
        let mut cmd = Command::new(&spec.executable);
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr_cfg);
        for (key, value) in &spec.env_vars {
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().map_err(|err| {
            PortError::Inference(format!(
                "failed to spawn inference worker '{}': {err}",
                spec.executable.display()
            ))
        })?;

        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PortError::Inference(
                "inference worker stdin pipe unavailable".to_owned(),
            ));
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(PortError::Inference(
                "inference worker stdout pipe unavailable".to_owned(),
            ));
        };

        Ok(SpawnedProcess {
            handle: Box::new(OsProcessHandle { child }),
            stdin: Box::new(stdin),
            stdout: Box::new(stdout),
        })
    }
}

struct ActiveWorker {
    handle: Box<dyn ProcessHandle>,
    stdin: Option<Box<dyn Write + Send>>,
    responses_rx: Receiver<ReaderEvent>,
    exited: Arc<AtomicBool>,
    reader_thread: Option<JoinHandle<()>>,
    config_key: WorkerConfigKey,
    info: ActiveWorkerInfo,
}

impl ActiveWorker {
    fn is_alive(&self) -> bool {
        !self.exited.load(Ordering::Acquire)
    }

    fn terminate(mut self, shutdown_timeout: Duration, send_shutdown: bool) {
        if send_shutdown && let Some(stdin) = self.stdin.as_mut() {
            let _ = write_request(stdin, &WorkerRequest::Shutdown);
        }
        // Always close stdin so the child observes EOF even if it missed the Shutdown frame.
        self.stdin = None;

        let mut process_exited = matches!(self.handle.try_wait(), Ok(true));

        if send_shutdown && !process_exited {
            let deadline = Instant::now() + shutdown_timeout;
            let mut ack_received = false;

            while Instant::now() < deadline {
                if !ack_received {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let slice = remaining.min(SHUTDOWN_POLL_INTERVAL);
                    match self.responses_rx.recv_timeout(slice) {
                        Ok(
                            ReaderEvent::Response(WorkerResponse::ShutdownAck) | ReaderEvent::Eof,
                        )
                        | Err(RecvTimeoutError::Disconnected) => {
                            ack_received = true;
                        }
                        Ok(ReaderEvent::Error(err)) => {
                            warn!(error = %err, "worker IPC error while waiting for ShutdownAck");
                            ack_received = true;
                        }
                        Ok(ReaderEvent::Response(_)) | Err(RecvTimeoutError::Timeout) => {}
                    }
                }

                match self.handle.try_wait() {
                    Ok(true) => {
                        process_exited = true;
                        break;
                    }
                    Ok(false) => {
                        if ack_received {
                            thread::sleep(SHUTDOWN_POLL_INTERVAL);
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to poll worker exit status");
                        break;
                    }
                }
            }
        }

        if !process_exited && !matches!(self.handle.try_wait(), Ok(true)) {
            warn!("inference worker did not exit cleanly; forcing termination");
            let _ = self.handle.kill();
            let _ = self.handle.wait();
        }
        self.exited.store(true, Ordering::Release);

        drop(self.responses_rx);
        if let Some(reader) = self.reader_thread.take() {
            let _ = reader.join();
        }
    }
}

/// Parent-side [`InferenceBackend`] supervising an on-demand `--inference-worker` child process.
pub struct ChildWorkerBackend {
    spec: WorkerLaunchSpec,
    launcher: Box<dyn ProcessLauncher>,
    worker: Option<ActiveWorker>,
    last_config: Option<AppConfig>,
    cpu_fallback_active: bool,
    last_fallback_reason: Option<String>,
}

impl std::fmt::Debug for ChildWorkerBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChildWorkerBackend")
            .field("spec", &self.spec)
            .field("running", &self.is_worker_running())
            .field("cpu_fallback_active", &self.cpu_fallback_active)
            .field("last_fallback_reason", &self.last_fallback_reason)
            .finish_non_exhaustive()
    }
}

impl ChildWorkerBackend {
    /// Creates a new supervisor that spawns the child process described by `spec`.
    pub fn new(spec: WorkerLaunchSpec) -> Self {
        Self::with_launcher(spec, Box::new(OsProcessLauncher))
    }

    fn with_launcher(spec: WorkerLaunchSpec, launcher: Box<dyn ProcessLauncher>) -> Self {
        Self {
            spec,
            launcher,
            worker: None,
            last_config: None,
            cpu_fallback_active: false,
            last_fallback_reason: None,
        }
    }

    /// Returns the configured [`WorkerLaunchSpec`].
    pub fn launch_spec(&self) -> &WorkerLaunchSpec {
        &self.spec
    }

    /// Returns metadata reported by the currently running worker, if any.
    pub fn active_info(&self) -> Option<&ActiveWorkerInfo> {
        self.worker.as_ref().map(|w| &w.info)
    }

    /// Returns the most recent CPU fallback reason, if a GPU error or worker crash occurred.
    pub fn last_fallback_reason(&self) -> Option<&str> {
        self.last_fallback_reason.as_deref()
    }

    /// Takes and clears the most recent fallback notification message, if any.
    pub fn take_fallback_reason(&mut self) -> Option<String> {
        self.last_fallback_reason.take()
    }

    fn build_init_request(&self, config: &AppConfig, ep: ExecutionProvider) -> WorkerRequest {
        let model_dir = self.spec.cache_dir.join(&config.active_model_profile);
        let diarization_dir = if config.enable_remote_diarization
            && is_profile_installed(&self.spec.cache_dir, REMOTE_DIARIZATION_PROFILE_ID)
        {
            Some(self.spec.cache_dir.join(REMOTE_DIARIZATION_PROFILE_ID))
        } else {
            None
        };
        let separation_dir = if config.enable_overlap_separation
            && is_profile_installed(&self.spec.cache_dir, OVERLAP_SEPARATION_PROFILE_ID)
        {
            Some(self.spec.cache_dir.join(OVERLAP_SEPARATION_PROFILE_ID))
        } else {
            None
        };

        WorkerRequest::Init {
            profile_id: config.active_model_profile.clone(),
            model_dir,
            execution_provider: ep,
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
            diarization_dir,
            separation_dir,
        }
    }

    fn spawn_pending_worker(
        &mut self,
        config: &AppConfig,
        requested_ep: ExecutionProvider,
    ) -> Result<ActiveWorker, PortError> {
        let spawned = self.launcher.spawn(&self.spec)?;
        let (tx, rx) = crossbeam_channel::bounded::<ReaderEvent>(RESPONSE_CHANNEL_CAPACITY);
        let exited = Arc::new(AtomicBool::new(false));
        let exited_reader = Arc::clone(&exited);

        let mut stdout = spawned.stdout;
        let reader_thread = thread::Builder::new()
            .name("audex-worker-stdout".to_owned())
            .spawn(move || {
                loop {
                    match read_worker_response(&mut stdout) {
                        Ok(Some(resp)) => {
                            if tx.send(ReaderEvent::Response(resp)).is_err() {
                                break;
                            }
                        }
                        Ok(None) => {
                            exited_reader.store(true, Ordering::Release);
                            let _ = tx.send(ReaderEvent::Eof);
                            break;
                        }
                        Err(err) => {
                            exited_reader.store(true, Ordering::Release);
                            let _ = tx.send(ReaderEvent::Error(err.to_string()));
                            break;
                        }
                    }
                }
            })
            .map_err(|err| {
                PortError::Inference(format!(
                    "failed to spawn worker stdout reader thread: {err}"
                ))
            })?;

        Ok(ActiveWorker {
            handle: spawned.handle,
            stdin: Some(spawned.stdin),
            responses_rx: rx,
            exited,
            reader_thread: Some(reader_thread),
            config_key: WorkerConfigKey::from_config(config, Some(requested_ep)),
            info: ActiveWorkerInfo {
                profile_id: config.active_model_profile.clone(),
                active_ep: requested_ep,
                diarization_active: false,
                separation_active: false,
            },
        })
    }

    fn spawn_and_handshake(
        &mut self,
        config: &AppConfig,
        requested_ep: ExecutionProvider,
        allow_fallback: bool,
    ) -> Result<(), PortError> {
        let mut pending = self.spawn_pending_worker(config, requested_ep)?;

        let init_req = self.build_init_request(config, requested_ep);
        let write_res = pending
            .stdin
            .as_mut()
            .expect("stdin present")
            .write_request_and_flush(&init_req);
        if let Err(err) = write_res {
            pending.terminate(self.spec.shutdown_timeout, false);
            return Err(PortError::Inference(format!(
                "failed to send Init to inference worker: {err}"
            )));
        }

        match pending.responses_rx.recv_timeout(self.spec.startup_timeout) {
            Ok(ReaderEvent::Response(WorkerResponse::Ready {
                profile_id,
                active_ep,
                diarization_active,
                separation_active,
            })) => {
                pending.info = ActiveWorkerInfo {
                    profile_id,
                    active_ep,
                    diarization_active,
                    separation_active,
                };
                info!(
                    profile_id = %pending.info.profile_id,
                    active_ep = %pending.info.active_ep,
                    diarization = pending.info.diarization_active,
                    separation = pending.info.separation_active,
                    "inference worker ready"
                );
                self.worker = Some(pending);
                Ok(())
            }
            Ok(ReaderEvent::Response(WorkerResponse::Error {
                code,
                message,
                recoverable,
                fallback_ep,
            })) => {
                pending.terminate(self.spec.shutdown_timeout, true);
                if allow_fallback
                    && recoverable
                    && let Some(next_ep) = fallback_ep
                    && next_ep != requested_ep
                {
                    let reason = format!("{message} (falling back to {})", next_ep.display_name());
                    warn!(code = %code, reason = %reason, "restarting inference worker with fallback EP");
                    self.last_fallback_reason = Some(reason);
                    if next_ep == ExecutionProvider::Cpu {
                        self.cpu_fallback_active = true;
                    }
                    return self.spawn_and_handshake(config, next_ep, false);
                }
                Err(PortError::Inference(format!(
                    "inference worker init failed ({code}): {message}"
                )))
            }
            Ok(ReaderEvent::Response(other)) => {
                pending.terminate(self.spec.shutdown_timeout, true);
                Err(PortError::Inference(format!(
                    "unexpected response from inference worker during init: {other:?}"
                )))
            }
            Ok(ReaderEvent::Eof) | Err(RecvTimeoutError::Disconnected) => {
                pending.terminate(self.spec.shutdown_timeout, false);
                Err(PortError::Inference(
                    "inference worker exited before reporting Ready".to_owned(),
                ))
            }
            Ok(ReaderEvent::Error(err)) => {
                pending.terminate(self.spec.shutdown_timeout, false);
                Err(PortError::Inference(format!(
                    "inference worker IPC error during init: {err}"
                )))
            }
            Err(RecvTimeoutError::Timeout) => {
                pending.terminate(self.spec.shutdown_timeout, false);
                Err(PortError::Inference(format!(
                    "inference worker timed out after {} ms waiting for Ready",
                    self.spec.startup_timeout.as_millis()
                )))
            }
        }
    }

    fn recover_on_cpu_fallback(&mut self, cause: &str) -> Result<(), PortError> {
        self.drop_active_worker(false);

        if self.cpu_fallback_active {
            return Err(PortError::Inference(format!(
                "inference worker failed after CPU fallback: {cause}"
            )));
        }
        let Some(config) = self.last_config.clone() else {
            return Err(PortError::Inference(format!(
                "inference worker failed with no active configuration: {cause}"
            )));
        };

        let reason = format!("{cause}; restarted inference worker on CPU fallback");
        warn!(reason = %reason, "recovering inference worker on CPU");
        self.cpu_fallback_active = true;
        self.last_fallback_reason = Some(reason);
        self.spawn_and_handshake(&config, ExecutionProvider::Cpu, false)
    }

    fn drop_active_worker(&mut self, send_shutdown: bool) {
        if let Some(worker) = self.worker.take() {
            worker.terminate(self.spec.shutdown_timeout, send_shutdown);
        }
    }

    fn drain_available_responses(
        &mut self,
        events: &mut Vec<UtteranceEvent>,
    ) -> Result<Option<RecoveryAction>, PortError> {
        let Some(worker) = self.worker.as_mut() else {
            return Ok(None);
        };

        loop {
            match worker.responses_rx.try_recv() {
                Ok(ReaderEvent::Response(resp)) => match resp {
                    WorkerResponse::Partial { .. } | WorkerResponse::Final { .. } => {
                        if let Some(evt) = resp.into_utterance_event() {
                            events.push(evt);
                        }
                    }
                    WorkerResponse::Error {
                        code,
                        message,
                        recoverable,
                        fallback_ep,
                    } => {
                        if recoverable
                            && let Some(next_ep) = fallback_ep
                            && next_ep != worker.info.active_ep
                        {
                            return Ok(Some(RecoveryAction::FallbackEp {
                                ep: next_ep,
                                reason: format!("{message} ({code})"),
                            }));
                        }
                        return Err(PortError::Inference(format!(
                            "inference worker error ({code}): {message}"
                        )));
                    }
                    WorkerResponse::Ready { .. } | WorkerResponse::ShutdownAck => {}
                },
                Ok(ReaderEvent::Eof) | Err(TryRecvError::Disconnected) => {
                    return Ok(Some(RecoveryAction::Crash(
                        "inference worker process exited unexpectedly".to_owned(),
                    )));
                }
                Ok(ReaderEvent::Error(err)) => {
                    return Ok(Some(RecoveryAction::Crash(format!(
                        "inference worker IPC error: {err}"
                    ))));
                }
                Err(TryRecvError::Empty) => return Ok(None),
            }
        }
    }
}

enum RecoveryAction {
    Crash(String),
    FallbackEp {
        ep: ExecutionProvider,
        reason: String,
    },
}

trait WriteRequestExt {
    fn write_request_and_flush(&mut self, req: &WorkerRequest) -> Result<(), crate::ipc::IpcError>;
}

impl WriteRequestExt for Box<dyn Write + Send> {
    fn write_request_and_flush(&mut self, req: &WorkerRequest) -> Result<(), crate::ipc::IpcError> {
        write_request(self.as_mut(), req)
    }
}

impl InferenceBackend for ChildWorkerBackend {
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError> {
        let effective_ep = if self.cpu_fallback_active {
            ExecutionProvider::Cpu
        } else {
            config.execution_provider
        };
        let desired_key = WorkerConfigKey::from_config(config, Some(effective_ep));

        if let Some(worker) = self.worker.as_mut() {
            let exited = matches!(worker.handle.try_wait(), Ok(true)) || !worker.is_alive();
            if !exited && worker.config_key == desired_key {
                self.last_config = Some(config.clone());
                return Ok(());
            }

            if exited {
                self.drop_active_worker(false);
            } else {
                // Config changed live (e.g., user switched active profile or EP):
                // reset CPU fallback flag when user explicitly changed config.
                if self.last_config.as_ref().is_some_and(|prev| {
                    prev.active_model_profile != config.active_model_profile
                        || prev.execution_provider != config.execution_provider
                }) {
                    self.cpu_fallback_active = false;
                }
                let _ = self.flush_session();
                self.drop_active_worker(true);
            }
        }

        let start_ep = if self.cpu_fallback_active {
            ExecutionProvider::Cpu
        } else {
            config.execution_provider
        };
        self.last_config = Some(config.clone());
        self.spawn_and_handshake(config, start_ep, true)
    }

    fn process_frame(&mut self, frame: &DualAudioFrame) -> Result<Vec<UtteranceEvent>, PortError> {
        let chunk = IpcAudioChunk {
            source: frame.source,
            timestamp_ms: frame.timestamp_ms,
            samples: frame.samples.clone(),
        };

        let write_result = {
            let Some(worker) = self.worker.as_mut() else {
                return Err(PortError::Inference(
                    "inference worker is not running".to_owned(),
                ));
            };
            let Some(stdin) = worker.stdin.as_mut() else {
                return Err(PortError::Inference(
                    "inference worker stdin is closed".to_owned(),
                ));
            };
            write_audio_chunk(stdin.as_mut(), &chunk)
        };

        if let Err(err) = write_result {
            self.recover_on_cpu_fallback(&format!("worker stdin write failed: {err}"))?;
            let worker = self.worker.as_mut().ok_or_else(|| {
                PortError::Inference("inference worker unavailable after recovery".to_owned())
            })?;
            let stdin = worker.stdin.as_mut().ok_or_else(|| {
                PortError::Inference("inference worker stdin unavailable after recovery".to_owned())
            })?;
            write_audio_chunk(stdin.as_mut(), &chunk).map_err(|retry_err| {
                PortError::Inference(format!(
                    "failed to send audio frame after CPU fallback recovery: {retry_err}"
                ))
            })?;
        }

        let mut events = Vec::new();
        let recovery = match self.drain_available_responses(&mut events) {
            Ok(action) => action,
            Err(err) => {
                self.drop_active_worker(true);
                return Err(err);
            }
        };

        if let Some(action) = recovery {
            match action {
                RecoveryAction::Crash(cause) => {
                    self.recover_on_cpu_fallback(&cause)?;
                }
                RecoveryAction::FallbackEp { ep, reason } => {
                    self.drop_active_worker(true);
                    let config = self.last_config.clone().ok_or_else(|| {
                        PortError::Inference(format!(
                            "worker fallback requested without config: {reason}"
                        ))
                    })?;
                    let msg = format!("{reason} (falling back to {})", ep.display_name());
                    warn!(reason = %msg, "switching inference worker to fallback EP");
                    self.last_fallback_reason = Some(msg);
                    if ep == ExecutionProvider::Cpu {
                        self.cpu_fallback_active = true;
                    }
                    self.spawn_and_handshake(&config, ep, false)?;
                }
            }
        }

        Ok(events)
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        if self.worker.is_none() {
            return Ok(Vec::new());
        }

        {
            let worker = self.worker.as_mut().expect("checked above");
            if let Some(stdin) = worker.stdin.as_mut()
                && let Err(err) = write_request(stdin.as_mut(), &WorkerRequest::FlushSession)
            {
                debug!(error = %err, "failed to send FlushSession to worker");
                self.drop_active_worker(false);
                return Err(PortError::Inference(format!(
                    "failed to flush inference worker: {err}"
                )));
            }
        }

        let mut events = Vec::new();
        let deadline = Instant::now() + self.spec.flush_timeout;
        let mut received_any = false;

        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            let wait_for = if received_any {
                remaining.min(FLUSH_SETTLE_INTERVAL)
            } else {
                remaining
            };

            let next = {
                let Some(worker) = self.worker.as_ref() else {
                    break;
                };
                worker.responses_rx.recv_timeout(wait_for)
            };

            match next {
                Ok(ReaderEvent::Response(resp)) => {
                    received_any = true;
                    match resp {
                        WorkerResponse::Partial { .. } | WorkerResponse::Final { .. } => {
                            if let Some(evt) = resp.into_utterance_event() {
                                events.push(evt);
                            }
                        }
                        WorkerResponse::Error { code, message, .. } => {
                            return Err(PortError::Inference(format!(
                                "inference worker error during flush ({code}): {message}"
                            )));
                        }
                        WorkerResponse::Ready { .. } | WorkerResponse::ShutdownAck => break,
                    }
                }
                Ok(ReaderEvent::Eof)
                | Err(RecvTimeoutError::Disconnected | RecvTimeoutError::Timeout) => break,
                Ok(ReaderEvent::Error(err)) => {
                    self.drop_active_worker(false);
                    return Err(PortError::Inference(format!(
                        "inference worker IPC error during flush: {err}"
                    )));
                }
            }
        }

        Ok(events)
    }

    fn shutdown_worker(&mut self) -> Result<(), PortError> {
        self.drop_active_worker(true);
        Ok(())
    }

    fn is_worker_running(&self) -> bool {
        self.worker.as_ref().is_some_and(ActiveWorker::is_alive)
    }
}

impl Drop for ChildWorkerBackend {
    fn drop(&mut self) {
        let _ = self.shutdown_worker();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use audex_core::ports::{AudioSource, SpeakerLabel};

    use crate::ipc::{ParentMessage, read_parent_message, write_response};

    use super::*;

    /// In-memory byte pipe connecting `Write` -> `Read` across threads cleanly.
    struct PipeState {
        buf: VecDeque<u8>,
        closed: bool,
    }

    #[derive(Clone)]
    struct PipeShared {
        inner: Arc<(Mutex<PipeState>, std::sync::Condvar)>,
    }

    impl PipeShared {
        fn pair() -> (PipeWriter, PipeReader) {
            let shared = Self {
                inner: Arc::new((
                    Mutex::new(PipeState {
                        buf: VecDeque::new(),
                        closed: false,
                    }),
                    std::sync::Condvar::new(),
                )),
            };
            (
                PipeWriter {
                    shared: shared.clone(),
                },
                PipeReader { shared },
            )
        }
    }

    struct PipeWriter {
        shared: PipeShared,
    }

    impl Write for PipeWriter {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            let (lock, cv) = &*self.shared.inner;
            let mut state = lock.lock().expect("pipe lock");
            if state.closed {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe closed"));
            }
            state.buf.extend(data);
            cv.notify_all();
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for PipeWriter {
        fn drop(&mut self) {
            let (lock, cv) = &*self.shared.inner;
            let mut state = lock.lock().expect("pipe lock");
            state.closed = true;
            cv.notify_all();
        }
    }

    struct PipeReader {
        shared: PipeShared,
    }

    impl Read for PipeReader {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            let (lock, cv) = &*self.shared.inner;
            let mut state = lock.lock().expect("pipe lock");
            while state.buf.is_empty() && !state.closed {
                state = cv.wait(state).expect("pipe condvar");
            }
            if state.buf.is_empty() && state.closed {
                return Ok(0);
            }
            let n = out.len().min(state.buf.len());
            for byte in out.iter_mut().take(n) {
                *byte = state.buf.pop_front().expect("non-empty");
            }
            Ok(n)
        }
    }

    struct MockProcessHandle {
        done: Arc<AtomicBool>,
        killed: Arc<AtomicBool>,
        worker_thread: Option<JoinHandle<()>>,
    }

    impl ProcessHandle for MockProcessHandle {
        fn try_wait(&mut self) -> io::Result<bool> {
            Ok(self.done.load(Ordering::Acquire))
        }

        fn kill(&mut self) -> io::Result<()> {
            self.killed.store(true, Ordering::Release);
            self.done.store(true, Ordering::Release);
            Ok(())
        }

        fn wait(&mut self) -> io::Result<()> {
            if let Some(handle) = self.worker_thread.take() {
                let _ = handle.join();
            }
            self.done.store(true, Ordering::Release);
            Ok(())
        }
    }

    impl Drop for MockProcessHandle {
        fn drop(&mut self) {
            if let Some(handle) = self.worker_thread.take() {
                let _ = handle.join();
            }
        }
    }

    #[derive(Clone, Copy)]
    enum MockBehavior {
        NormalEcho,
        FailGpuOnceThenCpu,
        CrashOnFirstAudioThenCpu,
        IgnoreShutdown,
    }

    struct MockLauncher {
        behavior: MockBehavior,
        spawn_count: Arc<std::sync::atomic::AtomicUsize>,
        last_killed: Arc<AtomicBool>,
    }

    impl MockLauncher {
        fn new(behavior: MockBehavior, spawn_count: Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                behavior,
                spawn_count,
                last_killed: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    impl ProcessLauncher for MockLauncher {
        fn spawn(&mut self, _spec: &WorkerLaunchSpec) -> Result<SpawnedProcess, PortError> {
            let attempt = self.spawn_count.fetch_add(1, Ordering::SeqCst);
            let (parent_tx, mut worker_rx) = PipeShared::pair();
            let (mut worker_tx, parent_rx) = PipeShared::pair();
            let done = Arc::new(AtomicBool::new(false));
            let done_clone = Arc::clone(&done);
            let killed = Arc::clone(&self.last_killed);
            let killed_worker = Arc::clone(&killed);
            let behavior = self.behavior;

            let worker_thread = thread::spawn(move || {
                let mut buffered_text: Option<String> = None;

                while let Ok(Some(msg)) = read_parent_message(&mut worker_rx) {
                    match msg {
                        ParentMessage::Request(WorkerRequest::Init {
                            profile_id,
                            execution_provider,
                            ..
                        }) => {
                            if matches!(behavior, MockBehavior::FailGpuOnceThenCpu)
                                && attempt == 0
                                && execution_provider != ExecutionProvider::Cpu
                            {
                                let _ = write_response(
                                    &mut worker_tx,
                                    &WorkerResponse::Error {
                                        code: "dml_failed".to_owned(),
                                        message: "DirectML device unavailable".to_owned(),
                                        recoverable: true,
                                        fallback_ep: Some(ExecutionProvider::Cpu),
                                    },
                                );
                                break;
                            }

                            let _ = write_response(
                                &mut worker_tx,
                                &WorkerResponse::Ready {
                                    profile_id,
                                    active_ep: execution_provider,
                                    diarization_active: false,
                                    separation_active: false,
                                },
                            );
                        }
                        ParentMessage::Audio(chunk) => {
                            if matches!(behavior, MockBehavior::CrashOnFirstAudioThenCpu)
                                && attempt == 0
                            {
                                // Simulate sudden worker crash (drop stdout without ShutdownAck).
                                break;
                            }
                            let speaker = match chunk.source {
                                AudioSource::Me => SpeakerLabel::Me,
                                AudioSource::Remote => SpeakerLabel::RemoteSpeaker(1),
                            };
                            buffered_text = Some(format!("samples={}", chunk.samples.len()));
                            let _ = write_response(
                                &mut worker_tx,
                                &WorkerResponse::Partial {
                                    source: chunk.source,
                                    speaker_label: speaker,
                                    text: format!("partial {}", chunk.timestamp_ms),
                                    timestamp_ms: chunk.timestamp_ms,
                                    overlap: false,
                                },
                            );
                        }
                        ParentMessage::Request(WorkerRequest::FlushSession) => {
                            if let Some(text) = buffered_text.take() {
                                let _ = write_response(
                                    &mut worker_tx,
                                    &WorkerResponse::Final {
                                        source: AudioSource::Me,
                                        speaker_label: SpeakerLabel::Me,
                                        text,
                                        timestamp_ms: 999,
                                        overlap: false,
                                    },
                                );
                            }
                        }
                        ParentMessage::Request(WorkerRequest::Shutdown) => {
                            if matches!(behavior, MockBehavior::IgnoreShutdown) {
                                // Refuse graceful shutdown until force-killed.
                                while !killed_worker.load(Ordering::Acquire) {
                                    thread::sleep(Duration::from_millis(5));
                                }
                                break;
                            }
                            let _ = write_response(&mut worker_tx, &WorkerResponse::ShutdownAck);
                            break;
                        }
                    }
                }
                drop(worker_tx);
                done_clone.store(true, Ordering::Release);
            });

            Ok(SpawnedProcess {
                handle: Box::new(MockProcessHandle {
                    done,
                    killed,
                    worker_thread: Some(worker_thread),
                }),
                stdin: Box::new(parent_tx),
                stdout: Box::new(parent_rx),
            })
        }
    }

    fn test_frame(source: AudioSource, timestamp_ms: u64) -> DualAudioFrame {
        DualAudioFrame {
            source,
            samples: vec![0.1_f32; 160],
            sample_rate_hz: 16_000,
            rms_dbfs: -20.0,
            timestamp_ms,
        }
    }

    #[test]
    fn lifecycle_init_stream_flush_and_shutdown_succeeds() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_flush_timeout(Duration::from_millis(120));
        let mut backend = ChildWorkerBackend::with_launcher(
            spec,
            Box::new(MockLauncher::new(
                MockBehavior::NormalEcho,
                Arc::clone(&spawns),
            )),
        );

        let config = AppConfig::default();
        assert!(!backend.is_worker_running());

        backend.ensure_started(&config).expect("worker starts");
        assert!(backend.is_worker_running());
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        // Calling ensure_started again with unchanged config reuses existing worker.
        backend.ensure_started(&config).expect("worker reused");
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        // Stream a frame and allow mock worker thread a brief moment to reply.
        let mut collected = backend
            .process_frame(&test_frame(AudioSource::Remote, 120))
            .expect("process_frame 1");
        thread::sleep(Duration::from_millis(20));
        collected.extend(
            backend
                .process_frame(&test_frame(AudioSource::Me, 240))
                .expect("process_frame 2"),
        );
        assert!(
            collected
                .iter()
                .any(|e| !e.is_final && e.speaker == SpeakerLabel::RemoteSpeaker(1))
        );

        let flushed = backend.flush_session().expect("flush_session");
        assert!(
            flushed
                .iter()
                .any(|e| e.is_final && e.text == "samples=160")
        );

        backend.shutdown_worker().expect("shutdown_worker");
        assert!(!backend.is_worker_running());
    }

    #[test]
    fn gpu_init_error_triggers_automatic_cpu_fallback() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"));
        let mut backend = ChildWorkerBackend::with_launcher(
            spec,
            Box::new(MockLauncher::new(
                MockBehavior::FailGpuOnceThenCpu,
                Arc::clone(&spawns),
            )),
        );

        let config = AppConfig {
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        };
        backend
            .ensure_started(&config)
            .expect("fallback to CPU succeeds");
        assert_eq!(spawns.load(Ordering::SeqCst), 2);
        assert_eq!(
            backend.active_info().map(|info| info.active_ep),
            Some(ExecutionProvider::Cpu)
        );
        assert!(
            backend
                .last_fallback_reason()
                .is_some_and(|r| r.contains("DirectML") && r.contains("CPU"))
        );

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn unexpected_worker_crash_recovers_on_cpu_fallback() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"));
        let mut backend = ChildWorkerBackend::with_launcher(
            spec,
            Box::new(MockLauncher::new(
                MockBehavior::CrashOnFirstAudioThenCpu,
                Arc::clone(&spawns),
            )),
        );

        let config = AppConfig {
            execution_provider: ExecutionProvider::DirectMl,
            ..AppConfig::default()
        };
        backend.ensure_started(&config).expect("initial start");
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        // First audio frame crashes attempt 0; next frame detects EOF/broken pipe and recovers on CPU.
        let _ = backend
            .process_frame(&test_frame(AudioSource::Me, 10))
            .expect("frame 1");
        thread::sleep(Duration::from_millis(25));
        let _ = backend
            .process_frame(&test_frame(AudioSource::Me, 20))
            .expect("recovery frame 2");

        assert_eq!(spawns.load(Ordering::SeqCst), 2);
        assert!(backend.is_worker_running());
        assert_eq!(
            backend.active_info().map(|info| info.active_ep),
            Some(ExecutionProvider::Cpu)
        );
        assert!(backend.take_fallback_reason().is_some());
        assert!(backend.last_fallback_reason().is_none());

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn live_profile_change_restarts_worker_and_drop_force_kills_unresponsive_worker() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let launcher = MockLauncher::new(MockBehavior::IgnoreShutdown, Arc::clone(&spawns));
        let last_killed = Arc::clone(&launcher.last_killed);

        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_shutdown_timeout(Duration::from_millis(40))
            .with_flush_timeout(Duration::from_millis(30));

        {
            let mut backend = ChildWorkerBackend::with_launcher(spec, Box::new(launcher));
            let mut cfg = AppConfig::default();
            backend.ensure_started(&cfg).expect("start profile 1");
            assert_eq!(spawns.load(Ordering::SeqCst), 1);

            cfg.set_active_model_profile("streaming-en")
                .expect("switch profile");
            backend.ensure_started(&cfg).expect("reload profile 2");
            assert_eq!(spawns.load(Ordering::SeqCst), 2);
            assert_eq!(
                backend.active_info().map(|i| i.profile_id.as_str()),
                Some("streaming-en")
            );
            last_killed.store(false, Ordering::Release);
            // Dropping `backend` while worker is running must force-kill unresponsive child.
        }

        assert!(last_killed.load(Ordering::Acquire));
    }

    #[test]
    fn real_unresponsive_child_process_is_force_killed_without_orphans() {
        // Spawn a real Windows ping.exe process directly (no intermediate shell grandchild)
        // that sleeps instead of speaking IPC; startup timeout must trigger force-kill and
        // return a typed PortError promptly.
        let temp = tempfile::tempdir().expect("tempdir");
        let spec = WorkerLaunchSpec::custom(
            "ping.exe",
            vec!["-n".to_owned(), "10".to_owned(), "127.0.0.1".to_owned()],
            temp.path(),
        )
        .with_startup_timeout(Duration::from_millis(120))
        .with_shutdown_timeout(Duration::from_millis(120))
        .with_inherit_stderr(false);

        let started = Instant::now();
        let mut backend = ChildWorkerBackend::new(spec);
        let err = backend
            .ensure_started(&AppConfig::default())
            .expect_err("unresponsive child must time out");
        assert!(err.to_string().contains("timed out") || err.to_string().contains("IPC error"));
        assert!(!backend.is_worker_running());
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "force-kill took too long: {:?}",
            started.elapsed()
        );
    }
}
