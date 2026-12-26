//! Parent-side supervisor for the on-demand `audex.exe --inference-worker` child process.
//!
//! Spawns the inference worker over anonymous stdin/stdout pipes (hidden with `CREATE_NO_WINDOW`
//! and bound to a Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` job object on Windows), performs the
//! `Init` -> `Ready` handshake, streams binary PCM audio chunks without extra clones or pipe
//! deadlocks, drains `FlushSession` deterministically until `FlushAck`, handles recoverable
//! GPU/crash fallback to CPU, and guarantees process termination on shutdown or `Drop` so GPU
//! VRAM returns to `0 MB`.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audex_core::catalog::{
    ExecutionProvider, ModelProfileSpec, OVERLAP_SEPARATION_PROFILE_ID,
    REMOTE_DIARIZATION_PROFILE_ID, find_profile,
};
use audex_core::config::AppConfig;
use audex_core::ports::{
    DualAudioFrame, InferenceBackend, PortError, UtteranceEvent, VadFrameDecision,
};
use crossbeam_channel::{Receiver, RecvTimeoutError, TryRecvError};
use tracing::{debug, info, warn};

use crate::cuda_runtime::{
    detect_directml_available, enumerate_dxgi_adapters, is_cuda_runtime_installed,
};
use crate::downloader::is_profile_installed;
use crate::ipc::{
    WorkerInitConfig, WorkerRequest, WorkerResponse, read_worker_response, write_audio_samples,
    write_request,
};
use crate::runtime::resolve_execution_provider;

/// Default timeout waiting for the child worker's initial `Ready` handshake.
pub const DEFAULT_WORKER_STARTUP_TIMEOUT: Duration = Duration::from_secs(15);

/// Default timeout waiting for graceful `ShutdownAck` + process exit before force-killing.
pub const DEFAULT_WORKER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Default timeout waiting for `WorkerResponse::FlushAck` after sending `FlushSession`.
pub const DEFAULT_WORKER_FLUSH_TIMEOUT: Duration = Duration::from_secs(10);

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;
const STARTUP_EXTRA_SECS_PER_GIB: u64 = 12;
const MAX_SCALED_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const FLUSH_EXTRA_SECS_PER_GIB: u64 = 6;
const MAX_SCALED_FLUSH_TIMEOUT: Duration = Duration::from_secs(60);

/// Scales the worker `Init` -> `Ready` timeout for multi-GB catalog profiles that undergo full
/// SHA-256 verification and large ONNX/DirectML session loading on startup.
///
/// Short custom timeouts (`base < DEFAULT_WORKER_STARTUP_TIMEOUT`, such as test overrides) are
/// returned unchanged. Otherwise adds 12 s per whole GiB of pinned profile size, capped at 120 s.
pub fn effective_worker_startup_timeout(base: Duration, profile_id: &str) -> Duration {
    if base < DEFAULT_WORKER_STARTUP_TIMEOUT {
        return base;
    }
    let total_size_bytes = find_profile(profile_id).map_or(0, ModelProfileSpec::total_size_bytes);
    let extra_secs = (total_size_bytes / BYTES_PER_GIB).saturating_mul(STARTUP_EXTRA_SECS_PER_GIB);
    base.saturating_add(Duration::from_secs(extra_secs))
        .min(MAX_SCALED_STARTUP_TIMEOUT)
}

/// Scales the `FlushSession` -> `FlushAck` timeout for multi-GB catalog profiles whose final CPU
/// decoder flush can take longer than the 10 s default.
///
/// Short custom timeouts (`base < DEFAULT_WORKER_FLUSH_TIMEOUT`, such as test overrides) are
/// returned unchanged. Otherwise adds 6 s per whole GiB of pinned profile size, capped at 60 s.
pub fn effective_worker_flush_timeout(base: Duration, profile_id: &str) -> Duration {
    if base < DEFAULT_WORKER_FLUSH_TIMEOUT {
        return base;
    }
    let total_size_bytes = find_profile(profile_id).map_or(0, ModelProfileSpec::total_size_bytes);
    let extra_secs = (total_size_bytes / BYTES_PER_GIB).saturating_mul(FLUSH_EXTRA_SECS_PER_GIB);
    base.saturating_add(Duration::from_secs(extra_secs))
        .min(MAX_SCALED_FLUSH_TIMEOUT)
}

const RESPONSE_CHANNEL_CAPACITY: usize = 256;
const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(10);
const FLUSH_ERROR_ACK_DRAIN: Duration = Duration::from_millis(250);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Configuration describing how to launch the `--inference-worker` child process.
#[derive(Debug, Clone)]
pub struct WorkerLaunchSpec {
    /// Executable path to spawn (defaults to `std::env::current_exe()`).
    pub executable: PathBuf,
    /// Arguments passed to the executable (defaults to `["--inference-worker"]`).
    pub args: Vec<String>,
    /// Local model cache directory (`%LOCALAPPDATA%\Audex\models`).
    pub cache_dir: PathBuf,
    /// Optional local runtimes root directory (`%LOCALAPPDATA%\Audex\runtimes`) holding the
    /// optional user-installed isolated CUDA runtime pack under `cuda/`.
    pub runtimes_dir: Option<PathBuf>,
    /// Maximum wait time for the `Init` -> `Ready` handshake.
    pub startup_timeout: Duration,
    /// Maximum wait time for graceful shutdown before force-killing the worker.
    pub shutdown_timeout: Duration,
    /// Maximum wait time waiting for `FlushAck` after `FlushSession`.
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
            runtimes_dir: None,
            startup_timeout: DEFAULT_WORKER_STARTUP_TIMEOUT,
            shutdown_timeout: DEFAULT_WORKER_SHUTDOWN_TIMEOUT,
            flush_timeout: DEFAULT_WORKER_FLUSH_TIMEOUT,
            inherit_stderr: true,
            env_vars: Vec::new(),
        }
    }

    /// Configures the local runtimes root directory (`%LOCALAPPDATA%\Audex\runtimes`) used by
    /// `--inference-worker` when `Auto` or `CUDA` is selected and the isolated CUDA runtime pack
    /// is installed.
    #[must_use]
    pub fn with_runtimes_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.runtimes_dir = Some(dir.into());
        self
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

    /// Overrides the `FlushSession` timeout waiting for `FlushAck`.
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

/// Outcome of an initial worker `Init` handshake used to decide whether an isolated CUDA
/// worker (`Auto` or explicit `Cuda`) should be shut down and respawned on bundled `DirectML`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoCudaInitOutcome {
    /// Worker reported `Ready` with `active_ep` and whether an internal fallback reason was set.
    Ready {
        active_ep: ExecutionProvider,
        had_fallback_reason: bool,
    },
    /// Worker returned a `WorkerResponse::Error` during `Init`.
    InitError { recoverable: bool },
    /// Worker exited abruptly (EOF or pipe disconnect) before reporting `Ready`.
    InitCrash,
}

fn is_directml_respawn_candidate(
    requested_ep: ExecutionProvider,
    profile_uses_gpu: bool,
    outcome: AutoCudaInitOutcome,
) -> bool {
    if !matches!(
        requested_ep,
        ExecutionProvider::Auto | ExecutionProvider::Cuda
    ) {
        return false;
    }
    match outcome {
        AutoCudaInitOutcome::InitCrash => true,
        AutoCudaInitOutcome::InitError { recoverable } => recoverable,
        AutoCudaInitOutcome::Ready {
            active_ep,
            had_fallback_reason,
        } => active_ep == ExecutionProvider::Cpu && (had_fallback_reason || profile_uses_gpu),
    }
}

/// Pure, deterministic decision helper for isolated CUDA (`Auto` or explicit `Cuda`) -> bundled
/// `DirectML` parent fallback respawn (Spike #37 / ADR 0020 / `.docs/design/rules.md` Section 4).
///
/// Because `onnxruntime-gpu 1.24.4` reports `CUDA=true, DirectML=false`, an isolated CUDA
/// worker cannot fall back to `DirectML` in-process. When the parent started a worker with
/// `requested_ep` in `{Auto, Cuda}` and a verified CUDA runtime pack installed, and that isolated
/// CUDA worker either failed `Init` with a recoverable GPU error, crashed abruptly during `Init`,
/// or fell back to `CPU` while `DirectML` is available locally, returns `true` so the parent shuts
/// down the CUDA worker and respawns a fresh worker pinned to bundled `DirectML`
/// (`runtimes_dir: None`).
pub fn should_respawn_auto_cuda_worker_on_directml(
    requested_ep: ExecutionProvider,
    cuda_pack_installed: bool,
    profile_uses_gpu: bool,
    outcome: AutoCudaInitOutcome,
    directml_available: bool,
) -> bool {
    cuda_pack_installed
        && directml_available
        && is_directml_respawn_candidate(requested_ep, profile_uses_gpu, outcome)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerConfigKey {
    profile_id: String,
    requested_ep: ExecutionProvider,
    enable_remote_diarization: bool,
    enable_overlap_separation: bool,
    diarization_dir: Option<PathBuf>,
    separation_dir: Option<PathBuf>,
    runtimes_dir: Option<PathBuf>,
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

#[cfg(windows)]
mod win_job {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    use tracing::warn;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// RAII guard for a Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
    /// so a parent crash never leaves an orphaned inference worker holding GPU VRAM.
    pub(super) struct JobObjectGuard(isize);

    impl JobObjectGuard {
        pub(super) fn attach_child(child: &Child) -> Option<Self> {
            // SAFETY: Passing `None` for security attributes and name creates an anonymous
            // per-handle Win32 Job Object owned exclusively by this guard.
            let job = match unsafe { CreateJobObjectW(None, None) } {
                Ok(handle) => handle,
                Err(err) => {
                    warn!(error = %err, "failed to create Win32 job object for inference worker");
                    return None;
                }
            };
            let guard = Self(job.0 as isize);

            let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let info_size = u32::try_from(size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
                .expect("JOBOBJECT_EXTENDED_LIMIT_INFORMATION size fits u32");

            // SAFETY: `job` is a valid job object handle created above, `info` is an initialized
            // `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` struct, and `info_size` matches its exact byte size.
            if let Err(err) = unsafe {
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&raw const info).cast(),
                    info_size,
                )
            } {
                warn!(error = %err, "failed to configure KILL_ON_JOB_CLOSE on worker job object");
                return None;
            }

            let proc_handle = HANDLE(child.as_raw_handle());
            // SAFETY: `job` is a valid job object handle and `proc_handle` is the live OS process
            // handle borrowed from `child` for the duration of this call.
            if let Err(err) = unsafe { AssignProcessToJobObject(job, proc_handle) } {
                warn!(error = %err, "failed to assign inference worker process to job object");
                return None;
            }

            Some(guard)
        }
    }

    impl Drop for JobObjectGuard {
        fn drop(&mut self) {
            let handle = HANDLE(self.0 as *mut std::ffi::c_void);
            if !handle.is_invalid() {
                // SAFETY: `self.0` was created by `CreateJobObjectW` and is closed exactly once here.
                let _ = unsafe { CloseHandle(handle) };
            }
        }
    }
}

struct OsProcessHandle {
    child: Child,
    #[cfg(windows)]
    _job: Option<win_job::JobObjectGuard>,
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
        if let Some(parent_dir) = spec.executable.parent()
            && parent_dir.is_dir()
        {
            cmd.current_dir(parent_dir);
        }
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr_cfg);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        for (key, value) in &spec.env_vars {
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().map_err(|err| {
            PortError::Inference(format!(
                "failed to spawn inference worker '{}': {err}",
                spec.executable.display()
            ))
        })?;

        #[cfg(windows)]
        let job = win_job::JobObjectGuard::attach_child(&child);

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
            handle: Box::new(OsProcessHandle {
                child,
                #[cfg(windows)]
                _job: job,
            }),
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

    fn drain_nonblocking_discard(&self) {
        while self.responses_rx.try_recv().is_ok() {}
    }

    fn terminate(mut self, shutdown_timeout: Duration, send_shutdown: bool) {
        // Drain pending stdout responses before writing Shutdown so a full stdout pipe
        // cannot block the child from reading stdin.
        self.drain_nonblocking_discard();
        if send_shutdown && let Some(stdin) = self.stdin.as_mut() {
            let _ = write_request(stdin.as_mut(), &WorkerRequest::Shutdown);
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
    cuda_pack_checker: Box<dyn Fn(&Path) -> bool + Send>,
    directml_available_checker: Box<dyn Fn() -> bool + Send>,
    worker: Option<ActiveWorker>,
    last_config: Option<AppConfig>,
    cpu_fallback_active: bool,
    auto_directml_fallback_active: bool,
    last_fallback_reason: Option<String>,
}

impl std::fmt::Debug for ChildWorkerBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChildWorkerBackend")
            .field("spec", &self.spec)
            .field("running", &self.is_worker_running())
            .field("cpu_fallback_active", &self.cpu_fallback_active)
            .field(
                "auto_directml_fallback_active",
                &self.auto_directml_fallback_active,
            )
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
        Self::with_launcher_and_probes(
            spec,
            launcher,
            Box::new(is_cuda_runtime_installed),
            Box::new(|| detect_directml_available(&enumerate_dxgi_adapters())),
        )
    }

    fn with_launcher_and_probes(
        spec: WorkerLaunchSpec,
        launcher: Box<dyn ProcessLauncher>,
        cuda_pack_checker: Box<dyn Fn(&Path) -> bool + Send>,
        directml_available_checker: Box<dyn Fn() -> bool + Send>,
    ) -> Self {
        Self {
            spec,
            launcher,
            cuda_pack_checker,
            directml_available_checker,
            worker: None,
            last_config: None,
            cpu_fallback_active: false,
            auto_directml_fallback_active: false,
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

    /// Alias for [`Self::take_fallback_reason`] returning any pending GPU->CPU fallback notice.
    pub fn take_fallback_notice(&mut self) -> Option<String> {
        self.take_fallback_reason()
    }

    fn resolve_addon_dirs(&self, config: &AppConfig) -> (Option<PathBuf>, Option<PathBuf>) {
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
        (diarization_dir, separation_dir)
    }

    fn effective_runtimes_dir(
        &self,
        ep: ExecutionProvider,
        include_runtimes_dir: bool,
    ) -> Option<PathBuf> {
        if include_runtimes_dir && matches!(ep, ExecutionProvider::Auto | ExecutionProvider::Cuda) {
            self.spec.runtimes_dir.clone()
        } else {
            None
        }
    }

    fn config_key(
        &self,
        config: &AppConfig,
        ep: ExecutionProvider,
        include_runtimes_dir: bool,
    ) -> WorkerConfigKey {
        let (diarization_dir, separation_dir) = self.resolve_addon_dirs(config);
        WorkerConfigKey {
            profile_id: config.active_model_profile.clone(),
            requested_ep: ep,
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
            diarization_dir,
            separation_dir,
            runtimes_dir: self.effective_runtimes_dir(ep, include_runtimes_dir),
        }
    }

    fn build_init_request(
        &self,
        config: &AppConfig,
        ep: ExecutionProvider,
        include_runtimes_dir: bool,
    ) -> WorkerRequest {
        let model_dir = self.spec.cache_dir.join(&config.active_model_profile);
        let (diarization_dir, separation_dir) = self.resolve_addon_dirs(config);
        WorkerRequest::Init(WorkerInitConfig {
            profile_id: config.active_model_profile.clone(),
            model_dir,
            execution_provider: ep,
            enable_remote_diarization: config.enable_remote_diarization,
            enable_overlap_separation: config.enable_overlap_separation,
            diarization_dir,
            separation_dir,
            runtimes_dir: self.effective_runtimes_dir(ep, include_runtimes_dir),
        })
    }

    fn spawn_pending_worker(
        &mut self,
        config: &AppConfig,
        requested_ep: ExecutionProvider,
        include_runtimes_dir: bool,
    ) -> Result<ActiveWorker, PortError> {
        let mut spawned = self.launcher.spawn(&self.spec)?;
        let (tx, rx) = crossbeam_channel::bounded::<ReaderEvent>(RESPONSE_CHANNEL_CAPACITY);
        let exited = Arc::new(AtomicBool::new(false));
        let exited_reader = Arc::clone(&exited);

        let mut stdout = spawned.stdout;
        let reader_thread = match thread::Builder::new()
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
            }) {
            Ok(handle) => handle,
            Err(err) => {
                drop(spawned.stdin);
                let _ = spawned.handle.kill();
                let _ = spawned.handle.wait();
                return Err(PortError::Inference(format!(
                    "failed to spawn worker stdout reader thread: {err}"
                )));
            }
        };

        Ok(ActiveWorker {
            handle: spawned.handle,
            stdin: Some(spawned.stdin),
            responses_rx: rx,
            exited,
            reader_thread: Some(reader_thread),
            config_key: self.config_key(config, requested_ep, include_runtimes_dir),
            info: ActiveWorkerInfo {
                profile_id: config.active_model_profile.clone(),
                active_ep: requested_ep,
                diarization_active: false,
                separation_active: false,
            },
        })
    }

    fn format_fallback_ep_reason(reason: &str, ep: ExecutionProvider) -> String {
        let trimmed = reason.trim();
        let lower = trimmed.to_ascii_lowercase();
        let already_mentions_fallback = match ep {
            ExecutionProvider::Cpu => {
                lower.contains("continuing on cpu")
                    || lower.contains("fell back to cpu")
                    || lower.contains("falling back to cpu")
            }
            ExecutionProvider::DirectMl => {
                lower.contains("continuing with directml")
                    || lower.contains("fell back to directml")
                    || lower.contains("falling back to directml")
            }
            _ => false,
        };
        if already_mentions_fallback {
            trimmed.to_owned()
        } else if trimmed.is_empty() {
            format!("falling back to {}", ep.display_name())
        } else {
            format!("{trimmed} (falling back to {})", ep.display_name())
        }
    }

    fn strip_cpu_fallback_suffix(raw: &str) -> &str {
        let trimmed = raw.trim();
        for suffix in [
            "; continuing on CPU.",
            "; continuing on CPU",
            "; fell back to CPU.",
            "; fell back to CPU",
            "(falling back to CPU)",
        ] {
            if let Some(prefix) = trimmed.strip_suffix(suffix) {
                return prefix.trim_end_matches([';', ' ', '.']).trim();
            }
        }
        trimmed
    }

    fn format_auto_cuda_to_directml_reason(cause: Option<&str>) -> String {
        let clean = cause
            .map(Self::strip_cpu_fallback_suffix)
            .filter(|s| !s.is_empty())
            .unwrap_or("CUDA initialization failed");
        Self::format_fallback_ep_reason(clean, ExecutionProvider::DirectMl)
    }

    fn restart_with_fallback_ep(
        &mut self,
        config: &AppConfig,
        ep: ExecutionProvider,
        reason: &str,
    ) -> Result<(), PortError> {
        let msg = Self::format_fallback_ep_reason(reason, ep);
        warn!(reason = %msg, "switching inference worker to fallback EP");
        self.last_fallback_reason = Some(msg);
        if ep == ExecutionProvider::Cpu {
            self.cpu_fallback_active = true;
            self.auto_directml_fallback_active = false;
            self.spawn_and_handshake(config, ep, false, false)
        } else {
            // Allow DirectML respawn to still fall back cleanly to CPU if DirectML also fails,
            // always loading bundled `exe_dir\onnxruntime.dll` (`include_runtimes_dir = false`).
            self.spawn_and_handshake(config, ep, true, false)
        }
    }

    fn should_respawn_on_directml(
        &self,
        config: &AppConfig,
        opts: HandshakeOptions,
        outcome: AutoCudaInitOutcome,
    ) -> bool {
        if !opts.allow_fallback || !opts.include_runtimes_dir {
            return false;
        }
        let Some(runtimes_dir) = self.spec.runtimes_dir.as_deref() else {
            return false;
        };
        let profile_uses_gpu =
            resolve_execution_provider(&config.active_model_profile, opts.requested_ep).primary_ep
                != ExecutionProvider::Cpu;
        if !is_directml_respawn_candidate(opts.requested_ep, profile_uses_gpu, outcome) {
            return false;
        }
        let cuda_pack_installed = (self.cuda_pack_checker)(runtimes_dir);
        if !cuda_pack_installed {
            return false;
        }
        should_respawn_auto_cuda_worker_on_directml(
            opts.requested_ep,
            cuda_pack_installed,
            profile_uses_gpu,
            outcome,
            (self.directml_available_checker)(),
        )
    }

    fn respawn_auto_cuda_on_directml(
        &mut self,
        config: &AppConfig,
        cause: Option<&str>,
    ) -> Result<(), PortError> {
        self.auto_directml_fallback_active = true;
        let msg = Self::format_auto_cuda_to_directml_reason(cause);
        self.restart_with_fallback_ep(config, ExecutionProvider::DirectMl, &msg)
    }

    fn handle_init_error_response(
        &mut self,
        config: &AppConfig,
        opts: HandshakeOptions,
        code: &str,
        message: &str,
        recoverable: bool,
        fallback_ep: Option<ExecutionProvider>,
    ) -> Result<(), PortError> {
        if self.should_respawn_on_directml(
            config,
            opts,
            AutoCudaInitOutcome::InitError { recoverable },
        ) {
            let cause = format!("{message} ({code})");
            return self.respawn_auto_cuda_on_directml(config, Some(&cause));
        }
        if opts.allow_fallback
            && recoverable
            && let Some(next_ep) = fallback_ep
            && next_ep != opts.requested_ep
        {
            return self.restart_with_fallback_ep(config, next_ep, &format!("{message} ({code})"));
        }
        Err(PortError::Inference(format!(
            "inference worker init failed ({code}): {message}"
        )))
    }

    fn spawn_and_handshake(
        &mut self,
        config: &AppConfig,
        requested_ep: ExecutionProvider,
        allow_fallback: bool,
        include_runtimes_dir: bool,
    ) -> Result<(), PortError> {
        let opts = HandshakeOptions {
            requested_ep,
            allow_fallback,
            include_runtimes_dir,
        };
        let mut pending = self.spawn_pending_worker(config, requested_ep, include_runtimes_dir)?;

        let init_req = self.build_init_request(config, requested_ep, include_runtimes_dir);
        let write_res = write_request(
            pending.stdin.as_mut().expect("stdin present").as_mut(),
            &init_req,
        );
        if let Err(err) = write_res {
            pending.terminate(self.spec.shutdown_timeout, false);
            return Err(PortError::Inference(format!(
                "failed to send Init to inference worker: {err}"
            )));
        }

        let startup_timeout = effective_worker_startup_timeout(
            self.spec.startup_timeout,
            &config.active_model_profile,
        );
        match pending.responses_rx.recv_timeout(startup_timeout) {
            Ok(ReaderEvent::Response(WorkerResponse::Ready {
                profile_id,
                active_ep,
                diarization_active,
                separation_active,
                fallback_reason,
            })) => {
                let had_fallback_reason = fallback_reason
                    .as_deref()
                    .is_some_and(|reason| !reason.trim().is_empty());
                if self.should_respawn_on_directml(
                    config,
                    opts,
                    AutoCudaInitOutcome::Ready {
                        active_ep,
                        had_fallback_reason,
                    },
                ) {
                    pending.terminate(self.spec.shutdown_timeout, true);
                    return self.respawn_auto_cuda_on_directml(config, fallback_reason.as_deref());
                }

                if let Some(reason) = fallback_reason {
                    let trimmed = reason.trim();
                    if !trimmed.is_empty() {
                        warn!(
                            reason = %trimmed,
                            "worker reported internal GPU fallback during Ready"
                        );
                        self.last_fallback_reason = Some(trimmed.to_owned());
                    }
                }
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
                self.handle_init_error_response(
                    config,
                    opts,
                    &code,
                    &message,
                    recoverable,
                    fallback_ep,
                )
            }
            Ok(ReaderEvent::Response(other)) => {
                pending.terminate(self.spec.shutdown_timeout, true);
                Err(PortError::Inference(format!(
                    "unexpected response from inference worker during init: {other:?}"
                )))
            }
            Ok(ReaderEvent::Eof) | Err(RecvTimeoutError::Disconnected) => {
                pending.terminate(self.spec.shutdown_timeout, false);
                if self.should_respawn_on_directml(config, opts, AutoCudaInitOutcome::InitCrash) {
                    return self.respawn_auto_cuda_on_directml(
                        config,
                        Some("CUDA worker exited unexpectedly during initialization"),
                    );
                }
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
                    startup_timeout.as_millis()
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
        self.auto_directml_fallback_active = false;
        self.last_fallback_reason = Some(reason);
        self.spawn_and_handshake(&config, ExecutionProvider::Cpu, false, false)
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
                    WorkerResponse::Ready { .. }
                    | WorkerResponse::FlushAck
                    | WorkerResponse::ShutdownAck => {}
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

    fn apply_recovery_action(&mut self, action: RecoveryAction) -> Result<(), PortError> {
        match action {
            RecoveryAction::Crash(cause) => self.recover_on_cpu_fallback(&cause),
            RecoveryAction::FallbackEp { ep, reason } => {
                self.drop_active_worker(true);
                let config = self.last_config.clone().ok_or_else(|| {
                    PortError::Inference(format!(
                        "worker fallback requested without config: {reason}"
                    ))
                })?;
                self.restart_with_fallback_ep(&config, ep, &reason)
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HandshakeOptions {
    requested_ep: ExecutionProvider,
    allow_fallback: bool,
    include_runtimes_dir: bool,
}

enum RecoveryAction {
    Crash(String),
    FallbackEp {
        ep: ExecutionProvider,
        reason: String,
    },
}

impl InferenceBackend for ChildWorkerBackend {
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError> {
        let user_changed_profile_or_ep = self.last_config.as_ref().is_some_and(|prev| {
            prev.active_model_profile != config.active_model_profile
                || prev.execution_provider != config.execution_provider
        });
        // Reset sticky fallback flags before computing desired_key whenever the user explicitly
        // changes profile/EP or when no worker is currently running.
        if user_changed_profile_or_ep || self.worker.is_none() {
            self.cpu_fallback_active = false;
            self.auto_directml_fallback_active = false;
        }

        let effective_ep = if self.cpu_fallback_active {
            ExecutionProvider::Cpu
        } else if self.auto_directml_fallback_active {
            ExecutionProvider::DirectMl
        } else {
            config.execution_provider
        };
        let include_runtimes_dir = !self.cpu_fallback_active && !self.auto_directml_fallback_active;
        let desired_key = self.config_key(config, effective_ep, include_runtimes_dir);

        if let Some(worker) = self.worker.as_mut() {
            let exited = matches!(worker.handle.try_wait(), Ok(true)) || !worker.is_alive();
            if !exited && worker.config_key == desired_key {
                self.last_config = Some(config.clone());
                return Ok(());
            }

            if exited {
                self.drop_active_worker(false);
            } else {
                let _ = self.flush_session();
                self.drop_active_worker(true);
            }
        }

        let start_ep = if self.cpu_fallback_active {
            ExecutionProvider::Cpu
        } else if self.auto_directml_fallback_active {
            ExecutionProvider::DirectMl
        } else {
            config.execution_provider
        };
        let start_include_runtimes_dir =
            !self.cpu_fallback_active && !self.auto_directml_fallback_active;
        self.last_config = Some(config.clone());
        self.spawn_and_handshake(config, start_ep, true, start_include_runtimes_dir)
    }

    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError> {
        let mut events = Vec::new();

        // Drain stdout responses BEFORE writing to stdin so pipe buffers never deadlock
        // during burst pre-speech replay.
        let pre_recovery = match self.drain_available_responses(&mut events) {
            Ok(action) => action,
            Err(err) => {
                self.drop_active_worker(true);
                return Err(err);
            }
        };
        if let Some(action) = pre_recovery {
            self.apply_recovery_action(action)?;
        }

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
            write_audio_samples(
                stdin.as_mut(),
                frame.source,
                frame.timestamp_ms,
                vad,
                &frame.samples,
            )
        };

        if let Err(err) = write_result {
            self.recover_on_cpu_fallback(&format!("worker stdin write failed: {err}"))?;
            let worker = self.worker.as_mut().ok_or_else(|| {
                PortError::Inference("inference worker unavailable after recovery".to_owned())
            })?;
            let stdin = worker.stdin.as_mut().ok_or_else(|| {
                PortError::Inference("inference worker stdin unavailable after recovery".to_owned())
            })?;
            write_audio_samples(
                stdin.as_mut(),
                frame.source,
                frame.timestamp_ms,
                vad,
                &frame.samples,
            )
            .map_err(|retry_err| {
                PortError::Inference(format!(
                    "failed to send audio frame after CPU fallback recovery: {retry_err}"
                ))
            })?;
        }

        let post_recovery = match self.drain_available_responses(&mut events) {
            Ok(action) => action,
            Err(err) => {
                self.drop_active_worker(true);
                return Err(err);
            }
        };
        if let Some(action) = post_recovery {
            self.apply_recovery_action(action)?;
        }

        Ok(events)
    }

    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError> {
        if self.worker.is_none() {
            return Ok(Vec::new());
        }

        let mut events = Vec::new();
        // Drain any already-queued events before sending FlushSession.
        if let Err(err) = self.drain_available_responses(&mut events) {
            self.drop_active_worker(true);
            return Err(err);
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

        let flush_timeout = self.worker.as_ref().map_or(self.spec.flush_timeout, |w| {
            effective_worker_flush_timeout(self.spec.flush_timeout, &w.info.profile_id)
        });
        let deadline = Instant::now() + flush_timeout;
        let mut flush_err: Option<PortError> = None;

        loop {
            let now = Instant::now();
            if now >= deadline {
                if let Some(err) = flush_err {
                    return Err(err);
                }
                self.drop_active_worker(false);
                return Err(PortError::Inference(format!(
                    "inference worker timed out after {} ms waiting for FlushAck",
                    flush_timeout.as_millis()
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            let wait_for = if flush_err.is_some() {
                remaining.min(FLUSH_ERROR_ACK_DRAIN)
            } else {
                remaining
            };

            let next = {
                let Some(worker) = self.worker.as_ref() else {
                    return Err(PortError::Inference(
                        "inference worker disappeared during flush".to_owned(),
                    ));
                };
                worker.responses_rx.recv_timeout(wait_for)
            };

            match next {
                Ok(ReaderEvent::Response(resp)) => match resp {
                    WorkerResponse::Partial { .. } | WorkerResponse::Final { .. } => {
                        if let Some(evt) = resp.into_utterance_event() {
                            events.push(evt);
                        }
                    }
                    WorkerResponse::FlushAck => {
                        if let Some(err) = flush_err {
                            return Err(err);
                        }
                        return Ok(events);
                    }
                    WorkerResponse::Error { code, message, .. } => {
                        flush_err = Some(PortError::Inference(format!(
                            "inference worker error during flush ({code}): {message}"
                        )));
                    }
                    WorkerResponse::Ready { .. } => {}
                    WorkerResponse::ShutdownAck => {
                        self.drop_active_worker(false);
                        return Err(PortError::Inference(
                            "inference worker shut down unexpectedly during flush".to_owned(),
                        ));
                    }
                },
                Ok(ReaderEvent::Eof) | Err(RecvTimeoutError::Disconnected) => {
                    self.drop_active_worker(false);
                    return Err(flush_err.unwrap_or_else(|| {
                        PortError::Inference(
                            "inference worker exited unexpectedly before FlushAck".to_owned(),
                        )
                    }));
                }
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(err) = flush_err {
                        return Err(err);
                    }
                    self.drop_active_worker(false);
                    return Err(PortError::Inference(format!(
                        "inference worker timed out after {} ms waiting for FlushAck",
                        flush_timeout.as_millis()
                    )));
                }
                Ok(ReaderEvent::Error(err)) => {
                    self.drop_active_worker(false);
                    return Err(PortError::Inference(format!(
                        "inference worker IPC error during flush: {err}"
                    )));
                }
            }
        }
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
        SlowFlushWithAck,
        CrashDuringFlush,
        FailGpuOnceThenCpu,
        ReadyWithInternalFallbackNotice,
        AutoCudaInitErrorThenDirectMl,
        AutoCudaCpuFallbackThenDirectMl,
        AutoCudaCpuFallbackThenDirectMlFailsToCpu,
        AutoCudaInitCrashThenDirectMl,
        AutoCudaActive,
        CrashOnFirstAudioThenCpu,
        IgnoreShutdown,
    }

    struct MockLauncher {
        behavior: MockBehavior,
        spawn_count: Arc<std::sync::atomic::AtomicUsize>,
        requested_eps: Arc<Mutex<Vec<ExecutionProvider>>>,
        requested_runtimes_dirs: Arc<Mutex<Vec<Option<PathBuf>>>>,
        last_killed: Arc<AtomicBool>,
    }

    impl MockLauncher {
        fn new(behavior: MockBehavior, spawn_count: Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                behavior,
                spawn_count,
                requested_eps: Arc::new(Mutex::new(Vec::new())),
                requested_runtimes_dirs: Arc::new(Mutex::new(Vec::new())),
                last_killed: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    impl ProcessLauncher for MockLauncher {
        #[allow(clippy::too_many_lines)]
        fn spawn(&mut self, _spec: &WorkerLaunchSpec) -> Result<SpawnedProcess, PortError> {
            let attempt = self.spawn_count.fetch_add(1, Ordering::SeqCst);
            let (parent_tx, mut worker_rx) = PipeShared::pair();
            let (mut worker_tx, parent_rx) = PipeShared::pair();
            let done = Arc::new(AtomicBool::new(false));
            let done_clone = Arc::clone(&done);
            let killed = Arc::clone(&self.last_killed);
            let killed_worker = Arc::clone(&killed);
            let requested_eps = Arc::clone(&self.requested_eps);
            let requested_runtimes_dirs = Arc::clone(&self.requested_runtimes_dirs);
            let behavior = self.behavior;

            let worker_thread = thread::spawn(move || {
                let mut buffered_text: Option<String> = None;

                while let Ok(Some(msg)) = read_parent_message(&mut worker_rx) {
                    match msg {
                        ParentMessage::Request(WorkerRequest::Init(init)) => {
                            requested_eps
                                .lock()
                                .expect("lock eps")
                                .push(init.execution_provider);
                            requested_runtimes_dirs
                                .lock()
                                .expect("lock runtimes")
                                .push(init.runtimes_dir.clone());

                            if matches!(behavior, MockBehavior::FailGpuOnceThenCpu)
                                && attempt == 0
                                && init.execution_provider != ExecutionProvider::Cpu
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

                            if matches!(behavior, MockBehavior::AutoCudaInitCrashThenDirectMl)
                                && attempt == 0
                            {
                                // Simulate abrupt native crash / EOF before Ready.
                                break;
                            }

                            if matches!(behavior, MockBehavior::AutoCudaInitErrorThenDirectMl)
                                && attempt == 0
                            {
                                let _ = write_response(
                                    &mut worker_tx,
                                    &WorkerResponse::Error {
                                        code: "cuda_ort_init_failed".to_owned(),
                                        message: "CUDA device unsupported (pre-Turing)".to_owned(),
                                        recoverable: true,
                                        fallback_ep: Some(ExecutionProvider::Cpu),
                                    },
                                );
                                break;
                            }

                            if matches!(
                                behavior,
                                MockBehavior::AutoCudaCpuFallbackThenDirectMlFailsToCpu
                            ) && attempt == 1
                                && init.execution_provider == ExecutionProvider::DirectMl
                            {
                                let _ = write_response(
                                    &mut worker_tx,
                                    &WorkerResponse::Error {
                                        code: "ep_init_failed".to_owned(),
                                        message: "DirectML device unavailable".to_owned(),
                                        recoverable: true,
                                        fallback_ep: Some(ExecutionProvider::Cpu),
                                    },
                                );
                                break;
                            }

                            let (active_ep, fallback_reason) = match behavior {
                                MockBehavior::ReadyWithInternalFallbackNotice => (
                                    ExecutionProvider::Cpu,
                                    Some("CUDA initialization failed; fell back to CPU".to_owned()),
                                ),
                                MockBehavior::AutoCudaCpuFallbackThenDirectMl
                                | MockBehavior::AutoCudaCpuFallbackThenDirectMlFailsToCpu
                                    if attempt == 0 =>
                                {
                                    (
                                        ExecutionProvider::Cpu,
                                        Some(
                                            "CUDA unavailable (driver too old); continuing on CPU."
                                                .to_owned(),
                                        ),
                                    )
                                }
                                MockBehavior::AutoCudaActive => (ExecutionProvider::Cuda, None),
                                _ => (init.execution_provider, None),
                            };

                            let _ = write_response(
                                &mut worker_tx,
                                &WorkerResponse::Ready {
                                    profile_id: init.profile_id,
                                    active_ep,
                                    diarization_active: false,
                                    separation_active: false,
                                    fallback_reason,
                                },
                            );
                        }
                        ParentMessage::Audio(chunk) => {
                            if matches!(behavior, MockBehavior::CrashOnFirstAudioThenCpu)
                                && attempt == 0
                            {
                                break;
                            }
                            let speaker = match chunk.source {
                                AudioSource::Mic => SpeakerLabel::Mic,
                                AudioSource::System => SpeakerLabel::Speaker(1),
                            };
                            buffered_text = Some(format!(
                                "samples={} vad={:.2}/{}",
                                chunk.samples.len(),
                                chunk.vad_probability,
                                chunk.vad_speech
                            ));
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
                            if matches!(behavior, MockBehavior::CrashDuringFlush) {
                                break;
                            }
                            if matches!(behavior, MockBehavior::SlowFlushWithAck) {
                                // Exceeds the old 250 ms heuristic window to prove deterministic FlushAck.
                                thread::sleep(Duration::from_millis(320));
                            }
                            if let Some(text) = buffered_text.take() {
                                let _ = write_response(
                                    &mut worker_tx,
                                    &WorkerResponse::Final {
                                        source: AudioSource::Mic,
                                        speaker_label: SpeakerLabel::Mic,
                                        text,
                                        timestamp_ms: 999,
                                        overlap: false,
                                    },
                                );
                            }
                            let _ = write_response(&mut worker_tx, &WorkerResponse::FlushAck);
                        }
                        ParentMessage::Request(WorkerRequest::Shutdown) => {
                            if matches!(behavior, MockBehavior::IgnoreShutdown) {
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
            .with_flush_timeout(Duration::from_secs(2));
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

        backend.ensure_started(&config).expect("worker reused");
        assert_eq!(spawns.load(Ordering::SeqCst), 1);

        let speech_vad = VadFrameDecision::new(0.90, true);
        let mut collected = backend
            .process_frame(&test_frame(AudioSource::System, 120), speech_vad)
            .expect("process_frame 1");
        thread::sleep(Duration::from_millis(20));
        collected.extend(
            backend
                .process_frame(&test_frame(AudioSource::Mic, 240), speech_vad)
                .expect("process_frame 2"),
        );
        assert!(
            collected
                .iter()
                .any(|e| !e.is_final && e.speaker == SpeakerLabel::Speaker(1))
        );

        let flushed = backend.flush_session().expect("flush_session");
        assert!(
            flushed
                .iter()
                .any(|e| e.is_final && e.text == "samples=160 vad=0.90/true")
        );

        backend.shutdown_worker().expect("shutdown_worker");
        assert!(!backend.is_worker_running());
    }

    #[test]
    fn flush_waits_deterministically_for_flush_ack_and_errors_on_eof() {
        // 1. Slow flush (> 250 ms) drains completely once FlushAck arrives.
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_flush_timeout(Duration::from_secs(3));
        let mut slow_backend = ChildWorkerBackend::with_launcher(
            spec.clone(),
            Box::new(MockLauncher::new(
                MockBehavior::SlowFlushWithAck,
                Arc::clone(&spawns),
            )),
        );
        slow_backend
            .ensure_started(&AppConfig::default())
            .expect("start");
        let _ = slow_backend
            .process_frame(
                &test_frame(AudioSource::Mic, 100),
                VadFrameDecision::new(0.90, true),
            )
            .expect("frame");
        let flushed = slow_backend
            .flush_session()
            .expect("slow flush waits for FlushAck");
        assert!(
            flushed
                .iter()
                .any(|e| e.is_final && e.text == "samples=160 vad=0.90/true")
        );
        slow_backend.shutdown_worker().expect("shutdown");

        // 2. Unexpected worker EOF during flush returns an error (not Ok(events)).
        let crash_spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut crash_backend = ChildWorkerBackend::with_launcher(
            spec,
            Box::new(MockLauncher::new(
                MockBehavior::CrashDuringFlush,
                Arc::clone(&crash_spawns),
            )),
        );
        crash_backend
            .ensure_started(&AppConfig::default())
            .expect("start crash worker");
        let err = crash_backend
            .flush_session()
            .expect_err("EOF before FlushAck must error");
        assert!(err.to_string().contains("FlushAck"));
        assert!(!crash_backend.is_worker_running());
    }

    #[test]
    fn gpu_init_error_triggers_cpu_fallback_and_explicit_ep_change_re_enables_gpu() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let launcher = MockLauncher::new(MockBehavior::FailGpuOnceThenCpu, Arc::clone(&spawns));
        let requested_eps = Arc::clone(&launcher.requested_eps);
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"));
        let mut backend = ChildWorkerBackend::with_launcher(spec, Box::new(launcher));

        let mut config = AppConfig {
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

        // User explicitly switches EP to CUDA while worker is running in CPU fallback mode:
        // ensure_started must clear cpu_fallback_active BEFORE comparing keys and restart on CUDA!
        config.execution_provider = ExecutionProvider::Cuda;
        backend
            .ensure_started(&config)
            .expect("explicit EP change restarts on CUDA");
        assert_eq!(spawns.load(Ordering::SeqCst), 3);
        assert_eq!(
            backend.active_info().map(|info| info.active_ep),
            Some(ExecutionProvider::Cuda)
        );
        assert_eq!(
            *requested_eps.lock().expect("eps"),
            vec![
                ExecutionProvider::DirectMl,
                ExecutionProvider::Cpu,
                ExecutionProvider::Cuda
            ]
        );

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn ready_fallback_reason_propagates_to_take_fallback_notice() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"));
        let mut backend = ChildWorkerBackend::with_launcher(
            spec,
            Box::new(MockLauncher::new(
                MockBehavior::ReadyWithInternalFallbackNotice,
                Arc::clone(&spawns),
            )),
        );

        backend
            .ensure_started(&AppConfig::default())
            .expect("ready with internal fallback");
        let notice = backend
            .take_fallback_notice()
            .expect("Ready.fallback_reason must surface to parent");
        assert!(notice.contains("CUDA") && notice.contains("CPU"));
        assert!(backend.take_fallback_notice().is_none());

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn format_fallback_ep_reason_avoids_redundant_cpu_or_directml_wrapping() {
        assert_eq!(
            ChildWorkerBackend::format_fallback_ep_reason(
                "CUDA unavailable; continuing on CPU.",
                ExecutionProvider::Cpu
            ),
            "CUDA unavailable; continuing on CPU."
        );
        assert_eq!(
            ChildWorkerBackend::format_fallback_ep_reason(
                "CUDA initialization failed; fell back to CPU",
                ExecutionProvider::Cpu
            ),
            "CUDA initialization failed; fell back to CPU"
        );
        assert_eq!(
            ChildWorkerBackend::format_fallback_ep_reason(
                "CUDA provider unavailable; continuing with DirectML Encoder + CPU Decoder.",
                ExecutionProvider::DirectMl
            ),
            "CUDA provider unavailable; continuing with DirectML Encoder + CPU Decoder."
        );
        assert_eq!(
            ChildWorkerBackend::format_fallback_ep_reason(
                "DirectML device unavailable (dml_failed)",
                ExecutionProvider::Cpu
            ),
            "DirectML device unavailable (dml_failed) (falling back to CPU)"
        );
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

        let speech_vad = VadFrameDecision::new(0.90, true);
        let _ = backend
            .process_frame(&test_frame(AudioSource::Mic, 10), speech_vad)
            .expect("frame 1");
        thread::sleep(Duration::from_millis(25));
        let _ = backend
            .process_frame(&test_frame(AudioSource::Mic, 20), speech_vad)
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
            .with_flush_timeout(Duration::from_millis(200));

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
        }

        assert!(last_killed.load(Ordering::Acquire));
    }

    #[test]
    fn real_unresponsive_child_process_is_force_killed_without_orphans() {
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

    #[test]
    fn worker_timeouts_scale_for_large_gpu_profiles_without_inflating_small_or_short_timeouts() {
        use audex_core::catalog::{
            DEFAULT_ASR_PROFILE_ID, DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            PARAKEET_TDT_V3_PROFILE_ID, WHISPER_LARGE_V3_FP32_PROFILE_ID,
        };

        // Small profiles (< 1 GiB) stay at default 15 s startup / 10 s flush.
        for small_id in [
            DEFAULT_ASR_PROFILE_ID,
            PARAKEET_TDT_V3_PROFILE_ID,
            "unknown",
        ] {
            assert_eq!(
                effective_worker_startup_timeout(DEFAULT_WORKER_STARTUP_TIMEOUT, small_id),
                DEFAULT_WORKER_STARTUP_TIMEOUT
            );
            assert_eq!(
                effective_worker_flush_timeout(DEFAULT_WORKER_FLUSH_TIMEOUT, small_id),
                DEFAULT_WORKER_FLUSH_TIMEOUT
            );
        }

        // Short custom test timeouts are never inflated even for multi-GB LargeGpu profiles.
        let short = Duration::from_secs(2);
        for large_id in [
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
        ] {
            assert_eq!(effective_worker_startup_timeout(short, large_id), short);
            assert_eq!(effective_worker_flush_timeout(short, large_id), short);
        }

        // Multi-GB LargeGpu profiles scale cleanly within the 120 s startup / 60 s flush caps.
        let distil_startup = effective_worker_startup_timeout(
            DEFAULT_WORKER_STARTUP_TIMEOUT,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
        );
        let distil_flush = effective_worker_flush_timeout(
            DEFAULT_WORKER_FLUSH_TIMEOUT,
            DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
        );
        assert!(distil_startup > DEFAULT_WORKER_STARTUP_TIMEOUT);
        assert!(distil_startup <= MAX_SCALED_STARTUP_TIMEOUT);
        assert!(distil_flush > DEFAULT_WORKER_FLUSH_TIMEOUT);
        assert!(distil_flush <= MAX_SCALED_FLUSH_TIMEOUT);

        let large_v3_startup = effective_worker_startup_timeout(
            DEFAULT_WORKER_STARTUP_TIMEOUT,
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
        );
        let large_v3_flush = effective_worker_flush_timeout(
            DEFAULT_WORKER_FLUSH_TIMEOUT,
            WHISPER_LARGE_V3_FP32_PROFILE_ID,
        );
        assert!(large_v3_startup > distil_startup);
        assert!(large_v3_startup <= MAX_SCALED_STARTUP_TIMEOUT);
        assert!(large_v3_flush > distil_flush);
        assert!(large_v3_flush <= MAX_SCALED_FLUSH_TIMEOUT);

        // Caps hold even when a very large base timeout is supplied.
        assert_eq!(
            effective_worker_startup_timeout(
                Duration::from_secs(110),
                WHISPER_LARGE_V3_FP32_PROFILE_ID
            ),
            MAX_SCALED_STARTUP_TIMEOUT
        );
        assert_eq!(
            effective_worker_flush_timeout(
                Duration::from_secs(50),
                WHISPER_LARGE_V3_FP32_PROFILE_ID
            ),
            MAX_SCALED_FLUSH_TIMEOUT
        );
    }

    #[test]
    fn should_respawn_auto_cuda_worker_on_directml_covers_all_combinations() {
        // 1. Auto & explicit Cuda + CUDA pack installed + recoverable error or InitCrash + DirectML -> respawn.
        for ep in [ExecutionProvider::Auto, ExecutionProvider::Cuda] {
            assert!(should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::InitError { recoverable: true },
                true,
            ));
            assert!(should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::InitCrash,
                true,
            ));
            // Non-recoverable Init error (e.g. missing model file) -> do NOT respawn.
            assert!(!should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::InitError { recoverable: false },
                true,
            ));

            // 2. Ready CPU fallback + DirectML available -> respawn.
            assert!(should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cpu,
                    had_fallback_reason: true,
                },
                true,
            ));
            assert!(should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cpu,
                    had_fallback_reason: false,
                },
                true,
            ));
            // CPU-only profile (e.g. streaming-en) with no fallback reason -> do NOT respawn.
            assert!(!should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                false,
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cpu,
                    had_fallback_reason: false,
                },
                true,
            ));
            // CPU-only ASR profile where an add-on GPU fallback occurred -> respawn.
            assert!(should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                false,
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cpu,
                    had_fallback_reason: true,
                },
                true,
            ));

            // 3. CUDA active -> NO respawn.
            assert!(!should_respawn_auto_cuda_worker_on_directml(
                ep,
                true,
                true,
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cuda,
                    had_fallback_reason: false,
                },
                true,
            ));
        }

        // 4. DirectMl / Cpu explicit -> NEVER respawn onto DirectML.
        for ep in [ExecutionProvider::DirectMl, ExecutionProvider::Cpu] {
            for outcome in [
                AutoCudaInitOutcome::InitCrash,
                AutoCudaInitOutcome::InitError { recoverable: true },
                AutoCudaInitOutcome::Ready {
                    active_ep: ExecutionProvider::Cpu,
                    had_fallback_reason: true,
                },
            ] {
                assert!(
                    !should_respawn_auto_cuda_worker_on_directml(ep, true, true, outcome, true),
                    "explicit {ep:?} must never trigger DirectML respawn"
                );
            }
        }

        // 5. CUDA pack not installed OR DirectML unavailable -> NO respawn.
        for ep in [ExecutionProvider::Auto, ExecutionProvider::Cuda] {
            for (pack_installed, dml_available) in [(false, true), (true, false), (false, false)] {
                for outcome in [
                    AutoCudaInitOutcome::InitCrash,
                    AutoCudaInitOutcome::InitError { recoverable: true },
                    AutoCudaInitOutcome::Ready {
                        active_ep: ExecutionProvider::Cpu,
                        had_fallback_reason: true,
                    },
                ] {
                    assert!(!should_respawn_auto_cuda_worker_on_directml(
                        ep,
                        pack_installed,
                        true,
                        outcome,
                        dml_available,
                    ));
                }
            }
        }
    }

    #[test]
    fn auto_and_explicit_cuda_init_error_cpu_fallback_and_eof_crash_respawn_on_bundled_directml() {
        for requested_ep in [ExecutionProvider::Auto, ExecutionProvider::Cuda] {
            for behavior in [
                MockBehavior::AutoCudaInitErrorThenDirectMl,
                MockBehavior::AutoCudaCpuFallbackThenDirectMl,
                MockBehavior::AutoCudaInitCrashThenDirectMl,
            ] {
                let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let launcher = MockLauncher::new(behavior, Arc::clone(&spawns));
                let requested_eps = Arc::clone(&launcher.requested_eps);
                let requested_runtimes_dirs = Arc::clone(&launcher.requested_runtimes_dirs);
                let runtimes_dir = PathBuf::from("C:/Audex/runtimes");
                let spec =
                    WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
                        .with_runtimes_dir(runtimes_dir.clone());
                let mut backend = ChildWorkerBackend::with_launcher_and_probes(
                    spec,
                    Box::new(launcher),
                    Box::new(|_| true),
                    Box::new(|| true),
                );

                let mut config = AppConfig {
                    execution_provider: requested_ep,
                    ..AppConfig::default()
                };
                config
                    .set_active_model_profile("whisper-large-v3-fp32-gpu")
                    .expect("whisper large v3");

                backend
                    .ensure_started(&config)
                    .expect("CUDA fallback/crash respawns on DirectML");
                assert_eq!(spawns.load(Ordering::SeqCst), 2);
                assert_eq!(
                    backend.active_info().map(|info| info.active_ep),
                    Some(ExecutionProvider::DirectMl)
                );
                assert_eq!(
                    *requested_eps.lock().expect("eps"),
                    vec![requested_ep, ExecutionProvider::DirectMl]
                );
                assert_eq!(
                    *requested_runtimes_dirs.lock().expect("runtimes_dirs"),
                    vec![Some(runtimes_dir), None],
                    "respawned DirectML worker must receive runtimes_dir: None so it loads bundled DirectML"
                );

                let notice = backend
                    .take_fallback_notice()
                    .expect("must surface ONE concise fallback notice");
                assert!(
                    notice.contains("DirectML"),
                    "fallback notice must name DirectML: {notice}"
                );
                assert!(
                    !notice.contains("continuing on CPU"),
                    "DirectML fallback notice must not contain stale CPU wording: {notice}"
                );
                assert!(backend.take_fallback_notice().is_none());

                // Subsequent ensure_started with unchanged config reuses the DirectML worker.
                backend
                    .ensure_started(&config)
                    .expect("reuses DirectML fallback worker");
                assert_eq!(spawns.load(Ordering::SeqCst), 2);

                backend.shutdown_worker().expect("shutdown");
            }
        }
    }

    #[test]
    fn should_respawn_on_directml_short_circuits_before_expensive_hardware_probes() {
        let pack_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dml_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pack_calls_cb = Arc::clone(&pack_calls);
        let dml_calls_cb = Arc::clone(&dml_calls);

        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let launcher = MockLauncher::new(MockBehavior::AutoCudaActive, Arc::clone(&spawns));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_runtimes_dir(PathBuf::from("C:/Audex/runtimes"));
        let mut backend = ChildWorkerBackend::with_launcher_and_probes(
            spec,
            Box::new(launcher),
            Box::new(move |_| {
                pack_calls_cb.fetch_add(1, Ordering::SeqCst);
                false
            }),
            Box::new(move || {
                dml_calls_cb.fetch_add(1, Ordering::SeqCst);
                true
            }),
        );

        let mut gpu_cfg = AppConfig {
            execution_provider: ExecutionProvider::Auto,
            ..AppConfig::default()
        };
        gpu_cfg
            .set_active_model_profile("whisper-large-v3-fp32-gpu")
            .expect("whisper large v3");

        // When CUDA succeeds cleanly in Auto mode, NEITHER cuda_pack_checker NOR
        // directml_available_checker should be called!
        backend.ensure_started(&gpu_cfg).expect("CUDA active");
        assert_eq!(pack_calls.load(Ordering::SeqCst), 0);
        assert_eq!(dml_calls.load(Ordering::SeqCst), 0);

        // Short-circuit checks on pure conditions (zero probe calls).
        for (opts, outcome) in [
            (
                HandshakeOptions {
                    requested_ep: ExecutionProvider::Auto,
                    allow_fallback: false,
                    include_runtimes_dir: true,
                },
                AutoCudaInitOutcome::InitCrash,
            ),
            (
                HandshakeOptions {
                    requested_ep: ExecutionProvider::Auto,
                    allow_fallback: true,
                    include_runtimes_dir: false,
                },
                AutoCudaInitOutcome::InitCrash,
            ),
            (
                HandshakeOptions {
                    requested_ep: ExecutionProvider::DirectMl,
                    allow_fallback: true,
                    include_runtimes_dir: true,
                },
                AutoCudaInitOutcome::InitCrash,
            ),
            (
                HandshakeOptions {
                    requested_ep: ExecutionProvider::Auto,
                    allow_fallback: true,
                    include_runtimes_dir: true,
                },
                AutoCudaInitOutcome::InitError { recoverable: false },
            ),
        ] {
            assert!(!backend.should_respawn_on_directml(&gpu_cfg, opts, outcome));
        }
        assert_eq!(pack_calls.load(Ordering::SeqCst), 0);
        assert_eq!(dml_calls.load(Ordering::SeqCst), 0);

        // When pure conditions pass but cuda_pack_checker returns false, directml_available_checker
        // must still NOT be called!
        assert!(!backend.should_respawn_on_directml(
            &gpu_cfg,
            HandshakeOptions {
                requested_ep: ExecutionProvider::Auto,
                allow_fallback: true,
                include_runtimes_dir: true,
            },
            AutoCudaInitOutcome::InitCrash,
        ));
        assert_eq!(pack_calls.load(Ordering::SeqCst), 1);
        assert_eq!(dml_calls.load(Ordering::SeqCst), 0);

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn auto_mode_directml_respawn_still_falls_back_to_cpu_if_directml_also_fails() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let launcher = MockLauncher::new(
            MockBehavior::AutoCudaCpuFallbackThenDirectMlFailsToCpu,
            Arc::clone(&spawns),
        );
        let requested_eps = Arc::clone(&launcher.requested_eps);
        let requested_runtimes_dirs = Arc::clone(&launcher.requested_runtimes_dirs);
        let runtimes_dir = PathBuf::from("C:/Audex/runtimes");
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_runtimes_dir(runtimes_dir.clone());
        let mut backend = ChildWorkerBackend::with_launcher_and_probes(
            spec,
            Box::new(launcher),
            Box::new(|_| true),
            Box::new(|| true),
        );

        let mut config = AppConfig {
            execution_provider: ExecutionProvider::Auto,
            ..AppConfig::default()
        };
        config
            .set_active_model_profile("whisper-base-fp32-gpu")
            .expect("whisper base");

        backend
            .ensure_started(&config)
            .expect("falls back CUDA -> DirectML -> CPU");
        assert_eq!(spawns.load(Ordering::SeqCst), 3);
        assert_eq!(
            backend.active_info().map(|info| info.active_ep),
            Some(ExecutionProvider::Cpu)
        );
        assert_eq!(
            *requested_eps.lock().expect("eps"),
            vec![
                ExecutionProvider::Auto,
                ExecutionProvider::DirectMl,
                ExecutionProvider::Cpu,
            ]
        );
        assert_eq!(
            *requested_runtimes_dirs.lock().expect("runtimes_dirs"),
            vec![Some(runtimes_dir), None, None]
        );
        let notice = backend
            .take_fallback_notice()
            .expect("single concise fallback notice");
        assert!(notice.contains("CPU"), "notice: {notice}");

        backend.shutdown_worker().expect("shutdown");
    }

    #[test]
    fn auto_mode_active_cuda_worker_does_not_respawn() {
        let spawns = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let launcher = MockLauncher::new(MockBehavior::AutoCudaActive, Arc::clone(&spawns));
        let spec = WorkerLaunchSpec::custom("mock-worker", vec![], PathBuf::from("C:/models"))
            .with_runtimes_dir(PathBuf::from("C:/Audex/runtimes"));
        let mut backend = ChildWorkerBackend::with_launcher_and_probes(
            spec,
            Box::new(launcher),
            Box::new(|_| true),
            Box::new(|| true),
        );

        let mut config = AppConfig {
            execution_provider: ExecutionProvider::Auto,
            ..AppConfig::default()
        };
        config
            .set_active_model_profile("whisper-large-v3-fp32-gpu")
            .expect("whisper large v3");

        backend.ensure_started(&config).expect("CUDA active");
        assert_eq!(spawns.load(Ordering::SeqCst), 1);
        assert_eq!(
            backend.active_info().map(|info| info.active_ep),
            Some(ExecutionProvider::Cuda)
        );
        assert!(backend.take_fallback_notice().is_none());

        backend.shutdown_worker().expect("shutdown");
    }
}
