//! Windows WASAPI dual-source capture (microphone + system playback loopback),
//! `IMMNotificationClient` hot-plug detection, and sleep/wake recovery.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use audex_core::ports::{AudioDeviceEvent, AudioSource, DualAudioFrame, PortError};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError, bounded};
use thiserror::Error;
use tracing::{debug, info, warn};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::{RPC_E_CHANGED_MODE, S_FALSE, S_OK};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_E_RESOURCES_INVALIDATED,
    AUDCLNT_E_SERVICE_NOT_RUNNING, AUDCLNT_SHAREMODE, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_LOOPBACK, IAudioCaptureClient, IAudioClient, IMMDevice,
    IMMDeviceEnumerator, IMMNotificationClient, MMDeviceEnumerator, WAVE_FORMAT_PCM, WAVEFORMATEX,
    WAVEFORMATEXTENSIBLE, eCapture, eCommunications, eConsole, eRender,
};
use windows::Win32::Media::KernelStreaming::{KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE};
use windows::Win32::Media::Multimedia::{KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT};
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PropVariantClear, PropVariantToStringAlloc,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    CoUninitialize, STGM_READ,
};
use windows_core::PWSTR;

use crate::aec::DualAecProcessor;
use crate::noise_filter::MicNoiseFilter;
use crate::resampler::{
    MAX_SUPPORTED_SAMPLE_RATE_HZ, MIN_SUPPORTED_SAMPLE_RATE_HZ, MonoResampler, ResamplerError,
    SILENCE_DBFS, SampleFormat, TARGET_SAMPLE_RATE_HZ, VAD_FRAME_DURATION_MS, VAD_FRAME_SAMPLES,
    compute_rms_dbfs, decode_pcm_to_mono_into,
};

/// Default bounded capacity of the captured 16 kHz mono frame channel.
pub const DEFAULT_FRAME_CHANNEL_CAPACITY: usize = 256;

/// Default bounded capacity of the device hot-plug / power lifecycle event channel.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 64;

/// WASAPI share mode enforced for microphone and system loopback capture so Audex coexists
/// cleanly with other Windows voice applications (`#16`).
pub const WASAPI_CAPTURE_SHARE_MODE: AUDCLNT_SHAREMODE = AUDCLNT_SHAREMODE_SHARED;

/// Shared-mode WASAPI buffer duration in 100-nanosecond units (`100 ms`).
const WASAPI_BUFFER_DURATION_HNS: i64 = 1_000_000;

/// Duration of zero-packet loopback idleness before resetting the live meter to silence.
const IDLE_METER_RESET_MS: u64 = 150;

/// Maximum sleep slice while backing off or suspended so stop/hot-plug wakes promptly.
const WAKE_POLL_SLICE_MS: u64 = 20;

/// Maximum number of `32 ms` zero-filled tail frames synthesized for idle `System` loopback
/// playback (`64 * 32 ms = 2,048 ms`), comfortably exceeding both WebRTC AEC3's `1,000 ms`
/// idle hangover and worker ASR's `640 ms` endpointing silence threshold without emitting endless
/// synthetic frames during standby.
const SYSTEM_IDLE_TAIL_SILENCE_FRAMES: usize = 64;

/// Idle poll timeout for the dedicated `audex-aec` thread; shutdown wakes immediately via
/// [`AecWorkerMessage::Stop`].
const AEC_IDLE_POLL_MS: u64 = 100;

/// Snapshot of live microphone (post-AEC3 and post-[`MicNoiseFilter`]) and system playback RMS
/// levels and active device names.
///
/// Read lock-free for RMS meters while active device names update only on device open/loss.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveAudioLevels {
    pub mic_dbfs: f32,
    pub system_dbfs: f32,
    pub mic_device: Option<String>,
    pub system_device: Option<String>,
}

impl Default for LiveAudioLevels {
    fn default() -> Self {
        Self {
            mic_dbfs: SILENCE_DBFS,
            system_dbfs: SILENCE_DBFS,
            mic_device: None,
            system_device: None,
        }
    }
}

/// Counts of frames dropped due to bounded-channel backpressure per audio source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DroppedFrameCounts {
    pub mic: u64,
    pub system: u64,
}

/// Tunable parameters for [`DualWasapiCapture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualCaptureConfig {
    pub frame_channel_capacity: usize,
    pub event_channel_capacity: usize,
    pub initial_retry_backoff_ms: u64,
    pub max_retry_backoff_ms: u64,
    pub poll_interval_ms: u64,
}

impl Default for DualCaptureConfig {
    fn default() -> Self {
        Self {
            frame_channel_capacity: DEFAULT_FRAME_CHANNEL_CAPACITY,
            event_channel_capacity: DEFAULT_EVENT_CHANNEL_CAPACITY,
            initial_retry_backoff_ms: 200,
            max_retry_backoff_ms: 2_000,
            poll_interval_ms: 16,
        }
    }
}

/// Lock-free hot-path audio telemetry shared between capture/AEC threads and UI readers.
#[derive(Debug)]
pub(crate) struct AudioTelemetry {
    mic_dbfs_bits: AtomicU32,
    system_dbfs_bits: AtomicU32,
    mic_dropped_frames: AtomicU64,
    system_dropped_frames: AtomicU64,
    mic_device: RwLock<Option<String>>,
    system_device: RwLock<Option<String>>,
}

impl Default for AudioTelemetry {
    fn default() -> Self {
        Self {
            mic_dbfs_bits: AtomicU32::new(SILENCE_DBFS.to_bits()),
            system_dbfs_bits: AtomicU32::new(SILENCE_DBFS.to_bits()),
            mic_dropped_frames: AtomicU64::new(0),
            system_dropped_frames: AtomicU64::new(0),
            mic_device: RwLock::new(None),
            system_device: RwLock::new(None),
        }
    }
}

impl AudioTelemetry {
    /// Atomically updates the live RMS level for `source` with zero locks.
    #[inline]
    pub(crate) fn set_rms_dbfs(&self, source: AudioSource, dbfs: f32) {
        let bits = dbfs.to_bits();
        match source {
            AudioSource::Mic => self.mic_dbfs_bits.store(bits, Ordering::Relaxed),
            AudioSource::System => self.system_dbfs_bits.store(bits, Ordering::Relaxed),
        }
    }

    /// Returns the atomic dropped-frame counter for `source`.
    #[inline]
    pub(crate) fn dropped_counter(&self, source: AudioSource) -> &AtomicU64 {
        match source {
            AudioSource::Mic => &self.mic_dropped_frames,
            AudioSource::System => &self.system_dropped_frames,
        }
    }

    /// Updates the active device display name on cold open/close transitions.
    pub(crate) fn set_device_name(&self, source: AudioSource, name: Option<String>) {
        let lock = match source {
            AudioSource::Mic => &self.mic_device,
            AudioSource::System => &self.system_device,
        };
        if let Ok(mut guard) = lock.write() {
            *guard = name;
        }
    }

    /// Reads the current live audio levels and device names.
    pub(crate) fn snapshot(&self) -> LiveAudioLevels {
        let mic_device = self.mic_device.read().ok().and_then(|g| g.clone());
        let system_device = self.system_device.read().ok().and_then(|g| g.clone());
        LiveAudioLevels {
            mic_dbfs: f32::from_bits(self.mic_dbfs_bits.load(Ordering::Relaxed)),
            system_dbfs: f32::from_bits(self.system_dbfs_bits.load(Ordering::Relaxed)),
            mic_device,
            system_device,
        }
    }

    /// Reads cumulative non-blocking dropped frame counts.
    pub(crate) fn dropped_frames(&self) -> DroppedFrameCounts {
        DroppedFrameCounts {
            mic: self.mic_dropped_frames.load(Ordering::Relaxed),
            system: self.system_dropped_frames.load(Ordering::Relaxed),
        }
    }
}

/// In-band message delivered from WASAPI capture threads and lifecycle hooks to `audex-aec`.
#[derive(Debug)]
enum AecWorkerMessage {
    /// Captured `16 kHz` mono frame tagged with the per-source capture epoch from
    /// [`CaptureControl::source_epoch`] active when read.
    Frame { epoch: u64, frame: DualAudioFrame },
    /// Explicit in-band reset barrier emitted on device open/switch/loss or OS suspend/wake.
    Reset { epoch: u64 },
    /// Shutdown wakeup sentinel emitted by [`CaptureControl::signal_stop`].
    Stop,
}

/// Shared atomic control flags coordinating shutdown, hot-plug rebinds, AEC resets, and sleep/wake.
#[derive(Debug)]
pub(crate) struct CaptureControl {
    stop: AtomicBool,
    suspended: AtomicBool,
    mic_rebind: AtomicBool,
    system_rebind: AtomicBool,
    mic_wake_recovery: AtomicBool,
    system_wake_recovery: AtomicBool,
    topology_epoch: AtomicU64,
    mic_epoch: AtomicU64,
    system_epoch: AtomicU64,
    aec_reset_epoch: AtomicU64,
    dropped_events: AtomicU64,
    start_instant: Instant,
    event_tx: Sender<AudioDeviceEvent>,
    aec_tx: Option<Sender<AecWorkerMessage>>,
}

impl CaptureControl {
    pub(crate) fn new(event_tx: Sender<AudioDeviceEvent>) -> Self {
        Self::with_start_instant_and_aec(event_tx, Instant::now(), None)
    }

    fn with_start_instant_and_aec(
        event_tx: Sender<AudioDeviceEvent>,
        start_instant: Instant,
        aec_tx: Option<Sender<AecWorkerMessage>>,
    ) -> Self {
        Self {
            stop: AtomicBool::new(false),
            suspended: AtomicBool::new(false),
            mic_rebind: AtomicBool::new(false),
            system_rebind: AtomicBool::new(false),
            mic_wake_recovery: AtomicBool::new(false),
            system_wake_recovery: AtomicBool::new(false),
            topology_epoch: AtomicU64::new(0),
            mic_epoch: AtomicU64::new(0),
            system_epoch: AtomicU64::new(0),
            aec_reset_epoch: AtomicU64::new(0),
            dropped_events: AtomicU64::new(0),
            start_instant,
            event_tx,
            aec_tx,
        }
    }

    #[inline]
    pub(crate) fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    pub(crate) fn signal_stop(&self) {
        self.stop.store(true, Ordering::Release);
        if let Some(tx) = &self.aec_tx {
            let _ = tx.try_send(AecWorkerMessage::Stop);
        }
    }

    #[inline]
    pub(crate) fn is_suspended(&self) -> bool {
        self.suspended.load(Ordering::Acquire)
    }

    pub(crate) fn request_rebind(&self, source: AudioSource) {
        match source {
            AudioSource::Mic => self.mic_rebind.store(true, Ordering::Release),
            AudioSource::System => self.system_rebind.store(true, Ordering::Release),
        }
    }

    fn take_rebind(&self, source: AudioSource) -> bool {
        match source {
            AudioSource::Mic => self.mic_rebind.swap(false, Ordering::AcqRel),
            AudioSource::System => self.system_rebind.swap(false, Ordering::AcqRel),
        }
    }

    fn has_rebind(&self, source: AudioSource) -> bool {
        match source {
            AudioSource::Mic => self.mic_rebind.load(Ordering::Acquire),
            AudioSource::System => self.system_rebind.load(Ordering::Acquire),
        }
    }

    fn take_wake_recovery(&self, source: AudioSource) -> bool {
        match source {
            AudioSource::Mic => self.mic_wake_recovery.swap(false, Ordering::AcqRel),
            AudioSource::System => self.system_wake_recovery.swap(false, Ordering::AcqRel),
        }
    }

    pub(crate) fn bump_topology_epoch(&self) {
        self.topology_epoch.fetch_add(1, Ordering::AcqRel);
    }

    fn topology_epoch(&self) -> u64 {
        self.topology_epoch.load(Ordering::Acquire)
    }

    /// Returns the monotonic capture epoch for `source` used to detect stale frames.
    pub(crate) fn source_epoch(&self, source: AudioSource) -> u64 {
        match source {
            AudioSource::Mic => self.mic_epoch.load(Ordering::Acquire),
            AudioSource::System => self.system_epoch.load(Ordering::Acquire),
        }
    }

    /// Invalidates pre-reset frames for `source` only and signals the dedicated AEC3 worker to
    /// reset its adaptive filter and partial chunk buffers, returning the new monotonic AEC reset
    /// epoch without ever blocking the caller.
    ///
    /// Release-Acquire happens-before invariant: incrementing `source`'s epoch (`AcqRel`) before
    /// `aec_reset_epoch` (`AcqRel`) guarantees that [`handle_aec_message`] (which loads
    /// `aec_reset_epoch` with `Acquire` before `source_epoch` with `Acquire`) can never observe
    /// a bumped `aec_reset_epoch` from `source` without also observing its bumped `source_epoch`.
    pub(crate) fn bump_source_aec_reset_epoch(&self, source: AudioSource) -> u64 {
        match source {
            AudioSource::Mic => self.mic_epoch.fetch_add(1, Ordering::AcqRel),
            AudioSource::System => self.system_epoch.fetch_add(1, Ordering::AcqRel),
        };
        self.bump_global_aec_reset_only()
    }

    /// Invalidates pre-reset frames for both sources and signals the dedicated AEC3 worker to
    /// reset its adaptive filter and partial chunk buffers, returning the new monotonic AEC reset
    /// epoch without ever blocking the caller.
    ///
    /// Used on global transitions (OS suspend/resume) affecting both streams. Both per-source
    /// epochs are incremented (`AcqRel`) before `aec_reset_epoch` (`AcqRel`) to uphold the same
    /// Release-Acquire happens-before invariant with [`handle_aec_message`].
    pub(crate) fn bump_aec_reset_epoch(&self) -> u64 {
        self.mic_epoch.fetch_add(1, Ordering::AcqRel);
        self.system_epoch.fetch_add(1, Ordering::AcqRel);
        self.bump_global_aec_reset_only()
    }

    fn bump_global_aec_reset_only(&self) -> u64 {
        let new_epoch = self.aec_reset_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(tx) = &self.aec_tx {
            let _ = tx.try_send(AecWorkerMessage::Reset { epoch: new_epoch });
        }
        new_epoch
    }

    /// Returns the monotonic AEC3 reset epoch observed by the `audex-aec` thread.
    pub(crate) fn aec_reset_epoch(&self) -> u64 {
        self.aec_reset_epoch.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn elapsed_ms(&self) -> u64 {
        let ms = self.start_instant.elapsed().as_millis();
        u64::try_from(ms).unwrap_or(u64::MAX)
    }

    /// Emits a device lifecycle event without ever blocking the caller.
    pub(crate) fn emit_event(&self, event: AudioDeviceEvent) {
        if !send_non_blocking(&self.event_tx, event, &self.dropped_events) {
            warn!("audio device event channel full or disconnected; event dropped");
        }
    }

    /// Handles Windows `WM_POWERBROADCAST` suspend/resume notifications.
    ///
    /// On wake (`suspended == false`), always schedules rebind, wake recovery, and an AEC3 filter
    /// reset for both sources even when `suspended` was previously `false` (Windows S0ix Modern
    /// Standby may deliver wake broadcasts without a preceding `PBT_APMSUSPEND`).
    pub(crate) fn notify_power_event(&self, suspended: bool) {
        if suspended {
            if !self.suspended.swap(true, Ordering::AcqRel) {
                info!("audio capture suspending due to OS power event");
                self.bump_aec_reset_epoch();
                self.emit_event(AudioDeviceEvent::SystemSuspended);
            }
        } else {
            let was_suspended = self.suspended.swap(false, Ordering::AcqRel);
            info!(
                was_suspended,
                "audio capture resuming after OS wake; scheduling device rebind"
            );
            self.mic_wake_recovery.store(true, Ordering::Release);
            self.system_wake_recovery.store(true, Ordering::Release);
            self.request_rebind(AudioSource::Mic);
            self.request_rebind(AudioSource::System);
            self.bump_topology_epoch();
            self.bump_aec_reset_epoch();
            self.emit_event(AudioDeviceEvent::SystemResumed);
        }
    }
}

/// Sends `item` onto a bounded channel without blocking, incrementing `dropped_counter` when full.
pub fn send_non_blocking<T>(tx: &Sender<T>, item: T, dropped_counter: &AtomicU64) -> bool {
    match tx.try_send(item) {
        Ok(()) => true,
        Err(TrySendError::Full(_)) => {
            dropped_counter.fetch_add(1, Ordering::Relaxed);
            false
        }
        Err(TrySendError::Disconnected(_)) => false,
    }
}

/// Shareable, cloneable control and telemetry handle for an active dual-source capture session.
///
/// Designed to be cloned into the Win32 UI thread for Settings live audio meters and
/// `WM_POWERBROADCAST` sleep/wake hooks without blocking audio capture threads.
#[derive(Debug, Clone)]
pub struct DualCaptureHandle {
    control: Arc<CaptureControl>,
    telemetry: Arc<AudioTelemetry>,
}

impl DualCaptureHandle {
    pub(crate) const fn new(control: Arc<CaptureControl>, telemetry: Arc<AudioTelemetry>) -> Self {
        Self { control, telemetry }
    }

    /// Returns a lock-free RMS level snapshot and the currently bound device names.
    pub fn live_levels(&self) -> LiveAudioLevels {
        self.telemetry.snapshot()
    }

    /// Returns cumulative frame drop counts caused by downstream backpressure.
    pub fn dropped_frames(&self) -> DroppedFrameCounts {
        self.telemetry.dropped_frames()
    }

    /// Notifies capture threads that Windows is suspending (`true`) or resuming (`false`).
    pub fn notify_power_event(&self, suspended: bool) {
        self.control.notify_power_event(suspended);
    }

    /// Requests an immediate device rebind for `source`.
    pub fn request_rebind(&self, source: AudioSource) {
        self.control.request_rebind(source);
    }

    /// Signals capture threads to stop asynchronously.
    pub fn signal_stop(&self) {
        self.control.signal_stop();
    }

    /// Returns `true` until stop has been signaled.
    pub fn is_running(&self) -> bool {
        !self.control.is_stopped()
    }
}

/// Result of reading available packets from an active capture endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadStatus {
    /// One or more audio frames were decoded into the mono scratch buffer.
    Data,
    /// No packets are currently queued by the OS audio engine.
    NoPacketYet,
}

/// Errors returned by an audio capture endpoint during open or packet read.
#[derive(Debug, Error)]
enum EndpointError {
    #[error("audio device invalidated: {0}")]
    DeviceInvalidated(String),
    #[error("no default audio device available: {0}")]
    NoDevice(String),
    #[error("unsupported audio mix format: {0}")]
    UnsupportedFormat(String),
    #[error("WASAPI operation failed: {0}")]
    Wasapi(String),
    #[error("resampler error: {0}")]
    Resampler(#[from] ResamplerError),
}

/// Active single-source capture endpoint abstraction (real WASAPI or synthetic test double).
trait CaptureEndpoint {
    fn device_id(&self) -> &str;
    fn device_name(&self) -> &str;
    fn sample_rate_hz(&self) -> u32;
    fn drains_to_empty(&self) -> bool {
        false
    }
    fn read_packets(
        &mut self,
        out_mono: &mut Vec<f32>,
        control: &CaptureControl,
    ) -> Result<ReadStatus, EndpointError>;
    fn stop(&mut self);
}

/// Thread-local capture session created inside a dedicated worker thread.
trait EndpointSession {
    type Endpoint: CaptureEndpoint;

    fn open_default(&mut self, source: AudioSource) -> Result<Self::Endpoint, EndpointError>;

    fn default_device_id(&mut self, source: AudioSource) -> Result<String, EndpointError>;
}

/// Sendable factory creating a thread-local [`EndpointSession`] on the worker thread.
trait EndpointFactory: Send + 'static {
    type Session: EndpointSession;

    fn start_session(
        &mut self,
        control: &Arc<CaptureControl>,
        register_notifications: bool,
    ) -> Result<Self::Session, EndpointError>;
}

/// Opens the default endpoint for `source` and initializes its matching `MonoResampler`.
fn open_endpoint_with_resampler<S: EndpointSession>(
    session: &mut S,
    source: AudioSource,
) -> Result<(S::Endpoint, MonoResampler), EndpointError> {
    let mut endpoint = session.open_default(source)?;
    let sample_rate_hz = endpoint.sample_rate_hz();
    match MonoResampler::new(sample_rate_hz) {
        Ok(resampler) => Ok((endpoint, resampler)),
        Err(err) => {
            endpoint.stop();
            Err(EndpointError::Resampler(err))
        }
    }
}

/// Runs one dedicated capture thread for either [`AudioSource::Mic`] or [`AudioSource::System`].
fn run_source_worker<F: EndpointFactory>(
    source: AudioSource,
    mut factory: F,
    register_notifications: bool,
    config: DualCaptureConfig,
    control: &Arc<CaptureControl>,
    telemetry: &AudioTelemetry,
    frame_tx: &Sender<AecWorkerMessage>,
) {
    let mut session: Option<F::Session> = None;
    let mut currently_lost = false;
    let mut last_device_id: Option<String> = None;
    let mut last_emitted_ts_ms: Option<u64> = None;
    let mut backoff_ms = config.initial_retry_backoff_ms.max(1);
    let mut scratch_mono = Vec::with_capacity(4_096);
    let mut produced_frames = Vec::with_capacity(8);

    while !control.is_stopped() {
        if control.is_suspended() {
            telemetry.set_rms_dbfs(source, SILENCE_DBFS);
            sleep_while_suspended(control);
            continue;
        }

        let _ = control.take_rebind(source);
        let mut seen_epoch = control.topology_epoch();

        let active_session = match session.as_mut() {
            Some(existing) => existing,
            None => match factory.start_session(control, register_notifications) {
                Ok(created) => session.insert(created),
                Err(err) => {
                    warn!(%source, error = %err, "failed to initialize audio capture session; retrying");
                    recover_from_failure(
                        source,
                        &err.to_string(),
                        &mut currently_lost,
                        &mut backoff_ms,
                        config.max_retry_backoff_ms,
                        seen_epoch,
                        control,
                        telemetry,
                    );
                    continue;
                }
            },
        };

        let (mut endpoint, mut resampler) =
            match open_endpoint_with_resampler(active_session, source) {
                Ok(pair) => pair,
                Err(err) => {
                    warn!(%source, error = %err, "failed to open default audio endpoint");
                    recover_from_failure(
                        source,
                        &err.to_string(),
                        &mut currently_lost,
                        &mut backoff_ms,
                        config.max_retry_backoff_ms,
                        seen_epoch,
                        control,
                        telemetry,
                    );
                    continue;
                }
            };

        // Reset retry backoff and AEC3 filter state after opening or rebinding an endpoint.
        backoff_ms = config.initial_retry_backoff_ms.max(1);
        control.bump_source_aec_reset_epoch(source);
        let device_id = endpoint.device_id().to_owned();
        let device_name = endpoint.device_name().to_owned();
        let sample_rate_hz = endpoint.sample_rate_hz();
        let post_wake = control.take_wake_recovery(source);

        telemetry.set_device_name(source, Some(device_name.clone()));
        if currently_lost || post_wake {
            info!(%source, device = %device_name, "audio device recovered");
            control.emit_event(AudioDeviceEvent::DeviceRecovered {
                source,
                device_name: device_name.clone(),
            });
            currently_lost = false;
        } else if last_device_id.as_deref() != Some(device_id.as_str()) {
            info!(%source, device = %device_name, sample_rate_hz, "audio device active");
            control.emit_event(AudioDeviceEvent::DeviceChanged {
                source,
                device_name: device_name.clone(),
            });
        }
        last_device_id = Some(device_id.clone());

        let outcome = pump_endpoint_loop(
            source,
            active_session,
            &mut endpoint,
            &mut resampler,
            &device_id,
            &mut seen_epoch,
            &mut last_emitted_ts_ms,
            config.poll_interval_ms,
            control,
            telemetry,
            frame_tx,
            &mut scratch_mono,
            &mut produced_frames,
        );
        endpoint.stop();
        telemetry.set_rms_dbfs(source, SILENCE_DBFS);

        if let Err(err) = outcome {
            warn!(%source, error = %err, "audio capture interrupted; scheduling recovery");
            recover_from_failure(
                source,
                &err.to_string(),
                &mut currently_lost,
                &mut backoff_ms,
                config.max_retry_backoff_ms,
                seen_epoch,
                control,
                telemetry,
            );
        }
    }

    telemetry.set_rms_dbfs(source, SILENCE_DBFS);
    telemetry.set_device_name(source, None);
}

#[allow(clippy::too_many_arguments)]
fn emit_produced_frames(
    source: AudioSource,
    source_epoch: u64,
    produced_frames: &mut Vec<Vec<f32>>,
    now_ms: u64,
    last_emitted_ts_ms: &mut Option<u64>,
    telemetry: &AudioTelemetry,
    frame_tx: &Sender<AecWorkerMessage>,
) {
    let count = produced_frames.len();
    if count == 0 {
        return;
    }

    let dropped_counter = telemetry.dropped_counter(source);
    for (idx, samples) in produced_frames.drain(..).enumerate() {
        let rms_dbfs = compute_rms_dbfs(&samples);

        let frames_behind = u64::try_from(count - 1 - idx).unwrap_or(0);
        let raw_ts = now_ms.saturating_sub(frames_behind.saturating_mul(VAD_FRAME_DURATION_MS));
        let timestamp_ms = match *last_emitted_ts_ms {
            Some(prev) => raw_ts.max(prev.saturating_add(1)),
            None => raw_ts,
        };
        *last_emitted_ts_ms = Some(timestamp_ms);

        let frame = DualAudioFrame {
            source,
            samples,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            rms_dbfs,
            timestamp_ms,
        };
        let _ = send_non_blocking(
            frame_tx,
            AecWorkerMessage::Frame {
                epoch: source_epoch,
                frame,
            },
            dropped_counter,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn pump_endpoint_loop<S: EndpointSession>(
    source: AudioSource,
    session: &mut S,
    endpoint: &mut S::Endpoint,
    resampler: &mut MonoResampler,
    active_device_id: &str,
    seen_epoch: &mut u64,
    last_emitted_ts_ms: &mut Option<u64>,
    poll_interval_ms: u64,
    control: &CaptureControl,
    telemetry: &AudioTelemetry,
    frame_tx: &Sender<AecWorkerMessage>,
    scratch_mono: &mut Vec<f32>,
    produced_frames: &mut Vec<Vec<f32>>,
) -> Result<(), EndpointError> {
    let mut last_packet_at = Instant::now();
    let mut had_recent_audio = false;
    let mut last_silence_emit_at: Option<Instant> = None;
    let mut idle_silence_frames_emitted = 0_usize;

    while !control.is_stopped() && !control.is_suspended() {
        if control.take_rebind(source) {
            debug!(%source, "rebind requested; cycling endpoint cleanly");
            return Ok(());
        }

        let current_epoch = control.topology_epoch();
        if current_epoch != *seen_epoch {
            *seen_epoch = current_epoch;
            match session.default_device_id(source) {
                Ok(default_id) if default_id != active_device_id => {
                    debug!(%source, "default endpoint changed during topology update");
                    return Ok(());
                }
                Ok(_) => {}
                Err(err) => return Err(err),
            }
        }

        // Snapshot this source's capture epoch before reading packets so any frame captured prior
        // to a concurrent device loss, switch, or OS suspend affecting this source is tagged with
        // the pre-reset epoch and dropped cleanly by `audex-aec` without dropping sibling frames.
        let frame_epoch = control.source_epoch(source);
        scratch_mono.clear();
        match endpoint.read_packets(scratch_mono, control)? {
            ReadStatus::Data => {
                last_packet_at = Instant::now();
                had_recent_audio = true;
                last_silence_emit_at = None;
                idle_silence_frames_emitted = 0;
                produced_frames.clear();
                resampler.push_mono_into(scratch_mono, produced_frames)?;
                let now_ms = control.elapsed_ms();
                emit_produced_frames(
                    source,
                    frame_epoch,
                    produced_frames,
                    now_ms,
                    last_emitted_ts_ms,
                    telemetry,
                    frame_tx,
                );
                if endpoint.drains_to_empty() && !control.is_stopped() && !control.is_suspended() {
                    thread::sleep(Duration::from_millis(poll_interval_ms.max(1)));
                }
            }
            ReadStatus::NoPacketYet => {
                if last_packet_at.elapsed() >= Duration::from_millis(IDLE_METER_RESET_MS) {
                    telemetry.set_rms_dbfs(source, SILENCE_DBFS);

                    if source == AudioSource::System && had_recent_audio {
                        produced_frames.clear();
                        resampler.flush_tail_zero_padded(produced_frames)?;
                        if !produced_frames.is_empty() {
                            let flushed_count = produced_frames.len();
                            let now_ms = control.elapsed_ms();
                            emit_produced_frames(
                                source,
                                frame_epoch,
                                produced_frames,
                                now_ms,
                                last_emitted_ts_ms,
                                telemetry,
                                frame_tx,
                            );
                            idle_silence_frames_emitted =
                                idle_silence_frames_emitted.saturating_add(flushed_count);
                            last_silence_emit_at = Some(Instant::now());
                        } else if last_silence_emit_at.is_none_or(|t| {
                            t.elapsed() >= Duration::from_millis(VAD_FRAME_DURATION_MS)
                        }) {
                            produced_frames.push(vec![0.0_f32; VAD_FRAME_SAMPLES]);
                            let now_ms = control.elapsed_ms();
                            emit_produced_frames(
                                source,
                                frame_epoch,
                                produced_frames,
                                now_ms,
                                last_emitted_ts_ms,
                                telemetry,
                                frame_tx,
                            );
                            idle_silence_frames_emitted =
                                idle_silence_frames_emitted.saturating_add(1);
                            last_silence_emit_at = Some(Instant::now());
                        }

                        if idle_silence_frames_emitted >= SYSTEM_IDLE_TAIL_SILENCE_FRAMES {
                            had_recent_audio = false;
                            last_silence_emit_at = None;
                        }
                    }
                }
                thread::sleep(Duration::from_millis(poll_interval_ms.max(1)));
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn recover_from_failure(
    source: AudioSource,
    reason: &str,
    currently_lost: &mut bool,
    backoff_ms: &mut u64,
    max_retry_backoff_ms: u64,
    seen_epoch: u64,
    control: &CaptureControl,
    telemetry: &AudioTelemetry,
) {
    handle_device_loss(source, reason, currently_lost, control, telemetry);
    sleep_interruptible(*backoff_ms, control, source, seen_epoch);
    *backoff_ms = next_backoff_ms(*backoff_ms, max_retry_backoff_ms);
}

fn handle_device_loss(
    source: AudioSource,
    reason: &str,
    currently_lost: &mut bool,
    control: &CaptureControl,
    telemetry: &AudioTelemetry,
) {
    telemetry.set_rms_dbfs(source, SILENCE_DBFS);
    telemetry.set_device_name(source, None);
    if !*currently_lost {
        control.bump_source_aec_reset_epoch(source);
        control.emit_event(AudioDeviceEvent::DeviceLost {
            source,
            reason: reason.to_owned(),
        });
        *currently_lost = true;
    }
}

fn next_backoff_ms(current_ms: u64, max_ms: u64) -> u64 {
    current_ms
        .saturating_mul(2)
        .min(max_ms.max(current_ms.max(1)))
}

fn sleep_while_suspended(control: &CaptureControl) {
    while control.is_suspended() && !control.is_stopped() {
        thread::sleep(Duration::from_millis(WAKE_POLL_SLICE_MS));
    }
}

fn sleep_interruptible(
    total_ms: u64,
    control: &CaptureControl,
    source: AudioSource,
    seen_epoch: u64,
) {
    let deadline = Instant::now() + Duration::from_millis(total_ms);
    while Instant::now() < deadline {
        if control.is_stopped()
            || control.is_suspended()
            || control.has_rebind(source)
            || control.topology_epoch() != seen_epoch
        {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        let slice = remaining.min(Duration::from_millis(WAKE_POLL_SLICE_MS));
        if slice.is_zero() {
            break;
        }
        thread::sleep(slice);
    }
}

/// Runs the dedicated `!Send` WebRTC AEC3 + microphone noise-filter thread (`audex-aec`).
///
/// Consumes epoch-tagged `16 kHz` mono frames and in-band reset barriers from WASAPI capture
/// threads and lifecycle hooks, drops stale pre-reset frames, resets AEC3 and [`MicNoiseFilter`]
/// state whenever `CaptureControl::aec_reset_epoch` advances (device switch, loss, recovery, or
/// OS suspend/wake), applies always-on microphone high-pass and stationary spectral noise
/// preprocessing unconditionally to emitted `Mic` frames (leaving `System` frames untouched),
/// updates live post-filter `Mic` and `System` RMS telemetry, and emits processed frames
/// non-blockingly.
fn run_aec_worker(
    control: &CaptureControl,
    telemetry: &AudioTelemetry,
    raw_frame_rx: &Receiver<AecWorkerMessage>,
    out_frame_tx: &Sender<DualAudioFrame>,
) {
    let mut processor = match DualAecProcessor::new() {
        Ok(proc) => Some(proc),
        Err(err) => {
            warn!(
                error = %err,
                "failed to initialize WebRTC AEC3 processor; falling back to raw audio passthrough"
            );
            None
        }
    };
    let mut mic_noise_filter = MicNoiseFilter::new();
    let mut last_reset_epoch = control.aec_reset_epoch();

    while !control.is_stopped() {
        match raw_frame_rx.recv_timeout(Duration::from_millis(AEC_IDLE_POLL_MS)) {
            Ok(AecWorkerMessage::Stop) | Err(RecvTimeoutError::Disconnected) => break,
            Ok(message) => {
                handle_aec_message(
                    message,
                    control,
                    &mut last_reset_epoch,
                    &mut processor,
                    &mut mic_noise_filter,
                    telemetry,
                    out_frame_tx,
                );
            }
            Err(RecvTimeoutError::Timeout) => {
                apply_aec_reset(
                    control.aec_reset_epoch(),
                    &mut last_reset_epoch,
                    &mut processor,
                    &mut mic_noise_filter,
                );
            }
        }
    }
}

fn apply_aec_reset(
    target_epoch: u64,
    last_reset_epoch: &mut u64,
    processor: &mut Option<DualAecProcessor>,
    mic_noise_filter: &mut MicNoiseFilter,
) {
    if target_epoch > *last_reset_epoch {
        *last_reset_epoch = target_epoch;
        if let Some(proc) = processor.as_mut() {
            debug!(
                aec_reset_epoch = target_epoch,
                "resetting WebRTC AEC3 filter state"
            );
            proc.reset();
        }
        mic_noise_filter.reset();
    }
}

fn handle_aec_message(
    message: AecWorkerMessage,
    control: &CaptureControl,
    last_reset_epoch: &mut u64,
    processor: &mut Option<DualAecProcessor>,
    mic_noise_filter: &mut MicNoiseFilter,
    telemetry: &AudioTelemetry,
    out_frame_tx: &Sender<DualAudioFrame>,
) {
    // Load `aec_reset_epoch` (`Acquire`) before `source_epoch` (`Acquire`) to pair with
    // `bump_source_aec_reset_epoch` / `bump_aec_reset_epoch`, which bump per-source epoch(s)
    // before `aec_reset_epoch`.
    let current_aec_epoch = control.aec_reset_epoch();
    match message {
        AecWorkerMessage::Stop => {}
        AecWorkerMessage::Reset { epoch } => {
            apply_aec_reset(
                epoch.max(current_aec_epoch),
                last_reset_epoch,
                processor,
                mic_noise_filter,
            );
        }
        AecWorkerMessage::Frame { epoch, frame } => {
            let current_source_epoch = control.source_epoch(frame.source);
            if epoch < current_source_epoch {
                apply_aec_reset(
                    control.aec_reset_epoch(),
                    last_reset_epoch,
                    processor,
                    mic_noise_filter,
                );
                return;
            }
            apply_aec_reset(
                current_aec_epoch,
                last_reset_epoch,
                processor,
                mic_noise_filter,
            );
            if let Some(proc) = processor.as_mut() {
                for processed in proc.process_frame(frame) {
                    emit_processed_frame(processed, mic_noise_filter, telemetry, out_frame_tx);
                }
            } else {
                emit_processed_frame(frame, mic_noise_filter, telemetry, out_frame_tx);
            }
        }
    }
}

fn emit_processed_frame(
    mut frame: DualAudioFrame,
    mic_noise_filter: &mut MicNoiseFilter,
    telemetry: &AudioTelemetry,
    out_frame_tx: &Sender<DualAudioFrame>,
) {
    mic_noise_filter.process_frame(&mut frame);
    telemetry.set_rms_dbfs(frame.source, frame.rms_dbfs);
    let dropped_counter = telemetry.dropped_counter(frame.source);
    let _ = send_non_blocking(out_frame_tx, frame, dropped_counter);
}

/// Real Windows WASAPI dual-source capture session running microphone (`Mic`), system playback
/// loopback (`System`), and WebRTC AEC3 (`audex-aec`) on dedicated OS threads with
/// `IMMNotificationClient` hot-plug recovery.
pub struct DualWasapiCapture {
    frames_rx: Receiver<DualAudioFrame>,
    events_rx: Receiver<AudioDeviceEvent>,
    control: Arc<CaptureControl>,
    telemetry: Arc<AudioTelemetry>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for DualWasapiCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DualWasapiCapture")
            .field("running", &!self.control.is_stopped())
            .field("worker_count", &self.workers.len())
            .finish_non_exhaustive()
    }
}

impl DualWasapiCapture {
    /// Starts dual-source WASAPI capture using [`DualCaptureConfig::default`].
    pub fn start() -> Result<Self, PortError> {
        Self::start_with_config(DualCaptureConfig::default())
    }

    /// Starts dual-source WASAPI capture aligned to a caller-supplied monotonic clock epoch.
    pub fn start_with_clock(start_instant: Instant) -> Result<Self, PortError> {
        Self::start_with_config_and_clock(DualCaptureConfig::default(), start_instant)
    }

    /// Starts dual-source WASAPI capture with custom channel sizes and retry timings.
    pub fn start_with_config(config: DualCaptureConfig) -> Result<Self, PortError> {
        Self::start_with_config_and_clock(config, Instant::now())
    }

    /// Starts dual-source WASAPI capture with custom config and a shared monotonic clock epoch.
    pub fn start_with_config_and_clock(
        config: DualCaptureConfig,
        start_instant: Instant,
    ) -> Result<Self, PortError> {
        Self::start_with_factories(
            WasapiEndpointFactory,
            WasapiEndpointFactory,
            config,
            start_instant,
        )
    }

    fn start_with_factories<FMic, FSystem>(
        mic_factory: FMic,
        system_factory: FSystem,
        config: DualCaptureConfig,
        start_instant: Instant,
    ) -> Result<Self, PortError>
    where
        FMic: EndpointFactory,
        FSystem: EndpointFactory,
    {
        let frame_capacity = config.frame_channel_capacity.max(1);
        let (raw_frame_tx, raw_frame_rx) = bounded::<AecWorkerMessage>(frame_capacity);
        let (out_frame_tx, frames_rx) = bounded(frame_capacity);
        let (event_tx, events_rx) = bounded(config.event_channel_capacity.max(1));
        let control = Arc::new(CaptureControl::with_start_instant_and_aec(
            event_tx,
            start_instant,
            Some(raw_frame_tx.clone()),
        ));
        let telemetry = Arc::new(AudioTelemetry::default());

        let aec_worker = thread::Builder::new()
            .name("audex-aec".to_owned())
            .spawn({
                let control = Arc::clone(&control);
                let telemetry = Arc::clone(&telemetry);
                move || {
                    run_aec_worker(&control, &telemetry, &raw_frame_rx, &out_frame_tx);
                }
            })
            .map_err(|err| PortError::Audio(format!("failed to spawn AEC3 thread: {err}")))?;

        let mic_worker = match thread::Builder::new()
            .name("audex-wasapi-mic".to_owned())
            .spawn({
                let control = Arc::clone(&control);
                let telemetry = Arc::clone(&telemetry);
                let raw_frame_tx = raw_frame_tx.clone();
                move || {
                    run_source_worker(
                        AudioSource::Mic,
                        mic_factory,
                        true,
                        config,
                        &control,
                        &telemetry,
                        &raw_frame_tx,
                    );
                }
            }) {
            Ok(handle) => handle,
            Err(err) => {
                control.signal_stop();
                drop(raw_frame_tx);
                let _ = aec_worker.join();
                return Err(PortError::Audio(format!(
                    "failed to spawn microphone thread: {err}"
                )));
            }
        };

        let system_worker = match thread::Builder::new()
            .name("audex-wasapi-system".to_owned())
            .spawn({
                let control = Arc::clone(&control);
                let telemetry = Arc::clone(&telemetry);
                move || {
                    run_source_worker(
                        AudioSource::System,
                        system_factory,
                        false,
                        config,
                        &control,
                        &telemetry,
                        &raw_frame_tx,
                    );
                }
            }) {
            Ok(handle) => handle,
            Err(err) => {
                control.signal_stop();
                let _ = mic_worker.join();
                let _ = aec_worker.join();
                return Err(PortError::Audio(format!(
                    "failed to spawn loopback thread: {err}"
                )));
            }
        };

        Ok(Self {
            frames_rx,
            events_rx,
            control,
            telemetry,
            // Join capture workers before `aec_worker` so dropping their raw senders wakes AEC3 promptly.
            workers: vec![mic_worker, system_worker, aec_worker],
        })
    }

    /// Returns the bounded receiver delivering `512`-sample `16 kHz` mono frames for both sources.
    pub const fn frames_receiver(&self) -> &Receiver<DualAudioFrame> {
        &self.frames_rx
    }

    /// Returns the bounded receiver delivering device hot-plug, loss, recovery, and power events.
    pub const fn events_receiver(&self) -> &Receiver<AudioDeviceEvent> {
        &self.events_rx
    }

    /// Returns a cloneable [`DualCaptureHandle`] for the UI thread (meters + `WM_POWERBROADCAST`).
    pub fn handle(&self) -> DualCaptureHandle {
        DualCaptureHandle::new(Arc::clone(&self.control), Arc::clone(&self.telemetry))
    }

    /// Returns a snapshot of live RMS levels and active device names.
    pub fn live_levels(&self) -> LiveAudioLevels {
        self.telemetry.snapshot()
    }

    /// Returns cumulative counts of frames dropped due to downstream backpressure.
    pub fn dropped_frames(&self) -> DroppedFrameCounts {
        self.telemetry.dropped_frames()
    }

    /// Notifies capture threads that Windows is suspending (`true`) or resuming (`false`).
    pub fn notify_power_event(&self, suspended: bool) {
        self.control.notify_power_event(suspended);
    }

    /// Requests an immediate device rebind for `source`.
    pub fn request_rebind(&self, source: AudioSource) {
        self.control.request_rebind(source);
    }

    /// Signals both capture threads to exit and joins them cleanly.
    pub fn stop(&mut self) {
        self.control.signal_stop();
        for handle in self.workers.drain(..) {
            if let Err(payload) = handle.join() {
                warn!("audio capture worker thread panicked: {payload:?}");
            }
        }
    }
}

impl Drop for DualWasapiCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

// ================================================================================================
// Real Windows COM / WASAPI implementation
// ================================================================================================

/// RAII guard for per-thread COM multi-threaded apartment initialization.
struct ComGuard {
    should_uninitialize: bool,
}

impl ComGuard {
    fn init_mta() -> Result<Self, EndpointError> {
        // SAFETY: `CoInitializeEx` is safe to call once per thread with `None` reserved pointer
        // and `COINIT_MULTITHREADED`. We only balance it with `CoUninitialize` on `S_OK`/`S_FALSE`.
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self {
                should_uninitialize: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninitialize: false,
            })
        } else {
            Err(EndpointError::Wasapi(format!(
                "CoInitializeEx failed with HRESULT 0x{:08X}",
                hr.0
            )))
        }
    }
}

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.should_uninitialize {
            // SAFETY: Matches a preceding successful `CoInitializeEx` on this exact thread.
            unsafe {
                CoUninitialize();
            }
        }
    }
}

/// RAII guard freeing memory allocated by Windows COM (`CoTaskMemAlloc`) via `CoTaskMemFree`.
struct CoTaskMemGuard<T> {
    ptr: *mut T,
}

impl<T> CoTaskMemGuard<T> {
    const fn new(ptr: *mut T) -> Self {
        Self { ptr }
    }

    const fn as_ptr(&self) -> *const T {
        self.ptr
    }
}

impl<T> Drop for CoTaskMemGuard<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by a Windows COM API contractually requiring
            // `CoTaskMemFree` (`GetMixFormat`, `GetId`, `PropVariantToStringAlloc`).
            unsafe {
                CoTaskMemFree(Some(self.ptr.cast()));
            }
        }
    }
}

/// RAII guard clearing a `PROPVARIANT` via `PropVariantClear` on drop.
struct PropVariantGuard(PROPVARIANT);

impl Drop for PropVariantGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is an initialized `PROPVARIANT` returned by `IPropertyStore::GetValue`.
        let _ = unsafe { PropVariantClear(&raw mut self.0) };
    }
}

/// RAII guard ensuring `IAudioCaptureClient::ReleaseBuffer` is always called after `GetBuffer`.
///
/// Normal paths call [`BufferReleaseGuard::release`] to propagate COM errors explicitly; the
/// `Drop` fallback still releases the buffer if an early error or unwind occurs during decoding.
struct BufferReleaseGuard<'a> {
    client: &'a IAudioCaptureClient,
    frames: u32,
    armed: bool,
}

impl<'a> BufferReleaseGuard<'a> {
    const fn new(client: &'a IAudioCaptureClient, frames: u32) -> Self {
        Self {
            client,
            frames,
            armed: true,
        }
    }

    fn release(mut self) -> Result<(), EndpointError> {
        self.armed = false;
        // SAFETY: Matches a preceding successful `IAudioCaptureClient::GetBuffer` call with
        // `frames > 0` on `self.client`.
        unsafe { self.client.ReleaseBuffer(self.frames) }
            .map_err(|err| map_wasapi_error("IAudioCaptureClient::ReleaseBuffer failed", &err))
    }
}

impl Drop for BufferReleaseGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            // SAFETY: Matches a preceding successful `IAudioCaptureClient::GetBuffer` call on `client`.
            let _ = unsafe { self.client.ReleaseBuffer(self.frames) };
        }
    }
}

/// RAII guard unregistering an `IMMNotificationClient` when the enumerator thread exits.
struct NotificationRegistration {
    enumerator: IMMDeviceEnumerator,
    client: IMMNotificationClient,
}

impl Drop for NotificationRegistration {
    fn drop(&mut self) {
        // SAFETY: `self.client` was previously registered with `self.enumerator` on this MTA.
        if let Err(err) = unsafe {
            self.enumerator
                .UnregisterEndpointNotificationCallback(&self.client)
        } {
            warn!(error = %err, "failed to unregister IMMNotificationClient");
        }
    }
}

#[allow(clippy::inline_always)]
mod notification_client {
    use std::sync::Arc;

    use audex_core::ports::AudioSource;
    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{
        DEVICE_STATE, EDataFlow, ERole, IMMNotificationClient, IMMNotificationClient_Impl, eAll,
        eCapture, eCommunications, eConsole, eRender,
    };
    use windows_core::{PCWSTR, implement};

    use super::CaptureControl;

    /// COM `IMMNotificationClient` listening for Windows audio endpoint hot-plug and default switches.
    #[implement(IMMNotificationClient)]
    pub(super) struct EndpointNotificationClient {
        pub(super) control: Arc<CaptureControl>,
    }

    impl IMMNotificationClient_Impl for EndpointNotificationClient_Impl {
        fn OnDeviceStateChanged(
            &self,
            _pwstrdeviceid: &PCWSTR,
            _dwnewstate: DEVICE_STATE,
        ) -> windows_core::Result<()> {
            self.control.bump_topology_epoch();
            Ok(())
        }

        fn OnDeviceAdded(&self, _pwstrdeviceid: &PCWSTR) -> windows_core::Result<()> {
            self.control.bump_topology_epoch();
            Ok(())
        }

        fn OnDeviceRemoved(&self, _pwstrdeviceid: &PCWSTR) -> windows_core::Result<()> {
            self.control.bump_topology_epoch();
            Ok(())
        }

        fn OnDefaultDeviceChanged(
            &self,
            flow: EDataFlow,
            role: ERole,
            _pwstrdefaultdeviceid: &PCWSTR,
        ) -> windows_core::Result<()> {
            if role == eConsole {
                if flow == eCapture {
                    self.control.request_rebind(AudioSource::Mic);
                } else if flow == eRender {
                    self.control.request_rebind(AudioSource::System);
                } else if flow == eAll {
                    self.control.request_rebind(AudioSource::Mic);
                    self.control.request_rebind(AudioSource::System);
                }
                self.control.bump_topology_epoch();
            } else if role == eCommunications {
                // Only bump topology_epoch so an active `eConsole` endpoint is not torn down;
                // fallback `eCommunications` endpoints still detect default changes via epoch check.
                self.control.bump_topology_epoch();
            }
            Ok(())
        }

        fn OnPropertyValueChanged(
            &self,
            _pwstrdeviceid: &PCWSTR,
            _key: &PROPERTYKEY,
        ) -> windows_core::Result<()> {
            Ok(())
        }
    }
}

use self::notification_client::EndpointNotificationClient;

/// Validated PCM layout parsed from a WASAPI `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE` descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MixFormat {
    sample_rate_hz: u32,
    channels: usize,
    block_align: usize,
    sample_format: SampleFormat,
}

/// Parses a `WAVEFORMATEX` (or `WAVEFORMATEXTENSIBLE`) pointer into a validated [`MixFormat`].
///
/// # Safety
/// `ptr` must be non-null and point to a valid `WAVEFORMATEX` structure (and when `wFormatTag`
/// is `WAVE_FORMAT_EXTENSIBLE` with `cbSize >= 22`, a valid `WAVEFORMATEXTENSIBLE` structure).
unsafe fn parse_wave_format(ptr: *const WAVEFORMATEX) -> Result<MixFormat, EndpointError> {
    if ptr.is_null() {
        return Err(EndpointError::UnsupportedFormat(
            "GetMixFormat returned null pointer".to_owned(),
        ));
    }

    // SAFETY: Caller guarantees `ptr` points to a readable `WAVEFORMATEX`; `read_unaligned`
    // avoids creating references to packed fields.
    let base = unsafe { std::ptr::read_unaligned(ptr) };
    let channels = usize::from(base.nChannels);
    let sample_rate_hz = base.nSamplesPerSec;
    let block_align = usize::from(base.nBlockAlign);
    let bits_per_sample = base.wBitsPerSample;

    if channels == 0 {
        return Err(EndpointError::UnsupportedFormat(
            "audio endpoint reported 0 channels".to_owned(),
        ));
    }
    if !(MIN_SUPPORTED_SAMPLE_RATE_HZ..=MAX_SUPPORTED_SAMPLE_RATE_HZ).contains(&sample_rate_hz) {
        return Err(EndpointError::UnsupportedFormat(format!(
            "unsupported sample rate {sample_rate_hz} Hz"
        )));
    }

    let cb_size = base.cbSize;
    let format_tag = u32::from(base.wFormatTag);
    let sample_format = if format_tag == WAVE_FORMAT_IEEE_FLOAT {
        match bits_per_sample {
            32 => SampleFormat::Float32,
            other => {
                return Err(EndpointError::UnsupportedFormat(format!(
                    "unsupported IEEE float bit depth {other}"
                )));
            }
        }
    } else if format_tag == WAVE_FORMAT_PCM {
        pcm_format_from_bits(bits_per_sample)?
    } else if format_tag == WAVE_FORMAT_EXTENSIBLE {
        if cb_size < 22 {
            return Err(EndpointError::UnsupportedFormat(format!(
                "WAVEFORMATEXTENSIBLE cbSize too small ({cb_size})"
            )));
        }
        // SAFETY: `wFormatTag == WAVE_FORMAT_EXTENSIBLE` and `cbSize >= 22` guarantees the buffer
        // spans a complete `WAVEFORMATEXTENSIBLE`; `read_unaligned` handles packed alignment.
        let ext = unsafe { std::ptr::read_unaligned(ptr.cast::<WAVEFORMATEXTENSIBLE>()) };
        let sub_format = ext.SubFormat;
        if sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
            if bits_per_sample == 32 {
                SampleFormat::Float32
            } else {
                return Err(EndpointError::UnsupportedFormat(format!(
                    "unsupported extensible IEEE float bit depth {bits_per_sample}"
                )));
            }
        } else if sub_format == KSDATAFORMAT_SUBTYPE_PCM {
            pcm_format_from_bits(bits_per_sample)?
        } else {
            return Err(EndpointError::UnsupportedFormat(format!(
                "unsupported extensible audio subformat {sub_format:?}"
            )));
        }
    } else {
        return Err(EndpointError::UnsupportedFormat(format!(
            "unsupported WAVEFORMATEX tag 0x{format_tag:04X}"
        )));
    };

    let min_block_align = channels.saturating_mul(sample_format.bytes_per_sample());
    if block_align < min_block_align {
        return Err(EndpointError::UnsupportedFormat(format!(
            "invalid block alignment {block_align} (expected at least {min_block_align})"
        )));
    }

    Ok(MixFormat {
        sample_rate_hz,
        channels,
        block_align,
        sample_format,
    })
}

fn pcm_format_from_bits(bits_per_sample: u16) -> Result<SampleFormat, EndpointError> {
    match bits_per_sample {
        16 => Ok(SampleFormat::Pcm16),
        24 => Ok(SampleFormat::Pcm24),
        32 => Ok(SampleFormat::Pcm32),
        other => Err(EndpointError::UnsupportedFormat(format!(
            "unsupported PCM bit depth {other}"
        ))),
    }
}

fn map_wasapi_error(context: &str, err: &windows::core::Error) -> EndpointError {
    let code = err.code();
    if code == AUDCLNT_E_DEVICE_INVALIDATED
        || code == AUDCLNT_E_RESOURCES_INVALIDATED
        || code == AUDCLNT_E_SERVICE_NOT_RUNNING
    {
        EndpointError::DeviceInvalidated(format!("{context}: {err}"))
    } else {
        EndpointError::Wasapi(format!("{context}: {err}"))
    }
}

fn read_device_id(device: &IMMDevice) -> Result<String, EndpointError> {
    // SAFETY: `device` is a valid COM `IMMDevice`; `GetId` allocates a CoTaskMem string.
    let raw_id: PWSTR = unsafe { device.GetId() }
        .map_err(|err| map_wasapi_error("IMMDevice::GetId failed", &err))?;
    let _guard = CoTaskMemGuard::new(raw_id.0);
    if raw_id.is_null() {
        return Err(EndpointError::Wasapi(
            "IMMDevice::GetId returned null pointer".to_owned(),
        ));
    }
    // SAFETY: `raw_id` is non-null and a valid null-terminated UTF-16 string owned until `_guard` drops.
    unsafe { raw_id.to_string() }
        .map_err(|err| EndpointError::Wasapi(format!("invalid UTF-16 device ID: {err}")))
}

fn read_device_friendly_name(device: &IMMDevice, source: AudioSource) -> String {
    let fallback = match source {
        AudioSource::Mic => "Default Microphone",
        AudioSource::System => "Default System Audio",
    };

    // SAFETY: `device` is a valid COM `IMMDevice`; `STGM_READ` requests read-only property access.
    let Ok(store) = (unsafe { device.OpenPropertyStore(STGM_READ) }) else {
        return fallback.to_owned();
    };
    // SAFETY: `PKEY_Device_FriendlyName` is a valid constant `PROPERTYKEY`.
    let Ok(prop) = (unsafe { store.GetValue(&PKEY_Device_FriendlyName) }) else {
        return fallback.to_owned();
    };
    let guard = PropVariantGuard(prop);
    // SAFETY: `&guard.0` points to a valid `PROPVARIANT`; returned PWSTR is freed by `CoTaskMemGuard`.
    let Ok(pwstr) = (unsafe { PropVariantToStringAlloc(&raw const guard.0) }) else {
        return fallback.to_owned();
    };
    let _str_guard = CoTaskMemGuard::new(pwstr.0);
    if pwstr.is_null() {
        return fallback.to_owned();
    }
    // SAFETY: `pwstr` is non-null and a valid null-terminated UTF-16 string allocated by `PropVariantToStringAlloc`.
    match unsafe { pwstr.to_string() } {
        Ok(name) if !name.trim().is_empty() => name,
        _ => fallback.to_owned(),
    }
}

fn get_default_endpoint(
    enumerator: &IMMDeviceEnumerator,
    source: AudioSource,
) -> Result<IMMDevice, EndpointError> {
    let flow = match source {
        AudioSource::Mic => eCapture,
        AudioSource::System => eRender,
    };
    // SAFETY: `enumerator` is a valid COM `IMMDeviceEnumerator` on an initialized MTA thread.
    let console_res = unsafe { enumerator.GetDefaultAudioEndpoint(flow, eConsole) };
    if let Ok(device) = console_res {
        return Ok(device);
    }
    // SAFETY: Fallback to `eCommunications` role when no `eConsole` endpoint is registered.
    unsafe { enumerator.GetDefaultAudioEndpoint(flow, eCommunications) }
        .map_err(|err| EndpointError::NoDevice(format!("{source}: {err}")))
}

struct WasapiEndpoint {
    device_id: String,
    device_name: String,
    mix_format: MixFormat,
    audio_client: IAudioClient,
    capture_client: IAudioCaptureClient,
    stopped: bool,
}

impl Drop for WasapiEndpoint {
    fn drop(&mut self) {
        self.stop();
    }
}

impl CaptureEndpoint for WasapiEndpoint {
    fn device_id(&self) -> &str {
        &self.device_id
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn sample_rate_hz(&self) -> u32 {
        self.mix_format.sample_rate_hz
    }

    fn drains_to_empty(&self) -> bool {
        true
    }

    fn read_packets(
        &mut self,
        out_mono: &mut Vec<f32>,
        control: &CaptureControl,
    ) -> Result<ReadStatus, EndpointError> {
        let mut read_any = false;

        loop {
            if control.is_stopped() {
                break;
            }
            // SAFETY: `capture_client` is an active `IAudioCaptureClient` on this MTA thread.
            let next_frames = unsafe { self.capture_client.GetNextPacketSize() }
                .map_err(|err| map_wasapi_error("GetNextPacketSize failed", &err))?;
            if next_frames == 0 {
                break;
            }

            let mut data_ptr: *mut u8 = std::ptr::null_mut();
            let mut num_frames: u32 = 0;
            let mut flags: u32 = 0;
            // SAFETY: All out-pointers are valid stack addresses; `GetBuffer` transfers temporary
            // ownership of the WASAPI packet buffer when `num_frames > 0`.
            unsafe {
                self.capture_client.GetBuffer(
                    &raw mut data_ptr,
                    &raw mut num_frames,
                    &raw mut flags,
                    None,
                    None,
                )
            }
            .map_err(|err| map_wasapi_error("GetBuffer failed", &err))?;

            // Per WASAPI docs (`AUDCLNT_S_BUFFER_EMPTY`), never call `ReleaseBuffer(0)`.
            if num_frames == 0 {
                break;
            }

            let release_guard = BufferReleaseGuard::new(&self.capture_client, num_frames);

            read_any = true;
            #[allow(clippy::cast_sign_loss)]
            let silent_flag = AUDCLNT_BUFFERFLAGS_SILENT.0 as u32;
            let is_silent = (flags & silent_flag) != 0 || data_ptr.is_null();
            let frames_usize = num_frames as usize;

            if is_silent {
                decode_pcm_to_mono_into(
                    &[],
                    self.mix_format.sample_format,
                    self.mix_format.channels,
                    self.mix_format.block_align,
                    frames_usize,
                    true,
                    out_mono,
                )?;
            } else {
                let byte_len = frames_usize
                    .checked_mul(self.mix_format.block_align)
                    .ok_or(ResamplerError::SizeOverflow)?;
                // SAFETY: `GetBuffer` succeeded with `num_frames > 0` and non-null `data_ptr`,
                // guaranteeing `num_frames * nBlockAlign` readable bytes until `ReleaseBuffer`.
                let packet_bytes = unsafe { std::slice::from_raw_parts(data_ptr, byte_len) };
                decode_pcm_to_mono_into(
                    packet_bytes,
                    self.mix_format.sample_format,
                    self.mix_format.channels,
                    self.mix_format.block_align,
                    frames_usize,
                    false,
                    out_mono,
                )?;
            }

            release_guard.release()?;
        }

        if read_any {
            Ok(ReadStatus::Data)
        } else {
            Ok(ReadStatus::NoPacketYet)
        }
    }

    fn stop(&mut self) {
        if !self.stopped {
            self.stopped = true;
            // SAFETY: `audio_client` is a valid initialized `IAudioClient`; stopping on teardown is safe.
            let _ = unsafe { self.audio_client.Stop() };
        }
    }
}

struct WasapiEndpointFactory;

struct WasapiSession {
    _notification: Option<NotificationRegistration>,
    enumerator: IMMDeviceEnumerator,
    // Keep `_com_guard` declared last so COM interfaces drop before `CoUninitialize`.
    _com_guard: ComGuard,
}

impl EndpointFactory for WasapiEndpointFactory {
    type Session = WasapiSession;

    fn start_session(
        &mut self,
        control: &Arc<CaptureControl>,
        register_notifications: bool,
    ) -> Result<Self::Session, EndpointError> {
        let com_guard = ComGuard::init_mta()?;
        // SAFETY: COM MTA is initialized on this thread; `MMDeviceEnumerator` is a standard Windows
        // CLSID implementing `IMMDeviceEnumerator`.
        let enumerator: IMMDeviceEnumerator =
            unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
                .map_err(|err| map_wasapi_error("CoCreateInstance(MMDeviceEnumerator)", &err))?;

        let notification = if register_notifications {
            let client: IMMNotificationClient = EndpointNotificationClient {
                control: Arc::clone(control),
            }
            .into();
            // SAFETY: `enumerator` and `client` are valid COM interfaces on this MTA thread.
            unsafe { enumerator.RegisterEndpointNotificationCallback(&client) }.map_err(|err| {
                map_wasapi_error("RegisterEndpointNotificationCallback failed", &err)
            })?;
            Some(NotificationRegistration {
                enumerator: enumerator.clone(),
                client,
            })
        } else {
            None
        };

        Ok(WasapiSession {
            _notification: notification,
            enumerator,
            _com_guard: com_guard,
        })
    }
}

impl EndpointSession for WasapiSession {
    type Endpoint = WasapiEndpoint;

    fn open_default(&mut self, source: AudioSource) -> Result<Self::Endpoint, EndpointError> {
        let device = get_default_endpoint(&self.enumerator, source)?;
        let device_id = read_device_id(&device)?;
        let device_name = read_device_friendly_name(&device, source);

        // SAFETY: `device` is a valid `IMMDevice`; activating `IAudioClient` in-process (`CLSCTX_ALL`).
        let audio_client: IAudioClient = unsafe { device.Activate(CLSCTX_ALL, None) }
            .map_err(|err| map_wasapi_error("IMMDevice::Activate(IAudioClient) failed", &err))?;

        // SAFETY: `audio_client` is a valid `IAudioClient`; returned pointer is wrapped immediately
        // in `CoTaskMemGuard` so `CoTaskMemFree` always runs.
        let raw_format = unsafe { audio_client.GetMixFormat() }
            .map_err(|err| map_wasapi_error("IAudioClient::GetMixFormat failed", &err))?;
        let format_guard = CoTaskMemGuard::new(raw_format);
        // SAFETY: `format_guard` owns the valid `WAVEFORMATEX` pointer returned by `GetMixFormat`.
        let mix_format = unsafe { parse_wave_format(format_guard.as_ptr()) }?;

        let stream_flags = match source {
            AudioSource::Mic => 0,
            AudioSource::System => AUDCLNT_STREAMFLAGS_LOOPBACK,
        };
        // SAFETY: `format_guard.as_ptr()` is the exact shared-mode mix format returned by WASAPI.
        unsafe {
            audio_client.Initialize(
                WASAPI_CAPTURE_SHARE_MODE,
                stream_flags,
                WASAPI_BUFFER_DURATION_HNS,
                0,
                format_guard.as_ptr(),
                None,
            )
        }
        .map_err(|err| map_wasapi_error("IAudioClient::Initialize failed", &err))?;

        // SAFETY: `audio_client` has been initialized successfully for capture.
        let capture_client: IAudioCaptureClient =
            unsafe { audio_client.GetService() }.map_err(|err| {
                map_wasapi_error("IAudioClient::GetService(IAudioCaptureClient)", &err)
            })?;

        // SAFETY: `audio_client` is initialized and ready to begin streaming packets.
        unsafe { audio_client.Start() }
            .map_err(|err| map_wasapi_error("IAudioClient::Start failed", &err))?;

        Ok(WasapiEndpoint {
            device_id,
            device_name,
            mix_format,
            audio_client,
            capture_client,
            stopped: false,
        })
    }

    fn default_device_id(&mut self, source: AudioSource) -> Result<String, EndpointError> {
        let device = get_default_endpoint(&self.enumerator, source)?;
        read_device_id(&device)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use windows::Win32::Media::Audio::DEVICE_STATE;
    use windows_core::PCWSTR;

    use super::*;
    use crate::resampler::VAD_FRAME_SAMPLES;

    #[derive(Debug, Clone)]
    struct SyntheticDeviceState {
        present: bool,
        device_id: String,
        device_name: String,
        sample_rate_hz: u32,
        invalidate_after_reads: Option<usize>,
        sample_value: f32,
        tone_hz: Option<f32>,
        samples_per_read: usize,
        stop_delivering_after_reads: Option<usize>,
        fail_session_starts: usize,
    }

    impl Default for SyntheticDeviceState {
        fn default() -> Self {
            Self {
                present: true,
                device_id: "dev-1".to_owned(),
                device_name: "Default Device".to_owned(),
                sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
                invalidate_after_reads: None,
                sample_value: 0.25,
                tone_hz: None,
                samples_per_read: VAD_FRAME_SAMPLES,
                stop_delivering_after_reads: None,
                fail_session_starts: 0,
            }
        }
    }

    struct SyntheticEndpoint {
        state: Arc<Mutex<SyntheticDeviceState>>,
        device_id: String,
        device_name: String,
        sample_rate_hz: u32,
        reads_done: usize,
        sample_index: usize,
    }

    impl CaptureEndpoint for SyntheticEndpoint {
        fn device_id(&self) -> &str {
            &self.device_id
        }

        fn device_name(&self) -> &str {
            &self.device_name
        }

        fn sample_rate_hz(&self) -> u32 {
            self.sample_rate_hz
        }

        fn read_packets(
            &mut self,
            out_mono: &mut Vec<f32>,
            _control: &CaptureControl,
        ) -> Result<ReadStatus, EndpointError> {
            let guard = self.state.lock().expect("lock synthetic device state");
            if !guard.present {
                return Err(EndpointError::DeviceInvalidated(
                    "synthetic device unplugged".to_owned(),
                ));
            }
            if let Some(limit) = guard.invalidate_after_reads
                && self.reads_done >= limit
            {
                return Err(EndpointError::DeviceInvalidated(
                    "AUDCLNT_E_DEVICE_INVALIDATED".to_owned(),
                ));
            }
            if let Some(silent_after) = guard.stop_delivering_after_reads
                && self.reads_done >= silent_after
            {
                return Ok(ReadStatus::NoPacketYet);
            }
            let val = guard.sample_value;
            let tone_hz = guard.tone_hz;
            let count = guard.samples_per_read;
            drop(guard);

            self.reads_done += 1;
            if let Some(freq_hz) = tone_hz {
                #[allow(clippy::cast_precision_loss)]
                let sr = self.sample_rate_hz as f32;
                let base = self.sample_index;
                out_mono.reserve(count);
                for offset in 0..count {
                    #[allow(clippy::cast_precision_loss)]
                    let t = ((base + offset) as f32) / sr;
                    let env = 0.65 + 0.35 * (std::f32::consts::TAU * 4.0 * t).sin();
                    out_mono.push(val * env * (std::f32::consts::TAU * freq_hz * t).sin());
                }
                self.sample_index = self.sample_index.saturating_add(count);
            } else {
                out_mono.extend(std::iter::repeat_n(val, count));
            }
            Ok(ReadStatus::Data)
        }

        fn stop(&mut self) {}
    }

    struct SyntheticFactory {
        state: Arc<Mutex<SyntheticDeviceState>>,
    }

    struct SyntheticSession {
        state: Arc<Mutex<SyntheticDeviceState>>,
    }

    impl EndpointFactory for SyntheticFactory {
        type Session = SyntheticSession;

        fn start_session(
            &mut self,
            _control: &Arc<CaptureControl>,
            _register_notifications: bool,
        ) -> Result<Self::Session, EndpointError> {
            let mut guard = self.state.lock().expect("lock synthetic start_session");
            if guard.fail_session_starts > 0 {
                guard.fail_session_starts -= 1;
                return Err(EndpointError::Wasapi(
                    "AudioSrv temporarily unavailable".to_owned(),
                ));
            }
            Ok(SyntheticSession {
                state: Arc::clone(&self.state),
            })
        }
    }

    impl EndpointSession for SyntheticSession {
        type Endpoint = SyntheticEndpoint;

        fn open_default(&mut self, _source: AudioSource) -> Result<Self::Endpoint, EndpointError> {
            let mut guard = self.state.lock().expect("lock synthetic factory");
            if !guard.present {
                return Err(EndpointError::NoDevice("no microphone attached".to_owned()));
            }
            // Clear one-shot invalidation trigger once re-opened.
            if guard.invalidate_after_reads == Some(0) {
                guard.invalidate_after_reads = None;
            }
            Ok(SyntheticEndpoint {
                state: Arc::clone(&self.state),
                device_id: guard.device_id.clone(),
                device_name: guard.device_name.clone(),
                sample_rate_hz: guard.sample_rate_hz,
                reads_done: 0,
                sample_index: 0,
            })
        }

        fn default_device_id(&mut self, _source: AudioSource) -> Result<String, EndpointError> {
            let guard = self.state.lock().expect("lock synthetic default id");
            if !guard.present {
                return Err(EndpointError::NoDevice("missing".to_owned()));
            }
            Ok(guard.device_id.clone())
        }
    }

    fn collect_events_until<F>(
        rx: &Receiver<AudioDeviceEvent>,
        timeout: Duration,
        mut predicate: F,
    ) -> Vec<AudioDeviceEvent>
    where
        F: FnMut(&[AudioDeviceEvent]) -> bool,
    {
        let mut events = Vec::new();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(remaining.min(Duration::from_millis(20))) {
                Ok(ev) => {
                    events.push(ev);
                    if predicate(&events) {
                        break;
                    }
                }
                Err(_) => {
                    if predicate(&events) {
                        break;
                    }
                }
            }
        }
        events
    }

    #[test]
    fn bounded_channel_non_blocking_never_blocks_and_counts_drops() {
        let (tx, rx) = bounded::<u32>(2);
        let dropped = AtomicU64::new(0);

        assert!(send_non_blocking(&tx, 1, &dropped));
        assert!(send_non_blocking(&tx, 2, &dropped));
        assert!(!send_non_blocking(&tx, 3, &dropped));
        assert!(!send_non_blocking(&tx, 4, &dropped));

        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert_eq!(rx.try_recv().expect("first"), 1);
        assert_eq!(rx.try_recv().expect("second"), 2);
        assert!(rx.try_recv().is_err());
    }

    fn fast_test_config() -> DualCaptureConfig {
        DualCaptureConfig {
            frame_channel_capacity: 64,
            event_channel_capacity: 64,
            initial_retry_backoff_ms: 10,
            max_retry_backoff_ms: 30,
            poll_interval_ms: 5,
        }
    }

    fn wait_for_source_frame(
        rx: &Receiver<DualAudioFrame>,
        source: AudioSource,
        timeout: Duration,
    ) -> Option<DualAudioFrame> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(frame) = rx.recv_timeout(Duration::from_millis(40))
                && frame.source == source
            {
                return Some(frame);
            }
        }
        None
    }

    fn start_synthetic_capture(
        me_state: &Arc<Mutex<SyntheticDeviceState>>,
        remote_state: &Arc<Mutex<SyntheticDeviceState>>,
    ) -> DualWasapiCapture {
        DualWasapiCapture::start_with_factories(
            SyntheticFactory {
                state: Arc::clone(me_state),
            },
            SyntheticFactory {
                state: Arc::clone(remote_state),
            },
            fast_test_config(),
            Instant::now(),
        )
        .expect("start synthetic dual capture")
    }

    #[test]
    fn single_source_survival_hot_plug_and_sleep_wake_recovery() {
        let me_state = Arc::new(Mutex::new(SyntheticDeviceState {
            present: false,
            device_id: "mic-1".to_owned(),
            device_name: "USB Studio Mic".to_owned(),
            sample_value: 0.25,
            ..SyntheticDeviceState::default()
        }));
        let remote_state = Arc::new(Mutex::new(SyntheticDeviceState {
            present: true,
            device_id: "spk-1".to_owned(),
            device_name: "Desktop Speakers".to_owned(),
            sample_value: 0.5,
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&me_state, &remote_state);

        // 1. Remote loopback streams uninterrupted while missing microphone emits DeviceLost.
        let initial =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceChanged {
                            source: AudioSource::System,
                            ..
                        }
                    )
                }) && evs.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceLost {
                            source: AudioSource::Mic,
                            ..
                        }
                    )
                })
            });
        assert!(initial.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceLost {
                source: AudioSource::Mic,
                ..
            }
        )));
        let remote_frame = wait_for_source_frame(
            capture.frames_receiver(),
            AudioSource::System,
            Duration::from_secs(1),
        )
        .expect("remote loopback frame must arrive even without mic");
        assert_eq!(remote_frame.samples.len(), VAD_FRAME_SAMPLES);
        assert_eq!(remote_frame.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
        assert!(remote_frame.rms_dbfs > -10.0);

        // 2. Hot-plug microphone -> Me auto-recovers and emits DeviceRecovered.
        me_state.lock().expect("lock me").present = true;
        capture.request_rebind(AudioSource::Mic);
        let recovered =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceRecovered {
                            source: AudioSource::Mic,
                            device_name,
                        } if device_name == "USB Studio Mic"
                    )
                })
            });
        assert!(recovered.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceRecovered {
                source: AudioSource::Mic,
                ..
            }
        )));
        assert!(
            wait_for_source_frame(
                capture.frames_receiver(),
                AudioSource::Mic,
                Duration::from_secs(1),
            )
            .is_some(),
            "expected microphone frame after hot-plug recovery"
        );
        let levels = capture.live_levels();
        assert_eq!(levels.mic_device.as_deref(), Some("USB Studio Mic"));
        assert_eq!(levels.system_device.as_deref(), Some("Desktop Speakers"));

        // 3. Switch default remote device -> emits DeviceChanged for Remote.
        {
            let mut guard = remote_state.lock().expect("lock remote");
            guard.device_id = "spk-2".to_owned();
            guard.device_name = "Bluetooth Headset".to_owned();
        }
        capture.request_rebind(AudioSource::System);
        let switched =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceChanged {
                            source: AudioSource::System,
                            device_name,
                        } if device_name == "Bluetooth Headset"
                    )
                })
            });
        assert!(switched.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceChanged {
                source: AudioSource::System,
                ..
            }
        )));

        capture.stop();
        assert!(!capture.handle().is_running());
    }

    #[test]
    fn sleep_wake_power_events_suspend_and_resume_cleanly() {
        let me_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "mic-s".to_owned(),
            device_name: "Built-in Mic".to_owned(),
            sample_value: 0.2,
            ..SyntheticDeviceState::default()
        }));
        let remote_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-s".to_owned(),
            device_name: "Built-in Speakers".to_owned(),
            sample_value: 0.2,
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&me_state, &remote_state);
        assert!(
            wait_for_source_frame(
                capture.frames_receiver(),
                AudioSource::Mic,
                Duration::from_secs(1),
            )
            .is_some()
        );

        let handle = capture.handle();
        handle.notify_power_event(true);
        handle.notify_power_event(false);
        let power =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.contains(&AudioDeviceEvent::SystemSuspended)
                    && evs.contains(&AudioDeviceEvent::SystemResumed)
            });
        assert!(power.contains(&AudioDeviceEvent::SystemSuspended));
        assert!(power.contains(&AudioDeviceEvent::SystemResumed));
        assert!(
            wait_for_source_frame(
                capture.frames_receiver(),
                AudioSource::System,
                Duration::from_secs(1),
            )
            .is_some()
        );

        capture.stop();
        assert!(!handle.is_running());
    }

    #[test]
    fn mid_stream_device_invalidation_recovers_without_stopping_sibling_source() {
        let me_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "mic-a".to_owned(),
            device_name: "Headset Mic".to_owned(),
            invalidate_after_reads: Some(2),
            sample_value: 0.3,
            ..SyntheticDeviceState::default()
        }));
        let remote_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-a".to_owned(),
            device_name: "Studio Monitors".to_owned(),
            sample_value: 0.4,
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&me_state, &remote_state);

        // After 2 reads, Me hits AUDCLNT_E_DEVICE_INVALIDATED -> emits DeviceLost.
        let lost_events = collect_events_until(
            capture.events_receiver(),
            Duration::from_secs(2),
            |events| {
                events.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceLost {
                            source: AudioSource::Mic,
                            ..
                        }
                    )
                })
            },
        );
        assert!(lost_events.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceLost {
                source: AudioSource::Mic,
                ..
            }
        )));

        // Re-enable Me cleanly and verify DeviceRecovered fires while Remote never lost device.
        {
            let mut guard = me_state.lock().expect("lock me");
            guard.invalidate_after_reads = None;
            guard.device_id = "mic-b".to_owned();
            guard.device_name = "Fallback Array Mic".to_owned();
        }
        capture.request_rebind(AudioSource::Mic);

        let recovered_events = collect_events_until(
            capture.events_receiver(),
            Duration::from_secs(2),
            |events| {
                events.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceRecovered {
                            source: AudioSource::Mic,
                            device_name,
                        } if device_name == "Fallback Array Mic"
                    )
                })
            },
        );
        assert!(recovered_events.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceRecovered {
                source: AudioSource::Mic,
                ..
            }
        )));
        assert!(
            !lost_events
                .iter()
                .chain(&recovered_events)
                .any(|e| matches!(
                    e,
                    AudioDeviceEvent::DeviceLost {
                        source: AudioSource::System,
                        ..
                    }
                )),
            "remote loopback must never drop when mic is invalidated"
        );

        capture.stop();
    }

    #[test]
    fn notification_client_routes_capture_and_render_default_changes_independently() {
        let (event_tx, _event_rx) = bounded(8);
        let control = Arc::new(CaptureControl::new(event_tx));
        let client: IMMNotificationClient = EndpointNotificationClient {
            control: Arc::clone(&control),
        }
        .into();

        // SAFETY: Invoking COM notification callbacks directly on our in-process object with null PCWSTR.
        unsafe {
            client
                .OnDefaultDeviceChanged(eCapture, eConsole, PCWSTR::null())
                .expect("capture default change");
        }
        assert!(control.take_rebind(AudioSource::Mic));
        assert!(!control.take_rebind(AudioSource::System));

        // SAFETY: Invoking COM notification callbacks directly on our in-process object with null PCWSTR.
        unsafe {
            client
                .OnDefaultDeviceChanged(eRender, eConsole, PCWSTR::null())
                .expect("render default change");
        }
        assert!(!control.take_rebind(AudioSource::Mic));
        assert!(control.take_rebind(AudioSource::System));

        // eCommunications-only default switches must bump topology_epoch without forcing rebind.
        let epoch_before_comm = control.topology_epoch();
        // SAFETY: Invoking COM notification callbacks directly on our in-process object with null PCWSTR.
        unsafe {
            client
                .OnDefaultDeviceChanged(eCapture, eCommunications, PCWSTR::null())
                .expect("communications default change");
        }
        assert!(!control.take_rebind(AudioSource::Mic));
        assert!(!control.take_rebind(AudioSource::System));
        assert_eq!(control.topology_epoch(), epoch_before_comm + 1);

        let before = control.topology_epoch();
        // SAFETY: Invoking COM notification callbacks directly on our in-process object with null PCWSTR.
        unsafe {
            client.OnDeviceAdded(PCWSTR::null()).expect("device added");
            client
                .OnDeviceRemoved(PCWSTR::null())
                .expect("device removed");
            client
                .OnDeviceStateChanged(PCWSTR::null(), DEVICE_STATE(1))
                .expect("device state changed");
        }
        assert_eq!(control.topology_epoch(), before + 3);
    }

    #[test]
    fn parse_wave_format_accepts_float32_pcm16_and_extensible_and_rejects_invalid() {
        let f32_fmt = WAVEFORMATEX {
            wFormatTag: u16::try_from(WAVE_FORMAT_IEEE_FLOAT).expect("tag fits u16"),
            nChannels: 2,
            nSamplesPerSec: 48_000,
            nAvgBytesPerSec: 48_000 * 8,
            nBlockAlign: 8,
            wBitsPerSample: 32,
            cbSize: 0,
        };
        // SAFETY: `&raw const f32_fmt` points to a valid stack `WAVEFORMATEX`.
        let parsed = unsafe { parse_wave_format(&raw const f32_fmt) }.expect("parse float32");
        assert_eq!(parsed.sample_format, SampleFormat::Float32);
        assert_eq!(parsed.sample_rate_hz, 48_000);
        assert_eq!(parsed.channels, 2);

        let pcm16_fmt = WAVEFORMATEX {
            wFormatTag: u16::try_from(WAVE_FORMAT_PCM).expect("tag fits u16"),
            nChannels: 1,
            nSamplesPerSec: 16_000,
            nAvgBytesPerSec: 32_000,
            nBlockAlign: 2,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        // SAFETY: `&raw const pcm16_fmt` points to a valid stack `WAVEFORMATEX`.
        let parsed_pcm = unsafe { parse_wave_format(&raw const pcm16_fmt) }.expect("parse pcm16");
        assert_eq!(parsed_pcm.sample_format, SampleFormat::Pcm16);
        assert_eq!(parsed_pcm.channels, 1);

        let ext_fmt = WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: u16::try_from(WAVE_FORMAT_EXTENSIBLE).expect("tag fits u16"),
                nChannels: 6,
                nSamplesPerSec: 48_000,
                nAvgBytesPerSec: 48_000 * 24,
                nBlockAlign: 24,
                wBitsPerSample: 32,
                cbSize: 22,
            },
            SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
            ..Default::default()
        };
        // SAFETY: `&raw const ext_fmt` points to a valid stack `WAVEFORMATEXTENSIBLE`.
        let parsed_ext = unsafe { parse_wave_format(&raw const ext_fmt.Format) }
            .expect("parse extensible float32");
        assert_eq!(parsed_ext.sample_format, SampleFormat::Float32);
        assert_eq!(parsed_ext.channels, 6);

        let invalid = WAVEFORMATEX {
            wFormatTag: 0x0055, // MP3 — unsupported raw PCM mix format
            nChannels: 2,
            nSamplesPerSec: 48_000,
            nAvgBytesPerSec: 0,
            nBlockAlign: 8,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        // SAFETY: `&raw const invalid` points to a valid stack `WAVEFORMATEX`.
        assert!(unsafe { parse_wave_format(&raw const invalid) }.is_err());
    }

    #[test]
    fn suspended_sleep_does_not_busy_spin_when_rebind_is_pending() {
        let (event_tx, _event_rx) = bounded(8);
        let control = Arc::new(CaptureControl::new(event_tx));
        control.notify_power_event(true);
        control.request_rebind(AudioSource::Mic);
        assert!(control.is_suspended());
        assert!(control.has_rebind(AudioSource::Mic));

        let control_bg = Arc::clone(&control);
        let start = Instant::now();
        let wake_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(45));
            control_bg.notify_power_event(false);
        });

        sleep_while_suspended(&control);
        let elapsed = start.elapsed();
        wake_thread.join().expect("wake thread");
        assert!(
            elapsed >= Duration::from_millis(35),
            "sleep_while_suspended must wait until resume instead of spinning on rebind; elapsed={elapsed:?}"
        );
    }

    #[test]
    fn transient_start_session_failure_retries_and_modern_standby_wake_emits_recovery() {
        let me_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "mic-retry".to_owned(),
            device_name: "USB Mic".to_owned(),
            fail_session_starts: 2,
            ..SyntheticDeviceState::default()
        }));
        let remote_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-wake".to_owned(),
            device_name: "Desk Speakers".to_owned(),
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&me_state, &remote_state);

        // Me fails start_session twice, then recovers automatically and streams audio.
        let startup =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.iter().any(|e| {
                    matches!(
                        e,
                        AudioDeviceEvent::DeviceRecovered {
                            source: AudioSource::Mic,
                            device_name,
                        } if device_name == "USB Mic"
                    )
                })
            });
        assert!(startup.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceLost {
                source: AudioSource::Mic,
                ..
            }
        )));
        assert!(startup.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceRecovered {
                source: AudioSource::Mic,
                ..
            }
        )));

        // Modern Standby S0ix wake without prior suspend still rebinds and emits DeviceRecovered
        // even when the same device ID reopens.
        capture.notify_power_event(false);
        let wake_events =
            collect_events_until(capture.events_receiver(), Duration::from_secs(2), |evs| {
                evs.contains(&AudioDeviceEvent::SystemResumed)
                    && evs.iter().any(|e| {
                        matches!(
                            e,
                            AudioDeviceEvent::DeviceRecovered {
                                source: AudioSource::System,
                                device_name,
                            } if device_name == "Desk Speakers"
                        )
                    })
            });
        assert!(wake_events.contains(&AudioDeviceEvent::SystemResumed));
        assert!(wake_events.iter().any(|e| matches!(
            e,
            AudioDeviceEvent::DeviceRecovered {
                source: AudioSource::System,
                ..
            }
        )));

        capture.stop();
    }

    #[test]
    fn loopback_idle_emits_paced_silence_and_burst_timestamps_are_strictly_monotonic() {
        let me_state = Arc::new(Mutex::new(SyntheticDeviceState {
            present: false,
            ..SyntheticDeviceState::default()
        }));
        // Remote delivers one 3-frame burst (1536 samples) then goes silent (NoPacketYet).
        let remote_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-burst".to_owned(),
            device_name: "Loopback Burst".to_owned(),
            sample_value: 0.4,
            samples_per_read: VAD_FRAME_SAMPLES * 3,
            stop_delivering_after_reads: Some(1),
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&me_state, &remote_state);

        let mut remote_frames = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && remote_frames.len() < 5 {
            if let Ok(frame) = capture
                .frames_receiver()
                .recv_timeout(Duration::from_millis(50))
                && frame.source == AudioSource::System
            {
                remote_frames.push(frame);
            }
        }
        capture.stop();

        assert!(
            remote_frames.len() >= 5,
            "expected 3 burst frames + >= 2 paced silent frames, got {}",
            remote_frames.len()
        );
        // First 3 frames come from the burst with signal energy; subsequent frames are silent.
        assert!(remote_frames[0].rms_dbfs > -12.0);
        assert!(remote_frames[2].rms_dbfs > -12.0);
        assert!((remote_frames[3].rms_dbfs - SILENCE_DBFS).abs() < f32::EPSILON);
        assert!((remote_frames[4].rms_dbfs - SILENCE_DBFS).abs() < f32::EPSILON);

        for pair in remote_frames.windows(2) {
            assert!(
                pair[1].timestamp_ms > pair[0].timestamp_ms,
                "timestamps must be strictly monotonic: {} -> {}",
                pair[0].timestamp_ms,
                pair[1].timestamp_ms
            );
        }
    }

    #[test]
    fn shared_mode_capture_invariant_aec_thread_lifecycle_and_reset_epoch() {
        // Issue #16 invariant: WASAPI capture must stay strictly in shared mode.
        assert_eq!(WASAPI_CAPTURE_SHARE_MODE, AUDCLNT_SHAREMODE_SHARED);

        let mic_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "mic-aec".to_owned(),
            device_name: "Desk Mic".to_owned(),
            sample_value: 0.65,
            tone_hz: Some(1_000.0),
            ..SyntheticDeviceState::default()
        }));
        let system_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "sys-aec".to_owned(),
            device_name: "Desk Speakers".to_owned(),
            sample_value: 0.0, // silent playback -> AEC3 idle bypass
            ..SyntheticDeviceState::default()
        }));

        let capture = start_synthetic_capture(&mic_state, &system_state);
        assert_eq!(
            capture.workers.len(),
            3,
            "DualWasapiCapture must run Mic, System, and dedicated audex-aec threads"
        );

        let mic_frame = wait_for_source_frame(
            capture.frames_receiver(),
            AudioSource::Mic,
            Duration::from_secs(2),
        )
        .expect("expected Mic frame through audex-aec thread");
        assert_eq!(mic_frame.samples.len(), VAD_FRAME_SAMPLES);
        assert!(mic_frame.rms_dbfs > -15.0);

        let system_frame = wait_for_source_frame(
            capture.frames_receiver(),
            AudioSource::System,
            Duration::from_secs(2),
        )
        .expect("expected System frame through audex-aec thread");
        assert_eq!(system_frame.samples.len(), VAD_FRAME_SAMPLES);

        let levels_deadline = Instant::now() + Duration::from_secs(2);
        let levels = loop {
            let snapshot = capture.live_levels();
            if snapshot.mic_device.as_deref() == Some("Desk Mic")
                && snapshot.system_device.as_deref() == Some("Desk Speakers")
                && snapshot.mic_dbfs > -15.0
            {
                break snapshot;
            }
            if Instant::now() >= levels_deadline {
                break snapshot;
            }
            thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(levels.mic_device.as_deref(), Some("Desk Mic"));
        assert_eq!(levels.system_device.as_deref(), Some("Desk Speakers"));
        assert!(
            levels.mic_dbfs > -15.0,
            "live mic_dbfs should be updated by audex-aec thread, got {}",
            levels.mic_dbfs
        );

        let epoch_before_wake = capture.control.aec_reset_epoch();
        capture.notify_power_event(true);
        assert!(
            capture.control.aec_reset_epoch() > epoch_before_wake,
            "suspend must bump aec_reset_epoch"
        );
        let epoch_after_suspend = capture.control.aec_reset_epoch();
        capture.notify_power_event(false);
        assert!(
            capture.control.aec_reset_epoch() > epoch_after_suspend,
            "OS wake must bump aec_reset_epoch"
        );

        // Dropping capture must signal stop and join all 3 worker threads promptly without hanging.
        let handle = capture.handle();
        let drop_start = Instant::now();
        drop(capture);
        assert!(!handle.is_running());
        assert!(
            drop_start.elapsed() < Duration::from_secs(2),
            "DualWasapiCapture::drop must join all capture + AEC3 threads promptly"
        );
    }

    fn make_aec_test_frame(source: AudioSource, amplitude: f32, ts_ms: u64) -> DualAudioFrame {
        let samples = vec![amplitude; VAD_FRAME_SAMPLES];
        let rms_dbfs = compute_rms_dbfs(&samples);
        DualAudioFrame {
            source,
            samples,
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
            rms_dbfs,
            timestamp_ms: ts_ms,
        }
    }

    fn expected_filtered_mic_frame(frame: &DualAudioFrame) -> DualAudioFrame {
        let mut expected = frame.clone();
        MicNoiseFilter::new().process_frame(&mut expected);
        expected
    }

    fn drain_aec_test_messages(
        raw_rx: &Receiver<AecWorkerMessage>,
        control: &CaptureControl,
        last_reset_epoch: &mut u64,
        processor: &mut Option<DualAecProcessor>,
        mic_noise_filter: &mut MicNoiseFilter,
        telemetry: &AudioTelemetry,
        out_tx: &Sender<DualAudioFrame>,
    ) {
        while let Ok(msg) = raw_rx.try_recv() {
            handle_aec_message(
                msg,
                control,
                last_reset_epoch,
                processor,
                mic_noise_filter,
                telemetry,
                out_tx,
            );
        }
    }

    #[test]
    fn aec_worker_drops_stale_pre_loss_and_pre_switch_frames_without_rearming_aec() {
        let (raw_tx, raw_rx) = bounded::<AecWorkerMessage>(16);
        let (out_tx, out_rx) = bounded::<DualAudioFrame>(16);
        let (event_tx, _event_rx) = bounded::<AudioDeviceEvent>(8);
        let control = CaptureControl::with_start_instant_and_aec(
            event_tx,
            Instant::now(),
            Some(raw_tx.clone()),
        );
        let telemetry = AudioTelemetry::default();
        let mut processor = Some(DualAecProcessor::new().expect("construct DualAecProcessor"));
        let mut mic_noise_filter = MicNoiseFilter::new();
        let mut last_reset_epoch = control.aec_reset_epoch();
        assert_eq!(last_reset_epoch, 0);

        // 1. Pre-loss active System frame queued with epoch = 0, then System device loss bumps
        //    aec_reset_epoch to 1 (enqueueing Reset { epoch: 1 }), followed by Mic with epoch = 1.
        raw_tx
            .try_send(AecWorkerMessage::Frame {
                epoch: 0,
                frame: make_aec_test_frame(AudioSource::System, 0.4, 0),
            })
            .expect("enqueue pre-loss System frame");
        assert_eq!(control.bump_aec_reset_epoch(), 1);
        let post_loss_mic = make_aec_test_frame(AudioSource::Mic, 0.25, 32);
        raw_tx
            .try_send(AecWorkerMessage::Frame {
                epoch: 1,
                frame: post_loss_mic.clone(),
            })
            .expect("enqueue post-loss Mic frame");
        drain_aec_test_messages(
            &raw_rx,
            &control,
            &mut last_reset_epoch,
            &mut processor,
            &mut mic_noise_filter,
            &telemetry,
            &out_tx,
        );

        assert_eq!(last_reset_epoch, 1);
        assert!(
            !processor.as_ref().expect("processor").is_aec_active(),
            "stale pre-loss System frame must be dropped and must NOT re-arm AEC3"
        );
        assert_eq!(
            out_rx.try_recv().expect("post-loss Mic frame emitted"),
            expected_filtered_mic_frame(&post_loss_mic),
            "post-loss Mic frame must bypass AEC3 and pass through a freshly reset MicNoiseFilter"
        );
        assert!(out_rx.try_recv().is_err());

        // 2. Arm AEC3 at epoch = 1 with active System + Mic frames, then queue a stale pre-switch
        //    active System frame (epoch = 1) right before device switch bumps epoch to 2.
        for frame in [
            make_aec_test_frame(AudioSource::System, 0.4, 64),
            make_aec_test_frame(AudioSource::Mic, 0.2, 64),
        ] {
            raw_tx
                .try_send(AecWorkerMessage::Frame { epoch: 1, frame })
                .expect("enqueue active epoch 1 frame");
        }
        drain_aec_test_messages(
            &raw_rx,
            &control,
            &mut last_reset_epoch,
            &mut processor,
            &mut mic_noise_filter,
            &telemetry,
            &out_tx,
        );
        assert!(processor.as_ref().expect("processor").is_aec_active());
        assert!(
            processor
                .as_ref()
                .expect("processor")
                .buffered_mic_samples()
                > 0
        );
        while out_rx.try_recv().is_ok() {}

        raw_tx
            .try_send(AecWorkerMessage::Frame {
                epoch: 1,
                frame: make_aec_test_frame(AudioSource::System, 0.45, 96),
            })
            .expect("enqueue stale pre-switch System frame");
        assert_eq!(control.bump_aec_reset_epoch(), 2);
        let post_switch_mic = make_aec_test_frame(AudioSource::Mic, 0.3, 128);
        raw_tx
            .try_send(AecWorkerMessage::Frame {
                epoch: 2,
                frame: post_switch_mic.clone(),
            })
            .expect("enqueue post-switch Mic frame");
        drain_aec_test_messages(
            &raw_rx,
            &control,
            &mut last_reset_epoch,
            &mut processor,
            &mut mic_noise_filter,
            &telemetry,
            &out_tx,
        );

        let proc_ref = processor.as_ref().expect("processor");
        assert_eq!(last_reset_epoch, 2);
        assert!(
            !proc_ref.is_aec_active(),
            "stale pre-switch System frame must not poison or re-arm post-switch AEC3 state"
        );
        assert_eq!(proc_ref.buffered_mic_samples(), 0);
        assert_eq!(proc_ref.buffered_render_samples(), 0);
        assert_eq!(
            out_rx.try_recv().expect("post-switch Mic frame emitted"),
            expected_filtered_mic_frame(&post_switch_mic)
        );
        assert!(out_rx.try_recv().is_err());
    }

    struct AecWorkerHarness {
        raw_tx: Sender<AecWorkerMessage>,
        raw_rx: Receiver<AecWorkerMessage>,
        out_tx: Sender<DualAudioFrame>,
        out_rx: Receiver<DualAudioFrame>,
        _event_rx: Receiver<AudioDeviceEvent>,
        control: CaptureControl,
        telemetry: AudioTelemetry,
        processor: Option<DualAecProcessor>,
        mic_noise_filter: MicNoiseFilter,
        last_reset_epoch: u64,
    }

    impl AecWorkerHarness {
        fn new() -> Self {
            let (raw_tx, raw_rx) = bounded::<AecWorkerMessage>(16);
            let (out_tx, out_rx) = bounded::<DualAudioFrame>(16);
            let (event_tx, event_rx) = bounded::<AudioDeviceEvent>(8);
            let control = CaptureControl::with_start_instant_and_aec(
                event_tx,
                Instant::now(),
                Some(raw_tx.clone()),
            );
            let last_reset_epoch = control.aec_reset_epoch();
            Self {
                raw_tx,
                raw_rx,
                out_tx,
                out_rx,
                _event_rx: event_rx,
                control,
                telemetry: AudioTelemetry::default(),
                processor: Some(DualAecProcessor::new().expect("construct DualAecProcessor")),
                mic_noise_filter: MicNoiseFilter::new(),
                last_reset_epoch,
            }
        }

        fn send_frame(&self, epoch: u64, frame: DualAudioFrame) {
            self.raw_tx
                .try_send(AecWorkerMessage::Frame { epoch, frame })
                .expect("enqueue test frame");
        }

        fn drain(&mut self) {
            drain_aec_test_messages(
                &self.raw_rx,
                &self.control,
                &mut self.last_reset_epoch,
                &mut self.processor,
                &mut self.mic_noise_filter,
                &self.telemetry,
                &self.out_tx,
            );
        }

        fn clear_output(&self) {
            while self.out_rx.try_recv().is_ok() {}
        }

        fn processor(&self) -> &DualAecProcessor {
            self.processor.as_ref().expect("processor")
        }
    }

    #[test]
    fn aec_worker_preserves_healthy_system_frames_when_mic_device_loss_bumps_aec_epoch() {
        let mut h = AecWorkerHarness::new();
        assert_eq!(h.last_reset_epoch, 0);

        let system_burst = make_aec_test_frame(AudioSource::System, 0.4, 0);
        h.send_frame(0, system_burst.clone());

        let mut mic_lost = false;
        handle_device_loss(
            AudioSource::Mic,
            "no microphone attached",
            &mut mic_lost,
            &h.control,
            &h.telemetry,
        );

        h.drain();

        assert!(mic_lost, "Mic device loss must mark mic_lost = true");
        assert_eq!(
            h.last_reset_epoch, 1,
            "AEC3 must still reset when Mic device loss occurs"
        );
        let emitted = h
            .out_rx
            .try_recv()
            .expect("healthy System burst frame must not be dropped by unrelated Mic device loss");
        assert_eq!(emitted, system_burst);
        assert!(
            emitted.rms_dbfs > -12.0,
            "expected healthy System burst energy > -12.0 dBFS, got {}",
            emitted.rms_dbfs
        );
        assert!(
            h.out_rx.try_recv().is_err(),
            "no extra frames should remain in out_rx"
        );
    }

    #[test]
    fn system_device_loss_drops_stale_system_frames_without_rearming_and_preserves_healthy_mic() {
        let mut h = AecWorkerHarness::new();

        // Arm AEC3 at epoch 0 so we verify reset clears active state.
        h.send_frame(0, make_aec_test_frame(AudioSource::System, 0.4, 0));
        h.send_frame(0, make_aec_test_frame(AudioSource::Mic, 0.2, 0));
        h.drain();
        assert!(h.processor().is_aec_active());
        h.clear_output();

        // Queue a stale pre-loss active System frame and a healthy Mic frame at epoch 0, then
        // simulate System device loss (bumps system_epoch and aec_reset_epoch, not mic_epoch).
        h.send_frame(0, make_aec_test_frame(AudioSource::System, 0.45, 32));
        let healthy_mic = make_aec_test_frame(AudioSource::Mic, 0.25, 32);
        h.send_frame(0, healthy_mic.clone());

        let mut system_lost = false;
        handle_device_loss(
            AudioSource::System,
            "render device unplugged",
            &mut system_lost,
            &h.control,
            &h.telemetry,
        );
        h.drain();

        assert!(system_lost);
        assert_eq!(h.last_reset_epoch, 1);
        assert_eq!(h.control.source_epoch(AudioSource::System), 1);
        assert_eq!(h.control.source_epoch(AudioSource::Mic), 0);
        assert!(
            !h.processor().is_aec_active(),
            "stale pre-loss System frame must be dropped without re-arming AEC3"
        );
        assert_eq!(h.processor().buffered_render_samples(), 0);
        assert_eq!(
            h.out_rx.try_recv().expect("healthy Mic frame emitted"),
            expected_filtered_mic_frame(&healthy_mic),
            "healthy Mic frame must bypass AEC3 and pass through a freshly reset MicNoiseFilter"
        );
        assert!(
            h.out_rx.try_recv().is_err(),
            "stale pre-loss System frame must not be emitted"
        );
    }

    #[test]
    fn mic_device_loss_drops_stale_mic_frames_and_preserves_healthy_system_frames() {
        let mut h = AecWorkerHarness::new();

        // Arm AEC3 at epoch 0 with non-empty internal mic buffer.
        h.send_frame(0, make_aec_test_frame(AudioSource::System, 0.4, 0));
        h.send_frame(0, make_aec_test_frame(AudioSource::Mic, 0.2, 0));
        h.drain();
        assert!(h.processor().buffered_mic_samples() > 0);
        h.clear_output();

        // Queue a stale pre-loss Mic frame and a healthy System frame at epoch 0, then simulate
        // Mic device loss (bumps mic_epoch and aec_reset_epoch, not system_epoch).
        h.send_frame(0, make_aec_test_frame(AudioSource::Mic, 0.3, 32));
        let healthy_system = make_aec_test_frame(AudioSource::System, 0.4, 32);
        h.send_frame(0, healthy_system.clone());

        let mut mic_lost = false;
        handle_device_loss(
            AudioSource::Mic,
            "mic unplugged",
            &mut mic_lost,
            &h.control,
            &h.telemetry,
        );
        h.drain();

        assert!(mic_lost);
        assert_eq!(h.last_reset_epoch, 1);
        assert_eq!(h.control.source_epoch(AudioSource::Mic), 1);
        assert_eq!(h.control.source_epoch(AudioSource::System), 0);
        assert_eq!(
            h.processor().buffered_mic_samples(),
            0,
            "AEC3 must reset and drop stale pre-loss Mic frame without buffering it"
        );
        assert_eq!(
            h.out_rx.try_recv().expect("healthy System frame emitted"),
            healthy_system,
            "healthy System frame must be preserved across Mic device loss"
        );
        assert!(
            h.out_rx.try_recv().is_err(),
            "stale pre-loss Mic frame must not be emitted"
        );
    }

    #[test]
    fn os_suspend_drops_stale_frames_from_both_sources_without_rearming_aec() {
        let mut h = AecWorkerHarness::new();

        // Queue pre-suspend frames from both sources at epoch 0, then suspend.
        h.send_frame(0, make_aec_test_frame(AudioSource::System, 0.45, 0));
        h.send_frame(0, make_aec_test_frame(AudioSource::Mic, 0.25, 0));
        h.control.notify_power_event(true);
        h.drain();

        assert_eq!(h.last_reset_epoch, 1);
        assert_eq!(h.control.source_epoch(AudioSource::Mic), 1);
        assert_eq!(h.control.source_epoch(AudioSource::System), 1);
        assert!(
            !h.processor().is_aec_active(),
            "stale pre-suspend System frame must not re-arm AEC3"
        );
        assert_eq!(h.processor().buffered_mic_samples(), 0);
        assert_eq!(h.processor().buffered_render_samples(), 0);
        assert!(
            h.out_rx.try_recv().is_err(),
            "stale pre-suspend frames from both Mic and System must be dropped"
        );

        // OS wake bumps both source epochs again and allows fresh post-wake frames through.
        h.control.notify_power_event(false);
        let wake_mic_epoch = h.control.source_epoch(AudioSource::Mic);
        let wake_sys_epoch = h.control.source_epoch(AudioSource::System);
        assert_eq!(wake_mic_epoch, 2);
        assert_eq!(wake_sys_epoch, 2);

        h.send_frame(1, make_aec_test_frame(AudioSource::System, 0.5, 32));
        let post_wake_mic = make_aec_test_frame(AudioSource::Mic, 0.2, 64);
        h.send_frame(wake_mic_epoch, post_wake_mic.clone());
        h.drain();

        assert_eq!(h.last_reset_epoch, 2);
        assert!(!h.processor().is_aec_active());
        assert_eq!(
            h.out_rx.try_recv().expect("post-wake Mic frame emitted"),
            expected_filtered_mic_frame(&post_wake_mic)
        );
        assert!(h.out_rx.try_recv().is_err());
    }

    #[test]
    fn aec_worker_applies_mic_noise_filter_even_without_aec3_and_resets_on_epoch() {
        let mut h = AecWorkerHarness::new();
        // Simulate AEC3 initialization failure (`processor == None`).
        h.processor = None;

        // System frame must pass through bit-for-bit untouched.
        let sys = make_aec_test_frame(AudioSource::System, 0.5, 0);
        h.send_frame(0, sys.clone());
        h.drain();
        assert_eq!(
            h.out_rx.try_recv().expect("System frame emitted"),
            sys,
            "System frame must remain bit-for-bit untouched when AEC3 is unavailable"
        );

        // Feed 10 DC Mic frames: MicNoiseFilter must still run and attenuate DC, updating telemetry.
        let mut last_mic_rms = 0.0_f32;
        for idx in 0..10_u64 {
            let dc_mic = make_aec_test_frame(AudioSource::Mic, 0.4, (idx + 1) * 32);
            h.send_frame(0, dc_mic);
            h.drain();
            let emitted = h.out_rx.try_recv().expect("filtered Mic frame emitted");
            assert_eq!(emitted.source, AudioSource::Mic);
            assert!((emitted.rms_dbfs - compute_rms_dbfs(&emitted.samples)).abs() < 1e-4);
            last_mic_rms = emitted.rms_dbfs;
        }
        assert!(
            last_mic_rms < -40.0,
            "MicNoiseFilter must attenuate DC even when AEC3 is unavailable; got {last_mic_rms:.2} dBFS"
        );
        assert!(
            (h.telemetry.snapshot().mic_dbfs - last_mic_rms).abs() < 1e-4,
            "telemetry mic_dbfs must reflect post-MicNoiseFilter RMS"
        );

        // Epoch reset must reset MicNoiseFilter even when AEC3 processor is None.
        let new_epoch = h.control.bump_aec_reset_epoch();
        let probe = make_aec_test_frame(AudioSource::Mic, 0.3, 400);
        h.send_frame(new_epoch, probe.clone());
        h.drain();
        assert_eq!(
            h.out_rx.try_recv().expect("post-reset Mic frame emitted"),
            expected_filtered_mic_frame(&probe),
            "apply_aec_reset must reset MicNoiseFilter even when AEC3 is unavailable"
        );
    }

    #[test]
    fn repro_idle_system_loopback_stops_synthesizing_endless_zero_frames() {
        let mic_state = Arc::new(Mutex::new(SyntheticDeviceState {
            present: false,
            ..SyntheticDeviceState::default()
        }));
        let system_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-idle-tail".to_owned(),
            device_name: "Loopback Idle Tail".to_owned(),
            sample_value: 0.4,
            samples_per_read: VAD_FRAME_SAMPLES * 3,
            stop_delivering_after_reads: Some(1),
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&mic_state, &system_state);

        let mut system_frames = Vec::new();
        let deadline = Instant::now() + Duration::from_millis(3_600);
        while Instant::now() < deadline {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if let Ok(frame) = capture
                .frames_receiver()
                .recv_timeout(remaining.min(Duration::from_millis(50)))
                && frame.source == AudioSource::System
            {
                system_frames.push(frame);
            }
        }
        capture.stop();

        assert!(
            system_frames.len() >= 35,
            "expected at least 3 burst frames + >= 32 trailing silent frames for AEC3 hangover and ASR endpointing, got {}",
            system_frames.len()
        );
        assert!(
            system_frames.len() <= 80,
            "idle system loopback must stop synthesizing zero frames after a finite tail; got {} frames over 3.6 s",
            system_frames.len()
        );
    }

    #[test]
    fn idle_system_loopback_resumes_tail_after_new_playback_and_aec_stop_wakes_immediately() {
        // Part 1: Verify System emits a finite silence tail, goes quiet, and resumes cleanly
        // with a fresh finite silence tail once new playback arrives.
        let mic_state = Arc::new(Mutex::new(SyntheticDeviceState {
            present: false,
            ..SyntheticDeviceState::default()
        }));
        let system_state = Arc::new(Mutex::new(SyntheticDeviceState {
            device_id: "spk-resume-tail".to_owned(),
            device_name: "Loopback Resume Tail".to_owned(),
            sample_value: 0.4,
            samples_per_read: VAD_FRAME_SAMPLES,
            stop_delivering_after_reads: Some(1),
            ..SyntheticDeviceState::default()
        }));
        let mut capture = start_synthetic_capture(&mic_state, &system_state);

        let expected_cycle_frames = 1 + SYSTEM_IDLE_TAIL_SILENCE_FRAMES;
        let collect_cycle = |rx: &Receiver<DualAudioFrame>| -> Vec<DualAudioFrame> {
            let mut frames = Vec::with_capacity(expected_cycle_frames);
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline && frames.len() < expected_cycle_frames {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if let Ok(frame) = rx.recv_timeout(remaining.min(Duration::from_millis(50)))
                    && frame.source == AudioSource::System
                {
                    frames.push(frame);
                }
            }
            frames
        };

        let first_cycle = collect_cycle(capture.frames_receiver());
        assert_eq!(
            first_cycle.len(),
            expected_cycle_frames,
            "first playback burst must emit 1 live frame + {SYSTEM_IDLE_TAIL_SILENCE_FRAMES} tail silence frames"
        );
        assert!(first_cycle[0].rms_dbfs > -12.0);
        assert!(
            first_cycle[1..]
                .iter()
                .all(|f| (f.rms_dbfs - SILENCE_DBFS).abs() < f32::EPSILON)
        );
        assert!(
            capture
                .frames_receiver()
                .recv_timeout(Duration::from_millis(200))
                .is_err(),
            "idle system loopback must stay quiet once its finite silence tail finishes"
        );

        // Resume playback for one more burst and verify live frames + fresh finite tail emit.
        system_state
            .lock()
            .expect("lock system_state")
            .stop_delivering_after_reads = Some(2);

        let second_cycle = collect_cycle(capture.frames_receiver());
        assert_eq!(
            second_cycle.len(),
            expected_cycle_frames,
            "resumed playback burst must emit 1 live frame + a fresh {SYSTEM_IDLE_TAIL_SILENCE_FRAMES}-frame tail"
        );
        assert!(second_cycle[0].rms_dbfs > -12.0);
        assert!(
            second_cycle[1..]
                .iter()
                .all(|f| (f.rms_dbfs - SILENCE_DBFS).abs() < f32::EPSILON)
        );
        assert!(
            capture
                .frames_receiver()
                .recv_timeout(Duration::from_millis(200))
                .is_err(),
            "idle system loopback must go quiet again after the resumed finite silence tail"
        );
        capture.stop();

        // Part 2: Verify CaptureControl::signal_stop enqueues AecWorkerMessage::Stop and wakes
        // a parked `run_aec_worker` immediately (well before `AEC_IDLE_POLL_MS` elapses).
        let (check_tx, check_rx) = bounded::<AecWorkerMessage>(4);
        let (check_event_tx, _check_event_rx) = bounded::<AudioDeviceEvent>(4);
        let check_control = CaptureControl::with_start_instant_and_aec(
            check_event_tx,
            Instant::now(),
            Some(check_tx),
        );
        check_control.signal_stop();
        assert!(
            matches!(check_rx.try_recv(), Ok(AecWorkerMessage::Stop)),
            "signal_stop must enqueue AecWorkerMessage::Stop"
        );

        let (raw_tx, raw_rx) = bounded::<AecWorkerMessage>(8);
        let (out_tx, out_rx) = bounded::<DualAudioFrame>(8);
        let (event_tx, _event_rx) = bounded::<AudioDeviceEvent>(8);
        let control = Arc::new(CaptureControl::with_start_instant_and_aec(
            event_tx,
            Instant::now(),
            Some(raw_tx.clone()),
        ));
        let telemetry = Arc::new(AudioTelemetry::default());

        let worker = {
            let control = Arc::clone(&control);
            let telemetry = Arc::clone(&telemetry);
            thread::spawn(move || {
                run_aec_worker(&control, &telemetry, &raw_rx, &out_tx);
            })
        };

        // Wait for one frame round-trip so we know `run_aec_worker` is past initialization and
        // freshly parked in `recv_timeout(AEC_IDLE_POLL_MS)`.
        raw_tx
            .send(AecWorkerMessage::Frame {
                epoch: 0,
                frame: make_aec_test_frame(AudioSource::System, 0.0, 0),
            })
            .expect("send warmup frame to aec worker");
        out_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("receive warmup frame from aec worker");
        thread::sleep(Duration::from_millis(10));

        let stop_start = Instant::now();
        control.signal_stop();
        worker.join().expect("join aec worker");
        let stop_elapsed = stop_start.elapsed();
        drop(raw_tx);

        assert!(
            stop_elapsed < Duration::from_millis(AEC_IDLE_POLL_MS),
            "signal_stop must wake run_aec_worker immediately before AEC_IDLE_POLL_MS ({AEC_IDLE_POLL_MS} ms), took {stop_elapsed:?}"
        );
    }
}
