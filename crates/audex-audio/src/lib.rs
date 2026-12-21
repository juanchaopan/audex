//! Audio capture adapter crate (Windows WASAPI dual-source capture, `rubato` 16 kHz mono
//! resampling, WebRTC AEC3 echo suppression, always-on microphone noise preprocessing,
//! hot-plug/sleep-wake recovery, RMS metering, and deterministic headless stubs).

pub mod aec;
pub mod noise_filter;
pub mod resampler;
pub mod wasapi;

use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use audex_core::ports::{
    AudioCapture, AudioDeviceEvent, AudioFrame, AudioSource, DualAudioFrame, PortError,
};
use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use windows::Win32::Media::Audio::AUDCLNT_STREAMFLAGS_LOOPBACK;

pub use crate::aec::{
    AEC3_FRAME_SAMPLES, AEC3_SAMPLE_RATE_HZ, Aec3Error, Aec3Processor, DualAecProcessor,
    IDLE_HANGOVER_SAMPLES, SYSTEM_ACTIVE_THRESHOLD_DBFS,
};
pub use crate::noise_filter::{
    HIGH_PASS_CUTOFF_HZ, MicNoiseFilter, NOISE_FILTER_FFT_SIZE, NOISE_FILTER_HOP_SIZE,
    NOISE_FILTER_SAMPLE_RATE_HZ,
};
pub use crate::resampler::{
    MAX_SUPPORTED_SAMPLE_RATE_HZ, MIN_SUPPORTED_SAMPLE_RATE_HZ, MonoResampler, ResamplerError,
    SILENCE_DBFS, SampleFormat, TARGET_SAMPLE_RATE_HZ, VAD_FRAME_DURATION_MS, VAD_FRAME_SAMPLES,
    build_mono_resampler, compute_rms_dbfs, decode_pcm_bytes, decode_pcm_to_mono_into,
    downmix_to_mono,
};
use crate::wasapi::{AudioTelemetry, CaptureControl};
pub use crate::wasapi::{
    DEFAULT_EVENT_CHANNEL_CAPACITY, DEFAULT_FRAME_CHANNEL_CAPACITY, DroppedFrameCounts,
    DualCaptureConfig, DualCaptureHandle, DualWasapiCapture, LiveAudioLevels,
    WASAPI_CAPTURE_SHARE_MODE, send_non_blocking,
};

/// WASAPI stream flag required to open a render endpoint in loopback capture mode.
pub const WASAPI_LOOPBACK_STREAM_FLAG: u32 = AUDCLNT_STREAMFLAGS_LOOPBACK;

/// In-memory stub implementing [`AudioCapture`] over a bounded channel.
#[derive(Debug)]
pub struct StubAudioCapture {
    source_name: String,
    rx: Receiver<AudioFrame>,
}

impl StubAudioCapture {
    /// Creates a bounded `(Sender, StubAudioCapture)` pair for testing or smoke checks.
    pub fn bounded_pair(
        source_name: impl Into<String>,
        capacity: usize,
    ) -> (Sender<AudioFrame>, Self) {
        let (tx, rx) = bounded(capacity.max(1));
        let capture = Self {
            source_name: source_name.into(),
            rx,
        };
        (tx, capture)
    }

    /// Creates a pre-seeded capture adapter containing one silent 16 kHz frame.
    pub fn with_single_silent_frame(source_name: impl Into<String>) -> Self {
        let (tx, capture) = Self::bounded_pair(source_name, 1);
        let _ = tx.send(AudioFrame {
            samples: vec![0.0_f32; 160],
            sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
        });
        capture
    }
}

impl AudioCapture for StubAudioCapture {
    fn source_name(&self) -> &str {
        &self.source_name
    }

    fn next_frame(&mut self) -> Result<Option<AudioFrame>, PortError> {
        match self.rx.try_recv() {
            Ok(frame) => Ok(Some(frame)),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => Ok(None),
        }
    }
}

/// Deterministic dual-source test double for headless CI integration and E2E tests.
///
/// Generates synthetic `Mic` and `System` [`DualAudioFrame`]s and [`AudioDeviceEvent`]s over
/// bounded non-blocking channels with zero audio hardware dependencies.
#[derive(Debug)]
pub struct DualStubAudioCapture {
    frame_tx: Sender<DualAudioFrame>,
    frames_rx: Receiver<DualAudioFrame>,
    event_tx: Sender<AudioDeviceEvent>,
    events_rx: Receiver<AudioDeviceEvent>,
    control: Arc<CaptureControl>,
    telemetry: Arc<AudioTelemetry>,
    dropped_events: AtomicU64,
}

impl DualStubAudioCapture {
    /// Creates a new headless dual-source stub with the given bounded channel capacities.
    pub fn new(frame_capacity: usize, event_capacity: usize) -> Self {
        let (frame_tx, frames_rx) = bounded(frame_capacity.max(1));
        let (event_tx, events_rx) = bounded(event_capacity.max(1));
        let control = Arc::new(CaptureControl::new(event_tx.clone()));
        let telemetry = Arc::new(AudioTelemetry::default());
        telemetry.set_device_name(AudioSource::Mic, Some("Stub Microphone".to_owned()));
        telemetry.set_device_name(AudioSource::System, Some("Stub System Audio".to_owned()));

        Self {
            frame_tx,
            frames_rx,
            event_tx,
            events_rx,
            control,
            telemetry,
            dropped_events: AtomicU64::new(0),
        }
    }

    /// Creates a headless dual-source stub using default bounded capacities.
    pub fn with_defaults() -> Self {
        Self::new(
            DEFAULT_FRAME_CHANNEL_CAPACITY,
            DEFAULT_EVENT_CHANNEL_CAPACITY,
        )
    }

    /// Enqueues a single [`DualAudioFrame`] non-blockingly and updates live RMS telemetry.
    pub fn push_frame(&self, frame: DualAudioFrame) -> bool {
        self.telemetry.set_rms_dbfs(frame.source, frame.rms_dbfs);
        let counter = self.telemetry.dropped_counter(frame.source);
        send_non_blocking(&self.frame_tx, frame, counter)
    }

    /// Generates and enqueues `frame_count` deterministic `512`-sample `16 kHz` sine-wave frames.
    ///
    /// Returns the number of frames accepted into the bounded channel.
    pub fn push_tone(
        &self,
        source: AudioSource,
        frequency_hz: f32,
        amplitude: f32,
        frame_count: usize,
        start_timestamp_ms: u64,
    ) -> usize {
        let clamped_amp = amplitude.clamp(0.0, 1.0);
        #[allow(clippy::cast_precision_loss)]
        let sample_rate = TARGET_SAMPLE_RATE_HZ as f32;
        let mut accepted = 0_usize;

        for frame_idx in 0..frame_count {
            let mut samples = Vec::with_capacity(VAD_FRAME_SAMPLES);
            let sample_offset = frame_idx * VAD_FRAME_SAMPLES;
            for i in 0..VAD_FRAME_SAMPLES {
                #[allow(clippy::cast_precision_loss)]
                let t = ((sample_offset + i) as f32) / sample_rate;
                samples.push(clamped_amp * (TAU * frequency_hz * t).sin());
            }
            let rms_dbfs = compute_rms_dbfs(&samples);
            let frame = DualAudioFrame {
                source,
                samples,
                sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
                rms_dbfs,
                timestamp_ms: start_timestamp_ms
                    .saturating_add((frame_idx as u64).saturating_mul(VAD_FRAME_DURATION_MS)),
            };
            if self.push_frame(frame) {
                accepted += 1;
            }
        }
        accepted
    }

    /// Generates and enqueues `frame_count` silent `512`-sample `16 kHz` frames.
    pub fn push_silence(
        &self,
        source: AudioSource,
        frame_count: usize,
        start_timestamp_ms: u64,
    ) -> usize {
        let mut accepted = 0_usize;
        for frame_idx in 0..frame_count {
            let frame = DualAudioFrame {
                source,
                samples: vec![0.0_f32; VAD_FRAME_SAMPLES],
                sample_rate_hz: TARGET_SAMPLE_RATE_HZ,
                rms_dbfs: SILENCE_DBFS,
                timestamp_ms: start_timestamp_ms
                    .saturating_add((frame_idx as u64).saturating_mul(VAD_FRAME_DURATION_MS)),
            };
            if self.push_frame(frame) {
                accepted += 1;
            }
        }
        accepted
    }

    /// Enqueues an [`AudioDeviceEvent`] non-blockingly.
    pub fn push_event(&self, event: AudioDeviceEvent) -> bool {
        send_non_blocking(&self.event_tx, event, &self.dropped_events)
    }

    /// Updates the reported device name for `source` in live telemetry.
    pub fn set_device_name(&self, source: AudioSource, name: Option<String>) {
        self.telemetry.set_device_name(source, name);
    }

    /// Returns the bounded receiver delivering synthetic [`DualAudioFrame`]s.
    pub const fn frames_receiver(&self) -> &Receiver<DualAudioFrame> {
        &self.frames_rx
    }

    /// Returns the bounded receiver delivering synthetic [`AudioDeviceEvent`]s.
    pub const fn events_receiver(&self) -> &Receiver<AudioDeviceEvent> {
        &self.events_rx
    }

    /// Returns a cloneable [`DualCaptureHandle`] backed by this stub's control and telemetry.
    pub fn handle(&self) -> DualCaptureHandle {
        DualCaptureHandle::new(Arc::clone(&self.control), Arc::clone(&self.telemetry))
    }

    /// Returns a snapshot of live RMS levels and configured stub device names.
    pub fn live_levels(&self) -> LiveAudioLevels {
        self.telemetry.snapshot()
    }

    /// Returns cumulative non-blocking dropped frame counts.
    pub fn dropped_frames(&self) -> DroppedFrameCounts {
        self.telemetry.dropped_frames()
    }

    /// Simulates a Windows sleep/wake power event on this stub.
    pub fn notify_power_event(&self, suspended: bool) {
        self.control.notify_power_event(suspended);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_capture_delivers_seeded_frame_then_none() {
        let mut capture = StubAudioCapture::with_single_silent_frame("stub-loopback");
        assert_eq!(capture.source_name(), "stub-loopback");

        let frame = capture
            .next_frame()
            .expect("first next_frame")
            .expect("expected seeded frame");
        assert_eq!(frame.sample_rate_hz, TARGET_SAMPLE_RATE_HZ);
        assert_eq!(frame.samples.len(), 160);

        assert!(capture.next_frame().expect("second next_frame").is_none());
    }

    #[test]
    fn builds_mono_fft_resampler_from_48khz_to_16khz() {
        assert_ne!(WASAPI_LOOPBACK_STREAM_FLAG, 0);
        let resampler = build_mono_resampler(48_000, 960).expect("construct 48k -> 16k resampler");
        assert_eq!(rubato::Resampler::nbr_channels(&resampler), 1);
    }

    #[test]
    fn dual_stub_generates_deterministic_mic_and_system_frames_and_events() {
        let stub = DualStubAudioCapture::new(4, 8);
        assert_eq!(stub.push_tone(AudioSource::Mic, 440.0, 0.5, 2, 0), 2);
        assert_eq!(stub.push_silence(AudioSource::System, 2, 64), 2);
        // Channel capacity is 4, so pushing one more frame must drop cleanly without blocking.
        assert_eq!(stub.push_silence(AudioSource::System, 1, 128), 0);
        assert_eq!(
            stub.dropped_frames(),
            DroppedFrameCounts { mic: 0, system: 1 }
        );

        let levels = stub.live_levels();
        assert!(levels.mic_dbfs > -12.0 && levels.mic_dbfs < -6.0);
        assert!((levels.system_dbfs - SILENCE_DBFS).abs() < f32::EPSILON);
        assert_eq!(levels.mic_device.as_deref(), Some("Stub Microphone"));
        assert_eq!(levels.system_device.as_deref(), Some("Stub System Audio"));

        let f0 = stub.frames_receiver().try_recv().expect("frame 0");
        assert_eq!(f0.source, AudioSource::Mic);
        assert_eq!(f0.samples.len(), VAD_FRAME_SAMPLES);
        assert_eq!(f0.timestamp_ms, 0);

        let f1 = stub.frames_receiver().try_recv().expect("frame 1");
        assert_eq!(f1.source, AudioSource::Mic);
        assert_eq!(f1.timestamp_ms, 32);

        stub.notify_power_event(true);
        stub.notify_power_event(false);
        assert_eq!(
            stub.events_receiver().try_recv().expect("suspend event"),
            AudioDeviceEvent::SystemSuspended
        );
        assert_eq!(
            stub.events_receiver().try_recv().expect("resume event"),
            AudioDeviceEvent::SystemResumed
        );
    }
}
