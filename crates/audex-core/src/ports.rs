//! Adapter port traits and domain messaging types decoupling `audex-core`
//! from Win32, WASAPI, and ONNX Runtime.

use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::AppConfig;

/// Maximum number of recent subtitle lines shown in a [`SubtitleSnapshot`].
pub const MAX_SUBTITLE_LINES: usize = 4;

/// Error returned by adapter implementations of core port traits.
#[derive(Debug, Error)]
pub enum PortError {
    #[error("audio capture error: {0}")]
    Audio(String),
    #[error("speech recognition error: {0}")]
    Inference(String),
    #[error("subtitle rendering error: {0}")]
    Ui(String),
    #[error("system integration error: {0}")]
    System(String),
}

/// Captured audio source channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioSource {
    /// Microphone input channel.
    Mic,
    /// System playback loopback channel.
    System,
}

impl AudioSource {
    /// Returns the concise English display label for this audio source.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Mic => "Mic",
            Self::System => "System",
        }
    }

    /// Returns the undiarized fallback [`SpeakerLabel`] corresponding to this audio source.
    pub const fn default_speaker(self) -> SpeakerLabel {
        match self {
            Self::Mic => SpeakerLabel::Mic,
            Self::System => SpeakerLabel::System,
        }
    }
}

impl fmt::Display for AudioSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_label())
    }
}

/// Speaker attribution label rendered in subtitles and plain-text transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerLabel {
    /// Undiarized microphone channel speaker.
    Mic,
    /// Undiarized system playback channel speaker.
    System,
    /// Session-local diarized speaker (`Speaker 1`, `Speaker 2`, ...).
    Speaker(u8),
}

impl fmt::Display for SpeakerLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mic => f.write_str("Mic"),
            Self::System => f.write_str("System"),
            Self::Speaker(id) => write!(f, "Speaker {id}"),
        }
    }
}

/// Mono PCM audio frame normalized to 16 kHz for downstream inference.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioFrame {
    pub samples: Vec<f32>,
    pub sample_rate_hz: u32,
}

/// Tagged 16 kHz mono PCM audio frame carrying source, level, and timestamp metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DualAudioFrame {
    pub source: AudioSource,
    pub samples: Vec<f32>,
    pub sample_rate_hz: u32,
    pub rms_dbfs: f32,
    pub timestamp_ms: u64,
}

/// Per-frame voice activity detection probability and hysteresis-gated speech decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadFrameDecision {
    /// Sanitized VAD speech probability clamped to `0.0..=1.0`.
    pub probability: f32,
    /// Whether the parent VAD hysteresis gate considers this frame active speech.
    pub is_speech: bool,
}

impl VadFrameDecision {
    /// Constructs a [`VadFrameDecision`], sanitizing non-finite probabilities to `0.0`
    /// and clamping finite probabilities to `0.0..=1.0`.
    pub fn new(probability: f32, is_speech: bool) -> Self {
        let sanitized = if probability.is_finite() {
            probability.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            probability: sanitized,
            is_speech,
        }
    }
}

/// Hot-plug and power lifecycle events emitted by the audio capture adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioDeviceEvent {
    /// Default capture or loopback endpoint switched to another device.
    DeviceChanged {
        source: AudioSource,
        device_name: String,
    },
    /// Active audio device was disconnected or invalidated.
    DeviceLost { source: AudioSource, reason: String },
    /// Previously lost audio source reconnected to a working device.
    DeviceRecovered {
        source: AudioSource,
        device_name: String,
    },
    /// Operating system is entering sleep/suspend.
    SystemSuspended,
    /// Operating system resumed from sleep/suspend.
    SystemResumed,
}

/// Partial or finalized transcription output produced by a speech recognizer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptChunk {
    pub text: String,
    pub is_final: bool,
}

/// Partial or finalized utterance produced by the dual-source inference pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UtteranceEvent {
    pub source: AudioSource,
    pub speaker: SpeakerLabel,
    pub text: String,
    pub is_final: bool,
    pub overlap: bool,
    pub timestamp_ms: u64,
}

/// Visual state represented by the Windows system tray icon and tooltip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrayState {
    #[default]
    Idle,
    Monitoring,
    Listening,
    Transcribing,
    Error,
}

impl TrayState {
    /// Returns the concise English status name shown in the tray tooltip.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Monitoring => "Monitoring",
            Self::Listening => "Listening",
            Self::Transcribing => "Transcribing",
            Self::Error => "Error",
        }
    }
}

impl fmt::Display for TrayState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_label())
    }
}

/// Severity level for non-blocking Windows tray notifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotificationLevel {
    Info,
    Warning,
    Error,
}

/// Optional click action attached to a [`TrayNotification`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotificationAction {
    /// Reveal the saved local plain-text transcript file in Windows File Explorer.
    RevealTranscript(PathBuf),
}

/// Non-blocking Windows system tray notification payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrayNotification {
    pub level: NotificationLevel,
    pub title: String,
    pub body: String,
    #[serde(default)]
    pub action: Option<NotificationAction>,
}

impl TrayNotification {
    /// Constructs a [`TrayNotification`] with no attached click action.
    pub fn new(
        level: NotificationLevel,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            level,
            title: title.into(),
            body: body.into(),
            action: None,
        }
    }
}

/// One formatted line displayed in the floating subtitle overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleLine {
    /// Local 24-hour time formatted as `HH:MM`.
    pub timestamp_hhmm: String,
    pub speaker: SpeakerLabel,
    pub text: String,
    pub is_final: bool,
    pub overlap: bool,
}

impl SubtitleLine {
    /// Formats this subtitle line as plain text (`[HH:MM] Speaker [Overlap]: text`).
    pub fn format_plain(&self) -> String {
        if self.overlap {
            format!(
                "[{}] {} [Overlap]: {}",
                self.timestamp_hhmm, self.speaker, self.text
            )
        } else {
            format!("[{}] {}: {}", self.timestamp_hhmm, self.speaker, self.text)
        }
    }
}

/// Complete render state for the floating subtitle overlay (at most 4 recent lines).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleSnapshot {
    pub visible: bool,
    pub font_size_pt: u16,
    pub lines: Vec<SubtitleLine>,
}

impl SubtitleSnapshot {
    /// Constructs a hidden, empty subtitle snapshot using `font_size_pt`.
    pub const fn hidden(font_size_pt: u16) -> Self {
        Self {
            visible: false,
            font_size_pt,
            lines: Vec::new(),
        }
    }

    /// Formats all lines in this snapshot into newline-separated plain text.
    pub fn format_plain_text(&self) -> String {
        if !self.visible || self.lines.is_empty() {
            return String::new();
        }
        self.lines
            .iter()
            .map(SubtitleLine::format_plain)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Audio capture port implemented by `audex-audio`.
#[cfg_attr(test, mockall::automock)]
pub trait AudioCapture: Send {
    /// Returns the human-readable identifier of the capture source.
    fn source_name(&self) -> &str;

    /// Pulls the next available audio frame, or `None` when the stream ends.
    fn next_frame(&mut self) -> Result<Option<AudioFrame>, PortError>;
}

/// CPU voice activity detection port implemented by `audex-inference` (Silero VAD).
#[cfg_attr(test, mockall::automock)]
pub trait VoiceActivityDetector: Send {
    /// Processes 16 kHz mono PCM samples (typically 512 samples / 32 ms) and returns
    /// speech probability in `0.0..=1.0`.
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError>;

    /// Processes 16 kHz mono PCM samples for a specific [`AudioSource`] (`Mic` or `System`),
    /// allowing stateful recurrent VADs (such as Silero VAD) to maintain independent per-source
    /// hidden states without cross-channel interference.
    fn speech_probability_for(
        &mut self,
        source: AudioSource,
        samples_16k: &[f32],
    ) -> Result<f32, PortError> {
        let _ = source;
        self.speech_probability(samples_16k)
    }

    /// Resets internal recurrent VAD state across all sources between sessions or after audio
    /// discontinuities.
    fn reset(&mut self);
}

/// Combines two independent [`VoiceActivityDetector`] instances so `Mic` and `System` channels
/// never share recurrent hidden state.
#[derive(Debug)]
pub struct DualChannelVad<V> {
    mic: V,
    system: V,
}

impl<V> DualChannelVad<V> {
    /// Wraps dedicated `mic` and `system` VAD instances into one [`VoiceActivityDetector`].
    pub const fn new(mic: V, system: V) -> Self {
        Self { mic, system }
    }

    /// Consumes the wrapper and returns `(mic, system)`.
    pub fn into_inner(self) -> (V, V) {
        (self.mic, self.system)
    }
}

impl<V: VoiceActivityDetector> VoiceActivityDetector for DualChannelVad<V> {
    fn speech_probability(&mut self, samples_16k: &[f32]) -> Result<f32, PortError> {
        self.mic.speech_probability(samples_16k)
    }

    fn speech_probability_for(
        &mut self,
        source: AudioSource,
        samples_16k: &[f32],
    ) -> Result<f32, PortError> {
        match source {
            AudioSource::Mic => self.mic.speech_probability(samples_16k),
            AudioSource::System => self.system.speech_probability(samples_16k),
        }
    }

    fn reset(&mut self) {
        self.mic.reset();
        self.system.reset();
    }
}

/// Local speech recognition port implemented by `audex-inference`.
#[cfg_attr(test, mockall::automock)]
pub trait SpeechRecognizer: Send {
    /// Processes a single audio frame and optionally emits a transcript chunk.
    fn recognize(&mut self, frame: &AudioFrame) -> Result<Option<TranscriptChunk>, PortError>;
}

/// On-demand inference worker port implemented by `audex-inference`.
#[cfg_attr(test, mockall::automock)]
pub trait InferenceBackend: Send {
    /// Ensures the inference worker process is started and initialized with `config`.
    fn ensure_started(&mut self, config: &AppConfig) -> Result<(), PortError>;

    /// Processes a tagged 16 kHz mono frame paired with its parent [`VadFrameDecision`]
    /// and returns any partial or finalized utterances.
    fn process_frame(
        &mut self,
        frame: &DualAudioFrame,
        vad: VadFrameDecision,
    ) -> Result<Vec<UtteranceEvent>, PortError>;

    /// Flushes any buffered partial utterances at session end or model reload.
    fn flush_session(&mut self) -> Result<Vec<UtteranceEvent>, PortError>;

    /// Shuts down the inference worker process cleanly to release GPU VRAM.
    fn shutdown_worker(&mut self) -> Result<(), PortError>;

    /// Returns `true` while the inference worker process is active.
    fn is_worker_running(&self) -> bool;
}

/// Subtitle rendering port implemented by `audex-ui`.
#[cfg_attr(test, mockall::automock)]
pub trait SubtitleRenderer: Send {
    /// Updates the rendered subtitle text.
    fn render_text(&mut self, text: &str) -> Result<(), PortError>;
}

/// Floating subtitle overlay presenter port implemented by `audex-ui`.
#[cfg_attr(test, mockall::automock)]
pub trait OverlayPresenter: Send {
    /// Updates the floating subtitle overlay with `snapshot` (or hides it when `!snapshot.visible`).
    fn present(&mut self, snapshot: &SubtitleSnapshot) -> Result<(), PortError>;
}

/// Adapter bridging any legacy [`SubtitleRenderer`] to [`OverlayPresenter`].
#[derive(Debug)]
pub struct SubtitleRendererAdapter<R> {
    inner: R,
}

impl<R> SubtitleRendererAdapter<R> {
    /// Wraps a [`SubtitleRenderer`] so it can be used as an [`OverlayPresenter`].
    pub const fn new(inner: R) -> Self {
        Self { inner }
    }

    /// Returns a shared reference to the wrapped renderer.
    pub const fn inner(&self) -> &R {
        &self.inner
    }

    /// Returns a mutable reference to the wrapped renderer.
    pub const fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Consumes the adapter and returns the wrapped renderer.
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: SubtitleRenderer> OverlayPresenter for SubtitleRendererAdapter<R> {
    fn present(&mut self, snapshot: &SubtitleSnapshot) -> Result<(), PortError> {
        let text = snapshot.format_plain_text();
        self.inner.render_text(&text)
    }
}

/// System tray status and notification port implemented by `audex-ui`.
#[cfg_attr(test, mockall::automock)]
pub trait TrayNotifier: Send {
    /// Updates the tray icon visual state and tooltip text.
    fn set_state(&mut self, state: TrayState, tooltip: &str) -> Result<(), PortError>;

    /// Fires a non-blocking Windows tray notification.
    fn notify(&mut self, notification: &TrayNotification) -> Result<(), PortError>;
}

/// Windows sign-in autostart port (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex`).
#[cfg_attr(test, mockall::automock)]
pub trait AutostartManager: Send {
    /// Returns `true` when Audex is configured to launch at Windows sign-in.
    fn is_enabled(&self) -> Result<bool, PortError>;

    /// Enables or disables automatic launch at Windows sign-in.
    fn set_enabled(&mut self, enabled: bool) -> Result<(), PortError>;
}

/// Drives one capture-recognize-render tick through the decoupled port traits.
pub fn run_pipeline_step<A, R, U>(
    capture: &mut A,
    recognizer: &mut R,
    renderer: &mut U,
) -> Result<Option<TranscriptChunk>, PortError>
where
    A: AudioCapture + ?Sized,
    R: SpeechRecognizer + ?Sized,
    U: SubtitleRenderer + ?Sized,
{
    let Some(frame) = capture.next_frame()? else {
        return Ok(None);
    };
    let chunk = recognizer.recognize(&frame)?;
    if let Some(ref text_chunk) = chunk {
        renderer.render_text(&text_chunk.text)?;
    }
    Ok(chunk)
}

#[cfg(test)]
mod tests {
    use mockall::predicate::eq;

    use super::*;

    #[test]
    fn speaker_and_source_display_labels_and_serde_match_design() {
        assert_eq!(AudioSource::Mic.display_label(), "Mic");
        assert_eq!(AudioSource::System.display_label(), "System");
        assert_eq!(AudioSource::Mic.default_speaker(), SpeakerLabel::Mic);
        assert_eq!(AudioSource::System.default_speaker(), SpeakerLabel::System);
        assert_eq!(AudioSource::Mic.to_string(), "Mic");
        assert_eq!(AudioSource::System.to_string(), "System");
        assert_eq!(SpeakerLabel::Mic.to_string(), "Mic");
        assert_eq!(SpeakerLabel::System.to_string(), "System");
        assert_eq!(SpeakerLabel::Speaker(1).to_string(), "Speaker 1");
        assert_eq!(SpeakerLabel::Speaker(2).to_string(), "Speaker 2");
        assert_eq!(TrayState::Monitoring.to_string(), "Monitoring");

        assert_eq!(
            serde_json::to_string(&AudioSource::Mic).expect("serialize Mic"),
            "\"mic\""
        );
        assert_eq!(
            serde_json::to_string(&AudioSource::System).expect("serialize System"),
            "\"system\""
        );
        assert_eq!(
            serde_json::from_str::<AudioSource>("\"mic\"").expect("deserialize mic"),
            AudioSource::Mic
        );
        assert_eq!(
            serde_json::from_str::<AudioSource>("\"system\"").expect("deserialize system"),
            AudioSource::System
        );

        assert_eq!(
            serde_json::to_string(&SpeakerLabel::Mic).expect("serialize SpeakerLabel::Mic"),
            "\"mic\""
        );
        assert_eq!(
            serde_json::to_string(&SpeakerLabel::System).expect("serialize SpeakerLabel::System"),
            "\"system\""
        );
        assert_eq!(
            serde_json::to_string(&SpeakerLabel::Speaker(3))
                .expect("serialize SpeakerLabel::Speaker(3)"),
            "{\"speaker\":3}"
        );
        assert_eq!(
            serde_json::from_str::<SpeakerLabel>("\"mic\"").expect("deserialize mic"),
            SpeakerLabel::Mic
        );
        assert_eq!(
            serde_json::from_str::<SpeakerLabel>("\"system\"").expect("deserialize system"),
            SpeakerLabel::System
        );
        assert_eq!(
            serde_json::from_str::<SpeakerLabel>("{\"speaker\":3}").expect("deserialize speaker 3"),
            SpeakerLabel::Speaker(3)
        );
    }

    #[test]
    fn dual_channel_vad_routes_mic_and_system_independently() {
        let mut mic_vad = MockVoiceActivityDetector::new();
        mic_vad
            .expect_speech_probability()
            .times(2)
            .returning(|_| Ok(0.85));
        mic_vad.expect_reset().times(1).return_const(());

        let mut system_vad = MockVoiceActivityDetector::new();
        system_vad
            .expect_speech_probability()
            .times(1)
            .returning(|_| Ok(0.15));
        system_vad.expect_reset().times(1).return_const(());

        let mut dual = DualChannelVad::new(mic_vad, system_vad);
        let samples = [0.0_f32; 512];
        assert!(
            (dual.speech_probability(&samples).expect("default mic") - 0.85).abs() < f32::EPSILON
        );
        assert!(
            (dual
                .speech_probability_for(AudioSource::Mic, &samples)
                .expect("mic")
                - 0.85)
                .abs()
                < f32::EPSILON
        );
        assert!(
            (dual
                .speech_probability_for(AudioSource::System, &samples)
                .expect("system")
                - 0.15)
                .abs()
                < f32::EPSILON
        );
        dual.reset();
        let (_mic, _sys) = dual.into_inner();
    }

    #[test]
    fn subtitle_renderer_adapter_bridges_snapshot_to_render_text() {
        let mut mock_renderer = MockSubtitleRenderer::new();
        mock_renderer
            .expect_render_text()
            .with(eq("[20:31] Mic: Hello\n[20:31] Speaker 2 [Overlap]: Hi"))
            .times(1)
            .returning(|_| Ok(()));
        mock_renderer
            .expect_render_text()
            .with(eq(""))
            .times(1)
            .returning(|_| Ok(()));

        let mut adapter = SubtitleRendererAdapter::new(mock_renderer);
        let visible_snapshot = SubtitleSnapshot {
            visible: true,
            font_size_pt: 18,
            lines: vec![
                SubtitleLine {
                    timestamp_hhmm: "20:31".to_owned(),
                    speaker: SpeakerLabel::Mic,
                    text: "Hello".to_owned(),
                    is_final: true,
                    overlap: false,
                },
                SubtitleLine {
                    timestamp_hhmm: "20:31".to_owned(),
                    speaker: SpeakerLabel::Speaker(2),
                    text: "Hi".to_owned(),
                    is_final: false,
                    overlap: true,
                },
            ],
        };

        adapter.present(&visible_snapshot).expect("present visible");
        adapter
            .present(&SubtitleSnapshot::hidden(18))
            .expect("present hidden");
    }

    #[test]
    fn pipeline_step_wires_ports_in_order() {
        let mut capture = MockAudioCapture::new();
        let mut recognizer = MockSpeechRecognizer::new();
        let mut renderer = MockSubtitleRenderer::new();

        let expected_frame = AudioFrame {
            samples: vec![0.0_f32; 160],
            sample_rate_hz: 16_000,
        };
        let frame_for_capture = expected_frame.clone();

        capture
            .expect_next_frame()
            .times(1)
            .returning(move || Ok(Some(frame_for_capture.clone())));

        recognizer
            .expect_recognize()
            .with(eq(expected_frame))
            .times(1)
            .returning(|_| {
                Ok(Some(TranscriptChunk {
                    text: "Audex ready".to_owned(),
                    is_final: true,
                }))
            });

        renderer
            .expect_render_text()
            .with(eq("Audex ready"))
            .times(1)
            .returning(|_| Ok(()));

        let output = run_pipeline_step(&mut capture, &mut recognizer, &mut renderer)
            .expect("pipeline step succeeds");
        assert_eq!(
            output,
            Some(TranscriptChunk {
                text: "Audex ready".to_owned(),
                is_final: true,
            })
        );
    }

    #[test]
    fn tray_notification_action_defaults_to_none_and_round_trips_reveal_transcript() {
        let legacy_json = r#"{"level":"info","title":"Hello","body":"World"}"#;
        let parsed: TrayNotification =
            serde_json::from_str(legacy_json).expect("deserialize without action field");
        assert_eq!(parsed.action, None);

        let transcript = PathBuf::from(r"C:\Users\tester\Documents\Audex Transcripts\note.txt");
        let clickable = TrayNotification {
            level: NotificationLevel::Info,
            title: "Transcript Saved".to_owned(),
            body: "Saved transcript: note.txt".to_owned(),
            action: Some(NotificationAction::RevealTranscript(transcript.clone())),
        };
        let encoded = serde_json::to_string(&clickable).expect("serialize clickable notification");
        let decoded: TrayNotification =
            serde_json::from_str(&encoded).expect("deserialize clickable notification");
        assert_eq!(
            decoded.action,
            Some(NotificationAction::RevealTranscript(transcript))
        );
    }

    #[test]
    fn vad_frame_decision_sanitizes_and_clamps_probability() {
        assert_eq!(
            VadFrameDecision::new(0.75, true),
            VadFrameDecision {
                probability: 0.75,
                is_speech: true,
            }
        );
        assert_eq!(
            VadFrameDecision::new(-0.25, false),
            VadFrameDecision {
                probability: 0.0,
                is_speech: false,
            }
        );
        assert_eq!(
            VadFrameDecision::new(1.5, true),
            VadFrameDecision {
                probability: 1.0,
                is_speech: true,
            }
        );
        assert_eq!(
            VadFrameDecision::new(f32::NAN, false),
            VadFrameDecision {
                probability: 0.0,
                is_speech: false,
            }
        );
        assert_eq!(
            VadFrameDecision::new(f32::INFINITY, false),
            VadFrameDecision {
                probability: 0.0,
                is_speech: false,
            }
        );
        assert_eq!(
            VadFrameDecision::new(f32::NEG_INFINITY, false),
            VadFrameDecision {
                probability: 0.0,
                is_speech: false,
            }
        );
    }
}
