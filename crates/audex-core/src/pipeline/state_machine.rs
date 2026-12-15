//! Pure domain state machine for listening, auto-listen VAD gating, session
//! silence closing, and on-demand worker idle VRAM release.

use crate::config::ListeningMode;
use crate::ports::TrayState;

/// Default error reason reported when required local models are missing.
pub const MISSING_MODELS_ERROR_REASON: &str = "Required speech recognition models are not installed. Open Settings -> Models to download or import offline models.";

/// Exact listening lifecycle states defined in `.docs/design/rules.md` Section 1.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ListeningState {
    /// Listening is turned off; zero inference worker or overlay activity.
    #[default]
    Idle,
    /// Auto-listen standby: CPU Silero VAD monitors audio and buffers 1.5 s pre-speech PCM.
    Monitoring,
    /// Always-on standby: audio is monitored with a warm inference worker ready.
    Listening,
    /// Active transcription session writing finalized utterances and updating the overlay.
    Transcribing,
    /// Blocking error state (for example, missing required models or audio initialization failure).
    Error { reason: String },
}

impl ListeningState {
    /// Returns `true` when listening is active (`Monitoring`, `Listening`, or `Transcribing`).
    pub const fn is_active(&self) -> bool {
        matches!(
            self,
            Self::Monitoring | Self::Listening | Self::Transcribing
        )
    }

    /// Maps this domain state to its corresponding [`TrayState`].
    pub const fn tray_state(&self) -> TrayState {
        match self {
            Self::Idle => TrayState::Idle,
            Self::Monitoring => TrayState::Monitoring,
            Self::Listening => TrayState::Listening,
            Self::Transcribing => TrayState::Transcribing,
            Self::Error { .. } => TrayState::Error,
        }
    }
}

/// Structured side-effect directives returned by [`ListeningStateMachine`] transitions.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineActions {
    /// Flush any buffered partial utterances from the inference worker.
    pub flush_session: bool,
    /// Close the active transcript session (and notify if a file was persisted).
    pub close_session: bool,
    /// Ensure the on-demand inference worker is started.
    pub start_worker: bool,
    /// Shut down the on-demand inference worker to release GPU VRAM to 0 MB.
    pub shutdown_worker: bool,
    /// Hide the floating subtitle overlay.
    pub hide_overlay: bool,
    /// Replay buffered pre-speech frames into the inference worker before live audio.
    pub replay_pre_speech: bool,
    /// Resulting state after applying the event.
    pub new_state: ListeningState,
    /// Whether the state transitioned to a different value.
    pub state_changed: bool,
}

impl PipelineActions {
    const fn noop(state: ListeningState) -> Self {
        Self {
            flush_session: false,
            close_session: false,
            start_worker: false,
            shutdown_worker: false,
            hide_overlay: false,
            replay_pre_speech: false,
            new_state: state,
            state_changed: false,
        }
    }
}

/// Deterministic state machine governing Audex listening modes, silence timeouts,
/// and worker VRAM release.
#[derive(Debug, Clone)]
pub struct ListeningStateMachine {
    state: ListeningState,
    mode: ListeningMode,
    speech_onset_ms: Option<u64>,
    last_speech_ms: Option<u64>,
    worker_running: bool,
}

impl Default for ListeningStateMachine {
    fn default() -> Self {
        Self::new(ListeningMode::default())
    }
}

impl ListeningStateMachine {
    /// Creates a new state machine starting in [`ListeningState::Idle`].
    pub const fn new(mode: ListeningMode) -> Self {
        Self {
            state: ListeningState::Idle,
            mode,
            speech_onset_ms: None,
            last_speech_ms: None,
            worker_running: false,
        }
    }

    /// Returns the current [`ListeningState`].
    pub const fn state(&self) -> &ListeningState {
        &self.state
    }

    /// Returns the configured [`ListeningMode`].
    pub const fn mode(&self) -> ListeningMode {
        self.mode
    }

    /// Returns the speech onset timestamp (ms) for the active transcription session, if any.
    pub const fn speech_onset_ms(&self) -> Option<u64> {
        self.speech_onset_ms
    }

    /// Returns the most recent speech activity timestamp (ms), if any.
    pub const fn last_speech_ms(&self) -> Option<u64> {
        self.last_speech_ms
    }

    /// Returns `true` if the state machine currently expects the inference worker to be running.
    pub const fn is_worker_expected_running(&self) -> bool {
        self.worker_running
    }

    /// Transitions to a new state and returns a base [`PipelineActions`] reflecting the change.
    fn transition_to(&mut self, next: ListeningState) -> PipelineActions {
        let changed = self.state != next;
        self.state = next.clone();
        let mut actions = PipelineActions::noop(next);
        actions.state_changed = changed;
        actions
    }

    /// Returns the standby state corresponding to `self.mode`.
    const fn standby_state(&self) -> ListeningState {
        match self.mode {
            ListeningMode::VoiceActivated => ListeningState::Monitoring,
            ListeningMode::AlwaysOn => ListeningState::Listening,
        }
    }

    /// Transitions into the standby state for `self.mode`, requesting a warm worker in `AlwaysOn`.
    fn enter_standby(&mut self) -> PipelineActions {
        let target = self.standby_state();
        let mut actions = self.transition_to(target);
        if self.mode == ListeningMode::AlwaysOn && !self.worker_running {
            self.worker_running = true;
            actions.start_worker = true;
        }
        actions
    }

    /// Handles turning master listening ON using an optional explicit `missing_reason`
    /// when `models_ready` is `false`.
    ///
    /// - When `models_ready` is `false`, transitions to [`ListeningState::Error`] with
    ///   `missing_reason` (or [`MISSING_MODELS_ERROR_REASON`] when `None` or blank) without
    ///   requesting a worker start (and closes any open session cleanly).
    /// - When already active (`Monitoring`, `Listening`, or `Transcribing`), updates the mode
    ///   without orphaning an active session or overlay.
    /// - In `VoiceActivated` (Auto-listen), transitions to [`ListeningState::Monitoring`].
    /// - In `AlwaysOn`, transitions to [`ListeningState::Listening`] and requests a warm worker.
    pub fn start_listening_with_reason(
        &mut self,
        mode: ListeningMode,
        models_ready: bool,
        missing_reason: Option<String>,
    ) -> PipelineActions {
        self.mode = mode;

        if !models_ready {
            let reason = missing_reason
                .filter(|text| !text.trim().is_empty())
                .unwrap_or_else(|| MISSING_MODELS_ERROR_REASON.to_owned());
            let was_transcribing = self.state == ListeningState::Transcribing;
            self.speech_onset_ms = None;
            self.last_speech_ms = None;
            let mut actions = self.transition_to(ListeningState::Error { reason });
            actions.close_session = was_transcribing;
            actions.hide_overlay = true;
            if self.worker_running {
                self.worker_running = false;
                actions.shutdown_worker = true;
            }
            return actions;
        }

        if self.state.is_active() {
            return self.set_mode(mode);
        }

        self.enter_standby()
    }

    /// Handles turning master listening ON using [`MISSING_MODELS_ERROR_REASON`] when
    /// `models_ready` is `false`.
    pub fn start_listening(&mut self, mode: ListeningMode, models_ready: bool) -> PipelineActions {
        self.start_listening_with_reason(mode, models_ready, None)
    }

    /// Updates the listening mode live (for example, after saving Settings).
    pub fn set_mode(&mut self, mode: ListeningMode) -> PipelineActions {
        self.mode = mode;
        match self.state {
            ListeningState::Monitoring if mode == ListeningMode::AlwaysOn => {
                let mut actions = self.transition_to(ListeningState::Listening);
                if !self.worker_running {
                    self.worker_running = true;
                    actions.start_worker = true;
                }
                actions
            }
            ListeningState::Listening if mode == ListeningMode::VoiceActivated => {
                self.transition_to(ListeningState::Monitoring)
            }
            _ => PipelineActions::noop(self.state.clone()),
        }
    }

    /// Handles turning master listening OFF from any state.
    pub fn stop_listening(&mut self) -> PipelineActions {
        if self.state == ListeningState::Idle {
            return PipelineActions::noop(ListeningState::Idle);
        }

        let was_transcribing = self.state == ListeningState::Transcribing;
        let was_worker_running = self.worker_running;

        self.speech_onset_ms = None;
        self.last_speech_ms = None;
        self.worker_running = false;

        let mut actions = self.transition_to(ListeningState::Idle);
        actions.flush_session = was_transcribing;
        actions.close_session = was_transcribing;
        actions.shutdown_worker = was_worker_running;
        actions.hide_overlay = true;
        actions
    }

    /// Handles speech detection (`Silero VAD prob >= 0.5` or active speech stream) at `now_ms`.
    pub fn on_speech_detected(&mut self, now_ms: u64) -> PipelineActions {
        match self.state {
            ListeningState::Monitoring | ListeningState::Listening => {
                self.speech_onset_ms = Some(now_ms);
                self.last_speech_ms = Some(now_ms);
                let need_worker = !self.worker_running;
                self.worker_running = true;

                let mut actions = self.transition_to(ListeningState::Transcribing);
                actions.start_worker = need_worker;
                actions.replay_pre_speech = true;
                actions
            }
            ListeningState::Transcribing => {
                let monotonic = self.last_speech_ms.map_or(now_ms, |prev| prev.max(now_ms));
                self.last_speech_ms = Some(monotonic);
                PipelineActions::noop(ListeningState::Transcribing)
            }
            ListeningState::Idle | ListeningState::Error { .. } => {
                PipelineActions::noop(self.state.clone())
            }
        }
    }

    /// Advances silence and worker-idle timers at `now_ms`.
    pub fn on_tick(
        &mut self,
        now_ms: u64,
        silence_timeout_secs: u32,
        worker_idle_timeout_secs: u32,
    ) -> PipelineActions {
        let silence_ms = u64::from(silence_timeout_secs).saturating_mul(1_000);
        let idle_ms = u64::from(worker_idle_timeout_secs).saturating_mul(1_000);

        match self.state {
            ListeningState::Transcribing => {
                let Some(last_speech) = self.last_speech_ms else {
                    return PipelineActions::noop(ListeningState::Transcribing);
                };
                let elapsed = now_ms.saturating_sub(last_speech);
                if elapsed < silence_ms {
                    return PipelineActions::noop(ListeningState::Transcribing);
                }

                self.speech_onset_ms = None;
                let standby = self.standby_state();
                let mut actions = self.transition_to(standby);
                actions.flush_session = true;
                actions.close_session = true;
                actions.hide_overlay = true;

                if self.mode == ListeningMode::VoiceActivated
                    && self.worker_running
                    && elapsed >= idle_ms
                {
                    self.worker_running = false;
                    actions.shutdown_worker = true;
                }
                actions
            }
            ListeningState::Monitoring => {
                let mut actions = PipelineActions::noop(ListeningState::Monitoring);
                if self.mode == ListeningMode::VoiceActivated && self.worker_running {
                    match self.last_speech_ms {
                        Some(last_speech) if now_ms.saturating_sub(last_speech) >= idle_ms => {
                            self.worker_running = false;
                            actions.shutdown_worker = true;
                        }
                        None => {
                            self.last_speech_ms = Some(now_ms);
                        }
                        Some(_) => {}
                    }
                }
                actions
            }
            ListeningState::Idle | ListeningState::Listening | ListeningState::Error { .. } => {
                PipelineActions::noop(self.state.clone())
            }
        }
    }

    /// Transitions into [`ListeningState::Error`] with a concise English `reason`.
    pub fn on_error(&mut self, reason: impl Into<String>) -> PipelineActions {
        let was_transcribing = self.state == ListeningState::Transcribing;
        let was_worker_running = self.worker_running;

        self.speech_onset_ms = None;
        self.last_speech_ms = None;
        self.worker_running = false;

        let mut actions = self.transition_to(ListeningState::Error {
            reason: reason.into(),
        });
        actions.close_session = was_transcribing;
        actions.shutdown_worker = was_worker_running;
        actions.hide_overlay = true;
        actions
    }

    /// Recovers from [`ListeningState::Error`] back into the standby state for `mode`.
    pub fn on_recovered(&mut self, mode: ListeningMode) -> PipelineActions {
        self.mode = mode;
        if !matches!(self.state, ListeningState::Error { .. }) {
            return PipelineActions::noop(self.state.clone());
        }

        self.enter_standby()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_auto_listen_full_lifecycle_and_worker_idle_vram_release() {
        let mut sm = ListeningStateMachine::new(ListeningMode::VoiceActivated);
        assert_eq!(sm.state(), &ListeningState::Idle);

        // Idle -> Monitoring (no worker start yet).
        let start = sm.start_listening(ListeningMode::VoiceActivated, true);
        assert!(start.state_changed);
        assert_eq!(start.new_state, ListeningState::Monitoring);
        assert!(!start.start_worker);
        assert!(!sm.is_worker_expected_running());

        // Monitoring -> Transcribing on VAD speech onset.
        let onset = sm.on_speech_detected(1_000);
        assert!(onset.state_changed);
        assert_eq!(onset.new_state, ListeningState::Transcribing);
        assert!(onset.start_worker);
        assert!(onset.replay_pre_speech);
        assert_eq!(sm.speech_onset_ms(), Some(1_000));
        assert_eq!(sm.last_speech_ms(), Some(1_000));

        // Continued speech refreshes last_speech_ms without re-starting worker.
        let ongoing = sm.on_speech_detected(5_000);
        assert!(!ongoing.state_changed);
        assert!(!ongoing.start_worker);
        assert!(!ongoing.replay_pre_speech);
        assert_eq!(sm.speech_onset_ms(), Some(1_000));
        assert_eq!(sm.last_speech_ms(), Some(5_000));

        // Before 30 s silence: stay Transcribing.
        let before_silence = sm.on_tick(34_999, 30, 60);
        assert!(!before_silence.state_changed);
        assert!(!before_silence.close_session);
        assert!(!before_silence.shutdown_worker);

        // At 30 s silence: Transcribing -> Monitoring, close session + hide overlay, worker still warm.
        let at_silence = sm.on_tick(35_000, 30, 60);
        assert!(at_silence.state_changed);
        assert_eq!(at_silence.new_state, ListeningState::Monitoring);
        assert!(at_silence.flush_session);
        assert!(at_silence.close_session);
        assert!(at_silence.hide_overlay);
        assert!(!at_silence.shutdown_worker);
        assert!(sm.is_worker_expected_running());

        // At 59.999 s after last speech: worker still warm.
        let before_idle = sm.on_tick(64_999, 30, 60);
        assert!(!before_idle.shutdown_worker);

        // At 60 s after last speech: release VRAM by shutting down worker.
        let at_idle = sm.on_tick(65_000, 30, 60);
        assert!(!at_idle.state_changed);
        assert!(at_idle.shutdown_worker);
        assert!(!sm.is_worker_expected_running());

        // Subsequent ticks do not re-emit shutdown_worker.
        let after_idle = sm.on_tick(90_000, 30, 60);
        assert!(!after_idle.shutdown_worker);

        // Monitoring -> Idle on Master Off.
        let stop = sm.stop_listening();
        assert!(stop.state_changed);
        assert_eq!(stop.new_state, ListeningState::Idle);
        assert!(!stop.flush_session);
        assert!(!stop.close_session);
        assert!(!stop.shutdown_worker);
        assert!(stop.hide_overlay);
    }

    #[test]
    fn covers_always_on_mode_keeping_worker_warm_until_stop() {
        let mut sm = ListeningStateMachine::new(ListeningMode::AlwaysOn);

        // Idle -> Listening starts worker immediately.
        let start = sm.start_listening(ListeningMode::AlwaysOn, true);
        assert!(start.state_changed);
        assert_eq!(start.new_state, ListeningState::Listening);
        assert!(start.start_worker);
        assert!(sm.is_worker_expected_running());

        // Listening -> Transcribing on speech without spawning a second worker.
        let onset = sm.on_speech_detected(2_000);
        assert!(onset.state_changed);
        assert_eq!(onset.new_state, ListeningState::Transcribing);
        assert!(!onset.start_worker);
        assert!(onset.replay_pre_speech);

        // At 30 s silence: Transcribing -> Listening, closes session, keeps worker warm.
        let silence = sm.on_tick(32_000, 30, 60);
        assert!(silence.state_changed);
        assert_eq!(silence.new_state, ListeningState::Listening);
        assert!(silence.flush_session);
        assert!(silence.close_session);
        assert!(silence.hide_overlay);
        assert!(!silence.shutdown_worker);
        assert!(sm.is_worker_expected_running());

        // Even well past worker_idle_timeout_secs, Always-on keeps the worker warm.
        let long_idle = sm.on_tick(500_000, 30, 60);
        assert!(!long_idle.shutdown_worker);
        assert!(sm.is_worker_expected_running());

        // Listening -> Idle shuts down the worker cleanly.
        let stop = sm.stop_listening();
        assert!(stop.state_changed);
        assert_eq!(stop.new_state, ListeningState::Idle);
        assert!(stop.shutdown_worker);
        assert!(!sm.is_worker_expected_running());
    }

    #[test]
    fn covers_transcribing_stop_and_error_recovery_transitions() {
        let mut sm = ListeningStateMachine::new(ListeningMode::VoiceActivated);

        // Idle -> Error when required models are missing.
        let missing = sm.start_listening(ListeningMode::VoiceActivated, false);
        assert!(missing.state_changed);
        assert!(matches!(missing.new_state, ListeningState::Error { .. }));
        assert_eq!(sm.state().tray_state(), TrayState::Error);
        assert!(!missing.start_worker);

        // Speech ignored while in Error state.
        let ignored = sm.on_speech_detected(1_000);
        assert!(!ignored.state_changed);
        assert!(!ignored.start_worker);

        // Error -> Monitoring when recovered in Auto-listen.
        let rec_auto = sm.on_recovered(ListeningMode::VoiceActivated);
        assert!(rec_auto.state_changed);
        assert_eq!(rec_auto.new_state, ListeningState::Monitoring);
        assert!(!rec_auto.start_worker);

        // Enter Transcribing then Master Off directly -> flushes, closes session, shuts down worker.
        let _ = sm.on_speech_detected(1_000);
        let stop_from_transcribing = sm.stop_listening();
        assert!(stop_from_transcribing.state_changed);
        assert_eq!(stop_from_transcribing.new_state, ListeningState::Idle);
        assert!(stop_from_transcribing.flush_session);
        assert!(stop_from_transcribing.close_session);
        assert!(stop_from_transcribing.shutdown_worker);
        assert!(stop_from_transcribing.hide_overlay);

        // Explicit on_error -> Error, then Error -> Listening in Always-on, then Error -> Idle.
        let err = sm.on_error("WASAPI init failed");
        assert!(err.state_changed);
        assert_eq!(
            err.new_state,
            ListeningState::Error {
                reason: "WASAPI init failed".to_owned(),
            }
        );

        let rec_always = sm.on_recovered(ListeningMode::AlwaysOn);
        assert!(rec_always.state_changed);
        assert_eq!(rec_always.new_state, ListeningState::Listening);
        assert!(rec_always.start_worker);

        let err2 = sm.on_error("Fatal driver failure");
        assert!(err2.shutdown_worker);
        let stop_from_err = sm.stop_listening();
        assert!(stop_from_err.state_changed);
        assert_eq!(stop_from_err.new_state, ListeningState::Idle);
    }

    #[test]
    fn releases_worker_on_session_close_when_idle_timeout_is_shorter_than_silence_timeout() {
        let mut sm = ListeningStateMachine::new(ListeningMode::VoiceActivated);
        let _ = sm.start_listening(ListeningMode::VoiceActivated, true);
        let _ = sm.on_speech_detected(1_000);

        // Worker is not shut down mid-session while Transcribing (at 20 s < 30 s silence).
        let mid = sm.on_tick(21_000, 30, 15);
        assert!(!mid.shutdown_worker);
        assert!(!mid.close_session);

        // Once 30 s silence closes the session, elapsed (30 s) >= idle (15 s) shuts worker down too.
        let close = sm.on_tick(31_000, 30, 15);
        assert!(close.close_session);
        assert!(close.shutdown_worker);
        assert_eq!(close.new_state, ListeningState::Monitoring);
    }

    #[test]
    fn start_listening_while_transcribing_does_not_orphan_active_session() {
        let mut sm = ListeningStateMachine::new(ListeningMode::VoiceActivated);
        assert!(!sm.state().is_active());
        let _ = sm.start_listening(ListeningMode::VoiceActivated, true);
        assert!(sm.state().is_active());
        let _ = sm.on_speech_detected(1_000);
        assert_eq!(sm.state(), &ListeningState::Transcribing);
        assert!(sm.state().is_active());

        // Calling start_listening again while Transcribing must preserve Transcribing state.
        let repeat = sm.start_listening(ListeningMode::VoiceActivated, true);
        assert!(!repeat.state_changed);
        assert_eq!(repeat.new_state, ListeningState::Transcribing);
        assert_eq!(sm.state(), &ListeningState::Transcribing);
        assert!(!repeat.hide_overlay);
        assert!(!repeat.close_session);
    }

    #[test]
    fn start_listening_with_reason_records_explicit_reason_and_falls_back_when_blank() {
        let mut sm = ListeningStateMachine::new(ListeningMode::VoiceActivated);

        let custom = sm.start_listening_with_reason(
            ListeningMode::VoiceActivated,
            false,
            Some("Missing required model: Streaming English.".to_owned()),
        );
        assert!(custom.state_changed);
        assert_eq!(
            custom.new_state,
            ListeningState::Error {
                reason: "Missing required model: Streaming English.".to_owned(),
            }
        );

        let fallback =
            sm.start_listening_with_reason(ListeningMode::AlwaysOn, false, Some("   ".to_owned()));
        assert!(fallback.state_changed);
        assert_eq!(
            fallback.new_state,
            ListeningState::Error {
                reason: MISSING_MODELS_ERROR_REASON.to_owned(),
            }
        );
    }
}
