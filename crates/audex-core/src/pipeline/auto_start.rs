//! Per-run in-memory policy governing startup auto-listening, post-install
//! model-ready auto-start, and explicit manual-pause protection.

/// Sentence appended to model download or offline import completion notifications
/// when completing the operation automatically starts listening.
pub const AUTO_START_LISTENING_NOTE: &str = "Listening started automatically.";

/// Pure per-run in-memory policy tracking manual pause and pending model-ready
/// auto-start as defined in `.docs/design/rules.md` Sections 1 & 5.
///
/// Every application run starts with `manually_paused = false` and
/// `waiting_for_models = false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AutoStartPolicy {
    manually_paused: bool,
    waiting_for_models: bool,
}

impl AutoStartPolicy {
    /// Creates a fresh per-run policy with both flags cleared.
    pub const fn new() -> Self {
        Self {
            manually_paused: false,
            waiting_for_models: false,
        }
    }

    /// Returns `true` if the user explicitly paused listening via `Stop Listening`
    /// during this application run.
    pub const fn is_manually_paused(&self) -> bool {
        self.manually_paused
    }

    /// Returns `true` if Audex is waiting for required local models to become ready
    /// so it can automatically start listening.
    pub const fn is_waiting_for_models(&self) -> bool {
        self.waiting_for_models
    }

    /// Records that active listening started successfully (`Monitoring` or `Listening`).
    ///
    /// Clears both `manually_paused` and `waiting_for_models`.
    pub fn on_listening_started(&mut self) {
        self.manually_paused = false;
        self.waiting_for_models = false;
    }

    /// Records an explicit user click on `Stop Listening` in the tray menu.
    ///
    /// Sets `manually_paused = true` and clears `waiting_for_models = false` so
    /// background model downloads, offline imports, mode switches, or `Set Active`
    /// changes never re-enable listening automatically during this run.
    pub fn on_manual_stop(&mut self) {
        self.manually_paused = true;
        self.waiting_for_models = false;
    }

    /// Records an explicit user click on `Start Listening` in the tray menu.
    ///
    /// Clears `manually_paused = false` before evaluating readiness and opening capture.
    pub fn on_manual_start_attempt(&mut self) {
        self.manually_paused = false;
    }

    /// Records that listening could not start or had to stop because required local
    /// models are missing (for example on launch, after deleting an active/required
    /// model, after rebuilding the model cache, or after switching to a mode/profile
    /// with missing files).
    ///
    /// Arms `waiting_for_models = true` only when the user has not manually paused;
    /// never overrides an existing `manually_paused = true`.
    pub fn on_missing_models_blocked(&mut self) {
        if !self.manually_paused {
            self.waiting_for_models = true;
        }
    }

    /// Records a non-model initialization or runtime failure (such as WASAPI audio
    /// hardware unavailability or Silero VAD runtime load failure).
    ///
    /// Clears `waiting_for_models = false` so unrelated model downloads do not
    /// re-trigger hardware or runtime errors.
    pub fn on_non_model_error(&mut self) {
        self.waiting_for_models = false;
    }

    /// Returns `true` when all required models becoming ready should automatically
    /// start listening.
    ///
    /// Auto-start triggers only when listening is not already active, the user has
    /// not manually paused, and the policy is armed waiting for required models.
    pub const fn should_auto_start_when_models_ready(&self, is_currently_active: bool) -> bool {
        !is_currently_active && !self.manually_paused && self.waiting_for_models
    }
}

/// Appends [`AUTO_START_LISTENING_NOTE`] to a notification `body` when `started`
/// is `true`, avoiding double spaces when `body` is empty or ends with whitespace.
///
/// When `started` is `false`, returns `body` unchanged.
pub fn append_auto_start_note(body: &str, started: bool) -> String {
    if !started {
        return body.to_owned();
    }

    let trimmed = body.trim_end();
    if trimmed.is_empty() {
        AUTO_START_LISTENING_NOTE.to_owned()
    } else {
        format!("{trimmed} {AUTO_START_LISTENING_NOTE}")
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[derive(Debug, Clone, Copy)]
    enum PolicyEvent {
        ListeningStarted,
        ManualStop,
        ManualStartAttempt,
        MissingModelsBlocked,
        NonModelError,
    }

    fn policy_event_strategy() -> impl Strategy<Value = PolicyEvent> {
        prop_oneof![
            Just(PolicyEvent::ListeningStarted),
            Just(PolicyEvent::ManualStop),
            Just(PolicyEvent::ManualStartAttempt),
            Just(PolicyEvent::MissingModelsBlocked),
            Just(PolicyEvent::NonModelError),
        ]
    }

    #[test]
    fn startup_with_ready_models_leaves_flags_clear_and_disables_auto_start() {
        let mut policy = AutoStartPolicy::new();
        assert_eq!(policy, AutoStartPolicy::default());
        assert!(!policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));
        assert!(!policy.should_auto_start_when_models_ready(true));

        policy.on_listening_started();
        assert!(!policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));
        assert!(!policy.should_auto_start_when_models_ready(true));
    }

    #[test]
    fn startup_with_missing_models_arms_waiting_for_models() {
        let mut policy = AutoStartPolicy::new();
        policy.on_missing_models_blocked();

        assert!(!policy.is_manually_paused());
        assert!(policy.is_waiting_for_models());
        assert!(policy.should_auto_start_when_models_ready(false));
        assert!(!policy.should_auto_start_when_models_ready(true));

        // Completing auto-start disarms waiting_for_models.
        policy.on_listening_started();
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));
    }

    #[test]
    fn manual_stop_blocks_auto_start_even_when_models_are_missing() {
        let mut policy = AutoStartPolicy::new();
        policy.on_missing_models_blocked();
        assert!(policy.is_waiting_for_models());

        policy.on_manual_stop();
        assert!(policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));
        assert!(!policy.should_auto_start_when_models_ready(true));

        // Subsequent missing-model events while manually paused must not arm waiting
        // or clear manual pause.
        policy.on_missing_models_blocked();
        assert!(policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));
    }

    #[test]
    fn manual_start_attempt_clears_pause_and_allows_rearming_if_models_missing() {
        let mut policy = AutoStartPolicy::new();
        policy.on_manual_stop();
        assert!(policy.is_manually_paused());

        policy.on_manual_start_attempt();
        assert!(!policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());

        // If required models are still missing, blocking arms waiting_for_models again.
        policy.on_missing_models_blocked();
        assert!(!policy.is_manually_paused());
        assert!(policy.is_waiting_for_models());
        assert!(policy.should_auto_start_when_models_ready(false));
    }

    #[test]
    fn non_manual_stop_due_to_missing_models_arms_waiting_without_pausing() {
        let mut policy = AutoStartPolicy::new();
        policy.on_listening_started();
        assert!(!policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());

        // Deleting an active/required model, rebuilding cache, or switching to a mode/profile
        // with missing files stops capture without setting manual pause.
        policy.on_missing_models_blocked();
        assert!(!policy.is_manually_paused());
        assert!(policy.is_waiting_for_models());
        assert!(policy.should_auto_start_when_models_ready(false));
    }

    #[test]
    fn non_model_error_clears_waiting_for_models_without_retriggering() {
        let mut policy = AutoStartPolicy::new();
        policy.on_missing_models_blocked();
        assert!(policy.is_waiting_for_models());

        policy.on_non_model_error();
        assert!(!policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
        assert!(!policy.should_auto_start_when_models_ready(false));

        // Non-model error while manually paused preserves manual pause.
        policy.on_manual_stop();
        policy.on_non_model_error();
        assert!(policy.is_manually_paused());
        assert!(!policy.is_waiting_for_models());
    }

    #[test]
    fn append_auto_start_note_formats_cleanly() {
        assert_eq!(
            append_auto_start_note("Downloaded Silero VAD v6.3.", false),
            "Downloaded Silero VAD v6.3."
        );
        assert_eq!(
            append_auto_start_note("Downloaded Silero VAD v6.3.", true),
            "Downloaded Silero VAD v6.3. Listening started automatically."
        );
        assert_eq!(
            append_auto_start_note("", true),
            "Listening started automatically."
        );
        assert_eq!(
            append_auto_start_note("   ", true),
            "Listening started automatically."
        );
        assert_eq!(
            append_auto_start_note("Imported 2 model(s).   ", true),
            "Imported 2 model(s). Listening started automatically."
        );
        assert_eq!(
            append_auto_start_note("Imported 2 model(s).\n", true),
            "Imported 2 model(s). Listening started automatically."
        );
    }

    proptest! {
        #[test]
        fn invariants_hold_across_arbitrary_event_sequences(
            events in prop::collection::vec(policy_event_strategy(), 0..64)
        ) {
            let mut policy = AutoStartPolicy::new();

            for event in events {
                match event {
                    PolicyEvent::ListeningStarted => policy.on_listening_started(),
                    PolicyEvent::ManualStop => policy.on_manual_stop(),
                    PolicyEvent::ManualStartAttempt => policy.on_manual_start_attempt(),
                    PolicyEvent::MissingModelsBlocked => policy.on_missing_models_blocked(),
                    PolicyEvent::NonModelError => policy.on_non_model_error(),
                }

                // Invariant 1: Manual pause always suppresses waiting_for_models and auto-start.
                if policy.is_manually_paused() {
                    prop_assert!(!policy.is_waiting_for_models());
                    prop_assert!(!policy.should_auto_start_when_models_ready(false));
                    prop_assert!(!policy.should_auto_start_when_models_ready(true));
                }

                // Invariant 2: Active listening never triggers auto-start.
                prop_assert!(!policy.should_auto_start_when_models_ready(true));

                // Invariant 3: Exact predicate when inactive.
                prop_assert_eq!(
                    policy.should_auto_start_when_models_ready(false),
                    !policy.is_manually_paused() && policy.is_waiting_for_models()
                );
            }
        }
    }
}
