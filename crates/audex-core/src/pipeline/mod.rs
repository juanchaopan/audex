//! Listening state machine, 1.5 s pre-speech PCM ring buffer, and end-to-end
//! session coordination across decoupled core port traits.

mod coordinator;
mod ring_buffer;
mod state_machine;

pub use coordinator::{
    FALLBACK_TRANSCRIPTS_SUBDIR, PipelineError, SessionCoordinator, SessionPaths,
    VAD_SPEECH_THRESHOLD, active_model_display_name, format_tray_tooltip,
};
pub use ring_buffer::{PRE_SPEECH_MAX_SAMPLES_PER_SOURCE, PreSpeechRingBuffer, SAMPLE_RATE_16K_HZ};
pub use state_machine::{
    ListeningState, ListeningStateMachine, MISSING_MODELS_ERROR_REASON, PipelineActions,
};
