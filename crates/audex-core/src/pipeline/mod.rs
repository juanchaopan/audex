//! Listening state machine, 1.5 s pre-speech PCM ring buffer, model-agnostic
//! hallucination suppression, and end-to-end session coordination across
//! decoupled core port traits.

mod auto_start;
mod coordinator;
pub mod hallucination;
mod ring_buffer;
mod state_machine;

pub use auto_start::{AUTO_START_LISTENING_NOTE, AutoStartPolicy, append_auto_start_note};

pub use coordinator::{
    FALLBACK_TRANSCRIPTS_SUBDIR, MAX_GPU_FALLBACK_BODY_CHARS, PipelineError, SessionCoordinator,
    SessionPaths, VAD_ONSET_CONSECUTIVE_FRAMES, VAD_ONSET_PROB_THRESHOLD, VAD_SPEECH_THRESHOLD,
    VAD_SUSTAIN_PROB_THRESHOLD, active_model_display_name,
    format_concise_gpu_fallback_notification, format_tray_tooltip,
    format_tray_tooltip_downloading_vad, is_ort_cpp_diagnostic_noise, strip_onnxruntime_error_tags,
};
pub use hallucination::{
    is_degenerate_repetition_loop, is_non_speech_or_degenerate_repetition,
    is_standalone_non_speech_artifact,
};
pub use ring_buffer::{
    BufferedAudioFrame, PRE_SPEECH_MAX_SAMPLES_PER_SOURCE, PreSpeechRingBuffer, SAMPLE_RATE_16K_HZ,
};
pub use state_machine::{
    ListeningState, ListeningStateMachine, MISSING_MODELS_ERROR_REASON, PipelineActions,
};
