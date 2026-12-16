# ADR 0016: Pure-Rust WebRTC AEC3 Echo Suppression in `audex-audio` and Dual-Channel Neutral Speaker Attribution

## Context

Issue `#20` addresses three interconnected real-world transcription issues on Windows desktops with loudspeakers or multiple local speakers:

1. **Speaker-to-microphone acoustic bleed**: System playback audio (videos, meetings, remote voices played through speakers) leaks acoustically into the microphone, causing duplicate or misattributed microphone transcriptions.
2. **Dual-channel partial flicker**: `SessionCoordinator` tracked only a single `active_partial` slot, causing concurrent partial updates from microphone and system playback to overwrite each other and flicker speaker pills in the overlay.
3. **Hardcoded `"Me"` speaker assumption**: Microphone audio was unconditionally labeled `"Me"` even when multiple people speak near a laptop/room microphone or an unidentified speaker talks, while local CPU speaker diarization (`pyannote-segmentation-3-0` + `3dspeaker_eres2net_base`) ran only on system playback.

Any echo suppression approach must coexist cleanly with Windows shared-mode microphone sharing (per `#16`), preserve genuine double-talk, stay within `<= 2%` idle CPU and `0 MB` idle VRAM, and remain 100% deterministic in headless Windows CI integration tests.

## Options Compared

### Acoustic Echo / Bleed Suppression Algorithm & Library

1. **Pure-Rust WebRTC AEC3 (`aec3` crate, MIT OR BSD-3-Clause) inside `audex-audio`**:
   - Full WebRTC AEC3 adaptive frequency-domain echo canceller with automatic acoustic delay estimation, linear + non-linear residual echo suppression, and double-talk preservation.
   - Tiny dependency graph (`rustfft` already in workspace, `num-complex`, `log`), zero C++ FFI, ~0.1–0.3% CPU at 16 kHz mono, `0 MB` VRAM, 100% deterministic in headless CI, zero impact on WASAPI shared-mode microphone coexistence.
2. **Pure-Rust WebRTC AEC3 (`sonora-aec3` / `sonora` crate, BSD-3-Clause) inside `audex-audio`**:
   - Same WebRTC AEC3 design with SSE2/AVX2 SIMD, `0 MB` VRAM, deterministic in headless CI, and shared-mode compatible. Pulls in the multi-crate `sonora-*` family.
3. **Custom pure-Rust FDAF/NLMS echo canceller (zero new crates)**:
   - No new external dependencies, but lacks WebRTC AEC3's proven acoustic delay estimator, double-talk detector, and residual echo suppressor, creating higher risk of echo leakage or double-talk clipping across diverse rooms and speakers.
4. **Windows OS Audio Engine AEC APO (`IAudioEffectsManager` / `AudioCategory_Communications`)**:
   - Zero third-party crates, but OEM driver-dependent (frequently absent on USB microphones, Bluetooth devices, and desktop speakers), untestable on headless GitHub Actions runners, and `AudioCategory_Communications` can trigger OS audio ducking or interfere with concurrent voice input apps.

### Pipeline Placement for Echo Cancellation

1. **Inside `audex-audio` before emitting `DualAudioFrame`s**:
   - Aligns 16 kHz mono system playback (`System`, render reference) and microphone (`Mic`, capture) frames prior to Silero VAD and `--inference-worker` IPC.
   - Prevents acoustic speaker bleed from falsely triggering `Mic` Silero VAD in `Auto-listen` mode, avoids waking the inference worker needlessly, keeps `audex-core` free of DSP crates, and bypasses cleanly when system playback is idle.
2. **Inside `audex-inference` worker only**:
   - Leaves `audex-audio` untouched, but speaker bleed would still falsely trigger parent-process `Mic` Silero VAD and pollute the pre-speech ring buffer.

### Local Configuration Schema Compatibility

1. **Keep `config.toml` at `V2` without a `V3` migration**:
   - Keep AEC3 always enabled inside `audex-audio` and reuse the existing persisted `enable_remote_diarization` TOML key (relabeled in Settings UI for dual-channel multi-speaker diarization) so existing `V2` configurations upgrade seamlessly with zero schema churn.
2. **Add a `V2 -> V3` config migration**:
   - Rename `enable_remote_diarization` and add an explicit `enable_echo_cancellation` toggle in `config.toml`, adding migration and UI surface area for an always-wanted acoustic hygiene feature.

## Decision

- Add **`aec3` (`MIT OR BSD-3-Clause`)** to `audex-audio` to perform real-time 16 kHz mono WebRTC AEC3 speaker-to-microphone acoustic echo and bleed suppression.
- Run AEC3 **inside `audex-audio`** on aligned 16 kHz mono `System` (render reference) and `Mic` (capture) frames before emitting `DualAudioFrame`s into `audex-core`, passing microphone frames straight through when system playback is idle.
- Extend `audex-inference`'s existing CPU speaker diarization (`pyannote-segmentation-3-0` + `3dspeaker_eres2net_base`) to **both** microphone and system playback channels using neutral speaker labels, with neutral channel fallback labels when diarization is disabled or uninstalled (removing hardcoded `"Me"`).
- Track live partial utterances independently per channel in `audex-core::pipeline::SessionCoordinator`.
- **Keep `config.toml` at `V2`** (no `V3` migration), keeping AEC3 always-on and preserving the persisted `enable_remote_diarization` TOML field for backward compatibility.

## Reasons

- `aec3` provides proven WebRTC AEC3 echo delay estimation, residual suppression, and double-talk handling with permissive licensing (`MIT OR BSD-3-Clause`, already allowed by `deny.toml`) and minimal dependencies reusing the workspace's existing `rustfft`.
- Running AEC3 inside `audex-audio` protects both CPU Silero VAD and downstream ASR/diarization while keeping `audex-core` pure (`#![deny(unsafe_code)]`) and preserving `#16` shared-mode WASAPI coexistence.
- Keeping `config.toml` at `V2` avoids unnecessary schema migration churn for existing users while cleanly supporting dual-channel diarization and automatic echo suppression.

## Costs

- Adds one permissive pure-Rust runtime dependency (`aec3`) and its minimal transitive dependencies (`num-complex`, `log`) to `audex-audio`, covered by `cargo-deny` and Renovate (`fix(deps)`).
- Adds ~0.1–0.3% active CPU overhead on the 16 kHz microphone path while system playback is active (0% when system playback is idle; `0 MB` VRAM).

## When to Revisit

- If users later request a manual Settings toggle to disable AEC3 (for example, when recording acoustic instruments alongside backing tracks) or a separate per-channel diarization toggle, add a `V2 -> V3` config migration in `audex-core/src/migrations/`.
- If SIMD-accelerated AEC3 throughput ever becomes measurable on ultra-low-power devices, evaluate switching from `aec3` to `sonora-aec3`.

Last changed: #20 (2026-12-15)
