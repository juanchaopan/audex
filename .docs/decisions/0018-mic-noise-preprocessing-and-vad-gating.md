# ADR 0018: Automatic Microphone High-Pass and Stationary Spectral Noise Preprocessing

## Context

In `v0.5.0`, `DualAecProcessor` in `audex-audio` bypasses WebRTC AEC3 (and its internal high-pass filter) whenever `System` playback has been silent (`< -60 dBFS`) for more than `1.0 s` so idle CPU stays within `<= 2%`. During quiet or mic-only operation, raw microphone audio therefore reaches CPU Silero VAD and `--inference-worker` unfiltered, allowing continuous low-frequency fan rumble, mains hum, and steady broadband fan hiss to raise microphone energy, falsely sustain utterances, and trigger repetitive ASR hallucinations across models.

## Options Compared

1. **Always-on pure-Rust `~85 Hz` 2nd-order Butterworth high-pass filter + lightweight stationary spectral noise floor suppressor reusing workspace `rustfft` in `audex-audio`**:
   - Reuses the existing pinned `rustfft` crate already present in `Cargo.toml` and `Cargo.lock` (MIT OR Apache-2.0, zero new external crates).
   - Runs unconditionally on `Mic` frames after AEC3 (whether `System` playback is active or idle-bypassed) at `< 0.2%` CPU on a single core (`512`-sample / `32 ms` frames).
   - Removes DC offset, 50/60 Hz hum, and sub-speech fan rumble while smoothly estimating and gently attenuating stationary broadband fan hiss without distorting human speech harmonics or clipping voice onset.
   - Leaves `System` loopback frames completely untouched and adds zero UI settings or config schema migrations.
2. **Pure-Rust `~85 Hz` high-pass filter + time-domain adaptive noise gate only (no FFT)**:
   - Zero dependency wiring in `audex-audio/Cargo.toml`, but cannot separate broadband stationary fan hiss from speech frequencies during active utterances.
3. **Keep WebRTC `aec3` `LinearPipeline` always active with `enable_noise_suppression(true)`**:
   - Reuses WebRTC's built-in noise suppressor, but requires running full `10 ms` echo-cancellation frames even when `System` playback is silent, increasing standby CPU usage against the `<= 2%` idle budget.

## Decision

Add an unconditional pure-Rust microphone preprocessor in `audex-audio` combining a `~85 Hz` 2nd-order Butterworth high-pass filter with a lightweight stationary spectral noise floor suppressor using workspace `rustfft`, applied to `Mic` frames ahead of Silero VAD and `--inference-worker` IPC while keeping `DualAecProcessor` idle-bypass active for silent `System` playback.

## Reasons

- Suppresses both low-frequency fan rumble and stationary broadband fan hiss across all ASR profiles without adding any new third-party dependency or UI configuration knob.
- Preserves the `<= 2%` idle CPU and `0 MB` idle VRAM budgets because AEC3 still bypasses when `System` is silent and the `512`-sample spectral suppressor takes negligible CPU.
- Maintains strict Cargo workspace layering (`audex-core` remains pure domain logic with `#![deny(unsafe_code)]`; `audex-audio` remains an independent adapter depending only on `audex-core` plus pure-Rust DSP crates).

## Costs

- Wires the existing workspace `rustfft` dependency into `crates/audex-audio/Cargo.toml` during scaffold.
- Adds a small pure-Rust DSP module (`MicNoiseFilter`) and its unit/regression tests in `audex-audio`.

## When to Revisit

- If a future standalone, ultra-low-CPU (`< 0.5%` standby) neural speech-enhancement model is evaluated via a spike and shown to outperform lightweight stationary spectral suppression without exceeding the `<= 150 MB` RAM / `<= 2%` idle CPU / `0 MB` idle VRAM budgets.

Last changed: #29 (2026-12-20)
