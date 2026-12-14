# Audex — Behavioral Rules, Concurrency, Errors, and Animations

## 1. Listening & Auto-Listen State Machine

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Monitoring: Master On (Auto-listen)
    Idle --> Listening: Master On (Always-on)
    Idle --> Error: Required model missing or audio init failed
    Monitoring --> Transcribing: CPU Silero VAD speech onset (<= 300 ms)
    Listening --> Transcribing: Speech detected / active stream
    Transcribing --> Monitoring: Silence >= session_silence_timeout_secs (Auto-listen)
    Transcribing --> Listening: Silence >= session_silence_timeout_secs (Always-on)
    Monitoring --> Idle: Master Off
    Listening --> Idle: Master Off
    Transcribing --> Idle: Master Off (flush final utterance)
    Error --> Idle: Master Off
    Error --> Monitoring: Issue resolved / Retry (Auto-listen)
    Error --> Listening: Issue resolved / Retry (Always-on)
```

### Pre-Speech Buffering & Idle VRAM Release

- **Pre-speech ring buffer**: While in `Monitoring`, the parent retains the latest `1.5 s` of 16 kHz PCM in RAM (zero disk writes) for both `Me` and `Remote`. Upon Silero VAD speech onset (`prob >= 0.5`), the parent spawns `audex.exe --inference-worker` and replays the buffered `1.5 s` audio first so opening words during worker cold start are never lost.
- **Session end**: When continuous silence across both sources reaches `session_silence_timeout_secs` (default `30 s`), the session closes cleanly, the floating subtitle overlay auto-hides, and a tray notification confirms the saved transcript filename.
- **Worker idle VRAM release**: In `Auto-listen` mode, if no new speech arrives within `worker_idle_timeout_secs` (default `60 s`) after the last speech activity, the parent sends `Shutdown` to `--inference-worker` and waits for process exit, releasing GPU VRAM to `0 MB`. In `Always-on` mode, the worker stays running until listening is turned off.

## 2. Crash-Safe Per-Sentence Transcript Saving

- When an active session emits its **first finalized utterance**, `audex-core` generates `<summary>` immediately using the pure-Rust extractive keyphrase summarizer, resolves collisions (`" (2)"`, `" (3)"`), creates `YYYYMMDDHHMM <summary>.txt` directly (no intermediate filename), writes the metadata header and first `[HH:MM] Speaker: text` line, and flushes to disk.
- Every subsequent finalized utterance is appended and flushed (`sync_data`) immediately at sentence granularity so a system crash or power loss during a continuous meeting loses at most the unfinished partial phrase.
- Turning listening off or exiting Audex sends `FlushSession`, persists any final utterance, and exits the worker cleanly.

## 3. Pure-Rust Extractive Filename Summarizer

- Strips `[HH:MM]` timestamps and speaker labels (`Me:`, `Remote:`, `Remote N:`, `[Overlap]`).
- Tokenizes Unicode Latin/alphanumeric words and CJK character bigrams; filters English and Chinese stopwords.
- Scores unigrams and bigrams by positional boost, term frequency, and token length; selects top non-overlapping keyphrases up to `48` characters.
- Sanitizes through `sanitize_filename_segment` (forbidding path separators, control chars, `<>:"/\|?*`, `..`, trailing dots/spaces, and Windows reserved device names) with `"Transcript"` fallback when no meaningful tokens remain.

## 4. Per-Profile EP Routing & Remote Multi-Speaker Rules

- **Execution provider routing**:
  - Silero VAD v6.3: always CPU (`intra_threads = 1`, `inter_threads = 1`, spinning disabled).
  - Dynamic INT8 ASR profiles (`Zipformer`, `Moonshine`, `SenseVoice`, `Whisper int8`) and `pyannote`/`3dspeaker`: always `CPUExecutionProvider` (`0 MB` VRAM).
  - `Parakeet-TDT 0.6B v3 int8`: `CPUExecutionProvider` in `Auto` mode; honors explicit user override (`CUDA` / `DirectML`) with automatic CPU fallback on error.
  - `Conv-TasNet` (FP32): `DirectML` (or opt-in `CUDA` if selected and available), falling back to `CPU`.
  - `Whisper Base FP32`: opt-in `CUDA` when compatible user DLLs exist, falling back to `CPU` (never routed to DirectML because `WhisperBeamSearch` fails on DirectML).
- **Two-stage remote diarization & overlap handling**:
  - `Me` (microphone) and `Remote` (system playback) are always separated at the WASAPI capture level.
  - When `enable_remote_diarization` is on and `remote-diarization-pack` is installed, remote audio runs through CPU `pyannote-segmentation-3-0` + `3dspeaker_eres2net_base` to assign session-local speaker IDs (`Remote 1`, `Remote 2`, …) and detect overlap windows.
  - When `enable_overlap_separation` is on, `overlap-convtasnet` is installed, and `pyannote` detects a 2-speaker overlap window, that window is separated into two streams via `Conv-TasNet` (4 s chunks) and transcribed independently, tagged with `[Overlap]`.
  - If `overlap-convtasnet` is not installed or >2 remote speakers overlap simultaneously, Audex degrades cleanly to single-stream ASR annotated with `[Overlap]`.

## 5. Concurrent Changes, Settings Models Rules & Single-Instance Rules

- **Duplicate app launch**: Startup acquires a per-user Windows named mutex (`Local\AudexSingleInstance`). A second launch signals the existing instance to bring its Settings window to the foreground and exits immediately without opening duplicate audio streams.
- **Settings window icon**: The native `Audex Settings` window sets both `ICON_BIG` and `ICON_SMALL` to the Audex `"A"` icon so the title bar, taskbar button, and Alt+Tab switcher match the system tray branding.
- **`Settings -> Models` status & `Set Active` rules**:
  - The active ASR profile always displays both its active marker and its real install state: `[Active · Installed]`, `[Active · Not installed]`, `[Active · Downloading (N%)]`, or `[Active · Error: ...]`.
  - Installed non-ASR entries (`Silero VAD v6.3`, `Remote Speaker Diarization`, `2-Speaker Overlap Separation`) display `[Installed · Auto-used]` when installed (and normal `Not installed` / `Downloading (N%)` / `Error: ...` otherwise) so users immediately understand they are automatically used once installed and do not need `Set Active`.
  - `Set Active` is enabled ONLY when the selected row is an **installed ASR profile** that is **not already active** and **not currently downloading**.
  - Clicking `Set Active` immediately persists `active_model_profile` into `config.toml` and applies the live model switch without requiring a click on `Save`. If the user has unsaved draft edits on `General` or `Audio & Subtitles` (valid or invalid), `Set Active` updates only `active_model_profile` in persisted `config.toml` and in the form state without overwriting or committing those unsaved edits.
- **Live Settings edits (`Save`)**:
  - `subtitle_font_size`, `output_dir`, `launch_at_signin`, `session_silence_timeout_secs`, `worker_idle_timeout_secs`, `execution_provider`, and diarization/overlap toggles apply immediately upon clicking `Save`.
  - Changing `active_model_profile` (via `Set Active`) or `execution_provider` (via `Save`) while transcribing flushes the current utterance, restarts `--inference-worker` with the new profile/EP, and keeps the active transcript session uninterrupted.
- **External `config.toml` edits**: `Save` validates all fields and writes atomically (last-write-wins) via temp-file rename.

## 6. Error Handling Matrix

| Error Kind | User Sees | What Happens to Data |
|---|---|---|
| Invalid Settings input (UNC path, `..`, out-of-range font/timeout) | Red inline error banner in Settings; `Save` disabled | Previous valid `config.toml` remains unchanged |
| Missing VAD or active ASR model when enabling listening | Tray switches to `Error`; tray notification prompts `Settings -> Models` (Download or Import Offline) | Zero automatic network calls; no transcript lost |
| Audio device unplugged or Windows sleep/wake | Tray notification of device change/recovery; Settings meter shows reconnecting status | Surviving audio stream (e.g., loopback without mic) keeps transcribing; `IMMNotificationClient` / `WM_POWERBROADCAST` rebinds automatically; active transcript preserved |
| Model download network drop, TLS/certificate or proxy error, HTTP error, SHA-256 mismatch, or Cancel | Clear, actionable English diagnostic in Models tab with `Retry` (never exposing proxy credentials); notification on failure | Partial `.part` file deleted immediately; TLS verification is never bypassed; previously installed models untouched |
| `Set Active` fails because profile is no longer installed on disk or `config.toml` cannot be written | Concise English error notification; Models list refreshes install statuses | Previous valid `config.toml` and active model remain unchanged |
| Worker crash / DirectML or CUDA GPU error | Tray notification naming fallback reason | Finalized utterances already flushed on disk; parent stays alive and restarts worker on CPU fallback |
| Output folder missing or unwritable during transcript write | Tray warning naming the fallback path under `%APPDATA%\Audex\unsaved-transcripts\` | Transcript is atomically written to the fallback folder instead of being lost |
| Unexpected internal bug | Concise English error dialog/tray alert + structured local log | Active transcript lines already flushed to disk |

## 7. Notifications & Permissions

- **Permissions**: Runs strictly under the signed-in Windows user account with zero elevation/admin requirements. Writes only inside `%APPDATA%\Audex\`, `%LOCALAPPDATA%\Audex\models\`, `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex` (only when `launch_at_signin` is enabled), and the user-configured output folder. Windows system proxy discovery reads the current user's WinHTTP/Internet Settings only.
- **Notifications**: Tray tooltip always shows current state and active model. Non-blocking Windows tray balloon/toast notifications fire for: transcript saved (session end), audio device lost/recovered, model download finished/failed, missing model prompt, and worker/storage errors.

## 8. Animations

- Floating subtitle overlay fade-in / fade-out on idle auto-hide and live WASAPI audio meter smoothing are lightweight visual polish only.
- Because Direct2D WARP offscreen component tests render deterministic static frames, screenshot baselines capture **start and end states only** (overlay visible with sample utterances vs. idle auto-hidden state; static meter levels), not intermediate animation frames.

Last changed: #7 (2026-12-14)
