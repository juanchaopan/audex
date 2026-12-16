# Audex — Project Brief

## Goals

Build **Audex**, a resident Windows desktop application that captures audio from both system playback and the local microphone, transcribes spoken content locally on a modest discrete GPU (within a few hundred MB of VRAM, without requiring a GPU capable of running 3B+ parameter LLMs), shows live subtitles, and automatically saves text transcripts into a user-configured folder.

A primary motivating scenario is automatically capturing online meetings (such as Microsoft Teams) — including both the user's microphone and remote participants' audio — without needing to remember to press a record button manually.

## Target Users

- Primarily the project owner for personal daily use.
- Also intended for general Windows desktop users: simple interface, packaged as an out-of-the-box standalone installer or portable application with no manual developer environment setup.

## Scope and Planned Features

### In Scope

- **Resident background service with system tray icon**: Runs continuously in the Windows system tray (bottom-right corner) with a menu/settings panel.
- **Dual-source audio capture with echo/bleed suppression**: Simultaneously captures Windows system playback audio (`System`) and microphone input (`Mic`), suppressing speaker-to-microphone acoustic bleed so system playback is not duplicated onto the microphone channel while keeping neutral source attribution rather than assuming microphone speech is always `"Me"`.
- **Listening toggle and operating modes**:
  - Master on/off switch.
  - **Always-on mode**: Continuously listens and transcribes.
  - **Voice-activated (auto-listen) mode**: Continuously monitors audio with minimal idle overhead and automatically starts transcribing when speech is detected (e.g., when a Teams meeting starts), saving automatically after speech ends so meetings are captured even if the user forgets to click start.
- **Local lightweight GPU inference**: Runs speech-to-text locally on an ordinary discrete GPU with a few hundred MB of VRAM (no high-VRAM / 3B+ LLM GPU requirement).
- **Spoken languages**: Multilingual speech recognition preferred; English-only is the minimum acceptable fallback if multilingual models cannot meet the hardware budget.
- **Live floating subtitles**: Displays real-time transcribed text in a bottom-right subtitle overlay while transcribing.
- **Text-only transcript output**:
  - Saves transcripts only (no raw audio files are retained, minimizing disk space and privacy exposure).
  - User-configurable output directory via the system tray menu.
  - Output filenames follow the pattern `<date> <time> <summary>`, where the brief summary is also generated locally within the low-VRAM hardware budget.
- **Overlapping speech and multi-speaker handling**:
  - Microphone input and system playback are captured as distinct sources with speaker-to-microphone acoustic echo/bleed suppression.
  - Lightweight local speaker diarization distinguishes multiple speakers across **both** microphone and system playback channels using neutral speaker labels (never falsely labeling an unidentified microphone speaker as `"Me"`), falling back to neutral channel labels (`Mic` / `System`) when diarization is disabled or uninstalled.
  - Optional local 2-speaker overlap separation extracts overlapping remote utterances within the low-VRAM hardware budget, degrading cleanly to `[Overlap]` annotation when uninstalled or when more than two speakers overlap.

### Out of Scope

- Saving raw audio recordings.
- Personal voiceprint enrollment (recording or enrolling a user's voice to recognize `"Me"`).
- Non-Windows platforms (macOS, Linux, mobile, tablet) and touch-first interfaces.
- Requiring cloud transcription services or high-end GPUs (3B+ LLM VRAM class).

## Supported Clients

- **Windows desktop only** (keyboard and mouse).

## Team Technologies

- No fixed language requirement from the team; implementation prioritizes runtime efficiency, low resident resource usage, and close/native integration with Windows system APIs and local GPU inference (exact stack to be selected during `/architect`).

## Reference Projects

- None specified at kickoff. Existing open-source projects can be added later as analysis issues via `/change` if needed.

## Languages

- **Code comments**: English
- **Documents** (`.docs/`, `README.md`, etc.): English
- **Prototypes and screen text (UI)**: English
- **Issues and review comments**: English

## Code Platform

- **Platform**: GitHub
- **Repository**: `juanchaopan/audex` (Public)
- **Default branch**: `main`

Last changed: #20 (2026-12-15)
