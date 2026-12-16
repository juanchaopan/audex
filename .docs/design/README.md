# Audex — Design

This directory holds the confirmed functional design, data contracts, interfaces, rules, and visual screen references for Audex.

## Design Documents

- [data.md](data.md) — Persisted `V2` configuration schema (including `subtitle_font_size` `10..=32` pt, default `12` pt, and `enable_remote_diarization` reused for dual-channel diarization), model cache layout, pinned model catalog (including Hybrid DirectML+CPU routing for `whisper-base-fp32-gpu`), plain-text transcript format with neutral speaker labels (`Mic`, `System`, `Speaker 1`, `Speaker 2`, …), zero-file empty-session rule, filename rules, and worker IPC frames.
- [interfaces.md](interfaces.md) — CLI entrypoint flags (Windows GUI subsystem), PE embedded icon/version resources, `Win32TrayHost` 5-state cool-blue/cyan tray palette, clickable `Transcript Saved` notification (`NIN_BALLOONUSERCLICK`), graceful OS shutdown contract, `audex-audio` WebRTC AEC3 echo-cancellation pipeline, independent per-channel partial tracking, compact bottom-anchored overflow-safe floating subtitle overlay contract, parent-to-worker stdio IPC protocol, `audex-core` neutral-source port traits, Settings UI HiDPI/repaint & two-list Models contracts, scoped model download / offline import contracts, and MSI interactive installer properties & Windows Installed Apps metadata.
- [rules.md](rules.md) — Listening state machine, scoped `Silero VAD v6.3` auto-download for `Auto-listen`, speaker-to-microphone WebRTC AEC3 echo/bleed suppression with idle-playback bypass, independent dual-channel partial tracking, per-sentence crash-safe saving with zero empty-session files/toasts, idle VRAM worker release, per-profile EP routing (including Hybrid DirectML Encoder + CPU Decoder for `whisper-base-fp32-gpu` and cached 5-step CUDA pre-flight), Whisper 99-language auto-detection and `<|nospeech|>` / non-speech hallucination suppression, worker hysteresis speech gating, Zipformer English sentence-casing normalization, dual-channel neutral multi-speaker diarization and overlap separation, non-overlapping CJK & Unicode extractive filename summarizer, compact bottom-up subtitle overflow eviction, clickable `Transcript Saved` notification concurrency, concise deduplicated GPU fallback notifications, two-list `Settings -> Models` & immediate `Set Active` rules, graceful shutdown & MSI upgrade clean-close lifecycle, concurrent changes, error handling, permissions, and animations.

## Confirmed Screen Prototypes

Prototype sources (`prototypes/*.html`, `prototypes/shared.css`, `prototypes/render.mjs`) are stored on scratch branch **`scratch/20-echo-bleed-neutral-speakers`** (branched from `scratch/19-ui-polish-casing-cjk-tray`).

| Screen / State | Image | Viewport |
|---|---|---|
| System Tray Icon States (5 states) & Context Menu | [tray-menu-states.png](screens/tray-menu-states.png) | 760×480 |
| Settings — General Tab | [settings-general.png](screens/settings-general.png) | 760×730 |
| Settings — General Tab (Validation Error) | [settings-general-error.png](screens/settings-general-error.png) | 760×740 |
| Settings — Models Tab | [settings-models.png](screens/settings-models.png) | 760×1140 |
| Settings — Audio & Subtitles Tab | [settings-audio-subtitles.png](screens/settings-audio-subtitles.png) | 760×710 |
| Floating Subtitle Overlay — Active State | [subtitle-overlay-active.png](screens/subtitle-overlay-active.png) | 680×320 |
| Floating Subtitle Overlay — Idle Auto-Hidden State | [subtitle-overlay-idle.png](screens/subtitle-overlay-idle.png) | 680×320 |
| Application Icon — Multi-Resolution Preview | [app-icon-sizes.png](screens/app-icon-sizes.png) | 720×420 |
| MSI Installer Wizard — Welcome | [installer-wizard-welcome.png](screens/installer-wizard-welcome.png) | 620×460 |
| MSI Installer Wizard — Destination Folder & Shortcuts | [installer-wizard-folder.png](screens/installer-wizard-folder.png) | 620×460 |
| MSI Installer Wizard — Installing Progress | [installer-wizard-progress.png](screens/installer-wizard-progress.png) | 620×460 |
| MSI Installer Wizard — Completed (`Launch Audex`) | [installer-wizard-complete.png](screens/installer-wizard-complete.png) | 620×460 |

Last changed: #22 (2026-12-15)
