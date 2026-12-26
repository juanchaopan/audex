# Audex — Design

This directory holds the confirmed functional design, data contracts, interfaces, rules, and visual screen references for Audex.

## Design Documents

- [data.md](data.md) — Persisted `V2` configuration schema (including `ModelTier::LargeGpu` (`large_gpu`), `subtitle_font_size` `10..=32` pt, default `12` pt, and `enable_remote_diarization` reused for dual-channel diarization), model cache layout (including flat `.onnx_data` external weights), isolated on-demand CUDA runtime pack (`%LOCALAPPDATA%\Audex\runtimes\cuda\`, 5 pinned archives / 14 verified DLLs + `manifest.json`) & hardware probe data models, 14-entry pinned model catalog, plain-text transcript format with neutral speaker labels (`Mic`, `System`, `Speaker 1`, `Speaker 2`, …), zero-file empty-session rule, filename rules, and worker IPC frames.
- [interfaces.md](interfaces.md) — CLI entrypoint flags (Windows GUI subsystem, including `--runtimes-dir`), PE embedded icon/version resources, `Win32TrayHost` 5-state cool-blue/cyan tray palette, clickable `Transcript Saved` notification (`NIN_BALLOONUSERCLICK`), graceful OS shutdown contract, `audex-audio` WebRTC AEC3 echo-cancellation pipeline, independent per-channel partial tracking, compact bottom-anchored overflow-safe floating subtitle overlay contract, parent-to-worker stdio IPC protocol (including worker-only `SetDllDirectoryW` isolated CUDA loading), `audex-core` neutral-source port traits, Settings UI HiDPI/repaint & dynamic GPU / CUDA Runtime Pack / two-list Models contracts, scoped model & CUDA runtime pack download / offline import contracts, and MSI interactive installer properties & Windows Installed Apps metadata.
- [rules.md](rules.md) — Listening state machine, scoped `Silero VAD v6.3` auto-download for `Auto-listen` (with zero auto-downloads for ASR models, add-ons, or the CUDA runtime pack), dynamic GPU detection & `CUDA` selection gating, worker-only isolated CUDA loading with `Auto`-mode DirectML fallback respawn, fixed 5-step CUDA pre-flight & `IoBinding` GPU-resident KV-cache Whisper decoding, worker-shutdown-before-CUDA-delete concurrency, speaker-to-microphone WebRTC AEC3 echo/bleed suppression, independent dual-channel partial tracking, per-sentence crash-safe saving with zero empty-session files/toasts, idle VRAM worker release, per-profile EP routing, Whisper 99+/100-language auto-detection, English-forced Distil-Whisper Large v3.5, Canary 1B v2 FastConformer+Transformer decoding, `<|nospeech|>` / non-speech hallucination suppression, worker hysteresis speech gating, Zipformer English sentence-casing normalization, dual-channel neutral multi-speaker diarization and overlap separation, non-overlapping CJK & Unicode extractive filename summarizer, compact bottom-up subtitle overflow eviction, clickable `Transcript Saved` notification concurrency, concise deduplicated GPU fallback notifications, two-list `Settings -> Models`, graceful shutdown & MSI upgrade clean-close lifecycle, concurrent changes, error handling, permissions, and animations.

## Confirmed Screen Prototypes

Prototype sources (`prototypes/*.html`, `prototypes/shared.css`, `prototypes/render.mjs`) are stored on scratch branch **`scratch/38-gpu-detection-cuda-runtime`** (branched from `scratch/31-high-accuracy-asr-models`).

| Screen / State | Image | Viewport |
|---|---|---|
| System Tray Icon States (5 states) & Context Menu | [tray-menu-states.png](screens/tray-menu-states.png) | 760×480 |
| Settings — General Tab | [settings-general.png](screens/settings-general.png) | 760×730 |
| Settings — General Tab (Validation Error) | [settings-general-error.png](screens/settings-general-error.png) | 760×740 |
| Settings — Models Tab (NVIDIA GPU, CUDA Ready) | [settings-models.png](screens/settings-models.png) | 760×1710 |
| Settings — Models Tab (NVIDIA GPU, CUDA Not Installed) | [settings-models-cuda-not-installed.png](screens/settings-models-cuda-not-installed.png) | 760×1080 |
| Settings — Models Tab (NVIDIA GPU, CUDA Installing) | [settings-models-cuda-installing.png](screens/settings-models-cuda-installing.png) | 760×1010 |
| Settings — Models Tab (Non-NVIDIA GPU, CUDA Unavailable) | [settings-models-non-nvidia.png](screens/settings-models-non-nvidia.png) | 760×840 |
| Settings — Audio & Subtitles Tab | [settings-audio-subtitles.png](screens/settings-audio-subtitles.png) | 760×710 |
| Floating Subtitle Overlay — Active State | [subtitle-overlay-active.png](screens/subtitle-overlay-active.png) | 680×320 |
| Floating Subtitle Overlay — Idle Auto-Hidden State | [subtitle-overlay-idle.png](screens/subtitle-overlay-idle.png) | 680×320 |
| Application Icon — Multi-Resolution Preview | [app-icon-sizes.png](screens/app-icon-sizes.png) | 720×420 |
| MSI Installer Wizard — Welcome | [installer-wizard-welcome.png](screens/installer-wizard-welcome.png) | 620×460 |
| MSI Installer Wizard — Destination Folder & Shortcuts | [installer-wizard-folder.png](screens/installer-wizard-folder.png) | 620×460 |
| MSI Installer Wizard — Installing Progress | [installer-wizard-progress.png](screens/installer-wizard-progress.png) | 620×460 |
| MSI Installer Wizard — Completed (`Launch Audex`) | [installer-wizard-complete.png](screens/installer-wizard-complete.png) | 620×460 |

Last changed: #38 (2026-12-26)
