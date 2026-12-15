# Audex — Design

This directory holds the confirmed functional design, data contracts, interfaces, rules, and visual screen references for Audex.

## Design Documents

- [data.md](data.md) — Persisted `V2` configuration schema, model cache layout, plain-text transcript format, filename rules, and worker IPC frames.
- [interfaces.md](interfaces.md) — CLI entrypoint flags (Windows GUI subsystem), parent-to-worker stdio IPC protocol, `audex-core` port traits, Settings UI HiDPI/repaint & two-list Models contracts, and scoped model download / offline import contracts (`rustls` + Windows OS certs + WinHTTP proxy discovery).
- [rules.md](rules.md) — Listening state machine, scoped `Silero VAD v6.3` auto-download for `Auto-listen`, per-sentence crash-safe saving, idle VRAM worker release, per-profile EP routing, two-stage remote diarization and overlap separation, extractive filename summarizer, two-list `Settings -> Models` & immediate `Set Active` rules, concurrent changes, error handling, and animations.

## Confirmed Screen Prototypes

Prototype sources (`prototypes/*.html`, `prototypes/shared.css`, `prototypes/render.mjs`) are stored on scratch branch **`scratch/12-auto-vad-models-hidpi`** (branched from `scratch/7-desktop-vpn-models-fixes`).

| Screen / State | Image | Viewport |
|---|---|---|
| System Tray Icon States (5 states) & Context Menu | [tray-menu-states.png](screens/tray-menu-states.png) | 760×480 |
| Settings — General Tab | [settings-general.png](screens/settings-general.png) | 760×730 |
| Settings — General Tab (Validation Error) | [settings-general-error.png](screens/settings-general-error.png) | 760×740 |
| Settings — Models Tab | [settings-models.png](screens/settings-models.png) | 760×1140 |
| Settings — Audio & Subtitles Tab | [settings-audio-subtitles.png](screens/settings-audio-subtitles.png) | 760×710 |
| Floating Subtitle Overlay — Active State | [subtitle-overlay-active.png](screens/subtitle-overlay-active.png) | 680×320 |
| Floating Subtitle Overlay — Idle Auto-Hidden State | [subtitle-overlay-idle.png](screens/subtitle-overlay-idle.png) | 680×320 |

Last changed: #12 (2026-12-14)
