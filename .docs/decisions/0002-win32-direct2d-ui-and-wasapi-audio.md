# ADR 0002: Pure Win32 + Direct2D/DirectWrite UI and Direct WASAPI Audio Capture

## Context

Audex needs a Windows system tray icon/menu, a lightweight settings panel, a transparent always-on-top click-through bottom-right subtitle overlay supporting multilingual text (including CJK), and reliable simultaneous capture of Windows system playback (loopback) and microphone input across device hot-plugging and sleep/wake cycles.

## Options Compared

### UI Layer
1. **`tray-icon` + `muda` + `egui`/`eframe`**: Fast pure-Rust GUI development, but adds an immediate-mode GPU toolkit and manual CJK font configuration.
2. **Pure Win32 + Direct2D / DirectWrite via `windows` crate**: Absolute minimum binary size and RAM footprint, native Windows multilingual font fallback, native system look and feel; higher manual layout code.
3. **`tray-icon` + `muda` + `Slint`**: Modern declarative UI, but introduces a custom `.slint` DSL and heavier build dependencies.

### Audio Capture
1. **Direct WASAPI via `windows` crate + `rubato` resampling**: Complete control over loopback capture, `IMMNotificationClient` device hot-plugging, sleep/wake recovery, and dual-stream timestamp alignment.
2. **`cpal` + `rubato`**: Simpler cross-platform API, but weaker control over Windows WASAPI loopback edge cases and live audio-device switching during online meetings.

## Decision

Use Microsoft's official **`windows` crate directly** for both the **Win32 + Direct2D / DirectWrite UI** and **WASAPI dual-source audio capture** (with `rubato` for 16 kHz mono resampling).

## Reasons

- Eliminates all third-party GUI runtimes, minimizing idle memory and installer size.
- DirectWrite provides native Windows multilingual/CJK font fallback out of the box for live subtitles.
- Direct WASAPI access prevents silent capture dropouts when users switch Bluetooth headsets or docking stations mid-meeting.
- Direct2D supports Windows WARP software rendering for deterministic offscreen component screenshot tests in CI.

## Costs

- More boilerplate for Win32 windowing, settings controls, and COM lifecycle management.
- Requires strict `unsafe` isolation inside `audex-ui` and `audex-audio` with mandatory `// SAFETY:` comments.

## When to Revisit

- If Audex later adds rich multi-view desktop screens (such as a full transcript search/editor workspace) where manual Win32 layout becomes disproportionately costly.

Last changed: #1 (2026-12-13)
