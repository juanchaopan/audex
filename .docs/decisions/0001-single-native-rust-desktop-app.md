# ADR 0001: Single Standalone Native Rust Desktop Application

## Context

Audex must run continuously in the Windows system tray with minimal idle CPU and RAM, capture dual-source Windows audio with very low latency, run local GPU speech-to-text, and distribute cleanly as an out-of-the-box Windows desktop application with no manual developer setup.

## Options Compared

1. **Single standalone native desktop app in Rust**: One native Windows executable hosting tray, overlay, WASAPI capture, and embedded local inference; minimal idle RAM, no GC pauses, small installer, zero IPC serialization lag.
2. **Single standalone native desktop app in C# / .NET (WPF or WinUI 3)**: Mature Windows UI and official ONNX Runtime/.NET tooling, slightly higher baseline RAM (~60–120 MB) and GC runtime.
3. **Hybrid Tauri app (Rust backend + TypeScript/WebView2 frontend)**: Flexible web-based UI with small installer, but requires two toolchains and incurs ~50–100 MB extra WebView2 memory when windows are open.
4. **Native shell + separate inference sidecar (Rust or Python)**: Full VRAM reclamation via process termination and access to Python ML libraries, but bundling Python + CUDA balloons installer size to 1–3 GB and adds IPC complexity.

## Decision

Build Audex as a **single standalone native Windows desktop application in Rust**.

## Reasons

- Lowest possible resident memory (`<= 150 MB` app baseline) and idle CPU (`<= 2%`) for an all-day tray resident utility.
- Zero IPC latency between audio capture, inference, and subtitle rendering, supporting aggressive live subtitle latency (`<= 500 ms`).
- Single toolchain (`rustc`/`cargo`, already installed locally) and compact standalone distribution without bundling Python or Chromium.

## Costs

- Steeper UI implementation effort compared to WPF/WebView2.
- Native FFI/COM interop requires disciplined `unsafe` isolation and safety reviews.

## When to Revisit

- If an inference model required after the overlapping-speech spike cannot run in ONNX Runtime or any Rust-linkable native runtime and strictly requires a Python runtime.
- If the settings UI grows complex enough that pure Win32 layout becomes a maintenance bottleneck.

Last changed: #1 (2026-12-13)
