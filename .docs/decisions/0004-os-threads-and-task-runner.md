# ADR 0004: Pure OS Threads Concurrency Model and Task (`Taskfile.yml`) Runner

## Context

Audex runs real-time audio capture callbacks, blocking GPU/CPU inference, and a Win32 message loop, and needs a single cross-environment task runner at the repository root that works seamlessly on Windows developer machines and GitHub Actions.

## Options Compared

### Concurrency & Core Stack
1. **Pure OS threads + `crossbeam-channel` + `tracing` + `serde`/`toml` + `thiserror`/`anyhow` + `directories`**: Zero async runtime overhead, deterministic thread isolation for real-time audio and Win32 UI; lightweight synchronous HTTP (`ureq`) if model downloads are added later.
2. **OS threads + `tokio` async runtime**: Familiar async ecosystem, but adds binary size, compile time, and unnecessary async complexity for a local offline-first desktop app.

### Root Task Runner
1. **Task (`Taskfile.yml`)**: Single native Windows binary with embedded cross-platform shell interpreter; works identically on Windows and GitHub Actions without MSYS2/WSL; already installed locally (`3.54.0`).
2. **just (`justfile`)**: Clean Rust tool, but defaults to POSIX `sh` on Windows unless configured for PowerShell, and requires separate installation.
3. **Make (`Makefile`)**: Requires GNU Make and POSIX utilities on Windows and handles Windows paths poorly.

## Decision

Use **pure OS threads with `crossbeam-channel`** (no async runtime) alongside `tracing`, `serde`/`toml`, `thiserror`/`anyhow`, and `directories`, and use **Task (`Taskfile.yml`)** as the repository task runner.

## Reasons

- Real-time WASAPI callbacks and blocking ONNX inference naturally require dedicated OS threads anyway; avoiding `tokio` keeps compile times, binary size, and resident memory lower.
- `Task` runs identically on Windows PowerShell machines and GitHub `windows-2025` runners with zero POSIX-layer friction.

## Costs

- Any future concurrent network I/O (e.g., multi-part model downloads) must use dedicated background OS threads with a synchronous client like `ureq`.

## When to Revisit

- If Audex ever adds high-concurrency network services or async-only Rust dependencies that make an async runtime genuinely worthwhile.

Last changed: #1 (2026-12-13)
