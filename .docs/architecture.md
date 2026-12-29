# Audex — Architecture

## Overview

Audex is a single standalone native Windows desktop application written in Rust. It runs in the Windows system tray, captures system playback (WASAPI loopback) and microphone input simultaneously, performs 100% local speech-to-text inference on NVIDIA CUDA, vendor-neutral DirectML GPUs, or CPU fallback via ONNX Runtime (`ort`), renders real-time floating subtitles via Direct2D/DirectWrite, and writes plain-text transcripts to a user-configured folder.

```mermaid
flowchart TB
    subgraph WindowsDesktop["Windows 10/11 x64 Desktop"]
        subgraph Resident["audex.exe (Resident Tray + Capture + CPU Silero VAD)"]
            App["audex-app (CLI, Startup Migrations, HKCU Run Wiring)"]
            UI["audex-ui (Win32 Tray, Settings & Catalog Dialog, Direct2D/DirectWrite Overlay)"]
            Audio["audex-audio (WASAPI Loopback + Mic, Hot-Plug Recovery, rubato 16 kHz, AEC3, Mic Noise Filter)"]
            VadDl["audex-inference (CPU Silero VAD v6.3, Worker IPC, Model Downloader)"]
            Core["audex-core (Domain State Machine, Model Catalog, Summarizer, Config/Migrations, Storage)"]

            App --> UI
            App --> Audio
            App --> VadDl
            App --> Core
            UI --> Core
            Audio --> Core
            VadDl --> Core
        end

        Worker["audex.exe --inference-worker (On-Demand Child Process: ASR, Diarization, Conv-TasNet; Bundled DirectML or Isolated CUDA; Exits on Idle for 0 MB VRAM)"]
        VadDl <-->|"Anonymous Stdio IPC (JSON + PCM Frames)"| Worker
    end

    AppData["%APPDATA%\\Audex\\ (Versioned config & state: V1 -> V2)"]
    ModelCache["%LOCALAPPDATA%\\Audex\\models\\ (Rebuildable SHA-256 verified ONNX cache)"]
    CudaPack["%LOCALAPPDATA%\\Audex\\runtimes\\cuda\\ (User-installed isolated CUDA runtime pack)"]
    Transcripts["User Output Folder (<date> <time> <summary>.txt)"]
    HF["Hugging Face Hub (Auto Silero VAD + Explicit ASR/Add-on Downloads)"]
    CudaUpstream["NuGet + NVIDIA Redist CDN (Explicit User-Initiated CUDA Runtime Pack Only)"]

    Core --> AppData
    VadDl --> ModelCache
    VadDl --> CudaPack
    Worker --> ModelCache
    Worker --> CudaPack
    Core --> Transcripts
    VadDl -.->|"Auto Silero VAD (Auto-listen) + user-triggered ASR/add-ons"| HF
    VadDl -.->|"Explicit user-initiated CUDA pack install only"| CudaUpstream
```

## Metrics

### Derived Baseline Metrics

- **Scale**: Single-user local Windows desktop application per machine; supports continuous multi-hour sessions (such as back-to-back online meetings) with zero multi-tenant server load.
- **Availability**: Resident background desktop tray service expected to stay running reliably all day without crashes or memory leaks across multi-hour sessions, Windows sleep/wake cycles, and audio-device hot-plugging; no server SLA.
- **Consistency**: Single-machine local state only; versioned local configuration/state and atomic, durable writes of plain-text transcript files to the user-configured directory.
- **Cost**: `$0` ongoing operating cost (100% local inference and storage; public GitHub repository with unlimited standard CI minutes; free open-source tools).
- **Maintenance capacity**: Solo developer maintaining the repository with AI-assisted workflows; prioritizes low-maintenance, well-supported, self-contained tooling and compile-time architecture enforcement.

### Formal Quality Metrics

- **Performance**:
  - Live partial subtitle update latency: `<= 500 ms` on streaming model profiles.
  - Finalized utterance latency: `<= 1.0 s` after speech pause.
  - Auto-listen VAD onset trigger latency: `<= 300 ms`.
  - Model profiles in the tray/settings UI clearly disclose their speed mode (streaming vs. chunked), language coverage (English-only vs. multilingual), and size/VRAM tier (accuracy).
- **Resources**:
  - Application baseline overhead (excluding loaded ASR model): idle resident RAM `<= 150 MB`, idle CPU `<= 2%` in auto-listen mode, idle VRAM releasable to `0 MB`.
  - User-selectable model VRAM tiers by hardware capability: Ultra-light (`<= 300 MB`), Balanced (`<= 600 MB`), High-accuracy (`<= 2 GB`), and optional Large GPU (`> 2 GB`, e.g., `<= 4 GB` / `<= 8 GB`), offering both English-only and multilingual profiles while preserving `0 MB` idle VRAM release via `--inference-worker`.
- **Security and Privacy**:
  - Zero network transmission of captured audio or generated transcripts.
  - Zero raw audio samples persisted to disk.
  - Transcript files written exclusively inside the user-configured output folder (with strict filename sanitization against path traversal and reserved Windows filenames).
  - Automatic background download is restricted strictly to the pinned, SHA-256-verified `Silero VAD v6.3` runtime component (1.2 MB, MIT) when `Auto-listen` mode is active and VAD is not installed; all ASR model profiles, optional add-on packs, and the optional on-demand CUDA runtime pack remain explicit user-initiated downloads only (with zero-network offline folder import supported for all of them, including `Silero VAD v6.3` and the CUDA runtime pack).
- **Accessibility**: No formal accessibility certification metric recorded (standard readable UI with Windows HiDPI scaling and adjustable subtitle font size).
- **Compatibility**: Windows 10 (21H2+) and Windows 11 x64; NVIDIA CUDA + vendor-neutral GPU (DirectML) with automatic CPU fallback.

## Components

| Component | Kind | Language / Platform | Runtime Responsibility |
|---|---|---|---|
| `audex` | Desktop app | Rust (Windows x64 native executable) | Single standalone native Windows binary hosting the system tray, settings dialog, Direct2D/DirectWrite floating subtitle overlay, dual-source WASAPI audio capture, ONNX Runtime local inference, versioned local config/state migrations, and plain-text transcript persistence. |

No separate backend service, database server, cache, or message queue exists.

## Technology Choices and Decision Points

- **UI & Windows Shell**: Pure Win32 + Direct2D / DirectWrite using Microsoft's official `windows` crate. Avoids third-party GUI runtimes for minimal resident RAM, tiny executable size, native Windows look and feel, and native multilingual/CJK system font fallback. Offscreen Direct2D tests use the Windows WARP software renderer (`D3D_DRIVER_TYPE_WARP`) for deterministic pixel baselines on headless CI runners.
- **Audio Capture, Echo Cancellation & Mic Noise Preprocessing**: Direct Windows WASAPI calls via `windows` crate (shared-mode system playback loopback + microphone capture + `IMMNotificationClient` hot-plug handling) paired with `rubato` for resampling to 16 kHz mono, pure-Rust WebRTC AEC3 (`aec3`) inside `audex-audio` to align system playback (`System` render reference) with microphone capture (`Mic`) so acoustic speaker-to-microphone bleed is suppressed while preserving genuine double-talk and bypassing AEC3 when system playback is idle, and an always-on lightweight pure-Rust microphone preprocessor (`~85 Hz` 2nd-order Butterworth high-pass filter + stationary spectral noise floor suppressor reusing workspace `rustfft`) that attenuates low-frequency rumble and steady broadband fan/ambient noise on `Mic` frames ahead of Silero VAD and worker IPC even when AEC3 is bypassed (`<= 2%` idle CPU, `0 MB` idle VRAM, shared-mode microphone coexistence preserved).
- **Local GPU Inference, Dynamic Hardware Probing & Isolated CUDA Runtime Pack**: `ort` (ONNX Runtime Rust bindings with `load-dynamic`) bundling **`onnxruntime-directml 1.24.4`** (`onnxruntime.dll` + `DirectML.dll`, ~23.9 MB) alongside `audex.exe`, paired with dynamic local GPU probing and an optional, explicit user-installed isolated CUDA runtime pack under `%LOCALAPPDATA%\Audex\runtimes\cuda\`, plus automatic CPU fallback. Based on Spikes `#3`, `#21`, and `#37`:
  - **Dynamic GPU & provider probing (`audex-inference`)**: Enumerates hardware Windows GPU adapters via native Win32 DXGI (`CreateDXGIFactory1` / `EnumAdapters1`, filtering out software/WARP adapters) to report vendor (`NVIDIA`, `AMD`, `Intel`), adapter name, and dedicated VRAM alongside DirectML availability, `nvcuda.dll` driver presence, and isolated CUDA runtime pack readiness. Settings keeps `Auto`, `DirectML`, and `CPU` selectable on all GPUs while displaying `CUDA (Requires NVIDIA GPU)` as unselectable on non-NVIDIA systems.
  - **On-demand isolated CUDA runtime pack (`%LOCALAPPDATA%\Audex\runtimes\cuda\`)**: Default `.msi` and `.zip` installers never bundle NVIDIA CUDA or cuDNN binaries. On NVIDIA systems, users may explicitly install or offline-import 14 pinned, SHA-256-verified DLLs (~1.94 GiB extracted; omitting unused 269 MiB `cudnn_adv64_9.dll`) streamed directly from official login-free upstream archives (`Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4` on NuGet + NVIDIA `cuda_cudart 12.8.90`, `libcublas 12.8.4.1`, `libcufft 11.3.3.83`, and `cudnn 9.10.2.21` on `developer.download.nvidia.com`) via the pure-Rust `zip` crate with allowlisted zip-slip-safe extraction and explicit NVIDIA CUDA/cuDNN license notices. No UAC elevation, system `PATH` edits, or writes to `C:\Program Files\Audex\` ever occur; deleting the pack removes `%LOCALAPPDATA%\Audex\runtimes\cuda\` and falls back cleanly to bundled DirectML / CPU.
  - **On-demand child worker (`audex.exe --inference-worker`) & isolated runtime loading**: Active ASR, dual-channel diarization, and overlap separation execute in an on-demand child worker spawned on speech onset (or while Always-on listening is active) and exited after idle timeout, guaranteeing **`0 MB` idle VRAM** and keeping the resident tray + CPU Silero VAD parent process at ~34 MB RAM on bundled `exe_dir\onnxruntime.dll`. Inside `--inference-worker`, `%LOCALAPPDATA%\Audex\runtimes\cuda\` is prioritized (with worker-only `SetDllDirectoryW(cuda_dir)` so `cudnn64_9.dll` resolves its cuDNN 9 sub-libraries without modifying `PATH` and without CWD DLL hijacking) **only** when `requested_ep` is `Auto` or `CUDA` and the verified pack is installed; `DirectML`, `CPU`, and parent-side Silero VAD always load bundled `exe_dir\onnxruntime.dll`. If an `Auto`-mode CUDA worker fails GPU initialization (for example on an unsupported older NVIDIA GPU), the parent respawns the worker pinned to bundled `DirectML` fallback.
  - **Per-profile EP routing, fixed 5-step CUDA pre-flight & `IoBinding` GPU KV-cache**: Dynamic INT8 models (`Zipformer`, `Moonshine`, `SenseVoice`, `Whisper int8`, `Parakeet v2/v3 int8`, `Canary 1B v2 int8`) and lightweight models (`Silero VAD v6.3` with 1 thread and spin-wait disabled, `pyannote-segmentation-3-0` int8, `3dspeaker_eres2net_base`) run on `CPUExecutionProvider` in `Auto` mode (`0 MB` VRAM, avoiding DirectML INT8 corruption/crashes and CUDA Memcpy slowdowns), with `Parakeet-TDT 0.6B v2/v3 int8` and `Canary 1B v2 int8` honoring explicit user `CUDA`/`DirectML` overrides with automatic CPU fallback. Standard FP32/FP16 graphs (`Conv-TasNet`) run on DirectML or opt-in CUDA with CPU fallback. Based on Spikes `#21` and `#37`, FP32 `Whisper` profiles (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, and `whisper-large-v3-fp32-gpu`, using `encoder_model.onnx` + `decoder_model_merged.onnx` and 80- or 128-bin Mel spectrograms) run **Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder** out of the box on the bundled `onnxruntime-directml 1.24.4` runtime (`0 MiB` idle VRAM, 100% bit-for-bit token match vs. CPU, avoiding DirectML KV-cache `NaN` corruption in `decoder_model_merged.onnx`), full **`CUDA` Encoder + `IoBinding` GPU-resident KV-cache Decoder** (keeping `encoder_hidden_states` and `past_key_values`/`present` on CUDA device memory and copying only `logits` to CPU for 2.4× faster `Whisper Large v3` decoding with exact token parity and `0 MiB` idle VRAM on worker exit) when the isolated CUDA runtime passes pre-flight, or `CPU` fallback. Before attempting `CUDAExecutionProvider`, `audex-inference` runs a cached (`OnceLock`) 5-step pre-flight check: (1) `ort::ep::CUDA::is_available()`, (2) sibling `onnxruntime_providers_shared.dll` + `onnxruntime_providers_cuda.dll`, (3) `nvcuda.dll` presence, (4) ~4 KB seek-based pure-Rust PE Import Directory scan for imported CUDA/cuDNN DLLs, and (5) Win32 `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` + `FreeLibrary` probing `nvcuda.dll` and each resolved Step 4 CUDA/cuDNN dependency DLL (never invoking `LoadLibraryExW` directly on `onnxruntime_providers_cuda.dll`, whose static C++ initializer requires `Provider_SetHost()` from `onnxruntime.dll`).
  - **Pinned model catalog & dual-channel diarization / overlap handling**: Eleven pinned ONNX ASR profiles across Ultra-light, Balanced, High-accuracy, and optional Large GPU tiers (Streaming Zipformer EN, Streaming Zipformer EN/ZH, Moonshine Base EN, SenseVoice CJK+EN, Whisper Base int8 99-lang, Parakeet-TDT 0.6B v2 int8 EN, Parakeet-TDT 0.6B v3 int8 EU+EN, Whisper Base FP32 99-lang GPU, NVIDIA Canary 1B v2 int8, Distil-Whisper Large v3.5 FP32 EN GPU, and Whisper Large v3 FP32 99-lang GPU); Silero VAD v6.3 (MIT) for auto-listen; CPU `pyannote-segmentation-3-0` (MIT) + `3dspeaker_eres2net_base` (Apache-2.0) for **dual-channel speaker diarization** across both microphone and system playback channels using neutral speaker labels (falling back to neutral channel labels when disabled or uninstalled, never hardcoding `"Me"`), gating optional on-demand 2-speaker `convtasnet-libri2mix-16k-onnx` (CC-BY-SA-4.0, user-downloaded with attribution in UI) during detected system-playback overlaps and degrading cleanly to `[Overlap]` when uninstalled or >2 speakers overlap.
  - **Filename summarization**: Pure-Rust zero-VRAM extractive keyphrase summarizer in `audex-core` (Unicode + CJK bigram scoring, Windows filename sanitization, `"Transcript"` fallback; zero neural summarizer overhead).
  - **Model & runtime acquisition**: Isolated `audex-inference::downloader` and `audex-inference::cuda_runtime` modules using synchronous `ureq` with `rustls` (`ring` crypto provider, zero CMake/NASM build requirement on Windows), `rustls-platform-verifier` (Windows OS root certificate store verification, including corporate root CAs), `socks-proxy`, Windows system/environment proxy discovery (`Win32_Networking_WinHttp` + `HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`/`NO_PROXY`), and pure-Rust `zip` archive extraction, with streaming progress, cancellation, and SHA-256 verification into `%LOCALAPPDATA%\Audex\models\` and `%LOCALAPPDATA%\Audex\runtimes\cuda\`, plus zero-network offline local directory import for every model, add-on pack, and the CUDA runtime pack. Automatic background download is strictly limited to `Silero VAD v6.3` (1.2 MB, MIT) when `Auto-listen` is active and VAD is uninstalled; all ASR profiles, optional add-on packs, and the CUDA runtime pack require explicit user-initiated download. Audio capture and transcription paths never open network connections.
- **Concurrency & Runtime Model**: Pure OS threads + `crossbeam-channel` bounded pipelines (no async runtime such as `tokio`). Dedicated threads isolate real-time WASAPI capture callbacks, CPU Silero VAD, parent↔worker stdio IPC, user-triggered model downloads, and the Win32 UI message loop.
- **Build & Toolchain**: Cargo workspace with an exact pinned Rust toolchain in `rust-toolchain.toml` and committed `Cargo.lock`.
- **Packaging**: Portable `.zip` archive and interactive English WiX Toolset `.msi` Windows installer (`perMachine`, `C:\Program Files\Audex`) using official WiX extensions (`WixToolset.UI.wixext` and `WixToolset.Util.wixext`, pinned to the WiX version in `dotnet-tools.json`) for the Welcome -> Install Directory & optional Desktop shortcut -> Progress -> Completion (`Launch Audex` via non-elevated `WixShellExec`) wizard and graceful `<util:CloseApplication>` shutdown on install/upgrade/uninstall. `audex.exe` embeds the canonical multi-resolution `installer/assets/audex.ico` and Windows `VERSIONINFO` metadata at build time via `winresource`, sharing the same icon with Start Menu/Desktop shortcuts and `ARPPRODUCTICON`. Built cleanly via CI and release workflows bundling `audex.exe`, `onnxruntime.dll`, and `DirectML.dll` (`onnxruntime-directml 1.24.4`; large ASR/VAD model weights are never bundled).
- **Task Runner**: `Task` (`Taskfile.yml`) at the repository root — single native Windows binary with built-in cross-platform shell interpreter, requiring no MSYS2/WSL on Windows and working identically on GitHub Actions.

## Libraries per Component

### `audex` (Rust Workspace)

Generated with `cargo init` / Cargo workspace manifests. Direct runtime and testing libraries (versions live exclusively in `Cargo.toml` and `Cargo.lock`):

- `windows` — Official Microsoft Win32, Direct2D/DirectWrite, WIC, and WASAPI bindings — MIT OR Apache-2.0
- `crossbeam-channel` — Bounded multi-producer/multi-consumer channels for audio and inference pipelines — MIT OR Apache-2.0
- `serde` — Serialization and deserialization framework for configuration and state schemas — MIT OR Apache-2.0
- `toml` — TOML parser and serializer for local configuration files — MIT OR Apache-2.0
- `thiserror` — Ergonomic typed domain error definitions — MIT OR Apache-2.0
- `anyhow` — Application-level error propagation and context in the binary entrypoint — MIT OR Apache-2.0
- `tracing` — Structured local diagnostics and instrumentation — MIT
- `tracing-subscriber` — Log formatting and filtering for local diagnostic output — MIT
- `directories` — Standard Windows `%APPDATA%` and `%LOCALAPPDATA%` directory resolution — MIT OR Apache-2.0
- `sha2` — SHA-256 checksums for versioned local migration and model download verification — MIT OR Apache-2.0
- `rubato` — High-quality audio resampling to 16 kHz mono in `audex-audio` — MIT
- `aec3` — Pure-Rust WebRTC Acoustic Echo Canceller 3 (AEC3) for speaker-to-microphone echo/bleed suppression in `audex-audio` — MIT OR BSD-3-Clause
- `ort` — ONNX Runtime Rust bindings (`load-dynamic`) with DirectML, opt-in CUDA, and CPU execution providers in `audex-inference` — MIT OR Apache-2.0
- `rustfft` — Pure-Rust FFT for lightweight stationary microphone noise suppression in `audex-audio` and Mel filterbank/spectrogram feature extraction in `audex-inference` — MIT OR Apache-2.0
- `serde_json` — JSON parsing and serialization for model tokenizers, catalog manifests, and worker IPC messages — MIT OR Apache-2.0
- `ureq` — Synchronous HTTPS client (`rustls-no-provider`, `platform-verifier`, `socks-proxy`, `gzip`) isolated in `audex-inference` (`downloader` and `cuda_runtime`) for automatic `Silero VAD v6.3` setup in `Auto-listen` mode and explicit user-initiated ASR/add-on/CUDA runtime pack downloads only, plus the test-only pinned download check — MIT OR Apache-2.0
- `rustls` — Modern TLS 1.2/1.3 client with `ring` crypto provider paired with `ureq` and `rustls-platform-verifier` in `audex-inference` — Apache-2.0 OR ISC OR MIT
- `zip` — Pure-Rust ZIP archive reader (`deflate-flate2-zlib-rs`, zero C/C++ build dependencies) in `audex-inference` for allowlisted, zip-slip-safe DLL extraction of the user-initiated CUDA runtime pack archives — MIT
- `jiff` — Local wall-clock date/time formatting for `<date> <time> <summary>.txt` filenames and `[HH:MM]` utterance timestamps — MIT OR Unlicense
- `winresource` (build) — Build-time Windows `.ico` and `VERSIONINFO` (`FileVersion`, `ProductVersion`, product metadata) resource embedding for `audex.exe` in `audex-app` — MIT
- `rstest` (dev) — Parameterized tests and fixtures — MIT OR Apache-2.0
- `mockall` (dev) — Trait mock generation for unit tests — MIT OR Apache-2.0
- `proptest` (dev) — Property-based testing for filename sanitization, state transitions, and parsers — MIT OR Apache-2.0
- `tempfile` (dev) — Throwaway temporary directories for integration, security, and migration tests — MIT OR Apache-2.0
- `assert_cmd` (dev) — End-to-end execution and assertions on the compiled `audex.exe` binary — MIT OR Apache-2.0
- `criterion` (dev) — Statistical micro-benchmarks and latency measurement — MIT OR Apache-2.0

## Code Structure

Audex uses a five-crate Cargo workspace so the Rust compiler mechanically enforces layered architecture boundaries:

```text
audex/
  Cargo.toml                     # Workspace root + shared workspace lints & dependencies
  Cargo.lock                     # Committed lock file
  rust-toolchain.toml            # Exact pinned Rust version
  Taskfile.yml                   # Root task runner entrypoint
  deny.toml                      # cargo-deny advisories, licenses, bans
  rustfmt.toml                   # Formatting rules
  clippy.toml                    # Clippy thresholds
  .rumdl.toml                    # Markdown lint rules
  .jscpd.json                    # Duplicate code rules
  .gitleaks.toml                 # Secret scanning rules
  renovate.json                  # Dependency update configuration
  risk-rules.txt                 # PR high/low risk path patterns
  REVIEW.md                      # AI and human code review standards
  AGENTS.md                      # Agent rules
  CLAUDE.md                      # @AGENTS.md
  README.md                      # Project overview and local run instructions
  VERSION                        # Current semantic version
  CHANGELOG.md                   # Release history (updated by /release)
  .githooks/                     # Versioned Git hooks (core.hooksPath)
  scripts/                       # Self-contained CI and hook enforcement scripts
  installer/                     # WiX Toolset .msi packaging definitions and shared assets/audex.ico
  crates/
    audex-core/                  # Pure domain logic (#![deny(unsafe_code)]), zero Win32/ORT deps
      src/
        catalog.rs               # Pinned model catalog metadata, VRAM tiers, SHA-256 manifests, licenses
        config.rs                # Config schema & validation (V1 -> V2)
        hardware.rs              # Pure-Rust GPU adapter info, per-provider availability, and pinned CUDA runtime pack manifest specs
        migrations/              # Versioned incremental local config/state migrations (V1, V2, ...)
        pipeline/                # Listening state machine, VAD gating, per-channel partial tracking, utterance assembly, overlap tagging
        storage/                 # Plain-text transcript formatting, extractive filename summarizer, safe atomic writer
        ports.rs                 # Traits implemented by audio, inference, and UI adapters
    audex-audio/                 # WASAPI loopback + mic capture, rubato resampling, WebRTC AEC3 echo suppression, mic high-pass & stationary noise filter, hot-plug recovery, RMS meters; depends only on audex-core
    audex-inference/             # CPU Silero VAD, DXGI GPU & provider probing, isolated CUDA runtime pack installer/importer/uninstaller, --inference-worker IPC (with VAD speech gating, worker-only SetDllDirectoryW, & CUDA IoBinding KV-cache) & ASR/dual-channel diarization/Conv-TasNet runners, isolated model downloader; depends only on audex-core
    audex-ui/                    # Win32 tray, Settings & Model Catalog dialog (with dynamic GPU/provider status & CUDA runtime management), Direct2D/DirectWrite overlay; depends only on audex-core
    audex-app/                   # Thin binary entrypoint wiring adapters, HKCU Run autostart, and CLI flags (--inference-worker, --smoke, --runtimes-dir, etc.)
```

### Layer Dependency & Testing Rules

- **`audex-core`**: Must have `#![deny(unsafe_code)]` and zero dependency on `windows`, `ort`, `audex-audio`, `audex-inference`, `audex-ui`, or `audex-app`. Tested thoroughly with unit, property, security, and migration tests.
- **`audex-audio`**, **`audex-inference`**, **`audex-ui`**: May depend only on `audex-core` (never on each other or `audex-app`). Any `unsafe` block for Win32/COM/FFI must carry a `// SAFETY:` justification comment. Tested with integration tests (using synthetic audio/CPU test doubles) and Direct2D WARP offscreen component screenshot tests.
- **`audex-app`**: Thin composition root only (argument parsing, startup migrations, adapter wiring, shutdown). Contains no business logic; verified by end-to-end and smoke tests launching the compiled binary.

## Deployment Targets

Audex is user-installed Windows desktop software with no server address, no cloud infrastructure (no IaC needed), and no separate staging environment. Merging to `main` runs full CI and desktop smoke checks; production releases are published manually via `/release` and `/deploy production`.

| Target | Where deployed | Address | Resources used |
|---|---|---|---|
| `production` | GitHub Releases (`juanchaopan/audex`) — portable `.zip` and WiX `.msi` installer | none (user-installed Windows desktop software) | GitHub Releases storage on existing public repository `juanchaopan/audex` (`$0`/month; no cloud infrastructure) |

## Data Migration

- **Incrementally migrated data**: Local user configuration and state files under `%APPDATA%\Audex\` (`V1` creates the initial `config.toml` and migration metadata record; `V2` upgrades `config.toml` with MVP settings including `active_model_profile`, `subtitle_font_size`, `launch_at_signin`, `enable_remote_diarization` (reused as the dual-channel multi-speaker diarization toggle to preserve `V2` compatibility without schema churn), `enable_overlap_separation`, `preferred_execution_provider`, and `idle_timeout_secs` while preserving all existing `V1` preferences). Extending `ModelTier` with the optional `LargeGpu` (`large_gpu`) variant for large-GPU catalog profiles preserves full `V2` compatibility without requiring a `V3` schema bump. Always-on AEC3 in `audex-audio` requires no schema version bump.
  - **Method**: Incremental, sequential versioned migrations (`V1`, `V2`, ...) compiled into `audex-core/src/migrations/`.
  - **Tool**: Project-owned lightweight Rust sequential migration runner in `audex-core`. It applies unapplied versions in ascending order (supporting version skips), persists applied version numbers and SHA-256 checksums, stops with an error if a previously applied migration definition changed, and supports migrating up to a specified target version for automated migration testing.
  - **Where it runs**: On the user's Windows device automatically at application startup after install or upgrade; in throwaway temporary directories during integration and migration tests (also invocable via `task migrate`).
- **Rebuildable data**:
  - Local ONNX model cache under `%LOCALAPPDATA%\Audex\models\` is fully derivable/downloadable and rebuilt/cleaned by `Rebuild Cache` / `audex --rebuild-cache` rather than incrementally migrated.
  - Optional user-installed isolated CUDA runtime pack under `%LOCALAPPDATA%\Audex\runtimes\cuda\` (14 SHA-256-verified DLLs + `manifest.json`, ~1.94 GiB extracted) is fully derivable/downloadable and managed independently via dedicated `Install` / `Import Offline Folder…` / `Delete` actions in Settings; `Rebuild Cache` / `--rebuild-cache` intentionally leaves `%LOCALAPPDATA%\Audex\runtimes\cuda\` untouched so clearing model caches does not accidentally wipe a 1.50 GiB CUDA runtime download. No `V3` `config.toml` migration is required (`V2` `execution_provider` already supports `auto`, `directml`, `cuda`, and `cpu`).
- **Unmigrated user files**: Plain-text transcripts in the user-configured output folder are immutable user-owned files and are never migrated.

## How Components Run

| Component | Developer Machine (Windows x64) | CI (GitHub Actions `windows-2025`) |
|---|---|---|
| `audex` (desktop app) | Runs natively on Windows with the pinned Rust toolchain (`1.100.1`), connecting directly to real WASAPI audio devices and local GPU (NVIDIA CUDA / DirectML / CPU). | Runs natively on GitHub `windows-2025` runner with the pinned Rust toolchain; because hosted runners lack audio hardware and discrete GPUs, audio capture, inference, and Direct2D component rendering run with in-memory/CPU test doubles and WARP software rendering. |

## Static Checks

Git hooks are managed via native Git `core.hooksPath` pointing to `.githooks/` (configured once via `task setup`, zero extra hook-manager runtime required on Windows). Every hook check also runs in PR CI.

| Subject | Tool | Notes |
|---|---|---|
| Format | `rustfmt` (`cargo fmt --all -- --check`) | Bundled with Rust toolchain. |
| Lint | `Clippy` (`cargo clippy --workspace --all-targets -- -D warnings`) + `cargo-machete` | Enforces 750+ Rust lints plus unused-dependency detection. |
| Type check | `rustc` (`cargo check --workspace --all-targets`, `RUSTFLAGS=-D warnings`) | Strict warning-free compilation check. |
| Compile and build | `cargo build --workspace` (`--release` in CI/release) | Verifies full desktop binary compilation. |
| Architecture rules | Cargo workspace crate dependency graph + `cargo-deny bans` | Compiler prevents illegal cross-layer imports; `cargo-deny` bans forbidden/duplicate crates. |
| Duplicate code | `jscpd` (pinned version via Node/npm) | Detects copy-pasted code across Rust crates. |
| Code security scan (SAST) | `Clippy` security/correctness lints + `#![deny(unsafe_code)]` in `audex-core` + GitHub `CodeQL` (Rust) | CodeQL is free on public GitHub repositories. |
| Dependency vulnerabilities (SCA) | `cargo-deny advisories` | Checks RustSec advisory database. |
| Secret leaks | `gitleaks` + GitHub native secret scanning & push protection | Runs locally on staged files and in CI. |
| Licenses | `cargo-deny licenses` | Enforces permissive OSI license allowlist (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `MPL-2.0`, `Zlib`, `Unicode-3.0`, `CC0-1.0`, `OpenSSL`). |
| Container & deployment config | Skipped for containers/IaC (no Docker/cloud infra); `actionlint` + `zizmor` for `.github/workflows/*.yml` | Validates GitHub Actions syntax, shell scripts, and workflow security. |
| Pinned downloads | Rust network test in `audex-inference` (`task check-pins`) | Checks that the server serves every pinned model catalog file and CUDA runtime pack archive with exactly the pinned size and, where the server reports it, the pinned SHA-256, reading response headers only and retrying on temporary failures. Skipped by the ordinary test commands, which stay offline. |
| Commit message format | `scripts/check-commit-msg.ps1` (Conventional Commits + `#N` issue reference + commit type matches branch) | Enforced in `commit-msg` hook and PR CI (`pr-title` / commit check). |
| Step check | `scripts/check-step.ps1` (`Step: <step>` trailer validated against changed file paths) | Enforced in `commit-msg` hook and PR CI (`step-check`). |
| Document format | `rumdl` | Pure Rust Markdown linter compatible with markdownlint rules; covers `.docs/**/*.md` and root `*.md`. |
| AI simplification | Independent subagent running `review-simplify.md` | Runs before opening a PR. |
| AI review | Independent subagent running `review-correctness.md` at level `max` | Runs before opening a PR. |
| AI security review | Independent subagent running `review-security.md` | Runs before opening a PR. |

## Tests

### Enabled Subjects and Tools

| Subject | Status | Tools | What It Verifies |
|---|---|---|---|
| Unit | Enabled | `cargo-nextest`, `rstest`, `mockall`, `proptest`, `cargo-llvm-cov` | Pure domain logic in `audex-core` (state machine, VAD gating, utterance assembly, config validation, filename sanitization). |
| Component | Enabled | Direct2D + WIC WARP offscreen renderer + pixel baseline comparison (`**/__screenshots__/**`) | UI states, English screen text, HiDPI layout, and pixel regression baselines for tray/settings/subtitle rendering using test doubles for audio and inference. |
| Integration | Enabled | `cargo-nextest`, `tempfile` | Cross-crate pipeline (`audex-core` + `audex-audio` resampler, AEC3 bleed/double-talk processor, and mic noise filter + `audex-inference` CPU test double, VAD-gated segmentation, and dual-channel diarizer + transcript storage + config loading) in throwaway directories. |
| Contract | Skipped | — | Not applicable: single standalone desktop executable with no separate services or external API callers. |
| End-to-end (incl. Smoke) | Enabled | `assert_cmd` + real compiled `audex.exe` on Windows | Launches `audex.exe` in a throwaway profile directory, verifying startup migrations, initialization, user journeys, and clean exit (`--smoke` / desktop smoke check). |
| Performance and load | Enabled | `criterion` + sustained audio-replay resource harness | Runs via `/perf-test` manual workflow on GitHub `windows-2025` (`$0`/month) for CPU latency, idle RAM, and idle CPU, plus local `task perf` on the developer's GPU for CUDA/DirectML VRAM and latency verification. |
| Security | Enabled (cases); DAST skipped | `cargo-nextest` security test cases | Verifies zero audio/transcript network calls, zero automatic network calls for ASR profiles, optional add-on packs, or the CUDA runtime pack (auto-download strictly scoped to pinned `Silero VAD v6.3` in `Auto-listen`), ZIP-slip / path-traversal / SHA-256 enforcement for model and CUDA runtime pack installers/importers, zero raw audio files on disk, path traversal/reserved filename sanitization, and malformed file resilience. Web DAST (ZAP/Nuclei) is skipped because Audex exposes no network server or listening port. |
| Migration | Enabled | `cargo-nextest` + `tempfile` | Verifies `previous -> new` upgrade on raw previous-version files, sequential execution order, version/checksum recording, and failure if an already-applied migration changes. |

### Metrics to Test Subjects Mapping

| Metric / Requirement | Verified By |
|---|---|
| Live subtitle latency (`<= 500 ms` streaming / `<= 1.0 s` final) & VAD trigger (`<= 300 ms`) | Performance and load (`criterion` + sustained audio-replay harness on CI CPU & local GPU) |
| Idle RAM (`<= 150 MB`), idle CPU (`<= 2%`), idle VRAM (`0 MB`), profile VRAM tiers | Performance and load (resource harness on CI + local GPU) |
| Zero audio/transcript network upload, scoped Silero VAD auto-download boundary, zero raw audio persisted, safe transcript output path | Security test cases + Integration + SAST/SCA |
| Windows 10/11 x64 compatibility & CPU/GPU fallback | End-to-end & Integration on `windows-2025` CI + local CUDA/DirectML verification |
| English UI text & confirmed screen designs | Component (Direct2D WARP offscreen screenshot baselines) |
| Safe config/state schema upgrades across releases | Migration tests |

### Timings and Local Run Scope

No staging environment exists, so six timings are active. Public GitHub repository standard runner minutes are unlimited (`$0`/month; estimated ~200–400 minutes/month at ~50 PRs/month).

- **Local run scope**: All test subjects run **in full** locally (same commands as CI).

| Check / Test Subject | Before commit | Before push | Before PR | PR CI (Required) | After merge to `main` | Before release |
|---|---|---|---|---|---|---|
| Format (`rustfmt`), Lint (`Clippy` + `cargo-machete`), Secret leaks (`gitleaks`), Doc format (`rumdl`), Workflow config (`actionlint` + `zizmor`) | Yes | — | Yes | Yes | Yes | Yes |
| Commit message format & `step-check` | Yes (`commit-msg`) | — | Yes | Yes | — | Yes |
| Type check (`rustc`), Compile & build | — | Yes | Yes | Yes (incl. `--release`) | Yes (incl. `--release`) | Yes (incl. `.zip` + `.msi`) |
| Architecture rules (`cargo-deny bans` + workspace), Duplicate code (`jscpd`), SCA (`cargo-deny advisories`), Licenses (`cargo-deny licenses`), SAST (`CodeQL`) | — | — | Yes (excl. GitHub CodeQL) | Yes | Yes | Yes |
| Pinned downloads (`task check-pins`) | — | — | Yes | Yes (step in `test-unit`) | Yes | Yes |
| AI simplification, AI review (`max`), AI security review | — | — | Yes | — | — | — |
| `pr-title` & `risk-gate` | — | — | — | Yes | — | Yes |
| Unit tests | — | Yes | Yes | Yes | Yes | Yes |
| Component, Integration, End-to-end, Security cases, Migration | — | — | Yes | Yes | Yes | Yes |
| Desktop Smoke check (`audex.exe --smoke`) | — | — | Yes | Yes | Yes | Yes |
| Performance and load | — | — | — | — | — | Manual `/perf-test` & local `task perf` |

## Review Standards, AI Review, and Risk Rules

- **Pre-PR AI checks**: Independent subagents run `review-simplify.md`, `review-correctness.md` at level **`max`**, and `review-security.md` before every PR is opened.
- **CI AI reviewer**: **None** (zero API key cost or third-party reviewer app; pre-PR AI checks cover every PR).
- **`REVIEW.md` standards** (review language: English):
  1. Strict Cargo workspace layering (`audex-core` zero Win32/WASAPI/ORT dependencies; adapters implement `audex-core` traits; `audex-app` wires adapters only).
  2. Every `unsafe` block (permitted only in FFI/Win32 adapter crates) must include a `// SAFETY:` comment stating the upheld invariant.
  3. Audio capture and transcription code must never write raw audio to disk or initiate network connections.
  4. Never block the Win32 UI message loop or WASAPI capture callback with inference, disk I/O, or long-held locks.
  5. All user-visible strings and errors are concise English; generated `<date> <time> <summary>` filenames sanitize path separators and reserved Windows names.
  6. Never silently swallow errors on audio-device hot-plug switches or transcript file writes.
- **Risk rules (`risk-rules.txt`)** (read from `main`; high beats low; `release/*` is always `risk:high`):
  - **High risk**: `.github/**`, `.githooks/**`, `.claude/**`, `.codex/**`, `.agents/**`, `**/AGENTS.md`, `**/CLAUDE.md`, `**/GEMINI.md`, `REVIEW.md`, `risk-rules.txt`, `Taskfile.yml`, `scripts/**`, `deny.toml`, `rustfmt.toml`, `clippy.toml`, `.rumdl.toml`, `.jscpd.json`, `.gitleaks.toml`, `rust-toolchain.toml`, `renovate.json`, `**/__screenshots__/**`, `**/*-snapshots/**`, `**/migrations/**`, `crates/audex-audio/**`, `crates/audex-inference/**`, `crates/audex-core/src/storage/**`, `installer/**`, `**/.env*`.
  - **Low risk**: `.docs/**`, `**/*.md`, `**/*.txt`, `LICENSE`.
  - **Medium risk**: Everything else.

## Dependency Updates

- **Tool**: **Renovate** via the free **Mend Renovate Community Cloud** GitHub App (`renovate.json`), with GitHub **Dependabot security alerts** kept enabled (and Dependabot version updates kept off to avoid duplicate PRs).
- **Coverage**: Cargo crates (`Cargo.toml` / `Cargo.lock`), `rust-toolchain.toml`, GitHub Actions pinned by commit SHA (`helpers:pinGitHubActionDigests`), and custom regex managers for pinned CLI tool versions in workflows/`Taskfile.yml`.
- **Commit and PR title convention**: `fix(deps): ...` for production runtime dependencies; `chore(deps): ...` for dev-dependencies, Rust toolchain, GitHub Actions, and CI/linting tools (no issue number, no `Step:` trailer).

## Platform Settings, Apps, Environment Variables, and Secrets

### GitHub Repository & Branch Rules (`main` Ruleset)

- Enforced natively on the public repository `juanchaopan/audex` (free on GitHub Free for public repos):
  - Require pull request before merging (no direct pushes to `main`).
  - Allowed merge method: **Squash merge only** (linear history).
  - Require branches to be up to date before merging.
  - Require conversation resolution before merging.
  - Block force pushes and branch deletion on `main`.
  - Required status checks: `step-check`, `pr-title`, `risk-gate`, and all PR CI static-check/build/test jobs.
- **Remote issue branches**: Kept forever after merge (`delete_branch_on_merge: false`).

### Platform Apps

- **Mend Renovate Community Cloud GitHub App** (free) — installed on `juanchaopan/audex` during scaffold.

### Environment Variables and Secrets

- **Custom secrets**: None required (no CI AI reviewer API key, no cloud deployment credentials, no external test accounts). Built-in `GITHUB_TOKEN` with least-privilege job permissions handles PR risk labeling, `risk-gate`, CodeQL SARIF upload, and GitHub Releases asset publishing.
- **External test accounts**: None.

Last changed: #44 (2026-12-29)
