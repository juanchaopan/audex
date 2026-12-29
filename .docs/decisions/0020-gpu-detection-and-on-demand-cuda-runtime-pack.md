# ADR 0020: Dynamic DXGI GPU Probing, Isolated On-Demand CUDA Runtime Pack, and CUDA `IoBinding` KV-Cache

## Context

Issue `#38` adds real-time GPU adapter and execution provider availability detection to Audex Settings and lets NVIDIA GPU users explicitly install, offline-import, or delete an isolated on-demand CUDA runtime pack (`%LOCALAPPDATA%\Audex\runtimes\cuda\`) without bloating Audex's default ~24 MB DirectML `.msi`/`.zip` installers or modifying system `PATH` / `C:\Program Files\Audex\`. Spike `#37` verified the exact login-free upstream archives, minimal 14-DLL footprint, isolated worker loading mechanics (`SetDllDirectoryW` + fixed Step 5 pre-flight), and real RTX 4080 benchmarks showing `IoBinding` GPU-resident KV-cache cuts `Whisper Large v3` CUDA decoding latency by `2.4×` (`3.7×–5.4×` faster than Hybrid DirectML+CPU).

## Options Compared

### 1. Archive Extraction for the 5 Pinned CUDA Runtime Pack Archives

1. **Pure-Rust `zip` crate (`deflate-flate2-zlib-rs`, MIT, zero C/C++ build dependencies) in `audex-inference` (Chosen)**:
   - Streams only the 14 exact allowlisted `.dll` basenames directly out of verified `.nupkg` / `.zip` archives into a staging directory while computing per-DLL SHA-256 digests, skipping unused files such as `cudnn_adv64_9.dll` (`269.36 MiB`) and SDK headers, with strict zip-slip path validation and clean cancellation/testing in Rust.
2. **PowerShell / .NET `System.IO.Compression` subprocess**:
   - Zero new Cargo crates, but spawns external Windows processes, weakens streaming progress/cancellation and security testability, and complicates allowlisted single-entry extraction.

### 2. Local GPU Hardware & Provider Detection

1. **Native Win32 DXGI (`Win32_Graphics_Dxgi` feature on existing `windows` crate in `audex-inference`) + `nvcuda.dll` / DirectML / isolated CUDA pack probes (Chosen)**:
   - Zero new external crates, sub-millisecond hardware enumeration (`CreateDXGIFactory1` -> `EnumAdapters1`, filtering out `DXGI_ADAPTER_FLAG_SOFTWARE` / WARP adapters), accurate vendor ID (`0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel), adapter name, and dedicated VRAM reporting, cleanly abstracted behind `audex-core` data models for deterministic tests.
2. **WMI / PowerShell (`Get-CimInstance Win32_VideoController`) subprocess**:
   - Slower startup/Settings open, less reliable on hybrid laptop GPUs, and requires spawning external processes.

### 3. Rebuildable CUDA Runtime Pack Storage & `Rebuild Cache` Boundary

1. **Keep `%LOCALAPPDATA%\Audex\runtimes\cuda\` separate from `Rebuild Cache` (Chosen)**:
   - Stores the 14 verified DLLs (~`1,983.55 MiB`) + `manifest.json` as rebuildable/user-deletable data independent of `%LOCALAPPDATA%\Audex\models\`. Clearing model caches via `Rebuild Cache` / `--rebuild-cache` never accidentally destroys a `1.50 GiB` CUDA download; users remove the CUDA pack explicitly via its dedicated `Delete` button in Settings. No `V3` `config.toml` migration is required (`V2` `execution_provider` already supports `auto`, `directml`, `cuda`, and `cpu`).
2. **Wipe `%LOCALAPPDATA%\Audex\runtimes\cuda\` together with `%LOCALAPPDATA%\Audex\models\` inside `Rebuild Cache`**:
   - Simpler single reset action, but risks accidental loss of a multi-archive CUDA runtime download when users only want to reset cached ONNX models.

### 4. CUDA Whisper Decoder KV-Cache Strategy & Step 5 Pre-Flight Fix

1. **Include ORT `IoBinding` GPU-resident KV-cache for CUDA Whisper decoding + Spike `#37` worker isolation & Step 5 pre-flight fix in `#38` (Chosen)**:
   - Keeps `encoder_hidden_states` and `past_key_values`/`present` tensors in `AllocationDevice::CUDA` memory during CUDA Whisper decoding (copying only `logits` to CPU), delivering `748–2,200 ms` total latency on `Whisper Large v3` (`3.7×–5.4×` faster than Hybrid DirectML+CPU) and `170–481 ms` on `Whisper Base` with `7/7` exact token parity and `0 MiB` idle VRAM on worker exit.
   - Refines ADR `0017` Step 5 pre-flight to probe `nvcuda.dll` + each resolved Step 4 CUDA/cuDNN dependency DLL via `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` + `FreeLibrary` (never calling `LoadLibraryExW` directly on `onnxruntime_providers_cuda.dll` before `Provider_SetHost()`).
   - Uses worker-only `SetDllDirectoryW(cuda_dir)` when `--inference-worker` runs with `Auto`/`CUDA` and a verified pack (leaving `DirectML`, `CPU`, and the resident parent process on bundled `exe_dir\onnxruntime.dll`), with automatic parent respawn onto bundled `DirectML` if an `Auto`-mode CUDA worker fails GPU initialization.
2. **Defer `IoBinding` to a follow-up issue**:
   - Smaller initial diff, but leaves `Whisper Large v3` CUDA `2.4×` slower (`1,630–4,994 ms`) and `Whisper Base` CUDA slower than Hybrid DirectML+CPU.

## Decision

1. Add the pure-Rust `zip` crate (`deflate-flate2-zlib-rs`, MIT) to `audex-inference` for zip-slip-safe, SHA-256-verified allowlisted extraction of the 5 pinned upstream CUDA runtime pack archives (`Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4` + NVIDIA `cuda_cudart 12.8.90`, `libcublas 12.8.4.1`, `libcufft 11.3.3.83`, `cudnn 9.10.2.21`) into `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
2. Enable `Win32_Graphics_Dxgi` on the existing `windows` crate in `audex-inference` to probe local hardware GPU adapters alongside DirectML, `nvcuda.dll`, and isolated CUDA pack readiness, backed by pure-Rust domain models and manifest specs in `audex-core`.
3. Keep `%LOCALAPPDATA%\Audex\runtimes\cuda\` separate from model `Rebuild Cache` (`--rebuild-cache`), with dedicated `Install` / `Import Offline Folder…` / `Delete` lifecycle controls in Settings and zero `config.toml` schema bump.
4. Adopt worker-only `SetDllDirectoryW(cuda_dir)`, strict `Auto`/`CUDA` vs. `DirectML`/`CPU` runtime separation with `Auto`-mode parent fallback respawn, the refined Step 5 CUDA pre-flight check (updating ADR `0017`), and ORT `IoBinding` GPU-resident KV-cache for CUDA Whisper decoding in `#38`.

## Reasons

- Keeps the default `.msi` and `.zip` installers lightweight (~24 MB DirectML) and 100% MIT-licensed while giving NVIDIA users a one-click, zero-UAC, license-compliant path to full-CUDA `Whisper Large v3` performance (`3.7×–5.4×` faster than DirectML+CPU, `0 MiB` idle VRAM).
- Complies strictly with NVIDIA's CUDA and cuDNN EULAs (no bundling or re-hosting; direct official CDN download upon explicit user action with clear license notice; isolated `%LOCALAPPDATA%\Audex\runtimes\cuda\` access without mutating system `PATH`).
- Preserves strict Cargo workspace layering (`audex-core` stays `#![deny(unsafe_code)]` with zero Win32/ORT deps) and adds only one permissive MIT pure-Rust crate (`zip`).

## Costs

- Adds one pure-Rust dependency (`zip` + its `flate2`/`zlib-rs` deflate stack) to `audex-inference`, and enables `Win32_Graphics_Dxgi` on `windows` in `audex-inference`.
- Maintains pinned SHA-256 manifests for 5 upstream archives and 14 extracted DLLs, plus `IoBinding` CUDA decoder code alongside the existing CPU/DirectML Whisper decoder path.

## When to Revisit

- When upgrading `onnxruntime-directml` / `onnxruntime-gpu` beyond `1.24.4`, re-verify the minimal PE-imported and runtime-loaded CUDA/cuDNN DLL list and update the pinned SHA-256 manifest in `audex-core`.
- If a future `onnxruntime-directml` release resolves merged KV-cache `If` subgraph issues and closes the performance gap with CUDA `IoBinding`, revisit whether the optional CUDA runtime pack remains necessary.

Last changed: #42 (2026-12-28)
