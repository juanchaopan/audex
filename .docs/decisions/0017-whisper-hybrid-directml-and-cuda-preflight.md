# ADR 0017: Whisper FP32 Hybrid DirectML Encoder + CPU Decoder Routing and 5-Step CUDA Pre-Flight

## Context

In `v0.4.0`, selecting `Multilingual 99-Lang GPU` (`whisper-base-fp32-gpu`, using `onnx-community/whisper-base` `encoder_model.onnx` + `decoder_model_merged.onnx`) attempted `CUDAExecutionProvider` on default `onnxruntime-directml 1.24.4` installations, failing with raw C++ `provider_bridge_ort` load errors and falling back to CPU (~610–1,008 ms, exceeding the `<= 1.0 s` finalized latency target on longer utterances). Spike `#21` benchmarked `onnx-community/whisper-base` FP32 across CPU, DirectML, Hybrid DirectML+CPU, and user-installed `Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4` on Windows x64 (`RTX 4080 Laptop GPU`, `onnxruntime-directml 1.24.4`, `DirectML.dll 1.15.4`, `ort 2.0.0-rc.15`).

## Options Compared

### `whisper-base-fp32-gpu` Execution Provider Routing

1. **Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder on bundled DirectML, with full `CUDA` when pre-flight passes and `CPU` fallback**:
   - Encoder on DirectML (`PerformancePreference::HighPerformance`, `memory_pattern = false`, `parallel_execution = false`) ran ~17× faster than CPU (~25 ms vs. ~410 ms), reducing total utterance time to `221–575 ms` (`RTF 0.031–0.059`) with `100%` bit-for-bit token match across 21/21 runs (EN, ZH, JA, silence), `+386 MiB` active VRAM, and `0 MiB` idle VRAM on worker exit.
   - Merged KV-cache decoder (`decoder_model_merged.onnx`) stays on CPU because DirectML corrupts step 1+ (`use_cache_branch = true` `If` subgraph) into `NaN` logits and 224-token garbage loops, while disabling KV-cache on DirectML is 9.3× slower than CPU.
2. **Opt-in CUDA only with CPU fallback (no DirectML encoder)**:
   - Zero DirectML VRAM on default installs, but remains CPU-bound (`610–1,008 ms`) unless the user manually installs ~1.8 GB of ONNX Runtime GPU + CUDA/cuDNN libraries.
3. **Full DirectML (both Encoder and Decoder)**:
   - Rejected by Spike `#21`: `NaN` logits and 224-token garbage loops with KV-cache enabled, or 9.3× slower quadratic decode without KV-cache.

### CUDA Execution Provider Pre-Flight Strategy

1. **Cached (`OnceLock`) 5-step pre-flight check in `audex-inference`**:
   - Step 1: `ort::ep::CUDA::is_available()` (`GetAvailableProviders()`) immediately short-circuits on bundled `onnxruntime-directml` without invoking `provider_bridge_ort`.
   - Step 2: Verify sibling `onnxruntime_providers_shared.dll` and `onnxruntime_providers_cuda.dll` exist beside the resolved `onnxruntime.dll`.
   - Step 3: Verify `nvcuda.dll` is resolvable in system/search directories.
   - Step 4: Version-agnostic pure-Rust seek-based PE Import Directory scan (~4 KB read, never loading the ~275 MB DLL into RAM) verifying all imported `cudart*`, `cublas*`, `cufft*`, `cudnn*`, and `nvrtc*` DLLs exist in `[ort_dir, %CUDA_PATH%\bin, %PATH%, System32]` (avoiding hardcoded `ort::ep::cuda::CUDA_DYLIBS`, which lists CUDA 13 DLLs in `ort 2.0.0-rc.15` while ORT 1.24.4 imports CUDA 12 / cuDNN 9).
   - Step 5: Final Win32 loader probe via `LoadLibraryExW(canonical_abs_path_without_verbatim_prefix, None, LOAD_WITH_ALTERED_SEARCH_PATH)` + `FreeLibrary`.
   - Adds zero new third-party crates (enables `Win32_System_LibraryLoader` on the existing `windows` dependency in `audex-inference`).
2. **Minimal check (`CUDA::is_available()` + sibling DLL existence only)**:
   - Simpler, but fails at session creation with raw C++ `provider_bridge_ort` paths when a user has ONNX Runtime GPU installed without matching CUDA/cuDNN runtime DLLs.

## Decision

1. Route `whisper-base-fp32-gpu` to **Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder** on the bundled `onnxruntime-directml 1.24.4` runtime (with full `CUDA` Encoder + Decoder when CUDA pre-flight passes, and automatic `CPU` fallback on unexpected GPU errors). Never route `decoder_model_merged.onnx` to DirectML.
2. Guard every `CUDAExecutionProvider` registration in `audex-inference` behind the **cached (`OnceLock`) 5-step pre-flight check** using a pure-Rust seek-based PE Import Directory parser and Win32 `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)`.

## Reasons

- Delivers out-of-the-box GPU acceleration for `Multilingual 99-Lang GPU` on Windows x64 without bundling ~1.8 GB of CUDA/cuDNN libraries, meeting both `<= 1.0 s` finalized latency and `<= 2 GB` active / `0 MB` idle VRAM metrics.
- Eliminates raw C++ `provider_bridge_ort` load errors on default DirectML installs and produces concise, actionable missing-DLL diagnostics for opt-in CUDA users.
- Requires zero new external Rust crate dependencies and preserves strict Cargo workspace layering (`audex-core` remains `#![deny(unsafe_code)]` with zero Win32/ORT dependencies).

## Costs

- Enables the `Win32_System_LibraryLoader` feature on the existing `windows` crate in `audex-inference`, adding one small `unsafe` FFI wrapper (`LoadLibraryExW` / `FreeLibrary` with `// SAFETY:` justification).
- Maintains a small (~100-line) pure-Rust PE32/PE32+ Import Directory reader in `audex-inference`.

## When to Revisit

- If a future `onnxruntime-directml` release fixes DirectML execution of merged KV-cache `If` subgraphs with dynamic shapes `[1, num_heads, past_seq, head_dim]` and matches or beats CPU per-token latency.
- If ONNX Runtime exposes a structured public pre-flight API that reports missing CUDA/cuDNN dependencies without failing inside `provider_bridge_ort`.

Last changed: #22 (2026-12-15)
