# ADR 0019: High-Accuracy English and Large-GPU ONNX ASR Catalog Expansion

## Context

Audex currently ships seven pinned ONNX ASR profiles focused on low-VRAM and CPU-friendly operation (`Ultra-light <= 300 MB`, `Balanced <= 600 MB`, and `High-accuracy <= 2 GB`). Users who prioritize maximum English transcription accuracy or who have larger discrete GPUs (4–8+ GB VRAM) want optional high-accuracy ONNX ASR profiles—specifically `NVIDIA Parakeet-TDT 0.6B v2`, `Distil-Whisper Large v3.5`, `Whisper Large v3`, and `NVIDIA Canary 1B v2`—selectable from `Settings -> Models` without removing any existing lightweight profiles, changing the default profile, adding non-ONNX runtimes, or breaking `V2` `config.toml` compatibility or `0 MB` idle VRAM release.

## Options Compared

1. **Optional `LargeGpu` (`large_gpu`) VRAM tier + FP32 Hybrid GPU for Whisper Large profiles + INT8 CPU-default / opt-in GPU for Parakeet v2 & Canary 1B v2 (Chosen)**:
   - Extends `ModelTier` with `LargeGpu` (`large_gpu`) while preserving all existing `V1` and `V2` `config.toml` files without a `V3` schema migration.
   - `parakeet-tdt-0.6b-v2-int8` (`istupakov/parakeet-tdt-0.6b-v2-onnx`, `CC-BY-4.0`, ~616 MiB): reuses `ParakeetTdtModel` in `Balanced (<= 600 MB)`, `CPU` default in `Auto` mode with explicit `CUDA`/`DirectML` opt-in and CPU fallback.
   - `canary-1b-v2-int8` (`istupakov/canary-1b-v2-onnx`, `CC-BY-4.0`, ~1.00 GiB, plus pinned `nemo128.onnx`): adds a FastConformer encoder + Transformer decoder (`decoder_mems` packed KV cache, pure `f32` I/O) runner in `audex-inference` under `High-accuracy (<= 2 GB)`, `CPU` default in `Auto` mode with explicit `CUDA`/`DirectML` opt-in and CPU fallback.
   - `distil-whisper-large-v3.5-fp32-gpu` (`distil-whisper/distil-large-v3.5-ONNX`, `MIT`, ~2.89 GiB, `Large GPU (<= 4 GB)`) and `whisper-large-v3-fp32-gpu` (`onnx-community/whisper-large-v3-ONNX`, `MIT`, ~5.75 GiB, `Large GPU (<= 8 GB)`): reuse Audex's 128-bin Mel Whisper runner and proven Spike `#21` Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder routing (full `CUDA` when 5-step CUDA pre-flight passes, or `CPU` fallback; never routing `decoder_model_merged.onnx` to `DirectML`).
   - Zero new Cargo dependencies (`f32` I/O only, no `half` crate needed).
2. **FP16 ONNX exports for Whisper Large and Canary 1B v2**:
   - Cuts download size roughly in half, but mixed FP16 exports require `float16` KV-cache/embedding tensor support (adding the `half` crate / `ort` `half` feature) and fall back poorly on x86 CPUs lacking native FP16 instructions.
3. **INT8-only CPU exports for all four models**:
   - Avoids external `.onnx_data` weights and keeps downloads smaller, but leaves large discrete GPUs unutilized in `Auto` mode for `Distil-Whisper Large v3.5` and `Whisper Large v3`.
4. **Reuse `ModelTier::HighAccuracy` for large-GPU profiles instead of adding `ModelTier::LargeGpu`**:
   - Avoids adding a new enum variant, but conflates `<= 2 GB` modest-GPU profiles with `<= 4 GB` / `<= 8 GB` large-GPU profiles in persisted `config.toml` metadata.

## Decision

Extend `ModelTier` with `LargeGpu` (`large_gpu`) in `V2` `config.toml`, add `parakeet-tdt-0.6b-v2-int8` (Balanced INT8) and `canary-1b-v2-int8` (High-accuracy INT8, FastConformer + Transformer AED runner) with `CPU` default and opt-in GPU override, and add `distil-whisper-large-v3.5-fp32-gpu` (`Large GPU (<= 4 GB)`) and `whisper-large-v3-fp32-gpu` (`Large GPU (<= 8 GB)`) using FP32 Hybrid `DirectML` Encoder + `CPU` Decoder / opt-in `CUDA` / `CPU` fallback routing with 128-bin Mel spectrograms and zero new Cargo dependencies.

## Reasons

- Delivers significantly higher English and multilingual transcription accuracy for users with larger discrete GPUs while keeping all existing lightweight profiles, default `streaming-bilingual-zh-en` profile, and `0 MB` idle VRAM worker isolation unchanged.
- Reuses proven Spike `#21` Hybrid DirectML+CPU and cached 5-step CUDA pre-flight routing so every profile works cleanly out of the box on Windows without raw `provider_bridge_ort` errors or DirectML KV-cache `NaN` loops.
- Keeps the Rust workspace dependency graph unchanged (`0` new crates) and preserves full backward compatibility with existing `V1`/`V2` `config.toml` files.

## Costs

- Adds a new FastConformer + Transformer AED ONNX runner (`CanaryAedModel`) in `audex-inference` alongside the existing Whisper and Parakeet runners.
- Large FP32 Whisper profiles require multi-gigabyte user-initiated downloads (`~2.89 GiB` and `~5.75 GiB`, including external `.onnx_data` files stored flat in the profile directory and verified by SHA-256).

## When to Revisit

- If ONNX Runtime's `DirectML` provider fixes KV-cache `If`-subgraph `NaN` corruption and gains reliable native FP16 CPU fallback, evaluate offering FP16 Whisper Large / Canary variants to reduce disk and VRAM footprint.

Last changed: #31 (2026-12-21)
