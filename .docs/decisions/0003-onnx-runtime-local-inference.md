# ADR 0003: ONNX Runtime (`ort`) Unified Local Inference and User-Selectable GPU Tiers

## Context

Audex must run local speech-to-text on Windows 10/11 x64 across NVIDIA CUDA and vendor-neutral discrete GPUs (DirectML) with CPU fallback, minimize latency, allow users to choose between English-only and multilingual models sized to their GPU VRAM, and keep overlapping multi-speaker speech and local filename summary generation open for early empirical validation.

## Options Compared

1. **`ort` (ONNX Runtime Rust bindings: CUDA + DirectML + CPU)**, with concrete ASR models, overlapping speech / remote diarization, and local summary deferred to an early `spike` issue.
2. **Dual runtime: `ort` + `whisper-rs` (`whisper.cpp` CUDA + Vulkan + CPU)**: Adds GGML quantized Whisper support, but requires MSVC C++ / CMake build tooling and doubles native runtime packaging.
3. **`sherpa-rs` (`sherpa-onnx` C API wrapper)**: Built-in ASR/VAD/diarization pipelines, but smaller Rust wrapper ecosystem and less control over runtime upgrades and execution providers.

## Decision

Standardize on **`ort` (ONNX Runtime)** supporting CUDA, DirectML, and CPU execution providers, expose **user-selectable model profiles** categorized by speed mode (streaming vs. chunked), language (English-only vs. multilingual), and VRAM tier (`<= 300 MB` / `<= 600 MB` / `<= 2 GB`), and defer concrete model selection, overlapping speech handling, and local filename summarization to an early `spike` issue.

## Reasons

- One unified native runtime covers NVIDIA CUDA, AMD/Intel/NVIDIA DirectML, and CPU fallback without requiring local C++/CMake compilation.
- Supports the entire target local speech pipeline (Silero VAD, streaming Zipformer, SenseVoice, Moonshine, Whisper-ONNX, speaker embeddings, lightweight summarizers).
- Model tiers let users match accuracy and language coverage to their own GPU instead of hard-coding a single VRAM target.
- Preserves flexibility until the early spike validates overlapping speech accuracy empirically.

## Costs

- Requires bundling or loading ONNX Runtime shared libraries and handling execution-provider fallback cleanly.
- GGML-only models are excluded unless a later spike proves they are necessary.

## When to Revisit

- Immediately upon completing the early overlapping-speech and model-evaluation `spike` issue, if ONNX-format models cannot meet accuracy or latency targets compared to `whisper.cpp` or another runtime.

Last changed: #1 (2026-12-13)
