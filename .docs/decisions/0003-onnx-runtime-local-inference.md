# ADR 0003: ONNX Runtime (`ort`) Unified Local Inference, Per-Profile EP Routing, and Pinned Model Catalog

## Context

Audex must run local speech-to-text on Windows 10/11 x64 across NVIDIA CUDA and vendor-neutral discrete GPUs (DirectML) with CPU fallback, minimize latency, allow users to choose between English-only and multilingual models sized to their GPU VRAM, and handle overlapping remote multi-speaker speech. Spike `#3` benchmarked candidate ONNX Runtime builds, execution providers, VAD, ASR, remote diarization, and overlap separation models on Windows 11 x64 with Rust `ort 2.0.0-rc.15`.

## Options Compared

### Runtime Packaging
1. **Bundle `onnxruntime-directml 1.24.4` (`onnxruntime.dll` + `DirectML.dll`, ~23.9 MB) loaded via `ort` `load-dynamic`**, with opt-in user-installed CUDA EP and automatic CPU fallback.
2. **Bundle CPU-only ONNX Runtime (~12 MB)**: Smaller installer, but disables GPU acceleration for `Conv-TasNet` overlap separation and GPU Whisper.
3. **Bundle CUDA + cuDNN alongside DirectML (~1.8 GB)**: Out-of-the-box CUDA on matching NVIDIA drivers, but bloats the installer to ~1.8 GB and fails on older driver versions (e.g., CUDA 13 DLLs fail on CUDA 12.5 drivers).

### Overlapping Remote Speech & Diarization
1. **Two-stage overlap-gated pipeline**: CPU `pyannote-segmentation-3-0` int8 (MIT, 1.5 MB) + `3dspeaker_eres2net_base` (Apache-2.0, 37.7 MB) for remote speaker diarization (`Remote 1` / `Remote 2`) and overlap detection, gating optional user-downloaded `convtasnet-libri2mix-16k-onnx` (CC-BY-SA-4.0, 19.2 MB, attribution in UI) triggered only during detected 2-speaker overlaps (with `[Overlap]` fallback when uninstalled or >2 speakers).
2. **Direct single-stream ASR without separation**: Erased one speaker completely (`0.0%` word recall) on simultaneous 2-speaker mixtures in Spike `#3`.
3. **Always-on `MossFormer2` separation**: Rejected in Spike `#3` (43x slower on CUDA, +1,231 MB VRAM, 12 s on CPU, crashes on DirectML).

## Decision

1. **Runtime & Per-Profile EP Routing**: Standardize on `ort` (`load-dynamic`) bundling **`onnxruntime-directml 1.24.4`** (~23.9 MB) with opt-in CUDA EP (guarded by the cached 5-step pre-flight check in ADR `0017`) and automatic CPU fallback. Route dynamic INT8 models (`Zipformer`, `Moonshine`, `SenseVoice`, `Whisper int8`, `Parakeet int8`) and lightweight CPU models (`Silero VAD v6.3` with 1 thread and spin-wait disabled, `pyannote-segmentation-3-0`, `3dspeaker_eres2net_base`) to `CPUExecutionProvider`; route standard FP32/FP16 graphs (`Conv-TasNet`) to DirectML or opt-in CUDA with CPU fallback; route FP32 `Whisper` (`whisper-base-fp32-gpu`) to Hybrid `DirectML (HighPerformance)` Encoder + `CPU` Decoder on bundled DirectML, or full `CUDA` Encoder + Decoder when CUDA pre-flight passes, with `CPU` fallback (see ADR `0017` and Spike `#21`).
2. **Pinned VAD**: `snakers4/silero-vad` `v6.3` (`silero_vad_16k_op15.onnx`, 1.2 MB, MIT).
3. **Pinned ASR Catalog** (all Hugging Face revisions pinned by commit SHA and verified by SHA-256 on download/import):
   - **Ultra-light (`<= 300 MB`)**: Streaming Zipformer EN (`Apache-2.0`), Streaming Zipformer EN/ZH (`Apache-2.0`), Moonshine Base EN (`MIT`), SenseVoice CJK+EN (`FunAudioLLM` with attribution), Whisper Base int8 99-lang (`Apache-2.0 / MIT`).
   - **Balanced (`<= 600 MB`)**: Parakeet-TDT 0.6B v3 int8 25-EU-lang (`CC-BY-4.0`).
   - **High-accuracy (`<= 2 GB`)**: Whisper Base FP32 (`Hybrid DirectML Encoder + CPU Decoder` / opt-in `CUDA` / `CPU` fallback) & optional Whisper Large-v3-Turbo (`Apache-2.0 / MIT`).
4. **Overlapping Speech & Remote Diarization**: Adopt the two-stage overlap-gated pipeline (`pyannote-segmentation-3-0` + `3dspeaker_eres2net_base` on CPU; optional `Conv-TasNet` on DirectML/CUDA/CPU during detected 2-speaker overlaps; `[Overlap]` graceful degradation).

## Reasons

- Avoids ~1.8 GB CUDA bloat and driver-version breakage while delivering out-of-the-box GPU acceleration on NVIDIA, AMD, and Intel via DirectML.
- Per-profile EP routing eliminates DirectML dynamic-INT8 crashes/token loops and CUDA INT8 Memcpy slowdowns discovered in Spike `#3`, while achieving 11–20x real-time on CPU with `0 MB` VRAM.
- Two-stage overlap-gated separation achieved `100.0%` real-speech recall (`0.000` WER) during simultaneous 2-speaker overlap while keeping non-overlapping audio fast on CPU.

## Costs

- Adds ~23.9 MB (`onnxruntime.dll` + `DirectML.dll`) to release `.zip` and `.msi` packages.
- Requires maintaining per-model feature extractors/decoders and displaying third-party model license attributions (`CC-BY-SA-4.0`, `CC-BY-4.0`, `FunAudioLLM`) in the catalog UI.

## When to Revisit

- If a future `onnxruntime-directml` release fixes `DynamicQuantizeLinear` / `MatMulInteger` correctness and performance on GPU, or if ONNX Runtime provides a lightweight cross-driver CUDA distribution.

Last changed: #22 (2026-12-15)
