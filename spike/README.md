# Spike #3 — Local ONNX ASR, Overlapping Speech, and Filename Summarization Harness

Experimental benchmark harness for GitHub issue `#3` on branch `scratch/3-evaluate-onnx-asr-models` (never merged into `main`).

## Contents

- `ort-probe/` — Standalone Rust `ort 2.0.0-rc.15` (`load-dynamic`) probe testing:
  - Dynamic ONNX Runtime loading across CPU, DirectML, and CUDA on Windows x64.
  - Silero VAD `v6.3` onset latency, idle WorkingSet RAM, and idle CPU% (including thread-pool spin-wait diagnosis).
  - GPU VRAM allocation and post-`drop(Session)` retention behavior on CUDA and DirectML.
  - Pure-Rust zero-VRAM extractive filename summarizer with CJK tokenization and Windows reserved-name sanitization.
- `bench/` — Python benchmark scripts (isolated `uv` environments for `onnxruntime-gpu 1.23.2` and `onnxruntime-directml 1.24.4`):
  - `generate_corpus.py` — Deterministic 16 kHz mono test corpus (Windows SAPI David/Zira dialogues + LibriSpeech/SenseVoice real human English/Mandarin/Japanese clips + 50% and 100% overlapping mixtures).
  - `bench_asr.py`, `_probe_whisper.py` — ASR catalog benchmarking across CPU, CUDA, and DirectML.
  - `bench_overlap.py`, `_probe_sep.py` — Direct ASR vs. `Conv-TasNet` / `MossFormer2` speech separation and `Pyannote Segmentation 3.0 + 3D-Speaker` remote diarization.
  - `bench_summary.py`, `summary_samples.json` — Filename summarization comparison (Rust extractive vs. `flan-t5-small-int8` vs. `SmolLM2-135M-Instruct-int8`).
- `results/` — Captured raw JSON benchmark results (`overlap_results.json`, `summary_cpu.json`).

## Test Machine

- **CPU**: AMD Ryzen 9 7940HS (8C/16T), 31.2 GB RAM
- **GPU**: NVIDIA GeForce RTX 4080 Laptop GPU (12 GB VRAM, Driver 555.97 / CUDA 12.5) + AMD Radeon 780M iGPU
- **OS**: Windows 11 x64
- **Rust**: `1.100.1`, `ort 2.0.0-rc.15` (`load-dynamic`, `cuda`, `directml`)
- **ONNX Runtime**: `onnxruntime-directml 1.24.4` (23.9 MB) and `onnxruntime-gpu 1.23.2` (CUDA 12 + cuDNN 9; note `1.32.0` requires CUDA 13)
