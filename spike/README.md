# Spike #37 — On-Demand CUDA Runtime Distribution, Isolated Worker Loading, and Whisper Large v3 GPU Benchmark

Reproducible prototype and benchmark artifacts for GitHub issue `#37` on branch `scratch/37-cuda-runtime-spike`.

## Contents

- `install_cuda_runtime.ps1` — Downloads, SHA-256 verifies, and extracts the pinned official `Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4` + NVIDIA `CUDA 12.8.1` (`cudart 12.8.90`, `cuBLAS 12.8.4.1`, `cuFFT 11.3.3.83`) + `cuDNN 9.10.2.21` DLLs into `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
- `prepare_audio.ps1` — Downloads and synthesizes the 6 speech WAV clips (English, Mandarin, Japanese) reused from Spike `#21`.
- `cuda-bench/` — Standalone Rust harness exercising `audex-inference` directly (`whisper-bench` with both CPU-tensor KV loop and `--gpu-kv-cache` ORT `IoBinding`, plus `worker-e2e` spawning a real `audex.exe --inference-worker` with `CUDA_PATH` and system CUDA `PATH` entries stripped).
- `run_benchmarks.ps1` — Runs the 4-way benchmark matrix (`Whisper Base` & `Whisper Large v3`, Hybrid `DirectML + CPU` vs Full `CUDA`) with continuous `nvidia-smi` VRAM polling.
- `results/` — Raw JSON latency, token ID, loaded DLL, and VRAM outputs for all 6 benchmark runs (`whisper_base_dml_cpu`, `whisper_base_cuda`, `whisper_base_cuda_iobinding`, `whisper_large_v3_dml_cpu`, `whisper_large_v3_cuda`, `whisper_large_v3_cuda_iobinding`).

## Reproducing

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File spike\prepare_audio.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File spike\install_cuda_runtime.ps1
cargo build --release -p audex-app
cargo build --release --manifest-path spike/cuda-bench/Cargo.toml
powershell -NoProfile -ExecutionPolicy Bypass -File spike\run_benchmarks.ps1
```
