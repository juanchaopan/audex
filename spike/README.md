# Spike #21 — Whisper Base FP32 DirectML & CUDA Pre-Flight Probe

Reproducible benchmark and pre-flight probe on `scratch/21-whisper-directml-cuda` evaluating
`onnx-community/whisper-base` FP32 (`encoder_model.onnx` + `decoder_model_merged.onnx`) on
Audex's bundled `onnxruntime-directml 1.24.4` runtime (`DirectML.dll 1.15.4`) and verifying
CUDA provider DLL pre-flight detection against `Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4`.

## Reproduction

1. Fetch bundled DirectML runtime (if not already present in `target/ort-runtime/`):

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\fetch-ort-directml.ps1
   ```

2. Prepare 16 kHz mono English, Mandarin, and Japanese test WAVs:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File spike\prepare_audio.ps1
   ```

3. Build the standalone Rust probe (uses Audex's `audex-inference` DSP/tokenizer and `ort 2.0.0-rc.15`):

   ```powershell
   cargo build --release --manifest-path spike\whisper-dml-probe\Cargo.toml --target-dir target
   ```

4. Run the DirectML / Hybrid / CPU benchmark matrix with per-process `nvidia-smi` VRAM sampling:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File spike\run_benchmarks.ps1
   ```

5. Run the CUDA pre-flight check against `Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4`:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File spike\test_cuda_preflight.ps1
   ```

Measured raw JSON/text outputs are saved in `spike/results/`.
