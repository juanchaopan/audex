# Audex — Data Design

## 1. Versioned Configuration (`%APPDATA%\Audex\config.toml`)

`config.toml` is migrated sequentially from `V1` to `V2` by `audex-core/src/migrations/v2.rs`.

### `V2` Schema Fields

| Field | Type | Required | Default | Validation / Constraints | Error Message |
|---|---|---|---|---|---|
| `version` | `u32` | Yes | `2` | `1..=2` (migrated to `2` at startup) | `Unsupported config version {found}; expected 1..=2.` |
| `listening_mode` | enum (`voice_activated` \| `always_on`) | Yes | `voice_activated` | Must be valid enum variant | `Invalid listening mode.` |
| `output_dir` | optional `PathBuf` | No | `None` (resolves at runtime to `%USERPROFILE%\Documents\Audex Transcripts`) | Local path only; non-empty; no UNC/device prefixes (`\\server\...`, `\\?\UNC\...`, `\\.\...`); no `..` traversal | `Output folder must be a local path and cannot use UNC/device prefixes or parent traversal ('..').` |
| `model_tier` | enum (`ultra_light` \| `balanced` \| `high_accuracy` \| `large_gpu`) | Yes | `ultra_light` | Derived from `active_model_profile` tier | `Invalid model tier.` |
| `active_model_profile` | `String` (catalog profile ID) | Yes | `"streaming-bilingual-zh-en"` | Must match a known ID in the pinned catalog | `Unknown model profile '{id}'.` |
| `execution_provider` | enum (`auto` \| `directml` \| `cuda` \| `cpu`) | Yes | `auto` | Must be valid enum variant | `Invalid execution provider.` |
| `subtitle_font_size` | `u16` (points) | Yes | `12` | `10..=32` | `Subtitle font size must be between 10 and 32 pt.` |
| `launch_at_signin` | `bool` | Yes | `false` | Boolean; synchronizes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex` | `Failed to update Windows sign-in startup setting.` |
| `session_silence_timeout_secs` | `u32` | Yes | `30` | `10..=300` | `Session silence timeout must be between 10 and 300 seconds.` |
| `worker_idle_timeout_secs` | `u32` | Yes | `60` | `15..=600` | `Worker idle timeout must be between 15 and 600 seconds.` |
| `enable_remote_diarization` | `bool` | Yes | `true` | Boolean; enables dual-channel multi-speaker diarization (`Speaker 1`, `Speaker 2`, …) across both `Mic` and `System` channels while preserving the `V2` TOML key name | — |
| `enable_overlap_separation` | `bool` | Yes | `true` | Boolean | — |

### `V1 -> V2` Migration Rules

- Existing `V1` `listening_mode` and `output_dir` values are preserved unchanged.
- Existing `V1` `model_tier` maps to `active_model_profile`:
  - `ultra_light` -> `"streaming-bilingual-zh-en"`
  - `balanced` -> `"parakeet-tdt-0.6b-v3-int8"`
  - `high_accuracy` -> `"whisper-base-fp32-gpu"`
  - `large_gpu` (V2 optional tier, not emitted by legacy V1) -> `"distil-whisper-large-v3.5-fp32-gpu"`
- All new `V2` fields receive their defaults above and `version` becomes `2`.
- `V1` migration script (`0001_initial_config`) and `V2` (`0002_mvp_settings`) remain immutable with their recorded SHA-256 digests in `migrations.toml`. Already-persisted `V2` `config.toml` values (including `enable_remote_diarization`, `subtitle_font_size`, and existing `model_tier` variants) remain valid and untouched on load with no `V2 -> V3` migration; WebRTC AEC3 echo suppression is always active in `audex-audio`.

## 2. Rebuildable Model Cache (`%LOCALAPPDATA%\Audex\models\`)

```text
%LOCALAPPDATA%\Audex\models\
  .audex-cache-marker            # Safety marker required before rebuild_model_cache deletes contents
  silero-vad-v6.3\               # Required for Auto-listen VAD (1.2 MB, MIT)
    manifest.json                # Installed profile ID, pinned revision, verified SHA-256 per file
    silero_vad_16k_op15.onnx
  <profile-id>\                  # One subdirectory per installed ASR or add-on pack
    manifest.json
    <model files & optional external .onnx_data files...>
```

- Active downloads write to `<file>.part` and verify SHA-256 before atomic rename to the final filename. Large multi-gigabyte external-weight artifacts (`encoder_model.onnx_data`, `decoder_model_merged.onnx_data`) are streamed directly into the flat profile directory, rejected as soon as they exceed their pinned `size_bytes` (`u64`), and verified against their pinned `sha256`, so ONNX Runtime resolves external weights cleanly without subdirectories.
- Canceled or failed downloads delete `.part` files immediately without touching existing installed models.
- `Rebuild Cache` removes all subdirectories under a marked model cache directory (`%LOCALAPPDATA%\Audex\models\`) and recreates `.audex-cache-marker`. It intentionally leaves `%LOCALAPPDATA%\Audex\runtimes\cuda\` untouched so clearing model caches does not accidentally delete a CUDA runtime pack that takes a `1.50 GiB` download to restore.
- The speaker diarization add-on retains its catalog directory ID `remote-diarization-pack` so existing user caches remain valid without re-downloading.

## 3. Pinned Model Catalog (from Spikes `#3`, `#21`, & `#31`)

Disk sizes below use binary MiB (`< 1024 MiB` formatted as `MB`) and GiB (`>= 1024 MiB` formatted as `GB` in `Settings -> Models`).

| Profile ID | Display Name | Tier / VRAM | Speed Mode | Languages | Disk Size | License / Attribution | Default EP |
|---|---|---|---|---|---:|---|---|
| `silero-vad-v6.3` | Silero VAD v6.3 (VAD) | System (`0 MB` VRAM) | Streaming (32 ms) | Language-agnostic | 1.2 MB | MIT | CPU (1 thread, no spin) |
| `streaming-bilingual-zh-en` | Streaming Bilingual EN/ZH | Ultra-light (`<= 300 MB`) | Streaming (160 ms) | EN, ZH | 189.1 MB | Apache-2.0 | CPU |
| `streaming-en` | Streaming English | Ultra-light (`<= 300 MB`) | Streaming (160 ms) | English | 69.3 MB | Apache-2.0 | CPU |
| `sense-voice-cjk-en` | Fast Multilingual CJK+EN | Ultra-light (`<= 300 MB`) | Chunked | EN, ZH, JA, KO, YUE | 228.5 MB | FunAudioLLM (attribution in UI) | CPU |
| `moonshine-base-en` | Fast English (Punctuated) | Ultra-light (`<= 300 MB`) | Chunked | English | 63.6 MB | MIT | CPU |
| `whisper-base-int8` | Multilingual 99-Lang Compact | Ultra-light (`<= 300 MB`) | Chunked | 99 languages | 75.7 MB | Apache-2.0 / MIT | CPU |
| `parakeet-tdt-0.6b-v2-int8` | NVIDIA Parakeet-TDT 0.6B v2 | Balanced (`<= 600 MB`) | Chunked | English | 616.3 MB | CC-BY-4.0 (attribution in UI) | CPU (opt CUDA/DML) |
| `parakeet-tdt-0.6b-v3-int8` | EU + EN High-Precision | Balanced (`<= 600 MB`) | Chunked | 25 European + EN | 639.6 MB | CC-BY-4.0 (attribution in UI) | CPU (opt CUDA/DML) |
| `whisper-base-fp32-gpu` | Multilingual 99-Lang GPU | High-accuracy (`<= 2 GB`) | Chunked | 99 languages | 279.9 MB | Apache-2.0 / MIT | DirectML Enc + CPU Dec (opt-in CUDA / CPU fallback) |
| `canary-1b-v2-int8` | NVIDIA Canary 1B v2 | High-accuracy (`<= 2 GB`) | Chunked | English | 1001.6 MB | CC-BY-4.0 (attribution in UI) | CPU (opt CUDA/DML) |
| `distil-whisper-large-v3.5-fp32-gpu` | Distil-Whisper Large v3.5 | Large GPU (`<= 4 GB`) | Chunked | English | 2.82 GB | MIT | DirectML Enc + CPU Dec (opt-in CUDA / CPU fallback) |
| `whisper-large-v3-fp32-gpu` | Whisper Large v3 | Large GPU (`<= 8 GB`) | Chunked | 99 languages | 5.76 GB | MIT | DirectML Enc + CPU Dec (opt-in CUDA / CPU fallback) |
| `remote-diarization-pack` | Speaker Diarization (`pyannote` + `3dspeaker`) | Add-on (`0 MB` VRAM) | Windowed | Language-agnostic | 39.2 MB | MIT + Apache-2.0 | CPU |
| `overlap-convtasnet` | 2-Speaker Overlap Separation (`Conv-TasNet`) | Add-on (`<= 400 MB` DML) | Overlap-gated | Language-agnostic | 19.2 MB | CC-BY-SA-4.0 (attribution in UI) | DirectML / CUDA / CPU |

## 4. Plain-Text Transcript Files

### Filename Format

- Pattern: `YYYYMMDDHHMM <summary>.txt` using local 24-hour wall-clock time at session start (for example, `202612252031 Q4 Architecture Sync.txt`).
- No intermediate filename is used: the final filename is computed directly from the first finalized utterance when the session creates its file.
- If a listening session ends with zero valid finalized utterances after non-speech and hallucination filtering, no `.txt` file is created in the output folder and no `Transcript Saved` notification is shown.
- `<summary>` is generated by the pure-Rust extractive keyphrase summarizer (max 48 characters), preserving short CJK phrases intact (`<= 6` chars) and rejecting overlapping CJK spans in longer transcripts, sanitized against Windows forbidden characters, path separators, control characters, trailing dots/spaces, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1`–`COM9`, `LPT1`–`LPT9`), falling back to `"Transcript"` if empty or invalid.
- Filename collision within the same minute appends `" (2)"`, `" (3)"`, etc., before `.txt` (`202612252031 Q4 Architecture Sync (2).txt`).

### File Body Format

UTF-8 plain text with compact metadata header followed by one line per finalized utterance using neutral speaker attribution (`Speaker 1`, `Speaker 2`, … when diarization is enabled and installed; `Mic` / `System` when diarization is disabled or uninstalled — never hardcoded `"Me"`):

```text
# Audex Transcript
Date: 2026-12-25 20:31
Mode: Auto-listen
Model: Streaming Bilingual EN/ZH

[20:31] Speaker 1: Let's confirm the Q4 release checklist before we wrap up.
[20:31] Speaker 2: 下周三发布前完成压力测试，DirectML 显存已稳定在 0 MB 空闲。
[20:31] Speaker 3 [Overlap]: I will verify the Windows installer upgrade path tonight.
```

- When speaker diarization is disabled or uninstalled, lines use neutral channel labels (`[20:31] Mic: ...` and `[20:31] System: ...`).
- Every finalized utterance line is flushed to disk immediately upon finalization.
- Zero raw audio samples are ever written to disk.

## 5. Isolated On-Demand CUDA Runtime Pack (`%LOCALAPPDATA%\Audex\runtimes\cuda\`)

The default `.msi` and `.zip` installers bundle only `onnxruntime-directml 1.24.4` (`onnxruntime.dll` + `DirectML.dll`, ~24 MB) and never bundle NVIDIA CUDA or cuDNN binaries. On NVIDIA GPU machines, users may explicitly install or offline-import an isolated, SHA-256-verified CUDA runtime pack into `%LOCALAPPDATA%\Audex\runtimes\cuda\` without UAC elevation, `PATH` edits, or writes to `C:\Program Files\Audex\`.

```text
%LOCALAPPDATA%\Audex\runtimes\
  cuda\                          # Atomic promoted install directory (deleted by CUDA Delete action)
    manifest.json                # Pack version, installed DLL count, verified SHA-256 & byte size per DLL
    onnxruntime.dll
    onnxruntime_providers_shared.dll
    onnxruntime_providers_cuda.dll
    cudart64_12.dll
    cublas64_12.dll
    cublasLt64_12.dll
    cufft64_11.dll
    cudnn64_9.dll
    cudnn_graph64_9.dll
    cudnn_ops64_9.dll
    cudnn_heuristic64_9.dll
    cudnn_engines_precompiled64_9.dll
    cudnn_engines_runtime_compiled64_9.dll
    cudnn_cnn64_9.dll
```

### Pinned Official Upstream Archives (`1,538.30 MiB` / `1,613,020,677 B` total download)

| Archive | Version | Official Login-Free URL | Archive Size | Archive SHA-256 |
|---|---|---|---:|---|
| `Microsoft.ML.OnnxRuntime.Gpu.Windows` (NuGet) | `1.24.4` | `https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.4/microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg` | `172,417,405 B` (`164.43 MiB`) | `e897a13d318483e71e1eef91005634846201ab50bc6a582ae913dc5a6ccc0240` |
| NVIDIA `cuda_cudart` | `12.8.90` | `https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip` | `3,037,735 B` (`2.90 MiB`) | `4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b` |
| NVIDIA `libcublas` | `12.8.4.1` | `https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip` | `563,660,944 B` (`537.55 MiB`) | `57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa` |
| NVIDIA `libcufft` | `11.3.3.83` | `https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.3.83-archive.zip` | `190,568,498 B` (`181.74 MiB`) | `cc6e0ba958cf23387b462017a24464c72bd901549046133f3d1ebcc3d7444c90` |
| NVIDIA `cudnn` (CUDA 12) | `9.10.2.21` | `https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.10.2.21_cuda12-archive.zip` | `683,336,095 B` (`651.68 MiB`) | `c1a4567d822ebda7373fa1f19255dff4942302de741f830160b6c7d1fb31af23` |

### Pinned Extracted DLLs (`14` DLLs, `1,983.55 MiB` / `2,079,903,056 B`; omits `269.36 MiB` `cudnn_adv64_9.dll`)

| DLL Filename | Source Archive | Extracted Size | Extracted SHA-256 |
|---|---|---:|---|
| `onnxruntime.dll` | ORT GPU `1.24.4` | `14,430,752 B` | `3b46571d12a9567791a42a2b2967a79c4e2e957aacdba09a2ddb4fb391707baa` |
| `onnxruntime_providers_shared.dll` | ORT GPU `1.24.4` | `22,040 B` | `1bcbad19d14bc8395c1422c752e9e4cdd79e316e2582cdcd767bb8f500cdae99` |
| `onnxruntime_providers_cuda.dll` | ORT GPU `1.24.4` | `275,606,552 B` | `ce1c698cae708fd4ed9ab36eddf256213df40779d0806d20f32132c5d422da72` |
| `cudart64_12.dll` | `cuda_cudart 12.8.90` | `573,952 B` | `c2c9a9c22a9bcba90e261825968836787b331038047a26770cffb7a583c28344` |
| `cublas64_12.dll` | `libcublas 12.8.4.1` | `113,716,224 B` | `9513540e4ec4c51ee9e7304138c2cc255c29a8c181f9e80c38efa25738becd99` |
| `cublasLt64_12.dll` | `libcublas 12.8.4.1` | `674,667,520 B` | `b199d1ff892a81b7fd3d57ba1781549609b41500b36008fef326038393ad46c7` |
| `cufft64_11.dll` | `libcufft 11.3.3.83` | `276,121,600 B` | `f4fea9227b14843894ad5436725f9638b172171142c95291fc6ae7a493248221` |
| `cudnn64_9.dll` | `cudnn 9.10.2.21` | `266,288 B` | `9edbcdff73b0af070eb160b2ce66e59feca04aa017351d8eedcc5e8e149967d2` |
| `cudnn_graph64_9.dll` | `cudnn 9.10.2.21` | `2,420,256 B` | `a933efeb280a3252297f92d79f7e83003bcbc6f665872d11645d1dbbab9cb598` |
| `cudnn_ops64_9.dll` | `cudnn 9.10.2.21` | `126,508,576 B` | `851d8f4191a24b322b0be738d191a3159455f0da4db47a19f5cc7ad6e55edf61` |
| `cudnn_heuristic64_9.dll` | `cudnn 9.10.2.21` | `56,823,328 B` | `458175f12771a35de0ea39c04250d727c2424d42a7ffe0bc987ae81204748fba` |
| `cudnn_engines_precompiled64_9.dll` | `cudnn 9.10.2.21` | `513,926,688 B` | `ebc2c1f74366b029a4350f7f9a3b109ccd5aa9b4ae02527950793dd29f7b74fb` |
| `cudnn_engines_runtime_compiled64_9.dll` | `cudnn 9.10.2.21` | `20,201,008 B` | `93ab6351ca0f2b6ca842f83d284e56c427525778c14657229801a13cf8121bd8` |
| `cudnn_cnn64_9.dll` | `cudnn 9.10.2.21` | `4,618,272 B` | `3f03dec3b81f137f049e1d1c06ff469248eef54ff9424b3b9045fc0f69559d1a` |

- Active installs stream each archive to a staging directory (`%LOCALAPPDATA%\Audex\runtimes\.staging-<id>\`), verify the archive SHA-256 before opening the ZIP, extract only the allowlisted `.dll` basenames (rejecting any path traversal / zip-slip entry), verify every extracted DLL's pinned SHA-256 and byte size, write `manifest.json`, and atomically promote the staging folder to `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
- Zero-network offline import accepts **either** a folder containing the 14 extracted `.dll` files directly **or** a folder containing the 5 official `.nupkg`/`.zip` archives, enforcing the exact same pinned SHA-256 checks before atomic promotion.
- Compatibility floor: Windows NVIDIA driver `>= 528.33` (R525+ CUDA 12 Minor Version Compatibility; verified on `555.97`) and NVIDIA Turing (RTX 20-series / Compute Capability 7.5+) or newer.

### Hardware & Provider Probe Model (`audex-core::hardware`)

- `GpuVendor`: `Nvidia` (`0x10DE`), `Amd` (`0x1002`), `Intel` (`0x8086`), `Other(u32)`.
- `GpuAdapterInfo`: `{ name: String, vendor: GpuVendor, dedicated_vram_bytes: u64 }` (software/WARP adapters excluded).
- `CudaRuntimeState`: `NotInstalled`, `Installing { stage: String, archive_index: usize, archive_count: usize, bytes_downloaded: u64, total_bytes: Option<u64> }`, `Ready { version: String, installed_bytes: u64 }`, `Error(String)`.
- `HardwareProbeResult`: `{ adapters: Vec<GpuAdapterInfo>, has_nvidia_gpu: bool, has_nvidia_driver: bool, directml_available: bool, cuda_runtime: CudaRuntimeState }`.

Last changed: #44 (2026-12-29)
