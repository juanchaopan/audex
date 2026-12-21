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

- Active downloads write to `<file>.part` and verify SHA-256 before atomic rename to the final filename. Large multi-gigabyte external-weight artifacts (`encoder_model.onnx_data`, `decoder_model_merged.onnx_data`) are streamed and verified against their exact pinned `size_bytes` (`u64`) and `sha256` directly in the flat profile directory so ONNX Runtime resolves external weights cleanly without subdirectories.
- Canceled or failed downloads delete `.part` files immediately without touching existing installed models.
- `Rebuild Cache` removes all subdirectories under a marked cache directory and recreates `.audex-cache-marker`.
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
| `parakeet-tdt-0.6b-v3-int8` | EU + EN High-Precision | Balanced (`<= 600 MB`) | Chunked | 25 European + EN | 639.0 MB | CC-BY-4.0 (attribution in UI) | CPU (opt CUDA/DML) |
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

Last changed: #31 (2026-12-21)
