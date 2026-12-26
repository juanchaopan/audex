# Audex — Behavioral Rules, Concurrency, Errors, and Animations

## 1. Listening & Auto-Listen State Machine

```mermaid
stateDiagram-v2
    [*] --> Monitoring: Launch with required models ready (Auto-listen)
    [*] --> Listening: Launch with required models ready (Always-on)
    [*] --> Idle: Launch in Auto-listen with active ASR ready while Silero VAD auto-downloads
    [*] --> Error: Launch with active ASR missing, VAD download failed, or audio init failed
    Idle --> Monitoring: Master On or Auto-VAD ready (Auto-listen)
    Idle --> Listening: Master On (Always-on)
    Idle --> Error: Required model missing, VAD download failed, or audio init failed
    Monitoring --> Transcribing: CPU Silero VAD 4-frame onset (128 ms <= 300 ms)
    Listening --> Transcribing: Speech detected / active stream
    Transcribing --> Monitoring: Silence >= session_silence_timeout_secs (Auto-listen)
    Transcribing --> Listening: Silence >= session_silence_timeout_secs (Always-on)
    Monitoring --> Idle: Master Off (manual pause)
    Listening --> Idle: Master Off (manual pause)
    Transcribing --> Idle: Master Off (flush final utterance, manual pause)
    Error --> Idle: Master Off
    Error --> Monitoring: Required models ready or Retry (Auto-listen)
    Error --> Listening: Required models ready or Retry (Always-on)
```

### Startup Auto-Listening, Scoped Auto-VAD Download, Model-Ready Auto-Start & Manual Pause

- **Scoped automatic `Silero VAD v6.3` download (`Auto-listen` only)**:
  - Whenever Audex launches in `Auto-listen` mode (`voice_activated`), switches from `Always-on` to `Auto-listen`, or receives a user `Start Listening` click while in `Auto-listen`, and `silero-vad-v6.3` is not installed (and not already downloading), Audex automatically starts downloading and SHA-256-verifying `Silero VAD v6.3` (1.2 MB, MIT) in the background through `audex-inference::downloader`.
  - Automatic download starting updates the compact `Auto-Listen VAD` status row in `Settings -> Models` silently (no extra startup download-started balloon).
  - ASR model profiles, optional add-on packs (`Speaker Diarization`, `2-Speaker Overlap Separation`), and the optional CUDA runtime pack (`%LOCALAPPDATA%\Audex\runtimes\cuda\`) are **never** downloaded automatically; they require an explicit user `Download` / `Install` / `Retry` click or `Import Offline Folder…`.
  - `Rebuild Cache` clears cached models (`%LOCALAPPDATA%\Audex\models\`, including VAD) without touching `%LOCALAPPDATA%\Audex\runtimes\cuda\` and without immediately triggering an automatic re-download loop; while in `Auto-listen`, listening stops cleanly as waiting-for-models so the user can trigger `Retry`, `Start Listening`, or `Import Offline Folder…`.
- **Startup auto-listening (`CliAction::Run`)**:
  - On desktop application launch, Audex checks whether all required local models for the persisted `listening_mode` and `active_model_profile` are installed (`silero-vad-v6.3` + active ASR profile for `Auto-listen`, or active ASR profile for `Always-on`).
  - When all required models are ready on launch, Audex makes zero network calls, automatically opens dual-source WASAPI capture, and enters active listening (`Monitoring` in `Auto-listen` mode; `Listening` with a warm inference worker in `Always-on` mode), updating the system tray icon and tooltip silently (no startup balloon notification).
  - When launching in `Auto-listen` with the active ASR profile already installed and only `Silero VAD v6.3` missing, Audex starts the background VAD download, keeps WASAPI capture closed, arms waiting-for-models, and holds the tray in `Idle` (tooltip noting `Silero VAD v6.3` download in progress) until VAD finishes and auto-starts `Monitoring` (or transitions to `Error` + notification if VAD fails).
  - When the active ASR profile is missing on launch (or in `Always-on` mode with zero auto-downloads), Audex keeps WASAPI capture closed, enters `Error` (`TrayState::Error`), arms waiting-for-models, and shows a `Models Required` tray notification that explicitly lists every missing required model's display name (for example, the active ASR profile display name, omitting `Silero VAD v6.3` while its automatic download is actively in progress and including `Silero VAD v6.3` whenever VAD is missing and not downloading).
  - If required models are installed on launch but WASAPI initialization or Silero VAD loading fails, Audex keeps WASAPI capture closed, enters `Error`, notifies the user with the failure reason, and does not arm model-wait auto-start (preventing unrelated downloads from repeating hardware/runtime errors).
- **Auto-start when required models become ready**:
  - While Audex is waiting for required models and has **not** been manually paused by the user, completing a model download (including automatic `Silero VAD v6.3` download), completing an offline folder import, switching `listening_mode` (for example, `Auto-listen` -> `Always-on` when the active ASR profile is already installed), or clicking `Set Active` on an installed ASR profile re-evaluates model readiness against the latest persisted config.
  - When multiple required models are downloaded in parallel (for example, automatic `Silero VAD v6.3` download alongside an explicit user download of the active ASR profile), auto-start fires only once **all** required models for the current mode are verified installed; partial progress does not emit duplicate missing-model errors.
  - Once all required models are ready, Audex automatically starts WASAPI capture and transitions into active listening (`Monitoring` or `Listening`). When triggered by a model download or offline import completion, the completion notification appends a concise confirmation that listening started automatically.
- **Manual pause protection (`Stop Listening`)**:
  - Clicking `Stop Listening` in the tray menu sets an in-memory manual-pause flag for the current application run, flushes any active session, transitions to `Idle`, and releases WASAPI capture and the inference worker (`0 MB` VRAM).
  - While manually paused, background model downloads (including automatic `Silero VAD v6.3` downloads), offline imports, mode switches, and `Set Active` changes never re-enable listening automatically.
  - Manual pause clears only when the user explicitly clicks `Start Listening` in the tray menu or restarts Audex.
  - Stopping active listening due to missing required models (deleting the active ASR model, rebuilding the model cache, or switching to a mode/model whose files are missing) does **not** set manual pause; it releases capture/worker and arms waiting-for-models so listening resumes automatically once required models are ready again.

### Pre-Speech Buffering, Mic Noise Preprocessing, Speaker-to-Mic AEC3 & Idle VRAM Release

- **Speaker-to-microphone acoustic echo / bleed suppression (WebRTC AEC3 in `audex-audio`)**:
  - `audex-audio` aligns 16 kHz mono `System` playback loopback frames (render reference) with `Mic` capture frames (near-end input) inside a pure-Rust WebRTC AEC3 processor (`aec3`, fixed `10 ms` / `160`-sample frames with high-pass filter, automatic delay estimation, linear adaptive filter, and built-in non-linear residual echo suppressor) before re-chunking into `512`-sample `DualAudioFrame`s for Silero VAD and `--inference-worker`.
  - When `System` playback has been continuously silent (`< -60 dBFS`) for more than `1.0 s`, or when no `System` loopback device is active, AEC3 bypasses `Mic` frames straight through for negligible idle CPU (`<= 2%` idle CPU, `0 MB` idle VRAM).
  - When `System` audio plays through speakers and leaks acoustically into the microphone, AEC3 cancels the echo from the `Mic` channel so playback speech is transcribed once on the `System` channel without triggering duplicate `Mic` utterances, while naturally preserving genuine local speech during double-talk without hard-gating the microphone.
  - On any `Mic` or `System` device hot-plug switch, reconnection, or OS wake event, `audex-audio` resets AEC3's adaptive filter state so stale acoustic delay or room impulse estimates never carry over to a different microphone/speaker pair.
  - WASAPI microphone capture remains strictly in shared mode (`AUDCLNT_SHAREMODE_SHARED`), preserving full coexistence with other Windows voice applications (`#16`).
- **Always-on automatic microphone noise preprocessing (`MicNoiseFilter` in `audex-audio`)**:
  - Every `Mic` `512`-sample `16 kHz` frame exiting `DualAecProcessor` (both when AEC3 is active and when AEC3 is idle-bypassed) passes unconditionally through a lightweight pure-Rust `MicNoiseFilter` ahead of Silero VAD and `--inference-worker` IPC:
    1. A `~85 Hz` 2nd-order Butterworth high-pass filter removing DC offset, 50/60 Hz mains hum, desk vibration, and sub-speech fan rumble.
    2. A `rustfft` Hann-windowed overlap-add (`512`-point FFT, `256`-sample hop) stationary spectral noise floor suppressor that tracks minimum/stationary per-bin power and applies bounded Wiener attenuation to steady broadband fan/ambient noise while preserving human speech harmonics and transients without distortion.
  - `System` loopback frames bypass `MicNoiseFilter` untouched.
  - Live `Mic` RMS telemetry reflects post-AEC, post-`MicNoiseFilter` energy; `MicNoiseFilter` resets cleanly on microphone device switch, recovery, or OS wake and fails open on any non-finite input sample.
- **Multi-frame Silero VAD onset confirmation & pre-speech ring buffer**:
  - While in `Monitoring` (or `Listening`), the parent retains the latest `1.5 s` of `16 kHz` PCM in RAM (zero disk writes) for both `Mic` (post-AEC and post-`MicNoiseFilter`) and `System`, storing each frame's `VadFrameDecision { probability, is_speech }` alongside the samples.
  - Speech onset is tracked independently per channel (`Mic` and `System`) with hysteresis:
    - **Onset confirmation**: a channel must produce at least `4` consecutive `32 ms` frames (`128 ms`, well within the `<= 300 ms` VAD onset latency metric) with `vad_probability >= 0.55` before the parent transitions `Monitoring` / `Listening` -> `Transcribing`, spawns `audex.exe --inference-worker`, and replays the `1.5 s` pre-speech buffer (preserving each frame's `VadFrameDecision`). Brief transient chimes, clicks, or isolated single-frame spikes (`< 4` consecutive frames) reset the onset counter without waking the worker.
    - **Active session sustain**: while `Transcribing`, a channel stays active on frames with `vad_probability >= 0.35` (refreshes `last_speech_ms` only when confirmed speech is active or sustained, not on isolated sub-onset noise frames).
- **Session end**: When continuous silence across both sources reaches `session_silence_timeout_secs` (default `30 s`), the session closes cleanly and the floating subtitle overlay auto-hides. A clickable `Transcript Saved` tray notification fires **only** when at least one valid finalized utterance was written during the session; if all segments were filtered out as non-speech or hallucinations, no `.txt` file is created and no `Transcript Saved` notification is emitted.
- **Worker idle VRAM release**: In `Auto-listen` mode, if no new speech arrives within `worker_idle_timeout_secs` (default `60 s`) after the last speech activity, the parent sends `Shutdown` to `--inference-worker` and waits for process exit, releasing GPU VRAM to `0 MB`. In `Always-on` mode, the worker stays running until listening is turned off.

## 2. Crash-Safe Per-Sentence Transcript Saving

- When an active session emits its **first finalized utterance**, `audex-core` generates `<summary>` immediately using the pure-Rust extractive keyphrase summarizer, resolves collisions (`" (2)"`, `" (3)"`), creates `YYYYMMDDHHMM <summary>.txt` directly (no intermediate filename), writes the metadata header and first `[HH:MM] Speaker: text` line, and flushes to disk.
- If a session receives zero valid finalized utterances (for example, brief noise or filtered non-speech/repetitive hallucinations), no transcript file is created and no `Transcript Saved` notification is posted.
- Every subsequent finalized utterance is appended and flushed (`sync_data`) immediately at sentence granularity so a system crash or power loss during a continuous meeting loses at most the unfinished partial phrase.
- Turning listening off or exiting Audex sends `FlushSession`, persists any final utterance, and exits the worker cleanly.

## 3. Pure-Rust Extractive Filename Summarizer

- Strips `[HH:MM]` timestamps and speaker prefixes (`Mic:`, `System:`, `Speaker N:`, legacy `Me:`, `Remote:`, `Remote N:`, and `[Overlap]`) without adding `"system"` to the English stopwords list so meeting topics containing `"System"` remain intact.
- Tokenizes Unicode Latin/alphanumeric words and CJK runs; filters English and Chinese stopwords:
  - Short CJK runs (`<= 6` consecutive CJK characters, such as `"尽量合并"`) are preserved intact as whole phrases rather than split into overlapping 2-character bigrams (`"尽量 量合 合并"`).
  - Longer CJK runs (`> 6` consecutive CJK characters) extract scored CJK candidate spans while tracking source character positions so overlapping CJK spans are never selected simultaneously.
- Scores unigrams and bigrams by positional boost, term frequency, and token length; selects top non-overlapping keyphrases up to `48` characters.
- Sanitizes through `sanitize_filename_segment` (forbidding path separators, control chars, `<>:"/\|?*`, `..`, trailing dots/spaces, and Windows reserved device names) with `"Transcript"` fallback when no meaningful tokens remain.

## 4. Per-Profile EP Routing, Whisper Multilingual/Large, Canary AED, VAD-Gated Segmentation, Model-Agnostic Hallucination Suppression, Zipformer Casing & Dual-Channel Neutral Multi-Speaker Rules

- **Execution provider routing & cached 5-step CUDA pre-flight**:
  - Silero VAD v6.3: always CPU (`intra_threads = 1`, `inter_threads = 1`, spinning disabled).
  - Dynamic INT8 ASR profiles (`Zipformer`, `Moonshine`, `SenseVoice`, `Whisper int8`) and `pyannote`/`3dspeaker`: always `CPUExecutionProvider` (`0 MB` VRAM).
  - `Parakeet-TDT 0.6B v2 int8`, `Parakeet-TDT 0.6B v3 int8`, and `NVIDIA Canary 1B v2 int8`: `CPUExecutionProvider` in `Auto` mode; honor explicit user override (`CUDA` / `DirectML`) with automatic CPU fallback on error.
  - `Conv-TasNet` (FP32): `DirectML` (`PerformancePreference::HighPerformance`, `memory_pattern = false`, `parallel_execution = false`) or opt-in `CUDA` if selected and pre-flight passes, falling back to `CPU`.
  - **Dynamic GPU detection & provider selection gating**:
    - On Settings open (and after CUDA pack install, offline import, or delete), `audex-inference` probes local DXGI hardware adapters (excluding software/WARP adapters), `nvcuda.dll` driver presence, bundled DirectML availability, and `%LOCALAPPDATA%\Audex\runtimes\cuda\manifest.json` integrity.
    - `Auto`, `DirectML`, and `CPU` remain always selectable across NVIDIA, AMD, and Intel systems.
    - `CUDA` stays visible in the dropdown with dynamic status: `CUDA (Requires NVIDIA GPU)` on non-NVIDIA systems, `CUDA (NVIDIA driver required)` when an NVIDIA adapter lacks `nvcuda.dll`, `CUDA (Not installed — install pack below)` when the pack is not yet installed, and `CUDA (Ready)` once verified installed. Selecting any non-ready `CUDA` label is rejected immediately (reverting to the previous valid EP selection without allowing `Save` to persist an unusable `CUDA` setting).
    - If an existing or portable `config.toml` already specifies `execution_provider = "cuda"` on a non-NVIDIA machine or without the CUDA pack installed, Audex does not corrupt `config.toml` on load; it treats the effective runtime EP as `Auto` (falling back cleanly to bundled DirectML / CPU) and displays `Auto` in Settings until the user saves or installs the pack.
  - **Isolated worker loading, fixed 5-step CUDA pre-flight & CUDA `IoBinding` KV-cache (`audex-inference`)**:
    - Inside `--inference-worker`, `%LOCALAPPDATA%\Audex\runtimes\cuda\` is loaded (preceded by worker-only `SetDllDirectoryW(canonical_cuda_dir)` so `cudnn64_9.dll` resolves cuDNN 9 sub-libraries cleanly without touching `PATH` and without CWD DLL hijacking) **only** when `execution_provider` is `Auto` or `CUDA` and the verified pack is present; `DirectML`, `CPU`, and parent-side Silero VAD always load bundled `exe_dir\onnxruntime.dll`.
    - Before any profile registers `CUDAExecutionProvider`, `audex-inference` runs a `OnceLock`-cached 5-step pre-flight check: (1) `ort::ep::CUDA::is_available()`, (2) sibling `onnxruntime_providers_shared.dll` + `onnxruntime_providers_cuda.dll` next to the resolved `onnxruntime.dll`, (3) `nvcuda.dll` presence, (4) pure-Rust seek-based (~4 KB) PE Import Directory scan verifying imported `cudart*`/`cublas*`/`cufft*`/`cudnn*`/`nvrtc*` DLLs exist in `[ort_dir, %CUDA_PATH%\bin, %PATH%, System32]`, and (5) Win32 `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` + `FreeLibrary` probing `nvcuda.dll` and each resolved Step 4 CUDA/cuDNN dependency DLL (never invoking `LoadLibraryExW` directly on `onnxruntime_providers_cuda.dll` before `Provider_SetHost()`). Missing provider/runtime DLLs fail fast with a concise English reason and never invoke raw C++ `provider_bridge_ort` load errors.
    - When `Auto` spawns an isolated CUDA worker that unexpectedly fails CUDA GPU initialization (for example on an unsupported older pre-Turing GPU), the parent respawns the worker pinned to bundled `DirectML` (with CPU fallback) and emits one concise deduplicated fallback notice.
    - When FP32 Whisper profiles (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, `whisper-large-v3-fp32-gpu`) run on full `CUDA`, the autoregressive decoder uses ORT `IoBinding` to keep `encoder_hidden_states` and `past_key_values`/`present` tensors in `AllocationDevice::CUDA` memory and copies only `logits` to CPU per token, delivering `748–2,200 ms` total latency on `Whisper Large v3` with exact token parity and `0 MiB` VRAM immediately upon worker exit.
  - **FP32 Whisper GPU profiles (`whisper-base-fp32-gpu`, `distil-whisper-large-v3.5-fp32-gpu`, `whisper-large-v3-fp32-gpu`) per-setting routing (from Spike `#21` & `#31`)**:

| User EP Setting | Encoder (`encoder_model.onnx`) | Decoder (`decoder_model_merged.onnx`) | Fallback / Notification Behavior |
|---|---|---|---|
| `Auto` | `CUDA` if CUDA pre-flight passes; else `DirectML (HighPerformance)` if `DirectML::is_available()`; else `CPU` | `CUDA` if CUDA pre-flight passes; else `CPU` | Silent best-provider selection on default DirectML installs (no spurious CUDA-missing toast). Emit a concise deduplicated fallback notice only if an attempted active GPU EP unexpectedly fails. |
| `DirectML` | `DirectML (HighPerformance)` (`memory_pattern = false`, `parallel_execution = false`; fallback to `CPU` on failure) | `CPU` (never route merged KV-cache decoder to DirectML) | Concise deduplicated fallback notice only if DirectML encoder fails and falls back to CPU. |
| `CUDA` | `CUDA` if CUDA pre-flight passes | `CUDA` if CUDA pre-flight passes | If CUDA pre-flight or init fails, emit one concise deduplicated notice naming the missing provider/DLL and fall back to Hybrid `DirectML` Encoder + `CPU` Decoder (if `DirectML::is_available()`) or `CPU` + `CPU`. |
| `CPU` | `CPU` | `CPU` | `0 MiB` VRAM, no fallback notice. |

- **Whisper 80-bin / 128-bin Mel, 99+/100-language auto-detection, & English-forced Distil-Whisper Large v3.5**:
  - `Seq2SeqModel::load_whisper` reads `num_mel_bins` from `config.json` (`80` for Whisper Base; `128` for `Distil-Whisper Large v3.5` and `Whisper Large v3`) and extracts `[1, n_mels, 3000]` Slaney log-Mel spectrograms via `extract_whisper_log_mel`.
  - `build_whisper_prompt_tokens` starts step 0 with `[<|startoftranscript|>]` to obtain first-step logits over the vocabulary:
    - Computes the softmax probability of `<|nospeech|>`. If `nospeech_prob >= 0.60`, decoding aborts immediately and returns empty text (zero hallucination emitted).
    - For multilingual Whisper profiles (`whisper-base-int8`, `whisper-base-fp32-gpu`, `whisper-large-v3-fp32-gpu`), selects the highest-scoring language token across all supported language tokens in `tokenizer.json` (99 languages in Base; 100 including `<|yue|>` in Large v3) and feeds `[<detected_lang>, <|transcribe|>, <|notimestamps|>]` preserving the step-0 KV cache.
    - For English-only `distil-whisper-large-v3.5-fp32-gpu`, forces `<|en|>` (`[<|en|>, <|transcribe|>, <|notimestamps|>]`) after passing the `<|nospeech|>` check, matching upstream `generation_config.json` for its English-distilled 2-layer decoder.
- **NVIDIA Parakeet-TDT 0.6B v2 & NVIDIA Canary 1B v2 (`audex-inference`)**:
  - `parakeet-tdt-0.6b-v2-int8` reuses `ParakeetTdtModel` (`nemo128.onnx` CPU preprocessor + `encoder-model.int8.onnx` + `decoder_joint-model.int8.onnx` + `vocab.txt` TDT greedy decoder).
  - `canary-1b-v2-int8` runs `CanaryAedModel`: `nemo128.onnx` CPU preprocessor (`[1, 128, T]`) -> FastConformer `encoder-model.int8.onnx` (`audio_signal`, `length` -> `encoder_embeddings`, `encoder_mask`) -> autoregressive Transformer `decoder-model.int8.onnx` (`input_ids`, `encoder_embeddings`, `encoder_mask`, `decoder_mems` -> `logits`, `decoder_hidden_states`) using pure `f32` KV-cache tensors initialized to `[slots, 1, 0, kv_size]`.
  - Canary 1B v2 constructs the English ASR prompt with punctuation and capitalization from `vocab.txt` (`[optional unique " " prefix, <|startofcontext|>, <|startoftranscript|>, <|emo:undefined|>, <|en|>, <|en|>, <|pnc|>, <|noitn|>, <|notimestamp|>, <|nodiarize|>]`), decodes greedily until `<|endoftext|>` or `max_decode_tokens`, strips `<|...|>` control tokens, applies autoregressive token repetition loop early-stop (`>= 6` consecutive identical tokens or `>= 4` consecutive n-gram repeats), and passes decoded text through the shared `is_non_speech_or_degenerate_repetition` filter.
- **Worker-side VAD-gated utterance segmentation (`audex-inference`)**:
  - Each audio channel (`Mic` and `System` independently) segments utterances using the per-frame `vad_probability` and `vad_speech` forwarded over IPC rather than relying solely on a raw fixed RMS threshold:
    - **Pre-roll**: while idle on a channel, retains a rolling `3`-frame (`96 ms`) pre-roll buffer so opening consonants and syllables immediately preceding VAD onset are preserved when speech confirms.
    - **Onset**: requires at least `4` consecutive speech chunks (`128 ms`, `vad_probability >= 0.55` and finite non-zero energy `RMS >= 0.002`) before opening an active utterance (prepending the `96 ms` pre-roll + onset chunks). Non-speech frames or brief transients (`< 4` frames) clear the onset accumulator without opening an utterance.
    - **Sustain & hangover**: once active on a channel, frames with `vad_probability >= 0.35` (or `vad_speech == true`) sustain speech and reset `trailing_silence_samples = 0`; non-speech frames increment `trailing_silence_samples` until `ENDPOINT_SILENCE_SAMPLES` (`640 ms`) or `MAX_UTTERANCE_SAMPLES` (`15 s`) triggers finalization, preventing quiet trailing syllables from being clipped while ensuring continuous stationary fan noise never opens or sustains an utterance.
- **Model-agnostic degenerate hallucination & non-speech suppression (all ASR profiles)**:
  - Zero hardcoded per-model phrase blacklists are used; every guard applies generically across all ASR profiles (`Zipformer`, `Moonshine`, `SenseVoice`, `Whisper int8`, `Whisper FP32` Base/Distil-Large-v3.5/Large-v3, `Parakeet v2/v3`, `Canary 1B v2`):
    - **Autoregressive decoder repetition early-stop (`Whisper`, `Moonshine`, `Canary`)**: during greedy token decoding, detects repeating single tokens (`>= 6` consecutive identical non-special tokens) or repeating token n-grams (`2..=8` tokens repeated `>= 4` consecutive times) and aborts decoding immediately as degenerate rather than running to the max token budget.
    - **SenseVoice non-speech event tags**: inspects SenseVoice CTC special tokens before stripping them; when non-speech event tags (`<|nospeech|>`, `<|BGM|>`, `<|Applause|>`, `<|Laughter|>`, `<|Crying|>`, `<|Sneeze|>`, `<|Cough|>`) accompany no genuine speech tokens (or `<|nospeech|>` is emitted), suppresses the output as empty.
    - **Shared pure-Rust text-level suppression (`audex-core`, applied in both worker and coordinator)**: suppresses any hypothesis/utterance that:
      - is empty or consists solely of whitespace, punctuation, musical notes (`♪`, `♫`, `♬`, `♩`), or standalone balanced bracketed/parenthesized non-speech tags (`[MUSIC]`, `(gentle music)`, `[BLANK_AUDIO]`, `(applause)`, `【音乐】`, `（笑声）`, etc.); or
      - is dominated by a degenerate repetition loop: `>= 4` consecutive identical words (case- and punctuation-normalized), `>= 6` consecutive identical CJK characters, `>= 3` consecutive repetitions of a `2..=8`-word phrase or `2..=12`-character CJK span covering `>= 60%` of the utterance, or extreme token-diversity collapse on long utterances (`>= 12` tokens with unique ratio `<= 0.25`).
    - Normal short or emphatic human speech (for example `"yes"`, `"ok"`, `"no, no"`, `"wait, wait, what did you say?"`, `"好，好"`, `"谢谢"`, `"哈哈"`) passes through intact.
    - When a finalized utterance is suppressed after a partial was shown on that channel, the worker emits an empty `Final` so the coordinator clears the stale live partial without writing to disk or posting `Transcript Saved`.
- **Zipformer English sentence-casing normalization**:
  - Applies exclusively to the streaming Zipformer profiles (`streaming-bilingual-zh-en` and `streaming-en`), whose BPE vocabularies emit all-uppercase English tokens.
  - Normalizes all-uppercase English text into natural sentence case: capitalizes the first alphabetic character at utterance start and after sentence-ending punctuation (`.`, `!`, `?`, `。`, `！`, `？`), capitalizes standalone pronoun `I` and contractions (`I'm`, `I'll`, `I've`, `I'd`), and lowercases ordinary all-caps English words while leaving CJK characters, digits, and punctuation intact.
  - Runs at the Zipformer decode output boundary so both live floating subtitles (`Partial`) and saved `.txt` transcripts (`Final`) show identical normalized casing.
  - Naturally cased models (`SenseVoice`, `Moonshine`, `Whisper`, `Parakeet`, `Canary`) bypass this normalization and pass through unchanged.
- **Dual-channel neutral speaker attribution, diarization & overlap handling**:
  - `Mic` (microphone, post-AEC3 and post-`MicNoiseFilter`) and `System` (system playback loopback) are always separated at the WASAPI capture level; Audex never hardcodes `"Me"` for microphone audio.
  - When `enable_remote_diarization` is off or `remote-diarization-pack` is not installed, `Mic` utterances carry `SpeakerLabel::Mic` (`Mic`) and `System` utterances carry `SpeakerLabel::System` (`System`).
  - When `enable_remote_diarization` is on and `remote-diarization-pack` is installed, utterances on **both** `Mic` and `System` channels run through CPU `pyannote-segmentation-3-0` + `3dspeaker_eres2net_base` and share a session-local cosine-similarity speaker clusterer assigning unified neutral labels (`Speaker 1`, `Speaker 2`, …). If an embedding cannot be extracted (e.g., ultra-short audio), the utterance falls back to its channel label (`Mic` or `System`) without polluting centroids.
  - When `enable_overlap_separation` is on, `overlap-convtasnet` is installed, and `pyannote` detects a 2-speaker overlap window on a channel, that window is separated into two streams via `Conv-TasNet` (4 s chunks), clustered into neutral speaker labels, and transcribed independently tagged with `[Overlap]`.
  - If `overlap-convtasnet` is not installed or `> 2` speakers overlap simultaneously, Audex degrades cleanly to single-stream ASR labeled with the channel label (`Mic` or `System`) and annotated with `[Overlap]`.

## 5. Concurrent Changes, Independent Dual-Channel Partials, Overlay Layout, Settings Models Rules, Single-Instance & MSI Upgrade Lifecycle

- **Independent per-channel live partial tracking**:
  - `SessionCoordinator` maintains separate partial utterance slots for `Mic` and `System` (each stamped with a monotonic update sequence) so simultaneous partial hypotheses from both channels never overwrite each other or cause speaker pills to flicker back and forth.
  - `SubtitleSnapshot` shows up to 2 simultaneous live partial lines at the bottom of the 4-line overlay (ordered by most-recently-updated last), allocating the remaining `MAX_SUBTITLE_LINES - active_partial_count` slots above to the newest finalized lines.
  - Finalizing a `Mic` utterance clears only the `Mic` partial slot (leaving an active `System` partial untouched), and vice versa.
- **Compact bottom-anchored subtitle overlay & overflow eviction**:
  - Default `subtitle_font_size` is `12` pt (allowed range `10..=32` pt); existing saved `config.toml` values (such as `18` pt) load untouched.
  - The overlay card starts at `420` DIP width and up to `132` DIP max height at `12` pt and scales proportionally across `10..=32` pt (without clamping scale at `1.0` below `18` pt), clamped to the primary monitor work area.
  - Hidden when empty; when active, hugs content height snugly anchored to the bottom-right work area so it grows upward as new utterances arrive.
  - When wrapped utterances or a long streaming partial exceed the maximum card height, oldest utterances are evicted first and—if the newest utterance alone still exceeds the card height—its oldest wrapped lines are cropped from the top so the latest text and cyan streaming dot always remain fully visible at the bottom.
- **Clickable `Transcript Saved` notification concurrency**:
  - `Win32TrayHost` tracks at most one active clickable notification target (the latest notification shown).
  - Posting a `Transcript Saved` notification sets the click target to that saved `.txt` path; posting any subsequent non-transcript notification (error, device event, download status) clears the click target so clicking another notification never reveals a stale transcript.
  - Posting a newer `Transcript Saved` notification replaces the previous click target with the newer file.
- **GPU fallback notification deduplication & config-change reset**:
  - Fallback notifications are deduplicated per `(active_model_profile, execution_provider)` so `Auto-listen` worker idle exits and subsequent speech-onset respawns do not repeatedly spam the same warning toast.
  - Switching `active_model_profile` (via `Set Active`) or `execution_provider` (via `Save`) resets the deduplication key so the newly chosen GPU configuration reports any fallback once.
- **Duplicate app launch**: Startup acquires a per-user Windows named mutex (`Local\AudexSingleInstance`). A second launch signals the existing instance to bring its Settings window to the foreground and exits immediately without opening duplicate audio streams.
- **Graceful OS shutdown & zero-zombie guarantee**:
  - Receiving `WM_CLOSE`, `WM_ENDSESSION` (`wparam != 0`), or an external `WM_DESTROY` on `Win32TrayHost` triggers graceful application shutdown (`UiEvent::ExitRequested` with `PostQuitMessage(0)` fallback), flushing any active transcript, stopping WASAPI capture and `--inference-worker`, removing the tray icon (`NIM_DELETE`), and releasing `Local\AudexSingleInstance`.
  - `Win32TrayHost` never lets `DefWindowProcW` destroy the tray window while leaving the coordinator thread or single-instance mutex alive.
- **MSI interactive wizard & clean-close upgrade lifecycle**:
  - Running the `.msi` interactively walks through four English pages (no EULA page): **Welcome** -> **Destination Folder** (`C:\Program Files\Audex\` default + `Change...` + optional `Create Desktop shortcut` checkbox unchecked by default) -> **Installing Progress** -> **Completed** (`Finish` button + default-checked `Launch Audex` checkbox).
  - During install, major/same-version upgrade, or uninstall, `<util:CloseApplication Target="audex.exe" CloseMessage="yes" EndSessionMessage="yes" ElevatedCloseMessage="yes" ElevatedEndSessionMessage="yes" Timeout="5" TerminateProcess="1" RebootPrompt="no" />` sends `WM_CLOSE` first and waits up to 5 seconds for graceful shutdown. If an older version (such as `0.3.0`, which lacked `WM_CLOSE` handling) remains alive after the timeout, the fallback terminates it cleanly before file replacement/removal so no headless zombie process remains and no reboot is required.
  - Leaving `Launch Audex` checked and clicking `Finish` starts the newly installed `audex.exe` via `WixShellExec` in the interactive user's non-elevated session; unchecking it exits Setup without launching Audex.
  - Launching `Audex` from the Start Menu or optional Desktop shortcut after install/upgrade either starts Audex cleanly or focuses the Settings window of the running instance.
- **Settings window icon, HiDPI scaling & repainting**:
  - The native `Audex Settings` window sets both `ICON_BIG` and `ICON_SMALL` to the Audex `"A"` icon so the title bar, taskbar button, and Alt+Tab switcher match the system tray branding.
  - Outer Settings window size is computed from the scaled logical client rect via `AdjustWindowRectExForDpi` (`96`–`192` DPI / `100%`–`200%` scaling) and updates dynamically on `WM_DPICHANGED`, ensuring `Save`, `Close`, and all tab controls always have visible bottom margin and zero clipping.
  - Proper Win32 clipping (`WS_CLIPCHILDREN` / `WS_CLIPSIBLINGS`), tab/control z-order, and explicit redraw invalidation ensure switching tabs or reopening Settings from the tray (including during active downloads) paints both model lists immediately without requiring clicks on individual rows.
- **Two-list `Settings -> Models` & compact VAD row rules**:
  - **Compact `Auto-Listen VAD` row (top, outside both lists)**: Shows `Silero VAD v6.3` status (`Ready`, `Downloading (N%)`, `Not installed`, or `Error: <reason>`) with a `Retry` button enabled when VAD is not installed or failed (disabled while ready or actively downloading). `Silero VAD v6.3` is excluded from both lists below.
  - **Human-readable disk size formatting**: Catalog rows format disk sizes `< 1024 MiB` in `MB` (e.g., `616.3 MB`, `1001.6 MB`) and sizes `>= 1024 MiB` in `GB` (`size_mib / 1024.0`, e.g., `2.82 GB`, `5.76 GB`).
  - **Installed Models list**: Displays all installed ASR profiles and installed optional add-on packs (`Speaker Diarization`, `2-Speaker Overlap Separation`).
    - Active installed ASR profile displays `[Active · Installed]`.
    - Non-active installed ASR profiles display `[Installed]`; `Set Active` is enabled ONLY when an installed non-active ASR profile is selected.
    - Installed optional add-on packs display `[Installed · Auto-used]` (so users know they are used automatically and do not need `Set Active`).
    - `Delete` is enabled for any selected item in **Installed Models**. Deleting the active ASR profile moves it to **Available Models Catalog** with `[Active · Not installed]`, stops active listening without setting manual pause, and arms waiting-for-models.
    - Displays a concise empty-state placeholder row when no ASR or add-on models are installed.
  - **Available Models Catalog list**: Displays all not-yet-installed ASR profiles and not-yet-installed optional add-on packs (including an active ASR profile when uninstalled, preserving `[Active · Not installed]`, `[Active · Downloading (N%)]`, or `[Active · Error: ...]`).
    - Action controls support `Download` (when not installed), `Cancel` (when downloading), and `Retry` (when failed).
    - Displays a concise empty-state placeholder row when every catalog model and add-on pack is installed.
  - **Immediate `Set Active` persistence**: Clicking `Set Active` immediately persists `active_model_profile` (and synchronized `model_tier`, including `large_gpu`) into `config.toml` and applies the live model switch without requiring a click on `Save`. If the user has unsaved draft edits on `General` or `Audio & Subtitles` (valid or invalid), `Set Active` updates only `active_model_profile` / `model_tier` in persisted `config.toml` and in the form state without overwriting or committing those unsaved edits.
- **Concurrent pause, mode switches, and background model acquisition**:
  - If the user clicks `Stop Listening` while an automatic VAD download, explicit model download, or offline import is running, the download finishes caching locally, but manual pause takes precedence and listening does not auto-start.
  - If the user switches from `Auto-listen` to `Always-on` while automatic VAD download is in progress, the VAD download finishes quietly in the background while `Always-on` immediately evaluates readiness against the active ASR profile.
  - Duplicate triggers (`Auto-listen` launch/switch, `Start Listening`, or `Retry`) while `silero-vad-v6.3` is already downloading are deduplicated into the active download.
  - Parallel model downloads evaluate readiness against the latest persisted config as each download completes and auto-start only once every required model is installed.
- **CUDA Runtime Pack concurrent install, offline import, and delete rules**:
  - Duplicate `Install` triggers while a CUDA runtime pack install or offline import is already running are ignored (`Install` and `Import Offline Folder…` are replaced/disabled by `Cancel` during active install).
  - Completing CUDA runtime `Install` or `Import Offline Folder…` updates Settings hardware/provider status immediately to `Ready`, refreshes the dropdown labels (`Auto (CUDA + CPU)`, `CUDA (Ready)`), posts a non-blocking completion tray notification, and—if `--inference-worker` is actively running under `Auto` or `CUDA`—flushes any buffered utterance and restarts the worker cleanly onto isolated CUDA.
  - Clicking `Delete` on the CUDA runtime pack while `--inference-worker` is running first flushes any active utterance and shuts down `--inference-worker` (waiting for process exit to release Windows DLL file locks and `0 MB` VRAM), then removes `%LOCALAPPDATA%\Audex\runtimes\cuda\`, updates Settings immediately to `Not installed` (reverting a displayed `CUDA` selection to `Auto (DirectML + CPU)`), and—if listening is still active—respawns the worker cleanly on bundled DirectML / CPU without errors or reinstall.
  - Clicking `Cancel` during CUDA runtime install aborts streaming/extraction on the next chunk, removes `%LOCALAPPDATA%\Audex\runtimes\.staging-<id>\` immediately, and leaves any prior state clean without touching `%LOCALAPPDATA%\Audex\models\`.
- **Live Settings edits (`Save`)**:
  - `subtitle_font_size`, `output_dir`, `launch_at_signin`, `session_silence_timeout_secs`, `worker_idle_timeout_secs`, `execution_provider`, and diarization/overlap toggles apply immediately upon clicking `Save`.
  - Changing `active_model_profile` (via `Set Active`) or `execution_provider` (via `Save`) while transcribing flushes the current utterance, restarts `--inference-worker` with the new profile/EP, resets GPU fallback notification deduplication, and keeps the active transcript session uninterrupted.
- **External `config.toml` edits**: `Save` validates all fields and writes atomically (last-write-wins) via temp-file rename.

## 6. Error Handling Matrix

| Error Kind | User Sees | What Happens to Data |
|---|---|---|
| Invalid Settings input (UNC path, `..`, out-of-range font `10..=32` pt or timeout) | Red inline error banner in Settings; `Save` disabled | Previous valid `config.toml` remains unchanged |
| Saved `.txt` moved or deleted before clicking `Transcript Saved` notification | File Explorer opens maximized on the parent output directory | No transcript or config data modified |
| Both saved `.txt` and parent folder missing/unwritable or File Explorer fails to launch on notification click | Non-blocking concise warning notification (`Unable to Open Transcript`); warning logged locally | Existing files and `config.toml` remain untouched |
| Invalid or unwritable install path in MSI wizard | Native MSI `InvalidDirDlg` error dialog; stays on Destination Folder screen | No files written or modified |
| MSI downgrade attempt (older installer over newer installed version) | Native MSI error dialog: `"A newer version of Audex is already installed."` | Existing newer installation remains intact |
| User cancels MSI wizard or declines UAC prompt | Setup rolls back and shows cancellation page | Existing installation, user config, and transcripts remain untouched |
| Running older `audex.exe` (e.g., `0.3.0`) ignores `WM_CLOSE` during MSI upgrade/uninstall | Installer waits up to 5 s then terminates the unresponsive instance without reboot prompt | Files upgrade/remove cleanly; no zombie process or mutex lockout |
| Missing active ASR model (or missing `Silero VAD v6.3` when not auto-downloading) on startup or `Start Listening` | Tray switches to `Error`; `Models Required` notification explicitly names every missing required model and directs the user to `Settings -> Models` (Download / Retry / Import Offline) | No ASR/add-on auto-downloads; no WASAPI handles opened; no transcript lost |
| Automatic `Silero VAD v6.3` download fails (offline, proxy, TLS, HTTP, SHA-256 mismatch) | Compact `Auto-Listen VAD` row shows concise English error with `Retry` enabled; tray switches to `Error` (in `Auto-listen`, unless manually paused) and posts a tray notification with the error reason | Partial `.part` file deleted immediately; TLS verification never bypassed; `Import Offline Folder…` can still install VAD offline |
| Audio hardware unavailable or Silero VAD load fails on startup or when enabling listening | Tray switches to `Error`; tray notification names the audio/VAD failure | Zero WASAPI handles opened; no retry loop on unrelated model downloads; no transcript lost |
| Audio device unplugged or Windows sleep/wake | Tray notification using neutral `Mic` / `System` names; Settings meter shows reconnecting status | Surviving audio stream keeps transcribing (AEC3 bypasses cleanly when `System` is unavailable and both AEC3 and `MicNoiseFilter` reset state on device recovery); `IMMNotificationClient` / `WM_POWERBROADCAST` rebinds automatically; active transcript preserved |
| Unexpected AEC3 or `MicNoiseFilter` frame processing error / non-finite audio samples in `audex-audio` | Warning logged locally; no modal or crash | Non-finite samples are sanitized to `0.0` and `Mic` frames fail open so transcription never stalls or drops audio |
| User attempts to select unavailable `CUDA` option (`Requires NVIDIA GPU`, `Not installed`, or `NVIDIA driver required`) | Selection reverts immediately to the previous valid EP; concise inline status remains visible; `Save` never persists an unavailable CUDA selection | Existing `config.toml` remains unchanged |
| User-initiated CUDA runtime pack `Install` fails (network drop, proxy/TLS/HTTP error, SHA-256 mismatch, zip-slip/corrupt archive) or is cancelled | Concise inline English error in the CUDA Runtime Pack row with `Retry` and `Import Offline Folder…` (no proxy credentials leaked); tray notification on failure | Staging folder under `%LOCALAPPDATA%\Audex\runtimes\.staging-*` deleted immediately; `%LOCALAPPDATA%\Audex\runtimes\cuda\` and `%LOCALAPPDATA%\Audex\models\` remain untouched; bundled DirectML/CPU keeps working |
| CUDA runtime pack `Import Offline Folder…` misses required DLLs/archives or fails SHA-256 check | Concise inline English error naming the first missing or mismatched file; `Import Offline Folder…` remains available | Staging folder deleted immediately; existing runtime pack and models remain untouched |
| Isolated CUDA worker fails GPU initialization in `Auto` mode (e.g., unsupported pre-Turing GPU or driver incompatibility) | Concise deduplicated English tray notification naming the fallback to bundled `DirectML` / `CPU` | Parent respawns `--inference-worker` on bundled `exe_dir\onnxruntime.dll` (`DirectML`/`CPU`); active transcript preserved and `0 MB` idle VRAM maintained |
| User-initiated model download network drop, TLS/certificate or proxy error, HTTP error, missing/corrupt external `.onnx_data` or SHA-256 mismatch, or Cancel | Clear, actionable English diagnostic in Available Models Catalog with `Retry` (never exposing proxy credentials); notification on failure | Partial `.part` file deleted immediately; TLS verification is never bypassed; previously installed models untouched |
| `Set Active` fails because profile is no longer installed on disk or `config.toml` cannot be written | Concise English error notification; Installed and Available lists refresh install statuses | Previous valid `config.toml` and active model remain unchanged |
| Worker crash / DirectML or CUDA GPU error / large-GPU OOM (or explicit `CUDA` pre-flight failure) | Concise, untruncated English tray notification (`<= 180` chars, never exposing raw C++ `provider_bridge_ort` paths) naming the missing DLL/reason and the active fallback mode (`DirectML Encoder + CPU Decoder` or `CPU`), deduplicated per `(active_model_profile, execution_provider)` across `Auto-listen` idle respawns | Finalized utterances already flushed on disk; parent stays alive and continues on Hybrid DirectML+CPU (when available) or CPU fallback |
| Output folder missing or unwritable during transcript write | Tray warning naming the fallback path under `%APPDATA%\Audex\unsaved-transcripts\` | Transcript is atomically written to the fallback folder instead of being lost |
| Unexpected internal bug | Concise English error dialog/tray alert + structured local log | Active transcript lines already flushed to disk |

## 7. Notifications & Permissions

- **Permissions**:
  - **Runtime (`audex.exe`)**: Runs strictly under the signed-in Windows user account with zero elevation/admin requirements (including when launched from the MSI Completion page via `WixShellExec`). Writes only inside `%APPDATA%\Audex\`, `%LOCALAPPDATA%\Audex\models\`, `%LOCALAPPDATA%\Audex\runtimes\cuda\` (only upon explicit user CUDA pack install/import/delete), `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex` (only when `launch_at_signin` is enabled), and the user-configured output folder. Never modifies system `PATH` or `C:\Program Files\Audex\`. Windows system proxy discovery reads the current user's WinHTTP/Internet Settings only.
  - **Installer (`audex-*.msi`)**: Uses `perMachine` scope and requests UAC elevation only during installation/upgrade/uninstall to write `C:\Program Files\Audex\` and shortcuts.
- **Notifications**: Tray tooltip always shows current state and active model (or `Downloading Silero VAD v6.3...` while waiting for initial auto-VAD download), with the 5-state tray icon using healthy cool/green tones (`Idle` gray, `Monitoring` blue `#0067C0`, `Listening` green `#0F7B0F`, `Transcribing` cyan `#0891B2`) and reserving red (`#C42B1C`) strictly for `Error`. Launching with required models installed auto-starts listening silently (tray icon and tooltip update without a startup balloon). Non-blocking Windows tray balloon/toast notifications fire for: clickable `Transcript Saved` (session end only when at least one valid finalized utterance was persisted; clicking opens File Explorer maximized selecting the saved `.txt` file or its parent directory), neutral `Mic` / `System` audio device lost/recovered/changed events, model download finished/failed (including automatic `Silero VAD v6.3` failures and completions noting when listening started automatically), offline import finished/failed (noting when listening started automatically), explicit `Models Required` prompt naming every missing required model (on startup or manual start), concise untruncated GPU fallback notices (`<= 180` chars, zero raw C++ ORT paths, deduplicated per `(active_model_profile, execution_provider)`), and worker/storage/Explorer-launch errors.

## 8. Animations

- Floating subtitle overlay fade-in / fade-out on idle auto-hide and live WASAPI audio meter smoothing are lightweight visual polish only.
- Because Direct2D WARP offscreen component tests render deterministic static frames, screenshot baselines capture **start and end states only** (overlay visible with sample utterances vs. idle auto-hidden state; static meter levels), not intermediate animation frames.

Last changed: #38 (2026-12-26)
