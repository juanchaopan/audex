# Audex — Interfaces Design

## 1. CLI Entrypoint (`audex.exe`)

| Flag | Purpose | Exit Behavior |
|---|---|---|
| *(no action flag)* | Launch resident Windows tray application (single-instance guarded via named mutex) | Runs until user clicks `Exit` in tray menu |
| `--inference-worker` | Internal child worker process spawned by parent on speech onset / Always-on start; reads IPC commands from stdin and writes events to stdout | Exits cleanly on `Shutdown` command or parent EOF, releasing 100% GPU VRAM |
| `--version` | Print `audex <version>` | Exits `0` |
| `--migrate` | Run sequential local config migrations (`V1 -> V2`) and exit | Exits `0` on success, non-zero on error |
| `--rebuild-cache` | Safely clear and re-initialize marked model cache directory | Exits `0` on success, non-zero on error |
| `--smoke` | Run headless desktop smoke verification (migrations, config load, dual-source pipeline tick, WARP subtitle PNG render) | Exits `0` on success, non-zero on error |
| `--config-dir <path>` | Override `%APPDATA%\Audex` (used in tests and portable setups) | Modifier |
| `--cache-dir <path>` | Override `%LOCALAPPDATA%\Audex\models` (used in tests and portable setups) | Modifier |

## 2. Parent-to-Worker Stdio IPC Protocol (`--inference-worker`)

Communication uses length-prefixed binary frames over anonymous stdin/stdout pipes (`u32` little-endian payload length + payload bytes, max frame `16 MiB`; worker stderr carries structured tracing logs only).

### Envelope Encoding

Each frame starts with a 1-byte kind tag:

- `0x01`: UTF-8 JSON control/result message (`WorkerRequest` / `WorkerResponse`).
- `0x02`: Binary PCM audio chunk (`u8` source tag: `0 = Me`, `1 = Remote`; `u64` timestamp ms; `u32` sample count; followed by little-endian `f32` 16 kHz mono samples).

### Control Messages (`0x01`)

Parent -> Worker (`WorkerRequest`):

- `Init { profile_id, model_dir, execution_provider, enable_remote_diarization, enable_overlap_separation, diarization_dir, separation_dir }`
- `FlushSession` — finalize any buffered partial utterances and reset streaming decoders.
- `Shutdown` — flush and terminate process cleanly.

Worker -> Parent (`WorkerResponse`):

- `Ready { profile_id, active_ep, diarization_active, separation_active }`
- `Partial { source, speaker_label, text, timestamp_ms, overlap }`
- `Final { source, speaker_label, text, timestamp_ms, overlap }`
- `Error { code, message, recoverable, fallback_ep }`
- `ShutdownAck`

## 3. Core Port Traits (`audex-core/src/ports.rs`)

- `AudioSource` (`Me` | `Remote`) and `SpeakerLabel` (`Me` | `Remote` | `RemoteSpeaker(u8)`).
- `DualAudioFrame { source: AudioSource, samples: Vec<f32>, sample_rate_hz: u32, rms_dbfs: f32, timestamp_ms: u64 }`.
- `UtteranceEvent { source: AudioSource, speaker: SpeakerLabel, text: String, is_final: bool, overlap: bool, timestamp_ms: u64 }`.
- `AudioCapture` / `DualAudioCapture`: delivers 16 kHz mono frames for `Me` and `Remote`, exposes live RMS levels and device health/recovery events.
- `VoiceActivityDetector`: processes 512-sample (32 ms) 16 kHz frames on CPU and returns speech probability `0.0..=1.0`.
- `SpeechRecognizer` / `InferenceBackend`: processes audio frames, flushes utterances, and emits `UtteranceEvent`s.
- `SubtitleRenderer`: renders active subtitle lines (finalized + partial, speaker pills, `[Overlap]` badge, configurable font size, CJK/HiDPI support) or clears/hides when idle.
- `TrayNotifier`: updates tray icon state (`Idle`, `Monitoring`, `Listening`, `Transcribing`, `Error`), tooltip text, and non-blocking Windows tray notifications.
- `AutostartManager`: reads and writes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex`.

## 4. Explicit Model Download & Offline Import (`audex-inference::downloader`)

- **Network isolation**: `ureq` is used exclusively inside `audex-inference::downloader` and invoked ONLY when the user clicks `Download` in `Settings -> Models`. No background update checks, telemetry, or audio/transcript HTTP requests exist anywhere in the codebase.
- **Download contract**:
  - Downloads pinned revision files from Hugging Face Hub over HTTPS using streaming chunked reads.
  - Emits progress callbacks (`bytes_downloaded`, `total_bytes`, `file_index`, `file_count`) to the Settings UI.
  - Checks an `AtomicBool` cancel flag on every chunk; cancellation aborts immediately and deletes partial `.part` files.
  - Computes streaming SHA-256 and refuses installation if the digest does not match the pinned catalog manifest.
- **Offline import contract**:
  - User selects a local folder via `Import Offline Folder…`.
  - Importer validates required filenames and SHA-256 digests against the pinned catalog entry, copies verified files atomically into `%LOCALAPPDATA%\Audex\models\<profile-id>\`, writes `manifest.json`, and makes the zero-network profile immediately selectable.

Last changed: #4 (2026-12-14)
