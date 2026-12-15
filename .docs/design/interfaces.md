# Audex — Interfaces Design

## 1. CLI Entrypoint (`audex.exe`)

`audex.exe` is compiled with the Windows GUI subsystem (`IMAGE_SUBSYSTEM_WINDOWS_GUI`) so launching it from Windows Explorer, the Start Menu, or `HKCU Run` sign-in autostart never opens a persistent console window.

- When invoked with redirected/piped stdio (for example `--inference-worker`, `assert_cmd`, or shell redirection), `audex.exe` uses the inherited pipes directly without modifying console attachment.
- When invoked interactively from a terminal with an explicit CLI action flag (`--version`, `--migrate`, `--rebuild-cache`, `--smoke`) and no redirected stdout/stderr handle, `audex.exe` attaches to the parent console (`AttachConsole(ATTACH_PARENT_PROCESS)`) so diagnostic output and exit behavior remain visible.
- Normal resident tray launches (no action flag) never attach or allocate a console window.

| Flag | Purpose | Exit Behavior |
|---|---|---|
| *(no action flag)* | Launch resident Windows tray application with zero console window (single-instance guarded via named mutex) | Runs until user clicks `Exit` in tray menu |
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

## 3. Core Port Traits (`audex-core/src/ports.rs`) & Desktop UI Contracts

- `AudioSource` (`Me` | `Remote`) and `SpeakerLabel` (`Me` | `Remote` | `RemoteSpeaker(u8)`).
- `DualAudioFrame { source: AudioSource, samples: Vec<f32>, sample_rate_hz: u32, rms_dbfs: f32, timestamp_ms: u64 }`.
- `UtteranceEvent { source: AudioSource, speaker: SpeakerLabel, text: String, is_final: bool, overlap: bool, timestamp_ms: u64 }`.
- `AudioCapture` / `DualAudioCapture`: delivers 16 kHz mono frames for `Me` and `Remote`, exposes live RMS levels and device health/recovery events.
- `VoiceActivityDetector`: processes 512-sample (32 ms) 16 kHz frames on CPU and returns speech probability `0.0..=1.0`.
- `SpeechRecognizer` / `InferenceBackend`: processes audio frames, flushes utterances, and emits `UtteranceEvent`s.
- `SubtitleRenderer`: renders active subtitle lines (finalized + partial, speaker pills, `[Overlap]` badge, configurable font size, CJK/HiDPI support) or clears/hides when idle.
- `TrayNotifier`: updates tray icon state (`Idle`, `Monitoring`, `Listening`, `Transcribing`, `Error`), tooltip text, and non-blocking Windows tray notifications.
- `AutostartManager`: reads and writes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex`.
- **Desktop Settings Window (`audex-ui`)**:
  - Attaches the programmatic Audex `"A"` icon (`ICON_BIG` and `ICON_SMALL`) to the Settings window so `WM_GETICON`, title bar, taskbar button, and Alt+Tab display the Audex icon.
  - **Per-Monitor HiDPI sizing (`100%`–`200%` / `96`–`192` DPI)**: Computes the outer Settings window dimensions from the scaled logical client area via `AdjustWindowRectExForDpi` and scales control bounds, margins, and UI font metrics using `GetDpiForWindow` (updating geometry and font cleanly on `WM_DPICHANGED` across monitors) so the bottom `Save` and `Close` buttons and all three tabs always have full bottom margin and never clip.
  - **Win32 clipping & repaint contract**: Top-level Settings window and sibling controls use `WS_CLIPCHILDREN` / `WS_CLIPSIBLINGS` with consistent tab-control z-order (`HWND_BOTTOM` for the tab frame, child controls above it) and trigger explicit `RedrawWindow` / `InvalidateRect` refreshes on tab switches, window show from the tray, and live download progress updates so both model lists paint immediately without requiring row clicks.
  - **Two-list `Settings -> Models` contract**:
    - Compact top `Auto-Listen VAD` status row displays `Silero VAD v6.3` state (`Ready`, `Downloading (N%)`, or `Error: <reason>`) with a `Retry` button emitting `UiEvent::DownloadModel("silero-vad-v6.3")`; `silero-vad-v6.3` never appears in either model list.
    - **Installed Models** list contains installed ASR profiles and installed optional add-on packs (`Set Active` emits `UiEvent::SetActiveModel(profile_id)` immediately without requiring `Save` or overwriting unsaved edits on other tabs; `Delete` emits `UiEvent::DeleteModel(profile_id)`).
    - **Available Models Catalog** list contains not-yet-installed ASR profiles and optional add-on packs (`Download` / `Retry` emits `UiEvent::DownloadModel(profile_id)`; `Cancel` emits `UiEvent::CancelDownload(profile_id)`).

## 4. Scoped Model Download & Offline Import (`audex-inference::downloader`)

- **Network isolation**: `ureq` + `rustls` (`ring`) + `rustls-platform-verifier` + Windows WinHTTP proxy discovery live exclusively inside `audex-inference::downloader`. Automatic background downloads are restricted strictly to the pinned `Silero VAD v6.3` runtime component (`silero-vad-v6.3`, 1.2 MB, MIT) when Audex launches in `Auto-listen` mode, switches to `Auto-listen`, or receives `Start Listening` in `Auto-listen` while VAD is uninstalled. All ASR model profiles and optional add-on packs are downloaded ONLY when the user explicitly clicks `Download` or `Retry` in `Settings -> Models`. No background update checks, telemetry, or audio/transcript HTTP requests exist anywhere in the codebase.
- **TLS & proxy contract**:
  - Uses `rustls` (`ring` crypto provider) with `rustls-platform-verifier` so server certificates are strictly verified against the Windows OS certificate store (including corporate root CAs installed in Windows) without ever disabling TLS verification.
  - Resolves proxies in priority order: standard environment variables (`ALL_PROXY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`) first, then Windows user system proxy configuration via `Win32_Networking_WinHttp` (manual `ProxyServer`, per-protocol `https=`/`http=`/`socks=`, `ProxyOverride` bypass list, and PAC/WPAD auto-configuration) with HTTP CONNECT and SOCKS4/SOCKS5 support.
  - Reports clear, concise English diagnostics for TLS handshake/certificate and proxy errors without leaking proxy credentials in logs or UI messages.
- **Download contract**:
  - Downloads pinned revision files from GitHub / Hugging Face Hub over HTTPS using streaming chunked reads.
  - Emits progress callbacks (`bytes_downloaded`, `total_bytes`, `file_index`, `file_count`) to the Settings UI.
  - Checks an `AtomicBool` cancel flag on every chunk; cancellation aborts immediately and deletes partial `.part` files.
  - Computes streaming SHA-256 and refuses installation if the digest does not match the pinned catalog manifest.
- **Offline import contract**:
  - User selects a local folder via `Import Offline Folder…`.
  - Importer validates required filenames and SHA-256 digests against the pinned catalog entry (including `silero-vad-v6.3`, ASR profiles, and add-on packs), copies verified files atomically into `%LOCALAPPDATA%\Audex\models\<profile-id>\`, writes `manifest.json`, and makes the zero-network profile immediately usable.

Last changed: #12 (2026-12-14)
