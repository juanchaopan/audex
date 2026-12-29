# Audex — Interfaces Design

## 1. CLI Entrypoint (`audex.exe`) & Embedded Windows Resources

`audex.exe` is compiled with the Windows GUI subsystem (`IMAGE_SUBSYSTEM_WINDOWS_GUI`) so launching it from Windows Explorer, the Start Menu, a Desktop shortcut, or `HKCU Run` sign-in autostart never opens a persistent console window.

- **Embedded PE resources (`crates/audex-app/build.rs` via `winresource`)**:
  - Embeds the canonical multi-resolution Windows icon `installer/assets/audex.ico` (32bpp RGBA frames at `16×16`, `24×24`, `32×32`, `48×48`, `64×64`, and `256×256`: blue `#0067C0` rounded square, white geometric `"A"`, and cyan `#38BDF8` 3-bar audio waveform accent).
  - Embeds Windows `VERSIONINFO` metadata derived from workspace `Cargo.toml`: `FileVersion`, `ProductVersion`, `ProductName` (`Audex`), `FileDescription` (`Real-time local Windows audio transcription`), `OriginalFilename` (`audex.exe`), and `InternalName` (`audex`).
- When invoked with redirected/piped stdio (for example `--inference-worker`, `assert_cmd`, or shell redirection), `audex.exe` uses the inherited pipes directly without modifying console attachment.
- When invoked interactively from a terminal with an explicit CLI action flag (`--version`, `--migrate`, `--rebuild-cache`, `--smoke`) and no redirected stdout/stderr handle, `audex.exe` attaches to the parent console (`AttachConsole(ATTACH_PARENT_PROCESS)`) so diagnostic output and exit behavior remain visible.
- Normal resident tray launches (no action flag) never attach or allocate a console window.

| Flag | Purpose | Exit Behavior |
|---|---|---|
| *(no action flag)* | Launch resident Windows tray application with zero console window (single-instance guarded via named mutex `Local\AudexSingleInstance`) | Runs until user clicks `Exit` in tray menu or OS sends `WM_CLOSE` / `WM_ENDSESSION` |
| `--inference-worker` | Internal child worker process spawned by parent on speech onset / Always-on start; reads IPC commands from stdin and writes events to stdout | Exits cleanly on `Shutdown` command or parent EOF, releasing 100% GPU VRAM |
| `--version` | Print `audex <version>` | Exits `0` |
| `--migrate` | Run sequential local config migrations (`V1 -> V2`) and exit | Exits `0` on success, non-zero on error |
| `--rebuild-cache` | Safely clear and re-initialize marked model cache directory | Exits `0` on success, non-zero on error |
| `--smoke` | Run headless desktop smoke verification (migrations, config load, dual-source pipeline tick, WARP subtitle PNG render) | Exits `0` on success, non-zero on error |
| `--config-dir <path>` | Override `%APPDATA%\Audex` (used in tests and portable setups) | Modifier |
| `--cache-dir <path>` | Override `%LOCALAPPDATA%\Audex\models` (used in tests and portable setups) | Modifier |
| `--runtimes-dir <path>` | Override `%LOCALAPPDATA%\Audex\runtimes` (used in tests and portable setups for isolated CUDA runtime pack storage) | Modifier |

## 2. Parent-to-Worker Stdio IPC Protocol (`--inference-worker`)

Communication uses length-prefixed binary frames over anonymous stdin/stdout pipes (`u32` little-endian payload length + payload bytes, max frame `16 MiB`; worker stderr carries structured tracing logs only).

### Envelope Encoding

Each frame starts with a 1-byte kind tag:

- `0x01`: UTF-8 JSON control/result message (`WorkerRequest` / `WorkerResponse`).
- `0x02`: Binary PCM audio chunk (`u8` source tag: `0 = Mic`, `1 = System`; `u64` little-endian timestamp ms; `f32` little-endian per-frame VAD probability clamped to `0.0..=1.0`; `u8` VAD speech flag: `0 = non-speech`, `1 = speech`; `u32` little-endian sample count; followed by little-endian `f32` 16 kHz mono samples).

### Control Messages (`0x01`)

Parent -> Worker (`WorkerRequest`):

- `Init { profile_id, model_dir, execution_provider, enable_remote_diarization, enable_overlap_separation, diarization_dir, separation_dir, runtimes_dir }`
  - When `execution_provider` is `Auto` or `Cuda` and `runtimes_dir\cuda\` holds a valid SHA-256-verified CUDA runtime pack, `--inference-worker` registers worker-only `SetDllDirectoryW(canonical_cuda_dir)` and loads `runtimes_dir\cuda\onnxruntime.dll`.
  - When `execution_provider` is `DirectMl` or `Cpu` (or when no verified CUDA runtime pack is installed), `--inference-worker` stays on bundled `exe_dir\onnxruntime.dll` without calling `SetDllDirectoryW(cuda_dir)`. Parent-side Silero VAD always uses bundled `exe_dir\onnxruntime.dll`.
- `FlushSession` — finalize any buffered partial utterances and reset streaming decoders.
- `Shutdown` — flush and terminate process cleanly.

Worker -> Parent (`WorkerResponse`):

- `Ready { profile_id, active_ep, diarization_active, separation_active }`
- `Partial { source, speaker_label, text, timestamp_ms, overlap }`
- `Final { source, speaker_label, text, timestamp_ms, overlap }`
- `Error { code, message, recoverable, fallback_ep }`
- `ShutdownAck`

## 3. Core Port Traits (`audex-core/src/ports.rs`) & Desktop UI Contracts

- `AudioSource` (`Mic` | `System`) with display labels `"Mic"` and `"System"` (never hardcoded `"Me"` or `"Remote"`).
- `SpeakerLabel` (`Mic` | `System` | `Speaker(u8)`) with display labels `"Mic"`, `"System"`, and `"Speaker 1"`, `"Speaker 2"`, … (unified session-local neutral numbering across both `Mic` and `System` channels when diarization is enabled and installed).
- `DualAudioFrame { source: AudioSource, samples: Vec<f32>, sample_rate_hz: u32, rms_dbfs: f32, timestamp_ms: u64 }`.
- `VadFrameDecision { probability: f32, is_speech: bool }` — per-frame VAD probability (`0.0..=1.0`) and speech-gating decision evaluated by the parent pipeline and stored alongside buffered pre-speech frames and forwarded to the inference backend.
- `UtteranceEvent { source: AudioSource, speaker: SpeakerLabel, text: String, is_final: bool, overlap: bool, timestamp_ms: u64 }`.
- `AudioCapture` / `DualAudioCapture`, `audex-audio::aec`, & `audex-audio::noise_filter`: delivers 16 kHz mono frames for `Mic` and `System`, runs pure-Rust WebRTC AEC3 (`aec3`) inside `audex-audio` using `System` loopback as the render reference and `Mic` capture as the near-end input (adapting between `10 ms` / `160`-sample AEC3 frames and `32 ms` / `512`-sample VAD frames, bypassing AEC3 when `System` playback has been silent `< -60 dBFS` for `> 1.0 s`, and resetting AEC3 filter state on audio device change/recovery or OS wake), applies an unconditional lightweight pure-Rust `MicNoiseFilter` (`~85 Hz` 2nd-order Butterworth high-pass filter + `rustfft` stationary spectral noise floor suppressor, resetting on device recovery/wake and failing open on non-finite samples) to `Mic` frames ahead of Silero VAD and worker IPC while leaving `System` loopback frames untouched, exposes live post-filter `Mic` and `System` RMS levels, and emits neutral `Mic` / `System` device health/recovery events while keeping WASAPI capture in shared mode (`#16`).
- `VoiceActivityDetector`: processes 512-sample (32 ms) 16 kHz frames on CPU with independent per-source (`Mic` and `System`) recurrent states and returns speech probability `0.0..=1.0`.
- `SpeechRecognizer` / `InferenceBackend`: processes audio frames paired with their parent `VadFrameDecision` (`process_frame(&mut self, frame: &DualAudioFrame, vad: VadFrameDecision)`), segments utterances using per-channel VAD gating with hysteresis and hangover, suppresses degenerate repetitive hallucinations and non-speech artifacts across all ASR profiles, runs dual-channel CPU speaker diarization (`pyannote` + `3dspeaker`) across both `Mic` and `System` utterances when enabled and installed, flushes utterances, and emits `UtteranceEvent`s.
- `SessionCoordinator` independent per-channel partial tracking & defense-in-depth filtering (`audex-core/src/pipeline/coordinator.rs`): requires per-channel multi-frame Silero VAD onset confirmation before transitioning from `Monitoring` / `Listening` to `Transcribing`, stores separate `mic_partial` and `system_partial` slots (with monotonic update ordering) so concurrent partials never overwrite each other, applies shared model-agnostic non-speech/hallucination suppression before updating the overlay or persisting finalized utterances, renders up to 2 simultaneous live partial lines at the bottom of the 4-line `SubtitleSnapshot` (most-recently-updated last), keeps remaining slots above for recent finalized utterances, and clears only that channel's partial slot on finalization.
- `SubtitleRenderer` / `OverlayPresenter`: renders active subtitle lines (finalized + up to 2 live partials, neutral speaker pills with deterministic palette: `Mic` blue `#1d4ed8`, `System` amber `#b45309`, `Speaker N` cycling `#1d4ed8` -> `#b45309` -> `#0f766e` -> `#6d28d9`, `[Overlap]` badge, configurable font size `10..=32` pt, default `12` pt, CJK/HiDPI support) or clears/hides when idle.
- **`Win32SubtitleOverlayWindow` Compact Bottom-Anchored & Overflow-Safe Contract (`crates/audex-ui/src/overlay.rs`)**:
  - Stays hidden (`SW_HIDE`) whenever `!snapshot.visible || snapshot.lines.is_empty()`.
  - Uses compact baseline geometry at `12` pt default (`420` DIP width, max `132` DIP height) and scales proportionally across the full `10..=32` pt range (including scaling below `18` pt rather than clamping scale at `1.0`), clamped safely inside the primary monitor work area.
  - Dynamically measures the visible wrapped content height and hugs content snugly (e.g., ~`36` DIP for 1 short utterance at `12` pt), anchoring the bottom-right corner above the taskbar so the card grows upward as new lines arrive.
  - When multiple wrapped utterances or a long streaming partial exceed the maximum card height, keeps the newest utterance (including trailing wrapped lines and the cyan streaming indicator dot) fully visible at the bottom while evicting older utterances or cropping oldest wrapped lines from the top.
- `TrayNotifier`: updates tray icon state (`Idle`, `Monitoring`, `Listening`, `Transcribing`, `Error`), tooltip text, and non-blocking Windows tray notifications (`TrayNotification { level, title, body, action }`).
- **`Win32TrayHost` 5-State Palette & Clickable Notification Contract (`crates/audex-ui/src/tray.rs`)**:
  - 5-state tray icon palette `(badge_rgb, status_dot_rgb)`:
    - `Idle`: `#52525B` / `#A1A1AA` (neutral gray)
    - `Monitoring`: `#0067C0` / `#38BDF8` (Windows blue)
    - `Listening`: `#0F7B0F` / `#4ADE80` (green)
    - `Transcribing`: `#0891B2` / `#22D3EE` (healthy bright teal-cyan; no amber/warning tone)
    - `Error`: `#C42B1C` / `#FCA5A5` (red)
  - Stores the optional click action of only the most recently displayed `TrayNotification`: `Transcript Saved` attaches the saved local `.txt` file path, while any non-transcript notification (errors, device events, model downloads) clears the stored click target so clicking another notification never reveals a stale transcript.
  - Handles `NIN_BALLOONUSERCLICK` inside `WM_AUDEX_TRAY`: when a saved transcript path is active, emits `UiEvent::OpenTranscriptFile(PathBuf)` so the runtime validates the local path (rejecting NUL, UNC, device prefixes, and `..` traversal) and launches Windows File Explorer maximized (`SW_SHOWMAXIMIZED`) selecting the `.txt` file (`/select,<path>`), falling back to opening its parent output directory maximized if the file was moved or deleted.
- `AutostartManager`: reads and writes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex`.
- **`Win32TrayHost` Graceful Shutdown Message Contract (`crates/audex-ui/src/tray.rs`)**:
  - `WM_CLOSE`: Emits `UiEvent::ExitRequested` (falling back to `PostQuitMessage(0)` if the event channel is full or closed) and returns `LRESULT(0)` without delegating to `DefWindowProcW`, so the UI loop and coordinator thread flush active transcripts, shut down `--inference-worker`, remove the tray icon (`NIM_DELETE`), and release `Local\AudexSingleInstance` cleanly.
  - `WM_QUERYENDSESSION`: Returns `LRESULT(1)` (`TRUE`) immediately so Windows Restart Manager and Windows sign-out know Audex accepts graceful shutdown.
  - `WM_ENDSESSION`: When `wparam.0 != 0` (session ending), emits `UiEvent::ExitRequested` (with `PostQuitMessage(0)` fallback) and returns `LRESULT(0)`.
  - `WM_DESTROY`: When the window is destroyed externally (outside `Win32TrayHost::drop`), emits `UiEvent::ExitRequested` and posts `PostQuitMessage(0)` so the message loop never remains running without a tray host window.
- **Desktop Settings Window (`audex-ui`)**:
  - Attaches the programmatic Audex `"A"` icon (`ICON_BIG` and `ICON_SMALL`) to the Settings window so `WM_GETICON`, title bar, taskbar button, and Alt+Tab display the Audex icon.
  - **Per-Monitor HiDPI sizing (`100%`–`200%` / `96`–`192` DPI)**: Computes the outer Settings window dimensions from the scaled logical client area via `AdjustWindowRectExForDpi` and scales control bounds, margins, and UI font metrics using `GetDpiForWindow` (updating geometry and font cleanly on `WM_DPICHANGED` across monitors) so the bottom `Save` and `Close` buttons and all three tabs always have full bottom margin and never clip.
  - **Win32 clipping & repaint contract**: Top-level Settings window and sibling controls use `WS_CLIPCHILDREN` / `WS_CLIPSIBLINGS` with consistent tab-control z-order (`HWND_BOTTOM` for the tab frame, child controls above it) and trigger explicit `RedrawWindow` / `InvalidateRect` refreshes on tab switches, window show from the tray, and live download progress updates so both model lists paint immediately without requiring row clicks.
  - **`Settings -> Audio & Subtitles` neutral copy & font slider contract**:
    - Live meter labels read `Microphone (Mic) — <device> (16 kHz mono · AEC3)` and `System Playback (System) — <device> [Loopback]`.
    - Multi-speaker section reads `Multi-Speaker Handling` with checkbox `Enable multi-speaker diarization (Speaker 1 / Speaker 2)` (covering both `Mic` and `System` channels) and `Enable on-demand 2-speaker overlap separation (Conv-TasNet)`.
    - Font slider accepts `10..=32` pt (`default: 12 pt`) with inline error `"Subtitle font size must be between 10 and 32 pt."` for out-of-range values.
  - **Dynamic GPU detection, Execution Provider dropdown & CUDA Runtime Pack contract (`Settings -> Models` top card)**:
    - Displays real-time **Detected GPU** summary (`<Primary Adapter Name> (<X.X> GB VRAM)` or `No discrete GPU detected (CPU fallback)` when only software adapters exist) plus per-provider status badges (`DirectML Ready` / `DirectML Unavailable`, `CUDA Ready` / `CUDA Not Installed` / `CUDA Installing` / `CUDA Unavailable`).
    - Dynamic `Execution Provider` dropdown items:
      - `Auto` -> `Auto (CUDA + CPU)` when NVIDIA GPU + driver + verified CUDA pack ready; `Auto (DirectML + CPU)` when DirectML is available; `Auto (CPU only)` otherwise. Always selectable.
      - `DirectML` -> `DirectML (Available)` (or `DirectML (Unavailable — CPU fallback)`). Always selectable across NVIDIA, AMD, and Intel systems.
      - `CUDA` -> `CUDA (Ready)` (selectable when NVIDIA GPU + driver + verified pack ready); `CUDA (Not installed — install pack below)` (visible, unselectable until pack is installed); `CUDA (NVIDIA driver required)` (visible, unselectable when `nvcuda.dll` is missing); `CUDA (Requires NVIDIA GPU)` (visible, unselectable on AMD/Intel/CPU-only systems).
      - `CPU` -> `CPU`. Always selectable.
    - Compact **CUDA Runtime Pack** row (directly below `Execution Provider`, above `Auto-Listen VAD`):
      - Non-NVIDIA system: shows `Unavailable on non-NVIDIA GPU` + `Requires NVIDIA GPU` pill (no `Install` button).
      - NVIDIA system, driver missing: shows `NVIDIA driver >= 528.33 required (nvcuda.dll not found)` + `Import Offline Folder…` disabled / `Install` disabled.
      - NVIDIA system, not installed: shows `Not installed (~1.50 GB download / 1.94 GB disk)` with inline license notice (`Official NuGet & NVIDIA Redist (~1.50 GB download / ~1.94 GB disk) · Subject to MIT & NVIDIA CUDA / cuDNN EULAs · Never downloads automatically`) and explicit `Install` (`UiEvent::InstallCudaRuntime`) + `Import Offline Folder…` (`UiEvent::ImportCudaRuntimeOffline(PathBuf)`) buttons.
      - NVIDIA system, installing: shows active archive stage (`Downloading archive N/5 (...)` or `Extracting & verifying SHA-256...`), progress bar (`XX% · downloaded / 1.50 GB`), and `Cancel` (`UiEvent::CancelCudaRuntimeInstall`) button.
      - NVIDIA system, ready: shows `Ready (1.94 GB · ORT 1.24.4 + CUDA 12.8 / cuDNN 9)` with `Delete` (`UiEvent::DeleteCudaRuntime`) button.
      - NVIDIA system, error: shows concise inline error message with `Retry` (`UiEvent::InstallCudaRuntime`) and `Import Offline Folder…` buttons.
  - **Two-list `Settings -> Models` contract**:
    - Compact top `Auto-Listen VAD` status row displays `Silero VAD v6.3` state (`Ready`, `Downloading (N%)`, or `Error: <reason>`) with a `Retry` button emitting `UiEvent::DownloadModel("silero-vad-v6.3")`; `silero-vad-v6.3` never appears in either model list.
    - **Installed Models** list contains installed ASR profiles and installed optional add-on packs (`Speaker Diarization`, `2-Speaker Overlap Separation`; `Set Active` emits `UiEvent::SetActiveModel(profile_id)` immediately without requiring `Save` or overwriting unsaved edits on other tabs; `Delete` emits `UiEvent::DeleteModel(profile_id)`).
    - **Available Models Catalog** list contains not-yet-installed ASR profiles and optional add-on packs (`Download` / `Retry` emits `UiEvent::DownloadModel(profile_id)`; `Cancel` emits `UiEvent::CancelDownload(profile_id)`).

## 4. Scoped Model & CUDA Runtime Acquisition (`audex-inference::downloader` & `audex-inference::cuda_runtime`)

- **Network isolation**: `ureq` + `rustls` (`ring`) + `rustls-platform-verifier` + Windows WinHTTP proxy discovery + pure-Rust `zip` extraction live exclusively inside `audex-inference::downloader` and `audex-inference::cuda_runtime`. Automatic background downloads are restricted strictly to the pinned `Silero VAD v6.3` runtime component (`silero-vad-v6.3`, 1.2 MB, MIT) when Audex launches in `Auto-listen` mode, switches to `Auto-listen`, or receives `Start Listening` in `Auto-listen` while VAD is uninstalled. All ASR model profiles, optional add-on packs, and the optional CUDA runtime pack are downloaded ONLY when the user explicitly clicks `Download`, `Install`, or `Retry` in `Settings -> Models`. No background update checks, telemetry, or audio/transcript HTTP requests exist anywhere in the codebase.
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

## 5. Windows MSI Installer Interface (`installer/audex.wxs`)

- **Scope & Upgrade**: `Scope="perMachine"`, `UpgradeCode="7E4D8C1F-9B6A-4E53-A1C2-8F3D0B2E5A94"`, `MajorUpgrade` with `AllowSameVersionUpgrades="yes"` and downgrade error `"A newer version of [ProductName] is already installed."`
- **Public MSI Properties & Windows Installed Apps Metadata**:

| Property | Default | Purpose |
|---|---|---|
| `INSTALLFOLDER` (`WIXUI_INSTALLDIR`) | `C:\Program Files\Audex\` | Target installation folder editable in the wizard (`Change...`) or via `msiexec INSTALLFOLDER=...` |
| `INSTALLDESKTOPSHORTCUT` | *(unset / unchecked)* | Set to `1` to create the optional Desktop `Audex` shortcut (`DesktopFolder`) |
| `WIXUI_EXITDIALOGOPTIONALCHECKBOX` | `1` (checked) | Controls the Completion page `Launch Audex` checkbox (`WIXUI_EXITDIALOGOPTIONALCHECKBOXTEXT="Launch Audex"`) |
| `WixShellExecTarget` | `[#AudexExe]` | Target binary launched non-elevated via `WixShellExec` when `Finish` is clicked with `Launch Audex` checked |
| `ARPPRODUCTICON` | `AudexIcon` (`installer/assets/audex.ico`) | Application icon displayed in Windows Installed Apps / Add or Remove Programs |
| `ARPINSTALLLOCATION` | `[INSTALLFOLDER]` (set after `CostFinalize`) | Populates `InstallLocation` in Windows Installed Apps |

- **Shortcuts & Cleanup**:
  - Start Menu shortcut (`ProgramMenuFolder\Audex\Audex.lnk`) is always created with `Icon="AudexIcon"` and removed cleanly on uninstall.
  - Optional Desktop shortcut (`DesktopFolder\Audex.lnk`) is created when `INSTALLDESKTOPSHORTCUT="1"` with `Icon="AudexIcon"` and removed cleanly on uninstall.
  - Uninstall (`REMOVE="ALL" AND NOT UPGRADINGPRODUCTCODE`) removes `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex`.

- **CUDA runtime pack download, offline import & delete contract (`audex-inference::cuda_runtime`)**:
  - `Install` streams each of the 5 pinned archives from `api.nuget.org` and `developer.download.nvidia.com` through the shared proxy/TLS stack into `%LOCALAPPDATA%\Audex\runtimes\.staging-<id>\`, checks the `AtomicBool` cancel flag on every chunk, verifies each archive's pinned SHA-256 before opening it with `zip`, extracts only the allowlisted `.dll` basenames (rejecting any entry containing `..`, drive prefixes, or non-allowlisted names), verifies every extracted DLL's pinned SHA-256 and exact byte length, writes `manifest.json`, and atomically promotes the directory to `%LOCALAPPDATA%\Audex\runtimes\cuda\`.
  - `Import Offline Folder…` inspects the selected local folder without making any network calls: if all 14 allowlisted `.dll` files exist in the folder, it copies and SHA-256-verifies them into staging; otherwise if the 5 pinned `.nupkg`/`.zip` archive filenames exist, it verifies their archive SHA-256s, extracts the 14 allowlisted DLLs, and verifies each DLL's SHA-256 before atomic promotion.
  - `Delete` removes `%LOCALAPPDATA%\Audex\runtimes\cuda\` cleanly after the runtime shuts down any active `--inference-worker` holding CUDA DLL locks, never touching `%LOCALAPPDATA%\Audex\models\`, system `PATH`, or `C:\Program Files\Audex\`.

Last changed: #42 (2026-12-28)
