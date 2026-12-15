# ADR 0014: Scoped Automatic Download of `Silero VAD v6.3` for `Auto-listen`

## Context

Issue `#12` addresses first-run and mode-switching friction when Audex runs in its default `Auto-listen` mode (`voice_activated`): users who install an ASR profile often still see a `Models Required` error because `Silero VAD v6.3` (1.2 MB, MIT) was treated like a large user-selected catalog model requiring a manual `Download` click. Previously, ADR `0012` prohibited all background network requests and required manual user clicks for every model artifact, including the tiny required VAD runtime component.

## Options Compared

1. **Scoped automatic background download for `Silero VAD v6.3` only**:
   - When Audex launches in `Auto-listen` mode or the user switches from `Always-on` to `Auto-listen` while `Silero VAD v6.3` is missing, `audex-inference::downloader` automatically downloads and SHA-256-verifies the pinned `Silero VAD v6.3` file (1.2 MB, MIT) into `%LOCALAPPDATA%\Audex\models\silero-vad-v6.3\` over TLS (`rustls` + `rustls-platform-verifier` + Windows WinHTTP proxy discovery).
   - All ASR model profiles (63–639 MB) and optional add-on packs (`Remote Speaker Diarization`, `2-Speaker Overlap Separation`) remain strictly explicit user-initiated downloads only.
   - Zero network access in audio capture and transcription paths remains unchanged, and `Import Offline Folder...` continues to support offline installation of `Silero VAD v6.3`.
   - Keeps `.zip` and `.msi` installers lean by not bundling model weights.
2. **Require a modal confirmation prompt before downloading `Silero VAD v6.3`**:
   - Preserves strict zero background network calls on startup, but adds modal interruption friction on first run and whenever switching into `Auto-listen`.
3. **Bundle `Silero VAD v6.3` inside the `.zip` and `.msi` installers**:
   - Eliminates any runtime download for VAD, but mixes model weights into binary release artifacts (out of scope for issue `#12`) and complicates rebuildable cache management.

## Decision

Allow **scoped automatic background download strictly for the pinned, SHA-256-verified `Silero VAD v6.3` runtime component (1.2 MB, MIT)** via `audex-inference::downloader` when Audex launches in `Auto-listen` mode or switches to `Auto-listen` while VAD is not installed. Keep explicit user-initiated download only for all ASR profiles and optional add-on packs, preserve zero network access in audio capture and transcription, and keep offline folder import working for all models including `Silero VAD v6.3`.

## Reasons

- Eliminates the most common `Auto-listen` setup failure (`Silero VAD v6.3` missing) without surprising users with large model downloads or bundling model weights into installers.
- Keeps the security and privacy boundary clear, testable, and auditable: only one pinned 1.2 MB MIT artifact may auto-download when `Auto-listen` is active, verified by SHA-256 and Windows OS TLS trust store.
- Integrates cleanly with the existing model-readiness auto-start flow and `Import Offline Folder...` offline fallback.

## Costs

- Audex makes a single bounded HTTPS download to the pinned `Silero VAD v6.3` URL on first `Auto-listen` launch (or switch to `Auto-listen`) when VAD is not already cached.
- Offline users see a clear error in the compact `Auto-Listen VAD` status row and tray notification with `Retry` and `Import Offline Folder...` recovery paths.

## When to Revisit

- If enterprise air-gapped deployments request a dedicated installer flavor that bundles `Silero VAD v6.3` and a default ASR model offline.

Last changed: #12 (2026-12-14)
