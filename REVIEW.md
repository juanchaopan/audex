# Audex — Code Review Standards

Review language: **English**.

Every human reviewer and AI review subagent must enforce these project-specific standards in addition to general correctness, maintainability, and security:

1. **Strict Cargo workspace layering**: `audex-core` must have zero dependencies on `windows`, `ort`, or any adapter crate (`audex-audio`, `audex-inference`, `audex-ui`, `audex-app`) and must keep `#![deny(unsafe_code)]`. Adapters may depend only on `audex-core` and implement `audex-core` traits. `audex-app` wires adapters only and contains no business logic.
2. **Justified `unsafe` blocks only in FFI/Win32 adapters**: Any `unsafe` block (permitted only in FFI/Win32/COM adapter crates) must include a `// SAFETY:` comment stating the exact upheld invariant.
3. **Strict local-only privacy**: Audio capture and transcription code must never write raw audio samples to disk or initiate network connections.
4. **Non-blocking real-time threads**: Never block the Win32 UI message loop or WASAPI audio capture callbacks with model inference, disk I/O, or long-held locks.
5. **English UI and safe transcript filenames**: All user-visible strings and errors must be concise English. Generated `<date> <time> <summary>` filenames must sanitize path separators, control characters, and reserved Windows device names, and must write exclusively inside the user-configured output folder.
6. **No silent error swallowing**: Never silently ignore or swallow errors on audio-device hot-plug switches, startup migrations, or transcript file writes.
