# ADR 0012: Pure-Rust Filename Summarizer, Isolated Explicit Model Downloader, and Supporting Libraries

## Context

Issue `#4` requires:
1. Generating concise `<date> <time> <summary>.txt` transcript filenames locally within the low-VRAM hardware budget.
2. Scoped HTTPS model downloads with progress, cancellation, and SHA-256 verification into `%LOCALAPPDATA%\Audex\models\` (automatic download strictly limited to `Silero VAD v6.3` in `Auto-listen` per ADR `0014`, explicit user-initiated download only for all ASR profiles and optional add-on packs, and zero network access from audio/transcription code), plus offline directory import.
3. Pure-Rust audio Mel/STFT feature extraction, JSON tokenizer/IPC handling, and local wall-clock timestamp formatting without introducing an async runtime (`tokio`).

## Options Compared

### Filename Summarization
1. **Pure-Rust extractive keyphrase summarizer in `audex-core`**: Strips speaker/timestamp prefixes, performs Unicode + CJK bigram tokenization with positional/length-weighted TF and bigram phrase scoring + English/CJK stopword filtering, and applies strict Windows filename sanitization (`0 MB` disk/VRAM/RAM delta, `0.009–0.155 ms` latency, `"Transcript"` fallback).
2. **Neural ONNX summarizer (`flan-t5-small` or `SmolLM2-135M`)**: Rejected in Spike `#3` — `flan-t5-small` copied timestamps, returned empty strings on CJK, and hallucinated; `SmolLM2-135M` consumed 455 MB RAM (exceeding budget), hallucinated URLs, and emitted AI refusal strings.

### Explicit Model Download HTTP Client
1. **`ureq` (sync HTTPS client, MIT OR Apache-2.0)** isolated in `audex-inference::downloader`: Pure safe Rust, no `tokio` runtime, streaming reader for chunked progress and cancellation, easy hermetic testing against a local `127.0.0.1` mock HTTP server.
2. **WinHTTP via `windows` crate (`Win32_Networking_WinHttp`)**: Zero extra crate and native Windows proxy/TLS, but requires `unsafe` Win32 handle management and complicates hermetic CI mock-server tests.

### Supporting Crates
- **`rustfft`** (MIT OR Apache-2.0): Pure-Rust zero-`unsafe` FFT for Mel/STFT feature extraction.
- **`serde_json`** (MIT OR Apache-2.0): Standard JSON parser for Hugging Face `tokenizer.json` / vocab configs and parent↔worker IPC control messages.
- **`jiff`** (MIT OR Unlicense): Actively maintained pure-Rust local wall-clock timestamps for transcript filenames and `[HH:MM]` utterance prefixes (chosen over `chrono`, which is flagged unmaintained under `RUSTSEC-2026-0543`).

## Decision

Adopt the **pure-Rust extractive keyphrase filename summarizer** in `audex-core`, and add **`ureq`** (isolated strictly to `audex-inference::downloader` for automatic `Silero VAD v6.3` setup in `Auto-listen` and explicit user-initiated ASR/add-on downloads), **`rustfft`**, **`serde_json`**, and **`jiff`** as direct workspace dependencies.

## Reasons

- Meets all performance, VRAM, and CJK/English reliability requirements with zero extra model downloads or neural hallucination risk.
- Preserves the pure OS-thread runtime architecture (no `tokio`) and `#![deny(unsafe_code)]` in `audex-core`.
- Keeps network capability strictly isolated to `audex-inference::downloader` (scoped auto-download for `Silero VAD v6.3` in `Auto-listen` and explicit user-initiated downloads for ASR/add-ons) so security tests and code review can enforce zero network access in audio capture and transcription paths.

## Costs

- Extractive summaries produce concise keyword phrases rather than abstractive prose sentences.
- Adds four well-maintained permissive crates (`MIT`/`Apache-2.0`/`Unlicense`) to `Cargo.toml` and `Cargo.lock`.

## When to Revisit

- If a future non-MVP issue requests abstractive multi-paragraph meeting notes (rather than short filename titles) and users opt into a dedicated local LLM tier.

Last changed: #12 (2026-12-14)
