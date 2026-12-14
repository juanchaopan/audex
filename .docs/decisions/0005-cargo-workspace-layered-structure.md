# ADR 0005: Five-Crate Cargo Workspace for Compile-Time Architecture Enforcement

## Context

Audex combines pure domain logic (listening state machine, VAD gating, filename sanitization, config migrations) with platform-specific `unsafe` Win32, WASAPI, and ONNX Runtime integrations. Rust has no mainstream ArchUnit-style runtime linter, so module boundaries should be enforced mechanically rather than by convention alone.

## Options Compared

1. **Five-crate Cargo workspace (`audex-core`, `audex-audio`, `audex-inference`, `audex-ui`, `audex-app`)**: Enforces dependency direction at compile time; isolates `unsafe` to adapter crates while keeping `#![deny(unsafe_code)]` on `audex-core`; allows core unit/migration tests to build and run rapidly without Win32/GPU dependencies.
2. **Single Cargo crate with internal modules (`src/domain`, `src/audio`, `src/inference`, `src/ui`)**: Fewer `Cargo.toml` files, but Cargo cannot prevent domain code from importing `windows` or `ort`, pushing boundary enforcement to manual review.

## Decision

Adopt a **five-crate Cargo workspace** (`audex-core`, `audex-audio`, `audex-inference`, `audex-ui`, `audex-app`).

## Reasons

- Cargo's crate dependency graph mechanically guarantees that `audex-core` stays platform-agnostic and free of `unsafe` code.
- Adapters (`audex-audio`, `audex-inference`, `audex-ui`) cannot depend on one another, keeping components cleanly decoupled behind `audex-core` traits and easy to replace with test doubles in CI.
- Incremental compilation is faster because changes in UI or inference do not force recompiling unrelated crates.

## Costs

- Slightly more manifest boilerplate across five `Cargo.toml` files (mitigated by Cargo workspace dependency inheritance).

## When to Revisit

- If a new distinct runtime subsystem (such as a separate CLI utility or model downloader crate) warrants adding a sixth workspace crate.

Last changed: #1 (2026-12-13)
