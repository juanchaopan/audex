# ADR 0008: Full Static Check Suite and Native Git `core.hooksPath` Hooks

## Context

Audex uses Rust with `unsafe` Win32/WASAPI/ONNX Runtime FFI boundaries and strict local privacy guarantees. Static checks must enforce formatting, linting, architecture boundaries, license compliance, vulnerability scanning, duplicate code detection, secret scanning, workflow security, document formatting, and dev-workflow commit/step rules uniformly on Windows developer machines and GitHub Actions.

## Options Compared

### Static Check Coverage
1. **Full 17-subject suite**: `rustfmt`, `Clippy (-D warnings)`, `cargo-machete`, `rustc`, Cargo workspace architecture boundaries + `cargo-deny` (`bans`, `advisories`, `licenses`), `#![deny(unsafe_code)]` in `audex-core`, `jscpd`, GitHub `CodeQL` (Rust), `gitleaks`, `actionlint` + `zizmor`, `rumdl`, self-contained commit/step scripts, and pre-PR AI simplification/review/security subagents.
2. **Reduced suite (skipping `cargo-machete`, `jscpd`, `zizmor`, or using Node `markdownlint-cli2`)**: Slightly fewer tools to install, but leaves gaps in unused-dependency hygiene, code duplication, or GitHub Actions workflow security.

### Git Hook Manager
1. **Git native `core.hooksPath` (`.githooks/`)**: Zero external dependencies, works natively on Windows via a single `task setup` command.
2. **`lefthook`**: Fast Go binary with parallel hooks, requires separate installation.
3. **`prek` / `pre-commit`**: Hook registry ecosystem, requires separate installation and Windows hook compatibility verification.

## Decision

Enable the **full 17-subject static check suite** (skipping container/IaC scanning since no containers or cloud IaC exist) and manage local Git hooks using **native Git `core.hooksPath` pointing to `.githooks/`**.

## Reasons

- `cargo-deny` covers advisories, licenses, and banned/duplicate crates in one fast Rust tool.
- `rumdl` checks Markdown in pure Rust without extra Node lint tooling, while `jscpd` uses already-available Node for cross-file duplication checks.
- CodeQL and GitHub secret scanning are free on public repositories.
- Native `core.hooksPath` removes installation friction on Windows while delegating every check to the exact same `Taskfile.yml` / `scripts/` commands run in CI.

## Costs

- First-time local setup installs Rust CLI utilities (`cargo-deny`, `cargo-machete`, `rumdl`, `gitleaks`, `actionlint`, `zizmor`) and runs `jscpd` via pinned Node tooling (automated in `task setup` / `task install-tools`).

## When to Revisit

- If hook execution latency on large commits grows noticeably and parallel staged-file execution warrants switching from `.githooks/` to `lefthook`.

Last changed: #1 (2026-12-13)
