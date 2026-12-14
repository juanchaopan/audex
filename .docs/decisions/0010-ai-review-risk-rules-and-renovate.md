# ADR 0010: Pre-PR `max` AI Review, Risk Rules, Renovate, and GitHub Branch Rules

## Context

Audex is maintained with AI-assisted workflows and needs strong pre-merge quality gates, clear PR risk classification, automated pinned dependency updates across Cargo, Rust toolchains, GitHub Actions, and CLI tools, and strict GitHub `main` branch protection — while keeping operating costs at `$0`/month.

## Options Compared

### AI Review
1. **Pre-PR independent subagents (`review-simplify`, `review-correctness` at `max`, `review-security`) + no CI AI reviewer**: Maximum thoroughness before opening PRs with `$0` API key cost and no extra GitHub reviewer app.
2. **Pre-PR subagents + CI AI reviewer (Claude, Codex, PR-Agent, ai-review, or Kodus)**: Adds automated PR inline comments in CI, but requires paid LLM API keys (or a self-hosted server for Kodus) and secret management.

### Dependency Updates
1. **Mend Renovate Community Cloud GitHub App (free) + GitHub Dependabot security alerts kept on (version updates off)**: Covers Cargo, `rust-toolchain.toml`, GitHub Actions SHA digests, and custom regex managers for pinned CLI tool versions, emitting `fix(deps)` and `chore(deps)` PR titles natively.
2. **GitHub Dependabot (`.github/dependabot.yml`)**: Zero app install, but cannot update pinned CLI tool versions in workflows or `Taskfile.yml`.
3. **Self-hosted Renovate via `renovatebot/github-action`**: No third-party app, but requires managing a custom PAT (`RENOVATE_TOKEN`) so Renovate PRs trigger CI.

### Remote Issue Branches
1. **Keep remote issue branches forever after squash merge** (recommended by dev-workflow for step/commit traceability).
2. **Auto-delete remote branches on merge**.

## Decision

Use **pre-PR AI correctness review at level `max`** with **no CI AI reviewer**, adopt the full **`REVIEW.md` and `risk-rules.txt`** (marking workflow/config/baselines/migrations/`audex-audio`/`audex-inference`/`audex-core/src/storage`/`installer` as high risk), use **Mend Renovate Community Cloud** with Dependabot alerts enabled, and configure a GitHub **`main` Ruleset** enforcing PR-only squash merges, up-to-date branches, conversation resolution, required CI checks, and **permanent remote issue branches**.

## Reasons

- Keeps ongoing operating cost at `$0`/month with zero custom repository secrets to rotate or protect.
- Marking audio, inference, storage, migrations, and installer paths as high risk guarantees human/independent review on every privacy, FFI, and upgrade boundary.
- Renovate prevents silent version drift across Rust, GitHub Actions digests, and CLI linters.

## Costs

- Requires a one-time free installation of the Mend Renovate GitHub App on `juanchaopan/audex` during scaffold.
- `max`-level pre-PR AI review takes more time and tokens per PR than `medium`/`high`.

## When to Revisit

- If external human contributors begin opening PRs directly on GitHub (consider enabling a CI AI reviewer).
- If `max` review turnaround becomes slower than needed on routine changes (adjust to `high`).

Last changed: #1 (2026-12-13)
