# ADR 0009: Six-Subject Testing Strategy, Direct2D WARP Baselines, and Full Local Runs

## Context

Audex needs automated verification of domain rules, Win32/Direct2D visual fidelity, cross-crate audio/inference pipelines, real executable startup/smoke behavior, latency/resource budgets, privacy/security guarantees, and config/state migrations — running cleanly on headless `windows-2025` GitHub Actions runners (no GPU, no audio hardware) and on Windows developer machines (real GPU and WASAPI).

## Options Compared

### Test Subjects
1. **Six active subjects (Unit, Component with Direct2D WARP offscreen pixel baselines, Integration, End-to-end incl. Smoke, Performance & load, Security cases, Migration)**; skip Contract (single binary) and Web DAST (no network server).
2. **Five active subjects (omitting Component offscreen pixel baselines)**: Lower UI test maintenance, but loses automated visual regression detection for the subtitle overlay and settings views.

### Performance & Load Execution
1. **GitHub Actions `windows-2025` manual `/perf-test` workflow (`$0`/month on public repo) for CPU latency, idle RAM, and idle CPU + local `task perf` on the developer GPU for CUDA/DirectML VRAM & latency**.
2. **Local-only performance runs**: No CI benchmark artifacts.
3. **Self-hosted GPU runner**: Real GPU benchmarks in CI, but requires maintaining always-on GPU hardware or paying `$50–$200+`/month for cloud GPU runners.

### Timings & Local Scope
1. **Standard six-timing schedule (all applicable checks required on PR CI) with full local test runs**: Unlimited free CI minutes on public GitHub (~200–400 min/month estimated) and zero risk of local affected-only selection missing indirect regressions.
2. **Lighter PR CI / affected-only local runs**: Slightly faster PR loop, but delays catching vulnerabilities, duplication, or indirect regressions.

## Decision

Adopt the **six active test subjects** (using `cargo-nextest`, `rstest`, `mockall`, `proptest`, `cargo-llvm-cov`, Direct2D+WIC WARP offscreen screenshots, `tempfile`, `assert_cmd`, and `criterion`), run **full tests locally** under the **standard six-timing schedule**, and run **`/perf-test` on GitHub `windows-2025` (`$0`/month) paired with local GPU `task perf`**.

## Reasons

- Direct2D WARP software rendering guarantees identical pixel outputs across headless CI runners and developer GPUs.
- Every formal architecture metric maps directly to an automated test subject.
- Unlimited free CI minutes on a public GitHub repository make full PR CI gating cost-free.

## Costs

- Maintaining Direct2D WARP offscreen screenshot baselines requires updating snapshots (high-risk path) whenever UI designs intentionally change.
- GPU VRAM verification remains a local `task perf` step until/unless a GPU CI runner is added.

## When to Revisit

- If the repository ever becomes private on GitHub Free (where Windows runner minutes count 2x against the 2,000 min/month quota) or if a self-hosted GPU runner becomes available for CI CUDA/DirectML benchmarks.

Last changed: #1 (2026-12-13)
