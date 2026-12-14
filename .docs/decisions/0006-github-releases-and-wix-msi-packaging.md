# ADR 0006: Production-Only GitHub Releases Target with Portable Zip and WiX MSI Packaging

## Context

Audex is a standalone Windows desktop application distributed directly to end users with no cloud backend or server endpoints. It needs clean, reproducible Windows packaging and release automation at `$0`/month operating cost.

## Options Compared

### Deployment Targets
1. **Production only (GitHub Releases) — no separate staging environment**: Every merge to `main` runs full CI, release build, and desktop smoke verification; formal user downloads are published via `/release` and `/deploy production` (`$0`/month).
2. **Staging (GitHub Pre-release updated on every `main` merge) + Production (GitHub Releases)**: Gives continuously updated prerelease downloads on every merge, at the cost of noisy prerelease churn.

### Windows Packaging Format
1. **Portable `.zip` + Inno Setup `.exe`**: Pre-installed on GitHub runners, easy Start Menu and autostart options.
2. **Portable `.zip` + WiX Toolset `.msi`**: Standard enterprise-grade Windows MSI installer supporting clean installation, upgrades, silent deployment, and standard Windows uninstall.
3. **Portable `.zip` only**: Minimal packaging effort, but lacks Windows installer integration and Start Menu shortcuts.

## Decision

Use a **production-only deployment target on GitHub Releases (`juanchaopan/audex`)** with **portable `.zip` and WiX Toolset `.msi`** packaging (`$0`/month, no cloud infrastructure or IaC).

## Reasons

- Matches desktop software delivery semantics without creating prerelease churn on every pull request merge.
- WiX `.msi` gives users a clean, standard Windows installer alongside an extraction-ready portable `.zip` archive.
- Uses existing public GitHub repository storage at `$0`/month with no external cloud credentials or secrets.

## Costs

- WiX `.wxs` authoring is slightly more verbose than Inno Setup.
- Code signing certificates are not purchased initially, so Windows SmartScreen may show an unsigned-publisher warning until a certificate is added later.

## When to Revisit

- If beta testers need continuously updated nightly installers (add a `staging` pre-release target).
- If Audex is later published to Microsoft Store (`MSIX`) or `winget`, or obtains a Windows code-signing certificate.

Last changed: #1 (2026-12-13)
