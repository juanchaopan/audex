# ADR 0021: Networked Check of Pinned CUDA Archive Sizes

## Context

The CUDA runtime pack installer and offline importer reject an archive whose byte size differs from the size pinned in `audex-core`, even when its SHA-256 matches. A wrong pinned size therefore makes both the download and the import of the official archives fail. The ordinary tests cannot notice this: they run offline with synthetic archives, and a sum over all pinned sizes stays correct when individual errors cancel out. Only the official servers know the real sizes.

## Options Compared

### 1. When the Check Runs

1. **Before a PR, in PR CI as a blocking step, after merging to `main`, and before a release (Chosen)**:
   - A wrong size can never merge. An outage at NuGet or NVIDIA that outlasts the retries blocks merging until the server is back.
2. **Before a PR and before a release only**:
   - Outages never block ordinary PRs, but CI does not catch a wrong size until the release.
3. **Weekly schedule plus before a release**:
   - Also notices a file that changes on the server later, but a wrong size can stay on `main` for up to a week.

### 2. How the Check Is Built

1. **Rust network test in `audex-inference`, run by `task check-cuda-pins` (Chosen)**:
   - Reads the pinned list directly from `audex-core` and uses the HTTPS client the application already has, so it needs no new library and always checks the list that ships.
2. **PowerShell script under `scripts/`**:
   - Needs no compilation, but reads the sizes out of Rust source by text matching, which breaks when the file's layout changes.

## Decision

1. A Rust test in `audex-inference` asks each official server for the size of every pinned CUDA archive, reading response headers only, and fails when a size differs from the pinned one or when a server reports none. It reaches the servers the way the installer does, through the same proxy settings and following redirects. Network errors are retried before they fail the check.
2. The ordinary test commands skip it, so they stay offline. `task check-cuda-pins` runs it, and `task check` includes it.
3. In CI it is a step in an existing required Windows job, so the required checks of the `main` ruleset cover it without a settings change.

## Reasons

- The check compares against the only authoritative source, at the moment a wrong value would enter the code.
- Response headers are enough to learn the size, so the 1.50 GiB pack is never downloaded in CI.

## Costs

- PR CI depends on `api.nuget.org` and `developer.download.nvidia.com` being reachable.
- The check covers sizes only. SHA-256 digests and extracted DLL sizes are verified when the pack is installed.

## When to Revisit

- If outages of the official servers block merging repeatedly, move the check to a schedule plus the release PR.
- If another set of large pinned downloads needs the same protection, extend the check to cover it.

Last changed: #42 (2026-12-28)
