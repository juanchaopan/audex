# ADR 0021: Networked Check of Pinned Downloads

## Context

The application downloads two sets of files from addresses pinned in `audex-core`: the model catalog's files (Hugging Face and GitHub) and the CUDA runtime pack archives (NuGet and NVIDIA). A pinned address that the server does not serve makes the download fail for every user. A wrong pinned size breaks both the download and the offline import of the official files, even when their SHA-256 matches: a CUDA archive must have exactly the pinned size, and a model file must not be larger than its pin. The ordinary tests cannot notice either: they run offline with synthetic files, and a sum over all pinned sizes stays correct when individual errors cancel out. Only the servers know which addresses exist and how large the files are.

## Options Compared

### 1. When the Check Runs

1. **Before a PR, in PR CI as a blocking step, after merging to `main`, and before a release (Chosen)**:
   - An address the server does not serve, a wrong size, or a SHA-256 that differs from the one the server reports can never merge. An outage or a rate limit at one of the servers that outlasts the retries blocks merging until it ends.
2. **Before a PR and before a release only**:
   - Outages never block ordinary PRs, but CI does not catch a wrong pin until the release.
3. **Weekly schedule plus before a release**:
   - Also notices a file that changes on the server later, but a wrong pin can stay on `main` for up to a week.

### 2. How the Check Is Built

1. **Rust network test in `audex-inference`, run by `task check-pins` (Chosen)**:
   - Reads both pinned lists directly from `audex-core` and uses the HTTPS client the application already has, so it needs no new library and always checks the lists that ship.
2. **PowerShell script under `scripts/`**:
   - Needs no compilation, but reads the pins out of Rust source by text matching, which breaks when the files' layout changes.

### 3. One Command or One per Set

1. **One command for both sets (Chosen)**:
   - One CI step and one implementation; the failure message names each file that failed.
2. **A command per set**:
   - The name of the failing step shows which set is broken, at the cost of a second command and CI step to maintain.

## Decision

1. A Rust test in `audex-inference` asks the servers for the size of every model catalog file and every CUDA archive, reading response headers only. It fails when a server does not serve a file, reports no size, or reports a size different from the pinned one. Where the server reports the file's SHA-256, as Hugging Face does for files in its large-file storage, a digest different from the pinned one fails the check too. It reaches the servers the way the application's downloads do, through the same proxy settings and following redirects. Temporary failures are retried before they fail the check; after a rate limit, the retry waits for the reset time the server names, at most five minutes.
2. The ordinary test commands skip it, so they stay offline. `task check-pins` runs it, and `task check` includes it.
3. In CI it is a step in an existing required Windows job, so the required checks of the `main` ruleset cover it without a settings change.

## Reasons

- The check compares against the only authoritative source, at the moment a wrong value would enter the code.
- Response headers are enough to learn that a file exists, how large it is and, for large model files, what its SHA-256 is, so the check downloads no model or archive.

## Costs

- PR CI depends on `huggingface.co`, `github.com`, `api.nuget.org` and `developer.download.nvidia.com`, and the hosts they redirect to, being reachable.
- Small Hugging Face files and files on the other servers come without a SHA-256, so one with the pinned size but different content passes the check. Every SHA-256 and extracted DLL size is verified when a file is installed.

## When to Revisit

- If outages of the servers block merging repeatedly, move the check to a schedule plus the release PR.
- If the application gains another set of pinned downloads, add it to the check.
- If upstream repositories remove pinned files after they were merged, add a schedule so that this is noticed between PRs.

Last changed: #44 (2026-12-29)
