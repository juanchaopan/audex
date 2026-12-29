# Audex — Agent Rules

## Languages

- **Code comments**: English
- **Documents** (`.docs/`, `README.md`, `CHANGELOG.md`, etc.): English
- **UI text and prototypes**: English
- **Issues, PR descriptions, and review comments**: English

## Architecture and Layering

Read `.docs/architecture.md` and `REVIEW.md` before changing code.

- `crates/audex-core`: Pure domain logic (`#![deny(unsafe_code)]`). Zero dependency on `windows`, `ort`, or any adapter crate.
- `crates/audex-audio`, `crates/audex-inference`, `crates/audex-ui`: Adapter crates depending only on `audex-core`. Every `unsafe` block must include a `// SAFETY:` comment explaining the invariant.
- `crates/audex-app`: Thin composition root and CLI entrypoint only.

## Task Commands

Always use the root `Taskfile.yml` commands rather than ad-hoc invocations:

| Command | Purpose |
|---|---|
| `task setup` | Configure `.githooks` and restore `.NET` local tools (WiX) |
| `task dev` | Run the application locally (`audex --smoke`) |
| `task format` | Check formatting (`cargo fmt --all -- --check`) |
| `task lint` | Run Clippy (`-D warnings`) and unused-dependency check (`cargo machete`) |
| `task typecheck` | Run strict warning-free type checking (`cargo check --workspace --all-targets`) |
| `task build` | Build the workspace (`cargo build --workspace`) |
| `task check` | Run all static checks (`format`, `lint`, `typecheck`, `check-deny`, `check-dup`, `check-secrets`, `check-docs`, `check-workflows`, `check-pins`) |
| `task check-pins` | Check the address, size and, where the server reports it, SHA-256 of every pinned model file and CUDA archive against the servers (needs the network) |
| `task test-unit` | Run unit and property tests (`cargo nextest run --workspace --lib --bins`) |
| `task test-component` | Run Direct2D WARP offscreen component and screenshot baseline tests |
| `task test-integration` | Run cross-crate pipeline integration tests |
| `task test-security` | Run security test cases (path sanitization, zero raw audio/network checks) |
| `task test-migration` | Run versioned local config/state migration tests |
| `task test-e2e` | Run end-to-end tests against the compiled `audex.exe` binary |
| `task test-smoke` | Run the desktop smoke check (`audex.exe --smoke`) |
| `task test-perf` | Run Criterion benchmarks and smoke latency/memory checks |
| `task migrate` | Run local config/state migrations (`audex --migrate`) |
| `task rebuild` | Rebuild/reset the local model cache (`audex --rebuild-cache`) |
| `task package` | Package release `.zip` and WiX `.msi` into `dist/` |

## How Changes Are Checked

1. **Git hooks (`.githooks/`)**:
   - `pre-commit`: `task format`, `task lint`, `task check-secrets`, `task check-docs`, `task check-workflows`.
   - `commit-msg`: `scripts/check-commit-msg.ps1` and `scripts/check-step.ps1 -Mode staged`.
   - `pre-push`: `task typecheck`, `task build`, `task test-unit`.
2. **Before opening a pull request**:
   - Run `task check`, `task test-all`, and `task test-smoke`.
   - Run all three independent pre-PR AI checks (always read `REVIEW.md` before reviewing; reference prompts live under `skills/implement/references/` in `https://github.com/juanchaopan/dev-workflow`):

| Check | Claude Code | Codex | Antigravity |
|---|---|---|---|
| AI simplification | `/simplify` (read `REVIEW.md`) | Independent subagent with `references/review-simplify.md` and `REVIEW.md` | Independent subagent with `references/review-simplify.md` and `REVIEW.md` |
| AI correctness review (`max`) | `/code-review max` (read `REVIEW.md`) | `git fetch origin && codex review --base origin/main` (read `REVIEW.md`) | Independent subagent with `references/review-correctness.md` at level `max` and `REVIEW.md` |
| AI security review | `/security-review` (read `REVIEW.md`) | Independent subagent with `references/review-security.md` and `REVIEW.md` | Independent subagent with `references/review-security.md` and `REVIEW.md` |

## Branch, Commit, and Issue Rules

- **Workflow**: GitHub Flow with **squash merge only** onto `main`. Never push directly to `main`.
- **Issue reference format**: `#12` (GitHub).
- **Branch naming**:
  - Issue branches: `<type>/<number>-<short-name>` where `<type>` is `feature`, `fix`, `refactor`, or `maintenance`.
  - Release branches: `release/<version>` (e.g., `release/1.0.0`).
  - Dependency updates: `renovate/*`.
  - Design prototypes: `scratch/<number>-<short-name>`.
- **Commit messages and PR titles**:
  - Conventional Commits, first line `<= 100` characters.
  - Issue branches map to commit type: `feature/` -> `feat`, `fix/` -> `fix`, `refactor/` -> `refactor`, `maintenance/` -> `chore`.
  - Issue branch commits and PR titles must end with the issue reference `(#<number>)`, e.g., `feat(audio): capture WASAPI loopback (#12)`.
  - Release branches use `chore(release): <version>` (no issue reference).
  - Renovate branches use `fix(deps): ...` or `chore(deps): ...` (no issue reference, no `Step:` trailer).
- **Step trailer and file boundaries** (issue branches):
  - Every commit on an issue branch must end with a `Step: <step>` trailer (`kickoff`, `architect`, `design`, `scaffold`, or `implement`).
  - `kickoff`: only `.docs/brief.md` or `.docs/reference/**`.
  - `architect`: only `.docs/architecture.md` or `.docs/decisions/**`.
  - `design`: only `.docs/design/**`.
  - `scaffold` and `implement`: only files outside `.docs/`.
