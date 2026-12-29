# Audex

Audex is a resident Windows desktop application written in Rust that captures system playback and microphone audio simultaneously, transcribes speech locally on GPU or CPU, displays live floating subtitles, and saves plain-text transcripts to a user-configured folder.

## Prerequisites (Windows 10/11 x64)

- **Rust toolchain**: Install via [rustup](https://rustup.rs/). Running Cargo in this repository automatically installs the pinned toolchain from `rust-toolchain.toml` (`1.100.1`).
- **Task runner (`task`)**: Install [Task](https://taskfile.dev/) on Windows:
  - `winget install --id Task.Task -e`
- **.NET SDK 10** (for WiX `.msi` installer packaging): `winget install --id Microsoft.DotNet.SDK.10 -e`
- **Node.js** (for duplicate code checks via `jscpd`): `winget install --id OpenJS.NodeJS -e`
- **Local check and test CLI tools** (recommended so local runs match CI):
  - `cargo install --locked cargo-deny@0.22.3 cargo-machete@0.10.1 cargo-nextest@0.9.152 cargo-llvm-cov@0.9.4 rumdl@0.4.2`
  - `winget install --id Gitleaks.Gitleaks -e`
  - `winget install --id rhysd.actionlint -e`
  - `winget install --id zizmorcore.zizmor -e`

## Quick Start

1. Configure Git hooks and restore local `.NET` tools (WiX):

   ```powershell
   task setup
   ```

2. Run the application locally (headless skeleton smoke run):

   ```powershell
   task dev
   ```

3. Run all static checks (format, lint, typecheck, dependency policy, duplicate code, secret scan, Markdown lint, workflow lint, and the address, size and, where the server reports it, SHA-256 of pinned downloads, which needs the network):

   ```powershell
   task check
   ```

4. Run the full test suite:

   ```powershell
   task test-all
   ```

5. Build release binaries and package the portable `.zip` and `.msi` installer into `dist/`:

   ```powershell
   task package
   ```
