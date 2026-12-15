# ADR 0015: Build-Time Embedded Windows Resources (`winresource`) and WiX Interactive Wizard Extensions

## Context

Issue `#15` upgrades Audex from a basic silent-style MSI package and icon-less executable to a standard Windows desktop installation experience:

- `audex.exe` needs an embedded multi-resolution Windows `.ico` and `VERSIONINFO` metadata (`FileVersion`, `ProductVersion`, `ProductName`, `FileDescription`) at build time.
- The `.msi` installer needs an English interactive wizard (`perMachine`, defaulting to `C:\Program Files\Audex`) with Welcome, Install Directory + optional "Create Desktop shortcut" checkbox, Progress, and Completion (`Finish` + default-checked non-elevated `Launch Audex` checkbox) screens, plus graceful closing of running `audex.exe` instances on install, upgrade, and uninstall.
- Both `audex.exe` and `installer/audex.wxs` (shortcuts and `ARPPRODUCTICON`) need a single canonical `.ico` source of truth.

## Options Compared

### Build-Time Windows Resource Embedding (`audex.exe`)

1. **`winresource` (`build-dependencies` in `audex-app`, MIT)**: Automatically locates Windows SDK `rc.exe` on developer machines and GitHub Actions `windows-2025` runners, embedding the multi-resolution `.ico` and `VERSIONINFO` fields derived from `Cargo.toml` with minimal `build.rs` code.
2. **`embed-resource` (`build-dependencies` in `audex-app`, MIT)**: Compiles a hand-authored `.rc` script via `rc.exe`, requiring a custom `VERSIONINFO` template in `build.rs`.
3. **Hand-rolled `build.rs` invoking `rc.exe` directly**: Adds zero crates, but requires custom Windows SDK discovery logic across installed SDK versions.

### Interactive MSI Wizard, Clean Close, and Non-Elevated Launch

1. **Official WiX v7 extensions (`WixToolset.UI.wixext` + `WixToolset.Util.wixext`, pinned to the `wix` version in `dotnet-tools.json`)**: Provides standard WiX UI dialog definitions for the interactive wizard, `<util:CloseApplication>` to send `WM_CLOSE` cleanly to running `audex.exe` instances before file replacement/removal, and `WixShellExec` to launch `audex.exe` non-elevated from the interactive `ExitDialog` on `Finish`. Zero custom C++ custom-action DLLs.
2. **Raw MSI UI tables and custom process-close / de-elevation actions without WiX extensions**: Avoids downloading the two WiX extensions during packaging, at the cost of hand-maintaining raw MSI dialog tables and fragile custom actions.

### Canonical `.ico` Asset Location

1. **`installer/assets/audex.ico`**: Single committed multi-resolution `.ico` shared by `crates/audex-app/build.rs` and `installer/audex.wxs`, already covered by the `installer/**` high-risk path rule.
2. **`assets/audex.ico` at repository root**: Adds a new top-level assets directory outside existing `installer/**` risk rules.

## Decision

- Add **`winresource` (MIT)** as a build-dependency of `audex-app` (thin binary entrypoint only; `audex-core` remains `#![deny(unsafe_code)]` with zero Win32 dependencies) to embed the multi-resolution `.ico` and `VERSIONINFO` metadata into `audex.exe`.
- Use the official WiX v7 extensions **`WixToolset.UI.wixext`** and **`WixToolset.Util.wixext`**, dynamically pinned to the exact `wix` tool version in `dotnet-tools.json` during `task package` so Renovate updates keep the WiX CLI and extensions locked in sync.
- Store the canonical multi-resolution icon at **`installer/assets/audex.ico`**, referenced by both `crates/audex-app/build.rs` and `installer/audex.wxs`.

## Reasons

- `winresource` is actively maintained, MIT-licensed (compatible with `deny.toml`), and eliminates brittle manual `rc.exe` path discovery and `.rc` `VERSIONINFO` boilerplate.
- `WixToolset.UI.wixext` and `WixToolset.Util.wixext` are first-party WiX v7 packages that cleanly solve interactive dialogs, graceful `WM_CLOSE` shutdown on upgrade/uninstall, and non-elevated launch on `Finish` while keeping `wix msi validate` clean with zero errors.
- Placing `audex.ico` under `installer/assets/` keeps packaging assets together and ensures icon changes automatically trigger high-risk review.

## Costs

- Adds one MIT build-only dependency (`winresource`) to `audex-app` (`chore(deps)` in Renovate).
- `task package` fetches/restores `WixToolset.UI.wixext` and `WixToolset.Util.wixext` from NuGet into the local WiX extension cache on first run (matching the existing `dotnet tool restore` step).

## When to Revisit

- If Audex later adopts a Burn bundle (`.exe` bootstrapper) or MSIX/Store packaging alongside or instead of `.msi`.
- If Audex introduces a multi-language localized installer requiring satellite `.wxl` packs beyond English.

Last changed: #15 (2026-12-15)
