# ADR 0013: `rustls` (`ring`) + `rustls-platform-verifier` and Windows WinHTTP Proxy Discovery for Model Downloads

## Context

Issue `#7` reports real-world Windows failures when downloading Hugging Face model artifacts behind corporate VPNs and proxies (`Model download HTTP error: native tls: The message received was unexpected or badly formatted`, corresponding to Windows Schannel `SEC_E_ILLEGAL_MESSAGE`). Previously, `audex-inference::downloader` configured `ureq` with `native-tls-no-default` (Windows Schannel) and relied only on `ureq`'s default environment-variable proxy handling, ignoring Windows system proxy settings (`ProxyServer`, `ProxyOverride`, PAC/WPAD) and exposing users to Schannel TLS handshake failures on corporate proxies and CDNs.

## Options Compared

1. **`ureq` + `rustls` (`ring`) + `rustls-platform-verifier` + Windows WinHTTP proxy discovery (`Win32_Networking_WinHttp` + env vars + `socks-proxy`)**:
   - Replaces Windows Schannel with modern `rustls` TLS 1.2/1.3 using the `ring` crypto provider (builds cleanly on Windows MSVC with no `CMake` or `NASM` prerequisite).
   - Verifies server certificates through the Windows OS certificate store (`rustls-platform-verifier`), trusting corporate root CAs without disabling TLS verification.
   - Resolves both environment proxy variables (`HTTPS_PROXY`/`HTTP_PROXY`/`ALL_PROXY`/`NO_PROXY`) and Windows system proxy settings (manual proxy, per-protocol `http=`/`https=`/`socks=`, bypass rules, and PAC/WPAD) via our existing `windows` crate (`Win32_Networking_WinHttp`), with zero-dependency SOCKS support (`ureq`'s `socks-proxy` feature).
   - Adds `rustls` (`Apache-2.0 OR ISC OR MIT`) as a direct workspace dependency and adds the permissive `OpenSSL` license to `deny.toml` for `ring`.
2. **`ureq` + `rustls` (`aws-lc-rs`) + `rustls-platform-verifier` + Windows WinHTTP proxy discovery**:
   - Uses `ureq`'s default `rustls` feature without an extra direct `rustls` dependency.
   - Requires `CMake` (and recommends `NASM`) on every Windows developer machine (`aws-lc-sys`), which is not installed by default on developer workstations, and still requires adding `OpenSSL` to `deny.toml`.
3. **Replace `ureq` with native Windows WinHTTP (`Win32_Networking_WinHttp`)**:
   - Zero extra TLS/crypto crates and native Windows proxy/PAC/Schannel integration.
   - Requires substantial `unsafe` Win32 handle management, complicates hermetic mock-server tests, and retains Windows Schannel as the TLS implementation.

## Decision

Adopt **`ureq`** configured with **`rustls-no-provider`**, **`platform-verifier`**, **`socks-proxy`**, and **`gzip`**, paired with direct workspace dependency **`rustls`** (using the **`ring`** crypto provider) and **Windows WinHTTP proxy discovery** (`Win32_Networking_WinHttp`) plus standard proxy environment variables, strictly isolated inside `audex-inference::downloader`. Allow the permissive `OpenSSL` license in `deny.toml` for `ring`.

## Reasons

- Eliminates Windows Schannel `SEC_E_ILLEGAL_MESSAGE` failures while continuing to verify certificates strictly against the Windows OS trust store (including corporate root CAs).
- Works out of the box behind both environment-configured and Windows system/VPN/PAC/SOCKS proxies without adding custom in-app proxy UI or bypassing TLS verification.
- Preserves zero-CMake/zero-NASM Windows MSVC builds, pure OS-thread execution (no `tokio`), and fast hermetic local loopback HTTP tests.

## Costs

- Adds `rustls` as a direct dependency (and transitive `ring` + `rustls-platform-verifier`), modestly increasing binary size and compile time for `audex-inference`.
- Adds `OpenSSL` to the `cargo-deny` permissive license allowlist (with license clarification for `ring` if required by `cargo-deny`).

## When to Revisit

- If enterprise users require interactive NTLM/Kerberos proxy authentication dialogs or if a pure-Rust, audited, zero-C-build crypto provider for `rustls` matures and eliminates `ring`'s `OpenSSL` license dependency.

Last changed: #7 (2026-12-14)
