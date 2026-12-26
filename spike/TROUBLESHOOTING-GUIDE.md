# Audex Corporate Windows PC Model Download Troubleshooting Guide (Spike #39)

This guide helps pinpoint the exact reason Audex portable `.zip` model downloads fail on a corporate Windows PC — **without Agy, without administrator privileges, and without changing any system or security settings**.

## Safety Guarantees

- **100% read-only**: Neither these steps nor `diagnose-corporate-download.ps1` modifies Windows proxy settings, registry keys, certificate stores, firewall rules, or Audex config/cache.
- **No TLS bypass**: Nothing disables certificate verification for downloads or bypasses corporate security controls.
- **Credential-redacting**: Proxy usernames/passwords, URL query tokens, and local Windows usernames are automatically redacted before writing the report.

---

## Step 1 — Copy the Diagnostic Script to Your Corporate PC

Copy **`diagnose-corporate-download.ps1`** into the same folder where you extracted the Audex portable `.zip` (the folder containing `audex.exe`).

Open **Windows PowerShell** (no admin needed) and `cd` into that folder:

```powershell
cd "C:\path\to\your\audex-portable-folder"
```

---

## Step 2 — Capture Audex's Full Local Debug Logs (Layer 1)

Because `audex.exe` is a Windows GUI tray app, it hides console output by default and tray balloons truncate long error messages to ~255 characters. Redirecting stdout and stderr to files captures Audex's complete internal proxy, redirect, and TLS error messages.

1. **Close any running Audex instance first** (right-click the Audex tray icon -> **Exit**). If an old instance is still running, the new launch exits immediately without logging the download attempt. Verify no `audex` process is running:

   ```powershell
   Get-Process -Name audex -ErrorAction SilentlyContinue
   ```

   If nothing is printed, Audex is fully closed.

2. **Launch Audex with `RUST_LOG=debug` redirected to log files:**

   ```powershell
   $env:RUST_LOG = "debug"
   $env:NO_COLOR = "1"
   Start-Process -FilePath ".\audex.exe" `
       -RedirectStandardOutput ".\audex-stdout.log" `
       -RedirectStandardError ".\audex-stderr.log"
   ```

3. **Reproduce the failure once:**
   - Open Audex **Settings -> Models** (right-click the tray icon -> **Settings**).
   - Trigger the model download that fails (e.g., **Retry** on **Silero VAD v6.3** and/or **Download** on **Streaming Bilingual EN/ZH**).
   - Wait until the failure error appears in Audex.

4. **Exit Audex cleanly** (right-click the tray icon -> **Exit**) so all buffered log lines flush to `audex-stdout.log` and the file lock is released.

---

## Step 3 — Run the Read-Only Diagnostic Script (Layers 1–4)

In the same PowerShell window, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\diagnose-corporate-download.ps1
```

> **Note if corporate Group Policy blocks `-ExecutionPolicy Bypass` (`AllSigned`):**
> You do not need to change execution policy. You can inspect `diagnose-corporate-download.ps1` in Notepad, or copy-paste its contents directly into the PowerShell prompt if policy permits.

The script takes ~10–30 seconds and writes a single plain-text report to:

```text
.\audex-diag-report.txt
```

It automatically checks all four layers:

- **Layer 1**: Extracts sanitized proxy/download/TLS error lines from `.\audex-stdout.log` and `.\audex-stderr.log`.
- **Layer 2**: Reads proxy env vars (`HTTPS_PROXY`, `HTTP_PROXY`, `ALL_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, etc.), HKCU IE/WinINET settings, `WinHttpGetIEProxyConfigForCurrentUser` (exact API Audex uses), live `WinHttpGetProxyForUrl` (both `fAutoLogonIfChallenged=FALSE` as Audex currently does and `TRUE` as Edge does), and `netsh winhttp show proxy`.
- **Layer 3**: Tests DNS and hop-by-hop redirects (`Range: bytes=0-0`, max 1 byte transferred) against `github.com` (`Silero VAD v6.3`), `huggingface.co` (`tokens.txt`), and Hugging Face's LFS/Xet redirect host (`cas-bridge.xethub.hf.co` / `cdn-lfs*.hf.co`) — comparing **unauthenticated** (like Audex/`ureq`) vs **Windows Integrated Auth** (like Edge/Chrome) to catch `HTTP 407` NTLM/Kerberos proxy auth or `HTTP 403` firewall blocks.
- **Layer 4**: Inspects the observed TLS certificate chain (directly or via HTTP `CONNECT` through the detected proxy) and audits it against Windows `X509Chain` and `rustls-platform-verifier` requirements (SAN extension, X.509 v3, SHA-256+, BasicConstraints CA flag, EKU Server Authentication, Windows Root CA store presence, and corporate TLS MITM detection).

---

## Step 4 — Review & Share the Sanitized Report

1. Open `audex-diag-report.txt` in Notepad and skim it to make sure you are comfortable sharing it.
   - Proxy credentials, URL query tokens, and your `%USERPROFILE%` / Windows username are already redacted.
   - Optionally replace any internal corporate proxy hostname (e.g., `proxy.corp.example:8080`) or corporate CA name with `<CORP-PROXY>` / `<CORP-CA>`.
2. Paste the contents of `audex-diag-report.txt` back into our conversation (and feel free to delete `audex-stdout.log`, `audex-stderr.log`, and `audex-diag-report.txt` afterward).

---

## Quick Interpretation Reference (What We Will Look For)

| Symptom in Report | Confirmed Root Cause | Follow-Up Direction |
|---|---|---|
| Layer 3 Mode A = `HTTP 407` (`Proxy-Authenticate: Negotiate/NTLM`) and Mode B = `200`/`206`/`302` | Corporate proxy requires Windows SSPI (NTLM/Kerberos) auth, which `ureq` does not support | Add Windows WinHTTP/SSPI proxy transport option or offline import workflow |
| Layer 2 `AutoLogon=FALSE` fails (`12015` / `12167`) while `AutoLogon=TRUE` returns proxy | Corporate PAC URL requires Windows auth (`fAutoLogonIfChallenged = FALSE` in `proxy.rs`) | Re-evaluate PAC auth handling or manual proxy override in Audex |
| Layer 2 HKCU IE proxy is empty, but `netsh winhttp show proxy` shows a proxy | Corporate IT configured machine-wide WinHTTP proxy instead of HKCU IE proxy | Add `WinHttpGetDefaultProxyConfiguration` fallback in `proxy.rs` |
| Layer 4 `[MITM] NOTICE` + `RUSTLS!` flag (e.g., `MISSING_SAN`, `WEAK_SIG`, `UntrustedRoot`, `PartialChain`) | Corporate TLS inspection certificate fails `rustls` / `rustls-platform-verifier` validation | Diagnose CA store / Schannel-native TLS option (`native-tls`/WinHTTP) |
| Layer 3 BOTH Mode A & B = `HTTP 403` / timeout / DNS sinkhole on `huggingface.co` or `xethub.hf.co` | Corporate firewall / web filter blocks Hugging Face or its CDN host | Use Audex's built-in **Import Offline Folder…** workflow (zero-network) |
