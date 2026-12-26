<#
.SYNOPSIS
    Read-only, credential-redacting corporate Windows network & TLS diagnostic
    script for Audex model download troubleshooting (Spike #39).

.DESCRIPTION
    Safe for corporate Windows 10/11 PCs:
    - Requires NO administrator privileges and NO external tools/modules.
    - Makes ZERO changes to Windows settings, registry, certificate stores,
      or Audex configuration/cache files.
    - Redacts proxy credentials, URL query tokens, and local usernames/paths.
    - Covers all four diagnostic layers:
        1. Sanitized Audex RUST_LOG=debug log summary (if captured).
        2. Proxy configuration (env vars, HKCU IE/WinINET, netsh WinHTTP,
           and live WinHttpGetProxyForUrl with fAutoLogonIfChallenged OFF vs ON).
        3. Hop-by-hop connectivity, redirect hosts, and HTTP status codes
           (unauthenticated like Audex vs Windows Integrated Auth) for
           GitHub (Silero VAD v6.3) and Hugging Face (metadata + LFS/Xet CDN).
        4. TLS certificate chain & rustls-platform-verifier compatibility audit
           (detecting corporate TLS MITM interception, missing SAN, SHA-1,
           missing intermediates, and Windows Root CA store trust).

.PARAMETER OutputPath
    Path to write the sanitized plain-text report.
    Defaults to .\audex-diag-report.txt in the current directory.

.PARAMETER AudexStdoutLog
    Optional path to Audex's captured stdout log (default: .\audex-stdout.log).

.PARAMETER AudexStderrLog
    Optional path to Audex's captured stderr log (default: .\audex-stderr.log).

.EXAMPLE
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\diagnose-corporate-download.ps1
#>
[CmdletBinding()]
param(
    [string]$OutputPath = (Join-Path -Path (Get-Location).Path -ChildPath 'audex-diag-report.txt'),
    [string]$AudexStdoutLog = (Join-Path -Path (Get-Location).Path -ChildPath 'audex-stdout.log'),
    [string]$AudexStderrLog = (Join-Path -Path (Get-Location).Path -ChildPath 'audex-stderr.log')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Ensure TLS 1.2 (and TLS 1.3 if supported on this Windows/.NET build) are enabled.
try {
    $protocols = [System.Net.SecurityProtocolType]::Tls12
    try {
        $tls13 = [System.Enum]::Parse([System.Net.SecurityProtocolType], 'Tls13')
        $protocols = $protocols -bor $tls13
    } catch {
        # .NET Framework 4.7.x / older Windows without Tls13 enum value; TLS 1.2 is fine.
    }
    [System.Net.ServicePointManager]::SecurityProtocol = $protocols
} catch {
    # Ignore if locked by machine policy.
}

$script:ReportLines = New-Object System.Collections.Generic.List[string]
$script:DiscoveredHosts = New-Object System.Collections.Generic.List[string]
$script:DetectedProxyUri = $null
$script:DetectedProxySource = 'none'

function Add-Line {
    param([string]$Text = '')
    $script:ReportLines.Add($Text)
    Write-Host $Text
}

function Add-Section {
    param([string]$Title)
    Add-Line ''
    Add-Line ('=' * 76)
    Add-Line $Title
    Add-Line ('=' * 76)
}

function Redact-ProxyCredentials {
    param([AllowNull()][string]$Text)
    if ([string]::IsNullOrEmpty($Text)) {
        return $Text
    }
    # Redact scheme://userinfo@host -> scheme://<REDACTED>@host (greedy up to last @ before host)
    $result = [regex]::Replace(
        $Text,
        '([a-zA-Z][a-zA-Z0-9+.\-]*://)([^\s/"'']+)@',
        '$1<REDACTED>@'
    )
    # Redact bare user:pass@host:port -> <REDACTED>@host:port
    $result = [regex]::Replace(
        $result,
        '(?<![a-zA-Z0-9+.\-/:])([^\s;,"''/@]+:[^\s;,"''/@]+)@([a-zA-Z0-9.\-\[\]:]+)',
        '<REDACTED>@$2'
    )
    return $result
}

function Redact-LocalUserPaths {
    param([AllowNull()][string]$Text)
    if ([string]::IsNullOrEmpty($Text)) {
        return $Text
    }
    $result = $Text
    if (-not [string]::IsNullOrEmpty($env:USERPROFILE)) {
        $escapedProfile = [regex]::Escape($env:USERPROFILE)
        $result = [regex]::Replace($result, $escapedProfile, '%USERPROFILE%', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
    }
    if (-not [string]::IsNullOrEmpty($env:USERNAME)) {
        $escapedUser = [regex]::Escape($env:USERNAME)
        $result = [regex]::Replace($result, "\\Users\\$escapedUser\b", '\Users\<USER>', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
    }
    return (Redact-ProxyCredentials -Text $result)
}

function Redact-UrlForLog {
    param([AllowNull()][string]$Url)
    if ([string]::IsNullOrEmpty($Url)) {
        return '<empty>'
    }
    try {
        $u = New-Object System.Uri($Url)
        $portPart = ''
        if (-not $u.IsDefaultPort) {
            $portPart = ':' + $u.Port
        }
        $queryPart = ''
        if (-not [string]::IsNullOrEmpty($u.Query)) {
            $queryPart = '?<query-redacted>'
        }
        return ($u.Scheme + '://' + $u.Host + $portPart + $u.AbsolutePath + $queryPart)
    } catch {
        return (Redact-ProxyCredentials -Text $Url)
    }
}

function Register-TlsHost {
    param([string]$HostName)
    if ([string]::IsNullOrWhiteSpace($HostName)) {
        return
    }
    $lower = $HostName.Trim().ToLowerInvariant()
    if (-not $script:DiscoveredHosts.Contains($lower)) {
        $script:DiscoveredHosts.Add($lower)
    }
}

# Compile minimal WinHTTP P/Invoke helper (C# 5 compatible for PowerShell 5.1).
if (-not ('AudexDiag.WinHttpHelper' -as [type])) {
    $csharp = @'
using System;
using System.Runtime.InteropServices;

namespace AudexDiag
{
    public sealed class IeProxySnapshot
    {
        public bool Success;
        public int LastError;
        public bool AutoDetect;
        public string AutoConfigUrl;
        public string Proxy;
        public string ProxyBypass;
    }

    public sealed class AutoProxyResult
    {
        public bool Success;
        public int LastError;
        public uint AccessType;
        public string Proxy;
        public string ProxyBypass;
    }

    public static class WinHttpHelper
    {
        private const uint WINHTTP_ACCESS_TYPE_NO_PROXY = 1;
        private const uint WINHTTP_AUTOPROXY_AUTO_DETECT = 0x00000001;
        private const uint WINHTTP_AUTOPROXY_CONFIG_URL = 0x00000002;
        private const uint WINHTTP_AUTO_DETECT_TYPE_DHCP = 0x00000001;
        private const uint WINHTTP_AUTO_DETECT_TYPE_DNS_A = 0x00000002;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct WINHTTP_CURRENT_USER_IE_PROXY_CONFIG
        {
            [MarshalAs(UnmanagedType.Bool)]
            public bool fAutoDetect;
            public IntPtr lpszAutoConfigUrl;
            public IntPtr lpszProxy;
            public IntPtr lpszProxyBypass;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct WINHTTP_AUTOPROXY_OPTIONS
        {
            public uint dwFlags;
            public uint dwAutoDetectFlags;
            [MarshalAs(UnmanagedType.LPWStr)]
            public string lpszAutoConfigUrl;
            public IntPtr lpvReserved;
            public uint dwReserved;
            [MarshalAs(UnmanagedType.Bool)]
            public bool fAutoLogonIfChallenged;
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct WINHTTP_PROXY_INFO
        {
            public uint dwAccessType;
            public IntPtr lpszProxy;
            public IntPtr lpszProxyBypass;
        }

        [DllImport("winhttp.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool WinHttpGetIEProxyConfigForCurrentUser(
            ref WINHTTP_CURRENT_USER_IE_PROXY_CONFIG pProxyConfig);

        [DllImport("winhttp.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern IntPtr WinHttpOpen(
            string pszAgentW,
            uint dwAccessType,
            string pszProxyW,
            string pszProxyBypassW,
            uint dwFlags);

        [DllImport("winhttp.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool WinHttpSetTimeouts(
            IntPtr hInternet,
            int nResolveTimeout,
            int nConnectTimeout,
            int nSendTimeout,
            int nReceiveTimeout);

        [DllImport("winhttp.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool WinHttpGetProxyForUrl(
            IntPtr hSession,
            string lpcwszUrl,
            ref WINHTTP_AUTOPROXY_OPTIONS pAutoProxyOptions,
            ref WINHTTP_PROXY_INFO pProxyInfo);

        [DllImport("winhttp.dll", SetLastError = true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static extern bool WinHttpCloseHandle(IntPtr hInternet);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern IntPtr GlobalFree(IntPtr hMem);

        private static string ReadAndFree(IntPtr ptr)
        {
            if (ptr == IntPtr.Zero)
            {
                return null;
            }
            try
            {
                return Marshal.PtrToStringUni(ptr);
            }
            finally
            {
                GlobalFree(ptr);
            }
        }

        public static IeProxySnapshot GetCurrentUserIeProxy()
        {
            var cfg = new WINHTTP_CURRENT_USER_IE_PROXY_CONFIG();
            bool ok = WinHttpGetIEProxyConfigForCurrentUser(ref cfg);
            int err = ok ? 0 : Marshal.GetLastWin32Error();
            var snap = new IeProxySnapshot();
            snap.Success = ok;
            snap.LastError = err;
            snap.AutoDetect = cfg.fAutoDetect;
            snap.AutoConfigUrl = ReadAndFree(cfg.lpszAutoConfigUrl);
            snap.Proxy = ReadAndFree(cfg.lpszProxy);
            snap.ProxyBypass = ReadAndFree(cfg.lpszProxyBypass);
            return snap;
        }

        public static AutoProxyResult GetProxyForUrl(
            string targetUrl,
            string pacUrl,
            bool autoDetect,
            bool autoLogonIfChallenged)
        {
            var res = new AutoProxyResult();
            IntPtr hSession = WinHttpOpen("AudexDiag/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY, null, null, 0);
            if (hSession == IntPtr.Zero)
            {
                res.Success = false;
                res.LastError = Marshal.GetLastWin32Error();
                return res;
            }
            try
            {
                WinHttpSetTimeouts(hSession, 2000, 3000, 3000, 5000);
                var opts = new WINHTTP_AUTOPROXY_OPTIONS();
                opts.fAutoLogonIfChallenged = autoLogonIfChallenged;
                if (!string.IsNullOrEmpty(pacUrl))
                {
                    opts.dwFlags |= WINHTTP_AUTOPROXY_CONFIG_URL;
                    opts.lpszAutoConfigUrl = pacUrl;
                }
                if (autoDetect)
                {
                    opts.dwFlags |= WINHTTP_AUTOPROXY_AUTO_DETECT;
                    opts.dwAutoDetectFlags = WINHTTP_AUTO_DETECT_TYPE_DHCP | WINHTTP_AUTO_DETECT_TYPE_DNS_A;
                }

                var info = new WINHTTP_PROXY_INFO();
                bool ok = WinHttpGetProxyForUrl(hSession, targetUrl, ref opts, ref info);
                int err = ok ? 0 : Marshal.GetLastWin32Error();
                res.Success = ok;
                res.LastError = err;
                res.AccessType = info.dwAccessType;
                res.Proxy = ReadAndFree(info.lpszProxy);
                res.ProxyBypass = ReadAndFree(info.lpszProxyBypass);
                return res;
            }
            finally
            {
                WinHttpCloseHandle(hSession);
            }
        }
    }
}
'@
    Add-Type -TypeDefinition $csharp -Language CSharp
}

function Format-WinHttpError {
    param([int]$Code)
    $map = @{
        0     = 'OK'
        12002 = 'ERROR_WINHTTP_TIMEOUT'
        12007 = 'ERROR_WINHTTP_NAME_NOT_RESOLVED'
        12015 = 'ERROR_WINHTTP_LOGIN_FAILURE (PAC/proxy may require NTLM/Negotiate auth!)'
        12029 = 'ERROR_WINHTTP_CANNOT_CONNECT'
        12166 = 'ERROR_WINHTTP_BAD_AUTO_PROXY_SCRIPT'
        12167 = 'ERROR_WINHTTP_UNABLE_TO_DOWNLOAD_SCRIPT'
        12178 = 'ERROR_WINHTTP_AUTO_PROXY_SERVICE_ERROR'
        12180 = 'ERROR_WINHTTP_AUTODETECTION_FAILED'
    }
    if ($map.ContainsKey($Code)) {
        return "$Code ($($map[$Code]))"
    }
    return "$Code"
}

function Extract-FirstHttpProxyUri {
    param([AllowNull()][string]$RawProxyList)
    if ([string]::IsNullOrWhiteSpace($RawProxyList)) {
        return $null
    }
    $segments = @($RawProxyList -split ';' | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne '' })
    $httpsCandidate = $null
    $genericCandidate = $null
    foreach ($seg in $segments) {
        if ($seg -ieq 'DIRECT') {
            continue
        }
        if ($seg -match '^(?i)https=(.+)$') {
            $httpsCandidate = $Matches[1].Trim()
            break
        }
        if ($seg -match '^(?i)(http|socks|socks4|socks5|ftp)=') {
            continue
        }
        if ($seg -match '^(?i)(?:PROXY|HTTP|HTTPS)\s+(.+)$') {
            $genericCandidate = $Matches[1].Trim()
            break
        }
        if ($null -eq $genericCandidate) {
            $genericCandidate = $seg
        }
    }
    $chosen = if ($null -ne $httpsCandidate) { $httpsCandidate } else { $genericCandidate }
    if ([string]::IsNullOrWhiteSpace($chosen)) {
        return $null
    }
    if ($chosen -notmatch '^[a-zA-Z][a-zA-Z0-9+.\-]*://') {
        $chosen = 'http://' + $chosen
    }
    try {
        $uri = New-Object System.Uri($chosen)
        if ($uri.Scheme -eq 'http' -or $uri.Scheme -eq 'https') {
            return $uri
        }
        return $null
    } catch {
        return $null
    }
}

# ============================================================================
# Header
# ============================================================================
Add-Line 'Audex Corporate Download Diagnostic Report (Spike #39)'
Add-Line ("Timestamp (UTC) : " + [DateTime]::UtcNow.ToString('yyyy-MM-dd HH:mm:ssZ'))
Add-Line ("OS Version      : " + [System.Environment]::OSVersion.VersionString)
Add-Line ("PowerShell      : " + $PSVersionTable.PSVersion.ToString())
Add-Line (".NET Runtime    : " + [System.Runtime.InteropServices.RuntimeInformation]::FrameworkDescription)
Add-Line ("TLS Protocols   : " + [System.Net.ServicePointManager]::SecurityProtocol.ToString())
Add-Line 'Mode            : Read-only, credential-redacting, zero-admin'

# ============================================================================
# LAYER 1: Audex RUST_LOG=debug Log Capture Summary
# ============================================================================
Add-Section 'LAYER 1: Audex Local Debug Log Summary (RUST_LOG=debug)'

$runningAudex = @(Get-Process -Name 'audex' -ErrorAction SilentlyContinue)
Add-Line ("Currently running audex.exe processes: " + $runningAudex.Count)

$foundAnyLog = $false
foreach ($logEntry in @(
    @{ Label = 'stdout'; Path = $AudexStdoutLog },
    @{ Label = 'stderr'; Path = $AudexStderrLog }
)) {
    if (Test-Path -LiteralPath $logEntry.Path) {
        $foundAnyLog = $true
        $item = Get-Item -LiteralPath $logEntry.Path
        Add-Line ("Found Audex " + $logEntry.Label + " log (" + $item.Length + " bytes): " + (Redact-LocalUserPaths -Text $item.FullName))
        $lines = @(Get-Content -LiteralPath $logEntry.Path -ErrorAction SilentlyContinue)
        Add-Line ("  Total lines: " + $lines.Count)
        $interesting = @($lines | Where-Object {
            $_ -match '(?i)(download|proxy|winhttp|tls|rustls|cert|407|403|timeout|error|warn|failed|silero|huggingface|github|redirect|starting Audex|already running)'
        })
        if ($interesting.Count -eq 0) {
            Add-Line '  (No download/proxy/TLS/error lines matched; showing last 15 lines)'
            $interesting = @($lines | Select-Object -Last 15)
        } elseif ($interesting.Count -gt 80) {
            Add-Line ("  (Matched " + $interesting.Count + " lines; showing first 40 and last 40)")
            $interesting = @($interesting | Select-Object -First 40) + @('  ... <truncated> ...') + @($interesting | Select-Object -Last 40)
        }
        foreach ($l in $interesting) {
            Add-Line ('  | ' + (Redact-LocalUserPaths -Text $l))
        }
    } else {
        Add-Line ("Audex " + $logEntry.Label + " log not found at default/specified path (skipping Layer 1 file parse).")
    }
}
if (-not $foundAnyLog) {
    Add-Line 'TIP: Follow Step 2 of TROUBLESHOOTING-GUIDE.md to capture audex-stdout.log first, then re-run this script.'
}

# ============================================================================
# LAYER 2: Proxy & CA Environment Configuration
# ============================================================================
Add-Section 'LAYER 2: Proxy & TLS Environment Configuration'

Add-Line '--- 2.1 Proxy & TLS Environment Variables (Process / User / Machine) ---'
$envNames = @(
    'HTTPS_PROXY', 'https_proxy',
    'HTTP_PROXY', 'http_proxy',
    'ALL_PROXY', 'all_proxy',
    'NO_PROXY', 'no_proxy',
    'SSL_CERT_FILE', 'SSL_CERT_DIR',
    'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS'
)
$anyEnvSet = $false
foreach ($scope in @('Process', 'User', 'Machine')) {
    foreach ($name in $envNames) {
        $val = [System.Environment]::GetEnvironmentVariable($name, $scope)
        if (-not [string]::IsNullOrWhiteSpace($val)) {
            $anyEnvSet = $true
            $safeVal = Redact-LocalUserPaths -Text $val
            Add-Line ("  [$scope] $name = $safeVal")
            if ($scope -eq 'Process' -and $null -eq $script:DetectedProxyUri -and ($name -ieq 'HTTPS_PROXY' -or $name -ieq 'ALL_PROXY')) {
                $parsed = Extract-FirstHttpProxyUri -RawProxyList $val
                if ($null -ne $parsed) {
                    $script:DetectedProxyUri = $parsed
                    $script:DetectedProxySource = "env:$name"
                }
            }
        }
    }
}
if (-not $anyEnvSet) {
    Add-Line '  (None set in Process, User, or Machine scopes)'
}

Add-Line ''
Add-Line '--- 2.2 Windows Current-User IE / WinINET Registry (HKCU Internet Settings) ---'
$ieRegPath = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
if (Test-Path -LiteralPath $ieRegPath) {
    $regProps = Get-ItemProperty -LiteralPath $ieRegPath -ErrorAction SilentlyContinue
    foreach ($propName in @('ProxyEnable', 'ProxyServer', 'ProxyOverride', 'AutoConfigURL', 'AutoDetect')) {
        if ($null -ne $regProps -and $null -ne $regProps.PSObject.Properties[$propName]) {
            $rawVal = [string]$regProps.$propName
            Add-Line ("  $propName = " + (Redact-ProxyCredentials -Text $rawVal))
        } else {
            Add-Line ("  $propName = <not set>")
        }
    }
} else {
    Add-Line '  (Registry key not found)'
}

Add-Line ''
Add-Line '--- 2.3 WinHttpGetIEProxyConfigForCurrentUser (Exact API Audex calls) ---'
$ieSnap = [AudexDiag.WinHttpHelper]::GetCurrentUserIeProxy()
Add-Line ("  Success       : " + $ieSnap.Success + " (LastError=" + (Format-WinHttpError -Code $ieSnap.LastError) + ")")
Add-Line ("  AutoDetect    : " + $ieSnap.AutoDetect)
Add-Line ("  AutoConfigUrl : " + $(if ([string]::IsNullOrWhiteSpace($ieSnap.AutoConfigUrl)) { '<none>' } else { Redact-ProxyCredentials -Text $ieSnap.AutoConfigUrl }))
Add-Line ("  Proxy         : " + $(if ([string]::IsNullOrWhiteSpace($ieSnap.Proxy)) { '<none>' } else { Redact-ProxyCredentials -Text $ieSnap.Proxy }))
Add-Line ("  ProxyBypass   : " + $(if ([string]::IsNullOrWhiteSpace($ieSnap.ProxyBypass)) { '<none>' } else { Redact-ProxyCredentials -Text $ieSnap.ProxyBypass }))

if ($null -eq $script:DetectedProxyUri -and -not [string]::IsNullOrWhiteSpace($ieSnap.Proxy)) {
    $parsedManual = Extract-FirstHttpProxyUri -RawProxyList $ieSnap.Proxy
    if ($null -ne $parsedManual) {
        $script:DetectedProxyUri = $parsedManual
        $script:DetectedProxySource = 'windows-manual'
    }
}

Add-Line ''
Add-Line '--- 2.4 Live WinHttpGetProxyForUrl Evaluation (Audex AutoLogon=FALSE vs TRUE) ---'
$pacTestUrls = @(
    'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/98590b7ed6443e77b714204da2757d75e1a642f4/tokens.txt',
    'https://github.com/snakers4/silero-vad/raw/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad_16k_op15.onnx'
)
if (-not [string]::IsNullOrWhiteSpace($ieSnap.AutoConfigUrl) -or $ieSnap.AutoDetect) {
    foreach ($targetUrl in $pacTestUrls) {
        $hostOnly = (New-Object System.Uri($targetUrl)).Host
        foreach ($autoLogon in @($false, $true)) {
            $modeLabel = if ($autoLogon) { 'AutoLogon=TRUE (Edge/WinHTTP)' } else { 'AutoLogon=FALSE (Audex current)' }
            $usePac = -not [string]::IsNullOrWhiteSpace($ieSnap.AutoConfigUrl)
            $useWpad = (-not $usePac) -and $ieSnap.AutoDetect
            $res = [AudexDiag.WinHttpHelper]::GetProxyForUrl($targetUrl, $ieSnap.AutoConfigUrl, $useWpad, $autoLogon)
            $accessName = switch ($res.AccessType) {
                1 { 'NO_PROXY (DIRECT)' }
                3 { 'NAMED_PROXY' }
                default { "AccessType=$($res.AccessType)" }
            }
            $proxyText = if ([string]::IsNullOrWhiteSpace($res.Proxy)) { '<none>' } else { Redact-ProxyCredentials -Text $res.Proxy }
            Add-Line ("  [$hostOnly | $modeLabel] Success=$($res.Success) Error=$(Format-WinHttpError -Code $res.LastError) Type=$accessName Proxy=$proxyText")
            if ($res.Success -and $res.AccessType -eq 3 -and -not [string]::IsNullOrWhiteSpace($res.Proxy)) {
                $parsedPac = Extract-FirstHttpProxyUri -RawProxyList $res.Proxy
                if ($null -ne $parsedPac -and ($null -eq $script:DetectedProxyUri -or $script:DetectedProxySource -eq 'windows-manual')) {
                    $script:DetectedProxyUri = $parsedPac
                    $script:DetectedProxySource = "windows-autoproxy($modeLabel)"
                }
            }
        }
    }
} else {
    Add-Line '  (Skipped: neither AutoConfigUrl nor AutoDetect is enabled in current-user IE config)'
}

Add-Line ''
Add-Line '--- 2.5 Windows Machine WinHTTP Default Proxy (netsh winhttp show proxy) ---'
try {
    $netshOut = @(& netsh winhttp show proxy 2>&1)
    foreach ($line in $netshOut) {
        if (-not [string]::IsNullOrWhiteSpace([string]$line)) {
            Add-Line ('  ' + (Redact-ProxyCredentials -Text ([string]$line).Trim()))
        }
    }
} catch {
    Add-Line ("  (Unable to query netsh winhttp: " + $_.Exception.Message + ")")
}

Add-Line ''
Add-Line ("Effective HTTP Proxy selected for Layer 3/4 probes: " + $(if ($null -ne $script:DetectedProxyUri) { (Redact-UrlForLog -Url $script:DetectedProxyUri.AbsoluteUri) + " [$script:DetectedProxySource]" } else { 'DIRECT (no proxy detected)' }))

# ============================================================================
# LAYER 3: Connectivity, Redirect Hops & HTTP Status Codes
# ============================================================================
Add-Section 'LAYER 3: Connectivity, Redirect Hops & HTTP Status Codes'

$targets = @(
    @{
        Name = 'GitHub Silero VAD v6.3 (1.2 MB, auto-downloaded)'
        Url  = 'https://github.com/snakers4/silero-vad/raw/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad_16k_op15.onnx'
    },
    @{
        Name = 'Hugging Face small file (tokens.txt, 56 KB)'
        Url  = 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/98590b7ed6443e77b714204da2757d75e1a642f4/tokens.txt'
    },
    @{
        Name = 'Hugging Face LFS/Xet ONNX redirect (joiner int8, 3.2 MB)'
        Url  = 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/resolve/98590b7ed6443e77b714204da2757d75e1a642f4/joiner-epoch-99-avg-1.int8.onnx'
    }
)

Add-Line '--- 3.1 DNS Resolution Check ---'
foreach ($dnsHost in @('github.com', 'raw.githubusercontent.com', 'huggingface.co', 'cas-bridge.xethub.hf.co')) {
    Register-TlsHost -HostName $dnsHost
    try {
        $addrs = @([System.Net.Dns]::GetHostAddresses($dnsHost) | Select-Object -First 4 | ForEach-Object { $_.IPAddressToString })
        Add-Line ("  DNS $dnsHost -> " + ($addrs -join ', '))
    } catch {
        Add-Line ("  DNS $dnsHost -> FAILED: " + $_.Exception.Message + " (normal if corporate proxy performs remote DNS)")
    }
}

function Invoke-RedirectTrace {
    param(
        [string]$StartUrl,
        [bool]$UseWindowsDefaultCredentials
    )
    $currentUrl = $StartUrl
    $maxHops = 10
    $sawAuth407 = $false
    $finalStatus = $null

    for ($hop = 0; $hop -lt $maxHops; $hop++) {
        $uri = New-Object System.Uri($currentUrl)
        Register-TlsHost -HostName $uri.Host
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $req = [System.Net.HttpWebRequest]::Create($uri)
        $req.Method = 'GET'
        $req.AllowAutoRedirect = $false
        $req.Timeout = 15000
        $req.ReadWriteTimeout = 15000
        $req.UserAgent = 'AudexDiag/1.0'
        $req.AddRange(0, 0) # Request at most 1 byte so large ONNX files are never downloaded.

        # Configure proxy cleanly: use .NET system proxy (respects IE/PAC/env), toggling credentials.
        if ($null -ne $script:DetectedProxyUri) {
            $wp = New-Object System.Net.WebProxy($script:DetectedProxyUri, $false)
            if ($UseWindowsDefaultCredentials) {
                $wp.UseDefaultCredentials = $true
            } else {
                $wp.UseDefaultCredentials = $false
                $wp.Credentials = $null
            }
            $req.Proxy = $wp
        } else {
            $sysProxy = [System.Net.WebRequest]::GetSystemWebProxy()
            if ($UseWindowsDefaultCredentials) {
                $sysProxy.Credentials = [System.Net.CredentialCache]::DefaultNetworkCredentials
            } else {
                $sysProxy.Credentials = $null
            }
            $req.Proxy = $sysProxy
        }

        $resp = $null
        try {
            $resp = [System.Net.HttpWebResponse]$req.GetResponse()
            $sw.Stop()
            $code = [int]$resp.StatusCode
            $finalStatus = $code
            $ct = $resp.ContentType
            $loc = $resp.Headers['Location']
            $serverHdr = $resp.Headers['Server']
            $viaHdr = $resp.Headers['Via']
            $line = "    Hop $hop : HTTP $code ($($sw.ElapsedMilliseconds) ms) URL=$(Redact-UrlForLog -Url $currentUrl)"
            if (-not [string]::IsNullOrWhiteSpace($ct)) { $line += " Content-Type=$ct" }
            if (-not [string]::IsNullOrWhiteSpace($serverHdr)) { $line += " Server=$serverHdr" }
            if (-not [string]::IsNullOrWhiteSpace($viaHdr)) { $line += " Via=$viaHdr" }
            Add-Line $line

            if ($code -in @(301, 302, 303, 307, 308) -and -not [string]::IsNullOrWhiteSpace($loc)) {
                $nextUri = New-Object System.Uri($uri, $loc)
                Add-Line ("             -> Redirect to: " + (Redact-UrlForLog -Url $nextUri.AbsoluteUri))
                $currentUrl = $nextUri.AbsoluteUri
                continue
            }
            break
        } catch [System.Net.WebException] {
            $sw.Stop()
            $we = $_.Exception
            $errResp = $we.Response
            if ($null -ne $errResp -and ($errResp -is [System.Net.HttpWebResponse])) {
                $httpResp = [System.Net.HttpWebResponse]$errResp
                $code = [int]$httpResp.StatusCode
                $finalStatus = $code
                $proxyAuth = $httpResp.Headers['Proxy-Authenticate']
                $wwwAuth = $httpResp.Headers['WWW-Authenticate']
                $ct = $httpResp.ContentType
                $serverHdr = $httpResp.Headers['Server']
                $line = "    Hop $hop : HTTP $code ($($sw.ElapsedMilliseconds) ms) URL=$(Redact-UrlForLog -Url $currentUrl)"
                if (-not [string]::IsNullOrWhiteSpace($proxyAuth)) { $line += " Proxy-Authenticate=[$proxyAuth]" }
                if (-not [string]::IsNullOrWhiteSpace($wwwAuth)) { $line += " WWW-Authenticate=[$wwwAuth]" }
                if (-not [string]::IsNullOrWhiteSpace($ct)) { $line += " Content-Type=$ct" }
                if (-not [string]::IsNullOrWhiteSpace($serverHdr)) { $line += " Server=$serverHdr" }
                Add-Line $line
                if ($code -eq 407) {
                    $sawAuth407 = $true
                }
                # If corporate firewall returns a short HTML/text 403 block page, capture title only.
                if ($code -eq 403 -and $ct -match 'text/html|text/plain') {
                    try {
                        $sr = New-Object System.IO.StreamReader($httpResp.GetResponseStream())
                        $snippet = $sr.ReadToEnd()
                        $sr.Dispose()
                        if ($snippet.Length -gt 2000) { $snippet = $snippet.Substring(0, 2000) }
                        if ($snippet -match '(?is)<title>\s*([^<]{1,120})\s*</title>') {
                            Add-Line ("             Block page <title>: " + ($Matches[1].Trim() -replace '\s+', ' '))
                        }
                    } catch {
                        # Ignore body read errors.
                    }
                }
                $httpResp.Dispose()
            } else {
                $innerMsg = if ($null -ne $we.InnerException) { " | Inner: " + $we.InnerException.GetType().Name + ": " + $we.InnerException.Message } else { '' }
                Add-Line ("    Hop $hop : TRANSPORT ERROR ($($sw.ElapsedMilliseconds) ms) Status=$($we.Status) URL=$(Redact-UrlForLog -Url $currentUrl)")
                Add-Line ("             " + (Redact-ProxyCredentials -Text ($we.Message + $innerMsg)))
            }
            break
        } catch {
            $sw.Stop()
            Add-Line ("    Hop $hop : ERROR ($($sw.ElapsedMilliseconds) ms) " + (Redact-ProxyCredentials -Text $_.Exception.Message))
            break
        } finally {
            if ($null -ne $resp) {
                $resp.Dispose()
            }
        }
    }

    return [PSCustomObject]@{
        Saw407      = $sawAuth407
        FinalStatus = $finalStatus
    }
}

foreach ($t in $targets) {
    Add-Line ''
    Add-Line ("--- Target: " + $t.Name + " ---")
    Add-Line '  [Mode A: No Proxy Credentials (matches Audex / ureq)]'
    $resNoAuth = Invoke-RedirectTrace -StartUrl $t.Url -UseWindowsDefaultCredentials $false

    if ($resNoAuth.Saw407 -or $null -eq $resNoAuth.FinalStatus -or $resNoAuth.FinalStatus -ge 400) {
        Add-Line '  [Mode B: Windows Integrated Auth / DefaultNetworkCredentials (matches Edge/Chrome)]'
        $null = Invoke-RedirectTrace -StartUrl $t.Url -UseWindowsDefaultCredentials $true
    }
}

# ============================================================================
# LAYER 4: TLS Certificate Chain & rustls-platform-verifier Compatibility Audit
# ============================================================================
Add-Section 'LAYER 4: TLS Certificate Chain & rustls-platform-verifier Audit'

$knownPublicRootKeywords = @(
    'DigiCert', 'Amazon', 'GlobalSign', 'ISRG', 'Let''s Encrypt', 'Sectigo',
    'USERTrust', 'Google Trust Services', 'GTS Root', 'Baltimore', 'Microsoft',
    'Starfield', 'Entrust', 'Cloudflare', 'VeriSign', 'Go Daddy', 'COMODO',
    'QuoVadis', 'AAA Certificate', 'IdenTrust', 'Certum', 'SSL.com'
)

function Test-RootStorePresence {
    param([string]$Thumbprint)
    $locations = @()
    foreach ($loc in @('CurrentUser', 'LocalMachine')) {
        foreach ($name in @('Root', 'CA')) {
            $store = $null
            try {
                $store = New-Object System.Security.Cryptography.X509Certificates.X509Store($name, $loc)
                $store.Open([System.Security.Cryptography.X509Certificates.OpenFlags]::ReadOnly)
                $found = $store.Certificates.Find(
                    [System.Security.Cryptography.X509Certificates.X509FindType]::FindByThumbprint,
                    $Thumbprint,
                    $false
                )
                if ($found.Count -gt 0) {
                    $locations += "$loc\$name"
                }
            } catch {
                # Ignore unreadable stores.
            } finally {
                if ($null -ne $store) { $store.Close() }
            }
        }
    }
    if ($locations.Count -eq 0) { return 'NOT FOUND in CurrentUser/LocalMachine Root or CA' }
    return ($locations -join ', ')
}

function Inspect-TlsEndpoint {
    param([string]$TargetHost)

    Add-Line ''
    Add-Line ("--- TLS Inspection: " + $TargetHost + ":443 ---")
    $tcp = $null
    $ssl = $null
    $connectMethod = 'direct'

    try {
        $tcp = New-Object System.Net.Sockets.TcpClient
        $connected = $false

        if ($null -ne $script:DetectedProxyUri -and ($script:DetectedProxyUri.Scheme -eq 'http' -or $script:DetectedProxyUri.Scheme -eq 'https')) {
            $proxyHost = $script:DetectedProxyUri.Host
            $proxyPort = $script:DetectedProxyUri.Port
            $connectMethod = "HTTP CONNECT via $($proxyHost):$($proxyPort)"
            $ar = $tcp.BeginConnect($proxyHost, $proxyPort, $null, $null)
            if (-not $ar.AsyncWaitHandle.WaitOne(5000, $false)) {
                throw "TCP connect to proxy $($proxyHost):$($proxyPort) timed out (5s)."
            }
            $tcp.EndConnect($ar)
            $connected = $true

            $netStream = $tcp.GetStream()
            $netStream.ReadTimeout = 8000
            $netStream.WriteTimeout = 8000
            $connectReq = "CONNECT $($TargetHost):443 HTTP/1.1`r`nHost: $($TargetHost):443`r`nUser-Agent: AudexDiag/1.0`r`n`r`n"
            $reqBytes = [System.Text.Encoding]::ASCII.GetBytes($connectReq)
            $netStream.Write($reqBytes, 0, $reqBytes.Length)
            $netStream.Flush()

            # Read HTTP CONNECT response headers line by line.
            $headerLines = New-Object System.Collections.Generic.List[string]
            $buf = New-Object System.Collections.Generic.List[byte]
            while ($true) {
                $b = $netStream.ReadByte()
                if ($b -lt 0) { break }
                $buf.Add([byte]$b)
                $cnt = $buf.Count
                if ($cnt -ge 4 -and $buf[$cnt - 4] -eq 13 -and $buf[$cnt - 3] -eq 10 -and $buf[$cnt - 2] -eq 13 -and $buf[$cnt - 1] -eq 10) {
                    break
                }
                if ($cnt -gt 16384) { break }
            }
            $hdrText = [System.Text.Encoding]::ASCII.GetString($buf.ToArray())
            foreach ($hl in ($hdrText -split "`r`n")) {
                if (-not [string]::IsNullOrWhiteSpace($hl)) {
                    $headerLines.Add($hl)
                }
            }
            $statusLine = if ($headerLines.Count -gt 0) { $headerLines[0] } else { '<empty response>' }
            Add-Line ("  Transport       : $connectMethod")
            Add-Line ("  CONNECT Status  : $statusLine")
            foreach ($hl in $headerLines) {
                if ($hl -match '^(?i)(Proxy-Authenticate|Server|Via|X-.*Proxy):') {
                    Add-Line ("  CONNECT Header  : $hl")
                }
            }
            if ($statusLine -notmatch '^HTTP/\d\.\d\s+200\b') {
                Add-Line '  NOTE            : Proxy did not open TLS tunnel without credentials (likely HTTP 407 or 403); TLS handshake skipped.'
                return
            }
        } else {
            $connectMethod = 'direct TCP:443'
            $ar = $tcp.BeginConnect($TargetHost, 443, $null, $null)
            if (-not $ar.AsyncWaitHandle.WaitOne(5000, $false)) {
                throw "Direct TCP connect to $($TargetHost):443 timed out (5s)."
            }
            $tcp.EndConnect($ar)
            $connected = $true
            Add-Line ("  Transport       : $connectMethod")
        }

        if (-not $connected) {
            return
        }

        $captured = @{
            LeafCert    = $null
            PolicyErrs  = $null
            ChainElems  = @()
            ChainStatus = @()
        }

        # Read-only inspection callback: NO HTTP request, credentials, or user data are ever sent on this socket.
        $callback = [System.Net.Security.RemoteCertificateValidationCallback]{
            param($sender, $cert, $chain, $sslPolicyErrors)
            $captured.PolicyErrs = $sslPolicyErrors.ToString()
            if ($null -ne $cert) {
                $captured.LeafCert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($cert)
            }
            if ($null -ne $chain) {
                $elems = @()
                foreach ($el in $chain.ChainElements) {
                    $elems += [PSCustomObject]@{
                        Cert   = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($el.Certificate)
                        Status = @($el.ChainElementStatus | ForEach-Object { "$($_.Status): $($_.StatusInformation.Trim())" })
                    }
                }
                $captured.ChainElems = $elems
                $captured.ChainStatus = @($chain.ChainStatus | ForEach-Object { "$($_.Status): $($_.StatusInformation.Trim())" })
            }
            return $true
        }

        $ssl = New-Object System.Net.Security.SslStream($tcp.GetStream(), $false, $callback)
        $ssl.ReadTimeout = 8000
        $ssl.WriteTimeout = 8000
        $ssl.AuthenticateAsClient($TargetHost, $null, [System.Net.ServicePointManager]::SecurityProtocol, $false)

        Add-Line ("  Negotiated TLS  : " + $ssl.SslProtocol + " | Cipher=" + $ssl.CipherAlgorithm + " (" + $ssl.CipherStrength + "-bit) | Hash=" + $ssl.HashAlgorithm)
        Add-Line ("  .NET PolicyErrs : " + $captured.PolicyErrs)
        if ($captured.ChainStatus.Count -gt 0) {
            Add-Line ("  Win ChainStatus : " + ($captured.ChainStatus -join '; '))
        } else {
            Add-Line '  Win ChainStatus : OK (no errors)'
        }

        # Detailed audit of each certificate in the chain (for rustls-platform-verifier compatibility).
        $chainCount = $captured.ChainElems.Count
        Add-Line ("  Chain Length    : $chainCount certificate(s)")
        for ($i = 0; $i -lt $chainCount; $i++) {
            $el = $captured.ChainElems[$i]
            $c = $el.Cert
            $role = if ($i -eq 0) { 'Leaf' } elseif ($i -eq ($chainCount - 1)) { 'Root' } else { "Intermediate[$i]" }
            $keyInfo = 'unknown'
            try {
                $keyInfo = "$($c.PublicKey.Oid.FriendlyName) ($($c.PublicKey.Key.KeySize)-bit)"
            } catch {
                try { $keyInfo = $c.PublicKey.Oid.FriendlyName } catch {}
            }
            Add-Line ("  [$role] Subject : " + $c.Subject)
            Add-Line ("  [$role] Issuer  : " + $c.Issuer)
            Add-Line ("  [$role] Details : X509v$($c.Version) | SigAlg=$($c.SignatureAlgorithm.FriendlyName) | Key=$keyInfo | Valid=$($c.NotBefore.ToString('yyyy-MM-dd'))..$($c.NotAfter.ToString('yyyy-MM-dd'))")

            $flags = New-Object System.Collections.Generic.List[string]
            if ($c.Version -lt 3) {
                $flags.Add("X509v$($c.Version) (rustls/webpki requires v3 for modern extensions)")
            }
            if ($c.SignatureAlgorithm.FriendlyName -match '(?i)sha1|md5') {
                $flags.Add("WEAK_SIG:$($c.SignatureAlgorithm.FriendlyName) (rustls rejects SHA-1/MD5)")
            }

            if ($i -eq 0) {
                $sanExt = $c.Extensions | Where-Object { $_.Oid.Value -eq '2.5.29.17' } | Select-Object -First 1
                if ($null -eq $sanExt) {
                    $flags.Add('MISSING_SAN (CRITICAL: rustls strictly requires SAN extension; CN-only certs fail!)')
                } else {
                    $sanText = ($sanExt.Format($false) -replace '\s+', ' ').Trim()
                    if ($sanText.Length -gt 200) { $sanText = $sanText.Substring(0, 200) + '...' }
                    Add-Line ("  [Leaf] SAN      : " + $sanText)
                }
                $ekuExt = $c.Extensions | Where-Object { $_.Oid.Value -eq '2.5.29.37' } | Select-Object -First 1
                if ($null -ne $ekuExt) {
                    $ekuText = ($ekuExt.Format($false) -replace '\s+', ' ').Trim()
                    Add-Line ("  [Leaf] EKU      : " + $ekuText)
                    if ($ekuText -notmatch '1\.3\.6\.1\.5\.5\.7\.3\.1|Server Authentication') {
                        $flags.Add('MISSING_SERVER_AUTH_EKU (rustls-platform-verifier requires Server Authentication EKU)')
                    }
                }
            } else {
                $bcExt = $c.Extensions | Where-Object { $_.Oid.Value -eq '2.5.29.19' } | Select-Object -First 1
                if ($null -eq $bcExt) {
                    $flags.Add('MISSING_BASIC_CONSTRAINTS (CA cert without BasicConstraints may fail rustls)')
                } else {
                    $bcText = ($bcExt.Format($false) -replace '\s+', ' ').Trim()
                    Add-Line ("  [$role] BasicC  : " + $bcText)
                    if ($bcText -notmatch '(?i)Subject Type=CA|Certificate Authority=Yes|CA=True') {
                        $flags.Add('CA_FLAG_FALSE (rustls requires BasicConstraints CA=true on issuer certs)')
                    }
                }
            }

            if ($i -eq ($chainCount - 1)) {
                $storePresence = Test-RootStorePresence -Thumbprint $c.Thumbprint
                Add-Line ("  [Root] WinStore : $storePresence")

                $isKnownPublic = $false
                foreach ($kw in $knownPublicRootKeywords) {
                    if ($c.Subject -match [regex]::Escape($kw) -or $c.Issuer -match [regex]::Escape($kw)) {
                        $isKnownPublic = $true
                        break
                    }
                }
                if (-not $isKnownPublic) {
                    Add-Line '  [MITM] NOTICE   : Root CA is NOT a standard public CA -> Corporate TLS inspection (MITM proxy) DETECTED!'
                } else {
                    Add-Line '  [MITM] NOTICE   : Root CA matches a standard public CA (no corporate TLS interception detected on this path).'
                }
            }

            if ($el.Status.Count -gt 0) {
                Add-Line ("  [$role] Status  : " + ($el.Status -join '; '))
            }
            if ($flags.Count -gt 0) {
                Add-Line ("  [$role] RUSTLS! : " + ($flags -join ' | '))
            }
        }
    } catch {
        $msg = $_.Exception.Message
        if ($null -ne $_.Exception.InnerException) {
            $msg += ' | Inner: ' + $_.Exception.InnerException.Message
        }
        Add-Line ("  TLS Probe Error : " + (Redact-ProxyCredentials -Text $msg))
    } finally {
        if ($null -ne $ssl) { try { $ssl.Dispose() } catch {} }
        if ($null -ne $tcp) { try { $tcp.Close() } catch {} }
    }
}

foreach ($h in $script:DiscoveredHosts) {
    Inspect-TlsEndpoint -TargetHost $h
}

# ============================================================================
# Footer & Privacy Review Reminder
# ============================================================================
Add-Section 'DONE — Privacy Check Before Sharing'
Add-Line '1. No credentials, passwords, or Audex audio/transcripts were read or modified.'
Add-Line '2. Before sharing this report, please skim it and replace any internal corporate'
Add-Line '   proxy hostnames or corporate Root CA names with <CORP-PROXY> / <CORP-CA> if desired.'
Add-Line ("3. Report saved to: " + (Redact-LocalUserPaths -Text $OutputPath))

try {
    [System.IO.File]::WriteAllLines($OutputPath, $script:ReportLines, [System.Text.UTF8Encoding]::new($false))
} catch {
    Write-Warning ("Could not write report to '$OutputPath': " + $_.Exception.Message)
}
