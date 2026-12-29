//! Proxy discovery, Windows `WinHTTP` integration, bypass rule evaluation, and credential redaction.
//!
//! Private helper through which [`crate::downloader`] picks the proxy for each request, including
//! those of the test-only `cuda_archive_sizes` check. Never opens network connections on
//! construction and never logs proxy credentials.

use std::fmt;
use std::net::{Ipv4Addr, Ipv6Addr};

/// Origin of a resolved proxy entry for structured diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProxySource {
    /// Resolved from `HTTPS_PROXY`, `HTTP_PROXY`, or `ALL_PROXY`.
    Environment,
    /// Resolved from Windows current-user manual `ProxyServer` configuration.
    WindowsManual,
    /// Resolved from Windows `WinHTTP` PAC or WPAD auto-proxy evaluation.
    WindowsAutoProxy,
}

impl ProxySource {
    /// Returns a concise static label for debug logs.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Environment => "environment",
            Self::WindowsManual => "windows-manual",
            Self::WindowsAutoProxy => "windows-autoproxy",
        }
    }
}

/// Normalized proxy URI alongside its precomputed credential-redacted form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NormalizedProxy {
    pub(crate) raw_url: String,
    pub(crate) redacted_url: String,
}

impl NormalizedProxy {
    pub(crate) fn into_resolved(self, source: ProxySource) -> ResolvedProxy {
        ResolvedProxy::from_parts(self.raw_url, self.redacted_url, source)
    }
}

/// Normalized proxy endpoint resolved for a single download URL.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct ResolvedProxy {
    raw_url: String,
    redacted_url: String,
    source: ProxySource,
}

impl ResolvedProxy {
    pub(crate) fn from_parts(raw_url: String, redacted_url: String, source: ProxySource) -> Self {
        Self {
            raw_url,
            redacted_url,
            source,
        }
    }

    /// Returns the normalized proxy URI passed to `ureq::Proxy::new`.
    pub(crate) fn raw_url(&self) -> &str {
        &self.raw_url
    }

    /// Returns the credential-stripped proxy URI safe for UI errors and tracing logs.
    pub(crate) fn redacted_url(&self) -> &str {
        &self.redacted_url
    }

    /// Returns the source from which this proxy was discovered.
    pub(crate) const fn source(&self) -> ProxySource {
        self.source
    }
}

impl fmt::Debug for ResolvedProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedProxy")
            .field("redacted_url", &self.redacted_url)
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

/// Error returned when a configured proxy setting cannot be parsed into a valid proxy URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProxyConfigError {
    pub(crate) message: String,
}

/// Snapshot of standard proxy environment variables (`ALL_PROXY`, `HTTPS_PROXY`, `HTTP_PROXY`, `NO_PROXY`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EnvProxyConfig {
    pub(crate) all: Option<String>,
    pub(crate) https: Option<String>,
    pub(crate) http: Option<String>,
    pub(crate) bypass: Option<String>,
}

impl EnvProxyConfig {
    /// Captures standard proxy environment variables from the current process without mutating state.
    pub(crate) fn from_process_env() -> Self {
        Self {
            all: read_non_empty_env(&["ALL_PROXY", "all_proxy"]),
            https: read_non_empty_env(&["HTTPS_PROXY", "https_proxy"]),
            http: read_non_empty_env(&["HTTP_PROXY", "http_proxy"]),
            bypass: read_non_empty_env(&["NO_PROXY", "no_proxy"]),
        }
    }
}

/// Result returned by Windows `WinHttpGetProxyForUrl` auto-proxy evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WindowsAutoProxyResult {
    /// PAC/WPAD explicitly instructed a direct connection (`WINHTTP_ACCESS_TYPE_NO_PROXY`).
    Direct,
    /// PAC/WPAD returned a named proxy list (`WINHTTP_ACCESS_TYPE_NAMED_PROXY`).
    NamedProxy {
        proxy_list: String,
        proxy_bypass: Option<String>,
    },
}

/// Pure snapshot of Windows current-user IE/WinHTTP proxy settings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct WindowsProxySnapshot {
    pub(crate) auto_detect: bool,
    pub(crate) auto_config_url: Option<String>,
    pub(crate) proxy_server: Option<String>,
    pub(crate) proxy_bypass: Option<String>,
}

/// Parsed scheme, lowercase host, and effective port of a target URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedTarget {
    pub(crate) scheme: String,
    pub(crate) host: String,
    pub(crate) port: u16,
}

impl ParsedTarget {
    /// Returns `true` when the target host is `localhost`, `127.0.0.0/8`, or `::1`.
    pub(crate) fn is_loopback(&self) -> bool {
        if self.host == "localhost" {
            return true;
        }
        if let Ok(ip) = self.host.parse::<Ipv4Addr>() {
            return ip.is_loopback();
        }
        if let Ok(ip) = self.host.parse::<Ipv6Addr>() {
            return ip.is_loopback();
        }
        false
    }
}

/// Resolves the effective proxy for `target_url` using environment variables first and then
/// Windows current-user `WinHTTP` proxy settings.
///
/// Loopback targets (`127.0.0.1`, `localhost`, `[::1]`) never invoke real Windows system proxy
/// APIs so hermetic local tests cannot accidentally hit a developer's corporate VPN or proxy.
pub(crate) fn resolve_proxy_for_url(
    target_url: &str,
) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
    let env = EnvProxyConfig::from_process_env();
    resolve_proxy_with_provider(target_url, &env, |target, raw_url| {
        if target.is_loopback() {
            return Ok(None);
        }
        query_windows_system_proxy(target, raw_url)
    })
}

/// Pure proxy resolution pipeline parameterized over the Windows system proxy lookup function.
pub(crate) fn resolve_proxy_with_provider<F>(
    target_url: &str,
    env: &EnvProxyConfig,
    windows_lookup: F,
) -> Result<Option<ResolvedProxy>, ProxyConfigError>
where
    F: FnOnce(&ParsedTarget, &str) -> Result<Option<ResolvedProxy>, ProxyConfigError>,
{
    let Some(target) = parse_target_url(target_url) else {
        return Ok(None);
    };

    if let Some(no_proxy) = env.bypass.as_deref()
        && matches_env_no_proxy(no_proxy, &target)
    {
        return Ok(None);
    }

    if let Some(raw_env_proxy) = select_env_proxy(env, &target.scheme) {
        let normalized = normalize_proxy_entry(raw_env_proxy, "http")?;
        return Ok(Some(normalized.into_resolved(ProxySource::Environment)));
    }

    windows_lookup(&target, target_url)
}

/// Resolves a proxy from a [`WindowsProxySnapshot`] using a caller-provided auto-proxy evaluator.
///
/// Priority order matches Windows `WinHTTP` behavior while avoiding unnecessary WPAD timeouts:
/// 1. Explicit PAC URL (`auto_config_url`) via `WinHttpGetProxyForUrl`, falling back to manual
///    `proxy_server` if PAC evaluation fails.
/// 2. Manual `proxy_server` (respecting `proxy_bypass`).
/// 3. WPAD `auto_detect` only when neither PAC URL nor manual proxy is configured.
pub(crate) fn resolve_from_windows_snapshot<F>(
    target: &ParsedTarget,
    snapshot: &WindowsProxySnapshot,
    mut eval_auto_proxy: F,
) -> Result<Option<ResolvedProxy>, ProxyConfigError>
where
    F: FnMut(Option<&str>, bool) -> Option<WindowsAutoProxyResult>,
{
    if let Some(pac_url) = non_empty_trimmed(snapshot.auto_config_url.as_deref())
        && let Some(auto_result) = eval_auto_proxy(Some(pac_url), false)
    {
        return interpret_auto_proxy_result(target, auto_result);
    }

    if let Some(raw_server) = non_empty_trimmed(snapshot.proxy_server.as_deref()) {
        return resolve_windows_proxy_list(
            target,
            raw_server,
            snapshot.proxy_bypass.as_deref(),
            ProxySource::WindowsManual,
        );
    }

    if snapshot.auto_detect
        && let Some(auto_result) = eval_auto_proxy(None, true)
    {
        return interpret_auto_proxy_result(target, auto_result);
    }

    Ok(None)
}

fn interpret_auto_proxy_result(
    target: &ParsedTarget,
    result: WindowsAutoProxyResult,
) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
    match result {
        WindowsAutoProxyResult::Direct => Ok(None),
        WindowsAutoProxyResult::NamedProxy {
            proxy_list,
            proxy_bypass,
        } => resolve_windows_proxy_list(
            target,
            &proxy_list,
            proxy_bypass.as_deref(),
            ProxySource::WindowsAutoProxy,
        ),
    }
}

fn resolve_windows_proxy_list(
    target: &ParsedTarget,
    proxy_list: &str,
    proxy_bypass: Option<&str>,
    source: ProxySource,
) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
    if let Some(bypass) = non_empty_trimmed(proxy_bypass)
        && matches_windows_bypass_list(bypass, target)
    {
        return Ok(None);
    }
    parse_windows_proxy_server(proxy_list, &target.scheme)
        .map(|opt| opt.map(|normalized| normalized.into_resolved(source)))
}

/// Parses a target URL into `(scheme, lowercase_host, effective_port)`.
pub(crate) fn parse_target_url(url: &str) -> Option<ParsedTarget> {
    let trimmed = url.trim();
    let (scheme_raw, rest) = trimmed.split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "https" => 443,
        "http" => 80,
        _ => return None,
    };

    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return None;
    }

    // Strip any userinfo before extracting host[:port].
    let host_port = match authority.rfind('@') {
        Some(idx) => &authority[idx + 1..],
        None => authority,
    };
    let (host, port) = split_host_and_port(host_port, default_port)?;
    Some(ParsedTarget { scheme, host, port })
}

fn split_host_and_port(host_port: &str, default_port: u16) -> Option<(String, u16)> {
    let trimmed = host_port.trim();
    if trimmed.is_empty() || default_port == 0 {
        return None;
    }

    if let Some(rest) = trimmed.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = rest[..close].to_ascii_lowercase();
        if host.is_empty() || host.parse::<Ipv6Addr>().is_err() {
            return None;
        }
        let after = &rest[close + 1..];
        let port = if after.is_empty() {
            default_port
        } else {
            let parsed = after.strip_prefix(':')?.parse::<u16>().ok()?;
            if parsed == 0 {
                return None;
            }
            parsed
        };
        return Some((host, port));
    }

    if trimmed.contains('[') || trimmed.contains(']') {
        return None;
    }

    if let Some((host_raw, port_raw)) = trimmed.rsplit_once(':') {
        if host_raw.contains(':') {
            return None;
        }
        let host = normalize_host(host_raw)?;
        let port = port_raw.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((host, port));
    }

    let host = normalize_host(trimmed)?;
    Some((host, default_port))
}

fn normalize_host(raw: &str) -> Option<String> {
    let cleaned = raw.trim().trim_end_matches('.').to_ascii_lowercase();
    if cleaned.is_empty()
        || cleaned.bytes().any(|b| {
            b.is_ascii_control()
                || b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'/' | b'?' | b'#' | b'"' | b'\'' | b'@' | b':' | b'[' | b']' | b'\\'
                )
        })
    {
        None
    } else {
        Some(cleaned)
    }
}

fn select_env_proxy<'a>(env: &'a EnvProxyConfig, target_scheme: &str) -> Option<&'a str> {
    match target_scheme {
        "https" => non_empty_trimmed(env.https.as_deref())
            .or_else(|| non_empty_trimmed(env.all.as_deref())),
        "http" => {
            non_empty_trimmed(env.http.as_deref()).or_else(|| non_empty_trimmed(env.all.as_deref()))
        }
        _ => non_empty_trimmed(env.all.as_deref()),
    }
}

/// Evaluates standard `NO_PROXY` / `no_proxy` comma-separated rules against `target`.
pub(crate) fn matches_env_no_proxy(no_proxy: &str, target: &ParsedTarget) -> bool {
    no_proxy
        .split([',', ';'])
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .any(|entry| entry == "*" || matches_bypass_host_rule(entry, target, true))
}

/// Evaluates Windows `ProxyOverride` / `WinHTTP` bypass patterns against `target`.
pub(crate) fn matches_windows_bypass_list(bypass_list: &str, target: &ParsedTarget) -> bool {
    for raw_entry in bypass_list.split(|c: char| matches!(c, ';' | ',') || c.is_ascii_whitespace())
    {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        if entry.eq_ignore_ascii_case("<local>") {
            if (!target.host.contains('.') && !target.host.contains(':')) || target.is_loopback() {
                return true;
            }
            continue;
        }
        if entry == "*" {
            return true;
        }

        // Windows allows optional scheme prefixes such as `https://*.corp.local`.
        let host_expr = if let Some((rule_scheme, rest)) = entry.split_once("://") {
            if !rule_scheme.eq_ignore_ascii_case(&target.scheme) {
                continue;
            }
            rest.split(['/', '?', '#']).next().unwrap_or(rest)
        } else {
            entry
        };

        if matches_bypass_host_rule(host_expr, target, false) {
            return true;
        }
    }
    false
}

fn matches_bypass_host_rule(host_expr: &str, target: &ParsedTarget, allow_cidr: bool) -> bool {
    let Some((pattern_host, pattern_port)) = split_rule_host_port(host_expr) else {
        return false;
    };
    if let Some(required_port) = pattern_port
        && target.port != required_port
    {
        return false;
    }

    let pattern = pattern_host.trim_end_matches('.').to_ascii_lowercase();
    if pattern.is_empty() {
        return false;
    }
    if pattern == "*" {
        return true;
    }

    if let Some(suffix) = pattern.strip_prefix("*.")
        && !suffix.contains('*')
    {
        return host_matches_domain_suffix(&target.host, suffix, false);
    }
    if let Some(suffix) = pattern.strip_prefix('.') {
        return host_matches_domain_suffix(&target.host, suffix, true);
    }
    if pattern.contains('*') {
        return wildcard_match_ci(&pattern, &target.host);
    }
    if allow_cidr && let Some(matched) = matches_ipv4_cidr(&pattern, &target.host) {
        return matched;
    }

    target.host == pattern
}

fn split_rule_host_port(rule: &str) -> Option<(&str, Option<u16>)> {
    let trimmed = rule.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = &rest[..close];
        if host.is_empty() {
            return None;
        }
        let after = &rest[close + 1..];
        if after.is_empty() {
            return Some((host, None));
        }
        let port = after.strip_prefix(':')?.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((host, Some(port)));
    }

    if let Some((host, port_str)) = trimmed.rsplit_once(':')
        && !host.contains(':')
    {
        let port = port_str.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((host, Some(port)));
    }

    Some((trimmed, None))
}

fn host_matches_domain_suffix(host: &str, suffix: &str, allow_exact: bool) -> bool {
    let suffix = suffix.trim_matches('.');
    if suffix.is_empty() {
        return false;
    }
    if allow_exact && host == suffix {
        return true;
    }
    host.len() > suffix.len()
        && host.ends_with(suffix)
        && host.as_bytes()[host.len() - suffix.len() - 1] == b'.'
}

fn matches_ipv4_cidr(pattern: &str, host: &str) -> Option<bool> {
    let (ip_str, prefix_str) = pattern.split_once('/')?;
    let network: Ipv4Addr = ip_str.parse().ok()?;
    let prefix_len: u32 = prefix_str.parse().ok()?;
    if prefix_len > 32 {
        return Some(false);
    }
    let Ok(target_ip) = host.parse::<Ipv4Addr>() else {
        return Some(false);
    };
    let mask = if prefix_len == 0 {
        0_u32
    } else {
        u32::MAX << (32 - prefix_len)
    };
    Some((u32::from(network) & mask) == (u32::from(target_ip) & mask))
}

fn wildcard_match_ci(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_idx: Option<usize> = None;
    let mut match_ti = 0_usize;

    while ti < t.len() {
        if pi < p.len() && p[pi].eq_ignore_ascii_case(&t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_idx = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(star) = star_idx {
            pi = star + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

/// Parses Windows `ProxyServer` strings and `WinHttpGetProxyForUrl` proxy lists into a normalized
/// proxy URI for `target_scheme` (`"http"` or `"https"`).
///
/// Supports:
/// - Single proxies: `"127.0.0.1:7890"`, `"http://proxy.corp:8080"`, `"socks5://127.0.0.1:1080"`
/// - Per-protocol lists (semicolon- or whitespace-delimited):
///   `"http=proxy.corp:8080;https=secure.corp:8443;socks=127.0.0.1:1080"`,
///   `"http=proxy1:8080 https=proxy2:8443"`
/// - Whitespace-delimited endpoint lists: `"proxy1:8080 proxy2:8080"`
/// - PAC / `WinHTTP` lists: `"PROXY proxy1:8080; DIRECT"`, `"SOCKS 127.0.0.1:1080"`, `"DIRECT"`
pub(crate) fn parse_windows_proxy_server(
    raw: &str,
    target_scheme: &str,
) -> Result<Option<NormalizedProxy>, ProxyConfigError> {
    let tokens = tokenize_windows_proxy_list(raw);
    if tokens.is_empty() {
        return Ok(None);
    }

    if tokens
        .iter()
        .any(|token| split_recognized_proxy_key(token).is_some())
    {
        return parse_keyed_proxy_list(&tokens, target_scheme);
    }

    for token in tokens {
        if token.eq_ignore_ascii_case("DIRECT") {
            return Ok(None);
        }
        if let Some(normalized) = parse_winhttp_directive_entry(token)? {
            return Ok(Some(normalized));
        }
    }

    Ok(None)
}

fn split_recognized_proxy_key(token: &str) -> Option<(&str, &str)> {
    let (key_raw, val_raw) = token.split_once('=')?;
    let key = key_raw.trim();
    if key.contains("://") || key.contains('@') {
        return None;
    }
    let is_known = key.eq_ignore_ascii_case("http")
        || key.eq_ignore_ascii_case("https")
        || key.eq_ignore_ascii_case("socks")
        || key.eq_ignore_ascii_case("socks4")
        || key.eq_ignore_ascii_case("socks4a")
        || key.eq_ignore_ascii_case("socks5")
        || key.eq_ignore_ascii_case("socks5h")
        || key.eq_ignore_ascii_case("ftp");
    if is_known {
        Some((key, val_raw.trim()))
    } else {
        None
    }
}

fn is_pac_directive_keyword(word: &str) -> bool {
    word.eq_ignore_ascii_case("PROXY")
        || word.eq_ignore_ascii_case("HTTP")
        || word.eq_ignore_ascii_case("HTTPS")
        || word.eq_ignore_ascii_case("SOCKS")
        || word.eq_ignore_ascii_case("SOCKS4")
        || word.eq_ignore_ascii_case("SOCKS4A")
        || word.eq_ignore_ascii_case("SOCKS5")
        || word.eq_ignore_ascii_case("SOCKS5H")
}

fn has_split_userinfo_token(parts: &[&str]) -> bool {
    parts.iter().skip(1).any(|part| {
        part.contains('@') && !part.contains("://") && split_recognized_proxy_key(part).is_none()
    })
}

fn tokenize_windows_proxy_list(raw: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    for segment in raw.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        if !segment.bytes().any(|b| b.is_ascii_whitespace()) {
            tokens.push(segment);
            continue;
        }
        let parts: Vec<&str> = segment.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        if is_pac_directive_keyword(parts[0]) || has_split_userinfo_token(&parts) {
            tokens.push(segment);
            continue;
        }
        let is_keyed_list = parts
            .iter()
            .any(|part| split_recognized_proxy_key(part).is_some());
        let is_endpoint_list = parts.iter().all(|part| {
            part.eq_ignore_ascii_case("DIRECT") || part.contains(':') || part.contains('.')
        });
        if is_keyed_list || is_endpoint_list {
            tokens.extend(parts);
        } else {
            tokens.push(segment);
        }
    }
    tokens
}

fn parse_keyed_proxy_list(
    tokens: &[&str],
    target_scheme: &str,
) -> Result<Option<NormalizedProxy>, ProxyConfigError> {
    let mut plain_http: Option<&str> = None;
    let mut secure_https: Option<&str> = None;
    let mut socks_entry: Option<(&str, &str)> = None;
    let mut generic_entry: Option<&str> = None;

    for token in tokens {
        if token.eq_ignore_ascii_case("DIRECT") {
            continue;
        }
        if let Some((key_raw, val)) = split_recognized_proxy_key(token) {
            if val.is_empty() {
                continue;
            }
            match key_raw.to_ascii_lowercase().as_str() {
                "http" if plain_http.is_none() => plain_http = Some(val),
                "https" if secure_https.is_none() => secure_https = Some(val),
                "socks" | "socks5" | "socks5h" | "socks4" | "socks4a" if socks_entry.is_none() => {
                    socks_entry = Some((key_raw, val));
                }
                _ => {}
            }
        } else if generic_entry.is_none() {
            generic_entry = Some(token);
        }
    }

    // In Windows `ProxyServer`, `https=proxy:8443` selects the HTTP CONNECT proxy for HTTPS
    // traffic unless the value itself specifies an explicit `https://` or `socks5://` scheme.
    let scheme_specific = match target_scheme {
        "https" => secure_https,
        "http" => plain_http,
        _ => None,
    };
    let selected = scheme_specific
        .or(generic_entry)
        .map(|val| (val, "http"))
        .or_else(|| socks_entry.map(|(k, val)| (val, default_socks_scheme(k))));

    selected
        .map(|(val, default_scheme)| normalize_proxy_entry(val, default_scheme))
        .transpose()
}

fn default_socks_scheme(key: &str) -> &'static str {
    if key.eq_ignore_ascii_case("socks4") {
        "socks4"
    } else if key.eq_ignore_ascii_case("socks4a") {
        "socks4a"
    } else {
        "socks5h"
    }
}

fn parse_winhttp_directive_entry(token: &str) -> Result<Option<NormalizedProxy>, ProxyConfigError> {
    let trimmed = token.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("DIRECT") {
        return Ok(None);
    }

    let mut parts = trimmed.split_whitespace();
    let first = parts.next().unwrap_or_default();
    if let Some(rest) = parts.next() {
        if parts.next().is_some() {
            return Err(ProxyConfigError {
                message: format!(
                    "Unsupported proxy entry '{}' in system proxy configuration.",
                    sanitized_proxy_for_error(trimmed)
                ),
            });
        }
        let default_scheme = match first.to_ascii_uppercase().as_str() {
            "PROXY" | "HTTP" => "http",
            "HTTPS" => "https",
            "SOCKS" | "SOCKS5" | "SOCKS5H" => "socks5h",
            "SOCKS4" => "socks4",
            "SOCKS4A" => "socks4a",
            _ => {
                return Err(ProxyConfigError {
                    message: format!(
                        "Unsupported proxy entry '{}' in system proxy configuration.",
                        sanitized_proxy_for_error(trimmed)
                    ),
                });
            }
        };
        return normalize_proxy_entry(rest, default_scheme).map(Some);
    }

    normalize_proxy_entry(first, "http").map(Some)
}

/// Normalizes a single proxy address or URI into a validated URI accepted by `ureq::Proxy::new`,
/// returning both the raw URI and its credential-free redacted URI.
pub(crate) fn normalize_proxy_entry(
    raw: &str,
    default_scheme: &str,
) -> Result<NormalizedProxy, ProxyConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'"')
    {
        return Err(ProxyConfigError {
            message: format!(
                "Invalid proxy URL '{}' (check HTTPS_PROXY/ALL_PROXY or Windows system proxy settings).",
                sanitized_proxy_for_error(trimmed)
            ),
        });
    }

    let (scheme, remainder) = if let Some((scheme_raw, rest)) = trimmed.split_once("://")
        && is_scheme_like(scheme_raw)
    {
        let lower = scheme_raw.to_ascii_lowercase();
        let canonical = match lower.as_str() {
            "http" => "http",
            "https" => "https",
            "socks4" => "socks4",
            "socks4a" => "socks4a",
            "socks5" => "socks5",
            "socks" | "socks5h" => "socks5h",
            _ => {
                return Err(ProxyConfigError {
                    message: format!(
                        "Unsupported proxy scheme '{lower}' in '{}' (expected http, https, socks4, or socks5).",
                        sanitized_proxy_for_error(trimmed)
                    ),
                });
            }
        };
        (canonical, rest)
    } else {
        (default_scheme, trimmed)
    };

    // Split userinfo from host:port BEFORE checking `/`, `?`, or `#` so passwords containing
    // unencoded delimiters (e.g. `http://alice:1234#secret@proxy.corp:8080`) are rejected cleanly
    // without misparsing or leaking credentials.
    let (userinfo, after_at) = match remainder.rsplit_once('@') {
        Some((user, host)) => (Some(user), host),
        None => (None, remainder),
    };

    if let Some(user) = userinfo
        && has_forbidden_proxy_char(user)
    {
        return Err(ProxyConfigError {
            message: format!(
                "Invalid proxy credentials in '{}' (percent-encode reserved characters in proxy username/password).",
                sanitized_proxy_for_error(trimmed)
            ),
        });
    }

    let host_port = after_at.strip_suffix('/').unwrap_or(after_at);
    if has_forbidden_proxy_char(host_port) || split_host_and_port(host_port, 80).is_none() {
        return Err(ProxyConfigError {
            message: format!(
                "Invalid proxy address '{}' (missing or malformed host/port).",
                sanitized_proxy_for_error(trimmed)
            ),
        });
    }

    let redacted_url = format!("{scheme}://{host_port}");
    let raw_url = match userinfo {
        Some(user) if !user.is_empty() => format!("{scheme}://{user}@{host_port}"),
        _ => redacted_url.clone(),
    };
    Ok(NormalizedProxy {
        raw_url,
        redacted_url,
    })
}

fn has_forbidden_proxy_char(value: &str) -> bool {
    value.bytes().any(|b| {
        b.is_ascii_control()
            || b.is_ascii_whitespace()
            || matches!(b, b'/' | b'?' | b'#' | b'"' | b'\\')
    })
}

fn is_scheme_like(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphabetic())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
}

fn sanitized_proxy_for_error(raw: &str) -> String {
    let redacted = redact_proxy_url(raw);
    if redacted.is_empty() || redacted.ends_with("://") {
        "<redacted>".to_owned()
    } else {
        redacted
    }
}

/// Strips any embedded `username:password@` or `username@` credentials from a single proxy URL
/// or bare `user:pass@host:port` string up to the last `@`, regardless of special characters
/// inside the credentials.
pub(crate) fn redact_proxy_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://")
        && is_scheme_like(scheme)
    {
        return match rest.rfind('@') {
            Some(at_idx) => format!("{scheme}://{}", &rest[at_idx + 1..]),
            None => trimmed.to_owned(),
        };
    }

    match trimmed.rfind('@') {
        Some(at_idx) => trimmed[at_idx + 1..].to_owned(),
        None => trimmed.to_owned(),
    }
}

/// Strips embedded `userinfo@` credentials from every `scheme://userinfo@host...` URI found inside
/// an arbitrary error or diagnostic string so proxy usernames and passwords never leak to UI/logs.
pub(crate) fn redact_proxy_credentials(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0_usize;

    while let Some(rel_sep) = text[cursor..].find("://") {
        let sep_idx = cursor + rel_sep;
        let after_sep = sep_idx + 3;

        let token_end = text[after_sep..]
            .find(|c: char| c == '"' || c.is_whitespace())
            .map_or(text.len(), |offset| after_sep + offset);
        let token = &text[after_sep..token_end];

        out.push_str(&text[cursor..after_sep]);
        if let Some(at_idx) = token.rfind('@') {
            out.push_str(&token[at_idx + 1..]);
        } else {
            out.push_str(token);
        }
        cursor = token_end;
    }

    out.push_str(&text[cursor..]);
    out
}

fn non_empty_trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn read_non_empty_env(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(value) = std::env::var(name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

#[cfg(windows)]
mod winhttp {
    use tracing::debug;
    use windows::Win32::Foundation::{GlobalFree, HGLOBAL};
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_NAMED_PROXY, WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_AUTO_DETECT_TYPE_DHCP, WINHTTP_AUTO_DETECT_TYPE_DNS_A,
        WINHTTP_AUTOPROXY_AUTO_DETECT, WINHTTP_AUTOPROXY_CONFIG_URL, WINHTTP_AUTOPROXY_OPTIONS,
        WINHTTP_CURRENT_USER_IE_PROXY_CONFIG, WINHTTP_PROXY_INFO, WinHttpCloseHandle,
        WinHttpGetIEProxyConfigForCurrentUser, WinHttpGetProxyForUrl, WinHttpOpen,
        WinHttpSetTimeouts,
    };
    use windows::core::{BOOL, PCWSTR, PWSTR, w};

    use super::{
        ParsedTarget, ProxyConfigError, ResolvedProxy, WindowsAutoProxyResult,
        WindowsProxySnapshot, resolve_from_windows_snapshot,
    };

    struct IeProxyConfigGuard(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG);

    impl Drop for IeProxyConfigGuard {
        fn drop(&mut self) {
            free_winhttp_pwstr(self.0.lpszAutoConfigUrl);
            free_winhttp_pwstr(self.0.lpszProxy);
            free_winhttp_pwstr(self.0.lpszProxyBypass);
        }
    }

    struct ProxyInfoGuard(WINHTTP_PROXY_INFO);

    impl Drop for ProxyInfoGuard {
        fn drop(&mut self) {
            free_winhttp_pwstr(self.0.lpszProxy);
            free_winhttp_pwstr(self.0.lpszProxyBypass);
        }
    }

    struct WinHttpSessionGuard(*mut core::ffi::c_void);

    impl Drop for WinHttpSessionGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a valid HINTERNET session handle returned by `WinHttpOpen`
                // and owned exclusively by this guard, so closing it once on drop is sound.
                let _ = unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }

    fn free_winhttp_pwstr(ptr: PWSTR) {
        if !ptr.is_null() {
            // SAFETY: WinHTTP allocates string fields in `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG`
            // and `WINHTTP_PROXY_INFO` with `GlobalAlloc` and requires callers to release each
            // non-null pointer once via `GlobalFree`. Each RAII guard owns its struct exclusively.
            let _ = unsafe { GlobalFree(Some(HGLOBAL(ptr.0.cast()))) };
        }
    }

    fn read_winhttp_pwstr(ptr: PWSTR) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: WinHTTP initializes non-null PWSTR fields to NUL-terminated UTF-16 buffers that
        // remain live until the owning guard drops and calls `GlobalFree`.
        let raw = unsafe { ptr.to_string() }.ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    fn eval_auto_proxy(
        target_url: &str,
        pac_url: Option<&str>,
        auto_detect: bool,
    ) -> Option<WindowsAutoProxyResult> {
        // SAFETY: `WinHttpOpen` takes a valid static UTF-16 user-agent literal and null pointers
        // for unused proxy parameters, returning either null on error or an owned HINTERNET handle.
        let raw_session = unsafe {
            WinHttpOpen(
                w!("Audex/1.0"),
                WINHTTP_ACCESS_TYPE_NO_PROXY,
                PCWSTR::null(),
                PCWSTR::null(),
                0,
            )
        };
        if raw_session.is_null() {
            debug!("WinHttpOpen failed during auto-proxy discovery");
            return None;
        }
        let session = WinHttpSessionGuard(raw_session);
        // SAFETY: `session.0` is a valid live HINTERNET session handle returned by `WinHttpOpen`,
        // and all four timeout arguments are positive millisecond durations.
        if let Err(err) = unsafe { WinHttpSetTimeouts(session.0, 2_000, 3_000, 3_000, 5_000) } {
            debug!(error = %err, "WinHttpSetTimeouts failed during auto-proxy discovery");
        }

        let target_wide: Vec<u16> = target_url
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let pac_wide: Option<Vec<u16>> =
            pac_url.map(|url| url.encode_utf16().chain(std::iter::once(0)).collect());

        // Disable automatic NTLM/Negotiate logon (`BOOL(0)`) to prevent WPAD credential relay.
        let mut options = WINHTTP_AUTOPROXY_OPTIONS {
            fAutoLogonIfChallenged: BOOL(0),
            ..WINHTTP_AUTOPROXY_OPTIONS::default()
        };
        if let Some(ref wide) = pac_wide {
            options.dwFlags |= WINHTTP_AUTOPROXY_CONFIG_URL;
            options.lpszAutoConfigUrl = PCWSTR(wide.as_ptr());
        }
        if auto_detect {
            options.dwFlags |= WINHTTP_AUTOPROXY_AUTO_DETECT;
            options.dwAutoDetectFlags =
                WINHTTP_AUTO_DETECT_TYPE_DHCP | WINHTTP_AUTO_DETECT_TYPE_DNS_A;
        }

        let mut proxy_info = ProxyInfoGuard(WINHTTP_PROXY_INFO::default());
        // SAFETY: `session.0` is a live WinHTTP session handle, `target_wide` and `pac_wide` are
        // NUL-terminated UTF-16 buffers pinned for the duration of this synchronous call, and
        // `proxy_info.0` is a valid out-pointer whose allocated strings are freed on drop.
        let result = unsafe {
            WinHttpGetProxyForUrl(
                session.0,
                PCWSTR(target_wide.as_ptr()),
                &raw mut options,
                &raw mut proxy_info.0,
            )
        };

        if let Err(err) = result {
            debug!(error = %err, "WinHttpGetProxyForUrl did not return an auto-proxy");
            return None;
        }

        if proxy_info.0.dwAccessType == WINHTTP_ACCESS_TYPE_NO_PROXY {
            return Some(WindowsAutoProxyResult::Direct);
        }
        if proxy_info.0.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY
            && let Some(proxy_list) = read_winhttp_pwstr(proxy_info.0.lpszProxy)
        {
            return Some(WindowsAutoProxyResult::NamedProxy {
                proxy_list,
                proxy_bypass: read_winhttp_pwstr(proxy_info.0.lpszProxyBypass),
            });
        }

        None
    }

    pub(super) fn query_system_proxy(
        target: &ParsedTarget,
        target_url: &str,
    ) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
        let mut ie_config = IeProxyConfigGuard(WINHTTP_CURRENT_USER_IE_PROXY_CONFIG::default());
        // SAFETY: `ie_config.0` is a valid zero-initialized `WINHTTP_CURRENT_USER_IE_PROXY_CONFIG`
        // out-pointer; any non-null strings populated by WinHTTP are freed by `IeProxyConfigGuard`.
        if let Err(err) = unsafe { WinHttpGetIEProxyConfigForCurrentUser(&raw mut ie_config.0) } {
            debug!(error = %err, "WinHttpGetIEProxyConfigForCurrentUser failed");
            return Ok(None);
        }

        let snapshot = WindowsProxySnapshot {
            auto_detect: ie_config.0.fAutoDetect.as_bool(),
            auto_config_url: read_winhttp_pwstr(ie_config.0.lpszAutoConfigUrl),
            proxy_server: read_winhttp_pwstr(ie_config.0.lpszProxy),
            proxy_bypass: read_winhttp_pwstr(ie_config.0.lpszProxyBypass),
        };

        resolve_from_windows_snapshot(target, &snapshot, |pac_url, auto_detect| {
            eval_auto_proxy(target_url, pac_url, auto_detect)
        })
    }
}

#[cfg(windows)]
fn query_windows_system_proxy(
    target: &ParsedTarget,
    target_url: &str,
) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
    winhttp::query_system_proxy(target, target_url)
}

#[cfg(not(windows))]
fn query_windows_system_proxy(
    _target: &ParsedTarget,
    _target_url: &str,
) -> Result<Option<ResolvedProxy>, ProxyConfigError> {
    Ok(None)
}

#[cfg(test)]
mod tests {
    use audex_core::catalog::find_profile;

    use super::*;

    #[test]
    fn env_proxy_priority_and_no_proxy_bypass_work_cleanly() {
        let env = EnvProxyConfig {
            all: Some("socks5://127.0.0.1:1080".to_owned()),
            https: Some("http://proxy.corp:8443".to_owned()),
            http: Some("http://proxy.corp:8080".to_owned()),
            bypass: Some("localhost, 127.0.0.1, .corp.local, exact.example.com".to_owned()),
        };

        let resolved_https =
            resolve_proxy_with_provider("https://huggingface.co/model.onnx", &env, |_, _| Ok(None))
                .expect("resolve https")
                .expect("expected https proxy");
        assert_eq!(resolved_https.raw_url(), "http://proxy.corp:8443");
        assert_eq!(resolved_https.source(), ProxySource::Environment);

        let resolved_plain =
            resolve_proxy_with_provider("http://example.org/file.bin", &env, |_, _| Ok(None))
                .expect("resolve http")
                .expect("expected http proxy");
        assert_eq!(resolved_plain.raw_url(), "http://proxy.corp:8080");

        // Fallback to ALL_PROXY when scheme-specific env var is unset.
        let all_only = EnvProxyConfig {
            all: Some("socks5://127.0.0.1:1080".to_owned()),
            ..EnvProxyConfig::default()
        };
        let fallback_https = resolve_proxy_with_provider(
            "https://github.com/snakers4/silero-vad",
            &all_only,
            |_, _| Ok(None),
        )
        .expect("resolve all_proxy")
        .expect("expected all_proxy");
        assert_eq!(fallback_https.raw_url(), "socks5://127.0.0.1:1080");

        // NO_PROXY bypasses exact host, leading-dot suffix, loopback, and wildcard `*`.
        for bypassed in [
            "http://localhost:8080/test",
            "http://127.0.0.1:9000/test",
            "https://api.corp.local/model.onnx",
            "https://corp.local/model.onnx",
            "https://exact.example.com/file",
        ] {
            assert!(
                resolve_proxy_with_provider(bypassed, &env, |_, _| {
                    panic!("windows fallback must not run when NO_PROXY matched")
                })
                .expect("resolve bypassed")
                .is_none(),
                "expected NO_PROXY bypass for {bypassed}"
            );
        }

        // Exact host and suffix must not over-match unrelated domains.
        assert!(
            resolve_proxy_with_provider("https://evilcorp.local/model.onnx", &env, |_, _| Ok(None))
                .expect("resolve evilcorp")
                .is_some()
        );
        assert!(
            resolve_proxy_with_provider(
                "https://sub.exact.example.com/model.onnx",
                &env,
                |_, _| Ok(None)
            )
            .expect("resolve subdomain of exact")
            .is_some()
        );

        let wildcard_env = EnvProxyConfig {
            https: Some("http://proxy.corp:8443".to_owned()),
            bypass: Some("*".to_owned()),
            ..EnvProxyConfig::default()
        };
        assert!(
            resolve_proxy_with_provider("https://huggingface.co/file", &wildcard_env, |_, _| {
                Ok(None)
            })
            .expect("resolve wildcard")
            .is_none()
        );
    }

    #[test]
    fn windows_proxy_server_parses_single_per_protocol_and_winhttp_lists() {
        let raw_of = |res: Result<Option<NormalizedProxy>, ProxyConfigError>| {
            res.expect("parse proxy").map(|p| p.raw_url)
        };

        // Bare host:port
        assert_eq!(
            raw_of(parse_windows_proxy_server("127.0.0.1:7890", "https")),
            Some("http://127.0.0.1:7890".to_owned())
        );
        // Explicit HTTP / SOCKS5 URI
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "http://proxy.corp:8080",
                "https"
            )),
            Some("http://proxy.corp:8080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "socks5://127.0.0.1:1080",
                "https"
            )),
            Some("socks5://127.0.0.1:1080".to_owned())
        );
        // Credentials containing `=` must NOT be misclassified as a keyed list
        let cred_eq = parse_windows_proxy_server("http://user:abc=def@proxy.corp:8080", "https")
            .expect("cred with =")
            .expect("expected proxy");
        assert_eq!(cred_eq.raw_url, "http://user:abc=def@proxy.corp:8080");
        assert_eq!(cred_eq.redacted_url, "http://proxy.corp:8080");

        // Per-protocol semicolon-delimited list
        let per_proto = "http=proxy.corp:8080;https=secure.corp:8443;socks=127.0.0.1:1080";
        assert_eq!(
            raw_of(parse_windows_proxy_server(per_proto, "https")),
            Some("http://secure.corp:8443".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(per_proto, "http")),
            Some("http://proxy.corp:8080".to_owned())
        );
        // Whitespace-delimited WinHTTP keyed and bare lists
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "http=proxy1:8080 https=proxy2:8443",
                "https"
            )),
            Some("http://proxy2:8443".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "http=proxy1:8080 https=proxy2:8443",
                "http"
            )),
            Some("http://proxy1:8080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "proxy1:8080 proxy2:8080",
                "https"
            )),
            Some("http://proxy1:8080".to_owned())
        );
        // Fallback to socks / socks5= maps consistently to socks5h://
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "http=proxy.corp:8080;socks=127.0.0.1:1080",
                "https"
            )),
            Some("socks5h://127.0.0.1:1080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server("socks5=127.0.0.1:1080", "https")),
            Some("socks5h://127.0.0.1:1080".to_owned())
        );
        // WinHTTP / PAC directives including SOCKS4A and SOCKS5H
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "PROXY proxy1.corp:8080; DIRECT",
                "https"
            )),
            Some("http://proxy1.corp:8080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "HTTPS tls-proxy.corp:8443; DIRECT",
                "https"
            )),
            Some("https://tls-proxy.corp:8443".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server("SOCKS 127.0.0.1:1080", "https")),
            Some("socks5h://127.0.0.1:1080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "SOCKS4A 127.0.0.1:1080",
                "https"
            )),
            Some("socks4a://127.0.0.1:1080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "SOCKS5H 127.0.0.1:1080",
                "https"
            )),
            Some("socks5h://127.0.0.1:1080".to_owned())
        );
        assert_eq!(
            raw_of(parse_windows_proxy_server(
                "DIRECT; PROXY fallback:8080",
                "https"
            )),
            None
        );
        // Unexpected 3rd trailing token in PAC directive must be rejected
        assert!(parse_windows_proxy_server("PROXY proxy1.corp:8080 unexpected", "https").is_err());
    }

    #[test]
    fn windows_proxy_override_matches_exact_wildcards_loopback_and_local() {
        let bypass = "localhost;127.* *.corp.local\texact.internal,<local>";

        for bypassed_url in [
            "http://localhost:8080/a",
            "http://127.0.0.1:7890/a",
            "http://127.0.1.9:80/a",
            "https://[::1]:443/a",
            "https://api.corp.local/a",
            "https://deep.sub.corp.local/a",
            "https://exact.internal/a",
            "http://intranet/status",
        ] {
            let target = parse_target_url(bypassed_url).expect("parse target");
            assert!(
                matches_windows_bypass_list(bypass, &target),
                "expected Windows ProxyOverride bypass for {bypassed_url}"
            );
        }

        for proxied_url in [
            "https://huggingface.co/model.onnx",
            "https://github.com/snakers4/silero-vad",
            "https://evilcorp.local/a",
            "https://sub.exact.internal/a",
            // Global IPv6 literals must never match `<local>`
            "https://[2001:db8::1]:443/a",
        ] {
            let target = parse_target_url(proxied_url).expect("parse target");
            assert!(
                !matches_windows_bypass_list(bypass, &target),
                "expected proxy to apply for {proxied_url}"
            );
        }

        // Malformed bracketed IPv6 ports in bypass rules must fail closed (never match)
        let v6_loopback = parse_target_url("https://[::1]:443/a").expect("parse v6");
        assert!(!matches_env_no_proxy(
            "[::1]:bad,[::1]:99999,[::1]:0",
            &v6_loopback
        ));
        assert!(!matches_windows_bypass_list(
            "[::1]:bad [::1]:99999",
            &v6_loopback
        ));
        assert!(matches_env_no_proxy("[::1]:443", &v6_loopback));
    }

    #[test]
    fn split_host_and_port_rejects_port_zero_and_unbracketed_ipv6() {
        assert!(split_host_and_port("proxy.corp:0", 80).is_none());
        assert!(split_host_and_port("[::1]:0", 80).is_none());
        assert!(split_host_and_port("::1", 80).is_none());
        assert!(split_host_and_port("2001:db8::1", 80).is_none());
        assert!(normalize_proxy_entry("http://proxy.corp:0", "http").is_err());
        assert!(normalize_proxy_entry("http://::1", "http").is_err());
        assert_eq!(
            split_host_and_port("[::1]:8080", 80),
            Some(("::1".to_owned(), 8080))
        );
    }

    #[test]
    fn credential_redaction_strips_usernames_and_passwords_everywhere() {
        let proxy = normalize_proxy_entry("http://alice:s3cr3t@proxy.corp:8080", "http")
            .expect("valid proxy")
            .into_resolved(ProxySource::Environment);
        assert_eq!(proxy.redacted_url(), "http://proxy.corp:8080");
        assert!(!proxy.redacted_url().contains("alice"));
        assert!(!proxy.redacted_url().contains("s3cr3t"));

        let debug_repr = format!("{proxy:?}");
        assert!(!debug_repr.contains("alice"));
        assert!(!debug_repr.contains("s3cr3t"));

        // RFC 3986 userinfo sub-delims (`,`, `'`, `)`) are accepted in proxy credentials and
        // stripped cleanly both in `ResolvedProxy` and in arbitrary error strings.
        let subdelim_raw = "http://alice:p,a's)s@proxy.corp:8080";
        let subdelim_proxy = normalize_proxy_entry(subdelim_raw, "http")
            .expect("RFC 3986 sub-delims in password should be accepted")
            .into_resolved(ProxySource::Environment);
        assert_eq!(subdelim_proxy.raw_url(), subdelim_raw);
        assert_eq!(subdelim_proxy.redacted_url(), "http://proxy.corp:8080");

        let subdelim_err = format!("CONNECT failed via ({subdelim_raw}), retrying");
        let redacted_subdelim = redact_proxy_credentials(&subdelim_err);
        assert_eq!(
            redacted_subdelim,
            "CONNECT failed via (http://proxy.corp:8080), retrying"
        );
        assert!(!redacted_subdelim.contains("alice"));
        assert!(!redacted_subdelim.contains("p,a's)s"));

        // Unencoded `/`, `?`, `#`, `"`, and spaces in userinfo must be rejected cleanly with zero
        // credential leakage in ProxyConfigError or redact_proxy_url.
        let rejected_cases = [
            ("http://alice:1234#secret@proxy.corp:8080", "1234#secret"),
            ("http://alice:p/ss@proxy.corp:8080", "p/ss"),
            ("http://alice:p?ss@proxy.corp:8080", "p?ss"),
            ("http://alice:p\"ss@proxy.corp:8080", "p\"ss"),
            ("http://alice:p ss@proxy.corp:8080", "p ss"),
        ];
        for (raw, secret) in rejected_cases {
            let err = normalize_proxy_entry(raw, "http")
                .expect_err(&format!("must reject unencoded delimiter in {raw}"));
            assert!(
                !err.message.contains("alice"),
                "username leaked in error for {raw}: {}",
                err.message
            );
            assert!(
                !err.message.contains(secret),
                "password leaked in error for {raw}: {}",
                err.message
            );
            assert_eq!(redact_proxy_url(raw), "http://proxy.corp:8080");
        }

        // Also ensure malformed Windows proxy string with space in password never leaks credentials.
        let win_space_err =
            parse_windows_proxy_server("http://alice:p ss@proxy.corp:8080", "https")
                .expect_err("space in password must fail");
        assert!(!win_space_err.message.contains("alice"));
        assert!(!win_space_err.message.contains("p ss"));

        let err_text = "CONNECT failed via http://alice:s3cr3t@proxy.corp:8080 and socks5://bob:p@ss@10.0.0.1:1080";
        let redacted = redact_proxy_credentials(err_text);
        assert_eq!(
            redacted,
            "CONNECT failed via http://proxy.corp:8080 and socks5://10.0.0.1:1080"
        );
        assert!(!redacted.contains("alice"));
        assert!(!redacted.contains("s3cr3t"));
        assert!(!redacted.contains("bob"));
        assert!(!redacted.contains("p@ss"));

        assert_eq!(
            redact_proxy_url("user:s3cr3t@proxy.corp:8080"),
            "proxy.corp:8080"
        );
        assert_eq!(
            redact_proxy_credentials("via http://alice:p]ss@[::1]:8080/path"),
            "via http://[::1]:8080/path"
        );
        assert_eq!(
            redact_proxy_credentials("via http://alice:1234#secret@proxy.corp:8080"),
            "via http://proxy.corp:8080"
        );
    }

    #[test]
    fn windows_snapshot_falls_back_from_failed_pac_to_manual_and_supports_wpad() {
        let target = parse_target_url("https://huggingface.co/model.onnx").expect("parse");

        // When PAC evaluation fails (None), fall back cleanly to manual ProxyServer.
        let pac_with_manual = WindowsProxySnapshot {
            auto_detect: true,
            auto_config_url: Some("http://unreachable.corp/proxy.pac".to_owned()),
            proxy_server: Some("127.0.0.1:7890".to_owned()),
            proxy_bypass: None,
        };
        let fallback = resolve_from_windows_snapshot(&target, &pac_with_manual, |_, _| None)
            .expect("fallback")
            .expect("expected manual proxy fallback");
        assert_eq!(fallback.raw_url(), "http://127.0.0.1:7890");
        assert_eq!(fallback.source(), ProxySource::WindowsManual);

        // When neither PAC URL nor manual proxy is set, WPAD auto_detect is evaluated.
        let wpad_only = WindowsProxySnapshot {
            auto_detect: true,
            auto_config_url: None,
            proxy_server: None,
            proxy_bypass: None,
        };
        let wpad = resolve_from_windows_snapshot(&target, &wpad_only, |pac_url, auto_detect| {
            assert!(pac_url.is_none());
            assert!(auto_detect);
            Some(WindowsAutoProxyResult::NamedProxy {
                proxy_list: "SOCKS 127.0.0.1:1080".to_owned(),
                proxy_bypass: None,
            })
        })
        .expect("wpad")
        .expect("expected wpad socks proxy");
        assert_eq!(wpad.raw_url(), "socks5h://127.0.0.1:1080");
        assert_eq!(wpad.source(), ProxySource::WindowsAutoProxy);
    }

    #[test]
    fn canonical_github_and_huggingface_catalog_urls_resolve_through_proxy_rules() {
        let vad = find_profile("silero-vad-v6.3").expect("silero-vad-v6.3 profile");
        let asr = find_profile("streaming-bilingual-zh-en").expect("streaming-bilingual-zh-en");
        let vad_url = vad.files[0].download_url(vad);
        let asr_url = asr.files[0].download_url(asr);

        assert!(vad_url.starts_with("https://github.com/"));
        assert!(asr_url.starts_with("https://huggingface.co/"));

        let snapshot = WindowsProxySnapshot {
            auto_detect: true,
            auto_config_url: None,
            proxy_server: Some("http=127.0.0.1:7890;https=127.0.0.1:7891".to_owned()),
            proxy_bypass: Some("localhost;127.*;*.corp.local;<local>".to_owned()),
        };

        for url in [&vad_url, &asr_url] {
            let resolved =
                resolve_proxy_with_provider(url, &EnvProxyConfig::default(), |target, _| {
                    resolve_from_windows_snapshot(target, &snapshot, |_, _| {
                        panic!("manual proxy should resolve without WPAD auto-detect")
                    })
                })
                .expect("resolve catalog URL")
                .expect("expected Windows manual proxy");
            assert_eq!(resolved.raw_url(), "http://127.0.0.1:7891");
            assert_eq!(resolved.source(), ProxySource::WindowsManual);
        }

        // Verify PAC auto-proxy takes precedence when configured.
        let pac_snapshot = WindowsProxySnapshot {
            auto_detect: false,
            auto_config_url: Some("http://wpad.corp.local/proxy.pac".to_owned()),
            proxy_server: Some("127.0.0.1:7890".to_owned()),
            proxy_bypass: None,
        };
        let target = parse_target_url(&asr_url).expect("parse hf url");
        let pac_resolved =
            resolve_from_windows_snapshot(&target, &pac_snapshot, |pac_url, auto_detect| {
                assert_eq!(pac_url, Some("http://wpad.corp.local/proxy.pac"));
                assert!(!auto_detect);
                Some(WindowsAutoProxyResult::NamedProxy {
                    proxy_list: "PROXY pac-proxy.corp:3128; DIRECT".to_owned(),
                    proxy_bypass: Some("*.corp.local".to_owned()),
                })
            })
            .expect("resolve pac")
            .expect("expected pac proxy");
        assert_eq!(pac_resolved.raw_url(), "http://pac-proxy.corp:3128");
        assert_eq!(pac_resolved.source(), ProxySource::WindowsAutoProxy);
    }
}
