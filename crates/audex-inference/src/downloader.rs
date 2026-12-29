//! Isolated synchronous HTTPS model downloader and zero-network offline importer.
//!
//! `ureq` lives exclusively in this module, apart from the test-only `pinned_downloads` check,
//! which sends its requests through the agents built here.
//!
//! Under ADR 0014, automatic background downloads are strictly scoped to the pinned,
//! SHA-256-verified `Silero VAD v6.3` runtime component (`silero-vad-v6.3`, 1.2 MB, MIT) when
//! `Auto-listen` mode is active. All ASR profiles and optional add-on packs remain explicit
//! user-initiated downloads only, and zero-network offline folder import is supported for all
//! models (including `Silero VAD v6.3`). Audio capture and transcription paths must never import
//! or invoke network functions from this module.

use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::catalog::{
    CatalogError, InstalledModelManifest, MANIFEST_FILE_NAME, ModelArtifactSpec, ModelFileSpec,
    ModelProfileSpec, find_profile, is_valid_sha256_hex,
};
use audex_core::storage::is_windows_reserved_name;
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::{debug, warn};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};
use ureq::{Agent, Proxy};

#[cfg(test)]
use crate::proxy::{
    EnvProxyConfig, WindowsProxySnapshot, resolve_from_windows_snapshot,
    resolve_proxy_with_provider,
};
use crate::proxy::{ResolvedProxy, redact_proxy_credentials, resolve_proxy_for_url};

/// Default TCP/TLS connection timeout for scoped automatic `Silero VAD v6.3` and
/// explicit user-initiated model downloads.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Default per-read socket timeout while streaming model weights over HTTPS.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Fallback maximum single-file download size (`2 GiB`) when callers use [`ModelDownloader::download_file`]
/// directly without a catalog `size_bytes` bound.
pub const DEFAULT_MAX_DOWNLOAD_BYTES: u64 = 2 * 1024 * 1024 * 1024;

const STREAM_BUFFER_BYTES: usize = 64 * 1024;
pub(crate) const MAX_REDIRECTS: usize = 10;
const MAX_CACHED_PROXY_AGENTS: usize = 16;

static PART_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Progress snapshot emitted while streaming a model profile's files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Catalog profile identifier currently being downloaded.
    pub profile_id: String,
    /// Relative filename within the profile currently being streamed.
    pub file_name: String,
    /// Zero-based index of the current file within the profile.
    pub file_index: usize,
    /// Total number of files in the profile.
    pub file_count: usize,
    /// Cumulative bytes downloaded for the current file.
    pub bytes_downloaded: u64,
    /// Total file size in bytes when disclosed by `Content-Length`.
    pub total_bytes: Option<u64>,
}

/// Errors returned by model download, offline import, and installed-profile management.
#[derive(Debug, Error)]
pub enum DownloadError {
    /// Profile identifier does not match any pinned catalog entry.
    #[error("Unknown model profile '{profile_id}'.")]
    UnknownProfile { profile_id: String },
    /// User cancelled an in-progress download.
    #[error("Model download was cancelled.")]
    Cancelled,
    /// TLS handshake or Windows OS certificate trust failure.
    #[error("Model download TLS error: {message}")]
    Tls { message: String },
    /// Proxy configuration, tunnel connection, or proxy authentication failure.
    #[error("Model download proxy error: {message}")]
    Proxy { message: String },
    /// Underlying HTTP transport or non-success HTTP status failure.
    #[error("Model download HTTP error: {0}")]
    Http(String),
    /// Required expected SHA-256 digest was missing or malformed (fail closed).
    #[error("Missing or invalid expected SHA-256 checksum for '{file}'.")]
    MissingExpectedChecksum { file: String },
    /// Downloaded or imported file failed SHA-256 verification.
    #[error("Checksum mismatch for '{file}': expected {expected}, got {actual}.")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
    },
    /// Streamed response or file exceeded its maximum allowed byte size.
    #[error(
        "File '{file}' exceeded maximum allowed size of {max_bytes} bytes (got {actual_bytes} bytes)."
    )]
    FileTooLarge {
        file: String,
        max_bytes: u64,
        actual_bytes: u64,
    },
    /// Required model artifact was missing from the selected offline directory.
    #[error("Missing required offline model file '{file}' at {path}.")]
    MissingOfflineFile { file: String, path: PathBuf },
    /// Catalog or caller supplied a relative filename that could escape the profile directory.
    #[error("Invalid model relative path '{path}'.")]
    InvalidRelativePath { path: String },
    /// Target cache, source, or profile path failed safety validation.
    #[error("Unsafe model path: {path}.")]
    UnsafePath { path: PathBuf },
    /// Local filesystem I/O failure.
    #[error("Model file I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Failed to validate or persist `manifest.json`.
    #[error("Model manifest error: {0}")]
    Manifest(#[from] CatalogError),
}

#[derive(Clone)]
enum ProxyDiscoveryMode {
    Auto,
    #[cfg(test)]
    Fixed {
        env: EnvProxyConfig,
        windows: Option<WindowsProxySnapshot>,
    },
}

impl fmt::Debug for ProxyDiscoveryMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("Auto"),
            #[cfg(test)]
            Self::Fixed { .. } => f.write_str("Fixed(..)"),
        }
    }
}

/// Thread-safe cache of `ureq::Agent` instances keyed by normalized proxy URI.
///
/// Custom `Debug` ensures cached proxy keys (which may contain credentials) are never printed.
#[derive(Clone, Default)]
struct ProxyAgentCache(Arc<Mutex<HashMap<String, Agent>>>);

impl fmt::Debug for ProxyAgentCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let entries = self.0.lock().map_or(0, |cache| cache.len());
        f.debug_struct("ProxyAgentCache")
            .field("entries", &entries)
            .finish()
    }
}

/// Configured synchronous HTTPS client using `rustls` (`ring`) and Windows OS root certificates.
#[derive(Debug, Clone)]
pub struct ModelDownloader {
    agent: Agent,
    proxy_agents: ProxyAgentCache,
    tls_config: TlsConfig,
    connect_timeout: Duration,
    allow_insecure_http_for_tests: bool,
    proxy_mode: ProxyDiscoveryMode,
}

impl Default for ModelDownloader {
    fn default() -> Self {
        Self::new(DEFAULT_CONNECT_TIMEOUT)
    }
}

impl ModelDownloader {
    /// Creates an idle HTTPS-only downloader client without opening any network connection.
    pub fn new(connect_timeout: Duration) -> Self {
        Self::build(connect_timeout, false, ProxyDiscoveryMode::Auto)
    }

    #[cfg(test)]
    pub(crate) fn new_https_no_proxy_for_tests(connect_timeout: Duration) -> Self {
        Self::build(
            connect_timeout,
            false,
            ProxyDiscoveryMode::Fixed {
                env: EnvProxyConfig::default(),
                windows: None,
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn new_for_loopback_http_tests(connect_timeout: Duration) -> Self {
        Self::build(
            connect_timeout,
            true,
            ProxyDiscoveryMode::Fixed {
                env: EnvProxyConfig::default(),
                windows: None,
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn new_for_loopback_proxy_tests(
        connect_timeout: Duration,
        env: EnvProxyConfig,
        windows: Option<WindowsProxySnapshot>,
    ) -> Self {
        Self::build(
            connect_timeout,
            true,
            ProxyDiscoveryMode::Fixed { env, windows },
        )
    }

    fn build(
        connect_timeout: Duration,
        allow_insecure_http_for_tests: bool,
        proxy_mode: ProxyDiscoveryMode,
    ) -> Self {
        // ADR 0013: intentionally uses `ring` to avoid CMake/NASM build prerequisites on Windows.
        #[allow(deprecated)]
        let crypto_provider = Arc::new(rustls::crypto::ring::default_provider());
        let tls_config = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .unversioned_rustls_crypto_provider(crypto_provider)
            .root_certs(RootCerts::PlatformVerifier)
            .build();
        let agent = Self::build_agent(
            tls_config.clone(),
            connect_timeout,
            allow_insecure_http_for_tests,
            None,
        );
        Self {
            agent,
            proxy_agents: ProxyAgentCache::default(),
            tls_config,
            connect_timeout,
            allow_insecure_http_for_tests,
            proxy_mode,
        }
    }

    fn build_agent(
        tls_config: TlsConfig,
        connect_timeout: Duration,
        allow_insecure_http_for_tests: bool,
        proxy: Option<Proxy>,
    ) -> Agent {
        let config = Agent::config_builder()
            .tls_config(tls_config)
            .https_only(!allow_insecure_http_for_tests)
            .proxy(proxy)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_resolve(Some(connect_timeout))
            .timeout_connect(Some(connect_timeout))
            .timeout_recv_response(Some(connect_timeout))
            .timeout_per_read(Some(DEFAULT_READ_TIMEOUT))
            .build();
        Agent::new_with_config(config)
    }

    fn get_or_build_proxy_agent(&self, proxy_info: &ResolvedProxy) -> Result<Agent, DownloadError> {
        if let Ok(cache) = self.proxy_agents.0.lock()
            && let Some(existing) = cache.get(proxy_info.raw_url())
        {
            return Ok(existing.clone());
        }

        let proxy = Proxy::new(proxy_info.raw_url()).map_err(|_| DownloadError::Proxy {
            message: format!(
                "Invalid proxy URL '{}' (check HTTPS_PROXY/ALL_PROXY or Windows system proxy settings).",
                proxy_info.redacted_url()
            ),
        })?;
        let built = Self::build_agent(
            self.tls_config.clone(),
            self.connect_timeout,
            self.allow_insecure_http_for_tests,
            Some(proxy),
        );

        if let Ok(mut cache) = self.proxy_agents.0.lock() {
            if cache.len() >= MAX_CACHED_PROXY_AGENTS {
                cache.clear();
            }
            cache.insert(proxy_info.raw_url().to_owned(), built.clone());
        }

        Ok(built)
    }

    fn validate_download_url(&self, url: &str) -> Result<(), DownloadError> {
        if self.allow_insecure_http_for_tests {
            if !starts_with_https(url) && !is_loopback_http_url(url) {
                return Err(DownloadError::UnsafePath {
                    path: PathBuf::from(url),
                });
            }
        } else if !starts_with_https(url) {
            return Err(DownloadError::Http(
                "Only HTTPS URLs are allowed for model downloads.".to_owned(),
            ));
        }
        Ok(())
    }

    /// Validates `url` and returns the agent that reaches it under the user's proxy settings,
    /// with the redacted URL of the proxy in use for error messages.
    ///
    /// Every redirect hop needs its own call, because proxy bypass rules depend on the host.
    /// `cancel` is checked again after proxy resolution, which can block on proxy auto-discovery.
    pub(crate) fn agent_for_hop(
        &self,
        url: &str,
        hop: usize,
        cancel: &AtomicBool,
    ) -> Result<(Agent, Option<String>), DownloadError> {
        if cancel.load(Ordering::Acquire) {
            return Err(DownloadError::Cancelled);
        }
        self.validate_download_url(url)?;

        let resolved_proxy = self.resolve_proxy_for_request(url)?;
        if cancel.load(Ordering::Acquire) {
            return Err(DownloadError::Cancelled);
        }

        match resolved_proxy {
            Some(proxy_info) => {
                debug!(
                    proxy = %proxy_info.redacted_url(),
                    source = proxy_info.source().label(),
                    hop,
                    "routing model download through proxy"
                );
                let agent = self.get_or_build_proxy_agent(&proxy_info)?;
                Ok((agent, Some(proxy_info.redacted_url().to_owned())))
            }
            None => Ok((self.agent.clone(), None)),
        }
    }

    fn open_response_with_redirects(
        &self,
        initial_url: &str,
        cancel: &AtomicBool,
    ) -> Result<(ureq::http::Response<ureq::Body>, Option<String>), DownloadError> {
        let mut current_url = initial_url.to_owned();

        for hop in 0..=MAX_REDIRECTS {
            let (agent, proxy_redacted) = self.agent_for_hop(&current_url, hop, cancel)?;

            let response = agent
                .get(&current_url)
                .call()
                .map_err(|err| classify_ureq_error(err, proxy_redacted.as_deref()))?;

            let status = response.status().as_u16();
            if is_followed_redirect(status) {
                let via = proxy_redacted
                    .as_deref()
                    .map_or_else(String::new, |p| format!(" via proxy {p}"));
                if hop == MAX_REDIRECTS {
                    return Err(DownloadError::Http(format!(
                        "Too many redirects (exceeded {MAX_REDIRECTS}){via}."
                    )));
                }
                let location = response
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        DownloadError::Http(format!(
                            "Server returned HTTP {status} redirect without a valid Location header{via}."
                        ))
                    })?;
                current_url = resolve_redirect_url(&current_url, location).ok_or_else(|| {
                    DownloadError::Http(format!(
                        "Server returned HTTP {status} redirect with an invalid Location header{via}."
                    ))
                })?;
                continue;
            }

            if (200..300).contains(&status) {
                return Ok((response, proxy_redacted));
            }

            return Err(classify_ureq_error(
                ureq::Error::StatusCode(status),
                proxy_redacted.as_deref(),
            ));
        }

        Err(DownloadError::Http(format!(
            "Too many redirects (exceeded {MAX_REDIRECTS})."
        )))
    }

    fn resolve_proxy_for_request(&self, url: &str) -> Result<Option<ResolvedProxy>, DownloadError> {
        let resolved = match &self.proxy_mode {
            ProxyDiscoveryMode::Auto => resolve_proxy_for_url(url),
            #[cfg(test)]
            ProxyDiscoveryMode::Fixed { env, windows } => {
                resolve_proxy_with_provider(url, env, |target, _| match windows {
                    Some(snapshot) => resolve_from_windows_snapshot(target, snapshot, |_, _| None),
                    None => Ok(None),
                })
            }
        };
        resolved.map_err(|err| DownloadError::Proxy {
            message: redact_proxy_credentials(&err.message),
        })
    }

    /// Returns `true` only for test instances constructed to permit loopback HTTP mock servers.
    pub(crate) const fn allows_insecure_http_for_tests(&self) -> bool {
        self.allow_insecure_http_for_tests
    }

    /// Returns the configured connection timeout.
    pub fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    /// Streams a single URL into `dest_part`, computing its SHA-256 digest and checking
    /// `cancel` on every chunk. Deletes `dest_part` immediately on any error or cancellation.
    pub fn download_file(
        &self,
        url: &str,
        dest_part: &Path,
        expected_sha256: &str,
        cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(String, u64), DownloadError> {
        let file_label = dest_part
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model.part");
        self.download_file_to_part(
            url,
            dest_part,
            file_label,
            expected_sha256,
            DEFAULT_MAX_DOWNLOAD_BYTES,
            cancel,
            on_chunk,
        )
    }

    /// Streams a single URL into `dest_part` using the shared TLS/proxy stack, enforcing
    /// `max_bytes`, checking `cancel` on every chunk, and verifying `expected_sha256`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn download_file_to_part(
        &self,
        url: &str,
        dest_part: &Path,
        file_label: &str,
        expected_sha256: &str,
        max_bytes: u64,
        cancel: &AtomicBool,
        on_chunk: &mut dyn FnMut(u64, Option<u64>),
    ) -> Result<(String, u64), DownloadError> {
        let normalized_expected = validate_expected_sha256(file_label, expected_sha256)?;
        let (mut response, proxy_redacted) = self.open_response_with_redirects(url, cancel)?;
        let total_bytes = response.body().content_length();
        let mut reader = response.body_mut().as_reader();

        stream_reader_to_part(
            &mut reader,
            dest_part,
            file_label,
            &normalized_expected,
            total_bytes,
            max_bytes,
            Some(cancel),
            Some(on_chunk),
            |io_err| classify_ureq_error(ureq::Error::from(io_err), proxy_redacted.as_deref()),
        )
    }

    /// Downloads all files for a pinned catalog profile by ID from its canonical HTTPS URLs.
    pub fn download_profile_by_id(
        &self,
        profile_id: &str,
        cache_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<InstalledModelManifest, DownloadError> {
        let profile = find_profile(profile_id).ok_or_else(|| DownloadError::UnknownProfile {
            profile_id: profile_id.to_owned(),
        })?;
        self.download_profile(profile, cache_dir, cancel, on_progress)
    }

    /// Downloads all files for `profile` into `cache_dir/<profile.id>/` from canonical HTTPS URLs.
    pub fn download_profile(
        &self,
        profile: &ModelProfileSpec,
        cache_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<InstalledModelManifest, DownloadError> {
        self.download_profile_from_base_url(profile, None, cache_dir, cancel, on_progress)
    }

    /// Downloads all files for `profile` into `cache_dir/<profile.id>/`.
    ///
    /// When `base_url_override` is `Some(base)`, each file is fetched from
    /// `<base>/<file.relative_path>`, enabling hermetic tests against a local mock server.
    pub fn download_profile_from_base_url(
        &self,
        profile: &ModelProfileSpec,
        base_url_override: Option<&str>,
        cache_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<InstalledModelManifest, DownloadError> {
        if cancel.load(Ordering::Acquire) {
            return Err(DownloadError::Cancelled);
        }
        let file_count = profile.files.len();

        stage_and_commit_profile(profile, cache_dir, |file_index, file_spec, part_path| {
            let url = match base_url_override {
                Some(base) => format!("{}/{}", base.trim_end_matches('/'), file_spec.relative_path),
                None => file_spec.download_url(profile),
            };
            let max_bytes = max_bytes_for_spec(file_spec);

            debug!(
                profile_id = profile.id,
                file = file_spec.relative_path,
                file_index,
                file_count,
                "downloading model artifact"
            );

            let mut chunk_cb = |bytes_downloaded: u64, total_bytes: Option<u64>| {
                on_progress(DownloadProgress {
                    profile_id: profile.id.to_owned(),
                    file_name: file_spec.relative_path.to_owned(),
                    file_index,
                    file_count,
                    bytes_downloaded,
                    total_bytes,
                });
            };

            self.download_file_to_part(
                &url,
                part_path,
                file_spec.relative_path,
                file_spec.sha256,
                max_bytes,
                cancel,
                &mut chunk_cb,
            )
        })
    }
}

/// Imports a model profile from a local directory with zero network calls.
///
/// Validates that every required file in `profile.files` exists in `source_dir` as a non-symlink
/// regular file, computes streaming SHA-256 digests against pinned `sha256` values, copies files
/// via unique `.part` staging and atomic rename into `cache_dir/<profile.id>/`, writes
/// `manifest.json`, and ensures `.audex-cache-marker` exists in `cache_dir`.
pub fn import_offline_profile(
    profile: &ModelProfileSpec,
    source_dir: &Path,
    cache_dir: &Path,
) -> Result<InstalledModelManifest, DownloadError> {
    validate_directory_path(source_dir)?;
    validate_profile_and_cache(profile, cache_dir)?;

    let mut source_files: Vec<(PathBuf, u64)> = Vec::with_capacity(profile.files.len());
    for file_spec in profile.files {
        let src_path = source_dir.join(file_spec.relative_path);
        let meta = fs::symlink_metadata(&src_path).map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                DownloadError::MissingOfflineFile {
                    file: file_spec.relative_path.to_owned(),
                    path: src_path.clone(),
                }
            } else {
                DownloadError::Io {
                    path: src_path.clone(),
                    source: err,
                }
            }
        })?;
        if is_symlink_or_reparse_point(&meta) {
            return Err(DownloadError::UnsafePath { path: src_path });
        }
        if !meta.is_file() {
            return Err(DownloadError::MissingOfflineFile {
                file: file_spec.relative_path.to_owned(),
                path: src_path,
            });
        }
        source_files.push((src_path, meta.len()));
    }

    stage_and_commit_profile(profile, cache_dir, |file_index, file_spec, part_path| {
        let (src_path, expected_len) = &source_files[file_index];
        let normalized_expected =
            validate_expected_sha256(file_spec.relative_path, file_spec.sha256)?;
        let max_bytes = max_bytes_for_spec(file_spec);

        let mut reader = File::open(src_path).map_err(|source| DownloadError::Io {
            path: src_path.clone(),
            source,
        })?;

        stream_reader_to_part(
            &mut reader,
            part_path,
            file_spec.relative_path,
            &normalized_expected,
            Some(*expected_len),
            max_bytes,
            None,
            None,
            |source| DownloadError::Io {
                path: src_path.clone(),
                source,
            },
        )
    })
}

/// Returns `true` when `cache_dir/<profile_id>/manifest.json` validates against the pinned
/// catalog specification and every required artifact exists as a non-symlink regular file.
pub fn is_profile_installed(cache_dir: &Path, profile_id: &str) -> bool {
    let Some(profile) = find_profile(profile_id) else {
        return false;
    };
    is_profile_spec_installed(cache_dir, profile)
}

/// Returns `true` when `cache_dir/<profile.id>/manifest.json` validates against `profile`
/// and every required artifact exists on disk as a non-symlink regular file.
pub fn is_profile_spec_installed(cache_dir: &Path, profile: &ModelProfileSpec) -> bool {
    if validate_directory_path(cache_dir).is_err() || validate_profile_id(profile.id).is_err() {
        return false;
    }

    let profile_dir = cache_dir.join(profile.id);
    if !is_regular_non_symlink_dir(&profile_dir) {
        return false;
    }

    let manifest_path = profile_dir.join(MANIFEST_FILE_NAME);
    if !is_regular_non_symlink_file(&manifest_path) {
        return false;
    }

    let Ok(manifest) = InstalledModelManifest::load_from_file(&manifest_path) else {
        return false;
    };
    if manifest.validate_against_profile(profile).is_err() {
        return false;
    }

    profile
        .files
        .iter()
        .all(|file_spec| is_regular_non_symlink_file(&profile_dir.join(file_spec.relative_path)))
}

/// Verifies an installed profile under `cache_dir/<profile.id>/` by checking `manifest.json`
/// against `profile` and re-computing SHA-256 digests of every artifact file on disk.
pub fn verify_installed_profile(
    cache_dir: &Path,
    profile: &ModelProfileSpec,
) -> Result<InstalledModelManifest, DownloadError> {
    validate_profile_and_cache(profile, cache_dir)?;
    verify_installed_profile_dir(&cache_dir.join(profile.id), profile)
}

/// Verifies an installed profile directory directly by validating `manifest.json` against
/// `profile` and re-checking SHA-256 digests of every required file on disk.
pub fn verify_installed_profile_dir(
    profile_dir: &Path,
    profile: &ModelProfileSpec,
) -> Result<InstalledModelManifest, DownloadError> {
    validate_directory_path(profile_dir)?;
    validate_profile_id(profile.id)?;
    if !is_regular_non_symlink_dir(profile_dir) {
        return Err(DownloadError::UnsafePath {
            path: profile_dir.to_path_buf(),
        });
    }

    let manifest_path = profile_dir.join(MANIFEST_FILE_NAME);
    if !is_regular_non_symlink_file(&manifest_path) {
        return Err(DownloadError::UnsafePath {
            path: manifest_path,
        });
    }

    let manifest = InstalledModelManifest::load_from_file(&manifest_path)?;
    manifest.validate_against_profile(profile)?;

    for file_spec in profile.files {
        let expected = validate_expected_sha256(file_spec.relative_path, file_spec.sha256)?;
        let file_path = profile_dir.join(file_spec.relative_path);
        let meta = fs::symlink_metadata(&file_path).map_err(|source| DownloadError::Io {
            path: file_path.clone(),
            source,
        })?;
        if is_symlink_or_reparse_point(&meta) || !meta.is_file() {
            return Err(DownloadError::UnsafePath { path: file_path });
        }

        let actual = hash_file_sha256(&file_path)?;
        if actual != expected {
            return Err(DownloadError::ChecksumMismatch {
                file: file_spec.relative_path.to_owned(),
                expected,
                actual,
            });
        }
    }

    Ok(manifest)
}

/// Lists all valid installed profile IDs under `cache_dir`, sorted alphabetically.
pub fn list_installed_profiles(cache_dir: &Path) -> Vec<String> {
    if validate_directory_path(cache_dir).is_err() {
        return Vec::new();
    }

    let Ok(entries) = fs::read_dir(cache_dir) else {
        return Vec::new();
    };

    let mut installed = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() || file_type.is_symlink() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_profile_installed(cache_dir, &name) {
            installed.push(name);
        }
    }
    installed.sort();
    installed
}

/// Safely removes `cache_dir/<profile_id>` after validating that `profile_id` cannot escape
/// `cache_dir` and is not a symlink.
pub fn delete_installed_profile(cache_dir: &Path, profile_id: &str) -> Result<(), DownloadError> {
    validate_directory_path(cache_dir)?;
    validate_profile_id(profile_id)?;

    let target = cache_dir.join(profile_id);
    match fs::symlink_metadata(&target) {
        Ok(meta) => {
            if is_symlink_or_reparse_point(&meta) || !meta.is_dir() {
                return Err(DownloadError::UnsafePath { path: target });
            }
            fs::remove_dir_all(&target).map_err(|source| DownloadError::Io {
                path: target,
                source,
            })?;
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(DownloadError::Io {
            path: target,
            source,
        }),
    }
}

fn stage_and_commit_profile<F>(
    profile: &ModelProfileSpec,
    cache_dir: &Path,
    mut stage_file: F,
) -> Result<InstalledModelManifest, DownloadError>
where
    F: FnMut(usize, &ModelFileSpec, &Path) -> Result<(String, u64), DownloadError>,
{
    validate_profile_and_cache(profile, cache_dir)?;
    ensure_cache_marker(cache_dir)?;
    let profile_dir = ensure_profile_dir(cache_dir, profile.id)?;

    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(profile.files.len());
    let mut artifacts: Vec<ModelArtifactSpec> = Vec::with_capacity(profile.files.len());

    for (file_index, file_spec) in profile.files.iter().enumerate() {
        let final_path = profile_dir.join(file_spec.relative_path);
        let part_path = unique_part_path_for(&final_path);
        staged.push((part_path.clone(), final_path));

        match stage_file(file_index, file_spec, &part_path) {
            Ok((sha256, size_bytes)) => {
                artifacts.push(ModelArtifactSpec {
                    relative_path: file_spec.relative_path.to_owned(),
                    sha256,
                    size_bytes,
                });
            }
            Err(err) => {
                cleanup_part_files(&staged);
                return Err(err);
            }
        }
    }

    commit_staged_profile(profile, &profile_dir, &staged, artifacts)
}

fn max_bytes_for_spec(spec: &ModelFileSpec) -> u64 {
    if spec.size_bytes > 0 {
        spec.size_bytes
    } else {
        DEFAULT_MAX_DOWNLOAD_BYTES
    }
}

pub(crate) fn validate_expected_sha256(
    file_label: &str,
    expected_sha256: &str,
) -> Result<String, DownloadError> {
    let trimmed = expected_sha256.trim();
    if trimmed.is_empty() {
        return Err(DownloadError::MissingExpectedChecksum {
            file: file_label.to_owned(),
        });
    }
    let normalized = trimmed.to_ascii_lowercase();
    if !is_valid_sha256_hex(&normalized) {
        return Err(DownloadError::MissingExpectedChecksum {
            file: file_label.to_owned(),
        });
    }
    Ok(normalized)
}

pub(crate) fn starts_with_https(url: &str) -> bool {
    url.get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

fn is_loopback_http_url(url: &str) -> bool {
    url.starts_with("http://127.0.0.1:")
        || url.starts_with("http://localhost:")
        || url.starts_with("http://[::1]:")
}

/// Returns `true` for the redirect statuses whose `Location` is followed.
pub(crate) const fn is_followed_redirect(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

pub(crate) fn resolve_redirect_url(current_url: &str, location: &str) -> Option<String> {
    let trimmed = location.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return None;
    }

    let loc = trimmed.split('#').next().unwrap_or(trimmed);
    if loc.is_empty() {
        return None;
    }

    // Preserve any explicit URI scheme (e.g. `https://...`, `http://...`, `file:...`) so
    // `validate_download_url` enforces HTTPS-only on the next hop.
    let first_delim = loc.find(['/', '?', '#']).unwrap_or(loc.len());
    if let Some(colon_idx) = loc[..first_delim].find(':') {
        let scheme = &loc[..colon_idx];
        if !scheme.is_empty()
            && scheme
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            return Some(loc.to_owned());
        }
    }

    let (current_scheme, after_scheme) = current_url.split_once("://")?;
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let origin = format!("{current_scheme}://{}", &after_scheme[..authority_end]);

    if loc.starts_with("//") {
        return Some(format!("{current_scheme}:{loc}"));
    }
    if loc.starts_with('/') {
        return Some(format!("{origin}{loc}"));
    }
    if loc.starts_with('?') {
        let base_no_query = current_url.split(['?', '#']).next().unwrap_or(current_url);
        return Some(format!("{base_no_query}{loc}"));
    }

    let current_path = after_scheme[authority_end..]
        .split(['?', '#'])
        .next()
        .unwrap_or("");
    let base_dir = match current_path.rfind('/') {
        Some(idx) => &current_path[..=idx],
        None => "/",
    };

    let (rel_path, rel_query) = match loc.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (loc, None),
    };
    let merged = normalize_url_path(&format!("{base_dir}{rel_path}"));
    match rel_query {
        Some(q) => Some(format!("{origin}{merged}?{q}")),
        None => Some(format!("{origin}{merged}")),
    }
}

fn normalize_url_path(path: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    let trailing_slash = path.ends_with('/') && path.len() > 1;
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let _ = stack.pop();
            }
            other => stack.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Returns `true` when `meta` describes a symlink or (on Windows) an NTFS reparse point /
/// junction (`FILE_ATTRIBUTE_REPARSE_POINT`, `0x0400`), preventing unprivileged `mklink /J`
/// redirection bypasses.
pub(crate) fn is_symlink_or_reparse_point(meta: &fs::Metadata) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

pub(crate) fn is_regular_non_symlink_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.is_file() && !is_symlink_or_reparse_point(&meta))
}

pub(crate) fn is_regular_non_symlink_dir(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.is_dir() && !is_symlink_or_reparse_point(&meta))
}

fn hash_file_sha256(path: &Path) -> Result<String, DownloadError> {
    let mut file = File::open(path).map_err(|source| DownloadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; STREAM_BUFFER_BYTES];
    loop {
        let n = file.read(&mut buf).map_err(|source| DownloadError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_hex_lower(&hasher.finalize()))
}

fn validate_profile_and_cache(
    profile: &ModelProfileSpec,
    cache_dir: &Path,
) -> Result<(), DownloadError> {
    validate_directory_path(cache_dir)?;
    validate_profile_id(profile.id)?;
    if profile.files.is_empty() {
        return Err(DownloadError::Manifest(CatalogError::InvalidManifest {
            reason: format!("profile '{}' declares no files", profile.id),
        }));
    }
    for file_spec in profile.files {
        validate_relative_filename(file_spec.relative_path)?;
        let _ = validate_expected_sha256(file_spec.relative_path, file_spec.sha256)?;
    }
    Ok(())
}

pub(crate) fn validate_relative_filename(name: &str) -> Result<(), DownloadError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
        || name.contains("..")
        || is_windows_reserved_name(name)
    {
        return Err(DownloadError::InvalidRelativePath {
            path: name.to_owned(),
        });
    }

    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(DownloadError::InvalidRelativePath {
            path: name.to_owned(),
        }),
    }
}

fn validate_profile_id(profile_id: &str) -> Result<(), DownloadError> {
    if profile_id.is_empty()
        || profile_id == "."
        || profile_id == ".."
        || profile_id.starts_with('.')
        || profile_id.ends_with('.')
        || profile_id.contains("..")
        || is_windows_reserved_name(profile_id)
        || !profile_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(DownloadError::UnsafePath {
            path: PathBuf::from(profile_id),
        });
    }

    let mut components = Path::new(profile_id).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(DownloadError::UnsafePath {
            path: PathBuf::from(profile_id),
        }),
    }
}

fn validate_directory_path(dir: &Path) -> Result<(), DownloadError> {
    if dir.as_os_str().is_empty() || is_unc_or_device_path(dir) {
        return Err(DownloadError::UnsafePath {
            path: dir.to_path_buf(),
        });
    }
    if dir
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(DownloadError::UnsafePath {
            path: dir.to_path_buf(),
        });
    }
    Ok(())
}

fn is_unc_or_device_path(path: &Path) -> bool {
    let has_disallowed_prefix = path.components().any(|component| {
        matches!(
            component,
            Component::Prefix(prefix)
                if matches!(
                    prefix.kind(),
                    Prefix::UNC(_, _)
                        | Prefix::VerbatimUNC(_, _)
                        | Prefix::DeviceNS(_)
                        | Prefix::Verbatim(_)
                )
        )
    });
    if has_disallowed_prefix {
        return true;
    }

    path.to_str()
        .is_some_and(|raw| raw.starts_with(r"\\") || raw.starts_with("//"))
}

fn ensure_cache_marker(cache_dir: &Path) -> Result<(), DownloadError> {
    fs::create_dir_all(cache_dir).map_err(|source| DownloadError::Io {
        path: cache_dir.to_path_buf(),
        source,
    })?;

    let marker_path = cache_dir.join(CACHE_MARKER_FILE);
    match fs::symlink_metadata(&marker_path) {
        Ok(meta) if meta.is_file() && !is_symlink_or_reparse_point(&meta) => Ok(()),
        Ok(_) => Err(DownloadError::UnsafePath { path: marker_path }),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&marker_path)
            {
                Ok(mut file) => file
                    .write_all(b"cache_version = 1\n")
                    .and_then(|()| file.sync_all())
                    .map_err(|source| DownloadError::Io {
                        path: marker_path,
                        source,
                    }),
                Err(create_err) if create_err.kind() == std::io::ErrorKind::AlreadyExists => {
                    if is_regular_non_symlink_file(&marker_path) {
                        Ok(())
                    } else {
                        Err(DownloadError::UnsafePath { path: marker_path })
                    }
                }
                Err(source) => Err(DownloadError::Io {
                    path: marker_path,
                    source,
                }),
            }
        }
        Err(source) => Err(DownloadError::Io {
            path: marker_path,
            source,
        }),
    }
}

fn ensure_profile_dir(cache_dir: &Path, profile_id: &str) -> Result<PathBuf, DownloadError> {
    let profile_dir = cache_dir.join(profile_id);
    if let Ok(meta) = fs::symlink_metadata(&profile_dir)
        && (is_symlink_or_reparse_point(&meta) || !meta.is_dir())
    {
        return Err(DownloadError::UnsafePath { path: profile_dir });
    }
    fs::create_dir_all(&profile_dir).map_err(|source| DownloadError::Io {
        path: profile_dir.clone(),
        source,
    })?;
    Ok(profile_dir)
}

fn unique_part_path_for(final_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = PART_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut os = final_path.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}.part"));
    PathBuf::from(os)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_reader_to_part<E>(
    reader: &mut dyn Read,
    dest_part: &Path,
    file_label: &str,
    expected_sha256_lower: &str,
    total_bytes: Option<u64>,
    max_bytes: u64,
    cancel: Option<&AtomicBool>,
    mut on_chunk: Option<&mut dyn FnMut(u64, Option<u64>)>,
    mut map_read_err: E,
) -> Result<(String, u64), DownloadError>
where
    E: FnMut(std::io::Error) -> DownloadError,
{
    if let Some(declared) = total_bytes
        && declared > max_bytes
    {
        return Err(DownloadError::FileTooLarge {
            file: file_label.to_owned(),
            max_bytes,
            actual_bytes: declared,
        });
    }

    let mut part_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest_part)
        .map_err(|source| DownloadError::Io {
            path: dest_part.to_path_buf(),
            source,
        })?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; STREAM_BUFFER_BYTES];
    let mut bytes_written: u64 = 0;

    let copy_result: Result<(), DownloadError> = (|| {
        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(DownloadError::Cancelled);
            }

            let read_len = reader.read(&mut buf).map_err(&mut map_read_err)?;
            if read_len == 0 {
                break;
            }

            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(DownloadError::Cancelled);
            }

            let next_written = bytes_written.saturating_add(read_len as u64);
            if next_written > max_bytes {
                return Err(DownloadError::FileTooLarge {
                    file: file_label.to_owned(),
                    max_bytes,
                    actual_bytes: next_written,
                });
            }

            let chunk = &buf[..read_len];
            part_file
                .write_all(chunk)
                .map_err(|source| DownloadError::Io {
                    path: dest_part.to_path_buf(),
                    source,
                })?;
            hasher.update(chunk);
            bytes_written = next_written;

            if let Some(cb) = on_chunk.as_deref_mut() {
                cb(bytes_written, total_bytes);
            }
        }

        part_file.sync_all().map_err(|source| DownloadError::Io {
            path: dest_part.to_path_buf(),
            source,
        })
    })();

    drop(part_file);

    if let Err(err) = copy_result {
        let _ = fs::remove_file(dest_part);
        return Err(err);
    }

    let actual_sha256 = encode_hex_lower(&hasher.finalize());
    if actual_sha256 != expected_sha256_lower {
        let _ = fs::remove_file(dest_part);
        return Err(DownloadError::ChecksumMismatch {
            file: file_label.to_owned(),
            expected: expected_sha256_lower.to_owned(),
            actual: actual_sha256,
        });
    }

    Ok((actual_sha256, bytes_written))
}

fn commit_staged_profile(
    profile: &ModelProfileSpec,
    profile_dir: &Path,
    staged: &[(PathBuf, PathBuf)],
    artifacts: Vec<ModelArtifactSpec>,
) -> Result<InstalledModelManifest, DownloadError> {
    let manifest = InstalledModelManifest {
        profile_id: profile.id.to_owned(),
        hf_revision: profile.hf_revision.to_owned(),
        files: artifacts,
    };
    if let Err(err) = manifest.validate_against_profile(profile) {
        cleanup_part_files(staged);
        return Err(DownloadError::Manifest(err));
    }

    for (_, final_path) in staged {
        if let Ok(meta) = fs::symlink_metadata(final_path)
            && is_symlink_or_reparse_point(&meta)
        {
            cleanup_part_files(staged);
            return Err(DownloadError::UnsafePath {
                path: final_path.clone(),
            });
        }
    }

    for (part_path, final_path) in staged {
        if let Err(source) = fs::rename(part_path, final_path) {
            cleanup_part_files(staged);
            return Err(DownloadError::Io {
                path: final_path.clone(),
                source,
            });
        }
    }

    let manifest_path = profile_dir.join(MANIFEST_FILE_NAME);
    manifest.save_to_file(&manifest_path)?;
    Ok(manifest)
}

fn cleanup_part_files(staged: &[(PathBuf, PathBuf)]) {
    for (part_path, _) in staged {
        if fs::symlink_metadata(part_path).is_ok()
            && let Err(err) = fs::remove_file(part_path)
        {
            warn!(path = %part_path.display(), error = %err, "failed to delete .part file");
        }
    }
}

pub(crate) fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

pub(crate) fn classify_ureq_error(err: ureq::Error, proxy_redacted: Option<&str>) -> DownloadError {
    let via = proxy_redacted.map_or_else(String::new, |proxy| format!(" via proxy {proxy}"));

    match err {
        ureq::Error::Rustls(rustls_err) => format_rustls_error(&rustls_err, &via),
        ureq::Error::Tls(reason) => DownloadError::Tls {
            message: format!(
                "TLS handshake failed{via} (check VPN, proxy, or Windows certificate trust settings; {}).",
                redact_proxy_credentials(reason)
            ),
        },
        ureq::Error::Pem(pem_err) => DownloadError::Tls {
            message: format!(
                "TLS certificate parsing failed{via} (check Windows certificate trust settings; {}).",
                redact_proxy_credentials(&format!("{pem_err:?}"))
            ),
        },
        ureq::Error::TlsRequired => DownloadError::Tls {
            message: format!(
                "TLS encryption was required{via} but the transport was not secured."
            ),
        },
        ureq::Error::InvalidProxyUrl => DownloadError::Proxy {
            message: "Invalid proxy URL configuration (check HTTPS_PROXY/ALL_PROXY or Windows system proxy settings)."
                .to_owned(),
        },
        ureq::Error::ConnectProxyFailed(reason) => {
            let safe_reason = redact_proxy_credentials(&reason);
            if safe_reason.contains("407") {
                DownloadError::Proxy {
                    message: format!(
                        "Proxy authentication required (HTTP 407){via}. Check your Windows or environment proxy credentials ({safe_reason})."
                    ),
                }
            } else {
                DownloadError::Proxy {
                    message: format!(
                        "Failed to establish proxy tunnel{via} (check VPN/proxy connectivity and settings; {safe_reason})."
                    ),
                }
            }
        }
        ureq::Error::StatusCode(407) => DownloadError::Proxy {
            message: format!(
                "Proxy authentication required (HTTP 407){via}. Check your Windows or environment proxy credentials."
            ),
        },
        ureq::Error::StatusCode(code) => DownloadError::Http(format!(
            "Server returned HTTP {code}{via} (check model URL or network/proxy access)."
        )),
        ureq::Error::RequireHttpsOnly(_) => {
            DownloadError::Http("Only HTTPS URLs are allowed for model downloads.".to_owned())
        }
        ureq::Error::Io(io_err) => {
            if let Some(rustls_err) = find_nested_rustls_error(&io_err) {
                return format_rustls_error(rustls_err, &via);
            }
            let safe_detail = redact_proxy_credentials(&io_err.to_string());
            if proxy_redacted.is_some() {
                DownloadError::Proxy {
                    message: format!(
                        "Could not connect{via} (check VPN/proxy connectivity and settings; {safe_detail})."
                    ),
                }
            } else {
                DownloadError::Http(format!(
                    "Network I/O failed (check internet, VPN, or proxy settings; {safe_detail})."
                ))
            }
        }
        ureq::Error::Timeout(timeout) => {
            if proxy_redacted.is_some() {
                DownloadError::Proxy {
                    message: format!(
                        "Connection timed out{via} (check VPN/proxy connectivity and settings; {timeout})."
                    ),
                }
            } else {
                DownloadError::Http(format!(
                    "Connection timed out (check internet, VPN, or proxy settings; {timeout})."
                ))
            }
        }
        ureq::Error::HostNotFound => {
            if let Some(proxy) = proxy_redacted {
                DownloadError::Proxy {
                    message: format!(
                        "Host could not be resolved via proxy {proxy} (check DNS or proxy settings; use socks5h:// for remote DNS resolution)."
                    ),
                }
            } else {
                DownloadError::Http(
                    "Download host could not be resolved (check DNS, VPN, or proxy settings)."
                        .to_owned(),
                )
            }
        }
        ureq::Error::ConnectionFailed => {
            if proxy_redacted.is_some() {
                DownloadError::Proxy {
                    message: format!(
                        "Could not connect{via} (check VPN/proxy connectivity and settings)."
                    ),
                }
            } else {
                DownloadError::Http(
                    "Could not establish connection (check internet, VPN, or proxy settings)."
                        .to_owned(),
                )
            }
        }
        other => DownloadError::Http(format!(
            "{}{via}.",
            redact_proxy_credentials(&other.to_string())
        )),
    }
}

fn format_rustls_error(err: &rustls::Error, via: &str) -> DownloadError {
    let safe_detail = redact_proxy_credentials(&err.to_string());
    match err {
        rustls::Error::InvalidCertificate(_) => DownloadError::Tls {
            message: format!(
                "TLS certificate verification failed against the Windows certificate store{via} (check corporate root CA trust or VPN/proxy settings; {safe_detail})."
            ),
        },
        _ => DownloadError::Tls {
            message: format!(
                "TLS handshake failed{via} (check VPN, proxy, or corporate firewall settings; {safe_detail})."
            ),
        },
    }
}

pub(crate) fn find_nested_rustls_error(io_err: &std::io::Error) -> Option<&rustls::Error> {
    let mut current: Option<&(dyn std::error::Error + 'static)> = io_err
        .get_ref()
        .map(|inner| inner as &(dyn std::error::Error + 'static));
    while let Some(err) = current {
        if let Some(rustls_err) = err.downcast_ref::<rustls::Error>() {
            return Some(rustls_err);
        }
        current = err.source();
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::thread;

    use audex_core::catalog::{ExecutionProvider, ModelFileSpec, ModelKind, SpeedMode};
    use audex_core::config::ModelTier;

    use super::*;

    fn sha256_hex(data: &[u8]) -> String {
        encode_hex_lower(&Sha256::digest(data))
    }

    fn spawn_mock_http_server(
        routes: HashMap<String, Vec<u8>>,
        chunk_delay: Option<Duration>,
        chunk_size: usize,
        expected_requests: usize,
        omit_content_length: bool,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let routes = Arc::new(routes);

        let handle = thread::spawn(move || {
            for _ in 0..expected_requests {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

                let mut request_line = String::new();
                {
                    let mut reader = BufReader::new(&stream);
                    if reader.read_line(&mut request_line).is_err() {
                        continue;
                    }
                    loop {
                        let mut line = String::new();
                        match reader.read_line(&mut line) {
                            Ok(0) | Err(_) => break,
                            Ok(_) if line == "\r\n" || line == "\n" => break,
                            Ok(_) => {}
                        }
                    }
                }

                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();

                if let Some(body) = routes.get(&path) {
                    let header = if omit_content_length {
                        "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_owned()
                    } else {
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                    };
                    if stream.write_all(header.as_bytes()).is_err() {
                        continue;
                    }
                    for chunk in body.chunks(chunk_size.max(1)) {
                        if stream.write_all(chunk).is_err() {
                            break;
                        }
                        let _ = stream.flush();
                        if let Some(delay) = chunk_delay {
                            thread::sleep(delay);
                        }
                    }
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });

        (format!("http://{addr}"), handle)
    }

    fn test_profile(files: &'static [ModelFileSpec]) -> ModelProfileSpec {
        ModelProfileSpec {
            id: "sense-voice-cjk-en",
            display_name: "Test Profile",
            kind: ModelKind::Asr,
            tier: Some(ModelTier::UltraLight),
            vram_label: "Ultra-light",
            speed_mode: SpeedMode::Chunked,
            speed_label: "Chunked",
            languages: "EN",
            disk_size_mb: 1.0,
            hf_repo: "test/repo",
            hf_revision: "rev-test-1",
            license: "MIT",
            attribution_note: None,
            default_ep: ExecutionProvider::Cpu,
            files,
        }
    }

    fn assert_no_part_files(dir: &Path) {
        if !dir.exists() {
            return;
        }
        for entry in fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            assert_ne!(
                path.extension().and_then(|e| e.to_str()),
                Some("part"),
                "leftover .part file found: {}",
                path.display()
            );
        }
    }

    #[test]
    fn downloader_constructs_without_network_io() {
        let client = ModelDownloader::default();
        assert_eq!(client.connect_timeout(), DEFAULT_CONNECT_TIMEOUT);
        assert!(client.agent.config().proxy().is_none());
    }

    #[test]
    fn ureq_accepts_all_normalized_proxy_protocols() {
        for raw in [
            "http://127.0.0.1:7890",
            "https://secure.corp:8443",
            "socks4://127.0.0.1:1080",
            "socks4a://127.0.0.1:1080",
            "socks5://127.0.0.1:1080",
            "socks5h://127.0.0.1:1080",
            "http://[::1]:7890",
        ] {
            Proxy::new(raw).unwrap_or_else(|err| panic!("ureq rejected '{raw}': {err}"));
        }
    }

    #[test]
    fn production_downloader_enforces_https_only() {
        let payload = b"plain-http-payload".to_vec();
        let sha = sha256_hex(&payload);
        let mut routes = HashMap::new();
        routes.insert("/file.bin".to_owned(), payload);
        let (base_url, _server) = spawn_mock_http_server(routes, None, 1024, 0, false);

        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("file.bin.part");
        let cancel = AtomicBool::new(false);
        let prod_downloader = ModelDownloader::new_https_no_proxy_for_tests(Duration::from_secs(2));

        let err = prod_downloader
            .download_file(
                &format!("{base_url}/file.bin"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("production downloader must reject plain HTTP URLs");
        assert!(matches!(err, DownloadError::Http(_)));
        assert!(!dest.exists());
    }

    #[test]
    fn fails_closed_on_empty_expected_sha256_for_download_and_offline_import() {
        let payload = b"unpinned-model-bytes".to_vec();
        let files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "model.int8.onnx",
            download_path: "model.int8.onnx",
            sha256: "",
            size_bytes: payload.len() as u64,
        }]));
        let profile = test_profile(files);

        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");
        let source_dir = temp.path().join("offline-src");
        fs::create_dir_all(&source_dir).expect("create src");
        fs::write(source_dir.join("model.int8.onnx"), &payload).expect("write src");

        let offline_err = import_offline_profile(&profile, &source_dir, &cache_dir)
            .expect_err("offline import must reject empty sha256");
        assert!(matches!(
            offline_err,
            DownloadError::MissingExpectedChecksum { ref file } if file == "model.int8.onnx"
        ));

        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(2));
        let cancel = AtomicBool::new(false);
        let dl_err = downloader
            .download_profile_from_base_url(
                &profile,
                Some("http://127.0.0.1:1"),
                &cache_dir,
                &cancel,
                &mut |_| {},
            )
            .expect_err("download_profile must reject empty sha256 before network");
        assert!(matches!(
            dl_err,
            DownloadError::MissingExpectedChecksum { ref file } if file == "model.int8.onnx"
        ));

        let direct_err = downloader
            .download_file(
                "http://127.0.0.1:1/file.onnx",
                &temp.path().join("direct.part"),
                "   ",
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("download_file must reject blank sha256");
        assert!(matches!(
            direct_err,
            DownloadError::MissingExpectedChecksum { .. }
        ));
    }

    #[test]
    fn downloads_multi_file_profile_with_progress_sha256_manifest_and_marker() {
        let tokens_bytes = b"0 <blank>\n1 hello\n2 world\n".to_vec();
        let model_bytes: Vec<u8> = (0_u32..100_000).map(|i| (i % 251) as u8).collect();
        let tokens_sha: &'static str = Box::leak(sha256_hex(&tokens_bytes).into_boxed_str());
        let model_sha: &'static str = Box::leak(sha256_hex(&model_bytes).into_boxed_str());

        let files: &'static [ModelFileSpec] = Box::leak(Box::new([
            ModelFileSpec {
                relative_path: "tokens.txt",
                download_path: "tokens.txt",
                sha256: tokens_sha,
                size_bytes: tokens_bytes.len() as u64,
            },
            ModelFileSpec {
                relative_path: "model.int8.onnx",
                download_path: "model.int8.onnx",
                sha256: model_sha,
                size_bytes: model_bytes.len() as u64,
            },
        ]));
        let profile = test_profile(files);

        let mut routes = HashMap::new();
        routes.insert("/tokens.txt".to_owned(), tokens_bytes.clone());
        routes.insert("/model.int8.onnx".to_owned(), model_bytes.clone());

        let (base_url, server) = spawn_mock_http_server(routes, None, 16 * 1024, 2, false);
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");

        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
        let cancel = AtomicBool::new(false);
        let mut progress_events = Vec::new();

        let manifest = downloader
            .download_profile_from_base_url(
                &profile,
                Some(&base_url),
                &cache_dir,
                &cancel,
                &mut |p| progress_events.push(p),
            )
            .expect("download should succeed");

        server.join().expect("server thread");

        assert_eq!(manifest.profile_id, profile.id);
        assert_eq!(manifest.hf_revision, "rev-test-1");
        assert_eq!(manifest.files.len(), 2);
        assert_eq!(manifest.files[0].sha256, tokens_sha);
        assert_eq!(manifest.files[1].sha256, model_sha);

        assert!(progress_events.iter().any(|p| {
            p.file_name == "tokens.txt"
                && p.file_index == 0
                && p.file_count == 2
                && p.bytes_downloaded == tokens_bytes.len() as u64
                && p.total_bytes == Some(tokens_bytes.len() as u64)
        }));
        assert!(progress_events.iter().any(|p| {
            p.file_name == "model.int8.onnx"
                && p.file_index == 1
                && p.file_count == 2
                && p.bytes_downloaded == model_bytes.len() as u64
                && p.total_bytes == Some(model_bytes.len() as u64)
        }));

        assert!(cache_dir.join(CACHE_MARKER_FILE).is_file());
        let profile_dir = cache_dir.join(profile.id);
        assert!(profile_dir.join(MANIFEST_FILE_NAME).is_file());
        assert_eq!(
            fs::read(profile_dir.join("tokens.txt")).expect("read tokens"),
            tokens_bytes
        );
        assert_eq!(
            fs::read(profile_dir.join("model.int8.onnx")).expect("read model"),
            model_bytes
        );
        assert_no_part_files(&profile_dir);

        assert!(is_profile_spec_installed(&cache_dir, &profile));
        verify_installed_profile(&cache_dir, &profile).expect("verified on-disk sha256");

        // Tampering with an installed file must be caught by verify_installed_profile.
        fs::write(profile_dir.join("tokens.txt"), b"tampered").expect("tamper");
        assert!(matches!(
            verify_installed_profile(&cache_dir, &profile),
            Err(DownloadError::ChecksumMismatch { ref file, .. }) if file == "tokens.txt"
        ));
    }

    #[test]
    fn aborts_and_cleans_up_part_when_response_exceeds_max_bytes() {
        let oversized_payload = vec![0x55_u8; 4_096];
        let fake_sha: &'static str =
            Box::leak(sha256_hex(&oversized_payload[..512]).into_boxed_str());
        let files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "model.int8.onnx",
            download_path: "model.int8.onnx",
            sha256: fake_sha,
            size_bytes: 512,
        }]));
        let profile = test_profile(files);

        for omit_content_length in [false, true] {
            let mut routes = HashMap::new();
            routes.insert("/model.int8.onnx".to_owned(), oversized_payload.clone());
            let (base_url, server) =
                spawn_mock_http_server(routes, None, 256, 1, omit_content_length);

            let temp = tempfile::tempdir().expect("tempdir");
            let cache_dir = temp.path().join("models");
            let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
            let cancel = AtomicBool::new(false);

            let err = downloader
                .download_profile_from_base_url(
                    &profile,
                    Some(&base_url),
                    &cache_dir,
                    &cancel,
                    &mut |_| {},
                )
                .expect_err("oversized stream must abort");
            let _ = server.join();

            assert!(matches!(
                err,
                DownloadError::FileTooLarge {
                    ref file,
                    max_bytes: 512,
                    ..
                } if file == "model.int8.onnx"
            ));
            assert_no_part_files(&cache_dir.join(profile.id));
        }
    }

    #[test]
    fn stream_reader_refuses_preexisting_part_path_with_create_new() {
        let temp = tempfile::tempdir().expect("tempdir");
        let existing_part = temp.path().join("model.part");
        fs::write(&existing_part, b"pre-planted").expect("seed existing part");

        let payload = b"fresh-bytes";
        let sha = sha256_hex(payload);
        let mut cursor = std::io::Cursor::new(payload);
        let err = stream_reader_to_part(
            &mut cursor,
            &existing_part,
            "model.onnx",
            &sha,
            Some(payload.len() as u64),
            1024,
            None,
            None,
            |source| DownloadError::Io {
                path: existing_part.clone(),
                source,
            },
        )
        .expect_err("create_new must reject preexisting .part file");
        assert!(matches!(
            err,
            DownloadError::Io { ref source, .. }
                if source.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(
            fs::read(&existing_part).expect("pre-planted untouched"),
            b"pre-planted"
        );
    }

    #[test]
    fn mid_stream_cancellation_deletes_part_files_and_preserves_existing_install() {
        let large_payload = vec![0xAB_u8; 256 * 1024];
        let sha: &'static str = Box::leak(sha256_hex(&large_payload).into_boxed_str());
        let files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "model.int8.onnx",
            download_path: "model.int8.onnx",
            sha256: sha,
            size_bytes: large_payload.len() as u64,
        }]));
        let profile = test_profile(files);

        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");
        let profile_dir = cache_dir.join(profile.id);
        fs::create_dir_all(&profile_dir).expect("create profile dir");
        let existing_bytes = b"previously-installed-good-model";
        fs::write(profile_dir.join("model.int8.onnx"), existing_bytes).expect("seed existing");

        let mut routes = HashMap::new();
        routes.insert("/model.int8.onnx".to_owned(), large_payload);
        let (base_url, server) =
            spawn_mock_http_server(routes, Some(Duration::from_millis(15)), 8 * 1024, 1, false);

        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
        let cancel = AtomicBool::new(false);
        let mut seen_chunks = 0_usize;

        let err = downloader
            .download_profile_from_base_url(
                &profile,
                Some(&base_url),
                &cache_dir,
                &cancel,
                &mut |_| {
                    seen_chunks += 1;
                    cancel.store(true, Ordering::Release);
                },
            )
            .expect_err("download must abort on cancellation");

        let _ = server.join();

        assert!(matches!(err, DownloadError::Cancelled));
        assert!(seen_chunks >= 1);
        assert_no_part_files(&profile_dir);
        assert_eq!(
            fs::read(profile_dir.join("model.int8.onnx")).expect("existing file preserved"),
            existing_bytes
        );
    }

    #[test]
    fn sha256_mismatch_deletes_part_files_and_leaves_cache_uncorrupted() {
        let bad_payload = b"corrupted-model-bytes".to_vec();
        let wrong_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        let files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "model.int8.onnx",
            download_path: "model.int8.onnx",
            sha256: wrong_sha,
            size_bytes: bad_payload.len() as u64,
        }]));
        let profile = test_profile(files);

        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");
        let profile_dir = cache_dir.join(profile.id);
        fs::create_dir_all(&profile_dir).expect("create profile dir");
        fs::write(profile_dir.join("model.int8.onnx"), b"intact-existing").expect("seed existing");

        let mut routes = HashMap::new();
        routes.insert("/model.int8.onnx".to_owned(), bad_payload.clone());
        let (base_url, server) = spawn_mock_http_server(routes, None, 1024, 1, false);

        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
        let cancel = AtomicBool::new(false);

        let err = downloader
            .download_profile_from_base_url(
                &profile,
                Some(&base_url),
                &cache_dir,
                &cancel,
                &mut |_| {},
            )
            .expect_err("checksum mismatch must fail");

        server.join().expect("server thread");

        assert!(matches!(
            err,
            DownloadError::ChecksumMismatch { ref file, ref expected, ref actual }
                if file == "model.int8.onnx"
                    && expected == wrong_sha
                    && actual == &sha256_hex(&bad_payload)
        ));
        assert_no_part_files(&profile_dir);
        assert_eq!(
            fs::read(profile_dir.join("model.int8.onnx")).expect("existing intact"),
            b"intact-existing"
        );
    }

    #[test]
    fn offline_import_succeeds_and_rejects_missing_or_mismatched_files() {
        let tokens_bytes = b"0 <blank>\n1 ok\n";
        let model_bytes = b"synthetic-offline-onnx-weights";
        let tokens_sha: &'static str = Box::leak(sha256_hex(tokens_bytes).into_boxed_str());
        let model_sha: &'static str = Box::leak(sha256_hex(model_bytes).into_boxed_str());

        let files: &'static [ModelFileSpec] = Box::leak(Box::new([
            ModelFileSpec {
                relative_path: "tokens.txt",
                download_path: "tokens.txt",
                sha256: tokens_sha,
                size_bytes: tokens_bytes.len() as u64,
            },
            ModelFileSpec {
                relative_path: "model.int8.onnx",
                download_path: "model.int8.onnx",
                sha256: model_sha,
                size_bytes: model_bytes.len() as u64,
            },
        ]));
        let profile = test_profile(files);

        let temp = tempfile::tempdir().expect("tempdir");
        let source_dir = temp.path().join("offline-src");
        let cache_dir = temp.path().join("models");
        fs::create_dir_all(&source_dir).expect("create source");

        fs::write(source_dir.join("tokens.txt"), tokens_bytes).expect("write tokens");
        let missing_err = import_offline_profile(&profile, &source_dir, &cache_dir)
            .expect_err("missing offline file must fail");
        assert!(matches!(
            missing_err,
            DownloadError::MissingOfflineFile { ref file, .. } if file == "model.int8.onnx"
        ));
        assert!(!is_profile_spec_installed(&cache_dir, &profile));

        fs::write(source_dir.join("model.int8.onnx"), b"tampered-bytes").expect("write bad model");
        let mismatch_err = import_offline_profile(&profile, &source_dir, &cache_dir)
            .expect_err("checksum mismatch must fail");
        assert!(matches!(
            mismatch_err,
            DownloadError::ChecksumMismatch { ref file, .. } if file == "model.int8.onnx"
        ));
        assert_no_part_files(&cache_dir.join(profile.id));
        assert!(!is_profile_spec_installed(&cache_dir, &profile));

        fs::write(source_dir.join("model.int8.onnx"), model_bytes).expect("write good model");
        let manifest =
            import_offline_profile(&profile, &source_dir, &cache_dir).expect("import succeeds");
        assert_eq!(manifest.profile_id, profile.id);
        assert_eq!(manifest.files.len(), 2);
        assert!(cache_dir.join(CACHE_MARKER_FILE).is_file());
        assert!(is_profile_spec_installed(&cache_dir, &profile));
        // Pinned catalog check must reject synthetic digests that don't match the pinned catalog!
        assert!(!is_profile_installed(&cache_dir, profile.id));
    }

    #[test]
    fn rejects_unsafe_relative_paths_reserved_names_and_profile_ids_and_deletes_safely() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");

        for bad_rel in [
            "../escape.onnx",
            "sub/model.onnx",
            "sub\\model.onnx",
            "C:\\abs.onnx",
            "CON",
            "NUL.onnx",
            "com1.txt",
        ] {
            assert!(matches!(
                validate_relative_filename(bad_rel),
                Err(DownloadError::InvalidRelativePath { .. })
            ));
        }

        for bad_id in [
            "../escape",
            "..\\escape",
            "a/b",
            "a\\b",
            ".",
            "..",
            "",
            ".hidden",
            "CON",
            "LPT1",
            "nul.profile",
        ] {
            assert!(matches!(
                delete_installed_profile(&cache_dir, bad_id),
                Err(DownloadError::UnsafePath { .. })
            ));
            assert!(!is_profile_installed(&cache_dir, bad_id));
        }

        let source_dir = temp.path().join("src");
        fs::create_dir_all(&source_dir).expect("create src");
        let vad_bytes = b"vad-bytes";
        fs::write(source_dir.join("silero_vad_16k_op15.onnx"), vad_bytes).expect("write vad");
        let pinned_vad = find_profile("silero-vad-v6.3").expect("vad profile");
        assert!(matches!(
            import_offline_profile(pinned_vad, &source_dir, &cache_dir),
            Err(DownloadError::ChecksumMismatch { .. })
        ));

        let vad_sha: &'static str = Box::leak(sha256_hex(vad_bytes).into_boxed_str());
        let vad_files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "silero_vad_16k_op15.onnx",
            download_path: "silero_vad_16k_op15.onnx",
            sha256: vad_sha,
            size_bytes: vad_bytes.len() as u64,
        }]));
        let vad_profile = ModelProfileSpec {
            files: vad_files,
            ..*pinned_vad
        };
        import_offline_profile(&vad_profile, &source_dir, &cache_dir).expect("import vad");
        assert!(is_profile_spec_installed(&cache_dir, &vad_profile));

        delete_installed_profile(&cache_dir, "silero-vad-v6.3").expect("delete vad");
        assert!(!is_profile_spec_installed(&cache_dir, &vad_profile));
        assert_eq!(list_installed_profiles(&cache_dir), Vec::<String>::new());
        assert!(cache_dir.join(CACHE_MARKER_FILE).is_file());
    }

    #[test]
    fn tls_handshake_failure_emits_clear_tls_and_proxy_diagnostic() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                // Drain the incoming TLS ClientHello first so Windows does not RST the socket.
                let mut client_hello = [0_u8; 512];
                let _ = stream.read(&mut client_hello);
                // Respond with plain HTTP bytes to trigger a deterministic rustls handshake error.
                let _ = stream.write_all(
                    b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
                let _ = stream.read(&mut client_hello);
            }
        });

        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("model.onnx.part");
        let sha = sha256_hex(b"expected");
        let cancel = AtomicBool::new(false);
        let downloader = ModelDownloader::new_https_no_proxy_for_tests(Duration::from_secs(2));

        let err = downloader
            .download_file(
                &format!("https://{addr}/model.onnx"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("plain-HTTP response on HTTPS socket must fail TLS handshake");
        let _ = server.join();

        let msg = err.to_string();
        let lower = msg.to_ascii_lowercase();
        assert!(
            lower.contains("tls") || lower.contains("certificate"),
            "expected clear TLS/certificate diagnostic, got: {msg}"
        );
        assert!(
            lower.contains("proxy") || lower.contains("vpn"),
            "expected actionable VPN/proxy diagnostic hint, got: {msg}"
        );
        assert!(!dest.exists());
    }

    fn drain_http_headers(stream: &std::net::TcpStream) -> String {
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        if reader.read_line(&mut request_line).is_err() {
            return request_line;
        }
        let mut line = String::new();
        while let Ok(n) = reader.read_line(&mut line) {
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            line.clear();
        }
        request_line
    }

    fn spawn_single_response_server(
        response: Vec<u8>,
        abrupt_shutdown: bool,
    ) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                let _ = drain_http_headers(&stream);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
                if abrupt_shutdown {
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                }
            }
        });
        (addr, server)
    }

    #[test]
    fn proxy_authentication_required_status_emits_proxy_diagnostic() {
        let (addr, server) = spawn_single_response_server(
            b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_vec(),
            false,
        );

        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("model.onnx.part");
        let sha = sha256_hex(b"expected");
        let cancel = AtomicBool::new(false);
        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(2));

        let err = downloader
            .download_file(
                &format!("http://{addr}/model.onnx"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("HTTP 407 must fail");
        let _ = server.join();

        let msg = err.to_string();
        let lower = msg.to_ascii_lowercase();
        assert!(
            lower.contains("proxy") && lower.contains("407") && lower.contains("authentication"),
            "expected clear HTTP 407 proxy authentication diagnostic, got: {msg}"
        );
        assert!(!dest.exists());
    }

    fn spawn_mock_connect_proxy() -> (std::net::SocketAddr, thread::JoinHandle<(String, bool)>) {
        let proxy_listener = TcpListener::bind("127.0.0.1:0").expect("bind proxy");
        let proxy_addr = proxy_listener.local_addr().expect("proxy addr");
        let proxy_server = thread::spawn(move || -> (String, bool) {
            let (mut client, _) = proxy_listener.accept().expect("accept client");
            let _ = client.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = client.set_write_timeout(Some(Duration::from_secs(5)));

            let mut connect_line = String::new();
            let mut saw_proxy_auth = false;
            {
                let mut reader = BufReader::new(&client);
                reader.read_line(&mut connect_line).expect("connect line");
                loop {
                    let mut header = String::new();
                    let n = reader.read_line(&mut header).expect("header line");
                    if n == 0 || header == "\r\n" || header == "\n" {
                        break;
                    }
                    if header
                        .to_ascii_lowercase()
                        .starts_with("proxy-authorization: basic ")
                    {
                        saw_proxy_auth = true;
                    }
                }
            }

            let target = connect_line
                .split_whitespace()
                .nth(1)
                .expect("CONNECT target")
                .to_owned();
            let dial_target = target
                .strip_prefix("localhost:")
                .map_or_else(|| target.clone(), |port| format!("127.0.0.1:{port}"));
            let mut upstream = std::net::TcpStream::connect(&dial_target).expect("connect origin");
            let _ = upstream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = upstream.set_write_timeout(Some(Duration::from_secs(5)));

            client
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .expect("write 200");
            client.flush().expect("flush 200");

            let mut client_to_up = client.try_clone().expect("clone client");
            let mut up_to_client = upstream.try_clone().expect("clone upstream");
            let pump_c2u = thread::spawn(move || {
                let _ = std::io::copy(&mut client_to_up, &mut upstream);
                let _ = upstream.shutdown(std::net::Shutdown::Write);
            });
            let _ = std::io::copy(&mut up_to_client, &mut client);
            let _ = client.shutdown(std::net::Shutdown::Write);
            let _ = pump_c2u.join();

            (connect_line, saw_proxy_auth)
        });
        (proxy_addr, proxy_server)
    }

    #[test]
    fn downloads_file_through_loopback_http_connect_proxy_and_verifies_sha256() {
        let payload = b"model-weights-routed-through-connect-proxy".to_vec();
        let sha = sha256_hex(&payload);
        let mut routes = HashMap::new();
        routes.insert("/model.onnx".to_owned(), payload.clone());
        let (origin_base_url, origin_server) = spawn_mock_http_server(routes, None, 1024, 1, false);
        let (proxy_addr, proxy_server) = spawn_mock_connect_proxy();

        let env = EnvProxyConfig {
            http: Some(format!("http://alice:s3cr3t@{proxy_addr}")),
            ..EnvProxyConfig::default()
        };
        let downloader =
            ModelDownloader::new_for_loopback_proxy_tests(Duration::from_secs(5), env, None);
        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("model.onnx.part");
        let cancel = AtomicBool::new(false);

        let (actual_sha, bytes) = downloader
            .download_file(
                &format!("{origin_base_url}/model.onnx"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect("download through loopback CONNECT proxy must succeed");

        let (connect_line, saw_proxy_auth) = proxy_server.join().expect("proxy thread");
        origin_server.join().expect("origin thread");

        assert!(connect_line.starts_with("CONNECT 127.0.0.1:"));
        assert!(saw_proxy_auth, "proxy must receive Proxy-Authorization");
        assert_eq!(actual_sha, sha);
        assert_eq!(bytes, payload.len() as u64);
        assert_eq!(fs::read(&dest).expect("read downloaded file"), payload);
        // Debug representation of downloader with cached proxy agents must never leak credentials.
        let dbg = format!("{downloader:?}");
        assert!(!dbg.contains("alice"));
        assert!(!dbg.contains("s3cr3t"));
    }

    #[test]
    fn redirects_re_resolve_proxy_per_hop_and_reject_https_downgrade() {
        let payload = b"redirected-model-weights-payload".to_vec();
        let sha = sha256_hex(&payload);
        let mut routes = HashMap::new();
        routes.insert("/final/model.onnx".to_owned(), payload.clone());
        let (final_base_url, final_server) = spawn_mock_http_server(routes, None, 1024, 1, false);
        let final_port = final_base_url
            .rsplit_once(':')
            .expect("origin port")
            .1
            .to_owned();
        let (proxy_addr, proxy_server) = spawn_mock_connect_proxy();

        // Spawn a redirector on 127.0.0.1 that bounces `/start` -> relative `/hop2` ->
        // cross-host `http://localhost:<final_port>/final/model.onnx`.
        let redir_listener = TcpListener::bind("127.0.0.1:0").expect("bind redirector");
        let redir_addr = redir_listener.local_addr().expect("redir addr");
        let redir_final_port = final_port.clone();
        let redir_server = thread::spawn(move || {
            for expected_hop in 0..2 {
                let Ok((mut stream, _)) = redir_listener.accept() else {
                    break;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let _ = drain_http_headers(&stream);
                let location = if expected_hop == 0 {
                    "/hop2".to_owned()
                } else {
                    format!("http://localhost:{redir_final_port}/final/model.onnx")
                };
                let resp = format!(
                    "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
            }
        });

        // Bypass `127.0.0.1` (hops 0 and 1 go direct) while routing `localhost` (hop 2) through
        // the CONNECT proxy to prove proxy/bypass re-resolution happens on every redirect hop.
        let env = EnvProxyConfig {
            http: Some(format!("http://bob:p,a's)s@{proxy_addr}")),
            bypass: Some("127.0.0.1".to_owned()),
            ..EnvProxyConfig::default()
        };
        let downloader =
            ModelDownloader::new_for_loopback_proxy_tests(Duration::from_secs(5), env, None);
        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("redirected.onnx.part");
        let cancel = AtomicBool::new(false);

        let (actual_sha, bytes) = downloader
            .download_file(
                &format!("http://{redir_addr}/start"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect("multi-hop redirect with per-hop proxy resolution must succeed");

        let (connect_line, saw_proxy_auth) = proxy_server.join().expect("proxy thread");
        redir_server.join().expect("redirector thread");
        final_server.join().expect("final origin thread");

        assert!(
            connect_line.starts_with(&format!("CONNECT localhost:{final_port}")),
            "expected CONNECT to localhost:{final_port}, got: {connect_line}"
        );
        assert!(saw_proxy_auth);
        assert_eq!(actual_sha, sha);
        assert_eq!(bytes, payload.len() as u64);

        // Verify relative/absolute redirect resolution and HTTPS downgrade rejection in production.
        assert_eq!(
            resolve_redirect_url(
                "https://huggingface.co/org/repo/resolve/main/model.onnx",
                "../v2/model.onnx?dl=1#frag"
            ),
            Some("https://huggingface.co/org/repo/resolve/v2/model.onnx?dl=1".to_owned())
        );
        let downgraded = resolve_redirect_url(
            "https://huggingface.co/org/repo/resolve/main/model.onnx",
            "http://insecure.cdn.example/model.onnx",
        )
        .expect("resolve downgrade location");
        let prod = ModelDownloader::new_https_no_proxy_for_tests(Duration::from_secs(2));
        let downgrade_err = prod
            .validate_download_url(&downgraded)
            .expect_err("production downloader must reject HTTPS->HTTP downgrade redirect");
        assert!(matches!(downgrade_err, DownloadError::Http(_)));
    }

    #[test]
    fn mid_stream_peer_disconnect_is_classified_as_network_error_not_disk_io() {
        // Declare 16 KiB Content-Length, write only 32 bytes, then close abruptly.
        let mut truncated_resp =
            b"HTTP/1.1 200 OK\r\nContent-Length: 16384\r\nConnection: close\r\n\r\n".to_vec();
        truncated_resp.extend_from_slice(&[0xAB_u8; 32]);
        let (addr, server) = spawn_single_response_server(truncated_resp, true);

        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("truncated.onnx.part");
        let sha = sha256_hex(&[0xAB_u8; 16384]);
        let cancel = AtomicBool::new(false);
        let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(2));

        let err = downloader
            .download_file(
                &format!("http://{addr}/model.onnx"),
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("truncated body must fail");
        let _ = server.join();

        assert!(
            matches!(
                err,
                DownloadError::Http(_) | DownloadError::Proxy { .. } | DownloadError::Tls { .. }
            ),
            "mid-stream disconnect must not be misclassified as disk Io error, got: {err:?}"
        );
        assert!(
            !err.to_string().contains(".part"),
            "network disconnect message must not blame .part file: {err}"
        );
        assert!(
            !dest.exists(),
            ".part file must be deleted after disconnect"
        );
    }

    #[test]
    fn proxy_connect_failure_redacts_embedded_credentials() {
        let (proxy_addr, proxy_server) = spawn_single_response_server(
            b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_vec(),
            false,
        );

        let env = EnvProxyConfig {
            http: Some(format!("http://alice:s3cr3t@{proxy_addr}")),
            ..EnvProxyConfig::default()
        };
        let downloader =
            ModelDownloader::new_for_loopback_proxy_tests(Duration::from_secs(2), env, None);
        let temp = tempfile::tempdir().expect("tempdir");
        let dest = temp.path().join("model.onnx.part");
        let sha = sha256_hex(b"expected");
        let cancel = AtomicBool::new(false);

        let err = downloader
            .download_file(
                "http://127.0.0.1:9/model.onnx",
                &dest,
                &sha,
                &cancel,
                &mut |_, _| {},
            )
            .expect_err("CONNECT 407 must fail");
        let _ = proxy_server.join();

        assert!(matches!(err, DownloadError::Proxy { .. }));
        let msg = err.to_string();
        assert!(msg.contains("407"), "expected 407 in message: {msg}");
        assert!(
            msg.contains(&format!("http://{proxy_addr}")),
            "expected redacted proxy host in message: {msg}"
        );
        assert!(!msg.contains("alice"), "username leaked in error: {msg}");
        assert!(!msg.contains("s3cr3t"), "password leaked in error: {msg}");
        assert!(!dest.exists());
    }

    #[test]
    fn classify_ureq_error_distinguishes_certificate_trust_proxy_and_http_failures() {
        let cert_err = classify_ureq_error(
            ureq::Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer),
            )),
            Some("http://proxy.corp:8080"),
        );
        assert!(matches!(cert_err, DownloadError::Tls { .. }));
        let cert_msg = cert_err.to_string();
        assert!(cert_msg.contains("Windows certificate store"));
        assert!(cert_msg.contains("via proxy http://proxy.corp:8080"));

        let connect_err = classify_ureq_error(
            ureq::Error::ConnectProxyFailed(
                "tunnel failed via http://bob:topsecret@proxy.corp:8080: 502 Bad Gateway"
                    .to_owned(),
            ),
            Some("http://proxy.corp:8080"),
        );
        assert!(matches!(connect_err, DownloadError::Proxy { .. }));
        let connect_msg = connect_err.to_string();
        assert!(!connect_msg.contains("bob"));
        assert!(!connect_msg.contains("topsecret"));
        assert!(connect_msg.contains("502 Bad Gateway"));

        let dns_err = classify_ureq_error(ureq::Error::HostNotFound, None);
        assert!(matches!(dns_err, DownloadError::Http(_)));
        assert!(dns_err.to_string().contains("DNS"));

        let proxy_dns_err =
            classify_ureq_error(ureq::Error::HostNotFound, Some("socks5://127.0.0.1:1080"));
        assert!(matches!(proxy_dns_err, DownloadError::Proxy { .. }));
        let proxy_dns_msg = proxy_dns_err.to_string();
        assert!(proxy_dns_msg.contains("socks5://127.0.0.1:1080"));
        assert!(proxy_dns_msg.contains("socks5h://"));
    }
}
