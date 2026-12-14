//! Isolated synchronous HTTPS model downloader and zero-network offline importer.
//!
//! `ureq` lives exclusively in this module and is invoked ONLY by explicit user-triggered
//! download actions. Audio capture and transcription paths must never import or invoke
//! network functions from this module.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use audex_core::cache::CACHE_MARKER_FILE;
use audex_core::catalog::{
    CatalogError, InstalledModelManifest, MANIFEST_FILE_NAME, ModelArtifactSpec, ModelProfileSpec,
    find_profile,
};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tracing::{debug, warn};
use ureq::Agent;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// Default TCP/TLS connection timeout for explicit user-initiated model downloads.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Default per-read socket timeout while streaming model weights over HTTPS.
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);

const STREAM_BUFFER_BYTES: usize = 64 * 1024;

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
    /// Underlying HTTP/TLS transport or non-success HTTP status failure.
    #[error("Model download HTTP error: {0}")]
    Http(#[from] Box<ureq::Error>),
    /// Downloaded or imported file failed SHA-256 verification.
    #[error("Checksum mismatch for '{file}': expected {expected}, got {actual}.")]
    ChecksumMismatch {
        file: String,
        expected: String,
        actual: String,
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

/// Configured synchronous HTTPS client using Windows native TLS (Schannel) and OS root certs.
#[derive(Debug, Clone)]
pub struct ModelDownloader {
    agent: Agent,
    connect_timeout: Duration,
}

impl Default for ModelDownloader {
    fn default() -> Self {
        Self::new(DEFAULT_CONNECT_TIMEOUT)
    }
}

impl ModelDownloader {
    /// Creates an idle downloader client without opening any network connection.
    pub fn new(connect_timeout: Duration) -> Self {
        let tls = TlsConfig::builder()
            .provider(TlsProvider::NativeTls)
            .root_certs(RootCerts::PlatformVerifier)
            .build();
        let config = Agent::config_builder()
            .tls_config(tls)
            .timeout_connect(Some(connect_timeout))
            .timeout_recv_response(Some(connect_timeout))
            .timeout_per_read(Some(DEFAULT_READ_TIMEOUT))
            .build();
        Self {
            agent: Agent::new_with_config(config),
            connect_timeout,
        }
    }

    /// Returns the configured connection timeout.
    pub fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    /// Exposes the underlying configured `ureq` agent for explicit user-triggered fetches.
    pub fn agent(&self) -> &Agent {
        &self.agent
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
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }

        let mut response = self.agent.get(url).call().map_err(Box::new)?;
        let total_bytes = response.body().content_length();
        let mut reader = response.body_mut().as_reader();
        let file_label = dest_part
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model.part");

        stream_reader_to_part(
            &mut reader,
            dest_part,
            file_label,
            expected_sha256,
            total_bytes,
            Some(cancel),
            Some(on_chunk),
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
    /// `<base>/<file.relative_path>`, enabling hermetic tests against a local mock HTTP server.
    pub fn download_profile_from_base_url(
        &self,
        profile: &ModelProfileSpec,
        base_url_override: Option<&str>,
        cache_dir: &Path,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(DownloadProgress),
    ) -> Result<InstalledModelManifest, DownloadError> {
        validate_profile_and_cache(profile, cache_dir)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(DownloadError::Cancelled);
        }

        ensure_cache_marker(cache_dir)?;
        let profile_dir = ensure_profile_dir(cache_dir, profile.id)?;
        let file_count = profile.files.len();

        let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(file_count);
        let mut artifacts: Vec<ModelArtifactSpec> = Vec::with_capacity(file_count);

        for (file_index, file_spec) in profile.files.iter().enumerate() {
            let url = match base_url_override {
                Some(base) => format!("{}/{}", base.trim_end_matches('/'), file_spec.relative_path),
                None => file_spec.download_url(profile),
            };
            let final_path = profile_dir.join(file_spec.relative_path);
            let part_path = part_path_for(&final_path);
            staged.push((part_path.clone(), final_path));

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

            let result =
                self.download_file(&url, &part_path, file_spec.sha256, cancel, &mut chunk_cb);
            match result {
                Ok((sha256, size_bytes)) => {
                    artifacts.push(ModelArtifactSpec {
                        relative_path: file_spec.relative_path.to_owned(),
                        sha256,
                        size_bytes,
                    });
                }
                Err(err) => {
                    cleanup_part_files(&staged);
                    return Err(rewrite_checksum_filename(err, file_spec.relative_path));
                }
            }
        }

        commit_staged_profile(profile, &profile_dir, &staged, artifacts)
    }
}

/// Imports a model profile from a local directory with zero network calls.
///
/// Validates that every required file in `profile.files` exists in `source_dir`, computes
/// streaming SHA-256 digests (verifying against pinned `sha256` when non-empty), copies files
/// via `.part` staging and atomic rename into `cache_dir/<profile.id>/`, writes `manifest.json`,
/// and ensures `.audex-cache-marker` exists in `cache_dir`.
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
        let meta = fs::metadata(&src_path).map_err(|err| {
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
        if !meta.is_file() {
            return Err(DownloadError::MissingOfflineFile {
                file: file_spec.relative_path.to_owned(),
                path: src_path,
            });
        }
        source_files.push((src_path, meta.len()));
    }

    ensure_cache_marker(cache_dir)?;
    let profile_dir = ensure_profile_dir(cache_dir, profile.id)?;

    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(profile.files.len());
    let mut artifacts: Vec<ModelArtifactSpec> = Vec::with_capacity(profile.files.len());

    for (file_spec, (src_path, expected_len)) in profile.files.iter().zip(source_files.iter()) {
        let final_path = profile_dir.join(file_spec.relative_path);
        let part_path = part_path_for(&final_path);
        staged.push((part_path.clone(), final_path));

        let mut reader = match File::open(src_path) {
            Ok(file) => file,
            Err(source) => {
                cleanup_part_files(&staged);
                return Err(DownloadError::Io {
                    path: src_path.clone(),
                    source,
                });
            }
        };

        let result = stream_reader_to_part(
            &mut reader,
            &part_path,
            file_spec.relative_path,
            file_spec.sha256,
            Some(*expected_len),
            None,
            None,
        );
        match result {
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

/// Returns `true` when `cache_dir/<profile_id>/manifest.json` parses and validates cleanly
/// and every listed artifact file exists on disk.
pub fn is_profile_installed(cache_dir: &Path, profile_id: &str) -> bool {
    if validate_directory_path(cache_dir).is_err() || validate_profile_id(profile_id).is_err() {
        return false;
    }

    let profile_dir = cache_dir.join(profile_id);
    let manifest_path = profile_dir.join(MANIFEST_FILE_NAME);
    let Ok(manifest) = InstalledModelManifest::load_from_file(&manifest_path) else {
        return false;
    };
    if manifest.profile_id != profile_id {
        return false;
    }

    manifest
        .files
        .iter()
        .all(|artifact| profile_dir.join(&artifact.relative_path).is_file())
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
            if meta.file_type().is_symlink() || !meta.is_dir() {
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
    }
    Ok(())
}

fn validate_relative_filename(name: &str) -> Result<(), DownloadError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
        || name.contains("..")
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
        Ok(meta) if meta.is_file() && !meta.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(DownloadError::UnsafePath { path: marker_path }),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&marker_path)
                .map_err(|source| DownloadError::Io {
                    path: marker_path.clone(),
                    source,
                })?;
            file.write_all(b"cache_version = 1\n")
                .and_then(|()| file.sync_all())
                .map_err(|source| DownloadError::Io {
                    path: marker_path,
                    source,
                })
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
        && (meta.file_type().is_symlink() || !meta.is_dir())
    {
        return Err(DownloadError::UnsafePath { path: profile_dir });
    }
    fs::create_dir_all(&profile_dir).map_err(|source| DownloadError::Io {
        path: profile_dir.clone(),
        source,
    })?;
    Ok(profile_dir)
}

fn part_path_for(final_path: &Path) -> PathBuf {
    let mut os = final_path.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn stream_reader_to_part(
    reader: &mut dyn Read,
    dest_part: &Path,
    file_label: &str,
    expected_sha256: &str,
    total_bytes: Option<u64>,
    cancel: Option<&AtomicBool>,
    mut on_chunk: Option<&mut dyn FnMut(u64, Option<u64>)>,
) -> Result<(String, u64), DownloadError> {
    let mut part_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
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
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(DownloadError::Cancelled);
            }

            let read_len = reader.read(&mut buf).map_err(|source| DownloadError::Io {
                path: dest_part.to_path_buf(),
                source,
            })?;
            if read_len == 0 {
                break;
            }

            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(DownloadError::Cancelled);
            }

            let chunk = &buf[..read_len];
            part_file
                .write_all(chunk)
                .map_err(|source| DownloadError::Io {
                    path: dest_part.to_path_buf(),
                    source,
                })?;
            hasher.update(chunk);
            bytes_written = bytes_written.saturating_add(read_len as u64);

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
    if !expected_sha256.is_empty() {
        let normalized_expected = expected_sha256.to_ascii_lowercase();
        if actual_sha256 != normalized_expected {
            let _ = fs::remove_file(dest_part);
            return Err(DownloadError::ChecksumMismatch {
                file: file_label.to_owned(),
                expected: normalized_expected,
                actual: actual_sha256,
            });
        }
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
    if let Err(err) = manifest.validate() {
        cleanup_part_files(staged);
        return Err(DownloadError::Manifest(err));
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
        if part_path.exists()
            && let Err(err) = fs::remove_file(part_path)
        {
            warn!(path = %part_path.display(), error = %err, "failed to delete .part file");
        }
    }
}

fn rewrite_checksum_filename(err: DownloadError, relative_path: &str) -> DownloadError {
    match err {
        DownloadError::ChecksumMismatch {
            expected, actual, ..
        } => DownloadError::ChecksumMismatch {
            file: relative_path.to_owned(),
            expected,
            actual,
        },
        other => other,
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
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
                    // Drain headers until blank line.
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
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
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

    #[test]
    fn downloader_constructs_without_network_io() {
        let client = ModelDownloader::default();
        assert_eq!(client.connect_timeout(), DEFAULT_CONNECT_TIMEOUT);
        let _ = client.agent();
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

        let (base_url, server) = spawn_mock_http_server(routes, None, 16 * 1024, 2);
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");

        let downloader = ModelDownloader::new(Duration::from_secs(5));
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

        // Verify progress callbacks fired for both files with exact totals.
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

        // Verify marker, manifest.json, final files, and zero leftover .part files.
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
        for entry in fs::read_dir(&profile_dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            assert_ne!(
                path.extension().and_then(|e| e.to_str()),
                Some("part"),
                "leftover .part file found: {}",
                path.display()
            );
        }

        assert!(is_profile_installed(&cache_dir, profile.id));
        assert_eq!(list_installed_profiles(&cache_dir), vec![profile.id]);
    }

    #[test]
    fn mid_stream_cancellation_deletes_part_files_and_preserves_existing_install() {
        let large_payload = vec![0xAB_u8; 256 * 1024];
        let files: &'static [ModelFileSpec] = Box::leak(Box::new([ModelFileSpec {
            relative_path: "model.int8.onnx",
            download_path: "model.int8.onnx",
            sha256: "",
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
            spawn_mock_http_server(routes, Some(Duration::from_millis(15)), 8 * 1024, 1);

        let downloader = ModelDownloader::new(Duration::from_secs(5));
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
                    cancel.store(true, Ordering::Relaxed);
                },
            )
            .expect_err("download must abort on cancellation");

        let _ = server.join();

        assert!(matches!(err, DownloadError::Cancelled));
        assert!(seen_chunks >= 1);
        assert!(!profile_dir.join("model.int8.onnx.part").exists());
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
        let (base_url, server) = spawn_mock_http_server(routes, None, 1024, 1);

        let downloader = ModelDownloader::new(Duration::from_secs(5));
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
        assert!(!profile_dir.join("model.int8.onnx.part").exists());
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

        // Missing file case.
        fs::write(source_dir.join("tokens.txt"), tokens_bytes).expect("write tokens");
        let missing_err = import_offline_profile(&profile, &source_dir, &cache_dir)
            .expect_err("missing offline file must fail");
        assert!(matches!(
            missing_err,
            DownloadError::MissingOfflineFile { ref file, .. } if file == "model.int8.onnx"
        ));
        assert!(!is_profile_installed(&cache_dir, profile.id));

        // Checksum mismatch case.
        fs::write(source_dir.join("model.int8.onnx"), b"tampered-bytes").expect("write bad model");
        let mismatch_err = import_offline_profile(&profile, &source_dir, &cache_dir)
            .expect_err("checksum mismatch must fail");
        assert!(matches!(
            mismatch_err,
            DownloadError::ChecksumMismatch { ref file, .. } if file == "model.int8.onnx"
        ));
        assert!(
            !cache_dir
                .join(profile.id)
                .join("model.int8.onnx.part")
                .exists()
        );
        assert!(!is_profile_installed(&cache_dir, profile.id));

        // Valid offline import.
        fs::write(source_dir.join("model.int8.onnx"), model_bytes).expect("write good model");
        let manifest =
            import_offline_profile(&profile, &source_dir, &cache_dir).expect("import succeeds");
        assert_eq!(manifest.profile_id, profile.id);
        assert_eq!(manifest.files.len(), 2);
        assert!(cache_dir.join(CACHE_MARKER_FILE).is_file());
        assert!(is_profile_installed(&cache_dir, profile.id));
        assert_eq!(list_installed_profiles(&cache_dir), vec![profile.id]);
    }

    #[test]
    fn rejects_unsafe_relative_paths_and_profile_ids_and_deletes_safely() {
        let temp = tempfile::tempdir().expect("tempdir");
        let cache_dir = temp.path().join("models");

        // Unsafe relative filename rejected before network/disk I/O.
        for bad_rel in [
            "../escape.onnx",
            "sub/model.onnx",
            "sub\\model.onnx",
            "C:\\abs.onnx",
        ] {
            assert!(matches!(
                validate_relative_filename(bad_rel),
                Err(DownloadError::InvalidRelativePath { .. })
            ));
        }

        // Unsafe profile IDs rejected on delete and install checks.
        for bad_id in [
            "../escape",
            "..\\escape",
            "a/b",
            "a\\b",
            ".",
            "..",
            "",
            ".hidden",
        ] {
            assert!(matches!(
                delete_installed_profile(&cache_dir, bad_id),
                Err(DownloadError::UnsafePath { .. })
            ));
            assert!(!is_profile_installed(&cache_dir, bad_id));
        }

        // Pinned catalog profile rejects mismatched bytes cleanly.
        let source_dir = temp.path().join("src");
        fs::create_dir_all(&source_dir).expect("create src");
        let vad_bytes = b"vad-bytes";
        fs::write(source_dir.join("silero_vad_16k_op15.onnx"), vad_bytes).expect("write vad");
        let pinned_vad = find_profile("silero-vad-v6.3").expect("vad profile");
        assert!(matches!(
            import_offline_profile(pinned_vad, &source_dir, &cache_dir),
            Err(DownloadError::ChecksumMismatch { .. })
        ));

        // Import a valid profile with matching SHA-256, verify listing, then safely delete it.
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

        assert_eq!(
            list_installed_profiles(&cache_dir),
            vec!["silero-vad-v6.3".to_owned()]
        );

        delete_installed_profile(&cache_dir, "silero-vad-v6.3").expect("delete vad");
        assert!(!is_profile_installed(&cache_dir, "silero-vad-v6.3"));
        assert_eq!(list_installed_profiles(&cache_dir), Vec::<String>::new());
        // Cache marker remains intact for future operations.
        assert!(cache_dir.join(CACHE_MARKER_FILE).is_file());
    }
}
