//! Test-only check that every pinned download exists on its server with the pinned size and,
//! where the server reports it, the pinned SHA-256.
//!
//! It covers the files of the model catalog and the CUDA runtime archives. A pinned address that
//! the server does not serve makes the download fail for every user. A CUDA archive must have
//! exactly the pinned size, and a model file must not be larger than its pin; otherwise both the
//! download and the offline import of the official files fail, even when their SHA-256 matches. The
//! check demands the exact size of both.
//!
//! Hugging Face reports the SHA-256 of files in its large-file storage. For every other file only
//! the address and the size are checked.
//!
//! Only the servers know the real files, so the check of the shipped pins needs the network: it is
//! ignored by default and run by `task check-pins`. It reaches the servers the way the application's
//! downloads do, through the same proxy settings and redirects, but sends `HEAD` requests only and
//! never downloads a file.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use audex_core::catalog::{default_catalog, is_valid_sha256_hex};
use audex_core::hardware::CUDA_RUNTIME_ARCHIVES;

use crate::downloader::{
    DownloadError, MAX_REDIRECTS, ModelDownloader, classify_ureq_error, find_nested_rustls_error,
    is_followed_redirect, resolve_redirect_url,
};
use crate::proxy::EnvProxyConfig;

const MAX_ATTEMPTS: u32 = 3;

/// Bounds the load on one host at any moment, because most downloads share a host. It does not limit
/// how many requests fall into one rate-limit window.
const MAX_CONCURRENT_REQUESTS: usize = 8;

/// Longest wait a server can ask for after a rate limit: one full window of Hugging Face.
const MAX_RATE_LIMIT_WAIT: Duration = Duration::from_secs(300);

/// Messages of the I/O errors `ureq` returns when a SOCKS5 proxy refuses authentication or the
/// configured credentials cannot be sent. Their `ErrorKind` values (`PermissionDenied`, `Other`,
/// `InvalidInput`) do not identify them on their own: a firewall or unrelated I/O error can cause
/// the same kind.
const SOCKS5_LOGIN_REFUSED_MESSAGES: &[&str] = &[
    "password authentication failed",
    "no acceptable auth methods",
    "invalid username",
    "invalid password",
];

/// One file the application downloads from a pinned address.
struct PinnedDownload {
    /// Name that identifies the file in failure messages.
    label: String,
    url: String,
    size_bytes: u64,
    sha256: &'static str,
}

/// What a server reports about one file.
#[derive(Debug)]
struct PublishedFile {
    size_bytes: u64,
    /// `None` when the server reports no SHA-256.
    sha256: Option<String>,
}

struct RequestError {
    message: String,
    is_temporary: bool,
    is_refused_proxy_login: bool,
    is_aborted: bool,
    /// Time until the rate limit resets, when the server names it.
    rate_limit_wait: Option<Duration>,
}

fn is_refused_socks5_login(err: &ureq::Error) -> bool {
    matches!(
        err,
        ureq::Error::Io(io_err)
            if SOCKS5_LOGIN_REFUSED_MESSAGES.contains(&io_err.to_string().as_str())
    )
}

impl RequestError {
    fn permanent(message: String) -> Self {
        Self {
            message,
            is_temporary: false,
            is_refused_proxy_login: false,
            is_aborted: false,
            rate_limit_wait: None,
        }
    }

    fn aborted() -> Self {
        Self {
            message: String::new(),
            is_temporary: false,
            is_refused_proxy_login: false,
            is_aborted: true,
            rate_limit_wait: None,
        }
    }

    fn from_ureq(err: ureq::Error, proxy: Option<&str>) -> Self {
        // Connection trouble can pass; an invalid URL or proxy setting fails every time.
        let is_connection_trouble = matches!(
            err,
            ureq::Error::Io(_)
                | ureq::Error::Timeout(_)
                | ureq::Error::Protocol(_)
                | ureq::Error::HostNotFound
                | ureq::Error::ConnectionFailed
                | ureq::Error::ConnectProxyFailed(_)
        );
        // An untrusted certificate stays untrusted; other TLS failures can come from a broken
        // connection or an overloaded server.
        let is_invalid_certificate = matches!(
            &err,
            ureq::Error::Io(io_err) if matches!(
                find_nested_rustls_error(io_err),
                Some(rustls::Error::InvalidCertificate(_))
            )
        );
        let is_refused_socks5_login = is_refused_socks5_login(&err);
        let message = format!("request failed: {}", classify_ureq_error(err, proxy));
        let is_refused_proxy_login = is_refused_socks5_login || message.contains("HTTP 407");
        Self {
            message,
            // Repeating a login that the proxy refuses could lock the account.
            is_temporary: is_connection_trouble
                && !is_invalid_certificate
                && !is_refused_proxy_login,
            is_refused_proxy_login,
            is_aborted: false,
            rate_limit_wait: None,
        }
    }
}

/// Sends one `HEAD` request to `url` without following redirects.
fn send_head(
    downloader: &ModelDownloader,
    url: &str,
    hop: usize,
    is_login_refused: &AtomicBool,
) -> Result<ureq::http::Response<ureq::Body>, RequestError> {
    let (agent, proxy) = downloader
        .agent_for_hop(url, hop, is_login_refused)
        .map_err(|err| match err {
            DownloadError::Cancelled => RequestError::aborted(),
            other => RequestError::permanent(format!("request failed: {other}")),
        })?;
    agent
        .head(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|err| RequestError::from_ureq(err, proxy.as_deref()))
}

/// Asks once for the size and SHA-256 of the file at `url`, following redirects.
fn request_published_file(
    downloader: &ModelDownloader,
    url: &str,
    is_login_refused: &AtomicBool,
) -> Result<PublishedFile, RequestError> {
    let mut current_url = url.to_owned();
    let mut sha256 = None;
    for hop in 0..=MAX_REDIRECTS {
        if is_login_refused.load(Ordering::Acquire) {
            return Err(RequestError::aborted());
        }
        let response = send_head(downloader, &current_url, hop, is_login_refused)?;
        let status = response.status();
        // Hugging Face sends the digest with its redirect, not with the final response.
        sha256 = sha256.or_else(|| linked_sha256(response.headers()));
        if !is_followed_redirect(status.as_u16()) {
            return size_from_response(&response)
                .map(|size_bytes| PublishedFile { size_bytes, sha256 });
        }
        current_url = response
            .headers()
            .get("Location")
            .and_then(|location| resolve_redirect_url(&current_url, location.to_str().ok()?))
            .ok_or_else(|| {
                RequestError::permanent(format!(
                    "server answered HTTP {status} without a valid Location"
                ))
            })?;
    }
    Err(RequestError::permanent(format!(
        "server redirected more than {MAX_REDIRECTS} times"
    )))
}

/// Reads the SHA-256 from the quoted `X-Linked-ETag` header of Hugging Face. For a file outside the
/// large-file storage the header holds a 40-digit Git blob ID instead, which is ignored.
fn linked_sha256(headers: &ureq::http::HeaderMap) -> Option<String> {
    let etag = headers.get("X-Linked-ETag")?.to_str().ok()?;
    let digest = etag.trim_matches('"').to_ascii_lowercase();
    is_valid_sha256_hex(&digest).then_some(digest)
}

/// Reads the file size from the final response.
fn size_from_response(response: &ureq::http::Response<ureq::Body>) -> Result<u64, RequestError> {
    let status = response.status();
    if !status.is_success() {
        let is_rate_limited = status.as_u16() == 429;
        return Err(RequestError {
            message: format!("server answered HTTP {status}"),
            is_temporary: status.is_server_error() || is_rate_limited,
            is_refused_proxy_login: false,
            is_aborted: false,
            rate_limit_wait: is_rate_limited
                .then(|| rate_limit_wait(response.headers()))
                .flatten(),
        });
    }

    // The header is read directly because a HEAD response has no body whose length could be used.
    response
        .headers()
        .get("Content-Length")
        .and_then(|value| value.to_str().ok()?.parse().ok())
        .ok_or_else(|| {
            RequestError::permanent("server reported no valid Content-Length".to_owned())
        })
}

/// Reads how long to wait from `Retry-After: <seconds>` or from the `t=<seconds>` parameter of
/// `RateLimit`, up to [`MAX_RATE_LIMIT_WAIT`].
fn rate_limit_wait(headers: &ureq::http::HeaderMap) -> Option<Duration> {
    let retry_after = headers
        .get("Retry-After")
        .and_then(|value| value.to_str().ok()?.trim().parse().ok());
    let window_reset = || {
        // Several limits may be listed across one or more header lines; the request passes once
        // the last of them has reset.
        headers
            .get_all("RateLimit")
            .iter()
            .filter_map(|value| value.to_str().ok())
            .flat_map(|value| value.split([';', ',']))
            .filter_map(|part| part.trim().strip_prefix("t=")?.parse().ok())
            .max()
    };
    retry_after
        .or_else(window_reset)
        .map(|seconds| Duration::from_secs(seconds).min(MAX_RATE_LIMIT_WAIT))
}

/// Returns the wait before the retry that follows failed attempt number `attempt`: a delay that
/// grows with every attempt, or the wait a rate-limiting server names when that is longer.
fn wait_before_retry(
    rate_limit_wait: Option<Duration>,
    attempt: u32,
    retry_delay: Duration,
) -> Duration {
    (retry_delay * attempt).max(rate_limit_wait.unwrap_or_default())
}

/// Asks for the size and SHA-256 of the file at `url`, retrying temporary failures.
fn published_file(
    downloader: &ModelDownloader,
    url: &str,
    retry_delay: Duration,
    is_login_refused: &AtomicBool,
) -> Result<PublishedFile, RequestError> {
    let mut attempt = 1;
    loop {
        if is_login_refused.load(Ordering::Acquire) {
            return Err(RequestError::aborted());
        }
        match request_published_file(downloader, url, is_login_refused) {
            Err(err) if err.is_temporary && attempt < MAX_ATTEMPTS => {
                if is_login_refused.load(Ordering::Acquire) {
                    return Err(RequestError::aborted());
                }
                thread::sleep(wait_before_retry(err.rate_limit_wait, attempt, retry_delay));
                attempt += 1;
            }
            result => return result,
        }
    }
}

/// Compares one pinned download with the published file and describes in one line what is wrong, if
/// anything is. Sets `is_login_refused` when the proxy refuses the login.
fn find_problem(
    downloader: &ModelDownloader,
    download: &PinnedDownload,
    retry_delay: Duration,
    is_login_refused: &AtomicBool,
) -> Option<String> {
    let PinnedDownload {
        label,
        url,
        size_bytes,
        sha256,
    } = download;
    match published_file(downloader, url, retry_delay, is_login_refused) {
        Ok(published) => {
            let wrong_size = (published.size_bytes != *size_bytes).then(|| {
                format!(
                    "pinned {size_bytes} bytes, server reports {} bytes",
                    published.size_bytes
                )
            });
            let wrong_digest = published
                .sha256
                .filter(|digest| digest != sha256)
                .map(|digest| format!("pinned SHA-256 {sha256}, server reports {digest}"));
            let problems: Vec<_> = wrong_size.into_iter().chain(wrong_digest).collect();
            (!problems.is_empty()).then(|| format!("{label}: {}", problems.join("; ")))
        }
        Err(err) if err.is_aborted => Some(describe_unchecked(download)),
        Err(err) => {
            if err.is_refused_proxy_login {
                is_login_refused.store(true, Ordering::Release);
            }
            Some(format!(
                "{label}: pinned {size_bytes} bytes, {}",
                err.message
            ))
        }
    }
}

/// Checks every download and returns one line per failed download, in the order of `downloads`.
///
/// Every download logs in to the proxy, and repeated refusals could lock the account. After a
/// refused login no further batch starts, and active sibling workers stop before their next
/// redirect hop or retry, reporting those downloads as not checked.
fn find_problems(
    downloader: &ModelDownloader,
    downloads: &[PinnedDownload],
    retry_delay: Duration,
) -> Vec<String> {
    let is_login_refused = &AtomicBool::new(false);
    downloads
        .chunks(MAX_CONCURRENT_REQUESTS)
        .flat_map(|batch| {
            if is_login_refused.load(Ordering::Acquire) {
                return batch.iter().map(describe_unchecked).collect();
            }
            thread::scope(|scope| {
                let checks: Vec<_> = batch
                    .iter()
                    .map(|download| {
                        scope.spawn(move || {
                            find_problem(downloader, download, retry_delay, is_login_refused)
                        })
                    })
                    .collect();
                checks
                    .into_iter()
                    .filter_map(|check| check.join().expect("download check thread"))
                    .collect::<Vec<_>>()
            })
        })
        .collect()
}

fn describe_unchecked(download: &PinnedDownload) -> String {
    format!(
        "{}: not checked, because the proxy refused the login",
        download.label
    )
}

/// Lists every model catalog file and every CUDA runtime archive.
fn pinned_downloads() -> Vec<PinnedDownload> {
    let model_files = default_catalog().iter().flat_map(|profile| {
        profile.files.iter().map(|file| PinnedDownload {
            label: format!("{}/{}", profile.id, file.relative_path),
            url: file.download_url(profile),
            size_bytes: file.size_bytes,
            sha256: file.sha256,
        })
    });
    let cuda_archives = CUDA_RUNTIME_ARCHIVES.iter().map(|archive| PinnedDownload {
        label: archive.file_name.to_owned(),
        url: archive.url.to_owned(),
        size_bytes: archive.size_bytes,
        sha256: archive.sha256,
    });
    model_files.chain(cuda_archives).collect()
}

#[test]
#[ignore = "needs the network; run with `task check-pins`"]
fn pinned_downloads_match_servers() {
    let downloads = pinned_downloads();
    let problems = find_problems(
        &ModelDownloader::default(),
        &downloads,
        Duration::from_secs(1),
    );
    assert!(
        problems.is_empty(),
        "{} of {} pinned downloads failed the check:\n{}",
        problems.len(),
        downloads.len(),
        problems.join("\n")
    );
}

#[test]
fn lists_every_catalog_file_and_cuda_archive() {
    let downloads = pinned_downloads();
    let is_listed = |label: &str, url: &str, size_bytes: u64, sha256: &str| {
        downloads.iter().any(|download| {
            download.label == label
                && download.url == url
                && download.size_bytes == size_bytes
                && download.sha256 == sha256
        })
    };

    let mut pin_count = CUDA_RUNTIME_ARCHIVES.len();
    for profile in default_catalog() {
        pin_count += profile.files.len();
        for file in profile.files {
            let label = format!("{}/{}", profile.id, file.relative_path);
            assert!(
                is_listed(
                    &label,
                    &file.download_url(profile),
                    file.size_bytes,
                    file.sha256
                ),
                "{label} is not checked"
            );
        }
    }
    for archive in CUDA_RUNTIME_ARCHIVES {
        assert!(
            is_listed(
                archive.file_name,
                archive.url,
                archive.size_bytes,
                archive.sha256
            ),
            "{} is not checked",
            archive.file_name
        );
    }
    assert_eq!(downloads.len(), pin_count);
}

/// Drops the connection after reading the request, instead of answering it.
const DROPPED: (&str, &str) = ("", "");

/// Serves one `(status, headers)` response per connection, then closes the port, so a request
/// beyond the expected ones fails to connect. Returns the URL to request.
///
/// Used as a proxy, the server accepts the `CONNECT` tunnel and answers the request sent through it
/// itself, whatever its target. A 407 response refuses the tunnel instead.
fn serve(responses: &'static [(&'static str, &'static str)]) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    thread::spawn(move || {
        for (status, headers) in responses {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut request = read_request(&stream);
            if (*status, *headers) == DROPPED {
                continue;
            }
            if request[0].starts_with("connect ") {
                if status.starts_with("407") {
                    write_response(&mut stream, status, headers);
                    continue;
                }
                stream
                    .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    .expect("accept tunnel");
                request = read_request(&stream);
            }
            // A failed assertion drops the connection, which the client reports as a problem.
            assert!(request[0].starts_with("head "));
            assert!(request.contains(&"accept-encoding: identity".to_owned()));
            write_response(&mut stream, status, headers);
        }
    });
    format!("http://{addr}/archive.zip")
}

fn write_response(stream: &mut TcpStream, status: &str, headers: &str) {
    write!(
        stream,
        "HTTP/1.1 {status}\r\n{headers}Connection: close\r\n\r\n"
    )
    .expect("write response");
}

/// Reads the request line and headers, in lower case.
fn read_request(stream: &TcpStream) -> Vec<String> {
    BufReader::new(stream)
        .lines()
        .map(|line| line.expect("read request").to_ascii_lowercase())
        .take_while(|line| !line.is_empty())
        .collect()
}

/// Refuses the username and password of `connections` SOCKS5 clients, then closes the port. Returns
/// the proxy settings that send every request through it.
fn refuse_socks5_logins(connections: usize) -> EnvProxyConfig {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    thread::spawn(move || {
        for _ in 0..connections {
            let (mut stream, _) = listener.accept().expect("accept");
            // Version 5 with two offered methods: username/password (2) and none (0).
            let mut greeting = [0; 4];
            stream.read_exact(&mut greeting).expect("read greeting");
            assert_eq!(greeting, [5, 2, 2, 0]);
            stream.write_all(&[5, 2]).expect("choose password login");
            let mut login = [0; b"\x01\x05alice\x06s3cr3t".len()];
            stream.read_exact(&mut login).expect("read login");
            assert_eq!(&login, b"\x01\x05alice\x06s3cr3t");
            stream.write_all(&[1, 1]).expect("refuse login");
        }
    });
    EnvProxyConfig {
        all: Some(format!("socks5://alice:s3cr3t@{addr}")),
        ..EnvProxyConfig::default()
    }
}

/// Replies `[5, 0xff]` (no acceptable authentication methods) to `connections` SOCKS5 clients,
/// then closes the port. Returns the proxy settings that send every request through it.
fn refuse_socks5_auth_methods(connections: usize) -> EnvProxyConfig {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    thread::spawn(move || {
        for _ in 0..connections {
            let (mut stream, _) = listener.accept().expect("accept");
            // Version 5 with one offered method: none (0).
            let mut greeting = [0; 3];
            stream.read_exact(&mut greeting).expect("read greeting");
            assert_eq!(greeting, [5, 1, 0]);
            stream.write_all(&[5, 0xff]).expect("refuse auth methods");
        }
    });
    EnvProxyConfig {
        all: Some(format!("socks5://{addr}")),
        ..EnvProxyConfig::default()
    }
}

/// Proxy settings that send every host except `127.0.0.1` through the server at `proxy_url`.
fn proxy_settings(proxy_url: &str) -> EnvProxyConfig {
    let addr = proxy_url
        .trim_start_matches("http://")
        .trim_end_matches("/archive.zip");
    EnvProxyConfig {
        http: Some(format!("http://alice:s3cr3t@{addr}")),
        bypass: Some("127.0.0.1".to_owned()),
        ..EnvProxyConfig::default()
    }
}

/// SHA-256 that every [`download`] pins.
const PINNED_SHA256: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn download(label: &str, url: impl Into<String>, size_bytes: u64) -> PinnedDownload {
    PinnedDownload {
        label: label.to_owned(),
        url: url.into(),
        size_bytes,
        sha256: PINNED_SHA256,
    }
}

fn find_loopback_problems(downloads: &[PinnedDownload]) -> Vec<String> {
    find_proxied_problems(downloads, EnvProxyConfig::default())
}

fn find_proxied_problems(downloads: &[PinnedDownload], proxy: EnvProxyConfig) -> Vec<String> {
    find_problems(
        &ModelDownloader::new_for_loopback_proxy_tests(Duration::from_secs(5), proxy, None),
        downloads,
        Duration::from_millis(1),
    )
}

#[test]
fn accepts_matching_sizes() {
    let url_a = serve(&[("200 OK", "Content-Length: 100\r\n")]);
    let url_b = serve(&[("200 OK", "Content-Length: 200\r\n")]);
    let downloads = [download("a.zip", url_a, 100), download("b.zip", url_b, 200)];
    assert_eq!(find_loopback_problems(&downloads), Vec::<String>::new());
}

#[test]
fn reports_every_wrong_size_even_when_the_total_is_right() {
    let url_a = serve(&[("200 OK", "Content-Length: 100\r\n")]);
    let url_b = serve(&[("200 OK", "Content-Length: 200\r\n")]);
    let downloads = [download("a.zip", url_a, 101), download("b.zip", url_b, 199)];
    assert_eq!(
        find_loopback_problems(&downloads),
        [
            "a.zip: pinned 101 bytes, server reports 100 bytes",
            "b.zip: pinned 199 bytes, server reports 200 bytes",
        ]
    );
}

#[test]
fn accepts_a_matching_digest_and_ignores_a_git_blob_id() {
    let matching = serve(&[(
        "200 OK",
        "Content-Length: 100\r\nX-Linked-ETag: \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"\r\n",
    )]);
    let git_blob_id = serve(&[(
        "200 OK",
        "Content-Length: 100\r\nX-Linked-ETag: \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"\r\n",
    )]);
    let downloads = [
        download("a.zip", matching, 100),
        download("b.json", git_blob_id, 100),
    ];
    assert_eq!(find_loopback_problems(&downloads), Vec::<String>::new());
}

#[test]
fn normalizes_uppercase_hex_linked_etag() {
    let matching = serve(&[(
        "200 OK",
        "Content-Length: 100\r\nX-Linked-ETag: \"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\"\r\n",
    )]);
    let mismatched = serve(&[(
        "200 OK",
        "Content-Length: 100\r\nX-Linked-ETag: \"BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB\"\r\n",
    )]);
    let downloads = [
        download("ok.zip", matching, 100),
        download("wrong.zip", mismatched, 100),
    ];
    assert_eq!(
        find_loopback_problems(&downloads),
        [format!(
            "wrong.zip: pinned SHA-256 {PINNED_SHA256}, server reports {}",
            "b".repeat(64)
        )]
    );
}

#[test]
fn reports_a_wrong_digest_from_any_hop() {
    const REDIRECT: (&str, &str) = (
        "302 Found",
        "Location: /moved.zip\r\nX-Linked-ETag: \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"\r\n",
    );
    const FOUND: (&str, &str) = ("200 OK", "Content-Length: 100\r\n");
    let on_final_response = serve(&[(
        "200 OK",
        "Content-Length: 100\r\nX-Linked-ETag: \"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"\r\n",
    )]);
    let downloads = [
        download("redirect.zip", serve(&[REDIRECT, FOUND]), 100),
        download("final.zip", on_final_response, 100),
        download("size-too.zip", serve(&[REDIRECT, FOUND]), 101),
    ];
    let wrong_digest = format!(
        "pinned SHA-256 {PINNED_SHA256}, server reports {}",
        "b".repeat(64)
    );
    assert_eq!(
        find_loopback_problems(&downloads),
        [
            format!("redirect.zip: {wrong_digest}"),
            format!("final.zip: {wrong_digest}"),
            format!("size-too.zip: pinned 101 bytes, server reports 100 bytes; {wrong_digest}"),
        ]
    );
}

#[test]
fn checks_several_batches_in_order() {
    let labels: Vec<_> = (0..=2 * MAX_CONCURRENT_REQUESTS)
        .map(|index| format!("{index}.zip"))
        .collect();
    let downloads: Vec<_> = labels
        .iter()
        .map(|label| download(label, serve(&[("200 OK", "Content-Length: 100\r\n")]), 101))
        .collect();
    let expected: Vec<_> = labels
        .iter()
        .map(|label| format!("{label}: pinned 101 bytes, server reports 100 bytes"))
        .collect();
    assert_eq!(find_loopback_problems(&downloads), expected);
}

#[test]
fn reports_a_missing_content_length() {
    let downloads = [download("a.zip", serve(&[("200 OK", "")]), 100)];
    assert_eq!(
        find_loopback_problems(&downloads),
        ["a.zip: pinned 100 bytes, server reported no valid Content-Length"]
    );
}

#[test]
fn reports_not_found_without_retrying() {
    // A retry would find the port closed and report a failed request instead of the status.
    let url = serve(&[("404 Not Found", "Content-Length: 100\r\n")]);
    assert_eq!(
        find_loopback_problems(&[download("a.zip", url, 100)]),
        ["a.zip: pinned 100 bytes, server answered HTTP 404 Not Found"]
    );
}

#[test]
fn recovers_from_temporary_failures() {
    const FOUND: (&str, &str) = ("200 OK", "Content-Length: 100\r\n");
    const UNAVAILABLE: (&str, &str) = ("503 Service Unavailable", "Content-Length: 0\r\n");
    const LAST_ATTEMPT: [(&str, &str); MAX_ATTEMPTS as usize] = {
        let mut responses = [UNAVAILABLE; MAX_ATTEMPTS as usize];
        responses[MAX_ATTEMPTS as usize - 1] = FOUND;
        responses
    };
    let downloads = [
        ("last-attempt.zip", serve(&LAST_ATTEMPT)),
        (
            "rate-limit.zip",
            serve(&[("429 Too Many Requests", ""), FOUND]),
        ),
        (
            "window-reset.zip",
            serve(&[
                (
                    "429 Too Many Requests",
                    "RateLimit: \"resolvers\";r=0;t=0\r\n",
                ),
                FOUND,
            ]),
        ),
        (
            "retry-after.zip",
            serve(&[("429 Too Many Requests", "Retry-After: 0\r\n"), FOUND]),
        ),
        ("dropped.zip", serve(&[DROPPED, FOUND])),
    ]
    .map(|(label, url)| download(label, url, 100));
    assert_eq!(find_loopback_problems(&downloads), Vec::<String>::new());
}

#[test]
fn reads_the_rate_limit_wait_from_the_headers() {
    let cases = [
        (vec![("RateLimit", "\"resolvers\";r=0;t=243")], Some(243)),
        (
            vec![("RateLimit", "\"a\";r=0;t=20, \"b\";r=0;t=10")],
            Some(20),
        ),
        (
            vec![
                ("RateLimit", "\"burst\";r=0;t=5"),
                ("RateLimit", "\"resolvers\";r=0;t=243"),
            ],
            Some(243),
        ),
        (
            vec![
                ("RateLimit", "\"resolvers\";r=0;t=243"),
                ("RateLimit", "\"burst\";r=0;t=5"),
            ],
            Some(243),
        ),
        (
            vec![
                ("RateLimit", "\"burst\";r=0"),
                ("RateLimit", "\"resolvers\";r=0;t=243"),
            ],
            Some(243),
        ),
        (vec![("Retry-After", "7")], Some(7)),
        (
            vec![("Retry-After", "soon"), ("RateLimit", "\"a\";t=5")],
            Some(5),
        ),
        (vec![("RateLimit", "\"resolvers\";r=0;t=301")], Some(300)),
        (vec![("Retry-After", "86400")], Some(300)),
        (vec![], None),
        (vec![("RateLimit", "\"resolvers\";r=0;t=x")], None),
        (vec![("Retry-After", "-1")], None),
    ];
    for (pairs, seconds) in cases {
        let mut headers = ureq::http::HeaderMap::new();
        for (name, value) in &pairs {
            headers.append(*name, value.parse().expect("header value"));
        }
        assert_eq!(
            rate_limit_wait(&headers),
            seconds.map(Duration::from_secs),
            "{pairs:?}"
        );
    }
}

#[test]
fn takes_the_wait_from_a_rate_limit_only() {
    let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
    let wait_after = |url: String| {
        let err = request_published_file(&downloader, &url, &AtomicBool::new(false))
            .expect_err("temporary failure");
        assert!(err.is_temporary);
        err.rate_limit_wait
    };
    let rate_limited = serve(&[("429 Too Many Requests", "Retry-After: 243\r\n")]);
    let multi_rate_limit = serve(&[(
        "429 Too Many Requests",
        "RateLimit: \"burst\";r=0;t=5\r\nRateLimit: \"resolvers\";r=0;t=243\r\n",
    )]);
    let unavailable = serve(&[("503 Service Unavailable", "Retry-After: 243\r\n")]);
    assert_eq!(wait_after(rate_limited), Some(Duration::from_secs(243)));
    assert_eq!(wait_after(multi_rate_limit), Some(Duration::from_secs(243)));
    assert_eq!(wait_after(unavailable), None);
}

#[test]
fn waits_for_the_longer_of_growing_delay_and_rate_limit() {
    let wait_seconds = |attempt, rate_limit_seconds: Option<u64>| {
        wait_before_retry(
            rate_limit_seconds.map(Duration::from_secs),
            attempt,
            Duration::from_secs(10),
        )
        .as_secs()
    };
    assert_eq!(wait_seconds(1, None), 10);
    assert_eq!(wait_seconds(2, None), 20);
    assert_eq!(wait_seconds(2, Some(243)), 243);
    assert_eq!(wait_seconds(2, Some(15)), 20);
}

#[test]
fn retries_every_connection_failure_except_an_invalid_certificate() {
    let is_temporary =
        |err: std::io::Error| RequestError::from_ureq(ureq::Error::Io(err), None).is_temporary;
    let untrusted = rustls::Error::InvalidCertificate(rustls::CertificateError::UnknownIssuer);
    let alert = rustls::Error::AlertReceived(rustls::AlertDescription::InternalError);
    assert!(!is_temporary(std::io::Error::other(untrusted)));
    assert!(is_temporary(std::io::Error::other(alert)));
    assert!(is_temporary(std::io::Error::other(
        rustls::Error::DecryptError
    )));
    assert!(is_temporary(std::io::ErrorKind::ConnectionReset.into()));
    // A firewall that blocks the connection.
    assert!(is_temporary(std::io::ErrorKind::PermissionDenied.into()));

    for (kind, message) in [
        (
            std::io::ErrorKind::PermissionDenied,
            "password authentication failed",
        ),
        (std::io::ErrorKind::Other, "no acceptable auth methods"),
        (std::io::ErrorKind::InvalidInput, "invalid username"),
        (std::io::ErrorKind::InvalidInput, "invalid password"),
    ] {
        let req_err = RequestError::from_ureq(
            ureq::Error::Io(std::io::Error::new(kind, message)),
            Some("socks5://127.0.0.1:1080"),
        );
        assert!(!req_err.is_temporary, "{message}");
        assert!(req_err.is_refused_proxy_login, "{message}");
    }
}

#[test]
fn gives_up_after_the_last_attempt() {
    let url = serve(&[
        ("503 Service Unavailable", "Content-Length: 0\r\n"),
        ("503 Service Unavailable", "Content-Length: 0\r\n"),
        ("503 Service Unavailable", "Content-Length: 0\r\n"),
        ("200 OK", "Content-Length: 100\r\n"),
    ]);
    assert_eq!(
        find_loopback_problems(&[download("a.zip", url, 100)]),
        ["a.zip: pinned 100 bytes, server answered HTTP 503 Service Unavailable"]
    );
}

#[test]
fn follows_a_redirect_to_the_size() {
    let url = serve(&[
        ("302 Found", "Location: /moved.zip\r\nContent-Length: 5\r\n"),
        ("200 OK", "Content-Length: 100\r\n"),
    ]);
    assert_eq!(
        find_loopback_problems(&[download("a.zip", url, 100)]),
        Vec::<String>::new()
    );
}

#[test]
fn reports_unusable_redirects_without_retrying() {
    // A retry would find the ports closed and report a failed request instead of the redirect.
    let looping = serve(&[("302 Found", "Location: /archive.zip\r\n"); MAX_REDIRECTS + 1]);
    let without_location = serve(&[("302 Found", "")]);
    let to_invalid_url = serve(&[("302 Found", "Location: ftp://127.0.0.1/a.zip\r\n")]);
    let downloads = [
        download("a.zip", looping, 100),
        download("b.zip", without_location, 100),
        download("c.zip", to_invalid_url, 100),
    ];
    assert_eq!(
        find_loopback_problems(&downloads),
        [
            "a.zip: pinned 100 bytes, server redirected more than 10 times",
            "b.zip: pinned 100 bytes, server answered HTTP 302 Found without a valid Location",
            "c.zip: pinned 100 bytes, request failed: Unsafe model path: ftp://127.0.0.1/a.zip.",
        ]
    );
}

#[test]
fn resolves_the_proxy_for_every_hop() {
    // Nothing answers at the redirect target itself, so the size can only come from the proxy.
    let url = serve(&[("302 Found", "Location: http://localhost:9/archive.zip\r\n")]);
    let proxy = proxy_settings(&serve(&[("200 OK", "Content-Length: 100\r\n")]));
    assert_eq!(
        find_proxied_problems(&[download("a.zip", url, 100)], proxy),
        Vec::<String>::new()
    );
}

#[test]
fn reports_a_proxy_failure_without_credentials() {
    let proxy = proxy_settings(&serve(&[DROPPED; MAX_ATTEMPTS as usize]));
    let problems = find_proxied_problems(
        &[download("a.zip", "http://localhost:9/archive.zip", 100)],
        proxy,
    );
    assert_eq!(problems.len(), 1);
    assert!(problems[0].contains("via proxy http://127.0.0.1:"));
    assert!(!problems[0].contains("alice") && !problems[0].contains("s3cr3t"));
}

#[test]
fn stops_after_a_refused_proxy_login() {
    const REFUSED: (&str, &str) = ("407 Proxy Authentication Required", "");
    let downloads: Vec<_> = (0..=2 * MAX_CONCURRENT_REQUESTS)
        .map(|index| {
            download(
                &format!("{index}.zip"),
                "http://localhost:9/archive.zip",
                100,
            )
        })
        .collect();
    for (single_proxy, batch_proxy, refusal) in [
        (
            proxy_settings(&serve(&[REFUSED])),
            proxy_settings(&serve(&[REFUSED; MAX_CONCURRENT_REQUESTS])),
            "HTTP 407",
        ),
        (
            refuse_socks5_logins(1),
            refuse_socks5_logins(MAX_CONCURRENT_REQUESTS),
            "password authentication failed",
        ),
        (
            refuse_socks5_auth_methods(1),
            refuse_socks5_auth_methods(MAX_CONCURRENT_REQUESTS),
            "no acceptable auth methods",
        ),
    ] {
        // The single-download proxy closes its port after one connection, so a retry would report
        // a failed connection instead of the refusal.
        let single_problems = find_proxied_problems(&downloads[..1], single_proxy);
        assert_eq!(single_problems.len(), 1);
        assert!(
            single_problems[0].contains(refusal),
            "{}",
            single_problems[0]
        );

        let problems = find_proxied_problems(&downloads, batch_proxy);
        let (first_batch, rest) = problems.split_at(MAX_CONCURRENT_REQUESTS);
        assert!(
            first_batch.iter().any(|problem| problem.contains(refusal)),
            "{first_batch:?}"
        );
        for (item, problem) in downloads[..MAX_CONCURRENT_REQUESTS].iter().zip(first_batch) {
            assert!(
                problem.contains(refusal) || *problem == describe_unchecked(item),
                "{problem}"
            );
        }
        let unchecked: Vec<_> = downloads[MAX_CONCURRENT_REQUESTS..]
            .iter()
            .map(describe_unchecked)
            .collect();
        assert_eq!(rest, unchecked);
    }
}

#[test]
fn aborts_in_flight_check_when_login_is_refused() {
    let downloader = ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5));
    let serve_and_flag = |status: &'static str,
                          headers: &'static str,
                          flag: Arc<AtomicBool>|
     -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&requests);
        thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                let _ = read_request(&stream);
                counter.fetch_add(1, Ordering::SeqCst);
                flag.store(true, Ordering::Release);
                write_response(&mut stream, status, headers);
            }
        });
        (format!("http://{addr}/archive.zip"), requests)
    };

    // Already refused before the first request: no connection is opened.
    let already_refused = Arc::new(AtomicBool::new(true));
    let (url, requests) = serve_and_flag(
        "200 OK",
        "Content-Length: 100\r\n",
        Arc::clone(&already_refused),
    );
    let item = download("already-refused.zip", url, 100);
    assert_eq!(
        find_problem(
            &downloader,
            &item,
            Duration::from_secs(60),
            &already_refused
        ),
        Some(describe_unchecked(&item))
    );
    assert_eq!(requests.load(Ordering::SeqCst), 0);

    // Refused before a redirect hop: hop 1 is never requested.
    let before_redirect = Arc::new(AtomicBool::new(false));
    let (url, requests) = serve_and_flag(
        "302 Found",
        "Location: /moved.zip\r\n",
        Arc::clone(&before_redirect),
    );
    let item = download("redirect.zip", url, 100);
    assert_eq!(
        find_problem(
            &downloader,
            &item,
            Duration::from_secs(60),
            &before_redirect
        ),
        Some(describe_unchecked(&item))
    );
    assert_eq!(requests.load(Ordering::SeqCst), 1);

    // Refused before retry sleep: returns immediately without sleeping or retrying.
    let before_retry = Arc::new(AtomicBool::new(false));
    let (url, requests) = serve_and_flag(
        "503 Service Unavailable",
        "Content-Length: 0\r\n",
        Arc::clone(&before_retry),
    );
    let item = download("retry.zip", url, 100);
    assert_eq!(
        find_problem(&downloader, &item, Duration::from_secs(60), &before_retry),
        Some(describe_unchecked(&item))
    );
    assert_eq!(requests.load(Ordering::SeqCst), 1);
}
