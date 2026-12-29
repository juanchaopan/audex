//! Test-only check that every pinned download exists on its server with the pinned size.
//!
//! It covers the files of the model catalog and the CUDA runtime archives. A pinned address that
//! the server does not serve, or a pinned size that differs from the real one, makes the download
//! fail for every user. Only the servers know the real addresses and sizes, so the check of the
//! shipped pins needs the network: it is ignored by default and run by `task check-pins`. It
//! reaches the servers the way the application's downloads do, through the same proxy settings and
//! redirects, but sends `HEAD` requests only and never downloads a file.

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use audex_core::catalog::default_catalog;
use audex_core::hardware::CUDA_RUNTIME_ARCHIVES;

use crate::downloader::{
    MAX_REDIRECTS, ModelDownloader, classify_ureq_error, is_followed_redirect, resolve_redirect_url,
};
use crate::proxy::EnvProxyConfig;

const MAX_ATTEMPTS: u32 = 3;

/// Most downloads share one host, which may rate-limit a client that asks for all of them at once.
const MAX_CONCURRENT_REQUESTS: usize = 8;

/// One file the application downloads from a pinned address.
struct PinnedDownload {
    /// Name that identifies the file in failure messages.
    label: String,
    url: String,
    size_bytes: u64,
}

struct RequestError {
    message: String,
    is_temporary: bool,
}

impl RequestError {
    fn permanent(message: String) -> Self {
        Self {
            message,
            is_temporary: false,
        }
    }
}

/// Sends one `HEAD` request to `url` without following redirects.
fn send_head(
    downloader: &ModelDownloader,
    url: &str,
    hop: usize,
) -> Result<ureq::http::Response<ureq::Body>, RequestError> {
    let (agent, proxy) = downloader
        .agent_for_hop(url, hop, &AtomicBool::new(false))
        .map_err(|err| RequestError::permanent(format!("request failed: {err}")))?;
    agent
        .head(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|err| {
            // Connection trouble can pass; an invalid URL or proxy setting fails every time.
            let is_temporary = matches!(
                err,
                ureq::Error::Io(_)
                    | ureq::Error::Timeout(_)
                    | ureq::Error::Protocol(_)
                    | ureq::Error::HostNotFound
                    | ureq::Error::ConnectionFailed
                    | ureq::Error::ConnectProxyFailed(_)
            );
            let err = classify_ureq_error(err, proxy.as_deref());
            RequestError {
                message: format!("request failed: {err}"),
                is_temporary,
            }
        })
}

/// Asks once for the size of the file at `url`, following redirects.
fn request_size(downloader: &ModelDownloader, url: &str) -> Result<u64, RequestError> {
    let mut current_url = url.to_owned();
    for hop in 0..=MAX_REDIRECTS {
        let response = send_head(downloader, &current_url, hop)?;
        let status = response.status();
        if !is_followed_redirect(status.as_u16()) {
            return size_from_response(&response);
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

/// Reads the file size from the final response.
fn size_from_response(response: &ureq::http::Response<ureq::Body>) -> Result<u64, RequestError> {
    let status = response.status();
    if !status.is_success() {
        return Err(RequestError {
            message: format!("server answered HTTP {status}"),
            is_temporary: status.is_server_error() || status.as_u16() == 429,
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

/// Asks for the size of the file at `url`, retrying temporary failures with a growing delay.
fn published_size(
    downloader: &ModelDownloader,
    url: &str,
    retry_delay: Duration,
) -> Result<u64, String> {
    let mut attempt = 1;
    loop {
        match request_size(downloader, url) {
            Err(err) if err.is_temporary && attempt < MAX_ATTEMPTS => {
                thread::sleep(retry_delay * attempt);
                attempt += 1;
            }
            result => return result.map_err(|err| err.message),
        }
    }
}

/// Compares one pinned size with the published one and describes the problem, if there is one.
fn find_size_problem(
    downloader: &ModelDownloader,
    download: &PinnedDownload,
    retry_delay: Duration,
) -> Option<String> {
    let PinnedDownload {
        label,
        url,
        size_bytes,
    } = download;
    match published_size(downloader, url, retry_delay) {
        Ok(published) if published == *size_bytes => None,
        Ok(published) => Some(format!(
            "{label}: pinned {size_bytes} bytes, server reports {published} bytes"
        )),
        Err(message) => Some(format!("{label}: pinned {size_bytes} bytes, {message}")),
    }
}

/// Checks every download and returns one line per problem, in the order of `downloads`.
fn find_size_problems(
    downloader: &ModelDownloader,
    downloads: &[PinnedDownload],
    retry_delay: Duration,
) -> Vec<String> {
    let next_index = AtomicUsize::new(0);
    let check_remaining = || {
        let mut problems = Vec::new();
        loop {
            let index = next_index.fetch_add(1, Ordering::Relaxed);
            let Some(download) = downloads.get(index) else {
                return problems;
            };
            if let Some(problem) = find_size_problem(downloader, download, retry_delay) {
                problems.push((index, problem));
            }
        }
    };

    let mut problems: Vec<_> = thread::scope(|scope| {
        let workers: Vec<_> = (0..MAX_CONCURRENT_REQUESTS)
            .map(|_| scope.spawn(check_remaining))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("size check worker"))
            .collect()
    });
    problems.sort_unstable();
    problems.into_iter().map(|(_, problem)| problem).collect()
}

/// Lists every model catalog file and every CUDA runtime archive.
fn pinned_downloads() -> Vec<PinnedDownload> {
    let model_files = default_catalog().iter().flat_map(|profile| {
        profile.files.iter().map(|file| PinnedDownload {
            label: format!("{}/{}", profile.id, file.relative_path),
            url: file.download_url(profile),
            size_bytes: file.size_bytes,
        })
    });
    let cuda_archives = CUDA_RUNTIME_ARCHIVES.iter().map(|archive| PinnedDownload {
        label: archive.file_name.to_owned(),
        url: archive.url.to_owned(),
        size_bytes: archive.size_bytes,
    });
    model_files.chain(cuda_archives).collect()
}

#[test]
#[ignore = "needs the network; run with `task check-pins`"]
fn pinned_downloads_match_servers() {
    let downloads = pinned_downloads();
    let problems = find_size_problems(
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
    let is_listed = |url: &str, size_bytes: u64| {
        downloads
            .iter()
            .any(|download| download.url == url && download.size_bytes == size_bytes)
    };

    let mut pin_count = CUDA_RUNTIME_ARCHIVES.len();
    for profile in default_catalog() {
        pin_count += profile.files.len();
        for file in profile.files {
            assert!(
                is_listed(&file.download_url(profile), file.size_bytes),
                "{}/{} is not checked",
                profile.id,
                file.relative_path
            );
        }
    }
    for archive in CUDA_RUNTIME_ARCHIVES {
        assert!(
            is_listed(archive.url, archive.size_bytes),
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
/// itself, whatever its target.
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
                stream
                    .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    .expect("accept tunnel");
                request = read_request(&stream);
            }
            // A failed assertion drops the connection, which the client reports as a problem.
            assert!(request[0].starts_with("head "));
            assert!(request.contains(&"accept-encoding: identity".to_owned()));
            write!(
                stream,
                "HTTP/1.1 {status}\r\n{headers}Connection: close\r\n\r\n"
            )
            .expect("write response");
        }
    });
    format!("http://{addr}/archive.zip")
}

/// Reads the request line and headers, in lower case.
fn read_request(stream: &TcpStream) -> Vec<String> {
    BufReader::new(stream)
        .lines()
        .map(|line| line.expect("read request").to_ascii_lowercase())
        .take_while(|line| !line.is_empty())
        .collect()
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

fn download(label: &str, url: impl Into<String>, size_bytes: u64) -> PinnedDownload {
    PinnedDownload {
        label: label.to_owned(),
        url: url.into(),
        size_bytes,
    }
}

fn find_loopback_problems(downloads: &[PinnedDownload]) -> Vec<String> {
    find_proxied_problems(downloads, EnvProxyConfig::default())
}

fn find_proxied_problems(downloads: &[PinnedDownload], proxy: EnvProxyConfig) -> Vec<String> {
    find_size_problems(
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
fn checks_more_downloads_than_workers_in_order() {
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
    let url_a = serve(&[
        ("503 Service Unavailable", "Content-Length: 0\r\n"),
        ("200 OK", "Content-Length: 100\r\n"),
    ]);
    let url_b = serve(&[
        ("429 Too Many Requests", "Content-Length: 0\r\n"),
        ("200 OK", "Content-Length: 100\r\n"),
    ]);
    let url_c = serve(&[DROPPED, ("200 OK", "Content-Length: 100\r\n")]);
    let downloads = [
        download("server-error.zip", url_a, 100),
        download("rate-limit.zip", url_b, 100),
        download("dropped.zip", url_c, 100),
    ];
    assert_eq!(find_loopback_problems(&downloads), Vec::<String>::new());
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
