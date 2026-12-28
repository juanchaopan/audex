//! Test-only check that pinned CUDA archive sizes match what the official servers report.
//!
//! The installer rejects an archive whose size differs from its pin, so a wrong pin makes the
//! runtime pack impossible to install. Only the servers know the real sizes, so the check of the
//! shipped pins needs the network: it is ignored by default and run by `task check-cuda-pins`.
//! It sends `HEAD` requests only and never downloads an archive.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use audex_core::hardware::{CUDA_RUNTIME_ARCHIVES, CudaRuntimeArchiveSpec};

use crate::downloader::ModelDownloader;

const MAX_ATTEMPTS: u32 = 3;

struct RequestError {
    message: String,
    is_temporary: bool,
}

/// Asks the server once for the size of the file at `url`.
fn request_size(downloader: &ModelDownloader, url: &str) -> Result<u64, RequestError> {
    let response = downloader
        .agent()
        .head(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|err| RequestError {
            message: format!("request failed: {err}"),
            is_temporary: true,
        })?;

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
        .ok_or_else(|| RequestError {
            message: "server reported no valid Content-Length".to_owned(),
            is_temporary: false,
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

/// Compares every pinned size with the published one and returns one line per problem.
fn find_size_problems(
    downloader: &ModelDownloader,
    archives: &[CudaRuntimeArchiveSpec],
    retry_delay: Duration,
) -> Vec<String> {
    thread::scope(|scope| {
        let requests: Vec<_> = archives
            .iter()
            .map(|archive| {
                scope.spawn(move || published_size(downloader, archive.url, retry_delay))
            })
            .collect();

        archives
            .iter()
            .zip(requests)
            .filter_map(|(archive, request)| {
                let (file, pinned) = (archive.file_name, archive.size_bytes);
                match request.join().expect("size request thread") {
                    Ok(published) if published == pinned => None,
                    Ok(published) => Some(format!(
                        "{file}: pinned {pinned} bytes, server reports {published} bytes"
                    )),
                    Err(message) => Some(format!("{file}: pinned {pinned} bytes, {message}")),
                }
            })
            .collect()
    })
}

#[test]
#[ignore = "needs the network; run with `task check-cuda-pins`"]
fn pinned_sizes_match_official_servers() {
    let problems = find_size_problems(
        &ModelDownloader::default(),
        CUDA_RUNTIME_ARCHIVES,
        Duration::from_secs(1),
    );
    assert!(
        problems.is_empty(),
        "{} of {} pinned CUDA archives failed the size check:\n{}",
        problems.len(),
        CUDA_RUNTIME_ARCHIVES.len(),
        problems.join("\n")
    );
}

/// Serves one `(status, headers)` response per connection, then closes the port, so a request
/// beyond the expected ones fails to connect. Returns the URL to request.
fn serve(responses: &'static [(&'static str, &'static str)]) -> &'static str {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    thread::spawn(move || {
        for (status, headers) in responses {
            let (mut stream, _) = listener.accept().expect("accept");
            let request: Vec<String> = BufReader::new(&stream)
                .lines()
                .map(|line| line.expect("read request").to_ascii_lowercase())
                .take_while(|line| !line.is_empty())
                .collect();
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
    Box::leak(format!("http://{addr}/archive.zip").into_boxed_str())
}

fn archive(file_name: &'static str, url: &'static str, size_bytes: u64) -> CudaRuntimeArchiveSpec {
    CudaRuntimeArchiveSpec {
        id: file_name,
        display_name: file_name,
        version: "1.0",
        file_name,
        url,
        size_bytes,
        sha256: "",
    }
}

fn find_loopback_problems(archives: &[CudaRuntimeArchiveSpec]) -> Vec<String> {
    find_size_problems(
        &ModelDownloader::new_for_loopback_http_tests(Duration::from_secs(5)),
        archives,
        Duration::from_millis(1),
    )
}

#[test]
fn accepts_matching_sizes() {
    let url_a = serve(&[("200 OK", "Content-Length: 100\r\n")]);
    let url_b = serve(&[("200 OK", "Content-Length: 200\r\n")]);
    let archives = [archive("a.zip", url_a, 100), archive("b.zip", url_b, 200)];
    assert_eq!(find_loopback_problems(&archives), Vec::<String>::new());
}

#[test]
fn reports_every_wrong_size_even_when_the_total_is_right() {
    let url_a = serve(&[("200 OK", "Content-Length: 100\r\n")]);
    let url_b = serve(&[("200 OK", "Content-Length: 200\r\n")]);
    let archives = [archive("a.zip", url_a, 101), archive("b.zip", url_b, 199)];
    assert_eq!(
        find_loopback_problems(&archives),
        [
            "a.zip: pinned 101 bytes, server reports 100 bytes",
            "b.zip: pinned 199 bytes, server reports 200 bytes",
        ]
    );
}

#[test]
fn reports_a_missing_content_length() {
    let archives = [archive("a.zip", serve(&[("200 OK", "")]), 100)];
    assert_eq!(
        find_loopback_problems(&archives),
        ["a.zip: pinned 100 bytes, server reported no valid Content-Length"]
    );
}

#[test]
fn reports_not_found_without_retrying() {
    // A retry would find the port closed and report a failed request instead of the status.
    let url = serve(&[("404 Not Found", "Content-Length: 100\r\n")]);
    assert_eq!(
        find_loopback_problems(&[archive("a.zip", url, 100)]),
        ["a.zip: pinned 100 bytes, server answered HTTP 404 Not Found"]
    );
}

#[test]
fn recovers_from_a_temporary_server_error() {
    let url = serve(&[
        ("503 Service Unavailable", "Content-Length: 0\r\n"),
        ("200 OK", "Content-Length: 100\r\n"),
    ]);
    assert_eq!(
        find_loopback_problems(&[archive("a.zip", url, 100)]),
        Vec::<String>::new()
    );
}
