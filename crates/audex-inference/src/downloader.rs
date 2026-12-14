//! Isolated synchronous HTTPS model downloader for explicit user-initiated downloads only.
//!
//! Audio capture and transcription paths must never import or invoke this module.

use std::time::Duration;

use thiserror::Error;
use ureq::Agent;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

/// Default TCP/TLS connection timeout for user-initiated model downloads.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);

/// Errors returned by [`ModelDownloader`].
#[derive(Debug, Error)]
pub enum DownloadError {
    /// Underlying HTTP/TLS transport failure.
    #[error("model download HTTP error: {0}")]
    Http(#[from] Box<ureq::Error>),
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downloader_constructs_without_network_io() {
        let client = ModelDownloader::default();
        assert_eq!(client.connect_timeout(), DEFAULT_CONNECT_TIMEOUT);
        let _ = client.agent();
    }
}
