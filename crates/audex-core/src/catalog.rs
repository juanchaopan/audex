//! Pinned local ONNX model catalog metadata and manifest helpers.
//!
//! Full MVP model catalog entries are populated during implementation; this module
//! establishes the pure-domain manifest types and JSON serialization boundary.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Metadata for a single SHA-256 verified ONNX model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifactSpec {
    /// Relative path inside `%LOCALAPPDATA%\Audex\models\<profile_id>\`.
    pub relative_path: String,
    /// Expected lowercase hexadecimal SHA-256 digest.
    pub sha256: String,
    /// Expected size in bytes.
    pub size_bytes: u64,
}

/// Errors produced when parsing or serializing catalog manifests.
#[derive(Debug, Error)]
pub enum CatalogError {
    /// Underlying JSON deserialization or serialization error.
    #[error("catalog manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl ModelArtifactSpec {
    /// Parses a [`ModelArtifactSpec`] from JSON.
    pub fn from_json(input: &str) -> Result<Self, CatalogError> {
        Ok(serde_json::from_str(input)?)
    }

    /// Serializes a [`ModelArtifactSpec`] to compact JSON.
    pub fn to_json(&self) -> Result<String, CatalogError> {
        Ok(serde_json::to_string(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_artifact_spec_round_trips_json() {
        let spec = ModelArtifactSpec {
            relative_path: "silero_vad_v6.3.onnx".to_owned(),
            sha256: "0".repeat(64),
            size_bytes: 2_300_000,
        };
        let encoded = spec.to_json().expect("serialize artifact spec");
        let decoded = ModelArtifactSpec::from_json(&encoded).expect("deserialize artifact spec");
        assert_eq!(decoded, spec);
    }
}
