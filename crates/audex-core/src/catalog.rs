//! Pinned local ONNX model catalog metadata, execution provider policy, and manifest helpers.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::{AppConfig, ListeningMode, ModelTier};
use crate::fs_util::write_file_atomic;
use crate::storage::validate_filename;

/// Manifest filename stored inside each installed profile directory under
/// `%LOCALAPPDATA%\Audex\models\<profile_id>\`.
pub const MANIFEST_FILE_NAME: &str = "manifest.json";

/// Pinned catalog ID for the required Silero VAD model.
pub const SILERO_VAD_PROFILE_ID: &str = "silero-vad-v6.3";

/// Default active ASR profile ID for new V2 configurations.
pub const DEFAULT_ASR_PROFILE_ID: &str = "streaming-bilingual-zh-en";

/// Pinned catalog ID for NVIDIA Parakeet-TDT 0.6B v2 (English, INT8).
pub const PARAKEET_TDT_V2_PROFILE_ID: &str = "parakeet-tdt-0.6b-v2-int8";

/// Pinned catalog ID for NVIDIA Parakeet-TDT 0.6B v3 (Multilingual EU+EN, INT8).
pub const PARAKEET_TDT_V3_PROFILE_ID: &str = "parakeet-tdt-0.6b-v3-int8";

/// Pinned catalog ID for Whisper Base FP32 GPU (99 languages).
pub const WHISPER_FP32_PROFILE_ID: &str = "whisper-base-fp32-gpu";

/// Pinned catalog ID for NVIDIA Canary 1B v2 (English + EU, INT8).
pub const CANARY_1B_V2_PROFILE_ID: &str = "canary-1b-v2-int8";

/// Pinned catalog ID for Distil-Whisper Large v3.5 FP32 GPU (English).
pub const DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID: &str = "distil-whisper-large-v3.5-fp32-gpu";

/// Pinned catalog ID for Whisper Large v3 FP32 GPU (100 languages).
pub const WHISPER_LARGE_V3_FP32_PROFILE_ID: &str = "whisper-large-v3-fp32-gpu";

/// Pinned catalog ID for the optional dual-channel multi-speaker diarization pack.
/// Retained as `"remote-diarization-pack"` so existing local model caches remain valid.
pub const REMOTE_DIARIZATION_PROFILE_ID: &str = "remote-diarization-pack";

/// Pinned catalog ID for the optional 2-speaker overlap separation model.
pub const OVERLAP_SEPARATION_PROFILE_ID: &str = "overlap-convtasnet";

/// Functional category of a pinned catalog model profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Voice activity detection model (`Silero VAD`).
    Vad,
    /// Automatic speech recognition model.
    Asr,
    /// Speaker segmentation and embedding pack.
    Diarization,
    /// Two-speaker overlapping speech separation model.
    OverlapSeparation,
}

/// Inference cadence and execution pattern disclosed to users in the catalog UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeedMode {
    /// Incremental streaming inference emitting live partial updates.
    Streaming,
    /// Utterance-chunked inference running after speech pauses or window boundaries.
    Chunked,
    /// Sliding-window inference (speaker diarization).
    Windowed,
    /// On-demand inference gated by detected 2-speaker overlap windows.
    OverlapGated,
}

impl SpeedMode {
    /// Returns a concise English label suitable for UI tables.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Streaming => "Streaming",
            Self::Chunked => "Chunked",
            Self::Windowed => "Windowed",
            Self::OverlapGated => "Overlap-gated",
        }
    }
}

impl fmt::Display for SpeedMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Preferred ONNX Runtime execution provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// Automatically choose the best supported provider per model profile.
    #[default]
    Auto,
    /// Vendor-neutral Windows GPU execution via `DirectML`.
    #[serde(rename = "directml")]
    DirectMl,
    /// Opt-in NVIDIA `CUDA` execution provider (falls back to CPU when unavailable).
    Cuda,
    /// Pure CPU execution (`0 MB` GPU VRAM).
    Cpu,
}

impl ExecutionProvider {
    /// Returns the canonical serialized identifier (`auto`, `directml`, `cuda`, `cpu`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectMl => "directml",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }

    /// Returns a concise human-readable label for UI dropdowns and logs.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::DirectMl => "DirectML",
            Self::Cuda => "CUDA",
            Self::Cpu => "CPU",
        }
    }
}

impl fmt::Display for ExecutionProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

/// Static pinned specification for one file inside a catalog model profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFileSpec {
    /// Local relative filename under `%LOCALAPPDATA%\Audex\models\<profile_id>\`.
    pub relative_path: &'static str,
    /// Relative path inside the Hugging Face repository, or a full `https://` release URL.
    pub download_path: &'static str,
    /// Pinned lowercase 64-char hex SHA-256 digest verified during download and offline import.
    pub sha256: &'static str,
    /// Exact expected file size in bytes.
    pub size_bytes: u64,
}

impl ModelFileSpec {
    /// Resolves the canonical HTTPS download URL for this file within `profile`.
    pub fn download_url(&self, profile: &ModelProfileSpec) -> String {
        if self.download_path.starts_with("https://") {
            self.download_path.to_owned()
        } else {
            format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                profile.hf_repo, profile.hf_revision, self.download_path
            )
        }
    }
}

/// Pinned catalog entry describing one downloadable local ONNX model or add-on pack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelProfileSpec {
    /// Stable catalog identifier stored in `config.toml` and `manifest.json`.
    pub id: &'static str,
    /// Concise English display name shown in the tray tooltip and Settings catalog.
    pub display_name: &'static str,
    /// Model category (`vad`, `asr`, `diarization`, `overlap_separation`).
    pub kind: ModelKind,
    /// Hardware VRAM tier for ASR profiles (`None` for system/add-on packs).
    pub tier: Option<ModelTier>,
    /// Human-readable tier and VRAM disclosure string.
    pub vram_label: &'static str,
    /// Inference speed category.
    pub speed_mode: SpeedMode,
    /// Detailed speed mode label shown in the catalog UI.
    pub speed_label: &'static str,
    /// Supported language summary shown in the catalog UI.
    pub languages: &'static str,
    /// Approximate on-disk footprint in megabytes.
    pub disk_size_mb: f32,
    /// Upstream Hugging Face or GitHub repository identifier.
    pub hf_repo: &'static str,
    /// Pinned upstream revision/tag.
    pub hf_revision: &'static str,
    /// Upstream model license summary.
    pub license: &'static str,
    /// Optional third-party attribution notice shown in the catalog UI.
    pub attribution_note: Option<&'static str>,
    /// Default execution provider when `ExecutionProvider::Auto` is active.
    pub default_ep: ExecutionProvider,
    /// Required files belonging to this profile.
    pub files: &'static [ModelFileSpec],
}

impl ModelProfileSpec {
    /// Returns the total expected on-disk size in bytes across all files in this profile.
    pub fn total_size_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0_u64, |acc, file| acc.saturating_add(file.size_bytes))
    }
}

/// Metadata for a single SHA-256 verified ONNX model artifact on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifactSpec {
    /// Relative path inside `%LOCALAPPDATA%\Audex\models\<profile_id>\`.
    pub relative_path: String,
    /// Verified lowercase hexadecimal SHA-256 digest (64 hex chars).
    pub sha256: String,
    /// Verified file size in bytes.
    pub size_bytes: u64,
}

/// Manifest stored as `manifest.json` inside each installed model profile directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledModelManifest {
    /// Pinned catalog profile ID.
    pub profile_id: String,
    /// Upstream repository revision recorded when installed.
    pub hf_revision: String,
    /// Verified artifacts present in the profile directory.
    pub files: Vec<ModelArtifactSpec>,
}

/// Errors produced when parsing, validating, or persisting catalog manifests.
#[derive(Debug, Error)]
pub enum CatalogError {
    /// Underlying JSON deserialization or serialization error.
    #[error("catalog manifest JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Filesystem I/O failure while reading or writing a manifest.
    #[error("catalog manifest I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Manifest failed domain integrity validation.
    #[error("invalid model manifest: {reason}")]
    InvalidManifest { reason: String },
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

    /// Validates that the artifact path is a safe single relative filename and the digest is
    /// a lowercase 64-character hexadecimal SHA-256 string.
    pub fn validate(&self) -> Result<(), CatalogError> {
        validate_filename(&self.relative_path).map_err(|err| CatalogError::InvalidManifest {
            reason: format!(
                "unsafe artifact relative_path '{}': {err}",
                self.relative_path
            ),
        })?;
        if !is_valid_sha256_hex(&self.sha256) {
            return Err(CatalogError::InvalidManifest {
                reason: format!(
                    "artifact '{}' has invalid SHA-256 hex digest",
                    self.relative_path
                ),
            });
        }
        Ok(())
    }
}

impl InstalledModelManifest {
    /// Validates that the manifest references a known catalog profile, non-empty revision,
    /// and unique valid SHA-256 artifact records.
    pub fn validate(&self) -> Result<(), CatalogError> {
        if find_profile(&self.profile_id).is_none() {
            return Err(CatalogError::InvalidManifest {
                reason: format!("unknown catalog profile '{}'", self.profile_id),
            });
        }
        if self.hf_revision.trim().is_empty() {
            return Err(CatalogError::InvalidManifest {
                reason: "hf_revision cannot be empty".to_owned(),
            });
        }
        if self.files.is_empty() {
            return Err(CatalogError::InvalidManifest {
                reason: "manifest must contain at least one verified artifact".to_owned(),
            });
        }
        let mut seen_paths = HashSet::with_capacity(self.files.len());
        for file in &self.files {
            file.validate()?;
            let normalized = file.relative_path.to_ascii_lowercase();
            if !seen_paths.insert(normalized) {
                return Err(CatalogError::InvalidManifest {
                    reason: format!("duplicate artifact entry '{}'", file.relative_path),
                });
            }
        }
        Ok(())
    }

    /// Validates this manifest against a pinned [`ModelProfileSpec`], ensuring every required
    /// file is present without duplicates or extras and matches its pinned 64-char SHA-256 digest.
    pub fn validate_against_profile(&self, profile: &ModelProfileSpec) -> Result<(), CatalogError> {
        self.validate()?;
        if self.profile_id != profile.id {
            return Err(CatalogError::InvalidManifest {
                reason: format!(
                    "manifest profile_id '{}' does not match expected profile '{}'",
                    self.profile_id, profile.id
                ),
            });
        }
        if self.files.len() != profile.files.len() {
            return Err(CatalogError::InvalidManifest {
                reason: format!(
                    "manifest for '{}' lists {} files, expected {}",
                    profile.id,
                    self.files.len(),
                    profile.files.len()
                ),
            });
        }
        for expected in profile.files {
            let Some(actual) = self
                .files
                .iter()
                .find(|entry| entry.relative_path == expected.relative_path)
            else {
                return Err(CatalogError::InvalidManifest {
                    reason: format!(
                        "manifest for '{}' is missing required artifact '{}'",
                        profile.id, expected.relative_path
                    ),
                });
            };
            if !is_valid_sha256_hex(expected.sha256) {
                return Err(CatalogError::InvalidManifest {
                    reason: format!(
                        "catalog profile '{}' artifact '{}' is missing a valid pinned SHA-256 digest",
                        profile.id, expected.relative_path
                    ),
                });
            }
            if actual.sha256 != expected.sha256 {
                return Err(CatalogError::InvalidManifest {
                    reason: format!(
                        "artifact '{}' SHA-256 mismatch for profile '{}'",
                        expected.relative_path, profile.id
                    ),
                });
            }
        }
        Ok(())
    }

    /// Parses and validates an [`InstalledModelManifest`] from JSON.
    pub fn from_json(input: &str) -> Result<Self, CatalogError> {
        let manifest: Self = serde_json::from_str(input)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validates and serializes an [`InstalledModelManifest`] to compact JSON.
    pub fn to_json(&self) -> Result<String, CatalogError> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }

    /// Validates and serializes an [`InstalledModelManifest`] to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, CatalogError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Loads and validates an [`InstalledModelManifest`] from disk.
    pub fn load_from_file(path: &Path) -> Result<Self, CatalogError> {
        let raw = fs::read_to_string(path).map_err(|source| CatalogError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json(&raw)
    }

    /// Validates and atomically persists an [`InstalledModelManifest`] to disk.
    pub fn save_to_file(&self, path: &Path) -> Result<(), CatalogError> {
        let serialized = self.to_json_pretty()?;
        write_file_atomic(path, serialized.as_bytes()).map_err(|(err_path, source)| {
            CatalogError::Io {
                path: err_path,
                source,
            }
        })
    }
}

/// Returns `true` when `digest` is a 64-character lowercase hexadecimal SHA-256 string.
pub fn is_valid_sha256_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Returns `true` when `revision` is a 40-character lowercase hexadecimal Git commit SHA.
pub fn is_valid_commit_sha(revision: &str) -> bool {
    revision.len() == 40
        && revision
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

const SILERO_VAD_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "silero_vad_16k_op15.onnx",
    download_path: "https://github.com/snakers4/silero-vad/raw/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad_16k_op15.onnx",
    sha256: "59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b",
    size_bytes: 1_250_932,
}];

const STREAMING_BILINGUAL_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "a8e0e4ec53810e433789b54a5c0134a7eaa2ffca595a6334d54c00da858841d3",
        size_bytes: 56_317,
    },
    ModelFileSpec {
        relative_path: "encoder-epoch-99-avg-1.int8.onnx",
        download_path: "encoder-epoch-99-avg-1.int8.onnx",
        sha256: "8fa764187a261844f859d7143ebaa563af5d10adfece4c18a8f414c88cba2a9b",
        size_bytes: 181_895_032,
    },
    ModelFileSpec {
        relative_path: "decoder-epoch-99-avg-1.int8.onnx",
        download_path: "decoder-epoch-99-avg-1.int8.onnx",
        sha256: "1a70c593d71e53f023f5f55b0b4cfff5055abb786ee3992e5f63dc2e273cc4fa",
        size_bytes: 13_091_040,
    },
    ModelFileSpec {
        relative_path: "joiner-epoch-99-avg-1.int8.onnx",
        download_path: "joiner-epoch-99-avg-1.int8.onnx",
        sha256: "1ed689c5ed19dbaa725d9d191bb4822b5f4855a39e1ffd28cbc1f340d25b2ee0",
        size_bytes: 3_228_404,
    },
];

const STREAMING_EN_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
        size_bytes: 5_048,
    },
    ModelFileSpec {
        relative_path: "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "563fde436d16cf7607cf408cd6b30909819d03162652ef389c2450ced3f45ac1",
        size_bytes: 71_083_163,
    },
    ModelFileSpec {
        relative_path: "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "98da299f471e38bb4e1a8df579b8cc9122d6039576a77e357b3c60f17dd83b02",
        size_bytes: 1_307_236,
    },
    ModelFileSpec {
        relative_path: "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "d944208d660d67c8d72cd2acaeac971fa5ceb8c80e76c1968148846fedd6e297",
        size_bytes: 259_335,
    },
];

const SENSE_VOICE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        size_bytes: 315_894,
    },
    ModelFileSpec {
        relative_path: "model.int8.onnx",
        download_path: "model.int8.onnx",
        sha256: "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
        size_bytes: 239_233_841,
    },
];

const MOONSHINE_BASE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model_int8.onnx",
        download_path: "onnx/encoder_model_int8.onnx",
        sha256: "4edb38db96b52ddee5a3b25d2211bb6394f9a9a2d95f67bce0e8c861da018a4d",
        size_bytes: 20_488_801,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged_int8.onnx",
        download_path: "onnx/decoder_model_merged_int8.onnx",
        sha256: "45febab0347ffbe1326459e092ae20a2cfda10ca33ab018b3c299247284de61b",
        size_bytes: 42_427_261,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "7b913404bdd039af4756783218af4440bc07fb7d6d8258d677e34f95b3ec416f",
        size_bytes: 3_761_754,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "fab7241d1e9fc6c2370c4c6dfb5da79bb54d67ed9ab6b507ac51d29d2abe01d1",
        size_bytes: 922,
    },
];

const WHISPER_BASE_INT8_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model_int8.onnx",
        download_path: "onnx/encoder_model_int8.onnx",
        sha256: "ca6177401f86a2c6b4dc5f7fc02fbca680678906bd0c22f6d89f0b80f124253f",
        size_bytes: 23_201_297,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged_int8.onnx",
        download_path: "onnx/decoder_model_merged_int8.onnx",
        sha256: "fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b",
        size_bytes: 53_693_315,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
        size_bytes: 2_480_466,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "f4d0608f7d918166da7edb3e188de5ef1bfe70d9802e785d271fd88111e9cf4b",
        size_bytes: 2_243,
    },
];

const PARAKEET_TDT_V2_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder-model.int8.onnx",
        download_path: "encoder-model.int8.onnx",
        sha256: "cae99be49f7c3534ca5325aa268a824cea7892041683d52e2827d6797b1da93f",
        size_bytes: 636_386_400,
    },
    ModelFileSpec {
        relative_path: "decoder_joint-model.int8.onnx",
        download_path: "decoder_joint-model.int8.onnx",
        sha256: "6f7419a468f5d001f29d80ff0fbaf11974232e92de5de69e98ac3b1598a527f4",
        size_bytes: 9_716_793,
    },
    ModelFileSpec {
        relative_path: "nemo128.onnx",
        download_path: "nemo128.onnx",
        sha256: "52a876971ab68a567d3654ae5790234601146ca2808381204e00fdc5b99a3c07",
        size_bytes: 138_778,
    },
    ModelFileSpec {
        relative_path: "vocab.txt",
        download_path: "vocab.txt",
        sha256: "ec182b70dd42113aff6c5372c75cac58c952443eb22322f57bbd7f53977d497d",
        size_bytes: 9_384,
    },
];

const PARAKEET_TDT_V3_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder-model.int8.onnx",
        download_path: "encoder-model.int8.onnx",
        sha256: "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09",
        size_bytes: 652_183_999,
    },
    ModelFileSpec {
        relative_path: "decoder_joint-model.int8.onnx",
        download_path: "decoder_joint-model.int8.onnx",
        sha256: "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70",
        size_bytes: 18_202_004,
    },
    ModelFileSpec {
        relative_path: "nemo128.onnx",
        download_path: "nemo128.onnx",
        sha256: "a9fde1486ebfcc08f328d75ad4610c67835fea58c73ba57e3209a6f6cf019e9f",
        size_bytes: 139_764,
    },
    ModelFileSpec {
        relative_path: "vocab.txt",
        download_path: "vocab.txt",
        sha256: "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
        size_bytes: 93_939,
    },
];

const WHISPER_BASE_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model.onnx",
        download_path: "onnx/encoder_model.onnx",
        sha256: "a9f3b752833b49e880dec91ee5b6d936112be7c3ea07c221024ba493439f46fe",
        size_bytes: 82_468_078,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged.onnx",
        download_path: "onnx/decoder_model_merged.onnx",
        sha256: "514903744bb1b45803ec571af99b31110491c6f77b0a154825866995fb124b73",
        size_bytes: 208_521_528,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
        size_bytes: 2_480_466,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "f4d0608f7d918166da7edb3e188de5ef1bfe70d9802e785d271fd88111e9cf4b",
        size_bytes: 2_243,
    },
];

const CANARY_1B_V2_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder-model.int8.onnx",
        download_path: "encoder-model.int8.onnx",
        sha256: "4d3fe1b34237036de8d59f22376a2f769b17db968eb5852b189987fe9e02f436",
        size_bytes: 859_612_949,
    },
    ModelFileSpec {
        relative_path: "decoder-model.int8.onnx",
        download_path: "decoder-model.int8.onnx",
        sha256: "feb2cf414fd7f791cc54d5921adea8121aa1cf07f1114de604b0ce186891d427",
        size_bytes: 190_306_760,
    },
    ModelFileSpec {
        relative_path: "nemo128.onnx",
        download_path: "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/5493f90c6c3e427f793f61f4529a9d4038c54ca6/nemo128.onnx",
        sha256: "52a876971ab68a567d3654ae5790234601146ca2808381204e00fdc5b99a3c07",
        size_bytes: 138_778,
    },
    ModelFileSpec {
        relative_path: "vocab.txt",
        download_path: "vocab.txt",
        sha256: "2c9efe6104fd29522ea27ce0e3aef5d37c690af4e5a4232e643e23ca403ffea3",
        size_bytes: 208_022,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "38664aad1ec1a5784f559d67399db364bbebd7987b100bd57abd1f3bae060a5f",
        size_bytes: 193,
    },
];

const DISTIL_WHISPER_LARGE_V3_5_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model.onnx",
        download_path: "onnx/encoder_model.onnx",
        sha256: "484baaed2f03c4e521650eba3f5228bd59728cbc18edb5aa1c5223a6b94ca491",
        size_bytes: 412_412,
    },
    ModelFileSpec {
        relative_path: "encoder_model.onnx_data",
        download_path: "onnx/encoder_model.onnx_data",
        sha256: "8983477ea590e9a4f5f755b5117a8d7f952da3dc28e993dea0594d7693d411da",
        size_bytes: 2_547_875_840,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged.onnx",
        download_path: "onnx/decoder_model_merged.onnx",
        sha256: "07fc7314b1023e589544e3790dcc763fe61d52b9aa886265185a1392f75eb657",
        size_bytes: 477_906_544,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b",
        size_bytes: 3_930_645,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "8c67ee5e5f6adac44af862b22b028f492ba56c2690b1568cf5ebd02b1415000f",
        size_bytes: 1_405,
    },
];

const WHISPER_LARGE_V3_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model.onnx",
        download_path: "onnx/encoder_model.onnx",
        sha256: "484baaed2f03c4e521650eba3f5228bd59728cbc18edb5aa1c5223a6b94ca491",
        size_bytes: 412_412,
    },
    ModelFileSpec {
        relative_path: "encoder_model.onnx_data",
        download_path: "onnx/encoder_model.onnx_data",
        sha256: "8983477ea590e9a4f5f755b5117a8d7f952da3dc28e993dea0594d7693d411da",
        size_bytes: 2_547_875_840,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged.onnx",
        download_path: "onnx/decoder_model_merged.onnx",
        sha256: "31c3d7df27dad36be97dc6f5396ae96fdc9eafa51f7a6de816beb2ce71757bad",
        size_bytes: 2_305_652,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged.onnx_data",
        download_path: "onnx/decoder_model_merged.onnx_data",
        sha256: "69700fe5f05cae25e834e9f226e678aebbc18af13c5526ad81829489c357515d",
        size_bytes: 3_626_086_400,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b",
        size_bytes: 3_930_645,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "a306bdf86d5f79595082755649214d8ba2b4e2cb2a7c124c6325c3acb7abf303",
        size_bytes: 1_288,
    },
];

const REMOTE_DIARIZATION_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "model.int8.onnx",
        download_path: "model.int8.onnx",
        sha256: "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        size_bytes: 1_540_506,
    },
    ModelFileSpec {
        relative_path: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        download_path: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        sha256: "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
        size_bytes: 39_593_762,
    },
];

const OVERLAP_CONVTASNET_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "convtasnet_16k.onnx",
    download_path: "convtasnet_16k.onnx",
    sha256: "22185d8e13bf5251c0eeab09e52099ac76c063cd9a5e5df1f5c242f535f6f151",
    size_bytes: 20_154_131,
}];

const CATALOG: &[ModelProfileSpec] = &[
    ModelProfileSpec {
        id: SILERO_VAD_PROFILE_ID,
        display_name: "Silero VAD v6.3 (VAD)",
        kind: ModelKind::Vad,
        tier: None,
        vram_label: "System (0 MB VRAM)",
        speed_mode: SpeedMode::Streaming,
        speed_label: "Streaming (32 ms)",
        languages: "Language-agnostic",
        disk_size_mb: 1.2,
        hf_repo: "snakers4/silero-vad",
        hf_revision: "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01",
        license: "MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: SILERO_VAD_FILES,
    },
    ModelProfileSpec {
        id: DEFAULT_ASR_PROFILE_ID,
        display_name: "Streaming Bilingual EN/ZH",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::UltraLight),
        vram_label: "Ultra-light (<= 300 MB)",
        speed_mode: SpeedMode::Streaming,
        speed_label: "Streaming (160 ms)",
        languages: "EN, ZH",
        disk_size_mb: 189.1,
        hf_repo: "csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
        hf_revision: "98590b7ed6443e77b714204da2757d75e1a642f4",
        license: "Apache-2.0",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: STREAMING_BILINGUAL_FILES,
    },
    ModelProfileSpec {
        id: "streaming-en",
        display_name: "Streaming English",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::UltraLight),
        vram_label: "Ultra-light (<= 300 MB)",
        speed_mode: SpeedMode::Streaming,
        speed_label: "Streaming (160 ms)",
        languages: "English",
        disk_size_mb: 69.3,
        hf_repo: "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        hf_revision: "672fbf1b30579d6585301139bb363f42a0ad4a24",
        license: "Apache-2.0",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: STREAMING_EN_FILES,
    },
    ModelProfileSpec {
        id: "sense-voice-cjk-en",
        display_name: "Fast Multilingual CJK+EN",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::UltraLight),
        vram_label: "Ultra-light (<= 300 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "EN, ZH, JA, KO, YUE",
        disk_size_mb: 228.5,
        hf_repo: "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        hf_revision: "2365baeacb507f821a0c8120fcee3d484dba7a07",
        license: "FunAudioLLM",
        attribution_note: Some(
            "SenseVoice model by FunAudioLLM (Alibaba Tongyi Lab); attribution required per FunAudioLLM license.",
        ),
        default_ep: ExecutionProvider::Cpu,
        files: SENSE_VOICE_FILES,
    },
    ModelProfileSpec {
        id: "moonshine-base-en",
        display_name: "Fast English (Punctuated)",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::UltraLight),
        vram_label: "Ultra-light (<= 300 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "English",
        disk_size_mb: 63.6,
        hf_repo: "onnx-community/moonshine-base-ONNX",
        hf_revision: "b1e9b6aae3c3c7298f10c3798393fdf38e8fbbad",
        license: "MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: MOONSHINE_BASE_FILES,
    },
    ModelProfileSpec {
        id: "whisper-base-int8",
        display_name: "Multilingual 99-Lang Compact",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::UltraLight),
        vram_label: "Ultra-light (<= 300 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "99 languages",
        disk_size_mb: 75.7,
        hf_repo: "onnx-community/whisper-base",
        hf_revision: "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c",
        license: "Apache-2.0 / MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: WHISPER_BASE_INT8_FILES,
    },
    ModelProfileSpec {
        id: PARAKEET_TDT_V2_PROFILE_ID,
        display_name: "NVIDIA Parakeet-TDT 0.6B v2",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::Balanced),
        vram_label: "Balanced (<= 600 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "English",
        disk_size_mb: 616.3,
        hf_repo: "istupakov/parakeet-tdt-0.6b-v2-onnx",
        hf_revision: "5493f90c6c3e427f793f61f4529a9d4038c54ca6",
        license: "CC-BY-4.0",
        attribution_note: Some(
            "NVIDIA Parakeet-TDT 0.6B v2 is licensed under CC-BY-4.0 (attribution required).",
        ),
        default_ep: ExecutionProvider::Cpu,
        files: PARAKEET_TDT_V2_FILES,
    },
    ModelProfileSpec {
        id: PARAKEET_TDT_V3_PROFILE_ID,
        display_name: "EU + EN High-Precision",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::Balanced),
        vram_label: "Balanced (<= 600 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "25 European + EN",
        disk_size_mb: 639.6,
        hf_repo: "istupakov/parakeet-tdt-0.6b-v3-onnx",
        hf_revision: "96a516af41686ac16739edcdf3f3292d8cab5789",
        license: "CC-BY-4.0",
        attribution_note: Some(
            "NVIDIA Parakeet-TDT 0.6B v3 is licensed under CC-BY-4.0 (attribution required).",
        ),
        default_ep: ExecutionProvider::Cpu,
        files: PARAKEET_TDT_V3_FILES,
    },
    ModelProfileSpec {
        id: WHISPER_FP32_PROFILE_ID,
        display_name: "Multilingual 99-Lang GPU",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::HighAccuracy),
        vram_label: "High-accuracy (<= 2 GB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "99 languages",
        disk_size_mb: 279.9,
        hf_repo: "onnx-community/whisper-base",
        hf_revision: "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c",
        license: "Apache-2.0 / MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::DirectMl,
        files: WHISPER_BASE_FP32_FILES,
    },
    ModelProfileSpec {
        id: CANARY_1B_V2_PROFILE_ID,
        display_name: "NVIDIA Canary 1B v2",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::HighAccuracy),
        vram_label: "High-accuracy (<= 2 GB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "English",
        disk_size_mb: 1001.6,
        hf_repo: "istupakov/canary-1b-v2-onnx",
        hf_revision: "dde2d9c2f15edb274b8751790c1437e361594838",
        license: "CC-BY-4.0",
        attribution_note: Some(
            "NVIDIA Canary 1B v2 is licensed under CC-BY-4.0 (attribution required).",
        ),
        default_ep: ExecutionProvider::Cpu,
        files: CANARY_1B_V2_FILES,
    },
    ModelProfileSpec {
        id: DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
        display_name: "Distil-Whisper Large v3.5",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::LargeGpu),
        vram_label: "Large GPU (<= 4 GB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "English",
        disk_size_mb: 2889.8,
        hf_repo: "distil-whisper/distil-large-v3.5-ONNX",
        hf_revision: "c1f7de035d785f54bc80f47a9d1d8f9d58da68b1",
        license: "MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::DirectMl,
        files: DISTIL_WHISPER_LARGE_V3_5_FP32_FILES,
    },
    ModelProfileSpec {
        id: WHISPER_LARGE_V3_FP32_PROFILE_ID,
        display_name: "Whisper Large v3",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::LargeGpu),
        vram_label: "Large GPU (<= 8 GB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "99 languages",
        disk_size_mb: 5894.3,
        hf_repo: "onnx-community/whisper-large-v3-ONNX",
        hf_revision: "3b6257ad5e67aa523c7c07f4fea04d445eecc4a6",
        license: "MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::DirectMl,
        files: WHISPER_LARGE_V3_FP32_FILES,
    },
    ModelProfileSpec {
        id: REMOTE_DIARIZATION_PROFILE_ID,
        display_name: "Speaker Diarization (pyannote + 3dspeaker)",
        kind: ModelKind::Diarization,
        tier: None,
        vram_label: "Add-on (0 MB VRAM)",
        speed_mode: SpeedMode::Windowed,
        speed_label: "Windowed",
        languages: "Language-agnostic",
        disk_size_mb: 39.2,
        hf_repo: "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        hf_revision: "9403a6902bb58e3d5ae8c7e77c3422de279db2e0",
        license: "MIT + Apache-2.0",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: REMOTE_DIARIZATION_FILES,
    },
    ModelProfileSpec {
        id: OVERLAP_SEPARATION_PROFILE_ID,
        display_name: "2-Speaker Overlap Separation (Conv-TasNet)",
        kind: ModelKind::OverlapSeparation,
        tier: None,
        vram_label: "Add-on (<= 400 MB DML)",
        speed_mode: SpeedMode::OverlapGated,
        speed_label: "Overlap-gated",
        languages: "Language-agnostic",
        disk_size_mb: 19.2,
        hf_repo: "welcomyou/convtasnet-libri2mix-16k-onnx",
        hf_revision: "da50e0fa7789356790994bc898290134fef5d42d",
        license: "CC-BY-SA-4.0",
        attribution_note: Some(
            "Conv-TasNet Libri2Mix 16k ONNX is licensed under CC-BY-SA-4.0 (attribution and share-alike required).",
        ),
        default_ep: ExecutionProvider::DirectMl,
        files: OVERLAP_CONVTASNET_FILES,
    },
];

/// Returns the full pinned Audex model catalog (VAD, 11 ASR profiles, and 2 optional add-on packs; 14 total entries).
pub const fn default_catalog() -> &'static [ModelProfileSpec] {
    CATALOG
}

/// Looks up a pinned catalog profile by its exact profile ID.
pub fn find_profile(id: &str) -> Option<&'static ModelProfileSpec> {
    CATALOG.iter().find(|profile| profile.id == id)
}

/// Returns all selectable ASR profiles from the pinned catalog, in display order.
pub fn asr_profiles() -> Vec<&'static ModelProfileSpec> {
    CATALOG
        .iter()
        .filter(|profile| profile.kind == ModelKind::Asr)
        .collect()
}

/// Returns `true` if `id` matches a pinned ASR profile in the catalog.
pub fn is_valid_asr_profile(id: &str) -> bool {
    find_profile(id).is_some_and(|profile| profile.kind == ModelKind::Asr)
}

/// Maps a legacy or selected [`ModelTier`] to its canonical default ASR profile ID.
pub const fn default_profile_for_tier(tier: ModelTier) -> &'static str {
    match tier {
        ModelTier::UltraLight => DEFAULT_ASR_PROFILE_ID,
        ModelTier::Balanced => PARAKEET_TDT_V3_PROFILE_ID,
        ModelTier::HighAccuracy => WHISPER_FP32_PROFILE_ID,
        ModelTier::LargeGpu => DISTIL_WHISPER_LARGE_V3_5_FP32_PROFILE_ID,
    }
}

/// Returns `true` if `profile_id` is permitted for scoped automatic background download
/// under ADR 0014.
///
/// Only the pinned `Silero VAD v6.3` runtime component (`silero-vad-v6.3`) may auto-download
/// when `Auto-listen` mode is active. All ASR profiles, optional add-on packs, and unknown
/// IDs are strictly denied.
pub fn is_auto_download_allowed(profile_id: &str) -> bool {
    profile_id == SILERO_VAD_PROFILE_ID
}

/// Formats a concise English missing-models diagnostic message explicitly naming every missing
/// required model's catalog display name.
///
/// Each ID is resolved via [`find_profile`] (falling back to the raw trimmed ID when unknown)
/// and deduplicated while preserving order. When no non-empty IDs are provided, falls back to
/// [`crate::pipeline::MISSING_MODELS_ERROR_REASON`].
pub fn format_missing_models_reason(missing_profile_ids: &[&str]) -> String {
    let mut seen = HashSet::with_capacity(missing_profile_ids.len());
    let mut display_names = Vec::with_capacity(missing_profile_ids.len());

    for raw_id in missing_profile_ids {
        let trimmed = raw_id.trim();
        if trimmed.is_empty() {
            continue;
        }
        let display_name = find_profile(trimmed).map_or(trimmed, |profile| profile.display_name);
        if seen.insert(display_name) {
            display_names.push(display_name);
        }
    }

    if display_names.is_empty() {
        return crate::pipeline::MISSING_MODELS_ERROR_REASON.to_owned();
    }

    let label = if display_names.len() == 1 {
        "Missing required model"
    } else {
        "Missing required models"
    };
    format!(
        "{label}: {}. Open Settings -> Models to download, retry, or import offline.",
        display_names.join(", ")
    )
}

/// Returns the pinned catalog profile IDs required before listening can start for `config`.
///
/// - `VoiceActivated` (Auto-listen) requires Silero VAD (`silero-vad-v6.3`) and the active ASR profile.
/// - `AlwaysOn` requires the active ASR profile.
pub fn required_profiles_for_mode(config: &AppConfig) -> Vec<&'static str> {
    let mut required = Vec::with_capacity(2);
    if config.listening_mode == ListeningMode::VoiceActivated {
        required.push(SILERO_VAD_PROFILE_ID);
    }
    if let Some(profile) = find_profile(&config.active_model_profile)
        && profile.kind == ModelKind::Asr
    {
        required.push(profile.id);
    }
    required
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rstest::rstest;

    use super::*;

    #[test]
    fn catalog_contains_all_fourteen_pinned_profiles_in_display_order_with_unique_ids() {
        let catalog = default_catalog();
        assert_eq!(catalog.len(), 14);

        let ids: HashSet<&str> = catalog.iter().map(|p| p.id).collect();
        assert_eq!(ids.len(), 14);

        let expected = [
            "silero-vad-v6.3",
            "streaming-bilingual-zh-en",
            "streaming-en",
            "sense-voice-cjk-en",
            "moonshine-base-en",
            "whisper-base-int8",
            "parakeet-tdt-0.6b-v2-int8",
            "parakeet-tdt-0.6b-v3-int8",
            "whisper-base-fp32-gpu",
            "canary-1b-v2-int8",
            "distil-whisper-large-v3.5-fp32-gpu",
            "whisper-large-v3-fp32-gpu",
            "remote-diarization-pack",
            "overlap-convtasnet",
        ];
        let actual_order: Vec<&str> = catalog.iter().map(|p| p.id).collect();
        assert_eq!(actual_order, expected);

        for id in expected {
            let profile = find_profile(id).unwrap_or_else(|| panic!("missing profile {id}"));
            assert!(!profile.files.is_empty(), "profile {id} must list files");
            assert_ne!(profile.hf_repo, "");
            assert_ne!(profile.hf_revision, "");
            for file in profile.files {
                let url = file.download_url(profile);
                assert!(url.starts_with("https://"), "expected HTTPS URL: {url}");
                assert!(!file.relative_path.contains('/'));
                assert!(!file.relative_path.contains('\\'));
            }
        }
        let diarization = find_profile(REMOTE_DIARIZATION_PROFILE_ID).expect("diarization profile");
        assert_eq!(diarization.id, "remote-diarization-pack");
        assert_eq!(
            diarization.display_name,
            "Speaker Diarization (pyannote + 3dspeaker)"
        );
    }

    #[test]
    fn asr_profile_helpers_filter_non_asr_entries() {
        let asr = asr_profiles();
        assert_eq!(asr.len(), 11);
        for profile in &asr {
            assert_eq!(profile.kind, ModelKind::Asr);
            assert!(profile.tier.is_some());
            assert!(is_valid_asr_profile(profile.id));
        }

        assert!(!is_valid_asr_profile(SILERO_VAD_PROFILE_ID));
        assert!(!is_valid_asr_profile(REMOTE_DIARIZATION_PROFILE_ID));
        assert!(!is_valid_asr_profile(OVERLAP_SEPARATION_PROFILE_ID));
        assert!(!is_valid_asr_profile("non-existent-profile"));
    }

    #[test]
    fn default_profile_for_tier_maps_every_tier() {
        assert_eq!(
            default_profile_for_tier(ModelTier::UltraLight),
            DEFAULT_ASR_PROFILE_ID
        );
        assert_eq!(
            default_profile_for_tier(ModelTier::Balanced),
            "parakeet-tdt-0.6b-v3-int8"
        );
        assert_eq!(
            default_profile_for_tier(ModelTier::HighAccuracy),
            "whisper-base-fp32-gpu"
        );
        assert_eq!(
            default_profile_for_tier(ModelTier::LargeGpu),
            "distil-whisper-large-v3.5-fp32-gpu"
        );
    }

    #[test]
    fn new_high_accuracy_and_large_gpu_profiles_have_expected_metadata_and_artifacts() {
        let parakeet_v2 =
            find_profile("parakeet-tdt-0.6b-v2-int8").expect("parakeet-tdt-0.6b-v2-int8");
        assert_eq!(parakeet_v2.display_name, "NVIDIA Parakeet-TDT 0.6B v2");
        assert_eq!(parakeet_v2.tier, Some(ModelTier::Balanced));
        assert_eq!(parakeet_v2.default_ep, ExecutionProvider::Cpu);
        assert_eq!(parakeet_v2.license, "CC-BY-4.0");
        assert!(parakeet_v2.attribution_note.is_some());
        assert_eq!(parakeet_v2.files.len(), 4);

        let canary = find_profile("canary-1b-v2-int8").expect("canary-1b-v2-int8");
        assert_eq!(canary.display_name, "NVIDIA Canary 1B v2");
        assert_eq!(canary.tier, Some(ModelTier::HighAccuracy));
        assert_eq!(canary.default_ep, ExecutionProvider::Cpu);
        assert_eq!(canary.license, "CC-BY-4.0");
        assert!(canary.attribution_note.is_some());
        assert_eq!(canary.files.len(), 5);
        let canary_nemo = canary
            .files
            .iter()
            .find(|f| f.relative_path == "nemo128.onnx")
            .expect("canary nemo128.onnx");
        assert_eq!(
            canary_nemo.download_url(canary),
            "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v2-onnx/resolve/5493f90c6c3e427f793f61f4529a9d4038c54ca6/nemo128.onnx"
        );

        let distil = find_profile("distil-whisper-large-v3.5-fp32-gpu")
            .expect("distil-whisper-large-v3.5-fp32-gpu");
        assert_eq!(distil.display_name, "Distil-Whisper Large v3.5");
        assert_eq!(distil.tier, Some(ModelTier::LargeGpu));
        assert_eq!(distil.default_ep, ExecutionProvider::DirectMl);
        assert_eq!(distil.license, "MIT");
        assert!(distil.attribution_note.is_none());
        assert_eq!(distil.files.len(), 5);
        assert!(distil.total_size_bytes() > 3_000_000_000);
        assert!(
            distil
                .files
                .iter()
                .any(|f| f.relative_path == "encoder_model.onnx_data")
        );

        let large_v3 =
            find_profile("whisper-large-v3-fp32-gpu").expect("whisper-large-v3-fp32-gpu");
        assert_eq!(large_v3.display_name, "Whisper Large v3");
        assert_eq!(large_v3.tier, Some(ModelTier::LargeGpu));
        assert_eq!(large_v3.default_ep, ExecutionProvider::DirectMl);
        assert_eq!(large_v3.license, "MIT");
        assert!(large_v3.attribution_note.is_none());
        assert_eq!(large_v3.files.len(), 6);
        assert!(large_v3.total_size_bytes() > 6_000_000_000);
        assert!(
            large_v3
                .files
                .iter()
                .any(|f| f.relative_path == "decoder_model_merged.onnx_data")
        );
    }

    #[rstest]
    #[case(ExecutionProvider::Auto, "auto", "Auto")]
    #[case(ExecutionProvider::DirectMl, "directml", "DirectML")]
    #[case(ExecutionProvider::Cuda, "cuda", "CUDA")]
    #[case(ExecutionProvider::Cpu, "cpu", "CPU")]
    fn execution_provider_serde_and_display(
        #[case] ep: ExecutionProvider,
        #[case] serialized: &str,
        #[case] displayed: &str,
    ) {
        assert_eq!(ep.as_str(), serialized);
        assert_eq!(ep.to_string(), displayed);
        let json = serde_json::to_string(&ep).expect("serialize ep");
        assert_eq!(json, format!("\"{serialized}\""));
        let parsed: ExecutionProvider = serde_json::from_str(&json).expect("deserialize ep");
        assert_eq!(parsed, ep);
    }

    #[test]
    fn model_artifact_spec_round_trips_json() {
        let spec = ModelArtifactSpec {
            relative_path: "silero_vad_16k_op15.onnx".to_owned(),
            sha256: "a".repeat(64),
            size_bytes: 1_258_291,
        };
        let encoded = spec.to_json().expect("serialize artifact spec");
        let decoded = ModelArtifactSpec::from_json(&encoded).expect("deserialize artifact spec");
        assert_eq!(decoded, spec);
    }

    #[test]
    fn installed_model_manifest_validates_and_persists() {
        let temp = tempfile::tempdir().expect("tempdir");
        let path = temp.path().join(MANIFEST_FILE_NAME);
        let manifest = InstalledModelManifest {
            profile_id: DEFAULT_ASR_PROFILE_ID.to_owned(),
            hf_revision: "main".to_owned(),
            files: vec![ModelArtifactSpec {
                relative_path: "tokens.txt".to_owned(),
                sha256: "0123456789abcdef".repeat(4),
                size_bytes: 73_728,
            }],
        };

        manifest.save_to_file(&path).expect("save manifest");
        let loaded = InstalledModelManifest::load_from_file(&path).expect("load manifest");
        assert_eq!(loaded, manifest);

        let bad_digest = InstalledModelManifest {
            files: vec![ModelArtifactSpec {
                relative_path: "tokens.txt".to_owned(),
                sha256: "not-a-hex-digest".to_owned(),
                size_bytes: 1,
            }],
            ..manifest.clone()
        };
        assert!(matches!(
            bad_digest.validate(),
            Err(CatalogError::InvalidManifest { .. })
        ));

        let bad_profile = InstalledModelManifest {
            profile_id: "unknown-model".to_owned(),
            ..manifest
        };
        assert!(matches!(
            bad_profile.validate(),
            Err(CatalogError::InvalidManifest { .. })
        ));
    }

    #[test]
    fn every_catalog_profile_and_file_has_immutable_commit_sha_and_pinned_sha256() {
        for profile in default_catalog() {
            assert!(
                is_valid_commit_sha(profile.hf_revision),
                "profile '{}' must pin an immutable 40-char commit SHA, got '{}'",
                profile.id,
                profile.hf_revision
            );
            assert_ne!(profile.hf_revision, "main");
            assert!(
                profile.total_size_bytes() > 0,
                "profile '{}' must have total_size_bytes > 0",
                profile.id
            );

            let mut seen = HashSet::new();
            for file in profile.files {
                assert!(
                    is_valid_sha256_hex(file.sha256),
                    "profile '{}' file '{}' must have a pinned 64-char lowercase hex sha256",
                    profile.id,
                    file.relative_path
                );
                assert!(
                    file.size_bytes > 0,
                    "profile '{}' file '{}' must have size_bytes > 0",
                    profile.id,
                    file.relative_path
                );
                assert!(
                    seen.insert(file.relative_path.to_ascii_lowercase()),
                    "profile '{}' has duplicate file '{}'",
                    profile.id,
                    file.relative_path
                );
                let url = file.download_url(profile);
                assert!(url.starts_with("https://"), "expected HTTPS URL: {url}");
                assert!(
                    !url.contains("/resolve/main/"),
                    "download URL must not reference mutable 'main': {url}"
                );
            }
        }
    }

    #[test]
    fn every_catalog_profile_states_its_size_in_mib_to_one_decimal() {
        let mismatches: Vec<_> = default_catalog()
            .iter()
            .filter_map(|profile| {
                #[allow(clippy::cast_precision_loss)]
                let actual_mib = profile.total_size_bytes() as f64 / (1024.0 * 1024.0);
                let expected = format!("{actual_mib:.1}");
                let stated = format!("{:.1}", profile.disk_size_mb);
                (!profile.disk_size_mb.is_finite() || stated != expected).then(|| {
                    format!(
                        "{}: states {stated}, files total {actual_mib:.2} (expected {expected})",
                        profile.id
                    )
                })
            })
            .collect();
        assert_eq!(mismatches, Vec::<String>::new());
    }

    #[rstest]
    #[case(".")]
    #[case("..")]
    #[case("C:model.onnx")]
    #[case("model.onnx:ads")]
    #[case("bad\x07ctrl.onnx")]
    #[case("trailing_dot.")]
    #[case("trailing_space ")]
    #[case("CON")]
    #[case("nul.onnx")]
    #[case("COM1.bin")]
    #[case("LPT9")]
    fn artifact_validation_rejects_unsafe_windows_names(#[case] bad_path: &str) {
        let spec = ModelArtifactSpec {
            relative_path: bad_path.to_owned(),
            sha256: "a".repeat(64),
            size_bytes: 16,
        };
        assert!(matches!(
            spec.validate(),
            Err(CatalogError::InvalidManifest { .. })
        ));
    }

    #[test]
    fn manifest_validate_against_profile_enforces_completeness_uniqueness_and_digests() {
        let profile = find_profile("sense-voice-cjk-en").expect("sense-voice profile");
        let valid_files: Vec<ModelArtifactSpec> = profile
            .files
            .iter()
            .map(|f| ModelArtifactSpec {
                relative_path: f.relative_path.to_owned(),
                sha256: f.sha256.to_owned(),
                size_bytes: f.size_bytes,
            })
            .collect();

        let valid = InstalledModelManifest {
            profile_id: profile.id.to_owned(),
            hf_revision: profile.hf_revision.to_owned(),
            files: valid_files.clone(),
        };
        assert!(valid.validate_against_profile(profile).is_ok());

        // Missing required file.
        let missing = InstalledModelManifest {
            files: vec![valid_files[0].clone()],
            ..valid.clone()
        };
        assert!(matches!(
            missing.validate_against_profile(profile),
            Err(CatalogError::InvalidManifest { .. })
        ));

        // Duplicate entry.
        let duplicate = InstalledModelManifest {
            files: vec![valid_files[0].clone(), valid_files[0].clone()],
            ..valid.clone()
        };
        assert!(matches!(
            duplicate.validate(),
            Err(CatalogError::InvalidManifest { .. })
        ));
        assert!(matches!(
            duplicate.validate_against_profile(profile),
            Err(CatalogError::InvalidManifest { .. })
        ));

        // Digest mismatch.
        let mut tampered_files = valid_files;
        tampered_files[0].sha256 = "0".repeat(64);
        let tampered = InstalledModelManifest {
            files: tampered_files,
            ..valid
        };
        assert!(matches!(
            tampered.validate_against_profile(profile),
            Err(CatalogError::InvalidManifest { .. })
        ));
    }

    #[test]
    fn required_profiles_for_mode_reflects_listening_mode() {
        let auto_cfg = AppConfig::default();
        assert_eq!(
            required_profiles_for_mode(&auto_cfg),
            vec![SILERO_VAD_PROFILE_ID, DEFAULT_ASR_PROFILE_ID]
        );

        let mut always_on = AppConfig {
            listening_mode: ListeningMode::AlwaysOn,
            ..AppConfig::default()
        };
        always_on
            .set_active_model_profile("streaming-en")
            .expect("set streaming-en");
        assert_eq!(required_profiles_for_mode(&always_on), vec!["streaming-en"]);
    }

    #[test]
    fn is_auto_download_allowed_permits_only_pinned_silero_vad() {
        assert!(is_auto_download_allowed(SILERO_VAD_PROFILE_ID));

        for profile in asr_profiles() {
            assert!(
                !is_auto_download_allowed(profile.id),
                "ASR profile '{}' must not auto-download",
                profile.id
            );
        }
        assert!(!is_auto_download_allowed(REMOTE_DIARIZATION_PROFILE_ID));
        assert!(!is_auto_download_allowed(OVERLAP_SEPARATION_PROFILE_ID));
        assert!(!is_auto_download_allowed("unknown-model"));
        assert!(!is_auto_download_allowed(""));
    }

    #[test]
    fn format_missing_models_reason_handles_single_multiple_dedup_unknown_and_empty() {
        let single_asr = format_missing_models_reason(&[DEFAULT_ASR_PROFILE_ID]);
        assert_eq!(
            single_asr,
            "Missing required model: Streaming Bilingual EN/ZH. Open Settings -> Models to download, retry, or import offline."
        );

        let single_vad = format_missing_models_reason(&[SILERO_VAD_PROFILE_ID]);
        assert_eq!(
            single_vad,
            "Missing required model: Silero VAD v6.3 (VAD). Open Settings -> Models to download, retry, or import offline."
        );

        let both = format_missing_models_reason(&[DEFAULT_ASR_PROFILE_ID, SILERO_VAD_PROFILE_ID]);
        assert_eq!(
            both,
            "Missing required models: Streaming Bilingual EN/ZH, Silero VAD v6.3 (VAD). Open Settings -> Models to download, retry, or import offline."
        );

        let deduped = format_missing_models_reason(&[
            "streaming-en",
            SILERO_VAD_PROFILE_ID,
            "streaming-en",
            "custom-profile-id",
            "custom-profile-id",
        ]);
        assert_eq!(
            deduped,
            "Missing required models: Streaming English, Silero VAD v6.3 (VAD), custom-profile-id. Open Settings -> Models to download, retry, or import offline."
        );

        assert_eq!(
            format_missing_models_reason(&[]),
            crate::pipeline::MISSING_MODELS_ERROR_REASON
        );
        assert_eq!(
            format_missing_models_reason(&["", "   "]),
            crate::pipeline::MISSING_MODELS_ERROR_REASON
        );
    }

    #[test]
    fn repro_whisper_fp32_catalog_defaults_to_directml() {
        let profile = find_profile("whisper-base-fp32-gpu").expect("whisper-base-fp32-gpu profile");
        assert_eq!(profile.default_ep, ExecutionProvider::DirectMl);
    }
}
