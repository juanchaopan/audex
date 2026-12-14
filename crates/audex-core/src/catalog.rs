//! Pinned local ONNX model catalog metadata, execution provider policy, and manifest helpers.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::config::ModelTier;
use crate::fs_util::write_file_atomic;

/// Manifest filename stored inside each installed profile directory under
/// `%LOCALAPPDATA%\Audex\models\<profile_id>\`.
pub const MANIFEST_FILE_NAME: &str = "manifest.json";

/// Pinned catalog ID for the required Silero VAD model.
pub const SILERO_VAD_PROFILE_ID: &str = "silero-vad-v6.3";

/// Default active ASR profile ID for new V2 configurations.
pub const DEFAULT_ASR_PROFILE_ID: &str = "streaming-bilingual-zh-en";

/// Pinned catalog ID for the optional remote multi-speaker diarization pack.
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
    /// Remote speaker segmentation and embedding pack.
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
    /// Sliding-window inference (remote speaker diarization).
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
    /// Pinned lowercase 64-char hex SHA-256 digest when pre-pinned, or empty string if verified
    /// and recorded into `manifest.json` during download or offline import.
    pub sha256: &'static str,
    /// Expected approximate size in bytes.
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
        if self.relative_path.is_empty()
            || self.relative_path.contains('/')
            || self.relative_path.contains('\\')
            || self.relative_path.contains("..")
            || self.relative_path.contains('\0')
        {
            return Err(CatalogError::InvalidManifest {
                reason: format!("unsafe artifact relative_path '{}'", self.relative_path),
            });
        }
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
    /// and valid SHA-256 artifact records.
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
        for file in &self.files {
            file.validate()?;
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

const SILERO_VAD_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "silero_vad_16k_op15.onnx",
    download_path: "https://github.com/snakers4/silero-vad/raw/v6.3/src/silero_vad/data/silero_vad_16k_op15.onnx",
    sha256: "",
    size_bytes: 1_258_291,
}];

const STREAMING_BILINGUAL_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "",
        size_bytes: 73_728,
    },
    ModelFileSpec {
        relative_path: "encoder-epoch-99-avg-1.int8.onnx",
        download_path: "encoder-epoch-99-avg-1.int8.onnx",
        sha256: "",
        size_bytes: 169_869_312,
    },
    ModelFileSpec {
        relative_path: "decoder-epoch-99-avg-1.int8.onnx",
        download_path: "decoder-epoch-99-avg-1.int8.onnx",
        sha256: "",
        size_bytes: 13_631_488,
    },
    ModelFileSpec {
        relative_path: "joiner-epoch-99-avg-1.int8.onnx",
        download_path: "joiner-epoch-99-avg-1.int8.onnx",
        sha256: "",
        size_bytes: 14_680_064,
    },
];

const STREAMING_EN_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "",
        size_bytes: 8_192,
    },
    ModelFileSpec {
        relative_path: "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "",
        size_bytes: 70_254_592,
    },
    ModelFileSpec {
        relative_path: "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "",
        size_bytes: 1_572_864,
    },
    ModelFileSpec {
        relative_path: "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        download_path: "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx",
        sha256: "",
        size_bytes: 838_860,
    },
];

const SENSE_VOICE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "tokens.txt",
        download_path: "tokens.txt",
        sha256: "",
        size_bytes: 311_296,
    },
    ModelFileSpec {
        relative_path: "model.int8.onnx",
        download_path: "model.int8.onnx",
        sha256: "",
        size_bytes: 239_288_320,
    },
];

const MOONSHINE_BASE_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model_int8.onnx",
        download_path: "onnx/encoder_model_int8.onnx",
        sha256: "",
        size_bytes: 21_495_808,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged_int8.onnx",
        download_path: "onnx/decoder_model_merged_int8.onnx",
        sha256: "",
        size_bytes: 44_040_192,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "",
        size_bytes: 1_153_433,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "",
        size_bytes: 2_048,
    },
];

const WHISPER_BASE_INT8_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model_int8.onnx",
        download_path: "onnx/encoder_model_int8.onnx",
        sha256: "",
        size_bytes: 22_020_096,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged_int8.onnx",
        download_path: "onnx/decoder_model_merged_int8.onnx",
        sha256: "",
        size_bytes: 82_837_504,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "",
        size_bytes: 2_482_176,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "",
        size_bytes: 4_096,
    },
];

const PARAKEET_TDT_V3_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder-model.int8.onnx",
        download_path: "encoder-model.int8.onnx",
        sha256: "",
        size_bytes: 652_214_272,
    },
    ModelFileSpec {
        relative_path: "decoder_joint-model.int8.onnx",
        download_path: "decoder_joint-model.int8.onnx",
        sha256: "",
        size_bytes: 17_825_792,
    },
    ModelFileSpec {
        relative_path: "nemo128.onnx",
        download_path: "nemo128.onnx",
        sha256: "",
        size_bytes: 139_264,
    },
    ModelFileSpec {
        relative_path: "vocab.txt",
        download_path: "vocab.txt",
        sha256: "",
        size_bytes: 94_208,
    },
];

const WHISPER_BASE_FP32_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "encoder_model.onnx",
        download_path: "onnx/encoder_model.onnx",
        sha256: "",
        size_bytes: 82_837_504,
    },
    ModelFileSpec {
        relative_path: "decoder_model_merged.onnx",
        download_path: "onnx/decoder_model_merged.onnx",
        sha256: "",
        size_bytes: 332_398_592,
    },
    ModelFileSpec {
        relative_path: "tokenizer.json",
        download_path: "tokenizer.json",
        sha256: "",
        size_bytes: 2_482_176,
    },
    ModelFileSpec {
        relative_path: "config.json",
        download_path: "config.json",
        sha256: "",
        size_bytes: 4_096,
    },
];

const REMOTE_DIARIZATION_FILES: &[ModelFileSpec] = &[
    ModelFileSpec {
        relative_path: "model.int8.onnx",
        download_path: "model.int8.onnx",
        sha256: "",
        size_bytes: 1_572_864,
    },
    ModelFileSpec {
        relative_path: "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        download_path: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        sha256: "",
        size_bytes: 39_531_315,
    },
];

const OVERLAP_CONVTASNET_FILES: &[ModelFileSpec] = &[ModelFileSpec {
    relative_path: "convtasnet_16k.onnx",
    download_path: "convtasnet_16k.onnx",
    sha256: "",
    size_bytes: 20_132_659,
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
        hf_revision: "v6.3",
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
        hf_revision: "main",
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
        hf_revision: "main",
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
        hf_revision: "main",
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
        hf_revision: "main",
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
        disk_size_mb: 102.4,
        hf_repo: "onnx-community/whisper-base",
        hf_revision: "main",
        license: "Apache-2.0 / MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::Cpu,
        files: WHISPER_BASE_INT8_FILES,
    },
    ModelProfileSpec {
        id: "parakeet-tdt-0.6b-v3-int8",
        display_name: "EU + EN High-Precision",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::Balanced),
        vram_label: "Balanced (<= 600 MB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "25 European + EN",
        disk_size_mb: 639.0,
        hf_repo: "istupakov/parakeet-tdt-0.6b-v3-onnx",
        hf_revision: "main",
        license: "CC-BY-4.0",
        attribution_note: Some(
            "NVIDIA Parakeet-TDT 0.6B v3 is licensed under CC-BY-4.0 (attribution required).",
        ),
        default_ep: ExecutionProvider::Cpu,
        files: PARAKEET_TDT_V3_FILES,
    },
    ModelProfileSpec {
        id: "whisper-base-fp32-gpu",
        display_name: "Multilingual 99-Lang GPU",
        kind: ModelKind::Asr,
        tier: Some(ModelTier::HighAccuracy),
        vram_label: "High-accuracy (<= 2 GB)",
        speed_mode: SpeedMode::Chunked,
        speed_label: "Chunked",
        languages: "99 languages",
        disk_size_mb: 398.0,
        hf_repo: "onnx-community/whisper-base",
        hf_revision: "main",
        license: "Apache-2.0 / MIT",
        attribution_note: None,
        default_ep: ExecutionProvider::Cuda,
        files: WHISPER_BASE_FP32_FILES,
    },
    ModelProfileSpec {
        id: REMOTE_DIARIZATION_PROFILE_ID,
        display_name: "Remote Speaker Diarization (pyannote + 3dspeaker)",
        kind: ModelKind::Diarization,
        tier: None,
        vram_label: "Add-on (0 MB VRAM)",
        speed_mode: SpeedMode::Windowed,
        speed_label: "Windowed",
        languages: "Language-agnostic",
        disk_size_mb: 39.2,
        hf_repo: "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
        hf_revision: "main",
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
        hf_revision: "main",
        license: "CC-BY-SA-4.0",
        attribution_note: Some(
            "Conv-TasNet Libri2Mix 16k ONNX is licensed under CC-BY-SA-4.0 (attribution and share-alike required).",
        ),
        default_ep: ExecutionProvider::DirectMl,
        files: OVERLAP_CONVTASNET_FILES,
    },
];

/// Returns the full pinned Audex model catalog (VAD, 7 ASR profiles, and 2 optional add-on packs).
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
        ModelTier::Balanced => "parakeet-tdt-0.6b-v3-int8",
        ModelTier::HighAccuracy => "whisper-base-fp32-gpu",
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use rstest::rstest;

    use super::*;

    #[test]
    fn catalog_contains_all_ten_pinned_profiles_with_unique_ids() {
        let catalog = default_catalog();
        assert_eq!(catalog.len(), 10);

        let ids: HashSet<&str> = catalog.iter().map(|p| p.id).collect();
        assert_eq!(ids.len(), 10);

        let expected = [
            "silero-vad-v6.3",
            "streaming-bilingual-zh-en",
            "streaming-en",
            "sense-voice-cjk-en",
            "moonshine-base-en",
            "whisper-base-int8",
            "parakeet-tdt-0.6b-v3-int8",
            "whisper-base-fp32-gpu",
            "remote-diarization-pack",
            "overlap-convtasnet",
        ];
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
    }

    #[test]
    fn asr_profile_helpers_filter_non_asr_entries() {
        let asr = asr_profiles();
        assert_eq!(asr.len(), 7);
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
}
