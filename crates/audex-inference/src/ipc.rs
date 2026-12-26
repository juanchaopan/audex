//! Length-prefixed binary stdio IPC protocol between the resident parent process
//! and the on-demand `audex.exe --inference-worker` child process.
//!
//! Wire format per frame:
//! - `u32` little-endian frame payload length (`1..=MAX_IPC_FRAME_BYTES`, covering kind tag + body)
//! - `u8` kind tag (`0x01` = UTF-8 JSON control/event message, `0x02` = binary PCM audio chunk)
//! - remaining payload bytes

use std::io::{self, Read, Write};
use std::path::PathBuf;

use audex_core::catalog::ExecutionProvider;
use audex_core::ports::{AudioSource, SpeakerLabel, UtteranceEvent, VadFrameDecision};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum permitted IPC frame payload size (`16 MiB`, covering kind tag + body).
pub const MAX_IPC_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Frame kind tag for UTF-8 JSON control and event messages.
pub const FRAME_KIND_JSON: u8 = 0x01;

/// Frame kind tag for binary 16 kHz mono PCM audio chunks.
pub const FRAME_KIND_PCM_AUDIO: u8 = 0x02;

const AUDIO_SOURCE_MIC: u8 = 0;
const AUDIO_SOURCE_SYSTEM: u8 = 1;
const AUDIO_CHUNK_HEADER_BYTES: usize = 1 + 8 + 4 + 1 + 4;

/// Errors produced while framing, encoding, or decoding parent↔worker stdio IPC messages.
#[derive(Debug, Error)]
pub enum IpcError {
    /// Underlying pipe or stream I/O failure.
    #[error("worker IPC I/O error: {0}")]
    Io(#[from] io::Error),
    /// JSON control/event serialization or deserialization failure.
    #[error("worker IPC JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Received a frame header declaring length `0`.
    #[error("worker IPC frame length cannot be zero")]
    ZeroLengthFrame,
    /// Frame exceeds [`MAX_IPC_FRAME_BYTES`].
    #[error("worker IPC frame length {length} exceeds maximum {max} bytes")]
    FrameTooLarge { length: usize, max: usize },
    /// Stream reached EOF in the middle of a frame header or body.
    #[error("unexpected EOF while reading worker IPC frame")]
    UnexpectedEof,
    /// Frame kind tag is not `0x01` (JSON) or `0x02` (PCM audio).
    #[error("unknown worker IPC frame kind tag 0x{tag:02x}")]
    UnknownFrameKind { tag: u8 },
    /// Frame kind tag is valid in the protocol but unexpected for this direction.
    #[error("unexpected worker IPC frame kind tag 0x{actual:02x} (expected 0x{expected:02x})")]
    UnexpectedFrameKind { expected: u8, actual: u8 },
    /// Binary PCM chunk carried an unrecognized source tag (expected `0` or `1`).
    #[error("invalid worker IPC audio source tag {tag}")]
    InvalidAudioSource { tag: u8 },
    /// Binary PCM chunk header or payload length did not match its declared `sample_count`.
    #[error("malformed worker IPC audio chunk: {reason}")]
    MalformedAudioChunk { reason: String },
}

/// Binary 16 kHz mono PCM audio chunk sent from parent to `--inference-worker`.
#[derive(Debug, Clone, PartialEq)]
pub struct IpcAudioChunk {
    /// Audio channel (`Mic` microphone or `System` playback loopback).
    pub source: AudioSource,
    /// Monotonic session timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Per-frame parent VAD speech probability clamped to `0.0..=1.0`.
    pub vad_probability: f32,
    /// Whether the parent VAD hysteresis gate considers this frame active speech.
    pub vad_speech: bool,
    /// 16 kHz mono `f32` PCM samples.
    pub samples: Vec<f32>,
}

/// Worker initialization payload carried by [`WorkerRequest::Init`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerInitConfig {
    /// Active catalog ASR profile identifier.
    pub profile_id: String,
    /// Installed directory for the active ASR profile.
    pub model_dir: PathBuf,
    /// Requested execution provider preference.
    pub execution_provider: ExecutionProvider,
    /// Whether dual-channel multi-speaker diarization is enabled.
    pub enable_remote_diarization: bool,
    /// Whether 2-speaker overlap separation (`Conv-TasNet`) is enabled.
    pub enable_overlap_separation: bool,
    /// Optional installed directory for `remote-diarization-pack`.
    pub diarization_dir: Option<PathBuf>,
    /// Optional installed directory for `overlap-convtasnet`.
    pub separation_dir: Option<PathBuf>,
    /// Optional local runtimes root directory (`%LOCALAPPDATA%\Audex\runtimes`) holding the
    /// optional user-installed isolated CUDA runtime pack under `cuda/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtimes_dir: Option<PathBuf>,
}

/// JSON control messages (`0x01`) sent from parent to `--inference-worker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerRequest {
    /// Initialize the worker with the active ASR profile and optional diarization/separation packs.
    Init(WorkerInitConfig),
    /// Finalize any buffered partial utterances and reset streaming decoder state.
    FlushSession,
    /// Flush and terminate the worker process cleanly so GPU VRAM returns to `0 MB`.
    Shutdown,
}

/// JSON responses and events (`0x01`) emitted by `--inference-worker` to parent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    /// Worker initialization completed successfully.
    Ready {
        profile_id: String,
        active_ep: ExecutionProvider,
        diarization_active: bool,
        separation_active: bool,
        /// Optional English explanation if a GPU execution provider fell back to CPU during init.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fallback_reason: Option<String>,
    },
    /// Live partial hypothesis update.
    Partial {
        source: AudioSource,
        speaker_label: SpeakerLabel,
        text: String,
        timestamp_ms: u64,
        overlap: bool,
    },
    /// Finalized utterance ready to append to the transcript file.
    Final {
        source: AudioSource,
        speaker_label: SpeakerLabel,
        text: String,
        timestamp_ms: u64,
        overlap: bool,
    },
    /// Worker encountered an initialization or inference error.
    Error {
        code: String,
        message: String,
        recoverable: bool,
        fallback_ep: Option<ExecutionProvider>,
    },
    /// Worker finished processing `FlushSession` and emitted all resulting events.
    FlushAck,
    /// Worker acknowledged `Shutdown` and is exiting.
    ShutdownAck,
}

impl WorkerResponse {
    /// Converts a `Partial` or `Final` response into a core [`UtteranceEvent`].
    pub fn into_utterance_event(self) -> Option<UtteranceEvent> {
        match self {
            Self::Partial {
                source,
                speaker_label,
                text,
                timestamp_ms,
                overlap,
            } => Some(UtteranceEvent {
                source,
                speaker: speaker_label,
                text,
                is_final: false,
                overlap,
                timestamp_ms,
            }),
            Self::Final {
                source,
                speaker_label,
                text,
                timestamp_ms,
                overlap,
            } => Some(UtteranceEvent {
                source,
                speaker: speaker_label,
                text,
                is_final: true,
                overlap,
                timestamp_ms,
            }),
            Self::Ready { .. } | Self::Error { .. } | Self::FlushAck | Self::ShutdownAck => None,
        }
    }
}

/// Decoded frame received by `--inference-worker` from its parent process.
#[derive(Debug, Clone, PartialEq)]
pub enum ParentMessage {
    /// JSON control command (`0x01`).
    Request(WorkerRequest),
    /// Binary PCM audio chunk (`0x02`).
    Audio(IpcAudioChunk),
}

/// Encodes and writes a JSON [`WorkerRequest`] frame (`0x01`) and flushes `writer`.
pub fn write_request<W: Write + ?Sized>(
    writer: &mut W,
    request: &WorkerRequest,
) -> Result<(), IpcError> {
    let payload = serde_json::to_vec(request)?;
    write_frame(writer, FRAME_KIND_JSON, &payload)
}

/// Encodes and writes a binary PCM audio frame (`0x02`) directly from a borrowed sample slice
/// in a single contiguous pipe write (zero extra `Vec<f32>` clone).
pub fn write_audio_samples<W: Write + ?Sized>(
    writer: &mut W,
    source: AudioSource,
    timestamp_ms: u64,
    vad: VadFrameDecision,
    samples: &[f32],
) -> Result<(), IpcError> {
    let vad = VadFrameDecision::new(vad.probability, vad.is_speech);
    let sample_bytes = samples
        .len()
        .checked_mul(4)
        .ok_or(IpcError::FrameTooLarge {
            length: usize::MAX,
            max: MAX_IPC_FRAME_BYTES,
        })?;
    let body_len =
        AUDIO_CHUNK_HEADER_BYTES
            .checked_add(sample_bytes)
            .ok_or(IpcError::FrameTooLarge {
                length: usize::MAX,
                max: MAX_IPC_FRAME_BYTES,
            })?;
    let frame_len = body_len.checked_add(1).ok_or(IpcError::FrameTooLarge {
        length: usize::MAX,
        max: MAX_IPC_FRAME_BYTES,
    })?;
    if frame_len > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge {
            length: frame_len,
            max: MAX_IPC_FRAME_BYTES,
        });
    }
    let len_u32 = u32::try_from(frame_len).map_err(|_| IpcError::FrameTooLarge {
        length: frame_len,
        max: MAX_IPC_FRAME_BYTES,
    })?;
    let sample_count = u32::try_from(samples.len()).map_err(|_| IpcError::FrameTooLarge {
        length: frame_len,
        max: MAX_IPC_FRAME_BYTES,
    })?;

    let mut frame = Vec::with_capacity(4 + frame_len);
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.push(FRAME_KIND_PCM_AUDIO);
    frame.push(match source {
        AudioSource::Mic => AUDIO_SOURCE_MIC,
        AudioSource::System => AUDIO_SOURCE_SYSTEM,
    });
    frame.extend_from_slice(&timestamp_ms.to_le_bytes());
    frame.extend_from_slice(&vad.probability.to_le_bytes());
    frame.push(u8::from(vad.is_speech));
    frame.extend_from_slice(&sample_count.to_le_bytes());
    for sample in samples {
        frame.extend_from_slice(&sample.to_le_bytes());
    }

    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

/// Encodes and writes a binary [`IpcAudioChunk`] frame (`0x02`) and flushes `writer`.
pub fn write_audio_chunk<W: Write + ?Sized>(
    writer: &mut W,
    chunk: &IpcAudioChunk,
) -> Result<(), IpcError> {
    write_audio_samples(
        writer,
        chunk.source,
        chunk.timestamp_ms,
        VadFrameDecision::new(chunk.vad_probability, chunk.vad_speech),
        &chunk.samples,
    )
}

/// Reads the next parent→worker frame (`0x01` request or `0x02` audio chunk).
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary.
pub fn read_parent_message<R: Read + ?Sized>(
    reader: &mut R,
) -> Result<Option<ParentMessage>, IpcError> {
    let Some((kind, body)) = read_frame(reader)? else {
        return Ok(None);
    };
    match kind {
        FRAME_KIND_JSON => {
            let req: WorkerRequest = serde_json::from_slice(&body)?;
            Ok(Some(ParentMessage::Request(req)))
        }
        FRAME_KIND_PCM_AUDIO => {
            let chunk = decode_audio_chunk(&body)?;
            Ok(Some(ParentMessage::Audio(chunk)))
        }
        tag => Err(IpcError::UnknownFrameKind { tag }),
    }
}

/// Encodes and writes a JSON [`WorkerResponse`] frame (`0x01`) and flushes `writer`.
pub fn write_response<W: Write + ?Sized>(
    writer: &mut W,
    response: &WorkerResponse,
) -> Result<(), IpcError> {
    let payload = serde_json::to_vec(response)?;
    write_frame(writer, FRAME_KIND_JSON, &payload)
}

/// Reads the next worker→parent JSON response frame (`0x01`).
///
/// Returns `Ok(None)` on a clean EOF at a frame boundary.
pub fn read_worker_response<R: Read + ?Sized>(
    reader: &mut R,
) -> Result<Option<WorkerResponse>, IpcError> {
    let Some((kind, body)) = read_frame(reader)? else {
        return Ok(None);
    };
    match kind {
        FRAME_KIND_JSON => {
            let resp: WorkerResponse = serde_json::from_slice(&body)?;
            Ok(Some(resp))
        }
        FRAME_KIND_PCM_AUDIO => Err(IpcError::UnexpectedFrameKind {
            expected: FRAME_KIND_JSON,
            actual: kind,
        }),
        tag => Err(IpcError::UnknownFrameKind { tag }),
    }
}

fn write_frame<W: Write + ?Sized>(writer: &mut W, kind: u8, body: &[u8]) -> Result<(), IpcError> {
    let total_len = body.len().checked_add(1).ok_or(IpcError::FrameTooLarge {
        length: usize::MAX,
        max: MAX_IPC_FRAME_BYTES,
    })?;
    if total_len > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge {
            length: total_len,
            max: MAX_IPC_FRAME_BYTES,
        });
    }
    let len_u32 = u32::try_from(total_len).map_err(|_| IpcError::FrameTooLarge {
        length: total_len,
        max: MAX_IPC_FRAME_BYTES,
    })?;

    let mut frame = Vec::with_capacity(4 + total_len);
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.push(kind);
    frame.extend_from_slice(body);
    writer.write_all(&frame)?;
    writer.flush()?;
    Ok(())
}

fn read_frame<R: Read + ?Sized>(reader: &mut R) -> Result<Option<(u8, Vec<u8>)>, IpcError> {
    let mut header = [0_u8; 4];
    let mut filled = 0_usize;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(None);
                }
                return Err(IpcError::UnexpectedEof);
            }
            Ok(n) => filled += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(IpcError::Io(err)),
        }
    }

    let payload_len = u32::from_le_bytes(header) as usize;
    if payload_len == 0 {
        return Err(IpcError::ZeroLengthFrame);
    }
    if payload_len > MAX_IPC_FRAME_BYTES {
        return Err(IpcError::FrameTooLarge {
            length: payload_len,
            max: MAX_IPC_FRAME_BYTES,
        });
    }

    let map_eof = |err: io::Error| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            IpcError::UnexpectedEof
        } else {
            IpcError::Io(err)
        }
    };

    let mut kind_byte = [0_u8; 1];
    reader.read_exact(&mut kind_byte).map_err(map_eof)?;

    let mut body = vec![0_u8; payload_len - 1];
    reader.read_exact(&mut body).map_err(map_eof)?;

    Ok(Some((kind_byte[0], body)))
}

fn decode_audio_chunk(body: &[u8]) -> Result<IpcAudioChunk, IpcError> {
    if body.len() < AUDIO_CHUNK_HEADER_BYTES {
        return Err(IpcError::MalformedAudioChunk {
            reason: format!(
                "expected at least {AUDIO_CHUNK_HEADER_BYTES} header bytes, got {}",
                body.len()
            ),
        });
    }

    let source = match body[0] {
        AUDIO_SOURCE_MIC => AudioSource::Mic,
        AUDIO_SOURCE_SYSTEM => AudioSource::System,
        tag => return Err(IpcError::InvalidAudioSource { tag }),
    };

    let timestamp_ms = u64::from_le_bytes([
        body[1], body[2], body[3], body[4], body[5], body[6], body[7], body[8],
    ]);
    let vad_probability = f32::from_le_bytes([body[9], body[10], body[11], body[12]]);
    if !vad_probability.is_finite() || !(0.0..=1.0).contains(&vad_probability) {
        return Err(IpcError::MalformedAudioChunk {
            reason: format!(
                "vad_probability {vad_probability} must be finite and within 0.0..=1.0"
            ),
        });
    }
    let vad_speech = match body[13] {
        0 => false,
        1 => true,
        flag => {
            return Err(IpcError::MalformedAudioChunk {
                reason: format!("invalid vad_speech flag {flag} (expected 0 or 1)"),
            });
        }
    };
    let sample_count = u32::from_le_bytes([body[14], body[15], body[16], body[17]]) as usize;

    let expected_body_len = sample_count
        .checked_mul(4)
        .and_then(|bytes| bytes.checked_add(AUDIO_CHUNK_HEADER_BYTES))
        .ok_or_else(|| IpcError::MalformedAudioChunk {
            reason: format!("sample_count {sample_count} overflows frame size"),
        })?;

    if body.len() != expected_body_len {
        return Err(IpcError::MalformedAudioChunk {
            reason: format!(
                "declared {sample_count} samples ({expected_body_len} bytes), got {} bytes",
                body.len()
            ),
        });
    }

    let mut samples = Vec::with_capacity(sample_count);
    for raw in body[AUDIO_CHUNK_HEADER_BYTES..].as_chunks::<4>().0 {
        samples.push(f32::from_le_bytes(*raw));
    }

    Ok(IpcAudioChunk {
        source,
        timestamp_ms,
        vad_probability,
        vad_speech,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    struct InterruptedOnceReader<R> {
        inner: R,
        interrupted: bool,
    }

    impl<R: Read> Read for InterruptedOnceReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR"));
            }
            self.inner.read(buf)
        }
    }

    #[test]
    fn round_trips_all_worker_requests_and_audio_chunks() {
        let init_cfg = WorkerInitConfig {
            profile_id: "streaming-bilingual-zh-en".to_owned(),
            model_dir: PathBuf::from("C:/Models/streaming-bilingual-zh-en"),
            execution_provider: ExecutionProvider::Auto,
            enable_remote_diarization: true,
            enable_overlap_separation: true,
            diarization_dir: Some(PathBuf::from("C:/Models/remote-diarization-pack")),
            separation_dir: None,
            runtimes_dir: Some(PathBuf::from("C:/Users/alice/AppData/Local/Audex/runtimes")),
        };
        let init_json: serde_json::Value =
            serde_json::to_value(WorkerRequest::Init(init_cfg.clone())).expect("serialize init");
        assert_eq!(init_json["type"], "init");
        assert_eq!(init_json["profile_id"], "streaming-bilingual-zh-en");
        assert_eq!(
            init_json["runtimes_dir"],
            "C:/Users/alice/AppData/Local/Audex/runtimes"
        );

        let requests = vec![
            WorkerRequest::Init(init_cfg),
            WorkerRequest::FlushSession,
            WorkerRequest::Shutdown,
        ];

        let chunks = vec![
            IpcAudioChunk {
                source: AudioSource::Mic,
                timestamp_ms: 1_234,
                vad_probability: 0.875,
                vad_speech: true,
                samples: vec![0.0_f32, -0.5, 0.25, 1.0],
            },
            IpcAudioChunk {
                source: AudioSource::System,
                timestamp_ms: 5_678,
                vad_probability: 0.125,
                vad_speech: false,
                samples: vec![-1.0_f32, 0.125, -0.75],
            },
            IpcAudioChunk {
                source: AudioSource::System,
                timestamp_ms: 9_000,
                vad_probability: 0.0,
                vad_speech: false,
                samples: Vec::new(),
            },
        ];

        let mut wire = Vec::new();
        for req in &requests {
            write_request(&mut wire, req).expect("write request");
        }
        for chunk in &chunks {
            write_audio_chunk(&mut wire, chunk).expect("write audio chunk");
        }

        let mut cursor = InterruptedOnceReader {
            inner: Cursor::new(wire),
            interrupted: false,
        };
        for expected in &requests {
            assert_eq!(
                read_parent_message(&mut cursor).expect("read request"),
                Some(ParentMessage::Request(expected.clone()))
            );
        }
        for expected in &chunks {
            assert_eq!(
                read_parent_message(&mut cursor).expect("read chunk"),
                Some(ParentMessage::Audio(expected.clone()))
            );
        }
        assert_eq!(read_parent_message(&mut cursor).expect("clean EOF"), None);
    }

    #[test]
    fn round_trips_all_worker_responses_including_flush_ack_and_fallback_reason() {
        let responses = vec![
            WorkerResponse::Ready {
                profile_id: "streaming-en".to_owned(),
                active_ep: ExecutionProvider::Cpu,
                diarization_active: true,
                separation_active: false,
                fallback_reason: Some("CUDA unavailable; fell back to CPU".to_owned()),
            },
            WorkerResponse::Partial {
                source: AudioSource::Mic,
                speaker_label: SpeakerLabel::Mic,
                text: "Hello".to_owned(),
                timestamp_ms: 500,
                overlap: false,
            },
            WorkerResponse::Final {
                source: AudioSource::System,
                speaker_label: SpeakerLabel::Speaker(2),
                text: "Confirmed".to_owned(),
                timestamp_ms: 1_250,
                overlap: true,
            },
            WorkerResponse::Error {
                code: "dml_init_failed".to_owned(),
                message: "DirectML initialization failed".to_owned(),
                recoverable: true,
                fallback_ep: Some(ExecutionProvider::Cpu),
            },
            WorkerResponse::FlushAck,
            WorkerResponse::ShutdownAck,
        ];

        let mut wire = Vec::new();
        for resp in &responses {
            write_response(&mut wire, resp).expect("write response");
        }

        let mut cursor = Cursor::new(wire);
        for expected in &responses {
            assert_eq!(
                read_worker_response(&mut cursor).expect("read response"),
                Some(expected.clone())
            );
        }
        assert_eq!(read_worker_response(&mut cursor).expect("clean EOF"), None);

        // Verify backward-compatible Ready JSON without fallback_reason field.
        let legacy_ready: WorkerResponse = serde_json::from_str(
            r#"{"type":"ready","profile_id":"streaming-en","active_ep":"cpu","diarization_active":false,"separation_active":false}"#,
        )
        .expect("deserialize legacy ready");
        assert!(matches!(
            legacy_ready,
            WorkerResponse::Ready {
                fallback_reason: None,
                ..
            }
        ));
    }

    #[test]
    fn rejects_zero_length_oversized_and_unknown_tag_frames() {
        let mut zero = Cursor::new(0_u32.to_le_bytes().to_vec());
        assert!(matches!(
            read_parent_message(&mut zero),
            Err(IpcError::ZeroLengthFrame)
        ));

        let too_large = u32::try_from(MAX_IPC_FRAME_BYTES + 1).expect("fits u32");
        let mut oversized = Cursor::new(too_large.to_le_bytes().to_vec());
        assert!(matches!(
            read_worker_response(&mut oversized),
            Err(IpcError::FrameTooLarge { .. })
        ));

        let mut unknown = Vec::new();
        unknown.extend_from_slice(&2_u32.to_le_bytes());
        unknown.push(0xFF);
        unknown.push(0x00);
        assert!(matches!(
            read_parent_message(&mut Cursor::new(unknown.clone())),
            Err(IpcError::UnknownFrameKind { tag: 0xFF })
        ));
        assert!(matches!(
            read_worker_response(&mut Cursor::new(unknown)),
            Err(IpcError::UnknownFrameKind { tag: 0xFF })
        ));

        let mut audio_wire = Vec::new();
        write_audio_samples(
            &mut audio_wire,
            AudioSource::Mic,
            1,
            VadFrameDecision::new(0.9, true),
            &[0.0],
        )
        .expect("write audio");
        assert!(matches!(
            read_worker_response(&mut Cursor::new(audio_wire)),
            Err(IpcError::UnexpectedFrameKind {
                expected: FRAME_KIND_JSON,
                actual: FRAME_KIND_PCM_AUDIO
            })
        ));
    }

    fn build_raw_audio_frame(
        source_byte: u8,
        timestamp_ms: u64,
        vad_prob_bits: u32,
        vad_speech_byte: u8,
        sample_count: u32,
        sample_payload: &[u8],
    ) -> Vec<u8> {
        let mut wire = Vec::new();
        let frame_len =
            u32::try_from(1 + AUDIO_CHUNK_HEADER_BYTES + sample_payload.len()).expect("len");
        wire.extend_from_slice(&frame_len.to_le_bytes());
        wire.push(FRAME_KIND_PCM_AUDIO);
        wire.push(source_byte);
        wire.extend_from_slice(&timestamp_ms.to_le_bytes());
        wire.extend_from_slice(&vad_prob_bits.to_le_bytes());
        wire.push(vad_speech_byte);
        wire.extend_from_slice(&sample_count.to_le_bytes());
        wire.extend_from_slice(sample_payload);
        wire
    }

    #[test]
    fn rejects_invalid_audio_source_truncated_and_trailing_pcm_payloads() {
        let invalid_src = build_raw_audio_frame(2, 0, 0.5_f32.to_bits(), 1, 0, &[]);
        assert!(matches!(
            read_parent_message(&mut Cursor::new(invalid_src)),
            Err(IpcError::InvalidAudioSource { tag: 2 })
        ));

        let mut short_hdr = Vec::new();
        short_hdr.extend_from_slice(&6_u32.to_le_bytes());
        short_hdr.push(FRAME_KIND_PCM_AUDIO);
        short_hdr.extend_from_slice(&[0_u8; 5]);
        assert!(matches!(
            read_parent_message(&mut Cursor::new(short_hdr)),
            Err(IpcError::MalformedAudioChunk { .. })
        ));

        let truncated_samples =
            build_raw_audio_frame(AUDIO_SOURCE_MIC, 100, 0.5_f32.to_bits(), 1, 4, &[0_u8; 8]);
        assert!(matches!(
            read_parent_message(&mut Cursor::new(truncated_samples)),
            Err(IpcError::MalformedAudioChunk { .. })
        ));

        let trailing = build_raw_audio_frame(
            AUDIO_SOURCE_SYSTEM,
            100,
            0.25_f32.to_bits(),
            0,
            1,
            &[0_u8; 5],
        );
        assert!(matches!(
            read_parent_message(&mut Cursor::new(trailing)),
            Err(IpcError::MalformedAudioChunk { .. })
        ));

        assert!(matches!(
            read_parent_message(&mut Cursor::new(vec![0x04, 0x00])),
            Err(IpcError::UnexpectedEof)
        ));
        assert!(matches!(
            read_parent_message(&mut Cursor::new(vec![0x05, 0x00, 0x00, 0x00, 0x01, b'{'])),
            Err(IpcError::UnexpectedEof)
        ));
    }

    #[test]
    fn rejects_malformed_vad_probability_and_vad_speech_fields() {
        let bad_flag = build_raw_audio_frame(AUDIO_SOURCE_MIC, 42, 0.5_f32.to_bits(), 2, 0, &[]);
        assert!(matches!(
            read_parent_message(&mut Cursor::new(bad_flag)),
            Err(IpcError::MalformedAudioChunk { .. })
        ));

        for invalid_prob in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.2] {
            let bad_prob =
                build_raw_audio_frame(AUDIO_SOURCE_SYSTEM, 42, invalid_prob.to_bits(), 0, 0, &[]);
            assert!(
                matches!(
                    read_parent_message(&mut Cursor::new(bad_prob)),
                    Err(IpcError::MalformedAudioChunk { .. })
                ),
                "expected MalformedAudioChunk for vad_probability={invalid_prob:?}"
            );
        }

        // Verify write_audio_samples sanitizes/clamps out-of-range or NaN inputs on the wire.
        let mut wire = Vec::new();
        write_audio_samples(
            &mut wire,
            AudioSource::Mic,
            77,
            VadFrameDecision {
                probability: 1.5,
                is_speech: true,
            },
            &[0.25],
        )
        .expect("write clamped high prob");
        write_audio_samples(
            &mut wire,
            AudioSource::System,
            88,
            VadFrameDecision {
                probability: f32::NAN,
                is_speech: false,
            },
            &[-0.25],
        )
        .expect("write sanitized NaN prob");

        let mut cursor = Cursor::new(wire);
        assert_eq!(
            read_parent_message(&mut cursor).expect("read clamped"),
            Some(ParentMessage::Audio(IpcAudioChunk {
                source: AudioSource::Mic,
                timestamp_ms: 77,
                vad_probability: 1.0,
                vad_speech: true,
                samples: vec![0.25],
            }))
        );
        assert_eq!(
            read_parent_message(&mut cursor).expect("read sanitized"),
            Some(ParentMessage::Audio(IpcAudioChunk {
                source: AudioSource::System,
                timestamp_ms: 88,
                vad_probability: 0.0,
                vad_speech: false,
                samples: vec![-0.25],
            }))
        );
    }

    #[test]
    fn clean_eof_returns_none() {
        let mut empty = Cursor::new(Vec::<u8>::new());
        assert_eq!(read_parent_message(&mut empty).expect("eof parent"), None);
        assert_eq!(read_worker_response(&mut empty).expect("eof worker"), None);
    }

    #[test]
    fn worker_init_round_trips_runtimes_dir_and_defaults_omitted_field_to_none() {
        let with_dir = WorkerRequest::Init(WorkerInitConfig {
            profile_id: "whisper-large-v3-fp32-gpu".to_owned(),
            model_dir: PathBuf::from("C:/Audex/models/whisper-large-v3-fp32-gpu"),
            execution_provider: ExecutionProvider::Auto,
            enable_remote_diarization: false,
            enable_overlap_separation: false,
            diarization_dir: None,
            separation_dir: None,
            runtimes_dir: Some(PathBuf::from("C:/Audex/runtimes")),
        });
        let mut wire = Vec::new();
        write_request(&mut wire, &with_dir).expect("write init with runtimes_dir");
        let decoded = read_parent_message(&mut Cursor::new(wire)).expect("read init");
        assert_eq!(decoded, Some(ParentMessage::Request(with_dir)));

        // Legacy JSON without `runtimes_dir` must deserialize cleanly with `runtimes_dir: None`.
        let legacy_json = r#"{
            "type": "init",
            "profile_id": "whisper-base-fp32-gpu",
            "model_dir": "C:/Audex/models/whisper-base-fp32-gpu",
            "execution_provider": "auto",
            "enable_remote_diarization": false,
            "enable_overlap_separation": false,
            "diarization_dir": null,
            "separation_dir": null
        }"#;
        let legacy_req: WorkerRequest = serde_json::from_str(legacy_json)
            .expect("deserialize legacy init without runtimes_dir");
        assert_eq!(
            legacy_req,
            WorkerRequest::Init(WorkerInitConfig {
                profile_id: "whisper-base-fp32-gpu".to_owned(),
                model_dir: PathBuf::from("C:/Audex/models/whisper-base-fp32-gpu"),
                execution_provider: ExecutionProvider::Auto,
                enable_remote_diarization: false,
                enable_overlap_separation: false,
                diarization_dir: None,
                separation_dir: None,
                runtimes_dir: None,
            })
        );
    }
}
