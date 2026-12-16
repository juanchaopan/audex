//! Streaming 16 kHz mono resampling, safe PCM decoding, downmixing, and RMS metering.

use std::collections::VecDeque;

use audex_core::pipeline::SAMPLE_RATE_16K_HZ;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Fft, FixedSync, ResampleError, Resampler, ResamplerConstructionError, WindowFunction,
};
use thiserror::Error;

/// Target sample rate expected by Silero VAD and all downstream speech recognizers.
pub const TARGET_SAMPLE_RATE_HZ: u32 = SAMPLE_RATE_16K_HZ;

/// Exact frame size delivered to Silero VAD and inference workers (`32 ms` at `16 kHz`).
pub const VAD_FRAME_SAMPLES: usize = 512;

/// Duration of one `512`-sample `16 kHz` VAD frame in milliseconds.
pub const VAD_FRAME_DURATION_MS: u64 = 32;

/// Minimum native WASAPI capture rate accepted by [`MonoResampler`].
pub const MIN_SUPPORTED_SAMPLE_RATE_HZ: u32 = 8_000;

/// Maximum native WASAPI capture rate accepted by [`MonoResampler`].
pub const MAX_SUPPORTED_SAMPLE_RATE_HZ: u32 = 192_000;

/// Floor level in dBFS reported for empty or silent buffers.
pub const SILENCE_DBFS: f32 = -96.0;

/// Sample encoding decoded from raw WASAPI capture packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormat {
    /// 32-bit IEEE 754 little-endian floating-point PCM in `[-1.0, 1.0]`.
    Float32,
    /// 16-bit signed little-endian integer PCM.
    Pcm16,
    /// 24-bit signed little-endian packed integer PCM.
    Pcm24,
    /// 32-bit signed little-endian integer PCM.
    Pcm32,
}

impl SampleFormat {
    /// Returns the number of bytes occupied by one scalar sample in this format.
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Float32 | Self::Pcm32 => 4,
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
        }
    }
}

/// Errors produced while decoding or resampling captured audio.
#[derive(Debug, Error)]
pub enum ResamplerError {
    #[error(
        "unsupported sample rate {sample_rate_hz} Hz (expected {MIN_SUPPORTED_SAMPLE_RATE_HZ}..={MAX_SUPPORTED_SAMPLE_RATE_HZ} Hz)"
    )]
    UnsupportedSampleRate { sample_rate_hz: u32 },
    #[error("channel count must be at least 1")]
    InvalidChannels,
    #[error("packet size arithmetic overflow")]
    SizeOverflow,
    #[error("insufficient PCM bytes: expected at least {expected}, got {actual}")]
    InsufficientBytes { expected: usize, actual: usize },
    #[error("failed to construct FFT resampler: {0}")]
    Construction(#[from] ResamplerConstructionError),
    #[error("failed to resample audio chunk: {0}")]
    Process(#[from] ResampleError),
    #[error("resampler buffer layout mismatch: {0}")]
    BufferLayout(String),
}

/// Replaces non-finite driver samples (`NaN`, `±inf`) with silence so downstream DSP stays finite.
#[inline]
pub(crate) fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

/// Decodes one scalar sample from a little-endian byte chunk of the exact format width.
#[inline]
fn decode_scalar_sample(chunk: &[u8], format: SampleFormat) -> f32 {
    match format {
        SampleFormat::Float32 => {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            sanitize_sample(f32::from_le_bytes(bytes))
        }
        SampleFormat::Pcm16 => {
            let bytes = [chunk[0], chunk[1]];
            f32::from(i16::from_le_bytes(bytes)) / 32_768.0_f32
        }
        SampleFormat::Pcm24 => {
            let raw =
                i32::from(chunk[0]) | (i32::from(chunk[1]) << 8) | (i32::from(chunk[2]) << 16);
            let signed = (raw << 8) >> 8;
            #[allow(clippy::cast_precision_loss)]
            {
                (signed as f32) / 8_388_608.0_f32
            }
        }
        SampleFormat::Pcm32 => {
            let bytes = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let sample = f64::from(i32::from_le_bytes(bytes)) / 2_147_483_648.0_f64;
            #[allow(clippy::cast_possible_truncation)]
            {
                sample as f32
            }
        }
    }
}

/// Safely decodes raw little-endian WASAPI PCM bytes into interleaved `f32` samples.
///
/// When `silent` is `true` (corresponding to `AUDCLNT_BUFFERFLAGS_SILENT`), raw bytes are ignored
/// and `frames * channels` zeroed samples are returned so timestamps and VAD stay continuous.
pub fn decode_pcm_bytes(
    bytes: &[u8],
    format: SampleFormat,
    channels: usize,
    frames: usize,
    silent: bool,
) -> Result<Vec<f32>, ResamplerError> {
    if channels == 0 {
        return Err(ResamplerError::InvalidChannels);
    }
    if frames == 0 {
        return Ok(Vec::new());
    }

    let total_samples = frames
        .checked_mul(channels)
        .ok_or(ResamplerError::SizeOverflow)?;
    if silent {
        return Ok(vec![0.0_f32; total_samples]);
    }

    let width = format.bytes_per_sample();
    let expected_bytes = total_samples
        .checked_mul(width)
        .ok_or(ResamplerError::SizeOverflow)?;
    if bytes.len() < expected_bytes {
        return Err(ResamplerError::InsufficientBytes {
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }

    let mut out = Vec::with_capacity(total_samples);
    for chunk in bytes[..expected_bytes].chunks_exact(width) {
        out.push(decode_scalar_sample(chunk, format));
    }
    Ok(out)
}

/// Decodes a WASAPI packet directly into mono `f32` samples appended to `out`, avoiding an
/// intermediate interleaved buffer allocation on the capture thread.
pub fn decode_pcm_to_mono_into(
    bytes: &[u8],
    format: SampleFormat,
    channels: usize,
    block_align: usize,
    frames: usize,
    silent: bool,
    out: &mut Vec<f32>,
) -> Result<(), ResamplerError> {
    if channels == 0 {
        return Err(ResamplerError::InvalidChannels);
    }
    if frames == 0 {
        return Ok(());
    }
    if silent {
        out.resize(out.len() + frames, 0.0_f32);
        return Ok(());
    }

    let width = format.bytes_per_sample();
    let min_frame_bytes = channels
        .checked_mul(width)
        .ok_or(ResamplerError::SizeOverflow)?;
    let frame_stride = block_align.max(min_frame_bytes);
    let expected_bytes = frames
        .checked_mul(frame_stride)
        .ok_or(ResamplerError::SizeOverflow)?;
    if bytes.len() < expected_bytes {
        return Err(ResamplerError::InsufficientBytes {
            expected: expected_bytes,
            actual: bytes.len(),
        });
    }

    #[allow(clippy::cast_precision_loss)]
    let inv_channels = 1.0_f64 / (channels as f64);
    out.reserve(frames);
    for frame_bytes in bytes[..expected_bytes].chunks_exact(frame_stride) {
        let mut sum = 0.0_f64;
        for sample_bytes in frame_bytes[..min_frame_bytes].chunks_exact(width) {
            sum += f64::from(decode_scalar_sample(sample_bytes, format));
        }
        #[allow(clippy::cast_possible_truncation)]
        out.push((sum * inv_channels) as f32);
    }
    Ok(())
}

/// Downmixes interleaved multi-channel `f32` audio (mono, stereo, 5.1, 7.1, etc.) to mono
/// by averaging all channels per frame.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels == 0 || interleaved.is_empty() {
        return Vec::new();
    }
    if channels == 1 {
        return interleaved.iter().copied().map(sanitize_sample).collect();
    }

    let frame_count = interleaved.len() / channels;
    #[allow(clippy::cast_precision_loss)]
    let inv_channels = 1.0_f64 / (channels as f64);
    let mut mono = Vec::with_capacity(frame_count);

    for frame in interleaved.chunks_exact(channels) {
        let mut sum = 0.0_f64;
        for &sample in frame {
            sum += f64::from(sanitize_sample(sample));
        }
        #[allow(clippy::cast_possible_truncation)]
        mono.push((sum * inv_channels) as f32);
    }
    mono
}

/// Computes the root-mean-square level in dBFS, clamped to `-96.0..=0.0`.
///
/// Empty, silent, or non-finite-only slices return `-96.0` dBFS.
pub fn compute_rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return SILENCE_DBFS;
    }

    let mut sum_sq = 0.0_f64;
    for &sample in samples {
        let clean = sanitize_sample(sample);
        let value = f64::from(clean);
        sum_sq += value * value;
    }

    #[allow(clippy::cast_precision_loss)]
    let mean_sq = sum_sq / (samples.len() as f64);
    if !mean_sq.is_finite() || mean_sq <= 0.0 {
        return SILENCE_DBFS;
    }

    let db = 20.0_f64 * mean_sq.sqrt().log10();
    if !db.is_finite() {
        return SILENCE_DBFS;
    }

    #[allow(clippy::cast_possible_truncation)]
    let db_f32 = db as f32;
    db_f32.clamp(SILENCE_DBFS, 0.0)
}

/// Constructs a synchronous FFT resampler converting mono audio to [`TARGET_SAMPLE_RATE_HZ`].
///
/// Sizes `sub_chunks` against the **output** sample count (targeting `fft_size_out >= 512` for
/// 32 ms chunks) so high native capture rates (96–192 kHz) preserve full 16 kHz speech bandwidth
/// up to ~7.5 kHz instead of shrinking the output FFT block and rolling off high frequencies.
pub fn build_mono_resampler(
    input_sample_rate_hz: usize,
    chunk_size: usize,
) -> Result<Fft<f32>, ResamplerConstructionError> {
    let approx_out =
        chunk_size.saturating_mul(TARGET_SAMPLE_RATE_HZ as usize) / input_sample_rate_hz.max(1);
    let sub_chunks = (approx_out / VAD_FRAME_SAMPLES).max(1);
    Fft::<f32>::new_custom(
        input_sample_rate_hz,
        TARGET_SAMPLE_RATE_HZ as usize,
        chunk_size,
        sub_chunks,
        1,
        WindowFunction::BlackmanHarris2,
        FixedSync::Input,
    )
}

struct FftResamplerState {
    resampler: Fft<f32>,
    input_chunk_size: usize,
    input_buffer: Vec<f32>,
    output_scratch: Vec<f32>,
}

/// Stateful streaming resampler converting any native capture sample rate (`8..=192 kHz`)
/// into exact `512`-sample (`32 ms`) `16 kHz` mono frames.
pub struct MonoResampler {
    input_sample_rate_hz: u32,
    fft_state: Option<FftResamplerState>,
    output_queue: VecDeque<f32>,
}

impl std::fmt::Debug for MonoResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonoResampler")
            .field("input_sample_rate_hz", &self.input_sample_rate_hz)
            .field("passthrough", &self.fft_state.is_none())
            .field("pending_output_samples", &self.output_queue.len())
            .finish()
    }
}

impl MonoResampler {
    /// Creates a new streaming resampler for `input_sample_rate_hz`.
    ///
    /// When `input_sample_rate_hz == 16_000`, uses a zero-FFT passthrough fast path.
    pub fn new(input_sample_rate_hz: u32) -> Result<Self, ResamplerError> {
        if !(MIN_SUPPORTED_SAMPLE_RATE_HZ..=MAX_SUPPORTED_SAMPLE_RATE_HZ)
            .contains(&input_sample_rate_hz)
        {
            return Err(ResamplerError::UnsupportedSampleRate {
                sample_rate_hz: input_sample_rate_hz,
            });
        }

        let fft_state = if input_sample_rate_hz == TARGET_SAMPLE_RATE_HZ {
            None
        } else {
            // Target ~32 ms input chunks to balance FFT quality and low latency.
            let desired_chunk = ((input_sample_rate_hz as usize) * 32 / 1_000).max(256);
            let resampler = build_mono_resampler(input_sample_rate_hz as usize, desired_chunk)?;
            let input_chunk_size = resampler.input_frames_next();
            let output_frames_max = resampler.output_frames_max();
            Some(FftResamplerState {
                resampler,
                input_chunk_size,
                input_buffer: Vec::with_capacity(input_chunk_size * 2),
                output_scratch: vec![0.0_f32; output_frames_max],
            })
        };

        Ok(Self {
            input_sample_rate_hz,
            fft_state,
            output_queue: VecDeque::with_capacity(VAD_FRAME_SAMPLES * 4),
        })
    }

    /// Returns the configured native input sample rate in Hz.
    pub const fn input_sample_rate_hz(&self) -> u32 {
        self.input_sample_rate_hz
    }

    /// Returns `true` when the input rate already matches `16 kHz` and FFT resampling is bypassed.
    pub const fn is_passthrough(&self) -> bool {
        self.fft_state.is_none()
    }

    /// Returns the number of buffered `16 kHz` output samples awaiting a full `512`-sample frame.
    pub fn pending_output_samples(&self) -> usize {
        self.output_queue.len()
    }

    /// Clears internal buffered samples and resets FFT overlap state (used after discontinuities).
    pub fn reset(&mut self) {
        self.output_queue.clear();
        if let Some(state) = &mut self.fft_state {
            state.input_buffer.clear();
            state.resampler.reset();
        }
    }

    /// Pushes mono samples at the native capture rate and returns all complete `512`-sample
    /// `16 kHz` frames produced.
    pub fn push_mono(&mut self, mono_samples: &[f32]) -> Result<Vec<Vec<f32>>, ResamplerError> {
        let mut frames = Vec::new();
        self.push_mono_into(mono_samples, &mut frames)?;
        Ok(frames)
    }

    /// Pushes mono samples at the native capture rate and appends all complete `512`-sample
    /// `16 kHz` frames to `out_frames`.
    pub fn push_mono_into(
        &mut self,
        mono_samples: &[f32],
        out_frames: &mut Vec<Vec<f32>>,
    ) -> Result<(), ResamplerError> {
        if mono_samples.is_empty() {
            return Ok(());
        }

        if let Some(state) = &mut self.fft_state {
            state
                .input_buffer
                .extend(mono_samples.iter().copied().map(sanitize_sample));
            let in_len = state.input_chunk_size;
            let out_max = state.output_scratch.len();
            let mut consumed = 0_usize;
            while state.input_buffer.len().saturating_sub(consumed) >= in_len {
                let input_slice = &state.input_buffer[consumed..consumed + in_len];
                let input_adapter = InterleavedSlice::new(input_slice, 1, in_len)
                    .map_err(|err| ResamplerError::BufferLayout(err.to_string()))?;
                let mut output_adapter =
                    InterleavedSlice::new_mut(&mut state.output_scratch[..out_max], 1, out_max)
                        .map_err(|err| ResamplerError::BufferLayout(err.to_string()))?;

                let res =
                    state
                        .resampler
                        .process_into_buffer(&input_adapter, &mut output_adapter, None);
                match res {
                    Ok((frames_read, frames_written)) => {
                        consumed = consumed.saturating_add(frames_read);
                        self.output_queue
                            .extend(state.output_scratch[..frames_written].iter().copied());
                    }
                    Err(err) => {
                        if consumed > 0 {
                            state.input_buffer.drain(..consumed);
                        }
                        return Err(err.into());
                    }
                }
            }
            if consumed > 0 {
                state.input_buffer.drain(..consumed);
            }
        } else {
            self.output_queue
                .extend(mono_samples.iter().copied().map(sanitize_sample));
        }

        self.drain_complete_frames(out_frames);
        Ok(())
    }

    /// Flushes any buffered partial input/output samples by zero-padding to complete
    /// `512`-sample `16 kHz` frames (used when loopback playback goes idle so trailing speech
    /// reaches downstream ASR endpointing without waiting for the next playback packet).
    pub fn flush_tail_zero_padded(
        &mut self,
        out_frames: &mut Vec<Vec<f32>>,
    ) -> Result<(), ResamplerError> {
        let has_buffered_input = self
            .fft_state
            .as_ref()
            .is_some_and(|state| !state.input_buffer.is_empty());
        if !has_buffered_input && self.output_queue.is_empty() {
            return Ok(());
        }

        if let Some(state) = &mut self.fft_state
            && !state.input_buffer.is_empty()
        {
            // Zero-pad the partial input chunk and push one silent chunk to flush FFT overlap delay.
            let pad_needed = state
                .input_chunk_size
                .saturating_sub(state.input_buffer.len())
                .saturating_add(state.input_chunk_size);
            let zeros = vec![0.0_f32; pad_needed];
            self.push_mono_into(&zeros, out_frames)?;
        }

        if !self.output_queue.is_empty() {
            let rem = self.output_queue.len() % VAD_FRAME_SAMPLES;
            if rem != 0 {
                let pad = VAD_FRAME_SAMPLES - rem;
                self.output_queue.extend(std::iter::repeat_n(0.0_f32, pad));
            }
            self.drain_complete_frames(out_frames);
        }

        Ok(())
    }

    fn drain_complete_frames(&mut self, out_frames: &mut Vec<Vec<f32>>) {
        while self.output_queue.len() >= VAD_FRAME_SAMPLES {
            let frame: Vec<f32> = self.output_queue.drain(..VAD_FRAME_SAMPLES).collect();
            out_frames.push(frame);
        }
    }

    /// Downmixes interleaved multi-channel samples and resamples them into `512`-sample `16 kHz`
    /// mono frames.
    pub fn push_interleaved(
        &mut self,
        interleaved: &[f32],
        channels: usize,
    ) -> Result<Vec<Vec<f32>>, ResamplerError> {
        if channels == 0 {
            return Err(ResamplerError::InvalidChannels);
        }
        let mono = downmix_to_mono(interleaved, channels);
        self.push_mono(&mono)
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;

    fn generate_sine(sample_rate_hz: u32, frequency_hz: f32, duration_secs: f32) -> Vec<f32> {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let total_samples = ((sample_rate_hz as f32) * duration_secs).round() as usize;
        let mut samples = Vec::with_capacity(total_samples);
        #[allow(clippy::cast_precision_loss)]
        let sr = sample_rate_hz as f32;
        for idx in 0..total_samples {
            #[allow(clippy::cast_precision_loss)]
            let t = (idx as f32) / sr;
            samples.push((TAU * frequency_hz * t).sin());
        }
        samples
    }

    #[test]
    fn downmix_handles_mono_stereo_and_5_1_surround() {
        assert_eq!(
            downmix_to_mono(&[0.25, -0.5, f32::NAN], 1),
            vec![0.25, -0.5, 0.0]
        );
        assert_eq!(downmix_to_mono(&[1.0, 0.0, -0.5, 0.5], 2), vec![0.5, 0.0]);

        // 5.1 surround: 6 channels per frame
        let surround = vec![0.6, 0.6, 1.2, 0.0, 0.0, 0.0, -0.6, -0.6, 0.0, 0.0, 0.0, 0.0];
        let mono = downmix_to_mono(&surround, 6);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.4).abs() < 1e-6);
        assert!((mono[1] + 0.2).abs() < 1e-6);
    }

    #[test]
    fn decode_pcm_bytes_handles_float32_pcm16_pcm32_and_silent_flag() {
        let mut f32_bytes = Vec::new();
        f32_bytes.extend_from_slice(&0.5_f32.to_le_bytes());
        f32_bytes.extend_from_slice(&(-0.25_f32).to_le_bytes());
        f32_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        f32_bytes.extend_from_slice(&f32::INFINITY.to_le_bytes());
        let float_samples = decode_pcm_bytes(&f32_bytes, SampleFormat::Float32, 2, 2, false)
            .expect("decode float32");
        assert_eq!(float_samples, vec![0.5, -0.25, 0.0, 0.0]);

        let mut i16_bytes = Vec::new();
        i16_bytes.extend_from_slice(&16_384_i16.to_le_bytes());
        i16_bytes.extend_from_slice(&(-32_768_i16).to_le_bytes());
        let pcm16_samples =
            decode_pcm_bytes(&i16_bytes, SampleFormat::Pcm16, 2, 1, false).expect("decode pcm16");
        assert!((pcm16_samples[0] - 0.5).abs() < 1e-5);
        assert!((pcm16_samples[1] + 1.0).abs() < 1e-5);

        // Silent flag must ignore garbage/empty bytes and emit zeroed samples.
        let silent =
            decode_pcm_bytes(&[], SampleFormat::Float32, 2, 4, true).expect("decode silent");
        assert_eq!(silent, vec![0.0; 8]);

        // 24-bit signed little-endian PCM: +0.5 (0x400000) and -1.0 (0x800000).
        let pcm24_bytes = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80];
        let pcm24_samples =
            decode_pcm_bytes(&pcm24_bytes, SampleFormat::Pcm24, 2, 1, false).expect("decode pcm24");
        assert!((pcm24_samples[0] - 0.5).abs() < 1e-5);
        assert!((pcm24_samples[1] + 1.0).abs() < 1e-5);

        // 32-bit signed little-endian PCM: +0.5 and -1.0.
        let mut pcm32_bytes = Vec::new();
        pcm32_bytes.extend_from_slice(&(1_i32 << 30).to_le_bytes());
        pcm32_bytes.extend_from_slice(&i32::MIN.to_le_bytes());
        let pcm32_samples =
            decode_pcm_bytes(&pcm32_bytes, SampleFormat::Pcm32, 2, 1, false).expect("decode pcm32");
        assert!((pcm32_samples[0] - 0.5).abs() < 1e-5);
        assert!((pcm32_samples[1] + 1.0).abs() < 1e-5);

        // Error paths: zero channels and truncated payload.
        assert!(matches!(
            decode_pcm_bytes(&f32_bytes, SampleFormat::Float32, 0, 1, false),
            Err(ResamplerError::InvalidChannels)
        ));
        assert!(matches!(
            decode_pcm_bytes(&[0, 1, 2], SampleFormat::Float32, 1, 1, false),
            Err(ResamplerError::InsufficientBytes {
                expected: 4,
                actual: 3
            })
        ));
    }

    #[test]
    fn decode_pcm_to_mono_into_matches_decode_then_downmix() {
        let mut raw = Vec::new();
        for sample in [0.8_f32, -0.2_f32, 0.4_f32, 0.4_f32] {
            raw.extend_from_slice(&sample.to_le_bytes());
        }
        let mut direct = Vec::new();
        decode_pcm_to_mono_into(&raw, SampleFormat::Float32, 2, 8, 2, false, &mut direct)
            .expect("direct decode");
        let via_two_step = downmix_to_mono(
            &decode_pcm_bytes(&raw, SampleFormat::Float32, 2, 2, false).expect("decode"),
            2,
        );
        assert_eq!(direct.len(), via_two_step.len());
        for (a, b) in direct.iter().zip(via_two_step.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn compute_rms_dbfs_handles_silence_dc_sine_and_non_finite() {
        assert!((compute_rms_dbfs(&[]) - SILENCE_DBFS).abs() < f32::EPSILON);
        assert!((compute_rms_dbfs(&[0.0; 512]) - SILENCE_DBFS).abs() < f32::EPSILON);
        assert!((compute_rms_dbfs(&[1.0; 512]) - 0.0).abs() < 1e-5);
        assert!((compute_rms_dbfs(&[-1.0; 512]) - 0.0).abs() < 1e-5);

        let sine = generate_sine(TARGET_SAMPLE_RATE_HZ, 1_000.0, 0.5);
        let sine_db = compute_rms_dbfs(&sine);
        // Full-scale sine RMS is 1 / sqrt(2) -> -3.0103 dBFS.
        assert!(
            (sine_db - (-3.0103_f32)).abs() < 0.05,
            "expected ~-3.01 dBFS, got {sine_db}"
        );

        let toxic = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
        let toxic_db = compute_rms_dbfs(&toxic);
        assert!(toxic_db.is_finite());
        assert!((toxic_db - SILENCE_DBFS).abs() < f32::EPSILON);
    }

    #[test]
    fn mono_resampler_passthrough_and_multi_rate_preserve_energy_and_frame_size() {
        for sample_rate in [16_000_u32, 44_100, 48_000, 96_000] {
            let mut resampler = MonoResampler::new(sample_rate).expect("construct resampler");
            assert_eq!(
                resampler.is_passthrough(),
                sample_rate == TARGET_SAMPLE_RATE_HZ
            );

            let input = generate_sine(sample_rate, 440.0, 1.0);
            // Feed in irregular/odd packet sizes to verify zero discontinuities across chunks.
            let mut produced_frames = Vec::new();
            let odd_sizes = [137_usize, 480, 513, 999, 251];
            let mut cursor = 0_usize;
            let mut size_idx = 0_usize;
            while cursor < input.len() {
                let step = odd_sizes[size_idx % odd_sizes.len()].min(input.len() - cursor);
                let batch = resampler
                    .push_mono(&input[cursor..cursor + step])
                    .expect("resample batch");
                produced_frames.extend(batch);
                cursor += step;
                size_idx += 1;
            }

            // 1.0 s at 16 kHz = 16_000 samples -> 31 full 512-sample frames (minus small FFT buffer tail).
            assert!(
                produced_frames.len() >= 28 && produced_frames.len() <= 32,
                "rate {sample_rate}: unexpected frame count {}",
                produced_frames.len()
            );
            for frame in &produced_frames {
                assert_eq!(frame.len(), VAD_FRAME_SAMPLES);
            }

            // Steady-state frames (skip first 2 startup frames) should preserve ~-3.01 dBFS sine energy.
            let steady_samples: Vec<f32> = produced_frames[2..]
                .iter()
                .flat_map(|frame| frame.iter().copied())
                .collect();
            let steady_db = compute_rms_dbfs(&steady_samples);
            assert!(
                (steady_db - (-3.0103_f32)).abs() < 0.35,
                "rate {sample_rate}: expected ~-3.01 dBFS, got {steady_db}"
            );
        }
    }

    #[test]
    fn mono_resampler_high_rates_preserve_6khz_speech_bandwidth() {
        for sample_rate in [48_000_u32, 96_000, 192_000] {
            let mut resampler = MonoResampler::new(sample_rate).expect("construct resampler");
            let input = generate_sine(sample_rate, 6_000.0, 1.0);
            let frames = resampler.push_mono(&input).expect("resample 6 kHz tone");
            assert!(
                frames.len() >= 28,
                "rate {sample_rate}: expected >= 28 frames, got {}",
                frames.len()
            );

            let steady: Vec<f32> = frames[3..].iter().flat_map(|f| f.iter().copied()).collect();
            let steady_db = compute_rms_dbfs(&steady);
            assert!(
                (steady_db - (-3.0103_f32)).abs() < 0.5,
                "rate {sample_rate}: 6 kHz tone attenuated unexpectedly to {steady_db} dBFS"
            );
        }
    }

    #[test]
    fn mono_resampler_rejects_out_of_range_sample_rates() {
        assert!(MonoResampler::new(0).is_err());
        assert!(MonoResampler::new(4_000).is_err());
        assert!(MonoResampler::new(384_000).is_err());
    }
}
