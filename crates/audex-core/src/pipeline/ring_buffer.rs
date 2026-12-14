//! In-memory pre-speech PCM ring buffer (1.5 s per audio source, zero disk writes).

use std::collections::VecDeque;

use crate::ports::{AudioSource, DualAudioFrame};

/// Canonical 16 kHz sample rate expected by Silero VAD and local ASR models.
pub const SAMPLE_RATE_16K_HZ: u32 = 16_000;

/// Maximum pre-speech PCM samples retained in RAM per [`AudioSource`] (`1.5 s` at 16 kHz).
pub const PRE_SPEECH_MAX_SAMPLES_PER_SOURCE: usize = 24_000;

#[derive(Debug, Default)]
struct SourceQueue {
    frames: VecDeque<DualAudioFrame>,
    total_samples: usize,
}

impl SourceQueue {
    fn push(&mut self, mut frame: DualAudioFrame, max_samples: usize) {
        if frame.samples.is_empty() || max_samples == 0 {
            return;
        }

        if frame.samples.len() > max_samples {
            let trim_count = frame.samples.len() - max_samples;
            frame.samples.drain(..trim_count);
            if frame.sample_rate_hz > 0 {
                let trim_ms = (trim_count as u64)
                    .saturating_mul(1_000)
                    .checked_div(u64::from(frame.sample_rate_hz))
                    .unwrap_or(0);
                frame.timestamp_ms = frame.timestamp_ms.saturating_add(trim_ms);
            }
            self.frames.clear();
            self.total_samples = frame.samples.len();
            self.frames.push_back(frame);
            return;
        }

        self.total_samples = self.total_samples.saturating_add(frame.samples.len());
        self.frames.push_back(frame);

        while self.total_samples > max_samples {
            if let Some(evicted) = self.frames.pop_front() {
                self.total_samples = self.total_samples.saturating_sub(evicted.samples.len());
            } else {
                self.total_samples = 0;
                break;
            }
        }
    }

    fn drain_into(&mut self, dest: &mut Vec<DualAudioFrame>) {
        dest.extend(self.frames.drain(..));
        self.total_samples = 0;
    }

    fn clear(&mut self) {
        self.frames.clear();
        self.total_samples = 0;
    }
}

/// Strictly in-memory FIFO ring buffer retaining up to `1.5 s` (`24_000` samples at 16 kHz)
/// of recent audio per [`AudioSource`] (`Me` and `Remote`).
///
/// Used while monitoring for speech onset so opening words captured during inference worker
/// cold start are replayed without losing audio and without ever writing raw PCM to disk.
#[derive(Debug)]
pub struct PreSpeechRingBuffer {
    max_samples_per_source: usize,
    me: SourceQueue,
    remote: SourceQueue,
}

impl Default for PreSpeechRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl PreSpeechRingBuffer {
    /// Creates a ring buffer capped at [`PRE_SPEECH_MAX_SAMPLES_PER_SOURCE`] (`24_000`)
    /// samples per audio source.
    pub fn new() -> Self {
        Self::with_max_samples_per_source(PRE_SPEECH_MAX_SAMPLES_PER_SOURCE)
    }

    /// Creates a ring buffer with an explicit per-source sample cap.
    pub fn with_max_samples_per_source(max_samples_per_source: usize) -> Self {
        Self {
            max_samples_per_source,
            me: SourceQueue::default(),
            remote: SourceQueue::default(),
        }
    }

    /// Returns the maximum number of samples retained per audio source.
    pub const fn max_samples_per_source(&self) -> usize {
        self.max_samples_per_source
    }

    /// Returns the number of currently buffered samples for `source`.
    pub const fn buffered_samples(&self, source: AudioSource) -> usize {
        match source {
            AudioSource::Me => self.me.total_samples,
            AudioSource::Remote => self.remote.total_samples,
        }
    }

    /// Returns the total number of frames currently buffered across both sources.
    pub fn len(&self) -> usize {
        self.me.frames.len() + self.remote.frames.len()
    }

    /// Returns `true` when neither source has any buffered frames.
    pub fn is_empty(&self) -> bool {
        self.me.frames.is_empty() && self.remote.frames.is_empty()
    }

    /// Appends a frame to its source queue, evicting oldest frames if the source cap is exceeded.
    pub fn push(&mut self, frame: DualAudioFrame) {
        let cap = self.max_samples_per_source;
        match frame.source {
            AudioSource::Me => self.me.push(frame, cap),
            AudioSource::Remote => self.remote.push(frame, cap),
        }
    }

    /// Drains all buffered frames from both sources, ordered stably by `timestamp_ms`.
    pub fn drain_ordered(&mut self) -> Vec<DualAudioFrame> {
        let mut drained = Vec::with_capacity(self.len());
        self.me.drain_into(&mut drained);
        self.remote.drain_into(&mut drained);
        drained.sort_by_key(|frame| frame.timestamp_ms);
        drained
    }

    /// Clears all buffered frames from memory.
    pub fn clear(&mut self) {
        self.me.clear();
        self.remote.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(
        source: AudioSource,
        timestamp_ms: u64,
        sample_count: usize,
        marker: f32,
    ) -> DualAudioFrame {
        DualAudioFrame {
            source,
            samples: vec![marker; sample_count],
            sample_rate_hz: SAMPLE_RATE_16K_HZ,
            rms_dbfs: -24.0,
            timestamp_ms,
        }
    }

    #[test]
    fn enforces_exact_24000_sample_cap_per_source_with_fifo_eviction() {
        let mut buf = PreSpeechRingBuffer::new();
        assert_eq!(buf.max_samples_per_source(), 24_000);
        assert!(buf.is_empty());

        // 50 frames * 480 samples = exactly 24,000 samples (1.5 s at 16 kHz).
        for idx in 0_u16..50 {
            let ts = u64::from(idx) * 30;
            buf.push(make_frame(AudioSource::Me, ts, 480, f32::from(idx)));
            buf.push(make_frame(
                AudioSource::Remote,
                ts + 10,
                480,
                100.0 + f32::from(idx),
            ));
        }

        assert_eq!(buf.buffered_samples(AudioSource::Me), 24_000);
        assert_eq!(buf.buffered_samples(AudioSource::Remote), 24_000);
        assert_eq!(buf.len(), 100);

        // Pushing 3 more frames on Me evicts the 3 oldest Me frames (timestamps 0, 30, 60)
        // without touching Remote.
        for idx in 50_u16..53 {
            buf.push(make_frame(
                AudioSource::Me,
                u64::from(idx) * 30,
                480,
                f32::from(idx),
            ));
        }
        assert_eq!(buf.buffered_samples(AudioSource::Me), 24_000);
        assert_eq!(buf.buffered_samples(AudioSource::Remote), 24_000);

        let drained = buf.drain_ordered();
        assert!(buf.is_empty());
        assert_eq!(buf.buffered_samples(AudioSource::Me), 0);
        assert_eq!(buf.buffered_samples(AudioSource::Remote), 0);

        let me_timestamps: Vec<u64> = drained
            .iter()
            .filter(|f| f.source == AudioSource::Me)
            .map(|f| f.timestamp_ms)
            .collect();
        assert_eq!(me_timestamps.len(), 50);
        assert_eq!(me_timestamps.first(), Some(&90));
        assert_eq!(me_timestamps.last(), Some(&(52 * 30)));

        let remote_timestamps: Vec<u64> = drained
            .iter()
            .filter(|f| f.source == AudioSource::Remote)
            .map(|f| f.timestamp_ms)
            .collect();
        assert_eq!(remote_timestamps.len(), 50);
        assert_eq!(remote_timestamps.first(), Some(&10));
    }

    #[test]
    fn drain_ordered_sorts_interleaved_sources_by_timestamp_and_handles_oversized_frames() {
        let mut buf = PreSpeechRingBuffer::new();
        buf.push(make_frame(AudioSource::Remote, 300, 512, 3.0));
        buf.push(make_frame(AudioSource::Me, 100, 512, 1.0));
        buf.push(make_frame(AudioSource::Remote, 200, 512, 2.0));
        buf.push(make_frame(AudioSource::Me, 400, 512, 4.0));

        let ordered = buf.drain_ordered();
        let summary: Vec<(AudioSource, u64)> =
            ordered.iter().map(|f| (f.source, f.timestamp_ms)).collect();
        assert_eq!(
            summary,
            vec![
                (AudioSource::Me, 100),
                (AudioSource::Remote, 200),
                (AudioSource::Remote, 300),
                (AudioSource::Me, 400),
            ]
        );

        // Single oversized frame (32,000 samples = 2.0 s) is trimmed to the tail 24,000 samples
        // and timestamp advances by 500 ms.
        let mut samples = Vec::with_capacity(32_000);
        for i in 0_u16..32_000 {
            samples.push(f32::from(i));
        }
        buf.push(DualAudioFrame {
            source: AudioSource::Me,
            samples,
            sample_rate_hz: SAMPLE_RATE_16K_HZ,
            rms_dbfs: -18.0,
            timestamp_ms: 1_000,
        });
        assert_eq!(buf.buffered_samples(AudioSource::Me), 24_000);
        let trimmed = buf.drain_ordered();
        assert_eq!(trimmed.len(), 1);
        assert_eq!(trimmed[0].samples.len(), 24_000);
        assert_eq!(trimmed[0].samples[0], 8_000.0);
        assert_eq!(trimmed[0].timestamp_ms, 1_500);
    }
}
