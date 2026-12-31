use rodio::{ChannelCount, SampleRate, Source, buffer::SamplesBuffer};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

static PLAYBACK_RMS_BITS: AtomicU32 = AtomicU32::new(0);

/// Returns the most recent lock-free playback RMS level for barge-in echo gating.
pub(crate) fn current_playback_rms() -> f32 {
    f32::from_bits(PLAYBACK_RMS_BITS.load(Ordering::Relaxed))
}

// 按实际消耗的采样数计算待播时长，不依赖每段长度或播放位置重置。
pub(crate) struct BufferedSource {
    samples: SamplesBuffer,
    buffered: Arc<AtomicUsize>,
    consumed: usize,
    sum_sq: f32,
}

impl BufferedSource {
    pub(crate) fn new(samples: Vec<f32>, rate: SampleRate, buffered: Arc<AtomicUsize>) -> Self {
        buffered.fetch_add(samples.len(), Ordering::Relaxed);
        Self {
            samples: SamplesBuffer::new(ChannelCount::new(1).unwrap(), rate, samples),
            buffered,
            consumed: 0,
            sum_sq: 0.0,
        }
    }

    fn flush_consumed(&mut self) {
        if self.consumed > 0 {
            let rms = (self.sum_sq / self.consumed as f32).sqrt();
            PLAYBACK_RMS_BITS.store(rms.to_bits(), Ordering::Relaxed);
        }
        self.buffered.fetch_sub(self.consumed, Ordering::Relaxed);
        self.consumed = 0;
        self.sum_sq = 0.0;
    }
}

impl Iterator for BufferedSource {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let sample = self.samples.next();
        if let Some(value) = sample {
            self.consumed += 1;
            self.sum_sq += value * value;
        }
        // 每 256 个采样更新一次，避免在音频线程里逐个执行原子操作。
        if self.consumed >= 256 || sample.is_none() {
            self.flush_consumed();
        }
        sample
    }
}

impl Source for BufferedSource {
    fn current_span_len(&self) -> Option<usize> {
        self.samples.current_span_len()
    }
    fn channels(&self) -> ChannelCount {
        self.samples.channels()
    }
    fn sample_rate(&self) -> SampleRate {
        self.samples.sample_rate()
    }
    fn total_duration(&self) -> Option<Duration> {
        self.samples.total_duration()
    }
}

impl Drop for BufferedSource {
    fn drop(&mut self) {
        // 停止播放/丢弃排队音频时，也清除尚未播放的采样计数和参考电平。
        let remaining = self.consumed + self.samples.len();
        let prev = self.buffered.fetch_sub(remaining, Ordering::Relaxed);
        if prev <= remaining {
            PLAYBACK_RMS_BITS.store(0, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_RMS_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn playback_and_cancellation_release_exactly_their_own_samples() {
        let _guard = TEST_RMS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let queued = Arc::new(AtomicUsize::new(0));
        let rate = SampleRate::new(24000).unwrap();
        let mut first = BufferedSource::new(vec![0.5; 1000], rate, queued.clone());
        let second = BufferedSource::new(vec![0.25; 500], rate, queued.clone());
        assert_eq!(queued.load(Ordering::Relaxed), 1500);
        for _ in 0..300 {
            assert_eq!(first.next(), Some(0.5));
        }
        assert_eq!(queued.load(Ordering::Relaxed), 1244);
        drop(first);
        assert_eq!(queued.load(Ordering::Relaxed), 500);
        assert_eq!(second.collect::<Vec<_>>(), vec![0.25; 500]);
        assert_eq!(queued.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn queued_sources_play_in_order_without_inserting_silence() {
        let _guard = TEST_RMS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let queued = Arc::new(AtomicUsize::new(0));
        let rate = SampleRate::new(24000).unwrap();
        let (player, mut output) = rodio::Player::new();
        player.append(BufferedSource::new(vec![0.25; 480], rate, queued.clone()));
        player.append(BufferedSource::new(vec![0.5; 480], rate, queued.clone()));
        let played: Vec<_> = output.by_ref().take(960).collect();
        assert_eq!(&played[..480], &[0.25; 480]);
        assert_eq!(&played[480..], &[0.5; 480]);
        // 再拉取一次，让播放器处理最后一段的结束信号。
        output.next();
        assert_eq!(queued.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn playback_rms_tracks_active_samples_and_resets_on_drop() {
        let _guard = TEST_RMS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let queued = Arc::new(AtomicUsize::new(0));
        let rate = SampleRate::new(24000).unwrap();
        let mut source = BufferedSource::new(vec![0.5; 300], rate, queued);
        for _ in 0..256 {
            assert_eq!(source.next(), Some(0.5));
        }
        assert!((current_playback_rms() - 0.5).abs() < 1e-4);
        drop(source);
        assert_eq!(current_playback_rms(), 0.0);
    }
}
