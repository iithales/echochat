//! Local neural end-of-utterance detection, independent of UI polling cadence.
use sherpa_onnx::{LinearResampler, SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};

pub struct UtteranceDetector {
    vad: VoiceActivityDetector,
    resampler: LinearResampler,
}

impl UtteranceDetector {
    #[cfg(test)]
    pub fn new(input_rate: u32) -> Result<Self, String> {
        Self::with_silence(input_rate, 1200)
    }

    pub fn with_silence(input_rate: u32, silence_ms: u32) -> Result<Self, String> {
        if !matches!(silence_ms, 600 | 800 | 1200) {
            return Err("停顿时长仅支持 600、800 或 1200 毫秒".into());
        }
        let path = std::env::var_os("ECHOCHAT_VAD_MODEL")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(|home| std::path::PathBuf::from(home).join("models/silero_vad.onnx"))
            })
            .ok_or("无法确定人声检测模型路径，请设置 ECHOCHAT_VAD_MODEL")?;
        if !path.is_file() {
            return Err("缺少本地人声检测模型，请先运行 python3 scripts/download_vad.py".into());
        }
        let config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(path.to_string_lossy().into_owned()),
                threshold: 0.5,
                min_silence_duration: silence_ms as f32 / 1000.0,
                min_speech_duration: 0.25,
                window_size: 512,
                // Leave room for VAD padding under ASR's 60-second bound.
                max_speech_duration: 58.0,
            },
            sample_rate: 16000,
            num_threads: 1,
            provider: Some("cpu".into()),
            ..Default::default()
        };
        Ok(Self {
            vad: VoiceActivityDetector::create(&config, 90.0).ok_or("无法加载人声检测模型")?,
            resampler: LinearResampler::create(input_rate as i32, 16000)
                .ok_or("无法创建麦克风重采样器")?,
        })
    }

    #[cfg(test)]
    pub fn push(&self, samples: &[f32]) -> Option<Vec<f32>> {
        let samples = self.resampler.resample(samples, false);
        for chunk in samples.chunks(512) {
            self.vad.accept_waveform(chunk);
            if let Some(segment) = self.vad.front() {
                let audio = segment.samples().to_vec();
                self.vad.pop();
                return Some(audio);
            }
        }
        None
    }

    pub fn speaking(&self) -> bool {
        self.vad.detected()
    }

    /// Deliver the same resampled frames to VAD and streaming ASR. Stop at the
    /// first endpoint; audio after it must not leak into the current question.
    pub fn stream_frames(
        &self,
        samples: &[f32],
        mut frame: impl FnMut(&[f32], bool, bool),
    ) -> bool {
        let samples = self.resampler.resample(samples, false);
        for chunk in samples.chunks(512) {
            self.vad.accept_waveform(chunk);
            let ended = self.vad.front().is_some();
            frame(chunk, self.vad.detected(), ended);
            if ended {
                self.vad.pop();
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_silence_durations() {
        assert!(UtteranceDetector::with_silence(16000, 500).is_err());
        assert!(UtteranceDetector::with_silence(16000, 1000).is_err());
    }

    #[test]
    #[ignore = "requires installed Silero VAD and local speech fixture; no microphone"]
    fn fast_mode_ends_the_same_utterance_earlier() {
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        // Isolate one speech clip. The full fixture has an internal pause longer
        // than 800 ms, so fast mode intentionally remains an opt-in setting.
        let clip_end = (wave.sample_rate() as usize * 3).min(wave.samples().len());
        let samples = [
            &wave.samples()[..clip_end],
            &vec![0.0; wave.sample_rate() as usize * 3],
        ]
        .concat();
        let chunk_size = wave.sample_rate() as usize / 50;
        let mut endpoints = Vec::new();
        for pause in [800, 1200] {
            let detector =
                UtteranceDetector::with_silence(wave.sample_rate() as u32, pause).unwrap();
            for _ in 0..100 {
                assert!(detector.push(&vec![0.0; chunk_size]).is_none());
            }
            let endpoint = samples
                .chunks(chunk_size)
                .enumerate()
                .find_map(|(index, chunk)| {
                    detector.push(chunk).map(|audio| {
                        assert!(audio.len() > 4000);
                        (index + 1) as f64 * chunk_size as f64 / wave.sample_rate() as f64
                    })
                })
                .expect("fixture must produce a complete utterance");
            endpoints.push(endpoint);
        }
        let saved = endpoints[1] - endpoints[0];
        eprintln!(
            "VAD endpoint: fast={:.3}s relaxed={:.3}s saved={:.3}s",
            endpoints[0], endpoints[1], saved
        );
        assert!((0.3..=0.6).contains(&saved));
    }

    #[test]
    #[ignore = "requires the installed Silero VAD model and local WAV fixture"]
    fn silence_waits_and_real_speech_ends_without_a_button() {
        let detector = UtteranceDetector::new(44100).unwrap();
        // More than one minute of silence must never trigger an empty question.
        for _ in 0..700 {
            assert!(detector.push(&vec![0.0; 8820]).is_none());
        }
        assert!(!detector.speaking());
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        assert_eq!(wave.sample_rate(), 44100);
        let mut segments = Vec::new();
        for chunk in wave.samples().chunks(8820) {
            if let Some(audio) = detector.push(chunk) {
                segments.push(audio);
            }
        }
        // Natural trailing silence, not flush(), must close the utterance.
        for _ in 0..10 {
            if let Some(audio) = detector.push(&vec![0.0; 8820]) {
                segments.push(audio);
            }
        }
        assert!(
            !segments.is_empty(),
            "speech should finish after trailing silence"
        );
        assert!(segments.iter().all(|s| s.len() > 16000 / 4));
        eprintln!("自动检测到 {} 段语音", segments.len());
    }
}
