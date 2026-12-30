//! Hold a safety reserve, then deliver contiguous PCM while synthesis continues.
//! The reserve covers measured synthesis deficit plus codec chunk / scheduling jitter.

const BASE_RESERVE_SECONDS: f64 = 0.65;

// Only simple, short Chinese utterances have a useful character-duration estimate.
// Digits, Latin words, abbreviations and repeated pauses can expand unpredictably.
fn short_chinese_seconds(text: &str) -> Option<f64> {
    let mut spoken = 0;
    let mut punctuation = 0;
    for c in text.chars() {
        match c {
            '\u{4e00}'..='\u{9fff}' => spoken += 1,
            '，' | '。' | '？' | '！' | ',' | '.' | '?' | '!' => punctuation += 1,
            _ => return None,
        }
    }
    (spoken > 0 && spoken + punctuation <= 16 && punctuation <= 2)
        // Keep the existing 0.4s pause allowance, without treating punctuation
        // as additional spoken syllables as well.
        .then_some(spoken as f64 * 0.24 + 0.4)
}

#[derive(Clone)]
pub(crate) struct SpeechPacing {
    rtf: f64,
    reserve_seconds: f64,
    opening: bool,
}

impl Default for SpeechPacing {
    fn default() -> Self {
        Self {
            rtf: 1.0,
            reserve_seconds: BASE_RESERVE_SECONDS,
            opening: true,
        }
    }
}

impl SpeechPacing {
    pub(crate) fn segment(&self, text: &str, sample_rate: u32) -> SegmentAudio {
        SegmentAudio {
            pending: Vec::new(),
            samples: 0,
            sample_rate,
            // Conservative estimate for long or potentially expanding text.
            estimated_seconds: text.chars().count() as f64 * 0.24 + 0.4,
            short_estimated_seconds: short_chinese_seconds(text),
            previous_rtf: self.rtf,
            reserve_seconds: self.reserve_seconds,
            released: false,
            first_chunk: None,
            opening: self.opening,
        }
    }

    pub(crate) fn complete(&mut self, elapsed: f64, audio_seconds: f64, mid_segment_starved: bool) {
        // Tiny replies do not provide enough streaming samples for a useful
        // speed estimate. Never remember cold-start time or invalid timings.
        if audio_seconds < 0.4
            || !audio_seconds.is_finite()
            || !elapsed.is_finite()
            || elapsed <= 0.0
        {
            return;
        }
        self.opening = false;
        let observed = elapsed / audio_seconds;
        // React quickly to a slowdown, ease back gradually after a faster segment.
        self.rtf = observed.max(self.rtf * 0.7 + observed * 0.3);
        // Sentence-boundary waits need earlier delivery, not a larger reserve.
        self.reserve_seconds = if mid_segment_starved {
            (self.reserve_seconds + 0.5).min(3.0)
        } else {
            (self.reserve_seconds - 0.1).max(BASE_RESERVE_SECONDS)
        };
    }
}

pub(crate) struct SegmentAudio {
    pending: Vec<f32>,
    samples: usize,
    sample_rate: u32,
    estimated_seconds: f64,
    short_estimated_seconds: Option<f64>,
    previous_rtf: f64,
    reserve_seconds: f64,
    released: bool,
    first_chunk: Option<(f64, usize)>,
    opening: bool,
}

impl SegmentAudio {
    pub(crate) fn seconds(&self) -> f64 {
        self.samples as f64 / self.sample_rate as f64
    }

    pub(crate) fn push(
        &mut self,
        samples: &[f32],
        elapsed: f64,
        queued_seconds: f64,
    ) -> Option<Vec<f32>> {
        self.samples += samples.len();
        self.pending.extend_from_slice(samples);
        let generated = self.seconds();
        if generated == 0.0 {
            return None;
        }
        // Model loading / prefill precede the first PCM. They are a one-off
        // delay, not a throughput deficit that must be buffered again.
        let (first_at, first_samples) = *self.first_chunk.get_or_insert((elapsed, self.samples));
        let streamed = (self.samples - first_samples) as f64 / self.sample_rate as f64;
        let measured_rtf = if streamed >= 0.4 {
            (elapsed - first_at).max(0.0) / streamed
        } else {
            self.previous_rtf
        };
        // Keep recent history in the decision once learned. React immediately
        // to slowdowns; relax gradually when the first few chunks look faster.
        let rtf = if self.opening {
            measured_rtf
        } else {
            measured_rtf.max(self.previous_rtf * 0.7 + measured_rtf * 0.3)
        } * 1.1;
        // Once throughput is observable, avoid over-buffering simple short
        // replies. Keep the original policy for cold starts, recent starvation,
        // slow generation (including slow history), and uncertain text duration.
        let estimated_seconds = if !self.opening
            && streamed >= 0.4
            && rtf <= 1.5
            && self.reserve_seconds <= BASE_RESERVE_SECONDS
        {
            self.short_estimated_seconds
                .unwrap_or(self.estimated_seconds)
        } else {
            self.estimated_seconds
        };
        let remaining = (estimated_seconds - generated).max(0.0);
        let mut reserve = self.reserve_seconds + (rtf - 1.0).max(0.0) * remaining;
        // The first reply keeps the existing 1.2s audio budget. Later replies
        // may use up to 3s when history/length indicates a sustained deficit.
        // These are audio durations, not wall-clock latency promises. Always
        // cap even learned reserves so a long reply cannot accumulate an
        // unbounded opening delay. Short replies still flush on completion.
        reserve = reserve.min(if self.opening { 1.2 } else { 3.0 });
        let ready = self.pending.len() as f64 / self.sample_rate as f64 + queued_seconds;
        // Do not infer throughput from the tiny initial codec frames. Once opened,
        // never withhold subsequent PCM (which would itself create a mid-word gap).
        if self.released || (generated >= 0.6 && ready >= reserve) {
            self.released = true;
            Some(std::mem::take(&mut self.pending))
        } else {
            None
        }
    }

    // A short final utterance must play even if it never fills the safety reserve.
    pub(crate) fn finish(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.pending)
    }

    pub(crate) fn streaming_timing(&self, elapsed: f64) -> (f64, f64) {
        match self.first_chunk {
            Some((first_at, first_samples)) if self.samples > first_samples => (
                (elapsed - first_at).max(0.0),
                (self.samples - first_samples) as f64 / self.sample_rate as f64,
            ),
            _ => (elapsed, self.seconds()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_generation_starts_before_completion_without_losing_or_repeating_pcm() {
        let mut segment =
            SpeechPacing::default().segment("我们先听第一句话，然后继续介绍后面的内容。", 100);
        let mut played = Vec::new();
        let mut first = None;
        let mut queued: f64 = 0.0;
        for step in 1..=20 {
            queued = (queued - 0.14).max(0.0);
            let samples = vec![step as f32; 20];
            if let Some(pcm) = segment.push(&samples, step as f64 * 0.14, queued) {
                first.get_or_insert(step);
                queued += pcm.len() as f64 / 100.0;
                played.extend(pcm);
            }
            if first.is_some() {
                assert!(queued > 0.0);
            }
        }
        played.extend(segment.finish());
        assert!(first.unwrap() < 10);
        assert_eq!(
            played,
            (1..=20)
                .flat_map(|i| vec![i as f32; 20])
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn slow_continuation_builds_a_larger_reserve_and_plays_without_starving() {
        let mut pacing = SpeechPacing::default();
        pacing.complete(3.0, 2.0, false);
        let mut segment = pacing.segment("接下来保持自然的句子长度，根据实际速度调整缓冲。", 100);
        let mut queued: f64 = 0.0;
        let mut started = false;
        let mut first = 0;
        for step in 1..=40 {
            if started {
                assert!(queued >= 0.3, "buffer ran out at step {step}");
            }
            queued = (queued - 0.3).max(0.0);
            if let Some(pcm) = segment.push(&[0.5; 20], step as f64 * 0.3, queued) {
                if !started {
                    first = step;
                }
                started = true;
                queued += pcm.len() as f64 / 100.0;
            }
        }
        assert!(first > 10 && first < 40);
        assert!(segment.finish().is_empty());
    }

    #[test]
    fn short_tail_flushes_once_and_existing_audio_allows_earlier_delivery() {
        let pacing = SpeechPacing::default();
        let mut short = pacing.segment("你好。", 100);
        assert!(short.push(&[0.25; 40], 0.6, 0.0).is_none());
        assert_eq!(short.finish(), vec![0.25; 40]);
        assert!(short.finish().is_empty());
        let mut next = pacing.segment("后续的完整句子可以借助已有的缓冲提前入队。", 100);
        assert_eq!(next.push(&[0.5; 80], 0.6, 3.0).unwrap().len(), 80);
    }

    /// Each trace segment is a separate reply: the player is empty at its start,
    /// while only successful streaming-speed observations survive across replies.
    #[test]
    #[ignore = "requires ECHOCHAT_SPEECH_TRACE; replays measured timings without audio"]
    fn replay_independent_replies() {
        let reports: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("ECHOCHAT_SPEECH_TRACE").unwrap()).unwrap(),
        )
        .unwrap();
        let results = replay_reports(&reports, false);
        let output = serde_json::to_string_pretty(&results).unwrap();
        if let Ok(path) = std::env::var("ECHOCHAT_SPEECH_REPLAY_OUTPUT") {
            std::fs::write(path, &output).unwrap();
        }
        eprintln!("{output}");
    }

    fn replay_reports(reports: &serde_json::Value, legacy: bool) -> Vec<serde_json::Value> {
        let mut results = Vec::new();
        for report in reports.as_array().unwrap() {
            let mut pacing = SpeechPacing::default();
            for part in report["segments"].as_array().unwrap() {
                let mut audio = pacing.segment(part["text"].as_str().unwrap(), 24000);
                // Disabling just this estimate reproduces the previous production
                // policy; all playback, speed learning and starvation handling is shared.
                if legacy {
                    audio.short_estimated_seconds = None;
                }
                let elapsed = part["synthesis_seconds"].as_f64().unwrap();
                let mut first = None;
                let mut end: f64 = 0.0;
                let mut gaps = Vec::new();
                let mut emitted = 0;
                let mut expected = 0;
                let mut append = |now: f64, pcm: Vec<f32>| {
                    if pcm.is_empty() {
                        return;
                    }
                    if first.is_some() && now > end + 0.02 {
                        gaps.push(now - end);
                    }
                    first.get_or_insert(now);
                    end = end.max(now) + pcm.len() as f64 / 24000.0;
                    emitted += pcm.len();
                };
                for frame in part["frames"].as_array().unwrap() {
                    let at = frame["at"].as_f64().unwrap();
                    let count = (frame["seconds"].as_f64().unwrap() * 24000.0).round() as usize;
                    expected += count;
                    // Until release the player is empty; once released, push never
                    // withholds another chunk, so no queued estimate is required.
                    if let Some(pcm) = audio.push(&vec![0.5; count], at, 0.0) {
                        append(at, pcm);
                    }
                }
                append(elapsed, audio.finish());
                assert_eq!(expected, emitted, "PCM lost or duplicated");
                let (stream_elapsed, stream_seconds) = audio.streaming_timing(elapsed);
                pacing.complete(stream_elapsed, stream_seconds, !gaps.is_empty());
                results.push(
                    serde_json::json!({"threads":report["threads"], "text":part["text"],
                    "repeat":part["repeat"], "first_play_seconds":first, "gap_seconds":gaps,
                    "audio_seconds":expected as f64 / 24000.0, "synthesis_seconds":elapsed}),
                );
            }
        }
        results
    }

    #[test]
    fn measured_short_reply_starts_earlier_without_extra_gaps_or_changed_long_replies() {
        let reports: serde_json::Value = serde_json::from_str(include_str!(
            "../../artifacts/speech-performance/optimization-2026-11-24/current.json"
        ))
        .unwrap();
        let before = replay_reports(&reports, true);
        let after = replay_reports(&reports, false);
        assert_eq!(before.len(), 6);
        let saved = before[3]["first_play_seconds"].as_f64().unwrap()
            - after[3]["first_play_seconds"].as_f64().unwrap();
        assert!(
            (0.7..0.85).contains(&saved),
            "expected one codec block less waiting: {saved}"
        );
        assert!(after[3]["gap_seconds"].as_array().unwrap().is_empty());
        for index in [0, 1, 2, 4, 5] {
            assert_eq!(
                before[index], after[index],
                "cold start and long replies must retain their policy"
            );
        }
        // Separate measurements at different thread counts must not gain gaps.
        for fixture in [
            include_str!("../../artifacts/speech-performance/optimization-2026-11-23/threads.json"),
            include_str!(
                "../../artifacts/speech-performance/optimization-2026-11-24/short-buffer/validation-trace.json"
            ),
        ] {
            let reports: serde_json::Value = serde_json::from_str(fixture).unwrap();
            for (before, after) in replay_reports(&reports, true)
                .iter()
                .zip(replay_reports(&reports, false))
            {
                assert!(
                    after["first_play_seconds"].as_f64().unwrap()
                        <= before["first_play_seconds"].as_f64().unwrap()
                );
                assert_eq!(before["gap_seconds"], after["gap_seconds"]);
            }
        }
    }

    #[test]
    fn uncertain_text_slow_generation_and_recent_starvation_keep_original_buffering() {
        let mut learned = SpeechPacing::default();
        learned.complete(2.4, 2.0, false);
        let mut starved = learned.clone();
        starved.complete(2.4, 2.0, true);
        let mut slow_history = learned.clone();
        slow_history.complete(5.0, 2.0, false);
        let short = "你好，今天有什么想聊的？";
        let mut scenarios = vec![
            (SpeechPacing::default(), short, 1.2), // first reply
            (starved, short, 1.2),                 // recent underrun
            (slow_history, short, 1.2),            // current frames recover before history does
            (learned.clone(), short, 2.0),         // current frames slow down
        ];
        for text in [
            "现在是2026年。",
            "Hello, world!",
            "请读API。",
            "好，嗯，先说吧。",
            "嗯……好的。",
            "我们可以先把问题说清楚，再一步一步找到合适的办法。",
        ] {
            scenarios.push((learned.clone(), text, 1.2));
        }
        for (pacing, text, rtf) in scenarios {
            let mut current = pacing.segment(text, 100);
            let mut previous = pacing.segment(text, 100);
            previous.short_estimated_seconds = None;
            for step in 1..=25 {
                let frame = vec![step as f32; 20];
                let at = 0.4 + step as f64 * 0.2 * rtf;
                assert_eq!(
                    current.push(&frame, at, 0.0),
                    previous.push(&frame, at, 0.0),
                    "{text}"
                );
            }
            assert_eq!(current.finish(), previous.finish());
        }
    }

    #[test]
    #[ignore = "requires ECHOCHAT_SPEECH_TRACE; compares policies on identical audio timings"]
    fn compare_short_reply_buffering() {
        let reports: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("ECHOCHAT_SPEECH_TRACE").unwrap()).unwrap(),
        )
        .unwrap();
        let before = replay_reports(&reports, true);
        let after = replay_reports(&reports, false);
        let output = serde_json::to_string_pretty(&serde_json::json!({
            "scope": "same native PCM arrival timings, independent playback queues, learned speed across replies; excludes microphone, chat, model load and audio device",
            "before":before, "after":after
        })).unwrap();
        if let Ok(path) = std::env::var("ECHOCHAT_SPEECH_REPLAY_OUTPUT") {
            std::fs::write(path, &output).unwrap();
        }
        eprintln!("{output}");
    }

    /// Replay native PCM timings through the production pacing policy. This
    /// measures scheduling gaps, not acoustic silence inside generated speech.
    #[test]
    #[ignore = "requires a trace from scripts/benchmark_speech.py"]
    fn replay_native_trace() {
        let path = std::env::var("ECHOCHAT_SPEECH_TRACE").expect("set ECHOCHAT_SPEECH_TRACE");
        let reports: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let mut comparisons = Vec::new();
        for report in reports.as_array().unwrap() {
            let segments = report["segments"].as_array().unwrap();
            let mut pacing = SpeechPacing::default();
            let mut clock = 0.0;
            let mut old_end: f64 = 0.0;
            let mut new_end: f64 = 0.0;
            let mut old_first = None;
            let mut new_first = None;
            let mut old_gaps = Vec::new();
            let mut new_gaps = Vec::new();
            let mut mid_segment_gaps = 0;
            let mut emitted = 0;
            let mut expected = 0;
            for part in segments {
                let mut audio = pacing.segment(part["text"].as_str().unwrap(), 24000);
                let elapsed = part["synthesis_seconds"].as_f64().unwrap();
                let duration = part["audio_seconds"].as_f64().unwrap();
                let mut starved = false;
                let mut opened = false;
                for frame in part["frames"].as_array().unwrap() {
                    let at = frame["at"].as_f64().unwrap();
                    let now = clock + at;
                    let count = (frame["seconds"].as_f64().unwrap() * 24000.0).round() as usize;
                    expected += count;
                    if let Some(pcm) = audio.push(&vec![0.5; count], at, (new_end - now).max(0.0)) {
                        if new_first.is_some() && now > new_end + 0.02 {
                            new_gaps.push(now - new_end);
                            mid_segment_gaps += usize::from(opened);
                            starved |= opened;
                        }
                        new_first.get_or_insert(now);
                        new_end = new_end.max(now) + pcm.len() as f64 / 24000.0;
                        emitted += pcm.len();
                        opened = true;
                    }
                }
                let now = clock + elapsed;
                let tail = audio.finish();
                if !tail.is_empty() {
                    if new_first.is_some() && now > new_end + 0.02 {
                        new_gaps.push(now - new_end);
                        mid_segment_gaps += usize::from(opened);
                        starved |= opened;
                    }
                    new_first.get_or_insert(now);
                    new_end = new_end.max(now) + tail.len() as f64 / 24000.0;
                    emitted += tail.len();
                }
                pacing.complete(elapsed, duration, starved);
                if old_first.is_some() && now > old_end + 0.02 {
                    old_gaps.push(now - old_end);
                }
                old_first.get_or_insert(now);
                old_end = old_end.max(now) + duration;
                clock = now;
            }
            assert_eq!(emitted, expected, "PCM lost or duplicated");
            let comparison = serde_json::json!({"threads": report["threads"],
                "first_play_before": old_first, "first_play_after": new_first,
                "gaps_before": old_gaps, "gaps_after": new_gaps,
                "mid_segment_gaps_after": mid_segment_gaps,
                "audio_seconds": expected as f64 / 24000.0});
            eprintln!("{comparison}");
            comparisons.push(comparison);
        }
        if let Ok(output) = std::env::var("ECHOCHAT_SPEECH_REPLAY_OUTPUT") {
            std::fs::write(output, serde_json::to_string_pretty(&comparisons).unwrap()).unwrap();
        }
    }
}
