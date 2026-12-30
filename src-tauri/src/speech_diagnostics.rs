//! Manual listening experiment using the application's actual model and splitter.
//! Run: cargo test --manifest-path src-tauri/Cargo.toml generate_listening_samples -- --ignored --nocapture
use super::*;
use serde_json::json;

// A virtual player preserves the real PCM and inserts only scheduling gaps.
// It deliberately excludes device latency and acoustic pauses inside the PCM.
#[derive(Default)]
struct Timeline {
    pcm: Vec<f32>,
    first: Option<f64>,
    gaps: Vec<f64>,
}

impl Timeline {
    fn end(&self) -> f64 {
        self.pcm.len() as f64 / 24000.0
    }

    fn append(&mut self, now: f64, pcm: &[f32]) -> bool {
        if pcm.is_empty() {
            return false;
        }
        let gap = now - self.end();
        let starved = self.first.is_some() && gap > 0.02;
        if starved {
            self.gaps.push(gap);
        }
        self.first.get_or_insert(now);
        self.pcm
            .resize(self.pcm.len().max((now * 24000.0).ceil() as usize), 0.0);
        self.pcm.extend_from_slice(pcm);
        starved
    }
}

#[test]
#[ignore = "requires local Ollama and Kokoro; measures the full live text-to-voice path without sound output"]
fn benchmark_live_chat_voice() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    let preparing = Instant::now();
    let tts = cached_tts().unwrap();
    let prepare_seconds = preparing.elapsed().as_secs_f64();
    let config = GenerationConfig {
        sid: 3,
        speed: 1.0,
        ..Default::default()
    };
    let start = Instant::now();
    let mut child = Command::new("node")
        .args(["--experimental-strip-types", "scripts/benchmark_reply.mjs"])
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".."))
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    let reading = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx
                .send(line.map_err(|e| e.to_string()).and_then(|line| {
                    serde_json::from_str::<serde_json::Value>(&line).map_err(|e| e.to_string())
                }))
                .is_err()
            {
                break;
            }
        }
    });
    let mut pending = SpeechText::default();
    let mut finished = false;
    let mut first_text = None;
    let mut first_synthesis = None;
    let mut last_input = Instant::now();
    let mut reply = String::new();
    let mut spoken = String::new();
    let mut timeline = Timeline::default();
    let mut parts = Vec::new();
    loop {
        // Drain arrivals before selecting the next natural phrase. The reader
        // keeps receiving text while this thread is generating the last phrase.
        while !finished {
            match rx.try_recv() {
                Ok(value) => {
                    let value = value.unwrap();
                    if let Some(text) = value["text"].as_str() {
                        first_text.get_or_insert(start.elapsed().as_secs_f64());
                        reply.push_str(text);
                        pending.push(text).unwrap();
                        last_input = Instant::now();
                    }
                    finished = value["done"] == true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => panic!("chat ended without completion"),
            }
        }
        let first = first_synthesis.is_none();
        let idle = last_input.elapsed() >= Duration::from_millis(if first { 150 } else { 700 });
        let chunk = if first {
            pending.take_opening(finished, idle)
        } else {
            pending.take(finished, idle)
        };
        let Some(chunk) = chunk else {
            if finished {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(65), "chat timed out");
            std::thread::sleep(Duration::from_millis(10));
            continue;
        };
        spoken.push_str(&chunk);
        first_synthesis.get_or_insert(start.elapsed().as_secs_f64());
        let generated = Instant::now();
        let received = Arc::new(Mutex::new(Vec::new()));
        let callback = received.clone();
        // Preserve callback arrival timestamps, not just final synthesis duration.
        let audio = tts
            .generate_with_config(
                &chunk,
                &config,
                Some(move |pcm: &[f32], _: f32| {
                    callback
                        .lock()
                        .unwrap()
                        .push((start.elapsed().as_secs_f64(), pcm.to_vec()));
                    true
                }),
            )
            .unwrap();
        let received = received.lock().unwrap();
        if received.is_empty() {
            timeline.append(start.elapsed().as_secs_f64(), audio.samples());
        } else {
            let combined: Vec<_> = received
                .iter()
                .flat_map(|(_, pcm)| pcm.iter().copied())
                .collect();
            assert_eq!(combined, audio.samples());
            for (at, pcm) in received.iter() {
                timeline.append(*at, pcm);
            }
        }
        parts.push(json!({"text":chunk,"synthesis_seconds":generated.elapsed().as_secs_f64(),"audio_seconds":audio.samples().len() as f64 / tts.sample_rate() as f64}));
    }
    reading.join().unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(spoken, reply);
    assert!(!spoken.is_empty());
    let report = json!({"scope":"live Ollama text stream + Kokoro synthesis, simulated audio playback", "prepare_seconds":prepare_seconds,
        "first_text_seconds":first_text,"first_synthesis_seconds":first_synthesis,"first_play_seconds":timeline.first,
        "gaps":timeline.gaps,"reply":reply,"segments":parts});
    let output =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifacts/speech-performance");
    std::fs::create_dir_all(&output).unwrap();
    std::fs::write(
        output.join("live-fast-voice.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    assert!(sherpa_onnx::write(
        output.join("live-fast-voice.wav").to_str().unwrap(),
        &timeline.pcm,
        24000
    ));
    eprintln!("{report}");
}

#[test]
#[ignore = "requires the local native Qwen worker; writes listening comparisons without playing audio"]
fn generate_qwen_listening_comparison() {
    let text = "可以，我们分三步来看。首先让第一句话尽快播放，同时在后台继续准备后面的内容。接下来保持自然的句子长度，根据实际生成速度调整缓冲。最后用一段较长的回答验证连续播放，确保文字没有遗漏，也没有重复朗读。遇到较慢的机器时，可以适当增加缓冲，减少句子中间的停顿。这样既能及时回应问题，也能让后面的声音更加连贯。";
    let output =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifacts/speech-performance");
    std::fs::create_dir_all(&output).unwrap();
    crate::qwen_tts::preload().unwrap();
    let mut pending = SpeechText::default();
    let mut chunks = Vec::new();
    for c in text.chars() {
        pending.push(&c.to_string()).unwrap();
        let chunk = if chunks.is_empty() {
            pending.take_opening(false, false)
        } else {
            pending.take(false, false)
        };
        if let Some(chunk) = chunk {
            chunks.push(chunk);
        }
    }
    while let Some(chunk) = pending.take(true, false) {
        chunks.push(chunk);
    }
    assert_eq!(chunks.concat(), text);
    let mut before = Timeline::default();
    let mut after = Timeline::default();
    let mut pacing = SpeechPacing::default();
    let mut reports = Vec::new();
    let mut traces = Vec::new();
    let start = Instant::now();
    let mut total_samples = 0;
    let mut emitted = 0;
    let mut mid_sentence_gaps = 0;
    for chunk in chunks {
        let segment_start = Instant::now();
        let mut segment = pacing.segment(&chunk, 24000);
        let mut whole = Vec::new();
        let mut frames = Vec::new();
        let mut starved = false;
        let mut opened = false;
        crate::qwen_tts::generate(
            &chunk,
            || false,
            |pcm| {
                whole.extend_from_slice(pcm);
                frames.push(json!({"at":segment_start.elapsed().as_secs_f64(),"seconds":pcm.len() as f64 / 24000.0}));
                let now = start.elapsed().as_secs_f64();
                if let Some(ready) = segment.push(
                    pcm,
                    segment_start.elapsed().as_secs_f64(),
                    (after.end() - now).max(0.0),
                ) {
                    emitted += ready.len();
                    let gap = after.append(now, &ready);
                    mid_sentence_gaps += usize::from(gap && opened);
                    starved |= gap && opened;
                    opened = true;
                }
            },
        )
        .unwrap();
        let now = start.elapsed().as_secs_f64();
        let tail = segment.finish();
        emitted += tail.len();
        let gap = after.append(now, &tail);
        mid_sentence_gaps += usize::from(gap && opened);
        starved |= gap && opened;
        let elapsed = segment_start.elapsed().as_secs_f64();
        pacing.complete(elapsed, segment.seconds(), starved);
        before.append(now, &whole);
        total_samples += whole.len();
        reports.push(
            json!({"text":chunk,"synthesis_seconds":elapsed,"audio_seconds":segment.seconds()}),
        );
        traces.push(json!({"text":chunk,"synthesis_seconds":elapsed,"audio_seconds":segment.seconds(),"frames":frames}));
    }
    assert_eq!(emitted, total_samples);
    for (name, timeline) in [("whole-segment", &before), ("adaptive-stream", &after)] {
        assert!(sherpa_onnx::write(
            output.join(format!("{name}.wav")).to_str().unwrap(),
            &timeline.pcm,
            24000
        ));
    }
    let report = json!({"scope":"real synthesis, simulated playback; identical text segments and PCM for both strategies",
        "audio_seconds":total_samples as f64 / 24000.0,"first_play_before":before.first,"first_play_after":after.first,
        "gaps_before":before.gaps,"gaps_after":after.gaps,"mid_sentence_gaps_after":mid_sentence_gaps,"segments":reports});
    std::fs::write(
        output.join("listening-comparison.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    std::fs::write(
        output.join("listening-trace.json"),
        serde_json::to_string_pretty(&json!([{"threads": "default", "segments": traces}])).unwrap(),
    )
    .unwrap();
    eprintln!("{report}");
}

#[test]
#[ignore = "manual listening experiment; requires local Kokoro model"]
fn generate_listening_samples() {
    let text = "今天忙了一整天，你是不是也有点累了？先别急着继续工作，起来走一走，喝点水，让自己缓一缓。如果你愿意，我们就聊聊今天发生的趣事，你觉得怎么样？";
    let output =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifacts/speech-diagnostics");
    std::fs::create_dir_all(&output).unwrap();
    let tts = cached_tts().expect("load and warm up the application's model");

    // Simulate character-by-character arrival without idle delays. Real network
    // timing may change boundaries; no playback starvation is added to this WAV.
    let mut pending = SpeechText::default();
    let mut chunks = Vec::new();
    for c in text.chars() {
        pending.push(&c.to_string()).unwrap();
        loop {
            let next = if chunks.is_empty() {
                pending.take_opening(false, false)
            } else {
                pending.take(false, false)
            };
            match next {
                Some(chunk) => chunks.push(chunk),
                None => break,
            }
        }
    }
    while let Some(chunk) = pending.take(true, false) {
        chunks.push(chunk);
    }
    assert_eq!(chunks.concat(), text);
    let whole = vec![text.to_string()];
    let cases = [
        ("A", "当前音色，完整文本", 3, 1.0, &whole),
        ("B", "当前音色，应用分段", 3, 1.0, &chunks),
        ("C", "另一女声，完整文本", 4, 1.0, &whole),
        ("D", "男声，完整文本", 58, 1.0, &whole),
        ("E", "当前音色，语速 0.9，完整文本", 3, 0.9, &whole),
    ];
    let mut results = Vec::new();
    for (id, label, sid, speed, parts) in cases {
        let config = GenerationConfig {
            sid,
            speed,
            ..Default::default()
        };
        let mut samples = Vec::new();
        let mut part_results = Vec::new();
        let mut total_seconds = 0.0;
        for part in parts {
            let received = Arc::new(Mutex::new(Vec::<f32>::new()));
            let callback_samples = received.clone();
            let start = Instant::now();
            let audio = tts
                .generate_with_config(
                    part,
                    &config,
                    Some(move |pcm: &[f32], _: f32| {
                        callback_samples.lock().unwrap().extend_from_slice(pcm);
                        true
                    }),
                )
                .expect("generate audio");
            let elapsed = start.elapsed().as_secs_f64();
            let callback = received.lock().unwrap();
            assert!(!audio.samples().is_empty());
            assert!(audio.samples().iter().all(|s| s.is_finite()));
            // The production player concatenates these callback samples.
            if !callback.is_empty() {
                assert_eq!(
                    callback.as_slice(),
                    audio.samples(),
                    "callback must be incremental"
                );
            }
            let duration = audio.samples().len() as f64 / audio.sample_rate() as f64;
            part_results.push(
                json!({"text": part, "synthesis_seconds": elapsed, "audio_seconds": duration}),
            );
            total_seconds += elapsed;
            samples.extend_from_slice(audio.samples());
        }
        let duration = samples.len() as f64 / tts.sample_rate() as f64;
        let filename = format!("{id}.wav");
        assert!(sherpa_onnx::write(
            output.join(&filename).to_str().unwrap(),
            &samples,
            tts.sample_rate()
        ));
        let rtf = total_seconds / duration;
        eprintln!(
            "{id}: {label}, synthesis={total_seconds:.2}s, audio={duration:.2}s, RTF={rtf:.3}"
        );
        results.push(json!({"id": id, "label": label, "sid": sid, "speed": speed,
            "file": filename, "audio_seconds": duration, "synthesis_seconds": total_seconds,
            "rtf": rtf, "chunks": part_results}));
    }
    let report = json!({"text": text, "sample_rate": tts.sample_rate(), "results": results});
    std::fs::write(
        output.join("results.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
    let cards: String = results.iter().map(|r| format!(
        "<section><h2>{}: {}</h2><audio controls preload=none src=\"{}\"></audio><p>sid={} · 语速 {} · 音频 {:.1} 秒 · 合成 {:.2} 秒 · RTF {:.3}</p><details><summary>查看送入模型的分段</summary><p>{}</p></details></section>",
        r["id"].as_str().unwrap(), r["label"].as_str().unwrap(), r["file"].as_str().unwrap(),
        r["sid"], r["speed"], r["audio_seconds"].as_f64().unwrap(), r["synthesis_seconds"].as_f64().unwrap(),
        r["rtf"].as_f64().unwrap(), r["chunks"].as_array().unwrap().iter()
            .map(|c| c["text"].as_str().unwrap()).collect::<Vec<_>>().join("<br>"))).collect();
    let html = format!(
        r#"<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>语音对比试听</title>
<style>body{{max-width:850px;margin:40px auto;padding:0 20px;font:17px/1.7 system-ui;color:#17212c;background:#f5f7fa}}section{{background:white;padding:20px;margin:18px 0;border-radius:12px}}h2{{font-size:20px}}audio{{width:100%}}summary{{cursor:pointer}}p{{overflow-wrap:anywhere}}</style>
<h1>语音对比试听</h1><p>同一段文字，绕过 Qwen。请用相同设备和音量，每次只播放一条。</p><blockquote>{text}</blockquote>
<ol><li>先听 A、B：关注“今天忙了一整天”后是否像重新起一句，重音和停顿是否连贯。</li><li>再听 A、C、D：比较音色、发音、语调自然度。</li><li>最后听 A、E：比较正常语速与稍慢语速。</li></ol>
<p>每项可按 1–5 分评价自然度，5 分最好；记录具体生硬的词句。RTF 小于 1 表示本次总合成耗时短于音频时长，不代表实时播放一定不会卡顿。</p>
{cards}<section><h2>如何判断</h2><p>A 比 B 自然：优先改善分段。C 或 D 比 A 自然：优先换音色。E 更自然：语速值得调整。全部都生硬：需要进一步对比其他语音模型。文件都流畅而应用卡顿：检查实时文字供给与播放缓冲。</p><p>完整文本仍可能由 Kokoro 内部按句处理。B 是逐字输入、无网络停顿时的应用分段；音频直接拼接，没有模拟实时供给不足的空白，也没有经过应用播放设备。此测试不能单独评价 Qwen 的回答措辞。</p><p>音色编号依据 <a href="https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html">Sherpa 官方音色表</a>。耗时是单次预热后测量，只用于初步排查。</p></section>
<script>document.querySelectorAll('audio').forEach(a=>a.addEventListener('play',()=>document.querySelectorAll('audio').forEach(b=>{{if(b!==a)b.pause()}})))</script></html>"#
    );
    std::fs::write(output.join("index.html"), html).unwrap();
    eprintln!("Listening report: {}", output.join("index.html").display());
}

/// Same Qwen chat model, native TTS worker and pacing as the app, without sound.
#[test]
#[ignore = "local Qwen chat/TTS latency comparison; writes synthetic benchmark audio"]
fn benchmark_qwen_reply_latency() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let output = root.join("artifacts/speech-performance/latency-2026-11-18");
    std::fs::create_dir_all(&output).unwrap();
    crate::qwen_tts::preload().unwrap();
    crate::qwen_tts::generate("你好。", || false, |_| {}).unwrap();
    assert!(
        Command::new("node")
            .args(["--experimental-strip-types", "scripts/benchmark_reply.mjs"])
            .env("ECHOCHAT_BENCH_WARM", "1")
            .current_dir(&root)
            .status()
            .unwrap()
            .success()
    );
    let questions = [
        "你好，简单介绍一下你自己。",
        "晚上总是睡得很晚，怎样改善？请用两三句话回答。",
    ];
    let mut reports = Vec::new();
    for (index, question) in questions.iter().enumerate() {
        for profile in ["before", "after"] {
            let start = Instant::now();
            let mut child = Command::new("node")
                .args(["--experimental-strip-types", "scripts/benchmark_reply.mjs"])
                .env("ECHOCHAT_BENCH_PROFILE", profile)
                .env("ECHOCHAT_BENCH_QUESTION", question)
                .env_remove("ECHOCHAT_BENCH_WARM")
                .current_dir(&root)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let mut first_text = None;
            let mut text_complete = None;
            let mut reply = String::new();
            let mut timing = serde_json::Value::Null;
            for line in BufReader::new(child.stdout.take().unwrap()).lines() {
                let event: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
                if let Some(text) = event["text"].as_str() {
                    first_text.get_or_insert(start.elapsed().as_secs_f64());
                    reply.push_str(text);
                }
                if event["done"] == true {
                    text_complete = Some(start.elapsed().as_secs_f64());
                    timing = event["timing"].clone();
                }
            }
            assert!(child.wait().unwrap().success());
            assert!(text_complete.is_some() && !reply.is_empty());
            let synthesis = Instant::now();
            let mut pacing = SpeechPacing::default();
            let mut segment = pacing.segment(&reply, 24000);
            let mut timeline = Timeline::default();
            let mut generated = 0;
            let mut delivered = 0;
            let mut starved = false;
            crate::qwen_tts::generate(
                &reply,
                || false,
                |pcm| {
                    generated += pcm.len();
                    let now = start.elapsed().as_secs_f64();
                    if let Some(ready) = segment.push(
                        pcm,
                        synthesis.elapsed().as_secs_f64(),
                        (timeline.end() - now).max(0.0),
                    ) {
                        delivered += ready.len();
                        starved |= timeline.append(now, &ready);
                    }
                },
            )
            .unwrap();
            let tail = segment.finish();
            delivered += tail.len();
            starved |= timeline.append(start.elapsed().as_secs_f64(), &tail);
            assert_eq!(generated, delivered);
            let (elapsed, seconds) = segment.streaming_timing(synthesis.elapsed().as_secs_f64());
            pacing.complete(elapsed, seconds, starved);
            let report = json!({"profile":profile,"question":question,"reply":reply,
                "first_text_seconds":first_text,"text_complete_seconds":text_complete,
                "first_play_seconds":timeline.first,"synthesis_seconds":synthesis.elapsed().as_secs_f64(),
                "audio_seconds":generated as f64/24000.0,"playback_gaps":timeline.gaps,"ollama":timing,
                "scope":"warm local Qwen3 1.7B + Qwen3-TTS 1.7B Q8; production pacing; excludes ASR, VAD, database and audio device latency"});
            assert!(sherpa_onnx::write(
                output
                    .join(format!("{index}-{profile}.wav"))
                    .to_str()
                    .unwrap(),
                &timeline.pcm,
                24000
            ));
            eprintln!("LATENCY {report}");
            reports.push(report);
            std::fs::write(
                output.join("comparison.json"),
                serde_json::to_string_pretty(&reports).unwrap(),
            )
            .unwrap();
        }
    }
}
