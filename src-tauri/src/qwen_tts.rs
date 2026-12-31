//! Persistent offline GGML worker. Cancellation drains through a request-specific
//! acknowledgement, retaining loaded weights without leaking old PCM into a reply.
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Mutex, TryLockError, mpsc};
use std::time::{Duration, Instant};

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);
const RATE: u32 = 24000;

// Q8 weights are copied into backend buffers; file size alone excludes KV
// caches, graphs and loading temporaries. Also leave RAM for the desktop.
const GIB: u64 = 1024 * 1024 * 1024;
const RUNTIME_HEADROOM: u64 = 2 * GIB;
const SYSTEM_HEADROOM: u64 = GIB;

fn available_memory(meminfo: &str) -> Option<u64> {
    // MemFree excludes reclaimable cache. Swap is deliberately not counted:
    // paging model weights would make the desktop unresponsive again.
    meminfo.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? != "MemAvailable:" { return None; }
        let kib = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" { return None; }
        kib.checked_mul(1024)
    })
}

fn check_memory_budget(meminfo: &str, weight_bytes: u64) -> Result<(), String> {
    let available = available_memory(meminfo).ok_or("无法读取系统可用内存，未加载语音模型")?;
    let required = weight_bytes.saturating_add(RUNTIME_HEADROOM).saturating_add(SYSTEM_HEADROOM);
    if available < required {
        return Err(format!(
            "可用内存不足，未加载 Qwen 语音模型：当前 {:.1} GiB，保守估计需要 {:.1} GiB（含运行缓存和系统余量）。请关闭占用内存较多的程序后重试；已生成的回答文字仍保留。",
            available as f64 / GIB as f64, required as f64 / GIB as f64,
        ));
    }
    Ok(())
}

fn check_model_memory(model: &std::path::Path) -> Result<(), String> {
    if cfg!(target_os = "linux") {
        let mut weights = 0_u64;
        for name in ["qwen-talker-1.7b-customvoice-Q8_0.gguf", "qwen-tokenizer-12hz-Q8_0.gguf"] {
            let path = model.join(name);
            weights = weights.saturating_add(std::fs::metadata(&path)
                .map_err(|e| format!("无法读取语音模型 {}：{e}", path.display()))?.len());
        }
        let meminfo = std::fs::read_to_string("/proc/meminfo")
            .map_err(|e| format!("无法检查系统可用内存：{e}"))?;
        check_memory_budget(&meminfo, weights)?;
    }
    Ok(())
}

enum Frame {
    Ready,
    Audio(Vec<f32>),
    Done,
    Cancelled(u64),
}

struct Worker {
    child: Child,
    input: ChildStdin,
    output: mpsc::Receiver<Result<Frame, String>>,
    next_request_id: u64,
    last_used: Instant,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn read_frame(reader: &mut impl BufRead) -> Result<Frame, String> {
    let mut line = String::new();
    let count = reader
        .take(16_384)
        .read_line(&mut line)
        .map_err(|e| e.to_string())?;
    if count == 0 {
        return Err("本地 Qwen3-TTS 进程已退出，请查看终端日志".into());
    }
    if !line.ends_with('\n') {
        return Err("Qwen3-TTS 响应头过长".into());
    }
    let header: serde_json::Value =
        serde_json::from_str(&line).map_err(|e| format!("Qwen3-TTS 响应格式错误：{e}"))?;
    if let Some(error) = header["error"].as_str() {
        return Err(format!("Qwen3-TTS：{error}"));
    }
    if header["ready"] == true {
        if header["protocol"].as_u64() != Some(2) {
            return Err("Qwen3-TTS 运行器版本不匹配，请重建运行器并重启应用".into());
        }
        return Ok(Frame::Ready);
    }
    if let Some(id) = header["cancelled"].as_u64().filter(|id| *id > 0) {
        return Ok(Frame::Cancelled(id));
    }
    if header["done"] == true {
        return Ok(Frame::Done);
    }
    let count = header["samples"]
        .as_u64()
        .filter(|n| *n > 0 && *n <= u64::from(RATE) * 90)
        .ok_or("Qwen3-TTS 返回无效音频长度")? as usize;
    if header["sample_rate"].as_u64() != Some(RATE as u64) {
        return Err("Qwen3-TTS 返回不支持的采样率".into());
    }
    let mut bytes = vec![0; count * 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|e| format!("Qwen3-TTS 音频中断：{e}"))?;
    let samples: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    if !samples.iter().all(|s| s.is_finite()) {
        return Err("Qwen3-TTS 返回非有限音频采样".into());
    }
    Ok(Frame::Audio(samples))
}

impl Worker {
    fn spawn() -> Result<Self, String> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let binary = std::env::var_os("ECHOCHAT_TTS_WORKER")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".local-tts/qwentts.cpp/build/echochat-qwen-worker"));
        if !binary.is_file() {
            return Err("缺少本地 Qwen3-TTS 运行器，请按 README 构建 CPU 后端".into());
        }
        let model = std::env::var_os("ECHOCHAT_TTS_MODEL")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .or_else(|| std::env::var_os("USERPROFILE"))
                    .map(|home| PathBuf::from(home).join("models/Qwen3-TTS-1.7B-CustomVoice-GGUF"))
            })
            .ok_or("无法确定本地语音模型目录，请设置 ECHOCHAT_TTS_MODEL")?;
        let speaker = std::env::var("ECHOCHAT_TTS_SPEAKER").unwrap_or_else(|_| "serena".into());
        // Check inside the worker lock, immediately before each cold start,
        // including explicit preloads and retries after a worker failure.
        check_model_memory(&model)?;
        let mut command = Command::new(&binary);
        command.arg(&model).arg(&speaker);
        // Only bind cwd to the repo root when it actually exists (dev builds);
        // packaged binaries may run on machines without the build host path.
        if root.is_dir() {
            command.current_dir(&root);
        } else if let Some(parent) = binary.parent().filter(|p| p.is_dir()) {
            command.current_dir(parent);
        }
        Self::from_command(&mut command)
    }

    fn from_command(command: &mut Command) -> Result<Self, String> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("无法启动本地 Qwen3-TTS：{e}"))?;
        let input = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, output) = mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let frame = read_frame(&mut reader);
                let failed = frame.is_err();
                if tx.send(frame).is_err() || failed {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            output,
            next_request_id: 1,
            last_used: Instant::now(),
        })
    }

    fn receive(&self, cancelled: &impl Fn() -> bool) -> Result<Frame, String> {
        let start = Instant::now();
        loop {
            if cancelled() {
                return Err("语音已停止".into());
            }
            if start.elapsed() > Duration::from_secs(300) {
                return Err("本地语音合成超过 5 分钟，请缩短回答或检查终端日志".into());
            }
            match self.output.recv_timeout(Duration::from_millis(40)) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("Qwen3-TTS 连接已关闭".into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }

    fn cancel_and_drain(&mut self, id: u64) -> Result<(), String> {
        writeln!(self.input, "{}", serde_json::json!({"cancel": id}))
            .and_then(|_| self.input.flush())
            .map_err(|e| format!("无法取消语音合成：{e}"))?;
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err("语音取消确认超时，将重新加载运行器".into());
            }
            match self.output.recv_timeout(remaining.min(Duration::from_millis(40))) {
                Ok(Ok(Frame::Cancelled(ack))) if ack == id => return Ok(()),
                // done can race with the cancel command. Keep draining until
                // its acknowledgement; only then is this worker safe to reuse.
                Ok(Ok(Frame::Audio(_) | Frame::Done)) => {}
                Ok(Ok(_)) => return Err("Qwen3-TTS 取消确认不匹配".into()),
                Ok(Err(error)) => return Err(error),
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("Qwen3-TTS 连接已关闭".into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}

pub(crate) fn normalize_lang(lang: Option<&str>) -> &'static str {
    match lang.map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("en") || value.eq_ignore_ascii_case("english") => {
            "English"
        }
        _ => "Chinese",
    }
}

fn request_payload(id: u64, text: &str, lang: &str) -> serde_json::Value {
    serde_json::json!({"id": id, "text": text, "lang": normalize_lang(Some(lang))})
}

fn request(
    text: Option<&str>,
    lang: &str,
    cancelled: impl Fn() -> bool,
    mut on_audio: impl FnMut(&[f32]),
    mut on_stage: impl FnMut(crate::recognition::SpeechStage),
) -> Result<(), String> {
    let requested = Instant::now();
    let mut slot = loop {
        if cancelled() {
            return Err("语音已停止".into());
        }
        match WORKER.try_lock() {
            Ok(lock) => break lock,
            Err(TryLockError::Poisoned(error)) => break error.into_inner(),
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(40)),
        }
    };
    let worker_wait = requested.elapsed();
    let mut retained_after_cancel = false;
    let result = (|| {
        if let Some(worker) = slot.as_mut()
            && worker
                .child
                .try_wait()
                .map_err(|e| format!("无法检查语音进程：{e}"))?
                .is_some()
        {
            *slot = None;
        }
        if slot.is_none() {
            let loading = Instant::now();
            on_stage(crate::recognition::SpeechStage::Loading);
            *slot = Some(Worker::spawn()?);
            match slot.as_ref().unwrap().receive(&cancelled)? {
                Frame::Ready => {}
                _ => return Err("Qwen3-TTS 未发送启动确认".into()),
            }
            eprintln!("[speech] 语音模型加载 {:.3}s，等待运行器 {:.3}s", loading.elapsed().as_secs_f64(), worker_wait.as_secs_f64());
        }
        let Some(text) = text else {
            return Ok(());
        };
        if cancelled() {
            retained_after_cancel = true;
            return Err("语音已停止".into());
        }
        on_stage(crate::recognition::SpeechStage::Synthesizing);
        let worker = slot.as_mut().unwrap();
        let id = worker.next_request_id;
        worker.next_request_id = id.checked_add(1).ok_or("语音请求编号已耗尽")?;
        writeln!(worker.input, "{}", request_payload(id, text, lang))
            .and_then(|_| worker.input.flush())
            .map_err(|e| format!("无法发送朗读文字：{e}"))?;
        loop {
            let frame = worker.receive(&cancelled);
            if cancelled() {
                worker.cancel_and_drain(id)?;
                retained_after_cancel = true;
                return Err("语音已停止".into());
            }
            match frame? {
                Frame::Audio(samples) => on_audio(&samples),
                Frame::Done => return Ok(()),
                Frame::Ready => return Err("Qwen3-TTS 返回了意外的启动确认".into()),
                Frame::Cancelled(_) => return Err("Qwen3-TTS 返回了意外的取消确认".into()),
            }
        }
    })();
    if let Some(worker) = slot.as_mut() { worker.last_used = Instant::now(); }
    if result.is_err() && !retained_after_cancel {
        *slot = None;
    }
    result
}

pub(crate) fn preload() -> Result<(), String> {
    prepare(|| false, |_| {})
}

pub(crate) fn prepare(
    cancelled: impl Fn() -> bool,
    on_stage: impl FnMut(crate::recognition::SpeechStage),
) -> Result<(), String> {
    request(None, "Chinese", cancelled, |_| {}, on_stage)
}

fn retention_seconds(configured: Option<&str>, available: Option<u64>) -> u64 {
    let normal = configured.and_then(|value| value.parse::<u64>().ok())
        .filter(|seconds| (60..=86400).contains(seconds)).unwrap_or(1800);
    // Retain warm weights for spaced-out replies; yield RAM under pressure.
    if available.is_some_and(|bytes| bytes < 3 * GIB) { 60 } else { normal }
}

fn cleanup_idle_worker(slot: &mut Option<Worker>, busy: bool, now: Instant, timeout: Duration) {
    if let Some(worker) = slot.as_mut() {
        if busy { worker.last_used = now; }
        if !busy && now.saturating_duration_since(worker.last_used) >= timeout {
            *slot = None;
            eprintln!("[speech] 空闲达到 {} 秒（保留期限或低内存回收），已释放 Qwen 语音模型", timeout.as_secs());
        }
    }
}

/// Never wait for or interrupt a running synthesis. A live call renews the lease.
pub(crate) fn start_idle_cleanup() {
    std::thread::spawn(|| loop {
        std::thread::sleep(Duration::from_secs(30));
        let busy = crate::recognition::is_active() || crate::speech_input::is_active();
        let slot = match WORKER.try_lock() {
            Ok(slot) => Some(slot),
            Err(std::sync::TryLockError::Poisoned(error)) => Some(error.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        if let Some(mut slot) = slot {
            let available = std::fs::read_to_string("/proc/meminfo").ok()
                .and_then(|info| available_memory(&info));
            let configured = std::env::var("ECHOCHAT_TTS_IDLE_SECONDS").ok();
            let timeout = Duration::from_secs(retention_seconds(configured.as_deref(), available));
            cleanup_idle_worker(&mut slot, busy, Instant::now(), timeout);
        }
    });
}

/// Terminate any resident TTS worker cleanly when the desktop application exits.
pub(crate) fn shutdown() {
    let mut slot = WORKER.lock().unwrap_or_else(|e| e.into_inner());
    *slot = None;
}

#[cfg(test)]
pub(crate) fn generate(
    text: &str,
    cancelled: impl Fn() -> bool,
    on_audio: impl FnMut(&[f32]),
) -> Result<(), String> {
    generate_with_status(text, cancelled, on_audio, |_| {})
}

#[cfg(test)]
pub(crate) fn generate_with_status(
    text: &str,
    cancelled: impl Fn() -> bool,
    on_audio: impl FnMut(&[f32]),
    on_stage: impl FnMut(crate::recognition::SpeechStage),
) -> Result<(), String> {
    generate_with_status_and_lang(text, None, cancelled, on_audio, on_stage)
}

pub(crate) fn generate_with_status_and_lang(
    text: &str,
    lang: Option<&str>,
    cancelled: impl Fn() -> bool,
    on_audio: impl FnMut(&[f32]),
    on_stage: impl FnMut(crate::recognition::SpeechStage),
) -> Result<(), String> {
    // Reject before starting/loading the native worker; the worker repeats
    // this bound to protect callers that bypass the application.
    if text.len() > 1800 {
        return Err("回复超过单次连续朗读的长度限制，完整文字仍保留在页面上。".into());
    }
    request(Some(text), normalize_lang(lang), cancelled, on_audio, on_stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_worker_language_and_serializes_payload() {
        assert_eq!(normalize_lang(None), "Chinese");
        assert_eq!(normalize_lang(Some("zh")), "Chinese");
        assert_eq!(normalize_lang(Some("en")), "English");
        assert_eq!(normalize_lang(Some("English")), "English");
        assert_eq!(
            request_payload(7, "Hello there.", "en"),
            serde_json::json!({"id": 7, "text": "Hello there.", "lang": "English"})
        );
        assert_eq!(
            request_payload(8, "你好。", "zh"),
            serde_json::json!({"id": 8, "text": "你好。", "lang": "Chinese"})
        );
    }

    #[test]
    fn idle_retention_balances_reuse_and_memory_pressure() {
        assert_eq!(retention_seconds(None, Some(8 * GIB)), 1800);
        assert_eq!(retention_seconds(None, Some(3 * GIB - 1)), 60);
        assert_eq!(retention_seconds(Some("600"), Some(8 * GIB)), 600);
        assert_eq!(retention_seconds(Some("600"), Some(GIB)), 60);
        for value in ["0", "59", "86401", "invalid"] {
            assert_eq!(retention_seconds(Some(value), None), 1800);
        }
        assert_eq!(retention_seconds(None, None), 1800);
    }

    #[test]
    #[ignore = "requires local GGUF weights; verifies early preparation and idle reuse without audio"]
    fn prepared_worker_survives_six_minute_idle_without_reloading() {
        *WORKER.lock().unwrap() = None;
        let mut stages = Vec::new();
        let start = Instant::now();
        prepare(|| false, |stage| stages.push(serde_json::to_value(stage).unwrap())).unwrap();
        let load_seconds = start.elapsed().as_secs_f64();
        assert_eq!(stages, vec!["loading"]);
        let pid = {
            let mut slot = WORKER.lock().unwrap();
            let worker = slot.as_ref().unwrap();
            let pid = worker.child.id();
            let idle_at = worker.last_used + Duration::from_secs(360);
            cleanup_idle_worker(&mut slot, false, idle_at, Duration::from_secs(retention_seconds(None, Some(8 * GIB))));
            assert_eq!(slot.as_ref().unwrap().child.id(), pid);
            pid
        };
        stages.clear();
        let mut first_pcm = None;
        let start = Instant::now();
        generate_with_status("你好，很高兴见到你。", || false,
            |_| { first_pcm.get_or_insert(start.elapsed().as_secs_f64()); },
            |stage| stages.push(serde_json::to_value(stage).unwrap()),
        ).unwrap();
        assert_eq!(stages, vec!["synthesizing"]);
        assert!(first_pcm.is_some());
        assert_eq!(WORKER.lock().unwrap().as_ref().unwrap().child.id(), pid);
        eprintln!("[reuse-test] model_load_seconds={load_seconds:.3}, prepared_first_pcm_seconds={:.3}, synthesis_seconds={:.3}", first_pcm.unwrap(), start.elapsed().as_secs_f64());
        *WORKER.lock().unwrap() = None;
        assert!(prepare(|| true, |_| panic!("cancelled preparation emitted a stage")).is_err());
        assert!(WORKER.lock().unwrap().is_none());
    }

    #[test]
    #[ignore = "requires locally built native worker and GGUF weights; no audio playback"]
    fn native_worker_reports_cold_and_warm_stages() {
        *WORKER.lock().unwrap() = None;
        for expected in [vec!["loading", "synthesizing"], vec!["synthesizing"]] {
            let mut stages = Vec::new();
            let mut samples = 0;
            generate_with_status(
                "你好。", || false, |pcm| samples += pcm.len(),
                |stage| stages.push(serde_json::to_value(stage).unwrap()),
            ).unwrap();
            assert_eq!(stages, expected);
            assert!(samples > 0);
        }
        *WORKER.lock().unwrap() = None;
        assert!(generate_with_status(
            "你好。", || true, |_| panic!("cancelled request emitted audio"),
            |_| panic!("cancelled request emitted a stage"),
        ).is_err());
        assert!(WORKER.lock().unwrap().is_none());
    }

    #[test]
    fn oversized_speech_is_rejected_before_starting_a_worker() {
        let error = generate(&"中".repeat(601), || panic!("must not enter inference"), |_| panic!("must not emit audio")).unwrap_err();
        assert!(error.contains("长度限制"));
    }

    #[test]
    fn idle_cleanup_renews_live_calls_then_terminates_the_unused_worker() {
        let mut command = Command::new("python3");
        command.args(["-u", "-c", "import time; time.sleep(60)"]);
        let worker = Worker::from_command(&mut command).unwrap();
        let pid = worker.child.id();
        let start = worker.last_used;
        let mut slot = Some(worker);
        cleanup_idle_worker(&mut slot, false, start + Duration::from_secs(299), Duration::from_secs(300));
        assert!(slot.is_some());
        cleanup_idle_worker(&mut slot, true, start + Duration::from_secs(600), Duration::from_secs(300));
        assert!(slot.as_mut().unwrap().child.try_wait().unwrap().is_none());
        cleanup_idle_worker(&mut slot, false, start + Duration::from_secs(899), Duration::from_secs(300));
        assert!(slot.is_some());
        cleanup_idle_worker(&mut slot, false, start + Duration::from_secs(900), Duration::from_secs(300));
        assert!(slot.is_none());
        if cfg!(target_os = "linux") { assert!(!PathBuf::from(format!("/proc/{pid}")).exists()); }
    }

    #[test]
    fn memory_budget_rejects_low_ram_even_with_free_swap() {
        let error = check_memory_budget(
            "MemAvailable: 1048576 kB\nSwapFree: 16777216 kB\n", 2 * GIB,
        ).unwrap_err();
        assert!(error.contains("可用内存不足"));
        assert!(error.contains("5.0 GiB"));
    }

    #[test]
    fn memory_budget_uses_available_ram_and_includes_runtime_and_system() {
        assert!(check_memory_budget("MemFree: 1024 kB\nMemAvailable: 5242880 kB\n", 2 * GIB).is_ok());
        assert!(check_memory_budget("MemAvailable: 5242879 kB\n", 2 * GIB).is_err());
        assert!(check_memory_budget("MemAvailable: 6291456 kB\n", 4 * GIB).is_err());
        for invalid in ["", "MemFree: 8388608 kB", "MemAvailable: invalid kB", "MemAvailable: 8388608 MB"] {
            assert!(check_memory_budget(invalid, 2 * GIB).is_err());
        }
    }

    #[test]
    #[ignore = "requires locally built native worker and GGUF weights"]
    fn native_worker_streams_audio_and_recovers_after_cancel() {
        // Match application startup: preload runs on a background thread that
        // may exit before the first speech request arrives.
        std::thread::spawn(preload).join().unwrap().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            WORKER
                .lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .child
                .try_wait()
                .unwrap()
                .is_none(),
            "native worker exited when the preload thread ended"
        );
        let start = Instant::now();
        let mut pcm = Vec::new();
        let mut first = None;
        generate(
            "你好，很高兴见到你。",
            || false,
            |samples| {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64());
                pcm.extend_from_slice(samples);
            },
        )
        .unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        assert!(pcm.len() > 24000 && pcm.iter().all(|s| s.is_finite()));
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../artifacts/qwen-local");
        std::fs::create_dir_all(&directory).unwrap();
        assert!(sherpa_onnx::write(
            directory.join("serena-native-stream.wav").to_str().unwrap(),
            &pcm,
            RATE as i32
        ));
        let report = serde_json::json!({"text":"你好，很高兴见到你。", "audio_seconds":pcm.len() as f64 / RATE as f64,
            "synthesis_seconds":elapsed,"first_pcm_seconds":first,"engine":"qwentts.cpp Q8_0 CPU"});
        std::fs::write(
            directory.join("native-stream.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("Native benchmark: {report}");
        let cancelled_at = Instant::now();
        assert!(
            generate(
                "这段文字应当在合成过程中被停止，不应该在下一轮对话里继续播放。",
                || cancelled_at.elapsed() > Duration::from_millis(150),
                |_| {}
            )
            .is_err()
        );
        assert!(cancelled_at.elapsed() < Duration::from_secs(2));
        let mut recovered = 0;
        generate("你好。", || false, |samples| recovered += samples.len()).unwrap();
        assert!(recovered > 0);
        *WORKER.lock().unwrap() = None;
    }

    #[test]
    fn reads_contiguous_frames_without_losing_audio_bytes() {
        let mut data = b"{\"ready\":true,\"protocol\":2}\n{\"samples\":2,\"sample_rate\":24000}\n".to_vec();
        data.extend_from_slice(&0.25_f32.to_le_bytes());
        data.extend_from_slice(&(-0.5_f32).to_le_bytes());
        let mut reader = std::io::Cursor::new(data);
        assert!(matches!(read_frame(&mut reader), Ok(Frame::Ready)));
        match read_frame(&mut reader).unwrap() {
            Frame::Audio(samples) => assert_eq!(samples, vec![0.25, -0.5]),
            _ => panic!("expected PCM"),
        }
    }

    #[test]
    fn rejects_invalid_or_truncated_worker_audio() {
        for data in [
            b"{\"samples\":240000000,\"sample_rate\":24000}\n".as_slice(),
            b"{\"samples\":1,\"sample_rate\":48000}\n",
            b"{\"samples\":1,\"sample_rate\":24000}\n\0",
            b"{\"error\":\"missing model\"}\n",
        ] {
            assert!(read_frame(&mut std::io::Cursor::new(data)).is_err());
        }
    }

    #[test]
    fn worker_reuses_process_and_cancellation_does_not_wait_for_generation() {
        let mut command = Command::new("python3");
        command.args(["-u", "-c", "import sys,json,struct,time\nprint('{\"ready\":true,\"protocol\":2}',flush=True)\nfor line in sys.stdin:\n text=json.loads(line)['text']\n if text=='slow': time.sleep(60)\n sys.stdout.buffer.write(b'{\"samples\":1,\"sample_rate\":24000}\\n'+struct.pack('<f',0.5)); sys.stdout.buffer.flush()"]);
        let mut worker = Worker::from_command(&mut command).unwrap();
        assert!(matches!(worker.receive(&|| false), Ok(Frame::Ready)));
        for _ in 0..2 {
            writeln!(worker.input, "{{\"text\":\"hello\"}}").unwrap();
            worker.input.flush().unwrap();
            assert!(matches!(worker.receive(&|| false), Ok(Frame::Audio(pcm)) if pcm == vec![0.5]));
        }
        writeln!(worker.input, "{{\"text\":\"slow\"}}").unwrap();
        worker.input.flush().unwrap();
        let start = Instant::now();
        assert!(
            worker
                .receive(&|| start.elapsed() > Duration::from_millis(50))
                .is_err()
        );
        drop(worker);
        assert!(start.elapsed() < Duration::from_secs(2));
    }
}
