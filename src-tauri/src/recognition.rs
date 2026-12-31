use crate::speech_buffer::BufferedSource;
use crate::speech_output::SpeechOutput;
use crate::speech_pacing::SpeechPacing;
use crate::speech_text::SpeechText;
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

static TTS_MODEL: Mutex<Option<Arc<OfflineTts>>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeechEngine {
    Kokoro,
    Qwen,
}

#[tauri::command]
pub fn default_speech_engine() -> SpeechEngine {
    if std::env::var("ECHOCHAT_TTS").as_deref() == Ok("kokoro") {
        SpeechEngine::Kokoro
    } else {
        SpeechEngine::Qwen
    }
}

#[cfg(test)]
#[path = "speech_diagnostics.rs"]
mod diagnostics;

const TARGET_BUFFER_SECONDS: f64 = 10.0;

fn cached_tts() -> Result<Arc<OfflineTts>, String> {
    let mut cached = TTS_MODEL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tts) = cached.as_ref() {
        return Ok(tts.clone());
    }
    let tts = Arc::new(create_tts()?);
    // 首次推理也提前完成，不把运行时的初始化留给用户的第一句话。
    let warmup = GenerationConfig {
        sid: 3,
        speed: 1.0,
        ..Default::default()
    };
    tts.generate_with_config("你好。", &warmup, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| "语音模型预热失败".to_string())?;
    *cached = Some(tts.clone());
    Ok(tts)
}

#[tauri::command]
pub async fn prepare_speech(engine: Option<SpeechEngine>) -> Result<(), String> {
    let engine = engine.unwrap_or_else(default_speech_engine);
    tauri::async_runtime::spawn_blocking(move || {
        let start = Instant::now();
        let ready = if engine == SpeechEngine::Qwen {
            crate::qwen_tts::preload()
        } else {
            cached_tts().map(|_| ())
        };
        match &ready {
            Ok(_) => eprintln!("[speech] {engine:?} 模型预热完成 {:?}", start.elapsed()),
            Err(error) => eprintln!("[speech] 模型预热失败：{error}"),
        }
        ready
    })
    .await
    .map_err(|e| format!("语音预热任务失败：{e}"))?
}

struct SpeechState {
    text: SpeechText,
    input_finished: bool,
    input_finished_at: Option<Instant>,
    cancelled: bool,
    player: Option<Arc<rodio::Player>>,
    result: Option<Result<(), String>>,
    last_input: Instant,
}

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeechStage {
    Loading,
    Synthesizing,
    Playing,
}

struct SpeechSession {
    id: usize,
    engine: SpeechEngine,
    lang: &'static str,
    state: Mutex<SpeechState>,
    changed: Condvar,
    created: Instant,
    on_event: Option<tauri::ipc::Channel<SpeechStage>>,
}

impl SpeechSession {
    #[cfg(test)]
    fn new(id: usize, engine: SpeechEngine) -> Self {
        Self::with_lang(id, engine, None)
    }

    fn with_lang(id: usize, engine: SpeechEngine, lang: Option<&str>) -> Self {
        Self {
            id,
            engine,
            lang: crate::qwen_tts::normalize_lang(lang),
            state: Mutex::new(SpeechState {
                text: SpeechText::default(),
                input_finished: false,
                input_finished_at: None,
                cancelled: false,
                player: None,
                result: None,
                last_input: Instant::now(),
            }),
            changed: Condvar::new(),
            created: Instant::now(),
            on_event: None,
        }
    }

    fn report_stage(&self, stage: SpeechStage) {
        if let Some(channel) = &self.on_event {
            // A closed UI channel must not interrupt synthesis or playback.
            let _ = channel.send(stage);
        }
    }

    fn cancelled(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cancelled
    }

    fn append(&self, text: &str) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(result) = &state.result {
            return result.clone().and(Err("语音会话已结束".into()));
        }
        if state.cancelled || state.input_finished {
            return Err("语音会话已停止接收文字".into());
        }
        state.text.push(text)?;
        state.last_input = Instant::now();
        self.changed.notify_all();
        Ok(())
    }

    fn close(&self, cancel: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.input_finished = true;
        if !cancel { state.input_finished_at.get_or_insert_with(Instant::now); }
        if cancel {
            state.cancelled = true;
            state.text.clear();
            if let Some(player) = &state.player {
                player.stop();
            }
        }
        self.changed.notify_all();
    }

    fn complete(&self, result: Result<(), String>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(player) = state.player.take() {
            player.stop();
        }
        state.text.clear();
        state.result = Some(result);
        self.changed.notify_all();
    }

    fn is_finished(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .result
            .is_some()
    }
}

static SPEECH: Mutex<Option<Arc<SpeechSession>>> = Mutex::new(None);
pub(crate) fn is_active() -> bool {
    SPEECH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|session| !session.is_finished())
}
static NEXT_SESSION: AtomicUsize = AtomicUsize::new(1);

#[derive(Clone, PartialEq, Eq)]
struct PacingKey {
    engine: SpeechEngine,
    settings: [Option<std::ffi::OsString>; 5],
}

impl PacingKey {
    fn current(engine: SpeechEngine) -> Self {
        Self {
            engine,
            settings: [
                "ECHOCHAT_TTS_MODEL",
                "ECHOCHAT_TTS_SPEAKER",
                "ECHOCHAT_TTS_WORKER",
                "ECHOCHAT_TTS_THREADS",
                "ECHOCHAT_QWEN_DEVICE",
            ]
            .map(std::env::var_os),
        }
    }
}

// Only performance estimates live here: no text or PCM, and no disk storage.
static PACING: Mutex<Option<(PacingKey, SpeechPacing)>> = Mutex::new(None);

fn remembered_pacing(key: &PacingKey) -> SpeechPacing {
    let mut memory = PACING.lock().unwrap_or_else(|e| e.into_inner());
    if memory.as_ref().is_none_or(|(previous, _)| previous != key) {
        *memory = Some((key.clone(), SpeechPacing::default()));
    }
    memory.as_ref().unwrap().1.clone()
}

fn remember_pacing(key: &PacingKey, pacing: SpeechPacing) {
    let mut memory = PACING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((current, previous)) = memory.as_mut()
        && current == key
    {
        *previous = pacing;
    }
}

fn find_session(id: usize) -> Result<Arc<SpeechSession>, String> {
    SPEECH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|session| session.id == id)
        .cloned()
        .ok_or_else(|| "语音会话已过期".into())
}

async fn wait_for_speech(session: Arc<SpeechSession>) -> Result<(), String> {
    let id = session.id;
    let result = tauri::async_runtime::spawn_blocking(move || {
        let state = session.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = session
            .changed
            .wait_while(state, |s| s.result.is_none())
            .unwrap_or_else(|e| e.into_inner());
        state.result.clone().unwrap()
    })
    .await
    .map_err(|e| format!("等待语音任务失败：{e}"))?;
    let mut active = SPEECH.lock().unwrap_or_else(|e| e.into_inner());
    if active.as_ref().is_some_and(|s| s.id == id) {
        *active = None;
    }
    result
}

// 只创建会话，耗时的模型/设备准备立即交给后台，与 AI 请求同时进行。
#[tauri::command]
pub fn start_speech(engine: Option<SpeechEngine>, lang: Option<String>) -> Result<usize, String> {
    start_session(engine, lang, None)
}

#[tauri::command]
pub fn start_speech_with_events(
    engine: Option<SpeechEngine>,
    lang: Option<String>,
    on_event: tauri::ipc::Channel<SpeechStage>,
) -> Result<usize, String> {
    start_session(engine, lang, Some(on_event))
}

fn start_session(
    engine: Option<SpeechEngine>,
    lang: Option<String>,
    on_event: Option<tauri::ipc::Channel<SpeechStage>>,
) -> Result<usize, String> {
    let session = {
        let mut active = SPEECH.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|s| !s.is_finished()) {
            return Err("正在朗读，请等待结束或停止当前朗读".into());
        }
        let mut session = SpeechSession::with_lang(
            NEXT_SESSION.fetch_add(1, Ordering::Relaxed),
            engine.unwrap_or_else(default_speech_engine),
            lang.as_deref(),
        );
        session.on_event = on_event;
        let session = Arc::new(session);
        *active = Some(session.clone());
        session
    };
    let id = session.id;
    tauri::async_runtime::spawn(async move {
        let worker_session = session.clone();
        let result =
            tauri::async_runtime::spawn_blocking(move || synthesize_and_play(worker_session))
                .await
                .unwrap_or_else(|e| Err(format!("语音任务失败：{e}")));
        session.complete(result);
    });
    Ok(id)
}

#[tauri::command]
pub fn append_speech(session_id: usize, text: String) -> Result<(), String> {
    find_session(session_id)?.append(&text)
}

// 标记文字结束，再等待余下的文字和音频播放完；只有这里才等待播放。
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatTiming {
    first_text_ms: Option<f64>,
    text_complete_ms: f64,
    model_load_ms: Option<f64>,
    prompt_ms: Option<f64>,
    generation_ms: Option<f64>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

#[tauri::command]
pub async fn finish_speech(session_id: usize, timing: Option<ChatTiming>) -> Result<(), String> {
    let session = find_session(session_id)?;
    if let Some(timing) = timing {
        eprintln!(
            "[reply:{session_id}] 聊天阶段耗时(ms)：{}",
            serde_json::to_string(&timing).unwrap_or_default()
        );
    }
    session.close(false);
    wait_for_speech(session).await
}

#[tauri::command]
pub async fn stop_speech(session_id: usize) -> Result<(), String> {
    // 旧会话的迟到停止请求不能停止新回复。
    let Ok(session) = find_session(session_id) else {
        return Ok(());
    };
    session.close(true);
    // A cooperative cancel retains loaded weights. If no worker was loaded,
    // or it failed, leave loading to the next actual synthesis request.
    wait_for_speech(session).await
}

// 保留整段文字调用入口，内部同样使用流式队列。
#[tauri::command]
pub async fn synthesize_speech(text: String) -> Result<(), String> {
    if text.trim().is_empty() {
        return Err("要朗读的文字不能为空".into());
    }
    let session_id = start_speech(None, None)?;
    if let Err(error) = append_speech(session_id, text) {
        let _ = stop_speech(session_id).await;
        return Err(error);
    }
    finish_speech(session_id, None).await
}

fn synthesize_and_play(session: Arc<SpeechSession>) -> Result<(), String> {
    if session.cancelled() {
        return Ok(());
    }
    let qwen = session.engine == SpeechEngine::Qwen;
    let tts = if qwen { None } else { Some(cached_tts()?) };
    eprintln!(
        "[speech:{}] 语音任务启动 {:?}",
        session.id,
        session.created.elapsed()
    );
    if session.cancelled() {
        return Ok(());
    }
    if qwen {
        // The UI starts the session on first visible text. Load weights while
        // the remaining answer arrives; no synthesis until the full text is saved.
        let prepared = crate::qwen_tts::prepare(|| session.cancelled(), |stage| session.report_stage(stage));
        if session.cancelled() { return Ok(()); }
        prepared?;
        eprintln!("[speech:{}] 模型准备完成 {:?}", session.id, session.created.elapsed());
    }
    let output = SpeechOutput::open()?;
    output.ensure_healthy()?;
    let player = output.player.clone();
    {
        let mut state = session.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.cancelled {
            return Ok(());
        }
        state.player = Some(player.clone());
    }
    let sample_rate = u32::try_from(tts.as_ref().map_or(24000, |tts| tts.sample_rate()))
        .ok()
        .and_then(std::num::NonZeroU32::new)
        .ok_or_else(|| "无效的采样率".to_string())?;
    let generation_config = GenerationConfig {
        sid: 3,
        speed: 1.0,
        ..Default::default()
    };
    let buffered = Arc::new(AtomicUsize::new(0));
    let playback_started = Arc::new(AtomicBool::new(false));
    let buffered_seconds = || buffered.load(Ordering::Relaxed) as f64 / sample_rate.get() as f64;
    let mut first = true;
    let pacing_key = PacingKey::current(session.engine);
    let mut pacing = remembered_pacing(&pacing_key);

    loop {
        let chunk = {
            let mut state = session.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.cancelled {
                    return Ok(());
                }
                output.ensure_healthy()?;
                // 音频只提前准备约 10 秒；文字继续入队，不阻塞 AI 输出。
                if buffered_seconds() < TARGET_BUFFER_SECONDS {
                    let finished = state.input_finished;
                    let idle = state.last_input.elapsed()
                        >= Duration::from_millis(if first { 150 } else { 700 });
                    // Stream on natural opening/sentence boundaries so Qwen TTS
                    // starts speaking the first sentence while the LLM finishes the rest.
                    let next = if first {
                        state.text.take_opening(finished, idle)
                    } else {
                        state.text.take(finished, idle)
                    };
                    if let Some(chunk) = next {
                        break Some(chunk);
                    }
                    if finished {
                        break None;
                    }
                }
                state = session
                    .changed
                    .wait_timeout(state, Duration::from_millis(40))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        };
        let Some(chunk) = chunk else {
            break;
        };
        if !chunk.chars().any(char::is_alphanumeric) {
            continue;
        }
        if first {
            eprintln!(
                "[speech:{}] 开始合成 {:?}（{} 字）",
                session.id,
                session.created.elapsed(),
                chunk.chars().count()
            );
        }
        if qwen {
            // 根据实际合成速度积累安全余量，然后连续交付后续 PCM。
            // 慢机器多缓冲，快机器提前开口，短句在结束时无条件放行。
            let synthesis_started = Instant::now();
            let mut audio = pacing.segment(&chunk, sample_rate.get());
            let mut first_pcm = true;
            let mut starved = false;
            let mut segment_started = false;
            let mut mid_segment_starved = false;
            let result = crate::qwen_tts::generate_with_status_and_lang(
                &chunk,
                Some(session.lang),
                || session.cancelled() || output.failed(),
                |samples| {
                    if first_pcm {
                        first_pcm = false;
                        eprintln!("[speech:{}] 首包音频：距会话 {:.3}s，距合成请求 {:.3}s",
                            session.id, session.created.elapsed().as_secs_f64(), synthesis_started.elapsed().as_secs_f64());
                    }
                    let queued = buffered_seconds();
                    if let Some(pcm) =
                        audio.push(samples, synthesis_started.elapsed().as_secs_f64(), queued)
                    {
                        if queued == 0.0 && playback_started.load(Ordering::Relaxed) {
                            starved = true;
                            mid_segment_starved |= segment_started;
                        }
                        queue_audio(
                            &session,
                            &player,
                            pcm,
                            sample_rate,
                            &buffered,
                            &playback_started,
                        );
                        segment_started = true;
                    }
                },
                |stage| session.report_stage(stage),
            );
            if session.cancelled() {
                return Ok(());
            }
            output.ensure_healthy()?;
            result?;
            if audio.seconds() == 0.0 {
                return Err("Qwen3-TTS 未生成音频".into());
            }
            let tail = audio.finish();
            if !tail.is_empty() {
                if buffered_seconds() == 0.0 && playback_started.load(Ordering::Relaxed) {
                    starved = true;
                    mid_segment_starved |= segment_started;
                }
                queue_audio(
                    &session,
                    &player,
                    tail,
                    sample_rate,
                    &buffered,
                    &playback_started,
                );
            }
            let (stream_elapsed, stream_audio) =
                audio.streaming_timing(synthesis_started.elapsed().as_secs_f64());
            pacing.complete(stream_elapsed, stream_audio, mid_segment_starved);
            eprintln!(
                "[speech:{}] 整条回答合成 {:.2}s，音频 {:.2}s，待播 {:.2}s，缓冲耗尽 {}",
                session.id,
                synthesis_started.elapsed().as_secs_f64(),
                audio.seconds(),
                buffered_seconds(),
                starved,
            );
            first = false;
            continue;
        }
        let callback_session = session.clone();
        let callback_player = player.clone();
        let callback_buffered = buffered.clone();
        let callback_started = playback_started.clone();
        let delivered = Arc::new(AtomicBool::new(false));
        let callback_delivered = delivered.clone();
        let audio = tts.as_ref().unwrap().generate_with_config(
            &chunk,
            &generation_config,
            Some(move |samples: &[f32], _: f32| {
                // 已验证当前 Kokoro 回调提供增量音频，各次拼接等于最终音频。
                // 收到即播放，不再等 generate_with_config 返回整段结果。
                let queued = queue_audio(
                    &callback_session,
                    &callback_player,
                    samples.to_vec(),
                    sample_rate,
                    &callback_buffered,
                    &callback_started,
                );
                if queued {
                    callback_delivered.store(true, Ordering::Relaxed);
                }
                !callback_session.cancelled()
            }),
        );
        if session.cancelled() {
            return Ok(());
        }
        let audio = audio.ok_or_else(|| "生成中文语音失败".to_string())?;
        // 没有触发回调时才使用返回结果，避免同一段被重复播放。
        if !delivered.load(Ordering::Relaxed) {
            queue_audio(
                &session,
                &player,
                audio.samples().to_vec(),
                sample_rate,
                &buffered,
                &playback_started,
            );
        }
        first = !playback_started.load(Ordering::Relaxed);
    }
    while !player.empty() && !session.cancelled() {
        output.ensure_healthy()?;
        std::thread::sleep(Duration::from_millis(20));
    }
    output.ensure_healthy()?;
    // Publish only successful, uncancelled playback. The next answer receives
    // a snapshot; no performance-memory lock is held during synthesis/audio.
    if qwen && !session.cancelled() {
        remember_pacing(&pacing_key, pacing);
    }
    Ok(())
}

fn queue_audio(
    session: &SpeechSession,
    player: &rodio::Player,
    samples: Vec<f32>,
    sample_rate: rodio::SampleRate,
    buffered: &Arc<AtomicUsize>,
    playback_started: &AtomicBool,
) -> bool {
    // 检查取消与入队使用同一把锁，停止后不能追加新声音。
    let state = session.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.cancelled || samples.is_empty() {
        return false;
    }
    player.append(BufferedSource::new(samples, sample_rate, buffered.clone()));
    if !playback_started.swap(true, Ordering::Relaxed) {
        session.report_stage(SpeechStage::Playing);
        eprintln!(
            "[speech:{}] 首段开始播放：距会话 {:.3}s，距完整文字交付 {}",
            session.id,
            session.created.elapsed().as_secs_f64(),
            state.input_finished_at.map(|at| format!("{:.3}s", at.elapsed().as_secs_f64()))
                .unwrap_or_else(|| "文字仍在接收".into())
        );
    }
    true
}

fn create_tts() -> Result<OfflineTts, String> {
    let model_path = std::env::var_os("ECHOCHAT_KOKORO_MODEL")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|home| std::path::PathBuf::from(home).join("models/kokoro-multi-lang-v1_1"))
        })
        .ok_or("无法确定 Kokoro 模型目录，请设置 ECHOCHAT_KOKORO_MODEL")?;
    let model_dir = model_path.to_string_lossy();
    for filename in [
        "model.onnx",
        "voices.bin",
        "tokens.txt",
        "lexicon-us-en.txt",
        "lexicon-zh.txt",
        "date-zh.fst",
        "phone-zh.fst",
        "number-zh.fst",
    ] {
        let path = model_path.join(filename);
        if !path.is_file() {
            return Err(format!("缺少 Kokoro 模型文件：{}", path.display()));
        }
    }

    let config = OfflineTtsConfig {
        model: OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: Some(format!("{model_dir}/model.onnx")),
                voices: Some(format!("{model_dir}/voices.bin")),
                tokens: Some(format!("{model_dir}/tokens.txt")),
                lexicon: Some(format!(
                    "{model_dir}/lexicon-us-en.txt,{model_dir}/lexicon-zh.txt"
                )),
                ..Default::default()
            },
            num_threads: 4,
            ..Default::default()
        },
        rule_fsts: Some(format!(
            "{model_dir}/date-zh.fst,{model_dir}/phone-zh.fst,{model_dir}/number-zh.fst"
        )),
        max_num_sentences: 1,
        ..Default::default()
    };

    OfflineTts::create(&config).ok_or_else(|| "创建 Kokoro 语音合成模型失败".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local Qwen weights; cancels loading before opening an audio device"]
    fn cancelling_model_preparation_finishes_without_error() {
        let session = Arc::new(SpeechSession::new(1, SpeechEngine::Qwen));
        let cancelled = session.clone();
        let start = Instant::now();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            cancelled.close(true);
        });
        let result = synthesize_and_play(session);
        stopper.join().unwrap();
        assert!(result.is_ok(), "normal cancellation surfaced as an error: {result:?}");
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn callback_audio_is_available_immediately_and_cancel_rejects_late_samples() {
        let session = SpeechSession::new(1, SpeechEngine::Kokoro);
        let (player, mut output) = rodio::Player::new();
        let player = Arc::new(player);
        session.state.lock().unwrap().player = Some(player.clone());
        let buffered = Arc::new(AtomicUsize::new(0));
        let started = AtomicBool::new(false);
        let rate = rodio::SampleRate::new(24000).unwrap();
        assert!(queue_audio(
            &session,
            &player,
            vec![0.25; 480],
            rate,
            &buffered,
            &started
        ));
        // 不依赖最终 GeneratedAudio 返回，就能读到回调入队的声音。
        assert_eq!(output.next(), Some(0.25));
        assert!(started.load(Ordering::Relaxed));
        session.close(true);
        assert!(!queue_audio(
            &session,
            &player,
            vec![0.5; 480],
            rate,
            &buffered,
            &started
        ));
    }

    #[test]
    fn finish_preserves_tail_and_rejects_late_text() {
        let session = SpeechSession::new(1, SpeechEngine::Kokoro);
        session.append("最后没有标点的文字").unwrap();
        session.close(false);
        assert!(session.append("迟到文字").is_err());
        let mut state = session.state.lock().unwrap();
        assert_eq!(
            state.text.take(true, false).as_deref(),
            Some("最后没有标点的文字")
        );
    }

    #[test]
    fn cancellation_discards_pending_text_and_stops_player() {
        let session = SpeechSession::new(1, SpeechEngine::Kokoro);
        let (player, _output) = rodio::Player::new();
        let player = Arc::new(player);
        session.state.lock().unwrap().player = Some(player.clone());
        session.append("正在等待合成的文字").unwrap();
        session.close(true);
        assert!(session.cancelled());
        assert!(session.append("迟到文字").is_err());
        assert!(
            session
                .state
                .lock()
                .unwrap()
                .text
                .take(true, true)
                .is_none()
        );
    }

    #[test]
    fn worker_failure_is_reported_to_subsequent_appends() {
        let session = SpeechSession::new(1, SpeechEngine::Kokoro);
        session.complete(Err("模型加载失败".into()));
        assert_eq!(session.append("文字"), Err("模型加载失败".into()));
    }

    static TEST_SPEECH_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn stale_session_cannot_append_stop_or_clear_a_new_reply() {
        let _guard = TEST_SPEECH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old = Arc::new(SpeechSession::new(1001, SpeechEngine::Kokoro));
        let current = Arc::new(SpeechSession::new(1002, SpeechEngine::Kokoro));
        *SPEECH.lock().unwrap() = Some(current.clone());
        old.complete(Ok(()));
        tauri::async_runtime::block_on(async {
            wait_for_speech(old).await.unwrap();
            stop_speech(1001).await.unwrap();
        });
        assert!(append_speech(1001, "旧回复".into()).is_err());
        assert!(!current.cancelled());
        assert_eq!(find_session(1002).unwrap().id, 1002);
        append_speech(1002, "新回复".into()).unwrap();
        assert_eq!(
            current
                .state
                .lock()
                .unwrap()
                .text
                .take(true, false)
                .as_deref(),
            Some("新回复")
        );
        *SPEECH.lock().unwrap() = None;
    }

    #[test]
    fn finished_uncollected_session_is_inactive_and_does_not_lock_out_new_sessions() {
        let _guard = TEST_SPEECH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let finished = Arc::new(SpeechSession::new(2001, SpeechEngine::Qwen));
        finished.complete(Err("模拟异常退出".into()));
        *SPEECH.lock().unwrap() = Some(finished);
        assert!(!is_active());
        {
            let mut active = SPEECH.lock().unwrap();
            assert!(!active.as_ref().is_some_and(|s| !s.is_finished()));
            *active = None;
        }
    }
}
