//! Native microphone input. Audio stays in memory and each capture owns an ID.
use crate::speech_vad::UtteranceDetector;
use rodio::cpal::{
    self, Sample, SampleFormat,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};
use std::collections::VecDeque;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};

const MAX_SECONDS: usize = 60;
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
static RECORDING: Mutex<Option<Recording>> = Mutex::new(None);
static RECOGNIZER: Mutex<Option<Arc<Mutex<OnlineRecognizer>>>> = Mutex::new(None);
static BARGE_IN: Mutex<Option<BargeInMonitor>> = Mutex::new(None);
static NEXT_MONITOR_ID: AtomicUsize = AtomicUsize::new(1);

struct BargeInMonitor {
    id: usize,
    cancelled: Arc<AtomicBool>,
    _stream: Option<cpal::Stream>,
}

#[derive(Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BargeInLevel {
    pub monitor_id: usize,
    pub mic_rms: f32,
    pub reference_rms: f32,
}

fn compute_mono_rms<T: cpal::SizedSample>(data: &[T], channels: usize) -> f32
where
    f32: cpal::FromSample<T>,
{
    let channels = channels.max(1);
    let mut sum_sq = 0.0f32;
    let mut count = 0usize;
    for frame in data.chunks(channels) {
        let mut mono = 0.0f32;
        for &sample in frame {
            mono += <f32 as cpal::FromSample<T>>::from_sample_(sample);
        }
        mono /= frame.len() as f32;
        if mono.is_finite() {
            sum_sq += mono * mono;
            count += 1;
        }
    }
    if count > 0 {
        (sum_sq / count as f32).sqrt()
    } else {
        0.0
    }
}

#[derive(Default)]
struct Captured {
    samples: Vec<f32>,
    error: Option<String>,
}

struct Recording {
    id: usize,
    stream: Option<cpal::Stream>,
    audio: Arc<Mutex<Captured>>,
    cancelled: Arc<AtomicBool>,
    transcribing: bool,
    processor: Arc<Mutex<LiveUtterance>>,
    finished: bool,
    speaking: bool,
    error: Option<String>,
    last_poll: Instant,
}

fn check_cancelled(cancelled: &AtomicBool) -> Result<(), String> {
    if cancelled.load(Ordering::Relaxed) {
        Err("识别已取消".into())
    } else {
        Ok(())
    }
}

fn cached_recognizer(cancelled: &AtomicBool) -> Result<Arc<Mutex<OnlineRecognizer>>, String> {
    check_cancelled(cancelled)?;
    let mut cached = RECOGNIZER.lock().unwrap_or_else(|e| e.into_inner());
    check_cancelled(cancelled)?;
    if cached.is_none() {
        *cached = Some(Arc::new(Mutex::new(create_recognizer()?)));
    }
    check_cancelled(cancelled)?;
    Ok(cached.as_ref().unwrap().clone())
}

/// Bound silence memory and retain speech preceding VAD's onset decision.
#[derive(Default)]
struct SpeechGate {
    pre_roll: VecDeque<f32>,
    started: bool,
    samples: usize,
}

impl SpeechGate {
    fn collect(&mut self, frame: &[f32], speaking: bool, ended: bool, output: &mut Vec<f32>) {
        if !self.started {
            self.pre_roll.extend(frame);
            while self.pre_roll.len() > 16000 {
                self.pre_roll.pop_front();
            }
            if speaking || ended {
                self.started = true;
                self.samples += self.pre_roll.len();
                output.extend(self.pre_roll.drain(..));
            }
        } else {
            self.samples += frame.len();
            output.extend_from_slice(frame);
        }
    }
}

struct StreamingAsr {
    // Stream must be destroyed before its owning recognizer.
    stream: OnlineStream,
    model: Arc<Mutex<OnlineRecognizer>>,
}

impl StreamingAsr {
    fn new(cancelled: &AtomicBool) -> Result<Self, String> {
        let model = cached_recognizer(cancelled)?;
        let stream = model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .create_stream();
        check_cancelled(cancelled)?;
        Ok(Self { stream, model })
    }

    fn accept(&self, samples: &[f32], cancelled: &AtomicBool) -> Result<(), String> {
        let model = self.model.lock().unwrap_or_else(|e| e.into_inner());
        for chunk in samples.chunks(3200) {
            check_cancelled(cancelled)?;
            self.stream.accept_waveform(16000, chunk);
            while model.is_ready(&self.stream) {
                check_cancelled(cancelled)?;
                model.decode(&self.stream);
            }
        }
        check_cancelled(cancelled)
    }

    fn finish(&self, cancelled: &AtomicBool) -> Result<String, String> {
        let model = self.model.lock().unwrap_or_else(|e| e.into_inner());
        check_cancelled(cancelled)?;
        self.stream.accept_waveform(16000, &[0.0; 8000]);
        self.stream.input_finished();
        while model.is_ready(&self.stream) {
            check_cancelled(cancelled)?;
            model.decode(&self.stream);
        }
        check_cancelled(cancelled)?;
        Ok(model
            .get_result(&self.stream)
            .ok_or("获取识别结果失败")?
            .text
            .trim()
            .to_owned())
    }
}

struct LiveUtterance {
    detector: UtteranceDetector,
    gate: SpeechGate,
    asr: Option<StreamingAsr>,
    finished: bool,
    decode_seconds: f64,
    endpoint_decode_seconds: f64,
    drain_buf: Vec<f32>,
}

impl LiveUtterance {
    fn new(detector: UtteranceDetector) -> Self {
        Self {
            detector,
            gate: SpeechGate::default(),
            asr: None,
            finished: false,
            decode_seconds: 0.0,
            endpoint_decode_seconds: 0.0,
            drain_buf: Vec::with_capacity(4096),
        }
    }

    fn push(&mut self, samples: &[f32], cancelled: &AtomicBool) -> Result<(), String> {
        check_cancelled(cancelled)?;
        if self.finished {
            return Ok(());
        }
        if samples.iter().any(|s| !s.is_finite()) {
            return Err("无效的录音数据".into());
        }
        let mut ready = Vec::new();
        self.finished = self
            .detector
            .stream_frames(samples, |frame, speaking, ended| {
                self.gate.collect(frame, speaking, ended, &mut ready);
            });
        if self.gate.samples > 16000 * MAX_SECONDS {
            return Err("连续说话时间过长，请分次提问".into());
        }
        if !ready.is_empty() {
            let started = Instant::now();
            if self.asr.is_none() {
                self.asr = Some(StreamingAsr::new(cancelled)?);
            }
            self.asr.as_ref().unwrap().accept(&ready, cancelled)?;
            let elapsed = started.elapsed().as_secs_f64();
            self.decode_seconds += elapsed;
            if self.finished {
                self.endpoint_decode_seconds = elapsed;
            }
        }
        Ok(())
    }

    fn finish(&mut self, cancelled: &AtomicBool) -> Result<String, String> {
        check_cancelled(cancelled)?;
        if !self.finished {
            return Err("尚未检测到说话结束".into());
        }
        match self.asr.take() {
            Some(asr) => asr.finish(cancelled),
            None => Ok(String::new()),
        }
    }
}

fn append_mono<T: Sample>(audio: &mut Captured, input: &[T], channels: usize, limit: usize)
where
    f32: cpal::FromSample<T>,
{
    for frame in input
        .chunks_exact(channels)
        .take(limit.saturating_sub(audio.samples.len()))
    {
        let value = frame.iter().map(|s| s.to_sample::<f32>()).sum::<f32>() / channels as f32;
        if !value.is_finite() {
            audio.error = Some("麦克风返回了无效音频，请检查输入设备".into());
            return;
        }
        audio.samples.push(value.clamp(-1.0, 1.0));
    }
}

fn input_stream<T: cpal::SizedSample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    audio: Arc<Mutex<Captured>>,
) -> Result<cpal::Stream, String>
where
    f32: cpal::FromSample<T>,
{
    let channels = config.channels as usize;
    // The capture worker drains this queue independently of the UI.
    let limit = config.sample_rate as usize * 3;
    let errors = audio.clone();
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &_| {
                let mut audio = audio.lock().unwrap_or_else(|e| e.into_inner());
                if audio.samples.len() + data.len() / channels > limit {
                    audio.error = Some("收音缓冲已满，请重新开始通话".into());
                }
                append_mono(&mut audio, data, channels, limit);
            },
            move |error| {
                // A recoverable scheduling warning does not invalidate the recording.
                if matches!(
                    error.kind(),
                    cpal::ErrorKind::Xrun | cpal::ErrorKind::RealtimeDenied
                ) {
                    return;
                }
                errors.lock().unwrap_or_else(|e| e.into_inner()).error =
                    Some(format!("麦克风已中断，请检查设备后重试：{error}"));
            },
            None,
        )
        .map_err(|e| format!("无法打开麦克风，请检查设备和录音权限：{e}"))
}

fn begin_recording(
    silence_ms: u32,
    on_event: Option<tauri::ipc::Channel<RecordingEvent>>,
) -> Result<usize, String> {
    let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
    if active.is_some() {
        return Err("已有录音或识别任务，请先结束或取消".into());
    }
    let device = cpal::default_host()
        .default_input_device()
        .ok_or("没有可用的默认麦克风，请在系统声音设置中选择输入设备")?;
    let supported = device
        .default_input_config()
        .map_err(|e| format!("无法读取麦克风配置：{e}"))?;
    let format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let rate = config.sample_rate;
    if config.channels == 0 || !(8000..=192000).contains(&rate) {
        return Err("麦克风采样率或声道配置不受支持".into());
    }
    let detector = UtteranceDetector::with_silence(rate, silence_ms)?;
    let audio = Arc::new(Mutex::new(Captured {
        samples: Vec::with_capacity(rate as usize / 2),
        error: None,
    }));
    let stream = match format {
        SampleFormat::F32 => input_stream::<f32>(&device, config, audio.clone()),
        SampleFormat::F64 => input_stream::<f64>(&device, config, audio.clone()),
        SampleFormat::I8 => input_stream::<i8>(&device, config, audio.clone()),
        SampleFormat::I16 => input_stream::<i16>(&device, config, audio.clone()),
        SampleFormat::I24 => input_stream::<cpal::I24>(&device, config, audio.clone()),
        SampleFormat::I32 => input_stream::<i32>(&device, config, audio.clone()),
        SampleFormat::U8 => input_stream::<u8>(&device, config, audio.clone()),
        SampleFormat::U16 => input_stream::<u16>(&device, config, audio.clone()),
        SampleFormat::U32 => input_stream::<u32>(&device, config, audio.clone()),
        _ => Err(format!("不支持此麦克风的采样格式：{format}")),
    }?;
    stream.play().map_err(|e| format!("无法开始录音：{e}"))?;
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    *active = Some(Recording {
        id,
        stream: Some(stream),
        audio,
        cancelled: Arc::new(AtomicBool::new(false)),
        transcribing: false,
        processor: Arc::new(Mutex::new(LiveUtterance::new(detector))),
        finished: false,
        speaking: false,
        error: None,
        last_poll: Instant::now(),
    });
    std::thread::spawn(move || {
        run_capture(id, |event| {
            on_event
                .as_ref()
                .map_or(Ok(()), |channel| channel.send(event).map_err(|_| ()))
        })
    });
    // A lost/closed WebView must not leave the microphone listening forever.
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let removed = {
                let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
                let Some(recording) = active.as_ref().filter(|r| r.id == id) else {
                    break;
                };
                if recording.transcribing {
                    break;
                }
                if recording.last_poll.elapsed() > Duration::from_secs(10) {
                    active.take()
                } else {
                    None
                }
            };
            if let Some(recording) = removed {
                recording.cancelled.store(true, Ordering::Relaxed);
                drop(recording);
                break;
            }
        }
    });
    Ok(id)
}

#[tauri::command]
pub async fn start_recording(
    silence_ms: Option<u32>,
    on_event: tauri::ipc::Channel<RecordingEvent>,
) -> Result<usize, String> {
    tauri::async_runtime::spawn_blocking(move || {
        begin_recording(silence_ms.unwrap_or(1200), Some(on_event))
    })
    .await
    .map_err(|e| format!("录音启动失败：{e}"))?
}

pub(crate) fn is_active() -> bool {
    RECORDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
}

#[derive(Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RecordingStatus {
    finished: bool,
    speaking: bool,
}

#[derive(serde::Serialize)]
#[serde(tag = "event", rename_all = "camelCase")]
pub enum RecordingEvent {
    Status {
        #[serde(rename = "recordingId")]
        recording_id: usize,
        finished: bool,
        speaking: bool,
    },
    Error {
        #[serde(rename = "recordingId")]
        recording_id: usize,
        message: String,
    },
}

// A single producer owns decoding. UI calls only renew the lease and read its
// snapshot, so slow IPC cannot delay VAD or create overlapping decoder work.
fn run_capture(id: usize, mut emit: impl FnMut(RecordingEvent) -> Result<(), ()>) {
    let mut previous = None;
    loop {
        let started = Instant::now();
        match process_recording(id) {
            Ok(status) => {
                if previous != Some(status)
                    && emit(RecordingEvent::Status {
                        recording_id: id,
                        finished: status.finished,
                        speaking: status.speaking,
                    })
                    .is_err()
                {
                    remove_recording(id);
                    return;
                }
                previous = Some(status);
                if status.finished {
                    return;
                }
            }
            Err(message) => {
                // Cancellation/lease expiry must never publish errors to a new capture.
                let stream = {
                    let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(recording) = active.as_mut().filter(|r| r.id == id) else {
                        return;
                    };
                    recording.error = Some(message.clone());
                    recording.stream.take()
                };
                drop(stream);
                if emit(RecordingEvent::Error {
                    recording_id: id,
                    message,
                })
                .is_err()
                {
                    remove_recording(id);
                }
                return;
            }
        }
        // 40ms chunks reduce endpoint scheduling delay without busy waiting.
        std::thread::sleep(Duration::from_millis(40).saturating_sub(started.elapsed()));
    }
}

#[tauri::command]
pub async fn recording_status(recording_id: usize) -> Result<RecordingStatus, String> {
    let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
    let recording = active
        .as_mut()
        .filter(|r| r.id == recording_id)
        .ok_or("收音已停止，请重新开始通话")?;
    recording.last_poll = Instant::now();
    if let Some(error) = &recording.error {
        return Err(error.clone());
    }
    Ok(RecordingStatus {
        finished: recording.finished,
        speaking: recording.speaking,
    })
}

fn process_recording(recording_id: usize) -> Result<RecordingStatus, String> {
    let (audio, processor, cancelled) = {
        let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
        let recording = active
            .as_mut()
            .filter(|r| r.id == recording_id)
            .ok_or("收音已停止，请重新开始通话")?;
        if recording.transcribing {
            return Err("正在识别，请等待本轮完成".into());
        }
        (
            recording.audio.clone(),
            recording.processor.clone(),
            recording.cancelled.clone(),
        )
    };
    // Decode outside RECORDING: hang-up can release the microphone even
    // during a cold model load or a slow inference step.
    let (finished, speaking) = {
        let mut processor = processor.lock().unwrap_or_else(|e| e.into_inner());
        check_cancelled(&cancelled)?;
        if !processor.finished {
            processor.drain_buf.clear();
            let error = {
                let mut guard = audio.lock().unwrap_or_else(|e| e.into_inner());
                // Swap buffers so both retain capacity across ticks without reallocating on the audio thread.
                std::mem::swap(&mut guard.samples, &mut processor.drain_buf);
                guard.error.take()
            };
            if let Some(error) = error {
                return Err(error);
            }
            let samples = std::mem::take(&mut processor.drain_buf);
            let push_result = processor.push(&samples, &cancelled);
            processor.drain_buf = samples;
            push_result?;
        }
        (processor.finished, processor.detector.speaking())
    };
    let stream = {
        let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
        let recording = active
            .as_mut()
            .filter(|r| r.id == recording_id)
            .ok_or("录音已取消或过期")?;
        recording.finished = finished;
        recording.speaking = speaking;
        if finished {
            recording.stream.take()
        } else {
            None
        }
    };
    drop(stream);
    Ok(RecordingStatus { finished, speaking })
}

fn remove_recording(id: usize) {
    let removed = {
        let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|r| r.id == id) {
            active.take()
        } else {
            None
        }
    };
    if let Some(recording) = removed {
        recording.cancelled.store(true, Ordering::Relaxed);
        drop(recording);
    }
}

#[tauri::command]
pub async fn cancel_recording(recording_id: usize) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || remove_recording(recording_id))
        .await
        .map_err(|e| format!("取消录音失败：{e}"))
}

fn create_recognizer() -> Result<OnlineRecognizer, String> {
    let root = std::env::var_os("ECHOCHAT_ASR_MODEL")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|home| {
                    std::path::PathBuf::from(home)
                        .join("models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20")
                })
        })
        .ok_or("无法确定识别模型目录，请设置 ECHOCHAT_ASR_MODEL")?;
    let path = |name: &str| -> Result<Option<String>, String> {
        let file = root.join(name);
        if !file.is_file() {
            return Err(format!("缺少语音识别模型文件：{}", file.display()));
        }
        Ok(Some(file.to_string_lossy().into_owned()))
    };
    let mut config = OnlineRecognizerConfig::default();
    config.model_config.transducer.encoder = path("encoder-epoch-99-avg-1.int8.onnx")?;
    config.model_config.transducer.decoder = path("decoder-epoch-99-avg-1.onnx")?;
    config.model_config.transducer.joiner = path("joiner-epoch-99-avg-1.int8.onnx")?;
    config.model_config.tokens = path("tokens.txt")?;
    config.model_config.num_threads = 2;
    config.enable_endpoint = false;
    config.decoding_method = Some("greedy_search".into());
    OnlineRecognizer::create(&config).ok_or("创建识别器失败，请检查模型文件和配置".into())
}

#[cfg(test)]
fn transcribe(samples: &[f32], rate: u32, cancelled: &AtomicBool) -> Result<String, String> {
    if !(8000..=192000).contains(&rate)
        || samples.len() > rate as usize * MAX_SECONDS
        || samples.iter().any(|s| !s.is_finite())
    {
        return Err("无效的录音数据".into());
    }
    if samples.len() < rate as usize / 5 || samples.iter().all(|s| s.abs() < 0.001) {
        return Err("没有听清语音，请靠近麦克风再说一次".into());
    }
    let check_cancelled = || {
        if cancelled.load(Ordering::Relaxed) {
            Err("识别已取消".to_string())
        } else {
            Ok(())
        }
    };
    let model = cached_recognizer(cancelled)?;
    let recognizer = model.lock().unwrap_or_else(|e| e.into_inner());
    check_cancelled()?;
    let stream = recognizer.create_stream();
    // Feed bounded chunks, allowing cancellation between decoding steps.
    for chunk in samples.chunks(rate as usize / 5) {
        check_cancelled()?;
        stream.accept_waveform(rate as i32, chunk);
        while recognizer.is_ready(&stream) {
            check_cancelled()?;
            recognizer.decode(&stream);
        }
    }
    // Flush trailing speech before marking the input complete.
    stream.accept_waveform(rate as i32, &vec![0.0; rate as usize / 2]);
    stream.input_finished();
    while recognizer.is_ready(&stream) {
        check_cancelled()?;
        recognizer.decode(&stream);
    }
    check_cancelled()?;
    let text = recognizer
        .get_result(&stream)
        .ok_or("获取识别结果失败")?
        .text
        .trim()
        .to_owned();
    Ok(text)
}

/// Stop and release any active microphone capture or barge-in monitor on exit.
pub(crate) fn shutdown() {
    let removed = RECORDING.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(recording) = removed {
        recording.cancelled.store(true, Ordering::Relaxed);
    }
    let monitor = BARGE_IN.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(monitor) = monitor {
        monitor.cancelled.store(true, Ordering::Relaxed);
    }
}

fn build_rms_stream<T: cpal::SizedSample>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    mic_rms_bits: Arc<std::sync::atomic::AtomicU32>,
) -> Result<cpal::Stream, String>
where
    f32: cpal::FromSample<T>,
{
    let channels = config.channels.max(1) as usize;
    device
        .build_input_stream(
            config,
            move |data: &[T], _: &_| {
                let rms = compute_mono_rms(data, channels);
                mic_rms_bits.store(rms.to_bits(), Ordering::Relaxed);
            },
            |_| {},
            None,
        )
        .map_err(|e| format!("无法开启插话监听：{e}"))
}

#[tauri::command]
pub async fn start_barge_in_monitor(
    on_level: tauri::ipc::Channel<BargeInLevel>,
) -> Result<usize, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut active = BARGE_IN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(previous) = active.take() {
            previous.cancelled.store(true, Ordering::Relaxed);
        }
        let device = cpal::default_host()
            .default_input_device()
            .ok_or("没有可用的默认麦克风")?;
        let supported = device
            .default_input_config()
            .map_err(|e| format!("无法读取麦克风配置：{e}"))?;
        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let mic_rms_bits = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let stream = match sample_format {
            SampleFormat::F32 => build_rms_stream::<f32>(&device, config, mic_rms_bits.clone())?,
            SampleFormat::I16 => build_rms_stream::<i16>(&device, config, mic_rms_bits.clone())?,
            SampleFormat::U16 => build_rms_stream::<u16>(&device, config, mic_rms_bits.clone())?,
            _ => return Err("不支持的麦克风采样格式".into()),
        };
        stream
            .play()
            .map_err(|e| format!("无法启动插话监听：{e}"))?;
        let monitor_id = NEXT_MONITOR_ID.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        *active = Some(BargeInMonitor {
            id: monitor_id,
            cancelled: cancelled.clone(),
            _stream: Some(stream),
        });
        drop(active);

        std::thread::spawn(move || {
            while !cancelled.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(40));
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let mic_rms = f32::from_bits(mic_rms_bits.swap(0, Ordering::Relaxed));
                let reference_rms = crate::speech_buffer::current_playback_rms();
                if on_level
                    .send(BargeInLevel {
                        monitor_id,
                        mic_rms,
                        reference_rms,
                    })
                    .is_err()
                {
                    break;
                }
            }
            let mut active = BARGE_IN.lock().unwrap_or_else(|e| e.into_inner());
            if active.as_ref().is_some_and(|m| m.id == monitor_id) {
                *active = None;
            }
        });
        Ok(monitor_id)
    })
    .await
    .map_err(|e| format!("启动插话监听失败：{e}"))?
}

#[tauri::command]
pub async fn stop_barge_in_monitor(monitor_id: usize) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let removed = {
            let mut active = BARGE_IN.lock().unwrap_or_else(|e| e.into_inner());
            if active.as_ref().is_some_and(|m| m.id == monitor_id) {
                active.take()
            } else {
                None
            }
        };
        if let Some(monitor) = removed {
            monitor.cancelled.store(true, Ordering::Relaxed);
        }
    })
    .await
    .map_err(|e| format!("停止插话监听失败：{e}"))
}

struct RecordingGuard(usize);
impl Drop for RecordingGuard {
    fn drop(&mut self) {
        remove_recording(self.0);
    }
}

/// Retains the existing command name, now consuming a real microphone capture.
#[tauri::command]
pub async fn transcribe_wav(recording_id: usize) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let (stream, processor, cancelled) = {
            let mut active = RECORDING.lock().unwrap_or_else(|e| e.into_inner());
            let recording = active
                .as_mut()
                .filter(|r| r.id == recording_id)
                .ok_or("录音已取消或过期")?;
            if recording.transcribing {
                return Err("此录音正在识别".into());
            }
            if !recording.finished {
                return Err("尚未检测到说话结束".into());
            }
            recording.transcribing = true;
            (
                recording.stream.take(),
                recording.processor.clone(),
                recording.cancelled.clone(),
            )
        };
        let _guard = RecordingGuard(recording_id);
        drop(stream);
        let started = Instant::now();
        let result = {
            let mut processor = processor.lock().unwrap_or_else(|e| e.into_inner());
            let result = processor.finish(&cancelled);
            eprintln!(
                "[asr:{recording_id}] 尾部识别 {:.0}ms，流式解码 {:.0}ms，输入音频 {:.2}s，成功 {}",
                started.elapsed().as_secs_f64() * 1000.0,
                processor.decode_seconds * 1000.0,
                processor.gate.samples as f64 / 16000.0,
                result.is_ok()
            );
            result
        };
        remove_recording(recording_id);
        result
    })
    .await
    .map_err(|e| format!("语音识别任务失败：{e}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onset_buffer_is_bounded_and_never_duplicates_speech() {
        let mut gate = SpeechGate::default();
        let mut output = Vec::new();
        for _ in 0..1000 {
            gate.collect(&[0.0; 3200], false, false, &mut output);
        }
        assert!(output.is_empty());
        assert!(!gate.started);
        assert_eq!(gate.pre_roll.len(), 16000);
        gate.collect(&[1.0; 512], true, false, &mut output);
        gate.collect(&[2.0; 512], true, false, &mut output);
        gate.collect(&[3.0; 512], false, true, &mut output);
        assert_eq!(output.len(), 17024);
        assert_eq!(output.iter().filter(|&&v| v == 1.0).count(), 512);
        assert_eq!(output.iter().filter(|&&v| v == 2.0).count(), 512);
        assert_eq!(output.iter().filter(|&&v| v == 3.0).count(), 512);
        assert!(gate.pre_roll.is_empty());
    }

    #[test]
    #[ignore = "local ASR/VAD integration and latency comparison; no microphone or playback"]
    fn streaming_asr_preserves_text_and_reduces_endpoint_work() {
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        let rate = wave.sample_rate() as u32;
        let mut input = wave.samples().to_vec();
        input.extend(vec![0.0; rate as usize * 2]);
        let cancelled = AtomicBool::new(false);
        // Collect the old VAD-trimmed utterance, then warm the shared model.
        let detector = UtteranceDetector::new(rate).unwrap();
        let utterance = input
            .chunks(rate as usize / 5)
            .find_map(|chunk| detector.push(chunk))
            .unwrap();
        let expected = transcribe(&utterance, 16000, &cancelled).unwrap();
        assert!(
            expected.contains("江湖") && expected.contains("请选择人物"),
            "{expected}"
        );
        let mut reports = Vec::new();
        for _ in 0..3 {
            let mut live = LiveUtterance::new(UtteranceDetector::new(rate).unwrap());
            // Long silence must not create an ASR stream or grow the onset buffer.
            for _ in 0..350 {
                live.push(&vec![0.0; rate as usize / 5], &cancelled)
                    .unwrap();
            }
            assert!(live.asr.is_none());
            assert!(!live.finished);
            assert!(live.gate.pre_roll.len() <= 16000);
            let mut decoded_before_endpoint = false;
            let mut max_chunk_ms: f64 = 0.0;
            for chunk in input.chunks(rate as usize / 5) {
                let start = Instant::now();
                live.push(chunk, &cancelled).unwrap();
                max_chunk_ms = max_chunk_ms.max(start.elapsed().as_secs_f64() * 1000.0);
                if live.finished {
                    break;
                }
                decoded_before_endpoint |= live.asr.is_some() && live.decode_seconds > 0.0;
            }
            assert!(
                decoded_before_endpoint,
                "must decode during speech, not only after its endpoint"
            );
            let start = Instant::now();
            let actual = live.finish(&cancelled).unwrap();
            let tail_ms = start.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(
                actual, expected,
                "streaming must preserve fixture recognition"
            );
            let start = Instant::now();
            assert_eq!(transcribe(&utterance, 16000, &cancelled).unwrap(), expected);
            let old_after_endpoint_ms = start.elapsed().as_secs_f64() * 1000.0;
            reports.push(serde_json::json!({"tail_ms":tail_ms,"endpoint_remaining_ms":tail_ms + live.endpoint_decode_seconds * 1000.0,"old_after_endpoint_ms":old_after_endpoint_ms,
                "max_chunk_ms":max_chunk_ms,"stream_decode_ms":live.decode_seconds * 1000.0,
                "input_audio_seconds":live.gate.samples as f64 / 16000.0}));
        }
        let mut interrupted = LiveUtterance::new(UtteranceDetector::new(rate).unwrap());
        for chunk in input[..input.len() / 3].chunks(rate as usize / 5) {
            interrupted.push(chunk, &cancelled).unwrap();
        }
        let stopped = AtomicBool::new(true);
        assert_eq!(interrupted.push(&[], &stopped).unwrap_err(), "识别已取消");
        assert_eq!(interrupted.finish(&stopped).unwrap_err(), "识别已取消");
        drop(interrupted);
        let mut fresh = LiveUtterance::new(UtteranceDetector::new(rate).unwrap());
        for chunk in input.chunks(rate as usize / 5) {
            fresh.push(chunk, &cancelled).unwrap();
            if fresh.finished {
                break;
            }
        }
        assert_eq!(fresh.finish(&cancelled).unwrap(), expected);
        let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../artifacts/asr-performance/2026-11-24");
        std::fs::create_dir_all(&directory).unwrap();
        let report = serde_json::json!({"scope":"warm model, 200ms input chunks replayed without real-time sleeps; excludes UI, mic and endpoint silence; same recognized text", "samples":reports});
        std::fs::write(
            directory.join("streaming.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("ASR comparison: {report}");
    }

    #[test]
    #[ignore = "uses local VAD; tests cancellation under a busy decoder without opening a microphone"]
    fn cancellation_does_not_wait_for_the_decoder_lock() {
        let processor = Arc::new(Mutex::new(LiveUtterance::new(
            UtteranceDetector::new(16000).unwrap(),
        )));
        let cancelled = Arc::new(AtomicBool::new(false));
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        *RECORDING.lock().unwrap() = Some(Recording {
            id,
            stream: None,
            audio: Arc::new(Mutex::new(Captured::default())),
            cancelled: cancelled.clone(),
            transcribing: false,
            processor: processor.clone(),
            finished: false,
            speaking: false,
            error: None,
            last_poll: Instant::now(),
        });
        let decoder_guard = processor.lock().unwrap();
        assert!(tauri::async_runtime::block_on(recording_status(id)).is_ok());
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            remove_recording(id);
            send.send(()).unwrap();
        });
        let result = receive.recv_timeout(Duration::from_millis(500));
        drop(decoder_guard);
        worker.join().unwrap();
        assert!(result.is_ok(), "hang-up must not wait for slow decoding");
        assert!(cancelled.load(Ordering::Relaxed));
        assert!(RECORDING.lock().unwrap().is_none());
        assert!(tauri::async_runtime::block_on(recording_status(id)).is_err());
    }

    #[test]
    fn recording_events_use_frontend_field_names() {
        let status = serde_json::to_value(RecordingEvent::Status {
            recording_id: 7,
            finished: true,
            speaking: false,
        })
        .unwrap();
        assert_eq!(
            status,
            serde_json::json!({"event":"status", "recordingId":7,
            "finished":true, "speaking":false})
        );
        let error = serde_json::to_value(RecordingEvent::Error {
            recording_id: 7,
            message: "device lost".into(),
        })
        .unwrap();
        assert_eq!(error["recordingId"], 7);
        assert_eq!(error["event"], "error");
    }

    #[test]
    #[ignore = "real-time local VAD/ASR fixture replay; no microphone or playback"]
    fn capture_events_preserve_text_and_measure_endpoint_latency() {
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        let rate = wave.sample_rate() as usize;
        let input = [wave.samples()[..rate * 3].to_vec(), vec![0.0; rate * 2]].concat();
        let cancelled = AtomicBool::new(false);
        // Warm both models before comparing cadence; loading is measured separately.
        let mut warm = LiveUtterance::new(UtteranceDetector::new(rate as u32).unwrap());
        warm.push(&input, &cancelled).unwrap();
        let expected = warm.finish(&cancelled).unwrap();
        assert!(!expected.is_empty());
        let mut reports = Vec::new();
        for iteration in 0..3 {
            for native in [false, true] {
                let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                let audio = Arc::new(Mutex::new(Captured::default()));
                let processor = Arc::new(Mutex::new(LiveUtterance::new(
                    UtteranceDetector::new(rate as u32).unwrap(),
                )));
                *RECORDING.lock().unwrap() = Some(Recording {
                    id,
                    stream: None,
                    audio: audio.clone(),
                    cancelled: Arc::new(AtomicBool::new(false)),
                    transcribing: false,
                    processor,
                    finished: false,
                    speaking: false,
                    error: None,
                    last_poll: Instant::now(),
                });
                let (send, receive) = std::sync::mpsc::channel();
                let started = Instant::now();
                let worker = std::thread::spawn(move || {
                    if native {
                        run_capture(id, |event| {
                            send.send((Instant::now(), event)).map_err(|_| ())
                        });
                    } else {
                        loop {
                            // Previous frontend waited 200ms AFTER each decode/IPC response.
                            std::thread::sleep(Duration::from_millis(200));
                            let status = process_recording(id).unwrap();
                            if status.finished {
                                send.send((
                                    Instant::now(),
                                    RecordingEvent::Status {
                                        recording_id: id,
                                        finished: true,
                                        speaking: status.speaking,
                                    },
                                ))
                                .unwrap();
                                break;
                            }
                        }
                    }
                });
                let feed = input.clone();
                let feeder = std::thread::spawn(move || {
                    for (i, chunk) in feed.chunks(rate / 50).enumerate() {
                        let due = started + Duration::from_millis((i as u64 + 1) * 20);
                        std::thread::sleep(due.saturating_duration_since(Instant::now()));
                        audio.lock().unwrap().samples.extend_from_slice(chunk);
                    }
                });
                let endpoint = loop {
                    let (at, event) = receive.recv_timeout(Duration::from_secs(15)).unwrap();
                    match event {
                        RecordingEvent::Status { finished: true, .. } => break at,
                        RecordingEvent::Error { message, .. } => panic!("{message}"),
                        _ => {}
                    }
                };
                worker.join().unwrap();
                let actual = tauri::async_runtime::block_on(transcribe_wav(id)).unwrap();
                let complete_ms = started.elapsed().as_secs_f64() * 1000.0;
                feeder.join().unwrap();
                assert_eq!(actual, expected, "cadence must preserve recognition");
                assert!(RECORDING.lock().unwrap().is_none());
                reports.push(serde_json::json!({"iteration":iteration, "mode":if native {"native_events"} else {"frontend_poll_200ms"},
                    "endpoint_ms":endpoint.duration_since(started).as_secs_f64() * 1000.0, "transcription_complete_ms":complete_ms}));
            }
        }
        // A closed channel must release the capture without waiting for its lease.
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        *RECORDING.lock().unwrap() = Some(Recording {
            id,
            stream: None,
            audio: Arc::new(Mutex::new(Captured::default())),
            cancelled: Arc::new(AtomicBool::new(false)),
            transcribing: false,
            processor: Arc::new(Mutex::new(LiveUtterance::new(
                UtteranceDetector::new(rate as u32).unwrap(),
            ))),
            finished: false,
            speaking: false,
            error: None,
            last_poll: Instant::now(),
        });
        run_capture(id, |_| Err(()));
        assert!(RECORDING.lock().unwrap().is_none());
        let directory = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../artifacts/asr-performance/2026-11-24");
        std::fs::create_dir_all(&directory).unwrap();
        let report = serde_json::json!({"scope":"warm ASR/VAD, same 3s fixture + silence fed in real-time 20ms chunks; includes worker scheduling and decoding, excludes microphone and WebView IPC", "samples":reports});
        std::fs::write(
            directory.join("endpoint-events.json"),
            serde_json::to_string_pretty(&report).unwrap(),
        )
        .unwrap();
        eprintln!("Endpoint cadence: {report}");
    }

    #[test]
    fn downmix_normalizes_samples_and_caps_duration() {
        let mut audio = Captured::default();
        append_mono(
            &mut audio,
            &[i16::MAX, i16::MAX, 16384, -16384, 12000, 12000],
            2,
            2,
        );
        assert_eq!(audio.samples.len(), 2);
        assert!(audio.samples[0] > 0.99);
        assert_eq!(audio.samples[1], 0.0);
        append_mono(&mut audio, &[0.5_f32, 0.5], 2, 2);
        assert_eq!(audio.samples.len(), 2);
    }

    #[test]
    fn invalid_and_silent_audio_never_load_the_model() {
        let cancelled = AtomicBool::new(false);
        assert!(transcribe(&[], 16000, &cancelled).is_err());
        assert!(transcribe(&vec![0.0; 16000], 16000, &cancelled).is_err());
        assert!(transcribe(&[f32::NAN], 16000, &cancelled).is_err());
        assert!(transcribe(&[0.1; 4000], 0, &cancelled).is_err());
        let mut audio = Captured::default();
        append_mono(&mut audio, &[f32::INFINITY], 1, 10);
        assert!(audio.error.is_some());
    }

    #[test]
    fn cancelled_audio_is_not_decoded() {
        assert_eq!(
            transcribe(&[0.1; 4000], 16000, &AtomicBool::new(true)).unwrap_err(),
            "识别已取消"
        );
    }

    #[test]
    #[ignore = "uses the installed local ASR model and fixture; no microphone"]
    fn local_wav_recognition() {
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        let text = transcribe(
            wave.samples(),
            wave.sample_rate() as u32,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(!text.trim().is_empty());
        eprintln!("识别测试音频：{text}");
    }

    #[test]
    #[ignore = "uses local VAD + ASR models and fixture; no microphone"]
    fn local_hands_free_recognition() {
        let wave =
            sherpa_onnx::Wave::read(concat!(env!("CARGO_MANIFEST_DIR"), "/test.wav")).unwrap();
        let detector = UtteranceDetector::new(wave.sample_rate() as u32).unwrap();
        let mut samples = wave.samples().to_vec();
        samples.extend(vec![0.0; wave.sample_rate() as usize * 2]);
        let mut result = String::new();
        for chunk in samples.chunks(wave.sample_rate() as usize / 5) {
            if let Some(utterance) = detector.push(chunk) {
                result.push_str(&transcribe(&utterance, 16000, &AtomicBool::new(false)).unwrap());
            }
        }
        assert!(
            result.contains("江湖") && result.contains("请选择人物"),
            "{result}"
        );
        eprintln!("自动断句后识别：{result}");
    }

    #[test]
    #[ignore = "opens the system microphone briefly; discards audio without transcription"]
    fn local_microphone_lifecycle() {
        let id = begin_recording(800, None).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        let received = RECORDING
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .audio
            .lock()
            .unwrap()
            .samples
            .len();
        let status = tauri::async_runtime::block_on(recording_status(id));
        remove_recording(id);
        assert!(received > 0, "the microphone did not deliver audio");
        assert!(status.is_ok(), "{}", status.err().unwrap_or_default());
        assert!(RECORDING.lock().unwrap().is_none());
        eprintln!("麦克风打开、采集、人声检测和释放正常；未保存或识别录音");
    }

    #[test]
    fn barge_in_rms_and_level_serialization_work() {
        assert_eq!(compute_mono_rms::<f32>(&[], 1), 0.0);
        assert!((compute_mono_rms(&[0.5f32, 0.5, -0.5, -0.5], 2) - 0.5).abs() < 1e-5);
        let level = serde_json::to_value(BargeInLevel {
            monitor_id: 3,
            mic_rms: 0.25,
            reference_rms: 0.125,
        })
        .unwrap();
        assert_eq!(
            level,
            serde_json::json!({"monitorId": 3, "micRms": 0.25, "referenceRms": 0.125})
        );
    }
}
