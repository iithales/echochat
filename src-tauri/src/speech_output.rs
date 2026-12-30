//! Reuse the output stream, with a separate stoppable queue for each reply.
use rodio::cpal::traits::{DeviceTrait, HostTrait};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct CachedOutput {
    sink: rodio::MixerDeviceSink,
    default_id: Option<rodio::cpal::DeviceId>,
    failed: Arc<AtomicBool>,
}

static OUTPUT: Mutex<Option<Arc<CachedOutput>>> = Mutex::new(None);

pub(crate) struct SpeechOutput {
    device: Arc<CachedOutput>,
    pub(crate) player: Arc<rodio::Player>,
}

impl SpeechOutput {
    pub(crate) fn open() -> Result<Self, String> {
        let host = rodio::cpal::default_host();
        let default_device = host.default_output_device();
        let default_id = default_device.as_ref().and_then(|device| device.id().ok());
        let mut cached = OUTPUT.lock().unwrap_or_else(|e| e.into_inner());
        if cached.as_ref().is_some_and(|device| {
            device.failed.load(Ordering::Relaxed) || device.default_id != default_id
        }) {
            *cached = None;
        }
        if cached.is_none() {
            let mut opened = default_device
                .ok_or_else(|| "没有默认音频输出设备".to_string())
                .and_then(|device| open_device(device, default_id.clone()));
            // Preserve Rodio's fallback to other usable outputs. Each attempt
            // gets its own error flag so a rejected stream cannot poison one
            // that opened successfully.
            if opened.is_err() {
                if let Ok(devices) = host.output_devices() {
                    for device in devices {
                        let usable = device.description().is_ok_and(|description| {
                            description.driver().is_some_and(|driver| driver != "null")
                        });
                        if usable {
                            if let Ok(device) = open_device(device, default_id.clone()) {
                                opened = Ok(device);
                                break;
                            }
                        }
                    }
                }
            }
            *cached = Some(Arc::new(opened?));
            eprintln!("[speech] 音频输出设备已打开，后续回答复用");
        }
        let device = cached.as_ref().unwrap().clone();
        drop(cached);
        let player = Arc::new(rodio::Player::connect_new(device.sink.mixer()));
        Ok(Self { device, player })
    }

    pub(crate) fn failed(&self) -> bool {
        self.device.failed.load(Ordering::Relaxed)
    }

    pub(crate) fn ensure_healthy(&self) -> Result<(), String> {
        if self.failed() {
            Err("音频输出设备已中断，请检查耳机或扬声器后重试".into())
        } else {
            Ok(())
        }
    }
}

fn open_device(
    device: rodio::cpal::Device,
    default_id: Option<rodio::cpal::DeviceId>,
) -> Result<CachedOutput, String> {
    let failed = Arc::new(AtomicBool::new(false));
    let on_error = failed.clone();
    let sink = rodio::DeviceSinkBuilder::from_device(device)
        .map_err(|e| format!("读取音频设备配置失败：{e}"))?
        .with_error_callback(move |error| {
            // Never take the device-cache or session mutex on the audio thread.
            // CPAL recovers xruns/reroutes itself. Treating these notifications
            // as fatal would cut a reply off during a temporary scheduling glitch.
            if !matches!(
                error.kind(),
                rodio::CpalErrorKind::Xrun
                    | rodio::CpalErrorKind::DeviceChanged
                    | rodio::CpalErrorKind::RealtimeDenied
            ) {
                on_error.store(true, Ordering::Relaxed);
            }
            eprintln!("[speech] 音频设备异常：{error}");
        })
        .open_sink_or_fallback()
        .map_err(|e| format!("打开音频设备失败：{e}"))?;
    Ok(CachedOutput {
        sink,
        default_id,
        failed,
    })
}
