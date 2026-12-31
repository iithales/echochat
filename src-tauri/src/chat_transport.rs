//! Loopback-only Ollama transport, shared by development and installed builds.
use futures_util::future::{AbortHandle, Abortable};
use serde::Serialize;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;
use tauri::ipc::Channel;

static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
static ACTIVE: Mutex<Option<(usize, AbortHandle)>> = Mutex::new(None);
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
const DEFAULT_ENDPOINT: &str = "http://127.0.0.1:11434/api/chat";

#[derive(Clone, Serialize)]
#[serde(tag = "event", content = "data", rename_all = "camelCase")]
pub enum ChatEvent {
    Text(String),
    Error(String),
    End,
}

fn resolve_endpoint(raw: Option<&str>) -> Result<String, String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_ENDPOINT.to_string());
    };
    let mut url = reqwest::Url::parse(raw)
        .map_err(|e| format!("无效的 ECHOCHAT_OLLAMA_URL（{raw}）：{e}"))?;
    if url.scheme() != "http" {
        return Err("ECHOCHAT_OLLAMA_URL 仅支持本机 http 地址".into());
    }
    let is_loopback = matches!(
        url.host_str(),
        Some("127.0.0.1" | "localhost" | "[::1]" | "::1")
    );
    if !is_loopback {
        return Err("ECHOCHAT_OLLAMA_URL 仅允许本机回环地址（127.0.0.1 / localhost / ::1）".into());
    }
    if url.path().is_empty() || url.path() == "/" {
        url.set_path("/api/chat");
    }
    Ok(url.into())
}

#[derive(Default)]
struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        // Safety: guaranteed valid UTF-8 by Utf8Error::valid_up_to.
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or_default(),
                        );
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(bad_len) = error.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad_len);
                    } else {
                        // Incomplete multi-byte sequence at chunk boundary; wait for next chunk.
                        break;
                    }
                }
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let tail = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        tail
    }
}

fn client() -> Result<&'static reqwest::Client, String> {
    if let Some(client) = CLIENT.get() {
        return Ok(client);
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(3))
        .read_timeout(Duration::from_secs(90))
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| format!("无法初始化本地聊天连接：{e}"))?;
    let _ = CLIENT.set(client);
    Ok(CLIENT.get().unwrap())
}

async fn stream_reply(
    endpoint: &str,
    request: serde_json::Value,
    mut emit: impl FnMut(ChatEvent) -> Result<(), String>,
) -> Result<(), String> {
    let mut response = client()?
        .post(endpoint)
        .json(&request)
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                "聊天连接超时，请重试".into()
            } else {
                "无法连接本机 Ollama，请确认服务已启动（127.0.0.1:11434）".to_string()
            }
        })?;
    if !response.status().is_success() {
        return Err(format!(
            "Ollama 返回 HTTP {}，请检查服务和聊天模型是否已安装",
            response.status()
        ));
    }
    let mut total = 0usize;
    let mut decoder = Utf8StreamBuffer::default();
    while let Some(chunk) = response.chunk().await.map_err(|e| {
        if e.is_timeout() {
            "AI 回复等待超时，请重试".to_string()
        } else {
            "AI 回复连接中断，请重试".to_string()
        }
    })? {
        total += chunk.len();
        if total > 8 * 1024 * 1024 {
            return Err("AI 回复数据过多，请缩短问题后重试".into());
        }
        let text = decoder.push(&chunk);
        if !text.is_empty() {
            emit(ChatEvent::Text(text))?;
        }
    }
    let tail = decoder.finish();
    if !tail.is_empty() {
        emit(ChatEvent::Text(tail))?;
    }
    Ok(())
}

async fn warm_endpoint(endpoint: &str, request: serde_json::Value) -> Result<(), String> {
    let response = client()?
        .post(endpoint)
        .json(&request)
        .send()
        .await
        .map_err(|e| format!("无法预热本机 Ollama：{e}"))?;
    if !response.status().is_success() {
        return Err(format!("Ollama 预热返回 HTTP {}", response.status()));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|e| format!("Ollama 预热响应解析失败：{e}"))?;
    if let Some(error) = body.get("error") {
        return Err(format!("Ollama 预热失败：{error}"));
    }
    Ok(())
}

#[tauri::command]
pub async fn warm_chat(request: serde_json::Value) -> Result<(), String> {
    // Never contend with a live reply; warm-up is strictly best-effort.
    if ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Ok(());
    }
    let endpoint = resolve_endpoint(std::env::var("ECHOCHAT_OLLAMA_URL").ok().as_deref())?;
    warm_endpoint(&endpoint, request).await
}

#[tauri::command]
pub fn start_chat(
    request: serde_json::Value,
    on_event: Channel<ChatEvent>,
) -> Result<usize, String> {
    let endpoint = resolve_endpoint(std::env::var("ECHOCHAT_OLLAMA_URL").ok().as_deref())?;
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let (handle, registration) = AbortHandle::new_pair();
    {
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.is_some() {
            return Err("上一条聊天请求尚未结束，请稍后重试".into());
        }
        *active = Some((id, handle));
    }
    tauri::async_runtime::spawn(async move {
        let result = Abortable::new(
            stream_reply(&endpoint, request, |event| {
                on_event
                    .send(event)
                    .map_err(|_| "聊天界面已关闭".to_string())
            }),
            registration,
        )
        .await;
        {
            let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if active.as_ref().is_some_and(|(current, _)| *current == id) {
                *active = None;
            }
        }
        match result {
            Ok(Err(error)) => {
                let _ = on_event.send(ChatEvent::Error(error));
            }
            Err(_) => {
                let _ = on_event.send(ChatEvent::Error("回答已停止".into()));
            }
            Ok(Ok(())) => {}
        }
        let _ = on_event.send(ChatEvent::End);
    });
    Ok(id)
}

#[tauri::command]
pub fn cancel_chat(request_id: usize) {
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.as_ref().is_some_and(|(id, _)| *id == request_id)
        && let Some((_, handle)) = active.take()
    {
        handle.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, Read, Write};

    fn read_request(socket: &mut std::net::TcpStream) {
        let mut reader = std::io::BufReader::new(socket);
        let mut length = 0;
        loop {
            let mut line = String::new();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse::<usize>().unwrap();
            }
        }
        reader.read_exact(&mut vec![0; length]).unwrap();
    }

    fn server(response: &'static str) -> (String, std::thread::JoinHandle<()>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/api/chat", listener.local_addr().unwrap());
        let thread = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            read_request(&mut socket);
            socket.write_all(response.as_bytes()).unwrap();
        });
        (endpoint, thread)
    }

    #[test]
    fn cancellation_closes_a_stalled_http_stream() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/api/chat", listener.local_addr().unwrap());
        let (ready, started) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            read_request(&mut socket);
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                .unwrap();
            ready.send(()).unwrap();
            let mut byte = [0];
            assert_eq!(
                socket.read(&mut byte).unwrap(),
                0,
                "cancellation must close the socket"
            );
        });
        let (abort, registration) = AbortHandle::new_pair();
        let task = tauri::async_runtime::spawn(async move {
            Abortable::new(
                stream_reply(&endpoint, serde_json::json!({}), |_| Ok(())),
                registration,
            )
            .await
        });
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        abort.abort();
        assert!(tauri::async_runtime::block_on(task).unwrap().is_err());
        server.join().unwrap();
    }

    #[test]
    fn loopback_stream_preserves_bytes_and_reports_http_failure() {
        tauri::async_runtime::block_on(async {
            let (url, thread) = server(
                "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{\"message\":{\"content\":\"你好\"}}\n{\"done\":true}\n",
            );
            let mut body = String::new();
            stream_reply(&url, serde_json::json!({"stream":true}), |event| {
                if let ChatEvent::Text(text) = event {
                    body.push_str(&text);
                }
                Ok(())
            })
            .await
            .unwrap();
            assert!(body.contains("你好"));
            thread.join().unwrap();
            let (url, thread) =
                server("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n");
            let error = stream_reply(&url, serde_json::json!({}), |_| Ok(()))
                .await
                .unwrap_err();
            assert!(error.contains("503"));
            thread.join().unwrap();
        });
    }

    #[test]
    fn utf8_stream_buffer_handles_single_byte_boundaries_and_loopback_endpoint_validation() {
        let mut decoder = Utf8StreamBuffer::default();
        let original = "你好🙂EchoChat!";
        let mut decoded = String::new();
        for &byte in original.as_bytes() {
            decoded.push_str(&decoder.push(&[byte]));
        }
        decoded.push_str(&decoder.finish());
        assert_eq!(decoded, original);

        assert_eq!(
            resolve_endpoint(None).unwrap(),
            "http://127.0.0.1:11434/api/chat"
        );
        assert_eq!(
            resolve_endpoint(Some("http://localhost:11435")).unwrap(),
            "http://localhost:11435/api/chat"
        );
        assert_eq!(
            resolve_endpoint(Some("http://[::1]:11434/api/chat")).unwrap(),
            "http://[::1]:11434/api/chat"
        );
        assert!(resolve_endpoint(Some("http://example.com/api/chat")).is_err());
        assert!(resolve_endpoint(Some("https://127.0.0.1:11434/api/chat")).is_err());
    }

    #[test]
    fn warm_endpoint_loads_model_and_reports_errors() {
        tauri::async_runtime::block_on(async {
            let (url, thread) = server(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"done\":true,\"done_reason\":\"load\"}",
            );
            warm_endpoint(&url, serde_json::json!({"model":"qwen3:1.7b","stream":false,"messages":[]}))
                .await
                .unwrap();
            thread.join().unwrap();

            let (url, thread) = server(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"error\":\"model missing\"}",
            );
            let err = warm_endpoint(&url, serde_json::json!({})).await.unwrap_err();
            assert!(err.contains("model missing"));
            thread.join().unwrap();

            let (url, thread) =
                server("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n");
            let err = warm_endpoint(&url, serde_json::json!({})).await.unwrap_err();
            assert!(err.contains("503"));
            thread.join().unwrap();
        });
    }
}
