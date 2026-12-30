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
const ENDPOINT: &str = "http://127.0.0.1:11434/api/chat";

#[derive(Clone, Serialize)]
#[serde(tag = "event", content = "data", rename_all = "camelCase")]
pub enum ChatEvent {
    Chunk(Vec<u8>),
    Error(String),
    End,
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
        emit(ChatEvent::Chunk(chunk.to_vec()))?;
    }
    Ok(())
}

#[tauri::command]
pub fn start_chat(
    request: serde_json::Value,
    on_event: Channel<ChatEvent>,
) -> Result<usize, String> {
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
            stream_reply(ENDPOINT, request, |event| {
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
    if active.as_ref().is_some_and(|(id, _)| *id == request_id) {
        if let Some((_, handle)) = active.take() {
            handle.abort();
        }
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
            let mut bytes = Vec::new();
            stream_reply(&url, serde_json::json!({"stream":true}), |event| {
                if let ChatEvent::Chunk(chunk) = event {
                    bytes.extend(chunk);
                }
                Ok(())
            })
            .await
            .unwrap();
            assert!(String::from_utf8(bytes).unwrap().contains("你好"));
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
}
