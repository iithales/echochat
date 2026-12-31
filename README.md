# EchoChat

EchoChat 是一款完全本地运行的桌面语音对话应用（Tauri 2 + Svelte 5 + Rust），无需任何云端 API 即可完成语音识别、对话生成与流式语音朗读。

## 核心特性

- **全本地语音链路**：使用本地 `sherpa-onnx` 中英双语流式 Zipformer（ASR）+ Silero VAD 检测人声，Ollama `qwen3:1.7b` 生成回答，本地 [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)（GGUF Q8_0，默认音色 `serena`）流式朗读。
- **免按键连续通话**：支持 1.2 秒默认停顿与 0.8 秒快速响应切换；通话采用轮流收听与朗读避免回声误触发，可随时点击停止回答/朗读或结束通话。
- **语音与纯文字模式**：文字提问支持「简短语音」与「详细文字 · 不朗读」两种模式；关闭模型思考模式（`think: false`）以降低响应延迟。
- **按需加载与资源控制**：启动时不预加载大模型；聊天模型与语音运行器按需加载并在空闲后自动回收；支持单次连续声学生成与自适应播放缓冲。
- **本地会话与记忆**：基于 Rust `rusqlite`（SQLite WAL）保存多会话记录，支持自定义保留时长（默认 3 天）与过期自动清理。

## 环境依赖与模型准备

- Node.js 22+、`pnpm` 9+
- Rust stable 工具链及 Tauri 2 系统依赖（Linux 需安装 `libwebkit2gtk-4.1-dev`、`libasound2-dev`、`pkg-config` 等）
- [Ollama](https://ollama.com/) 与 Python 3
- CMake 与 C++17 编译器（用于构建本地 Qwen3-TTS 运行器）

### 1. 自动准备基础模型

```sh
bash scripts/setup_models.sh
```

脚本会依次下载 Silero VAD（默认 `~/models/silero_vad.onnx`）、拉取 `ollama pull qwen3:1.7b`，并下载 Qwen3-TTS 1.7B 权重。

### 2. 准备 ASR 与 Qwen3-TTS 运行器

- **语音识别（ASR）**：将 `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` 放到 `~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/`（或通过 `ECHOCHAT_ASR_MODEL` 指定），目录需包含 `encoder-epoch-99-avg-1.int8.onnx`、`decoder-epoch-99-avg-1.onnx`、`joiner-epoch-99-avg-1.int8.onnx` 和 `tokens.txt`。
- **Qwen3-TTS GGUF 与运行器**：

```sh
python3 scripts/download_qwen_tts.py
python3 scripts/prepare_qwen_gguf.py
python3 scripts/build_qwen_worker.py
```

`build_qwen_worker.py` 基于 `.local-tts/qwentts.cpp`（上游仓库 [ServeurpersoCom/qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) 固定提交 `76ec9de648cd093db5ea904b8257644d7b3b8e63`）构建本地运行器 `.local-tts/qwentts.cpp/build/echochat-qwen-worker`。更新运行器或 Rust 后端后请重启应用。

## 启动应用

确保本机 Ollama 服务已运行，然后在项目根目录执行：

```sh
pnpm install
ollama pull qwen3:1.7b
pnpm tauri dev
```

## 常用环境变量

| 环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `ECHOCHAT_ASR_MODEL` | `sherpa-onnx` Zipformer 模型目录 | `~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` |
| `ECHOCHAT_VAD_MODEL` | Silero VAD 模型文件路径 | `~/models/silero_vad.onnx` |
| `ECHOCHAT_TTS_MODEL` | Qwen3-TTS GGUF 模型目录 | `~/models/Qwen3-TTS-1.7B-CustomVoice-GGUF` |
| `ECHOCHAT_TTS_WORKER` | 本地 Qwen3-TTS 运行器路径 | `.local-tts/qwentts.cpp/build/echochat-qwen-worker` |
| `ECHOCHAT_TTS_SPEAKER` | Qwen3-TTS 说话人音色 | `serena` |
| `ECHOCHAT_TTS_THREADS` | CPU 推理线程数（`1`–`64`） | CPU 逻辑核数的一半 |
| `ECHOCHAT_TTS_IDLE_SECONDS` | 语音运行器空闲回收时间（`60`–`86400` 秒） | `1800` |
| `ECHOCHAT_QWEN_DEVICE` | GGML 推理后端（如 `Vulkan`、`SYCL`、`Metal`、`CUDA`、`CPU`，失败自动回退 `CPU`） | `CPU` |

## 测试与验证

运行与 CI 一致的前后端检查和单元测试（无需麦克风、声卡或本地模型）：

```sh
pnpm check
node --test tests/*.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --lib
```

如需运行基于 Playwright 的前端模拟通话冒烟测试，可先启动预览服务再执行 `node tests/chat-ui-smoke.mjs`：

```sh
pnpm build
pnpm preview --host 127.0.0.1 --port 1430
node tests/chat-ui-smoke.mjs
```

## 相关文档

- 路线图与工程实现说明（语音打断 / AEC 门控、CI 与自动化脚本、GPU/iGPU 后端选择）：[docs/roadmap-implementation.md](docs/roadmap-implementation.md)
