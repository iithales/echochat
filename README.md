# EchoChat

EchoChat is a fully local desktop voice chat application built with Tauri 2, Svelte 5, and Rust. Speech recognition, LLM inference, and streaming speech synthesis all run on-device with no cloud APIs required.

## Features

- **100% Local Voice Pipeline**: Streaming bilingual Chinese/English ASR via `sherpa-onnx` Zipformer + Silero VAD, chat generation via Ollama (`qwen3:1.7b`), and streaming TTS via a local [Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) GGUF (`Q8_0`, default speaker `serena`) worker.
- **Hands-Free Voice Calls**: Automatic end-of-utterance detection with selectable `1.2s` (default) or `0.8s` fast-response pause thresholds. Uses turn-based listening/playback to avoid echo loops, with instant stop and hang-up controls.
- **Voice & Text Reply Modes**: Switch between concise spoken replies and detailed text-only replies. Disables reasoning mode (`think: false`) to minimize conversational latency.
- **On-Demand Loading & Resource Control**: Models are loaded only when needed (no heavy startup preload) and automatically unloaded after idle timeouts, with single-sequence acoustic synthesis and adaptive playback buffering.
- **Local Session History**: Multi-session persistence backed by Rust `rusqlite` (SQLite WAL) with configurable rolling retention (3 days by default) and automatic expiry cleanup.

## Prerequisites

- Node.js 22+ and `pnpm` 9+
- Rust stable toolchain and Tauri 2 system libraries (on Linux: `libwebkit2gtk-4.1-dev`, `libasound2-dev`, `pkg-config`, etc.)
- [Ollama](https://ollama.com/) and Python 3
- CMake and a C++17 compiler (to build the local Qwen3-TTS worker)

## Model Setup

### 1. Run the Setup Helper

```sh
bash scripts/setup_models.sh
```

This downloads Silero VAD (`~/models/silero_vad.onnx`), pulls `qwen3:1.7b` in Ollama, and fetches the Qwen3-TTS 1.7B weights.

### 2. Configure ASR & Build the Local TTS Worker

- **Streaming ASR**: Place `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` in `~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20/` (or set `ECHOCHAT_ASR_MODEL`). The directory must contain `encoder-epoch-99-avg-1.int8.onnx`, `decoder-epoch-99-avg-1.onnx`, `joiner-epoch-99-avg-1.int8.onnx`, and `tokens.txt`.
- **Qwen3-TTS GGUF & Worker**:

```sh
python3 scripts/download_qwen_tts.py
python3 scripts/prepare_qwen_gguf.py
python3 scripts/build_qwen_worker.py
```

`build_qwen_worker.py` builds `.local-tts/qwentts.cpp/build/echochat-qwen-worker` from [ServeurpersoCom/qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) (pinned at commit `76ec9de648cd093db5ea904b8257644d7b3b8e63`). Restart the app after rebuilding the worker or Rust backend.

## Quick Start

Make sure Ollama is running locally, then start EchoChat from the repository root:

```sh
pnpm install
ollama pull qwen3:1.7b
pnpm tauri dev
```

## Configuration

| Environment Variable | Description | Default |
| --- | --- | --- |
| `ECHOCHAT_ASR_MODEL` | `sherpa-onnx` Zipformer model directory | `~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` |
| `ECHOCHAT_VAD_MODEL` | Path to Silero VAD ONNX model | `~/models/silero_vad.onnx` |
| `ECHOCHAT_TTS_MODEL` | Qwen3-TTS GGUF model directory | `~/models/Qwen3-TTS-1.7B-CustomVoice-GGUF` |
| `ECHOCHAT_TTS_WORKER` | Path to local Qwen3-TTS worker binary | `.local-tts/qwentts.cpp/build/echochat-qwen-worker` |
| `ECHOCHAT_TTS_SPEAKER` | Qwen3-TTS speaker voice | `serena` |
| `ECHOCHAT_TTS_THREADS` | CPU inference thread count (`1`–`64`) | Half of logical CPU cores |
| `ECHOCHAT_TTS_IDLE_SECONDS` | Idle timeout before unloading TTS worker (`60`–`86400` s) | `1800` |
| `ECHOCHAT_QWEN_DEVICE` | GGML backend device (`Vulkan`, `SYCL`, `Metal`, `CUDA`, `CPU`; falls back to `CPU` on failure) | `CPU` |

## Testing

Run the same frontend and Rust test suites executed in CI (no microphone, speakers, or local models required):

```sh
pnpm check
node --test tests/*.test.mjs
cargo test --manifest-path src-tauri/Cargo.toml --lib
```

To run the Playwright browser UI smoke test against a local preview build:

```sh
pnpm build
pnpm preview --host 127.0.0.1 --port 1430
node tests/chat-ui-smoke.mjs
```

## Documentation

- Roadmap & engineering notes (voice barge-in / AEC gate, CI & setup automation, GPU/iGPU worker backend selection): [docs/roadmap-implementation.md](docs/roadmap-implementation.md)
