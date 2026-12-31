#!/usr/bin/env bash
set -euo pipefail

# Reproducible setup helper for EchoChat local models.
# Downloads Silero VAD, Qwen3-TTS weights, and pulls Ollama qwen3:1.7b when available.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"

echo "[1/4] Checking Python environment..."
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "error: ${PYTHON} is required" >&2
  exit 1
fi

echo "[2/4] Downloading Silero VAD model..."
if [ -f "scripts/download_vad.py" ]; then
  "${PYTHON}" scripts/download_vad.py
fi

echo "[3/4] Checking Ollama and qwen3:1.7b..."
if command -v ollama >/dev/null 2>&1; then
  ollama pull qwen3:1.7b
else
  echo "warning: ollama not found on PATH; install Ollama and run 'ollama pull qwen3:1.7b'"
fi

echo "[4/4] Qwen3-TTS weights setup..."
if [ "${SKIP_QWEN_TTS:-0}" != "1" ]; then
  if [ -f "scripts/download_qwen_tts.py" ]; then
    "${PYTHON}" scripts/download_qwen_tts.py
  fi
  if [ -f "scripts/prepare_qwen_gguf.py" ]; then
    echo "Run '${PYTHON} scripts/prepare_qwen_gguf.py' after installing build dependencies to export GGUF weights."
  fi
else
  echo "Skipping Qwen3-TTS download (SKIP_QWEN_TTS=1)."
fi

echo "EchoChat model setup complete."
echo "Note: Place the sherpa-onnx streaming Zipformer ASR model in:"
echo "  ~/models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
echo "  (or set ECHOCHAT_ASR_MODEL to a custom directory)."
echo "Build the native Qwen3-TTS worker with:"
echo "  ${PYTHON} scripts/build_qwen_worker.py --device cpu  # or vulkan/cuda/metal/sycl"
