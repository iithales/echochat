# EchoChat Roadmap Implementation Notes

This document summarizes the engineering foundation added for the three initial EchoChat roadmap milestones.

## 1. Voice Barge-In / AEC Gate (`#1`)

- Added `src/lib/barge-in.ts` (`DEFAULT_BARGE_IN_CONFIG`, `createBargeInState`, `evaluateBargeIn`) and unit tests in `tests/barge-in.test.mjs`.
- Implements:
  - Opt-in enablement (disabled by default to preserve turn-based playback safety).
  - Start grace period (`startGraceMs`) to ignore initial speaker transients.
  - Echo ratio gate (`micRms >= referenceRms * minEchoRatio`) when hardware/software AEC is not active.
  - Consecutive frame confirmation (`confirmFrames`) to prevent false self-triggering.
  - Direct AEC bypass (`aecActive: true`) for future WebRTC/PipeWire/hardware loopback integration.

## 2. Initial Public Release, Setup Automation & CI (`#2`)

- Added `scripts/setup_models.sh` to automate checks/downloads for Silero VAD, Ollama `qwen3:1.7b`, and Qwen3-TTS weights.
- Added `.github/workflows/ci.yml` covering:
  - `pnpm check` (Svelte 5 / TypeScript diagnostics)
  - `node --test tests/*.test.mjs` (frontend & audio policy unit tests)
  - `cargo test --manifest-path src-tauri/Cargo.toml --lib` (Rust unit tests)
- Excluded local build artifacts, Python virtualenvs, and `.local-tts/` model caches from Git tracking.

## 3. GPU / iGPU Backend Selection for Qwen3-TTS GGML Worker (`#3`)

- Updated `scripts/qwen_gguf_worker.cpp` to accept a target GGML device via either:
  - The `ECHOCHAT_QWEN_DEVICE` environment variable (e.g. `Vulkan`, `SYCL`, `Metal`, `CUDA`, `CPU`), or
  - An optional 3rd CLI argument: `worker MODEL_DIR SPEAKER [DEVICE]`.
- If initializing a non-CPU backend fails, the worker logs the failure under `[Load]` and falls back gracefully to `CPU` so playback remains reliable.
- The ready handshake now reports the active backend: `{"ready":true,"protocol":2,"device":"<ACTIVE_DEVICE>"}`.
