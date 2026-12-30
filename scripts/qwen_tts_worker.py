"""Offline CPU Qwen3-TTS worker and repeatable listening benchmark.

Worker protocol: JSON request lines on stdin; JSON header + float32 LE PCM on
stdout. All dependency logs go to stderr. No server or network port is opened.
"""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".local-tts" / "huggingface")
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / ".local-tts" / "numba")
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def quantize_linear_layers(module, torch):
    # Convert one layer at a time, avoiding a full FP32 model copy in RAM.
    from torch.ao.quantization import quantize_dynamic
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            wrapped = torch.nn.Sequential(child.float())
            quantize_dynamic(wrapped, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            setattr(module, name, wrapped[0])
            count += 1
        else:
            count += quantize_linear_layers(child, torch)
    return count


def load_model(args):
    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    path = args.model.expanduser().resolve()
    for filename in ("model.safetensors", "config.json", "speech_tokenizer/model.safetensors"):
        if not (path / filename).is_file():
            raise FileNotFoundError(f"本地模型不完整：{path / filename}，请先运行 scripts/download_qwen_tts.py")
    start = time.monotonic()
    model = Qwen3TTSModel.from_pretrained(
        str(path), device_map="cpu", dtype=torch.bfloat16 if args.precision != "fp32" else torch.float32,
        attn_implementation="sdpa", local_files_only=True,
    )
    if args.precision == "int8":
        count = quantize_linear_layers(model.model.talker, torch)
        model.model.float()
        model.model.speech_tokenizer.model.float()
        print(f"Quantized {count} linear layers for CPU", file=sys.stderr, flush=True)
        gc.collect()
    model.model.eval()
    return model, time.monotonic() - start


def generate(model, text, speaker):
    import numpy as np
    import torch
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        raise ValueError("每段朗读文字须为 1–500 字符")
    start = time.monotonic()
    torch.manual_seed(42)
    with torch.inference_mode():
        wavs, rate = model.generate_custom_voice(
            text=text, language="Chinese", speaker=speaker,
            non_streaming_mode=True, max_new_tokens=1024,
        )
    pcm = np.asarray(wavs[0], dtype="<f4")
    if pcm.ndim != 1 or not pcm.size or not np.isfinite(pcm).all():
        raise RuntimeError("模型返回无效音频")
    # 1024 codes at 12 Hz is a safety cap; do not silently accept capped speech.
    if len(pcm) / rate > 80:
        raise RuntimeError("语音生成异常过长，请缩短输入重试")
    elapsed = time.monotonic() - start
    return pcm, int(rate), elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    parser.add_argument("--speaker", default="Serena")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--precision", choices=["int8", "bf16", "fp32"], default="bf16")
    parser.add_argument("--benchmark", type=Path, help="Write WAV and timing JSON instead of running worker protocol")
    parser.add_argument("--text", default="今天忙了一整天，你是不是也有点累了？")
    args = parser.parse_args()
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        parser.error("Invalid thread count")
    if args.benchmark:
        import soundfile as sf
        model, load_seconds = load_model(args)
        pcm, rate, elapsed = generate(model, args.text, args.speaker)
        args.benchmark.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(args.benchmark), pcm, rate, subtype="PCM_16")
        result = dict(model=str(args.model), speaker=args.speaker, precision=args.precision,
                      threads=args.threads, text=args.text, load_seconds=load_seconds,
                      synthesis_seconds=elapsed, audio_seconds=len(pcm) / rate,
                      rtf=elapsed / (len(pcm) / rate), sample_rate=rate,
                      peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        args.benchmark.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return

    if sys.platform == "linux":
        # Stop the model process even when the desktop app closes during inference.
        import ctypes
        import signal
        parent = os.getppid()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot set parent-death signal")
        if parent == 1 or os.getppid() != parent:
            return

    wire = sys.stdout.buffer
    def emit(header, pcm=None):
        wire.write((json.dumps(header, ensure_ascii=False) + "\n").encode())
        if pcm is not None:
            wire.write(pcm.tobytes())
        wire.flush()

    # Some optional dependency notices are printed to stdout, even on import.
    with contextlib.redirect_stdout(sys.stderr):
        model, load_seconds = load_model(args)
        emit({"ready": True, "load_seconds": load_seconds})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                pcm, rate, elapsed = generate(model, request["text"], args.speaker)
                emit({"samples": len(pcm), "sample_rate": rate, "synthesis_seconds": elapsed}, pcm)
            except Exception as error:
                emit({"error": str(error)})


if __name__ == "__main__":
    main()
