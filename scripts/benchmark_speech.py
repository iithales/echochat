"""Measure native worker PCM arrival times; no audio device or Python packages needed."""
import argparse
import concurrent.futures
import json
import hashlib
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TEXTS = [
    "可以，我们分三步来看。",
    "首先提前准备好语音，让第一句话尽快播放，同时在后台继续生成后面的内容。",
    "接下来保持自然的句子长度，根据实际生成速度调整缓冲，这样长回答也能更加连贯。",
]


def read_frames(pipe, frames):
    pcm_hash = hashlib.sha256()
    try:
        while line := pipe.readline():
            header = json.loads(line)
            count = header.get("samples", 0)
            if count:
                remaining = count * 4
                while remaining:
                    data = pipe.read(remaining)
                    if not data:
                        raise EOFError("Truncated PCM")
                    pcm_hash.update(data)
                    remaining -= len(data)
            if header.get("done"):
                header["pcm_sha256"] = pcm_hash.hexdigest()
                pcm_hash = hashlib.sha256()
            frames.put((time.monotonic(), header))
        raise EOFError("Worker exited")
    except Exception as error:
        frames.put(error)


def receive(frames):
    item = frames.get(timeout=120)
    if isinstance(item, Exception):
        raise item
    stamp, header = item
    if "error" in header:
        raise RuntimeError(header["error"])
    return stamp, header


def chat(threads=None, model="qwen3:1.7b"):
    options = {"num_predict": 256, "num_ctx": 2048}
    if threads is not None:
        options["num_thread"] = threads
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({"model": model, "think": False, "stream": False,
                         "messages": [{"role": "user", "content": "请详细介绍如何改善语音聊天的体验。"}],
                         "options": options}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    if "error" in result:
        raise RuntimeError(result["error"])
    return {key: result.get(key) for key in ("total_duration", "load_duration", "eval_count", "eval_duration")}


def compute_rtf(elapsed: float, duration: float) -> float | None:
    return elapsed / duration if duration > 0 else None


def measure(args, threads):
    env = dict(os.environ)
    if threads:
        env["ECHOCHAT_TTS_THREADS"] = str(threads)
    else:
        env.pop("ECHOCHAT_TTS_THREADS", None)
    log_path = args.output.with_suffix(f".threads-{threads}.log")
    with log_path.open("w") as log:
        worker = subprocess.Popen([str(args.worker.resolve()), str(args.model), "serena"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        frames = queue.Queue()
        threading.Thread(target=read_frames, args=(worker.stdout, frames), daemon=True).start()
        try:
            start = time.monotonic()
            _, ready = receive(frames)
            assert ready.get("ready"), ready
            report = {
                "threads": threads,
                "device": ready.get("device", "CPU"),
                "load_seconds": time.monotonic() - start,
                "segments": [],
            }
            with args.worker.open("rb") as binary:
                report["worker_sha256"] = hashlib.file_digest(binary, "sha256").hexdigest()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                chat_future = pool.submit(chat, args.ollama_threads, args.chat_model) if args.ollama else None
                for repeat in range(args.repeat):
                    for text in (args.text or TEXTS):
                        start = time.monotonic()
                        request_id = len(report["segments"]) + 1
                        worker.stdin.write((json.dumps({"id": request_id, "text": text}, ensure_ascii=False) + "\n").encode())
                        worker.stdin.flush()
                        arrivals = []
                        while True:
                            stamp, frame = receive(frames)
                            if frame.get("done"):
                                elapsed = stamp - start
                                break
                            assert frame.get("sample_rate") == 24000, frame
                            arrivals.append({"at": stamp - start, "seconds": frame["samples"] / 24000})
                        duration = sum(item["seconds"] for item in arrivals)
                        segment = {"text": text, "repeat": repeat, "synthesis_seconds": elapsed,
                                   "audio_seconds": duration, "rtf": compute_rtf(elapsed, duration), "frames": arrivals,
                                   "pcm_sha256": frame["pcm_sha256"]}
                        report["segments"].append(segment)
                        print(json.dumps({key: value for key, value in segment.items() if key != "frames"},
                                         ensure_ascii=False), flush=True)
                if chat_future:
                    report["ollama"] = chat_future.result()
                    report["ollama"]["threads"] = args.ollama_threads
            status = Path(f"/proc/{worker.pid}/status")
            if status.is_file():
                for line in status.read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        report["peak_rss_kib"] = int(line.split()[1])
            return report
        finally:
            worker.kill()
            worker.wait(timeout=10)
            worker.stdin.close()
            worker.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=ROOT / ".local-tts/qwentts.cpp/build/echochat-qwen-worker")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-TTS-1.7B-CustomVoice-GGUF")
    parser.add_argument("--threads", type=int, nargs="+", default=[0])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--ollama", action="store_true")
    parser.add_argument("--ollama-threads", type=int)
    parser.add_argument("--chat-model", default="qwen3:1.7b")
    parser.add_argument("--text", action="append", help="Fixed test text; may be repeated")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    for threads in args.threads:
        reports.append(measure(args, threads))
        args.output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
