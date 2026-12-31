"""Build the pinned local Qwen worker with configurable CPU/GPU backend and thread budget."""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
from qwen_cpu_pool import patch_cpu_pool
from qwen_codec_plan import patch_codec_plans

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".local-tts/qwentts.cpp"
WORKER_DIR = SOURCE / "build"
ORIGINAL = """static int backend_cpu_n_threads(void) {
    int n = (int) std::thread::hardware_concurrency() / 2;
    return n > 0 ? n : 1;
}"""
PATCHED = """static int backend_cpu_n_threads(void) {
    // EchoChat: leave CPU capacity for Ollama and the audio callback.
    if (const char *value = std::getenv("ECHOCHAT_TTS_THREADS")) {
        char *end = nullptr;
        long n = std::strtol(value, &end, 10);
        if (end != value && *end == '\\0' && n >= 1 && n <= 64) return (int) n;
    }
    int n = (int) std::thread::hardware_concurrency() / 2;
    return n > 0 ? n : 1;
}"""

BACKEND_CONFIGS = {
    "cpu": ([], []),
    "vulkan": (["-DGGML_VULKAN=ON"], ["-lggml-vulkan"]),
    "cuda": (["-DGGML_CUDA=ON"], ["-lggml-cuda"]),
    "metal": (["-DGGML_METAL=ON"], ["-lggml-metal"]),
    "sycl": (["-DGGML_SYCL=ON"], ["-lggml-sycl"]),
}


def normalize_device(device: str | None) -> str:
    value = (device or "cpu").strip().lower()
    if value not in BACKEND_CONFIGS:
        supported = ", ".join(sorted(BACKEND_CONFIGS))
        raise ValueError(f"Unsupported backend device '{device}'. Choose from: {supported}")
    return value


def cmake_flags_for_device(device: str) -> list[str]:
    normalized = normalize_device(device)
    base = ["-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_BLAS=OFF", "-DGGML_OPENMP=OFF"]
    return base + list(BACKEND_CONFIGS[normalized][0])


def link_flags_for_device(device: str) -> list[str]:
    normalized = normalize_device(device)
    return ["-lqwen-core", "-lyyjson", "-lggml", "-lggml-cpu", *BACKEND_CONFIGS[normalized][1], "-lggml-base", "-pthread"]


def prune_old_builds(source_dir: Path, keep_dir: Path, max_keep: int = 2) -> list[Path]:
    """Remove stale build-echochat-* directories, keeping the active build and newest prior build."""
    candidates = sorted(
        (p for p in source_dir.glob("build-echochat-*") if p.is_dir() and p != keep_dir),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed: list[Path] = []
    for stale in candidates[max(0, max_keep - 1):]:
        shutil.rmtree(stale, ignore_errors=True)
        removed.append(stale)
    return removed


def main():
    default_device = os.environ.get("ECHOCHAT_QWEN_DEVICE", "cpu")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKER_DIR / "echochat-qwen-worker",
                        help="Build a candidate here without replacing the active worker")
    parser.add_argument("--device", default=default_device,
                        help="GGML backend to compile and link (cpu, vulkan, cuda, metal, sycl)")
    args = parser.parse_args()
    device = normalize_device(args.device)
    header = SOURCE / "src/backend.h"
    source = header.read_text()
    if PATCHED not in source:
        if source.count(ORIGINAL) != 1:
            raise SystemExit("Unexpected backend.h; check the pinned upstream revision before patching")
        header.write_text(source.replace(ORIGINAL, PATCHED))
    cpu_source = SOURCE / "ggml/src/ggml-cpu/ggml-cpu.cpp"
    patch_cpu_pool(cpu_source)
    patch_codec_plans(SOURCE / "src")
    # Keep newly linked shared libraries separate from any running worker.
    # Overwriting a mapped .so can crash an active synthesis process.
    revision = hashlib.sha256(header.read_bytes() + cpu_source.read_bytes()
                              + (SOURCE / "src/pipeline-codec.h").read_bytes()
                              + (SOURCE / "src/pipeline-codec.cpp").read_bytes()
                              + b"".join((SOURCE / "src" / name).read_bytes() for name in [
                                  "code-predictor-graph.h", "code-predictor-forward.h",
                                  "talker-decode-graph.h", "talker-forward.h"])
                              + Path(__file__).read_bytes()
                              + device.encode()).hexdigest()[:12]
    build = SOURCE / f"build-echochat-{revision}"
    subprocess.run(["cmake", "-S", str(SOURCE), "-B", str(build), *cmake_flags_for_device(device)], check=True)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--target", "qwen-core", "yyjson", "-j", "2"], check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".next")
    subprocess.run(["g++", "-O3", "-std=c++17", "-DQWEN_STATIC", str(ROOT / "scripts/qwen_gguf_worker.cpp"),
                    "-I" + str(SOURCE / "src"), "-I" + str(SOURCE / "vendor/yyjson"), "-L" + str(build),
                    "-Wl,-rpath," + str(build), *link_flags_for_device(device), "-o", str(temporary)], check=True)
    temporary.replace(args.output)
    prune_old_builds(SOURCE, build)


if __name__ == "__main__":
    main()
