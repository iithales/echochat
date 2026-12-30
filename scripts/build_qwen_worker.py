"""Build the pinned local Qwen worker with a configurable CPU thread budget."""
from pathlib import Path
import argparse
import hashlib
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKER_DIR / "echochat-qwen-worker",
                        help="Build a candidate here without replacing the active worker")
    args = parser.parse_args()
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
                              + Path(__file__).read_bytes()).hexdigest()[:12]
    build = SOURCE / f"build-echochat-{revision}"
    subprocess.run(["cmake", "-S", str(SOURCE), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                    "-DGGML_NATIVE=ON", "-DGGML_BLAS=OFF", "-DGGML_OPENMP=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--target", "qwen-core", "yyjson", "-j", "2"], check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".next")
    subprocess.run(["g++", "-O3", "-std=c++17", "-DQWEN_STATIC", str(ROOT / "scripts/qwen_gguf_worker.cpp"),
                    "-I" + str(SOURCE / "src"), "-I" + str(SOURCE / "vendor/yyjson"), "-L" + str(build),
                    "-Wl,-rpath," + str(build), "-lqwen-core", "-lyyjson", "-lggml", "-lggml-cpu",
                    "-lggml-base", "-pthread", "-o", str(temporary)], check=True)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
