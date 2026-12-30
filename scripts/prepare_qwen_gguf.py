"""Prepare the runtime Q8_0 models using disk-backed conversion and atomic writes."""
import functools
import importlib.util
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT / ".local-tts" / "tmp"
TEMP.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TEMP)
import gguf

gguf.GGUFWriter = functools.partial(gguf.GGUFWriter, use_temp_file=True)
spec = importlib.util.spec_from_file_location("qwen_convert", ROOT / ".local-tts/qwentts.cpp/convert.py")
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
source = Path.home() / "models/Qwen3-TTS-12Hz-1.7B-CustomVoice"
dest = Path.home() / "models/Qwen3-TTS-1.7B-CustomVoice-GGUF"
quantizer = ROOT / ".local-tts/qwentts.cpp/build/quantize"
if not quantizer.is_file():
    raise SystemExit(f"Missing quantizer: {quantizer}")
dest.mkdir(parents=True, exist_ok=True)
for name, function, arguments in [
    ("qwen-talker-1.7b-customvoice-F32.gguf", converter.convert_talker_base, (source, "1.7B")),
    ("qwen-tokenizer-12hz-F32.gguf", converter.convert_tokenizer_12hz, (source / "speech_tokenizer",)),
]:
    output = dest / name
    if output.is_file():
        print(f"Already converted: {output}", flush=True)
    else:
        temporary = output.with_suffix(".gguf.part")
        if function(arguments[0], temporary, *arguments[1:]) != 0:
            raise SystemExit(f"Conversion failed: {output}")
        temporary.replace(output)
        print(f"Converted: {output}", flush=True)
    runtime = dest / name.replace("-F32.gguf", "-Q8_0.gguf")
    if runtime.is_file():
        print(f"Already prepared: {runtime}", flush=True)
        continue
    temporary = runtime.with_suffix(".gguf.part")
    subprocess.run([str(quantizer), str(output), str(temporary), "Q8_0"], check=True)
    temporary.replace(runtime)
    print(f"Prepared runtime model: {runtime}", flush=True)
