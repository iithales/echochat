"""Install the local Silero VAD model used for hands-free voice calls."""
import os
from pathlib import Path
import shutil
import urllib.request

VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
target = Path(os.environ.get("ECHOCHAT_VAD_MODEL", str(Path.home() / "models/silero_vad.onnx")))

if target.is_file():
    print(f"Already installed: {target}")
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    try:
        with urllib.request.urlopen(VAD_URL, timeout=30) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded model is unexpectedly small")
        temporary.replace(target)
        print(f"Installed: {target}")
    finally:
        temporary.unlink(missing_ok=True)
