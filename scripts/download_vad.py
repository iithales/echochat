"""Install the local Silero VAD model used for hands-free voice calls."""
import os
from pathlib import Path
import urllib.request

target = Path(os.environ.get("ECHOCHAT_VAD_MODEL", str(Path.home() / "models/silero_vad.onnx")))
if target.is_file():
    print(f"Already installed: {target}")
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".download")
    try:
        urllib.request.urlretrieve(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
            temporary,
        )
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded model is unexpectedly small")
        temporary.replace(target)
        print(f"Installed: {target}")
    finally:
        temporary.unlink(missing_ok=True)
