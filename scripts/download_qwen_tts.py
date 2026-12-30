"""Download official weights from ModelScope and verify every file's SHA-256."""
import hashlib
import json
from pathlib import Path
import urllib.request

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEST = Path.home() / "models" / MODEL.split("/")[-1]


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    url = f"https://modelscope.cn/api/v1/models/{MODEL}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(url, timeout=60) as response:
        manifest = json.load(response)
    files = [f for f in manifest["Data"]["Files"] if f.get("Sha256")]
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {sum(f['Size'] for f in files) / 1e9:.2f} GB to {DEST}", flush=True)
    for entry in files:
        path = DEST / entry["Path"]
        if not path.resolve().is_relative_to(DEST.resolve()):
            raise ValueError("Invalid model file path")
        if path.is_file() and digest(path) == entry["Sha256"]:
            print(f"Verified {entry['Path']}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        offset = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(
            f"https://modelscope.cn/models/{MODEL}/resolve/master/{entry['Path']}",
            headers={"Range": f"bytes={offset}-"} if offset else {},
        )
        if offset < entry["Size"]:
            with urllib.request.urlopen(request, timeout=120) as response:
                mode = "ab" if offset and response.status == 206 else "wb"
                if mode == "wb":
                    offset = 0
                with part.open(mode) as target:
                    last_report = offset
                    while block := response.read(8 * 1024 * 1024):
                        target.write(block)
                        offset += len(block)
                        if offset - last_report >= 128 * 1024 * 1024:
                            print(f"{entry['Path']}: {offset / 1e6:.0f}/{entry['Size'] / 1e6:.0f} MB", flush=True)
                            last_report = offset
        if part.stat().st_size != entry["Size"] or digest(part) != entry["Sha256"]:
            raise RuntimeError(f"Integrity check failed: {part}; remove this .part file before retrying")
        part.replace(path)
        print(f"Verified {entry['Path']}", flush=True)
    (DEST / "download-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("All model files verified.", flush=True)


if __name__ == "__main__":
    main()
