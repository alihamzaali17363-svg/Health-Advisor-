"""Gets the language model for the public website, where it is too large for GitHub.

Runs during the Vercel build. If the build did not keep the files, the first visit downloads them again.
"""

import hashlib
import tempfile
import urllib.request
from pathlib import Path

from .paths import DATA

URL = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
FILES = {  # name: (address, size, SHA-256)
    "tokenizer.json": ("tokenizer.json", 17082730,
                       "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    "model_quantized.onnx": ("onnx/model_quantized.onnx", 118308185,
                             "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
}


def complete(folder):
    return all((folder / n).is_file() and (folder / n).stat().st_size == size for n, (_, size, _) in FILES.items())


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (address, _, expected) in FILES.items():
        digest, part = hashlib.sha256(), folder / (name + ".part")
        request = urllib.request.Request(URL + address, headers={"User-Agent": "model-downloader"})
        with urllib.request.urlopen(request, timeout=60) as r, open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            part.unlink()
            raise RuntimeError(f"{name} is not the expected file")
        part.replace(folder / name)


def folder():
    """Where the model is, downloading it if needed."""
    built, spare = DATA / "e5", Path(tempfile.gettempdir()) / "e5"
    if complete(built):
        return built
    if not complete(spare):
        download(spare)
    return spare


def main():
    if not complete(DATA / "e5"):
        download(DATA / "e5")
    print("language model ready")


if __name__ == "__main__":
    main()
