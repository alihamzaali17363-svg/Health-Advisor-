"""Gets the language model for the public website, where it is too large for GitHub.

Each new copy of the site downloads it (135 MB) when it starts. It goes straight into memory, because the
website's disk has no room for it.
"""

import hashlib
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .paths import DATA

URL = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/"
FILES = {  # name: (address, size, SHA-256)
    "tokenizer.json": ("tokenizer.json", 17082730,
                       "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    "model_quantized.onnx": ("onnx/model_quantized.onnx", 118308185,
                             "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
}


def fetch(name, tries=3):
    address, size, expected = FILES[name]
    local = DATA / "e5" / name
    if local.is_file():
        return local.read_bytes()
    for attempt in range(tries):
        try:
            request = urllib.request.Request(URL + address, headers={"User-Agent": "model-downloader"})
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            if len(data) == size and hashlib.sha256(data).hexdigest() == expected:
                return data
            error = RuntimeError(f"{name} is not the expected file")
        except OSError as problem:
            error = problem
        time.sleep(attempt)
    raise error


def load():
    """The tokenizer and the model, as bytes."""
    with ThreadPoolExecutor(2) as pool:
        return tuple(pool.map(fetch, ("tokenizer.json", "model_quantized.onnx")))
