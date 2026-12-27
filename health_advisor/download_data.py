"""Download the datasets and the embedding model (about 180 MB, resumable).

Usage: python -m health_advisor.download_data
Uses only the standard library, so it can run before the packages are installed.
"""

import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from .paths import DATA

AGENT = {"User-Agent": "health-advisor-downloader"}
HF = "https://huggingface.co"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=30) as r:
        return json.load(r)


def fetch(name, url, size=None, tries=20):
    """Download url to DATA/name, continuing a partial file if there is one."""
    target = DATA / name
    if target.exists() and (size is None or target.stat().st_size == size):
        return f"{name}: already downloaded"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    error = None
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if size and have > size:
            part.unlink()
            have = 0
        if not size or have < size:
            headers = dict(AGENT, **({"Range": f"bytes={have}-"} if have else {}))
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as r:
                    with open(part, "ab" if r.status == 206 else "wb") as out:
                        while chunk := r.read(1 << 16):
                            out.write(chunk)
            except (OSError, urllib.error.URLError) as e:
                error = e
                time.sleep(min(2 ** attempt, 20))
                continue
        got = part.stat().st_size
        if size and got != size:
            error = f"got {got} of {size} bytes"
            continue
        if name.endswith(".zip") and not zipfile.is_zipfile(part):
            error = "not a valid zip"
            part.unlink()
            continue
        part.replace(target)
        return f"{name}: {got / 1e6:.1f} MB"
    raise RuntimeError(f"{name} failed: {error}")


def jobs():
    ddx = {f["name"]: f for f in get_json("https://api.figshare.com/v2/articles/22687585")["files"]}
    for name in ("release_evidences.json", "release_conditions.json",
                 "release_validate_patients.zip", "release_test_patients.zip"):
        yield f"ddxplus/{name}", ddx[name]["download_url"], ddx[name]["size"]

    for repo, folder, wanted in (
        ("datasets/gretelai/symptom_to_diagnosis", "symptoms", ("train.jsonl", "test.jsonl")),
        ("models/Xenova/multilingual-e5-small", "e5", ("tokenizer.json", "onnx/model_quantized.onnx")),
    ):
        sizes = {f["rfilename"]: f["size"] for f in get_json(f"{HF}/api/{repo}?blobs=true")["siblings"]}
        page = repo.removeprefix("models/")
        for name in wanted:
            yield f"{folder}/{name.split('/')[-1]}", f"{HF}/{page}/resolve/main/{name}", sizes[name]

    # Question texts for MedQuAD's judged answers; used only to measure search quality.
    yield ("liveqa.xml", "https://raw.githubusercontent.com/abachaa/LiveQA_MedicalTask_TREC2017/master/"
           "TestDataset/TREC-2017-LiveQA-Medical-Test-Questions-w-summaries.xml", None)
    yield "medquad.zip", "https://codeload.github.com/abachaa/MedQuAD/zip/refs/heads/master", None


def main():
    failed = False
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(fetch, *job) for job in jobs()]
        for future in futures:
            try:
                print(future.result(), flush=True)
            except RuntimeError as e:
                failed = True
                print(e, flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
