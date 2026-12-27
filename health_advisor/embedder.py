"""Multilingual sentence embeddings (multilingual-e5-small, int8) on the CPU."""

import os
import sys
from functools import lru_cache

import numpy as np

from .paths import DATA, HOSTED

MAX_TOKENS = 128


@lru_cache(1)
def _load():
    if sys.platform == "win32":
        # onnxruntime needs the Visual C++ runtime, which not every PC has. The
        # msvc-runtime package puts a copy in the environment's own folder.
        os.add_dll_directory(sys.prefix)
    import onnxruntime as ort
    from tokenizers import Padding, Tokenizer, Truncation

    if HOSTED:
        from .hosted_model import load

        words, model = load()
        tokenizer = Tokenizer.from_str(words.decode("utf-8"))
    else:
        model = str(DATA / "e5" / "model_quantized.onnx")
        tokenizer = Tokenizer.from_file(str(DATA / "e5" / "tokenizer.json"))
    tokenizer.truncation = Truncation(max_length=MAX_TOKENS)
    tokenizer.padding = Padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model, options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer.compile(), session, {i.name for i in session.get_inputs()}


def embed(texts, kind="query", batch=32):
    """Unit-length vectors, one row per text. kind is 'query' or 'passage' (E5 prefixes)."""
    tokenizer, session, names = _load()
    texts = [f"{kind}: {t}" for t in texts]
    # Similar lengths together, so little time is spent on padding.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        encoded = tokenizer.encode_batch([texts[i] for i in idx])
        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {k: v for k, v in feeds.items() if k in names})[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(1) / weights.sum(1)
        out[idx] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
    return out
