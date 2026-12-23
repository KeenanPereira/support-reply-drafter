"""Sentence embeddings on the CPU through ONNX (fastembed), no PyTorch."""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .data import CACHE

MODEL = "BAAI/bge-small-en-v1.5"


class FastEmbedder:
    name = MODEL

    def __init__(self):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(MODEL, threads=max(1, (os.cpu_count() or 4) // 2))

    def embed(self, texts: list[str]) -> np.ndarray:
        # Sorting by length keeps short messages from being padded to the longest one.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        got = np.array(list(self._m.embed([texts[i] for i in order], batch_size=64)), dtype="float32")
        out = np.empty_like(got)
        out[order] = got
        return out


class HashEmbedder:
    """For tests: words hashed into 256 slots. No download, no meaning."""

    name = "hash"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 256), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def cached(embedder, texts: list[str]) -> np.ndarray:
    key = hashlib.sha256((embedder.name + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
    path = CACHE / f"emb-{key}.npy"
    if path.exists():
        return np.load(path)
    v = embedder.embed(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v
