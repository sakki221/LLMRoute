"""Sentence embeddings for prompts, computed once and cached on disk.

Uses fastembed (ONNX, CPU, no PyTorch) with BAAI/bge-small-en-v1.5: a small (33M
parameter, 384-dimension) model that maps text with similar meaning to nearby vectors.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from .data import DEFAULT_CACHE, Bench

MODEL = "BAAI/bge-small-en-v1.5"


def _key(prompts: list[str]) -> str:
    h = hashlib.sha256(f"{MODEL}|256".encode())
    for p in prompts:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\\0")
    return h.hexdigest()[:16]


def embed(
    prompts: list[str],
    batch_size: int = 64,
    max_length: int = 256,
    chunk_dir: Path | None = None,
    chunk: int = 2048,
) -> np.ndarray:
    """Embed prompts. Only the first `max_length` tokens are used: the start of a prompt
    (the instruction and question) says most about what kind of task it is, and long
    inputs are slow on a CPU. With `chunk_dir`, finished chunks are saved so an interrupted
    run picks up where it stopped."""
    # Plain HTTPS downloads from Hugging Face; the Xet transfer protocol needs extra hosts.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from fastembed import TextEmbedding

    model = TextEmbedding(MODEL, cache_dir=str(DEFAULT_CACHE / "fastembed"), max_length=max_length)
    parts = []
    for start in range(0, len(prompts), chunk):
        part_path = chunk_dir / f"part_{start:06d}.npy" if chunk_dir else None
        if part_path and part_path.exists():
            parts.append(np.load(part_path))
            continue
        vecs = np.array(
            list(model.embed(prompts[start : start + chunk], batch_size=batch_size)),
            dtype=np.float32,
        )
        if part_path:
            np.save(part_path, vecs)
        parts.append(vecs)
        print(f"  embedded {min(start + chunk, len(prompts))}/{len(prompts)}", flush=True)
    vecs = np.concatenate(parts)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)
    return vecs


def attach_embeddings(bench: Bench, cache_dir: Path = DEFAULT_CACHE) -> Bench:
    """Fill bench.embeddings, reading the cache if these exact prompts were embedded before."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _key(bench.prompts)
    path = cache_dir / f"embeddings_{key}.npy"
    if path.exists():
        bench.embeddings = np.load(path)
        return bench
    chunk_dir = cache_dir / f"embeddings_{key}_parts"
    chunk_dir.mkdir(exist_ok=True)
    bench.embeddings = embed(bench.prompts, chunk_dir=chunk_dir)
    np.save(path, bench.embeddings)
    for part in chunk_dir.glob("part_*.npy"):
        part.unlink()
    chunk_dir.rmdir()
    return bench
