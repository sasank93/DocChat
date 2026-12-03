"""Shared test helpers. The tests use a fake embedder, so they run in seconds with no
model downloads, no API keys and no GPU (and therefore also on GitHub Actions)."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.bm25 import tokenize  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

DIM = 512


def fake_embed(texts):
    """Hashed bag-of-words vectors, L2-normalised: a stand-in for the real embedding model."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for i, text in enumerate(texts):
        for token in tokenize(text):
            out[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return out / norms


@pytest.fixture
def embedder():
    return fake_embed


@pytest.fixture
def make_pipe(tmp_path, monkeypatch):
    """Factory for a pipeline with no language model, a fake embedder and a temp index."""
    monkeypatch.setenv("LLM_PROVIDER", "none")

    def _make(**kwargs):
        kwargs.setdefault("index_dir", str(tmp_path / "idx"))
        kwargs.setdefault("embedder", fake_embed)
        kwargs.setdefault("log_path", str(tmp_path / "log.jsonl"))
        return RAGPipeline(**kwargs)

    return _make


@pytest.fixture
def docs_dir():
    return ROOT / "sample_docs"


@pytest.fixture
def loaded_pipe(make_pipe, docs_dir):
    pipe = make_pipe()
    for f in sorted(docs_dir.glob("*.txt")):
        pipe.ingest(f.name, f.read_bytes())
    return pipe
