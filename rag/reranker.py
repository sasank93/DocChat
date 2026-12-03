"""Optional re-ranking with a cross-encoder.

Search compares the question and each chunk *separately* (two vectors, one
similarity number). A cross-encoder reads the question and a chunk *together*,
which is slower but much better at judging whether the chunk really answers it.
Typical recipe: retrieve ~12 candidates cheaply, re-rank them, keep the best 4.
"""

from __future__ import annotations

import os
from functools import lru_cache

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # ~90 MB, runs on CPU


@lru_cache(maxsize=1)
def _load(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


class Reranker:
    def __init__(self, model_name: str | None = None, scorer=None):
        """`scorer(query, texts) -> scores` can replace the real model (used by tests)."""
        self.model_name = model_name or os.getenv("RERANK_MODEL", DEFAULT_RERANKER)
        self._scorer = scorer

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._scorer is not None:
            return [float(s) for s in self._scorer(query, texts)]
        model = _load(self.model_name)
        return [float(s) for s in model.predict([(query, t) for t in texts])]
