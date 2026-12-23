"""Steps 3 & 4 - EMBED and STORE, plus hybrid search used at question time.

An embedding model maps text to a vector so that similar meanings land close
together. Vectors are normalised to length 1, so the inner product equals the
cosine similarity (1.0 = same direction, 0 = unrelated).

Search modes
  semantic : nearest vectors only
  keyword  : BM25 only
  hybrid   : both rankings merged with Reciprocal Rank Fusion (RRF):
             score(chunk) = sum over rankings of 1 / (60 + rank)
             A chunk that is high in either list, or good in both, floats to the top.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests

from .bm25 import BM25
from .chunking import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, free, runs on CPU
RRF_K = 60
MODES = ("hybrid", "semantic", "keyword")


@lru_cache(maxsize=2)
def _load_model(name: str):
    """One shared copy of the embedding model, however many collections are open."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@dataclass
class Hit:
    chunk: Chunk
    dense: float  # cosine similarity between question and chunk
    coverage: float  # share of the question's words found in the chunk
    keyword: float = 0.0  # raw BM25 score
    fused: float = 0.0  # RRF score (hybrid mode)
    rerank: float | None = None  # cross-encoder score, if re-ranking was used


def _embed_gemini(texts: list[str], model: str, dim: int, api_key: str, batch_size: int = 50) -> np.ndarray:
    """Embed texts via Gemini REST API (lightweight alternative to local PyTorch models)."""
    if not api_key:
        raise RuntimeError("EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY to be set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    all_vecs: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        payload = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": t}]},
                    "outputDimensionality": dim,
                }
                for t in batch
            ]
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        all_vecs.extend(item["values"] for item in data["embeddings"])
    arr = np.asarray(all_vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class VectorStore:
    def __init__(self, index_dir: str = "index", model_name: str = DEFAULT_MODEL, embedder=None):
        """`embedder(texts) -> normalised float array` can replace the real model (tests)."""
        self.dir = Path(index_dir)
        self._embedder = embedder
        self._use_gemini = (
            embedder is None
            and model_name == DEFAULT_MODEL
            and os.getenv("EMBEDDING_PROVIDER", "").strip().lower() == "gemini"
        )
        if self._use_gemini:
            self.gemini_embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
            self.gemini_embed_dim = int(os.getenv("GEMINI_EMBED_DIM", "768"))
            self.model_name = f"gemini:{self.gemini_embed_model}:{self.gemini_embed_dim}"
        else:
            self.gemini_embed_model = ""
            self.gemini_embed_dim = 0
            self.model_name = model_name
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.index = None  # FAISS index when faiss is installed, else numpy search is used
        self.bm25: BM25 | None = None
        self._load()

    # ---- embedding ----------------------------------------------------------
    def embed(self, texts: list[str]) -> np.ndarray:
        if self._embedder is not None:
            return np.asarray(self._embedder(texts), dtype="float32")
        if self._use_gemini:
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            return _embed_gemini(texts, self.gemini_embed_model, self.gemini_embed_dim, api_key)
        vecs = _load_model(self.model_name).encode(
            texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False
        )
        return np.asarray(vecs, dtype="float32")

    def _rebuild(self) -> None:
        if self.embeddings is None or not self.chunks:
            self.index, self.bm25 = None, None
            return
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])  # exact inner-product search
            self.index.add(self.embeddings)
        except ImportError:
            self.index = None  # numpy does the same exact search (fine up to ~100k chunks)
        self.bm25 = BM25([c.text for c in self.chunks])

    # ---- adding and removing ------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        new = self.embed([c.text for c in chunks])
        self.embeddings = new if self.embeddings is None else np.vstack([self.embeddings, new])
        self.chunks.extend(chunks)
        self._rebuild()
        self.save()

    def remove_source(self, source: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        if len(keep) == len(self.chunks):
            return
        self.chunks = [self.chunks[i] for i in keep]
        self.embeddings = self.embeddings[keep] if keep else None
        self._rebuild()
        self.save()

    # ---- searching ----------------------------------------------------------
    def dense_search(self, qvec: np.ndarray, n: int) -> list[tuple[int, float]]:
        n = min(n, len(self.chunks))
        if self.index is not None:
            scores, ids = self.index.search(qvec[None, :], n)
            return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        sims = self.embeddings @ qvec
        order = np.argsort(-sims)[:n]
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query: str, k: int = 4, mode: str = "hybrid") -> list[Hit]:
        """Return up to k Hits, best first, using the chosen search mode."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.chunks:
            return []

        qvec = self.embed([query])[0]
        n_candidates = max(k * 4, 20)
        dense = self.dense_search(qvec, n_candidates)
        keyword = self.bm25.search(query, n_candidates)
        kw_scores = dict(keyword)

        fused: dict[int, float] = {}
        if mode == "semantic":
            ranking = [i for i, _ in dense]
        elif mode == "keyword":
            ranking = [i for i, _ in keyword]
        else:
            for results in (dense, keyword):
                for rank, (i, _) in enumerate(results, start=1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
            ranking = sorted(fused, key=fused.get, reverse=True)

        return [
            Hit(
                chunk=self.chunks[i],
                dense=float(self.embeddings[i] @ qvec),
                coverage=self.bm25.coverage(query, i),
                keyword=kw_scores.get(i, 0.0),
                fused=fused.get(i, 0.0),
            )
            for i in ranking[:k]
        ]

    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- persistence --------------------------------------------------------
    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = {"model": self.model_name, "chunks": [c.__dict__ for c in self.chunks]}
        (self.dir / "chunks.json").write_text(json.dumps(meta), encoding="utf-8")
        if self.embeddings is not None:
            np.save(self.dir / "embeddings.npy", self.embeddings)
        elif (self.dir / "embeddings.npy").exists():
            (self.dir / "embeddings.npy").unlink()

    def _load(self) -> None:
        meta_path, emb_path = self.dir / "chunks.json", self.dir / "embeddings.npy"
        if not (meta_path.exists() and emb_path.exists()):
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("model") != self.model_name:
            return  # index was built with a different model, so it can't be reused
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self.embeddings = np.load(emb_path)
        self._rebuild()
