"""Keyword search with BM25 (written from scratch, no extra dependency).

Why keep keyword search when we have embeddings? Embeddings capture *meaning*
but can miss exact strings such as acronyms, names, error codes or numbers.
BM25 scores chunks by how many of the query words they contain, weighting rare
words more heavily. Combining both ("hybrid search") beats either alone.

BM25 score of a chunk for a query = sum over query words w of
    idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to "
    "was were what when where which who why will with do does did can could should would "
    "about into than then there these those i you we they he she not no".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """Very light plural handling so 'chunks' matches 'chunk'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_sets = [set(t) for t in self.doc_tokens]
        self.n = len(docs)
        self.lengths = np.array([len(t) for t in self.doc_tokens], dtype=float)
        self.avg_len = float(self.lengths.mean()) if self.n else 0.0

        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tokens in enumerate(self.doc_tokens):
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((i, tf))
        self.idf = {
            term: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        avg = self.avg_len or 1.0
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, ()):
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg)
                out[i] += self.idf[term] * tf * (self.k1 + 1) / denom
        return out

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Top-k (chunk index, score), best first; chunks with no matching word are skipped."""
        s = self.scores(query)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]

    def coverage(self, query: str, index: int) -> float:
        """Share of the query's (non-stop) words that appear in chunk `index`."""
        words = set(tokenize(query))
        if not words:
            return 0.0
        return len(words & self.doc_sets[index]) / len(words)
