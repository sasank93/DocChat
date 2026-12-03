"""Free answer mode (no language model, no API key) and source highlighting.

Instead of generating text, we pick the sentences from the retrieved chunks
that are most similar to the question (same embedding model used for search)
and show them with their citation numbers. Nothing is invented, because every
word shown comes straight from your documents.

The same idea powers the yellow highlight in the Sources panel: in each chunk,
the sentence closest to your question is the one marked.
"""

from __future__ import annotations

import html
import re

import numpy as np

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


_FILLER = re.compile(
    r"\b(next video|subscribe|like and share|hit the bell|see you (in|soon|next)|"
    r"thanks for watching|thank you for watching|click the link|link in the description)\b",
    re.I,
)


def split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if len(p.strip()) >= 25 and not _FILLER.search(p)]


def best_sentences(embed, query: str, passages: list[tuple[int, str]], n: int = 3,
                   min_score: float = 0.2) -> list[tuple[str, int, float]]:
    """Return up to n (sentence, citation_number, score), best first.

    embed:    function mapping list[str] -> normalised float array (one row per text)
    passages: [(citation_number, chunk_text), ...]
    """
    candidates: list[tuple[str, int]] = []
    seen: set[str] = set()
    for number, text in passages:
        for sentence in split_sentences(text):
            key = sentence.lower()
            if key in seen:  # chunks overlap, so the same sentence can appear twice
                continue
            seen.add(key)
            candidates.append((sentence, number))
    if not candidates:
        return []

    vectors = embed([query] + [s for s, _ in candidates])
    scores = vectors[1:] @ vectors[0]  # cosine similarity (vectors are normalised)
    order = np.argsort(-scores)[:n]
    return [(candidates[i][0], candidates[i][1], float(scores[i])) for i in order
            if scores[i] >= min_score]


def best_per_passage(embed, query: str, passages: list[tuple[int, str]]) -> dict[int, str]:
    """For each passage, the single sentence most similar to the query."""
    candidates = [(n, s) for n, text in passages for s in split_sentences(text)]
    if not candidates:
        return {}
    vectors = embed([query] + [s for _, s in candidates])
    scores = vectors[1:] @ vectors[0]
    best: dict[int, tuple[str, float]] = {}
    for (n, sentence), score in zip(candidates, scores):
        if n not in best or score > best[n][1]:
            best[n] = (sentence, float(score))
    return {n: s for n, (s, _) in best.items()}


def format_answer(picked: list[tuple[str, int, float]]) -> str:
    if not picked:
        return ""
    lines = [f"- {sentence} [{number}]" for sentence, number, _ in picked]
    return "Here is what your documents say about this:\n\n" + "\n".join(lines)


def highlight_html(text: str, sentence: str) -> str:
    """HTML-escaped chunk text with `sentence` wrapped in <mark>. Safe to render as HTML."""
    display = re.sub(r"\s+", " ", text).strip()
    pos = display.find(sentence) if sentence else -1
    if pos < 0:
        return html.escape(display)
    return (
        html.escape(display[:pos])
        + "<mark>" + html.escape(sentence) + "</mark>"
        + html.escape(display[pos + len(sentence):])
    )
