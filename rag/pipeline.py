"""Glue code: ties load -> chunk -> embed/store (ingest) and
retrieve -> (re-rank) -> prompt -> generate (ask) into one object the UI can call.

Answering is split in two so the UI can stream:
    retrieval = pipe.retrieve(question, history, ...)     # search, gate, re-rank
    text      = pipe.answer_text(retrieval, history)      # or pipe.answer_stream(...)
pipe.ask(...) does both in one call (used by evaluate.py and tests).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

from . import fulldoc
from .chunking import chunk_pages
from .extractive import best_per_passage, best_sentences, format_answer
from .generator import Generator
from .loader import Page, load_bytes
from .logger import QueryLogger
from .reranker import Reranker
from .vectorstore import Hit, VectorStore
from .web import load_url

NOT_FOUND = "I couldn't find that in the uploaded documents."
EMPTY_INDEX = "Add a document, website or video first."


@dataclass
class Retrieval:
    query: str  # the standalone question that was actually searched
    hits: list[Hit] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)  # what the UI shows under an answer
    message: str = ""  # set when there is nothing to answer from
    mode: str = "hybrid"
    reranked: bool = False


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)
    used_llm: bool = False
    standalone_question: str = ""


class RAGPipeline:
    def __init__(
        self,
        index_dir: str = "index",
        collection: str = "default",
        chunk_size: int = 800,
        overlap: int = 150,
        strategy: str = "fixed",
        min_score: float = 0.25,
        min_coverage: float = 0.6,
        embedder=None,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
        log_path: str | None = None,
    ):
        self.collection = collection
        self.store = VectorStore(index_dir, embedder=embedder)
        self.generator = generator or Generator()
        self.reranker = reranker or Reranker()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy = strategy
        self.min_score = min_score  # minimum cosine similarity for a chunk to count as relevant
        self.min_coverage = min_coverage  # ...or the share of question words it must contain
        self.logger = QueryLogger(
            log_path if log_path is not None else os.getenv("QUERY_LOG", "logs/queries.jsonl")
        )
        # Whole-document text, kept so the model can read documents in full ("deep read").
        self.pages: dict[str, list[Page]] = {}
        self.notes: dict[str, str] = {}  # cached condensed notes for very long documents
        self._load_pages()

    # ---- keeping the full text (for deep read) --------------------------------
    @property
    def _pages_file(self) -> Path:
        return self.store.dir / "pages.json"

    def _load_pages(self) -> None:
        try:
            raw = json.loads(self._pages_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        known = set(self.store.sources())
        self.pages = {
            src: [Page(**p) for p in plist] for src, plist in raw.get("pages", {}).items() if src in known
        }
        self.notes = {k: v for k, v in raw.get("notes", {}).items() if k in self.pages}

    def _save_pages(self) -> None:
        try:
            self.store.dir.mkdir(parents=True, exist_ok=True)
            data = {
                "pages": {s: [asdict(p) for p in pl] for s, pl in self.pages.items()},
                "notes": self.notes,
            }
            self._pages_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # deep read is an extra; never break indexing because of it

    def remove_source(self, source: str) -> None:
        self.store.remove_source(source)
        self.pages.pop(source, None)
        self.notes.pop(source, None)
        self._save_pages()

    def pages_for(self, sources: list[str] | None = None) -> list[Page]:
        """Pages of the chosen sources (all if None), in a stable order."""
        names = [s for s in self.pages if sources is None or s in sources]
        return [p for s in names for p in self.pages[s]]

    # ---- indexing -----------------------------------------------------------
    def _index_pages(self, source: str, pages) -> int:
        pages = fulldoc.clean_pages(pages)  # drop PDF junk glyphs and dot leaders
        chunks = chunk_pages(pages, self.chunk_size, self.overlap, self.strategy)
        if not chunks:
            raise ValueError(
                f"No text could be extracted from '{source}'. If it is a scanned PDF or an image, "
                "install OCR first: pip install -r requirements-ocr.txt"
            )
        self.store.remove_source(source)  # re-adding the same source replaces it
        self.store.add(chunks)
        self.pages[source] = pages
        self.notes.pop(source, None)
        self._save_pages()
        return len(chunks)

    def ingest(self, name: str, data: bytes) -> int:
        """Index one uploaded file. Returns the number of chunks."""
        return self._index_pages(name, load_bytes(name, data))

    def ingest_url(self, url: str) -> tuple[str, int]:
        """Index a web page or YouTube transcript. Returns (source name, chunks)."""
        pages = load_url(url)
        return pages[0].source, self._index_pages(pages[0].source, pages)

    # ---- retrieving ---------------------------------------------------------
    def retrieve(
        self,
        question: str,
        history: list[dict] | None = None,
        k: int = 4,
        min_score: float | None = None,
        mode: str = "hybrid",
        rerank: bool = False,
        only: list[str] | None = None,
    ) -> Retrieval:
        history = history or []
        threshold = self.min_score if min_score is None else min_score

        if len(self.store) == 0:
            return Retrieval(question, message=EMPTY_INDEX, mode=mode)

        query = self.generator.rewrite_question(question, history)
        pool = max(k * 3, 12) if rerank else k
        if only is not None:
            pool = max(pool, k * 8, 40)  # search wider, then keep only the chosen sources
        hits = self.store.search(query, pool, mode)
        if only is not None:
            hits = [h for h in hits if h.chunk.source in only]

        # Relevance gate: keep a chunk only if it matches in meaning OR contains most of the
        # question's words. If nothing passes, the language model is never called.
        hits = [h for h in hits if h.dense >= threshold or h.coverage >= self.min_coverage]

        reranked = False
        if rerank and hits:
            for hit, score in zip(hits, self.reranker.score(query, [h.chunk.text for h in hits])):
                hit.rerank = score
            hits.sort(key=lambda h: h.rerank, reverse=True)
            reranked = True
        hits = hits[:k]

        if not hits:
            return Retrieval(query, message=NOT_FOUND, mode=mode)

        highlights = best_per_passage(
            self.store.embed, query, [(i, h.chunk.text) for i, h in enumerate(hits, start=1)]
        )
        sources = [
            {
                "n": i,
                "source": h.chunk.source,
                "page": h.chunk.page,
                "unit": h.chunk.unit,
                "score": round(h.dense, 3),
                "coverage": round(h.coverage, 2),
                "rerank": None if h.rerank is None else round(h.rerank, 2),
                "text": h.chunk.text,
                "highlight": highlights.get(i, ""),
            }
            for i, h in enumerate(hits, start=1)
        ]
        return Retrieval(query, hits, sources, "", mode, reranked)

    # ---- answering ----------------------------------------------------------
    def extractive_answer(self, retrieval: Retrieval) -> str:
        """Free mode: the best-matching sentences, quoted with citation numbers."""
        picked = best_sentences(
            self.store.embed, retrieval.query, [(s["n"], s["text"]) for s in retrieval.sources]
        )
        return format_answer(picked) or (
            "I found related passages but no single sentence answers this clearly. "
            "See the Sources below."
        )

    def answer_text(self, retrieval: Retrieval, history: list[dict] | None = None) -> tuple[str, bool]:
        """Complete answer as one string. Returns (text, used_language_model)."""
        if retrieval.message:
            return retrieval.message, False
        if not self.generator.enabled:
            return self.extractive_answer(retrieval), False
        try:
            text = self.generator.answer(retrieval.query, [h.chunk for h in retrieval.hits], history or [])
            return text, True
        except Exception as exc:  # network / auth / rate-limit / model problems
            return f"The language model call failed: {exc}", False

    def answer_stream(self, retrieval: Retrieval, history: list[dict] | None = None) -> Iterator[str]:
        """Yield the answer piece by piece. Only call when generator.enabled is True."""
        yield from self.generator.answer_stream(
            retrieval.query, [h.chunk for h in retrieval.hits], history or []
        )

    def ask(
        self,
        question: str,
        history: list[dict] | None = None,
        k: int = 4,
        min_score: float | None = None,
        mode: str = "hybrid",
        rerank: bool = False,
    ) -> Answer:
        start = time.time()
        retrieval = self.retrieve(question, history, k, min_score, mode, rerank)
        text, used_llm = self.answer_text(retrieval, history)
        self.log_query(question, retrieval, text, used_llm, time.time() - start)
        return Answer(text, retrieval.sources, used_llm, retrieval.query)

    # ---- deep read: the model reads the whole document ------------------------
    def deep_plan(self, sources: list[str] | None = None) -> str:
        """How questions about these sources will be answered.

        'full'  - the model reads the complete text (best quality)
        'notes' - the documents are long, so the model reads condensed notes (Claude only)
        'rag'   - no model, or the documents are too long for it: normal search is used
        """
        return fulldoc.strategy(self.generator.provider, self.pages_for(sources))

    def _notes_text(self, sources: list[str] | None) -> str:
        parts = []
        for src in [s for s in self.pages if sources is None or s in sources]:
            if src not in self.notes:
                self.notes[src] = fulldoc.make_notes(self.generator, self.pages[src])
                self._save_pages()
            parts.append(f'<document source="{src}">\n{self.notes[src]}\n</document>')
        return "\n".join(parts)

    def _deep_inputs(self, sources: list[str] | None):
        pages = self.pages_for(sources)
        plan = fulldoc.strategy(self.generator.provider, pages)
        notes = self._notes_text(sources) if plan == "notes" else None
        return pages, notes

    def brief(self, sources: list[str] | None = None) -> str:
        """Summary, key points and suggested questions, shown right after adding a source."""
        pages, notes = self._deep_inputs(sources)
        return fulldoc.brief(self.generator, pages, notes)

    def deep_stream(
        self, question: str, history: list[dict] | None = None, sources: list[str] | None = None
    ) -> Iterator[str]:
        """Stream an answer written after reading the chosen documents in full."""
        start = time.time()
        pages, notes = self._deep_inputs(sources)
        plan = fulldoc.strategy(self.generator.provider, pages)
        chars = 0
        for piece in fulldoc.answer_stream(self.generator, question, pages, history, notes):
            chars += len(piece)
            yield piece
        self.logger.log(
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "collection": self.collection,
                "question": question,
                "standalone_query": question,
                "mode": f"deep-{plan}",
                "reranked": False,
                "used_llm": True,
                "not_found": False,
                "n_sources": len({p.source for p in pages}),
                "top_dense": None,
                "top_coverage": None,
                "answer_chars": chars,
                "latency_s": round(time.time() - start, 2),
                "sources": sorted({p.source for p in pages}),
            }
        )

    def overview_preview(self, sources: list[str] | None = None) -> str:
        """Free mode, broad question: how the document opens (no model can summarise it)."""
        return fulldoc.lead_preview(self.pages_for(sources))

    # ---- logging ------------------------------------------------------------
    def log_query(self, question: str, retrieval: Retrieval, answer: str, used_llm: bool, seconds: float) -> None:
        if retrieval.message == EMPTY_INDEX:
            return  # nothing was searched, so there is nothing useful to record
        top_dense = max((h.dense for h in retrieval.hits), default=None)
        top_coverage = max((h.coverage for h in retrieval.hits), default=None)
        self.logger.log(
            {
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "collection": self.collection,
                "question": question,
                "standalone_query": retrieval.query,
                "mode": retrieval.mode,
                "reranked": retrieval.reranked,
                "used_llm": used_llm,
                "not_found": retrieval.message == NOT_FOUND,
                "n_sources": len(retrieval.sources),
                "top_dense": None if top_dense is None else round(top_dense, 3),
                "top_coverage": None if top_coverage is None else round(top_coverage, 2),
                "answer_chars": len(answer),
                "latency_s": round(seconds, 2),
                "sources": [f"{s['source']}:{s['page']}" for s in retrieval.sources],
            }
        )
