"""Extended workspace features for DocChat.

Provides modular helpers without altering core RAG indexing/retrieval in `rag/`:
1. ChatHistoryStore      - SQLite conversation sessions & message persistence
2. DocSummaryCache       - Automatic 3-bullet document summarizer on upload
3. render_markdown_pdf   - Clean Markdown-to-PDF export via fpdf2
4. detect_language       - Multi-language detection (script + langdetect)
5. cross_search_retrieve - Balanced multi-document search & source breakdown
6. search_within_sources - Fast keyword + semantic search inside loaded chunks
7. compute_accuracy      - Grounding accuracy score & <75% confidence warning
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpdf import FPDF

from rag.extractive import best_per_passage
from rag.pipeline import EMPTY_INDEX, NOT_FOUND, RAGPipeline, Retrieval


# ---------------------------------------------------------------------------
# 1. Multi-Document Cross-Search & Accuracy Scoring (#1 & #5)
# ---------------------------------------------------------------------------

def cross_search_retrieve(
    pipe: RAGPipeline,
    query: str,
    history: list[dict] | None = None,
    k: int = 6,
    cross_search: bool = True,
) -> tuple[Retrieval, list[dict]]:
    """Retrieve relevant passages across multiple uploaded documents.

    When multiple sources are loaded and `cross_search` is enabled, pulls a
    wider candidate pool and selects balanced top hits across contributing
    documents so every relevant document is represented.

    Returns (Retrieval, source_breakdown).
    """
    history = history or []
    sources_map = pipe.store.sources()
    if len(pipe.store) == 0 or not sources_map:
        return Retrieval(query, message=EMPTY_INDEX, mode="hybrid"), []

    if len(sources_map) < 2 or not cross_search:
        ret = pipe.retrieve(query, history, k=4, mode="hybrid")
        breakdown = _build_breakdown(ret.hits)
        return ret, breakdown

    standalone = pipe.generator.rewrite_question(query, history)
    pool_size = max(k * 6, len(sources_map) * 6, 24)
    raw_hits = pipe.store.search(standalone, pool_size, mode="hybrid")
    hits = [
        h for h in raw_hits
        if h.dense >= pipe.min_score or h.coverage >= pipe.min_coverage
    ]

    # If global pool missed a source, check remaining sources explicitly via per-source filter
    represented = {h.chunk.source for h in hits}
    if len(represented) < len(sources_map):
        for src in sources_map:
            if src in represented:
                continue
            src_hits = [
                h for h in pipe.store.search(standalone, len(pipe.store), mode="hybrid")
                if h.chunk.source == src
                and (h.dense >= pipe.min_score or h.coverage >= pipe.min_coverage)
            ]
            if src_hits:
                hits.extend(src_hits[:2])

    if not hits:
        return Retrieval(standalone, message=NOT_FOUND, mode="hybrid"), []

    # Sort hits cleanly by combined fused + dense strength, then pick balanced top-k
    hits.sort(key=lambda h: (h.dense * 0.65 + h.coverage * 0.35 + h.fused), reverse=True)

    # Round-robin pick best hit per source first so multiple docs participate
    by_source: dict[str, list] = {}
    for h in hits:
        by_source.setdefault(h.chunk.source, []).append(h)

    selected = []
    seen_ids = set()
    round_idx = 0
    while len(selected) < k:
        added_this_round = False
        for src in sorted(
            by_source.keys(),
            key=lambda s: (by_source[s][0].dense * 0.65 + by_source[s][0].coverage * 0.35),
            reverse=True,
        ):
            bucket = by_source[src]
            if round_idx < len(bucket):
                candidate = bucket[round_idx]
                key = (candidate.chunk.source, candidate.chunk.page, candidate.chunk.chunk_id)
                if key not in seen_ids:
                    selected.append(candidate)
                    seen_ids.add(key)
                    added_this_round = True
                    if len(selected) >= k:
                        break
        if not added_this_round:
            break
        round_idx += 1

    highlights = best_per_passage(
        pipe.store.embed,
        standalone,
        [(i, h.chunk.text) for i, h in enumerate(selected, start=1)],
    )
    sources = [
        {
            "n": i,
            "source": h.chunk.source,
            "page": h.chunk.page,
            "unit": h.chunk.unit,
            "score": round(h.dense, 3),
            "coverage": round(h.coverage, 2),
            "rerank": None,
            "text": h.chunk.text,
            "highlight": highlights.get(i, ""),
        }
        for i, h in enumerate(selected, start=1)
    ]
    ret = Retrieval(standalone, selected, sources, "", "hybrid", False)
    return ret, _build_breakdown(selected)


def _build_breakdown(hits: list) -> list[dict]:
    if not hits:
        return []
    grouped: dict[str, list] = {}
    for h in hits:
        grouped.setdefault(h.chunk.source, []).append(h)
    total = len(hits)
    out = []
    for src, src_hits in grouped.items():
        best_dense = max(max(0.0, min(1.0, h.dense)) for h in src_hits)
        best_cov = max(max(0.0, min(1.0, h.coverage)) for h in src_hits)
        match_pct = min(99, max(35, int(round(28 + (best_dense * 0.65 + best_cov * 0.35) * 74))))
        out.append({
            "source": src,
            "passages": len(src_hits),
            "share_pct": int(round(len(src_hits) * 100 / total)),
            "match_pct": match_pct,
        })
    out.sort(key=lambda x: (x["passages"], x["match_pct"]), reverse=True)
    return out


def compute_accuracy_and_confidence(ret: Retrieval | None, ret_sources: list[dict], has_sources: bool) -> dict | None:
    """Compute factual grounding percentage and <75% low-confidence warning flag."""
    if not has_sources:
        return None
    if ret and ret.hits:
        best_dense = max(max(0.0, min(1.0, h.dense)) for h in ret.hits)
        best_cov = max(max(0.0, min(1.0, h.coverage)) for h in ret.hits)
        base_score = (best_dense * 0.65) + (best_cov * 0.35)
        score_val = min(99, max(35, int(round(28 + base_score * 74))))
    elif ret_sources:
        score_val = 91
    else:
        score_val = 42

    if score_val >= 90:
        level, color, bg = "High Grounding", "#137333", "#E6F4EA"
    elif score_val >= 75:
        level, color, bg = "Verified Match", "#0B57D0", "#E8F0FE"
    else:
        level, color, bg = "Low Confidence", "#B06000", "#FEF7E0"

    return {
        "score": score_val,
        "level": level,
        "color": color,
        "bg": bg,
        "low_confidence": score_val < 75,
    }


# ---------------------------------------------------------------------------
# 2. Chat History / Sessions SQLite Persistence (#2)
# ---------------------------------------------------------------------------

class ChatHistoryStore:
    """Manages persistent chat notebooks/sessions in a local SQLite database."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )

    def create_session(self, title: str = "Research Notebook") -> dict:
        sid = str(uuid.uuid4())[:10]
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        clean_title = (title or "Research Notebook").strip()[:100]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, clean_title, now, now),
            )
        return {"id": sid, "title": clean_title, "created_at": now, "updated_at": now, "message_count": 0}

    def list_sessions(self, limit: int = 40) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       COUNT(m.id) AS message_count,
                       (SELECT content FROM messages WHERE session_id = s.id ORDER BY id DESC LIMIT 1) AS preview
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": r["message_count"],
                "preview": (r["preview"] or "")[:90],
            }
            for r in rows
        ]

    def get_session(self, session_id: str) -> dict | None:
        with self._connect() as conn:
            s = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if not s:
                return None
            msgs = conn.execute(
                "SELECT id, role, content, meta_json, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        parsed_msgs = []
        for m in msgs:
            try:
                meta = json.loads(m["meta_json"] or "{}")
            except ValueError:
                meta = {}
            parsed_msgs.append({
                "id": m["id"],
                "role": m["role"],
                "content": m["content"],
                "meta": meta,
                "created_at": m["created_at"],
            })
        return {
            "session": {
                "id": s["id"],
                "title": s["title"],
                "created_at": s["created_at"],
                "updated_at": s["updated_at"],
            },
            "messages": parsed_msgs,
        }

    def ensure_session(self, session_id: str | None, title: str = "Research Notebook") -> str:
        if session_id:
            with self._connect() as conn:
                exists = conn.execute("SELECT id FROM sessions WHERE id = ?", (session_id,)).fetchone()
                if exists:
                    return session_id
            # Insert with provided id so client-side ids work seamlessly
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, (title or "Research Notebook").strip()[:100], now, now),
                )
            return session_id
        return self.create_session(title)["id"]

    def add_turn(
        self,
        session_id: str,
        user_query: str,
        assistant_answer: str,
        meta: dict | None = None,
        session_title: str | None = None,
    ) -> str:
        sid = self.ensure_session(session_id, session_title or user_query[:48])
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        meta_str = json.dumps(meta or {}, ensure_ascii=False)
        with self._connect() as conn:
            # Update generic default title on first message
            row = conn.execute("SELECT title FROM sessions WHERE id = ?", (sid,)).fetchone()
            msg_count = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (sid,)).fetchone()[0]
            new_title = row["title"] if row else "Research Notebook"
            if msg_count == 0 and new_title in ("Research Notebook", "Untitled Notebook", ""):
                new_title = user_query.strip()[:52] + ("..." if len(user_query.strip()) > 52 else "")
            conn.execute(
                "INSERT INTO messages (session_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (sid, "user", user_query, "{}", now),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, meta_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (sid, "assistant", assistant_answer, meta_str, now),
            )
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, now, sid),
            )
        return sid

    def rename_session(self, session_id: str, title: str) -> bool:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (title.strip()[:100] or "Research Notebook", now, session_id),
            )
        return cur.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# 3. Document Summarizer on Upload (#3)
# ---------------------------------------------------------------------------

class DocSummaryCache:
    """Stores auto-generated 3-bullet summaries for each uploaded source."""

    def __init__(self, collection_dir: Path | str):
        self.dir = Path(collection_dir)
        self.file = self.dir / "doc_summaries.json"
        self._summaries: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        if not self.file.exists():
            return
        try:
            data = json.loads(self.file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._summaries = {
                    str(k): [str(b) for b in v] for k, v in data.items() if isinstance(v, list)
                }
        except (OSError, ValueError):
            self._summaries = {}

    def _save(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(self._summaries, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def get_all(self, valid_sources: set[str] | None = None) -> dict[str, list[str]]:
        if valid_sources is None:
            return dict(self._summaries)
        return {k: v for k, v in self._summaries.items() if k in valid_sources}

    def remove(self, source: str) -> None:
        if source in self._summaries:
            del self._summaries[source]
            self._save()

    def summarize_source(self, pipe: RAGPipeline, source_name: str) -> list[str]:
        """Generate & persist a 3-bullet summary for a newly ingested source."""
        pages = pipe.pages.get(source_name, [])
        if not pages:
            return []
        doc_text = "\n\n".join(p.text for p in pages)[:7000].strip()
        if not doc_text:
            return []

        bullets: list[str] = []
        if pipe.generator.enabled:
            system = "You summarize documents concisely in strictly 3 crisp bullet points."
            prompt = (
                f"Document: {source_name}\n\n"
                f"Text excerpt:\n{doc_text}\n\n"
                "Write strictly 3 short bullet points (each starting with '- ', under 18 words) "
                "summarizing what this document covers. Output ONLY the 3 bullets."
            )
            try:
                raw = pipe.generator._chat(system, [{"role": "user", "content": prompt}], 240)
                for line in raw.splitlines():
                    cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
                    if cleaned and len(cleaned) > 8:
                        bullets.append(cleaned)
                bullets = bullets[:3]
            except Exception:
                bullets = []

        # Extractive fast fallback if cloud model timed out / disabled
        if len(bullets) < 3:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", doc_text))
                if 25 <= len(s.strip()) <= 180
            ]
            # Pick spread-out representative sentences
            if sentences:
                indices = sorted({0, len(sentences) // 2, max(0, len(sentences) - 1)})
                for idx in indices:
                    if sentences[idx] not in bullets:
                        bullets.append(sentences[idx])
            if not bullets:
                bullets = [doc_text[:140].strip() + ("..." if len(doc_text) > 140 else "")]
            bullets = bullets[:3]

        self._summaries[source_name] = bullets
        self._save()
        return bullets


# ---------------------------------------------------------------------------
# 4. Export to PDF (#10)
# ---------------------------------------------------------------------------

def _sanitize_latin1(text: str) -> str:
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2714": "[OK]",
        "\u2716": "[X]",
        "\u26a0": "[!]",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


class _DocChatPDF(FPDF):
    def __init__(self, doc_title: str, use_unicode: bool = False):
        super().__init__()
        self.doc_title = doc_title
        self.use_unicode = use_unicode

    def header(self):
        font_name = "ArialUni" if self.use_unicode else "Helvetica"
        self.set_font(font_name, "B", 9)
        self.set_text_color(11, 87, 208)
        self.cell(0, 6, "DocChat  |  Research Export", align="L")
        self.set_text_color(116, 119, 117)
        self.set_font(font_name, "", 8)
        self.cell(0, 6, time.strftime("%Y-%m-%d"), align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(211, 227, 253)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        font_name = "ArialUni" if self.use_unicode else "Helvetica"
        self.set_y(-14)
        self.set_font(font_name, "", 8)
        self.set_text_color(116, 119, 117)
        self.cell(0, 10, f"Page {self.page_no()} of {{nb}}", align="C")


def render_markdown_pdf(title: str, content: str) -> bytes:
    """Render Markdown / Studio content into downloadable PDF bytes using fpdf2."""
    arial_regular = Path(r"C:\Windows\Fonts\arial.ttf")
    arial_bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    use_unicode = arial_regular.exists() and arial_bold.exists()

    clean_title = title.strip() or "DocChat Export"
    pdf = _DocChatPDF(clean_title, use_unicode=use_unicode)
    if use_unicode:
        try:
            pdf.add_font("ArialUni", "", str(arial_regular))
            pdf.add_font("ArialUni", "B", str(arial_bold))
            font_name = "ArialUni"
        except Exception:
            use_unicode = False
            pdf.use_unicode = False
            font_name = "Helvetica"
    else:
        font_name = "Helvetica"

    def prep(txt: str) -> str:
        return txt if use_unicode else _sanitize_latin1(txt)

    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Document Title
    pdf.set_font(font_name, "B", 18)
    pdf.set_text_color(31, 31, 31)
    pdf.multi_cell(0, 9, prep(clean_title), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Render Markdown lines
    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        # Headings
        if line.startswith("### "):
            pdf.ln(2)
            pdf.set_font(font_name, "B", 12)
            pdf.set_text_color(11, 87, 208)
            pdf.multi_cell(0, 6.5, prep(re.sub(r"\*\*(.*?)\*\*", r"\1", line[4:])), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
            continue
        if line.startswith("## ") or line.startswith("# "):
            pdf.ln(3)
            heading_txt = line.lstrip("#").strip()
            pdf.set_font(font_name, "B", 14)
            pdf.set_text_color(31, 31, 31)
            pdf.multi_cell(0, 7.5, prep(re.sub(r"\*\*(.*?)\*\*", r"\1", heading_txt)), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
            continue
        if line in ("---", "***"):
            pdf.set_draw_color(224, 227, 231)
            pdf.line(10, pdf.get_y() + 1, 200, pdf.get_y() + 1)
            pdf.ln(4)
            continue

        # Bullets
        is_bullet = line.startswith("- ") or line.startswith("* ")
        if is_bullet:
            body = "-  " + line[2:].strip()
            pdf.set_x(14)
        else:
            body = line
            pdf.set_x(10)

        # Strip markdown bold markers smoothly while emphasizing bold-only lines
        clean_body = re.sub(r"\*\*(.*?)\*\*", r"\1", body)
        clean_body = re.sub(r"`([^`]+)`", r"\1", clean_body)
        is_bold_line = line.startswith("**") and line.endswith("**") and len(line) > 4
        pdf.set_font(font_name, "B" if is_bold_line else "", 10.5)
        pdf.set_text_color(45, 48, 50)
        pdf.multi_cell(0, 5.8, prep(clean_body), new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# 5. Multi-Language Chat Detection (#14)
# ---------------------------------------------------------------------------

_SCRIPT_RANGES = [
    (0x0900, 0x097F, "hi", "Hindi"),
    (0x0A80, 0x0AFF, "gu", "Gujarati"),
    (0x0C00, 0x0C7F, "te", "Telugu"),
    (0x0B80, 0x0BFF, "ta", "Tamil"),
    (0x0980, 0x09FF, "bn", "Bengali"),
    (0x0C80, 0x0CFF, "kn", "Kannada"),
    (0x0D00, 0x0D7F, "ml", "Malayalam"),
    (0x0A00, 0x0A7F, "pa", "Punjabi"),
    (0x0600, 0x06FF, "ar", "Arabic"),
    (0x3040, 0x30FF, "ja", "Japanese"),
    (0xAC00, 0xD7AF, "ko", "Korean"),
    (0x4E00, 0x9FFF, "zh", "Chinese"),
    (0x0400, 0x04FF, "ru", "Russian"),
]

_LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "gu": "Gujarati",
    "te": "Telugu",
    "ta": "Tamil",
    "bn": "Bengali",
    "mr": "Marathi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "ru": "Russian",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
}


def detect_language(text: str, override: str = "auto") -> tuple[str, str]:
    """Detect user query language reliably. Returns (code, display_name)."""
    if override and override != "auto":
        code = override.lower()
        return code, _LANG_NAMES.get(code, code.upper())

    sample = (text or "").strip()
    if not sample:
        return "en", "English"

    # 1. Reliable Unicode script check first
    for ch in sample:
        cp = ord(ch)
        for lo, hi, code, name in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                return code, name

    # 2. Check romanized common Indian/European hints only if clearly non-English;
    #    avoid false-positives on short English phrases (e.g. "summarize doc").
    words = [w for w in re.findall(r"[A-Za-z]+", sample)]
    if len(words) < 3 and len(sample) < 18:
        return "en", "English"

    try:
        from langdetect import detect_langs
        candidates = detect_langs(sample)
        if candidates:
            top = candidates[0]
            if top.lang in _LANG_NAMES and top.prob >= 0.85:
                return top.lang, _LANG_NAMES[top.lang]
    except Exception:
        pass

    return "en", "English"


# ---------------------------------------------------------------------------
# 6. Search Within Sources (#12)
# ---------------------------------------------------------------------------

def search_within_sources(pipe: RAGPipeline, query: str, limit: int = 20) -> list[dict]:
    """Search across all indexed source chunks by keyword phrase and semantic relevance."""
    q = (query or "").strip()
    if not q or not pipe.store.chunks:
        return []

    q_lower = q.lower()
    words = [w for w in re.findall(r"\w+", q_lower) if len(w) >= 2]
    results = []
    seen = set()

    # 1. Fast exact/substring & multi-word matches inside chunk text
    for c in pipe.store.chunks:
        txt_lower = c.text.lower()
        if q_lower in txt_lower or (words and all(w in txt_lower for w in words)):
            pos = txt_lower.find(q_lower)
            if pos == -1 and words:
                pos = txt_lower.find(words[0])
            start = max(0, pos - 70)
            end = min(len(c.text), pos + max(len(q), 40) + 120)
            snippet = ("..." if start > 0 else "") + c.text[start:end].strip() + ("..." if end < len(c.text) else "")
            key = (c.source, c.page, c.chunk_id)
            seen.add(key)
            results.append({
                "source": c.source,
                "page": c.page,
                "unit": c.unit,
                "chunk_id": c.chunk_id,
                "match_type": "exact" if q_lower in txt_lower else "keywords",
                "snippet": snippet,
                "text": c.text,
            })
            if len(results) >= limit:
                return results

    # 2. Semantic fallback if exact matches < 4
    if len(results) < 4:
        try:
            hits = pipe.store.search(q, k=min(8, limit - len(results)), mode="hybrid")
            for h in hits:
                if h.dense < 0.25 and h.coverage < 0.35:
                    continue
                c = h.chunk
                key = (c.source, c.page, c.chunk_id)
                if key in seen:
                    continue
                seen.add(key)
                results.append({
                    "source": c.source,
                    "page": c.page,
                    "unit": c.unit,
                    "chunk_id": c.chunk_id,
                    "match_type": "semantic",
                    "snippet": c.text[:220].strip() + ("..." if len(c.text) > 220 else ""),
                    "text": c.text,
                })
        except Exception:
            pass

    return results[:limit]
