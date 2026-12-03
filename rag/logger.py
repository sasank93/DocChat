"""Query log: one JSON line per question, so you can see where the bot struggles.

Stored locally in logs/queries.jsonl (not uploaded anywhere). The summary lists
questions answered with low retrieval confidence - the best place to look for
missing documents, bad chunking, or a relevance cutoff that is set too high.
"""

from __future__ import annotations

import json
from pathlib import Path

LOW_CONFIDENCE = 0.35  # top cosine score below this = a weak match


class QueryLogger:
    def __init__(self, path: str | None):
        self.path = Path(path) if path else None  # None or "" disables logging

    def log(self, entry: dict) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass  # logging must never break answering

    def read(self, limit: int = 1000, collection: str | None = None) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        entries: list[dict] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if collection is None or entry.get("collection") == collection:
                entries.append(entry)
        return entries[-limit:]


def summarize(entries: list[dict]) -> dict:
    total = len(entries)
    if total == 0:
        return {"total": 0, "not_found": 0, "not_found_rate": 0.0,
                "avg_top_score": 0.0, "avg_latency": 0.0, "low_confidence": []}
    not_found = sum(1 for e in entries if e.get("not_found"))
    scored = [e["top_dense"] for e in entries if e.get("top_dense") is not None]
    return {
        "total": total,
        "not_found": not_found,
        "not_found_rate": not_found / total,
        "avg_top_score": sum(scored) / len(scored) if scored else 0.0,
        "avg_latency": sum(e.get("latency_s", 0.0) for e in entries) / total,
        "low_confidence": [
            e for e in entries
            if not e.get("not_found") and e.get("top_dense") is not None
            and e["top_dense"] < LOW_CONFIDENCE
        ],
    }
