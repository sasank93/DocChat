"""Notes and Pinboard manager: save, search, and export research notes and pinned answers.

Persists collection-specific notes in index/{collection}/notes.json.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Note:
    id: str
    title: str
    content: str
    category: str = "note"  # "note", "pinned_answer", "summary", "key_insight"
    sources: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    pinned: bool = False


class NotesManager:
    """Manages notes, pinned answers, and saved research cards for a collection."""

    def __init__(self, collection_dir: Path | str):
        self.dir = Path(collection_dir)
        self.file = self.dir / "notes.json"
        self._notes: dict[str, Note] = {}
        self._load()

    def _load(self) -> None:
        if not self.file.exists():
            return
        try:
            raw = json.loads(self.file.read_text(encoding="utf-8"))
            self._notes = {item["id"]: Note(**item) for item in raw.get("notes", [])}
        except (OSError, ValueError):
            self._notes = {}

    def _save(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            data = {"notes": [asdict(n) for n in self._notes.values()]}
            self.file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def add_note(
        self,
        title: str,
        content: str,
        category: str = "note",
        sources: list[str] | None = None,
        tags: list[str] | None = None,
        pinned: bool = False,
    ) -> Note:
        note_id = str(uuid.uuid4())[:8]
        note = Note(
            id=note_id,
            title=title.strip() or "Untitled Note",
            content=content.strip(),
            category=category,
            sources=sources or [],
            tags=tags or [],
            pinned=pinned,
        )
        self._notes[note_id] = note
        self._save()
        return note

    def pin_chat_answer(self, question: str, answer: str, sources: list[str] | None = None) -> Note:
        """Convenience method to pin a Q&A exchange directly from chat."""
        title = question[:60] + ("..." if len(question) > 60 else "")
        body = f"**Q:** {question}\n\n**A:**\n{answer}"
        return self.add_note(
            title=title,
            content=body,
            category="pinned_answer",
            sources=sources or [],
            tags=["chat", "pinned"],
            pinned=True,
        )

    def delete_note(self, note_id: str) -> bool:
        if note_id in self._notes:
            del self._notes[note_id]
            self._save()
            return True
        return False

    def toggle_pin(self, note_id: str) -> bool:
        if note_id in self._notes:
            self._notes[note_id].pinned = not self._notes[note_id].pinned
            self._save()
            return self._notes[note_id].pinned
        return False

    def list_notes(self, category_filter: str | None = None) -> list[Note]:
        all_notes = list(self._notes.values())
        if category_filter and category_filter != "all":
            all_notes = [n for n in all_notes if n.category == category_filter]
        # Pinned first, then reverse chronological
        return sorted(all_notes, key=lambda n: (not n.pinned, n.created_at), reverse=False)

    def export_markdown(self) -> str:
        notes = self.list_notes()
        if not notes:
            return "# Research Notes\n\nNo notes recorded yet.\n"

        lines = ["# Research Notes & Pinboard", ""]
        for n in notes:
            pin_badge = " 📌" if n.pinned else ""
            lines.append(f"## {n.title}{pin_badge}")
            lines.append(f"_Created: {n.created_at} | Category: {n.category}_")
            if n.sources:
                lines.append(f"_Sources: {', '.join(n.sources)}_")
            lines.append("")
            lines.append(n.content)
            lines.append("\n---\n")
        return "\n".join(lines)
