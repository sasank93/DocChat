"""Export a conversation (with its sources) as Markdown."""

from __future__ import annotations

from datetime import datetime


def chat_to_markdown(messages: list[dict], collection: str = "default", when: datetime | None = None) -> str:
    when = when or datetime.now()
    lines = [f"# DocChat conversation ({collection})", f"_Exported {when:%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m["role"] == "user":
            lines += [f"**You:** {m['content']}", ""]
            continue
        lines += [f"**Assistant:** {m['content']}", ""]
        sources = m.get("sources", [])
        for s in sources:
            snippet = (s.get("highlight") or s.get("text", "")).strip().replace("\n", " ")[:240]
            lines.append(f"> [{s['n']}] {s['source']}, {s.get('unit', 'page')} {s['page']}: {snippet}")
        if sources:
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
