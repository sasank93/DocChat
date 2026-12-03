"""Step 2 - CHUNK: split pages into pieces that are searched one at a time.

Why chunk? Embedding a whole book into one vector blurs everything together.
Small chunks give precise matches.

Two strategies (compare them with evaluate.py):
  fixed     : ~chunk_size characters, cut at sentence ends, with overlap so an
              answer sitting on a boundary is not cut in half.
  paragraph : keep paragraphs and headings together, packing whole paragraphs
              up to chunk_size. Splits follow the document's own structure, and a
              heading always stays with the paragraph below it. Works best on
              TXT / MD / DOCX / web pages, which keep blank lines between paragraphs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Page

STRATEGIES = ("fixed", "paragraph")


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: str
    unit: str = "page"  # "page" for documents, "min" for video transcripts


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into ~chunk_size character pieces, preferring sentence ends."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start, n = 0, len(text)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = text[start:end]
            # Prefer to cut at the end of a sentence in the second half of the window.
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < chunk_size * 0.5:
                cut = window.rfind(" ")  # otherwise cut at a word boundary
            if cut > 0:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break

        # Next chunk starts `overlap` characters back, snapped to a word start.
        start = max(end - overlap, start + 1)
        if start > 0 and text[start - 1] != " ":
            space = text.find(" ", start)
            if space != -1 and space < end:
                start = space + 1
    return chunks


_BLOCK_SPLIT = re.compile(r"\n\s*\n|\n(?=#{1,6}\s)")


def _is_heading(block: str) -> bool:
    b = block.strip()
    if b.startswith("#"):
        return True
    return (
        len(b) <= 80
        and len(b.split()) <= 10
        and not b.endswith((".", "!", "?", ",", ";", ":"))
        and "." not in b
    )


def chunk_paragraphs(text: str, chunk_size: int = 800) -> list[str]:
    """Pack whole paragraphs into chunks of at most ~chunk_size characters."""
    blocks = [re.sub(r"\s+", " ", b).strip() for b in _BLOCK_SPLIT.split(text.replace("\r\n", "\n"))]
    pieces: list[str] = []
    for block in blocks:
        if not block:
            continue
        if len(block) > chunk_size:  # one huge paragraph: fall back to fixed splitting
            pieces.extend(chunk_text(block, chunk_size, min(150, chunk_size // 5)))
        else:
            pieces.append(block)

    chunks: list[str] = []
    current, last_is_heading = "", False
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > chunk_size:
            if last_is_heading:
                # Never strand a heading at the end of a chunk: move it to the next one.
                head, sep, tail = current.rpartition("\n\n")
                if sep:
                    chunks.append(head)
                    current = tail
                # else: the chunk is just a heading, so keep it and attach the paragraph
            else:
                chunks.append(current)
                current = ""
        current = current + "\n\n" + piece if current else piece
        last_is_heading = _is_heading(piece)
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(
    pages: list[Page], chunk_size: int = 800, overlap: int = 150, strategy: str = "fixed"
) -> list[Chunk]:
    """Chunk each page separately so every chunk keeps its page number."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    out: list[Chunk] = []
    for page in pages:
        if strategy == "paragraph":
            pieces = chunk_paragraphs(page.text, chunk_size)
        else:
            pieces = chunk_text(page.text, chunk_size, overlap)
        for i, piece in enumerate(pieces):
            out.append(Chunk(piece, page.source, page.page, f"{page.source}-p{page.page}-{i}", page.unit))
    return out
