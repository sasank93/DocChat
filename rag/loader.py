"""Step 1 - LOAD: turn uploaded files into pages of plain text."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from . import ocr

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"} | IMAGE_EXTENSIONS
MIN_TEXT_CHARS = 20  # a PDF page with less text than this is treated as a scan


@dataclass
class Page:
    text: str
    source: str  # file name or URL, shown later as the citation
    page: int  # 1-based page number (minute number for video transcripts)
    unit: str = "page"  # "page" or "min"


def load_bytes(name: str, data: bytes, use_ocr: bool = True) -> list[Page]:
    """Read a file's raw bytes and return its pages."""
    ext = Path(name).suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(data))
        texts = [p.extract_text() or "" for p in reader.pages]
        empty = [i for i, t in enumerate(texts) if len(t.strip()) < MIN_TEXT_CHARS]
        if use_ocr and empty and ocr.available():  # scanned pages: read them with OCR
            for i, text in ocr.ocr_pdf_pages(data, empty).items():
                texts[i] = text
        return [Page(t, name, i + 1) for i, t in enumerate(texts)]

    if ext in {".txt", ".md"}:
        return [Page(data.decode("utf-8", errors="ignore"), name, 1)]

    if ext == ".docx":
        from docx import Document

        doc = Document(BytesIO(data))
        # Blank line between paragraphs so the "paragraph" chunking strategy can use them.
        return [Page("\n\n".join(p.text for p in doc.paragraphs if p.text.strip()), name, 1)]

    if ext in IMAGE_EXTENSIONS:
        if not ocr.available():
            raise ValueError(f"'{name}' is an image. {ocr.INSTALL_HINT}")
        return [Page(ocr.ocr_image_bytes(data), name, 1)]

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def load_path(path: str | Path) -> list[Page]:
    path = Path(path)
    return load_bytes(path.name, path.read_bytes())
