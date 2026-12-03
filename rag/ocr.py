"""Optional OCR so scanned PDFs and images (png / jpg) can be searched.

Uses two pip-only packages (no Tesseract or Poppler install needed):
    pypdfium2          renders PDF pages to images
    rapidocr-onnxruntime  reads the text in an image
Install with:  pip install -r requirements-ocr.txt
Everything here is imported lazily, so the rest of the app works without them.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO

INSTALL_HINT = "OCR is not installed. Run: pip install -r requirements-ocr.txt"


def available() -> bool:
    try:
        import pypdfium2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _read(image_bgr) -> str:
    result, _ = _engine()(image_bgr)
    if not result:
        return ""
    return "\n".join(item[1] for item in result)  # each item: [box, text, confidence]


def _to_bgr(pil_image):
    import numpy as np

    return np.array(pil_image.convert("RGB"))[:, :, ::-1].copy()


def ocr_image_bytes(data: bytes) -> str:
    from PIL import Image

    return _read(_to_bgr(Image.open(BytesIO(data))))


def ocr_pdf_pages(data: bytes, indices: list[int], scale: float = 2.0) -> dict[int, str]:
    """OCR the given 0-based page numbers of a PDF; returns {page_index: text}."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    out: dict[int, str] = {}
    try:
        for i in indices:
            image = pdf[i].render(scale=scale).to_pil()
            out[i] = _read(_to_bgr(image))
    finally:
        pdf.close()
    return out
