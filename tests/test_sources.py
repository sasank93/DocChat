import io
import sys
import types

import pytest

from rag import loader, ocr, web
from rag.export import chat_to_markdown
from rag.library import (create, delete, list_collections, migrate_legacy, path_for, sanitize)
from rag.logger import QueryLogger, summarize


# ---------------------------------------------------------------- loader / OCR
def test_text_and_markdown_files_load():
    assert loader.load_bytes("n.txt", b"hello world")[0].text == "hello world"
    assert loader.load_bytes("n.md", "# Title".encode())[0].page == 1


def test_unsupported_type_is_rejected():
    with pytest.raises(ValueError) as err:
        loader.load_bytes("x.exe", b"")
    assert "Unsupported" in str(err.value)


def test_images_need_ocr(monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: False)
    with pytest.raises(ValueError) as err:
        loader.load_bytes("scan.png", b"\x89PNG")
    assert "requirements-ocr.txt" in str(err.value)


def test_images_use_ocr_when_available(monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "ocr_image_bytes", lambda data: "text read from image")
    assert loader.load_bytes("scan.jpg", b"x")[0].text == "text read from image"


def test_docx_paragraphs_are_separated_by_blank_lines():
    docx = pytest.importorskip("docx")
    doc = docx.Document()
    doc.add_paragraph("First paragraph.")
    doc.add_paragraph("Second paragraph.")
    buf = io.BytesIO()
    doc.save(buf)
    assert loader.load_bytes("a.docx", buf.getvalue())[0].text == "First paragraph.\n\nSecond paragraph."


def test_scanned_pdf_pages_fall_back_to_ocr(monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    writer.add_blank_page(200, 200)  # a page with no text layer, like a scan
    buf = io.BytesIO()
    writer.write(buf)

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "ocr_pdf_pages", lambda data, idx: {i: "scanned page text via OCR" for i in idx})
    pages = loader.load_bytes("scan.pdf", buf.getvalue())
    assert pages[0].text == "scanned page text via OCR"

    monkeypatch.setattr(ocr, "available", lambda: False)  # without OCR the page stays empty
    assert loader.load_bytes("scan.pdf", buf.getvalue())[0].text.strip() == ""


# ------------------------------------------------------------------ web / YouTube
def test_youtube_id_extraction():
    vid = "dQw4w9WgXcQ"
    for url in (f"https://www.youtube.com/watch?v={vid}", f"https://youtu.be/{vid}?t=5",
                f"https://www.youtube.com/watch?feature=share&v={vid}",
                f"https://www.youtube.com/shorts/{vid}", f"https://www.youtube.com/embed/{vid}"):
        assert web.extract_youtube_id(url) == vid, url
    assert web.extract_youtube_id("https://example.com/watch") is None


def test_private_and_non_http_urls_are_blocked():
    for bad in ("http://127.0.0.1/admin", "http://10.0.0.5/", "http://192.168.1.1/",
                "http://169.254.169.254/latest/meta-data", "http://[::1]/", "ftp://example.com/file"):
        with pytest.raises(ValueError):
            web.assert_public_url(bad)


def test_html_to_text_keeps_content_and_drops_chrome():
    pytest.importorskip("bs4")
    html = """<html><head><title>My Page</title><script>var secret=1;</script></head><body>
      <nav>Home | About | Contact</nav><h1>Main Title</h1>
      <p>This is the first real paragraph of the article.</p>
      <ul><li>First bullet point</li><li>Second bullet point</li></ul>
      <footer>Copyright junk</footer></body></html>"""
    title, text = web.html_to_text(html)
    assert title == "My Page"
    assert "## Main Title" in text and "first real paragraph" in text and "Second bullet point" in text
    assert "secret" not in text and "Home | About" not in text and "Copyright" not in text


def test_load_website_builds_a_page(monkeypatch):
    pytest.importorskip("bs4")
    body = "".join(f"<p>Paragraph {i} with enough words to count as real content.</p>" for i in range(8))
    monkeypatch.setattr(web, "fetch_html", lambda url: (f"<html><body>{body}</body></html>", url))
    pages = web.load_website("https://example.com/articles/rag/")
    assert pages[0].source == "example.com/articles/rag" and "Paragraph 7" in pages[0].text


def test_load_website_rejects_pages_without_text(monkeypatch):
    pytest.importorskip("bs4")
    monkeypatch.setattr(web, "fetch_html", lambda url: ("<html><body><div id='app'></div></body></html>", url))
    with pytest.raises(ValueError) as err:
        web.load_website("https://example.com")
    assert "JavaScript" in str(err.value)


def _fake_transcript_module(monkeypatch, new_api):
    snippets = [(5.0, "hello"), (30.0, "world"), (65.0, "second minute"), (190.0, "third\nminute")]
    mod = types.ModuleType("youtube_transcript_api")

    class Api:
        if new_api:
            def fetch(self, video_id, languages):
                return [types.SimpleNamespace(start=s, text=t) for s, t in snippets]
        else:
            @staticmethod
            def get_transcript(video_id, languages):
                return [{"start": s, "text": t} for s, t in snippets]

    mod.YouTubeTranscriptApi = Api
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", mod)


def test_youtube_transcript_is_grouped_by_minute(monkeypatch):
    for new_api in (True, False):  # supports both library generations
        _fake_transcript_module(monkeypatch, new_api)
        pages = web.load_youtube("dQw4w9WgXcQ")
        assert [(p.page, p.text) for p in pages] == [
            (1, "hello world"), (2, "second minute"), (4, "third minute")]
        assert {p.unit for p in pages} == {"min"} and pages[0].source == "YouTube dQw4w9WgXcQ"


def test_youtube_failure_is_explained(monkeypatch):
    mod = types.ModuleType("youtube_transcript_api")

    class Api:
        def fetch(self, *a, **k):
            raise RuntimeError("blocked")

    mod.YouTubeTranscriptApi = Api
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", mod)
    with pytest.raises(ValueError) as err:
        web.load_youtube("dQw4w9WgXcQ")
    assert "transcript" in str(err.value)


# -------------------------------------------------------------------- collections
def test_sanitize_blocks_path_tricks():
    assert sanitize("My Notes!") == "My_Notes"
    assert sanitize("../../etc/passwd") == "etc_passwd"
    with pytest.raises(ValueError):
        sanitize("!!!")


def test_collection_lifecycle(tmp_path):
    root = str(tmp_path / "index")
    assert list_collections(root) == ["default"]
    assert create("Research Papers", root) == "Research_Papers"
    assert list_collections(root) == ["default", "Research_Papers"]
    delete("Research Papers", root)
    assert list_collections(root) == ["default"]
    assert path_for("a b", root).endswith("a_b")


def test_legacy_index_is_moved_into_default(tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    (root / "chunks.json").write_text("{}")
    (root / "embeddings.npy").write_bytes(b"x")
    assert migrate_legacy(str(root)) is True
    assert (root / "default" / "chunks.json").exists() and not (root / "chunks.json").exists()
    assert migrate_legacy(str(root)) is False  # running twice changes nothing


# ------------------------------------------------------------- export and logging
def test_chat_export_contains_answers_and_sources():
    md = chat_to_markdown(
        [{"role": "user", "content": "What is RAG?"},
         {"role": "assistant", "content": "A method [1].",
          "sources": [{"n": 1, "source": "notes.pdf", "page": 3, "unit": "page", "highlight": "RAG is a method.", "text": "x"}]}],
        collection="Notes",
    )
    assert "**You:** What is RAG?" in md and "**Assistant:** A method [1]." in md
    assert "> [1] notes.pdf, page 3: RAG is a method." in md and "(Notes)" in md


def test_logger_roundtrip_and_summary(tmp_path):
    log = QueryLogger(str(tmp_path / "q.jsonl"))
    log.log({"collection": "a", "question": "q1", "top_dense": 0.8, "latency_s": 1.0, "not_found": False})
    log.log({"collection": "a", "question": "q2", "top_dense": 0.2, "latency_s": 3.0, "not_found": False})
    log.log({"collection": "a", "question": "q3", "top_dense": None, "latency_s": 2.0, "not_found": True})
    log.log({"collection": "b", "question": "other", "top_dense": 0.9, "latency_s": 1.0, "not_found": False})
    (tmp_path / "q.jsonl").write_text((tmp_path / "q.jsonl").read_text() + "not json\n")  # corrupt line

    entries = log.read(collection="a")
    assert [e["question"] for e in entries] == ["q1", "q2", "q3"]
    s = summarize(entries)
    assert s["total"] == 3 and s["not_found"] == 1 and abs(s["not_found_rate"] - 1 / 3) < 1e-9
    assert abs(s["avg_top_score"] - 0.5) < 1e-9 and abs(s["avg_latency"] - 2.0) < 1e-9
    assert [e["question"] for e in s["low_confidence"]] == ["q2"]
    assert summarize([])["total"] == 0 and QueryLogger("").read() == []
    unscored = summarize([{"question": "x", "top_dense": None, "not_found": False, "latency_s": 0}])
    assert unscored["low_confidence"] == []  # no score is not the same as a weak score
