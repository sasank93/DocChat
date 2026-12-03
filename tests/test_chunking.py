import pytest

from rag.chunking import chunk_pages, chunk_paragraphs, chunk_text
from rag.loader import Page

SENTENCES = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(60))


def test_fixed_chunks_respect_size_and_overlap():
    chunks = chunk_text(SENTENCES, chunk_size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):  # the start of each chunk repeats the end of the last
        assert b[:25] in a


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=50, overlap=50)


def test_empty_and_short_text():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []
    assert chunk_text("short text", 100, 20) == ["short text"]


def test_text_without_sentences_is_cut_at_words():
    chunks = chunk_text("word " * 500, 100, 20)
    assert max(len(c) for c in chunks) <= 100


def test_paragraph_strategy_keeps_paragraphs_whole():
    paras = [f"Paragraph {i}. " + "filler words " * 12 for i in range(6)]
    chunks = chunk_paragraphs("\n\n".join(paras), chunk_size=400)
    assert len(chunks) >= 2
    for p in paras:  # every paragraph is intact inside exactly one chunk
        assert sum(p.strip() in c for c in chunks) == 1


def test_heading_stays_with_the_paragraph_below_it():
    p1, p2 = "A" * 5 + " " + "x" * 290, "B" * 5 + " " + "y" * 290
    text = f"Intro\n\n{p1}\n\nNext steps\n\n{p2}"
    chunks = chunk_paragraphs(text, chunk_size=340)
    assert chunks[0].endswith(p1)  # the heading was moved off the end of chunk 1
    assert chunks[1].startswith("Next steps")


def test_huge_paragraph_is_split():
    chunks = chunk_paragraphs("One long sentence. " * 200, chunk_size=500)
    assert len(chunks) > 3 and all(len(c) <= 500 for c in chunks)


def test_chunk_pages_keep_source_page_and_unit():
    pages = [Page(SENTENCES, "a.txt", 1), Page(SENTENCES, "a.txt", 2, "min")]
    for strategy in ("fixed", "paragraph"):
        chunks = chunk_pages(pages, 300, 60, strategy)
        assert {c.page for c in chunks} == {1, 2}
        assert {c.unit for c in chunks if c.page == 2} == {"min"}
        assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError):
        chunk_pages([Page("text", "a", 1)], strategy="magic")
