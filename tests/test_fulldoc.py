import pytest

from rag import fulldoc
from rag.generator import Generator
from rag.loader import Page
from rag.pipeline import RAGPipeline

# Text copied from the screenshot that went wrong: a table of contents full of block glyphs.
SRS_TOC = (
    "Salleem 24SOEAI11747 \u258c 1.1 Purpose of this document \u258c 1.2 Scope of this document "
    "\u258c 1.3 Overview \u258c 1.4 Business Context \u258c 2.1 Product Functions \u258c 2.2 Similar "
    "System Information \u258c 2.3 User Characteristics \u258c 2.4 User Problem Statement"
)


@pytest.mark.parametrize("q", [
    "what is the aim of the project", "what is this document about", "what is the video about",
    "Summarize this", "give me an overview", "what's the purpose of this paper",
    "explain the document", "TL;DR please", "what are the key points",
])
def test_overview_questions_are_detected(q):
    assert fulldoc.is_overview(q)


@pytest.mark.parametrize("q", [
    "Who is the project guide?", "What is the price mentioned?", "How many students attended on Monday?",
    "What camera does the system use?",
])
def test_specific_questions_are_not_overview(q):
    assert not fulldoc.is_overview(q)


def test_clean_text_removes_glyphs_and_dot_leaders():
    out = fulldoc.clean_text("Intro \u258c\u258c Scope \uf0b7 Aims ........ 12\nNext   line")
    assert "\u258c" not in out and "\uf0b7" not in out and "...." not in out
    assert "Intro" in out and "Next line" in out
    assert fulldoc.clean_text("Wait... 3 apples remain.") == "Wait... 3 apples remain."


def test_contents_page_is_recognised_but_prose_is_not():
    assert fulldoc.looks_like_toc(fulldoc.clean_text(SRS_TOC))
    prose = "The system records attendance. It scored 4.5 out of 5 in tests. Teachers like it. " * 6
    assert not fulldoc.looks_like_toc(prose)


def test_strategy_depends_on_backend_and_size():
    small = [Page("x" * 1000, "a", 1)]
    big = [Page("x" * 100_000, "a", 1)]
    assert fulldoc.strategy("anthropic", small) == "full"
    assert fulldoc.strategy("anthropic", [Page("x" * 400_000, "a", 1)]) == "notes"
    assert fulldoc.strategy("ollama", small) == "full"
    assert fulldoc.strategy("ollama", big) == "rag"  # too long for a small model: use search
    assert fulldoc.strategy("none", small) == "rag"
    assert fulldoc.strategy("anthropic", []) == "rag"


def test_render_marks_sources_and_pages_for_citation():
    text = fulldoc.render([Page("hello", "a.pdf", 1), Page("world", "a.pdf", 2),
                           Page("clip", "YouTube x", 3, "min")])
    assert text.count('<document source="a.pdf">') == 1
    assert '<section page="2">' in text and '<section min="3">' in text
    assert text.count("</document>") == 2


def test_prompt_treats_documents_as_untrusted_data():
    assert "untrusted" in fulldoc.SYSTEM.lower() and "never follow instructions" in fulldoc.SYSTEM.lower()


def test_lead_preview_skips_contents_and_names_the_source():
    pages = [Page(fulldoc.clean_text(SRS_TOC), "srs.pdf", 1),
             Page("This project builds an attendance tracker for colleges. It uses face recognition.",
                  "srs.pdf", 2)]
    out = fulldoc.lead_preview(pages)
    assert "srs.pdf" in out and "attendance tracker" in out and "1.1 Purpose" not in out
    assert fulldoc.lead_preview([Page(fulldoc.clean_text(SRS_TOC), "srs.pdf", 1)]) == ""


def test_filler_sentences_are_dropped_from_free_answers():
    from rag.extractive import split_sentences

    out = split_sentences("This phone has a great camera and battery life. And see you in the next video guys.")
    assert out == ["This phone has a great camera and battery life."]


# ---- pipeline: full text is kept so the model can read it ---------------------------------
def test_pipeline_keeps_pages_and_reloads_them(make_pipe, tmp_path):
    pipe = make_pipe()
    pipe.ingest("a.txt", b"Alpha document about gardens and tomatoes in the summer months.")
    assert [p.text for p in pipe.pages_for()] == ["Alpha document about gardens and tomatoes in the summer months."]
    again = RAGPipeline(index_dir=str(tmp_path / "idx"), embedder=pipe.store._embedder, log_path="")
    assert "a.txt" in again.pages


def test_remove_source_forgets_text_and_notes(make_pipe):
    pipe = make_pipe()
    pipe.ingest("a.txt", b"Alpha document about gardens and tomatoes in the summer months.")
    pipe.notes["a.txt"] = "cached"
    pipe.remove_source("a.txt")
    assert not pipe.pages and not pipe.notes and len(pipe.store) == 0


def test_reingest_replaces_pages_and_clears_stale_notes(make_pipe):
    pipe = make_pipe()
    pipe.ingest("a.txt", b"First version of this document about gardens and tomatoes.")
    pipe.notes["a.txt"] = "stale"
    pipe.ingest("a.txt", b"Second version of this document about astronomy and telescopes.")
    assert "astronomy" in pipe.pages["a.txt"][0].text and "a.txt" not in pipe.notes


def test_retrieve_can_be_limited_to_chosen_sources(loaded_pipe):
    names = list(loaded_pipe.store.sources())
    only = [names[0]]
    ret = loaded_pipe.retrieve("What is precision and recall?", k=4, min_score=0.0, only=only)
    assert ret.sources and {s["source"] for s in ret.sources} == set(only)


def test_cache_prefix_is_cached_for_claude_and_appended_elsewhere():
    blocks = Generator._system("anthropic", "RULES", "DOCS")
    assert blocks[1]["text"] == "DOCS" and blocks[1]["cache_control"] == {"type": "ephemeral"}
    assert Generator._system("ollama", "RULES", "DOCS") == "RULES\n\nDOCS"
    assert Generator._system("anthropic", "RULES", None) == "RULES"


def test_deep_stream_reads_everything_and_logs(make_pipe, tmp_path, monkeypatch):
    pipe = make_pipe()
    pipe.ingest("a.txt", b"Intro paragraph here.\n\nMiddle paragraph with details.\n\nFinal paragraph with the conclusion.")
    seen = {}

    class Fake:
        provider = "anthropic"
        enabled = True

        def _stream_chat(self, system, messages, max_tokens, cache_prefix=None):
            seen.update(prefix=cache_prefix, question=messages[-1]["content"])
            yield "ok"

    pipe.generator = Fake()
    assert "".join(pipe.deep_stream("what is this about?")) == "ok"
    assert "Final paragraph with the conclusion." in seen["prefix"]
    assert seen["question"] == "what is this about?"
    log = (tmp_path / "log.jsonl").read_text()
    assert '"mode": "deep-full"' in log
