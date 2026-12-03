import json

import pytest

from rag.pipeline import EMPTY_INDEX, NOT_FOUND
from rag.reranker import Reranker
from rag.vectorstore import VectorStore


def test_empty_index_message(make_pipe):
    ret = make_pipe().retrieve("anything?")
    assert ret.message == EMPTY_INDEX and not ret.sources


def test_ingest_replaces_same_name(make_pipe):
    pipe = make_pipe()
    n1 = pipe.ingest("a.txt", b"Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda.")
    pipe.ingest("a.txt", b"Completely different content about astronomy and telescopes in space.")
    assert pipe.store.sources() == {"a.txt": n1}
    assert "astronomy" in pipe.store.chunks[0].text


def test_ingest_empty_file_explains_ocr(make_pipe):
    with pytest.raises(ValueError) as err:
        make_pipe().ingest("blank.txt", b"   ")
    assert "OCR" in str(err.value)


def test_keyword_mode_finds_exact_term(loaded_pipe):
    hits = loaded_pipe.store.search("FAISS", k=3, mode="keyword")
    assert hits and "FAISS" in hits[0].chunk.text


def test_all_modes_return_ranked_hits(loaded_pipe):
    for mode in ("hybrid", "semantic", "keyword"):
        hits = loaded_pipe.store.search("How does TF-IDF score a word?", k=3, mode=mode)
        assert hits and "TF-IDF" in hits[0].chunk.text, mode


def test_hybrid_fuses_both_rankings(loaded_pipe):
    hits = loaded_pipe.store.search("cosine similarity vectors", k=5, mode="hybrid")
    assert all(h.fused > 0 for h in hits)
    assert [h.fused for h in hits] == sorted((h.fused for h in hits), reverse=True)


def test_hybrid_rescues_what_semantic_search_misses(tmp_path):
    """A chunk with the exact rare word but a poor embedding score still wins in hybrid mode."""
    import numpy as np

    from rag.chunking import Chunk

    vectors = {  # hand-made embeddings: the query points at 'near1' and 'near2', not at 'exact'
        "zyxwv": [1.0, 0.0, 0.0],
        "exact match chunk about zyxwv": [0.0, 1.0, 0.0],
        "near1 filler chunk": [0.9, 0.4359, 0.0],
        "near2 filler chunk": [0.8, 0.6, 0.0],
    }
    embed = lambda texts: np.array([vectors[t] for t in texts], dtype="float32")
    store = VectorStore(str(tmp_path / "idx"), embedder=embed)
    store.add([Chunk(t, "doc", 1, f"id{i}") for i, t in enumerate(list(vectors)[1:])])

    assert "filler" in store.search("zyxwv", 1, "semantic")[0].chunk.text  # meaning-only misses it
    assert "zyxwv" in store.search("zyxwv", 1, "keyword")[0].chunk.text
    assert "zyxwv" in store.search("zyxwv", 1, "hybrid")[0].chunk.text  # fusion rescues it


def test_unknown_mode_is_rejected(loaded_pipe):
    with pytest.raises(ValueError):
        loaded_pipe.store.search("x", mode="magic")


def test_unanswerable_question_is_refused_without_calling_a_model(loaded_pipe):
    ans = loaded_pipe.ask("What is the capital of France?")
    assert ans.text == NOT_FOUND and ans.sources == [] and not ans.used_llm


def test_answerable_question_gets_cited_sentences_and_highlights(loaded_pipe):
    ans = loaded_pipe.ask("Why do neighbouring chunks overlap?")
    assert ans.text.startswith("Here is what your documents say")
    assert "overlap" in ans.text and "[1]" in ans.text
    top = ans.sources[0]
    assert top["highlight"] and top["highlight"] in top["text"].replace("\n", " ")
    assert top["unit"] == "page" and top["source"].endswith(".txt")


def test_reranker_reorders_and_scores(loaded_pipe):
    loaded_pipe.reranker = Reranker(scorer=lambda q, texts: [len(t) for t in texts])  # longest wins
    ret = loaded_pipe.retrieve("What is precision and recall?", k=3, rerank=True)
    lengths = [len(h.chunk.text) for h in ret.hits]
    assert ret.reranked and lengths == sorted(lengths, reverse=True)
    assert all(s["rerank"] is not None for s in ret.sources)
    assert loaded_pipe.retrieve("What is precision?", k=3).sources[0]["rerank"] is None


def test_paragraph_strategy_ingest(make_pipe, docs_dir):
    pipe = make_pipe(strategy="paragraph", chunk_size=600)
    pipe.ingest("ml.txt", (docs_dir / "ml_evaluation.txt").read_bytes())
    assert len(pipe.store) >= 2
    assert pipe.retrieve("What is the F1 score?").sources


def test_index_persists_and_reloads(make_pipe, tmp_path):
    pipe = make_pipe()
    pipe.ingest("a.txt", b"Persistent knowledge about quantum computing and qubits lives here.")
    reloaded = VectorStore(str(tmp_path / "idx"), embedder=pipe.store._embedder)
    assert len(reloaded) == len(pipe.store) == 1
    assert reloaded.search("qubits", 1, "keyword")[0].chunk.source == "a.txt"


def test_remove_source(loaded_pipe):
    before = loaded_pipe.store.sources()
    name = next(iter(before))
    loaded_pipe.store.remove_source(name)
    assert name not in loaded_pipe.store.sources()
    assert len(loaded_pipe.store.sources()) == len(before) - 1


def test_every_question_is_logged(loaded_pipe):
    loaded_pipe.ask("What is tokenization?")
    loaded_pipe.ask("What is the capital of France?")
    first, second = loaded_pipe.logger.read()
    assert first["question"] == "What is tokenization?" and not first["not_found"]
    assert second["not_found"] and second["top_dense"] is None
    assert {"time", "collection", "mode", "latency_s", "sources"} <= set(first)


def test_questions_on_an_empty_index_are_not_logged(make_pipe):
    pipe = make_pipe()
    assert pipe.ask("Anything?").text == EMPTY_INDEX
    assert pipe.logger.read() == []


class FakeLLM:
    """Stands in for the language model so streaming can be tested offline."""

    enabled = True

    def __init__(self, fail=False):
        self.fail = fail

    def rewrite_question(self, question, history):
        return question

    def answer(self, question, passages, history):
        if self.fail:
            raise RuntimeError("boom")
        return "full answer [1]"

    def answer_stream(self, question, passages, history):
        yield "full "
        yield "answer [1]"


def test_streaming_matches_non_streaming(make_pipe, docs_dir):
    pipe = make_pipe(generator=FakeLLM())
    pipe.ingest("ml.txt", (docs_dir / "ml_evaluation.txt").read_bytes())
    ret = pipe.retrieve("What is the F1 score?")
    assert "".join(pipe.answer_stream(ret, [])) == pipe.answer_text(ret, [])[0]
    assert pipe.answer_text(ret, [])[1] is True


def test_model_failure_is_reported_not_raised(make_pipe, docs_dir):
    pipe = make_pipe(generator=FakeLLM(fail=True))
    pipe.ingest("ml.txt", (docs_dir / "ml_evaluation.txt").read_bytes())
    ans = pipe.ask("What is the F1 score?")
    assert "language model call failed" in ans.text and ans.sources
