import json

from evaluate import answer_support, load_docs, run_grid, to_markdown


def _questions(root):
    return json.loads((root / "eval_questions.json").read_text(encoding="utf-8"))


def test_every_eval_keyword_exists_in_the_sample_documents(docs_dir):
    text = " ".join(data.decode().lower() for _, data in load_docs(str(docs_dir)))
    for q in _questions(docs_dir.parent):
        if q.get("answerable", True):
            assert q["keyword"].lower() in text, q


def test_dataset_has_answerable_and_unanswerable_questions(docs_dir):
    qs = _questions(docs_dir.parent)
    assert sum(q.get("answerable", True) for q in qs) >= 20
    assert sum(not q.get("answerable", True) for q in qs) >= 3


def test_grid_runs_all_configurations(docs_dir, embedder, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    rows = run_grid(load_docs(str(docs_dir)), _questions(docs_dir.parent), k=4,
                    chunk_sizes=(400, 800), strategies=("fixed", "paragraph"),
                    modes=("semantic", "keyword", "hybrid"), embedder=embedder)
    assert len(rows) == 2 * 2 * 3
    for r in rows:
        assert 0.0 <= r["hit_rate"] <= 1.0 and 0.0 <= r["mrr"] <= 1.0
        assert r["abstention"] == 1.0, r  # all four unanswerable questions are refused
    best = max(r["hit_rate"] for r in rows)
    assert best >= 0.8, f"retrieval should work well on this small dataset, got {best}"


def test_grid_with_reranker_and_answers(docs_dir, embedder, monkeypatch):
    from rag.reranker import Reranker

    monkeypatch.setenv("LLM_PROVIDER", "none")
    rows = run_grid(load_docs(str(docs_dir)), _questions(docs_dir.parent), k=3, chunk_sizes=(800,),
                    modes=("hybrid",), rerank_options=(False, True), embedder=embedder,
                    reranker=Reranker(scorer=lambda q, texts: [1.0] * len(texts)), answers=True)
    assert [r["rerank"] for r in rows] == [False, True]
    assert all(0.0 <= r["support"] <= 1.0 for r in rows)


def test_markdown_table_formats_values():
    table = to_markdown([{"chunk_size": 800, "strategy": "fixed", "mode": "hybrid", "rerank": False,
                          "chunks": 12, "hit_rate": 0.875, "mrr": 0.8, "abstention": None}])
    lines = table.splitlines()
    assert lines[0].startswith("| chunk_size | strategy") and "88%" in lines[2] and "0.80" in lines[2]
    assert "| no |" in lines[2] and "| - |" in lines[2]


def test_answer_support_is_high_for_quoted_text_and_low_for_unrelated(embedder):
    source = ["Cats are small carnivorous mammals that purr when content."]
    quoted = "Here is what your documents say about this:\n\n- Cats are small carnivorous mammals that purr when content. [1]"
    assert answer_support(embedder, quoted, source) > 0.95
    assert answer_support(embedder, "Volcanoes erupt molten lava during geological events.", source) < 0.3
