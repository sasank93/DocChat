"""Measure how good the retrieval (and optionally the answers) are.

Usage (no API key needed):
    python evaluate.py --docs sample_docs --questions eval_questions.json            # one setup
    python evaluate.py --docs sample_docs --questions eval_questions.json --grid     # compare setups
    python evaluate.py ... --grid --rerank          # also try the cross-encoder re-ranker
    python evaluate.py ... --answers                # also score the written answers

Question file: a list of {"question", "keyword"} items. `keyword` is text that the
correct chunk must contain. Items with "answerable": false have no answer in the
documents; the bot is expected to refuse them. Optional "expect": text that the
final answer must contain.

Metrics
  hit rate @k   share of answerable questions with a correct chunk in the top k
  MRR           mean of 1/rank of the first correct chunk (1.0 = always ranked first)
  abstention    share of unanswerable questions the bot correctly refuses
  support       (--answers) how closely answer sentences match the retrieved text, 0..1
  expect ok     (--answers) share of answers containing the expected text
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np

from rag.extractive import split_sentences
from rag.loader import SUPPORTED_EXTENSIONS
from rag.pipeline import NOT_FOUND, RAGPipeline


def load_docs(folder: str) -> list[tuple[str, bytes]]:
    return [
        (f.name, f.read_bytes())
        for f in sorted(Path(folder).iterdir())
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def build_pipeline(tmp: str, docs, chunk_size: int, strategy: str, embedder=None,
                   reranker=None, generator=None) -> RAGPipeline:
    pipe = RAGPipeline(index_dir=tmp, chunk_size=chunk_size, strategy=strategy, embedder=embedder,
                       reranker=reranker, generator=generator, log_path="")
    for name, data in docs:
        pipe.ingest(name, data)
    return pipe


def evaluate_retrieval(pipe: RAGPipeline, questions: list[dict], k: int, mode: str, rerank: bool) -> dict:
    hits, rr, abstained = 0, 0.0, 0
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    details = []

    for q in answerable:
        ret = pipe.retrieve(q["question"], [], k=k, mode=mode, rerank=rerank)
        rank = next(
            (i for i, h in enumerate(ret.hits, 1) if q["keyword"].lower() in h.chunk.text.lower()), None
        )
        hits += rank is not None
        rr += 1 / rank if rank else 0.0
        details.append({"question": q["question"], "rank": rank})

    for q in unanswerable:
        ret = pipe.retrieve(q["question"], [], k=k, mode=mode, rerank=rerank)
        abstained += ret.message == NOT_FOUND
        details.append({"question": q["question"], "rank": None, "abstained": ret.message == NOT_FOUND})

    return {
        "hit_rate": hits / len(answerable) if answerable else 0.0,
        "mrr": rr / len(answerable) if answerable else 0.0,
        "abstention": abstained / len(unanswerable) if unanswerable else None,
        "details": details,
    }


def answer_support(embed, answer: str, source_texts: list[str]) -> float:
    """Mean over answer sentences of the best cosine match to any source sentence."""
    text = answer.split("\n\n", 1)[-1] if answer.startswith("Here is what") else answer
    sentences = split_sentences(text.replace("[", " ").replace("]", " ")) or [text]
    pool = [s for t in source_texts for s in split_sentences(t)]
    if not pool:
        return 0.0
    vectors = embed(sentences + pool)
    a, s = vectors[: len(sentences)], vectors[len(sentences):]
    return float(np.mean((a @ s.T).max(axis=1)))


def evaluate_answers(pipe: RAGPipeline, questions: list[dict], k: int, mode: str, rerank: bool) -> dict:
    supports, expect_ok, expect_total = [], 0, 0
    for q in questions:
        if not q.get("answerable", True):
            continue
        ans = pipe.ask(q["question"], [], k=k, mode=mode, rerank=rerank)
        if ans.sources:
            supports.append(answer_support(pipe.store.embed, ans.text, [s["text"] for s in ans.sources]))
        if q.get("expect"):
            expect_total += 1
            expect_ok += q["expect"].lower() in ans.text.lower()
    return {
        "support": float(np.mean(supports)) if supports else 0.0,
        "expect_ok": expect_ok / expect_total if expect_total else None,
    }


def run_grid(docs, questions, k=4, chunk_sizes=(800,), strategies=("fixed",),
             modes=("hybrid",), rerank_options=(False,), embedder=None, reranker=None,
             answers=False) -> list[dict]:
    rows = []
    for chunk_size, strategy in itertools.product(chunk_sizes, strategies):
        with tempfile.TemporaryDirectory() as tmp:  # throwaway index; your real one is untouched
            pipe = build_pipeline(tmp, docs, chunk_size, strategy, embedder, reranker)
            n_chunks = len(pipe.store)
            for mode, rerank in itertools.product(modes, rerank_options):
                r = evaluate_retrieval(pipe, questions, k, mode, rerank)
                row = {"chunk_size": chunk_size, "strategy": strategy, "mode": mode,
                       "rerank": rerank, "chunks": n_chunks, "k": k,
                       "hit_rate": r["hit_rate"], "mrr": r["mrr"], "abstention": r["abstention"]}
                if answers:
                    row.update(evaluate_answers(pipe, questions, k, mode, rerank))
                rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    cols = ["chunk_size", "strategy", "mode", "rerank", "chunks", "hit_rate", "mrr", "abstention"]
    if rows and "support" in rows[0]:
        cols += ["support", "expect_ok"]

    def fmt(key, value):
        if value is None:
            return "-"
        if key in ("hit_rate", "abstention", "expect_ok"):
            return f"{value:.0%}"
        if key in ("mrr", "support"):
            return f"{value:.2f}"
        return "yes" if value is True else "no" if value is False else str(value)

    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = "".join("| " + " | ".join(fmt(c, r.get(c)) for c in cols) + " |\n" for r in rows)
    return head + body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True, help="folder with the documents to index")
    ap.add_argument("--questions", required=True, help="JSON file of test questions")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--grid", action="store_true", help="compare many chunking/search setups")
    ap.add_argument("--rerank", action="store_true", help="include the cross-encoder re-ranker")
    ap.add_argument("--answers", action="store_true", help="also evaluate the written answers")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--strategy", default="fixed", choices=["fixed", "paragraph"])
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "semantic", "keyword"])
    ap.add_argument("--out", default="results", help="folder for the results table and CSV")
    args = ap.parse_args()

    docs = load_docs(args.docs)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    n_ans = sum(1 for q in questions if q.get("answerable", True))
    print(f"{len(docs)} documents, {n_ans} answerable and {len(questions) - n_ans} unanswerable questions\n")

    if args.grid:
        rows = run_grid(docs, questions, args.k, (400, 800, 1200), ("fixed", "paragraph"),
                        ("semantic", "keyword", "hybrid"), (False, True) if args.rerank else (False,),
                        answers=args.answers)
    else:
        rows = run_grid(docs, questions, args.k, (args.chunk_size,), (args.strategy,),
                        (args.mode,), (args.rerank,), answers=args.answers)

    table = to_markdown(rows)
    print(table)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "eval_results.md").write_text(table, encoding="utf-8")
    with open(out / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {out / 'eval_results.md'} and {out / 'eval_results.csv'}")


if __name__ == "__main__":
    main()
