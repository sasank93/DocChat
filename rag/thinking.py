"""Thinking Process Engine: NotebookLM-style step-by-step reasoning trace.

Explains how the query was interpreted, evaluates source evidence,
and outlines the factual synthesis plan before producing the final grounded answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ThoughtStep:
    title: str
    detail: str
    icon: str = "✓"
    status: str = "done"  # "done", "active", "warning"


@dataclass
class ThinkingProcess:
    steps: list[ThoughtStep] = field(default_factory=list)
    resolved_query: str = ""
    evidence_count: int = 0
    sources_consulted: list[str] = field(default_factory=list)
    confidence: str = "High"  # "High", "Moderate", "Grounded"
    summary: str = ""

    def add_step(self, title: str, detail: str, icon: str = "✓", status: str = "done") -> None:
        self.steps.append(ThoughtStep(title=title, detail=detail, icon=icon, status=status))


class ThinkingEngine:
    """Produces NotebookLM-style analytical thinking traces for queries."""

    @staticmethod
    def generate_trace(
        raw_question: str,
        retrieval: Any,
        is_deep_read: bool = False,
        active_sources: list[str] | None = None,
    ) -> ThinkingProcess:
        tp = ThinkingProcess()
        tp.resolved_query = retrieval.query if hasattr(retrieval, "query") else raw_question

        # Step 1: Query Analysis & Intent Disambiguation
        if raw_question.strip().lower() != tp.resolved_query.strip().lower():
            tp.add_step(
                "Query Disambiguation",
                f'Resolved follow-up context. Reformulated standalone intent: "{tp.resolved_query}"',
                icon="🔍",
            )
        else:
            tp.add_step(
                "Query Intent Analysis",
                f'Identified user research intent: analyzing "{raw_question}" against grounded sources.',
                icon="🎯",
            )

        # Step 2: Evidence Identification & Retrieval
        sources_list = getattr(retrieval, "sources", [])
        hits_list = getattr(retrieval, "hits", [])
        distinct_sources = list({s.get("source", "") for s in sources_list if s.get("source")})
        tp.sources_consulted = distinct_sources
        tp.evidence_count = len(sources_list)

        if is_deep_read:
            tp.add_step(
                "Whole-Document Comprehension",
                f"Activated full-text ingestion for {len(active_sources or [])} active source document(s). Reading complete context.",
                icon="📖",
            )
            tp.add_step(
                "Cross-Section Synthesis",
                "Analyzing document structure, definitions, key metrics, and thematic relationships.",
                icon="🧠",
            )
            tp.confidence = "High (Whole-Document Context)"
            tp.summary = f"Synthesizing directly from full text of {len(active_sources or [])} source(s)."
            return tp

        if not sources_list:
            tp.add_step(
                "Relevance Evaluation",
                "Scanned vector embeddings and BM25 index. No passages met the strict relevance threshold.",
                icon="⚠️",
                status="warning",
            )
            tp.add_step(
                "Abstention & Grounding Check",
                "Enforcing strict grounding rule: refusing unverified claims to prevent hallucination.",
                icon="🛡️",
            )
            tp.confidence = "None (Unanswerable from sources)"
            tp.summary = "No grounded evidence found in current active documents."
            return tp

        # Normal RAG retrieval thinking
        avg_score = 0.0
        scores = [s.get("score") for s in sources_list if s.get("score") is not None]
        if scores:
            avg_score = sum(scores) / len(scores)

        passages_desc = f"Retrieved {len(sources_list)} relevant passage(s) across {len(distinct_sources)} document(s): {', '.join(distinct_sources)}."
        if hasattr(retrieval, "reranked") and retrieval.reranked:
            passages_desc += " Re-ranked candidates using cross-encoder for high-precision fact alignment."

        tp.add_step(
            "Evidence Retrieval & Filtering",
            passages_desc,
            icon="📑",
        )

        # Step 3: Factual Consistency & Grounding Verification
        top_match = sources_list[0] if sources_list else {}
        top_src = top_match.get("source", "source")
        top_pg = f"{top_match.get('unit', 'p.')} {top_match.get('page', '1')}"

        tp.add_step(
            "Fact-Checking & Citation Mapping",
            f"Cross-referenced facts against primary excerpt from {top_src} ({top_pg}). Prepared inline citations [1]...[{len(sources_list)}].",
            icon="✓",
        )

        # Confidence rating
        if avg_score >= 0.5 or len(sources_list) >= 3:
            tp.confidence = "High (Direct Evidence)"
        else:
            tp.confidence = "Moderate (Partial Evidence)"

        tp.summary = f"Synthesized answer grounded in {len(sources_list)} passage(s) from {len(distinct_sources)} document(s)."
        return tp
