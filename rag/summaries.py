"""Studio Summaries: multi-format structured document artifact generator.

Generates executive summaries, bullet points, hierarchical outlines,
chronological timelines, FAQs, glossaries, and briefing documents
grounded strictly in the source text.
"""

from __future__ import annotations

import json
from typing import Iterator

from .generator import Generator

SUMMARY_TYPES = {
    "brief": "Executive summary with main context, core findings, and conclusions.",
    "bullets": "Key takeaways formatted as prioritized bullet points.",
    "outline": "Hierarchical topic outline (I, A, 1) detailing key sections.",
    "timeline": "Chronological timeline of events, developments, or logical progressions.",
    "faq": "Frequently Asked Questions (5-10 pairs) based strictly on the text.",
    "glossary": "Key terminology and clear definitions extracted from the material.",
    "briefing": "Comprehensive briefing document with background, analysis, and takeaways.",
}

PROMPTS = {
    "brief": (
        "Write a clear, professional executive summary of the provided documents. "
        "Structure with: 1) Executive Overview, 2) Core Findings & Methodology, 3) Key Numbers & Evidence, 4) Conclusions."
    ),
    "bullets": (
        "Extract the most essential insights as prioritized, standalone bullet points. "
        "Group them logically under 2-4 distinct thematic headings. Emphasize key facts, numbers, and actionable takeaways."
    ),
    "outline": (
        "Create a comprehensive hierarchical outline of the document content using standard roman numerals (I, II) and lettered sub-points (A, B, 1, 2). "
        "Ensure full coverage of major arguments and structural flow."
    ),
    "timeline": (
        "Extract or reconstruct a chronological sequence of events, phases, milestones, or logical steps described in the material. "
        "Format each entry with clear time/phase markers, descriptions, and significance."
    ),
    "faq": (
        "Generate 6 to 10 insightful Frequently Asked Questions (FAQ) with thorough, factual answers drawn directly from the text. "
        "Format each as: '### Q: ...' followed by 'A: ...'."
    ),
    "glossary": (
        "Extract all important domain-specific terms, acronyms, methodologies, and technical concepts mentioned. "
        "Provide clear, concise definitions directly grounded in the document context."
    ),
    "briefing": (
        "Write a complete, structured briefing document formatted with the following sections:\n"
        "- **Situation / Context**: What is the context and objective?\n"
        "- **Key Data & Evidence**: Crucial statistics, findings, and dates.\n"
        "- **Critical Analysis**: Trade-offs, mechanisms, and nuances.\n"
        "- **Recommendations / Next Steps**: What conclusions or directions are highlighted?"
    ),
}

TOKEN_BUDGET = {
    "short": 600,
    "default": 1600,
    "long": 3200,
}


class StudioGenerator:
    """Generates structured summaries and artifacts from document text."""

    def __init__(self, generator: Generator | None = None):
        self.gen = generator or Generator()

    def _build_context(self, doc_text: str) -> str:
        text = doc_text.strip()
        if not text:
            return ""
        return f"<documents>\n{text}\n</documents>"

    def generate(
        self,
        doc_text: str,
        output_type: str = "brief",
        custom_focus: str = "",
        length: str = "default",
    ) -> str:
        """Generate a complete summary artifact as a single string."""
        if not doc_text.strip():
            return "No document text was provided to summarize."
        if not self.gen.enabled:
            return "A language model backend is required to generate studio artifacts."

        prompt_task = PROMPTS.get(output_type, PROMPTS["brief"])
        if custom_focus.strip():
            prompt_task += f"\n\nSpecial User Guidance: {custom_focus.strip()}"

        max_tokens = TOKEN_BUDGET.get(length, TOKEN_BUDGET["default"])
        context = self._build_context(doc_text)

        system = (
            "You are an expert analytical research assistant. "
            "Synthesize the provided documents into high quality research artifacts. "
            "Ground your output strictly in the text, never hallucinate, and cite source references when appropriate."
        )

        messages = [{"role": "user", "content": prompt_task}]
        return self.gen._chat(system, messages, max_tokens, cache_prefix=context)

    def generate_stream(
        self,
        doc_text: str,
        output_type: str = "brief",
        custom_focus: str = "",
        length: str = "default",
    ) -> Iterator[str]:
        """Stream a summary artifact token by token."""
        if not doc_text.strip():
            yield "No document text was provided to summarize."
            return
        if not self.gen.enabled:
            yield "A language model backend is required to generate studio artifacts."
            return

        prompt_task = PROMPTS.get(output_type, PROMPTS["brief"])
        if custom_focus.strip():
            prompt_task += f"\n\nSpecial User Guidance: {custom_focus.strip()}"

        max_tokens = TOKEN_BUDGET.get(length, TOKEN_BUDGET["default"])
        context = self._build_context(doc_text)

        system = (
            "You are an expert analytical research assistant. "
            "Synthesize the provided documents into high quality research artifacts. "
            "Ground your output strictly in the text, never hallucinate, and cite source references when appropriate."
        )

        messages = [{"role": "user", "content": prompt_task}]
        yield from self.gen._stream_chat(system, messages, max_tokens, cache_prefix=context)
