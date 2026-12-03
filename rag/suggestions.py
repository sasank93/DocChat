"""Dynamic question suggestions: proposes insightful starter and follow-up questions.

Acts like NotebookLM's suggested questions panel to guide research and exploration.
"""

from __future__ import annotations

import json
import re
from typing import Iterator

from .generator import Generator


def _extract_json_block(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    start_bracket = text.find("[")
    end_bracket = text.rfind("]")
    if start_bracket != -1 and end_bracket != -1 and end_bracket > start_bracket:
        return text[start_bracket : end_bracket + 1].strip()
    return text


class QuestionSuggester:
    """Generates context-aware suggested exploration questions."""

    def __init__(self, generator: Generator | None = None):
        self.gen = generator or Generator()

    def starter_questions(self, doc_text: str, count: int = 4) -> list[str]:
        """Propose starter questions when documents are first loaded."""
        if not doc_text.strip() or not self.gen.enabled:
            return [
                "What is the main purpose of these documents?",
                "Can you summarize the key findings?",
                "What are the most important conclusions or recommendations?",
            ]

        prompt = (
            f"Based on the provided documents, formulate exactly {count} compelling, diverse questions "
            "that a researcher or student should ask to understand the core material.\n"
            "Return ONLY a JSON array of strings: [\"Question 1?\", \"Question 2?\"]\n"
            "No markdown around the JSON, only the array."
        )
        system = "You are an analytical research guide. Propose probing, high-value questions grounded in the text."
        context = f"<documents>\n{doc_text[:15000]}\n</documents>"
        try:
            raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 600, cache_prefix=context)
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except Exception:
            pass
        return [
            "What are the central arguments presented?",
            "What evidence or data supports the main claims?",
            "What practical applications or implications are discussed?",
        ]

    def followup_questions(self, last_question: str, last_answer: str, count: int = 3) -> list[str]:
        """Suggest natural next questions based on the latest conversational turn."""
        if not self.gen.enabled or not last_answer.strip():
            return []

        prompt = (
            f"The user just asked: \"{last_question}\"\n"
            f"The assistant answered:\n\"{last_answer[:1500]}\"\n\n"
            f"Suggest {count} logical follow-up questions that probe deeper, ask for specifics, or explore implications.\n"
            "Return ONLY a JSON array of strings: [\"Followup 1?\", \"Followup 2?\"]"
        )
        system = "Suggest sharp, relevant follow-up questions. Output raw JSON only."
        try:
            raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 400)
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except Exception:
            pass
        return []

    def cross_source_questions(self, sources_dict: dict[str, str], count: int = 4) -> list[str]:
        """Questions that bridge concepts between multiple distinct documents."""
        if len(sources_dict) < 2 or not self.gen.enabled:
            return []

        summary = "\n\n".join(
            f"Document: {src}\nExcerpt: {txt[:2000]}" for src, txt in list(sources_dict.items())[:5]
        )
        prompt = (
            f"We have multiple documents:\n\n{summary}\n\n"
            f"Generate {count} synthesis questions that compare, contrast, or connect ideas across these different sources.\n"
            "Return ONLY a JSON array of strings."
        )
        system = "You are an expert at comparative analysis across multiple research texts."
        try:
            raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 600)
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if str(q).strip()]
        except Exception:
            pass
        return []
