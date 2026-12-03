"""Study Guide Generator: creates flashcards, quizzes, study outlines, and key concept guides.

Parses structured materials from uploaded documents for active recall and revision.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Iterator

from .generator import Generator


@dataclass
class Flashcard:
    front: str
    back: str
    source: str = ""
    difficulty: str = "medium"


@dataclass
class QuizQuestion:
    question: str
    options: list[str]
    correct: int
    explanation: str
    source: str = ""


def _extract_json_block(text: str) -> str:
    """Safely extracts JSON array or object string from LLM response text."""
    text = text.strip()
    # Match markdown json block if present
    match = re.search(r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Search for starting bracket/brace
    start_bracket = text.find("[")
    end_bracket = text.rfind("]")
    if start_bracket != -1 and end_bracket != -1 and end_bracket > start_bracket:
        return text[start_bracket : end_bracket + 1].strip()

    start_brace = text.find("{")
    end_brace = text.rfind("}")
    if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
        return text[start_brace : end_brace + 1].strip()

    return text


class StudyGuideGenerator:
    """Produces learning and active recall materials from document text."""

    def __init__(self, generator: Generator | None = None):
        self.gen = generator or Generator()

    def _build_context(self, doc_text: str) -> str:
        text = doc_text.strip()
        if not text:
            return ""
        return f"<documents>\n{text}\n</documents>"

    def generate_flashcards(self, doc_text: str, count: int = 15) -> list[Flashcard]:
        """Generate flashcards for active recall in structured JSON."""
        if not doc_text.strip() or not self.gen.enabled:
            return []

        prompt = (
            f"Generate exactly {count} high-quality flashcards based solely on the provided documents. "
            "Focus on core definitions, critical facts, equations, and key comparisons.\n"
            "Return ONLY a valid JSON array of objects with keys:\n"
            '- "front": A concise question, term, or prompt\n'
            '- "back": A clear, informative answer or definition\n'
            '- "difficulty": "easy", "medium", or "hard"\n'
            '- "source": Short source title or section if identified\n'
            "No markdown around the JSON, just the raw JSON array."
        )

        context = self._build_context(doc_text)
        system = "You are a master educator designing active recall study materials. Output only valid JSON."
        raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 2000, cache_prefix=context)

        try:
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                return [
                    Flashcard(
                        front=str(item.get("front", "")),
                        back=str(item.get("back", "")),
                        source=str(item.get("source", "")),
                        difficulty=str(item.get("difficulty", "medium")),
                    )
                    for item in parsed
                    if item.get("front") and item.get("back")
                ]
        except Exception:
            pass
        return []

    def generate_quiz(self, doc_text: str, count: int = 8) -> list[QuizQuestion]:
        """Generate a multiple-choice practice quiz with explanations."""
        if not doc_text.strip() or not self.gen.enabled:
            return []

        prompt = (
            f"Generate a practice quiz of {count} multiple-choice questions grounded in the provided documents.\n"
            "Return ONLY a valid JSON array of objects with keys:\n"
            '- "question": Clear multiple choice question stem\n'
            '- "options": An array of 4 plausible string choices [Choice A, Choice B, Choice C, Choice D]\n'
            '- "correct": Integer 0, 1, 2, or 3 representing the index of the correct option\n'
            '- "explanation": Detailed reasoning explaining why the correct choice is right and others are not\n'
            '- "source": Section or document reference if available\n'
            "Output only raw JSON, no markdown wrapper."
        )

        context = self._build_context(doc_text)
        system = "You are an academic test designer creating rigorous, grounded multiple-choice questions."
        raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 2500, cache_prefix=context)

        try:
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                questions = []
                for item in parsed:
                    opts = item.get("options", [])
                    if len(opts) >= 2 and "question" in item:
                        correct = int(item.get("correct", 0))
                        if correct >= len(opts) or correct < 0:
                            correct = 0
                        questions.append(
                            QuizQuestion(
                                question=str(item["question"]),
                                options=[str(o) for o in opts],
                                correct=correct,
                                explanation=str(item.get("explanation", "")),
                                source=str(item.get("source", "")),
                            )
                        )
                return questions
        except Exception:
            pass
        return []

    def generate_study_outline(self, doc_text: str) -> str:
        """Generate a comprehensive study guide plan in markdown."""
        if not doc_text.strip():
            return "No text available to generate a study outline."
        if not self.gen.enabled:
            return "A language model is required to generate a study plan."

        prompt = (
            "Create a structured, multi-part study plan from these documents. Include:\n"
            "1. **Primary Learning Objectives** (What the student must master)\n"
            "2. **Concept Hierarchy & Core Topics** (Breakdown with detailed notes)\n"
            "3. **Key Relationships & Distinctions** (Important comparisons)\n"
            "4. **Self-Assessment Checkpoints** (Questions to test understanding)\n"
            "5. **Recommended Study Schedule / Strategy**"
        )
        context = self._build_context(doc_text)
        system = "You are an elite tutor creating a comprehensive academic study guide."
        return self.gen._chat(system, [{"role": "user", "content": prompt}], 2200, cache_prefix=context)

    def generate_study_outline_stream(self, doc_text: str) -> Iterator[str]:
        """Stream the study guide plan."""
        if not doc_text.strip():
            yield "No text available to generate a study outline."
            return
        if not self.gen.enabled:
            yield "A language model is required to generate a study plan."
            return

        prompt = (
            "Create a structured, multi-part study plan from these documents. Include:\n"
            "1. **Primary Learning Objectives**\n"
            "2. **Concept Hierarchy & Core Topics**\n"
            "3. **Key Relationships & Distinctions**\n"
            "4. **Self-Assessment Checkpoints**\n"
            "5. **Recommended Study Strategy**"
        )
        context = self._build_context(doc_text)
        system = "You are an elite tutor creating a comprehensive academic study guide."
        yield from self.gen._stream_chat(system, [{"role": "user", "content": prompt}], 2200, cache_prefix=context)

    def generate_key_concepts(self, doc_text: str) -> list[dict]:
        """Extract key concepts and their explanations as structured list of dicts."""
        if not doc_text.strip() or not self.gen.enabled:
            return []

        prompt = (
            "Extract the 8-15 most critical concepts from the documents.\n"
            "Return ONLY a JSON array of objects with keys:\n"
            '- "concept": Name of the concept\n'
            '- "category": Thematic domain / category\n'
            '- "definition": Precise definition grounded in the document\n'
            '- "importance": Why this concept matters in context\n'
        )
        context = self._build_context(doc_text)
        system = "You are an educational curriculum specialist. Output valid JSON only."
        raw = self.gen._chat(system, [{"role": "user", "content": prompt}], 2000, cache_prefix=context)
        try:
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
        return []
