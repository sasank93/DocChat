"""Podcast script generator: transforms source documents into dynamic multi-host discussions.

Generates realistic dialogue (Alex & Sam) modeled after Google NotebookLM Audio Overviews.
Formats include Deep Dive, The Brief, The Critique, and The Debate.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Iterator

from .generator import Generator


@dataclass
class PodcastSegment:
    speaker: str  # "Alex" or "Sam"
    text: str
    emotion: str = "curious"  # "curious", "enthusiastic", "analytical", "intrigued", "thoughtful"


PODCAST_FORMATS = {
    "deep_dive": {
        "title": "Deep Dive (Two Hosts)",
        "description": "Lively, back-and-forth conversation where two hosts unpack, connect, and explore key topics.",
        "speakers": ["Alex", "Sam"],
    },
    "the_brief": {
        "title": "The Brief (Solo Host)",
        "description": "Crisp, fast-paced single host breakdown covering essential takeaways in under 2-3 minutes.",
        "speakers": ["Alex"],
    },
    "the_critique": {
        "title": "The Critique (Constructive Review)",
        "description": "Two hosts critically evaluate the arguments, methodology, strengths, and gaps.",
        "speakers": ["Alex", "Sam"],
    },
    "the_debate": {
        "title": "The Debate (Alternative Perspectives)",
        "description": "Two hosts champion contrasting views or trade-offs presented across the sources.",
        "speakers": ["Alex", "Sam"],
    },
}

SCRIPT_LENGTHS = {
    "short": {"words": 400, "tokens": 900, "turns": 8},
    "default": {"words": 900, "tokens": 1800, "turns": 16},
    "long": {"words": 1800, "tokens": 3200, "turns": 28},
}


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


class PodcastScriptGenerator:
    """Generates conversational podcast scripts from document collections."""

    def __init__(self, generator: Generator | None = None):
        self.gen = generator or Generator()

    def _build_context(self, doc_text: str) -> str:
        text = doc_text.strip()
        if not text:
            return ""
        return f"<documents>\n{text}\n</documents>"

    def generate_script(
        self,
        doc_text: str,
        format_type: str = "deep_dive",
        focus_prompt: str = "",
        length: str = "default",
    ) -> list[PodcastSegment]:
        """Generate a complete multi-host dialogue script."""
        if not doc_text.strip() or not self.gen.enabled:
            return []

        fmt = PODCAST_FORMATS.get(format_type, PODCAST_FORMATS["deep_dive"])
        len_cfg = SCRIPT_LENGTHS.get(length, SCRIPT_LENGTHS["default"])
        speakers = fmt["speakers"]

        if len(speakers) == 1:
            speaker_guidance = (
                f"You have one host: {speakers[0]}. Produce an energetic, engaging solo briefing."
            )
        else:
            speaker_guidance = (
                f"You have two co-hosts: {speakers[0]} and {speakers[1]}.\n"
                "- Alex: Curious, asks insightful questions, makes everyday analogies, connects dots.\n"
                "- Sam: Analytical, knowledgeable on technical details, grounds points in facts from the text.\n"
                "Create realistic chemistry: natural interruptions, verbal nods ('Right', 'Exactly', 'Wait, really?'), "
                "friendly banter, and dynamic give-and-take."
            )

        prompt = (
            f"Generate an engaging, high-production podcast dialogue script in '{format_type}' format.\n"
            f"Format details: {fmt['description']}\n\n"
            f"{speaker_guidance}\n\n"
            f"Target length: approximately {len_cfg['turns']} conversational turns (~{len_cfg['words']} words).\n"
            "All content must be grounded in the provided documents.\n"
        )
        if focus_prompt.strip():
            prompt += f"Special focus / theme requested by listener: {focus_prompt.strip()}\n"

        prompt += (
            "\nReturn ONLY a valid JSON array of dialogue segments with this exact structure:\n"
            "[\n"
            '  {"speaker": "Alex", "text": "Welcome to the deep dive! Today we are looking at...", "emotion": "enthusiastic"},\n'
            '  {"speaker": "Sam", "text": "Yeah, and what immediately stood out to me was...", "emotion": "intrigued"}\n'
            "]\n"
            "Allowed emotions: 'enthusiastic', 'curious', 'analytical', 'intrigued', 'thoughtful', 'playful'.\n"
            "Do NOT include markdown formatting around the JSON."
        )

        context = self._build_context(doc_text)
        system = "You are a world-class podcast writer and audio producer. Output raw JSON only."
        raw = ""
        try:
            raw = self.gen._chat(system, [{"role": "user", "content": prompt}], len_cfg["tokens"], cache_prefix=context)
        except Exception as e:
            print(f"[Podcast] LLM generation failed ({e}), falling back to extractive dialogue generator...")
            return self._extractive_script(doc_text, format_type)

        try:
            parsed = json.loads(_extract_json_block(raw))
            if isinstance(parsed, list):
                segments = []
                for item in parsed:
                    spk = str(item.get("speaker", "Alex")).strip()
                    txt = str(item.get("text", "")).strip()
                    emo = str(item.get("emotion", "curious")).strip().lower()
                    if txt:
                        segments.append(PodcastSegment(speaker=spk, text=txt, emotion=emo))
                if segments:
                    return segments
        except Exception:
            pass

        # Fallback if JSON parsing fails: generate a clean text transcript turn-by-turn
        fallback_segments = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("Alex:") or line.startswith("**Alex:**"):
                clean = re.sub(r"^\*?\*?Alex:\*?\*?\s*", "", line)
                fallback_segments.append(PodcastSegment(speaker="Alex", text=clean))
            elif line.startswith("Sam:") or line.startswith("**Sam:**"):
                clean = re.sub(r"^\*?\*?Sam:\*?\*?\s*", "", line)
                fallback_segments.append(PodcastSegment(speaker="Sam", text=clean))
        if fallback_segments:
            return fallback_segments
        return self._extractive_script(doc_text, format_type)

    def _extractive_script(self, doc_text: str, format_type: str = "deep_dive") -> list[PodcastSegment]:
        """Build an engaging two-host dialogue extracted directly from document text."""
        # Split sentences from document
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc_text) if len(s.strip()) > 30]
        pts = raw_sentences[:6] if raw_sentences else ["The uploaded material introduces important concepts."]
        
        segments = [
            PodcastSegment("Alex", "Welcome to today's DocChat audio overview! We're diving into the core takeaways from your uploaded materials.", "enthusiastic"),
            PodcastSegment("Sam", f"That's right, Alex. Looking across the documents, the primary foundation starts right here: {pts[0]}", "analytical"),
        ]
        if len(pts) > 1:
            segments.append(PodcastSegment("Alex", f"What stood out to me was how that connects to the next point: {pts[1]}", "curious"))
        if len(pts) > 2:
            segments.append(PodcastSegment("Sam", f"Exactly. The material specifically highlights that {pts[2]}", "thoughtful"))
        if len(pts) > 3:
            segments.append(PodcastSegment("Alex", f"And when you look at the real-world implications: {pts[3]} That's a critical detail.", "intrigued"))
        if len(pts) > 4:
            segments.append(PodcastSegment("Sam", f"To wrap up, the overarching conclusion is clear: {pts[4]}", "analytical"))
        else:
            segments.append(PodcastSegment("Sam", "That covers the central themes. It's a clean, cohesive breakdown of the source text.", "analytical"))
        segments.append(PodcastSegment("Alex", "Thanks for tuning in to this DocChat deep dive. Be sure to check the cited passages for full details!", "enthusiastic"))
        return segments

    def script_to_text(self, segments: list[PodcastSegment]) -> str:
        """Format segments as a clean, readable text transcript."""
        lines = []
        for s in segments:
            lines.append(f"**{s.speaker}** ({s.emotion}):\n{s.text}\n")
        return "\n".join(lines)

    def estimate_duration_minutes(self, segments: list[PodcastSegment]) -> float:
        """Estimate spoken duration in minutes at standard speaking rate (150 words/min)."""
        total_words = sum(len(s.text.split()) for s in segments)
        return round(total_words / 150.0, 1)
