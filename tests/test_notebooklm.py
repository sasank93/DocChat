"""Tests for NotebookLM features: Studio, Podcast, Study Guide, Suggestions, and Notes."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from rag.notes import Note, NotesManager
from rag.podcast import PodcastScriptGenerator, PodcastSegment
from rag.studyguide import Flashcard, QuizQuestion, StudyGuideGenerator
from rag.suggestions import QuestionSuggester
from rag.summaries import StudioGenerator
from rag.tts import TTSEngine, available as tts_available


class FakeGenerator:
    """Mock generator that returns controlled responses."""

    def __init__(self, reply: str = ""):
        self.reply = reply
        self.preference = "fake"

    @property
    def enabled(self) -> bool:
        return True

    @property
    def provider(self) -> str:
        return "fake"

    def _chat(self, system: str, messages: list[dict], max_tokens: int, cache_prefix: str | None = None) -> str:
        return self.reply

    def _stream_chat(self, system: str, messages: list[dict], max_tokens: int, cache_prefix: str | None = None):
        yield self.reply


def test_notes_manager_lifecycle(tmp_path):
    mgr = NotesManager(tmp_path)
    assert len(mgr.list_notes()) == 0

    # Add note
    n1 = mgr.add_note("Intro", "Notes on RAG architecture", category="note", tags=["rag"])
    assert n1.title == "Intro"
    assert len(mgr.list_notes()) == 1

    # Pin answer
    n2 = mgr.pin_chat_answer("What is BM25?", "BM25 is a keyword ranking function.", sources=["nlp.txt"])
    assert n2.pinned is True
    assert n2.category == "pinned_answer"
    assert len(mgr.list_notes()) == 2

    # Pinned comes first
    notes = mgr.list_notes()
    assert notes[0].id == n2.id

    # Toggle pin
    mgr.toggle_pin(n1.id)
    assert mgr._notes[n1.id].pinned is True

    # Export markdown
    md = mgr.export_markdown()
    assert "Research Notes" in md
    assert "Intro" in md
    assert "What is BM25?" in md

    # Delete
    assert mgr.delete_note(n1.id) is True
    assert len(mgr.list_notes()) == 1


def test_studio_generator_mocked():
    gen = FakeGenerator("This is an executive summary of the document.")
    studio = StudioGenerator(gen)

    # Empty doc
    assert "No document text" in studio.generate("", "brief")

    # Generate
    res = studio.generate("Sample document content about machine learning.", "brief")
    assert "executive summary" in res

    # Stream
    pieces = list(studio.generate_stream("Sample content", "outline"))
    assert len(pieces) > 0


def test_studyguide_flashcards_parsing():
    json_reply = json.dumps([
        {"front": "What is Precision?", "back": "TP / (TP + FP)", "difficulty": "medium", "source": "eval.txt"},
        {"front": "What is Recall?", "back": "TP / (TP + FN)", "difficulty": "medium", "source": "eval.txt"}
    ])
    gen = FakeGenerator(f"```json\n{json_reply}\n```")
    sg = StudyGuideGenerator(gen)

    cards = sg.generate_flashcards("dummy text", count=2)
    assert len(cards) == 2
    assert cards[0].front == "What is Precision?"
    assert "TP / (TP + FP)" in cards[0].back


def test_studyguide_quiz_parsing():
    quiz_reply = json.dumps([
        {
            "question": "What does RRF stand for?",
            "options": ["Reciprocal Rank Fusion", "Rapid Response Format", "Rare Ratio Filter", "Random Recursive Forest"],
            "correct": 0,
            "explanation": "RRF combines rankings by reciprocal scores."
        }
    ])
    gen = FakeGenerator(quiz_reply)
    sg = StudyGuideGenerator(gen)

    quiz = sg.generate_quiz("dummy text", count=1)
    assert len(quiz) == 1
    assert quiz[0].correct == 0
    assert "Reciprocal Rank Fusion" in quiz[0].options[0]


def test_podcast_script_generation():
    script_reply = json.dumps([
        {"speaker": "Alex", "text": "Welcome to the show!", "emotion": "enthusiastic"},
        {"speaker": "Sam", "text": "Today we dive into RAG pipelines.", "emotion": "curious"}
    ])
    gen = FakeGenerator(script_reply)
    pod = PodcastScriptGenerator(gen)

    segments = pod.generate_script("dummy document content", format_type="deep_dive")
    assert len(segments) == 2
    assert segments[0].speaker == "Alex"
    assert segments[1].speaker == "Sam"

    transcript = pod.script_to_text(segments)
    assert "Alex" in transcript
    assert "Sam" in transcript
    assert pod.estimate_duration_minutes(segments) >= 0.0


def test_question_suggester():
    reply = json.dumps(["What is BM25?", "How does hybrid search work?"])
    gen = FakeGenerator(reply)
    sug = QuestionSuggester(gen)

    starters = sug.starter_questions("some docs")
    assert len(starters) == 2
    assert starters[0] == "What is BM25?"

    followups = sug.followup_questions("What is RAG?", "RAG combines search with generation.")
    assert len(followups) == 2


def test_tts_engine_structure():
    engine = TTSEngine()
    assert engine.voice_for("Alex") == "en-US-GuyNeural"
    assert engine.voice_for("Sam") == "en-US-JennyNeural"
    assert engine.voice_for("unknown") == "en-US-GuyNeural"
