from rag.extractive import (best_per_passage, best_sentences, format_answer,
                            highlight_html, split_sentences)

TEXT_A = ("Cats are small carnivorous mammals that purr when content. "
          "Dogs are loyal animals that have been companions for thousands of years.")
TEXT_B = ("Python is a popular programming language for data science. "
          "Cats are small carnivorous mammals that purr when content.")  # repeats a sentence


def test_split_sentences_drops_fragments():
    assert split_sentences("Hi. This sentence is long enough to keep.") == [
        "This sentence is long enough to keep."
    ]


def test_best_sentences_pick_relevant_and_dedupe(embedder):
    picked = best_sentences(embedder, "Why do cats purr?", [(1, TEXT_A), (2, TEXT_B)], n=3, min_score=0.1)
    sentences = [s for s, _, _ in picked]
    assert sentences[0].startswith("Cats are small")
    assert len(sentences) == len(set(sentences))  # the repeated sentence appears once
    assert not any("Python" in s for s in sentences[:1])


def test_best_sentences_respect_min_score(embedder):
    assert best_sentences(embedder, "quantum chromodynamics", [(1, TEXT_A)], min_score=0.2) == []
    assert best_sentences(embedder, "anything", [(1, "short")]) == []


def test_format_answer_includes_citations(embedder):
    out = format_answer(best_sentences(embedder, "cats purr", [(1, TEXT_A)], min_score=0.1))
    assert "[1]" in out and out.startswith("Here is what your documents say")
    assert format_answer([]) == ""


def test_best_per_passage_gives_one_sentence_each(embedder):
    best = best_per_passage(embedder, "python data science", [(1, TEXT_A), (2, TEXT_B)])
    assert set(best) == {1, 2}
    assert best[2].startswith("Python")


def test_highlight_marks_sentence_and_escapes_html():
    text = "Intro line here. <script>alert(1)</script> is the important sentence. Tail."
    out = highlight_html(text, "<script>alert(1)</script> is the important sentence.")
    assert "<mark>&lt;script&gt;alert(1)&lt;/script&gt; is the important sentence.</mark>" in out
    assert "<script>" not in out


def test_highlight_without_match_is_just_escaped_text():
    assert highlight_html("a < b", "") == "a &lt; b"
    assert highlight_html("plain text", "not in text") == "plain text"
