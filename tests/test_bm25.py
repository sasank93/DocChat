from rag.bm25 import BM25, tokenize

DOCS = [
    "FAISS stores vectors and finds the nearest ones quickly.",
    "Cooking pasta needs salted boiling water and patience.",
    "The quick brown fox jumps over the lazy dog near the river.",
    "Vectors and embeddings capture meaning, vectors vectors vectors.",
]


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("The chunks are overlapping") == ["chunk", "overlapping"]
    assert tokenize("Why do queries matter?") == ["query", "matter"]


def test_rare_exact_term_finds_its_chunk():
    bm = BM25(DOCS)
    assert bm.search("FAISS", 3)[0][0] == 0


def test_no_matching_words_returns_nothing():
    bm = BM25(DOCS)
    assert bm.search("quantum chromodynamics", 3) == []
    assert bm.search("the of and", 3) == []  # only stop words


def test_rare_words_outweigh_common_words():
    bm = BM25(DOCS)
    assert bm.idf["faiss"] > bm.idf["vector"]


def test_rare_word_beats_repeated_common_word_in_ranking():
    docs = ["vector vector vector vector", "faiss", "vector", "vector alpha", "vector beta", "gamma delta"]
    scores = BM25(docs).scores("vector faiss")
    assert scores[1] > scores[0]  # one mention of the rare word beats four of the common one


def test_term_frequency_saturates():
    bm = BM25(DOCS)
    scores = bm.scores("vectors")
    assert scores[3] > scores[0] > 0  # more mentions score higher...
    assert scores[3] < scores[0] * 4  # ...but not linearly (k1 saturation)


def test_coverage_is_share_of_query_words_present():
    bm = BM25(DOCS)
    assert bm.coverage("FAISS vectors", 0) == 1.0
    assert bm.coverage("FAISS pasta", 0) == 0.5
    assert bm.coverage("the of", 0) == 0.0
