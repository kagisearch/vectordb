"""Tests for returning the text around a search result."""
# pylint: disable = missing-function-docstring, import-error, too-few-public-methods

import pickle

import pytest

from vectordb import Memory
from vectordb.embedding import BaseEmbedder

SLIDING = {"mode": "sliding_window", "window_size": 4, "overlap": 1}
PARAGRAPH = {"mode": "paragraph"}


class MarkerEmbedder(BaseEmbedder):
    """Places chunks containing the marker "x" at the query, and all others far away."""

    def embed_text(self, chunks):
        return [[0.0 if "x" in chunk.split() else 9.0, 1.0] for chunk in chunks]


def search(texts, strategy, **kwargs):
    memory = Memory(chunking_strategy=strategy, embeddings=MarkerEmbedder())
    memory.save(texts, [{"id": i} for i in range(len(texts))])
    return memory.search("x", top_n=1, **kwargs)[0]


def test_result_has_no_context_by_default():
    assert set(search(["a\n\nx\n\nb"], PARAGRAPH)) == {"chunk", "metadata", "distance"}


@pytest.mark.parametrize(
    "context, expected",
    [(1, "b\n\nx\n\nc"), (2, "a\n\nb\n\nx\n\nc\n\nd"), (99, "a\n\nb\n\nx\n\nc\n\nd")],
)
def test_context_adds_chunks_on_both_sides_and_keeps_the_match(context, expected):
    result = search(["a\n\nb\n\nx\n\nc\n\nd"], PARAGRAPH, context=context)
    assert result["chunk"] == "x"
    assert result["context"] == expected


@pytest.mark.parametrize("text", ["x\n\nafter", "before\n\nx"])
def test_context_does_not_cross_into_other_texts(text):
    result = search(["previous", text, "next"], PARAGRAPH, context=5)
    assert result["metadata"] == {"id": 1}
    assert result["context"] == text


@pytest.mark.parametrize("overlap", [0, 1, 3])
@pytest.mark.parametrize("length", [5, 9, 14])
def test_sliding_window_context_restores_the_original_text(overlap, length):
    text = " ".join("x" if i == length // 2 else f"w{i}" for i in range(length))
    strategy = {"mode": "sliding_window", "window_size": 4, "overlap": overlap}
    assert search(["other text", text, "more text"], strategy, context=99)["context"] == text


def test_sliding_window_keeps_words_the_author_repeated():
    text = "a a a a a a x a a a a a a"
    assert search([text], SLIDING, context=99)["context"] == text


def test_paragraphs_with_equal_words_are_not_merged():
    assert search(["yes\n\nyes x"], PARAGRAPH, context=1)["context"] == "yes\n\nyes x"


@pytest.mark.parametrize(
    "saved_with, text",
    [
        ({"mode": "sliding_window", "window_size": 4, "overlap": 0}, "a b c d c d x y"),
        ({"mode": "sliding_window", "window_size": 4, "overlap": 1}, "a b c d e x g h i j"),
        (PARAGRAPH, "a\n\nb\n\nx"),
    ],
)
def test_context_uses_the_chunking_the_text_was_saved_with(tmp_path, saved_with, text):
    path = str(tmp_path / "db.pkl")
    Memory(path, saved_with, MarkerEmbedder()).save(text)
    other = {"mode": "sliding_window", "window_size": 4, "overlap": 2}
    result = Memory(path, other, MarkerEmbedder()).search("x", top_n=1, context=99)[0]
    assert result["context"] == text


@pytest.mark.parametrize("strategy, expected", [(SLIDING, "a b b x"), (PARAGRAPH, "a b\n\nb x")])
def test_context_of_files_from_older_versions_keeps_all_words(tmp_path, strategy, expected):
    path = tmp_path / "db.pkl"
    entries = [
        {"chunk": chunk, "embedding": [0.0, 1.0], "metadata_index": 0, "text_index": 0}
        for chunk in ("a b", "b x")
    ]
    path.write_bytes(pickle.dumps([{"memory": entries, "metadata": [{}]}]))
    result = Memory(str(path), strategy, MarkerEmbedder()).search("x", top_n=1, context=1)[0]
    assert result["context"] == expected


@pytest.mark.parametrize("query", ["x", None])
def test_context_with_metadata_filter(query):
    memory = Memory(chunking_strategy=PARAGRAPH, embeddings=MarkerEmbedder())
    memory.save(["x\n\nq", "x\n\nb", "x\n\nz"], [{"id": 0}, {"id": 1}, {"id": 2}])
    results = memory.search(query, top_n=1, metadata={"id": 1}, context=1)
    assert [r["context"] for r in results] == ["x\n\nb"]


def test_negative_context_raises():
    with pytest.raises(ValueError, match="context"):
        search(["x"], PARAGRAPH, context=-1)
