"""Tests for reopening a persisted Memory."""
# pylint: disable = missing-function-docstring, import-error, redefined-outer-name, too-few-public-methods

import pickle

import pytest

from vectordb import Memory
from vectordb.embedding import BaseEmbedder


class LengthEmbedder(BaseEmbedder):
    """Deterministic embedder: distance depends only on text length."""

    def embed_text(self, chunks):
        return [[float(len(chunk)), 1.0] for chunk in chunks]


@pytest.fixture
def open_memory(tmp_path):
    path = str(tmp_path / "db.pkl")
    return lambda: Memory(memory_file=path, embeddings=LengthEmbedder())


def found(memory, **kwargs):
    results = memory.search("a", top_n=len(memory.memory), **kwargs)
    return {r["chunk"]: r["metadata"] for r in results}


def test_open_and_save_with_empty_file(tmp_path):
    path = tmp_path / "db.pkl"
    path.touch()
    Memory(str(path), embeddings=LengthEmbedder()).save("a", {"id": "A"})
    assert found(Memory(str(path), embeddings=LengthEmbedder())) == {"a": {"id": "A"}}


def test_reopened_memory_keeps_metadata_aligned(open_memory):
    expected = {}
    for text in ("a", "bb", "ccc"):
        open_memory().save(text, {"id": text})
        expected[text] = {"id": text}
    assert found(open_memory()) == expected


def test_reopened_memory_keeps_texts_distinct_in_unique_search(open_memory):
    open_memory().save("a", {"id": "A"})
    open_memory().save("bb", {"id": "B"})
    assert found(open_memory(), unique=True) == {"a": {"id": "A"}, "bb": {"id": "B"}}


def test_reopen_after_saving_more_metadata_than_texts(open_memory):
    open_memory().save("a", [{"id": "A"}, {"id": "unused"}])
    open_memory().save("bb", {"id": "B"})
    assert found(open_memory(), unique=True) == {"a": {"id": "A"}, "bb": {"id": "B"}}


def test_clear_then_reopen_and_save(open_memory):
    memory = open_memory()
    memory.save("a", {"id": "A"})
    memory.clear()
    assert open_memory().memory == []

    open_memory().save("bb", {"id": "B"})
    assert found(open_memory()) == {"bb": {"id": "B"}}


def test_save_after_clear_on_same_instance(open_memory):
    memory = open_memory()
    memory.save("a", {"id": "A"})
    memory.clear()
    memory.save("bb", {"id": "B"})
    assert found(memory) == {"bb": {"id": "B"}}


@pytest.mark.parametrize(
    "old_data",
    [
        [{"chunk": "a", "embedding": [1.0, 1.0], "metadata": {}}],
        [{"chunk": "a"}, {"chunk": "b"}, {"chunk": "c"}],
        [[{"chunk": "a", "metadata_index": 0}], [{}]],
    ],
)
def test_unsupported_file_format_raises_and_keeps_file(tmp_path, old_data):
    path = tmp_path / "db.pkl"
    path.write_bytes(pickle.dumps(old_data))
    with pytest.raises(ValueError, match="format"):
        Memory(str(path), embeddings=LengthEmbedder())
    assert pickle.loads(path.read_bytes()) == old_data
