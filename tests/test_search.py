"""Tests for the number of results returned by Memory.search."""
# pylint: disable = missing-function-docstring, import-error, too-few-public-methods

import pytest

from vectordb import Memory
from vectordb.embedding import BaseEmbedder


class LengthEmbedder(BaseEmbedder):
    """Deterministic embedder: distance depends only on text length."""

    def embed_text(self, chunks):
        return [[float(len(chunk)), 1.0] for chunk in chunks]


@pytest.mark.parametrize("query", ["a", ["a", "bb"]])
@pytest.mark.parametrize("batch_results", ["flatten", "diverse"])
def test_top_n_larger_than_memory_returns_each_chunk_once(query, batch_results):
    memory = Memory(embeddings=LengthEmbedder())
    memory.save(["a", "bb"])
    results = memory.search(query, top_n=5, batch_results=batch_results)
    assert sorted(r["chunk"] for r in results) == ["a", "bb"]


def test_top_n_smaller_than_memory_limits_results():
    memory = Memory(embeddings=LengthEmbedder())
    memory.save(["a", "bb", "ccc"])
    results = memory.search("a", top_n=2)
    assert [r["chunk"] for r in results] == ["a", "bb"]
