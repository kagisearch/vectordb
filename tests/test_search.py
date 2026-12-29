"""Tests for the number of results returned by Memory.search."""
# pylint: disable = missing-function-docstring, import-error, too-few-public-methods

import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vectordb import Memory, vector_search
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


class FakeMRPTIndex:
    """Stands in for mrpt, whose exact_search returns Euclidean (not squared) distances."""

    def __init__(self, vectors):
        self.vectors = vectors

    def exact_search(self, query, k, return_distances):
        assert return_distances
        distances = np.linalg.norm(self.vectors - query[..., None, :], axis=-1)
        indices = np.argsort(distances, axis=-1, kind="stable")[..., :k]
        return indices, np.take_along_axis(distances, indices, axis=-1)


@pytest.mark.parametrize("query", [[0.0, 0.0], [[0.0, 0.0], [5.2, 0.0]]])
def test_mrpt_and_faiss_return_the_same_distances(monkeypatch, query):
    fake_mrpt = SimpleNamespace(MRPTIndex=FakeMRPTIndex)
    monkeypatch.setattr(vector_search, "mrpt", fake_mrpt, raising=False)
    vectors = np.array([[1, 0], [2, 0], [4, 0], [7, 0]], dtype=np.float32)
    query = np.array(query, dtype=np.float32)

    indices, distances = vector_search.VectorSearch.run_mrpt(query, vectors, 3)
    expected_indices, expected_distances = vector_search.VectorSearch.run_faiss(query, vectors, 3)

    assert list(indices) == list(expected_indices)
    assert np.allclose(distances, expected_distances)


def test_vectors_faiss_cannot_rank_are_dropped():
    vectors = [[1.0, 0.0], [float("nan"), 0.0]]
    results = vector_search.VectorSearch.search_vectors([1.0, 0.0], vectors, 2)
    assert [index for index, _ in results] == [0]


@pytest.mark.parametrize("platform, expected", [("darwin", 1), ("linux", 3)])
@pytest.mark.parametrize("fails", [False, True])
def test_faiss_uses_one_thread_only_on_macos(monkeypatch, platform, expected, fails):
    faiss = vector_search.faiss
    used = []

    class RecordingIndex:
        """Records the Faiss thread count during a search."""

        def __init__(self, _size):
            pass

        def add(self, _vectors):
            pass

        def search(self, _query, _k):
            used.append(faiss.omp_get_max_threads())
            if fails:
                raise RuntimeError("search failed")
            return np.array([[1.0]]), np.array([[0]])

    monkeypatch.setattr(vector_search.sys, "platform", platform)
    monkeypatch.setattr(faiss, "IndexFlatL2", RecordingIndex)
    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(3)
    try:
        if fails:
            with pytest.raises(RuntimeError):
                vector_search.VectorSearch.search_vectors([0.0], [[1.0]], 1)
        else:
            vector_search.VectorSearch.search_vectors([0.0], [[1.0]], 1)
        assert used == [expected]
        assert faiss.omp_get_max_threads() == 3
    finally:
        faiss.omp_set_num_threads(before)


def test_missing_mrpt_is_silent(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mrpt", None)
    module = runpy.run_path(vector_search.__file__)
    assert module["mrpt"] is None
    assert capsys.readouterr().out == ""
