"""Tests for searching, deleting and updating by metadata."""
# pylint: disable = missing-function-docstring, import-error, redefined-outer-name, too-few-public-methods

import json
import pickle

import pytest

from vectordb import Memory
from vectordb.embedding import BaseEmbedder


class LengthEmbedder(BaseEmbedder):
    """Deterministic embedder: distance depends only on text length."""

    fail = False

    def embed_text(self, chunks):
        if self.fail:
            raise RuntimeError("embedding failed")
        return [[float(len(chunk)), 1.0] for chunk in chunks]


@pytest.fixture
def open_memory(tmp_path):
    path = str(tmp_path / "db.pkl")
    return lambda: Memory(
        memory_file=path,
        chunking_strategy={"mode": "paragraph"},
        embeddings=LengthEmbedder(),
    )


@pytest.fixture
def memory(open_memory):
    result = open_memory()
    result.save(
        ["a\n\naa", "bbb", "cccc"],
        [{"path": "a", "kind": "x"}, {"path": "b", "kind": "x"}, {"path": "c", "kind": "y"}],
    )
    return result


def contents(memory):
    metadata = memory.metadata_memory
    return [(e["chunk"], metadata[e["metadata_index"]]["path"]) for e in memory.memory]


ALL = [("a", "a"), ("aa", "a"), ("bbb", "b"), ("cccc", "c")]


def test_search_filters_before_ranking(memory):
    results = memory.search("a", top_n=1, metadata={"kind": "y"})
    assert [r["chunk"] for r in results] == ["cccc"]


def test_search_requires_all_metadata_keys_to_match(memory):
    assert memory.search("a", metadata={"kind": "x", "path": "c"}) == []
    assert [r["chunk"] for r in memory.search("a", metadata={"kind": "x", "path": "b"})] == ["bbb"]


@pytest.mark.parametrize("query", [None, ""])
def test_search_by_metadata_only(memory, query):
    results = memory.search(query, metadata={"path": "a"})
    assert results == [
        {"chunk": "a", "metadata": {"path": "a", "kind": "x"}, "distance": None},
        {"chunk": "aa", "metadata": {"path": "a", "kind": "x"}, "distance": None},
    ]


def test_search_by_metadata_only_honours_unique_and_top_n(memory):
    results = memory.search(None, top_n=2, unique=True, metadata={"kind": "x"})
    assert [r["chunk"] for r in results] == ["a", "bbb"]


def test_search_without_query_or_metadata_raises(memory):
    with pytest.raises(ValueError):
        memory.search(None)


def test_non_dict_and_missing_metadata_do_not_match():
    memory = Memory(embeddings=LengthEmbedder())
    memory.save(["a", "bb"], ["just a string"])
    assert memory.search(None, metadata={"path": None}) == []


def test_delete_persists_and_keeps_other_metadata_aligned(memory, open_memory):
    assert memory.delete({"path": "b"}) == 1
    expected = [("a", "a"), ("aa", "a"), ("cccc", "c")]
    assert contents(memory) == expected
    assert contents(open_memory()) == expected
    assert len(open_memory().metadata_memory) == 2


def test_save_after_delete_keeps_texts_distinct(memory, open_memory):
    memory.delete({"path": "a"})
    memory.save("ddddd", {"path": "d", "kind": "x"})
    results = open_memory().search("a", unique=True, metadata={"kind": "x"})
    assert [r["metadata"]["path"] for r in results] == ["b", "d"]


def test_delete_without_match_changes_nothing(memory, open_memory):
    assert memory.delete({"path": "missing"}) == 0
    assert contents(open_memory()) == ALL


@pytest.mark.parametrize("bad", [{}, None])
def test_delete_and_update_reject_empty_filter(memory, bad):
    with pytest.raises(ValueError):
        memory.delete(bad)
    with pytest.raises(ValueError):
        memory.update(bad, "new", {"path": "n"})
    assert contents(memory) == ALL


def test_update_replaces_matching_texts(memory, open_memory):
    memory.update({"path": "a"}, "new", {"path": "a", "kind": "z"})
    expected = [("bbb", "b"), ("cccc", "c"), ("new", "a")]
    assert contents(memory) == expected
    assert contents(open_memory()) == expected


def test_update_without_match_raises(memory):
    with pytest.raises(ValueError):
        memory.update({"path": "missing"}, "new", {"path": "missing"})
    assert contents(memory) == ALL


def break_embedder(memory, _monkeypatch):
    memory.embedder.fail = True


def break_disk(_memory, monkeypatch):
    def fail(*_args):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)


@pytest.mark.parametrize(
    "break_it, operation",
    [
        (break_embedder, "save"),
        (break_embedder, "update"),
        (break_disk, "save"),
        (break_disk, "update"),
        (break_disk, "delete"),
        (break_disk, "clear"),
    ],
)
def test_failed_change_leaves_memory_and_file_unchanged(
    memory, open_memory, monkeypatch, break_it, operation
):
    calls = {
        "save": lambda: memory.save("new", {"path": "n"}),
        "update": lambda: memory.update({"path": "a"}, "new", {"path": "a"}),
        "delete": lambda: memory.delete({"path": "a"}),
        "clear": memory.clear,
    }
    with monkeypatch.context() as patch:
        break_it(memory, patch)
        with pytest.raises((RuntimeError, OSError)):
            calls[operation]()
    memory.embedder.fail = False

    assert contents(memory) == ALL
    assert contents(open_memory()) == ALL

    memory.save("ddddd", {"path": "d"})
    assert contents(open_memory()) == ALL + [("ddddd", "d")]


def test_save_does_not_modify_callers_metadata_list():
    memory = Memory(embeddings=LengthEmbedder())
    metadata = [{"path": "a"}]
    memory.save(["a", "bb"], metadata)
    assert metadata == [{"path": "a"}]


@pytest.mark.parametrize("top_n", [0, -1])
def test_top_n_below_one_raises(memory, top_n):
    with pytest.raises(ValueError, match="top_n"):
        memory.search("a", top_n=top_n)
    with pytest.raises(ValueError, match="top_n"):
        memory.search(None, top_n=top_n, metadata={"kind": "x"})


def test_search_by_metadata_only_limits_results(memory):
    results = memory.search(None, top_n=1, unique=True, metadata={"kind": "x"})
    assert [r["chunk"] for r in results] == ["a"]


def test_metadata_without_chunks_is_not_stored(memory):
    memory.save(["\n\n", "ddddd"], [{"path": "empty"}, {"path": "d"}, {"path": "extra"}])
    assert contents(memory) == ALL + [("ddddd", "d")]
    assert memory.delete({"path": "empty"}) == 0
    assert memory.delete({"path": "extra"}) == 0


def test_save_after_delete_and_reopen_keeps_texts_distinct(memory, open_memory):
    memory.delete({"path": "a"})
    open_memory().save("ddddd", {"path": "d"})
    results = open_memory().search("a", unique=True)
    assert [r["metadata"]["path"] for r in results] == ["b", "c", "d"]


def test_unhashable_and_scalar_metadata_do_not_break_filtering():
    memory = Memory(embeddings=LengthEmbedder())
    memory.save(["a", "bb"], [5, {"tags": ["x"]}])
    assert [r["chunk"] for r in memory.search(None, metadata={"tags": ["x"]})] == ["bb"]


def test_tuples_are_treated_as_lists():
    memory = Memory(embeddings=LengthEmbedder())
    memory.save(("a", "bb"), ({"path": "a"}, {"path": "b"}))
    assert contents(memory) == [("a", "a"), ("bb", "b")]
    assert [r["chunk"] for r in memory.search(("a", "bb"), top_n=2)] == ["a", "bb"]


def test_empty_query_list_returns_no_results(memory):
    assert memory.search([]) == []


def test_results_are_json_serializable(memory):
    assert json.loads(json.dumps(memory.search("a", top_n=1)))[0]["distance"] == 0.0


def test_unused_metadata_in_older_files_does_not_count_as_a_text(tmp_path):
    path = tmp_path / "db.pkl"
    entry = {"chunk": "a", "embedding": [1.0, 1.0], "metadata_index": 0, "text_index": 0}
    data = {"memory": [entry], "metadata": [{"path": "a"}, {"path": "unused"}]}
    path.write_bytes(pickle.dumps([data]))
    memory = Memory(str(path), embeddings=LengthEmbedder())

    assert memory.delete({"path": "unused"}) == 0
    with pytest.raises(ValueError, match="No text matches"):
        memory.update({"path": "unused"}, "new", {"path": "new"})
    assert contents(memory) == [("a", "a")]


@pytest.mark.parametrize("chunking_strategy", [None, {"mode": "paragraph"}])
def test_blank_text_is_not_searchable(chunking_strategy):
    memory = Memory(chunking_strategy=chunking_strategy, embeddings=LengthEmbedder())
    memory.save(
        ["", " \n\t", "useful"],
        [{"path": "empty"}, {"path": "whitespace"}, {"path": "content"}],
    )
    assert [result["chunk"] for result in memory.search("useful")] == ["useful"]
    assert memory.search(None, metadata={"path": "empty"}) == []
    assert memory.search(None, metadata={"path": "whitespace"}) == []
    assert memory.delete({"path": "whitespace"}) == 0
