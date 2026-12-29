"""Tests for sliding window chunking."""
# pylint: disable = missing-function-docstring, import-error

import pytest

from vectordb.chunking import Chunker


@pytest.mark.parametrize("overlap", [4, 5, -2])
def test_invalid_overlap_raises(overlap):
    with pytest.raises(ValueError, match="smaller than"):
        Chunker({"mode": "sliding_window", "window_size": 4, "overlap": overlap})


@pytest.mark.parametrize("length", range(1, 15))
def test_chunks_cover_every_token(length):
    words = [str(i) for i in range(length)]
    chunks = Chunker({"mode": "sliding_window", "window_size": 4, "overlap": 1})(" ".join(words))
    assert [w for w in words if not any(w in c.split() for c in chunks)] == []
