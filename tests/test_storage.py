"""Tests for loading and saving the memory file."""
# pylint: disable = missing-function-docstring, import-error

import pickle

import pytest

from vectordb.storage import Storage

DATA = [{"memory": [], "metadata": [{"id": "A"}]}]


def test_empty_file_loads_as_no_data(tmp_path):
    path = tmp_path / "db.pkl"
    path.touch()
    assert Storage(str(path)).load_from_disk() == []


def test_truncated_file_raises(tmp_path):
    path = tmp_path / "db.pkl"
    path.write_bytes(pickle.dumps(DATA)[:-5])
    with pytest.raises((EOFError, pickle.UnpicklingError)):
        Storage(str(path)).load_from_disk()
