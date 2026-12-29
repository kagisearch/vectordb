"""Tests for loading and saving the memory file."""
# pylint: disable = missing-function-docstring, import-error

import os
import pickle
import stat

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


def test_failed_save_keeps_previous_data(tmp_path):
    path = tmp_path / "db.pkl"
    storage = Storage(str(path))
    storage.save_to_disk(DATA)

    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        storage.save_to_disk([{"memory": [], "metadata": [lambda: None]}])

    assert storage.load_from_disk() == DATA
    assert os.listdir(tmp_path) == ["db.pkl"]


def test_failed_replace_keeps_previous_data(tmp_path, monkeypatch):
    path = tmp_path / "db.pkl"
    storage = Storage(str(path))
    storage.save_to_disk(DATA)

    def fail(*_args):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        storage.save_to_disk([])

    assert storage.load_from_disk() == DATA
    assert os.listdir(tmp_path) == ["db.pkl"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions and symlinks")
def test_save_preserves_symlink_and_permissions(tmp_path):
    target = tmp_path / "real.pkl"
    link = tmp_path / "link.pkl"
    Storage(str(target)).save_to_disk([])
    target.chmod(0o600)
    link.symlink_to(target)

    Storage(str(link)).save_to_disk(DATA)

    assert link.is_symlink()
    assert Storage(str(target)).load_from_disk() == DATA
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="needs enforced POSIX permissions",
)
def test_save_to_read_only_file_raises_and_keeps_data(tmp_path):
    path = tmp_path / "db.pkl"
    Storage(str(path)).save_to_disk(DATA)
    path.chmod(0o444)

    with pytest.raises(PermissionError):
        Storage(str(path)).save_to_disk([])

    assert Storage(str(path)).load_from_disk() == DATA
    assert os.listdir(tmp_path) == ["db.pkl"]


def test_temp_file_is_created_next_to_memory_file(tmp_path, monkeypatch):
    path = tmp_path / "db.pkl"
    sources = []
    replace = os.replace

    def record(source, target):
        sources.append(source)
        replace(source, target)

    monkeypatch.setattr(os, "replace", record)
    Storage(path).save_to_disk(DATA)

    assert [os.path.dirname(s) for s in sources] == [os.path.realpath(tmp_path)]
    assert Storage(path).load_from_disk() == DATA
