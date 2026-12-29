"""Tests for loading the TensorFlow based models."""
# pylint: disable = missing-function-docstring, import-error

import sys
from unittest.mock import MagicMock

import pytest

from vectordb.embedding import Embedder


@pytest.mark.parametrize("model", ["fast", "multilingual"])
def test_missing_tensorflow_names_the_extra_to_install(monkeypatch, model):
    monkeypatch.setitem(sys.modules, "tensorflow_hub", None)
    with pytest.raises(ImportError, match=r"vectordb2\[tensorflow\]"):
        Embedder(model)


@pytest.mark.parametrize("model", ["normal", "some/custom-model"])
def test_other_models_do_not_need_tensorflow(monkeypatch, model):
    monkeypatch.setitem(sys.modules, "tensorflow_hub", None)
    monkeypatch.setitem(sys.modules, "tensorflow_text", None)
    assert Embedder(model).sbert


@pytest.mark.parametrize("model", ["fast", "multilingual"])
def test_tensorflow_models_load_from_full_url(monkeypatch, model):
    hub = MagicMock()
    monkeypatch.setitem(sys.modules, "tensorflow_hub", hub)
    monkeypatch.setitem(sys.modules, "tensorflow_text", MagicMock())
    Embedder(model)
    assert hub.load.call_args[0][0].startswith("https://tfhub.dev/google/")


def test_loading_a_model_prints_nothing(capsys):
    Embedder("normal")
    assert capsys.readouterr().out == ""
