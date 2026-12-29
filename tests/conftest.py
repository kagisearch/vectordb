"""Stubs the model backends, which are large and not needed by these tests."""

import sys
from unittest.mock import MagicMock

sys.modules["tensorflow_hub"] = MagicMock()
sys.modules["sentence_transformers"] = MagicMock()
