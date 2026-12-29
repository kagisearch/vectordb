"""Stubs sentence_transformers, which is large and not needed by these tests."""

import sys
from unittest.mock import MagicMock

sys.modules["sentence_transformers"] = MagicMock()
