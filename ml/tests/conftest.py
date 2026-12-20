"""Lets the tests import the ml/ modules (and, through ml/paths.py, laptop/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402,F401
