"""Shim: the model lives in fpl_model_v2.py at the repo root (used by precompute.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpl_model_v2 import *  # noqa: E402,F401,F403
from fpl_model_v2 import _load_last_season  # noqa: E402,F401
