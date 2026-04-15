"""Local configuration helpers for the standalone autoshift package."""

from __future__ import annotations

import os
from pathlib import Path

SHOTFILE_BASE_KEY = "AUTOSHIFT_EDGE_DIAGNOSTICS_SHOTFILE_BASE"
DEFAULT_SHOTFILE_BASE = "/shares/experiments/aug-shotfiles"


def get_shotfile_base_path() -> Path:
    """Return the base path for AUG shotfiles."""
    env_path = os.environ.get(SHOTFILE_BASE_KEY)
    return Path(env_path) if env_path else Path(DEFAULT_SHOTFILE_BASE)


def get_project_root() -> Path:
    """Return the standalone project root."""
    return Path(__file__).resolve().parents[2]
