"""Small local shotfile access helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Union

try:
    import aug_sfutils.sfread as sfread
except ImportError:  # pragma: no cover - optional AUG runtime dependency
    sfread = None

from .config import get_shotfile_base_path


def find_latest_edition(shot: int, diag: str, user: str = "augd") -> tuple[int, Path]:
    """Locate the highest-edition shotfile path for a diagnostic."""
    base_path = get_shotfile_base_path()
    diag_path = base_path / user / diag / f"{str(shot)[:2]}"
    matches = list(diag_path.glob(f"{shot}*"))
    if not matches:
        raise FileNotFoundError(f"No shotfiles found under {diag_path} for {user}:{diag}:{shot}")

    editions: list[tuple[int, Path]] = []
    for match in matches:
        parsed = re.match(rf"^{shot}(?:\.(\d+))?$", match.name)
        if parsed:
            edition = int(parsed.group(1)) if parsed.group(1) else 0
            editions.append((edition, match))

    if not editions:
        raise FileNotFoundError(f"No edition-like files found under {diag_path} for {user}:{diag}:{shot}")
    return max(editions, key=lambda item: item[0])


def open_reader(path: Union[str, Path]) -> Any:
    """Open a shotfile reader for an explicit path."""
    if sfread is None:
        raise ImportError("aug_sfutils is required for shotfile access.")
    path = Path(path)
    reader = sfread.SFREAD(sf=str(path))
    if not getattr(reader, "status", False):
        raise FileNotFoundError(f"Could not open shotfile {path}")
    return reader
