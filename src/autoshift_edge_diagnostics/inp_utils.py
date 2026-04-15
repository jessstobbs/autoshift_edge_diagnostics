"""Local helpers for reading and parsing IDA-style input files."""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional, Union

import numpy as np

from .config import get_shotfile_base_path
from .shotfile_access import find_latest_edition, open_reader

logger = logging.getLogger(__name__)

INP_KEYS = ("inp_file", "inp", "input", "lin_inp", "ida_inp", "lin_input", "ida_input")


def coerce_to_text(inp: Any) -> str:
    """Coerce common shotfile encodings into a text blob."""
    if isinstance(inp, str):
        return inp
    if isinstance(inp, (bytes, bytearray)):
        try:
            return inp.decode("utf-8")
        except Exception:
            return inp.decode("latin-1", errors="replace")
    if isinstance(inp, np.ndarray):
        if inp.ndim == 2 and inp.dtype.kind in ("S", "U"):
            rows = []
            for row in inp:
                if inp.dtype.kind == "S":
                    line = b"".join(row).decode("utf-8", "replace").rstrip()
                else:
                    line = "".join(row.tolist()).rstrip()
                rows.append(line)
            return "\n".join(rows) + "\n"
        if inp.ndim == 1:
            if inp.dtype.kind == "S":
                return b"".join(inp).decode("utf-8", "replace")
            if inp.dtype.kind == "U":
                return "".join(inp.tolist())
    if isinstance(inp, (list, tuple)):
        return "\n".join(coerce_to_text(x) for x in inp)
    return str(inp)


def fetch_inp_text(
    shot: int,
    diag: str = "LIN",
    user: str = "augd",
    edition: Optional[Union[int, str]] = None,
) -> str:
    """Fetch the diagnostic input blob from a shotfile."""
    if edition is None:
        edition_num, path = find_latest_edition(shot, diag, user)
        edition = str(edition_num)
    else:
        base_path = get_shotfile_base_path()
        path = base_path / user / diag / f"{str(shot)[:2]}" / f"{shot}.{edition}"
        if not path.exists() and str(edition) == "0":
            alt_path = base_path / user / diag / f"{str(shot)[:2]}" / f"{shot}"
            if alt_path.exists():
                path = alt_path

    reader = open_reader(path)

    keys_to_try = list(INP_KEYS)
    diag_lower = diag.lower()
    keys_to_try.extend([f"{diag_lower}_inp", f"{diag_lower}_input"])

    seen = set()
    unique_keys = []
    for key in keys_to_try:
        if key not in seen:
            unique_keys.append(key)
            seen.add(key)

    for key in unique_keys:
        try:
            obj = reader.getobject(key)
            if obj is not None:
                return coerce_to_text(obj)
        except Exception:
            continue

    raise RuntimeError(f"No input configuration found in {diag}:{shot} (user={user}, edition={edition})")


def parse_inp_params(text: str) -> Dict[str, str]:
    """Parse key=value lines from the text blob."""
    params = {}
    for line in text.splitlines():
        clean = line.strip()
        if not clean or clean.startswith(("!", "&")):
            continue
        match = re.match(r"^\s*([\w%]+)\s*=\s*(.+)", clean)
        if match:
            key, val_with_comment = match.groups()
            value = val_with_comment.split("!")[0].split("&")[0].strip()
            params[key.strip().lower()] = value
    return params
