"""ELM masking helpers for live autoshift workflows."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import aug_sfutils as sf
except ImportError:  # pragma: no cover - optional AUG runtime dependency
    sf = None


@lru_cache(maxsize=64)
def _load_elm_intervals_cached(shot: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if sf is None:
        raise ImportError("aug_sfutils is required for ELM masking.")
    elm_data = sf.ELM(int(shot), "ELM")
    if elm_data is None or not hasattr(elm_data, "t_begELM"):
        return None
    return np.asarray(elm_data.t_begELM), np.asarray(elm_data.t_endELM)


def apply_elm_mask(
    time_vec: np.ndarray,
    base_mask: np.ndarray,
    noelms: bool,
    shot: Optional[int] = None,
) -> np.ndarray:
    """Mask away ELM-overlapping time samples."""
    if not noelms:
        return base_mask
    if shot is None:
        logger.warning("apply_elm_mask: noelms=True but shot=None - returning base mask")
        return base_mask
    try:
        elm_intervals = _load_elm_intervals_cached(int(shot))
        if elm_intervals is None:
            logger.warning("apply_elm_mask: No ELM data for shot %s", shot)
            return base_mask

        t_beg, t_end = elm_intervals
        elm_mask = np.zeros_like(time_vec, dtype=bool)
        for tb, te in zip(t_beg, t_end):
            elm_mask |= (time_vec >= tb) & (time_vec <= te)
        return base_mask & ~elm_mask
    except Exception as exc:  # noqa: BLE001
        logger.warning("apply_elm_mask: Failed to load ELM data for shot %s: %s", shot, exc)
        return base_mask
