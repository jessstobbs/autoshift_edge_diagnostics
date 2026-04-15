"""Small local 2D plotting helpers."""

from __future__ import annotations

from typing import Optional

import numpy as np


def plot_grad_map(
    ax,
    t: np.ndarray,
    rho: np.ndarray,
    G: np.ndarray,
    *,
    cmap: Optional[str] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    norm: Optional[object] = None,
):
    """Plot a rho-time heatmap."""
    im = ax.pcolormesh(t, rho, G, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, norm=norm)
    ax.set_ylabel(r"$\rho_{pol}$")
    return im
