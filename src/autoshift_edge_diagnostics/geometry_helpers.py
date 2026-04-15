"""Local geometry helpers shared by the standalone package."""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def prepare_geometry_for_diag(
    diag: str,
    R_edge: np.ndarray,
    Z_edge: np.ndarray,
    time_ne: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(R_2d, Z_2d)`` suitable for rho mapping."""
    R_edge = np.squeeze(np.asarray(R_edge, dtype=float))
    Z_edge = np.squeeze(np.asarray(Z_edge, dtype=float))
    time_ne = np.asarray(time_ne)

    if R_edge.ndim == 0 or Z_edge.ndim == 0:
        raise ValueError(f"Geometry arrays must be at least 1D, got R:{R_edge.shape} Z:{Z_edge.shape}")
    if R_edge.ndim != 1:
        R_edge = R_edge.reshape(-1)
    if Z_edge.ndim != 1:
        Z_edge = Z_edge.reshape(-1)
    if R_edge.size != Z_edge.size:
        raise ValueError(f"Geometry size mismatch: R has {R_edge.size}, Z has {Z_edge.size}")

    ntime = len(time_ne)
    if diag in {"LIN", "LIZ"}:
        R_2d = np.tile(R_edge[None, :], (ntime, 1))
        Z_2d = np.tile(Z_edge[None, :], (ntime, 1))
    elif diag == "VTA":
        R_2d = np.tile(R_edge[:, None], (1, Z_edge.size))
        Z_2d = np.tile(Z_edge[None, :], (R_edge.size, 1))
    elif diag == "CEC":
        R_2d = np.asarray(R_edge, dtype=float)
        Z_2d = np.asarray(Z_edge, dtype=float)
    else:
        raise ValueError(f"Unsupported diag for geometry prep: {diag}")
    return R_2d, Z_2d


def get_drho_dr(
    shot: int,
    time: float,
    R: float = 2.15,
    Z: float = 0.0,
    dR: float = 0.001,
    raw_eq=None,
) -> float:
    """Calculate the local gradient ``d(rho_pol) / dR``."""
    if raw_eq is None:
        from .equilibrium_fallback import load_raw_equilibrium_fields

        raw_eq = load_raw_equilibrium_fields(shot=shot, eq_diags=("EQH", "EQI"))
    try:
        from .equilibrium import map_rz_to_rhop_via_manual_psi

        t_in = np.array([time], dtype=float)
        R_pts = np.array([[R, R + dR]], dtype=float)
        Z_pts = np.array([[Z, Z]], dtype=float)
        rho = map_rz_to_rhop_via_manual_psi(raw_eq, R_pts, Z_pts, t_in)
        rho_vals = rho.flatten()
        return float((rho_vals[1] - rho_vals[0]) / dR)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to calculate dRho/dR for shot %s: %s", shot, exc)
        return 2.0


def rhopol_to_meters(
    rho_diff: float,
    shot: int,
    time: float,
    R: float = 2.15,
    raw_eq=None,
) -> float:
    """Convert a rho_pol difference to meters."""
    grad = get_drho_dr(shot, time, R=R, raw_eq=raw_eq)
    if grad == 0:
        return 0.0
    return rho_diff / grad


def meters_to_rhopol(
    dR_meters: float,
    shot: int,
    time: float,
    R: float = 2.15,
    raw_eq=None,
) -> float:
    """Convert a distance in meters to a rho_pol difference."""
    grad = get_drho_dr(shot, time, R=R, raw_eq=raw_eq)
    return dR_meters * grad
