#!/usr/bin/env python3
"""Geometry helpers for offset/profile comparison tools."""

from __future__ import annotations

import numpy as np

from .equilibrium import load_raw_equilibrium, map_rz_to_rhop_via_manual_psi
from .geometry_helpers import get_drho_dr, meters_to_rhopol, prepare_geometry_for_diag, rhopol_to_meters


def compute_rhopol_from_rz(shot, diag, R_2d, Z_2d, time_vec, dR_mm=0.0, raw_eq=None):
    """Compute rho_pol from R,Z using raw equilibrium shotfiles."""
    R_2d = np.asarray(R_2d, dtype=float)
    Z_2d = np.asarray(Z_2d, dtype=float)
    if dR_mm:
        R_2d = R_2d + (float(dR_mm) / 1000.0)

    try:
        resolved_eq = raw_eq if raw_eq is not None else load_raw_equilibrium(shot, diag)
        return map_rz_to_rhop_via_manual_psi(resolved_eq, R_2d, Z_2d, time_vec)
    except Exception as err:  # noqa: BLE001
        print(f"[{diag}] Raw EQ shotfile rho mapping failed: {err}")
        return np.full_like(R_2d, np.nan)


def psi_to_rhop_manual(equ, R_2d, Z_2d, time_vec, max_rho=1.3):
    """Manual psi → rho_pol conversion when working from an equilibrium-like object."""
    raw_eq = {
        "time": np.asarray(equ.time, dtype=float),
        "Rmesh": np.asarray(equ.Rmesh, dtype=float),
        "Zmesh": np.asarray(equ.Zmesh, dtype=float),
        "pfm": np.asarray(equ.pfm, dtype=float),
        "psi0": np.asarray(getattr(equ, "psi0", np.nanmin(np.asarray(equ.pfm, dtype=float), axis=(0, 1))), dtype=float),
        "psix": np.asarray(getattr(equ, "psix", np.nanmax(np.asarray(equ.pfm, dtype=float), axis=(0, 1))), dtype=float),
    }
    return map_rz_to_rhop_via_manual_psi(raw_eq, R_2d, Z_2d, time_vec, max_rho=max_rho)


__all__ = [
    "compute_rhopol_from_rz",
    "get_drho_dr",
    "meters_to_rhopol",
    "prepare_geometry_for_diag",
    "psi_to_rhop_manual",
    "rhopol_to_meters",
]
