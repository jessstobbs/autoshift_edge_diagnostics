#!/usr/bin/env python3
"""Equilibrium loading and rho mapping helpers for offset tools."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .equilibrium_fallback import load_raw_equilibrium_fields

try:
    import aug_sfutils as sf
except ImportError:  # pragma: no cover - optional AUG runtime dependency
    sf = None

EQ_DIAGS = ("EQI", "EQH")


def load_aug_equilibrium(shot, diag, eq_diags=EQ_DIAGS):
    """Compatibility shim returning no AUG equilibrium object by default."""
    return None, None, None


def map_rz_to_rhop_via_aug_equilibrium(equ, R_2d, Z_2d, time_vec, *, coord_out="rho_pol"):
    """Map R,Z to rho using aug_sfutils rz2rho."""
    if sf is None:
        raise ImportError("aug_sfutils is required for AUG equilibrium access.")
    return sf.rz2rho(
        equ,
        R_2d,
        Z_2d,
        t_in=time_vec,
        coord_out=coord_out,
        extrapolate=True,
    )


def map_rz_to_rhop_via_manual_psi(raw_eq, R_2d, Z_2d, time_vec, *, max_rho=1.3):
    """Map R,Z to rho_pol from raw shotfile equilibrium fields."""
    eq_times = np.asarray(raw_eq["time"], dtype=float).reshape(-1)
    R_grid = np.asarray(raw_eq["Rmesh"], dtype=float).reshape(-1)
    Z_grid = np.asarray(raw_eq["Zmesh"], dtype=float).reshape(-1)
    pfm = np.asarray(raw_eq["pfm"], dtype=float)
    psi_axis = np.asarray(raw_eq["psi0"], dtype=float).reshape(-1)
    psi_sep = np.asarray(raw_eq["psix"], dtype=float).reshape(-1)

    rhop = np.full_like(R_2d, np.nan, dtype=float)
    cache = {}
    for it, t_req in enumerate(np.asarray(time_vec, dtype=float).reshape(-1)):
        jt = int(np.argmin(np.abs(eq_times - t_req)))
        if jt not in cache:
            psi_t = pfm[:, :, jt].T
            cache[jt] = RegularGridInterpolator(
                (Z_grid, R_grid),
                psi_t,
                bounds_error=False,
                fill_value=np.nan,
            )
        interp = cache[jt]
        pts = np.stack([Z_2d[it], R_2d[it]], axis=-1)
        psi_vals = interp(pts)
        denom = float(psi_sep[jt] - psi_axis[jt])
        if np.isfinite(denom) and abs(denom) > 0:
            rho_sq = (psi_vals - psi_axis[jt]) / denom
            rhop[it] = np.sqrt(np.clip(rho_sq, 0.0, max_rho**2))
    return rhop


@lru_cache(maxsize=16)
def _load_raw_equilibrium_cached(shot, eq_diags, exp, ed):
    raw = load_raw_equilibrium_fields(shot=shot, eq_diags=eq_diags, exp=exp, ed=ed)
    print(f"[EQ] Using raw EQ shotfile mapping ({raw['diag']})")
    return raw


def load_raw_equilibrium(shot, diag, eq_diags=EQ_DIAGS, exp="AUGD", ed=0):
    return _load_raw_equilibrium_cached(
        int(shot),
        tuple(eq_diags),
        str(exp),
        int(ed),
    )
