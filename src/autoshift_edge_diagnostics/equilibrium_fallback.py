"""Raw equilibrium field loading helpers for the standalone package."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .geometry_helpers import prepare_geometry_for_diag

try:
    from scipy.interpolate import RegularGridInterpolator
except ImportError:  # pragma: no cover - optional SciPy dependency
    RegularGridInterpolator = None


def _require_scipy() -> None:
    if RegularGridInterpolator is None:
        raise ImportError("scipy is required for equilibrium interpolation helpers.")


def _load_eq_fields(shot: int, eq_diag: str, exp: str = "AUGD", ed: int = 0):
    import aug_sfutils as sf

    sfobj = sf.SFREAD(shot, eq_diag, ed=ed, exp=exp)
    if not getattr(sfobj, "status", False):
        raise RuntimeError(f"Could not open {exp}:{eq_diag}:{ed} for shot {shot}")

    time_eq = np.asarray(sfobj.getobject("time"), dtype=float).reshape(-1)
    ri = np.asarray(sfobj.getobject("Ri"), dtype=float)
    r_grid = ri[:, 0] if ri.ndim == 2 else ri.reshape(-1)
    zj = np.asarray(sfobj.getobject("Zj"), dtype=float)
    z_grid = zj[:, 0] if zj.ndim == 2 else zj.reshape(-1)
    pfm = np.asarray(sfobj.getobject("PFM"), dtype=float)

    pfxx = np.asarray(sfobj.getobject("PFxx"), dtype=float)
    if pfxx.ndim == 1:
        pfxx = pfxx[None, :]
    if pfxx.shape[1] != time_eq.size and pfxx.shape[0] == time_eq.size:
        pfxx = pfxx.T

    psi_axis = pfxx[0, :time_eq.size]
    if pfxx.shape[0] > 1:
        ik_cat = np.argmin(np.abs(pfxx[1:, :time_eq.size] - psi_axis[None, :]), axis=0) + 1
        psi_sep = pfxx[ik_cat, np.arange(time_eq.size)]
    else:
        psi_sep = np.nanmax(pfm, axis=(0, 1))

    return time_eq, r_grid, z_grid, pfm, psi_axis, psi_sep


def load_raw_equilibrium_fields(
    shot: int,
    eq_diags: Sequence[str] = ("EQI", "EQH"),
    exp: str = "AUGD",
    ed: int = 0,
):
    """Load minimal equilibrium fields from raw shotfiles with diag fallback."""
    last_err = None
    for eq_diag in eq_diags:
        try:
            time_eq, r_grid, z_grid, pfm, psi_axis, psi_sep = _load_eq_fields(
                shot=shot,
                eq_diag=eq_diag,
                exp=exp,
                ed=ed,
            )
            return {
                "diag": eq_diag,
                "time": time_eq,
                "Rmesh": r_grid,
                "Zmesh": z_grid,
                "pfm": pfm,
                "psi0": psi_axis,
                "psix": psi_sep,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    raise RuntimeError(f"Raw equilibrium field load failed for {tuple(eq_diags)}: {last_err}")


def map_rz_to_rhop_from_shotfile(
    shot: int,
    diag: str,
    R_edge: np.ndarray,
    Z_edge: np.ndarray,
    time_base: np.ndarray,
    eq_diags: Sequence[str] = ("EQI", "EQH"),
    exp: str = "AUGD",
    ed: int = 0,
    max_rho: float = 1.3,
) -> np.ndarray:
    """Map R,Z coordinates to rho_pol using raw equilibrium shotfile fields."""
    _require_scipy()

    r_2d, z_2d = prepare_geometry_for_diag(diag, R_edge, Z_edge, time_base)
    time_req = np.asarray(time_base, dtype=float).reshape(-1)

    last_err = None
    for eq_diag in eq_diags:
        try:
            time_eq, r_grid, z_grid, pfm, psi_axis, psi_sep = _load_eq_fields(
                shot=shot,
                eq_diag=eq_diag,
                exp=exp,
                ed=ed,
            )

            rhop = np.full_like(r_2d, np.nan, dtype=float)
            cache: dict[int, object] = {}
            for it, t_req in enumerate(time_req):
                jt = int(np.argmin(np.abs(time_eq - t_req)))
                if jt not in cache:
                    psi_t = pfm[:, :, jt].T
                    cache[jt] = RegularGridInterpolator(
                        (z_grid, r_grid),
                        psi_t,
                        bounds_error=False,
                        fill_value=np.nan,
                    )

                interp = cache[jt]
                pts = np.stack([z_2d[it], r_2d[it]], axis=-1)
                psi_vals = interp(pts)
                denom = float(psi_sep[jt] - psi_axis[jt])
                if np.isfinite(denom) and abs(denom) > 0:
                    rho_sq = (psi_vals - psi_axis[jt]) / denom
                    rhop[it] = np.sqrt(np.clip(rho_sq, 0.0, max_rho**2))

            return rhop.T
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    raise RuntimeError(f"Raw EQ shotfile rho mapping failed for {tuple(eq_diags)}: {last_err}")
