#!/usr/bin/env python3
"""Diagnostic loaders for offset/profile comparison tools."""

import numpy as np

from .geometry import compute_rhopol_from_rz

try:
    import aug_sfutils as sf
except ImportError:  # pragma: no cover - optional AUG runtime dependency
    sf = None


def _require_aug(diag):
    if sf is None:
        raise ImportError(f"aug_sfutils is required to load {diag} data.")


def _time_mask(times, tmin, tmax):
    if tmin is None and tmax is None:
        return np.ones_like(times, dtype=bool)
    if tmin is None or tmax is None:
        raise ValueError("tmin and tmax must both be provided, or both omitted.")
    return (times >= tmin) & (times <= tmax)


def load_edge_thomson_vta(shot, tmin=None, tmax=None, region=None):
    """Load VTA Thomson data and map to rho_pol."""
    try:
        _require_aug("VTA")
        sfo = sf.SFREAD("VTA", shot)

        Te_full = np.asarray(sfo("Te_e"), float)
        ne_full = np.asarray(sfo("Ne_e"), float)
        t_full = np.asarray(sfo("TIM_EDGE"), float)
        R_edge = np.asarray(sfo("R_edge"), float)
        Z_edge = np.asarray(sfo("Z_edge"), float)
        Te_sigma = np.asarray(sfo("SigTe_e"), float)

        mask_valid = (
            np.isfinite(Te_full) & (Te_full > 0.0) &
            np.isfinite(Te_sigma) & (Te_sigma > 0.0)
        )

        ratio = np.full_like(Te_full, np.nan)
        ratio[mask_valid] = Te_sigma[mask_valid] / Te_full[mask_valid]
        bad_mask = ratio > 0.50
        Te_full[bad_mask] = np.nan

        m = _time_mask(t_full, tmin, tmax)
        if not np.any(m):
            return None, False

        Te = Te_full[m, :]
        ne = ne_full[m, :]
        time = t_full[m]
        R_sel = R_edge[m]

        if region == "top":
            ch_mask = Z_edge >= 0.0
        elif region == "bot":
            ch_mask = Z_edge <= 0.0
        else:
            ch_mask = np.isfinite(Z_edge)

        n_ch_total = Z_edge.size
        n_ch_keep = int(np.sum(ch_mask))
        print(f"[VTA] region={region or 'all'}: keeping {n_ch_keep}/{n_ch_total} channels")

        if n_ch_keep == 0:
            print("[VTA] No channels left after Z selection; skipping VTA.")
            return None, False

        Z_fixed = Z_edge[ch_mask]
        Te = Te[:, ch_mask]
        ne = ne[:, ch_mask]

        R2 = np.repeat(R_sel[:, None], Z_fixed.size, axis=1)
        Z2 = np.repeat(Z_fixed[None, :], R_sel.size, axis=0)
        print(f"[DBG] VTA geometry shapes: R2={R2.shape}, Z2={Z2.shape}")

        rhop_2d = compute_rhopol_from_rz(shot, "VTA", R2, Z2, time_vec=time)
        return {
            "rhop_t": rhop_2d,
            "Te": Te,
            "ne": ne,
            "Te_unc": Te_sigma[m][:, ch_mask],
            "time": time,
            "R2": R2,
            "Z2": Z2,
        }, True

    except Exception as e:
        print(f"[VTA] load failed: {e}")
        return None, False


def load_lithium_beam_lin(shot, tmin=None, tmax=None):
    try:
        _require_aug("LIN")
        sfo = sf.SFREAD("LIN", shot)
        t_full = np.asarray(sfo("time"), float)
        ne_full = np.asarray(sfo("ne"), float)
        rh_full = np.asarray(sfo("rhop"), float)
        ne_unc = np.asarray(sfo("ne_unc"), float)
        R_full = np.asarray(sfo("R"), float)
        Z_full = np.asarray(sfo("Z"), float)

        bad_mask = ne_unc > ne_full
        ne_full = np.where(bad_mask, np.nan, ne_full)

        m = _time_mask(t_full, tmin, tmax)
        if not np.any(m):
            return None, False

        ne = ne_full[:, m].T
        rhop_t = rh_full[:, m].T
        time = t_full[m]

        def _coerce_geom(arr, name):
            arr = np.asarray(arr, float)
            if arr.ndim == 1:
                if arr.size != ne.shape[1]:
                    raise ValueError(f"[LIN] {name} has {arr.size} channels, expected {ne.shape[1]}")
                return np.repeat(arr[None, :], time.size, axis=0)
            if arr.ndim == 2:
                if 1 in arr.shape:
                    flat = arr.reshape(-1)
                    if flat.size != ne.shape[1]:
                        raise ValueError(f"[LIN] {name} has {flat.size} channels, expected {ne.shape[1]}")
                    return np.repeat(flat[None, :], time.size, axis=0)
                if arr.shape == (time.size, ne.shape[1]):
                    return arr
                if arr.shape == (ne.shape[1], time.size):
                    return arr.T
                if arr.shape[0] == ne.shape[1] and arr.shape[1] == t_full.size:
                    return arr[:, m].T
                if arr.shape[0] == t_full.size and arr.shape[1] == ne.shape[1]:
                    return arr[m, :]
            raise ValueError(f"[LIN] unsupported {name} geometry shape: {arr.shape}")

        R2 = _coerce_geom(R_full, "R")
        Z2 = _coerce_geom(Z_full, "Z")

        return {
            "rhop_t": rhop_t,
            "ne": ne,
            "ne_unc": ne_unc[:, m].T,
            "time": time,
            "R2": R2,
            "Z2": Z2,
        }, True

    except Exception as e:
        print(f"[LIN] load failed: {e}")
        return None, False


def load_ece_cec(shot, tmin=None, tmax=None):
    """Load ECE (CEC) data and compute time-resolved rho_pol for each (t,ch)."""
    try:
        _require_aug("CEC")
        sfo = sf.SFREAD("CEC", shot)

        Te_full = np.asarray(sfo("Trad-A"), float)
        t_Te = np.asarray(sfo("time-A"), float)
        R_full = np.asarray(sfo("R-A"), float)
        Z_full = np.asarray(sfo("z-A"), float)
        t_geom = np.asarray(sfo("rztime"), float)

        m_Te = _time_mask(t_Te, tmin, tmax)
        if not np.any(m_Te):
            return None, False

        Te = Te_full[m_Te, :]
        t_sel = t_Te[m_Te]

        R_interp = np.empty_like(Te)
        Z_interp = np.empty_like(Te)
        for ch in range(R_full.shape[1]):
            R_interp[:, ch] = np.interp(t_sel, t_geom, R_full[:, ch], left=np.nan, right=np.nan)
            Z_interp[:, ch] = np.interp(t_sel, t_geom, Z_full[:, ch], left=np.nan, right=np.nan)

        rhop_t = compute_rhopol_from_rz(shot, "CEC", R_interp, Z_interp, time_vec=t_sel)
        return {"rhop_t": rhop_t, "Te": Te, "time": t_sel, "R2": R_interp, "Z2": Z_interp}, True

    except Exception as e:
        print(f"[CEC] load failed: {e}")
        return None, False


def load_ida(_shot, _tmin, _tmax):
    print("[IDA] not implemented.")
    return None, False
