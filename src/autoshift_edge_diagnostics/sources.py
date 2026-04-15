#!/usr/bin/env python3
"""Data-source helpers for the offsets viewer."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from .elm import apply_elm_mask

from .loaders import load_ece_cec, load_edge_thomson_vta, load_ida, load_lithium_beam_lin
from .profiles import time_bin_profile

VIEWER_DIAGNOSTICS = ("VTA", "ECE", "LIN", "IDA")


def print_data_not_available(diag: str) -> None:
    print(f"data not available for {diag} diagnostic")


def load_live_viewer_data(shot, tmin, tmax, *, vta_region=None):
    """Load the maintained live diagnostics used by the shifts viewer."""
    data = {}
    missing = []

    loader_specs = (
        ("VTA", lambda: load_edge_thomson_vta(shot, tmin, tmax, region=vta_region)),
        ("ECE", lambda: load_ece_cec(shot, tmin, tmax)),
        ("LIN", lambda: load_lithium_beam_lin(shot, tmin, tmax)),
        ("IDA", lambda: load_ida(shot, tmin, tmax)),
    )

    for diag, loader in loader_specs:
        loaded, ok = loader()
        if ok and loaded is not None:
            data[diag] = loaded
            continue
        missing.append(diag)
        print_data_not_available(diag)

    return data, missing


def apply_time_binning_to_viewer_data(data, ds):
    """Apply the viewer's optional time binning to a diagnostic bundle."""
    if ds is None:
        return deepcopy(data)

    binned = {}
    for diag, diag_data in data.items():
        updated = dict(diag_data)
        if "time" not in updated or "rhop_t" not in updated:
            binned[diag] = updated
            continue

        time_raw = updated["time"]
        rho_raw = updated["rhop_t"]

        if diag == "VTA":
            updated["rhop_t"], updated["Te"], updated["time"] = time_bin_profile(
                rho_raw, updated["Te"], time_raw, ds
            )
            if "ne" in updated:
                _, updated["ne"], _ = time_bin_profile(rho_raw, updated["ne"], time_raw, ds)
            if "R2" in updated and "Z2" in updated:
                updated["R2"], _, _ = time_bin_profile(updated["R2"], updated["R2"], time_raw, ds)
                updated["Z2"], _, _ = time_bin_profile(updated["Z2"], updated["Z2"], time_raw, ds)
        elif diag == "ECE":
            updated["rhop_t"], updated["Te"], updated["time"] = time_bin_profile(
                rho_raw, updated["Te"], time_raw, ds
            )
            if "R2" in updated and "Z2" in updated:
                updated["R2"], _, _ = time_bin_profile(updated["R2"], updated["R2"], time_raw, ds)
                updated["Z2"], _, _ = time_bin_profile(updated["Z2"], updated["Z2"], time_raw, ds)
        elif diag == "LIN":
            updated["rhop_t"], updated["ne"], updated["time"] = time_bin_profile(
                rho_raw, updated["ne"], time_raw, ds
            )
            if "R2" in updated and "Z2" in updated:
                updated["R2"], _, _ = time_bin_profile(updated["R2"], updated["R2"], time_raw, ds)
                updated["Z2"], _, _ = time_bin_profile(updated["Z2"], updated["Z2"], time_raw, ds)

        binned[diag] = updated

    return binned


def apply_elm_filter_to_viewer_data(data, shot, noelms):
    """Drop time samples overlapping ELMs using the maintained ELM shotfile mask."""
    if not noelms:
        return deepcopy(data)

    filtered = {}
    for diag, diag_data in data.items():
        updated = dict(diag_data)
        time = updated.get("time")
        if time is None:
            filtered[diag] = updated
            continue

        time = np.asarray(time, float).reshape(-1)
        base_mask = np.ones(time.shape, dtype=bool)
        keep = np.asarray(apply_elm_mask(time, base_mask, True, shot=shot), dtype=bool)
        if keep.shape != time.shape:
            filtered[diag] = updated
            continue
        if not np.any(keep):
            continue

        trimmed = {}
        for key, value in updated.items():
            if value is None:
                trimmed[key] = value
                continue
            arr = np.asarray(value)
            if key == "time":
                trimmed[key] = arr[keep]
            elif arr.ndim == 1 and arr.shape[0] == time.shape[0]:
                trimmed[key] = arr[keep]
            elif arr.ndim >= 2 and arr.shape[0] == time.shape[0]:
                trimmed[key] = arr[keep, ...]
            else:
                trimmed[key] = arr
        filtered[diag] = trimmed

    return filtered


def slice_viewer_data_by_time(data, tmin=None, tmax=None):
    """Slice a loaded viewer bundle to a requested time range."""
    if tmin is None and tmax is None:
        return deepcopy(data), []
    if tmin is None or tmax is None:
        raise ValueError("tmin and tmax must both be provided for time slicing.")

    sliced = {}
    missing = []
    for diag, diag_data in data.items():
        time = diag_data.get("time")
        if time is None:
            sliced[diag] = dict(diag_data)
            continue

        time = deepcopy(time)
        mask = (time >= tmin) & (time <= tmax)
        if not mask.any():
            missing.append(diag)
            continue
        updated = {}
        for key, value in diag_data.items():
            if value is None:
                updated[key] = value
                continue
            arr = deepcopy(value)
            if key == "time":
                updated[key] = arr[mask]
                continue
            if arr.ndim == 1 and arr.shape[0] == time.shape[0]:
                updated[key] = arr[mask]
            elif arr.ndim >= 2 and arr.shape[0] == time.shape[0]:
                updated[key] = arr[mask, ...]
            else:
                updated[key] = arr
        sliced[diag] = updated
    return sliced, missing
