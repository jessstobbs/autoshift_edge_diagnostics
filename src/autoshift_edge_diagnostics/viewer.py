#!/usr/bin/env python3
"""Interactive viewer for edge profile offset comparison."""

import csv
import hashlib
from io import BytesIO
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import Bbox
from matplotlib.widgets import Button, CheckButtons, TextBox

from .geometry import rhopol_to_meters
from .inp_utils import fetch_inp_text, parse_inp_params

from . import profile_fusion as pf
from .fit_methods.lines_based import compute_vta_lines_autoshift
from .geometry import compute_rhopol_from_rz
from .plotting_profiles import (
    build_derivative_heatmap_field,
    build_time_colormap,
    mean_trace_with_percentile_band,
    mean_trace_with_percentile_band_from_time_windows,
    plot_windowed_derivative_heatmap,
    plot_windowed_derivatives,
    plot_windowed_profiles,
    smooth_outline_trace,
)
from .profiles import (
    clip_outliers,
    smooth_time_profile_stack,
)
from .sources import (
    apply_elm_filter_to_viewer_data,
    apply_time_binning_to_viewer_data,
    load_live_viewer_data,
    print_data_not_available,
    slice_viewer_data_by_time,
)
from .segmented_fit import SegmentedTraceFit

DIAG_COLOURS = {
    "VTA": "#F34E6E",
    "LIN": "#001CFF",
    "ECE": "#F5C400",
    "IDA": "#7B1FA2",
}
IDENT_LINE = dict(color="#666666", lw=1.25, zorder=0)
MM_SUPPORTED_DIAGS = {"VTA", "ECE", "LIN"}
MM_SHIFT_LIMITS = {
    "LIN": 5.0,
    "ECE": 5.0,
    "VTA": 20.0,
}
ECE_AUTOSHIFT_BASE_RHO_WINDOW = (0.98, 1.0)
ECE_DISCARD_RHO_WINDOW = (0.95, 1.0)
ECE_MIN_TRUSTED_DENSITY = 3e19
DEFAULT_CUTRMS = 0.2
SUMMARY_TRACE_SMOOTH_SIGMA = {
    "VTA": 18.0,
}
VTA_NE_PERCENTILE_LINE = 98.0
VTA_NE_PLOT_RHO_MAX = 1.05
LIN_NE_IN_THE_BIN_RHO_MAX = 1.01
DERIVATIVE_RHO_MIN = 0.90
DERIVATIVE_RHO_MAX = 1.15
DERIVATIVE_RHO_POINTS = 320
DERIVATIVE_PANEL_CFG = {
    "Te": {
        "title": r"Electron Temperature $T_e$",
        "ylabel": r"$T_e$  [keV]",
        "grad_title": r"Electron Temperature Gradient $|\partial T_e / \partial \rho|$",
        "grad_ylabel": r"$|\partial T_e / \partial \rho|$  [keV]",
        "curv_title": r"Electron Temperature Curvature $|\partial^2 T_e / \partial \rho^2|$",
        "curv_ylabel": r"$|\partial^2 T_e / \partial \rho^2|$  [keV]",
        "y_scale": 1000.0,
        "main_ylim": (0.0, 0.5),
    },
    "ne": {
        "title": r"Electron Density $n_e$",
        "ylabel": r"$n_e$  [m$^{-3}$]",
        "grad_title": r"Electron Density Gradient $|\partial n_e / \partial \rho|$",
        "grad_ylabel": r"$|\partial n_e / \partial \rho|$",
        "curv_title": r"Electron Density Curvature $|\partial^2 n_e / \partial \rho^2|$",
        "curv_ylabel": r"$|\partial^2 n_e / \partial \rho^2|$",
        "y_scale": 1.0,
        "main_ylim": (0.0, 5e19),
    },
}

_LIVE_VIEWER_DATA_CACHE = {}


def _loaded_time_bounds(data):
    times = []
    for diag_data in data.values():
        time = diag_data.get("time")
        if time is None:
            continue
        time = np.asarray(time, float)
        finite = time[np.isfinite(time)]
        if finite.size:
            times.append((float(np.min(finite)), float(np.max(finite))))
    if not times:
        raise ValueError("No time axis available for full-shot autoshift.")
    return min(t[0] for t in times), max(t[1] for t in times)


def _lin_time_bounds(data):
    lin_data = dict(data).get("LIN")
    if not isinstance(lin_data, dict):
        return None
    time = lin_data.get("time")
    if time is None:
        return None
    time = np.asarray(time, float).reshape(-1)
    finite = time[np.isfinite(time)]
    if finite.size == 0:
        return None
    return float(np.min(finite)), float(np.max(finite))


def _fullshot_average_window(data, *, trim_start=2.0, trim_end=1.0):
    starts = []
    ends = []
    for diag_data in data.values():
        time = diag_data.get("time")
        if time is None:
            continue
        time = np.asarray(time, float).reshape(-1)
        finite = time[np.isfinite(time)]
        if finite.size == 0:
            continue
        starts.append(float(np.min(finite)))
        ends.append(float(np.max(finite)))
    if not starts or not ends:
        raise ValueError("No time axis available for average-offset window.")

    shot_start = min(starts)
    shot_end = min(ends)
    fit_start = shot_start + float(trim_start)
    fit_end = shot_end - float(trim_end)
    return {
        "shot_start": float(shot_start),
        "shot_end": float(shot_end),
        "fit_start": float(fit_start),
        "fit_end": float(fit_end),
        "valid": bool(fit_end > fit_start),
        "source": "fullshot_trimmed",
    }


def _normalize_selected_ranges(selected_ranges, *, tmin, tmax):
    if not selected_ranges:
        return []

    normalized = []
    for start, stop in selected_ranges:
        lo = max(float(start), float(tmin))
        hi = min(float(stop), float(tmax))
        if hi <= lo:
            continue
        normalized.append((lo, hi))

    if not normalized:
        return []

    normalized.sort(key=lambda item: (item[0], item[1]))
    merged = [normalized[0]]
    for start, stop in normalized[1:]:
        prev_start, prev_stop = merged[-1]
        if start <= prev_stop:
            merged[-1] = (prev_start, max(prev_stop, stop))
        else:
            merged.append((start, stop))
    return merged


def _format_selected_ranges_text(selected_ranges):
    ranges = list(selected_ranges or [])
    if not ranges:
        return "fullshot"
    return ";".join(f"{float(start):.3f}-{float(stop):.3f}" for start, stop in ranges)


def _robust_average_offset(time_axis, values, fit_start, fit_end):
    time_axis = np.asarray(time_axis, float)
    values = np.asarray(values, float)
    mask = (
        np.isfinite(time_axis)
        & np.isfinite(values)
        & (time_axis >= float(fit_start))
        & (time_axis <= float(fit_end))
    )
    if not np.any(mask):
        return np.nan, np.nan, 0
    selected = values[mask]
    return (
        float(np.nanmedian(selected)),
        float(np.nanstd(selected)),
        int(np.count_nonzero(mask)),
    )


def _repo_root_from_viewer() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_fullshot_output_path(shot, tmin, tmax, window, overlap, use_mm, suffix="png", *, selected_ranges=None):
    shift_tag = "mm" if use_mm else "rho"
    selection_tag = ""
    if selected_ranges:
        selection_key = _format_selected_ranges_text(selected_ranges).encode("ascii", errors="ignore")
        selection_hash = hashlib.sha1(selection_key).hexdigest()[:8]
        selection_tag = f"_sel{len(list(selected_ranges))}_{selection_hash}"
    filename = (
        f"autoshift_fullshot_shot{int(shot)}"
        f"_t{tmin:.3f}-{tmax:.3f}"
        f"_w{float(window):.3f}s"
        f"_o{float(overlap):.3f}s"
        f"{selection_tag}"
        f"_{shift_tag}.{suffix}"
    )
    return _repo_root_from_viewer() / "out" / "shifts" / filename


def _parse_first_inp_float(value):
    raw = str(value).strip().replace("D", "E").replace("d", "e")
    first = raw.split(",")[0].strip().split()[0]
    return float(first)


def _extract_coord_shift_from_inp(shot, diag, *, user="augd", edition=None):
    text = fetch_inp_text(shot=shot, diag=diag, user=user, edition=edition)
    params = parse_inp_params(text)

    if "ts_edge_coord_shift" in params:
        return _parse_first_inp_float(params["ts_edge_coord_shift"])

    lo = params.get("lib_coord_shift_lower")
    hi = params.get("lib_coord_shift_upper")
    if lo is not None and hi is not None:
        return 0.5 * (_parse_first_inp_float(lo) + _parse_first_inp_float(hi))

    if "lib_coord_shift" in params:
        return _parse_first_inp_float(params["lib_coord_shift"])

    raise ValueError(f"No usable coordinate shift found in {diag} ida.inp")


@lru_cache(maxsize=128)
def _load_lin_ida_inp_shift_cached(shot, user, lin_edition, ida_edition):
    try:
        lin_shift = _extract_coord_shift_from_inp(shot, "LIN", user=user, edition=lin_edition)
        ida_shift = _extract_coord_shift_from_inp(shot, "IDA", user=user, edition=ida_edition)
    except Exception:
        return np.nan
    return float(lin_shift - ida_shift)


def _load_lin_ida_inp_shift(shot, *, user="augd", lin_edition=None, ida_edition=None):
    return _load_lin_ida_inp_shift_cached(
        int(shot),
        str(user),
        None if lin_edition is None else int(lin_edition),
        None if ida_edition is None else int(ida_edition),
    )


def _live_viewer_data_cache_key(loader, shot, tmin, tmax, vta_region):
    return (
        loader,
        int(shot),
        None if tmin is None else float(tmin),
        None if tmax is None else float(tmax),
        None if vta_region is None else str(vta_region),
    )


def _load_live_viewer_data_cached(loader, shot, tmin, tmax, *, vta_region=None):
    key = _live_viewer_data_cache_key(loader, shot, tmin, tmax, vta_region)
    cached = _LIVE_VIEWER_DATA_CACHE.get(key)
    if cached is None:
        cached = loader(shot, tmin, tmax, vta_region=vta_region)
        _LIVE_VIEWER_DATA_CACHE[key] = (deepcopy(cached[0]), list(cached[1]))
    data, missing = _LIVE_VIEWER_DATA_CACHE[key]
    return deepcopy(data), list(missing)


def _save_fullshot_csv(series, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shift_keys = ["VTA", "ECE", "LIN", "IDA"]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "time_s",
            *[f"{diag}_shift_{series['shift_unit']}" for diag in shift_keys],
            "LIN_ida_inp_shift_rho",
            "selection_mode",
            "selected_ranges",
        ])
        for idx, time_value in enumerate(np.asarray(series["time"], float)):
            row = [float(time_value)]
            for diag in shift_keys:
                values = np.asarray(series["shifts"][diag], float)
                row.append(float(values[idx]) if idx < values.size and np.isfinite(values[idx]) else np.nan)
            row.append(float(series.get("lin_ida_inp_shift_rho", np.nan)))
            row.append(str(series.get("selection_mode", "fullshot")))
            row.append(str(series.get("selected_ranges_text", "")))
            writer.writerow(row)
    print(f"[SAVED] {path}")


def _fullshot_window_arrays(series):
    time_axis = np.asarray(series.get("time", []), float).reshape(-1)
    n_time = time_axis.size
    starts = np.asarray(series.get("window_start", []), float).reshape(-1)
    stops = np.asarray(series.get("window_stop", []), float).reshape(-1)
    if starts.size == n_time and stops.size == n_time:
        return time_axis, starts, stops

    window = float(series.get("window", np.nan))
    if not np.isfinite(window) or n_time == 0:
        return time_axis, starts, stops

    tmin = float(series.get("tmin", np.nan))
    tmax = float(series.get("tmax", np.nan))
    starts = time_axis - 0.5 * window
    stops = time_axis + 0.5 * window
    if np.isfinite(tmin):
        starts = np.maximum(starts, tmin)
    if np.isfinite(tmax):
        stops = np.minimum(stops, tmax)
    return time_axis, starts, stops


def _stable_region_score(series, lo, hi):
    shift_map = dict(series.get("shifts", {}))
    diag_scores = []
    for diag in ["VTA", "ECE", "LIN", "IDA"]:
        values = np.asarray(shift_map.get(diag, []), float).reshape(-1)
        if values.size < hi:
            continue
        finite = values[lo:hi][np.isfinite(values[lo:hi])]
        if finite.size >= 2:
            diag_scores.append(float(np.nanstd(finite)))
        elif finite.size == 1 and hi - lo == 1:
            diag_scores.append(0.0)
    if not diag_scores:
        return np.inf, 0
    return float(np.mean(diag_scores)), int(len(diag_scores))


def _detail_focus_window(center, tmin, tmax, *, duration=0.2):
    center = float(center)
    tmin = float(tmin)
    tmax = float(tmax)
    duration = float(duration)
    if not np.isfinite(center) or not np.isfinite(tmin) or not np.isfinite(tmax):
        raise ValueError("detail focus window requires finite center and bounds")
    if duration <= 0.0:
        raise ValueError("detail focus window duration must be positive")
    if tmax <= tmin:
        raise ValueError("detail focus window requires tmax > tmin")

    span = tmax - tmin
    if span <= duration:
        return tmin, tmax

    half = 0.5 * duration
    clamped_center = min(max(center, tmin + half), tmax - half)
    return clamped_center - half, clamped_center + half


def _merge_time_windows(windows):
    merged = []
    for start, stop in sorted(
        (float(a), float(b))
        for a, b in windows
        if np.isfinite(a) and np.isfinite(b) and float(b) > float(a)
    ):
        if not merged or start > merged[-1][1]:
            merged.append([start, stop])
        else:
            merged[-1][1] = max(merged[-1][1], stop)
    return [(start, stop) for start, stop in merged]


def _compute_fullshot_stable_regions(series, *, max_regions=3, span_points=3):
    time_axis, starts, stops = _fullshot_window_arrays(series)
    n_time = time_axis.size
    if n_time == 0 or starts.size != n_time or stops.size != n_time:
        return []
    tmin = float(series.get("tmin", np.nan))
    tmax = float(series.get("tmax", np.nan))
    average_window = dict(series.get("average_window") or {})
    fit_start = average_window.get("fit_start")
    fit_end = average_window.get("fit_end")
    fit_valid = bool(average_window.get("valid"))
    detail_tmin = float(fit_start) if fit_valid and fit_start is not None else tmin
    detail_tmax = float(fit_end) if fit_valid and fit_end is not None else tmax

    span = max(1, min(int(span_points), n_time))
    candidates = []
    for lo in range(0, n_time - span + 1):
        hi = lo + span
        region_start = float(starts[lo])
        region_end = float(stops[hi - 1])
        if fit_valid and (
            region_start < float(fit_start)
            or region_end > float(fit_end)
        ):
            continue
        focus_idx = lo + (span // 2)
        focus_time = float(time_axis[focus_idx])
        focus_start, focus_end = _detail_focus_window(focus_time, detail_tmin, detail_tmax, duration=0.2)
        score, diag_count = _stable_region_score(series, lo, hi)
        if not np.isfinite(score):
            continue
        candidates.append(
            {
                "region_start": region_start,
                "region_end": region_end,
                "focus_start": float(focus_start),
                "focus_end": float(focus_end),
                "focus_time": focus_time,
                "score": float(score),
                "diagnostics_used": int(diag_count),
            }
        )

    ranked = sorted(
        candidates,
        key=lambda item: (
            float(item["score"]),
            -int(item["diagnostics_used"]),
            -(float(item["region_end"]) - float(item["region_start"])),
            float(item["focus_time"]),
        ),
    )

    selected = []
    for candidate in ranked:
        overlaps_existing = any(
            not (
                float(candidate["region_end"]) <= float(existing["region_start"])
                or float(candidate["region_start"]) >= float(existing["region_end"])
            )
            for existing in selected
        )
        if overlaps_existing:
            continue
        selected.append(candidate)
        if len(selected) >= int(max_regions):
            break

    return sorted(selected, key=lambda item: float(item["focus_time"]))


def _ensure_fullshot_stable_regions(series, *, max_regions=3):
    stable_regions = list(series.get("stable_regions") or [])
    if stable_regions:
        return stable_regions
    stable_regions = _compute_fullshot_stable_regions(series, max_regions=max_regions)
    series["stable_regions"] = stable_regions
    return stable_regions


def _render_fullshot_detail_snapshot(
    shot,
    *,
    tmin,
    tmax,
    use_mean=False,
    mean_scatter=False,
    lines_window=None,
    lines_overlap=None,
    vta_region=None,
    debug_shifts=False,
    ds=None,
    noelms=False,
    use_mm=False,
    fit=False,
    vta_te_target=0.1,
    cutrms=None,
    pinned_shifts=None,
    data=None,
    raw_eq=None,
    missing_diags=None,
):
    if data is not None:
        sliced_data, sliced_missing = slice_viewer_data_by_time(data, float(tmin), float(tmax))
        if not sliced_data:
            raise ValueError(f"No diagnostic data available in requested time range {float(tmin):.3f}-{float(tmax):.3f} s")
        missing_diags = sorted(set(missing_diags or []) | set(sliced_missing))
    else:
        sliced_data = None

    viewer = DualProfileViewer(
        shot,
        float(tmin),
        float(tmax),
        use_mean=use_mean,
        mean_scatter=mean_scatter,
        lines_window=lines_window,
        lines_overlap=lines_overlap,
        vta_region=vta_region,
        autoshift=True,
        debug_shifts=debug_shifts,
        ds=ds,
        noelms=noelms,
        use_mm=use_mm,
        cutrms=cutrms,
        fit=fit,
        use_colormap=False,
        vta_te_target=vta_te_target,
        pinned_shifts=pinned_shifts,
        data=sliced_data,
        raw_eq=raw_eq,
        missing_diags=missing_diags,
        show=False,
        verbose=False,
    )
    viewer._configure_time_colormap()
    viewer.build_figure()
    viewer.redraw()

    fig = viewer.fig
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plot_axes = [
        getattr(viewer, "axTe", None),
        getattr(viewer, "axNe", None),
        getattr(viewer, "axTeGrad", None),
        getattr(viewer, "axNeGrad", None),
    ]
    plot_axes = [ax for ax in plot_axes if ax is not None]
    if plot_axes:
        bbox = Bbox.union([ax.get_window_extent(renderer=renderer) for ax in plot_axes]).expanded(1.02, 1.04)
        bbox_inches = bbox.transformed(fig.dpi_scale_trans.inverted())
    else:
        bbox_inches = None

    png_buffer = BytesIO()
    fig.savefig(png_buffer, format="png", dpi=150, bbox_inches=bbox_inches, facecolor="white")
    png_buffer.seek(0)
    image = plt.imread(png_buffer)
    plt.close(fig)
    return image


def _format_shift_value(value, unit):
    if value is None or not np.isfinite(value):
        return "nan"
    return f"{float(value):+.3f} {unit}"


def _format_shift_summary(value, spread, unit):
    if value is None or not np.isfinite(value):
        return "nan"
    if spread is None or not np.isfinite(spread):
        return f"{float(value):+.3f} {unit}"
    return f"{float(value):+.3f} {unit} ± {float(spread):.3f} {unit}"


def format_fullshot_autoshift_series_report(series, *, shot=None):
    lines = []
    unit = str(series.get("shift_unit", ""))
    tmin = float(series.get("tmin", np.nan))
    tmax = float(series.get("tmax", np.nan))
    window = float(series.get("window", np.nan))
    overlap = float(series.get("overlap", np.nan))
    shot_text = "unknown" if shot is None else str(int(shot))

    lines.append(
        f"[FULLSHOT] shot={shot_text} range={tmin:.3f}-{tmax:.3f} s "
        f"window={window:.3f} s overlap={overlap:.3f} s unit={unit}"
    )
    selected_ranges = list(series.get("selected_ranges", []))
    if selected_ranges:
        lines.append(
            "[FULLSHOT] Selected ranges: "
            + ", ".join(f"[{start:.3f},{stop:.3f}]" for start, stop in selected_ranges)
        )
    lines.append("[FULLSHOT] Average offsets:")
    average_offsets = dict(series.get("average_offsets", {}))
    average_stdevs = dict(series.get("average_stdevs", {}))
    average_counts = dict(series.get("average_counts", {}))
    for diag in ["VTA", "ECE", "LIN", "IDA"]:
        lines.append(
            f"  {diag}: {_format_shift_summary(average_offsets.get(diag), average_stdevs.get(diag), unit)} "
            f"(n={int(average_counts.get(diag, 0))})"
        )
    median_offsets = dict(series.get("median_offsets", {}))
    median_counts = dict(series.get("median_counts", {}))
    lines.append("[FULLSHOT] Median offsets:")
    for diag in ["VTA", "ECE", "LIN", "IDA"]:
        lines.append(
            f"  {diag}: {_format_shift_value(median_offsets.get(diag), unit)} "
            f"(n={int(median_counts.get(diag, 0))})"
        )

    lin_ida_inp_shift_rho = float(series.get("lin_ida_inp_shift_rho", np.nan))
    if np.isfinite(lin_ida_inp_shift_rho):
        lines.append(f"[FULLSHOT] LIN ida.inp differential shift: {lin_ida_inp_shift_rho:+.5f} rho")

    lines.append("[FULLSHOT] Time series:")
    lines.append("time_s        VTA          ECE          LIN          IDA")
    time_axis = np.asarray(series.get("time", []), float)
    shift_map = {
        diag: np.asarray(dict(series.get("shifts", {})).get(diag, []), float)
        for diag in ["VTA", "ECE", "LIN", "IDA"]
    }
    for idx, time_value in enumerate(time_axis):
        values = []
        for diag in ["VTA", "ECE", "LIN", "IDA"]:
            diag_values = shift_map[diag]
            value = diag_values[idx] if idx < diag_values.size else np.nan
            values.append(f"{_format_shift_value(value, unit):>12}")
        lines.append(f"{time_value:7.3f} {' '.join(values)}")
    return "\n".join(lines)


def print_fullshot_autoshift_series_report(series, *, shot=None):
    print(format_fullshot_autoshift_series_report(series, shot=shot))


def format_viewer_shift_report(viewer):
    lines = []
    tmin = float(viewer.tmin) if viewer.tmin is not None else np.nan
    tmax = float(viewer.tmax) if viewer.tmax is not None else np.nan
    lines.append(
        f"[SHIFTS] shot={int(viewer.shot)} range={tmin:.3f}-{tmax:.3f} s unit={viewer.shift_unit}"
    )
    for diag in ["VTA", "ECE", "LIN", "IDA"]:
        if diag in getattr(viewer, "discarded_diags", set()):
            lines.append(f"  {diag}: discarded")
            continue
        if diag not in getattr(viewer, "available_diags", set()):
            lines.append(f"  {diag}: unavailable")
            continue
        lines.append(
            f"  {diag}: {_format_shift_value(getattr(viewer, 'shifts', {}).get(diag), viewer.shift_unit)}"
        )

    lin_ida_inp_shift_rho = float(getattr(viewer, "lin_ida_inp_shift_rho", np.nan))
    if np.isfinite(lin_ida_inp_shift_rho):
        lines.append(f"[SHIFTS] LIN ida.inp differential shift: {lin_ida_inp_shift_rho:+.5f} rho")
    return "\n".join(lines)


def print_viewer_shift_report(viewer):
    print(format_viewer_shift_report(viewer))


def summarize_ece_cutoff_status(
    shot,
    *,
    tmin=None,
    tmax=None,
    use_mean=False,
    mean_scatter=False,
    vta_region=None,
    ds=None,
    noelms=False,
    data=None,
    raw_eq=None,
    missing_diags=None,
):
    viewer = DualProfileViewer(
        shot,
        tmin,
        tmax,
        use_mean=use_mean,
        mean_scatter=mean_scatter,
        lines_window=None,
        lines_overlap=None,
        vta_region=vta_region,
        autoshift=False,
        debug_shifts=False,
        ds=ds,
        noelms=noelms,
        use_mm=False,
        fit=False,
        use_colormap=False,
        vta_te_target=0.1,
        data=data,
        raw_eq=raw_eq,
        missing_diags=missing_diags,
        show=False,
        verbose=False,
    )

    if "ECE" not in viewer.available_diags:
        status = "unavailable"
    elif viewer._is_diag_discarded("ECE"):
        status = "discarded"
    else:
        status = "usable"

    rho_window = getattr(viewer, "ece_discard_rho_window", None)
    if rho_window is None:
        rho_window_out = None
    else:
        rho_window_out = [float(rho_window[0]), float(rho_window[1])]

    return {
        "status": status,
        "recommended_use": status == "usable",
        "discard_reason": getattr(viewer, "discard_reasons", {}).get("ECE"),
        "rho_window": rho_window_out,
        "density_threshold": float(ECE_MIN_TRUSTED_DENSITY),
        "base_rho_window": [float(ECE_DISCARD_RHO_WINDOW[0]), float(ECE_DISCARD_RHO_WINDOW[1])],
        "available_diags": sorted(viewer.available_diags),
    }


def compute_fullshot_autoshift_series(
    shot,
    *,
    window,
    overlap=0.0,
    use_mean=False,
    mean_scatter=False,
    lines_window=None,
    lines_overlap=None,
    vta_region=None,
    debug_shifts=False,
    ds=None,
    noelms=False,
    use_mm=False,
    fit=False,
    vta_te_target=0.1,
    cutrms=None,
    pinned_shifts=None,
    data=None,
    raw_eq=None,
    missing_diags=None,
    selected_ranges=None,
):
    window = float(window)
    overlap = float(overlap)
    if window <= 0:
        raise ValueError("full-shot autoshift window must be positive")
    if overlap < 0:
        raise ValueError("full-shot autoshift overlap must be non-negative")
    if overlap >= window:
        raise ValueError("full-shot autoshift overlap must be smaller than the window")

    if data is None:
        loaded_data, failed = _load_live_viewer_data_cached(
            load_live_viewer_data,
            shot,
            None,
            None,
            vta_region=vta_region,
        )
    else:
        loaded_data = dict(data)
        failed = list(missing_diags or [])

    if not loaded_data:
        raise ValueError("No diagnostic data available for full-shot autoshift.")

    lin_bounds = _lin_time_bounds(loaded_data)
    if lin_bounds is not None:
        loaded_data, cropped_missing = slice_viewer_data_by_time(loaded_data, lin_bounds[0], lin_bounds[1])
        failed = sorted(set(failed) | set(cropped_missing))
        if not loaded_data:
            raise ValueError("No diagnostic data remain after cropping to LIN time coverage.")

    tmin, tmax = _loaded_time_bounds(loaded_data)
    fullshot_average_window = _fullshot_average_window(loaded_data)
    step = window - overlap
    selection_tmin = float(tmin)
    selection_tmax = float(tmax)
    selection_error_target = "loaded full-shot time coverage"
    if fullshot_average_window.get("valid", False):
        selection_tmin = max(selection_tmin, float(fullshot_average_window["fit_start"]))
        selection_tmax = min(selection_tmax, float(fullshot_average_window["fit_end"]))
        selection_error_target = "trimmed full-shot fit window"
    normalized_selected_ranges = _normalize_selected_ranges(
        selected_ranges,
        tmin=selection_tmin,
        tmax=selection_tmax,
    )
    if selected_ranges and not normalized_selected_ranges:
        raise ValueError(f"Selected ranges do not overlap the {selection_error_target}.")

    if normalized_selected_ranges:
        starts = []
        for range_start, range_stop in normalized_selected_ranges:
            starts.extend(np.arange(range_start, range_stop, step, dtype=float).tolist())
    else:
        starts = np.arange(tmin, tmax, step, dtype=float)
    starts_used = []
    stops_used = []
    centers = []
    bad_match_windows = []
    shift_series = {diag: [] for diag in ["VTA", "ECE", "LIN", "IDA"]}

    for start in starts:
        range_stop = tmax
        if normalized_selected_ranges:
            for selected_start, selected_stop in normalized_selected_ranges:
                if selected_start <= float(start) < selected_stop:
                    range_stop = selected_stop
                    break
        stop = min(float(start + window), float(range_stop), tmax)
        if stop <= start:
            continue
        stop_slice = stop if stop >= tmax else np.nextafter(stop, start)
        sliced, sliced_missing = slice_viewer_data_by_time(loaded_data, float(start), float(stop_slice))
        if not sliced:
            continue

        viewer = DualProfileViewer(
            shot,
            float(start),
            float(stop),
            use_mean=use_mean,
            mean_scatter=mean_scatter,
            lines_window=lines_window,
            lines_overlap=lines_overlap,
            vta_region=vta_region,
            autoshift=True,
            debug_shifts=debug_shifts,
            ds=ds,
            noelms=noelms,
            use_mm=use_mm,
            cutrms=cutrms,
            fit=fit,
            use_colormap=False,
            vta_te_target=vta_te_target,
            pinned_shifts=pinned_shifts,
            data=sliced,
            raw_eq=raw_eq,
            missing_diags=sorted(set(failed) | set(sliced_missing)),
            show=False,
            verbose=False,
        )
        starts_used.append(float(start))
        stops_used.append(float(stop))
        centers.append(0.5 * (float(start) + float(stop)))
        if getattr(viewer, "quality_rejected_diags", set()):
            bad_match_windows.append((float(start), float(stop)))
        available_diags = set(getattr(viewer, "available_diags", sliced.keys()))
        for diag in shift_series:
            if diag not in available_diags:
                shift_series[diag].append(np.nan)
            else:
                shift_series[diag].append(float(viewer.shifts.get(diag, np.nan)))

    if not centers:
        raise ValueError("No windows produced valid data for full-shot autoshift.")

    if normalized_selected_ranges:
        average_window = {
            "shot_start": float(tmin),
            "shot_end": float(tmax),
            "fit_start": float(min(start for start, _stop in normalized_selected_ranges)),
            "fit_end": float(max(stop for _start, stop in normalized_selected_ranges)),
            "valid": True,
            "source": "selected_ranges",
        }
    else:
        average_window = fullshot_average_window
    average_offsets = {}
    average_stdevs = {}
    average_counts = {}
    median_offsets = {}
    median_counts = {}
    for diag, values in shift_series.items():
        avg, spread, count = _robust_average_offset(
            centers,
            values,
            average_window["fit_start"],
            average_window["fit_end"],
        )
        average_offsets[diag] = avg
        average_stdevs[diag] = spread
        average_counts[diag] = count
        values_arr = np.asarray(values, float)
        finite = values_arr[np.isfinite(values_arr)]
        median_offsets[diag] = float(np.nanmedian(finite)) if finite.size else np.nan
        median_counts[diag] = int(finite.size)

    try:
        lin_ida_inp_shift_rho = _load_lin_ida_inp_shift(shot)
    except Exception:
        lin_ida_inp_shift_rho = np.nan

    series_tmin = float(min(start for start, _stop in normalized_selected_ranges)) if normalized_selected_ranges else float(tmin)
    series_tmax = float(max(stop for _start, stop in normalized_selected_ranges)) if normalized_selected_ranges else float(tmax)
    series = {
        "time": np.asarray(centers, float),
        "window_start": np.asarray(starts_used, float),
        "window_stop": np.asarray(stops_used, float),
        "window": window,
        "overlap": overlap,
        "tmin": series_tmin,
        "tmax": series_tmax,
        "shift_unit": "mm" if use_mm else "ρ",
        "shifts": {diag: np.asarray(values, float) for diag, values in shift_series.items()},
        "average_window": average_window,
        "average_offsets": average_offsets,
        "average_stdevs": average_stdevs,
        "average_counts": average_counts,
        "median_offsets": median_offsets,
        "median_counts": median_counts,
        "lin_ida_inp_shift_rho": float(lin_ida_inp_shift_rho),
        "bad_match_windows": _merge_time_windows(bad_match_windows),
        "selection_mode": "selected_ranges" if normalized_selected_ranges else "fullshot",
        "selected_ranges": list(normalized_selected_ranges),
        "selected_ranges_text": _format_selected_ranges_text(normalized_selected_ranges),
    }
    series["stable_regions"] = _compute_fullshot_stable_regions(series, max_regions=3)
    return series


def plot_fullshot_autoshift_series(
    shot,
    *,
    window,
    overlap=0.0,
    use_mean=False,
    mean_scatter=False,
    lines_window=None,
    lines_overlap=None,
    vta_region=None,
    autoshift=True,
    debug_shifts=False,
    ds=None,
    noelms=False,
    use_mm=False,
    fit=False,
    vta_te_target=0.1,
    cutrms=None,
    pinned_shifts=None,
    data=None,
    raw_eq=None,
    missing_diags=None,
    selected_ranges=None,
    output_formats=None,
    show=True,
):
    series = compute_fullshot_autoshift_series(
        shot,
        window=window,
        overlap=overlap,
        use_mean=use_mean,
        mean_scatter=mean_scatter,
        lines_window=lines_window,
        lines_overlap=lines_overlap,
        vta_region=vta_region,
        debug_shifts=debug_shifts,
        ds=ds,
        noelms=noelms,
        use_mm=use_mm,
        fit=fit,
        vta_te_target=vta_te_target,
        cutrms=cutrms,
        pinned_shifts=pinned_shifts,
        data=data,
        raw_eq=raw_eq,
        missing_diags=missing_diags,
        selected_ranges=selected_ranges,
    )

    stable_regions = _ensure_fullshot_stable_regions(series, max_regions=3)
    output_formats = ["png"] if output_formats is None else list(dict.fromkeys(output_formats))

    fig = plt.figure(figsize=(15, 11))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[2.4, 1.4], hspace=0.28, wspace=0.16)
    ax = fig.add_subplot(gs[0, :])
    time_axis = series["time"]
    plotted = 0
    for diag in ["VTA", "ECE", "LIN", "IDA"]:
        values = np.asarray(series["shifts"][diag], float)
        if not np.any(np.isfinite(values)):
            continue
        ax.plot(
            time_axis,
            values,
            marker="o",
            ms=4.0,
            lw=1.8,
            color=DIAG_COLOURS.get(diag, "#444444"),
            label=diag,
        )
        plotted += 1

        avg_value = float(series["average_offsets"].get(diag, np.nan))
        if np.isfinite(avg_value):
            avg_label = f"{int(np.rint(avg_value))} (mm)" if use_mm else f"{avg_value:+.4f}"
            ax.axhline(
                avg_value,
                color=DIAG_COLOURS.get(diag, "#444444"),
                lw=1.4,
                ls="--",
                alpha=0.28,
                label=avg_label,
            )

    if plotted == 0:
        raise ValueError("No autoshift values were produced for plotting.")

    avg_window = series.get("average_window", {})
    fit_start = avg_window.get("fit_start")
    fit_end = avg_window.get("fit_end")
    if fit_start is not None and fit_end is not None and fit_end > fit_start:
        ax.axvspan(fit_start, fit_end, color="#777777", alpha=0.06, zorder=0)
    for region in stable_regions:
        ax.axvspan(
            float(region["focus_start"]),
            float(region["focus_end"]),
            color="#777777",
            alpha=0.14,
            zorder=0,
        )

    ax.axhline(0.0, color="#777777", lw=1.0, ls="--", alpha=0.7)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("R shift [mm]" if use_mm else r"$\rho$ shift")
    ax.set_title(
        f"Autoshift vs Time • Shot {shot} • window={series['window']:.3f} s"
        f" • overlap={series['overlap']:.3f} s"
        f" • {series.get('selection_mode', 'fullshot')}"
        f" • T_sep={vta_te_target:g} keV"
    )
    ax.set_xlim(series["tmin"], series["tmax"])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    lin_ida_inp_shift_rho = float(series.get("lin_ida_inp_shift_rho", np.nan))
    if np.isfinite(lin_ida_inp_shift_rho):
        if use_mm:
            ida_text = f"LIN ida.inp: {1000.0 * lin_ida_inp_shift_rho:+.3g} mm"
        else:
            ida_text = f"LIN ida.inp: {lin_ida_inp_shift_rho:+.3g} rho"
        ax.text(
            0.99,
            0.02,
            ida_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color=DIAG_COLOURS.get("LIN", "#444444"),
            alpha=0.85,
        )
    detail_axes = [fig.add_subplot(gs[1, idx]) for idx in range(3)]
    for idx, detail_ax in enumerate(detail_axes):
        if idx >= len(stable_regions):
            detail_ax.axis("off")
            detail_ax.text(0.5, 0.5, "No stable window", ha="center", va="center", color="#666666")
            continue

        region = stable_regions[idx]
        snapshot = _render_fullshot_detail_snapshot(
            shot,
            tmin=float(region["focus_start"]),
            tmax=float(region["focus_end"]),
            use_mean=use_mean,
            mean_scatter=mean_scatter,
            lines_window=lines_window,
            lines_overlap=lines_overlap,
            vta_region=vta_region,
            debug_shifts=debug_shifts,
            ds=ds,
            noelms=noelms,
            use_mm=use_mm,
            fit=fit,
            vta_te_target=vta_te_target,
            cutrms=cutrms,
            pinned_shifts=pinned_shifts,
            data=data,
            raw_eq=raw_eq,
            missing_diags=missing_diags,
        )
        detail_ax.imshow(snapshot)
        detail_ax.set_title(
            f"Stable window {idx + 1}: {region['focus_start']:.3f}-{region['focus_end']:.3f} s",
            fontsize=10,
        )
        detail_ax.set_xticks([])
        detail_ax.set_yticks([])
        detail_ax.set_frame_on(False)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.05, hspace=0.28, wspace=0.16)

    if "png" in output_formats:
        png_path = _default_fullshot_output_path(
            shot,
            series["tmin"],
            series["tmax"],
            series["window"],
            series["overlap"],
            use_mm,
            suffix="png",
            selected_ranges=series.get("selected_ranges"),
        )
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=200, bbox_inches="tight")
        print(f"[SAVED] {png_path}")
    if "csv" in output_formats:
        csv_path = _default_fullshot_output_path(
            shot,
            series["tmin"],
            series["tmax"],
            series["window"],
            series["overlap"],
            use_mm,
            suffix="csv",
            selected_ranges=series.get("selected_ranges"),
        )
        _save_fullshot_csv(series, csv_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return series


class DualProfileViewer:
    @staticmethod
    def _apply_ne_in_the_bin_cutoff(diag, x, y, *extra_series):
        x = np.asarray(x, float)
        series = [np.asarray(y, float), *(np.asarray(arr, float) for arr in extra_series)]
        if x.ndim != 1 or any(arr.ndim != 1 or arr.shape != x.shape for arr in series):
            raise ValueError("n_e in-the-bin cutoff expects matched 1D traces")

        keep = np.isfinite(x)
        for arr in series:
            keep &= np.isfinite(arr)
        x = x[keep]
        series = [arr[keep] for arr in series]
        if x.size < 4:
            return None

        if diag == "VTA":
            keep = x <= float(VTA_NE_PLOT_RHO_MAX)
            x = x[keep]
            series = [arr[keep] for arr in series]
        elif diag == "LIN":
            cut_idx = 0
            y_main = series[0]
            for i in range(x.size - 2, -1, -1):
                if (
                    x[i] >= float(LIN_NE_IN_THE_BIN_RHO_MAX)
                    or x[i + 1] >= float(LIN_NE_IN_THE_BIN_RHO_MAX)
                ):
                    continue
                if y_main[i] < y_main[i + 1]:
                    cut_idx = i + 1
                    break
            x = x[cut_idx:]
            series = [arr[cut_idx:] for arr in series]

        if x.size < 4:
            return None
        return (x, *series)

    def __init__(self, shot, tmin, tmax, use_mean=False, mean_scatter=False,
                 lines_window=None, lines_overlap=None, vta_region=None,
                 autoshift=False, debug_shifts=False, ds=None, noelms=False, use_mm=False,
                 cutrms=None, fit=False, use_colormap=False, vta_te_target=0.1, data=None, raw_eq=None,
                 missing_diags=None, pinned_shifts=None, output_path=None, show=True, verbose=True):

        self.shot = shot
        self.tmin = tmin
        self.tmax = tmax
        self.show = bool(show)
        self.verbose = bool(verbose)
        self.output_path = None if output_path is None else Path(output_path)
        self.use_mean = bool(use_mean)
        self.mean_window = None if isinstance(use_mean, bool) else float(use_mean)
        if self.mean_window is not None and self.mean_window <= 0:
            self.mean_window = None
        self.mean_scatter = mean_scatter  # currently not used explicitly
        self.lines_window = lines_window
        self.lines_overlap = lines_overlap
        self.vta_region = vta_region      # None / "top" / "bot"
        self.autoshift = autoshift
        self.debug_shifts = debug_shifts
        self.ds = ds
        self.noelms = bool(noelms)
        self.use_mm = use_mm
        self.cutrms = None if cutrms is None or float(cutrms) <= 0.0 else float(cutrms)
        self.fit = fit
        self.use_colormap = use_colormap
        self.vta_te_target = float(vta_te_target)
        self.raw_eq = raw_eq
        self.shift_unit = "mm" if self.use_mm else "ρ"
        self._mm_warned = set()
        self._time_cmap = None
        self._time_norm = None
        self.pinned_shifts = {
            str(diag).upper(): float(value)
            for diag, value in (dict(pinned_shifts or {})).items()
            if str(diag).upper() in {"VTA", "ECE", "LIN", "IDA"}
        }

        self.shifts = self._default_shifts()
        self.lin_ida_inp_shift_rho = np.nan
        self.visible = {d: False for d in ["VTA", "ECE", "LIN", "IDA"]}
        self.available_diags = set()
        self.discarded_diags = set()
        self.quality_rejected_diags = set()
        self.discard_reasons = {}
        self.ece_discard_rho_window = None
        self.match_quality = {}
        self.textboxes = {}
        self.toggles = {}

        # Scalar formatter reused for density axis
        self._scalar_formatter = ScalarFormatter(useMathText=True)
        self._scalar_formatter.set_powerlimits((-2, 2))

        if data is None:
            loaded_data, failed = _load_live_viewer_data_cached(
                load_live_viewer_data,
                shot,
                tmin,
                tmax,
                vta_region=self.vta_region,
            )
        else:
            loaded_data = dict(data)
            failed = list(missing_diags or [])

        filtered_data = apply_elm_filter_to_viewer_data(loaded_data, self.shot, self.noelms)
        self.data = apply_time_binning_to_viewer_data(filtered_data, self.ds)
        if not self.data:
            raise ValueError("No diagnostic data available for viewer.")
        self.available_diags = set(self.data.keys())
        self.visible = {d: (d in self.available_diags) for d in ["VTA", "ECE", "LIN", "IDA"]}
        self._refresh_ece_discard_status()

        # Summary of what loaded
        loaded = list(self.data.keys())
        if self.verbose:
            print(f"[LOAD] Loaded: {loaded} | Failed/Unavailable: {failed}")
        if data is None and self.verbose:
            for diag in failed:
                print_data_not_available(diag)
        if self.use_mm and self.verbose:
            print("[MM] True radial-shift mode is enabled; supported diagnostics are VTA, ECE, and LIN.")
        if self.use_mean and self.verbose:
            if self.mean_window is None:
                print("[MEAN] Full-duration summary mode is enabled with p10-p90 shading.")
            else:
                print(f"[MEAN] Windowed summary mode is enabled with {self.mean_window:.4f} s windows and p10-p90 shading.")
        if self.ds is not None and self.verbose:
            print(f"[BINNING] Applied time binning with ds={self.ds:.3f} s")
        if self.noelms and self.verbose:
            print("[ELM] Excluding ELM-overlapping time slices using the ELM shotfile.")
        if self.use_colormap and self.verbose:
            print("[CMAP] Derivative heatmaps enabled for gradient panels.")
        if self.pinned_shifts and self.verbose:
            pinned_text = ", ".join(
                f"{diag}={value:+.3f} {self.shift_unit}" for diag, value in sorted(self.pinned_shifts.items())
            )
            print(f"[SHIFT-LOCK] Fixed shifts: {pinned_text}")
        if self.cutrms is not None and self.verbose:
            print(f"[AUTOSHIFT] Relative RMS quality cutoff enabled: cutrms={self.cutrms:.3f}")

        try:
            self.lin_ida_inp_shift_rho = _load_lin_ida_inp_shift(self.shot)
        except Exception as exc:
            if self.verbose:
                print(f"[IDA.INP] LIN differential shift unavailable: {exc}")

        if self.autoshift:
            self.apply_autoshift()

        if self.show or self.output_path is not None:
            self._configure_time_colormap()
            self.build_figure()
            self.redraw()
            if self.output_path is not None:
                self.save_figure(self.output_path)
            if self.show:
                plt.show()
            else:
                plt.close(self.fig)

    def save_figure(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"[SAVED] {path}")

    def _configure_time_colormap(self):
        if not self.use_colormap:
            return
        times = []
        for d in self.data.values():
            t = d.get("time")
            if t is None:
                continue
            times.append(np.asarray(t, float).reshape(-1))
        if not times:
            return
        time_values = np.concatenate(times)
        self._time_cmap, self._time_norm = build_time_colormap(time_values)

    def _diag_heading_label(self, diag):
        label = diag
        if self.use_mm and diag not in MM_SUPPORTED_DIAGS:
            label = f"{diag} (n/a)"
        if diag in self.pinned_shifts:
            label = f"{label} (fixed {self.pinned_shifts[diag]:+.3g} {self.shift_unit})"
        if diag == "LIN" and np.isfinite(self.lin_ida_inp_shift_rho):
            if self.use_mm:
                label = f"{label} ({self._lin_ida_inp_shift_mm():+.3g} mm from ida.inp)"
            else:
                label = f"{label} ({self.lin_ida_inp_shift_rho:+.3g} from ida.inp)"
        return label

    def _lin_ida_inp_shift_mm(self):
        if not np.isfinite(self.lin_ida_inp_shift_rho):
            return np.nan
        return 1000.0 * float(self.lin_ida_inp_shift_rho)

    def _mm_shift_bounds(self, diag):
        limit = MM_SHIFT_LIMITS.get(diag)
        if limit is None:
            return None
        if diag == "LIN":
            base_shift_mm = self._lin_ida_inp_shift_mm()
            if np.isfinite(base_shift_mm):
                return (-float(limit) - base_shift_mm, float(limit) - base_shift_mm)
        return (-float(limit), float(limit))

    def _apply_shift_constraints(self, diag, shift_value, *, source):
        shift_value = float(shift_value)
        if diag in self.pinned_shifts:
            pinned_value = float(self.pinned_shifts[diag])
            if self.verbose and not np.isclose(shift_value, pinned_value):
                print(
                    f"[SHIFT-LOCK] {diag} {source} ignored; diagnostic is pinned at "
                    f"{pinned_value:+.4f} {self.shift_unit}"
                )
            return pinned_value
        if not self.use_mm:
            return shift_value
        bounds = self._mm_shift_bounds(diag)
        if bounds is None:
            return shift_value
        lower, upper = bounds
        clamped = min(max(shift_value, lower), upper)
        if self.verbose and not np.isclose(clamped, shift_value):
            base_text = ""
            if diag == "LIN" and np.isfinite(self._lin_ida_inp_shift_mm()):
                base_text = f" after ida.inp base {self._lin_ida_inp_shift_mm():+.3f} mm"
            print(
                f"[SHIFT-LIMIT] {diag} {source} clamped from {shift_value:+.4f} mm "
                f"to {clamped:+.4f} mm within [{lower:+.4f}, {upper:+.4f}] mm{base_text}"
            )
        return clamped

    def _ece_match_rho_window(self):
        base_lo, base_hi = ECE_AUTOSHIFT_BASE_RHO_WINDOW
        return self._ece_density_gated_window((base_lo, base_hi), allow_fallback=True)

    def _ece_density_gated_window(self, base_window, *, allow_fallback):
        base_lo, base_hi = map(float, base_window)
        if "ne" not in self.data.get("VTA", {}):
            return (base_lo, base_hi) if allow_fallback else None

        try:
            ne_trace = self._get_shift_trace("VTA", "ne", shift_override=self.shifts.get("VTA", 0.0))
        except Exception:
            ne_trace = None
        if ne_trace is None:
            return (base_lo, base_hi) if allow_fallback else None

        rho_ne, ne_values = ne_trace
        rho_ne = np.asarray(rho_ne, float)
        ne_values = np.asarray(ne_values, float)
        valid = (
            np.isfinite(rho_ne)
            & np.isfinite(ne_values)
            & (rho_ne >= float(base_lo))
            & (rho_ne <= float(base_hi))
            & (ne_values >= float(ECE_MIN_TRUSTED_DENSITY))
        )
        if np.count_nonzero(valid) < 2:
            if self.verbose:
                print(
                    f"[AUTOSHIFT] ECE density gate unavailable; using default rho window "
                    f"{base_lo:.5f}-{base_hi:.5f}"
                )
            return (base_lo, base_hi) if allow_fallback else None

        rho_lo = max(float(base_lo), float(np.nanmin(rho_ne[valid])))
        rho_hi = min(float(base_hi), float(np.nanmax(rho_ne[valid])))
        if not np.isfinite(rho_lo) or not np.isfinite(rho_hi) or rho_hi <= rho_lo:
            return (base_lo, base_hi) if allow_fallback else None
        if self.verbose:
            print(
                f"[AUTOSHIFT] ECE density-gated rho window: {rho_lo:.5f}-{rho_hi:.5f} "
                f"for n_e >= {ECE_MIN_TRUSTED_DENSITY:.3g}"
            )
        return (rho_lo, rho_hi)

    def _is_shift_pinned(self, diag):
        return diag in self.pinned_shifts

    def _is_diag_discarded(self, diag):
        diag = str(diag).upper()
        return diag in self.discarded_diags or diag in self.quality_rejected_diags

    def _record_match_quality(self, diag, *, quality, threshold=None, label=None):
        diag = str(diag).upper()
        info = dict(quality)
        if threshold is not None:
            info["threshold"] = float(threshold)
        if label is not None:
            info["label"] = str(label)
        self.match_quality[diag] = info

    def _apply_match_quality_gate(self, diag, quality, *, label):
        diag = str(diag).upper()
        self._record_match_quality(diag, quality=quality, threshold=self.cutrms, label=label)
        self.quality_rejected_diags.discard(diag)
        self.discard_reasons.pop(diag, None)
        if self.cutrms is None:
            return False
        rel_rms = float(quality.get("rel_rms", np.nan))
        if np.isfinite(rel_rms) and rel_rms <= float(self.cutrms):
            return False
        self.quality_rejected_diags.add(diag)
        self.discard_reasons[diag] = f"relative RMS mismatch {rel_rms:.3f} > cutrms {self.cutrms:.3f}"
        self.visible[diag] = False
        self.shifts[diag] = np.nan
        self._sync_discarded_ui(diag)
        if self.verbose:
            print(
                f"[AUTOSHIFT] {diag} discarded: relative RMS mismatch={rel_rms:.3f} "
                f"> cutrms={self.cutrms:.3f} ({label})"
            )
        return True

    def _refresh_ece_discard_status(self):
        self.discarded_diags.discard("ECE")
        self.discard_reasons.pop("ECE", None)
        self.ece_discard_rho_window = None
        if "ECE" not in self.data or "Te" not in self.data.get("ECE", {}):
            return

        rho_window = self._ece_density_gated_window(ECE_DISCARD_RHO_WINDOW, allow_fallback=False)
        if rho_window is None:
            self.discarded_diags.add("ECE")
            self.discard_reasons["ECE"] = (
                "no VTA high-density region available in "
                f"rho={ECE_DISCARD_RHO_WINDOW[0]:.2f}-{ECE_DISCARD_RHO_WINDOW[1]:.2f}"
            )
            self.visible["ECE"] = False
            self._sync_discarded_ui("ECE")
            if self.verbose:
                print(
                    "[ECE] discarded: no VTA high-density region available in "
                    f"rho={ECE_DISCARD_RHO_WINDOW[0]:.2f}-{ECE_DISCARD_RHO_WINDOW[1]:.2f}"
                )
            return

        self.ece_discard_rho_window = (float(rho_window[0]), float(rho_window[1]))
        ece_trace = self._build_mean_trace_for_alignment("ECE", "Te")
        if ece_trace is None:
            self.discarded_diags.add("ECE")
            self.discard_reasons["ECE"] = "mean Te trace unavailable"
            self.visible["ECE"] = False
            self._sync_discarded_ui("ECE")
            if self.verbose:
                print("[ECE] discarded: mean Te trace unavailable")
            return

        rho_lo, rho_hi = rho_window
        ece_x, ece_y = ece_trace
        valid = (
            np.isfinite(ece_x)
            & np.isfinite(ece_y)
            & (np.asarray(ece_x, float) >= float(rho_lo))
            & (np.asarray(ece_x, float) <= float(rho_hi))
        )
        if not np.any(valid):
            self.discarded_diags.add("ECE")
            self.discard_reasons["ECE"] = f"no Te data in trusted region rho={rho_lo:.5f}-{rho_hi:.5f}"
            self.visible["ECE"] = False
            self._sync_discarded_ui("ECE")
            if self.verbose:
                print(
                    "[ECE] discarded: no Te data in the trusted region "
                    f"rho={rho_lo:.5f}-{rho_hi:.5f}"
                )
            return

        self._sync_discarded_ui("ECE")

    def _textbox_display_value(self, diag):
        if self._is_diag_discarded(diag):
            return "discarded"
        return f"{self.shifts[diag]:.3f}"

    def _set_textbox_value(self, diag):
        if diag not in self.textboxes:
            return
        textbox = self.textboxes[diag]
        rendered = self._textbox_display_value(diag)
        old_eventson = getattr(textbox, "eventson", True)
        textbox.eventson = False
        textbox.set_val(rendered)
        textbox.eventson = old_eventson
        if hasattr(textbox, "text_disp"):
            textbox.text_disp.set_color("#777777" if self._is_diag_discarded(diag) else "#111111")

    def _sync_discarded_ui(self, diag):
        self._set_textbox_value(diag)
        if diag in self.toggles:
            should_show = self.visible.get(diag, False) and not self._is_diag_discarded(diag)
            current = self.toggles[diag].get_status()[0]
            if current and not should_show:
                self.toggles[diag].set_active(0)

    def _build_mean_trace_for_alignment(self, diag, field, *, shift_override=None):
        d = self.data.get(diag)
        if d is None or field not in d:
            return None

        saved = None
        if shift_override is not None:
            saved = self.shifts.get(diag, 0.0)
            self.shifts[diag] = float(shift_override)

        try:
            rhop_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
            if not supported or rhop_t is None:
                return None

            y = self._prepare_autoshift_field(field, d[field])
            if rhop_t.shape != y.shape:
                rho_rep = d.get("rhop", None)
                if rho_rep is None:
                    return None
                rhop_t = np.asarray(rho_rep, float)
                if rhop_t.shape != y.shape:
                    return None

            if y.ndim == 2:
                summary = self._summary_trace_with_band(
                    rhop_t,
                    y,
                    time_vec=d.get("time"),
                    shift=shift,
                    diag=diag,
                )
                if summary is not None:
                    x, y_center = summary[:2]
                    if field == "ne":
                        clipped = self._apply_ne_in_the_bin_cutoff(diag, x, y_center)
                        if clipped is None:
                            return None
                        x, y_center = clipped
                    return x, y_center
                rho_base = np.nanmedian(rhop_t, axis=0)
                y_center = np.nanmean(y, axis=0)
            else:
                rho_base = np.asarray(rhop_t, float).reshape(-1)
                y_center = np.asarray(y, float).reshape(-1)

            x, y_center, _ = pf.sort_profile_by_rho(
                rho_base + (0.0 if self.use_mm else float(shift)),
                y_center,
            )
            sigma = float(SUMMARY_TRACE_SMOOTH_SIGMA.get(diag, 0.0) or 0.0)
            if sigma > 0.0 and x.size >= 4:
                _, y_center = smooth_outline_trace(x, y_center, sigma_points=sigma)
            if field == "ne":
                clipped = self._apply_ne_in_the_bin_cutoff(diag, x, y_center)
                if clipped is None:
                    return None
                x, y_center = clipped
            if x.size < 4:
                return None
            return x, y_center
        finally:
            if saved is not None:
                self.shifts[diag] = saved

    def _build_percentile_trace_for_alignment(self, diag, field, *, percentile, shift_override=None):
        d = self.data.get(diag)
        if d is None or field not in d:
            return None

        saved = None
        if shift_override is not None:
            saved = self.shifts.get(diag, 0.0)
            self.shifts[diag] = float(shift_override)

        try:
            rhop_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
            if not supported or rhop_t is None:
                return None

            y = self._prepare_autoshift_field(field, d[field])
            if rhop_t.shape != y.shape:
                rho_rep = d.get("rhop", None)
                if rho_rep is None:
                    return None
                rhop_t = np.asarray(rho_rep, float)
                if rhop_t.shape != y.shape:
                    return None

            if y.ndim == 2:
                trace = self._summary_percentile_trace(
                    rhop_t,
                    y,
                    percentile=percentile,
                    time_vec=d.get("time"),
                    shift=shift,
                    diag=diag,
                )
                if trace is None:
                    return None
                x, y_trace = trace
            else:
                rho_base = np.asarray(rhop_t, float).reshape(-1)
                y_trace = np.asarray(y, float).reshape(-1)
                x, y_trace, _ = pf.sort_profile_by_rho(
                    rho_base + (0.0 if self.use_mm else float(shift)),
                    y_trace,
                )

            if field == "ne":
                clipped = self._apply_ne_in_the_bin_cutoff(diag, x, y_trace)
                if clipped is None:
                    return None
                x, y_trace = clipped
            if x.size < 4:
                return None
            return x, y_trace
        finally:
            if saved is not None:
                self.shifts[diag] = saved

    def apply_autoshift(self):
        if "VTA" not in self.data:
            if self.verbose:
                print("[AUTOSHIFT] VTA not loaded; skipping autoshift")
            return

        vta = self.data["VTA"]
        if "Te" not in vta or "rhop_t" not in vta:
            if self.verbose:
                print("[AUTOSHIFT] VTA Te/rho data missing; skipping autoshift")
            return

        try:
            if self._is_shift_pinned("VTA"):
                self.shifts["VTA"] = float(self.pinned_shifts["VTA"])
                if self.verbose:
                    print(f"[AUTOSHIFT] VTA pinned at {self.shifts['VTA']:+.5f} {self.shift_unit}")
            elif self.fit and self.lines_window and self.lines_overlap is not None:
                shift, rho_cross, _x_line, _y_line, _x_fit, _y_fit = compute_vta_lines_autoshift(
                    vta,
                    self.lines_window,
                    self.lines_overlap,
                    debug=self.debug_shifts,
                    target_y=self.vta_te_target,
                )
                self.shifts["VTA"] = self._apply_shift_constraints(
                    "VTA",
                    self._convert_shift_for_mode(shift, "VTA"),
                    source="autoshift",
                )
                if self.verbose:
                    print(
                        f"[AUTOSHIFT] VTA lines+segmented-fit: rho(Te={self.vta_te_target:g} keV)={rho_cross:.5f} "
                        f"-> shift={self.shifts['VTA']:+.5f} {self.shift_unit}"
                    )
            else:
                shift_value, rho_cross, source = self._solve_vta_target_shift(self.vta_te_target)
                self.shifts["VTA"] = self._apply_shift_constraints("VTA", shift_value, source="autoshift")
                if self.verbose:
                    print(
                        f"[AUTOSHIFT] VTA {source}: rho(Te={self.vta_te_target:g} keV)={rho_cross:.5f} "
                        f"-> shift={self.shifts['VTA']:+.5f} {self.shift_unit}"
                    )
        except Exception as exc:
            if self.verbose:
                print(f"[AUTOSHIFT] VTA shift failed: {exc}")
            self.shifts["VTA"] = 0.0
            return

        if self._is_shift_pinned("LIN"):
            self.shifts["LIN"] = float(self.pinned_shifts["LIN"])
            if self.verbose:
                print(f"[AUTOSHIFT] LIN pinned at {self.shifts['LIN']:+.5f} {self.shift_unit}")
        elif "LIN" in self.data and "ne" in vta and "ne" in self.data["LIN"]:
            try:
                vta_trace = self._build_percentile_trace_for_alignment(
                    "VTA",
                    "ne",
                    percentile=VTA_NE_PERCENTILE_LINE,
                    shift_override=self.shifts["VTA"],
                )
                if vta_trace is None:
                    raise ValueError("Missing VTA percentile trace for LIN alignment")
                ref_x, ref_y = vta_trace
                lin_lb = pf.lin_fit_lower_bound(
                    *pf.build_summary_trace(
                        self.data["LIN"]["rhop_t"],
                        self.data["LIN"]["ne"],
                        mode=self._autoshift_summary_mode(),
                    )[:2]
                )
                lin_trace = self._build_mean_trace_for_alignment("LIN", "ne")
                if lin_trace is None:
                    raise ValueError("Missing LIN mean trace for alignment")
                lin_x, lin_y = lin_trace
                keep = np.asarray(lin_x, float) >= float(lin_lb)
                lin_x = np.asarray(lin_x, float)[keep]
                lin_y = np.asarray(lin_y, float)[keep]
                if lin_x.size < 4:
                    raise ValueError("LIN mean trace too sparse after lower-bound cutoff")
                lin_shift_rho, lin_score = pf.optimize_relative_shift(
                    ref_x=ref_x,
                    ref_y=ref_y,
                    mov_x=lin_x,
                    mov_y=lin_y,
                    rho_window=(0.99, 1.01),
                    max_abs_shift=0.01,
                    debug=self.debug_shifts,
                    label="LIN-vs-VTA-ne",
                )
                lin_shift = self._convert_shift_for_mode(lin_shift_rho, "LIN")
                lin_quality = None
                if self.cutrms is not None:
                    lin_quality = pf.evaluate_relative_shift_quality(
                        ref_x=ref_x,
                        ref_y=ref_y,
                        mov_x=lin_x,
                        mov_y=lin_y,
                        rho_window=(0.99, 1.01),
                        shift=lin_shift_rho,
                    )
                if lin_quality is None or not self._apply_match_quality_gate("LIN", lin_quality, label="LIN-vs-VTA-ne"):
                    self.shifts["LIN"] = self._apply_shift_constraints("LIN", lin_shift, source="autoshift")
                    if self.verbose:
                        quality_text = "" if lin_quality is None else f", rel_rms={lin_quality['rel_rms']:.3f}"
                        print(
                            f"[AUTOSHIFT] LIN fit: shift={lin_shift:+.5f} {self.shift_unit} "
                            f"(mse={lin_score:.3e}{quality_text})"
                        )
            except Exception as exc:
                if self.verbose:
                    print(f"[AUTOSHIFT] LIN shift failed: {exc}")

        if self._is_shift_pinned("ECE"):
            self.shifts["ECE"] = float(self.pinned_shifts["ECE"])
            if self.verbose:
                print(f"[AUTOSHIFT] ECE pinned at {self.shifts['ECE']:+.5f} {self.shift_unit}")
        elif "ECE" in self.data and "Te" in self.data["ECE"]:
            self._refresh_ece_discard_status()
            if self._is_diag_discarded("ECE"):
                if self.verbose:
                    print("[AUTOSHIFT] ECE discarded; skipping shift fit")
                return
            try:
                vta_trace = self._build_mean_trace_for_alignment(
                    "VTA",
                    "Te",
                    shift_override=self.shifts["VTA"],
                )
                ece_trace = self._build_mean_trace_for_alignment("ECE", "Te")
                if vta_trace is None or ece_trace is None:
                    raise ValueError("Missing mean traces for VTA/ECE alignment")
                ref_x, ref_y = vta_trace
                ece_x, ece_y = ece_trace
                ece_rho_window = self._ece_match_rho_window()
                ece_shift_rho, ece_score = pf.optimize_relative_shift(
                    ref_x=ref_x,
                    ref_y=ref_y,
                    mov_x=ece_x,
                    mov_y=ece_y,
                    rho_window=ece_rho_window,
                    debug=self.debug_shifts,
                    label="ECE-vs-VTA-Te-mean",
                )
                ece_shift = self._convert_shift_for_mode(ece_shift_rho, "ECE")
                ece_quality = None
                if self.cutrms is not None:
                    ece_quality = pf.evaluate_relative_shift_quality(
                        ref_x=ref_x,
                        ref_y=ref_y,
                        mov_x=ece_x,
                        mov_y=ece_y,
                        rho_window=ece_rho_window,
                        shift=ece_shift_rho,
                    )
                if ece_quality is None or not self._apply_match_quality_gate("ECE", ece_quality, label="ECE-vs-VTA-Te-mean"):
                    self.shifts["ECE"] = self._apply_shift_constraints("ECE", ece_shift, source="autoshift")
                    if self.verbose:
                        quality_text = "" if ece_quality is None else f", rel_rms={ece_quality['rel_rms']:.3f}"
                        print(
                            f"[AUTOSHIFT] ECE mean-trace fit: shift={self.shifts['ECE']:+.5f} "
                            f"{self.shift_unit} (mse={ece_score:.3e}{quality_text})"
                        )
            except Exception as exc:
                if self.verbose:
                    print(f"[AUTOSHIFT] ECE mean-trace shift failed: {exc}")

    def _convert_shift_for_mode(self, rho_shift, diag):
        if not self.use_mm:
            return float(rho_shift)
        d = self.data.get(diag)
        if not d or "time" not in d:
            return float(rho_shift)
        time_mid = float(np.nanmedian(np.asarray(d["time"], float)))
        try:
            # Store physical radial shifts in mm so the UI and mm-mode geometry stay aligned.
            return float(rhopol_to_meters(float(rho_shift), self.shot, time_mid, raw_eq=self.raw_eq) * 1000.0)
        except Exception as exc:
            if self.verbose:
                print(f"[MM] {diag} rho-to-mm conversion failed: {exc}; keeping rho-equivalent shift")
            return float(rho_shift)

    def _solve_vta_target_shift(self, target_y):
        saved_vta_shift = self.shifts.get("VTA", 0.0)
        self.shifts["VTA"] = 0.0
        try:
            rho_cross, source = self._find_te_target_crossing("VTA", target_y=target_y)
        finally:
            self.shifts["VTA"] = saved_vta_shift

        if not self.use_mm:
            return self._convert_shift_for_mode(1.0 - rho_cross, "VTA"), rho_cross, source

        initial_shift = self._convert_shift_for_mode(1.0 - rho_cross, "VTA")
        solved_shift, solved_rho_cross = self._solve_mm_shift_for_target_crossing(
            "VTA",
            target_y=target_y,
            initial_shift=initial_shift,
        )
        return solved_shift, solved_rho_cross, f"{source}, mm-solved"

    def _trace_crossing_for_shift(self, diag, field, *, target_y, shift_value):
        trace = self._get_shift_trace(
            diag,
            field,
            shift_override=shift_value,
            x_min=None,
        )
        if trace is None:
            raise ValueError(f"{diag} {field} trace too sparse for shifted crossing")
        x_trace, y_trace = trace
        return self._find_target_crossing(x_trace, y_trace, target_y)

    def _solve_mm_shift_for_target_crossing(self, diag, *, target_y, initial_shift=0.0):
        def residual(shift_value):
            rho_cross = self._trace_crossing_for_shift(
                diag,
                "Te",
                target_y=target_y,
                shift_value=shift_value,
            )
            return rho_cross - 1.0, rho_cross

        seen = {}

        def evaluate(shift_value):
            key = float(shift_value)
            if key not in seen:
                seen[key] = residual(key)
            return seen[key]

        probes = [0.0]
        initial_shift = float(initial_shift)
        if not np.isclose(initial_shift, 0.0):
            probes.append(initial_shift)

        best_shift = probes[0]
        best_residual, best_rho_cross = evaluate(best_shift)
        if abs(best_residual) <= 1e-4:
            return float(best_shift), float(best_rho_cross)

        for probe in probes[1:]:
            probe_residual, probe_rho_cross = evaluate(probe)
            if abs(probe_residual) < abs(best_residual):
                best_shift = probe
                best_residual = probe_residual
                best_rho_cross = probe_rho_cross
            if abs(probe_residual) <= 1e-4:
                return float(probe), float(probe_rho_cross)

        bracket = None
        anchor_residual, _ = evaluate(initial_shift)
        for delta in (2.0, 4.0, 8.0, 12.0, 20.0, 30.0):
            for candidate in (initial_shift - delta, initial_shift + delta):
                candidate_residual, candidate_rho_cross = evaluate(candidate)
                if abs(candidate_residual) < abs(best_residual):
                    best_shift = candidate
                    best_residual = candidate_residual
                    best_rho_cross = candidate_rho_cross
                if anchor_residual * candidate_residual <= 0.0:
                    bracket = (initial_shift, candidate)
                    break
            if bracket is not None:
                break

        if bracket is not None:
            left, right = sorted(bracket)
            left_residual, left_rho_cross = evaluate(left)
            right_residual, right_rho_cross = evaluate(right)
            if abs(left_residual) < abs(best_residual):
                best_shift = left
                best_residual = left_residual
                best_rho_cross = left_rho_cross
            if abs(right_residual) < abs(best_residual):
                best_shift = right
                best_residual = right_residual
                best_rho_cross = right_rho_cross

            for _ in range(18):
                mid = 0.5 * (left + right)
                mid_residual, mid_rho_cross = evaluate(mid)
                if abs(mid_residual) < abs(best_residual):
                    best_shift = mid
                    best_residual = mid_residual
                    best_rho_cross = mid_rho_cross
                if abs(mid_residual) <= 1e-4:
                    break
                if left_residual * mid_residual <= 0.0:
                    right = mid
                    right_residual = mid_residual
                else:
                    left = mid
                    left_residual = mid_residual

        return float(best_shift), float(best_rho_cross)

    def _autoshift_summary_mode(self):
        return "mean" if self.use_mean else "median"

    def _prepare_autoshift_field(self, field, values):
        arr = np.asarray(values, float)
        if field == "Te":
            arr = arr / DERIVATIVE_PANEL_CFG["Te"]["y_scale"]
            return clip_outliers(arr, 0.1, 0.95)
        if field == "ne":
            return clip_outliers(arr, 0.05, 0.95)
        return arr

    @staticmethod
    def _mean_band_alpha(diag, kind):
        base = {
            "full_fill": 0.04,
            "full_outline": 0.10,
            "percentile_fill": 0.10,
        }[kind]
        if diag == "ECE":
            return 1.2 * base
        return base

    def _get_profile_trace(self, diag, field, *, x_min=None, prefer_fit=False, label=None):
        d = self.data.get(diag)
        if d is None or field not in d:
            return None

        rhop_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
        if not supported or rhop_t is None:
            return None

        y = self._prepare_autoshift_field(field, d[field])
        if rhop_t.shape != y.shape:
            rho_rep = d.get("rhop", None)
            if rho_rep is None:
                return None
            rhop_t = np.asarray(rho_rep, float)
            if rhop_t.shape != y.shape:
                return None

        if self.use_mean and y.ndim == 2:
            summary = self._summary_trace_with_band(rhop_t, y, time_vec=d.get("time"), shift=shift, diag=diag)
            if summary is not None:
                x, y_center = summary[:2]
                if field == "ne":
                    clipped = self._apply_ne_in_the_bin_cutoff(diag, x, y_center)
                    if clipped is None:
                        return None
                    x, y_center = clipped
                if x_min is not None:
                    keep = x >= float(x_min)
                    x = x[keep]
                    y_center = y_center[keep]
                if len(x) < 4:
                    return None
                if prefer_fit:
                    try:
                        x_fit, y_fit = pf.fit_summary_trace(
                            x,
                            y_center,
                            None,
                            x_min=x_min,
                            return_meta=False,
                            eval_points=4000,
                        )
                        if len(x_fit) >= 4:
                            return x_fit, y_fit
                    except Exception as exc:
                        print(f"[AUTOSHIFT] {diag} {field} segmented fit failed: {exc}")
                return x, y_center

        if prefer_fit:
            if field == "ne" and diag == "LIN":
                x_summary, y_summary, _ = pf.build_summary_trace(
                    rhop_t, y, mode=self._autoshift_summary_mode()
                )
                if not self.use_mm:
                    x_summary = x_summary + float(shift)
                clipped = self._apply_ne_in_the_bin_cutoff(diag, x_summary, y_summary)
                if clipped is not None:
                    x_summary, y_summary = clipped
                    if x_min is not None:
                        keep = x_summary >= float(x_min)
                        x_summary = x_summary[keep]
                        y_summary = y_summary[keep]
                    if len(x_summary) >= 4:
                        try:
                            x_fit, y_fit = pf.fit_summary_trace(
                                x_summary,
                                y_summary,
                                None,
                                x_min=x_min,
                                return_meta=False,
                                eval_points=4000,
                            )
                            if len(x_fit) >= 4:
                                return x_fit, y_fit
                        except Exception as exc:
                            print(f"[AUTOSHIFT] {diag} {field} segmented fit failed: {exc}")
            try:
                x_fit, y_fit = pf.fit_curve_for_alignment(
                    rhop_t,
                    y,
                    mode=self._autoshift_summary_mode(),
                    x_min=x_min,
                    debug=self.debug_shifts,
                    label=label or f"{diag}-{field}",
                )
                if len(x_fit) >= 4:
                    if not self.use_mm:
                        x_fit = x_fit + float(shift)
                    if field == "ne":
                        clipped = self._apply_ne_in_the_bin_cutoff(diag, x_fit, y_fit)
                        if clipped is None:
                            return None
                        x_fit, y_fit = clipped
                    return x_fit, y_fit
            except Exception as exc:
                print(f"[AUTOSHIFT] {diag} {field} segmented fit failed: {exc}")

        x, y_center, _ = pf.build_summary_trace(rhop_t, y, mode=self._autoshift_summary_mode())
        if field == "ne":
            clipped = self._apply_ne_in_the_bin_cutoff(
                diag,
                x + (0.0 if self.use_mm else float(shift)),
                y_center,
            )
            if clipped is None:
                return None
            x, y_center = clipped
            if not self.use_mm:
                shift = 0.0
        if x_min is not None:
            keep = x >= float(x_min)
            x = x[keep]
            y_center = y_center[keep]
        if len(x) < 4:
            return None
        if not self.use_mm:
            x = x + float(shift)
        return x, y_center

    def _get_fit_overlay(self, diag, field, *, x_min=None):
        d = self.data.get(diag)
        if d is None or field not in d:
            return None

        rhop_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
        if not supported or rhop_t is None:
            return None

        y = self._prepare_autoshift_field(field, d[field])
        if rhop_t.shape != y.shape:
            rho_rep = d.get("rhop", None)
            if rho_rep is None:
                return None
            rhop_t = np.asarray(rho_rep, float)
            if rhop_t.shape != y.shape:
                return None

        if self.use_mean and y.ndim == 2:
            summary = self._summary_trace_with_band(rhop_t, y, time_vec=d.get("time"), shift=shift, diag=diag)
            if summary is not None:
                x_mid, y_mid = summary[:2]
                if field == "ne":
                    clipped = self._apply_ne_in_the_bin_cutoff(diag, x_mid, y_mid)
                    if clipped is None:
                        return None
                    x_mid, y_mid = clipped
                try:
                    x_fit, y_fit, fit = pf.fit_summary_trace(
                        x_mid,
                        y_mid,
                        None,
                        x_min=0.95 if x_min is None else max(0.95, float(x_min)),
                        return_meta=True,
                        eval_points=4000,
                    )
                except Exception as exc:
                    print(f"[FIT] {diag} {field} segmented fit failed: {exc}")
                    return None

                if len(x_fit) < 4 or fit is None:
                    return None

                x_fit = np.asarray(x_fit, float)
                y_fit = np.asarray(y_fit, float)
                if field == "ne":
                    clipped = self._apply_ne_in_the_bin_cutoff(diag, x_fit, y_fit)
                    if clipped is None:
                        return None
                    x_fit, y_fit = clipped
                fit_mask = (x_fit > 0.95) & (x_fit < 1.05)
                if np.sum(fit_mask) < 4:
                    return None
                x_fit = x_fit[fit_mask]
                y_fit = y_fit[fit_mask]

                return SegmentedTraceFit(
                    x_fit=np.asarray(x_fit, float),
                    y_fit=np.asarray(y_fit, float),
                    breakpoints=fit.breakpoints,
                    coefficients=np.asarray(fit.coefficients, float),
                    score=float(fit.score),
                    support=tuple(int(v) for v in fit.support),
                    labels=fit.labels,
                )

        try:
            x_fit, y_fit, fit = pf.fit_curve_for_alignment(
                rhop_t,
                y,
                mode="median",
                x_min=0.95 if x_min is None else max(0.95, float(x_min)),
                debug=self.debug_shifts,
                label=f"{diag}-{field}",
                return_meta=True,
                eval_points=4000,
            )
        except Exception as exc:
            print(f"[FIT] {diag} {field} segmented fit failed: {exc}")
            return None

        if len(x_fit) < 4 or fit is None:
            return None

        x_fit = np.asarray(x_fit, float)
        y_fit = np.asarray(y_fit, float)
        fit_mask = (x_fit > 0.95) & (x_fit < 1.05)
        if np.sum(fit_mask) < 4:
            return None
        x_fit = x_fit[fit_mask]
        y_fit = y_fit[fit_mask]

        if not self.use_mm:
            x_fit = x_fit + float(shift)
            fit = fit.shifted(float(shift))
        elif shift:
            # True-mm mode keeps the traced geometry shift separate from the fit overlay.
            fit = replace(fit, x_fit=np.asarray(fit.x_fit, float) + float(shift))
            x_fit = np.asarray(x_fit, float) + float(shift)
        if field == "ne":
            clipped = self._apply_ne_in_the_bin_cutoff(diag, x_fit, y_fit)
            if clipped is None:
                return None
            x_fit, y_fit = clipped

        return SegmentedTraceFit(
            x_fit=np.asarray(x_fit, float),
            y_fit=np.asarray(y_fit, float),
            breakpoints=fit.breakpoints,
            coefficients=np.asarray(fit.coefficients, float),
            score=float(fit.score),
            support=tuple(int(v) for v in fit.support),
            labels=fit.labels,
        )

    @staticmethod
    def _plot_fit_overlay(ax, fit, *, color):
        if fit is None or fit.x_fit.size < 2:
            return

        x = np.asarray(fit.x_fit, float)
        y = np.asarray(fit.y_fit, float)
        (b1,) = fit.breakpoints if fit.has_breakpoints else (np.nan,)
        masks = [
            np.ones_like(x, dtype=bool) if not fit.has_breakpoints else (x <= b1),
            np.ones_like(x, dtype=bool) if not fit.has_breakpoints else (x > b1),
        ]
        styles = ["-", "--"]
        for mask, style in zip(masks, styles):
            if np.sum(mask) >= 2:
                ax.plot(
                    x[mask],
                    y[mask],
                    color=color,
                    lw=2.4,
                    ls=style,
                    alpha=0.95,
                    label="_nolegend_",
                    zorder=4,
                )
        if fit.has_breakpoints:
            for bp in fit.breakpoints:
                ax.axvline(bp, color=color, lw=1.0, ls="--", alpha=0.25, zorder=1)

    def _summary_trace_with_band(self, rhop_t, y_t, *, time_vec=None, shift=0.0, diag=None):
        if self.mean_window is not None and time_vec is not None:
            rhop_t, y_t = smooth_time_profile_stack(
                rhop_t,
                y_t,
                time_vec=time_vec,
                window=self.mean_window,
            )
        if self.mean_window is not None and time_vec is not None:
            summary = mean_trace_with_percentile_band_from_time_windows(
                rhop_t,
                y_t,
                time_vec,
                self.mean_window,
                overlap=0.0,
                include_full_range=True,
            )
        else:
            summary = mean_trace_with_percentile_band(rhop_t, y_t, include_full_range=True)
        if summary is None:
            return None
        x, y, lo, hi, lo_full, hi_full = summary
        if not self.use_mm:
            x = x + float(shift)
        sigma = float(SUMMARY_TRACE_SMOOTH_SIGMA.get(diag, 0.0) or 0.0)
        if sigma > 0.0:
            _, y = smooth_outline_trace(x, y, sigma_points=sigma)
            _, lo = smooth_outline_trace(x, lo, sigma_points=sigma)
            _, hi = smooth_outline_trace(x, hi, sigma_points=sigma)
            _, lo_full = smooth_outline_trace(x, lo_full, sigma_points=sigma)
            _, hi_full = smooth_outline_trace(x, hi_full, sigma_points=sigma)
        return x, y, lo, hi, lo_full, hi_full

    def _summary_percentile_trace(self, rhop_t, y_t, *, percentile, time_vec=None, shift=0.0, diag=None):
        if self.mean_window is not None and time_vec is not None:
            rhop_t, y_t = smooth_time_profile_stack(
                rhop_t,
                y_t,
                time_vec=time_vec,
                window=self.mean_window,
            )
        if self.mean_window is not None and time_vec is not None:
            summary = mean_trace_with_percentile_band_from_time_windows(
                rhop_t,
                y_t,
                time_vec,
                self.mean_window,
                overlap=0.0,
                lower_percentile=percentile,
                upper_percentile=percentile,
                include_full_range=False,
            )
        else:
            summary = mean_trace_with_percentile_band(
                rhop_t,
                y_t,
                lower_percentile=percentile,
                upper_percentile=percentile,
                include_full_range=False,
            )
        if summary is None:
            return None
        x, _, y, _ = summary
        if not self.use_mm:
            x = x + float(shift)
        sigma = float(SUMMARY_TRACE_SMOOTH_SIGMA.get(diag, 0.0) or 0.0)
        if sigma > 0.0:
            _, y = smooth_outline_trace(x, y, sigma_points=sigma)
        return x, y

    def _get_shift_trace(self, diag, field, *, shift_override=None, x_min=None):
        if shift_override is not None:
            saved = self.shifts.get(diag, 0.0)
            self.shifts[diag] = float(shift_override)
            try:
                return self._get_profile_trace(
                    diag,
                    field,
                    x_min=x_min,
                    prefer_fit=self.fit,
                    label=f"{diag}-{field}",
                )
            finally:
                self.shifts[diag] = saved
        return self._get_profile_trace(
            diag,
            field,
            x_min=x_min,
            prefer_fit=self.fit,
            label=f"{diag}-{field}",
        )

    def _find_te_target_crossing(self, diag, *, target_y):
        trace = self._get_profile_trace(
            diag,
            "Te",
            prefer_fit=self.fit,
            label=f"{diag}-Te",
        )
        if trace is None:
            raise ValueError(f"{diag} Te trace too sparse for autoshift")
        x_trace, y_trace = trace
        if self.fit:
            source = "segmented fit"
        else:
            source = "summary trace"
        rho_cross = self._find_target_crossing(x_trace, y_trace, target_y)
        return rho_cross, source

    @staticmethod
    def _find_target_crossing(x, y, target_y):
        """Find the target crossing on a smooth curve."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]
        y = y[m]
        if x.size < 2:
            raise ValueError("Curve too sparse for crossing")

        diff = y - float(target_y)
        candidates = []
        for i in range(len(diff) - 1):
            if not (np.isfinite(diff[i]) and np.isfinite(diff[i + 1])):
                continue
            if diff[i] == 0:
                candidates.append(float(x[i]))
            elif diff[i] * diff[i + 1] < 0:
                candidates.append(float(np.interp(target_y, [y[i], y[i + 1]], [x[i], x[i + 1]])))

        if candidates:
            return min(candidates, key=lambda rho: abs(rho - 1.0))

        idx = int(np.nanargmin(np.abs(diff)))
        return float(x[idx])

    # --------------------------------------------------------
    # Figure & controls
    # --------------------------------------------------------
    def build_figure(self):
        plt.rcParams.update({
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#E0E0E0",
            "axes.linewidth": 1.0,
        })

        self.fig = plt.figure(figsize=(20, 13))
        gs = GridSpec(
            nrows=2, ncols=3, figure=self.fig,
            width_ratios=[1.0, 1.0, 0.32],
            height_ratios=[0.02, 0.98],
            wspace=0.28, hspace=0.15
        )
        plot_gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[1, 0:2], wspace=0.22, hspace=0.32)
        self.axTe = self.fig.add_subplot(plot_gs[0, 0])
        self.axNe = self.fig.add_subplot(plot_gs[0, 1])
        self.axTeGrad = self.fig.add_subplot(plot_gs[1, 0])
        self.axNeGrad = self.fig.add_subplot(plot_gs[1, 1])
        for ax in (self.axTe, self.axNe, self.axTeGrad, self.axNeGrad):
            ax.set_box_aspect(1)

        self.axCtl = self.fig.add_subplot(gs[1, 2])
        self.axCtl.set_frame_on(False)
        self.axCtl.set_xticks([])
        self.axCtl.set_yticks([])

        self.fig.suptitle(
            f"Dual Edge Profile Viewer • Shot {self.shot} "
            f"• t ∈ [{self.tmin:.3f}, {self.tmax:.3f}] s"
            f" • T_sep={self.vta_te_target:g} keV",
            y=0.98, fontsize=16, fontweight="bold"
        )

        # -------- Controls (TextBox + CheckButtons per diag) --------
        self.axCtl.text(
            0.03, 0.98,
            "R-shifts [mm]" if self.use_mm else r"$\rho$-shifts",
            fontsize=12, fontweight="bold",
            ha="left", va="top", transform=self.axCtl.transAxes
        )
        if self.use_mm:
            self.axCtl.text(
                0.03, 0.935,
                "True radial shift mode: VTA, ECE, and LIN.",
                fontsize=8.5, color="#8a1f11", ha="left", va="top",
                transform=self.axCtl.transAxes
            )

        start_y = 0.88
        row_h   = 0.12
        gap_y   = 0.02
        tb_w    = 0.46
        tog_w   = 0.30
        tb_x    = 0.03
        tog_x   = tb_x + tb_w + 0.04

        def child_axes(parent_ax, x, y, w, h):
            bbox = parent_ax.get_position()
            return self.fig.add_axes([
                bbox.x0 + x * bbox.width,
                bbox.y0 + y * bbox.height,
                w * bbox.width,
                h * bbox.height
            ])

        def add_row(diag, idx):
            y_top = start_y - idx * (row_h + gap_y)
            y_center = y_top - row_h / 2
            diag_label = self._diag_heading_label(diag)
            if self._is_diag_discarded(diag):
                diag_label = f"{diag_label} (discarded)"

            self.axCtl.text(
                0.03, y_top, diag_label,
                color=("#888888" if self.use_mm and diag not in MM_SUPPORTED_DIAGS
                       else DIAG_COLOURS.get(diag, "k")),
                fontsize=10, ha="left", va="top",
                transform=self.axCtl.transAxes
            )

            tb_ax = child_axes(
                self.axCtl,
                tb_x, y_center - (row_h * 0.40) / 2, tb_w, row_h * 0.40
            )
            tg_ax = child_axes(
                self.axCtl,
                tog_x, y_center - (row_h * 0.40) / 2, tog_w, row_h * 0.40
            )

            tb = TextBox(tb_ax, "", initial=self._textbox_display_value(diag))
            tb.on_submit(self.make_submit_callback(diag))
            self.textboxes[diag] = tb
            self._set_textbox_value(diag)

            chk = CheckButtons(tg_ax, labels=["Show"], actives=[self.visible[diag] and not self._is_diag_discarded(diag)])

            col = DIAG_COLOURS.get(diag, "k")
            # Handle old/new Matplotlib versions
            if hasattr(chk, "rectangles") or hasattr(chk, "patches"):
                for rect in getattr(chk, "rectangles", getattr(chk, "patches", [])):
                    rect.set_edgecolor(col)
                    rect.set_facecolor("white")
            elif hasattr(chk, "lines"):
                for line in chk.lines:
                    line[0].set_color(col)
                    line[1].set_color(col)

            chk.labels[0].set_color("#444444")

            def _on_toggle(_label, d=diag, w=chk):
                if self._is_diag_discarded(d):
                    if w.get_status()[0]:
                        w.set_active(0)
                    self.visible[d] = False
                    print(f"[{d}] discarded measurement; cannot enable display")
                    return
                self.visible[d] = w.get_status()[0]
                self.redraw()

            chk.on_clicked(_on_toggle)
            self.toggles[diag] = chk

            # Divider
            self.axCtl.plot(
                [0.03, 0.95], [y_top - row_h, y_top - row_h],
                color="#eee", lw=1, transform=self.axCtl.transAxes
            )

        for i, diag in enumerate(["VTA", "ECE", "LIN", "IDA"]):
            add_row(diag, i)

        # Reset All button
        reset_ax = child_axes(self.axCtl, 0.03, 0.05, 0.78, 0.08)
        btn = Button(reset_ax, "Reset All")
        btn.on_clicked(self.reset_all)

        mt = "ON (median±σ)" if self.use_mean else "OFF"
        if self.use_mean:
            mt = "ON (p10-p90 band)"
        self.axCtl.text(
            0.03, 0.01, f"Mean mode: {mt}",
            fontsize=9, color="#555", ha="left", transform=self.axCtl.transAxes
        )
        if self.use_mean:
            mean_label = "full duration" if self.mean_window is None else f"{self.mean_window:g}s windows"
            self.axCtl.text(
                0.03, 0.035,
                f"Trace window: {mean_label}",
                fontsize=8.2, color="#555", ha="left", transform=self.axCtl.transAxes
            )
        if self.use_colormap:
            self.axCtl.text(
                0.03, 0.16,
                "Gradient panels are rho-time heatmaps.",
                fontsize=8.2, color="#444", ha="left", transform=self.axCtl.transAxes
            )

    # --------------------------------------------------------
    # UI callbacks
    # --------------------------------------------------------
    def make_submit_callback(self, diag):
        def cb(_text):
            if self._is_diag_discarded(diag):
                print(f"[{diag}] discarded measurement; ignoring manual shift entry")
                self._set_textbox_value(diag)
                return
            if self.use_mm and diag not in MM_SUPPORTED_DIAGS:
                print(f"[{diag}] true mm shifts are unsupported; ignoring input")
                self.shifts[diag] = self._pinned_shift_or_zero(diag)
                self._set_textbox_value(diag)
                return
            txt = self.textboxes[diag].text.strip()
            try:
                self.shifts[diag] = self._apply_shift_constraints(diag, float(txt), source="manual entry")
                self._refresh_ece_discard_status()
                self._set_textbox_value(diag)
                print(f"[{diag}] applied {self.shift_unit} shift = {self.shifts[diag]:+.4f}")
            except ValueError:
                fallback = self._pinned_shift_or_zero(diag)
                print(f"[{diag}] invalid shift: {txt!r}; using {fallback:+.4f}")
                self.shifts[diag] = fallback
                self._refresh_ece_discard_status()
                self._set_textbox_value(diag)
            self.redraw()
        return cb

    def reset_all(self, _event):
        for d in self.shifts:
            self.shifts[d] = self._pinned_shift_or_zero(d)
        self._refresh_ece_discard_status()
        for d in self.shifts:
            if d in self.textboxes:
                self._set_textbox_value(d)
            should_show = (d in self.available_diags) and not self._is_diag_discarded(d)
            if self.visible.get(d, False) != should_show:
                if d in self.toggles and self.toggles[d].get_status()[0] != should_show:
                    self.toggles[d].set_active(0)
            self.visible[d] = should_show

        print(f"[UI] All {self.shift_unit} shifts reset; all available diagnostics visible")
        self.redraw()

    def _default_shifts(self):
        if self.use_mm:
            shifts = {d: 0.0 for d in ["VTA", "ECE", "LIN", "IDA"]}
        else:
            shifts = {"VTA": 0.02, "ECE": 0.0, "LIN": -0.006, "IDA": 0.0}
        for diag, value in self.pinned_shifts.items():
            shifts[diag] = float(value)
        return shifts

    def _pinned_shift_or_zero(self, diag):
        return float(self.pinned_shifts.get(diag, 0.0))

    def _warn_mm_unsupported(self, diag):
        if diag not in self._mm_warned:
            print(
                f"[MM] {diag} has no true radial-shift path in this viewer; "
                "supported diagnostics are VTA, ECE, and LIN."
            )
            self._mm_warned.add(diag)

    def _get_diag_rhop_for_plot(self, diag, d):
        shift = self.shifts.get(diag, 0.0)
        if not self.use_mm:
            return d.get("rhop_t", d.get("rhop")), shift, True

        if diag not in MM_SUPPORTED_DIAGS:
            self._warn_mm_unsupported(diag)
            return None, None, False

        if "R2" not in d or "Z2" not in d:
            if diag not in self._mm_warned:
                print(f"[MM] {diag} is missing R/Z geometry; cannot apply true radial shift.")
                self._mm_warned.add(diag)
            return None, None, False

        rhop_t = compute_rhopol_from_rz(
            self.shot, diag, d["R2"], d["Z2"], time_vec=d["time"], dR_mm=shift, raw_eq=self.raw_eq
        )
        return rhop_t, 0.0, True

    # --------------------------------------------------------
    # Internal helpers for drawing
    # --------------------------------------------------------
    def _setup_axes(self):
        """Configure profile and derivative axes (labels, limits, grids, guides)."""
        # Temperature axis
        te_cfg = DERIVATIVE_PANEL_CFG["Te"]
        self.axTe.set_title(te_cfg["title"])
        self.axTe.set_xlabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
        self.axTe.set_ylabel(te_cfg["ylabel"])
        self.axTe.set_xlim(0.9, 1.15)
        self.axTe.set_ylim(*te_cfg["main_ylim"])
        self.axTe.grid(True, alpha=0.25)
        self.axTe.axvline(1.0, **IDENT_LINE)
        self.axTe.axhline(self.vta_te_target, **IDENT_LINE)

        # Density axis
        ne_cfg = DERIVATIVE_PANEL_CFG["ne"]
        self.axNe.set_title(ne_cfg["title"])
        self.axNe.set_xlabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
        self.axNe.set_ylabel(ne_cfg["ylabel"])
        self.axNe.set_xlim(0.9, 1.15)
        self.axNe.set_ylim(*ne_cfg["main_ylim"])
        self.axNe.grid(True, alpha=0.25)
        self.axNe.axvline(1.0, **IDENT_LINE)
        self.axNe.yaxis.set_major_formatter(self._scalar_formatter)

        if self.use_colormap:
            for ax in (self.axTeGrad, self.axNeGrad):
                ax.set_xlim(self.tmin, self.tmax)
                ax.set_ylim(DERIVATIVE_RHO_MIN, DERIVATIVE_RHO_MAX)
                ax.grid(True, alpha=0.25)
                ax.axhline(1.0, **IDENT_LINE)

            self.axTeGrad.set_title(te_cfg["grad_title"])
            self.axTeGrad.set_xlabel("Time [s]")
            self.axTeGrad.set_ylabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")

            self.axNeGrad.set_title(ne_cfg["grad_title"])
            self.axNeGrad.set_xlabel("Time [s]")
            self.axNeGrad.set_ylabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
        else:
            for ax, cfg in (
                (self.axTeGrad, DERIVATIVE_PANEL_CFG["Te"]),
                (self.axNeGrad, DERIVATIVE_PANEL_CFG["ne"]),
            ):
                ax.set_xlim(DERIVATIVE_RHO_MIN, DERIVATIVE_RHO_MAX)
                ax.grid(True, alpha=0.25)
                ax.axvline(1.0, **IDENT_LINE)

            self.axTeGrad.set_title(te_cfg["grad_title"])
            self.axTeGrad.set_xlabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
            self.axTeGrad.set_ylabel(te_cfg["grad_ylabel"])

            self.axNeGrad.set_title(ne_cfg["grad_title"])
            self.axNeGrad.set_xlabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
            self.axNeGrad.set_ylabel(ne_cfg["grad_ylabel"])

    def _estimate_heatmap_vmax(self, diag_order, field_name, derivative_order):
        vmax = 0.0
        for diag in diag_order:
            if not self.visible.get(diag, True) or diag not in self.data:
                continue
            d = self.data[diag]
            if field_name not in d:
                continue
            t_vec = d.get("time")
            if t_vec is None:
                continue
            rhp_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
            if not supported or rhp_t is None:
                continue
            y = np.asarray(d[field_name], float)
            if field_name == "Te":
                y = y / DERIVATIVE_PANEL_CFG["Te"]["y_scale"]
            y = clip_outliers(y, 0.1 if field_name == "Te" else 0.05, 0.95)
            built = build_derivative_heatmap_field(
                rhp_t,
                y,
                t_vec,
                rho_grid=np.linspace(DERIVATIVE_RHO_MIN, DERIVATIVE_RHO_MAX, DERIVATIVE_RHO_POINTS),
                derivative_order=derivative_order,
                drho_fine=0.002,
                drho_coarse=0.004,
                diag=diag,
            )
            if built is None:
                continue
            field = built[2]
            finite = np.isfinite(field)
            if np.any(finite):
                vmax = max(vmax, float(np.nanmax(field[finite])))
        return vmax if np.isfinite(vmax) and vmax > 0 else 1.0

    def redraw(self):
        # Clear and reset aspect
        for ax in (self.axTe, self.axNe, self.axTeGrad, self.axNeGrad):
            ax.cla()
            ax.set_box_aspect(1)

        self._setup_axes()
        use_derivative_cmap = self.use_colormap and self._time_cmap is not None and self._time_norm is not None
        te_cfg = DERIVATIVE_PANEL_CFG["Te"]
        ne_cfg = DERIVATIVE_PANEL_CFG["ne"]

        Hte, Lte = [], []
        Hne, Lne = [], []
        Hte_grad, Lte_grad = [], []
        Hne_grad, Lne_grad = [], []
        deriv_rho_grid = np.linspace(DERIVATIVE_RHO_MIN, DERIVATIVE_RHO_MAX, DERIVATIVE_RHO_POINTS)
        plot_order = ["LIN", "ECE", "IDA", "VTA"]
        te_grad_vmax = ne_grad_vmax = 1.0
        if use_derivative_cmap:
            te_grad_vmax = self._estimate_heatmap_vmax(plot_order, "Te", 1)
            ne_grad_vmax = self._estimate_heatmap_vmax(plot_order, "ne", 1)

        def _draw_derivative_panel(ax, rho_source, y_source, t_vec, *, diag, color, shift, order, vmax):
            if use_derivative_cmap:
                return plot_windowed_derivative_heatmap(
                    ax,
                    rho_source,
                    y_source,
                    t_vec,
                    diag=diag,
                    shift=shift,
                    rho_grid=deriv_rho_grid,
                    derivative_order=order,
                    drho_fine=0.002,
                    drho_coarse=0.004,
                    cmap="viridis",
                    vmin=0.0,
                    vmax=vmax,
                )
            return plot_windowed_derivatives(
                ax,
                rho_source,
                y_source,
                t_vec,
                diag=diag,
                color=color,
                shift=shift,
                lines_window=self.lines_window,
                lines_overlap=self.lines_overlap,
                rho_grid=deriv_rho_grid,
                derivative_order=order,
                drho_fine=0.002,
                drho_coarse=0.004,
                mean_window=self.mean_window,
                use_mean=self.use_mean,
                use_colormap=False,
                time_cmap=self._time_cmap,
                time_norm=self._time_norm,
            )

        for diag in plot_order:
            if not self.visible.get(diag, True):
                continue
            if self._is_diag_discarded(diag):
                continue
            if diag not in self.data:
                continue

            d = self.data[diag]
            col = DIAG_COLOURS.get(diag, "k")

            rhp_t, shift, supported = self._get_diag_rhop_for_plot(diag, d)
            if not supported or rhp_t is None:
                continue
            if rhp_t.ndim == 2:
                rh_shift = np.nanmedian(rhp_t, axis=0) + shift
            else:
                rh_shift = rhp_t + shift

            # ------------------------------------------------
            # Temperature
            # ------------------------------------------------
            if "Te" in d:
                Te_keV = d["Te"] / DERIVATIVE_PANEL_CFG["Te"]["y_scale"]
                Te_keV = clip_outliers(Te_keV, 0.1, 0.95)
                t_vec = d.get("time")

                if self.use_mean and Te_keV.ndim == 2:
                    summary = None
                    if rhp_t is not None:
                        summary = self._summary_trace_with_band(rhp_t, Te_keV, time_vec=t_vec, shift=shift, diag=diag)
                    if summary is None:
                        rho_rep = d.get("rhop", None)
                        if rho_rep is not None:
                            summary = self._summary_trace_with_band(np.asarray(rho_rep, float), Te_keV, time_vec=t_vec, shift=shift, diag=diag)
                    if summary is not None:
                        x, y, lo, hi, lo_full, hi_full = summary
                    else:
                        rho_base = np.nanmedian(rhp_t, axis=0) + shift if (rhp_t is not None and rhp_t.shape == Te_keV.shape) else rh_shift
                        mean = np.nanmean(Te_keV, axis=0)
                        lo = np.nanpercentile(Te_keV, 10, axis=0)
                        hi = np.nanpercentile(Te_keV, 90, axis=0)
                        lo_full = np.nanmin(Te_keV, axis=0)
                        hi_full = np.nanmax(Te_keV, axis=0)
                        x, y, _ = pf.sort_profile_by_rho(rho_base, mean)
                        _, lo, _ = pf.sort_profile_by_rho(rho_base, lo)
                        _, hi, _ = pf.sort_profile_by_rho(rho_base, hi)
                        _, lo_full, _ = pf.sort_profile_by_rho(rho_base, lo_full)
                        _, hi_full, _ = pf.sort_profile_by_rho(rho_base, hi_full)

                    h = self.axTe.plot(x, y, color=col, lw=2, label=diag)[0]
                    self.axTe.fill_between(
                        x, lo_full, hi_full,
                        color=col, alpha=self._mean_band_alpha(diag, "full_fill"), linewidth=0
                    )
                    x_lo_full, lo_full_s = smooth_outline_trace(x, lo_full)
                    x_hi_full, hi_full_s = smooth_outline_trace(x, hi_full)
                    self.axTe.plot(
                        x_lo_full, lo_full_s, color=col,
                        alpha=self._mean_band_alpha(diag, "full_outline"), lw=1.0, zorder=2
                    )
                    self.axTe.plot(
                        x_hi_full, hi_full_s, color=col,
                        alpha=self._mean_band_alpha(diag, "full_outline"), lw=1.0, zorder=2
                    )
                    self.axTe.fill_between(
                        x, lo, hi,
                        color=col, alpha=self._mean_band_alpha(diag, "percentile_fill"), linewidth=0
                    )
                    Hte.append(h)
                    Lte.append(diag)

                    if self.fit:
                        fit = self._get_fit_overlay(diag, "Te")
                        if fit is not None:
                            self._plot_fit_overlay(self.axTe, fit, color=col)

                    if rhp_t is not None and rhp_t.shape == Te_keV.shape:
                        t_vec = d.get("time")
                        if t_vec is not None:
                            h = _draw_derivative_panel(
                                self.axTeGrad, rhp_t, Te_keV, t_vec,
                                diag=diag, color=col, shift=shift, order=1, vmax=te_grad_vmax,
                            )
                            if h is not None:
                                Hte_grad.append(h)
                                Lte_grad.append(diag)

                else:
                    if rhp_t is not None and rhp_t.shape == Te_keV.shape:
                        first_handle = None
                        if self.lines_window and t_vec is not None:
                            h = plot_windowed_profiles(
                                self.axTe, rhp_t, Te_keV, t_vec,
                                diag=diag, color=col, shift=shift,
                                lines_window=self.lines_window,
                                lines_overlap=self.lines_overlap,
                                drho_fine=0.002,
                                drho_coarse=0.004,
                            )
                            if h is not None:
                                first_handle = h
                        else:
                            for i in range(Te_keV.shape[0]):
                                x_i = rhp_t[i, :] + shift
                                h = self.axTe.plot(
                                    x_i, Te_keV[i, :],
                                    marker='x', markersize=3, linestyle='None',
                                    color=col, alpha=0.75,
                                    label=diag if i == 0 else ""
                                )[0]
                                if first_handle is None:
                                    first_handle = h

                        if first_handle is not None:
                            Hte.append(first_handle)
                            Lte.append(diag)

                        if t_vec is not None:
                            h = _draw_derivative_panel(
                                self.axTeGrad, rhp_t, Te_keV, t_vec,
                                diag=diag, color=col, shift=shift, order=1, vmax=te_grad_vmax,
                            )
                            if h is not None:
                                Hte_grad.append(h)
                                Lte_grad.append(diag)
                    else:
                        first_handle = None
                        for i in range(Te_keV.shape[0]):
                            h = self.axTe.plot(
                                rh_shift, Te_keV[i, :],
                                marker='x', markersize=3, linestyle='None',
                                color=col, alpha=0.75,
                                label=diag if i == 0 else ""
                            )[0]
                            if first_handle is None:
                                first_handle = h
                        if first_handle is not None:
                            Hte.append(first_handle)
                            Lte.append(diag)

                    if self.fit:
                        fit = self._get_fit_overlay(diag, "Te")
                        if fit is not None:
                            self._plot_fit_overlay(self.axTe, fit, color=col)

            # ------------------------------------------------
            # Density
            # ------------------------------------------------
            if "ne" in d:
                ne = clip_outliers(d["ne"], 0.05, 0.95)
                t_vec = d.get("time")

                if self.use_mean and ne.ndim == 2:
                    summary = None
                    if rhp_t is not None:
                        summary = self._summary_trace_with_band(rhp_t, ne, time_vec=t_vec, shift=shift, diag=diag)
                    if summary is None:
                        rho_rep = d.get("rhop", None)
                        if rho_rep is not None:
                            summary = self._summary_trace_with_band(np.asarray(rho_rep, float), ne, time_vec=t_vec, shift=shift, diag=diag)
                    if summary is not None:
                        x, y, lo, hi, lo_full, hi_full = summary
                    else:
                        rho_base = np.nanmedian(rhp_t, axis=0) + shift if (rhp_t is not None and rhp_t.shape == ne.shape) else rh_shift
                        mean = np.nanmean(ne, axis=0)
                        lo = np.nanpercentile(ne, 10, axis=0)
                        hi = np.nanpercentile(ne, 90, axis=0)
                        lo_full = np.nanmin(ne, axis=0)
                        hi_full = np.nanmax(ne, axis=0)
                        x, y, _ = pf.sort_profile_by_rho(rho_base, mean)
                        _, lo, _ = pf.sort_profile_by_rho(rho_base, lo)
                        _, hi, _ = pf.sort_profile_by_rho(rho_base, hi)
                        _, lo_full, _ = pf.sort_profile_by_rho(rho_base, lo_full)
                        _, hi_full, _ = pf.sort_profile_by_rho(rho_base, hi_full)
                    clipped = self._apply_ne_in_the_bin_cutoff(diag, x, y, lo, hi, lo_full, hi_full)
                    if clipped is None:
                        continue
                    x, y, lo, hi, lo_full, hi_full = clipped

                    h = self.axNe.plot(x, y, color=col, lw=2, label=diag)[0]
                    self.axNe.fill_between(
                        x, lo_full, hi_full,
                        color=col, alpha=self._mean_band_alpha(diag, "full_fill"), linewidth=0
                    )
                    x_lo_full, lo_full_s = smooth_outline_trace(x, lo_full)
                    x_hi_full, hi_full_s = smooth_outline_trace(x, hi_full)
                    self.axNe.plot(
                        x_lo_full, lo_full_s, color=col,
                        alpha=self._mean_band_alpha(diag, "full_outline"), lw=1.0, zorder=2
                    )
                    self.axNe.plot(
                        x_hi_full, hi_full_s, color=col,
                        alpha=self._mean_band_alpha(diag, "full_outline"), lw=1.0, zorder=2
                    )
                    self.axNe.fill_between(
                        x, lo, hi,
                        color=col, alpha=self._mean_band_alpha(diag, "percentile_fill"), linewidth=0
                    )
                    if diag == "VTA":
                        p80_trace = None
                        if rhp_t is not None:
                            p80_trace = self._summary_percentile_trace(
                                rhp_t,
                                ne,
                                percentile=VTA_NE_PERCENTILE_LINE,
                                time_vec=t_vec,
                                shift=shift,
                                diag=diag,
                            )
                        if p80_trace is None:
                            rho_rep = d.get("rhop", None)
                            if rho_rep is not None:
                                p80_trace = self._summary_percentile_trace(
                                    np.asarray(rho_rep, float),
                                    ne,
                                    percentile=VTA_NE_PERCENTILE_LINE,
                                    time_vec=t_vec,
                                    shift=shift,
                                    diag=diag,
                                )
                        if p80_trace is None:
                            p80 = np.nanpercentile(ne, VTA_NE_PERCENTILE_LINE, axis=0)
                            x_p80, y_p80, _ = pf.sort_profile_by_rho(rho_base, p80)
                            sigma = float(SUMMARY_TRACE_SMOOTH_SIGMA.get(diag, 0.0) or 0.0)
                            if sigma > 0.0:
                                _, y_p80 = smooth_outline_trace(x_p80, y_p80, sigma_points=sigma)
                            p80_trace = (x_p80, y_p80)
                        if p80_trace is not None:
                            clipped_p80 = self._apply_ne_in_the_bin_cutoff(diag, p80_trace[0], p80_trace[1])
                            if clipped_p80 is not None:
                                self.axNe.plot(
                                    clipped_p80[0],
                                    clipped_p80[1],
                                    color=col,
                                    lw=2.0,
                                    ls=":",
                                    alpha=1.0,
                                    zorder=4,
                                    label="_nolegend_",
                                )
                    Hne.append(h)
                    Lne.append(diag)

                    if self.fit:
                        fit = self._get_fit_overlay(diag, "ne")
                        if fit is not None:
                            self._plot_fit_overlay(self.axNe, fit, color=col)

                    if rhp_t is not None and rhp_t.shape == ne.shape:
                        t_vec = d.get("time")
                        if t_vec is not None:
                            h = _draw_derivative_panel(
                                self.axNeGrad, rhp_t, ne, t_vec,
                                diag=diag, color=col, shift=shift, order=1, vmax=ne_grad_vmax,
                            )
                            if h is not None:
                                Hne_grad.append(h)
                                Lne_grad.append(diag)

                else:
                    if rhp_t is not None and rhp_t.shape == ne.shape:
                        first_handle = None
                        if self.lines_window and t_vec is not None:
                            h = plot_windowed_profiles(
                                self.axNe, rhp_t, ne, t_vec,
                                diag=diag, color=col, shift=shift,
                                lines_window=self.lines_window,
                                lines_overlap=self.lines_overlap,
                                drho_fine=0.002,
                                drho_coarse=0.004,
                            )
                            if h is not None:
                                first_handle = h
                        else:
                            for i in range(ne.shape[0]):
                                x_i = rhp_t[i, :] + shift
                                h = self.axNe.plot(
                                    x_i, ne[i, :],
                                    marker='x', markersize=3, linestyle='None',
                                    color=col, alpha=0.75,
                                    label=diag if i == 0 else ""
                                )[0]
                                if first_handle is None:
                                    first_handle = h
                        if first_handle is not None:
                            Hne.append(first_handle)
                            Lne.append(diag)

                        if t_vec is not None:
                            h = _draw_derivative_panel(
                                self.axNeGrad, rhp_t, ne, t_vec,
                                diag=diag, color=col, shift=shift, order=1, vmax=ne_grad_vmax,
                            )
                            if h is not None:
                                Hne_grad.append(h)
                                Lne_grad.append(diag)
                    else:
                        first_handle = None
                        for i in range(ne.shape[0]):
                            h = self.axNe.plot(
                                rh_shift, ne[i, :],
                                marker='x', markersize=3, linestyle='None',
                                color=col, alpha=0.75,
                                label=diag if i == 0 else ""
                            )[0]
                            if first_handle is None:
                                first_handle = h
                        if first_handle is not None:
                            Hne.append(first_handle)
                            Lne.append(diag)

                    if self.fit:
                        fit = self._get_fit_overlay(diag, "ne")
                        if fit is not None:
                            self._plot_fit_overlay(self.axNe, fit, color=col)

        # Legends (deduplicated by diag name)
        if Hte:
            seen = set()
            h2, l2 = [], []
            for h, l in zip(Hte, Lte):
                if l and l not in seen:
                    h2.append(h)
                    l2.append(l)
                    seen.add(l)
            self.axTe.legend(h2, l2, loc="upper right", frameon=True, fontsize=9)

        if Hne:
            seen = set()
            h2, l2 = [], []
            for h, l in zip(Hne, Lne):
                if l and l not in seen:
                    h2.append(h)
                    l2.append(l)
                    seen.add(l)
            self.axNe.legend(h2, l2, loc="upper right", frameon=True, fontsize=9)

        if Hte_grad:
            seen = set()
            h2, l2 = [], []
            for h, l in zip(Hte_grad, Lte_grad):
                if l and l not in seen:
                    h2.append(h)
                    l2.append(l)
                    seen.add(l)
            self.axTeGrad.legend(h2, l2, loc="upper right", frameon=True, fontsize=9)

        if Hne_grad:
            seen = set()
            h2, l2 = [], []
            for h, l in zip(Hne_grad, Lne_grad):
                if l and l not in seen:
                    h2.append(h)
                    l2.append(l)
                    seen.add(l)
            self.axNeGrad.legend(h2, l2, loc="upper right", frameon=True, fontsize=9)

        if use_derivative_cmap:
            for ax, handles, label in (
                (self.axTeGrad, Hte_grad, te_cfg["grad_ylabel"]),
                (self.axNeGrad, Hne_grad, ne_cfg["grad_ylabel"]),
            ):
                if handles:
                    cbar = self.fig.colorbar(handles[0], ax=ax, fraction=0.046, pad=0.02)
                    cbar.set_label(label, fontsize=8)

        self.fig.canvas.draw_idle()

# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
