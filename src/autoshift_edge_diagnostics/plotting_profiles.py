#!/usr/bin/env python3
"""Reusable plotting helpers for offset/profile viewers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter1d

from .plotting_two_d import plot_grad_map

from . import profile_fusion as pf
from .profiles import smooth_time_profile_stack

MEAN_TRACE_RHO_STEP = 0.0005
MEAN_TRACE_MIN_SUPPORT = 2
PROFILE_LINE_SMOOTH_SIGMA = {
    "VTA": 4.0,
}
DERIVATIVE_SMOOTHING_SCALE = {
    "VTA": {
        1: 10.0,
        2: 15.0,
    },
}


def build_time_colormap(time_values, cmap_name="viridis"):
    """Return a time-normalized colormap and the corresponding normalizer."""
    time_values = np.asarray(time_values, float).reshape(-1)
    finite = time_values[np.isfinite(time_values)]
    if finite.size == 0:
        finite = np.array([0.0, 1.0], dtype=float)

    tmin = float(np.nanmin(finite))
    tmax = float(np.nanmax(finite))
    if not np.isfinite(tmin) or not np.isfinite(tmax):
        tmin, tmax = 0.0, 1.0
    if tmax <= tmin:
        tmax = tmin + 1e-9

    cmap = plt.get_cmap(cmap_name)
    norm = Normalize(vmin=tmin, vmax=tmax)
    return cmap, norm


def compute_time_segments(t_vec, window, overlap):
    """Return list of boolean masks for rolling time windows."""
    if window is None or overlap is None:
        return []
    t_vec = np.asarray(t_vec, float)
    dt = float(window)
    ov = float(overlap)
    step = dt - ov
    if step <= 0:
        raise ValueError("lines overlap must be smaller than window")
    t0, t1 = np.nanmin(t_vec), np.nanmax(t_vec)
    segments = []
    start = t0
    while start < t1:
        end = start + dt
        mask = (t_vec >= start) & (t_vec < end)
        if np.any(mask):
            segments.append(mask)
        start += step
    return segments


def _prepare_common_grid_stack(rho_t, y_t, *, rho_step, min_support):
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    if rho_t.ndim == 1 and y_t.ndim == 2:
        rho_t = np.broadcast_to(rho_t, y_t.shape)
    elif y_t.ndim == 1 and rho_t.ndim == 2:
        y_t = np.broadcast_to(y_t, rho_t.shape)
    if rho_t.shape != y_t.shape:
        raise ValueError("Mean trace requires matched rho/value arrays")
    if rho_t.ndim == 1:
        rho_t = rho_t[None, :]
        y_t = y_t[None, :]
    if rho_t.ndim != 2:
        raise ValueError("Mean trace requires 1D or 2D rho/value arrays")

    row_pairs = []
    row_mins = []
    row_maxs = []
    for i in range(rho_t.shape[0]):
        rho_row = np.asarray(rho_t[i, :], float).reshape(-1)
        y_row = np.asarray(y_t[i, :], float).reshape(-1)
        m = np.isfinite(rho_row) & np.isfinite(y_row)
        if np.count_nonzero(m) < 2:
            continue
        rho_row = rho_row[m]
        y_row = y_row[m]
        order = np.argsort(rho_row)
        rho_row = rho_row[order]
        y_row = y_row[order]
        rho_row, unique_idx = np.unique(rho_row, return_index=True)
        y_row = y_row[unique_idx]
        if rho_row.size < 2 or rho_row[0] == rho_row[-1]:
            continue
        row_pairs.append((rho_row, y_row))
        row_mins.append(float(rho_row[0]))
        row_maxs.append(float(rho_row[-1]))

    if not row_pairs:
        return None

    lo = min(row_mins)
    hi = max(row_maxs)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None

    rho_grid = np.arange(lo, hi + 0.5 * float(rho_step), float(rho_step))
    if rho_grid.size < 4:
        return None

    stack = []
    for rho_row, y_row in row_pairs:
        y_grid = np.interp(rho_grid, rho_row, y_row, left=np.nan, right=np.nan)
        inside = (rho_grid >= rho_row[0]) & (rho_grid <= rho_row[-1])
        stack.append(np.where(inside, y_grid, np.nan))

    stack = np.asarray(stack, float)
    support = np.sum(np.isfinite(stack), axis=0)
    keep = support >= int(min_support)
    if np.sum(keep) < 4:
        return None
    return rho_grid[keep], stack[:, keep], support[keep]


def plot_windowed_profiles(ax, rho_t, y_t, t_vec, *, diag, color, shift,
                           lines_window, lines_overlap,
                           drho_fine, drho_coarse):
    """Scatter per-window profiles and overlay smoothed rolling medians."""
    segments = compute_time_segments(t_vec, lines_window, lines_overlap)
    last_handle = None

    for j, mask in enumerate(segments):
        rho_seg = rho_t[mask, :] + shift
        y_seg = y_t[mask, :]

        ax.plot(
            rho_seg, y_seg,
            marker='x', markersize=3, linestyle='None',
            color=color, alpha=0.3, label=None,
        )

        rho_flat = rho_seg.ravel()
        y_flat = y_seg.ravel()
        m = np.isfinite(rho_flat) & np.isfinite(y_flat)
        rho_flat = rho_flat[m]
        y_flat = y_flat[m]
        if len(rho_flat) < 10:
            continue

        order = np.argsort(rho_flat)
        rho_sorted = rho_flat[order]
        y_sorted = y_flat[order]

        r_out, y_out, _ = pf.binned_moving_median(
            rho_sorted, y_sorted,
            drho=drho_fine,
            min_count=5,
        )
        if len(r_out) < 5:
            r_out, y_out, _ = pf.binned_moving_median(
                rho_sorted, y_sorted,
                drho=drho_coarse,
                min_count=3,
            )
        if len(r_out) < 4:
            r_out = rho_sorted
            y_out = gaussian_filter1d(y_sorted, sigma=3, mode="nearest")

        sigma = float(PROFILE_LINE_SMOOTH_SIGMA.get(diag, 1.0))
        y_out = gaussian_filter1d(y_out, sigma=sigma, mode="nearest")
        last_handle = ax.plot(
            r_out, y_out,
            color=color, lw=1.6, alpha=0.3,
            label=diag if j == 0 else "",
        )[0]

    return last_handle


def _profile_to_grid(rho, y, rho_grid):
    rho = np.asarray(rho, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    m = np.isfinite(rho) & np.isfinite(y)
    if np.count_nonzero(m) < 2:
        return None

    rho = rho[m]
    y = y[m]
    order = np.argsort(rho)
    rho = rho[order]
    y = y[order]
    rho, unique_idx = np.unique(rho, return_index=True)
    y = y[unique_idx]
    if rho[0] == rho[-1]:
        return None

    y_grid = np.interp(rho_grid, rho, y, left=np.nan, right=np.nan)
    inside = (rho_grid >= rho[0]) & (rho_grid <= rho[-1])
    y_grid = np.where(inside, y_grid, np.nan)
    return y_grid


def mean_trace_on_common_grid(rho_t, y_t, *, rho_step=MEAN_TRACE_RHO_STEP,
                              min_support=MEAN_TRACE_MIN_SUPPORT):
    """Interpolate time-slice profiles onto a shared fine rho grid, then average."""
    prepared = _prepare_common_grid_stack(rho_t, y_t, rho_step=rho_step, min_support=min_support)
    if prepared is None:
        return None
    rho_grid, stack, support = prepared
    mean = np.full(stack.shape[1], np.nan, dtype=float)
    spread = np.full(stack.shape[1], np.nan, dtype=float)
    valid_cols = support > 0
    if np.any(valid_cols):
        mean[valid_cols] = np.nanmean(stack[:, valid_cols], axis=0)
        spread[valid_cols] = np.nanstd(stack[:, valid_cols], axis=0)
    keep = np.isfinite(mean) & (support >= int(min_support))
    if np.sum(keep) < 4:
        return None
    return rho_grid[keep], mean[keep], spread[keep]


def mean_trace_with_percentile_band(rho_t, y_t, *, rho_step=MEAN_TRACE_RHO_STEP,
                                    min_support=MEAN_TRACE_MIN_SUPPORT,
                                    lower_percentile=10.0, upper_percentile=90.0,
                                    include_full_range=False):
    """Interpolate time-slice profiles onto a shared fine rho grid, then return mean and p10/p90."""
    prepared = _prepare_common_grid_stack(rho_t, y_t, rho_step=rho_step, min_support=min_support)
    if prepared is None:
        return None
    rho_grid, stack, support = prepared
    mean = np.full(stack.shape[1], np.nan, dtype=float)
    lower = np.full(stack.shape[1], np.nan, dtype=float)
    upper = np.full(stack.shape[1], np.nan, dtype=float)
    full_lower = np.full(stack.shape[1], np.nan, dtype=float)
    full_upper = np.full(stack.shape[1], np.nan, dtype=float)
    valid_cols = support > 0
    if np.any(valid_cols):
        stack_valid = stack[:, valid_cols]
        mean[valid_cols] = np.nanmean(stack_valid, axis=0)
        lower[valid_cols] = np.nanpercentile(stack_valid, float(lower_percentile), axis=0)
        upper[valid_cols] = np.nanpercentile(stack_valid, float(upper_percentile), axis=0)
        if include_full_range:
            full_lower[valid_cols] = np.nanmin(stack_valid, axis=0)
            full_upper[valid_cols] = np.nanmax(stack_valid, axis=0)
    keep = np.isfinite(mean) & np.isfinite(lower) & np.isfinite(upper) & (support >= int(min_support))
    if np.sum(keep) < 4:
        return None
    if not include_full_range:
        return rho_grid[keep], mean[keep], lower[keep], upper[keep]
    keep &= np.isfinite(full_lower) & np.isfinite(full_upper)
    if np.sum(keep) < 4:
        return None
    return rho_grid[keep], mean[keep], lower[keep], upper[keep], full_lower[keep], full_upper[keep]


def mean_trace_with_percentile_band_from_time_windows(
    rho_t,
    y_t,
    time_vec,
    window,
    *,
    overlap=0.0,
    rho_step=MEAN_TRACE_RHO_STEP,
    min_support=MEAN_TRACE_MIN_SUPPORT,
    lower_percentile=10.0,
    upper_percentile=90.0,
    include_full_range=False,
):
    """Build a percentile-banded mean trace from fixed-width time windows."""
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    time_vec = np.asarray(time_vec, float).reshape(-1)
    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        raise ValueError("Windowed mean trace requires matched 2D rho/value arrays")
    if time_vec.ndim != 1 or time_vec.size != rho_t.shape[0]:
        raise ValueError("time_vec must match first dimension of profile arrays")
    segments = compute_time_segments(time_vec, window, overlap)
    if not segments:
        return None

    traces = []
    for mask in segments:
        summary = mean_trace_with_percentile_band(
            rho_t[mask, :],
            y_t[mask, :],
            rho_step=rho_step,
            min_support=min_support,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
            include_full_range=include_full_range,
        )
        if summary is not None:
            traces.append(summary)

    if not traces:
        return None

    lo = max(float(np.nanmin(trace[0])) for trace in traces)
    hi = min(float(np.nanmax(trace[0])) for trace in traces)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None

    rho_grid = np.arange(lo, hi + 0.5 * float(rho_step), float(rho_step))
    if rho_grid.size < 4:
        return None

    mean_stack = []
    lower_stack = []
    upper_stack = []
    full_lower_stack = []
    full_upper_stack = []
    for trace in traces:
        x, mean, lower, upper = trace[:4]
        mean_stack.append(np.interp(rho_grid, x, mean, left=np.nan, right=np.nan))
        lower_stack.append(np.interp(rho_grid, x, lower, left=np.nan, right=np.nan))
        upper_stack.append(np.interp(rho_grid, x, upper, left=np.nan, right=np.nan))
        if include_full_range:
            full_lower_stack.append(np.interp(rho_grid, x, trace[4], left=np.nan, right=np.nan))
            full_upper_stack.append(np.interp(rho_grid, x, trace[5], left=np.nan, right=np.nan))

    mean_stack = np.asarray(mean_stack, float)
    lower_stack = np.asarray(lower_stack, float)
    upper_stack = np.asarray(upper_stack, float)
    if include_full_range:
        full_lower_stack = np.asarray(full_lower_stack, float)
        full_upper_stack = np.asarray(full_upper_stack, float)
    support = np.sum(np.isfinite(mean_stack), axis=0)
    keep = support >= int(min_support)
    if np.sum(keep) < 4:
        return None

    mean = np.full(rho_grid.size, np.nan, dtype=float)
    lower = np.full(rho_grid.size, np.nan, dtype=float)
    upper = np.full(rho_grid.size, np.nan, dtype=float)
    full_lower = np.full(rho_grid.size, np.nan, dtype=float)
    full_upper = np.full(rho_grid.size, np.nan, dtype=float)
    valid = keep
    mean[valid] = np.nanmean(mean_stack[:, valid], axis=0)
    lower[valid] = np.nanpercentile(lower_stack[:, valid], float(lower_percentile), axis=0)
    upper[valid] = np.nanpercentile(upper_stack[:, valid], float(upper_percentile), axis=0)
    if include_full_range:
        full_lower[valid] = np.nanmin(full_lower_stack[:, valid], axis=0)
        full_upper[valid] = np.nanmax(full_upper_stack[:, valid], axis=0)
    keep = np.isfinite(mean) & np.isfinite(lower) & np.isfinite(upper)
    if np.sum(keep) < 4:
        return None
    if not include_full_range:
        return rho_grid[keep], mean[keep], lower[keep], upper[keep]
    keep &= np.isfinite(full_lower) & np.isfinite(full_upper)
    if np.sum(keep) < 4:
        return None
    return rho_grid[keep], mean[keep], lower[keep], upper[keep], full_lower[keep], full_upper[keep]


def smooth_outline_trace(x, y, *, sigma_points=3.0):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if x.size < 4:
        return x, y
    sigma = float(sigma_points)
    if sigma <= 0:
        return x, y
    y_smooth = gaussian_filter1d(y, sigma=sigma, mode="nearest")
    return x, y_smooth


def _derivative_trace(rho, y, *, rho_grid, order):
    y_grid = _profile_to_grid(rho, y, rho_grid)
    if y_grid is None or np.count_nonzero(np.isfinite(y_grid)) < 4:
        return None

    with np.errstate(invalid="ignore"):
        grad = np.gradient(y_grid, rho_grid)
        if order == 1:
            deriv = grad
        elif order == 2:
            deriv = np.gradient(grad, rho_grid)
        else:
            raise ValueError(f"Unsupported derivative order: {order}")

    deriv = np.abs(deriv)
    return deriv


def _smooth_radially(values, rho_grid, drho_target):
    values = np.asarray(values, float)
    if values.size < 3:
        return values
    rho_grid = np.asarray(rho_grid, float)
    if rho_grid.size < 2:
        return values
    step = np.nanmedian(np.diff(rho_grid))
    if not np.isfinite(step) or step <= 0:
        return values
    sigma = max(1.0, float(drho_target) / float(step))
    return gaussian_filter1d(values, sigma=sigma, mode="nearest")


def _derivative_drho_target(diag, derivative_order, drho_fine, drho_coarse):
    base = float(drho_fine if derivative_order == 1 else drho_coarse)
    diag_scales = DERIVATIVE_SMOOTHING_SCALE.get(diag, {})
    scale = float(diag_scales.get(int(derivative_order), 1.0))
    return base * scale


def build_derivative_heatmap_field(
    rho_t,
    y_t,
    t_vec,
    *,
    rho_grid,
    derivative_order,
    drho_fine,
    drho_coarse,
    diag=None,
):
    """Return a time-sorted derivative field on a shared rho grid."""
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    t_vec = np.asarray(t_vec, float).reshape(-1)
    rho_grid = np.asarray(rho_grid, float).reshape(-1)

    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        return None
    if t_vec.ndim != 1 or t_vec.size != rho_t.shape[0]:
        return None
    if rho_grid.size < 4:
        return None

    order = np.argsort(t_vec)
    t_sorted = t_vec[order]
    rho_sorted = rho_t[order, :]
    y_sorted = y_t[order, :]

    field = np.full((t_sorted.size, rho_grid.size), np.nan, dtype=float)
    for i in range(t_sorted.size):
        deriv = _derivative_trace(
            rho_sorted[i, :],
            y_sorted[i, :],
            rho_grid=rho_grid,
            order=derivative_order,
        )
        if deriv is None:
            continue
        deriv = _smooth_radially(
            deriv,
            rho_grid,
            _derivative_drho_target(diag, derivative_order, drho_fine, drho_coarse),
        )
        field[i, :] = deriv

    if not np.any(np.isfinite(field)):
        return None
    return t_sorted, rho_grid, field


def plot_windowed_derivative_heatmap(
    ax,
    rho_t,
    y_t,
    t_vec,
    *,
    diag,
    shift,
    rho_grid,
    derivative_order,
    drho_fine,
    drho_coarse,
    cmap="viridis",
    vmin=None,
    vmax=None,
    alpha=0.96,
):
    """Render a derivative heatmap with time on x and rho on y."""
    built = build_derivative_heatmap_field(
        rho_t,
        y_t,
        t_vec,
        rho_grid=rho_grid,
        derivative_order=derivative_order,
        drho_fine=drho_fine,
        drho_coarse=drho_coarse,
        diag=diag,
    )
    if built is None:
        return None

    t_sorted, rho_grid_out, field = built
    mesh = plot_grad_map(
        ax,
        t_sorted,
        rho_grid_out + float(shift),
        field.T,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    mesh.set_alpha(alpha)
    mesh.set_label(diag)
    ax.set_xlim(float(np.nanmin(t_sorted)), float(np.nanmax(t_sorted)))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Normalized poloidal flux $\rho_{\mathrm{pol}}$")
    return mesh


def plot_windowed_derivatives(
    ax,
    rho_t,
    y_t,
    t_vec,
    *,
    diag,
    color,
    shift,
    lines_window,
    lines_overlap,
    rho_grid,
    derivative_order,
    drho_fine,
    drho_coarse,
    mean_window=None,
    use_mean=False,
    use_colormap=False,
    time_cmap=None,
    time_norm=None,
):
    """Plot summary or per-time derivative traces on a fixed rho grid."""
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    t_vec = np.asarray(t_vec, float).reshape(-1)
    last_handle = None

    if use_colormap and (time_cmap is None or time_norm is None):
        time_cmap, time_norm = build_time_colormap(t_vec)

    def _trace_color(time_value, *, fallback):
        if not use_colormap or time_cmap is None or time_norm is None:
            return fallback
        if time_value is None or not np.isfinite(time_value):
            time_value = float(np.nanmedian(t_vec))
        return time_cmap(time_norm(float(time_value)))

    segments = compute_time_segments(t_vec, lines_window, lines_overlap)
    if segments:
        for j, mask in enumerate(segments):
            rho_seg = rho_t[mask, :]
            y_seg = y_t[mask, :]
            summary = mean_trace_on_common_grid(rho_seg, y_seg)
            if summary is None:
                continue
            rho_out, y_out, _ = summary
            if rho_out.size < 4:
                continue
            with np.errstate(invalid="ignore"):
                deriv = np.gradient(y_out, rho_out)
                if derivative_order == 2:
                    deriv = np.gradient(deriv, rho_out)
            deriv = np.abs(deriv)
            deriv = _smooth_radially(
                deriv,
                rho_out,
                _derivative_drho_target(diag, derivative_order, drho_fine, drho_coarse),
            )
            seg_time = float(np.nanmedian(t_vec[mask])) if np.any(mask) else None
            segment_color = _trace_color(seg_time, fallback=color)
            last_handle = ax.plot(
                rho_out + shift,
                deriv,
                color=segment_color,
                lw=1.6,
                alpha=0.36 if use_colormap else 0.30,
                label=diag if j == 0 else "",
            )[0]
        return last_handle

    if use_mean:
        rho_mean = rho_t
        y_mean = y_t
        if mean_window is not None:
            rho_mean, y_mean = smooth_time_profile_stack(
                rho_t,
                y_t,
                time_vec=t_vec,
                window=mean_window,
            )
        summary = None
        if mean_window is not None:
            summary = mean_trace_with_percentile_band_from_time_windows(
                rho_mean,
                y_mean,
                t_vec,
                mean_window,
                overlap=0.0,
            )
            if summary is not None:
                summary = summary[:2] + (None,)
        if summary is None:
            summary = mean_trace_on_common_grid(rho_mean, y_mean)
        if summary is None:
            return None
        rho_out, y_out, _ = summary
        if rho_out.size < 4:
            return None
        with np.errstate(invalid="ignore"):
            deriv = np.gradient(y_out, rho_out)
            if derivative_order == 2:
                deriv = np.gradient(deriv, rho_out)
        deriv = np.abs(deriv)
        deriv = _smooth_radially(
            deriv,
            rho_out,
            _derivative_drho_target(diag, derivative_order, drho_fine, drho_coarse),
        )
        plot_color = _trace_color(float(np.nanmedian(t_vec)), fallback=color)
        return ax.plot(
            rho_out + shift,
            deriv,
            color=plot_color,
            lw=1.8,
            alpha=0.9 if not use_colormap else 0.95,
            label=diag,
        )[0]

    if y_t.ndim != 2 or rho_t.shape != y_t.shape:
        return None

    first_drawn = False
    for i in range(y_t.shape[0]):
        deriv = _derivative_trace(
            rho_t[i, :],
            y_t[i, :],
            rho_grid=rho_grid,
            order=derivative_order,
        )
        if deriv is None:
            continue
        deriv = _smooth_radially(
            deriv,
            rho_grid,
            _derivative_drho_target(diag, derivative_order, drho_fine, drho_coarse),
        )
        plot_color = _trace_color(float(t_vec[i]), fallback=color)
        last_handle = ax.plot(
            rho_grid + shift,
            deriv,
            color=plot_color,
            lw=1.1,
            alpha=0.55 if use_colormap else 0.22,
            label=diag if not first_drawn else "",
        )[0]
        first_drawn = True

    return last_handle
