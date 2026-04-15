from __future__ import annotations

import numpy as np

from .segmented_fit import fit_three_segment_linear


def mean_and_std(arr_2d):
    arr = np.asarray(arr_2d, float)
    return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)


def median_and_spread(arr_2d, mode="percentile"):
    arr = np.asarray(arr_2d, float)
    med = np.nanmedian(arr, axis=0)
    if mode == "mad":
        mad = np.nanmedian(np.abs(arr - med[None, :]), axis=0)
        spread = 1.4826 * mad
    else:
        q16 = np.nanpercentile(arr, 16, axis=0)
        q84 = np.nanpercentile(arr, 84, axis=0)
        spread = 0.5 * ((med - q16) + (q84 - med))
    return med, spread


def sort_profile_by_rho(rho, y_center, y_spread=None):
    rho = np.asarray(rho, float)
    y_center = np.asarray(y_center, float)
    m = np.isfinite(rho) & np.isfinite(y_center)
    rho_v = rho[m]
    yc_v = y_center[m]
    order = np.argsort(rho_v)
    rho_s = rho_v[order]
    yc_s = yc_v[order]
    if y_spread is None:
        return rho_s, yc_s, None
    s_raw = np.asarray(y_spread, float)[m]
    s_v = np.where(np.isfinite(s_raw), s_raw, 0.0)
    return rho_s, yc_s, s_v[order]


def binned_moving_median(rho, y, drho=0.005, min_count=8):
    rho = np.asarray(rho, float)
    y = np.asarray(y, float)
    mask = np.isfinite(rho) & np.isfinite(y)
    rho = rho[mask]
    y = y[mask]
    if len(rho) == 0:
        return np.array([]), np.array([]), np.array([])
    rmin, rmax = rho.min(), rho.max()
    bins = np.arange(rmin, rmax + drho, drho)
    med = np.full(len(bins) - 1, np.nan)
    std = np.full(len(bins) - 1, np.nan)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for i in range(len(bins) - 1):
        m = (rho >= bins[i]) & (rho < bins[i + 1])
        if np.sum(m) >= min_count:
            vals = y[m]
            med[i] = np.nanmedian(vals)
            std[i] = np.nanstd(vals)
    valid = np.isfinite(med)
    return centers[valid], med[valid], std[valid]


def greedy_reject_upticks(x, y, spread=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if spread is not None:
        spread = np.asarray(spread, float)
    keep = []
    last_y = None
    for i in range(len(x)):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        if last_y is None or y[i] <= last_y:
            keep.append(i)
            last_y = y[i]
    if not keep:
        return np.array([]), np.array([]), None if spread is None else np.array([])
    keep = np.asarray(keep, int)
    if spread is None:
        return x[keep], y[keep], None
    return x[keep], y[keep], spread[keep]


def fit_summary_trace(x, y, spread=None, s_scale=1.0, eval_points=4000, x_min=None,
                      return_meta=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if spread is not None:
        spread = np.asarray(spread, float)
    m = np.isfinite(x) & np.isfinite(y)
    if spread is not None:
        m &= np.isfinite(spread)
    if x_min is not None:
        m &= x >= float(x_min)
    x = x[m]
    y = y[m]
    if spread is not None:
        spread = spread[m]
    if x.size < 4:
        empty = np.array([])
        return (empty, empty, None) if return_meta else (empty, empty)

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if spread is not None:
        spread = spread[order]

    uniq_x, first_idx, counts = np.unique(x, return_index=True, return_counts=True)
    if np.any(counts > 1):
        y_comp = np.empty_like(uniq_x, dtype=float)
        spread_comp = np.empty_like(uniq_x, dtype=float) if spread is not None else None
        for i, (start, count) in enumerate(zip(first_idx, counts)):
            stop = start + count
            y_comp[i] = float(np.nanmean(y[start:stop]))
            if spread_comp is not None:
                slice_spread = spread[start:stop]
                finite = np.isfinite(slice_spread)
                spread_comp[i] = float(np.nanmean(slice_spread[finite])) if np.any(finite) else np.nan
        x = uniq_x
        y = y_comp
        spread = spread_comp
    else:
        x = uniq_x
        y = y[first_idx]
        if spread is not None:
            spread = spread[first_idx]

    if x.size < 4:
        empty = np.array([])
        return (empty, empty, None) if return_meta else (empty, empty)

    try:
        fit = fit_three_segment_linear(
            x,
            y,
            spread=spread,
            x_min=None,
            eval_points=eval_points,
            min_points_per_segment=max(1, min(3, int(np.ceil(0.1 * x.size)))),
        )
    except Exception:
        empty = np.array([])
        return (empty, empty, None) if return_meta else (empty, empty)

    if not return_meta:
        return fit.x_fit, fit.y_fit
    return fit.x_fit, fit.y_fit, fit


def _find_target_crossing(x, y, target_y):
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


def lin_fit_lower_bound(x, y, floor=0.96):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if x.size == 0:
        return float(floor)
    peak_idx = int(np.nanargmax(y))
    return float(max(floor, x[peak_idx]))


def build_summary_trace(rho_t, y_t, mode="median", shift=0.0):
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        raise ValueError("Summary trace requires matched 2D rho/value arrays")
    if mode == "median":
        center, spread = median_and_spread(y_t)
    else:
        center, spread = mean_and_std(y_t)
    rh_rep = np.nanmedian(rho_t, axis=0)
    return sort_profile_by_rho(rh_rep + shift, center, spread)


def fit_curve_for_alignment(rho_t, y_t, mode="median", x_min=None, debug=False,
                            label=None, return_meta=False, eval_points=4000):
    x, y, s = build_summary_trace(rho_t, y_t, mode=mode, shift=0.0)
    if len(x) < 4:
        raise ValueError("Summary trace too sparse for fit")
    x_fit, y_fit, fit = fit_summary_trace(
        x, y, s, x_min=x_min, return_meta=True, eval_points=eval_points
    )
    if len(x_fit) < 4:
        raise ValueError("Fitted summary trace too sparse for alignment")
    if debug:
        name = label or "curve"
        bp = fit.breakpoints if fit is not None else ()
        print(
            f"[SHIFT-DEBUG] fit_curve {name}: mode={mode}, raw_points={len(x)}, "
            f"fit_points={len(x_fit)}, x_min={x_min}, breakpoints={bp}"
        )
        if len(x):
            print(f"[SHIFT-DEBUG] fit_curve {name}: x-range=({x.min():.5f}, {x.max():.5f})")
    if return_meta:
        return x_fit, y_fit, fit
    return x_fit, y_fit


def find_rho_at_target_from_summary_trace(x, y, target_y, *, debug=False, label=None,
                                          use_fit=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if use_fit:
        x_fit, y_fit, fit = fit_summary_trace(x, y, None, return_meta=True, eval_points=4000)
        if len(x_fit) < 2:
            raise ValueError("Segmented fit too sparse for target crossing")
        x_use, y_use = x_fit, y_fit
        if debug:
            name = label or "summary"
            print(
                f"[SHIFT-DEBUG] crossing {name}: using segmented fit, "
                f"breakpoints={fit.breakpoints if fit is not None else ()}"
            )
    else:
        x_use, y_use = x, y
    rho_cross = _find_target_crossing(x_use, y_use, target_y)
    if debug:
        print(
            f"[SHIFT-DEBUG] crossing {label or 'summary'}: target={target_y}, "
            f"points={len(x_use)}, rho_cross={rho_cross:.5f}"
        )
    return rho_cross


def find_rho_at_target_from_profile(rho_t, y_t, target_y, rho_window=(0.94, 1.02), drho=0.0025, min_count=5, use_spline=False, debug=False, label=None):
    rho = np.asarray(rho_t, float).ravel()
    y = np.asarray(y_t, float).ravel()
    m = np.isfinite(rho) & np.isfinite(y) & (rho >= rho_window[0]) & (rho <= rho_window[1]) & (y > 0)
    rho = rho[m]
    y = y[m]
    if len(rho) < min_count:
        raise ValueError("Not enough valid points in VTA window for target crossing")
    order = np.argsort(rho)
    rho = rho[order]
    y = y[order]
    r_mid, y_mid, _ = binned_moving_median(rho, y, drho=drho, min_count=min_count)
    if len(r_mid) < 3:
        raise ValueError("Too few binned VTA points for target crossing")
    x_use, y_use = r_mid, y_mid
    if use_spline:
        x_fit, y_fit, fit = fit_summary_trace(r_mid, y_mid, None, return_meta=True)
        if len(x_fit) >= 4:
            x_use, y_use = x_fit, y_fit
    if debug:
        name = label or "profile"
        print(
            f"[SHIFT-DEBUG] crossing {name}: target={target_y}, rho_window={rho_window}, "
            f"binned_points={len(r_mid)}, using_piecewise_fit={use_spline and len(x_use) != len(r_mid)}"
        )
    if use_spline:
        return _find_target_crossing(x_use, y_use, target_y)
    return _find_target_crossing(x_use, y_use, target_y)


def build_common_rho_grid(ref_x, mov_x, rho_window, step=0.001, ensure_points=None):
    rmin, rmax = rho_window
    ref_x = np.asarray(ref_x, float)
    mov_x = np.asarray(mov_x, float)
    lo = max(np.nanmin(ref_x), np.nanmin(mov_x), rmin)
    hi = min(np.nanmax(ref_x), np.nanmax(mov_x), rmax)
    if hi <= lo:
        return np.array([])
    grid = np.arange(lo, hi + 0.5 * step, step)
    extras = [] if ensure_points is None else [float(v) for v in ensure_points if lo <= float(v) <= hi]
    if extras:
        grid = np.unique(np.concatenate([grid, np.asarray(extras, float)]))
        grid.sort()
    return grid


def optimize_relative_shift(ref_x, ref_y, mov_x, mov_y, rho_window, search_half_width=0.05, step=0.0005, max_abs_shift=None, grid_step=0.001, debug=False, label=None):
    rmin, rmax = rho_window
    ref_x = np.asarray(ref_x, float)
    ref_y = np.asarray(ref_y, float)
    mov_x = np.asarray(mov_x, float)
    mov_y = np.asarray(mov_y, float)
    mref = np.isfinite(ref_x) & np.isfinite(ref_y)
    mmov = np.isfinite(mov_x) & np.isfinite(mov_y)
    ref_x = ref_x[mref]
    ref_y = ref_y[mref]
    mov_x = mov_x[mmov]
    mov_y = mov_y[mmov]
    if len(ref_x) < 5:
        raise ValueError("Reference fit too sparse for autoshift")
    if len(mov_x) < 5:
        raise ValueError("Moving fit too sparse for autoshift")
    best_shift = 0.0
    best_score = np.inf
    best_grid_n = 0
    grid = np.arange(-search_half_width, search_half_width + 0.5 * step, step)
    if max_abs_shift is not None:
        grid = grid[np.abs(grid) <= float(max_abs_shift) + 1e-12]
    if debug:
        print(f"[SHIFT-DEBUG] optimize {label or 'pair'}: rho_window={rho_window}, search_half_width={search_half_width}, step={step}, candidates={len(grid)}, max_abs_shift={max_abs_shift}")
    for shift in grid:
        mov_xs = mov_x + shift
        rho_eval = build_common_rho_grid(ref_x, mov_xs, rho_window, step=grid_step, ensure_points=[1.0])
        if len(rho_eval) < 5:
            continue
        ref_eval = np.interp(rho_eval, ref_x, ref_y, left=np.nan, right=np.nan)
        mov_eval = np.interp(rho_eval, mov_xs, mov_y, left=np.nan, right=np.nan)
        m = np.isfinite(ref_eval) & np.isfinite(mov_eval)
        if np.sum(m) < 5:
            continue
        score = np.nanmean((mov_eval[m] - ref_eval[m]) ** 2)
        if score < best_score:
            best_score = score
            best_shift = float(shift)
            best_grid_n = int(np.sum(m))
    if not np.isfinite(best_score):
        raise ValueError("Could not determine optimal relative shift")
    if debug:
        print(f"[SHIFT-DEBUG] optimize {label or 'pair'}: best_shift={best_shift:+.5f}, best_mse={best_score:.6e}, compared_points={best_grid_n}")
    return best_shift, best_score


def evaluate_relative_shift_quality(ref_x, ref_y, mov_x, mov_y, rho_window, shift, *, grid_step=0.001):
    rmin, rmax = rho_window
    ref_x = np.asarray(ref_x, float)
    ref_y = np.asarray(ref_y, float)
    mov_x = np.asarray(mov_x, float)
    mov_y = np.asarray(mov_y, float)
    mref = np.isfinite(ref_x) & np.isfinite(ref_y)
    mmov = np.isfinite(mov_x) & np.isfinite(mov_y)
    ref_x = ref_x[mref]
    ref_y = ref_y[mref]
    mov_x = mov_x[mmov]
    mov_y = mov_y[mmov]
    if len(ref_x) < 5:
        raise ValueError("Reference fit too sparse for match-quality evaluation")
    if len(mov_x) < 5:
        raise ValueError("Moving fit too sparse for match-quality evaluation")

    mov_xs = mov_x + float(shift)
    rho_eval = build_common_rho_grid(ref_x, mov_xs, (rmin, rmax), step=grid_step, ensure_points=[1.0])
    if len(rho_eval) < 5:
        raise ValueError("Comparison grid too sparse for match-quality evaluation")

    ref_eval = np.interp(rho_eval, ref_x, ref_y, left=np.nan, right=np.nan)
    mov_eval = np.interp(rho_eval, mov_xs, mov_y, left=np.nan, right=np.nan)
    m = np.isfinite(ref_eval) & np.isfinite(mov_eval)
    if np.sum(m) < 5:
        raise ValueError("Compared points too sparse for match-quality evaluation")

    ref_sel = ref_eval[m]
    mov_sel = mov_eval[m]
    diff = mov_sel - ref_sel
    mse = float(np.nanmean(diff ** 2))
    rmse = float(np.sqrt(mse))
    ref_scale = float(np.nanmean(np.abs(ref_sel)))
    if not np.isfinite(ref_scale) or ref_scale <= 0.0:
        ref_scale = float(np.nanpercentile(np.abs(ref_sel), 90))
    if not np.isfinite(ref_scale) or ref_scale <= 0.0:
        ref_scale = 1.0

    return {
        "mse": mse,
        "rmse": rmse,
        "rel_rms": float(rmse / ref_scale),
        "scale": ref_scale,
        "points": int(np.sum(m)),
    }



def build_summary_trace_from_lines(rho_t, y_t, time_vec, window, overlap, drho=0.0025, min_count=5, smooth_sigma=1.0):
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    time_vec = np.asarray(time_vec, float)
    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        raise ValueError("Lines summary trace requires matched 2D rho/value arrays")
    if time_vec.ndim != 1 or time_vec.size != rho_t.shape[0]:
        raise ValueError("time_vec must match first dimension of profile arrays")
    if window is None or overlap is None:
        raise ValueError("window and overlap are required for lines summary trace")
    step = float(window) - float(overlap)
    if step <= 0:
        raise ValueError("lines overlap must be smaller than window")

    traces_x = []
    traces_y = []
    start = float(np.nanmin(time_vec))
    stop = float(np.nanmax(time_vec))
    while start < stop:
        end = start + float(window)
        mask = (time_vec >= start) & (time_vec < end)
        if np.any(mask):
            rho_flat = rho_t[mask, :].ravel()
            y_flat = y_t[mask, :].ravel()
            x_mid, y_mid, _ = binned_moving_median(rho_flat, y_flat, drho=drho, min_count=min_count)
            if x_mid.size >= 4:
                y_smooth = gaussian_smooth(y_mid, sigma=smooth_sigma)
                traces_x.append(x_mid)
                traces_y.append(y_smooth)
        start += step

    if not traces_x:
        raise ValueError("No valid line windows for summary trace")

    lo = max(np.nanmin(x) for x in traces_x)
    hi = min(np.nanmax(x) for x in traces_x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError("No overlapping rho range across line windows")

    rho_grid = np.arange(lo, hi + 0.5 * drho, drho)
    if rho_grid.size < 4:
        raise ValueError("Common rho grid too sparse for lines summary trace")
    y_stack = []
    for x, y in zip(traces_x, traces_y):
        y_stack.append(np.interp(rho_grid, x, y, left=np.nan, right=np.nan))
    y_stack = np.asarray(y_stack, float)
    min_windows = max(2, int(np.ceil(0.5 * y_stack.shape[0])))
    valid_counts = np.sum(np.isfinite(y_stack), axis=0)
    y_med = np.nanmedian(y_stack, axis=0)
    keep = np.isfinite(y_med) & (valid_counts >= min_windows)
    if np.sum(keep) < 4:
        raise ValueError("Too few supported rho points in lines summary trace")
    return rho_grid[keep], y_med[keep]


def gaussian_smooth(y, sigma=1.0):
    y = np.asarray(y, float)
    if y.size == 0:
        return y
    if sigma is None or sigma <= 0:
        return y
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(y, sigma=float(sigma), mode="nearest")
