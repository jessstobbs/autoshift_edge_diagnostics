#!/usr/bin/env python3
"""Profile/statistics helpers for offset/profile comparison tools."""

import numpy as np
from scipy.interpolate import UnivariateSpline


def time_bin_profile(rho_t, y_t, time_vec, ds):
    """Bin (time, channel) profile data into fixed-width time bins."""
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    time_vec = np.asarray(time_vec, float).reshape(-1)

    if ds is None or ds <= 0:
        return rho_t, y_t, time_vec

    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        return rho_t, y_t, time_vec

    if time_vec.ndim != 1 or time_vec.size != rho_t.shape[0]:
        return rho_t, y_t, time_vec

    t0 = float(time_vec.min())
    rel = (time_vec - t0) / float(ds)
    bin_idx = np.floor(rel + 1e-12).astype(int)
    uniq = np.unique(bin_idx)

    rho_bins = []
    y_bins = []
    t_bins = []
    for b in uniq:
        m = bin_idx == b
        if not np.any(m):
            continue
        rho_bins.append(np.nanmean(rho_t[m, :], axis=0))
        y_bins.append(np.nanmean(y_t[m, :], axis=0))
        t_bins.append(np.nanmean(time_vec[m]))

    if not rho_bins:
        return rho_t, y_t, time_vec

    return np.asarray(rho_bins), np.asarray(y_bins), np.asarray(t_bins)


def sliding_median(arr, k):
    """Apply a centered sliding median along axis 0 (time) of a 2D profile stack."""
    arr = np.asarray(arr, float)
    if arr.ndim != 2:
        return arr

    k = int(round(float(k)))
    if k <= 1:
        return arr

    out = np.empty_like(arr)
    half = k // 2
    nt = arr.shape[0]
    for i in range(nt):
        i0 = max(0, i - half)
        i1 = min(nt, i + half + 1)
        out[i, :] = np.nanmedian(arr[i0:i1, :], axis=0)
    return out


def smooth_time_profile_stack(rho_t, y_t, *, time_vec=None, window=None):
    """Optionally smooth matched 2D rho/value stacks with the shoulder-analysis median logic."""
    rho_t = np.asarray(rho_t, float)
    y_t = np.asarray(y_t, float)
    if rho_t.ndim != 2 or y_t.ndim != 2 or rho_t.shape != y_t.shape:
        return rho_t, y_t
    if window is None:
        return rho_t, y_t

    if time_vec is not None:
        time_vec = np.asarray(time_vec, float).reshape(-1)
        if time_vec.ndim == 1 and time_vec.size == rho_t.shape[0]:
            finite = time_vec[np.isfinite(time_vec)]
            if finite.size >= 2:
                dt = float(np.nanmedian(np.diff(finite)))
                if np.isfinite(dt) and dt > 0:
                    k = max(1, int(round(float(window) / dt)))
                else:
                    k = max(1, int(round(float(window))))
            else:
                k = max(1, int(round(float(window))))
        else:
            k = max(1, int(round(float(window))))
    else:
        k = max(1, int(round(float(window))))

    if k <= 1:
        return rho_t, y_t
    # Keep the geometric coordinate grid unchanged; smooth only the profile values.
    return rho_t, sliding_median(y_t, k)

FADE_RANGE_NE = 0.5e19  # m^-3, full fade distance for LIN scatter

def mean_and_std(arr_2d):
    """Return per-channel mean and standard deviation."""
    mean = np.nanmean(arr_2d, axis=0)
    std  = np.nanstd(arr_2d, axis=0)
    return mean, std


def clip_outliers(arr, low_q=0.05, high_q=0.95):
    """
    Clip outliers outside the [low_q, high_q] percentile range.
    Replaces them with NaN (ignored in downstream averaging).
    """
    arr = np.asarray(arr, float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return arr

    lo = np.nanquantile(arr[finite], low_q)
    hi = np.nanquantile(arr[finite], high_q)

    clipped = np.where((arr < lo) | (arr > hi), np.nan, arr)
    return clipped


def sort_profile_by_rho(rho, y_center, y_spread=None):
    """Sort by rho; keep points if rho & center are finite. σ NaN -> 0."""
    m = np.isfinite(rho) & np.isfinite(y_center)
    rho_v = rho[m]
    yc_v  = y_center[m]
    order = np.argsort(rho_v)
    rho_s = rho_v[order]
    yc_s  = yc_v[order]
    if y_spread is None:
        return rho_s, yc_s, None
    s_raw = y_spread[m]
    s_v   = np.where(np.isfinite(s_raw), s_raw, 0.0)
    s_s   = s_v[order]
    return rho_s, yc_s, s_s

# ------------------------------------------------------------
# Binned median helper
# ------------------------------------------------------------
def binned_moving_median(rho, y, drho=0.005, min_count=8, **_):
    """
    Compute per-bin median and std using fixed-width, evenly spaced ρ bins.
    """
    rho = np.asarray(rho)
    y   = np.asarray(y)

    mask = np.isfinite(rho) & np.isfinite(y)
    rho = rho[mask]
    y   = y[mask]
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


def compute_fade_alpha(rho, y, rho_med, y_med, ne_fade_range=FADE_RANGE_NE):
    """
    Compute per-point opacity based on absolute distance from median trend.
    Fades to 0 when |y - median| >= ne_fade_range.
    """
    if len(rho_med) < 4:
        return np.ones_like(y) * 0.75  # fallback

    y_med_i = np.interp(rho, rho_med, y_med, left=np.nan, right=np.nan)
    deviation = np.abs(y - y_med_i)
    alpha = 1 - (deviation / ne_fade_range)
    alpha = np.clip(alpha, 0, 1)
    return alpha


def spline_smooth_fit(rho, y, shift=0.0, s_factor=0.001,
                      rho_mask_max=1.05, eval_points=200, bin_width=0.005):
    """
    Smooth spline fit that adapts to local curvature changes.
    Works well for profiles with varying gradients (pedestal + SOL).
    """
    rho_flat = (rho + shift).ravel()
    y_flat   = y.ravel()

    mask = (
        (rho_flat <= rho_mask_max) &
        np.isfinite(rho_flat) & np.isfinite(y_flat) &
        (y_flat > 0)
    )
    rho_clean = rho_flat[mask]
    y_clean   = y_flat[mask]

    if len(rho_clean) < 10:
        return np.array([]), np.array([]), np.array([])

    order = np.argsort(rho_clean)
    rho_sorted = rho_clean[order]
    y_sorted   = y_clean[order]

    unique_rho = []
    unique_y   = []
    unique_std = []

    current_rho = rho_sorted[0]
    while current_rho <= rho_sorted[-1]:
        bin_mask = (rho_sorted >= current_rho) & (rho_sorted < current_rho + bin_width)
        if np.sum(bin_mask) >= 3:
            unique_rho.append(np.median(rho_sorted[bin_mask]))
            unique_y.append(np.median(y_sorted[bin_mask]))
            unique_std.append(np.std(y_sorted[bin_mask]))
        current_rho += bin_width

    unique_rho = np.array(unique_rho)
    unique_y   = np.array(unique_y)
    unique_std = np.array(unique_std)

    if len(unique_rho) < 4:
        return np.array([]), np.array([]), np.array([])

    s = s_factor * len(unique_rho) * np.var(unique_y)

    try:
        spline = UnivariateSpline(unique_rho, unique_y, s=s, k=3)
        rho_eval = np.linspace(unique_rho.min(), unique_rho.max(), eval_points)
        y_eval   = spline(rho_eval)

        std_spline = UnivariateSpline(unique_rho, unique_std, s=s * 0.5, k=2)
        std_eval   = std_spline(rho_eval)
        std_eval   = np.maximum(std_eval, 0)

        return rho_eval, y_eval, std_eval

    except Exception as e:
        print(f"[WARN] Spline fit failed: {e}")
        return np.array([]), np.array([]), np.array([])

# ------------------------------------------------------------
# Viewer
# ------------------------------------------------------------
