#!/usr/bin/env python3
"""Deterministic two-segment linear fits for offsets summary traces."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

SEGMENT_LABELS = ("confined region", "SOL")


@dataclass(frozen=True)
class SegmentedTraceFit:
    """Container for a two-piece continuous linear fit."""

    x_fit: np.ndarray
    y_fit: np.ndarray
    breakpoints: tuple[float]
    coefficients: np.ndarray
    score: float
    support: tuple[int, int]
    labels: tuple[str, str] = SEGMENT_LABELS

    def shifted(self, delta: float) -> "SegmentedTraceFit":
        """Return the fit translated by ``delta`` along the x-axis."""
        delta = float(delta)
        if not np.isfinite(delta) or delta == 0.0:
            return self
        (b1,) = self.breakpoints
        return replace(
            self,
            x_fit=np.asarray(self.x_fit, float) + delta,
            breakpoints=(b1 + delta,),
        )

    @property
    def has_breakpoints(self) -> bool:
        return len(self.breakpoints) == 1 and np.all(np.isfinite(self.breakpoints))


def _clean_trace(x, y, spread=None, x_min=None):
    x = np.asarray(x, float).reshape(-1)
    y = np.asarray(y, float).reshape(-1)
    m = np.isfinite(x) & np.isfinite(y)
    if spread is not None:
        spread = np.asarray(spread, float).reshape(-1)
        if spread.size != x.size:
            raise ValueError("spread must match x/y length")
        m &= np.isfinite(spread)
    if x_min is not None:
        m &= x >= float(x_min)
    x = x[m]
    y = y[m]
    if spread is not None:
        spread = spread[m]
    if x.size == 0:
        return x, y, spread

    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if spread is not None:
        spread = spread[order]

    uniq_x, first_idx, counts = np.unique(x, return_index=True, return_counts=True)
    if np.all(counts == 1):
        return uniq_x, y[first_idx], spread[first_idx] if spread is not None else None

    y_out = np.empty_like(uniq_x, dtype=float)
    spread_out = np.empty_like(uniq_x, dtype=float) if spread is not None else None
    for i, (start, count) in enumerate(zip(first_idx, counts)):
        stop = start + count
        y_out[i] = float(np.nanmean(y[start:stop]))
        if spread_out is not None:
            slice_spread = spread[start:stop]
            spread_out[i] = float(np.nanmean(slice_spread[np.isfinite(slice_spread)])) if np.any(np.isfinite(slice_spread)) else np.nan
    return uniq_x, y_out, spread_out


def _safe_weights(spread, size):
    if spread is None:
        return np.ones(size, dtype=float)
    finite_pos = np.isfinite(spread) & (spread > 0)
    fallback = float(np.nanmedian(spread[finite_pos])) if np.any(finite_pos) else 1.0
    safe = np.where(finite_pos, spread, fallback)
    return 1.0 / np.maximum(safe, 1e-12)


def _design_matrix(x, b1):
    return np.column_stack(
        [
            np.ones_like(x),
            x,
            np.clip(x - b1, 0.0, None),
        ]
    )


def _fit_weighted_line(x, y, weights):
    design = np.column_stack([np.ones_like(x), x])
    weighted_design = design * weights[:, None]
    weighted_y = y * weights
    coeffs, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
    return np.asarray(coeffs, float)


def fit_three_segment_linear(
    x,
    y,
    spread=None,
    *,
    x_min=None,
    inner_x_max=1.0,
    eval_points=300,
    min_points_per_segment=4,
):
    """Fit a continuous two-piece linear model.

    The default search is constrained so the inner segment is determined from the
    unshifted points up to ``rho <= 1.0`` and the breakpoint is picked from the
    outward region where the trace departs from that inner fit.
    """
    x, y, spread = _clean_trace(x, y, spread=spread, x_min=x_min)
    min_points_per_segment = max(1, int(min_points_per_segment))
    if x.size < 3:
        raise ValueError("Trace too sparse for 2-segment fit")

    min_points_per_segment = min(min_points_per_segment, max(1, x.size // 2))

    weights = _safe_weights(spread, x.size)

    inner_limit = None if inner_x_max is None else float(inner_x_max)
    if inner_limit is not None:
        inner_mask = x <= inner_limit
        outer_mask = x > inner_limit
        if np.sum(inner_mask) >= 2 and np.sum(outer_mask) >= 1:
            inner_coeffs = _fit_weighted_line(x[inner_mask], y[inner_mask], weights[inner_mask])
            inner_resid = y[inner_mask] - (inner_coeffs[0] + inner_coeffs[1] * x[inner_mask])
            resid_center = float(np.nanmedian(inner_resid))
            resid_scale = float(1.4826 * np.nanmedian(np.abs(inner_resid - resid_center)))
            if not np.isfinite(resid_scale) or resid_scale <= 0.0:
                resid_scale = float(np.nanstd(inner_resid))
            if not np.isfinite(resid_scale) or resid_scale <= 0.0:
                resid_scale = 0.0
            threshold = max(3.0 * resid_scale, 1e-12)
            outer_x = x[outer_mask]
            outer_resid = y[outer_mask] - (inner_coeffs[0] + inner_coeffs[1] * outer_x)
            deviation = np.flatnonzero(np.abs(outer_resid) > threshold)

            best_score = np.inf
            best = None

            candidate_breakpoints = []
            if deviation.size:
                j = int(deviation[0])
                local_indices = set()
                if j == 0:
                    local_indices.add(0)
                else:
                    local_indices.add(j)
                    local_indices.add(j + 1)
                    local_indices.add(max(1, j - 1))
                upper = min(outer_x.size - 1, j + max(1, min_points_per_segment))
                for k in range(max(1, j - 1), upper + 1):
                    local_indices.add(k)
                for k in sorted(local_indices):
                    if k <= 0 or k >= outer_x.size:
                        continue
                    candidate_breakpoints.append(float(0.5 * (outer_x[k - 1] + outer_x[k])))
            if not candidate_breakpoints:
                candidate_breakpoints = [inner_limit]

            for b1 in candidate_breakpoints:
                hinge = np.clip(x - float(b1), 0.0, None)
                weighted_hinge = hinge * weights
                denom = float(np.dot(weighted_hinge, weighted_hinge))
                if denom <= 0.0:
                    continue
                resid = y - (inner_coeffs[0] + inner_coeffs[1] * x)
                slope_delta = float(np.dot(weighted_hinge, resid * weights) / denom)
                coeffs = np.array([inner_coeffs[0], inner_coeffs[1], slope_delta], dtype=float)
                y_hat = inner_coeffs[0] + inner_coeffs[1] * x + slope_delta * hinge
                score = float(np.nanmean(((y - y_hat) * weights) ** 2))
                if score < best_score:
                    x_fit = np.linspace(float(x.min()), float(x.max()), int(eval_points))
                    y_fit = (
                        inner_coeffs[0]
                        + inner_coeffs[1] * x_fit
                        + slope_delta * np.clip(x_fit - float(b1), 0.0, None)
                    )
                    best = SegmentedTraceFit(
                        x_fit=x_fit,
                        y_fit=y_fit,
                        breakpoints=(float(b1),),
                        coefficients=coeffs,
                        score=score,
                        support=(int(np.sum(x <= float(b1))), int(np.sum(x > float(b1)))),
                    )
                    best_score = score

            if best is not None:
                return best

    best_score = np.inf
    best = None

    split_min = int(min_points_per_segment)
    split_max = x.size - int(min_points_per_segment)
    if split_max <= split_min:
        split_min = 1
        split_max = x.size - 1
        if split_max <= split_min:
            raise ValueError("Trace too sparse for constrained breakpoint search")

    for i in range(split_min, split_max + 1):
        b1 = 0.5 * (x[i - 1] + x[i])
        design = _design_matrix(x, b1)
        weighted_design = design * weights[:, None]
        weighted_y = y * weights
        coeffs, *_ = np.linalg.lstsq(weighted_design, weighted_y, rcond=None)
        y_hat = design @ coeffs
        resid = y - y_hat
        score = float(np.nanmean((resid * weights) ** 2))
        if score < best_score:
            x_fit = np.linspace(float(x.min()), float(x.max()), int(eval_points))
            y_fit = _design_matrix(x_fit, b1) @ coeffs
            best = SegmentedTraceFit(
                x_fit=x_fit,
                y_fit=y_fit,
                breakpoints=(float(b1),),
                coefficients=np.asarray(coeffs, float),
                score=score,
                support=(i, x.size - i),
            )
            best_score = score

    if best is None:
        raise ValueError("Could not determine segmented fit")
    return best
