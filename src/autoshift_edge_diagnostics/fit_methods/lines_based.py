#!/usr/bin/env python3
"""Lines-based VTA autoshift logic."""

from __future__ import annotations

from .. import profile_fusion as pf


def compute_vta_lines_autoshift(vta, lines_window, lines_overlap, *, debug=False,
                                target_y=0.1, rho_window=(0.94, 1.02),
                                drho=0.0025, min_count=3, smooth_sigma=1.0,
                                s_scale=0.6, eval_points=300):
    """Build a lines-style representative Te trace and infer the VTA shift from its segmented fit crossing."""
    x_line, y_line = pf.build_summary_trace_from_lines(
        vta["rhop_t"],
        vta["Te"] / 1000.0,
        vta["time"],
        lines_window,
        lines_overlap,
        drho=drho,
        min_count=min_count,
        smooth_sigma=smooth_sigma,
    )
    x_fit, y_fit, fit = pf.fit_summary_trace(
        x_line,
        y_line,
        None,
        s_scale=s_scale,
        eval_points=eval_points,
        return_meta=True,
    )
    if len(x_fit) < 4:
        raise ValueError("Lines-based VTA fit too sparse for autoshift")
    rho_cross = pf.find_rho_at_target_from_summary_trace(
        x_fit,
        y_fit,
        target_y=target_y,
        debug=debug,
        label="VTA-Te-lines",
        use_fit=False,
    )
    shift = 1.0 - rho_cross
    if debug:
        print(
            f"[SHIFT-DEBUG] lines VTA-Te: trace_points={len(x_line)}, "
            f"fit_points={len(x_fit)}, rho_range=({x_line.min():.5f}, {x_line.max():.5f}), "
            f"breakpoints={fit.breakpoints if fit is not None else ()}"
        )
    return shift, rho_cross, x_line, y_line, x_fit, y_fit
