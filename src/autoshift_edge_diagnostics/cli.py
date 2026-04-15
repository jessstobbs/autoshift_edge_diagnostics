#!/usr/bin/env python3
"""CLI entry points for the standalone autoshift package."""

import argparse
import csv
from pathlib import Path

VALID_PIN_DIAGS = {"VTA", "ECE", "LIN", "IDA"}
FULLSHOT_OUTPUT_FORMATS = {"png", "csv"}


def parse_trange(args):
    if args.trange:
        a, b = args.trange.split(",")
        return float(a), float(b)
    if args.tmin is not None and args.tmax is not None:
        return args.tmin, args.tmax
    raise ValueError("Specify --trange or both --tmin and --tmax.")


def parse_pins(raw_pins, parser):
    pins = {}
    for diag_raw, value_raw in raw_pins:
        diag = str(diag_raw).upper()
        if diag not in VALID_PIN_DIAGS:
            parser.error(f"--pin diagnostic must be one of {', '.join(sorted(VALID_PIN_DIAGS))}.")
        try:
            pins[diag] = float(value_raw)
        except ValueError:
            parser.error(f"--pin value must be numeric: {value_raw!r}")
    return pins


def parse_output_request(raw_output, parser, *, fullshot):
    if raw_output is None:
        return None, None

    output_items = list(raw_output)
    if fullshot:
        invalid = [item for item in output_items if item not in FULLSHOT_OUTPUT_FORMATS]
        if invalid:
            parser.error("--fullshot only supports `--output png`, `--output csv`, or both.")
        return output_items, None

    if len(output_items) != 1:
        parser.error("Without --fullshot, --output expects a single image path.")
    output_value = output_items[0]
    if output_value in FULLSHOT_OUTPUT_FORMATS:
        parser.error("`--output png/csv` is only valid together with --fullshot.")
    return None, Path(output_value)


def _parse_time_range_block(raw_block, *, option_name, parser):
    block = str(raw_block).strip().replace("–", "-").replace("—", "-")
    if not block:
        return None

    if "," in block:
        parts = [part.strip() for part in block.split(",")]
    elif "-" in block:
        parts = [part.strip() for part in block.split("-")]
    else:
        parser.error(f"{option_name} entries must be 'tmin,tmax' or 'tmin-tmax': {raw_block!r}")

    if len(parts) != 2:
        parser.error(f"{option_name} entry must contain exactly one range pair: {raw_block!r}")

    try:
        tmin = float(parts[0])
        tmax = float(parts[1])
    except ValueError:
        parser.error(f"{option_name} entry must be numeric: {raw_block!r}")

    if tmax <= tmin:
        parser.error(f"{option_name} entry must have tmax > tmin: {raw_block!r}")
    return float(tmin), float(tmax)


def parse_selected_ranges_text(raw_text, parser, *, option_name):
    if raw_text is None:
        return []

    ranges = []
    for block in str(raw_text).split(";"):
        parsed = _parse_time_range_block(block, option_name=option_name, parser=parser)
        if parsed is not None:
            ranges.append(parsed)
    if not ranges:
        parser.error(f"{option_name} did not contain any valid time ranges.")
    return ranges


def load_selected_ranges_file(path, parser):
    path = Path(path)
    if not path.is_file():
        parser.error(f"--good-ranges-file not found: {path}")

    filtered_lines = []
    try:
        with path.open("r", newline="") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                filtered_lines.append(line)
    except OSError as exc:
        parser.error(f"Failed to read --good-ranges-file {path}: {exc}")

    if not filtered_lines:
        parser.error(f"--good-ranges-file is empty: {path}")

    header_line = filtered_lines[0]
    delimiter = "	" if ("	" in header_line and "," not in header_line) else ","
    reader = csv.DictReader(filtered_lines, delimiter=delimiter)
    fieldnames = {str(name).strip().lower() for name in (reader.fieldnames or []) if name}
    if "shot" not in fieldnames:
        parser.error("--good-ranges-file must contain a 'shot' column.")
    has_pair_columns = {"tmin", "tmax"}.issubset(fieldnames)
    range_column = next((name for name in ["good_ranges", "ranges", "trange"] if name in fieldnames), None)
    if not has_pair_columns and range_column is None:
        parser.error("--good-ranges-file must contain either 'tmin'/'tmax' columns or a 'good_ranges' column.")

    ranges_by_shot = {}
    for row in reader:
        normalized = {str(key).strip().lower(): value for key, value in row.items() if key is not None}
        shot_raw = (normalized.get("shot") or "").strip()
        if not shot_raw:
            continue
        try:
            shot = int(shot_raw)
        except ValueError:
            parser.error(f"--good-ranges-file has non-integer shot value: {shot_raw!r}")

        entries = ranges_by_shot.setdefault(shot, [])
        if has_pair_columns:
            parsed = _parse_time_range_block(
                f"{normalized.get('tmin', '')},{normalized.get('tmax', '')}",
                option_name="--good-ranges-file",
                parser=parser,
            )
            if parsed is not None:
                entries.append(parsed)
            continue

        for parsed in parse_selected_ranges_text(
            normalized.get(range_column, ""),
            parser,
            option_name="--good-ranges-file",
        ):
            entries.append(parsed)

    if not ranges_by_shot:
        parser.error(f"--good-ranges-file did not contain any usable time ranges: {path}")
    return ranges_by_shot


def resolve_selected_ranges(args, parser, *, shot):
    selected_ranges = []
    if args.good_ranges:
        selected_ranges.extend(
            parse_selected_ranges_text(args.good_ranges, parser, option_name="--good-ranges")
        )
    if args.good_ranges_file:
        ranges_by_shot = load_selected_ranges_file(args.good_ranges_file, parser)
        if shot not in ranges_by_shot:
            parser.error(
                f"--good-ranges-file {args.good_ranges_file} does not contain shot {int(shot)}."
            )
        selected_ranges.extend(ranges_by_shot[shot])
    return selected_ranges


def build_parser():
    p = argparse.ArgumentParser(description="Autoshift edge diagnostics viewer")
    p.add_argument("--shot", type=int, required=True, help="ASDEX Upgrade shot number")
    p.add_argument("--trange", type=str, help="Time range as 'tmin,tmax' (s)")
    p.add_argument("--tmin", type=float, help="Start time (s)")
    p.add_argument("--tmax", type=float, help="End time (s)")
    p.add_argument(
        "--mean",
        nargs="?",
        const=True,
        default=False,
        type=float,
        metavar="WINDOW",
        help="Enable mean-mode summary shading with p10-p90 band; optionally pass a time window in seconds, e.g. --mean 0.05."
        " Without a value, the summary spans the full plotted duration.",
    )
    p.add_argument("--mean-scatter", action="store_true", help="Reserved for LIN scatter fading")
    p.add_argument(
        "--fit",
        action="store_true",
        help="Enable 2-segment linear overlays, breakpoint markers, and segmented-regression autoshift logic for VTA/ECE."
        " In --mm mode, the resulting offsets are still applied as physical R shifts.",
    )
    p.add_argument("--lines", nargs=2, type=float, metavar=("WINDOW", "OVERLAP"), help="Plot averaged profiles in time windows (s), e.g. --lines 0.05 0.02")
    p.add_argument("--vttop", action="store_true", help="Use only VTA channels with Z_edge >= 0 (top half)")
    p.add_argument("--vtbot", action="store_true", help="Use only VTA channels with Z_edge <= 0 (bottom half)")
    p.add_argument(
        "--autoshift",
        action="store_true",
        help="Auto-compute diagnostic shifts from summary traces. Combine with --fit to drive VTA/ECE autoshift from segmented fits; works with --mm.",
    )
    p.add_argument(
        "--pin",
        action="append",
        nargs=2,
        default=[],
        metavar=("DIAG", "VALUE"),
        help="Pin a diagnostic to a fixed shift value while still allowing the others to shift relative to it. Repeat to pin multiple diagnostics, e.g. --pin VTA 0 --pin ECE 3.",
    )
    p.add_argument("--te", type=float, default=0.1, help="Target Te value in keV for the VTA crossing used by autoshift and the reference line.")
    p.add_argument("--colormap", action="store_true", help="Render gradient and curvature derivative panels as rho-time heatmaps with a shared colormap.")
    p.add_argument("--debug-shifts", action="store_true", help="Print detailed intermediate logic for autoshift calculations")
    p.add_argument(
        "--cutrms",
        type=float,
        default=0.2,
        help="Relative RMS mismatch cutoff for LIN/ECE autoshift fits versus VTA. Diagnostics with worse pairwise matches are greyed/discarded. Use 0 to disable the gate.",
    )
    p.add_argument("--ds", type=float, help="Time-bin width in seconds for binning time-resolved diagnostics before plotting")
    p.add_argument("--noelms", action="store_true", help="Exclude time slices overlapping ELMs using the ELM shotfile.")
    p.add_argument(
        "--mm",
        action="store_true",
        help="Use true radial R shifts in mm before rho mapping. Supported diagnostics: VTA, ECE, and LIN. Compatible with --autoshift; the viewer converts auto-shifts into physical R offsets.",
    )
    p.add_argument(
        "--fullshot",
        nargs="*",
        default=None,
        type=float,
        metavar=("WINDOW", "OVERLAP"),
        help="Run autoshift over the full loaded shot duration in fixed windows and plot shift versus time. Optionally pass window and overlap in seconds, e.g. --fullshot 0.2 0.05.",
    )
    p.add_argument(
        "--output",
        nargs="+",
        default=None,
        metavar="OUTPUT",
        help="With --fullshot: use `--output png`, `--output csv`, or `--output png csv`. Without --fullshot: pass a single image path, e.g. `--output out/viewer.png`.",
    )
    p.add_argument(
        "--good-ranges",
        type=str,
        help="Restrict --fullshot to explicit good-data ranges, formatted like '2.0,2.4;3.1,3.8'. Windows are generated only inside these intervals.",
    )
    p.add_argument(
        "--good-ranges-file",
        type=str,
        help="Shot-keyed CSV/TSV with either columns 'shot,tmin,tmax' (one row per range) or 'shot,good_ranges' where good_ranges uses 'tmin,tmax;tmin,tmax'.",
    )
    p.add_argument("--noplot", action="store_true", help="Do not show plots. Save outputs when requested and exit.")
    p.add_argument("--print", dest="print_shifts", action="store_true", help="Print computed shifts to stdout.")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)

    if isinstance(args.mean, float) and args.mean <= 0:
        p.error("--mean WINDOW must be positive.")
    if args.cutrms < 0:
        p.error("--cutrms must be non-negative. Use 0 to disable.")
    if args.fullshot == []:
        args.fullshot = [0.2]
    if args.fullshot is not None:
        if len(args.fullshot) > 2:
            p.error("--fullshot accepts at most WINDOW and optional OVERLAP.")
        if args.fullshot[0] <= 0:
            p.error("--fullshot WINDOW must be positive.")
        if len(args.fullshot) == 2:
            if args.fullshot[1] < 0:
                p.error("--fullshot OVERLAP must be non-negative.")
            if args.fullshot[1] >= args.fullshot[0]:
                p.error("--fullshot OVERLAP must be smaller than WINDOW.")
    if args.fullshot is not None and (args.trange or args.tmin is not None or args.tmax is not None):
        p.error("--fullshot cannot be combined with --trange, --tmin, or --tmax.")
    if (args.good_ranges or args.good_ranges_file) and args.fullshot is None:
        p.error("--good-ranges and --good-ranges-file require --fullshot.")
    pinned_shifts = parse_pins(args.pin, p)
    output_formats, output_path = parse_output_request(args.output, p, fullshot=args.fullshot is not None)

    from .viewer import (
        DualProfileViewer,
        plot_fullshot_autoshift_series,
        print_fullshot_autoshift_series_report,
        print_viewer_shift_report,
    )

    if args.vttop and args.vtbot:
        p.error("Use only one of --vttop or --vtbot (not both).")

    vta_region = None
    if args.vttop:
        vta_region = "top"
    elif args.vtbot:
        vta_region = "bot"

    shot = args.shot
    if args.fullshot is None:
        tmin, tmax = parse_trange(args)
    else:
        tmin, tmax = None, None
    data = None
    raw_eq = None
    missing_diags = None

    if args.mm or args.fullshot is not None:
        from .equilibrium import load_raw_equilibrium

        try:
            raw_eq = load_raw_equilibrium(shot, "OFFSETS_VIEWER")
        except Exception:
            raw_eq = None

    if args.fullshot is not None:
        fullshot_window = float(args.fullshot[0])
        fullshot_overlap = float(args.fullshot[1]) if len(args.fullshot) > 1 else 0.0
        selected_ranges = resolve_selected_ranges(args, p, shot=shot)
        series = plot_fullshot_autoshift_series(
            shot,
            window=fullshot_window,
            overlap=fullshot_overlap,
            use_mean=args.mean,
            mean_scatter=args.mean_scatter,
            lines_window=args.lines[0] if args.lines else None,
            lines_overlap=args.lines[1] if args.lines else None,
            vta_region=vta_region,
            autoshift=True,
            debug_shifts=args.debug_shifts,
            ds=args.ds,
            noelms=args.noelms,
            use_mm=args.mm,
            fit=args.fit,
            vta_te_target=args.te,
            cutrms=args.cutrms,
            pinned_shifts=pinned_shifts,
            data=data,
            raw_eq=raw_eq,
            missing_diags=missing_diags,
            selected_ranges=selected_ranges,
            output_formats=output_formats,
            show=not args.noplot,
        )
        if args.print_shifts:
            print_fullshot_autoshift_series_report(series, shot=shot)
        return 0

    viewer = DualProfileViewer(
        shot,
        tmin,
        tmax,
        use_mean=args.mean,
        mean_scatter=args.mean_scatter,
        lines_window=args.lines[0] if args.lines else None,
        lines_overlap=args.lines[1] if args.lines else None,
        vta_region=vta_region,
        autoshift=args.autoshift,
        debug_shifts=args.debug_shifts,
        ds=args.ds,
        noelms=args.noelms,
        use_mm=args.mm,
        cutrms=args.cutrms,
        fit=args.fit,
        use_colormap=args.colormap,
        vta_te_target=args.te,
        pinned_shifts=pinned_shifts,
        data=data,
        raw_eq=raw_eq,
        missing_diags=missing_diags,
        output_path=output_path,
        show=(not args.noplot) and output_path is None,
    )
    if args.print_shifts:
        print_viewer_shift_report(viewer)
    return 0
