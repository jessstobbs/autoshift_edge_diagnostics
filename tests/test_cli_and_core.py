from __future__ import annotations

import numpy as np

import autoshift_edge_diagnostics.cli as cli_mod
import autoshift_edge_diagnostics.sources as sources_mod
import autoshift_edge_diagnostics.viewer as viewer_mod
from autoshift_edge_diagnostics.cli import build_parser


def test_parser_exposes_live_flags_and_no_npz_option():
    parser = build_parser()

    assert "--npz" not in parser._option_string_actions
    args = parser.parse_args(["--shot", "12345", "--trange", "0.0,1.0", "--autoshift", "--mm"])
    assert args.shot == 12345
    assert args.autoshift is True
    assert args.mm is True


def test_compute_fullshot_autoshift_series_windows_data_without_boundary_overlap(monkeypatch):
    data = {
        "VTA": {
            "time": np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.50]),
            "rhop_t": np.tile(np.array([[0.98, 1.00, 1.02]]), (6, 1)),
            "Te": np.tile(np.array([[300.0, 200.0, 100.0]]), (6, 1)),
            "ne": np.tile(np.array([[1.0, 2.0, 3.0]]), (6, 1)),
        },
    }
    seen_windows = []

    class FakeViewer:
        def __init__(self, shot, tmin, tmax, **kwargs):
            seen_windows.append((tmin, tmax, kwargs["data"]["VTA"]["time"].copy()))
            self.available_diags = {"VTA", "ECE", "LIN"}
            self.shifts = {"VTA": tmin, "ECE": tmax, "LIN": tmax - tmin, "IDA": np.nan}

    monkeypatch.setattr(viewer_mod, "DualProfileViewer", FakeViewer)

    series = viewer_mod.compute_fullshot_autoshift_series(12345, window=0.2, data=data)

    assert np.allclose(series["time"], [0.1, 0.3, 0.45])
    assert np.allclose(series["shifts"]["VTA"], [0.0, 0.2, 0.4])
    assert np.allclose(series["shifts"]["ECE"], [0.2, 0.4, 0.5])
    assert len(seen_windows) == 3
    assert np.allclose(seen_windows[0][2], [0.0, 0.1])
    assert np.allclose(seen_windows[1][2], [0.2, 0.3])
    assert np.allclose(seen_windows[2][2], [0.4, 0.5])


def test_apply_elm_filter_to_viewer_data_drops_masked_time_slices(monkeypatch):
    data = {
        "VTA": {
            "time": np.array([0.0, 0.1, 0.2]),
            "rhop_t": np.array([[0.98, 1.0], [0.99, 1.01], [1.0, 1.02]]),
            "Te": np.array([[300.0, 200.0], [250.0, 180.0], [200.0, 150.0]]),
            "R2": np.array([[1.0, 1.1], [1.0, 1.1], [1.0, 1.1]]),
        },
    }

    def fake_apply_elm_mask(time_vec, base_mask, noelms, shot=None):
        assert noelms is True
        assert shot == 12345
        return np.array([True, False, True])

    monkeypatch.setattr(sources_mod, "apply_elm_mask", fake_apply_elm_mask)

    filtered = sources_mod.apply_elm_filter_to_viewer_data(data, 12345, True)

    assert np.allclose(filtered["VTA"]["time"], [0.0, 0.2])
    assert filtered["VTA"]["Te"].shape == (2, 2)
    assert filtered["VTA"]["R2"].shape == (2, 2)


def test_lin_ida_inp_shift_failed_lookup_is_cached(monkeypatch):
    calls = {"count": 0}

    def fake_extract(shot, diag, *, user="augd", edition=None):
        calls["count"] += 1
        raise RuntimeError(f"missing {diag}")

    viewer_mod._load_lin_ida_inp_shift_cached.cache_clear()
    monkeypatch.setattr(viewer_mod, "_extract_coord_shift_from_inp", fake_extract)

    first = viewer_mod._load_lin_ida_inp_shift_cached(12345, "augd", None, None)
    second = viewer_mod._load_lin_ida_inp_shift_cached(12345, "augd", None, None)

    assert np.isnan(first)
    assert np.isnan(second)
    assert calls["count"] == 1


def test_cli_preloads_raw_eq_for_live_fullshot(monkeypatch):
    calls = {}

    def fake_load_raw_equilibrium(shot, diag, eq_diags=("EQI", "EQH"), exp="AUGD", ed=0):
        calls["raw_eq_request"] = (shot, diag)
        return {"diag": "EQI", "time": np.array([0.0]), "Rmesh": np.array([1.0]), "Zmesh": np.array([0.0]), "pfm": np.zeros((1, 1, 1)), "psi0": np.array([0.0]), "psix": np.array([1.0])}

    def fake_plot_fullshot_autoshift_series(shot, **kwargs):
        calls["series_request"] = (shot, kwargs)
        return {"time": np.array([0.0]), "shifts": {"VTA": np.array([0.0])}}

    monkeypatch.setattr("autoshift_edge_diagnostics.equilibrium.load_raw_equilibrium", fake_load_raw_equilibrium)
    monkeypatch.setattr("autoshift_edge_diagnostics.viewer.plot_fullshot_autoshift_series", fake_plot_fullshot_autoshift_series)

    rc = cli_mod.main(["--shot", "12345", "--fullshot", "0.2", "0.05", "--noplot"])

    assert rc == 0
    assert calls["raw_eq_request"] == (12345, "OFFSETS_VIEWER")
    assert calls["series_request"][0] == 12345
    assert calls["series_request"][1]["raw_eq"]["diag"] == "EQI"
