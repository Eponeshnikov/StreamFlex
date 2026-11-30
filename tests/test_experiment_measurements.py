"""The measured-VNA library: name parsing, record grouping, path mapping.

Two measurement generations share one loader, and the difference between
them is exactly where the old code went wrong: a duplex scan stores S21
and S12 as two records at the *same* coordinate, so concatenating
``results`` turns N scanned points into 2N pseudo-positions whose second
half is the reverse link wearing the geometry of new receivers. These
tests pin the grouping, the direction split and the grid addressing that
lets a generated path walk over a scan.

Everything runs on synthetic JSON written to ``tmp_path`` — the real
scans are 2 GB and need not be present.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

_MODULE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "plugins",
    "CIR-Generator",
    "experiment_data.py",
)
_spec = importlib.util.spec_from_file_location("experiment_data", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
ed = importlib.util.module_from_spec(_spec)
# dataclasses resolves field types through sys.modules[cls.__module__], which
# is None for a module loaded by path and never registered.
sys.modules[_spec.name] = ed
_spec.loader.exec_module(ed)


def _record(direction, x, y, points, seed, timestamp=None):
    rng = np.random.default_rng(seed)
    record = {
        "parameter": f"{direction}AVG",
        "source_port": 1.0 if direction == "S21" else 2.0,
        "power_dBm": -10.0,
        "start_freq": 2e9,
        "stop_freq": 3e9,
        "bandwidth": 1e6,
        "points": float(points),
        "num_averages": 3.0,
        "x": float(x),
        "y": float(y),
        "re": rng.standard_normal(points).tolist(),
        "im": rng.standard_normal(points).tolist(),
    }
    if timestamp is not None:
        record["timestamp"] = timestamp
    return record


def _write_scan(path, duplex, cols=3, rows=2, points=8, noise=False):
    """A scan on a regular lattice, with or without the reverse direction."""
    records = []
    for row in range(rows):
        for col in range(cols):
            x, y = -1250.0 + 30.0 * col, -1180.0 + 30.0 * row
            seed = row * cols + col
            records.append(
                _record(
                    "S21",
                    x,
                    y,
                    points,
                    seed,
                    f"2026-07-14T11:42:{seed:02d}.000" if duplex else None,
                )
            )
            if duplex:
                records.append(
                    _record(
                        "S12",
                        x,
                        y,
                        points,
                        seed + 100,
                        f"2026-07-14T11:42:{seed:02d}.500",
                    )
                )
    payload = {"results": records}
    if noise:
        payload["noise_results"] = [
            {
                "parameter": f"{d}AVG",
                "points": float(points),
                "noise_power": [1e-6] * points,
                "re": [0.0] * points,
                "im": [0.0] * points,
            }
            for d in (("S21", "S12") if duplex else ("S21",))
        ]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


# ---------------------------------------------------------------------------
# Name parsing
# ---------------------------------------------------------------------------


def test_merged_name_carries_everything():
    info = ed.describe_measurement(
        "2.4GHz_nlos_pos2_s21s12_-10dBm_42x40_20260715.json"
    )
    assert info.parsed and info.duplex
    assert (info.band, info.scenario, info.position) == (
        "2.4GHz",
        "nlos",
        "pos2",
    )
    assert info.power_dbm == -10.0
    assert info.grid == (42, 40)
    assert info.date == "20260715"


def test_forward_only_name_is_not_duplex():
    info = ed.describe_measurement(
        "5.8GHz_los_pos1_s21_10dBm_42x40_20260116.json"
    )
    assert info.parsed and not info.duplex
    assert info.directions == ("S21",)
    assert info.power_dbm == 10.0


def test_instrument_names_still_parse():
    """Pre-merge names keep working — band comes from the parent folder."""
    info = ed.describe_measurement(
        "2.4_GHz/los_20260112_175128_положение_1.json"
    )
    assert info.parsed
    assert (info.band, info.scenario, info.position) == (
        "2.4GHz",
        "los",
        "pos1",
    )
    duplex = ed.describe_measurement("los_положение_1_2500_s21_s12.json")
    assert duplex.parsed and duplex.duplex
    sweep = ed.describe_measurement("los_-30_dbm.json")
    assert sweep.parsed and sweep.position == "pwrsweep"
    assert sweep.power_dbm == -30.0


def test_unknown_name_is_still_selectable():
    info = ed.describe_measurement("whatever.json")
    assert not info.parsed
    assert info.label == "whatever.json"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_duplex_scan_is_points_by_directions_not_twice_the_points(tmp_path):
    path = _write_scan(tmp_path / "duplex.json", duplex=True)
    scan = ed.load_measurement(str(path), use_cache=False)
    # 6 lattice points, not 12 records-as-positions.
    assert scan.num_points == 6
    assert scan.directions == ("S21", "S12")
    assert scan.cfr["S21"].shape == (6, 8)
    assert scan.duplex
    # The two directions are different measurements, not a copy.
    assert not np.allclose(scan.cfr["S21"], scan.cfr["S12"])


def test_forward_only_scan_has_one_direction(tmp_path):
    path = _write_scan(tmp_path / "legacy.json", duplex=False)
    scan = ed.load_measurement(str(path), use_cache=False)
    assert scan.num_points == 6
    assert scan.directions == ("S21",)
    assert not scan.duplex
    assert scan.duplex_interval() is None


def test_positioner_millimetres_become_metres(tmp_path):
    """A 30 mm step is 0.03 m — the scan's own unit reaches nothing else."""
    path = _write_scan(tmp_path / "duplex.json", duplex=True, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    assert scan.points[0].tolist() == [-1.25, -1.18]
    assert scan.points[1].tolist() == [-1.22, -1.18]
    span = scan.points.max(axis=0) - scan.points.min(axis=0)
    # A hand-sized patch, not a town.
    assert span.tolist() == pytest.approx([0.06, 0.03])


def test_measured_duplex_interval_and_snr(tmp_path):
    path = _write_scan(tmp_path / "duplex.json", duplex=True, noise=True)
    scan = ed.load_measurement(str(path), use_cache=False)
    assert scan.duplex_interval() == pytest.approx(0.5)
    snr = scan.snr_db("S21")
    assert snr is not None and snr.shape == (6,)
    assert scan.snr_db("S12") is not None
    # No noise trace -> no measured SNR to report.
    plain = ed.load_measurement(
        str(_write_scan(tmp_path / "plain.json", duplex=True)), use_cache=False
    )
    assert plain.snr_db("S21") is None


def test_incomplete_direction_is_refused(tmp_path):
    """A half-written duplex scan must fail loudly, not silently misalign."""
    path = tmp_path / "broken.json"
    source = _write_scan(tmp_path / "src.json", duplex=True)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["results"] = payload["results"][:-1]  # drop one S12
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="incomplete"):
        ed.load_measurement(str(path), use_cache=False)


def test_mixed_sweeps_are_refused(tmp_path):
    path = tmp_path / "mixed.json"
    source = _write_scan(tmp_path / "src2.json", duplex=False)
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["results"][2]["re"] = payload["results"][2]["re"][:4]
    payload["results"][2]["im"] = payload["results"][2]["im"][:4]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="frequency points"):
        ed.load_measurement(str(path), use_cache=False)


def test_mixed_frequency_ranges_and_duplicates_are_refused(tmp_path):
    path = _write_scan(tmp_path / "scan.json", duplex=False)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["results"][1]["stop_freq"] += 1e6
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="different frequency sweep"):
        ed.load_measurement(str(path), use_cache=False)
    payload["results"][1]["stop_freq"] -= 1e6
    payload["results"].append(payload["results"][0])
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate S21"):
        ed.load_measurement(str(path), use_cache=False)


# ---------------------------------------------------------------------------
# Grid inference and path mapping
# ---------------------------------------------------------------------------


def test_grid_is_inferred_from_the_scanned_coordinates(tmp_path):
    path = _write_scan(tmp_path / "duplex.json", duplex=True, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    assert scan.grid is not None
    assert scan.grid.shape == (3, 2)
    # The scan stores positioner millimetres; everything downstream is
    # metres, so the loader is where the two meet.
    assert scan.grid.step == (0.03, 0.03)
    assert scan.grid.origin == (-1.25, -1.18)
    assert scan.grid.complete


def test_path_maps_by_grid_index_regardless_of_units(tmp_path):
    """Scene metres and positioner millimetres never have to agree."""
    path = _write_scan(tmp_path / "duplex.json", duplex=True, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    cells = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]
    indices, mode = ed.path_to_record_indices(
        scan,
        # Deliberately meaningless coordinates: only the indices are used.
        [[0.0, 0.0, 1.5]] * len(cells),
        grid_indices=cells,
        grid_shape=(3, 2),
    )
    assert mode == "grid index"
    assert indices.tolist() == [0, 1, 2, 5, 4, 3]
    walked = scan.points[indices]
    assert walked[0].tolist() == [-1.25, -1.18]
    assert walked[-1].tolist() == [-1.25, -1.15]


def test_a_revisiting_path_repeats_the_measurement(tmp_path):
    path = _write_scan(tmp_path / "duplex.json", duplex=True, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    cells = [(0, 0), (1, 0), (0, 0), (1, 0)]
    indices, _ = ed.path_to_record_indices(
        scan, [[0.0, 0.0, 0.0]] * 4, grid_indices=cells, grid_shape=(3, 2)
    )
    assert indices.tolist() == [0, 1, 0, 1]


def test_mismatched_grid_falls_back_to_nearest_coordinate(tmp_path):
    path = _write_scan(tmp_path / "duplex.json", duplex=True, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    indices, mode = ed.path_to_record_indices(
        scan,
        [[-1.249, -1.179, 1.0], [-1.191, -1.151, 1.0]],
        grid_indices=[(0, 0), (1, 1)],
        grid_shape=(9, 9),  # not this scan's lattice
    )
    assert mode == "nearest coordinate"
    assert indices.tolist() == [0, 5]


def test_path_without_grid_metadata_uses_coordinates(tmp_path):
    path = _write_scan(tmp_path / "legacy.json", duplex=False, cols=3, rows=2)
    scan = ed.load_measurement(str(path), use_cache=False)
    indices, mode = ed.path_to_record_indices(
        scan, [[-1.22, -1.18, 0.0]], grid_indices=None, grid_shape=None
    )
    assert mode == "nearest coordinate"
    assert indices.tolist() == [1]


def test_selection_paths_resolve_against_the_archives():
    """Old snapshots hold paths relative to the pre-merge folders."""
    for root in ed.EXPERIMENT_ROOTS:
        assert os.path.isabs(root)
    assert ed.experiment_root().endswith(
        os.path.join("output_data", "experiment_ir")
    )
    # An unknown relative path still resolves (to the merged root), so the
    # caller gets a FileNotFoundError naming a real location.
    assert ed.resolve_path("nope.json").startswith(ed.experiment_root())


def test_root_override_wins_and_still_finds_the_archives(tmp_path, monkeypatch):
    monkeypatch.setenv(ed.ROOT_ENV_VAR, str(tmp_path))
    _write_scan(tmp_path / "2.4GHz_los_pos1_s21_-10dBm_3x2_20260112.json", False)
    assert ed.experiment_root() == str(tmp_path)
    assert ed.list_measurements() == [
        "2.4GHz_los_pos1_s21_-10dBm_3x2_20260112.json"
    ]
    assert ed.experiment_roots()[1:] == ed.EXPERIMENT_ROOTS


def test_catalog_keeps_legacy_ids_after_a_move():
    """A moved scan keeps the id older runs and cache keys were written with."""
    if not os.path.isfile(ed.CATALOG_FILE):
        pytest.skip("catalog not built in this checkout")
    ids = ed.list_measurements()
    legacy = [
        "2.4GHz_los_pos1_s21_-10dBm_42x40_20260112.json",
        "2.4GHz_nlos_pos2_s21s12_-10dBm_42x40_20260715.json",
        "2.4GHz_los_pwrsweep_s21s12_-30dBm_3x3_20260715.json",
    ]
    for name in legacy:
        assert name in ids
        resolved = ed.resolve_path(name)
        assert os.path.isfile(resolved)
        # The physical home is the categorised library; the old flat path is
        # only a compatibility symlink.
        assert os.path.join("datasets", "indoor") in resolved
    assert not [i for i in ids if i.endswith("catalog.json")]
    assert not [i for i in ids if "wiworld" in i or "niigata" in i]
