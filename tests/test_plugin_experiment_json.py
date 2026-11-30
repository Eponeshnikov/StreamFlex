"""CIR-Generator on measured VNA scans (the Experimental JSON model).

The duplex scans measure both directions, so side 1 is a real Bob→Alice
measurement rather than a second noisy look at side 0 — and its endpoints
swap. The older S21-only scans have no reverse link at all and must keep
working through the simulated one. Both live in the same folder and are
told apart by their name, which is what these runs exercise end to end.

Synthetic scans in ``tmp_path`` stand in for the 2 GB library; the plugin
is pointed at them through ``STREAMFLEX_EXPERIMENT_ROOT``.
"""

import json

import numpy as np
import polars as pl
import pytest
from testlib import (
    CIR,
    FULL_CHAIN,
    assert_clean,
    chan_ws,
    cir_experiment_ws,
    merge,
    run_app,
    saver_ws,
    shared_data,
    small_chain_ws,
    to_complex,
)

from utils import cir_party

COLS, ROWS, FREQ_POINTS = 4, 3, 16
NUM_POINTS = COLS * ROWS


def _scan(path, duplex, power=-10.0):
    """A scan on a 4x3 lattice; duplex ones carry S12 and a noise floor."""
    records = []
    for row in range(ROWS):
        for col in range(COLS):
            x, y = -1250.0 + 30.0 * col, -1180.0 + 30.0 * row
            for direction in ("S21", "S12") if duplex else ("S21",):
                rng = np.random.default_rng(
                    (row * COLS + col) + (1000 if direction == "S12" else 0)
                )
                record = {
                    "parameter": f"{direction}AVG",
                    "source_port": 2.0 if direction == "S12" else 1.0,
                    "power_dBm": power,
                    "start_freq": 2e9,
                    "stop_freq": 3e9,
                    "points": float(FREQ_POINTS),
                    "bandwidth": 1e6,
                    "num_averages": 3.0,
                    "x": x,
                    "y": y,
                    "re": rng.standard_normal(FREQ_POINTS).tolist(),
                    "im": rng.standard_normal(FREQ_POINTS).tolist(),
                }
                if duplex:
                    record["timestamp"] = (
                        f"2026-07-14T11:42:{row * COLS + col:02d}."
                        f"{'500' if direction == 'S12' else '000'}"
                    )
                records.append(record)
    payload = {"results": records}
    if duplex:
        payload["noise_results"] = [
            {
                "parameter": f"{d}AVG",
                "points": float(FREQ_POINTS),
                "noise_power": [1e-4] * FREQ_POINTS,
            }
            for d in ("S21", "S12")
        ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path.name


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A two-file measurement library: one duplex scan, one S21-only."""
    monkeypatch.setenv("STREAMFLEX_EXPERIMENT_ROOT", str(tmp_path))
    duplex = _scan(
        tmp_path / f"2.4GHz_los_pos1_s21s12_-10dBm_{COLS}x{ROWS}_20260714.json",
        duplex=True,
    )
    legacy = _scan(
        tmp_path / f"5.8GHz_los_pos1_s21_10dBm_{COLS}x{ROWS}_20260116.json",
        duplex=False,
        power=10.0,
    )
    return {"duplex": duplex, "legacy": legacy}


def _run(states):
    at = run_app(["cir"], states)
    assert_clean(at)
    entries = shared_data(at)["cir_generator"]
    assert entries, "no CIR entries were produced"
    return entries


def _taps(entry):
    return to_complex(entry["results"]["additional"]["taps_analysis"])


def _params(entry):
    return entry["config_info"]["parameters"]


def _grid_path(tmp_path, cells, dt=0.5):
    """A Position Selector export walking the scan by (col, row).

    Coordinates are deliberately wrong (scene metres, nowhere near the
    positioner's patch) so that a run that still lands on the right
    records proves the mapping went by grid index.
    """
    payload = {
        "scene_name": "box",
        "tx_positions": [[0.0, 0.0, 1.0]],
        "rx_positions": [
            [100.0 + 5.0 * i, 200.0, 1.5] for i in range(len(cells))
        ],
        "trajectory": {
            "segments": [
                {
                    "rx_start_index": 0,
                    "n_points": len(cells),
                    "dt": dt,
                    "v_min": 0.5,
                    "v_max": 1.5,
                    "mode": "Grid",
                    "seed": 0,
                    "tx_index": 0,
                    "grid": {
                        "shape": [COLS, ROWS],
                        "origin": [-1.25, -1.18],
                        "step": [0.03, 0.03],
                        "order": "Serpentine",
                        "indices": [[int(c), int(r)] for c, r in cells],
                    },
                }
            ]
        },
    }
    path = tmp_path / "walk_positions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    # The picker's choice is a stored widget state, as a snapshot keeps it.
    return {
        CIR: {
            "config_0_pos_json": {"folder": str(tmp_path), "path": str(path)},
        }
    }


def test_duplex_scan_gives_points_by_sides(library):
    """1 record per point per direction — not 2 records worth of positions."""
    entries = _run(cir_experiment_ws(files=[library["duplex"]]))
    taps = _taps(entries[0])
    assert taps.shape[0] == 2  # Alice / Bob
    assert taps.shape[1] == NUM_POINTS
    assert taps.shape[-1] == FREQ_POINTS
    # Real S12, so the two sides are different channels, not one channel
    # plus independent noise on an identical mean.
    assert not np.allclose(taps[0], taps[1])


def test_measured_reverse_swaps_the_endpoints(library):
    entries = _run(cir_experiment_ws(files=[library["duplex"]]))
    scene = np.asarray(entries[0]["results"]["scene_metadata"])
    assert scene.shape[:2] == (2, NUM_POINTS)
    forward = scene[0, 0, 0, 0, 0]
    reverse = scene[1, 0, 0, 0, 0]
    assert forward[:3].tolist() == [0.0, 0.0, 1.0]  # fixed TX
    assert reverse[3:6].tolist() == [0.0, 0.0, 1.0]  # ...receives instead
    # The scan's positioner millimetres reach the geometry carrier as
    # metres, so the TX knobs and the scanned RX describe one scene.
    assert forward[3:5].tolist() == [-1.25, -1.18]
    assert forward[3:6].tolist() == reverse[:3].tolist()
    assert forward[6] == reverse[6] == -10.0


def test_forward_only_scan_simulates_the_reverse_link(library):
    """5.8 GHz was never measured both ways; side 1 is noise on side 0."""
    entries = _run(
        cir_experiment_ws(files=[library["legacy"]], snr_db=20.0)
    )
    taps = _taps(entries[0])
    assert taps.shape[:2] == (2, NUM_POINTS)
    assert not np.allclose(taps[0], taps[1])  # independent noise
    scene = np.asarray(entries[0]["results"]["scene_metadata"])
    # Simulated reverse: both sides observe the same forward geometry.
    assert np.allclose(scene[0], scene[1])


def test_measured_s12_is_refused_when_the_scan_has_none(library):
    at = run_app(
        ["cir"],
        cir_experiment_ws(files=[library["legacy"]], reverse="Measured S12"),
    )
    assert not at.exception
    # The combo is skipped with the reason, not crashed through.
    reasons = " ".join(w.value for w in at.warning)
    assert "has no measured S12" in reasons
    assert "duplex scan" in reasons


def test_reverse_only_matches_recorded_s12(library):
    both = _run(cir_experiment_ws(
        files=[library["duplex"]], noise="None (clean measurement)",
    ))[0]
    reverse = _run(cir_experiment_ws(
        files=[library["duplex"]], reverse="Measured S12 only",
        noise="None (clean measurement)",
    ))[0]
    np.testing.assert_array_equal(_taps(both)[1:], _taps(reverse))
    np.testing.assert_array_equal(
        both["results"]["scene_metadata"][1:], reverse["results"]["scene_metadata"]
    )
    assert _params(reverse)["link_id"] == "S12"
    assert _params(reverse)["ground_truth_available"] is False


def test_clean_mode_leaves_the_measurement_alone(library):
    """Same scan, no injected noise: the two sides are the two directions."""
    entries = _run(
        cir_experiment_ws(
            files=[library["duplex"]], noise="None (clean measurement)"
        )
    )
    a = _run(
        cir_experiment_ws(
            files=[library["duplex"]],
            noise="None (clean measurement)",
            noise_seed=7,
        )
    )
    # No RNG in play, so the seed cannot change the result.
    assert np.allclose(_taps(entries[0]), _taps(a[0]))


def test_measured_noise_floor_is_used_when_present(library):
    """The scan's own noise trace replaces the SNR knob."""
    floor = _run(
        cir_experiment_ws(
            files=[library["duplex"]], noise="Measured noise floor"
        )
    )
    clean = _run(
        cir_experiment_ws(
            files=[library["duplex"]], noise="None (clean measurement)"
        )
    )
    assert not np.allclose(_taps(floor[0]), _taps(clean[0]))


def test_each_selected_scan_becomes_its_own_combo(library):
    entries = _run(
        cir_experiment_ws(files=[library["duplex"], library["legacy"]])
    )
    assert len(entries) == 2
    sources = [
        e["config_info"]["parameters"]["measurement_files"] for e in entries
    ]
    assert sorted(s[0] for s in sources) == sorted(library.values())


def test_path_mode_renders_the_grid_the_path_must_match(library):
    """The scan's lattice is the one thing a grid path has to agree on."""
    at = run_app(
        ["cir"],
        cir_experiment_ws(files=[library["duplex"]], positions="JSON File"),
    )
    assert_clean(at)
    captions = " ".join(str(c.value) for c in at.caption)
    assert f"{COLS} columns × {ROWS} rows" in captions
    # No file uploaded yet: the run falls back to the whole scan and says so.
    notes = " ".join(w.value for w in at.warning)
    assert "no RX positions were supplied" in notes


def test_duplex_scan_is_two_sided_without_asking(library):
    """The file measured both directions, so the run carries both.

    The "Emit both sides" checkbox used to gate this, which meant a
    duplex scan selected with "Reverse link = Auto" silently produced the
    forward link alone — S12 measured, loaded, and thrown away.
    """
    entries = _run(
        cir_experiment_ws(files=[library["duplex"]], two_sided=False)
    )
    taps = _taps(entries[0])
    assert taps.shape[:2] == (2, NUM_POINTS)
    assert not np.allclose(taps[0], taps[1])
    assert _params(entries[0])["double_sided_cir"] is True


def test_forward_only_is_the_opt_out_for_a_duplex_scan(library):
    entries = _run(
        cir_experiment_ws(
            files=[library["duplex"]],
            two_sided=False,
            reverse="None (forward link only)",
        )
    )
    assert _taps(entries[0]).shape[0] == 1
    assert _params(entries[0])["double_sided_cir"] is False


def test_simulated_reverse_stays_opt_in_on_a_duplex_scan(library):
    """Only *measured* data implies two sides; modelling one is a choice."""
    entries = _run(
        cir_experiment_ws(
            files=[library["duplex"]],
            two_sided=False,
            reverse="Simulated (independent AWGN)",
        )
    )
    assert _taps(entries[0]).shape[0] == 1


def test_duplex_metadata_carries_the_measured_interval(library):
    """The batch axis is a duplex axis, and says so the way RT does."""
    entries = _run(cir_experiment_ws(files=[library["duplex"]]))
    meta = entries[0]["results"]["duplex_metadata"]
    assert meta["side_order"] == ["forward_ab", "reverse_ba"]
    assert meta["physical_reverse_channel"] is True
    assert meta["base_batch_size"] == 1
    # S21 at .000, S12 at .500 of the same second, one point per second.
    assert meta["duplex_interval_s"] == pytest.approx(0.5)
    assert meta["scan_interval_s"] == pytest.approx(1.0)
    # And the axis descriptor labels the batches from it.
    axes = entries[0]["results"]["axis_metadata"]
    assert axes["batch"]["directions"] == ["Base → Mobile", "Mobile → Base"]


def test_simulated_reverse_is_not_a_physical_reverse_channel(library):
    entries = _run(
        cir_experiment_ws(files=[library["legacy"]], two_sided=True)
    )
    meta = entries[0]["results"]["duplex_metadata"]
    assert meta["side_order"] == ["forward_ab", "reverse_ba"]
    assert meta["physical_reverse_channel"] is False
    assert meta["duplex_interval_s"] is None


def test_rx_to_time_axis_moves_the_measured_walk(library, tmp_path):
    """A walk over scanned points is a time axis, as in ray tracing."""
    cells = [(0, 0), (1, 0), (2, 0)]
    entries = _run(
        merge(
            cir_experiment_ws(
                files=[library["duplex"]],
                positions="JSON File",
                rx_to_time_axis=True,
            ),
            _grid_path(tmp_path, cells, dt=0.5),
        )
    )
    taps = _taps(entries[0])
    # [sides, rx=1, rx_ant, tx, tx_ant, time=points, samples]
    assert taps.shape == (2, 1, 1, 1, 1, len(cells), FREQ_POINTS)
    scene = np.asarray(entries[0]["results"]["scene_metadata"])
    assert scene.shape == (2, 1, 1, 1, 1, len(cells), 7)
    params = _params(entries[0])
    assert params["num_time_steps"] == len(cells)
    assert params["sampling_frequency"] == pytest.approx(1.0 / 0.5)
    axes = entries[0]["results"]["axis_metadata"]
    assert axes["time"]["kind"] == "trajectory"
    assert axes["time"]["dt"] == pytest.approx(0.5)
    assert axes["time"]["num_time_steps"] == len(cells)
    # The walk addressed records 0, 1, 2 by grid index — its own
    # coordinates are a hundred metres away and must not have been used.
    assert scene[0, 0, 0, 0, 0, 0, 3:5].tolist() == [-1.25, -1.18]
    assert scene[0, 0, 0, 0, 0, 1, 3:5].tolist() == [-1.22, -1.18]


def test_measured_cadence_is_an_opt_in_time_step(library, tmp_path):
    """The scan's own clock is available, and is not the default.

    One point per second here; a real 42x40 scan is ~4 s per point, which
    is the instrument's speed, not the channel's.
    """
    cells = [(0, 0), (1, 0), (2, 0)]
    entries = _run(
        merge(
            cir_experiment_ws(
                files=[library["duplex"]],
                positions="JSON File",
                rx_to_time_axis=True,
                time_axis_dt_source="Measured scan cadence",
            ),
            _grid_path(tmp_path, cells, dt=0.5),
        )
    )
    params = _params(entries[0])
    assert params["sampling_frequency"] == pytest.approx(1.0)
    assert params["time_axis_dt_s"] == pytest.approx(1.0)
    # The reciprocity interval is unaffected by the time-axis choice.
    duplex = entries[0]["results"]["duplex_metadata"]
    assert duplex["duplex_interval_s"] == pytest.approx(0.5)


def test_the_scan_is_its_own_time_axis_without_a_path(library):
    """No trajectory JSON: the scan's own records are the walk.

    A positioner visits its points in order and stamps every record, so a
    measured run already has a time axis — asking for a path JSON just to
    get one would be inventing a walk over a walk.
    """
    entries = _run(
        cir_experiment_ws(
            files=[library["duplex"]],
            positions="All measured points",
            rx_to_time_axis=True,
        )
    )
    taps = _taps(entries[0])
    assert taps.shape == (2, 1, 1, 1, 1, NUM_POINTS, FREQ_POINTS)
    params = _params(entries[0])
    assert params["num_time_steps"] == NUM_POINTS
    # One synthetic point per second.
    assert params["time_axis_dt_s"] == pytest.approx(1.0)
    assert params["sampling_frequency"] == pytest.approx(1.0)
    # The instants themselves, not just their median step.
    assert params["measured_time_s"] == [float(i) for i in range(NUM_POINTS)]
    segment = params["trajectory_segments"][0]
    assert segment["source"] == "experiment timestamps"
    assert segment["n_points"] == NUM_POINTS
    axes = entries[0]["results"]["axis_metadata"]
    assert axes["time"]["kind"] == "trajectory"
    assert axes["time"]["num_time_steps"] == NUM_POINTS


def test_an_unstamped_scan_still_swaps_but_claims_no_clock(library):
    """The pre-duplex files have no timestamps — order without a clock."""
    entries = _run(
        cir_experiment_ws(
            files=[library["legacy"]],
            positions="All measured points",
            rx_to_time_axis=True,
        )
    )
    taps = _taps(entries[0])
    assert taps.shape[:2] == (2, 1)
    assert taps.shape[5] == NUM_POINTS
    params = _params(entries[0])
    assert params["num_time_steps"] == NUM_POINTS
    assert "measured_time_s" not in params
    assert "time_axis_dt_s" not in params
    # Nothing to derive a rate from, so the configured one is left alone.
    assert params["sampling_frequency"] == pytest.approx(1e6)


def test_a_revisiting_walk_is_an_order_not_a_clock(library, tmp_path):
    """Walking a point twice makes the scan's stamps go backwards.

    The median of the forward-only gaps would then be an artefact, so the
    measured cadence contributes no dt and the path's own one is used.
    """
    cells = [(0, 0), (1, 0), (0, 0), (2, 0)]
    entries = _run(
        merge(
            cir_experiment_ws(
                files=[library["duplex"]],
                positions="JSON File",
                rx_to_time_axis=True,
                time_axis_dt_source="Measured scan cadence",
            ),
            _grid_path(tmp_path, cells, dt=0.25),
        )
    )
    params = _params(entries[0])
    # Points 0, 1, 0, 2 of a scan stamped one second apart.
    assert params["measured_time_s"] == [0.0, 1.0, 0.0, 2.0]
    # Falls back to the whole-scan cadence, not to the 1.5 s that the
    # forward-only gaps of this walk would average to.
    assert params["time_axis_dt_s"] == pytest.approx(1.0)


def test_a_trajectory_json_turns_the_transfer_on_by_itself(library, tmp_path):
    """Same auto-enable the ray-traced models get on a walk export.

    A path JSON concatenates every walk's points on the RX list, so
    leaving them on the RX axis both loses the ordering and treats one
    walk as N receivers — which is never what a walk export means.
    """
    cells = [(0, 0), (1, 0), (2, 0)]
    entries = _run(
        merge(
            cir_experiment_ws(
                files=[library["duplex"]],
                positions="JSON File",
                rx_to_time_axis=False,
            ),
            _grid_path(tmp_path, cells),
        )
    )
    taps = _taps(entries[0])
    assert taps.shape == (2, 1, 1, 1, 1, len(cells), FREQ_POINTS)


def test_snapshot_restores_picked_files_and_tracing_processes(
    library, tmp_path
):
    """A snapshot is the WidgetManager store: the positions files and the
    process count come back from it, and a fresh choice is stored there."""
    cells = [(0, 0), (1, 0), (2, 0)]
    bob_seed = _grid_path(tmp_path, cells)
    other = tmp_path / "walk_positions_copy.json"
    other.write_text((tmp_path / "walk_positions.json").read_text())
    states = merge(
        cir_experiment_ws(files=[library["duplex"]], positions="JSON File"),
        _eve_file(tmp_path, bob_seed),
        {CIR: {"solver_processes": 3}},
    )
    at = run_app(["cir"], states, global_trigger=False)
    assert not at.exception
    assert at.number_input(key=f"{CIR}_solver_processes").value == 3
    for name in ("config_0_pos_json", "config_0_eve_pos_json"):
        saved = states[CIR][name]
        assert at.selectbox(key=f"{CIR}_{name}__selectbox").value == (
            saved["path"]
        )
        assert at.session_state["widget_states"][CIR][name] == saved

    # Picking another file in the UI is what the next snapshot saves.
    at.selectbox(key=f"{CIR}_config_0_pos_json__selectbox").set_value(
        str(other)
    ).run()
    assert at.session_state["widget_states"][CIR]["config_0_pos_json"] == {
        "folder": str(tmp_path),
        "path": str(other),
    }


def test_a_scenario_applies_once_and_is_remembered(library, tmp_path):
    """Applying a scenario reruns once; the stored mark ends it. Read
    through the loader's cache it was never seen, and the page reran for
    ever on the first pick of a scenario file."""
    from pages import dynamic_scenario as ds

    cells = [(0, 0), (1, 0), (2, 0)]
    bob_seed = _grid_path(tmp_path, cells)
    path = tmp_path / "walk_positions.json"
    bob = json.loads(path.read_text())
    bob["scenario"] = ds.build_scenario_block(
        name="s",
        bob_sha="b",
        eve_file=None,
        eve_sha=None,
        traffic_file=None,
        parked=None,
        clock={"dt": 0.5, "n_steps": len(cells)},
    )
    path.write_text(json.dumps(bob))
    at = run_app(
        ["cir"],
        merge(
            cir_experiment_ws(
                files=[library["duplex"]], positions="JSON File"
            ),
            bob_seed,
        ),
        global_trigger=False,
        timeout=60,
    )
    assert not at.exception
    stored = at.session_state["widget_states"][CIR]
    assert stored["config_0_scenario_applied"]


def _eve_file(tmp_path, bob_seed, **overrides):
    """Eve's positions JSON, derived from the Bob path the way the
    Position Selector derives it."""
    from pages.eve_trajectory import EveTrajectoryConfig, eve_export

    bob = json.loads((tmp_path / "walk_positions.json").read_text())
    eve = eve_export(
        {**bob, **overrides},
        EveTrajectoryConfig(mode="parallel", offset_m=0.5, seed=1),
        bob_file="walk_positions.json",
    )
    path = tmp_path / "walk_positions_eve.json"
    path.write_text(json.dumps(eve), encoding="utf-8")
    return {
        CIR: {
            **bob_seed[CIR],
            "config_0_eve_pos_json": {
                "folder": str(tmp_path),
                "path": str(path),
            },
        }
    }


def test_eve_file_traces_a_paired_twin_of_every_combination(
    library, tmp_path
):
    """Bob and Eve both come out, labelled and paired, one schema."""
    cells = [(c, 0) for c in range(COLS)]
    bob_seed = _grid_path(tmp_path, cells)
    states = merge(
        cir_experiment_ws(files=[library["duplex"]], positions="JSON File"),
        _eve_file(tmp_path, bob_seed),
    )
    entries = _run(states)
    by_party = {}
    for entry in entries:
        by_party.setdefault(_params(entry)["party"], []).append(entry)
    assert sorted(by_party) == ["bob", "eve"]
    assert len(by_party["bob"]) == len(by_party["eve"])
    for bob, eve in zip(by_party["bob"], by_party["eve"], strict=True):
        assert _params(bob)["party_pair"] == _params(eve)["party_pair"]
        assert _params(eve)["eve_label"].startswith("par0.5m")
        # The labels the key generator pairs on are on both twins.
        for key in ("party", "party_pair", "eve_label", "eve_config_json"):
            assert key in _params(bob) and key in _params(eve)
        assert _params(bob)["eve_label"] == ""
        # Eve only listens: the base station's sounding reaches her and she
        # sends nothing back, so her twin is traced forward only while
        # Bob's stays duplex.
        assert _taps(bob).shape[0] == 2
        assert _taps(eve).shape[0] == 1
        assert _params(eve)["double_sided_cir"] is False
        # The per-segment eavesdropper block is stripped inside the run.
        for seg in _params(eve).get("trajectory_segments") or []:
            assert "eavesdropper" not in seg


def test_eve_file_from_another_walk_is_refused(library, tmp_path):
    cells = [(c, 0) for c in range(COLS)]
    bob_seed = _grid_path(tmp_path, cells)
    shifted = json.loads((tmp_path / "walk_positions.json").read_text())
    shifted["rx_positions"] = [
        [x + 1.0, y, z] for x, y, z in shifted["rx_positions"]
    ]
    states = merge(
        cir_experiment_ws(files=[library["duplex"]], positions="JSON File"),
        _eve_file(tmp_path, bob_seed, rx_positions=shifted["rx_positions"]),
    )
    at = run_app(["cir"], states)
    assert not at.exception
    assert any("Eve file refused" in e.value for e in at.error)
    parties = {
        _params(e).get("party") for e in shared_data(at)["cir_generator"]
    }
    assert parties == {None}


def test_eve_twin_rides_the_whole_chain_to_the_parquet(library, tmp_path):
    """The overnight path: CIR twin → channel → receiver → parquet.

    Every stage processes Bob's and Eve's twins alike and the saved table
    carries the labels the key generator pairs on. (Her own noise and
    receiver seeds are `utils.party_seed`, pinned in test_eve_party_seeds.)
    """
    cells = [(c, 0) for c in range(COLS)]
    bob_seed = _grid_path(tmp_path, cells)
    out_file = str(tmp_path / "bob_eve.parquet")
    states = merge(
        small_chain_ws(
            cir=merge(
                cir_experiment_ws(
                    files=[library["duplex"]], positions="JSON File"
                ),
                _eve_file(tmp_path, bob_seed),
            ),
            chan=chan_ws(
                noise_model="Thermal Noise + Noise Figure", noise_seed=3
            ),
        ),
        saver_ws("optimal_receiver", out_file),
    )
    at = run_app(FULL_CHAIN + ["saver"], states)
    assert not at.exception
    # The channel visualizer has nothing to draw for a measured scan in this
    # harness -- the same banner appears on a Bob-only run.
    assert {e.value for e in at.error} <= {"No results available to visualize."}
    sd = shared_data(at)
    assert sorted(cir_party(e) for e in sd["optimal_receiver"]) == ["bob", "eve"]
    table = pl.read_parquet(out_file)
    assert table.height == 2
    party_cols = [c for c in table.columns if c.endswith(".party")]
    assert party_cols, "party label did not reach the parquet"
    assert sorted(table[party_cols[0]].to_list()) == ["bob", "eve"]
    pair_cols = [c for c in table.columns if c.endswith(".party_pair")]
    assert table[pair_cols[0]].n_unique() == 1
    label_cols = [c for c in table.columns if c.endswith(".eve_label")]
    assert min(table[label_cols[0]].to_list()) == ""
