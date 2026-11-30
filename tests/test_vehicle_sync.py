"""The CIR Generator warns when the traffic was not made for this run.

A traffic file from the Position Selector's Traffic tab records the walk
(and Eve's), the parked layout its lanes go round and the time offset it
was synchronised at. A run that differs in any of them is a run where a
receiver can stand inside a car, and nothing downstream would notice.
"""

import importlib.util
import json
import sys
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import pytest

from pages.eve_trajectory import points_digest

_spec = cast(ModuleSpec, importlib.util.spec_from_file_location(
    "cir_plugin_vehicle_sync", "plugins/CIR-Generator/plugin.py"
))
cir = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cir
cast(SourceFileLoader, _spec.loader).exec_module(cir)

BOB = [[float(i), 0.0, 1.5] for i in range(20)]
EVE = [[float(i) - 3.0, 1.0, 1.5] for i in range(20)]


def _traffic(tmp_path, name="t.json", **sync):
    path = tmp_path / name
    body = {"kind": "streamflex_traffic", "x": [], "y": []}
    if sync is not None:
        body["sync"] = sync
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(path)


def _synced(**overrides):
    base = {
        "bob_positions_sha1": points_digest(BOB),
        "eve_positions_sha1": points_digest(EVE),
        "walkers_yielded_to": True,
        "parked_options_json": None,
        "time_offset_s": 0.0,
        "receivers_in_cars": {"points": 0},
    }
    base.update(overrides)
    return base


def _inputs(path, **extra):
    return {"moving_cars": [path], "parked_cars": ["no_cars"], **extra}


def test_a_synchronised_traffic_file_raises_nothing(tmp_path):
    path = _traffic(tmp_path, **_synced())
    assert cir.vehicle_sync_warnings(_inputs(path), BOB, {"rx_positions": EVE}) == []


@pytest.mark.parametrize(
    "sync, expect",
    [
        ({}, "without any receiver walk"),
        (_synced(bob_positions_sha1="0" * 16), "different RX walk"),
        (_synced(eve_positions_sha1=None), "does not know this Eve walk"),
        (_synced(walkers_yielded_to=False), "not told to yield"),
        (_synced(time_offset_s=5.0), "time offset"),
    ],
)
def test_every_mismatch_is_named(tmp_path, sync, expect):
    path = _traffic(tmp_path, **sync)
    warnings = cir.vehicle_sync_warnings(
        _inputs(path), BOB, {"rx_positions": EVE}
    )
    assert len(warnings) == 1
    assert expect in warnings[0]
    assert "inside cars" in warnings[0]


def test_no_traffic_means_no_warning(tmp_path):
    assert cir.vehicle_sync_warnings({"moving_cars": []}, BOB, None) == []


def test_a_different_parked_layout_is_named(tmp_path):
    from pages.osm_scene import cars

    placing = next(
        name
        for name in cars.preset_names()
        if cars.places_any_cars(cars.resolve_options([name]))
    )
    path = _traffic(tmp_path, **_synced())  # synchronised with no parking
    warnings = cir.vehicle_sync_warnings(
        _inputs(path, parked_cars=[placing]), BOB, {"rx_positions": EVE}
    )
    assert len(warnings) == 1 and "parked-car layout" in warnings[0]


def _clocked_traffic(tmp_path, dt, n_steps, name="c.json"):
    path = tmp_path / name
    path.write_text(json.dumps({
        "kind": "streamflex_traffic", "dt": dt, "n_steps": n_steps,
        "sync": _synced(),
    }), encoding="utf-8")
    return str(path)


TRAJ = {"segments": [{"rx_start_index": 0, "n_points": len(BOB), "dt": 0.1}]}


def test_the_walks_own_clock_needs_no_fallback(tmp_path):
    path = _clocked_traffic(tmp_path, 0.1, len(BOB))
    notes = cir.traffic_clock_notes(
        _inputs(path, rx_to_time_axis=True), BOB, TRAJ, 1
    )
    assert notes == ([], [])


def test_another_clock_is_interpolated_and_a_short_one_named(tmp_path):
    path = _clocked_traffic(tmp_path, 0.05, 10)
    infos, warnings = cir.traffic_clock_notes(
        _inputs(path, rx_to_time_axis=True), BOB, TRAJ, 1
    )
    assert infos and "interpolated" in infos[0]
    assert warnings and "stand still" in warnings[0]


def test_a_scenario_reports_what_was_changed_after_it(tmp_path):
    from pages import dynamic_scenario as ds

    block = ds.build_scenario_block(
        name="s", bob_sha="b", eve_file=None, eve_sha=None,
        traffic_file="s_traffic.json", parked=None,
        clock={"dt": 0.1, "n_steps": 20},
    )
    inputs = {**ds.scenario_widget_values(block), "parked_cars": ["no_cars"]}
    assert cir.scenario_deviations(inputs, block) == []
    inputs["moving_cars_time_offset_s"] = 3.0
    inputs["moving_cars"] = ["other.json"]
    assert set(cir.scenario_deviations(inputs, block)) == {
        "moving_cars_time_offset_s", "moving_cars"
    }


def test_a_scenario_flags_another_scene_but_not_the_same_one_spelt_apart():
    from pages import dynamic_scenario as ds

    block = ds.scenario_of({
        "scene_name": "kazan_center/kazan_center.xml",
        "scenario": ds.build_scenario_block(
            name="s", bob_sha="b", eve_file=None, eve_sha=None,
            traffic_file="s_traffic.json", parked=None,
            clock={"dt": 0.1, "n_steps": 20},
        ),
    })
    assert block is not None
    inputs = {**ds.scenario_widget_values(block), "parked_cars": ["no_cars"]}
    inputs["scene_name"] = "/abs/sionna-scenes/kazan_center/kazan_center.xml"
    assert cir.scenario_deviations(inputs, block) == []
    inputs["scene_name"] = "munich"
    assert cir.scenario_deviations(inputs, block) == ["scene_name"]
