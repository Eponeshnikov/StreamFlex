"""streamlit.testing coverage for CIR-Generator: TDL (38.901) and the
Test (Demo) two-ray model, including list-mode parameter sweeps, antenna
counts, double-sided (duplex) generation and the CFR additional method."""

import importlib.util
import inspect
import json
import pathlib
import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from typing import Any, Protocol, cast

import numpy as np
import pytest
from testlib import (
    CIR,
    assert_clean,
    cir_tdl_ws,
    cir_test_ws,
    run_app,
    shared_data,
    to_complex,
)


class _MetricElement(Protocol):
    label: str
    value: str


def _run_cir(states):
    at = run_app(["cir"], states)
    assert_clean(at)
    return shared_data(at)["cir_generator"]


def _a_tau(entry):
    a = to_complex(entry["results"]["a"])
    tau = np.asarray(entry["results"]["tau"])
    return a, tau


def _load_cir_plugin_module() -> Any:
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / ("CIR-Generator")
        / "plugin.py"
    )
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location("cir_generator_plugin", path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_saved_bus_results_are_visible_after_snapshot_restore(monkeypatch):
    module = _load_cir_plugin_module()
    saved = {
        "config_info": {
            "config_idx": 0,
            "parameters": {"model_type": "Test (Demo)"},
        },
        "results": {"a": {"re": [], "im": []}},
    }
    monkeypatch.setattr(
        module,
        "st",
        SimpleNamespace(session_state={}),
    )
    rendered = []
    plugin = SimpleNamespace(
        get_name=lambda: "cir_test",
        channel_models={"Test (Demo)": {"saved": True}},
        visualize_cir=lambda *args: rendered.append(args),
    )
    config = {
        "tab": object(),
        "model_config": {"saved": False},
    }

    module.CIRGenerator._run_generation(
        plugin,
        SimpleNamespace(get_data=lambda key: [saved] if key == "cir_generator" else None),
        object(), [config], False, False, None,
    )

    assert len(rendered) == 1
    assert rendered[0][1] == [saved]
    assert rendered[0][4] == {"saved": True}


def test_tau_padding_sentinel_is_stored_at_zero():
    module = _load_cir_plugin_module()
    tau = np.array([[[[[[0.0, 2e-9, -1.0, np.nan]]]]]])
    valid = np.array([[[[[[True, True, False, False]]]]]])

    clean = module._sanitize_tau_padding(tau, valid)

    assert clean.tolist() == [[[[[[0.0, 2e-9, 0.0, 0.0]]]]]]
    assert valid.tolist() == [[[[[[True, True, False, False]]]]]]


@pytest.mark.parametrize("model", ["A", "B", "C", "D", "E"])
def test_tdl_models(model):
    entries = _run_cir(cir_tdl_ws(models=(model,), batch=2, steps=2))
    assert len(entries) == 1
    a, tau = _a_tau(entries[0])
    # Plugin convention: a = [batch, rx, rx_ant, tx, tx_ant, time, paths],
    # tau = [batch, rx, rx_ant, tx, tx_ant, paths].
    assert a.ndim == 7
    assert a.shape[0] == 2 and a.shape[-2] == 2
    assert tau.shape == a.shape[:5] + (a.shape[-1],)
    assert a.shape[-1] > 1
    assert np.isfinite(a).all() and np.isfinite(tau).all()
    params = entries[0]["config_info"]["parameters"]
    assert params["model"] == model


@pytest.mark.parametrize("batch,steps", [(1, 1), (1, 3), (4, 1), (3, 2)])
def test_tdl_batch_and_time_steps(batch, steps):
    entries = _run_cir(cir_tdl_ws(batch=batch, steps=steps))
    a, _ = _a_tau(entries[0])
    assert a.shape[0] == batch
    assert a.shape[-2] == steps


@pytest.mark.parametrize("rx_ant,tx_ant", [(2, 1), (1, 2), (2, 2)])
def test_tdl_antenna_axes(rx_ant, tx_ant):
    entries = _run_cir(
        cir_tdl_ws(num_rx_ant=rx_ant, num_tx_ant=tx_ant, batch=1, steps=1)
    )
    a, _ = _a_tau(entries[0])
    assert a.shape[2] == rx_ant
    assert a.shape[4] == tx_ant


def test_tdl_local_seed_reproduces_the_same_channel():
    module = _load_cir_plugin_module()
    model = module.channel_models["TDL"]["class"]

    def draw(seed):
        channel = model(
            model="A", delay_spread=100e-9, carrier_frequency=2.5e9, tdl_seed=seed
        )
        a, _ = channel(batch_size=3, num_time_steps=2, sampling_frequency=1000)
        return a.detach().cpu().numpy()

    reference = draw(42)
    assert not np.array_equal(reference, draw(43))
    np.testing.assert_array_equal(reference, draw(42))


def test_tdl_delay_spread_scales_tau():
    short = _run_cir(cir_tdl_ws(delay_spread=50e-9, batch=1, steps=1))
    long = _run_cir(cir_tdl_ws(delay_spread=500e-9, batch=1, steps=1))
    _, tau_short = _a_tau(short[0])
    _, tau_long = _a_tau(long[0])
    assert np.max(tau_long) > np.max(tau_short)
    assert np.max(tau_long) == pytest.approx(np.max(tau_short) * 10, rel=0.05)


def test_tdl_double_sided_doubles_batch_axis():
    # Duplex TDL recomputes a 7-dim CFR (extra time axis); _visualize_cfr
    # must collapse it via a time-step selector instead of crashing, so the
    # results reach data_manager.set_data.
    entries = _run_cir(
        cir_tdl_ws(batch=2, steps=1, double_sided=True, duplex_interval=0.001)
    )
    a, _ = _a_tau(entries[0])
    assert a.shape[0] == 4  # first B = TX→RX, second B = RX→TX


def test_tdl_model_sweep_expands_combinations():
    entries = _run_cir(cir_tdl_ws(models=("A", "B"), batch=1, steps=1))
    assert len(entries) == 2
    models = {e["config_info"]["parameters"]["model"] for e in entries}
    assert models == {"A", "B"}


def test_tdl_list_mode_delay_spread_sweep():
    states = cir_tdl_ws(batch=1, steps=1)
    states[CIR]["config_0_delay_spread_multi_toggle"] = True
    states[CIR]["config_0_delay_spread_multi"] = "[100e-9, 300e-9]"
    del states[CIR]["config_0_delay_spread_single"]
    entries = _run_cir(states)
    assert len(entries) == 2
    spreads = {e["config_info"]["parameters"]["delay_spread"] for e in entries}
    assert spreads == {100e-9, 300e-9}


def test_tdl_cfr_additional_method():
    entries = _run_cir(cir_tdl_ws(batch=1, steps=1, freq_points=32))
    additional = entries[0]["results"]["additional"]
    assert "cfr" in additional
    cfr = additional["cfr"]
    h = to_complex(cfr["h_freq"])
    assert h.shape[-1] == 32
    assert np.asarray(cfr["freq"]).shape == (32,)
    assert np.isfinite(h).all()


@pytest.mark.parametrize(
    "re1,im1,re2,im2,delay2",
    [
        (1.0, 0.0, 0.5, 0.0, 2e-6),
        (0.7, 0.3, -0.4, 0.1, 5e-6),
        (1.0, -1.0, 0.25, 0.25, 1e-6),
    ],
)
def test_demo_two_ray_model_exact_values(re1, im1, re2, im2, delay2):
    entries = _run_cir(
        cir_test_ws(
            re1=re1, im1=im1, re2=re2, im2=im2, delay2=delay2, batch=1, steps=1
        )
    )
    a, tau = _a_tau(entries[0])
    flat_tau = np.sort(tau[tau >= 0].ravel())
    ray_delays = np.unique(flat_tau)
    assert ray_delays[0] == pytest.approx(0.0, abs=1e-12)
    assert ray_delays[-1] == pytest.approx(delay2, rel=1e-6)
    amps = a.reshape(-1, a.shape[-1])[0]  # [..., time, paths] → paths of t=0
    assert amps[0] == pytest.approx(re1 + 1j * im1, rel=1e-6)
    assert amps[1] == pytest.approx(re2 + 1j * im2, rel=1e-6)


def test_demo_model_batch_replication():
    entries = _run_cir(cir_test_ws(batch=3, steps=1))
    a, _ = _a_tau(entries[0])
    assert a.shape[0] == 3


def test_demo_model_metadata_and_lineage():
    entries = _run_cir(cir_test_ws())
    info = entries[0]["config_info"]
    assert info["plugin_key"] == "cir_generator"
    assert info["parameters"]["model_type"] == "Test (Demo)"


# --- Sionna RT duplex UI gating (render-only; no path tracing) -------------

RT_MODEL_INDEX = 3  # CIR_MODELS.index("Sionna Ray Tracing")


def _rt_ui(states):
    from testlib import run_app

    at = run_app(
        ["cir"],
        {CIR: {"config_0_model_type": RT_MODEL_INDEX, **states}},
        global_trigger=False,
    )
    assert not at.exception, [e.value for e in at.exception]
    widgets = {}
    for group in (at.selectbox, at.number_input, at.text_input, at.checkbox):
        for w in group:
            widgets[w.label] = w
    return widgets


def test_rt_duplex_widgets_disabled_until_time_division_selected():
    widgets = _rt_ui({})
    assert widgets["Duplex mode"].value == "Disabled"
    assert not widgets["Duplex mode"].disabled
    for label in (
        "Duplex interval Δt, s",
        "Duplex evolution",
        "RX positions at t+Δt",
        "Random RX speed max, m/s",
        "Velocity seed",
    ):
        assert widgets[label].disabled, label
    # Generation timing stays editable — duplex no longer forces N = 1.
    assert not widgets["Number of Time Steps"].disabled
    assert not widgets["Sampling Frequency (Hz)"].disabled


def test_rt_engine_switch_keeps_common_and_engine_settings():
    from testlib import run_app

    at = run_app(
        ["cir"],
        {CIR: {"config_0_model_type": RT_MODEL_INDEX}},
        global_trigger=False,
    )
    key = f"{CIR}_config_0_"
    engine = key + "rt_engine_single"
    rays = key + "differt_num_rays_single"
    limit = key + "differt_max_num_candidates_single"
    scatter_limit = key + "witwin_scattering_max_paths_per_pair_single"
    frequency = key + "frequency_single"
    at.number_input(key=frequency).set_value(3.7e9).run()
    at.selectbox(key=engine).select("DiffeRT").run()
    assert at.number_input(key=key + "differt_batch_size_single").value == 512
    assert any("select iso".casefold() in item.value.casefold() for item in at.warning)
    at.number_input(key=rays).set_value(12288).run()
    at.number_input(key=limit).set_value(0).run()
    at.selectbox(key=engine).select("WiTwin Channel").run()
    assert not any(widget.key == rays for widget in at.number_input)
    assert at.checkbox(key=key + "witwin_coupled_paths_single").value is False
    assert at.number_input(key=scatter_limit).value == 4096
    at.number_input(key=scatter_limit).set_value(65536).run()
    at.selectbox(key=engine).select("WiTwin Maxwell").run()
    assert at.number_input(key=key + "maxwell_cell_size_m_single").value == 0
    assert not any(widget.key == scatter_limit for widget in at.number_input)
    at.selectbox(key=engine).select("DiffeRT").run()
    assert at.number_input(key=rays).value == 12288
    assert at.number_input(key=limit).value == 0
    at.selectbox(key=engine).select("WiTwin Channel").run()
    assert at.number_input(key=scatter_limit).value == 65536
    at.selectbox(key=engine).select("Sionna RT").run()
    assert not any(widget.key == rays for widget in at.number_input)
    assert at.number_input(key=frequency).value == 3.7e9
    assert not at.exception


def test_rt_duplex_widgets_enable_with_mode_and_evolution():
    # Regression: the gate must re-read duplex_model DURING the same render
    # pass that creates it, otherwise everything but the mode selector stays
    # permanently disabled.
    doppler = _rt_ui({"config_0_duplex_model_single": 2})
    assert doppler["Duplex mode"].value == "Time Division Duplex"
    assert not doppler["Duplex interval Δt, s"].disabled
    assert not doppler["Duplex evolution"].disabled
    assert not doppler["Random RX speed max, m/s"].disabled
    # Positions belong to the explicit-geometry evolution only.
    assert doppler["RX positions at t+Δt"].disabled
    explicit = _rt_ui(
        {
            "config_0_duplex_model_single": 2,
            "config_0_duplex_evolution_single": 2,
        }
    )
    assert not explicit["RX positions at t+Δt"].disabled
    assert explicit["Random RX speed max, m/s"].disabled


def test_rt_stale_trajectory_toggle_does_not_lock_generation_params():
    # Regression: after switching JSON File → Manual the leftover
    # rx_to_time_axis=True state must not disable the CIR generation
    # parameters (and the toggle itself is disabled in Manual mode).
    widgets = _rt_ui({"config_0_rx_to_time_axis_single": True})
    assert not widgets["Number of Time Steps"].disabled
    assert not widgets["Sampling Frequency (Hz)"].disabled
    assert widgets["RX axis → time axis (trajectory)"].disabled


def test_rt_duplex_legacy_widget_state_migration():
    # A seeded state with no migration marker is treated as pre-rename.
    # Old index 3 ("Time-Separated Duplex") → index 2 (Time Division Duplex).
    ws = _rt_ui({"config_0_duplex_model_single": 3})
    assert ws["Duplex mode"].value == "Time Division Duplex"
    # Old index 2 ("Reciprocal at Same Time") → TDD with Δt migrated to 0.
    ws = _rt_ui(
        {
            "config_0_duplex_model_single": 2,
            "config_0_duplex_interval_single": 0.005,
        }
    )
    assert ws["Duplex mode"].value == "Time Division Duplex"
    assert ws["Duplex interval Δt, s"].value == 0.0


# --- Parameter parsing contract -------------------------------------------


def _cir_config_module() -> Any:
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / "CIR-Generator"
        / "config.py"
    )
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location("cir_param_config", path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _text_input_params(cfg):
    """Every text-box parameter of every model, as the plugin sees them."""
    import streamlit as st

    groups = [cfg.BASE_CIR_GEN_PARAMS]
    groups += [m.get("params", []) for m in cfg.channel_models.values()]
    for group in groups:
        for param in group:
            for mode, widget in param.get("widget", {}).items():
                if widget.get("type") is st.text_input:
                    yield param, mode, widget


def test_text_input_defaults_parse_as_their_declared_dtype():
    # Regression: "material_scattering" was a text box holding a dict literal
    # declared dtype "str", so parsing its own default raised "Expected a
    # string, got <class 'dict'>" and *every* ray-tracing run died before the
    # solver. Mirrors the type checks in CIRGenerator.run.
    import numbers

    from utils import safe_literal_eval

    cfg = _cir_config_module()
    for param, mode, widget in _text_input_params(cfg):
        default = widget.get("default")
        allow_none = param.get("allow_none", False)
        dtype = param["dtype"]
        where = f"{param['name']} ({mode})"
        if mode == "multi":
            parsed = safe_literal_eval(str(default), allow_none=allow_none)
            assert isinstance(parsed, list), where
            continue
        parsed = safe_literal_eval(
            str(default), expected_type=dtype, allow_none=allow_none
        )
        if parsed is None:
            assert allow_none, where
            continue
        if dtype == "int":
            assert isinstance(parsed, int), where
        elif dtype == "float":
            assert isinstance(parsed, numbers.Number), where
        elif dtype == "str":
            assert isinstance(parsed, str), where


def test_material_scattering_presets_resolve():
    cfg = _cir_config_module()
    options = cfg.get_material_scattering_options()
    # The first option is what an empty multiselect falls back to, so it has
    # to leave the scene as loaded.
    assert options and cfg._parse_material_scattering([options[0]]) == {}
    for name in options:
        table = cfg._parse_material_scattering([name])
        for entry in table.values():
            assert set(entry) >= {"s", "xpd", "pattern"}
            assert 0.0 <= entry["s"] <= 1.0
            assert entry["pattern"] in cfg._SCATTERING_PATTERNS
    # Several presets merge left to right; a literal still works, so a
    # snapshot written before the presets existed keeps resolving.
    merged = cfg._parse_material_scattering(
        ["uniform_weak", "building_materials"]
    )
    assert merged["*"]["s"] == 0.2 and merged["concrete"]["s"] == 0.4
    assert cfg._parse_material_scattering('{"concrete": 0.4}') == {
        "concrete": {"s": 0.4, "xpd": 0.0, "pattern": "lambertian"}
    }


def _rt_multiselect(states, label):
    from testlib import run_app

    at = run_app(
        ["cir"],
        {CIR: {"config_0_model_type": RT_MODEL_INDEX, **states}},
        global_trigger=False,
    )
    assert not at.exception, [e.value for e in at.exception]
    for w in at.multiselect:
        if w.label == label:
            return w
    raise AssertionError(f"no multiselect {label!r}")


MATERIAL_SCATTERING_LABEL = "Material Scattering (S / xpd per material)"


def test_rt_material_scattering_offers_presets_from_json():
    widget = _rt_multiselect({}, MATERIAL_SCATTERING_LABEL)
    cfg = _cir_config_module()
    assert widget.options == [
        cfg.format_material_scattering_option(name)
        for name in cfg.get_material_scattering_options()
    ]


def test_rt_material_scattering_migrates_legacy_text_state():
    # The box used to hold a dict literal; left in place it would crash the
    # multiselect on creation.
    widget = _rt_multiselect(
        {"config_0_material_scattering_single": '{"concrete": 0.4}'},
        MATERIAL_SCATTERING_LABEL,
    )
    assert widget.value == []


def test_channel_init_params_keeps_the_wrapper_only_ones():
    # Regression: the 3D view and the Power Analysis tab filtered a combo's
    # stored parameters against RayTracingChannel.__init__ alone, which drops
    # material_scattering (the plugin wrapper consumes it). Those views then
    # solved with every material back at S = 0, so "Comp Diffuse" produced no
    # diffuse rays while the generation run had them.
    cfg = _cir_config_module()
    kept = cfg.channel_init_params(
        {
            "scene_name": "munich",
            "compute_diffuse": True,
            "material_scattering": ["building_materials"],
            "json_rx_positions": [[0.0, 0.0, 1.5]],
            "num_time_steps": 14,  # generation-only
            "position_source": "Manual",  # UI-only
        }
    )
    assert set(kept) == {
        "scene_name",
        "compute_diffuse",
        "material_scattering",
        "json_rx_positions",
    }


class _FakeMaterial:
    def __init__(self):
        self.scattering_coefficient = 0.0
        self.xpd_coefficient = 0.0
        self.scattering_pattern = None


class _FakeScene:
    def __init__(self, *names):
        self.radio_materials = {name: _FakeMaterial() for name in names}


def test_compute_paths_applies_the_scattering_table():
    # The solver reads the coefficients off the materials, and the 3D view
    # calls compute_paths() straight on a warm channel — i.e. without going
    # through _ensure_scene_validity.
    cfg = _cir_config_module()
    channel = object.__new__(cfg.PluginRayTracingChannel)
    channel.scene = _FakeScene("concrete", "brick", "metal")
    channel._material_scattering = cfg._parse_material_scattering(
        ["building_materials"]
    )
    channel.tx_positions = []  # the base returns before touching the solver

    channel.compute_paths()

    applied = channel.scene.radio_materials
    assert float(applied["concrete"].scattering_coefficient) == 0.4
    assert float(applied["brick"].scattering_coefficient) == 0.5
    assert channel.applied_material_scattering["metal"]["s"] == 0.1


def test_path_annotations_take_the_same_rx_to_time_swap_as_tau():
    """The interaction arrays are shaped like ``tau`` and must stay that way.

    A trajectory run swaps the RX axis onto the time axis; if the annotation
    does not travel with it, a path index stops addressing the same ray in
    both and every interaction on the offline page is attributed to the wrong
    trajectory point.
    """
    module = _load_cir_plugin_module()
    # [B, R, RA, T, TA, P] -> [B, 1, RA, T, TA, P, R], exactly as tau goes.
    chain = np.arange(2 * 3 * 1 * 1 * 1 * 4).reshape(2, 3, 1, 1, 1, 4)
    swapped = module._swap_path_annotations(
        {
            "path_interaction_chain": chain,
            "interaction_encoding": {"version": 1},
        }
    )

    out = swapped["path_interaction_chain"]
    assert out.shape == (2, 1, 1, 1, 1, 4, 3)
    for rx in range(3):
        assert np.array_equal(out[:, 0, :, :, :, :, rx], chain[:, rx])
    # Non-array entries ride through untouched.
    assert swapped["interaction_encoding"] == {"version": 1}


def test_path_annotations_survive_an_empty_payload():
    module = _load_cir_plugin_module()
    assert module._swap_path_annotations({}) == {}
    assert module._swap_path_annotations(None) is None


def test_cached_annotation_keys_are_coerced_to_strings():
    """A cached solve is replayed verbatim, descriptor and all.

    The producer writes string keys now, but `.cache/` still holds tuples
    from before that — and ResultsSaver turns this dict into a polars struct,
    whose field names must be strings. An integer key there fails the whole
    save, from inside `rows_to_frame`, naming nothing.
    """
    module = _load_cir_plugin_module()
    chain = np.arange(4).reshape(1, 2, 2)
    repaired = module._string_keyed(
        {
            "path_interaction_chain": chain,
            "interaction_encoding": {
                "version": 1,
                "type_names": {1: "specular", 8: "diffraction"},
            },
        }
    )

    assert repaired["interaction_encoding"]["type_names"] == {
        "1": "specular",
        "8": "diffraction",
    }
    # Arrays are values, not mappings, and must come through untouched.
    assert repaired["path_interaction_chain"] is chain


def test_string_keyed_leaves_ordinary_payloads_alone():
    module = _load_cir_plugin_module()
    payload = {"a": [1, 2, {"b": 3}], "c": (4.0, "five")}
    assert module._string_keyed(payload) == payload
    # The caller unpacks the result with `**`, so it has to stay a dict.
    assert isinstance(module._string_keyed(payload), dict)


# ---------------------------------------------------------------------------
# Solver child reuse: one cold interpreter per combination, not five
# ---------------------------------------------------------------------------


def _rt_config_module():
    """The registry as the solver child loads it — by path, cold."""
    from pages import rt_solver_worker

    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / "CIR-Generator"
        / "config.py"
    )
    return rt_solver_worker, rt_solver_worker._plugin_config(str(path)), str(
        path
    )


def test_marker_methods_are_declared_and_return_nothing_to_compute():
    """`preview_3d`/`power_analysis` only register a tab.

    Each one used to go through `submit_gpu_job`, i.e. a cold interpreter
    (2.4 s of sionna + registry imports) and a scene build, to hear `True`
    back. The plugin skips anything flagged `marker`, so the flag is the
    contract — and the two methods that really compute must not carry it.
    """
    _, config, _ = _rt_config_module()
    methods = config.channel_models["Sionna Ray Tracing"]["additional_methods"]

    markers = {k for k, v in methods.items() if v.get("marker")}
    assert markers == {"3d_view", "power_analysis"}
    # A marker still needs its key present: `visualize_cir` builds the tab
    # list from the keys in `results["additional"]`.
    assert markers <= set(methods)


def test_cir_memo_is_off_unless_the_child_turns_it_on():
    """In the Streamlit process a channel does not outlive its one call."""
    _, config, _ = _rt_config_module()
    channel = object.__new__(
        config.channel_models["Sionna Ray Tracing"]["class"]
    )
    generated = []
    channel._generate_cir = lambda *a, **k: (generated.append(1), object())[1]

    channel(batch_size=1, num_time_steps=2)
    channel(batch_size=1, num_time_steps=2)
    assert len(generated) == 2


def test_cir_memo_serves_get_cfr_and_get_taps_from_one_solve():
    """The second and third solve of a combination are the same solve.

    `get_cfr`/`get_taps` call the channel rather than reading a stored CIR,
    so with the memo off they re-run the whole path solve for the identical
    `(batch, steps, fs)` the plugin already generated.
    """
    _, config, _ = _rt_config_module()
    channel = object.__new__(
        config.channel_models["Sionna Ray Tracing"]["class"]
    )
    generated = []
    channel._generate_cir = lambda *a, **k: (generated.append(1), object())[1]
    channel._cir_memo = {}

    first = channel(batch_size=1, num_time_steps=2)
    again = channel(batch_size=1, num_time_steps=2)
    assert again is first
    assert len(generated) == 1

    # A different request is a different CIR, and replaces rather than
    # accumulates: `a` runs to gigabytes on a trajectory combo.
    other = channel(batch_size=1, num_time_steps=5)
    assert other is not first
    assert len(generated) == 2
    assert len(channel._cir_memo) == 1


def test_child_reuses_one_channel_per_parameter_set():
    """`solve_cir` and both `call_method`s build the channel the same way."""
    worker, _, config_path = _rt_config_module()
    worker._CHANNELS.clear()
    try:
        init = tuple(sorted({"scene_name": "munich"}.items()))
        first = worker._build_channel(config_path, "Sionna Ray Tracing", init)
        assert (
            worker._build_channel(config_path, "Sionna Ray Tracing", init)
            is first
        )
        # The child is what enables the memo — nothing else does.
        assert isinstance(first._cir_memo, dict)

        other = tuple(sorted({"scene_name": "munich", "max_depth": 2}.items()))
        second = worker._build_channel(
            config_path, "Sionna Ray Tracing", other
        )
        assert second is not first
        # One scene at a time: a live LOD3 city is 892 MiB of VRAM that
        # Dr.Jit never gives back, so a second entry would be a leak.
        assert len(worker._CHANNELS) == 1
    finally:
        worker._CHANNELS.clear()


# ---------------------------------------------------------------------------
# "Use list input": what the toggle actually switches to
# ---------------------------------------------------------------------------


def _list_mode_ws(param: str, value: Any, **kw):
    """Widget state with "Use list input" on for one parameter."""
    ws: dict[str, Any] = dict(cir_tdl_ws(**kw)[CIR])
    ws[f"config_0_{param}_multi_toggle"] = True
    ws[f"config_0_{param}_multi"] = value
    return {CIR: ws}


def test_list_mode_works_for_copied_generation_params():
    """`cir_gen_params` are a copy of the base list, and the copy broke them.

    `copy.deepcopy` followed `"type": st.text_input` into Streamlit's
    DeltaGenerator and returned a *copy* of the bound method, which no
    longer compared equal to `st.text_input` — so the parser fell through to
    "Unsupported multi-input widget type" and failed the whole configuration
    for every parameter in the copied list.
    """
    at = run_app(["cir"], _list_mode_ws("batch_size", "[1, 2]"))
    assert_clean(at)
    entries = shared_data(at)["cir_generator"]
    assert [e["config_info"]["parameters"]["batch_size"] for e in entries] == [
        1,
        2,
    ]


def test_bool_list_mode_is_a_two_state_multiselect():
    """A checkbox in list mode used to be the same checkbox.

    It produced one bool rather than a list, and list-mode parsing — which
    reads a multiselect or a text box and nothing else — failed the
    configuration. The states are labelled rather than shown as
    True/False, which reads as data next to a label.
    """
    at = run_app(["cir"], _list_mode_ws("double_sided_cir", [True]))
    assert_clean(at)
    widget = next(
        w
        for w in at.multiselect
        if "both sides" in (w.label or "").lower()
    )
    assert list(widget.options) == ["On", "Off"]
    assert widget.value == [True]


def test_bool_list_mode_sweeps_both_states():
    at = run_app(["cir"], _list_mode_ws("double_sided_cir", [True, False]))
    assert_clean(at)
    entries = shared_data(at)["cir_generator"]
    swept = {
        e["config_info"]["parameters"]["double_sided_cir"]: to_complex(
            e["results"]["a"]
        ).shape[0]
        for e in entries
    }
    # Both states ran, and the duplex one really did double the batch axis.
    assert set(swept) == {True, False}
    assert swept[True] == 2 * swept[False]


def test_bool_list_mode_migrates_a_state_saved_by_the_old_checkbox():
    """Snapshots hold a bare bool under the very key the multiselect uses."""
    at = run_app(["cir"], _list_mode_ws("double_sided_cir", False))
    assert_clean(at)
    widget = next(
        w
        for w in at.multiselect
        if "both sides" in (w.label or "").lower()
    )
    assert widget.value == [False]


def test_bool_list_mode_requires_a_selection():
    at = run_app(["cir"], _list_mode_ws("double_sided_cir", []))
    messages = [e.value for e in at.error]
    assert any("requires at least one selection" in m for m in messages)


def test_widget_is_compares_by_name_not_identity():
    """The comparison that decides what a list-mode widget is.

    A widget reached through a container, or carried in a copied spec, is a
    different object for the same widget — and object equality there is what
    silently broke list mode.
    """
    import copy as _copy

    import streamlit as st

    module = _load_cir_plugin_module()
    assert module.widget_is(st.text_input, st.text_input, st.multiselect)
    assert not module.widget_is(st.text_input, st.multiselect)
    assert not module.widget_is(None, st.text_input)
    assert module.widget_is(_copy.deepcopy(st.text_input), st.text_input)


def test_copy_param_specs_keeps_the_widget_callables_shared():
    module = _load_cir_plugin_module()
    _, config, _ = _rt_config_module()

    original = config.BASE_CIR_GEN_PARAMS
    duplicate = config.copy_param_specs(original)
    assert duplicate is not original
    for src, dst in zip(original, duplicate):
        # Structure is copied: editing one must not reach the other.
        assert dst is not src
        assert dst["widget"] is not src["widget"]
        for mode in ("single", "multi"):
            if mode in src["widget"]:
                assert (
                    dst["widget"][mode]["type"] is src["widget"][mode]["type"]
                )
                assert module.widget_is(
                    dst["widget"][mode]["type"], src["widget"][mode]["type"]
                )


class _DupStubPlugin:
    """Just the ``get_name`` the copy helper reads."""

    def get_name(self):
        return CIR


def test_duplicate_config_state_copies_the_parameter_namespace():
    """The "Duplicate configuration" control's copy step.

    Pinned directly rather than through AppTest: what makes the copy visible
    is *where* it writes (store + read-through cache + live key), and a
    rendered widget only shows the outcome of all three.
    """
    import streamlit as st

    from widget_manager import WidgetManager

    module = _load_cir_plugin_module()

    st.session_state["widget_states"] = {
        CIR: {
            "num_configs": 1,
            "config_0_model_type": 2,
            "config_0_measurement_files_multi": ["scan_a.json"],
            "config_0_duplex_model_v2": True,
            # A different configuration, not a longer suffix of config_1.
            "config_10_model_type": 7,
            # Visualization state is keyed the other way round.
            "combo_select_0": 3,
        }
    }
    st.session_state["current_value"] = {
        CIR: {"config_1_model_type": 0}
    }
    # Live keys: the source holds the widget's own form (a selectbox's
    # option, not the index the store keeps), the destination the stale one.
    st.session_state[f"{CIR}_config_0_model_type"] = "Experimental JSON"
    st.session_state[f"{CIR}_config_1_model_type"] = "TDL"
    st.session_state[f"{CIR}_config_1_duplex_model_v2"] = True
    st.session_state[f"{CIR}_config_0_pos_json__folder"] = (
        "output_data/positions"
    )
    st.session_state[f"{CIR}_config_0_pos_json__selectbox"] = "walk.json"
    st.session_state[f"{CIR}_config_0_pos_json__uploader"] = object()

    copied = module.duplicate_config_state(
        _DupStubPlugin(), WidgetManager(), 0, 1
    )

    states = st.session_state["widget_states"][CIR]
    assert copied == 3
    assert states["config_1_model_type"] == 2
    assert states["config_1_measurement_files_multi"] == ["scan_a.json"]
    assert states["config_1_duplex_model_v2"] is True
    assert states["config_10_model_type"] == 7
    assert "config_1_0_model_type" not in states
    assert "combo_select_1" not in states

    # The cache would keep handing out the pre-copy value.
    assert (
        "config_1_model_type"
        not in st.session_state["current_value"][CIR]
    )
    # The live key is *assigned*, from the source's live value: popping it
    # leaves the browser showing the number it already has, which is how the
    # first version of this copied a configuration the fields did not show.
    assert st.session_state[f"{CIR}_config_1_model_type"] == (
        "Experimental JSON"
    )
    # ... and dropped where the source has no live value to hand over, so the
    # destination falls back to the store instead of keeping its own.
    assert f"{CIR}_config_1_duplex_model_v2" not in st.session_state

    # The positions picker's sub-widgets are live state of their own; the
    # uploader handle is the one key that must not be assigned.
    assert st.session_state[f"{CIR}_config_1_pos_json__folder"] == (
        "output_data/positions"
    )
    assert st.session_state[f"{CIR}_config_1_pos_json__selectbox"] == (
        "walk.json"
    )
    assert f"{CIR}_config_1_pos_json__uploader" not in st.session_state

    # Deep copy: one shared list would make either end edit the other.
    states["config_1_measurement_files_multi"].append("scan_b.json")
    assert states["config_0_measurement_files_multi"] == ["scan_a.json"]


def test_duplicate_request_appends_a_working_configuration():
    """End to end: the queued request is applied before ``num_configs`` and
    the per-config widgets are created, so the appended configuration both
    exists and generates."""
    states = cir_tdl_ws(models=("A",), batch=1, steps=1)
    at = run_app(["cir"], states)
    assert_clean(at)
    one_config = shared_data(at)["cir_generator"]

    at.session_state["_cir_dup_request"] = {
        "src": 0,
        "dst": 1,
        "append": True,
    }
    at.run()
    assert_clean(at)

    stored = at.session_state["widget_states"][CIR]
    assert stored["num_configs"] == 2
    for key, value in list(stored.items()):
        if key.startswith("config_0_"):
            assert stored["config_1_" + key[len("config_0_") :]] == value

    two_configs = shared_data(at)["cir_generator"]
    assert len(two_configs) == 2 * len(one_config)


# --- Parked cars ----------------------------------------------------------

PARKED_CARS_LABEL = "Layout presets"


def test_rt_parked_cars_offers_presets_from_json():
    widget = _rt_multiselect({}, PARKED_CARS_LABEL)
    cfg = _cir_config_module()
    assert widget.options == [
        cfg.format_parked_car_option(name)
        for name in cfg.get_parked_car_options()
    ]
    # An empty multiselect falls back to its first option, which therefore
    # has to be the preset that places nothing.
    from pages.osm_scene import cars

    assert not cars.places_any_cars(
        cars.resolve_options([cfg.get_parked_car_options()[0]])
    )


def test_parked_car_params_are_dropped_when_no_car_is_placed():
    # `cache_result` hashes the init params, so a run with cars off has to
    # hash exactly as it did before the feature existed -- otherwise every
    # ray-tracing entry already in .cache/ is orphaned by the upgrade.
    cfg = _cir_config_module()
    off = {"parked_cars": ["no_cars"], "parked_cars_density": 1.0}
    assert not cfg.parked_cars_requested(off)
    assert not cfg.parked_cars_requested({})
    assert not cfg.parked_cars_requested(
        {"parked_cars": ["city_centre"], "parked_cars_density": 0.0}
    )
    assert cfg.parked_cars_requested(
        {"parked_cars": ["city_centre"], "parked_cars_density": 1.0}
    )


def test_channel_init_params_keeps_the_parked_car_group():
    # Same trap material_scattering fell into: the 3D view and Power
    # Analysis rebuild a channel from stored parameters, and a filter that
    # drops these would show an empty street for a run that had cars.
    cfg = _cir_config_module()
    kept = cfg.channel_init_params(
        {name: 1 for name in cfg.PARKED_CAR_PARAMS} | {"scene_name": "munich"}
    )
    assert set(cfg.PARKED_CAR_PARAMS) <= set(kept)


def test_ray_tracing_channel_accepts_every_parked_car_param():
    import inspect

    cfg = _cir_config_module()
    signature = inspect.signature(
        cfg.channel_models["Sionna Ray Tracing"]["class"].__init__
    )
    # PluginRayTracingChannel filters kwargs against the base signature, so
    # a parameter missing there is silently dropped rather than raised on.
    from pages.scene_preview.channel import RayTracingChannel

    base = set(inspect.signature(RayTracingChannel.__init__).parameters)
    for name in cfg.PARKED_CAR_PARAMS:
        assert name in base, name
    assert signature is not None


def test_rt_parked_cars_preview_renders_against_a_real_osm_scene():
    """The popover's body runs on every rerun, open or not -- so it has to
    survive a scene that actually has a road network, not just munich.
    """
    import os

    from testlib import run_app

    cfg = _cir_config_module()
    scenes = cfg.get_scene_options()
    osm = [
        (index, name)
        for index, name in enumerate(scenes)
        if isinstance(name, str)
        and name.endswith(".xml")
        and os.path.isfile(name)
        and os.path.isfile(name[:-4] + "_osm.json")
    ]
    if not osm:
        pytest.skip("no OSM-built scene available in sionna-scenes/")
    index, _name = osm[0]

    at = run_app(
        ["cir"],
        {
            CIR: {
                "config_0_model_type": RT_MODEL_INDEX,
                "config_0_scene_name_single": index,
                "config_0_parked_cars_single": ["city_centre"],
                # The map itself is opt-in; turn it on so the figure, the
                # selection wiring and the zone buttons all render too.
                "CIR Generator_cfg0_cars_draw_map": True,
            }
        },
        global_trigger=False,
    )
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    counts = [m for m in cast(Sequence[_MetricElement], at.get("metric")) if m.label == "Cars"]
    assert counts and int(counts[0].value.replace(",", "")) > 0


# ---------------------------------------------------------------------------
# Splitting one run across processes
# ---------------------------------------------------------------------------
#
# `solve_cir_shard` gives each process a window of the receiver axis -- which
# in trajectory mode is a stretch of *time* -- and `merge_cir_shards` puts
# the windows back together. The one thing that cannot be assumed is the
# padded path-slot count: it is per solve, so a window that found more paths
# comes back wider than one that found fewer, and the merge has to pad before
# it concatenates. Checked here on plain arrays; the end-to-end equality
# against a serial solve needs Sionna and a scene and is not part of this
# offline suite.


def _load_cir_config_module() -> Any:
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / "CIR-Generator"
        / "config.py"
    )
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location("cir_generator_config", path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _window(n_rx, n_paths, first_rx, paths_value):
    """A shard's 7-tuple, filled so every element is identifiable."""
    shape = (1, n_rx, 1, 1, 1, n_paths)
    a = np.zeros(shape + (1,), dtype=np.complex128)
    tau = np.full(shape, -1.0)
    for r in range(n_rx):
        a[0, r, 0, 0, 0, :, 0] = (first_rx + r) + 1j * paths_value
        tau[0, r, 0, 0, 0, :] = 1e-9 * (first_rx + r)
    meta = np.full((1, n_rx, 1, 1, 1, 8), float(first_rx))
    mask = np.ones(shape, dtype=bool)
    annotations = {
        "path_interaction_chain": np.full(shape, first_rx + 1, dtype=np.int64),
        "path_interaction_depth": np.ones(shape, dtype=np.uint8),
        "path_points": np.full(shape + (2, 3), first_rx + 2, dtype=np.float32),
        "path_angles": np.full(shape + (4,), first_rx + 3, dtype=np.float32),
        "interaction_encoding": {"nibble_bits": 4},
    }
    return (a, tau, meta, mask, {"side_order": ["forward_ab"]}, {}, annotations)


def test_windows_are_padded_to_the_widest_before_they_are_joined():
    module = _load_cir_config_module()
    merged = module.merge_cir_shards(
        [
            (_window(2, 3, 0, 7.0), (0, 2)),
            (_window(3, 5, 2, 9.0), (2, 5)),
        ]
    )
    a, tau, meta, mask, duplex, diagnostics, annotations = merged

    assert a.shape == (1, 5, 1, 1, 1, 5, 1)  # widest window's path count
    assert tau.shape == (1, 5, 1, 1, 1, 5)
    assert meta.shape == (1, 5, 1, 1, 1, 8)
    # The narrow window's own slots survive; the padding it gained does not
    # pretend to be a path.
    assert a[0, 0, 0, 0, 0, 0, 0] == 0 + 7j
    assert a[0, 0, 0, 0, 0, 3, 0] == 0
    assert tau[0, 0, 0, 0, 0, 3] == -1.0
    assert not mask[0, 0, 0, 0, 0, 3]
    assert mask[0, 0, 0, 0, 0, 2]
    # Receivers stay in their own order, and the metadata follows them.
    assert [float(v) for v in meta[0, :, 0, 0, 0, 0]] == [0, 0, 2, 2, 2]
    assert annotations["path_interaction_chain"][0, 0, 0, 0, 0, 3] == 0
    assert annotations["path_points"].shape == (1, 5, 1, 1, 1, 5, 2, 3)
    assert annotations["path_angles"].shape == (1, 5, 1, 1, 1, 5, 4)
    assert annotations["path_points"][0, 0, 0, 0, 0, 0, 0, 0] == 2
    assert np.isnan(annotations["path_points"][0, 0, 0, 0, 0, 3, 0, 0])
    assert np.isnan(annotations["path_angles"][0, 0, 0, 0, 0, 3, 0])
    assert annotations["interaction_encoding"] == {"nibble_bits": 4}
    assert duplex == {"side_order": ["forward_ab"]}
    assert diagnostics["rx_windows"] == [[0, 2], [2, 5]]


def test_a_single_window_is_returned_untouched():
    module = _load_cir_config_module()
    only = _window(4, 2, 0, 1.0)
    assert module.merge_cir_shards([(only, (0, 4))]) is only


def test_windows_are_joined_in_receiver_order_not_arrival_order():
    module = _load_cir_config_module()
    merged = module.merge_cir_shards(
        [
            (_window(2, 2, 2, 1.0), (2, 4)),  # the later window, first
            (_window(2, 2, 0, 1.0), (0, 2)),
        ]
    )
    assert [float(v) for v in merged[2][0, :, 0, 0, 0, 0]] == [0, 0, 2, 2]


def test_only_methods_that_take_a_cir_are_handed_one():
    """The ``cir=`` shortcut is per method, not per run.

    ``get_cfr``/``get_taps`` on the ray tracer reduce the CIR the run has
    already produced when they are given it — the difference between a
    reduction and a second full solve per walked point. Every other
    registry method builds its own; ``PluginTDL.generate_cfr`` has no such
    parameter, and handing it one is a ``TypeError`` that loses the whole
    combination ("Skipped Combo 0: ... unexpected keyword argument 'cir'").
    The end-to-end CFR test cannot catch that: ``cache_result`` serves the
    call from ``.cache/`` whenever the parameters are unchanged.
    """
    module = _load_cir_plugin_module()

    class _Methods:
        def takes_one(self, batch_size, cir=None):
            return cir

        def swallows_anything(self, batch_size, **kwargs):
            return kwargs

        def takes_none(self, batch_size):
            return batch_size

    probe = _Methods()
    assert module._accepts_cir(probe.takes_one)
    # **kwargs is not a declaration: the measured channel's own get_cfr
    # would absorb the argument and rebuild from its scan regardless.
    assert not module._accepts_cir(probe.swallows_anything)
    assert not module._accepts_cir(probe.takes_none)

    checked = 0
    for definition in module.channel_models.values():
        cls = definition.get("class")
        for conf in (definition.get("additional_methods") or {}).values():
            if conf.get("marker") or cls is None:
                continue
            method = getattr(cls, conf["method_name"], None)
            if method is None:
                continue
            checked += 1
            takes_cir = "cir" in inspect.signature(method).parameters
            assert module._accepts_cir(method) == takes_cir
    assert checked, "no additional methods in the registry to check"


def test_an_unselected_traffic_file_stays_unselected():
    """No traffic file is the feature being off, not a layout choice.

    A multiselect with dynamic options falls back to its first option when
    nothing valid is selected, which is right for the preset lists: those
    lead with a no-op entry (``no_cars``), so landing on it is landing on
    nothing. The traffic list is a folder of *files* and has no such
    entry, so the same rule quietly loaded the first one — a thousand cars
    placed, the scene re-solved against them and the 3D view offering to
    animate a file nobody asked for.
    """
    module = _load_cir_plugin_module()
    files = ["traffic_munich.json", "traffic_munich_2.json"]

    assert module._multiselect_default([], files, empty_ok=True) == []
    assert module._multiselect_default(
        ["gone.json"], files, empty_ok=True
    ) == []
    # The preset lists keep the old behaviour, and a still-valid selection
    # is untouched either way.
    assert module._multiselect_default([], ["no_cars", "dense"]) == ["no_cars"]
    assert module._multiselect_default(files[1:], files, empty_ok=True) == [
        files[1]
    ]

    traffic = next(
        p
        for p in module.channel_models["Sionna Ray Tracing"]["params"]
        if p["name"] == "moving_cars"
    )
    for mode in ("single", "multi"):
        assert traffic["widget"][mode]["default"] == []
        assert traffic["widget"][mode]["empty_ok"] is True


# --- VRAM headroom between combinations ------------------------------------
#
# Dr.Jit hands no device memory back, so the solver child carries every
# combination's peak and the run has to end it *before* the next one starts.
# What `reclaim_solver_vram` adds over `release_gpu_worker` is that it says
# whether anything was actually released and then waits for the driver, so
# these two are what it must not get wrong: a release that freed nothing has
# to return at once (it used to log a release either way, and spinning here
# would cost the timeout on every combination), and a real one has to keep
# reading until the number stops rising.


class _Logger:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(str(message))


@pytest.mark.parametrize(
    ("reason", "retry"),
    [
        ("TypeError: object of type 'pickle.PickleBuffer' has no len()", False),
        ("MemoryError: out of memory while allocating host array", False),
        ("RuntimeError: CUDA_ERROR_OUT_OF_MEMORY", True),
        ("OutOfMemoryError: CUDA out of memory", True),
        ("RuntimeError: dr.while_loop(): encountered an exception (see above)", True),
        ("RuntimeError: dr.if_stmt(): encountered an exception (see above)", True),
    ],
)
def test_solver_vram_retry_only_for_possible_gpu_memory_failures(reason, retry):
    module = _load_cir_plugin_module()
    assert module._solver_vram.should_retry_solver_memory(reason) is retry


def test_reclaim_returns_at_once_when_nothing_was_released(monkeypatch):
    module = _load_cir_plugin_module()
    reads = []

    def _free(_device):
        reads.append(1)
        return 3 * 1024**3

    monkeypatch.setattr(module._solver_vram, "free_memory_bytes", _free)
    monkeypatch.setattr(module._solver_vram, "release_gpu_worker", lambda _group: False)
    monkeypatch.setattr(
        module._solver_vram, "time", SimpleNamespace(time=lambda: 0.0, sleep=lambda _s: None)
    )
    logger = _Logger()

    free = module.reclaim_solver_vram("grp", logger, "combo 7")

    assert free == 3 * 1024**3
    assert len(reads) == 1, "polled a card nothing was released from"
    assert "nothing to release" in logger.lines[0]


def test_reclaim_waits_for_the_memory_to_stop_coming_back(monkeypatch):
    module = _load_cir_plugin_module()
    # A child is joined before its CUDA context is gone, so the first read
    # after the release still shows the old number.
    readings = [2, 2, 9, 14, 20, 20, 20, 20, 20, 20]
    seen = []

    def _free(_device):
        value = readings[min(len(seen), len(readings) - 1)]
        seen.append(value)
        return value * 1024**3

    clock = [0.0]
    monkeypatch.setattr(module._solver_vram, "free_memory_bytes", _free)
    monkeypatch.setattr(module._solver_vram, "release_gpu_worker", lambda _group: True)
    monkeypatch.setattr(
        module._solver_vram,
        "time",
        SimpleNamespace(
            time=lambda: clock[0],
            sleep=lambda step: clock.__setitem__(0, clock[0] + step),
        ),
    )
    logger = _Logger()

    free = module.reclaim_solver_vram("grp", logger, "combo 7")

    assert free == 20 * 1024**3, "stopped reading while the card was refilling"
    assert clock[0] < module.VRAM_RECLAIM_TIMEOUT_S
    assert "2.0 → 20.0 GiB" in logger.lines[0]


def test_rt_scenario_selects_its_scene_and_flags_another(tmp_path):
    """A scenario picks the scene its walk was made on (a custom scene is
    written `dir/file.xml`, offered as an absolute path) and says so when
    the scene is changed by hand afterwards."""
    from pages import dynamic_scenario as ds
    from pages.scene_preview.scenes import discover_custom_scenes

    custom = discover_custom_scenes()
    if "kazan_center_v4/kazan_center_v4.xml" not in custom:
        pytest.skip("kazan_center_v4 scene not installed")
    rx = [[-140.0 + i, -4.0, 1.5] for i in range(3)]
    doc = {
        "scene_name": "kazan_center_v4/kazan_center_v4.xml",
        "tx_positions": [[-146.8, -4.89, 34.09]],
        "rx_positions": rx,
        "trajectory": {"segments": [{"rx_start_index": 0, "n_points": 3, "dt": 0.5, "tx_index": 0}]},
        "scenario": ds.build_scenario_block(
            name="s", bob_sha="b", eve_file=None, eve_sha=None,
            traffic_file=None, parked=None, clock={"dt": 0.5, "n_steps": 3},
        ),
    }
    path = tmp_path / "s_positions.json"
    path.write_text(json.dumps(doc))
    states = {
        CIR: {
            "config_0_model_type": RT_MODEL_INDEX,
            "config_0_position_source_single": 1,  # JSON File
            "config_0_pos_json": {"folder": str(tmp_path), "path": str(path)},
        }
    }
    at = run_app(["cir"], states, global_trigger=False, timeout=120)
    assert not at.exception, [e.value for e in at.exception]
    scene = at.selectbox(key=f"{CIR}_config_0_scene_name_single")
    assert ds.same_scene(
        scene.value, custom["kazan_center_v4/kazan_center_v4.xml"]
    )
    assert not any("Wrong scene" in e.value for e in at.error)

    scene.set_value("munich").run(timeout=120)
    assert any("Wrong scene" in e.value for e in at.error)
