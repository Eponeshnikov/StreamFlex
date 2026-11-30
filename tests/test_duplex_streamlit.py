"""Streamlit AppTest coverage for every Sionna RT duplex branch."""

from __future__ import annotations

import unittest

from streamlit.testing.v1 import AppTest

HARNESS = r"""
import numpy as np
import streamlit as st
from pages.scene_preview.channel import RayTracingChannel


class Value:
    def __init__(self, value): self.value = np.asarray(value, dtype=float)
    def numpy(self): return self.value.reshape(3, 1)


class Device:
    def __init__(self, name, position):
        self.name = name
        self._position = Value(position)
        self._velocity = Value([0, 0, 0])
    @property
    def position(self): return self._position
    @position.setter
    def position(self, value): self._position = Value(value)
    @property
    def velocity(self): return self._velocity
    @velocity.setter
    def velocity(self, value): self._velocity = Value(value)


class Scene:
    def __init__(self, n_tx, n_rx):
        self.transmitters = {f"tx{i}": Device(f"tx{i}", [i, 0, 0]) for i in range(n_tx)}
        self.receivers = {f"rx{i}": Device(f"rx{i}", [10+i, 0, 0]) for i in range(n_rx)}
        self.synthetic_array = True
    def remove(self, name):
        self.transmitters.pop(name, None); self.receivers.pop(name, None)
    def add(self, device):
        target = self.transmitters if device.name.startswith("tx") else self.receivers
        target[device.name] = device


class Paths:
    def __init__(self, scene): self.scene = scene
    def cir(self, num_time_steps=1, reverse_direction=False, **kwargs):
        nr, nt = len(self.scene.receivers), len(self.scene.transmitters)
        marker = 2 if reverse_direction else 1
        a = np.full((nr, 1, nt, 1, 3, num_time_steps), marker, dtype=np.complex64)
        tau = np.zeros((nr, 1, nt, 1, 3), dtype=np.float32)
        tau[..., 0] = 1e-9
        tau[..., 1] = 2e-9
        tau[..., 2] = -1
        a[..., 2, :] = 0
        # One link has fewer valid paths, forcing cross-link zero padding.
        tau[0, :, 0, :, 1] = -1
        a[0, :, 0, :, 1, :] = 0
        return a, tau


model = st.selectbox("Duplex mode", [
    "Disabled", "Legacy Duplicate", "Time Division Duplex",
    # Legacy labels kept selectable here to cover snapshot-alias handling.
    "Reciprocal at Same Time", "Time-Separated Duplex",
])
evolution = st.selectbox("Duplex evolution", [
    "Doppler only (frozen geometry)",
    "Doppler + geometry recomputation",
    "Geometry recomputation from explicit positions (no Doppler)",
    # Legacy alias
    "Motion-aware position update + geometry recomputation",
])
batching = st.selectbox("Device batching", ["Disabled", "Manual", "Automatic"])
link_selection = st.selectbox("Link selection", [
    "All TX × RX combinations", "Pair by index", "Explicit pair list"
])
trajectory_positions = st.checkbox("Use trajectory positions with varying Z")
trajectory_velocities = st.checkbox("Use explicit trajectory velocities")
num_steps = st.number_input("Number of Time Steps", min_value=1, value=14)
duplex_interval = st.number_input("Duplex interval", value=0.01, format="%.6f")

c = RayTracingChannel.__new__(RayTracingChannel)
c.scene = Scene(3, 4)
c.paths = Paths(c.scene)
c.synthetic_array = True
c.normalize_delays = True
c.device_batching = batching
c.tx_batch_size = 1
c.rx_batch_size = 2
c.target_candidate_capacity_per_rx = 10
c.max_candidate_buffer_entries = 100
c.max_tx_per_batch = 2
c.max_rx_per_batch = 2
c.batching_safety_factor = 1.25
c.batch_memory_margin = 0.6
c.num_tx_ant = 1
c.num_rx_ant = 1
c.max_depth = 1
c.compute_los = True
c.compute_specular = True
c.compute_diffuse = False
c.compute_refraction = False
c.compute_diffraction = False
c.samples_per_src = 10
c.max_num_paths_per_src = 10
c.edge_diffraction = False
c.diffraction_lit_region = True
c.path_solver_seed = 1
c.convergence_test = True
c.link_selection = link_selection
c.explicit_pair_list = [(2, 1)]
c.duplex_model = model
c.duplex_interval = float(duplex_interval)
c.duplex_evolution = evolution
c.allow_trajectory_extrapolation = False
c.duplex_tx_positions = []
c.duplex_rx_positions = (
    [[10+i+0.5, 0, 100+i] for i in range(4)]
    if trajectory_positions else []
)
c.duplex_rx_velocities = (
    [[1.0, 1.0, 7.0] for _ in range(4)]
    if trajectory_velocities else []
)
c.random_rx_speed_min = 1.0
c.random_rx_speed_max = 1.0
c.random_rx_heading_min = 0.0
c.random_rx_heading_max = 0.0
c.random_rx_vertical_velocity = 0.0
c.velocity_seed = 7
c.tx_power_dbm = 44.0
c.rx_tx_power_dbm = 20.0

def fake_solve(steps, sampling_frequency, reverse=False):
    return (*Paths(c.scene).cir(num_time_steps=steps, reverse_direction=reverse), None)
c._solve_cir = fake_solve

try:
    a, tau = c(num_time_steps=int(num_steps), sampling_frequency=1e6)
    st.session_state.result = {
        "a_shape": list(a.shape), "tau_shape": list(tau.shape),
        "batch": int(a.shape[0]), "time": int(a.shape[-1]),
        "tau_min": float(tau.min()),
        "valid_shape": list(c.valid_path_mask.shape),
        "valid_counts": c.valid_path_mask.sum(axis=-1).tolist(),
        "side_order": c.duplex_metadata["side_order"],
        "side_powers": c.duplex_metadata["side_tx_power_dbm"],
        "motion": c.duplex_metadata.get("motion", []),
        "duplex_model_meta": c.duplex_metadata.get("model"),
        "actual_dt": c.duplex_metadata.get("actual_duplex_time_s"),
        "window_start": c.duplex_metadata.get("reverse_window_start_index"),
        "scene_restored": [d.position.numpy().reshape(-1).tolist() for d in c.scene.receivers.values()],
        "trace_diagnostics": getattr(c, "trace_diagnostics", {}),
    }
    st.success("generated")
except Exception as exc:
    st.exception(exc)
"""


UI_SCHEMA_HARNESS = r"""
import importlib.util
import streamlit as st
import pages.scene_preview.channel  # initializes the Mitsuba variant
spec = importlib.util.spec_from_file_location("cir_test_config", "plugins/CIR-Generator/config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)
st.session_state.ray_gen_names = [p["name"] for p in config.RAY_CIR_GEN_PARAMS]
for param in config.RAY_TRACING_PARAMS:
    if param.get("subsection") not in {"Duplex", "Duplex Motion", "TX Configuration"}:
        continue
    widget = param["widget"]["single"]
    kind = widget["type"]
    kwargs = dict(widget.get("kwargs", {}))
    default = widget.get("default")
    if kind == st.selectbox:
        options = kwargs.pop("options")
        st.selectbox(param["label"], options, index=options.index(default), **kwargs)
    elif kind == st.checkbox:
        st.checkbox(param["label"], value=default, **kwargs)
    elif kind == st.number_input:
        st.number_input(param["label"], value=default, **kwargs)
    elif kind == st.text_input:
        st.text_input(param["label"], value=default, **kwargs)
"""


VISUALIZER_HARNESS = r"""
import importlib.util
import numpy as np
import streamlit as st
import pages.scene_preview.channel  # initializes the Mitsuba variant
spec = importlib.util.spec_from_file_location("cir_vis_config", "plugins/CIR-Generator/config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

class Logger:
    def info(self, *a, **k): pass
    def debug(self, *a, **k): pass
class Plugin:
    logger = Logger()
    def create_widget(self, *pos, **kw):
        if "widget_type" in kw:
            widget_type = kw["widget_type"]; default_value = kw["default_value"]
            value_param = kw["value_param"]; args = kw["args"]
            widget_name = kw["widget_name"]
        else:
            widget_type, default_value, value_param, args = pos[1], pos[3], pos[4], pos[5]
            widget_name = pos[2]
        call_kwargs = dict(kw.get("kwargs") or {})
        call_kwargs.setdefault("key", widget_name)
        call_kwargs[value_param] = default_value
        return widget_type(*args, **call_kwargs)

a = np.ones((2, 1, 1, 1, 1, 1, 2), dtype=float)
item = {
    "config_info": {"parameters": {"duplex_model": "Time Division Duplex"}},
    "results": {
        "a": {"re": a, "im": np.zeros_like(a)},
        "tau": np.array([[[[[[1e-9, 0.0]]]]], [[[[[1e-9, 0.0]]]]]]),
        "valid_path_mask": np.array([[[[[[True, False]]]]], [[[[[True, False]]]]]]),
        "duplex_metadata": {"side_order": ["forward_ab", "reverse_ba"], "motion": [{"rx_index": 0, "position_t_plus_dt": [2, 0, 0], "velocity_t_plus_dt": [1, 0, 0]}]},
        "additional": {
            "cfr_analysis": {"h_freq": {"re": np.ones((2,1,1,1,1,1,4)), "im": np.zeros((2,1,1,1,1,1,4))}, "freq": np.arange(4)},
            "taps_analysis": {"re": np.ones((2,1,1,1,1,1,4)), "im": np.zeros((2,1,1,1,1,1,4))},
        },
    },
}
config.base_cir_visualizer(Plugin(), 0, [item], None, st.container())
config.viz_cfr(Plugin(), 1, [item], None, st.container())
config.viz_taps(Plugin(), 2, [item], None, st.container())
"""


TRAJECTORY_DUPLEX_HARNESS = r"""
import importlib.util
import numpy as np
import streamlit as st
import pages.scene_preview.channel  # initializes the Mitsuba variant

spec = importlib.util.spec_from_file_location("cir_trajectory_config", "plugins/CIR-Generator/config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

# Two duplex directions, three trajectory positions, two padded paths.
a = np.zeros((2, 3, 1, 1, 1, 2, 1), complex)
tau = np.full((2, 3, 1, 1, 1, 2), -1.0)
for b in range(2):
    for r in range(3):
        a[b, r, 0, 0, 0, 0, 0] = (b + 1) * (r + 1)
        tau[b, r, 0, 0, 0, 0] = r * 1e-9
meta = np.zeros((2, 3, 1, 1, 1, 8))
out_a, out_tau, out_meta = config.transfer_rx_axis_to_time(a, tau, meta)
st.session_state.result = {
    "a_shape": list(out_a.shape), "tau_shape": list(out_tau.shape),
    "meta_shape": list(out_meta.shape), "padding_min": float(out_tau.min()),
    "forward": out_a[0, 0, 0, 0, 0, :, :].sum(axis=0).real.tolist(),
    "reverse": out_a[1, 0, 0, 0, 0, :, :].sum(axis=0).real.tolist(),
}
st.success("trajectory duplex transferred")
"""


PLUGIN_TRANSFER_HARNESS = r"""
import importlib.util
import numpy as np
import streamlit as st
import pages.scene_preview.channel  # initializes the Mitsuba variant

spec = importlib.util.spec_from_file_location("cir_plugin_transfer", "plugins/CIR-Generator/plugin.py")
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)

a = np.ones((2, 2, 1, 1, 1, 1, 1), complex)
tau = np.zeros((2, 2, 1, 1, 1, 1))
out_a, out_tau, _ = plugin.transfer_rx_axis_to_time(a, tau)
st.session_state.result = [list(out_a.shape), list(out_tau.shape)]
"""


class DuplexAppTest(unittest.TestCase):
    def run_case(
        self,
        model,
        evolution="Doppler only (frozen geometry)",
        batching="Disabled",
        link_selection="All TX × RX combinations",
        trajectory_positions=False,
        trajectory_velocities=False,
        num_steps=None,
        duplex_interval=None,
    ):
        app = AppTest.from_string(HARNESS).run(timeout=30)
        app.selectbox[0].select(model)
        app.selectbox[1].select(evolution)
        app.selectbox[2].select(batching)
        app.selectbox[3].select(link_selection)
        app.checkbox[0].set_value(trajectory_positions)
        app.checkbox[1].set_value(trajectory_velocities)
        if num_steps is not None:
            app.number_input[0].set_value(num_steps)
        if duplex_interval is not None:
            app.number_input[1].set_value(duplex_interval)
        app.run(timeout=30)
        self.assertEqual(
            list(app.exception), [], [x.value for x in app.exception]
        )
        return app.session_state["result"]

    def test_disabled(self):
        result = self.run_case("Disabled")
        self.assertEqual(result["batch"], 1)
        self.assertEqual(result["time"], 14)

    def test_legacy_duplicate(self):
        result = self.run_case("Legacy Duplicate")
        self.assertEqual(result["batch"], 2)
        self.assertEqual(
            result["side_order"], ["forward_ab", "legacy_duplicate"]
        )

    def test_time_division_keeps_time_series_per_direction(self):
        result = self.run_case("Time Division Duplex", batching="Manual")
        self.assertEqual(result["batch"], 2)
        self.assertEqual(result["time"], 14)
        self.assertEqual(result["a_shape"][1:5], [4, 1, 3, 1])
        # Δt = 0.01 at fs = 1e6 → the reverse window starts 10000 grid
        # points after the forward window.
        self.assertEqual(result["window_start"], 10000)
        self.assertAlmostEqual(result["actual_dt"], 0.01)
        self.assertEqual(result["side_powers"], [[44.0] * 3, [20.0] * 4])
        self.assertTrue(
            result["trace_diagnostics"]["convergence_test"]["enabled"]
        )
        self.assertFalse(
            result["trace_diagnostics"]["convergence_test"][
                "possible_candidate_saturation"
            ]
        )

    def test_time_division_zero_dt_is_reciprocal_same_time(self):
        result = self.run_case("Time Division Duplex", duplex_interval=0.0)
        self.assertEqual(result["batch"], 2)
        self.assertEqual(result["time"], 14)
        self.assertEqual(result["window_start"], 0)
        self.assertEqual(result["actual_dt"], 0.0)
        self.assertEqual(
            result["side_order"], ["forward_ab_t0", "reverse_ba_t_plus_dt"]
        )

    def test_legacy_mode_labels_normalize_to_time_division(self):
        # Old "Reciprocal at Same Time" ⇒ Time Division Duplex with Δt = 0.
        reciprocal = self.run_case(
            "Reciprocal at Same Time", batching="Manual"
        )
        self.assertEqual(
            reciprocal["duplex_model_meta"], "Time Division Duplex"
        )
        self.assertEqual(reciprocal["actual_dt"], 0.0)
        self.assertEqual(reciprocal["batch"], 2)
        # Old "Time-Separated Duplex" ⇒ Time Division Duplex keeping Δt.
        separated = self.run_case("Time-Separated Duplex")
        self.assertEqual(
            separated["duplex_model_meta"], "Time Division Duplex"
        )
        self.assertAlmostEqual(separated["actual_dt"], 0.01)

    def test_time_division_single_snapshot_uses_dt_grid(self):
        result = self.run_case("Time Division Duplex", num_steps=1)
        self.assertEqual(result["batch"], 2)
        self.assertEqual(result["time"], 1)
        self.assertEqual(result["window_start"], 1)
        self.assertAlmostEqual(result["actual_dt"], 0.01)

    def test_time_division_frozen_for_all_batch_modes(self):
        for batching in ("Disabled", "Manual", "Automatic"):
            with self.subTest(batching=batching):
                result = self.run_case(
                    "Time Division Duplex", batching=batching
                )
                self.assertEqual(result["batch"], 2)
                self.assertEqual(result["time"], 14)
                self.assertEqual(result["tau_min"], -1.0)

    def test_explicit_trajectory_velocities_reach_doppler_motion(self):
        result = self.run_case(
            "Time Division Duplex",
            trajectory_velocities=True,
        )
        self.assertEqual(len(result["motion"]), 4)
        self.assertTrue(
            all(
                row["motion_source"] == "trajectory_interpolation"
                for row in result["motion"]
            )
        )
        # XY comes from the passed velocity; the vertical component is
        # overridden by the (zero) vertical-velocity control.
        self.assertTrue(
            all(
                row["velocity_t_plus_dt"] == [1.0, 1.0, 0.0]
                for row in result["motion"]
            )
        )

    def test_time_division_motion_recomputes_and_restores(self):
        result = self.run_case(
            "Time Division Duplex",
            "Doppler + geometry recomputation",
            "Manual",
        )
        self.assertEqual(result["time"], 14)
        self.assertEqual(len(result["motion"]), 4)
        self.assertTrue(
            all(
                row["motion_source"] == "random_ui" for row in result["motion"]
            )
        )
        self.assertTrue(
            all(row["displacement_m"] <= 0.0100001 for row in result["motion"])
        )
        self.assertTrue(
            all(
                row["vertical_displacement_m"] == 0 for row in result["motion"]
            )
        )
        self.assertEqual(
            result["scene_restored"],
            [
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [13.0, 0.0, 0.0],
            ],
        )

    def test_legacy_motion_aware_alias_still_recomputes(self):
        result = self.run_case(
            "Time-Separated Duplex",
            "Motion-aware position update + geometry recomputation",
            "Manual",
        )
        self.assertEqual(len(result["motion"]), 4)
        self.assertTrue(
            all(
                row["motion_source"] == "random_ui" for row in result["motion"]
            )
        )
        self.assertEqual(
            result["scene_restored"],
            [
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [13.0, 0.0, 0.0],
            ],
        )

    def test_time_division_explicit_positions_recomputes_and_restores(self):
        result = self.run_case(
            "Time Division Duplex",
            "Geometry recomputation from explicit positions (no Doppler)",
            trajectory_positions=True,
        )
        self.assertEqual(result["time"], 14)
        self.assertEqual(
            result["scene_restored"],
            [
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
                [13.0, 0.0, 0.0],
            ],
        )

    def test_padding_uses_zero_and_mask_tracks_paths(self):
        result = self.run_case("Time Division Duplex", duplex_interval=0.0)
        self.assertEqual(result["tau_min"], -1.0)
        self.assertEqual(result["valid_shape"], result["tau_shape"])

    def test_zero_vertical_velocity_overrides_trajectory_z(self):
        result = self.run_case(
            "Time Division Duplex",
            "Doppler + geometry recomputation",
            trajectory_positions=True,
        )
        self.assertTrue(
            all(
                row["vertical_displacement_m"] == 0 for row in result["motion"]
            )
        )
        self.assertTrue(
            all(row["position_t_plus_dt"][2] == 0 for row in result["motion"])
        )

    def test_link_selection_variants(self):
        paired = self.run_case(
            "Time Division Duplex",
            link_selection="Pair by index",
            duplex_interval=0.0,
        )
        explicit = self.run_case(
            "Time Division Duplex",
            link_selection="Explicit pair list",
            duplex_interval=0.0,
        )
        paired_counts = __import__("numpy").asarray(paired["valid_counts"])
        explicit_counts = __import__("numpy").asarray(explicit["valid_counts"])
        self.assertEqual(
            int((paired_counts > 0).sum()), 6
        )  # 3 links × 2 directions
        self.assertEqual(
            int((explicit_counts > 0).sum()), 2
        )  # 1 link × 2 directions

    def test_actual_duplex_ui_exposes_all_three_models(self):
        app = AppTest.from_string(UI_SCHEMA_HARNESS).run(timeout=60)
        self.assertEqual(
            list(app.exception), [], [x.value for x in app.exception]
        )
        labels = [widget.label for widget in app.text_input]
        self.assertIn("TX positions at t+Δt", labels)
        self.assertIn("RX positions at t+Δt", labels)
        mode = next(x for x in app.selectbox if x.label == "Duplex mode")
        self.assertEqual(
            mode.options,
            ["Disabled", "Legacy Duplicate", "Time Division Duplex"],
        )
        evolution = next(
            x for x in app.selectbox if x.label == "Duplex evolution"
        )
        self.assertEqual(
            evolution.options,
            [
                "Doppler only (frozen geometry)",
                "Doppler + geometry recomputation",
                "Geometry recomputation from explicit positions (no Doppler)",
            ],
        )
        self.assertNotIn("batch_size", app.session_state["ray_gen_names"])
        self.assertTrue(
            any(x.label == "RX transmit power, dBm" for x in app.number_input)
        )

    def test_actual_visualizer_exposes_duplex_direction_and_motion(self):
        """All three views offer both directions; only one of them asks.

        The CIR view keeps its selector because its stacking is opt-in per
        visualization type; the taps and CFR views stack by default and
        render no selector while they do — there would be nothing left for
        it to pick.
        """
        app = AppTest.from_string(VISUALIZER_HARNESS).run(timeout=60)
        self.assertEqual(
            list(app.exception), [], [x.value for x in app.exception]
        )
        directions = [
            x for x in app.selectbox if x.label.startswith("Duplex direction")
        ]
        self.assertEqual(len(directions), 1)
        self.assertTrue(
            all(x.options == ["TX → RX", "RX → TX"] for x in directions)
        )
        stacked = [
            x
            for x in app.checkbox
            if x.label == "Show both duplex directions (stacked)"
        ]
        self.assertEqual(len(stacked), 3)
        self.assertTrue(all(x.value for x in stacked))
        self.assertGreaterEqual(len(app.dataframe), 1)
        ray_metrics = [
            x for x in app.metric if x.label == "Rays in selected CIR"
        ]
        self.assertEqual(len(ray_metrics), 1)
        self.assertEqual(ray_metrics[0].value, "1")

    def test_trajectory_rx_axis_and_duplex_batch_coexist(self):
        app = AppTest.from_string(TRAJECTORY_DUPLEX_HARNESS).run(timeout=60)
        self.assertEqual(
            list(app.exception), [], [x.value for x in app.exception]
        )
        result = app.session_state["result"]
        self.assertEqual(result["a_shape"][0], 2)
        self.assertEqual(result["a_shape"][1], 1)
        self.assertEqual(result["a_shape"][-1], 3)
        self.assertEqual(result["meta_shape"], [2, 1, 1, 1, 1, 3, 8])
        self.assertEqual(result["forward"], [1.0, 2.0, 3.0])
        self.assertEqual(result["reverse"], [2.0, 4.0, 6.0])

    def test_plugin_uses_unshadowed_trajectory_transfer_helper(self):
        app = AppTest.from_string(PLUGIN_TRANSFER_HARNESS).run(timeout=60)
        self.assertEqual(
            list(app.exception), [], [x.value for x in app.exception]
        )
        a_shape, tau_shape = app.session_state["result"]
        self.assertEqual(a_shape[0:2], [2, 1])
        self.assertEqual(a_shape[-1], 2)
        self.assertEqual(tau_shape[0:2], [2, 1])


class PathsCirSeriesTest(unittest.TestCase):
    def test_single_snapshot_applies_absolute_doppler_phase(self):
        import numpy as np

        from pages.scene_preview.path_series import paths_cir_series

        class FakePaths:
            doppler = np.array([[[2.0]]])

            def cir(self, num_time_steps=1, reverse_direction=False, **kw):
                return (
                    np.ones((1, 1, 1, 1, 1, 1), complex),
                    np.zeros((1, 1, 1, 1, 1)),
                )

        a, _ = paths_cir_series(
            FakePaths(), 1, 3.0, False, True, time_offset_s=0.125
        )
        np.testing.assert_allclose(a.ravel(), [1j], atol=1e-12)

    def test_reverse_time_series_uses_transposed_doppler(self):
        # Sionna 2.0.1 regression: Paths.cir(reverse_direction=True,
        # num_time_steps>1) broadcasts device axes (rx × rx). The wrapper
        # must request only the t=0 reverse snapshot and apply the
        # (direction-independent) per-path Doppler itself, transposed onto
        # the exchanged reverse axis layout.
        import numpy as np

        from pages.scene_preview.path_series import paths_cir_series

        class FakePaths:
            # Forward layout (synthetic array): [rx=2, tx=1, paths=1].
            doppler = np.array([[[10.0]], [[20.0]]])

            def cir(self, num_time_steps=1, reverse_direction=False, **kw):
                assert reverse_direction
                # The workaround must never ask Sionna for a reverse series.
                assert num_time_steps == 1
                # Reverse output: device axes exchanged [tx, txa, rx, rxa, P, T].
                a = np.ones((1, 1, 2, 1, 1, 1), complex)
                tau = np.zeros((1, 1, 2, 1, 1))
                return a, tau

        a, tau = paths_cir_series(FakePaths(), 4, 100.0, True, True)
        self.assertEqual(a.shape, (1, 1, 2, 1, 1, 4))
        self.assertEqual(tau.shape, (1, 1, 2, 1, 1))
        t = np.arange(4) / 100.0
        np.testing.assert_allclose(
            a[0, 0, 0, 0, 0], np.exp(2j * np.pi * 10.0 * t), atol=1e-12
        )
        np.testing.assert_allclose(
            a[0, 0, 1, 0, 0], np.exp(2j * np.pi * 20.0 * t), atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
