"""Traffic snapshots must retain each solve's paths and physical clock."""

import importlib.util
from importlib.machinery import ModuleSpec, SourceFileLoader
from pathlib import Path
from typing import cast

import numpy as np

from pages.scene_preview.channel import RayTracingChannel


class FakeTrafficChannel:
    moving_cars_time_dt = 0.0
    moving_cars_time_offset_s = 2.0
    moving_cars_duplex_shift = True
    duplex_model = "Time Division Duplex"
    duplex_interval = 0.001
    duplex_evolution = "Doppler only (frozen geometry)"
    device_batching = "Disabled"

    def __init__(self):
        self.paths = None
        self.instants = []
        self.evolutions = []
        self.moving_cars_info = {}
        self.trace_diagnostics = {}

    def _place_moving_cars(self, instant):
        self.instants.append(instant)

    def compute_paths(self):
        self.paths = object()

    def _report_solve_progress(self, *args, **kwargs):
        pass

    # A snapshot run declares its passes before the first one starts, so
    # the bar counts the run rather than filling up once per instant.
    def _begin_solve_progress(self, passes, started=None):
        pass

    def vehicle_summary(self):
        return {"geometry_solves": self.moving_cars_info["geometry_solves"]}

    def __call__(self, **kwargs):
        step = len(self.evolutions)
        self.evolutions.append(self.duplex_evolution)
        width = 2 if step == 1 else 1
        a = np.full((2, 1, 1, 1, 1, width, 1), step + 1, np.complex64)
        tau = np.full((2, 1, 1, 1, 1, width), (step + 1) * 1e-9)
        self.valid_path_mask = np.ones(tau.shape, bool)
        self.path_interaction_chain = np.full(tau.shape, step, np.int64)
        self.path_interaction_depth = np.full(tau.shape, step, np.uint8)
        self.duplex_metadata = {"model": self.duplex_model, "motion": []}
        return a, tau


def test_traffic_snapshots_retrace_and_keep_per_time_delays(monkeypatch):
    snapshot_method = RayTracingChannel._traffic_snapshot_cir
    monkeypatch.setattr(
        RayTracingChannel, "__call__",
        lambda self, **kwargs: FakeTrafficChannel.__call__(self, **kwargs),
    )
    channel = FakeTrafficChannel()
    a, tau = snapshot_method(
        cast(RayTracingChannel, channel), batch_size=2, num_time_steps=3,
        sampling_frequency=3.0, rx_range=None,
    )

    np.testing.assert_allclose(channel.instants, [2.0, 2 + 1/3, 2 + 2/3])
    assert a.shape == tau.shape == (2, 1, 1, 1, 1, 2, 3)
    np.testing.assert_allclose(a[0, 0, 0, 0, 0, 0], [1, 2, 3])
    np.testing.assert_allclose(tau[0, 0, 0, 0, 0, 0], [1e-9, 2e-9, 3e-9])
    assert not np.any(channel.valid_path_mask[..., 1, 0])
    assert np.all(channel.valid_path_mask[..., 1, 1])
    assert channel.evolutions == ["Doppler + geometry recomputation"] * 3
    assert channel.duplex_evolution == "Doppler only (frozen geometry)"
    assert channel.duplex_metadata["traffic_time_step_s"] == 1/3
    assert channel.trace_diagnostics["vehicles"]["geometry_solves"] == 3


def test_time_varying_delay_reduction_uses_matching_frame():
    path = Path(__file__).resolve().parents[1] / "plugins/CIR-Generator/config.py"
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location("traffic_cir_config", path))
    module = importlib.util.module_from_spec(spec)
    cast(SourceFileLoader, spec.loader).exec_module(module)
    a = np.ones((1, 1, 1, 1, 1, 1, 2), np.complex64)
    tau = np.zeros_like(a.real)
    tau[..., 0] = 0.0
    tau[..., 1] = 0.5
    result = module._sum_over_paths(
        a, tau, 1, lambda delay: delay[..., :, None]
    )
    np.testing.assert_allclose(result[..., 0].ravel(), [0.0, 0.5])
