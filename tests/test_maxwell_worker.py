"""Focused regression for WiTwin Maxwell port placement.

The fragment builder used to snap port coordinates to ``round(value / dl)``.
Maxwell's public preparation path instead distributes ``ceil(span / dl)``
cells across the declared domain with ``linspace``.  A span that is one float
ulp above an integer therefore gains an extra cell and a slightly smaller
spacing, so the guessed coordinates are off-grid and ``compile_ports`` fails.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "plugins" / "CIR-Generator" / "engines"


def _load_worker():
    spec = importlib.util.spec_from_file_location(
        "test_maxwell_worker_module", ENGINE_DIR / "maxwell_worker.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


worker = _load_worker()


def test_ports_follow_the_prepared_yee_grid_not_the_nominal_cell_size():
    pytest.importorskip("witwin.maxwell")
    import torch
    import witwin.maxwell as mw

    request = {
        "frequency_hz": 2.5e9,
        "tx": [[-1.5, -1.0, 1.3]],
        "rx": [[-0.6, -0.2, 1.3]],
        "maxwell_cell_size_m": 0.05,
        "maxwell_margin_m": 0.2,
        "maxwell_pml_layers": 4,
    }
    estimate = worker.estimate_resources(request)
    # Reproduced span: 0 - (-1.2) = 1.2000000000000002 m, so Maxwell
    # prepares 25 y cells of 0.048 m instead of 24 cells of 0.05 m.
    assert estimate["domain_low"][1] == pytest.approx(-1.2)
    assert estimate["domain_high"][1] == pytest.approx(0.0)
    assert estimate["grid_shape"][1] == 25 + 2 * 4

    bounds = tuple(
        (estimate["domain_low"][axis], estimate["domain_high"][axis])
        for axis in range(3)
    )
    domain = mw.Domain(bounds=bounds)
    grid = mw.GridSpec.uniform(estimate["cell_size_m"])
    boundary = mw.BoundarySpec.pml(num_layers=estimate["pml_layers"])
    axes = worker._resolve_grid_axes(
        mw, domain=domain, grid=grid, boundary=boundary
    )
    y_nodes, _ = axes["y"]
    assert y_nodes.size == 25 + 2 * 4 + 1
    assert not np.isclose(y_nodes, -1.0, rtol=0.0, atol=1e-12).any()
    nearest = float(y_nodes[np.argmin(np.abs(y_nodes - (-1.0)))])
    assert nearest == pytest.approx(-1.008)

    ports, snapped = worker._lumped_ports(
        mw,
        torch,
        (
            ("p1", np.asarray(request["tx"][0], dtype=float)),
            ("p2", np.asarray(request["rx"][0], dtype=float)),
        ),
        axes,
    )
    assert snapped[0][1] == pytest.approx(-1.008)
    assert snapped[1][1] == pytest.approx(-0.192)

    scene = mw.Scene(
        domain=domain,
        grid=grid,
        boundary=boundary,
        ports=tuple(ports),
    )
    prepared = mw.scene.prepare_scene(scene, device="cpu")
    compiled = mw.compiler.compile_ports(prepared, device="cpu")
    assert [port.port_name for port in compiled] == ["p1", "p2"]
