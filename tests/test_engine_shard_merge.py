"""Sharded CIR merge must survive a window with no path geometry.

The neutral workers build their annotations with ``pack_path_rows``, which
omits ``path_points``/``path_angles`` entirely when none of a window's rows
carry geometry. A window that found no paths is exactly that case, so the
merge sees geometry in some shards and not in others. That must not erase
the geometry of the windows that do have it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugins" / "CIR-Generator"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(
        f"test_shard_merge_{name}", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rt_channel = _load("rt_channel", PLUGIN_DIR / "rt_channel.py")
engine_common = _load(
    "engine_common", PLUGIN_DIR / "engines" / "engine_common.py"
)


def _window(rows, num_rx, first_rx):
    packed = engine_common.pack_path_rows(rows, num_tx=1, num_rx=num_rx)
    annotations = {
        "path_interaction_chain": packed["path_interaction_chain"],
        "path_interaction_depth": packed["path_interaction_depth"],
        "interaction_encoding": {"nibble_bits": 4},
    }
    for key in ("path_points", "path_angles"):
        if key in packed:
            annotations[key] = packed[key]
    meta = np.full((1, num_rx, 1, 1, 1, 8), float(first_rx))
    return (
        packed["a"],
        packed["tau"],
        meta,
        packed["valid_path_mask"],
        {"side_order": ["forward_ab"]},
        {},
        annotations,
    )


def _row(rx, tau, amp, vertices=None):
    row = {"tx": 0, "rx": rx, "tau": tau, "amp": amp}
    if vertices is not None:
        row["vertices"] = vertices
        row.update(theta_t=0.1, phi_t=0.2, theta_r=0.3, phi_r=0.4)
    return row


def test_a_window_without_geometry_does_not_drop_the_run_geometry():
    with_geometry = _window(
        [
            _row(
                0,
                10e-9,
                1 + 2j,
                vertices=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            )
        ],
        num_rx=1,
        first_rx=0,
    )
    without_geometry = _window(
        [
            _row(0, 20e-9, 0.5j),
            _row(0, 30e-9, 0.25),
        ],
        num_rx=1,
        first_rx=1,
    )
    assert "path_points" not in without_geometry[6]
    assert "path_angles" not in without_geometry[6]

    merged = rt_channel.merge_cir_shards(
        [
            (with_geometry, (0, 1)),
            (without_geometry, (1, 2)),
        ]
    )
    annotations = merged[6]
    points = annotations["path_points"]
    angles = annotations["path_angles"]

    # The widest window found two paths; the other one is padded into that
    # width with the same NaN slots the packer uses for empty geometry.
    assert points.shape == (1, 2, 1, 1, 1, 2, 16, 3)
    assert angles.shape == (1, 2, 1, 1, 1, 2, 4)
    np.testing.assert_array_equal(
        points[0, 0, 0, 0, 0, 0, :2], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )
    np.testing.assert_allclose(angles[0, 0, 0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
    # A padded path slot in the window that had geometry is not a path.
    assert np.isnan(points[0, 0, 0, 0, 0, 1]).all()
    assert np.isnan(angles[0, 0, 0, 0, 0, 1]).all()
    # The window that reported no geometry gets empty, not stale, slots.
    assert np.isnan(points[0, 1]).all()
    assert np.isnan(angles[0, 1]).all()
    # The actual paths and their masks still line up.
    assert merged[0][0, 1, 0, 0, 0, 0, 0] == 0.5j
    assert merged[1][0, 1, 0, 0, 0, 0] == 20e-9
    assert merged[3][0, 1, 0, 0, 0, 0]
    assert not merged[3][0, 0, 0, 0, 0, 1]


def test_geometry_stays_absent_when_no_window_has_it():
    first = _window([_row(0, 10e-9, 1.0)], num_rx=1, first_rx=0)
    second = _window([_row(0, 20e-9, 0.5)], num_rx=1, first_rx=1)

    annotations = rt_channel.merge_cir_shards(
        [(first, (0, 1)), (second, (1, 2))]
    )[6]

    # No geometry anywhere is the existing no-geometry semantics: do not
    # allocate a run-sized NaN array just because the merge ran.
    assert "path_points" not in annotations
    assert "path_angles" not in annotations
