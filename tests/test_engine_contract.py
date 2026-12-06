"""Unit tests for the engine-neutral scene export and path packing."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "plugins" / "CIR-Generator" / "engines"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        f"test_engine_{name}", ENGINE_DIR / filename
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scene_export = _load("scene_export", "scene_export.py")
engine_common = _load("engine_common", "engine_common.py")


def test_scene_export_room_is_metres_and_keeps_materials(tmp_path):
    from sionna import rt

    scene = rt.load_scene(
        str(
            ROOT
            / "sionna-scenes/measured/indoor/room_1405_gscan/room_gscan_A.xml"
        )
    )
    npz_path, json_path = scene_export.write_neutral_scene(
        str(tmp_path / "room"), scene, frequency_hz=2.5e9, scene_name="room"
    )
    vertices, faces, face_material, metadata = scene_export.load_neutral_scene(
        npz_path, json_path
    )
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.shape[1] == 3
    assert len(face_material) == len(faces)
    assert metadata["units"]["length"] == "m"
    assert metadata["frequency_hz"] == 2.5e9
    names = {item["name"] for item in metadata["materials"]}
    assert {"concrete", "metal", "glass"} <= names
    metal = next(item for item in metadata["materials"] if item["name"] == "metal")
    assert metal["is_pec"] is True
    # The room is a few metres across, not a unit-cube placeholder.
    assert 5.0 < (vertices.max(axis=0) - vertices.min(axis=0)).max() < 20.0


def test_pack_paths_pads_links_and_encodes_interactions():
    rows = [
        {"tx": 0, "rx": 0, "tau": 10e-9, "amp": 1 + 0j, "interactions": []},
        {
            "tx": 0,
            "rx": 0,
            "tau": 20e-9,
            "amp": 0.5j,
            "interactions": np.array(["reflection", "diffraction"]),
            "vertices": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0]]),
        },
        {
            "tx": 1,
            "rx": 1,
            "tau": 30e-9,
            "amp": 0.25,
            "interactions": ["transmission"],
        },
    ]
    packed = engine_common.pack_path_rows(rows, num_tx=2, num_rx=2)
    assert packed["a"].shape == (1, 2, 1, 2, 1, 2, 1)
    assert packed["tau"].shape == (1, 2, 1, 2, 1, 2)
    assert packed["valid_path_mask"].shape == packed["tau"].shape
    assert packed["tau"][0, 0, 0, 0, 0, 1] == 20e-9
    assert packed["tau"][0, 1, 0, 1, 0, 0] == 30e-9
    assert packed["tau"][0, 1, 0, 0, 0, 0] == -1.0
    # 0x81 = reflection (1) at depth 0, diffraction (8) at depth 1.
    assert packed["path_interaction_chain"][0, 0, 0, 0, 0, 1] == 0x81
    assert packed["path_interaction_chain"][0, 0, 0, 0, 0, 0] == 0
    assert packed["path_interaction_chain"][0, 1, 0, 1, 0, 0] == 4
    np.testing.assert_array_equal(
        packed["path_points"][0, 0, 0, 0, 0, 1, :4], rows[1]["vertices"],
    )


def test_unknown_interaction_rejected_instead_of_encoding_as_line_of_sight():
    with pytest.raises(ValueError, match="Unknown ray interaction"):
        engine_common.encode_interactions(["unknown"])


def test_pack_paths_drops_invalid_rows():
    rows = [
        {"tx": 0, "rx": 0, "tau": float("nan"), "amp": 1.0},
        {"tx": 0, "rx": 0, "tau": -1.0, "amp": 1.0},
        {"tx": 0, "rx": 0, "tau": 1e-9, "amp": complex("nan")},
    ]
    packed = engine_common.pack_path_rows(rows, num_tx=1, num_rx=1)
    assert packed["a"].shape[-2:] == (1, 1)
    assert not packed["valid_path_mask"].any()


def test_differt_rejects_patterns_and_polarizations_it_cannot_map():
    differt_worker = _load("differt_worker", "differt_worker.py")
    differt_worker._check_pattern("iso")
    differt_worker._check_pattern("isotropic")
    for unsupported in ("dipole", "hw_dipole", "tr38901"):
        with pytest.raises(ValueError, match="native Jones input"):
            differt_worker._check_pattern(unsupported)
    assert differt_worker._polarization("V") == "V"
    assert differt_worker._polarization("H") == "H"
    with pytest.raises(ValueError):
        differt_worker._polarization("VH")


def test_external_engines_use_the_project_interpreter():
    """One uv environment: no per-engine .venv may come back."""
    import sys

    external = _load("external", "external.py")
    for name in external.ENGINE_SPECS:
        assert external.engine_python(name) == Path(sys.executable)


def test_pack_paths_does_not_allocate_geometry_it_has_none():
    rows = [{"tx": 0, "rx": 0, "tau": 1e-9, "amp": 1.0}]
    packed = engine_common.pack_path_rows(rows, num_tx=1, num_rx=1)
    assert packed["a"].dtype == np.complex64
    assert "path_points" not in packed
    assert "path_angles" not in packed


def test_path_annotations_keep_component_axes_when_rx_moves_to_time():
    plugin_dir = ROOT / "plugins" / "CIR-Generator"
    spec = importlib.util.spec_from_file_location(
        "test_engine_payload", plugin_dir / "payload.py"
    )
    assert spec is not None and spec.loader is not None
    payload = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = payload
    spec.loader.exec_module(payload)

    tau_like = np.zeros((1, 3, 1, 2, 1, 4))
    points = np.zeros((1, 3, 1, 2, 1, 4, 5, 3))
    angles = np.zeros((1, 3, 1, 2, 1, 4, 4))
    tau_like[0, 1, 0, 0, 0, 0] = 11.0
    points[0, 1, 0, 0, 0, 0, 0, 0] = 7.0
    points[0, 2, 0, 0, 0, 0, 0, 1] = 9.0
    angles[0, 1, 0, 0, 0, 0, 2] = 3.0
    swapped = payload._swap_path_annotations(
        {"chain": tau_like, "points": points, "angles": angles}
    )
    assert swapped["chain"].shape == (1, 1, 1, 2, 1, 4, 3)
    # R moves right after P; the interaction-point and coordinate axes stay.
    assert swapped["points"].shape == (1, 1, 1, 2, 1, 4, 3, 5, 3)
    assert swapped["angles"].shape == (1, 1, 1, 2, 1, 4, 3, 4)
    # Values, not just shapes: RX index 1 keeps its own path/coordinate.
    assert swapped["chain"][0, 0, 0, 0, 0, 0, 1] == 11.0
    assert swapped["points"][0, 0, 0, 0, 0, 0, 1, 0, 0] == 7.0
    assert swapped["points"][0, 0, 0, 0, 0, 0, 2, 0, 1] == 9.0
    assert swapped["angles"][0, 0, 0, 0, 0, 0, 1, 2] == 3.0
