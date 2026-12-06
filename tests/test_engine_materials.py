"""Focused CPU tests for the engine material adapters."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "plugins" / "CIR-Generator" / "engines"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ENGINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scene_export = _load("materials_scene_export", "scene_export.py")
differt_worker = _load("materials_differt_worker", "differt_worker.py")
witwin_worker = _load("materials_witwin_worker", "witwin_worker.py")


class _Array:
    def __init__(self, value):
        self._value = np.asarray(value)

    def numpy(self):
        return self._value


class _Shape:
    def __init__(self, name, vertices, faces, bsdf):
        self._name = name
        self._vertices = np.asarray(vertices, dtype=np.float64)
        self._faces = np.asarray(faces, dtype=np.int32)
        self._bsdf = bsdf

    def id(self):
        return self._name

    def vertex_count(self):
        return len(self._vertices)

    def face_count(self):
        return len(self._faces)

    def vertex_positions_buffer(self):
        return _Array(self._vertices)

    def faces_buffer(self):
        return _Array(self._faces)

    def bsdf(self):
        return self._bsdf


def _bsdf(**overrides):
    values = {
        "name": "wall",
        "relative_permittivity": 2.0,
        "conductivity": 0.01,
        "thickness": 0.0,
        "scattering_coefficient": 0.1,
        "xpd_coefficient": 0.05,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _scene(*shapes):
    return SimpleNamespace(
        mi_scene=SimpleNamespace(shapes=lambda: list(shapes))
    )


_TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
_FACE = np.array([[0, 1, 2]], dtype=np.int32)


def test_material_key_separates_scattering_and_xpd():
    material = {
        "name": "wall",
        "eps_r": 2.0,
        "sigma_e": 0.01,
        "thickness_m": 0.0,
        "scattering_coefficient": 0.1,
        "xpd_coefficient": 0.05,
        "is_pec": False,
    }
    scattering = {**material, "scattering_coefficient": 0.9}
    xpd = {**material, "xpd_coefficient": 0.5}

    assert scene_export._material_key(material) == (
        scene_export._material_key(dict(material))
    )
    assert scene_export._material_key(material) != scene_export._material_key(
        scattering
    )
    assert scene_export._material_key(material) != scene_export._material_key(
        xpd
    )


def test_shape_material_uses_neutral_defaults_without_attributes():
    material = scene_export._shape_material(
        SimpleNamespace(name="plain"), 2.5e9
    )

    assert material["name"] == "plain"
    assert material["eps_r"] == 1.0
    assert material["sigma_e"] == 0.0
    assert material["thickness_m"] == 0.0
    assert material["scattering_coefficient"] == 0.0
    assert material["xpd_coefficient"] == 0.0
    assert material["is_pec"] is False


def test_export_keeps_same_name_materials_that_differ_only_in_coefficients():
    scene = _scene(
        _Shape("a", _TRIANGLE, _FACE, _bsdf()),
        _Shape("b", _TRIANGLE, _FACE, _bsdf(scattering_coefficient=0.9)),
    )

    vertices, faces, face_material, materials, _ = (
        scene_export.export_loaded_scene(scene, frequency_hz=2.5e9)
    )

    assert len(vertices) == 6
    assert faces.shape == (2, 3)
    assert [item["name"] for item in materials] == ["wall", "wall"]
    assert [item["scattering_coefficient"] for item in materials] == [
        0.1,
        0.9,
    ]
    assert face_material.tolist() == [0, 1]


def test_export_still_merges_identical_materials():
    scene = _scene(
        _Shape("a", _TRIANGLE, _FACE, _bsdf()),
        _Shape("b", _TRIANGLE, _FACE, _bsdf()),
    )

    _, _, face_material, materials, _ = scene_export.export_loaded_scene(
        scene, frequency_hz=2.5e9
    )

    assert len(materials) == 1
    assert face_material.tolist() == [0, 0]


def test_differt_names_are_unique_for_duplicate_material_names():
    names = differt_worker._unique_material_names(
        [
            {"name": "concrete"},
            {"name": "concrete"},
            {"name": "metal"},
            {"name": "concrete#2"},
        ]
    )

    assert names == ("concrete", "concrete#2", "metal", "concrete#2#2")
    assert len(set(names)) == len(names)


def test_witwin_zero_thickness_uses_native_default_and_is_flagged():
    assert witwin_worker._thickness_for_native({"thickness_m": 0.0}, 0.1) == (
        0.1,
        True,
    )
    assert witwin_worker._thickness_for_native({}, 0.1) == (0.1, True)
    assert witwin_worker._thickness_for_native({"thickness_m": 0.02}, 0.1) == (
        0.02,
        False,
    )


def test_witwin_native_material_rejects_zero_thickness():
    core = pytest.importorskip("witwin.core")

    with pytest.raises(ValueError, match="thickness_m must be > 0"):
        core.PhysicalMaterial(thickness_m=0.0)

    default = (
        inspect.signature(core.PhysicalMaterial)
        .parameters["thickness_m"]
        .default
    )
    assert float(default) > 0
