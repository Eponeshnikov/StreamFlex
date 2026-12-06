"""GPU smoke tests for the alternative engines.

The engines share the project's uv environment and run in one-shot child
processes.  These tests are skipped when an engine package is missing.  They
use a real room scene so the same neutral export, material tables and worker
protocol are exercised, but ask for LoS only: the analytic Friis value is
then an independent check of units, power normalization and delay.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "plugins" / "CIR-Generator" / "engines"
ROOM = (
    ROOT
    / "sionna-scenes/measured/indoor/room_1405_gscan/room_gscan_A.xml"
)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ENGINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


external = _load("test_external", "external.py")
scene_export = _load("test_scene_export", "scene_export.py")


@pytest.fixture(scope="module")
def neutral_room(tmp_path_factory):
    from sionna import rt

    scene = rt.load_scene(str(ROOM), merge_shapes=True)
    work = tmp_path_factory.mktemp("neutral_room")
    npz, js = scene_export.write_neutral_scene(
        str(work / "scene"), scene, frequency_hz=3.5e9, scene_name="room"
    )
    return npz, js


def _request(neutral_room, engine, tx, rx):
    return {
        "scene_npz": neutral_room[0],
        "scene_json": neutral_room[1],
        "frequency_hz": 3.5e9,
        "tx": [list(tx)],
        "rx": [list(rx)],
        "tx_power_w": [1.0],
        "tx_ant": 1,
        "rx_ant": 1,
        "tx_pattern": "iso",
        "rx_pattern": "iso",
        "tx_polarization": "V",
        "rx_polarization": "V",
        "max_depth": 0,
        "compute_los": True,
        "compute_specular": False,
        "compute_diffraction": False,
        "compute_refraction": False,
        "compute_diffuse": False,
        "differt_solver": "sbr",
        "differt_num_rays": 10000,
        "differt_max_diffractions": 0,
        "witwin_coupled_paths": False,
        "witwin_rms_height_m": 0.0,
    }


def _los_row(response):
    a = np.asarray(response["a"])[..., 0]
    tau = np.asarray(response["tau"])
    ok = np.asarray(response["valid_path_mask"], dtype=bool)
    a, tau = a[ok], tau[ok]
    assert a.size
    index = int(np.argmin(tau))
    return complex(a[index]), float(tau[index])


@pytest.mark.parametrize("engine", ["DiffeRT", "WiTwin Channel"])
def test_free_space_los_matches_friis(engine, neutral_room, monkeypatch):
    # Only each external worker needs access to CUDA.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if not external.engine_info(engine)["available"]:
        pytest.skip(f"{engine} environment is not installed")
    tx = (-1.5, -1.0, 1.3)
    rx = (-0.6, -0.2, 1.3)
    response = external.run_engine(
        engine, _request(neutral_room, engine, tx, rx), timeout=600
    )
    amp, tau = _los_row(response)
    distance = float(np.linalg.norm(np.asarray(tx) - np.asarray(rx)))
    wavelength = 299_792_458.0 / 3.5e9
    friis = (wavelength / (4 * np.pi * distance)) ** 2
    assert abs(amp) ** 2 == pytest.approx(friis, rel=2e-3)
    assert tau * 1e9 == pytest.approx(distance / 299_792_458.0 * 1e9, abs=0.01)
    valid = response["valid_path_mask"]
    direct = valid & (response["path_interaction_depth"] == 0)
    vertices = response["path_points"][direct]
    np.testing.assert_allclose(vertices[0, :2], [tx, rx], atol=1e-6)
    # DiffeRT/WiTwin both report the same carrier phase sign as Sionna.
    expected = -2 * np.pi * distance / wavelength
    phase = np.angle(amp)
    error = np.angle(np.exp(1j * (phase - expected)))
    assert abs(error) < 0.05


def test_witwin_accepts_wiworld_antennas_and_scattering_budget(neutral_room, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if not external.engine_info("WiTwin Channel")["available"]:
        pytest.skip("WiTwin Channel environment is not installed")
    tx, rx = (-1.5, -1.0, 1.3), (-0.5, -1.0, 1.3)
    request = {
        **_request(neutral_room, "WiTwin Channel", tx, rx),
        "tx_pattern": "wiworld_horn_3700_analytic",
        "rx_pattern": "wiworld_omni_3700_analytic",
        "witwin_scattering_max_paths_per_pair": 65536,
    }
    response = external.run_engine("WiTwin Channel", request, timeout=600)
    amp, _ = _los_row(response)
    wavelength = 299_792_458.0 / float(request["frequency_hz"])
    expected = (wavelength / (4 * np.pi)) ** 2 * 10 ** ((10.21 + 0.95) / 10)
    assert abs(amp) ** 2 == pytest.approx(expected, rel=2e-3)
    assert response["metadata"]["scattering_max_paths_per_pair"] == 65536
