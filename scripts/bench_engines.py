"""Reproducible RTX 4090 benchmark for the CIR Generator's RT engines.

The benchmark deliberately bypasses the Streamlit UI: it builds one neutral
scene and one TX/RX list, then calls each engine on that identical input.
Sionna is measured directly with ``PathSolver``; the alternatives go through
the same isolated worker used by the plugin.

Usage:
    .venv/bin/python scripts/bench_engines.py --scene room --max-depth 2
    .venv/bin/python scripts/bench_engines.py --scene room --engines Sionna RT,DiffeRT

Results are written to ``research/engine_benchmarks/<timestamp>.json`` and a
short Markdown summary next to it.  Re-run after any engine upgrade; the
versions and scene digest are recorded in the JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "plugins" / "CIR-Generator" / "engines"

SCENES = {
    "room": ROOT
    / "sionna-scenes/measured/indoor/room_1405_gscan/room_gscan_A.xml",
    "simple_street_canyon": None,  # built-in Sionna scene
}

POSITIONS = {
    "room": ((-1.5, -1.0, 1.3), (1.5, 1.0, 1.2)),
    "simple_street_canyon": ((-33.0, 0.0, 32.0), (10.0, 0.0, 1.5)),
}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ENGINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


scene_export = _load("bench_scene_export", "scene_export.py")
external = _load("bench_external", "external.py")


def _gpu_used_mib():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def _rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Sampler:
    """Poll process/GPU memory while a solve runs."""

    def __init__(self, include_children=False):
        self.include_children = include_children
        self.peak_gpu = 0
        self.peak_rss = _rss_mib()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.base_gpu = _gpu_used_mib() or 0

    def _run(self):
        import psutil

        proc = psutil.Process()
        while not self._stop.wait(0.1):
            gpu = _gpu_used_mib()
            if gpu is not None:
                self.peak_gpu = max(self.peak_gpu, gpu - self.base_gpu)
            rss = proc.memory_info().rss
            if self.include_children:
                for child in proc.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except Exception:
                        pass
            self.peak_rss = max(self.peak_rss, rss / 1024**2)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


def _scene_metrics(a, tau):
    a = np.asarray(a).reshape(-1)
    tau = np.asarray(tau).reshape(-1)
    ok = np.isfinite(a) & np.isfinite(tau) & (tau >= 0)
    a, tau = a[ok], tau[ok]
    if a.size == 0:
        return {"num_paths": 0}
    power = np.abs(a.astype(np.complex128)) ** 2
    total = power.sum()
    mean = float((power * tau).sum() / total)
    rms = float(np.sqrt((power * (tau - mean) ** 2).sum() / total))
    order = np.argsort(tau)
    delay_ns = tau[order] * 1e9
    power_db = 10 * np.log10(power[order] + 1e-300)
    return {
        "num_paths": int(a.size),
        "total_power_db": float(10 * np.log10(total + 1e-300)),
        "mean_delay_ns": mean * 1e9,
        "rms_delay_spread_ns": rms * 1e9,
        "min_delay_ns": float(delay_ns.min()),
        "max_delay_ns": float(delay_ns.max()),
        "strongest_delay_ns": float(delay_ns[np.argmax(power_db)]),
        "strongest_power_db": float(power_db.max()),
        "early_peaks_0_10ns": int(np.sum(delay_ns < 10)),
        "peaks_20_40ns": int(np.sum((delay_ns >= 20) & (delay_ns <= 40))),
        "delay_histogram_ns": {
            f"{lo}-{lo + 10}": int(np.sum((delay_ns >= lo) & (delay_ns < lo + 10)))
            for lo in range(0, 100, 10)
        },
        "first_10_delays_ns": delay_ns[:10].tolist(),
        "first_10_powers_db": power_db[:10].tolist(),
    }


def _build_neutral(scene_name, frequency_hz):
    from sionna import rt

    if SCENES.get(scene_name) is not None:
        scene = rt.load_scene(str(SCENES[scene_name]), merge_shapes=True)
    else:
        scene = rt.load_scene(getattr(rt.scene, scene_name), merge_shapes=True)
    scene.frequency = frequency_hz
    with tempfile.TemporaryDirectory(prefix="bench_scene_") as work:
        npz, js = scene_export.write_neutral_scene(
            os.path.join(work, "scene"), scene, frequency_hz=frequency_hz,
            scene_name=scene_name,
        )
        data = {
            "scene_npz": npz,
            "scene_json": js,
            "vertices": np.load(npz)["vertices"].copy(),
            "faces": np.load(npz)["faces"].copy(),
        }
        # Copy out of the temporary directory; the worker needs it later.
        target = Path(tempfile.mkdtemp(prefix="bench_scene_keep_"))
        for key in ("scene_npz", "scene_json"):
            src = Path(data[key])
            dst = target / src.name
            dst.write_bytes(src.read_bytes())
            data[key] = str(dst)
        data["scene_sha256"] = hashlib.sha256(
            Path(data["scene_npz"]).read_bytes()
        ).hexdigest()
        return scene, data


def _request(data, scene_name, frequency_hz, max_depth, tx, rx, components, differt_solver, differt_rays):
    return {
        **{k: data[k] for k in ("scene_npz", "scene_json")},
        "frequency_hz": frequency_hz,
        "tx": [list(tx)],
        "rx": [list(rx)],
        "tx_power_w": [1.0],
        "tx_ant": 1,
        "rx_ant": 1,
        "tx_pattern": "iso",
        "rx_pattern": "iso",
        "tx_polarization": "V",
        "rx_polarization": "V",
        "max_depth": max_depth,
        "compute_los": "los" in components,
        "compute_specular": "specular" in components,
        "compute_diffraction": "diffraction" in components,
        "compute_refraction": "transmission" in components,
        "compute_diffuse": "diffuse" in components,
        "differt_solver": differt_solver,
        "differt_num_rays": differt_rays,
        "differt_max_diffractions": 1,
        # Channel projects its fixed V vector, tapering every pattern by
        # sin(theta_t)*sin(theta_r); divide it out to match Sionna.
    }


def run_sionna(scene, tx, rx, frequency_hz, max_depth, components):
    import mitsuba as mi
    from sionna import rt
    from sionna.rt import PathSolver

    scene.frequency = frequency_hz
    scene.tx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V"
    )
    for name in list(scene.transmitters) + list(scene.receivers):
        scene.remove(name)
    scene.add(rt.Transmitter("bench_tx", mi.Point3f(*tx), power_dbm=30.0))
    scene.add(rt.Receiver("bench_rx", mi.Point3f(*rx)))
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    init_started = time.time()
    paths_solver = PathSolver()
    init_s = time.time() - init_started
    started = time.time()
    paths = paths_solver(
        scene=scene,
        max_depth=max_depth,
        los="los" in components,
        specular_reflection="specular" in components,
        diffuse_reflection="diffuse" in components,
        refraction="transmission" in components,
        diffraction="diffraction" in components,
        samples_per_src=200_000,
        max_num_paths_per_src=200_000,
        edge_diffraction="diffraction" in components,
        seed=42,
        synthetic_array=False,
    )
    solve_s = time.time() - started
    a, tau = paths.cir(normalize_delays=False, out_type="numpy")
    peak = (
        torch.cuda.max_memory_allocated() / 1024**2
        if torch.cuda.is_available()
        else 0.0
    )
    return a, tau, {
        "solve_s": solve_s,
        "init_s": init_s,
        "torch_peak_vram_mib": peak,
    }


def run_external(engine, data, frequency_hz, max_depth, tx, rx, components, differt_solver, differt_rays):
    request = _request(
        data, "bench", frequency_hz, max_depth, tx, rx,
        components, differt_solver, differt_rays,
    )
    if engine == "DiffeRT":
        request.update(
            differt_solver=differt_solver,
            differt_num_rays=differt_rays,
            differt_max_diffractions=1,
        )
    if engine == "WiTwin Channel":
        request.update(
            witwin_coupled_paths=False,
            witwin_rms_height_m=0.0,
        )
    started = time.time()
    response = external.run_engine(engine, request, timeout=3600)
    wall = time.time() - started
    return (
        response["a"],
        response["tau"],
        {"wall_s": wall, **response.get("metadata", {})},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="room", choices=sorted(SCENES))
    parser.add_argument("--frequency", type=float, default=2.5e9)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument(
        "--engines",
        default="Sionna RT,DiffeRT,WiTwin Channel",
        help="comma-separated engine names",
    )
    parser.add_argument(
        "--components",
        default="los,specular",
        help="comma-separated: los,specular,diffraction,transmission,diffuse",
    )
    parser.add_argument("--differt-solver", default="sbr")
    parser.add_argument("--differt-rays", type=int, default=1_000_000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    tx, rx = POSITIONS[args.scene]
    frequency = args.frequency
    scene_load_started = time.time()
    scene, data = _build_neutral(args.scene, frequency)
    scene_load_s = time.time() - scene_load_started
    engines = [item.strip() for item in args.engines.split(",") if item.strip()]
    components = {
        item.strip() for item in args.components.split(",") if item.strip()
    }

    results = {
        "scene": args.scene,
        "frequency_hz": frequency,
        "max_depth": args.max_depth,
        "components": sorted(components),
        "differt_solver": args.differt_solver,
        "differt_rays": args.differt_rays,
        "tx": list(tx),
        "rx": list(rx),
        "scene_sha256": data["scene_sha256"],
        "num_triangles": len(data["faces"]),
        "scene_load_s": scene_load_s,
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "engine_info": {
            engine: (
                {"available": True, "engine": "Sionna RT"}
                if engine == "Sionna RT"
                else external.engine_info(engine)
            )
            for engine in engines
        },
        "results": {},
    }

    for engine in engines:
        print(f"[bench] {engine}", flush=True)
        try:
            if engine == "Sionna RT":
                with Sampler() as sampler:
                    a, tau, meta = run_sionna(
                        scene, tx, rx, frequency, args.max_depth, components
                    )
                metrics = _scene_metrics(a, tau)
                mem = {
                    "peak_gpu_mib": max(
                        sampler.peak_gpu,
                        meta.get("torch_peak_vram_mib", 0),
                    ),
                    "peak_rss_mib": sampler.peak_rss,
                    "torch_peak_vram_mib": meta.get(
                        "torch_peak_vram_mib", 0
                    ),
                }
            elif engine in {"DiffeRT", "WiTwin Channel"}:
                with Sampler(include_children=True) as sampler:
                    a, tau, meta = run_external(
                        engine, data, frequency, args.max_depth, tx, rx,
                        components, args.differt_solver, args.differt_rays,
                    )
                metrics = _scene_metrics(a, tau)
                mem = {
                    "peak_gpu_mib": sampler.peak_gpu,
                    "peak_rss_mib": sampler.peak_rss,
                }
            else:
                print(f"[bench] skip unsupported {engine}")
                continue
            results["results"][engine] = {
                "metrics": metrics,
                "timing": meta,
                "memory": mem,
            }
        except Exception as exc:
            results["results"][engine] = {
                "error": f"{type(exc).__name__}: {exc}"
            }
            print(f"[bench] {engine} failed: {exc}", flush=True)

    out = (
        Path(args.out)
        if args.out
        else ROOT
        / "research"
        / "engine_benchmarks"
        / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + ".json")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"[bench] wrote {out}")
    for engine, data in results["results"].items():
        if "metrics" in data:
            m = data["metrics"]
            print(
                f"  {engine:16s} paths={m.get('num_paths'):6d} "
                f"RMS-DS={m.get('rms_delay_spread_ns', 0):7.2f} ns "
                f"t={data['timing'].get('solve_s', data['timing'].get('wall_s', 0)):7.2f} s"
            )
        else:
            print(f"  {engine:16s} ERROR {data.get('error')}")


if __name__ == "__main__":
    main()
