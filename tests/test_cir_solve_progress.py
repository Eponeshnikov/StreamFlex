"""The solve bar keeps loading and tracing apart, and times only the tracing."""

import importlib.util
import json
import os
from importlib.machinery import ModuleSpec
from typing import cast

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def payload(monkeypatch):
    path = os.path.join(ROOT, "plugins", "CIR-Generator", "payload.py")
    spec = cast(
        ModuleSpec, importlib.util.spec_from_file_location("cir_payload_progress", path)
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    shown = []

    class _Element:
        def progress(self, fraction, text):
            shown.append((fraction, text))

        def empty(self):
            pass

    def _progress(fraction, text):
        shown.append((fraction, text))
        return _Element()

    monkeypatch.setattr(module.st, "progress", _progress)
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "time", lambda: clock["now"])
    return module, shown, clock


def _report(path, done, total, **extra):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"done": done, "total": total, "elapsed_s": 999.0, **extra}, fh)


def test_loading_then_tracing_with_rate_from_tracing_only(payload, tmp_path):
    module, shown, clock = payload
    path = str(tmp_path / "p.json")
    started = clock["now"]
    clock["now"] += 40.0  # scene load + kernel build
    bar = module._render_solve_progress(None, path, started)
    assert "Stage 1/2" in shown[-1][1] and "40 s" in shown[-1][1]
    _report(path, 1, 101)
    bar = module._render_solve_progress(bar, path, started)
    assert "Stage 2/2" in shown[-1][1] and "measuring" in shown[-1][1]
    clock["now"] += 20.0
    _report(path, 11, 101)
    module._render_solve_progress(bar, path, started)
    # 10 points in 20 s: 2 s each, 90 left -- the 40 s of loading is not in it.
    assert "2.00 s per point" in shown[-1][1]
    assert "3.0 min left" in shown[-1][1]


def test_waiting_for_gpu_memory_is_said(payload, tmp_path):
    module, shown, clock = payload
    path = str(tmp_path / "p.json")
    _report(path, 5, 10, waiting_vram=True)
    module._render_solve_progress(None, path, clock["now"])
    assert "1 process(es) waiting for GPU memory" in shown[-1][1]


def test_blocks_read_from_checkpoints_are_left_out_of_the_rate(payload, tmp_path):
    # A resumed run starts with a third of its window already done; timed
    # with it, the bar would promise the rest in a fraction of the time.
    module, shown, clock = payload
    path = str(tmp_path / "p.json")
    _report(path, 100, 300, skipped=100)
    bar = module._render_solve_progress(None, path, clock["now"])
    assert "100/300" in shown[-1][1] and "measuring" in shown[-1][1]
    clock["now"] += 20.0
    _report(path, 110, 300, skipped=100)
    module._render_solve_progress(bar, path, clock["now"])
    assert "2.00 s per point" in shown[-1][1]  # 10 traced in 20 s


def test_a_checkpoint_block_reports_the_whole_windows_progress(tmp_path, monkeypatch):
    from pages.scene_preview.channel import RayTracingChannel

    channel = object.__new__(RayTracingChannel)
    channel._progress_path = str(tmp_path / "w.json")
    channel._begin_solve_progress(2)  # duplex: two passes per block
    # Block 3 of a 200-receiver window: receivers 128..192, the first 128
    # of which came from checkpoints.
    monkeypatch.setattr(channel, "_progress_window", (128, 64, 200, 128), raising=False)
    channel._report_solve_progress(32, 64, 0.0)  # half of the first pass
    with open(channel._progress_path, encoding="utf-8") as fh:
        report = json.load(fh)
    # 2 link-passes per receiver: 128 + 32/2 receivers -> 288 of 400.
    assert (report["done"], report["total"], report["skipped"]) == (288, 400, 256)
