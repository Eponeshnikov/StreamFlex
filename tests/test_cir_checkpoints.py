"""A ray-tracing run keeps the blocks it finished and resumes from them.

On 2026-10-23 a reattached browser restarted a trace 25 minutes in and the
new run began from zero: the only cache was the whole configuration's
``cache_result`` entry, written at the very end. The solver worker now
writes every block it finishes into the entry's ``.parts`` directory and
reads it back on the next run of the same configuration.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pages import rt_solver_worker as worker
from plugin import load_sibling


class _Channel:
    """Stands in for the ray-tracing channel: records what was solved."""

    def __init__(self, n_rx, traffic=True, fail_at=None):
        self.scene = SimpleNamespace(receivers={f"rx{i}": None for i in range(n_rx)})
        self._moving_car_times = np.arange(n_rx, dtype=float) if traffic else None
        self.calls = []
        self.reports = []
        self.fail_at = fail_at
        self._progress_window = None

    def __call__(self, rx_range=None, **kwargs):
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise RuntimeError("process died")
        self.calls.append(rx_range)
        return ("cir", rx_range, kwargs)

    def _report_window_progress(self, done_rx, window_rx, skipped_rx):
        self.reports.append((done_rx, window_rx, skipped_rx))


@pytest.fixture
def merged(monkeypatch):
    parts_seen = []

    def _merge(parts):
        parts_seen.append([rng for _res, rng in parts])
        return ("merged", [res for res, _rng in parts])

    monkeypatch.setattr(
        worker, "_plugin_config", lambda _path: SimpleNamespace(merge_cir_shards=_merge)
    )
    return parts_seen


def test_blocks_sit_on_walk_wide_edges_whatever_the_window():
    channel = _Channel(1000)
    # 1000 receivers -> blocks of 64 (the floor), counted from receiver 0.
    assert worker._checkpoint_blocks(channel, 100, 300) == [
        (100, 128),
        (128, 192),
        (192, 256),
        (256, 300),
    ]
    big = _Channel(64 * 200)
    blocks = worker._checkpoint_blocks(big, 0, 64 * 200)
    assert len(blocks) == worker.CHECKPOINT_MAX_BLOCKS


def test_a_batched_run_is_one_block_per_window():
    # Without traffic following the walk a solve holds many receivers, and
    # a block edge would split a batch: the window is the block.
    channel = _Channel(1000, traffic=False)
    assert worker._checkpoint_blocks(channel, 100, 300) == [(100, 300)]


def test_a_run_that_died_resumes_from_its_finished_blocks(tmp_path, merged):
    parts = str(tmp_path / "generate_cir_wrapper^abc.parts")
    first = _Channel(200, fail_at=2)
    with pytest.raises(RuntimeError):
        worker._solve_window("cfg", first, {"fs": 1.0}, 0, 200, parts, whole=True)
    assert first.calls == [(0, 64), (64, 128)]

    second = _Channel(200)
    result = worker._solve_window("cfg", second, {"fs": 1.0}, 0, 200, parts, whole=True)
    assert second.calls == [(128, 192), (192, 200)]  # nothing traced twice
    assert merged[-1] == [(0, 64), (64, 128), (128, 192), (192, 200)]
    assert [res[1] for res in result[1]] == [(0, 64), (64, 128), (128, 192), (192, 200)]
    # The resumed blocks count as done but are flagged as not traced now.
    assert second.reports == [(64, 200, 64), (128, 200, 128)]


def test_a_single_block_run_is_solved_as_before(tmp_path):
    # `whole`: no window was asked for, so no rx_range either -- the
    # unbatched solve stays available to a run that chose it.
    channel = _Channel(10, traffic=False)
    parts = str(tmp_path / "p.parts")
    worker._solve_window("cfg", channel, {}, 0, 10, parts, whole=True)
    assert channel.calls == [None]
    again = _Channel(10, traffic=False)
    assert worker._solve_window("cfg", again, {}, 0, 10, parts, whole=True)[0] == "cir"
    assert again.calls == []


def test_a_half_written_block_is_traced_again(tmp_path):
    parts = tmp_path / "p.parts"
    parts.mkdir()
    (parts / "rx0-10.pkl").write_bytes(b"\x80\x05truncated")
    channel = _Channel(10, traffic=False)
    worker._solve_window("cfg", channel, {}, 0, 10, str(parts), whole=False)
    assert channel.calls == [(0, 10)]


def test_the_parts_directory_is_named_after_the_cache_entry():
    assert (
        worker.checkpoint_dir_for("/c/generate_cir_wrapper^ab12.pickle")
        == "/c/generate_cir_wrapper^ab12.parts"
    )


@pytest.fixture
def payload(monkeypatch, tmp_path):
    plugin = Path(__file__).resolve().parents[1] / "plugins/CIR-Generator/plugin.py"
    module = load_sibling(str(plugin), "payload.py")
    monkeypatch.setattr(module, "PROJECT", tmp_path)
    return module


def test_trajectory_checkpoint_reuses_other_roots_per_block(payload, monkeypatch, tmp_path):
    selected = tmp_path / "output_data/cir/trajectory/run"
    alternate = tmp_path / "disk/output_data/cir/trajectory/run"

    def candidates(path):
        assert path == Path("output_data/cir/trajectory/run")
        return selected, alternate

    monkeypatch.setattr(payload, "data_path_candidates", candidates)
    stores = payload.trajectory_checkpoint_stores("output_data", "run")
    assert stores == (selected, alternate)
    assert payload.trajectory_checkpoint_stores("disk/output_data", "run") == (
        alternate, selected,
    )

    relative = Path("000-00000/result.checkpoint")
    alternate_file = alternate / relative
    arrays = alternate_file.parent / "arrays"
    arrays.mkdir(parents=True)
    np.save(arrays / "cir.npy", np.arange(4))
    data = np.load(arrays / "cir.npy", mmap_mode="c", allow_pickle=False)
    payload.write_cir_block(alternate_file, {"cir": data})

    restored = payload.read_cir_block(*(store / relative for store in stores))
    assert isinstance(restored["cir"], np.memmap)
    assert restored["cir"].tolist() == [0, 1, 2, 3]
    assert not selected.exists()

    payload.write_cir_block(selected / relative, {"source": "selected"})
    assert payload.read_cir_block(*(store / relative for store in stores)) == {
        "source": "selected",
    }
    assert alternate_file.is_file()


def test_trajectory_manifest_uses_portable_scene_path(payload, tmp_path):
    store = tmp_path / "output_data/cir/trajectory/run"
    store.mkdir(parents=True)
    scene = "sionna-scenes/standalone/kazan/scene.xml"
    config = {
        "model_key": "Sionna Ray Tracing",
        "inputs": {"scene_name": str(tmp_path / scene)},
        "scenario_id": "v4",
        "trajectory_block_points": 384,
    }
    payload.write_trajectory_manifest(store, [config])
    path = store / "manifest.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "format_version": 1,
        "generation_hash": "run",
        "configurations": [
            {
                "model": "Sionna Ray Tracing",
                "scene": scene,
                "experiment_id": None,
                "scenario_id": "v4",
                "measurement_id": None,
                "trajectory_block_points": 384,
            },
        ],
    }
    payload.write_trajectory_manifest(store, [])
    assert json.loads(path.read_text(encoding="utf-8"))["configurations"]
