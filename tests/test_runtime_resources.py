"""Cache and GPU worker lifecycle regressions, runnable without a GPU."""

import hashlib
import importlib.util
import os
import pickle
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import psutil
import pytest

from utils.cache import cache_result, generate_cache_filename
from utils.gpu import release_gpu_worker, release_worker_pool, submit_gpu_job
from utils.memmap_scratch import PRIVATE_MEMMAP_DIR
from utils.workers import sweep_orphaned_process_dirs


@pytest.mark.parametrize("keep_entry", [True, False])
def test_cache_streams_numpy_buffers_with_byte_limit(tmp_path, monkeypatch, keep_entry):
    from utils import cache

    values = np.arange(65536, dtype=np.float32).reshape(256, 256)
    calls = []

    def generate():
        calls.append(True)
        return values

    limit = values.nbytes + 4096 if keep_entry else values.nbytes - 1
    monkeypatch.setattr(cache, "_CACHE_MAX_BYTES", limit)
    cached = cache_result(cache_dir=tmp_path)(generate)
    np.testing.assert_array_equal(cached(), values)
    np.testing.assert_array_equal(cached(), values)
    assert len(calls) == (1 if keep_entry else 2)
    entries = list(tmp_path.iterdir())
    assert len(entries) == int(keep_entry)
    if keep_entry:
        assert values.nbytes < entries[0].stat().st_size <= limit


def test_large_array_uses_a_stable_versioned_cache_key(tmp_path):
    def generate():
        pass

    args = (np.arange(1 << 18, dtype=np.complex128), {"t": [0.0, 1e-9]})
    kwargs = {"scene": "indoor"}
    digest = hashlib.sha256(pickle.dumps(("generate", args, kwargs)))
    legacy = tmp_path / f"generate^{digest.hexdigest()}.pickle"
    actual = Path(generate_cache_filename(tmp_path, generate, *args, **kwargs))
    assert actual.name.startswith("generate^v2-")
    assert actual != legacy
    assert actual == Path(generate_cache_filename(tmp_path, generate, *args, **kwargs))


def test_cache_key_tracks_callable_source(tmp_path):
    source = tmp_path / "workflow.py"

    def load():
        spec = importlib.util.spec_from_file_location("workflow", source)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.generate

    source.write_text("def generate(): return 1\n", encoding="utf-8")
    before = generate_cache_filename(tmp_path, load())
    source.write_text("def generate(): return 200\n", encoding="utf-8")
    assert generate_cache_filename(tmp_path, load()) != before


def test_cache_failed_refresh_leaves_previous_result_readable(tmp_path):
    def read():
        return [1, 2]

    assert cache_result(cache_dir=tmp_path)(read)() == [1, 2]

    def unpicklable():
        return lambda: 3

    unpicklable.__name__ = "read"
    with pytest.raises(AttributeError):
        cache_result(reset=True, cache_dir=tmp_path)(unpicklable)()
    assert cache_result(cache_dir=tmp_path)(read)() == [1, 2]
    assert len(list(tmp_path.iterdir())) == 1


def test_scratch_sweep_only_removes_private_directories_with_dead_owners(tmp_path, monkeypatch):
    dead = tmp_path / "streamflex-memmap-work-90-dead"
    live = tmp_path / "streamflex-memmap-work-91-live"
    retained = tmp_path / "streamflex-memmap-live-90-retained"
    for directory in (dead, live, retained):
        directory.mkdir()
    (tmp_path / "streamflex-memmap-work-90-link").symlink_to(retained, target_is_directory=True)

    def check_pid(pid, _signal):
        if pid == 90:
            raise ProcessLookupError

    monkeypatch.setattr(os, "kill", check_pid)
    assert sweep_orphaned_process_dirs([tmp_path], PRIVATE_MEMMAP_DIR) == 1
    assert not dead.exists()
    assert live.exists() and retained.exists()
    assert (tmp_path / "streamflex-memmap-work-90-link").is_symlink()


def _wait_for_exit(pid):
    start = time.monotonic()
    while psutil.pid_exists(pid) and time.monotonic() - start < 10:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid)


def test_preview_worker_is_independent_of_plugin_cleanup():
    group = f"gpu-test-{uuid4()}"
    try:
        first = submit_gpu_job(
            f"{group}:first", os.getpid, background=False, warm_group=group
        )
        assert psutil.pid_exists(first)
        release_worker_pool()
        second = submit_gpu_job(
            f"{group}:second", os.getpid, background=False, warm_group=group
        )
        assert first == second
    finally:
        release_gpu_worker(group)
    _wait_for_exit(first)


def test_preview_worker_exits_without_warm_claim():
    key = f"gpu-test-{uuid4()}"
    pid = submit_gpu_job(key, os.getpid, background=False)
    _wait_for_exit(pid)
    assert submit_gpu_job(key, os.getpid) == pid
