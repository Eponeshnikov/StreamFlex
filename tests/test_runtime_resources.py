"""Cache and GPU worker lifecycle regressions, runnable without a GPU."""

import hashlib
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


def test_large_array_keeps_the_legacy_cache_key(tmp_path):
    def generate():
        pass

    args = (np.arange(1 << 18, dtype=np.complex128), {"t": [0.0, 1e-9]})
    kwargs = {"scene": "indoor"}
    digest = hashlib.sha256(pickle.dumps(("generate", args, kwargs)))
    expected = tmp_path / f"generate^{digest.hexdigest()}.pickle"
    assert Path(generate_cache_filename(tmp_path, generate, *args, **kwargs)) == expected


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
