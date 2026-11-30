"""submit_gpu_batch keeps finished jobs when a child dies, and trims on memory.

Real loky children: an abrupt process exit simulates losing a Dr.Jit
child during OptiX compilation. The batch must survive it.
"""

import os
import time

import pytest

import utils
from utils import gpu


def _job(marker_dir, index, crash_first=False, sleep_s=0.0):
    """Record a run, optionally exit abruptly on the first run."""
    runs = os.path.join(marker_dir, f"runs_{index}")
    with open(runs, "a", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}\n")
    with open(runs, encoding="utf-8") as fh:
        count = len(fh.readlines())
    if sleep_s:
        time.sleep(sleep_s)
    if crash_first and count == 1:
        os._exit(1)
    return index * 10


def _runs(marker_dir, index):
    path = os.path.join(marker_dir, f"runs_{index}")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        return len(fh.readlines())


@pytest.fixture
def group():
    name = f"test_batch_{os.getpid()}_{time.time_ns()}"
    yield name
    utils.release_gpu_worker(name)


def _jobs(tmp_path, n, crash=(), sleep_s=0.0, slow=()):
    return [
        (
            _job,
            (str(tmp_path), i),
            {
                "crash_first": i in crash,
                "sleep_s": (sleep_s if i in slow else 0.0),
            },
        )
        for i in range(n)
    ]


def test_crashed_job_is_requeued_and_finished_ones_kept(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    notices = []
    results = utils.submit_gpu_batch(
        group,
        _jobs(tmp_path, 4, crash={2}, sleep_s=1.0, slow={2}),
        size=2,
        on_notice=notices.append,
    )
    assert results == [0, 10, 20, 30]
    # The finished jobs ran once; only the crashed one ran again.
    assert [_runs(tmp_path, i) for i in range(4)] == [1, 1, 2, 1]
    assert len(notices) == 1 and "requeued" in notices[0]
    assert "memory" not in notices[0]


def test_memory_crash_closes_the_slot(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: True)
    # No trimming before the crash: only the crash may close a slot here.
    monkeypatch.setattr(gpu, "SOLVER_MEMORY_POLL_S", 3600.0)
    notices = []
    results = utils.submit_gpu_batch(
        group,
        _jobs(tmp_path, 4, crash={0}),
        size=2,
        on_notice=notices.append,
    )
    assert results == [0, 10, 20, 30]
    assert _runs(tmp_path, 0) == 2
    assert "memory" in notices[0] and "1 process(es)" in notices[0]
    assert len(utils._gpu_pool_store()["pools"][group]) == 1


def test_low_headroom_withdraws_the_youngest_job(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "SOLVER_MEMORY_POLL_S", 0.5)
    low = {"fired": False}

    def memory_low():
        # Once both first jobs are running (each has left its marker), and
        # once only: the trim itself is what relieves the pressure.
        if low["fired"] or _runs(tmp_path, 0) < 1 or _runs(tmp_path, 1) < 1:
            return False
        low["fired"] = True
        return True

    monkeypatch.setattr(gpu, "_solver_memory_low", memory_low)
    notices = []
    results = utils.submit_gpu_batch(
        group,
        _jobs(tmp_path, 3, sleep_s=2.0, slow={0, 1, 2}),
        size=2,
        on_notice=notices.append,
    )
    assert results == [0, 10, 20]
    assert any("withdrawn and requeued" in n for n in notices)
    # Job 1 was the younger of the two first ones and ran twice.
    assert _runs(tmp_path, 1) == 2
    assert _runs(tmp_path, 0) == 1


def test_job_failing_every_attempt_raises(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 1)
    from concurrent.futures import BrokenExecutor

    with pytest.raises(BrokenExecutor):
        utils.submit_gpu_batch(
            group, _jobs(tmp_path, 2, crash={1}), size=2
        )


def test_broken_pool_from_an_earlier_call_is_replaced(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 1)
    from concurrent.futures import BrokenExecutor

    with pytest.raises(BrokenExecutor):
        utils.submit_gpu_batch(group, _jobs(tmp_path, 1, crash={0}), size=1)
    # The dead child's pool is still in the store; the next call must not
    # fail on submit because of it.
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 3)
    fresh = tmp_path / "second_call"
    fresh.mkdir()
    assert utils.submit_gpu_batch(group, _jobs(fresh, 2), size=1) == [0, 10]


def test_headroom_ignores_inactive_page_cache(tmp_path):
    scope = tmp_path / "cg" / "app.slice" / "run.scope"
    scope.mkdir(parents=True)
    (tmp_path / "cg" / "app.slice" / "memory.max").write_text("max\n")
    (scope / "memory.max").write_text(str(100 * 2**30))
    (scope / "memory.current").write_text(str(98 * 2**30))
    (scope / "memory.stat").write_text(
        f"anon {60 * 2**30}\ninactive_file {30 * 2**30}\n"
    )
    (scope / "memory.events").write_text("low 0\noom 2\noom_kill 3\n")
    proc = tmp_path / "proc_cgroup"
    proc.write_text("0::/app.slice/run.scope\n")
    headroom, limit = utils.solver_memory_headroom(tmp_path / "cg", proc)
    assert headroom is not None
    # 100 - (98 - 30) = 32 GiB, unless the host itself has less.
    assert headroom <= 32 * 2**30
    assert limit in (100 * 2**30,) or headroom < 32 * 2**30
    assert utils.cgroup_oom_kills(tmp_path / "cg", proc) == 3


def _oom_first(marker_dir, index, sleep_s=0.0):
    """Run out of GPU memory on the first run, the way Dr.Jit reports it."""
    runs = os.path.join(marker_dir, f"runs_{index}")
    with open(runs, "a", encoding="utf-8") as fh:
        fh.write(f"{os.getpid()}\n")
    with open(runs, encoding="utf-8") as fh:
        count = len(fh.readlines())
    if sleep_s:
        time.sleep(sleep_s)
    if count == 1:
        try:
            raise RuntimeError(
                "jit_malloc(): out of memory! Could not allocate 67108864 bytes"
            )
        except RuntimeError as inner:
            raise RuntimeError(
                "dr.while_loop(): encountered an exception (see above)."
            ) from inner
    return index * 10


def _fail_fast(marker_dir, index):
    raise ValueError("a job's own error")


def test_wrapped_dr_jit_oom_is_recognised():
    try:
        try:
            raise RuntimeError("jit_malloc(): out of memory!")
        except RuntimeError as inner:
            raise RuntimeError("dr.while_loop(): encountered an exception") from inner
    except RuntimeError as exc:
        assert utils.is_device_oom(exc)
    assert not utils.is_device_oom(RuntimeError("dr.while_loop(): other"))


def test_oom_next_to_a_sibling_waits_without_spending_an_attempt(
    tmp_path, group, monkeypatch
):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    # One attempt: a counted failure would raise.
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 1)
    notices = []
    jobs = [
        (_job, (str(tmp_path), 0), {"sleep_s": 3.0}),
        (_oom_first, (str(tmp_path), 1), {}),
        (_job, (str(tmp_path), 2), {}),
    ]
    results = utils.submit_gpu_batch(
        group, jobs, size=2, on_notice=notices.append
    )
    assert results == [0, 10, 20]
    assert _runs(tmp_path, 1) == 2
    assert len(notices) == 1 and "waits for one of them" in notices[0]


def test_failing_batch_kills_its_running_children(tmp_path, group, monkeypatch):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    jobs = [
        (_job, (str(tmp_path), 0), {"sleep_s": 30.0}),
        (_fail_fast, (str(tmp_path), 1), {}),
    ]
    t0 = time.time()
    with pytest.raises(ValueError):
        utils.submit_gpu_batch(group, jobs, size=2)
    deadline = time.time() + 10
    while _runs(tmp_path, 0) < 1 and time.time() < deadline:
        time.sleep(0.1)
    with open(os.path.join(tmp_path, "runs_0"), encoding="utf-8") as fh:
        pid = int(fh.readline())
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
    else:
        pytest.fail("the sibling still runs after the batch raised")
    assert time.time() - t0 < 25
