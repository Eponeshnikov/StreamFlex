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


def _pid(marker_dir, index):
    with open(
        os.path.join(marker_dir, f"runs_{index}"), encoding="utf-8"
    ) as fh:
        return int(fh.readline())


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


def test_crashed_job_is_requeued_and_finished_ones_kept(
    tmp_path, group, monkeypatch
):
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
        utils.submit_gpu_batch(group, _jobs(tmp_path, 2, crash={1}), size=2)


def test_broken_pool_from_an_earlier_call_is_replaced(
    tmp_path, group, monkeypatch
):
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


def _fail_fast(marker_dir, index, wait_for):
    deadline = time.monotonic() + 10
    while not _runs(marker_dir, wait_for) and time.monotonic() < deadline:
        time.sleep(0.05)
    raise ValueError("a job's own error")


def test_wrapped_dr_jit_oom_is_recognised():
    try:
        try:
            raise RuntimeError("jit_malloc(): out of memory!")
        except RuntimeError as inner:
            raise RuntimeError(
                "dr.while_loop(): encountered an exception"
            ) from inner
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


def test_adaptive_queue_backfills_and_requeues_device_oom(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(solver_queue, "PROJECT", tmp_path)
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 1)

    def snapshot():
        return solver_queue.VramSnapshot(
            4000 * mib, 8000 * mib, {}, "GPU-test"
        )

    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", snapshot)
    notices, activity, completed = [], [], []
    jobs = [
        (_job, (str(tmp_path), 0), {"sleep_s": 2.0}),
        (_job, (str(tmp_path), 1), {"sleep_s": 0.1}),
        (_oom_first, (str(tmp_path), 2), {}),
    ]
    results = utils.submit_gpu_batch(
        group,
        jobs,
        size=0,
        vram_profiles=[
            ("light", 1400 * mib),
            ("heavy", 3300 * mib),
            ("light", 1400 * mib),
        ],
        on_activity=activity.append,
        on_notice=notices.append,
        on_result=lambda index, _: completed.append(index),
    )
    assert results == [0, 10, 20]
    assert max(activity) == 2
    assert completed[0] == 0
    assert [_runs(tmp_path, index) for index in range(3)] == [1, 1, 2]
    assert len(notices) == 1 and "larger VRAM reservation" in notices[0]
    assert (
        tmp_path / ".tmp/worker-locks/solver-vram.json"
    ).read_text() == "{}"


def test_adaptive_queue_retries_both_ooms_in_one_wave(
    tmp_path, group, monkeypatch
):
    import concurrent.futures

    from utils import solver_queue

    mib = solver_queue.MiB
    wait = concurrent.futures.wait
    monkeypatch.setattr(
        concurrent.futures,
        "wait",
        lambda futures, **_: wait(
            futures, return_when=concurrent.futures.ALL_COMPLETED
        ),
    )
    monkeypatch.setattr(solver_queue, "PROJECT", tmp_path)
    monkeypatch.setattr(
        solver_queue,
        "solver_vram_snapshot",
        lambda: solver_queue.VramSnapshot(
            7000 * mib, 12000 * mib, {}, "GPU-test"
        ),
    )
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(gpu, "SOLVER_JOB_ATTEMPTS", 1)

    jobs = [(_oom_first, (str(tmp_path), index), {}) for index in range(2)]
    assert utils.submit_gpu_batch(
        group, jobs, size=2, vram_profiles=[("same", 3000 * mib)] * len(jobs)
    ) == [0, 10]
    assert [_runs(tmp_path, index) for index in range(2)] == [2, 2]


def test_admission_accounts_for_pending_vram_in_another_batch(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(solver_queue, "PROJECT", tmp_path)
    first = solver_queue.SolverVram([("scene", 2000 * mib)])
    second = solver_queue.SolverVram([("other", 1000 * mib)])
    first.snapshot = second.snapshot = solver_queue.VramSnapshot(
        5000 * mib,
        9000 * mib,
        {17: 500 * mib},
        "GPU-test",
    )
    try:
        with first.admission() as leases:
            first.publish(
                leases,
                {None: (0, 0, 0.0)},
                [SimpleNamespace(_processes={17: None})],
            )
        with second.admission() as leases:
            second.read_reservations(leases)
            assert second.available({}, []) == (5000 - 512 - 1500) * mib
    finally:
        first.close()


def test_vram_profile_keeps_the_measured_peak_after_buffers_are_freed(
    monkeypatch,
):
    from types import SimpleNamespace

    from utils import solver_queue

    mib = solver_queue.MiB
    vram = solver_queue.SolverVram(
        [("deep", 2500 * mib), ("shallow", 1800 * mib)]
    )
    pool = SimpleNamespace(_processes={17: None})
    for used in (6000, 1200):
        snapshot = solver_queue.VramSnapshot(
            11000 * mib, 16000 * mib, {17: used * mib}
        )
        monkeypatch.setattr(
            solver_queue,
            "solver_vram_snapshot",
            lambda snapshot=snapshot: snapshot,
        )
        vram.sample({None: (0, 0, 0.0)}, [pool])
    assert vram.demand(0) == 6600 * mib
    assert vram.demand(1) == 1800 * mib


def test_cold_context_does_not_lower_reservation_before_job_finishes(
    monkeypatch,
):
    from types import SimpleNamespace

    from utils import solver_queue

    mib = solver_queue.MiB
    initial = 3072 * mib
    vram = solver_queue.SolverVram([("replay", initial)] * 10)
    slots = [SimpleNamespace(_processes={pid: None}) for pid in range(10, 19)]
    running = {i: (i, i, 0.0) for i in range(len(slots))}
    for used, free in ((530, 26000), (2200, 11000)):
        snapshot = solver_queue.VramSnapshot(
            free * mib, 32607 * mib, {pid: used * mib for pid in range(10, 19)}
        )
        monkeypatch.setattr(
            solver_queue,
            "solver_vram_snapshot",
            lambda snapshot=snapshot: snapshot,
        )
        vram.sample(running, slots)
        if used == 530:
            vram.finish(0)
        assert vram.demand(9) == initial
        assert vram.available(running, slots) < initial
    vram.finish(0)
    assert vram.demand(9) == 2420 * mib
    assert vram.available(running, slots) >= vram.demand(9)


def test_ooms_from_one_admission_wave_do_not_accumulate_reservations():
    from utils import solver_queue

    mib = solver_queue.MiB
    initial = 3072 * mib
    vram = solver_queue.SolverVram([("replay", initial)] * 5)
    for index in range(4):
        vram.out_of_memory(index, None, "CUDA out of memory", initial)
    assert vram.demand(4) == initial + 512 * mib
    vram.out_of_memory(4, None, "CUDA out of memory", vram.demand(4))
    assert vram.demand(4) == initial + 1024 * mib


def test_smaller_followup_batch_keeps_the_warm_fleet(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(
        solver_queue,
        "solver_vram_snapshot",
        lambda: solver_queue.VramSnapshot(
            8000 * mib, 16000 * mib, {}, "GPU-test"
        ),
    )
    assert utils.submit_gpu_batch(group, _jobs(tmp_path, 3), size=3) == [
        0,
        10,
        20,
    ]
    pools = utils._gpu_pool_store()["pools"][group]
    assert len(pools) == 3
    warm_pid = _pid(tmp_path, 0)

    follow = tmp_path / "follow"
    follow.mkdir()
    key = f"follow-{os.getpid()}-{time.time_ns()}"
    # An additional method runs one job on the group after a solve. It must
    # reuse a warm worker, not shut the other two down and reload later.
    assert utils.submit_gpu_batch(
        group,
        _jobs(follow, 1),
        size=1,
        vram_profiles=[(key, 1000 * mib)],
    ) == [0]
    pools = utils._gpu_pool_store()["pools"][group]
    assert len(pools) == 3
    assert _pid(follow, 0) == warm_pid
    # The scene is remembered on the child that holds it, and only there.
    assert pools[0]._solver_profile == key
    assert getattr(pools[1], "_solver_profile", None) is None


def test_failing_vram_batch_clears_the_kept_warm_fleet(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(
        solver_queue,
        "solver_vram_snapshot",
        lambda: solver_queue.VramSnapshot(
            8000 * mib, 16000 * mib, {}, "GPU-test"
        ),
    )
    assert utils.submit_gpu_batch(group, _jobs(tmp_path, 3), size=3) == [
        0,
        10,
        20,
    ]
    assert len(utils._gpu_pool_store()["pools"][group]) == 3
    key = f"failing-{os.getpid()}-{time.time_ns()}"
    with pytest.raises(ValueError):
        utils.submit_gpu_batch(
            group,
            [(_fail_fast, (str(tmp_path), 0, 0), {})],
            size=1,
            vram_profiles=[(key, 1000 * mib)],
        )
    # A failed batch still frees the whole card before the caller retries,
    # including the workers that were only kept warm.
    assert utils._gpu_pool_store()["pools"].get(group, []) == []


def test_vram_ledger_keeps_the_measured_peak_between_batches(monkeypatch):
    from types import SimpleNamespace

    from utils import solver_queue

    mib = solver_queue.MiB
    key = f"scene-{os.getpid()}-{time.time_ns()}"
    initial = 60 * 1024 * mib
    ledger = solver_queue.process_vram_ledger()
    pool = SimpleNamespace(_processes={17: None})
    snapshot = solver_queue.VramSnapshot(
        20000 * mib, 32000 * mib, {17: 14000 * mib}, "GPU-test"
    )
    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", lambda: snapshot)
    first = solver_queue.SolverVram([(key, initial)], ledger=ledger)
    first.sample({None: (0, 0, 0.0)}, [pool])
    first.finish(0)

    # The next batch's profiles are new, but the scene is still loaded, so
    # the measured peak must replace the cold 60 GiB estimate.
    second = solver_queue.SolverVram([(key, initial)], ledger=ledger)
    second.snapshot = snapshot
    assert second.demand(0) == 15400 * mib
    assert second.demand(0) < initial


def test_warm_worker_profile_survives_into_the_next_batch(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)

    def snapshot():
        processes = {}
        for pool in utils._gpu_pool_store()["pools"].get(group, []):
            for pid in getattr(pool, "_processes", None) or {}:
                processes[pid] = 14000 * mib
        return solver_queue.VramSnapshot(
            20000 * mib, 32000 * mib, processes, "GPU-test"
        )

    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", snapshot)
    initial = 60 * 1024 * mib
    witness = (f"warm-{os.getpid()}-{time.time_ns()}", initial)
    assert utils.submit_gpu_batch(
        group,
        [
            (_job, (str(tmp_path), 0), {"sleep_s": 0.8}),
            (_job, (str(tmp_path), 1), {}),
        ],
        size=1,
        vram_profiles=[witness] * 2,
    ) == [0, 10]
    warm_pid = _pid(tmp_path, 0)

    follow = tmp_path / "follow"
    follow.mkdir()
    # With the measured peak on the ledger the warm child is admitted as
    # it is; a forgotten profile would force the cold 60 GiB probe that
    # drops it and reloads the scene in a new process.
    assert utils.submit_gpu_batch(
        group,
        _jobs(follow, 1),
        size=1,
        vram_profiles=[witness],
    ) == [0]
    assert _pid(follow, 0) == warm_pid
    assert len(utils._gpu_pool_store()["pools"][group]) == 1


def test_cpu_only_run_keeps_parallelism_without_a_gpu_snapshot(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", lambda: None)
    monkeypatch.setattr(gpu, "gpu_disabled", lambda: True)
    activity = []
    jobs = [
        (_job, (str(tmp_path), index), {"sleep_s": 0.5}) for index in range(4)
    ]
    assert utils.submit_gpu_batch(
        group,
        jobs,
        size=4,
        vram_profiles=[("cpu", 1000 * mib)] * len(jobs),
        on_activity=activity.append,
    ) == [0, 10, 20, 30]
    # No card to share, so CUDA_VISIBLE_DEVICES="" may still use the CPU
    # capacity the caller asked for.
    assert max(activity) == 4


def test_unobservable_gpu_runs_one_job_at_a_time(tmp_path, group, monkeypatch):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", lambda: None)
    monkeypatch.setattr(gpu, "gpu_disabled", lambda: False)
    activity = []
    jobs = [
        (_job, (str(tmp_path), index), {"sleep_s": 0.2}) for index in range(3)
    ]
    assert utils.submit_gpu_batch(
        group,
        jobs,
        size=3,
        vram_profiles=[("gpu", 1000 * mib)] * len(jobs),
        on_activity=activity.append,
    ) == [0, 10, 20]
    assert max(activity) == 1


def test_contended_job_does_not_block_the_queue_behind_it():
    from types import SimpleNamespace

    from utils.solver_queue import admission_candidates

    done = SimpleNamespace(done=lambda: True)
    pending = SimpleNamespace(done=lambda: False)
    # Job 0 is still waiting for its peer and has lost twice; jobs 1 and 2
    # are ready and must not wait behind it.
    assert list(
        admission_candidates([0, 1, 2], [2, 0, 0], {0: (pending,)}, True)
    ) == [1, 2]
    # Its solo turn is the only time it is admitted: while a sibling still
    # runs, even a landed peer does not reopen concurrent admission for it.
    assert list(admission_candidates([0], [2], {0: (done,)}, True)) == []
    # With nothing running the contended job gets its solo turn.
    assert list(admission_candidates([0, 1], [2, 0], {}, False)) == [0, 1]


def test_failing_batch_kills_its_running_children(
    tmp_path, group, monkeypatch
):
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    jobs = [
        (_job, (str(tmp_path), 0), {"sleep_s": 30.0}),
        (_fail_fast, (str(tmp_path), 1, 0), {}),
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


def test_first_job_waits_for_free_vram_outside_streamflex(
    tmp_path, group, monkeypatch
):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(solver_queue, "PROJECT", tmp_path)
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    activity = []
    polls = []

    def snapshot():
        # No StreamFlex lease. A different application is using the card.
        free = 8000 if polls else 1800
        return solver_queue.VramSnapshot(
            free * mib,
            8200 * mib,
            {17: (8200 - free) * mib},
            "GPU-test",
        )

    def waiting():
        if not polls:
            assert activity == [0] and _runs(tmp_path, 0) == 0
        polls.append(None)
        assert len(polls) < 40

    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", snapshot)
    result = utils.submit_gpu_batch(
        group,
        _jobs(tmp_path, 1),
        size=0,
        vram_profiles=[("external-load", 3000 * mib)],
        on_activity=activity.append,
        on_wait=waiting,
    )
    assert result == [0] and _runs(tmp_path, 0) == 1
    assert activity == [0, 1, 0]


def test_auto_fills_more_slots_as_vram_returns(tmp_path, group, monkeypatch):
    from utils import solver_queue

    mib = solver_queue.MiB
    monkeypatch.setattr(solver_queue, "PROJECT", tmp_path)
    monkeypatch.setattr(gpu, "_solver_memory_low", lambda: False)
    monkeypatch.setattr(gpu, "solver_process_limit", lambda size: 8)
    activity = []

    def snapshot():
        free = 3900 if not activity else 11400
        return solver_queue.VramSnapshot(
            free * mib, 12000 * mib, {}, "GPU-test"
        )

    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", snapshot)
    assert utils.submit_gpu_batch(
        group,
        _jobs(tmp_path, 9, sleep_s=1.5, slow=(0,)),
        size=0,
        vram_profiles=[("auto-spare", 1700 * mib)] * 9,
        on_activity=activity.append,
    ) == [i * 10 for i in range(9)]
    assert activity[0] == 1 and max(activity) == 6 and activity[-1] == 0
    assert all(_runs(tmp_path, i) == 1 for i in range(9))


def test_solver_workers_respect_cuda_configuration(monkeypatch):
    from utils import solver_queue

    monkeypatch.setattr(solver_queue.shutil, "which", lambda _: "control")
    monkeypatch.setattr(
        solver_queue,
        "solver_vram_snapshot",
        lambda: pytest.fail("unexpected GPU probe"),
    )
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY"):
        with monkeypatch.context() as context:
            context.setenv(name, "existing")
            with solver_queue.solver_worker_env(8) as env:
                assert env is None
    with solver_queue.solver_worker_env(1) as env:
        assert env is None


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("visible", [None, "0"])
def test_mps_environment_is_private_and_released_on_error(
    monkeypatch, ready, visible
):
    from pathlib import Path
    from types import SimpleNamespace

    import psutil

    from utils import solver_queue

    for key in list(os.environ):
        if key == "CUDA_VISIBLE_DEVICES" or key.startswith("CUDA_MPS_"):
            monkeypatch.delenv(key)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(solver_queue.sys, "platform", "linux")
    monkeypatch.setattr(
        solver_queue.os, "geteuid", lambda: 1000, raising=False
    )
    monkeypatch.setattr(solver_queue.shutil, "which", lambda _: "control")
    monkeypatch.setattr(solver_queue, "solver_vram_snapshot", lambda: object())
    monkeypatch.setattr(psutil, "process_iter", lambda _: [])
    events = []

    def start(args, **kw):
        assert args == ["control", "-f"]
        directory = Path(kw["env"]["CUDA_MPS_PIPE_DIRECTORY"])
        (directory / "nvidia-cuda-mps-control.pid").write_text("123")
        events.append(directory)
        return SimpleNamespace(
            poll=lambda: None, wait=lambda timeout: events.append("exit")
        )

    def command(args, input, **kw):
        events.append(input.strip())
        assert Path(kw["env"]["CUDA_MPS_PIPE_DIRECTORY"]) == events[0]
        if input == "get_server_list\n":
            return SimpleNamespace(stdout="123\n")
        return SimpleNamespace(stdout="ACTIVE" if ready else "FAULT")

    monkeypatch.setattr(solver_queue.subprocess, "Popen", start)
    monkeypatch.setattr(solver_queue.subprocess, "run", command)
    with (
        pytest.raises(RuntimeError, match="deliberate"),
        solver_queue.solver_worker_env(8) as env,
    ):
        assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ
        assert bool(env) is ready
        if ready:
            assert Path(env["CUDA_MPS_PIPE_DIRECTORY"]) == events[0]
        raise RuntimeError("deliberate")
    assert events[-2:] == ["quit", "exit"]
    assert not events[0].exists()
