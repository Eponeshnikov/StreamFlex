import os
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import cast

import polars as pl
import pytest

from utils import (
    _cgroup_v2_available_bytes,
    parquet_uncompressed_bytes_per_row,
    workers,
)


def test_cgroup_available_uses_tightest_parent_limit(tmp_path: Path):
    root = tmp_path / "cgroup"
    child = root / "app.slice" / "streamflex.scope"
    child.mkdir(parents=True)
    (tmp_path / "proc_cgroup").write_text(
        "0::/app.slice/streamflex.scope\n", encoding="utf-8"
    )

    for directory, limit, current in (
        (root, "max", 0),
        (root / "app.slice", 1_000, 300),
        (child, 900, 100),
    ):
        (directory / "memory.max").write_text(str(limit), encoding="utf-8")
        (directory / "memory.current").write_text(
            str(current), encoding="utf-8"
        )

    assert _cgroup_v2_available_bytes(root, tmp_path / "proc_cgroup") == 700


def test_parquet_estimate_uses_uncompressed_metadata(tmp_path: Path):
    path = tmp_path / "nested.parquet"
    frame = pl.DataFrame({"values": [[float(i)] * 2_000 for i in range(8)]})
    frame.write_parquet(path, compression="zstd")

    estimate = parquet_uncompressed_bytes_per_row(path)

    assert estimate > path.stat().st_size / frame.height
    assert estimate >= 2_000 * 8


def test_full_dict_inference_handles_late_non_null_integer():
    rows: list[dict[str, int | None]] = [
        {"matched_true_index": None} for _ in range(100)
    ]
    rows.append({"matched_true_index": 0})

    frame = pl.from_dicts(rows, infer_schema_length=None)

    assert frame.schema["matched_true_index"] == pl.Int64
    assert frame[-1, "matched_true_index"] == 0


# --- How many config workers a machine can feed --------------------------
#
# `n_jobs` used to be whatever was typed in. On 2026-09-22 that was 16, and
# a 120-configuration run lost four configurations to CUDA OOM (two workers
# holding 8.7 and 9.3 GiB of a 24 GiB card) before the kernel killed the
# whole app at the cgroup's 100 GiB ceiling. The count is now measured, so
# what these pin is that every scarce resource can bind it and that the
# typed-in number is a ceiling rather than a floor.


def _plan(**kwargs):
    from utils import plan_worker_processes

    defaults = {
        "host_bytes_per_task": 1024**3,
        "device": "cpu",
    }
    defaults.update(kwargs)
    return plan_worker_processes(defaults.pop("n_tasks", 100), **defaults)


def test_host_memory_binds_the_worker_count(monkeypatch):

    monkeypatch.setattr(workers, "available_memory_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 64)

    n, plan = _plan(host_bytes_per_task=2 * 1024**3, host_margin=0.5)

    # 10 GiB * 0.5 / 2 GiB = 2 workers, and it says so rather than just
    # coming out slow.
    assert n == 2
    assert plan["bound_by"] == "host_memory"


def test_requested_is_a_ceiling_never_a_floor(monkeypatch):

    monkeypatch.setattr(workers, "available_memory_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 64)

    # Asking for fewer than the machine allows is honoured...
    assert _plan(host_bytes_per_task=1024**2, requested=3)[0] == 3
    # ...asking for more than it allows is not. This is the whole bug.
    n, plan = _plan(host_bytes_per_task=4 * 1024**3, requested=16)
    assert n == 1
    assert plan["bound_by"] == "host_memory"


def test_never_more_workers_than_configurations(monkeypatch):

    monkeypatch.setattr(workers, "available_memory_bytes", lambda: 10 * 1024**3)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 64)

    n, plan = _plan(n_tasks=2, host_bytes_per_task=1024**2)
    assert n == 2
    assert plan["bound_by"] == "tasks"


def test_vram_counts_the_cuda_context_each_worker_parks(monkeypatch):

    monkeypatch.setattr(workers, "available_memory_bytes", lambda: 900 * 1024**3)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(workers, "free_memory_bytes", lambda _d: 20 * 1024**3)

    class _Cuda:
        @staticmethod
        def is_available():
            return True

    monkeypatch.setitem(
        __import__("sys").modules, "torch", type("t", (), {"cuda": _Cuda})
    )

    # 20 GiB * 0.7 = 14 GiB to spend; a worker is its 440 MiB context plus
    # the 3 GiB it puts on the card, so four of them fit and a fifth does
    # not. Counting only the 3 GiB would have said four as well -- counting
    # neither is what said sixteen.
    n, plan = _plan(
        host_bytes_per_task=1024**2,
        device_bytes_per_task=3 * 1024**3,
        device="cuda",
    )
    assert n == 4
    assert plan["bound_by"] == "device_memory"


def test_cpu_device_never_looks_at_the_card(monkeypatch):

    monkeypatch.setattr(workers, "available_memory_bytes", lambda: 900 * 1024**3)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 8)

    def _boom(_device):
        raise AssertionError("asked for VRAM while computing on the host")

    monkeypatch.setattr(workers, "free_memory_bytes", _boom)

    n, plan = _plan(host_bytes_per_task=1024**2, device="cpu")
    assert n == 8
    assert "device_memory" not in plan["limits"]


def test_split_complex_payload_is_counted_once(monkeypatch):
    import numpy as np

    from utils import payload_array_bytes, worker_payload_bytes

    a = np.zeros((4, 1000), dtype=np.complex64)
    # This is the shape every payload on the bus travels in.
    entry = {"results": {"a": {"re": np.real(a), "im": np.imag(a)}}}
    assert payload_array_bytes(entry) == a.nbytes

    small = {"results": {"a": np.zeros(10, dtype=np.float32)}}
    # The largest entry, not the average: a worker can draw the big one.
    assert worker_payload_bytes(
        [small, entry], working_set_factor=1.0
    ) == a.nbytes


def test_memmapped_payload_is_not_charged_to_ram(tmp_path):
    import numpy as np

    from utils import payload_array_bytes

    # A payload whose arrays were spilled to disk carries paths, and a path
    # is not a gigabyte of RAM -- budgeting it as one is how a run that
    # would fit goes sequential.
    spilled = {"results": {"signal": {"data": str(tmp_path / "sig.bin")}}}
    assert payload_array_bytes(spilled) == 0

    del np


def test_signal_files_a_worker_loads_are_counted_by_size(tmp_path):
    from utils import payload_file_bytes

    # The OptiReceiver worker reads the whole memmap'd signal; counting the
    # path as nothing planned 4 workers into the cgroup's 100 GiB.
    (tmp_path / "s_re.bin").write_bytes(b"\0" * 1000)
    (tmp_path / "s_im.bin").write_bytes(b"\0" * 1000)
    entry = {
        "results": {
            "signal": {
                "re": str(tmp_path / "s_re.bin"),
                "im": str(tmp_path / "s_im.bin"),
            },
            "label": "not a file.bin",
            "note": str(tmp_path),
        }
    }
    assert payload_file_bytes(entry) == 2000
    assert payload_file_bytes([entry, {"x": 1}]) == 2000


# --- The delay-and-sum chunk cost model ----------------------------------
#
# The output shape the planner is built on has no path axis, while the loop
# holds the delays and both coefficient halves over exactly that axis. A
# constant cost per output element is therefore blind to the one term that
# grows, which is how a 54568-path configuration planned as if it cost
# 0.30 GiB, took 0.71, and sixteen workers doing it at once emptied a 24 GiB
# card. These pin the model against `torch.cuda.max_memory_allocated`
# measurements (float32, static delays, one time step) -- the numbers in
# the right column are what was measured, and the model must stay at or
# above them without running away.


def _delay_and_sum_block():
    import importlib.util
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / "SignalChannelizer"
        / "plugin.py"
    )
    spec = cast(
        ModuleSpec, importlib.util.spec_from_file_location("sc_plugin_costs", path)
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.DelayAndSumBlock(
        precision="single", use_cache=False, show_progress=False
    )


def test_chunk_cost_covers_every_measured_case():
    block = _delay_and_sum_block()
    # (num_paths, padded_length, measured bytes per output element)
    measured = [
        (2_000, 12_911, 32.3),
        (20_000, 12_911, 53.6),
        (54_568, 12_911, 118.4),
        (54_568, 13_485, 113.3),
    ]
    for num_paths, padded, observed in measured:
        estimate = block._bytes_per_output_element(
            num_samples=8_316, num_paths=num_paths, padded_length=padded
        )
        assert estimate >= observed, (
            f"{num_paths} paths: planner says {estimate} B/element, "
            f"measured {observed} — a budget under the truth is the OOM"
        )
        # ...and not so far above it that every block is split for nothing.
        assert estimate <= observed * 1.5


def test_chunk_cost_grows_with_the_path_axis():
    block = _delay_and_sum_block()

    def cost(num_paths):
        return block._bytes_per_output_element(
            num_samples=8_316, num_paths=num_paths, padded_length=13_485
        )

    # The whole point: this used to be flat, and flat is what never split.
    assert cost(100_000) > cost(10_000) > cost(1_000)
    # The path term is linear: the same step in paths costs the same
    # wherever it is taken.
    assert cost(300_000) - cost(200_000) == pytest.approx(
        cost(200_000) - cost(100_000), rel=0.05
    )


# --- joblib's spill folder ------------------------------------------------
#
# joblib hands its workers' array arguments over through a folder, and left
# to itself it picks /dev/shm — tmpfs, i.e. RAM belonging to no process. It
# is in neither the app's RSS nor the cgroup's usage, and it outlives what
# made it: measured on 2026-09-22, two Streamlit processes that had already
# died were still holding 50 GiB of it, which the next run started against.


def test_joblib_spill_goes_to_a_disk_not_to_tmpfs(tmp_path, monkeypatch):
    from utils import JOBLIB_TEMP_FOLDER_ENV, configure_joblib_temp_folder

    monkeypatch.delenv(JOBLIB_TEMP_FOLDER_ENV, raising=False)
    folder = configure_joblib_temp_folder(scratch_root=str(tmp_path))

    assert folder is not None
    assert Path(folder).is_dir()
    assert os.environ[JOBLIB_TEMP_FOLDER_ENV] == folder
    # Under the scratch root the user picked, which is a real disk, rather
    # than under /dev/shm or /tmp.
    assert Path(folder).is_relative_to(tmp_path)


def test_an_explicit_joblib_folder_is_a_decision_not_a_default(
    tmp_path, monkeypatch
):
    from utils import JOBLIB_TEMP_FOLDER_ENV, configure_joblib_temp_folder

    monkeypatch.setenv(JOBLIB_TEMP_FOLDER_ENV, "/somewhere/chosen")
    assert configure_joblib_temp_folder(scratch_root=str(tmp_path)) is None
    assert os.environ[JOBLIB_TEMP_FOLDER_ENV] == "/somewhere/chosen"


def test_sweep_removes_dead_owners_and_spares_live_ones(tmp_path):
    from utils import sweep_orphaned_joblib_folders

    dead = tmp_path / "joblib_memmapping_folder_999999_hash_uuid"
    live = tmp_path / f"joblib_memmapping_folder_{os.getpid()}_hash_uuid"
    other = tmp_path / "something_else"
    for directory in (dead, live, other):
        directory.mkdir()
        (directory / "payload.pkl").write_bytes(b"0" * 4096)

    removed, freed = sweep_orphaned_joblib_folders([str(tmp_path)])

    assert removed == 1
    assert freed == 4096
    assert not dead.exists()
    # A live pid is another session of this app, possibly mid-run.
    assert live.exists()
    assert other.exists()


def test_sweep_survives_a_directory_that_is_not_there(tmp_path):
    from utils import sweep_orphaned_joblib_folders

    # Start-up must not fail because /dev/shm is absent or unreadable.
    assert sweep_orphaned_joblib_folders([str(tmp_path / "nope")]) == (0, 0)


# --- Spilling the bus itself ---------------------------------------------


def test_spilled_arrays_read_back_identical(tmp_path):
    import numpy as np

    from utils import payload_array_bytes, spill_payload_arrays

    a = np.random.default_rng(0).normal(size=(4, 5000)).astype(np.float32)
    payload = [{"results": {"a": {"re": np.real(a), "im": np.real(a) * 2}}}]
    original = {k: v.copy() for k, v in payload[0]["results"]["a"].items()}

    spilled, moved = spill_payload_arrays(
        payload, str(tmp_path), min_bytes=1
    )

    assert moved == payload_array_bytes(original)
    for key, value in spilled[0]["results"]["a"].items():
        assert isinstance(value, np.memmap), f"{key} stayed in RAM"
        np.testing.assert_array_equal(value, original[key])


def test_small_arrays_are_left_in_ram(tmp_path):
    import numpy as np

    from utils import spill_payload_arrays

    payload = {"results": {"tiny": np.zeros(4, dtype=np.float32)}}
    spilled, moved = spill_payload_arrays(
        payload, str(tmp_path), min_bytes=1024
    )

    assert moved == 0
    assert not isinstance(spilled["results"]["tiny"], np.memmap)
    # Nothing written, so no directory to clean up later either.
    assert not tmp_path.exists() or not any(tmp_path.iterdir())


def test_spilled_arrays_stay_writable_for_torch(tmp_path):
    import numpy as np

    from utils import spill_payload_arrays

    # `torch.from_numpy` on a read-only array returns a tensor PyTorch
    # itself calls undefined to write to, so copy-on-write is the mode —
    # and a write must land without raising and without reaching the file.
    a = np.ones((2, 4096), dtype=np.float32)
    spilled, _ = spill_payload_arrays({"a": a}, str(tmp_path), min_bytes=1)
    out = spilled["a"]
    out[0, 0] = 42.0
    assert out[0, 0] == 42.0

    reread = np.load(
        str(next(Path(tmp_path).glob("*.npy"))), mmap_mode="r"
    )
    assert reread[0, 0] == 1.0, "a private write reached the shared file"


def test_old_spill_directories_go_only_after_the_new_one_is_in_place(tmp_path):
    from utils import drop_spill_directories

    previous = tmp_path / "1000"
    current = tmp_path / "2000"
    for directory in (previous, current):
        directory.mkdir()
        (directory / "bus_000000.npy").write_bytes(b"0" * 16)

    assert drop_spill_directories(str(tmp_path), keep=str(current)) == 1
    assert not previous.exists()
    assert current.exists()


def test_a_second_pass_does_not_delete_what_the_bus_is_reading(tmp_path):
    import numpy as np

    from utils import (
        drop_spill_directories,
        payload_spill_directories,
        spill_payload_arrays,
    )

    # The bug this pins: a payload that has already been spilled is made of
    # memmaps, and memmaps are left alone — so a second pass writes nothing
    # and its directory is never created. Sweeping everything but "the
    # newest" then deletes the files the bus is actually reading, and the
    # pass after that dies on `No such file or directory: bus_000006.npy`.
    a = np.full((4, 3000), 7.0, dtype=np.float32)
    payload = [{"results": {"a": a}}]

    first = tmp_path / "1000"
    payload, written = spill_payload_arrays(
        payload, str(first), min_bytes=1
    )
    assert written == a.nbytes

    second = tmp_path / "2000"
    payload, written_again = spill_payload_arrays(
        payload, str(second), min_bytes=1
    )
    assert written_again == 0, "re-spilled an array that was already on disk"
    assert not second.exists()

    keep = payload_spill_directories(payload)
    assert keep == {str(first.resolve())}
    assert drop_spill_directories(str(tmp_path), keep=keep) == 0
    assert first.exists()
    assert payload[0]["results"]["a"][0, 0] == 7.0


def test_a_directory_nothing_references_still_goes(tmp_path):
    import numpy as np

    from utils import (
        drop_spill_directories,
        payload_spill_directories,
        spill_payload_arrays,
    )

    stale = tmp_path / "1000"
    stale.mkdir()
    (stale / "bus_000000.npy").write_bytes(b"0" * 16)

    fresh, _ = spill_payload_arrays(
        [{"results": {"a": np.ones(4000, dtype=np.float32)}}],
        str(tmp_path / "2000"),
        min_bytes=1,
    )
    removed = drop_spill_directories(
        str(tmp_path), keep=payload_spill_directories(fresh)
    )

    assert removed == 1
    assert not stale.exists()
    assert (tmp_path / "2000").exists()


def test_a_failed_spill_keeps_the_array_rather_than_the_exception(tmp_path):
    import numpy as np

    from utils import spill_payload_arrays

    # Spilling is an optimisation, not a correctness requirement: a full
    # disk or a swept directory must not throw away a run that has already
    # been computed. The array stays in RAM and the run carries on.
    blocked = tmp_path / "not-a-directory"
    blocked.write_bytes(b"")

    a = np.arange(4000, dtype=np.float32)
    payload, written = spill_payload_arrays(
        {"a": a}, str(blocked / "under"), min_bytes=1
    )

    assert written == 0
    assert not isinstance(payload["a"], np.memmap)
    np.testing.assert_array_equal(payload["a"], a)
