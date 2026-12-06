"""VRAM admission for queues of ray-tracing jobs."""

import json
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from project_paths import PROJECT

MiB = 1024**2
# A context alone reached 530 MiB during replay startup.
_SOLVER_CONTEXT_ONLY_BYTES = 768 * MiB


def solver_process_limit(size):
    """Zero selects the CPU capacity available to this process."""
    if size:
        return max(1, int(size))
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, count or 1)


def gpu_disabled():
    """Whether CUDA_VISIBLE_DEVICES explicitly asks for a CPU-only run."""
    return os.environ.get("CUDA_VISIBLE_DEVICES") == ""


# Peaks and floors measured in this process. A batch's profiles are new
# each call, but a warm child keeps the scene, so the second workload of
# the same scene must not be reserved as if it were cold again.
_PROCESS_LEDGER = {}


def process_vram_ledger():
    """Measured VRAM history shared by every batch in this process."""
    return _PROCESS_LEDGER


def admission_candidates(queue, contended_ooms, waits_for, busy):
    """Queued job indices admission may try, in order.

    A job waits for peers that were running beside it when it ran out of
    memory. One that has lost that way repeatedly gets a solo turn, but
    only while nothing else runs: it must not hold back the jobs behind
    it in the queue.
    """
    for index in queue:
        peers = waits_for.get(index)
        if peers and not any(peer.done() for peer in peers):
            continue
        if busy and contended_ooms[index] >= 2:
            continue
        yield index


@dataclass(frozen=True)
class VramSnapshot:
    free: int
    total: int
    processes: dict[int, int]
    device: str | None = None


def solver_vram_snapshot():
    """Measure the tracer's GPU without creating a CUDA context in the caller."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible == "":
        return None

    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True, timeout=1, stderr=subprocess.DEVNULL,
        ).splitlines()

    try:
        cards = [row.split(", ") for row in query("gpu", "index,uuid,memory.free,memory.total")]
        first = visible.split(",")[0] if visible else None
        if first is not None:
            cards = [card for card in cards if first == card[0] or card[1].startswith(first)]
        if len(cards) != 1:
            return None
        _, uuid, free, total = cards[0]
        processes = {}
        for row in query("compute-apps", "gpu_uuid,pid,used_memory"):
            gpu, pid, used = row.split(", ")
            if gpu == uuid and pid.isdecimal() and used.isdecimal():
                processes[int(pid)] = int(used) * MiB
        # A backend can allocate in a subprocess of its loky worker.
        families = processes.copy()
        for owner, used in processes.items():
            pid = owner
            while pid > 1:
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text()
                    pid = int(stat.rsplit(")", 1)[1].split()[1])
                except (OSError, ValueError, IndexError):
                    break
                families[pid] = families.get(pid, 0) + used
        return VramSnapshot(int(free) * MiB, int(total) * MiB, families, uuid)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class SolverVram:
    """Track cold peaks by workload and reserve only unallocated VRAM."""

    def __init__(self, profiles, ledger=None):
        self.profiles = profiles
        self.snapshot = None
        self.job_peaks = {}
        self.owner = f"{os.getpid()}:{uuid4().hex}"
        self.foreign = []
        self._ledger = ledger if ledger is not None else {}
        self._has_reservations = False

    def _entry(self, key):
        return self._ledger.setdefault(
            key, {"peak": 0, "floor": 0, "completed": False}
        )

    @contextmanager
    def admission(self):
        """Publish in-flight reservations across Lab and Generator launchers."""
        try:
            import fcntl
        except ImportError:
            yield {}
            return

        folder = PROJECT / ".tmp" / "worker-locks"
        folder.mkdir(parents=True, exist_ok=True)
        state = folder / "solver-vram.json"
        with (folder / "solver-vram.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                leases = json.loads(state.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                leases = {}
            for owner in list(leases):
                try:
                    os.kill(int(owner.split(":")[0]), 0)
                except ProcessLookupError:
                    del leases[owner]
                except PermissionError:
                    pass
            yield leases
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps(leases), encoding="utf-8")
            tmp.replace(state)

    def read_reservations(self, leases):
        device = self.snapshot.device if self.snapshot else None
        self.foreign = [
            job for owner, (gpu, jobs) in leases.items()
            if owner != self.owner and device is not None and gpu == device
            for job in jobs
        ]

    def publish(self, leases, inflight, slots):
        device = self.snapshot.device if self.snapshot else None
        if inflight and device is not None:
            leases[self.owner] = (device, [
                (self._pids(slots[slot]), self.demand(index))
                for index, slot, _started in inflight.values()
            ])
            self._has_reservations = True
        elif not inflight:
            leases.pop(self.owner, None)
            self._has_reservations = False

    def close(self):
        if self._has_reservations:
            with self.admission() as leases:
                leases.pop(self.owner, None)

    @staticmethod
    def _pids(pool):
        # A dedicated loky executor owns one process. If its process table
        # is unavailable, keep the full reservation.
        return list((getattr(pool, "_processes", None) or {}).copy())

    def demand(self, index):
        key, initial = self.profiles[index]
        entry = self._entry(key)
        peak = entry["peak"]
        estimate = peak * 11 // 10
        if not peak or not entry["completed"]:
            # Early samples often see only the CUDA context, before the
            # scene and solver reach their working set.
            estimate = max(initial, estimate)
        return max(estimate, entry["floor"])

    def start(self, index):
        self.job_peaks.pop(index, None)

    def finish(self, index):
        if self.job_peaks.pop(index, 0):
            self._entry(self.profiles[index][0])["completed"] = True

    def resident(self, pool):
        if self.snapshot is None or pool is None:
            return 0
        return sum(self.snapshot.processes.get(pid, 0) for pid in self._pids(pool))

    def sample(self, inflight, slots):
        self.snapshot = solver_vram_snapshot()
        for index, slot, _started in inflight.values():
            used = self.resident(slots[slot])
            if used > _SOLVER_CONTEXT_ONLY_BYTES:
                key, _ = self.profiles[index]
                entry = self._entry(key)
                entry["peak"] = max(used, entry["peak"])
                self.job_peaks[index] = max(used, self.job_peaks.get(index, 0))

    def available(self, inflight, slots):
        if self.snapshot is None:
            return None
        reserved = sum(
            max(0, self.demand(index) - self.resident(slots[slot]))
            for index, slot, _started in inflight.values()
        )
        reserved += sum(
            max(0, budget - sum(self.snapshot.processes.get(pid, 0) for pid in pids))
            for pids, budget in self.foreign
        )
        return self.snapshot.free - max(512 * MiB, self.snapshot.total * 3 // 100) - reserved

    def out_of_memory(self, index, pool, details, admitted_bytes):
        key, _ = self.profiles[index]
        sizes = re.findall(r"(?:allocate|allocating)\s+(\d+)\s+bytes", details, re.IGNORECASE)
        requested = max(map(int, sizes), default=0)
        # Concurrent jobs admitted under the same estimate report the same
        # planning failure. Each one proposes a bound from its own admission.
        entry = self._entry(key)
        entry["floor"] = max(
            entry["floor"], max(admitted_bytes, self.resident(pool) + requested) + 512 * MiB,
        )
