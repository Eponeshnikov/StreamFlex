"""A solve that ran out of VRAM waits for sibling processes, never for itself."""

import utils.gpu
from pages.scene_preview import solver


def _setup(monkeypatch, others, free_seq):
    free = iter(free_seq)
    monkeypatch.setattr(utils.gpu, "gpu_memory_held_by_others", lambda: others)
    monkeypatch.setattr(utils.gpu, "device_free_bytes", lambda: next(free))
    monkeypatch.setattr(solver, "release_drjit_buffers", lambda: None)
    monkeypatch.setattr(solver, "DEVICE_OOM_POLL_S", 0.0)


def test_waits_while_a_sibling_holds_the_card(monkeypatch):
    gib = 1024**3
    _setup(monkeypatch, 6 * gib, [1 * gib, 1 * gib, 3 * gib])
    import time

    assert solver.wait_for_device_memory(time.time())


def test_alone_on_the_card_does_not_wait(monkeypatch):
    _setup(monkeypatch, 900 * 1024**2, [0])  # a desktop's share, no solver
    import time

    assert not solver.wait_for_device_memory(time.time())


def test_gives_up_after_the_budget(monkeypatch):
    _setup(monkeypatch, 6 * 1024**3, [0])
    import time

    assert not solver.wait_for_device_memory(
        time.time() - solver.DEVICE_OOM_WAIT_S - 1
    )
