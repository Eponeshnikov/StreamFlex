"""A detached session evicted from storage mid-run is parked, not stopped."""

import gc
from collections.abc import Callable
from typing import Protocol, cast

import pytest
from streamlit.runtime.app_session import AppSession, AppSessionState

import session_guard


class _ClockCache(Protocol):
    _timer: Callable[[], float]


@pytest.fixture(autouse=True)
def _guards():
    session_guard.install_session_guards()
    session_guard._PARKED.clear()
    yield
    session_guard._PARKED.clear()


def _session(state, calls):
    s = object.__new__(AppSession)
    s._state = state
    s.id = f"s-{len(calls)}"
    s.shutdown = lambda: calls.append(s.id)
    return s


def test_running_session_is_parked_and_released_after_the_script():
    calls = []
    s = _session(AppSessionState.APP_IS_RUNNING, calls)
    AppSession.__del__(s)
    assert calls == []  # nothing stopped
    assert id(s) in session_guard._PARKED
    assert session_guard._release_finished_sessions() == 0  # still running
    s._state = AppSessionState.APP_NOT_RUNNING
    assert session_guard._release_finished_sessions() == 1
    assert calls == [s.id] and not session_guard._PARKED


def test_idle_session_shuts_down_as_before():
    calls = []
    s = _session(AppSessionState.APP_NOT_RUNNING, calls)
    AppSession.__del__(s)
    assert calls == [s.id] and not session_guard._PARKED


def test_ttl_eviction_from_memory_storage_parks_a_running_session():
    from streamlit.runtime.memory_session_storage import MemorySessionStorage
    from streamlit.runtime.session_manager import SessionInfo

    clock = [0.0]
    storage = MemorySessionStorage(ttl_seconds=10)
    cast(_ClockCache, storage._cache)._timer = lambda: clock[0]
    calls = []
    running = _session(AppSessionState.APP_IS_RUNNING, calls)
    storage.save(SessionInfo(client=None, session=running))
    running_id = id(running)
    del running
    clock[0] = 100.0  # past the TTL
    other = _session(AppSessionState.APP_NOT_RUNNING, calls)
    storage.save(SessionInfo(client=None, session=other))  # triggers expiry
    gc.collect()
    assert calls == []
    assert running_id in session_guard._PARKED
