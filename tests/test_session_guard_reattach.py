"""A client that reattaches mid-run does not restart the running script.

On reconnect the frontend's first message is a ``rerun_script``, and with
``runner.fastReruns`` a rerun stops the running script on the spot. The guard
holds that one rerun back and replays it once the script has finished.
"""

import asyncio
from types import SimpleNamespace
from typing import cast

import pytest
from streamlit.proto.ClientState_pb2 import ClientState
from streamlit.runtime.app_session import AppSession, AppSessionState
from streamlit.runtime.fragment import MemoryFragmentStorage
from streamlit.runtime.memory_session_storage import MemorySessionStorage
from streamlit.runtime.scriptrunner import ScriptRunner, ScriptRunnerEvent
from streamlit.runtime.session_manager import ActiveSessionInfo
from streamlit.runtime.websocket_session_manager import WebsocketSessionManager

import session_guard


@pytest.fixture(autouse=True)
def _guards():
    session_guard.install_session_guards()
    session_guard._DETACHED.clear()
    yield
    session_guard._DETACHED.clear()


class _Runner:
    def __init__(self, log):
        self.log = log

    def request_stop(self):
        self.log.append("stop")

    def request_rerun(self, _rerun_data):
        self.log.append("rerun")
        return True


def _session(session_id, log: list[str], state=AppSessionState.APP_IS_RUNNING):
    s = object.__new__(AppSession)
    s.id = session_id
    s._state = state
    s._settled = None
    s._scriptrunner = cast(ScriptRunner, _Runner(log))
    s._client_state = ClientState()
    s._fragment_storage = MemoryFragmentStorage()
    s.disconnect_file_watchers = lambda: None
    s.register_file_watchers = lambda: None
    s.clear_session_caches = lambda: None
    s.is_resumable = lambda: True
    s.matches_user_info = lambda user_info: True
    s._create_scriptrunner = lambda initial_rerun_data: log.append(
        "new runner"
    )
    s.shutdown = lambda: None
    return s


def _manager():
    return WebsocketSessionManager(
        MemorySessionStorage(),
        None,  # ty: ignore[invalid-argument-type]
        SimpleNamespace(clear=lambda: None),  # ty: ignore[invalid-argument-type]
        None,
    )


def _reattach(manager, session):
    manager._active_session_info_by_id[session.id] = ActiveSessionInfo(
        client=None,  # ty: ignore[invalid-argument-type]
        session=session,
    )
    manager.disconnect_session(session.id)
    return manager.connect_session(
        client=None,  # type: ignore[arg-type]
        script_data=None,  # type: ignore[arg-type]
        user_info={},
        existing_session_id=session.id,
    )


def test_reattached_clients_rerun_waits_for_the_running_script():
    log = []
    s = _session("s1", log)
    assert _reattach(_manager(), s) == "s1"
    assert log == []  # the disconnect did not stop it either

    s.request_rerun(None)
    assert log == []  # held, the script keeps going
    s.request_rerun(None)
    assert log == ["stop", "new runner"]  # the user's next click is not held


def test_held_rerun_is_replayed_once_the_runner_shuts_down():
    log = []
    s = _session("s2", log)
    _reattach(_manager(), s)
    s.request_rerun(None)
    runner = s._scriptrunner

    async def _shutdown():
        s._event_loop = asyncio.get_running_loop()
        s._state = AppSessionState.APP_NOT_RUNNING
        AppSession._handle_scriptrunner_event_on_event_loop(
            s, runner, ScriptRunnerEvent.SHUTDOWN
        )

    asyncio.run(_shutdown())
    assert log == ["new runner"]
    assert getattr(s, session_guard._HELD_RERUN_ATTR) is None


def test_a_stale_runners_shutdown_does_not_replay():
    log = []
    s = _session("s3", log)
    _reattach(_manager(), s)
    s.request_rerun(None)

    async def _stale():
        s._event_loop = asyncio.get_running_loop()
        AppSession._handle_scriptrunner_event_on_event_loop(
            s, cast(ScriptRunner, _Runner(log)), ScriptRunnerEvent.SHUTDOWN
        )

    asyncio.run(_stale())
    assert log == []
    assert getattr(s, session_guard._HELD_RERUN_ATTR) is not None


def test_idle_reattach_reruns_at_once():
    log = []
    s = _session("s4", log, state=AppSessionState.APP_NOT_RUNNING)
    _reattach(_manager(), s)
    log.clear()  # an idle disconnect stops its (finished) runner, as always
    s.request_rerun(None)
    assert log == ["stop", "new runner"]


def test_script_that_ended_before_the_rerun_arrived_is_not_held():
    log = []
    s = _session("s5", log)
    _reattach(_manager(), s)
    s._state = AppSessionState.APP_NOT_RUNNING
    s.request_rerun(None)
    assert log == ["stop", "new runner"]


def test_detached_runs_lists_only_running_sessions_of_other_tabs():
    log = []
    manager = _manager()
    running = _session("run", log)
    idle = _session("idle", log, state=AppSessionState.APP_NOT_RUNNING)
    for s in (running, idle):
        manager._active_session_info_by_id[s.id] = ActiveSessionInfo(
            client=None,  # ty: ignore[invalid-argument-type]
            session=s,
        )
        manager.disconnect_session(s.id)

    assert [r["session_id"] for r in session_guard.detached_runs()] == ["run"]
    assert session_guard.detached_runs(exclude="run") == []
    running._state = AppSessionState.APP_NOT_RUNNING
    assert session_guard.detached_runs() == []
