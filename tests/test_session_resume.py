"""The two halves of surviving a closed browser.

`session_guard` keeps a running script alive when its websocket goes away;
`StateManager`'s autosave puts the state that run produced where the *next*
session can find it. Neither is exercised by the plugin-chain suite, and both
are patches against streamlit internals that a version bump can silently
invalidate — so they get pinned here.
"""

import os

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "apps", "autosave_app.py")


def _run(mode, snapshots_dir):
    os.environ["STREAMFLEX_AUTOSAVE_TEST_MODE"] = mode
    os.environ["STREAMFLEX_AUTOSAVE_TEST_DIR"] = str(snapshots_dir)
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return [str(item.value) for item in app.markdown]


def test_autosave_round_trip(tmp_path):
    """A fresh session gets back the data bus, widgets and plugin selection."""
    _run("save", tmp_path)
    assert (tmp_path / "_autosave.pkl").exists()
    assert (tmp_path / "_autosave.widgets.pkl").exists()

    selected, payload, widget = _run("restore", tmp_path)
    assert selected == repr(["CIR Generator", "Signal Channelizer"])
    assert payload == repr({"id": 7})
    assert widget == "128"


def test_restore_without_autosave_is_a_no_op(tmp_path):
    """No autosave on disk must not fail the run — it is the first-ever start."""
    selected, payload, widget = _run("restore", tmp_path)
    assert selected == "None"
    assert payload == "None"
    assert widget == "None"


def test_fresh_home_leaves_room_for_restored_autosave(tmp_path):
    from unittest.mock import Mock

    from state_manager import StateManager

    manager = StateManager(snapshots_dir=str(tmp_path))
    data = Mock()
    widgets = Mock()
    data.export_state.return_value = {}
    widgets.export_state.return_value = {"plugin": {}}
    assert manager.autosave(data, widgets, [], include_data=True) is None
    assert list(tmp_path.iterdir()) == []


def test_widgets_only_autosave_leaves_no_data_file(tmp_path):
    """The throttled half is genuinely skipped, not written empty."""
    _run("save_widgets_only", tmp_path)
    assert (tmp_path / "_autosave.widgets.pkl").exists()
    assert not (tmp_path / "_autosave.pkl").exists()

    # Widgets alone still restore the selection.
    selected, _payload, widget = _run("restore", tmp_path)
    assert selected == repr(["CIR Generator", "Signal Channelizer"])
    assert widget == "128"


def test_autosave_is_hidden_from_the_snapshot_picker(tmp_path):
    """`list_snapshots` feeds a selectbox; the autosave must not clutter it."""
    from state_manager import StateManager

    _run("save", tmp_path)
    (tmp_path / "user_snapshot.pkl").write_bytes(b"")

    assert StateManager(snapshots_dir=str(tmp_path)).list_snapshots() == [
        "user_snapshot"
    ]


def test_interrupted_write_keeps_the_previous_autosave(tmp_path):
    """An autosave that dies mid-write must not destroy the last good one."""
    import pickle

    from state_manager import StateManager

    state_mgr = StateManager(snapshots_dir=str(tmp_path))
    path = str(tmp_path / "_autosave.pkl")
    state_mgr._write_pickle(path, {"good": True})

    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        state_mgr._write_pickle(path, {"bad": Unpicklable()})

    with open(path, "rb") as handle:
        assert pickle.load(handle) == {"good": True}
    assert not (tmp_path / "_autosave.pkl.tmp").exists()


def test_data_autosave_backs_off_when_writes_are_slow():
    """A gigabyte-sized data bus must not be pickled on every interval tick."""
    import time

    from state_manager import (
        AUTOSAVE_BACKOFF_FACTOR,
        AUTOSAVE_DATA_INTERVAL_S,
        StateManager,
    )

    state_mgr = StateManager(snapshots_dir="snapshots")
    now = time.time()

    assert state_mgr.autosave_data_due(0.0, None) is True
    assert state_mgr.autosave_data_due(0.0, now) is False
    assert (
        state_mgr.autosave_data_due(0.0, now - AUTOSAVE_DATA_INTERVAL_S - 1)
        is True
    )

    # A 30 s write pushes the next one out to 20 * 30 s, past the interval.
    slow = 30.0
    assert (
        state_mgr.autosave_data_due(slow, now - AUTOSAVE_DATA_INTERVAL_S - 1)
        is False
    )
    assert (
        state_mgr.autosave_data_due(
            slow, now - AUTOSAVE_BACKOFF_FACTOR * slow - 1
        )
        is True
    )


def test_disconnect_does_not_stop_a_running_script():
    """The guard's whole point: a lost websocket must not abort a live run.

    Calls the real patched `WebsocketSessionManager.disconnect_session` over a
    real session manager, so a streamlit change that moves the stop elsewhere
    fails here instead of silently killing runs again. It runs inside an event
    loop because `AppSession.__init__` grabs the running one — the same reason
    the runtime only ever builds sessions on the server's loop.
    """
    import asyncio

    from streamlit.runtime.app_session import AppSessionState
    from streamlit.runtime.memory_session_storage import MemorySessionStorage
    from streamlit.runtime.memory_uploaded_file_manager import (
        MemoryUploadedFileManager,
    )
    from streamlit.runtime.script_data import ScriptData
    from streamlit.runtime.scriptrunner.script_cache import ScriptCache
    from streamlit.runtime.websocket_session_manager import (
        WebsocketSessionManager,
    )

    from session_guard import install_session_guards

    install_session_guards()

    class FakeClient:
        def write_forward_msg(self, msg):
            pass

    class FakeScriptRunner:
        def __init__(self):
            self.stop_requests = 0

        def request_stop(self):
            self.stop_requests += 1

    def make_manager():
        return WebsocketSessionManager(
            session_storage=MemorySessionStorage(),
            uploaded_file_manager=MemoryUploadedFileManager("/upload"),
            script_cache=ScriptCache(),
            message_enqueued_callback=None,
        )

    def connect(manager):
        session_id = manager.connect_session(
            client=FakeClient(),
            script_data=ScriptData(APP_PATH, is_hello=False),
            user_info={},
        )
        session = manager.get_active_session_info(session_id).session
        runner = FakeScriptRunner()
        session._scriptrunner = runner
        return session_id, session, runner

    async def check():
        # Script running: the disconnect must not reach the scriptrunner.
        manager = make_manager()
        session_id, session, runner = connect(manager)
        session._state = AppSessionState.APP_IS_RUNNING
        manager.disconnect_session(session_id)
        assert runner.stop_requests == 0
        # Everything else about the disconnect still happened.
        assert manager.get_active_session_info(session_id) is None
        assert manager.get_session_info(session_id) is not None
        # The suppression is scoped to that one call, not left latched.
        session.request_script_stop()
        assert runner.stop_requests == 1

        # Script idle: the disconnect stops it exactly as streamlit intends.
        manager = make_manager()
        session_id, session, runner = connect(manager)
        session._state = AppSessionState.APP_NOT_RUNNING
        manager.disconnect_session(session_id)
        assert runner.stop_requests == 1

    asyncio.run(check())


def test_install_session_guards_is_idempotent():
    """app.py and streamflex_app.py both call it; double-wrapping would leak."""
    from streamlit.runtime.websocket_session_manager import (
        WebsocketSessionManager,
    )

    from session_guard import install_session_guards

    install_session_guards()
    first = WebsocketSessionManager.disconnect_session
    install_session_guards()
    assert WebsocketSessionManager.disconnect_session is first
