"""Snapshot preservation, budgets and legacy restore."""

import pickle
from datetime import datetime

import pytest
from streamlit.testing.v1 import AppTest

import state_manager as snapshots


class _State:
    def __init__(self, payload):
        self.payload = payload

    def export_state(self):
        return self.payload

    def import_state(self, payload):
        self.payload = payload


def test_snapshot_write_budget_preserves_old_file(tmp_path, monkeypatch):
    manager = snapshots.StateManager(tmp_path)
    path = tmp_path / "named.pkl"
    manager._write_pickle(path, {"old": True})
    original = path.read_bytes()
    monkeypatch.setattr(snapshots, "MAX_SNAPSHOT_BYTES", 64)

    with pytest.raises(snapshots.SnapshotTooLargeError, match="exceeds"):
        manager._write_pickle(path, {"large": b"x" * 1024})

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_widgets_only_save_and_legacy_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshots, "worker_memory_budget", lambda: 10**8)
    manager = snapshots.StateManager(tmp_path)
    data, widgets = _State({"samples": [1]}), _State({"mode": "test"})
    assert manager.save_snapshot("widgets", data, widgets, ["Viewer"], include_data=False)
    with (tmp_path / "widgets.pkl").open("rb") as stream:
        preferences = pickle.load(stream)
    assert preferences["data"] == {}
    assert preferences["metadata"]["format_version"] == snapshots.SNAPSHOT_FORMAT_VERSION
    assert preferences["metadata"]["data_included"] is False

    with (tmp_path / "legacy.pkl").open("wb") as stream:
        pickle.dump(
            {
                "metadata": {"created_at": datetime.now(), "selected_plugins": ["Legacy"]},
                "data": {"historical": 1},
                "widgets": {"old": True},
            },
            stream,
        )
    assert manager.load_snapshot("legacy", data, widgets) == ["Legacy"]
    assert data.payload == {"historical": 1}
    assert widgets.payload == {"old": True}

    monkeypatch.setattr(snapshots, "worker_memory_budget", lambda: 1)
    with pytest.raises(snapshots.SnapshotTooLargeError, match="restore memory"):
        manager.load_snapshot("legacy", data, widgets)
    assert data.payload == {"historical": 1}


def test_restored_values_replace_outgoing_choices_with_typed_defaults():
    app = AppTest.from_string("""
import streamlit as st
from loguru import logger
from plugin import Plugin
from widget_manager import WidgetManager

class Fixture:
    global_rerun_scope = None
    create_widget = Plugin.create_widget
    def __init__(self):
        self.logger = logger
    def get_name(self):
        return "Fixture"

manager = WidgetManager()
fixture = Fixture()
st.button("Load", on_click=manager.import_state, args=({"Fixture": {"count": 3}},))
fixture.create_widget(manager, st.selectbox, "experiment", None, "index",
                      ("Experiment", ["Outdoor", "Indoor"]),
                      value_serializer=lambda x: ["Outdoor", "Indoor"].index(x) if x else None)
fixture.create_widget(manager, st.multiselect, "modes", "mode1", "default",
                      ("Modes", ["mode1", "mode2"]))
count = fixture.create_widget(manager, st.number_input, "count", 1,
                              args=("Count",))
st.text(type(count).__name__)
""").run()
    app.selectbox[0].set_value("Indoor")
    app.multiselect[0].set_value(["mode2"])
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert app.selectbox[0].value is None
    assert app.multiselect[0].value == ["mode1"]
    assert app.number_input[0].value == 3
    assert app.text[0].value == "int"
