"""Snapshot preservation, budgets and legacy restore."""

import pickle
from datetime import datetime

import pytest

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
