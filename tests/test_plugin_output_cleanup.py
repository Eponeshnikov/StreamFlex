"""Coverage for the App-page cleanup of per-plugin output folders: what it
lists under output_data/plugins/ and the guard that keeps deletion from
escaping that folder."""

import os

from streamflex_app import delete_plugin_outputs, list_plugin_outputs


def _make_tree(tmp_path):
    """A realistic output_data: two plugin runs, a saver parquet, a dataset."""
    plugin_root = tmp_path / "output_data" / "plugins"
    for run in ("20250101_000000", "20250102_000000"):
        run_dir = plugin_root / "signal_channelizer" / run
        run_dir.mkdir(parents=True)
        (run_dir / "signal.bin").write_bytes(b"x" * 1024)

    saver = plugin_root / "resultsaver"
    saver.mkdir(parents=True)
    (saver / "results.parquet").write_bytes(b"y" * 16)

    dataset = tmp_path / "output_data" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "keep.parquet").write_bytes(b"z" * 8)

    return str(plugin_root), dataset / "keep.parquet"


def test_list_plugin_outputs_reports_sizes_newest_first(tmp_path):
    plugin_root, _ = _make_tree(tmp_path)
    # Make the ordering unambiguous regardless of creation timestamps.
    older = os.path.join(plugin_root, "signal_channelizer", "20250101_000000")
    os.utime(older, (1, 1))

    outputs = list_plugin_outputs(plugin_root)

    assert sorted(outputs) == ["resultsaver", "signal_channelizer"]
    runs = outputs["signal_channelizer"]
    assert [name for name, _, _ in runs] == [
        "20250102_000000",
        "20250101_000000",
    ]
    assert all(size == 1024 for _, _, size in runs)
    # Loose files (the saver's parquets) are listed too, with their own size.
    assert outputs["resultsaver"] == [
        (
            "results.parquet",
            os.path.join(plugin_root, "resultsaver", "results.parquet"),
            16,
        )
    ]


def test_list_plugin_outputs_on_missing_root(tmp_path):
    assert list_plugin_outputs(str(tmp_path / "nope")) == {}


def test_delete_plugin_outputs_removes_runs_and_files(tmp_path):
    plugin_root, _ = _make_tree(tmp_path)
    outputs = list_plugin_outputs(plugin_root)
    targets = [path for _, path, _ in outputs["signal_channelizer"]] + [
        outputs["resultsaver"][0][1]
    ]

    removed, freed, errors = delete_plugin_outputs(targets, plugin_root)

    assert sorted(removed) == sorted(targets)
    assert freed == 1024 + 1024 + 16
    assert not errors
    assert list_plugin_outputs(plugin_root) == {
        "resultsaver": [],
        "signal_channelizer": [],
    }


def test_delete_plugin_outputs_refuses_paths_outside_plugin_root(tmp_path):
    plugin_root, keep = _make_tree(tmp_path)

    removed, freed, errors = delete_plugin_outputs(
        [str(keep.parent), plugin_root], plugin_root
    )

    assert removed == [] and freed == 0
    assert len(errors) == 2 and all("skipped" in e for e in errors)
    assert keep.exists()
    assert os.path.isdir(plugin_root)
