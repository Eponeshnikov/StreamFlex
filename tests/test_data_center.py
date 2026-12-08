"""Storage grouping and the deletion fence behind the Data Center page."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils import data_center as dc


def _write(path: Path, size: int = 8) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_dataset_sidecars_are_part_of_the_unit(tmp_path):
    root = tmp_path / "output_data"
    dataset = root / dc.PEAK_DATASETS_DIR
    _write(dataset / "series.parquet" / "batch_0000.parquet", 10)
    _write(dataset / "series.source.json", 2)
    _write(dataset / "series.parquet.manifest.json", 3)

    units = dc._dataset_units(root)

    assert len(units) == 1
    unit = units[0]
    assert unit.group == "dataset"
    assert unit.size == 15
    assert {Path(part).name for part in unit.parts} == {
        "series.source.json",
        "series.parquet.manifest.json",
    }
    assert unit.delete_paths[0].endswith("series.parquet")


def test_peak_windows_and_datasets_have_distinct_catalog_entries(tmp_path):
    root = tmp_path / "output_data"
    for physical, group, scan in (
        (dc.PEAK_WINDOWS_DIR, "processed", dc._processed_units),
        (dc.PEAK_DATASETS_DIR, "dataset", dc._dataset_units),
    ):
        main = _write(root / physical / "series.parquet", 12)
        unit, = scan(root)
        assert Path(unit.path) == main
        assert unit.group == group


def test_trajectory_checkpoints_are_persistent_runs(tmp_path):
    trajectory = tmp_path / "output_data" / dc.CIR_TRAJECTORY_DIR
    ready = _write(trajectory / "run-hash" / "000-00000" / "result.checkpoint", 12)
    _write(ready.parent / "bus_000000.npy", 20)
    units = dc._cir_trajectory_units(trajectory)

    assert {unit.group for unit in units} == {"cir_trajectory"}
    assert {unit.category for unit in units} == {"CIR trajectories"}
    assert all(unit.role == "primary" for unit in units)
    assert dc.summarize(units)["reclaimable"] == 0


def test_resultsaver_inventories_nested_materialized_windows(tmp_path):
    root = tmp_path / "output_data"
    series = root / "plugins" / "resultsaver" / "trajectory"
    raw = _write(series / "raw" / "window_000000_000016.parquet", 12)
    processed = _write(
        series / "materialized" / "window_000000_000016_processed.parquet" / "batch_0000.parquet",
        15,
    )

    units = dc._resultsaver_units(root)

    assert {unit.group: Path(unit.path) for unit in units} == {
        "resultsaver_raw": raw,
        "resultsaver_processed": processed.parent,
    }


def test_sidecar_without_main_artifact_is_an_orphan(tmp_path):
    root = tmp_path / "output_data"
    _write(root / dc.PEAK_DATASETS_DIR / "gone.source.json", 4)

    units = dc._dataset_units(root)

    assert len(units) == 1
    assert units[0].group == "dataset_orphan"
    assert units[0].role == "temp"


def test_model_binary_and_json_are_one_unit(tmp_path):
    root = tmp_path / "output_data"
    _write(root / "models" / "peak.ubj", 32)
    _write(root / "models" / "peak.json", 4)

    units = dc._model_units(
        root, directory="models", group="model", category="Models"
    )

    assert len(units) == 1
    assert units[0].size == 36
    assert len(units[0].parts) == 1
    assert Path(units[0].parts[0]).name == "peak.json"


def test_first_component_store_follows_its_dataset(tmp_path):
    root = tmp_path / "output_data"
    _write(root / "first_component" / "series.parquet" / "batch_0000.parquet", 9)
    _write(root / "first_component" / "series.pkl.store" / "meta_v2.pkl", 3)
    _write(root / "first_component" / "export_1.pkl", 5)

    units = dc._first_component_units(root)

    by_group = {unit.group: unit for unit in units}
    assert by_group["first_component_dataset"].size == 12
    assert by_group["first_component_bundle"].size == 5


def test_cache_entries_group_by_producing_function(tmp_path, monkeypatch):
    cache = tmp_path / ".cache"
    _write(cache / "generate_cir^v2-aaa.pickle", 5)
    _write(cache / "generate_cir^v2-bbb.pickle", 7)
    _write(cache / "other^v2-ccc.pickle", 11)
    _write(cache / "generate_cir^v2-ddd.parts" / "rx0-12.pkl", 13)
    monkeypatch.setattr(dc, "all_cache_dirs", lambda: [str(cache)])

    units = dc._cache_units()

    category = next(unit for unit in units if unit.name == "generate_cir")
    assert category.kind == "category"
    assert category.files == 2
    assert category.size == 12
    assert len(category.parts) == 1
    assert any(unit.group == "cache_parts" for unit in units)


def test_unit_counts_file_types(tmp_path):
    root = tmp_path / "output_data"
    series = root / dc.PEAK_DATASETS_DIR / "series.parquet"
    _write(series / "a.parquet", 10)
    _write(series / "b.parquet", 5)
    _write(series / "c.json", 2)
    _write(series / "nested" / "d.npz", 3)

    unit = dc._dataset_units(root)[0]

    assert unit.types == (("parquet", 2), ("json", 1), ("npz", 1))
    contents = dc.unit_contents(unit, limit=10)
    assert {entry.name for entry in contents} == {
        "a.parquet",
        "b.parquet",
        "c.json",
        "nested",
    }
    nested = next(entry for entry in contents if entry.name == "nested")
    assert nested.is_dir and nested.files == 1 and nested.types == (("npz", 1),)


def test_data_disk_archive_is_scanned_once(tmp_path):
    base = tmp_path / "streamflex"
    _write(base / "archive" / "cleanup_1" / "output_data" / "a.parquet", 10)
    _write(base / "archive" / "cleanup_1" / "research" / "b.npz", 5)
    _write(base / "archive" / "old.zip", 3)
    _write(base / "output_data" / "plugins" / "x.parquet", 1)

    units = dc._data_disk_units(base)
    by_name = {unit.name: unit for unit in units}

    assert "output_data" not in {
        unit.name for unit in units if unit.rel.startswith("data disk · output_data")
    }
    assert by_name["output_data"].size == 10
    assert by_name["research"].size == 5
    assert by_name["old.zip"].size == 3
    assert by_name["output_data"].types == (("parquet", 1),)


def test_marks_roundtrip_and_prune(tmp_path, monkeypatch):
    monkeypatch.setenv(dc.MARKS_ENV, str(tmp_path / "marks.json"))
    dc.save_marks(
        {
            "/a/b": "stale",
            "/a/b/child": "actual",
            "/a/kept": "actual",
            "/a/unknown": "unknown",
        }
    )

    marks = dc.load_marks()
    assert marks == {"/a/b": "stale", "/a/b/child": "actual", "/a/kept": "actual"}

    pruned = dc.prune_marks(marks, ["/a/b"])
    assert pruned == {"/a/kept": "actual"}
    dc.save_marks(pruned)
    assert dc.load_marks() == {"/a/kept": "actual"}


def test_mark_key_is_stable_for_grouped_units(tmp_path):
    root = tmp_path / "output_data"
    series = root / dc.PEAK_DATASETS_DIR / "series.parquet"
    _write(series / "batch.parquet", 1)
    unit = dc._dataset_units(root)[0]
    assert dc.mark_key(unit) == str(series)

    category = dc.StorageUnit(
        path=str(tmp_path / ".cache" / "owner^v2-a.pickle"),
        rel=".cache/owner^v2",
        name="owner",
        group="cache_category",
        category="Cache",
        role="cache",
        kind="category",
        size=1,
        files=1,
        mtime=0.0,
        parts=(),
    )
    assert dc.mark_key(category) == str(tmp_path / ".cache" / "owner")


def test_list_directory_folders_first_and_keeps_index_names(tmp_path):
    folder = tmp_path / "tree"
    _write(folder / "000-00002" / "bus.npy", 4)
    _write(folder / "000-00000" / "bus.npy", 2)
    _write(folder / "notes.txt", 1)

    entries = dc.list_directory(folder)

    assert [entry.name for entry in entries] == [
        "000-00000",
        "000-00002",
        "notes.txt",
    ]
    assert entries[0].is_dir and entries[0].files == 1
    assert entries[0].types == (("npy", 1),)
    assert not entries[2].is_dir and entries[2].types == (("txt", 1),)


def test_type_breakdown_and_largest_files(tmp_path):
    root = tmp_path / "tree"
    _write(root / "a.parquet", 10)
    _write(root / "b.parquet", 30)
    _write(root / "c.json", 5)
    _write(root / "nested" / "d.npz", 20)

    breakdown = dc.type_breakdown((str(root),))
    assert [(item.extension, item.files, item.size) for item in breakdown] == [
        ("parquet", 2, 40),
        ("npz", 1, 20),
        ("json", 1, 5),
    ]
    largest = dc.type_files((str(root),), "parquet", limit=1)
    assert [entry.name for entry in largest] == ["b.parquet"]
    assert largest[0].size == 30
    assert set(dc.type_paths((str(root),), "parquet")) == {
        str(root / "a.parquet"),
        str(root / "b.parquet"),
    }


def test_delete_refuses_outside_roots_and_measured_data(tmp_path):
    outside = _write(tmp_path / "keep.bin")

    removed, freed, errors = dc.delete_paths([str(outside)])
    assert not removed and freed == 0 and errors
    assert outside.exists()

    measured = dc.PROJECT / "datasets" / "indelible.bin"
    removed, freed, errors = dc.delete_paths([str(measured)])
    assert not removed and errors
    assert "measured data" in errors[0]


def test_delete_refuses_symlinks(tmp_path, monkeypatch):
    real = _write(tmp_path / "real.bin")
    link = tmp_path / "link.bin"
    link.symlink_to(real)
    monkeypatch.setattr(dc, "delete_roots", lambda: (tmp_path.resolve(),))

    removed, _freed, errors = dc.delete_paths([str(link)])

    assert not removed and errors
    assert real.exists()


def test_delete_removes_allowed_tree_and_reports_bytes(tmp_path, monkeypatch):
    run = tmp_path / "plugins" / "resultsaver" / "run.parquet"
    _write(run / "batch_0000.parquet", 100)
    _write(run / "batch_0001.parquet", 50)
    monkeypatch.setattr(dc, "delete_roots", lambda: (tmp_path.resolve(),))

    removed, freed, errors = dc.delete_paths([str(run)])

    assert removed == [str(run)]
    assert freed == 150
    assert not errors
    assert not run.exists()


def test_catalogue_covers_every_scanned_group(tmp_path, monkeypatch):
    """A group the page cannot describe would render as a raw identifier."""
    from pages.data_center import catalog

    monkeypatch.setattr(
        dc,
        "_output_roots",
        lambda: [dc.PROJECT / "output_data"],
    )
    units = dc.scan_storage()
    groups = {unit.group for unit in units}
    missing = {
        group
        for group in groups
        if not group.startswith("experiment:")
        and group not in catalog.GROUPS
    }
    assert not missing


@pytest.mark.parametrize(
    ("group", "expected"),
    [
        ("dataset", "offline-peak-dataset"),
        ("resultsaver_processed", "online-saver-processed"),
        ("model", "offline-peak-model"),
        ("cir_trajectory", "online-cir-trajectory"),
    ],
)
def test_group_flow_links_resolve(group, expected):
    from pages.data_center import catalog

    assert catalog.group_meta(group).flow_id == expected
    assert catalog.flow_for(group) is not None
