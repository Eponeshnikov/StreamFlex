"""Coverage for the per-plugin storage-root choice.

Plugins that spill results to disk pick a root — the repo-local
``output_data/`` or the secondary data disk — and only the root moves: the
``plugins/<plugin>/<timestamp>/`` layout below it is identical either way.
The pieces that have to hold for that are the label→path resolution, the
path rebasing behind the path text inputs, and the ResultsSaver deletion
fence, which now has to accept a run folder on either disk while still
refusing everything else.
"""

import importlib.util
import json
import os

import pytest

import project_paths
import utils
from utils import storage

_SPEC = importlib.util.spec_from_file_location(
    "resultsaver_plugin_storage",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "plugins",
        "ResultsSaverPlugin",
        "plugin.py",
    ),
)
assert _SPEC and _SPEC.loader
rsp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rsp)


def test_project_root_is_the_default_and_always_usable():
    assert utils.DEFAULT_STORAGE_LABEL in utils.STORAGE_ROOTS
    assert (
        utils.STORAGE_ROOTS[utils.DEFAULT_STORAGE_LABEL]
        == utils.PROJECT_STORAGE_ROOT
    )
    assert utils.storage_root_status(utils.DEFAULT_STORAGE_LABEL) == (True, "")
    assert (
        utils.resolve_storage_root(utils.DEFAULT_STORAGE_LABEL)
        == utils.PROJECT_STORAGE_ROOT
    )


def test_unmounted_data_disk_falls_back_to_the_project_root(monkeypatch):
    """An unmounted mount point is an empty directory on the system drive.

    Writing a run into it would quietly fill ``/`` instead of the SSD, so the
    disk only counts as usable while something is mounted there.
    """
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    usable, reason = utils.storage_root_status("Data disk")
    assert not usable
    assert utils.DATA_DISK_MOUNT in reason
    assert (
        utils.resolve_storage_root("Data disk") == utils.PROJECT_STORAGE_ROOT
    )


def test_unknown_label_falls_back_instead_of_raising():
    usable, reason = utils.storage_root_status("Tape drive")
    assert not usable and "unknown" in reason
    assert (
        utils.resolve_storage_root("Tape drive") == utils.PROJECT_STORAGE_ROOT
    )


def test_storage_status_creates_nothing(tmp_path, monkeypatch):
    """It runs on every rerun; the plugins build their own run folder."""
    mount = tmp_path / "disk"
    mount.mkdir()
    monkeypatch.setattr(storage, "DATA_DISK_MOUNT", str(mount))
    monkeypatch.setattr(os.path, "ismount", lambda path: path == str(mount))
    monkeypatch.setitem(
        utils.STORAGE_ROOTS,
        "Data disk",
        str(mount / "streamflex" / "output_data"),
    )
    assert utils.storage_root_status("Data disk") == (True, "")
    assert list(mount.iterdir()) == []


def test_worker_reads_the_root_the_parent_exported(monkeypatch):
    """loky workers have no Streamlit session, only the env var."""
    monkeypatch.delenv(utils.STORAGE_ROOT_ENV, raising=False)
    assert utils.resolve_storage_root() == utils.PROJECT_STORAGE_ROOT
    monkeypatch.setenv(
        utils.STORAGE_ROOT_ENV, "/mnt/data/streamflex/output_data"
    )
    assert utils.resolve_storage_root() == "/mnt/data/streamflex/output_data"


def test_application_paths_ignore_research_catalog(tmp_path, monkeypatch):
    configs = tmp_path / "pages/local/configs"
    configs.mkdir(parents=True)
    (configs / "path_aliases.json").write_text(
        '{"output_data/dataset": "output_data/peak_datasets"}', encoding="utf-8"
    )
    research = tmp_path / "research" / "tools"
    research.mkdir(parents=True)
    (research / "artifact_layout.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(project_paths, "PROJECT", tmp_path)
    monkeypatch.setattr(project_paths, "APP_CONFIG_DIR", configs)
    resolved = project_paths.resolve_project_path("output_data/dataset/example")
    assert resolved == tmp_path / "output_data/peak_datasets/example"


def test_restored_paths_can_use_a_new_checkout_and_one_disk(tmp_path, monkeypatch):
    from utils.scene_mesh import _restored_scene_xml
    from widget_manager import _restored_widget_paths

    local = tmp_path / "pages/local"
    configs = local / "configs"
    origins = configs / "restored_roots"
    origins.mkdir(parents=True)
    (origins / "backup.json").write_text(json.dumps({
        "project": "/previous/StreamFlex", "data_disk": "/mnt/data/streamflex",
    }), encoding="utf-8")
    monkeypatch.setattr(project_paths, "PROJECT", tmp_path)
    monkeypatch.setattr(project_paths, "APP_CONFIG_DIR", configs)
    monkeypatch.setattr(project_paths, "APP_LOCAL_DIR", local)
    monkeypatch.setattr(os.path, "ismount", lambda _path: False)

    portable = "/previous/StreamFlex/sionna-scenes/house/mesh.ply"
    detached = "/mnt/data/streamflex/output_data/models/model.ubj"
    source = tmp_path / "scene.xml"
    raw_xml = f'<scene><string name="filename" value="{portable}"/></scene>'
    source.write_text(raw_xml, encoding="utf-8")
    rendered = _restored_scene_xml(source)
    assert rendered and str(tmp_path / "sionna-scenes/house/mesh.ply") in rendered
    assert source.read_text(encoding="utf-8") == raw_xml
    assert _restored_widget_paths({"files": [portable, detached]}) == {
        "files": [
            str(tmp_path / "sionna-scenes/house/mesh.ply"),
            str(local / "data_disk/output_data/models/model.ubj"),
        ],
    }


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [("processed", "peak_windows"), ("dataset", "peak_datasets")],
)
def test_peak_stage_paths_use_the_canonical_name_on_the_same_disk(
    tmp_path, monkeypatch, legacy, canonical
):
    root = tmp_path / "output_data"
    monkeypatch.setenv("STREAMFLEX_STORAGE_ROOT", str(root))
    artifact = root / canonical / "legacy.parquet"
    artifact.parent.mkdir(parents=True)
    artifact.touch()
    logical = project_paths.PROJECT / "output_data" / legacy / artifact.name
    assert project_paths.resolve_data_path(logical) == artifact
    assert project_paths.data_path_candidates(root / legacy / artifact.name) == (artifact,)


@pytest.mark.parametrize(
    "path, expected_suffix",
    [
        (
            "output_data/plugins/resultsaver/r.parquet",
            "plugins/resultsaver/r.parquet",
        ),
        ("output_data", ""),
        ("./output_data/peak_datasets/d.parquet", "peak_datasets/d.parquet"),
    ],
)
def test_rebase_moves_paths_under_a_known_root(path, expected_suffix):
    target = "/elsewhere/output_data"
    rebased = utils.rebase_storage_path(path, target)
    assert rebased == os.path.join(target, expected_suffix).rstrip("/")


def test_rebase_leaves_hand_typed_paths_alone():
    target = "/elsewhere/output_data"
    for path in ("/srv/exports/run.parquet", "relative/thing.parquet", ""):
        assert utils.rebase_storage_path(path, target) == path


def test_old_wiworld_streaming_output_uses_the_resultsaver_directory():
    stored = "output_data/processed/wiworld_tdd2047us_period6141us.parquet"
    expected = "output_data/plugins/resultsaver/wiworld_tdd2047us_period6141us_processed.parquet"
    assert rsp._materialized_output_path(stored, "output_data") == expected
    custom = "/srv/processed/wiworld.parquet"
    assert rsp._materialized_output_path(custom, "output_data") == custom


def test_rebase_is_reversible_between_roots():
    disk = utils.STORAGE_ROOTS["Data disk"]
    original = os.path.join(
        utils.PROJECT_STORAGE_ROOT, "plugins", "x", "y.bin"
    )
    moved = utils.rebase_storage_path(original, disk)
    assert moved.startswith(disk)
    assert (
        utils.rebase_storage_path(moved, utils.PROJECT_STORAGE_ROOT)
        == original
    )


def test_cleanup_fence_covers_every_storage_root():
    assert len(rsp.PLUGIN_OUTPUT_ROOTS) == len(utils.STORAGE_ROOTS)
    for root in utils.STORAGE_ROOTS.values():
        assert os.path.join(root, "plugins") in rsp.PLUGIN_OUTPUT_ROOTS


def test_cleanup_deletes_a_run_on_either_root(tmp_path):
    """A run written to the data disk must still be reclaimable."""
    roots = []
    victims = []
    for name in ("project", "disk"):
        run_dir = tmp_path / name / "output_data" / "plugins" / "opti" / "ts"
        run_dir.mkdir(parents=True)
        victim = run_dir / "signal.bin"
        victim.write_bytes(b"x" * 32)
        roots.append(str(tmp_path / name / "output_data" / "plugins"))
        victims.append(str(victim))

    removed, freed, errors = rsp.delete_source_files(victims, roots=roots)

    assert sorted(removed) == sorted(victims)
    assert freed == 64
    assert errors == []
    # Emptied run folders are pruned on both disks.
    for victim in victims:
        assert not os.path.exists(os.path.dirname(victim))


def test_cleanup_still_refuses_paths_outside_every_root(tmp_path):
    roots = [
        str(tmp_path / "project" / "output_data" / "plugins"),
        str(tmp_path / "disk" / "output_data" / "plugins"),
    ]
    dataset = tmp_path / "disk" / "output_data" / "dataset"
    dataset.mkdir(parents=True)
    keep = dataset / "keep.parquet"
    keep.write_bytes(b"data")

    removed, freed, errors = rsp.delete_source_files([str(keep)], roots=roots)

    assert removed == [] and freed == 0
    assert len(errors) == 1 and "outside" in errors[0]
    assert keep.exists()


# --------------------------------------------------------------------------
# Scratch (.tmp / .cache) — a separate choice from results
# --------------------------------------------------------------------------


def test_scratch_is_a_separate_choice_from_results():
    """Same labels, different roots: scratch may sit on the other disk."""
    assert set(utils.SCRATCH_ROOTS) == set(utils.STORAGE_ROOTS)
    assert utils.SCRATCH_ROOTS != utils.STORAGE_ROOTS
    assert utils.resolve_scratch_root(utils.DEFAULT_SCRATCH_LABEL) == (
        utils.PROJECT_SCRATCH_ROOT
    )


def test_project_scratch_keeps_the_historical_folder_names():
    assert utils.tmp_dir_for(utils.PROJECT_SCRATCH_ROOT) == ".tmp"
    assert utils.cache_dir_for(utils.PROJECT_SCRATCH_ROOT) == ".cache"


def test_data_disk_scratch_sits_beside_its_results_root():
    root = utils.SCRATCH_ROOTS["Data disk"]
    assert utils.tmp_dir_for(root) == os.path.join(root, ".tmp")
    assert utils.cache_dir_for(root) == os.path.join(root, ".cache")


def test_unmounted_scratch_disk_falls_back(monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    usable, reason = utils.scratch_root_status("Data disk")
    assert not usable and utils.DATA_DISK_MOUNT in reason
    assert (
        utils.resolve_scratch_root("Data disk") == utils.PROJECT_SCRATCH_ROOT
    )


def test_cache_dir_follows_the_process_scratch_root(monkeypatch):
    monkeypatch.setenv(utils.SCRATCH_ROOT_ENV, "/mnt/data/streamflex")
    assert utils.resolve_cache_dir() == "/mnt/data/streamflex/.cache"
    monkeypatch.delenv(utils.SCRATCH_ROOT_ENV)
    assert utils.resolve_cache_dir() == ".cache"


def test_scratch_listing_skips_unusable_roots(monkeypatch):
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    assert utils.all_tmp_dirs() == [".tmp"]
    assert utils.all_cache_dirs() == [".cache"]


# --------------------------------------------------------------------------
# cache_result honours the chosen directory
# --------------------------------------------------------------------------


def test_cache_result_writes_into_the_given_directory(tmp_path):
    cache_dir = tmp_path / "cache"
    calls = []

    def expensive(x):
        calls.append(x)
        return x * 2

    cached = utils.cache_result(cache_dir=str(cache_dir))(expensive)
    assert cached(21) == 42
    assert cached(21) == 42  # served from disk
    assert calls == [21]
    assert len(list(cache_dir.glob("expensive^*.pickle"))) == 1


def test_cache_key_is_independent_of_the_directory(tmp_path):
    """Moving the cache must not change what a call hashes to."""

    def f(x):
        return x

    left = utils.generate_cache_filename(str(tmp_path / "a"), f, 1, k=2)
    right = utils.generate_cache_filename(str(tmp_path / "b"), f, 1, k=2)
    assert os.path.basename(left) == os.path.basename(right)
    assert os.path.dirname(left) != os.path.dirname(right)


def test_cache_result_defaults_to_the_process_scratch_root(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(utils.SCRATCH_ROOT_ENV, str(tmp_path))

    def f(x):
        return x + 1

    assert utils.cache_result()(f)(1) == 2
    assert list((tmp_path / ".cache").glob("f^*.pickle"))


def test_cache_result_reset_recomputes(tmp_path):
    cache_dir = str(tmp_path / "cache")
    calls = []

    def f(x):
        calls.append(x)
        return x

    utils.cache_result(cache_dir=cache_dir)(f)(7)
    utils.cache_result(reset=True, cache_dir=cache_dir)(f)(7)
    assert calls == [7, 7]
