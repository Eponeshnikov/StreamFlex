"""Disk inventory and guarded deletion behind the Data Center page.

The storage the application writes is not a flat pile of files: a ResultsSaver
run is a file *or* a directory of batch shards, a prepared dataset is a parquet
plus sidecars, a cache entry is ``Category^v2-<hash>.pickle`` next to its
resumable ``.parts`` directory.  Deleting one half of such a unit leaves the
other half unreadable, so this module groups the tree into *units* that are
safe to remove as a whole and never exposes a raw path the page may delete
without checking it again.

Scanning is deliberately plain ``os.scandir`` recursion: the page caches the
result and offers an explicit rescan, so one cold pass over the tree (hundreds
of thousands of files) is acceptable, while a second pass per rerun is not.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from project_paths import PEAK_DATASETS_DIR, PEAK_WINDOWS_DIR, PROJECT
from utils.storage import (
    CIR_TRAJECTORY_DIR,
    STORAGE_ROOTS,
    all_cache_dirs,
    all_tmp_dirs,
)

# ---------------------------------------------------------------- unit model

#: ``role`` is what the file means, not how safe it is:
#: - ``input``     provided with the project or measured once, not regenerable
#: - ``source``    scene geometry, expensive to rebuild
#: - ``primary``   a run that has no cheaper copy
#: - ``derived``   reproduced from a primary artifact by a page
#: - ``cache``     recomputed on demand by the application
#: - ``temp``      scratch, logs and previews
#: - ``archive``   research history
ROLES = ("input", "source", "primary", "derived", "cache", "temp", "archive")

#: Units whose role makes them a cleanup suggestion; the page maps this to a
#: badge colour.  ``protected`` units are shown but never selectable.
PROTECTED_ROLES = frozenset({"input"})

#: Roots the deletion fence accepts.  ``datasets/`` is intentionally absent:
#: measured data is the one thing the application cannot rebuild.
_DELETE_ROOTS = (
    "output_data",
    ".cache",
    ".tmp",
    "logs",
    "snapshots",
    "sionna-scenes",
    "research",
    "static/scene3d",
)

#: Never removed even when a path somehow lands inside a delete root.
_DELETE_DENY = (
    "output_data/.locks",
    "output_data/plugins/resultsaver/.historical",
    "sionna-scenes/_archive",
)


@dataclass(frozen=True, slots=True)
class UnitEntry:
    """One immediate child of a storage unit, for the "inside" panel."""

    name: str
    path: str
    size: int
    files: int
    is_dir: bool
    types: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class TypeInfo:
    """One file type inside a unit: count and total bytes."""

    extension: str
    files: int
    size: int


@dataclass(frozen=True, slots=True)
class StorageUnit:
    """One deletable thing: a file, a run directory, or a file group."""

    path: str
    """Main path.  A ``kind='group'`` unit may point at a representative file."""
    rel: str
    name: str
    group: str
    category: str
    role: str
    kind: str  # file | dir | group | category
    size: int
    files: int
    mtime: float
    parts: tuple[str, ...] = ()
    note: str = ""
    protected: bool = False
    root: str = "project"
    types: tuple[tuple[str, int], ...] = ()

    @property
    def delete_paths(self) -> tuple[str, ...]:
        return (self.path, *self.parts)

    @property
    def display(self) -> str:
        return self.rel


MARK_VALUES = ("actual", "stale", "unknown")
MARKS_ENV = "STREAMFLEX_DATA_CENTER_MARKS"
MARKS_FILE = Path("configs/data_center_marks.json")


def marks_path() -> Path:
    """Where the user's folder verdicts live.

    Project state, not application data: kept out of the scanned roots and
    gitignored, but still a file so it survives restarts and rescans.
    """
    override = os.environ.get(MARKS_ENV)
    if override:
        return Path(override)
    return PROJECT / MARKS_FILE


def load_marks() -> dict[str, str]:
    """Read ``path -> actual|stale``; unknown entries are not stored."""
    try:
        raw = json.loads(marks_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(path): value
        for path, value in raw.items()
        if value in MARK_VALUES and value != "unknown"
    }


def save_marks(marks: dict[str, str]) -> None:
    """Atomically persist the verdicts, dropping unknown/empty entries."""
    cleaned = {
        path: value
        for path, value in marks.items()
        if value in MARK_VALUES and value != "unknown"
    }
    target = marks_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, target)


def mark_key(unit: StorageUnit) -> str:
    """Stable key for a unit: real paths for folders, parents for groups."""
    if unit.kind == "category":
        return str(Path(unit.path).parent / unit.name)
    if unit.kind == "group":
        return str(Path(unit.path).parent)
    return unit.path


def prune_marks(marks: dict[str, str], deleted: list[str]) -> dict[str, str]:
    """Drop verdicts for paths that no longer exist after a deletion."""
    prefixes = tuple(os.path.normpath(path) for path in deleted)
    return {
        path: value
        for path, value in marks.items()
        if not any(
            path == prefix or path.startswith(prefix + os.sep)
            for prefix in prefixes
        )
    }


def human_bytes(size: float) -> str:
    """Format a byte count the way the storage panels do (binary units)."""
    size = float(size)
    if size <= 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


# ----------------------------------------------------------------- scanning


def _type_key(name: str) -> str:
    """File-type label used by the folder contents rows."""
    suffix = Path(name).suffix.lower().lstrip(".")
    return suffix or "(no ext)"


def _tree_profile(path: Path) -> tuple[int, int, float, Counter[str]]:
    """``(bytes, files, newest_mtime, per-extension counts)`` for a path."""
    counts: Counter[str] = Counter()
    try:
        if path.is_symlink():
            return 0, 0, 0.0, counts
        if not path.is_dir():
            stat = path.stat()
            counts[_type_key(path.name)] += 1
            return stat.st_size, 1, stat.st_mtime, counts
    except OSError:
        return 0, 0, 0.0, counts

    total = 0
    count = 0
    newest = 0.0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            stat = entry.stat(follow_symlinks=False)
                            total += stat.st_size
                            count += 1
                            newest = max(newest, stat.st_mtime)
                            counts[_type_key(entry.name)] += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return total, count, newest, counts


def _tree_stats(path: Path) -> tuple[int, int, float]:
    """``(bytes, files, newest_mtime)`` for a file or a directory tree."""
    total, count, newest, _counts = _tree_profile(path)
    return total, count, newest


def _types_tuple(counts: Counter[str]) -> tuple[tuple[str, int], ...]:
    return tuple((name, count) for name, count in counts.most_common())


def _rel(path: Path) -> tuple[str, str]:
    """Project-relative display path and the root label it belongs to."""
    try:
        return str(path.relative_to(PROJECT)), "project"
    except ValueError:
        pass
    for root in STORAGE_ROOTS.values():
        base = Path(root)
        if not base.is_absolute():
            base = PROJECT / base
        try:
            return f"data disk · {path.relative_to(base)}", "data disk"
        except ValueError:
            continue
    data_base = _data_disk_base()
    if data_base is not None:
        try:
            return f"data disk · {path.relative_to(data_base)}", "data disk"
        except ValueError:
            pass
    return str(path), "external"


def display_path(path: str | Path) -> str:
    """Project-relative path, or ``data disk · ...`` for the second disk."""
    return _rel(Path(path))[0]


def _unit(
    path: Path,
    *,
    group: str,
    category: str,
    role: str,
    kind: str,
    name: str | None = None,
    parts: tuple[Path, ...] = (),
    note: str = "",
    protected: bool | None = None,
) -> StorageUnit:
    size, files, mtime, counts = _tree_profile(path)
    for part in parts:
        part_size, part_files, part_mtime, part_counts = _tree_profile(part)
        size += part_size
        files += part_files
        mtime = max(mtime, part_mtime)
        counts.update(part_counts)
    rel, root = _rel(path)
    return StorageUnit(
        path=str(path),
        rel=rel,
        name=name or path.name,
        group=group,
        category=category,
        role=role,
        kind=kind,
        size=size,
        files=files,
        mtime=mtime,
        parts=tuple(str(part) for part in parts),
        note=note,
        protected=role in PROTECTED_ROLES if protected is None else protected,
        root=root,
        types=_types_tuple(counts),
    )


def _entries(path: Path) -> list[Path]:
    try:
        with os.scandir(path) as entries:
            return sorted(
                (Path(entry.path) for entry in entries if not entry.is_symlink()),
                key=lambda item: item.name,
            )
    except OSError:
        return []


def _dirs(path: Path) -> list[Path]:
    return [entry for entry in _entries(path) if entry.is_dir()]


def _files(path: Path) -> list[Path]:
    return [entry for entry in _entries(path) if entry.is_file()]


def _size_of(path: Path) -> int:
    return _tree_stats(path)[0]


def _data_disk_base() -> Path | None:
    """Root of the second SSD (parent of its ``output_data``)."""
    for label, root in STORAGE_ROOTS.items():
        if label != "Data disk":
            continue
        path = Path(root)
        if not path.is_absolute():
            path = PROJECT / path
        return path.parent
    return None


def _data_disk_units(base: Path | None = None) -> list[StorageUnit]:
    """Everything the project keeps on the data disk outside ``output_data``.

    ``output_data`` is covered by the per-plugin/dataset collectors; the
    archive tree and scene backups are not, and they are the largest files
    on that disk.
    """
    root = _data_disk_base() if base is None else base
    if root is None or not root.is_dir():
        return []

    units: list[StorageUnit] = []
    for entry in _entries(root):
        if entry.name in {"output_data", ".tmp", ".cache"}:
            continue
        if entry.name == "archive" and entry.is_dir():
            for item in _entries(entry):
                children = _dirs(item)
                if children:
                    # A cleanup snapshot repeats the familiar stage layout;
                    # expose each stage so one can be removed alone.
                    for child in children:
                        units.append(
                            _unit(
                                child,
                                group="data_disk_archive",
                                category="Data disk",
                                role="archive",
                                kind="dir",
                                note="Copied off the system disk by a cleanup run.",
                            )
                        )
                else:
                    units.append(
                        _unit(
                            item,
                            group="data_disk_archive",
                            category="Data disk",
                            role="archive",
                            kind="dir" if item.is_dir() else "file",
                            note="Copied off the system disk.",
                        )
                    )
            continue
        if entry.is_dir():
            units.append(
                _unit(
                    entry,
                    group="data_disk_copy",
                    category="Data disk",
                    role="archive",
                    kind="dir",
                    note="Project data kept on the second disk.",
                )
            )
        elif not entry.name.startswith("."):
            units.append(
                _unit(
                    entry,
                    group="data_disk_other",
                    category="Data disk",
                    role="archive",
                    kind="file",
                )
            )
    return units


def _output_roots() -> list[Path]:
    """Every results root that exists right now, project root first."""
    candidates = [PROJECT / "output_data"]
    for root in STORAGE_ROOTS.values():
        path = Path(root)
        if not path.is_absolute():
            path = PROJECT / path
        if path.exists() and path.resolve() != (PROJECT / "output_data").resolve():
            candidates.append(path)
    return list(dict.fromkeys(candidates))


# ---------------------------------------------------- per-section collectors


_PROCESSED = re.compile(
    r"(?P<stem>.+?)_processed(?P<side>_no_eve|_eve)?(?P<stamp>_\d{8}_\d{6})?\.parquet$"
)


def _resultsaver_units(root: Path) -> list[StorageUnit]:
    """Scan flat ResultsSaver runs and series stored in raw/materialized folders."""
    directory = root / "plugins" / "resultsaver"
    units = _resultsaver_directory_units(directory)
    for series in _dirs(directory):
        if series.name.startswith(".") or series.suffix == ".parquet":
            continue
        for stage in _entries(series):
            if stage.name in {"raw", "materialized"} and stage.is_dir():
                units.extend(_resultsaver_directory_units(stage))
            else:
                units.append(
                    _unit(
                        stage,
                        group="resultsaver_archive" if stage.is_dir() else "resultsaver_other",
                        category="Results",
                        role="archive" if stage.is_dir() else "primary",
                        kind="dir" if stage.is_dir() else "file",
                    )
                )
    return units


def _resultsaver_directory_units(directory: Path) -> list[StorageUnit]:
    entries = {entry.name: entry for entry in _entries(directory)}
    processed_stems = {
        match.group("stem")
        for name in entries
        if (match := _PROCESSED.match(name))
    }
    units: list[StorageUnit] = []

    for name, path in entries.items():
        if _PROCESSED.match(name):
            continue  # collected below, with its processed badge
        if path.is_dir():
            if name == ".historical":
                units.append(
                    _unit(
                        path,
                        group="resultsaver_archive",
                        category="Results",
                        role="archive",
                        kind="dir",
                        name=".historical",
                        note="Runs moved out of the active list by path aliases.",
                        protected=True,
                    )
                )
            elif name == ".rm36-replay":
                units.append(
                    _unit(
                        path,
                        group="resultsaver_replay",
                        category="Results",
                        role="cache",
                        kind="dir",
                        name=".rm36-replay",
                        note="Replay geometry kept by the ResultsSaver replay pass.",
                    )
                )
            elif name.endswith(".parquet"):
                unit = _unit(
                    path,
                    group="resultsaver_raw",
                    category="Results",
                    role="primary",
                    kind="dir",
                )
                units.append(unit)
            continue
        if name.endswith(".parquet"):
            units.append(
                _unit(
                    path,
                    group="resultsaver_raw",
                    category="Results",
                    role="primary",
                    kind="file",
                    parts=(
                        directory / f"{path.stem}.source.json",
                    ),
                )
            )
        else:
            units.append(
                _unit(
                    path,
                    group="resultsaver_other",
                    category="Results",
                    role="derived",
                    kind="file",
                )
            )

    for name, path in entries.items():
        match = _PROCESSED.match(name)
        if not match:
            continue
        units.append(
            _unit(
                path,
                group="resultsaver_processed",
                category="Results",
                role="derived",
                kind="dir" if path.is_dir() else "file",
                note="Self-contained copy: external plugin leaves are inlined.",
            )
        )

    # A processed copy makes its raw counterpart redundant, but only the
    # ResultsSaver checks that the processed file really is self-contained;
    # here the relation is a badge, never an automatic deletion.
    rewritten = []
    for unit in units:
        if unit.group != "resultsaver_raw":
            rewritten.append(unit)
            continue
        stem = unit.name.removesuffix(".parquet")
        redundant = stem in processed_stems
        rewritten.append(
            replace(
                unit,
                note=(
                    "Processed copy exists — raw file is usually redundant."
                    if redundant
                    else unit.note
                ),
            )
        )
    return rewritten


def _dataset_units(root: Path) -> list[StorageUnit]:
    """Prepared datasets: main parquet plus source/manifest/chunk sidecars."""
    return _main_sidecar_units(
        root / PEAK_DATASETS_DIR,
        group="dataset",
        category="Datasets",
        role="derived",
        sidecars=(
            "{stem}.source.json",
            "{stem}.parquet.manifest.json",
            "{stem}.parquet.chunks.json",
            "{stem}.parquet.config_meta",
        ),
        main_suffix=".parquet",
        note="Features and labels prepared from peak windows.",
    )


def _processed_units(root: Path) -> list[StorageUnit]:
    """Peak-window parquet series with their configuration metadata."""
    return _main_sidecar_units(
        root / PEAK_WINDOWS_DIR,
        group="processed",
        category="Peak windows",
        role="derived",
        sidecars=(
            "{stem}.parquet.config_meta",
            "{stem}.parquet.chunks.json",
        ),
        main_suffix=".parquet",
        note="Windows and labels produced by peak detection.",
    )


def _model_units(root: Path, *, directory: str, group: str, category: str) -> list[StorageUnit]:
    """XGBoost model pairs: ``<stem>.ubj`` with its ``<stem>.json`` twin."""
    folder = root / directory
    entries = {entry.name: entry for entry in _entries(folder)}
    units = []
    for name, path in entries.items():
        if not name.endswith(".ubj"):
            continue
        stem = name[: -len(".ubj")]
        twin = folder / f"{stem}.json"
        units.append(
            _unit(
                path,
                group=group,
                category=category,
                role="derived",
                kind="file",
                parts=(twin,) if twin.exists() else (),
                note="Model binary with its JSON definition.",
            )
        )
    for name, path in entries.items():
        if name.endswith((".ubj", ".json")):
            continue
        units.append(
            _unit(
                path,
                group=group,
                category=category,
                role="derived",
                kind="dir" if path.is_dir() else "file",
            )
        )
    return units


def _main_sidecar_units(
    folder: Path,
    *,
    group: str,
    category: str,
    role: str,
    sidecars: tuple[str, ...],
    main_suffix: str,
    note: str = "",
) -> list[StorageUnit]:
    if not folder.is_dir():
        return []
    entries = {entry.name: entry for entry in _entries(folder)}
    consumed: set[str] = set()
    units: list[StorageUnit] = []
    for name, path in entries.items():
        if not name.endswith(main_suffix):
            continue
        stem = name[: -len(main_suffix)]
        parts = tuple(
            folder / pattern.format(stem=stem)
            for pattern in sidecars
            if pattern.format(stem=stem) in entries
        )
        consumed.update(part.name for part in parts)
        units.append(
            _unit(
                path,
                group=group,
                category=category,
                role=role,
                kind="dir" if path.is_dir() else "file",
                parts=parts,
                note=note,
            )
        )
    for name, path in entries.items():
        if name in consumed or name.startswith("."):
            if name == ".historical" and path.is_dir():
                units.append(
                    _unit(
                        path,
                        group=f"{group}_archive",
                        category=category,
                        role="archive",
                        kind="dir",
                        note="Runs moved out of the active list by path aliases.",
                        protected=True,
                    )
                )
            continue
        if name.endswith(main_suffix) or name[: -len(main_suffix)] + main_suffix in entries:
            continue
        # A sidecar whose main artifact is gone: typically a cleanup leftover.
        units.append(
            _unit(
                path,
                group=f"{group}_orphan",
                category=category,
                role="temp",
                kind="file" if path.is_file() else "dir",
                note="Sidecar without its main artifact.",
            )
        )
    return units


def _first_component_units(root: Path) -> list[StorageUnit]:
    """Receiver exports, candidate datasets and their stores."""
    first = root / "first_component"
    if not first.is_dir():
        return []
    entries = {entry.name: entry for entry in _entries(first)}
    consumed: set[str] = set()
    units: list[StorageUnit] = []
    for name, path in entries.items():
        if name.endswith(".parquet") and path.is_dir():
            stem = name[: -len(".parquet")]
            store = first / f"{stem}.pkl.store"
            parts = (store,) if store.exists() else ()
            consumed.update(part.name for part in parts)
            units.append(
                _unit(
                    path,
                    group="first_component_dataset",
                    category="First component",
                    role="derived",
                    kind="dir",
                    parts=parts,
                    note="Candidate windows whose first ray is known.",
                )
            )
        elif name.endswith(".pkl.store") and name not in consumed:
            units.append(
                _unit(
                    path,
                    group="first_component_bundle",
                    category="First component",
                    role="primary",
                    kind="dir",
                    note="Receiver bundle exported for dataset preparation.",
                )
            )
        elif name.endswith(".pkl"):
            units.append(
                _unit(
                    path,
                    group="first_component_bundle",
                    category="First component",
                    role="primary",
                    kind="file",
                )
            )
        elif not name.startswith("."):
            units.append(
                _unit(
                    path,
                    group="first_component_other",
                    category="First component",
                    role="derived",
                    kind="dir" if path.is_dir() else "file",
                )
            )
    return units


def _experiment_units(root: Path) -> list[StorageUnit]:
    """Published simulation variants: one unit per immediate experiment folder.

    The deeper trees are qualitative studies (hundreds of trace variants, SFM
    image sets) where single files are not meaningful rows; the folder is what
    a person removes.  The unit keeps its file count, so a coarse row still
    says how much is inside.
    """
    experiments = root / "experiments"
    if not experiments.is_dir():
        return []
    units: list[StorageUnit] = []
    for experiment in _dirs(experiments):
        loose: list[Path] = []
        for child in _entries(experiment):
            if child.is_dir():
                units.append(
                    _unit(
                        child,
                        group=f"experiment:{experiment.name}",
                        category="Experiments",
                        role="primary",
                        kind="dir",
                        note="Published simulation study.",
                    )
                )
            elif child.suffix not in {".py", ".md", ".toml", ".lock"}:
                loose.append(child)
        if loose:
            # Hundreds of tiny configs and logs at the experiment root would
            # bury the one real folder; they go out as one group.
            size = 0
            mtime = 0.0
            counts: Counter[str] = Counter()
            for path in loose:
                path_size, _count, path_mtime, path_counts = _tree_profile(path)
                size += path_size
                mtime = max(mtime, path_mtime)
                counts.update(path_counts)
            display_rel, root_label = _rel(experiment)
            units.append(
                StorageUnit(
                    path=str(loose[0]),
                    rel=f"{display_rel}/ · {len(loose)} loose files",
                    name=f"{experiment.name} · loose files",
                    group=f"experiment:{experiment.name}",
                    category="Experiments",
                    role="primary",
                    kind="group",
                    size=size,
                    files=len(loose),
                    mtime=mtime,
                    parts=tuple(str(path) for path in loose[1:]),
                    note="Experiment configs, run status and logs.",
                    root=root_label,
                    types=_types_tuple(counts),
                )
            )
    return units


def _plugin_units(root: Path) -> list[StorageUnit]:
    """Plugin run folders and loose payload files, except ResultsSaver."""
    plugins = root / "plugins"
    if not plugins.is_dir():
        return []
    units: list[StorageUnit] = []
    for plugin in _dirs(plugins):
        if plugin.name == "resultsaver":
            continue
        if plugin.name == "rt_vna":
            units.extend(_rt_vna_units(plugin))
            continue
        for entry in _entries(plugin):
            if entry.suffix in {".py", ".toml", ".cfg", ".md"}:
                continue  # code and short docs that happen to live here
            group = {
                "optimal_receiver": "receiver_runs",
                "signal_channelizer": "signal_runs",
                "positions": "positions",
                "traffic": "traffic",
                "rt_vna_cross": "rt_vna_cross",
            }.get(plugin.name, plugin.name)
            units.append(
                _unit(
                    entry,
                    group=group,
                    category="Plugin runs",
                    role="primary",
                    kind="dir" if entry.is_dir() else "file",
                    note=(
                        "Saved signal arrays referenced by ResultsSaver."
                        if plugin.name == "signal_channelizer"
                        else "Saved receiver arrays referenced by ResultsSaver."
                        if plugin.name == "optimal_receiver"
                        else ""
                    ),
                )
            )
    return units


def _rt_vna_units(plugin: Path) -> list[StorageUnit]:
    units = []
    traces = plugin / "traces"
    if traces.is_dir():
        for entry in _entries(traces):
            units.append(
                _unit(
                    entry,
                    group="rt_vna_traces",
                    category="RT traces",
                    role="cache",
                    kind="dir",
                    note="Per-node RT traces, rebuilt on demand by CIR Lab.",
                )
            )
    # Jobs, tuned XML copies and the 1405 mesh folder are many small files
    # each; the folder is the unit a person would remove.
    for name, group, role, note in (
        ("jobs", "rt_vna_jobs", "cache", "Trace job descriptions and logs."),
        ("exports", "rt_vna_exports", "derived", "Exported RT/VNA archives."),
        ("scenes", "rt_vna_scenes", "source", "Scene XML tuned for tracing."),
        ("scene_1405", "rt_vna_scenes", "source", "Room 1405 meshes for tracing."),
    ):
        folder = plugin / name
        if folder.is_dir():
            units.append(
                _unit(
                    folder,
                    group=group,
                    category="RT traces",
                    role=role,
                    kind="dir",
                    note=note,
                )
            )
    for entry in _entries(plugin):
        if entry.name in {"traces", "jobs", "exports", "scenes", "scene_1405"}:
            continue
        if entry.is_file():
            # `full_grids.py` and its log are source files, not artifacts.
            continue
        units.append(
            _unit(
                entry,
                group="rt_vna_other",
                category="RT traces",
                role="cache",
                kind="dir",
            )
        )
    return units


def _misc_output_units(root: Path) -> list[StorageUnit]:
    """CSV, publications, notes, research copies and quarantine."""
    mapping = {
        "csv": ("CSV exports", "derived"),
        "publications": ("Publications", "primary"),
        "notes": ("Notes", "archive"),
        "research_runs": ("Research copies", "archive"),
        "quarantine": ("Quarantine", "archive"),
        "keygen_v2": ("Key material", "derived"),
    }
    units = []
    for name, (category, role) in mapping.items():
        folder = root / name
        if not folder.is_dir():
            continue
        for entry in _entries(folder):
            if entry.suffix == ".py":
                continue
            group = (
                "output_research_runs"
                if name == "research_runs"
                else name.lstrip(".")
            )
            units.append(
                _unit(
                    entry,
                    group=group,
                    category=category,
                    role=role,
                    kind="dir" if entry.is_dir() else "file",
                )
            )
    return units


# ----------------------------------------------------------------- caches


_CACHE_ENTRY = re.compile(r"(?P<owner>.+?)\^v2-(?P<hash>[0-9a-f]+)\.pickle$")


def _cache_units() -> list[StorageUnit]:
    """``.cache`` entries, grouped per producing function.

    ``cache_result`` drops a category wholesale once a function or its inputs
    change, and its files expire together, so the category — not the single
    hash — is the natural unit.  ``.parts`` directories are the resumable
    blocks of an unfinished ray-tracing entry and are individually deletable.
    """
    units: list[StorageUnit] = []
    roots = [root for root in dict.fromkeys(all_cache_dirs()) if Path(root).is_dir()]
    for raw_root in roots:
        folder = Path(raw_root)
        if not folder.is_absolute():
            folder = PROJECT / folder
        entries = _entries(folder)
        categories: dict[str, list[Path]] = {}
        for path in entries:
            name = path.name
            if path.is_dir():
                if name.endswith(".parts"):
                    units.append(
                        _unit(
                            path,
                            group="cache_parts",
                            category="Cache",
                            role="cache",
                            kind="dir",
                            note="Unfinished resumable cache entry.",
                        )
                    )
                else:
                    units.append(
                        _unit(
                            path,
                            group={
                                "okg2_scores": "cache_okg2",
                                "cir_comparison": "cache_cir",
                                "sweep_step_cache": "cache_sweep",
                            }.get(name, "cache_dir"),
                            category="Cache",
                            role="cache",
                            kind="dir",
                        )
                    )
                continue
            match = _CACHE_ENTRY.match(name)
            if match:
                categories.setdefault(match.group("owner"), []).append(path)
            elif not name.startswith("."):
                units.append(
                    _unit(
                        path,
                        group="cache_other",
                        category="Cache",
                        role="cache",
                        kind="file",
                    )
                )

        for owner, paths in categories.items():
            size = 0
            mtime = 0.0
            counts: Counter[str] = Counter()
            for path in paths:
                path_size, _count, path_mtime, path_counts = _tree_profile(path)
                size += path_size
                mtime = max(mtime, path_mtime)
                counts.update(path_counts)
            rel, root = _rel(folder / f"{owner}^v2")
            units.append(
                StorageUnit(
                    path=str(min(paths)),
                    rel=rel,
                    name=owner,
                    group="cache_category",
                    category="Cache",
                    role="cache",
                    kind="category",
                    size=size,
                    files=len(paths),
                    mtime=mtime,
                    parts=tuple(str(path) for path in paths[1:]),
                    note=f"{len(paths)} cache entries from {owner}.",
                    root=root,
                    types=_types_tuple(counts),
                )
            )
    return units


# ----------------------------------------------------------------- scratch

_SESSION_ENTRY = re.compile(r"streamflex-memmap-(?P<kind>live|work)-(?P<rest>.+)")


def _cir_trajectory_units(directory: Path) -> list[StorageUnit]:
    """A resumable generation and its backing arrays are a single run."""
    if directory.is_symlink():
        return []
    units = []
    for path in _entries(directory):
        manifest_path = path / "manifest.json"
        name = path.name
        if not manifest_path.is_symlink():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = {}
            if isinstance(manifest, dict):
                label = manifest.get("name")
                configurations = manifest.get("configurations")
                if (
                    not label
                    and isinstance(configurations, list)
                    and len(configurations) == 1
                    and isinstance(configurations[0], dict)
                ):
                    configuration = configurations[0]
                    scene = configuration.get("scene")
                    label = configuration.get("scenario_id") or (
                        Path(scene).stem if isinstance(scene, str) else configuration.get("model")
                    )
                if isinstance(label, str) and label.strip():
                    name = f"{label} · {path.name[:8]}"
        units.append(
            _unit(
                path,
                name=name,
                group="cir_trajectory",
                category="CIR trajectories",
                role="primary",
                kind="dir" if path.is_dir() else "file",
                note="Resumable CIR blocks and their backing arrays.",
            )
        )
    return units


def _tmp_units() -> list[StorageUnit]:
    """``.tmp`` spill directories, with liveness where the name carries a PID."""
    units: list[StorageUnit] = []
    for raw_root in dict.fromkeys(all_tmp_dirs()):
        tmp = Path(raw_root)
        if not tmp.is_absolute():
            tmp = PROJECT / tmp
        if not tmp.is_dir():
            continue
        for entry in _entries(tmp):
            name = entry.name
            note = ""
            role = "temp"
            protected = False
            group = "tmp_other"
            if name == "cir_bus":
                group = "tmp_bus"
                note = "CIR arrays published to the session bus."
            elif name == "joblib":
                group = "tmp_joblib"
                note = "joblib worker spill."
            elif name.startswith("streamflex-memmap"):
                group = "tmp_session"
                match = _SESSION_ENTRY.match(name)
                if match and match.group("kind") == "work":
                    pid = match.group("rest").split("-", 1)[0]
                    alive = _pid_alive(pid)
                    note = (
                        "Worker scratch (live PID)."
                        if alive
                        else "Worker scratch of a dead process."
                    )
                    protected = alive
                elif match:
                    note = "Arrays retained for a live session; delete only when idle."
                    protected = True
            units.append(
                _unit(
                    entry,
                    group=group,
                    category="Scratch",
                    role=role,
                    kind="dir" if entry.is_dir() else "file",
                    note=note,
                    protected=protected,
                )
            )
    return units


def _pid_alive(raw: str) -> bool:
    try:
        os.kill(int(raw), 0)
    except (ProcessLookupError, ValueError, OverflowError):
        return False
    except OSError:
        return True
    return True


# ---------------------------------------------------- scenes, snapshots, logs


def _scene_units() -> list[StorageUnit]:
    root = PROJECT / "sionna-scenes"
    if not root.is_dir():
        return []
    units: list[StorageUnit] = []

    def walk(folder: Path, depth: int) -> None:
        xmls = [entry for entry in _files(folder) if entry.suffix == ".xml"]
        children = _dirs(folder)
        if xmls or depth >= 3 or not children:
            units.append(
                _unit(
                    folder,
                    group="scene_archive" if "_archive" in folder.parts else "scene",
                    category="Scenes",
                    role="archive" if "_archive" in folder.parts else "source",
                    kind="dir",
                    note="Scene XML and its mesh folder.",
                    protected="_archive" in folder.parts,
                )
            )
            return
        for child in children:
            walk(child, depth + 1)

    for child in _dirs(root):
        if child.name.startswith("."):
            continue
        walk(child, 1)
    for entry in _files(root):
        units.append(
            _unit(
                entry,
                group="scene",
                category="Scenes",
                role="source",
                kind="file",
            )
        )
    return units


def _snapshot_units() -> list[StorageUnit]:
    snapshots = PROJECT / "snapshots"
    if not snapshots.is_dir():
        return []
    units = []
    for entry in _entries(snapshots):
        if entry.is_dir():
            units.append(
                _unit(
                    entry,
                    group="snapshot_history",
                    category="Snapshots",
                    role="archive",
                    kind="dir",
                    note="Older session snapshots kept by path aliases.",
                )
            )
        elif entry.suffix in {".pkl", ".zip"}:
            units.append(
                _unit(
                    entry,
                    group="snapshot",
                    category="Snapshots",
                    role="primary",
                    kind="file",
                    note="Saved session: widgets and selected plugin data.",
                )
            )
    return units


def _log_units() -> list[StorageUnit]:
    logs = PROJECT / "logs"
    if not logs.is_dir():
        return []
    return [
        _unit(
            entry,
            group="logs",
            category="Logs",
            role="temp",
            kind="dir" if entry.is_dir() else "file",
        )
        for entry in _entries(logs)
        if entry.is_file() or entry.name == "datasets"
    ]


def _static_units() -> list[StorageUnit]:
    scene3d = PROJECT / "static" / "scene3d"
    if not scene3d.is_dir():
        return []
    return [
        _unit(
            scene3d,
            group="static_cache",
            category="Static",
            role="cache",
            kind="dir",
            name="3D mesh cache",
            note="Binary meshes served by the three.js viewer; rebuilt on demand.",
        )
    ]


# -------------------------------------------------------- measured inputs


def _input_units() -> list[StorageUnit]:
    """Measured datasets: shown for context, fenced from deletion."""
    root = PROJECT / "datasets"
    if not root.is_dir():
        return []
    units = []
    for category_dir in _dirs(root):
        if category_dir.name.startswith("."):
            continue
        if category_dir.name in {"_certs"}:
            units.append(
                _unit(
                    category_dir,
                    group="dataset_input",
                    category="Inputs",
                    role="input",
                    kind="dir",
                    protected=True,
                )
            )
            continue
        for place in _dirs(category_dir):
            for entry in _entries(place):
                if entry.suffix in {".md", ".py"}:
                    continue
                units.append(
                    _unit(
                        entry,
                        group="dataset_input",
                        category="Inputs",
                        role="input",
                        kind="dir" if entry.is_dir() else "file",
                        protected=True,
                        note="Measured or published input, not regenerable.",
                    )
                )
        for entry in _files(category_dir):
            units.append(
                _unit(
                    entry,
                    group="dataset_input",
                    category="Inputs",
                    role="input",
                    kind="file",
                    protected=True,
                )
            )
    for entry in _files(root):
        if entry.suffix in {".json", ".md"}:
            units.append(
                _unit(
                    entry,
                    group="dataset_input",
                    category="Inputs",
                    role="input",
                    kind="file",
                    protected=True,
                )
            )
    return units


def _research_units() -> list[StorageUnit]:
    root = PROJECT / "research"
    if not root.is_dir():
        return []
    units = []
    skip = {".git", "__pycache__", "tools"}
    for direction in _dirs(root):
        if direction.name in skip:
            continue
        artifacts = direction / "artifacts"
        handled = set()
        if artifacts.is_dir():
            for store in _dirs(artifacts):
                for entry in _entries(store):
                    units.append(
                        _unit(
                            entry,
                            group="research_work" if store.name == "work" else "research_runs",
                            category="Research",
                            role="archive" if store.name in {"archive", "_archive"} else "primary",
                            kind="dir" if entry.is_dir() else "file",
                        )
                    )
                handled.add(store.name)
            for entry in _files(artifacts):
                units.append(
                    _unit(
                        entry,
                        group="research_runs",
                        category="Research",
                        role="primary",
                        kind="file",
                    )
                )
        for entry in _entries(direction):
            if entry.name in handled or entry.name == "artifacts":
                continue
            if entry.suffix in {".py", ".md", ".toml", ".tsv"}:
                continue
            units.append(
                _unit(
                    entry,
                    group="research_other",
                    category="Research",
                    role="primary" if entry.name == "results" else "archive",
                    kind="dir" if entry.is_dir() else "file",
                )
            )
    return units


# ------------------------------------------------------------------- public


def scan_storage() -> list[StorageUnit]:
    """Every storage unit the Data Center can show.

    Missing roots are skipped rather than reported, and symlinks are never
    followed: a linked scene or dataset must not make its target deletable
    through a second path.
    """
    units: list[StorageUnit] = []
    for root in _output_roots():
        units.extend(_cir_trajectory_units(root / CIR_TRAJECTORY_DIR))
        units.extend(_resultsaver_units(root))
        units.extend(_plugin_units(root))
        units.extend(_dataset_units(root))
        units.extend(_processed_units(root))
        units.extend(
            _model_units(root, directory="models", group="model", category="Models")
        )
        units.extend(
            _model_units(
                root,
                directory="first_component_models",
                group="first_component_model",
                category="First component",
            )
        )
        units.extend(_first_component_units(root))
        units.extend(_experiment_units(root))
        units.extend(_misc_output_units(root))

    units.extend(_data_disk_units())
    units.extend(_cache_units())
    units.extend(_tmp_units())
    units.extend(_snapshot_units())
    units.extend(_scene_units())
    units.extend(_input_units())
    units.extend(_research_units())
    units.extend(_log_units())
    units.extend(_static_units())
    return _sort_units(_dedupe_units(units))


def _dedupe_units(units: list[StorageUnit]) -> list[StorageUnit]:
    """Keep the physical path when an additional configured root reaches it."""
    seen: dict[str, StorageUnit] = {}
    for unit in units:
        try:
            real = os.path.realpath(unit.path)
        except OSError:
            real = unit.path
        existing = seen.get(real)
        if existing is None:
            seen[real] = unit
            continue
        canonical = Path(unit.path).resolve() == Path(unit.path).absolute()
        if canonical:
            seen[real] = unit
    return list(seen.values())


def _sort_units(units: list[StorageUnit]) -> list[StorageUnit]:
    order = {
        role: index
        for index, role in enumerate(
            ("primary", "derived", "source", "archive", "cache", "temp", "input")
        )
    }
    return sorted(units, key=lambda unit: (order.get(unit.role, 9), -unit.size))


def _iter_files(paths: tuple[str, ...]):
    """Yield ``(path, bytes)`` for every regular file under the paths."""
    for raw in paths:
        base = Path(raw)
        try:
            if base.is_symlink():
                continue
            if base.is_file():
                yield base, base.stat().st_size
                continue
            if not base.is_dir():
                continue
        except OSError:
            continue
        stack = [base]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                yield Path(entry.path), entry.stat(
                                    follow_symlinks=False
                                ).st_size
                        except OSError:
                            continue
            except OSError:
                continue


def type_breakdown(paths: tuple[str, ...]) -> list[TypeInfo]:
    """Bytes and file count per extension, largest first."""
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    for path, size in _iter_files(paths):
        extension = _type_key(path.name)
        counts[extension] += 1
        sizes[extension] += size
    return [
        TypeInfo(extension, counts[extension], sizes[extension])
        for extension in sorted(
            counts, key=lambda name: (-sizes[name], name)
        )
    ]


def type_files(
    paths: tuple[str, ...], extension: str, limit: int = 200
) -> list[UnitEntry]:
    """Largest individual files of one extension, for the drill-down."""
    found: list[tuple[Path, int]] = [
        (path, size)
        for path, size in _iter_files(paths)
        if _type_key(path.name) == extension
    ]
    found.sort(key=lambda item: -item[1])
    return [
        UnitEntry(
            name=path.name,
            path=str(path),
            size=size,
            files=1,
            is_dir=False,
            types=((extension, 1),),
        )
        for path, size in found[:limit]
    ]


def list_directory(path: str | Path) -> list[UnitEntry]:
    """Immediate entries of one folder, folders first then names.

    Folders keep their numeric/index names, so ``000-00069`` stays in the
    order a file manager shows instead of being sorted by size.
    """
    base = Path(path)
    if not base.is_dir() or base.is_symlink():
        return []
    entries: list[UnitEntry] = []
    for entry in _entries(base):
        size, files, _mtime, counts = _tree_profile(entry)
        entries.append(
            UnitEntry(
                name=entry.name,
                path=str(entry),
                size=size,
                files=files,
                is_dir=entry.is_dir(),
                types=_types_tuple(counts),
            )
        )
    entries.sort(key=lambda item: (not item.is_dir, item.name.casefold()))
    return entries


def type_paths(paths: tuple[str, ...], extension: str) -> list[str]:
    """Every file of one extension, for deleting just that type."""
    return [
        str(path)
        for path, _size in _iter_files(paths)
        if _type_key(path.name) == extension
    ]


def unit_contents(unit: StorageUnit, limit: int = 12) -> list[UnitEntry]:
    """Immediate children of a unit, largest first.

    A folder row must say what is inside it without expanding the whole tree:
    a ResultsSaver run is 157 batch files, a cache category is 174 pickles.
    For grouped units the members are the unit's own paths; for a directory
    the immediate entries are measured; for a single file there is nothing.
    """
    base = Path(unit.path)
    measured: list[tuple[Path, int, int, bool, Counter[str]]] = []
    if unit.kind in {"group", "category"}:
        for raw in unit.delete_paths:
            path = Path(raw)
            size, files, _mtime, counts = _tree_profile(path)
            measured.append((path, size, files, path.is_dir(), counts))
    elif base.is_dir() and not base.is_symlink():
        for entry in _entries(base):
            size, files, _mtime, counts = _tree_profile(entry)
            measured.append((entry, size, files, entry.is_dir(), counts))
    measured.sort(key=lambda item: -item[1])
    return [
        UnitEntry(
            name=path.name,
            path=str(path),
            size=size,
            files=files,
            is_dir=is_dir,
            types=_types_tuple(counts),
        )
        for path, size, files, is_dir, counts in measured[:limit]
    ]


def summarize(units: list[StorageUnit]) -> dict[str, int]:
    """Totals the page puts above the table."""
    total = sum(unit.size for unit in units)
    reclaimable = sum(
        unit.size
        for unit in units
        if unit.role in {"cache", "temp"} and not unit.protected
    )
    protected = sum(unit.size for unit in units if unit.protected)
    derived = sum(unit.size for unit in units if unit.role == "derived")
    return {
        "total": total,
        "reclaimable": reclaimable,
        "derived": derived,
        "protected": protected,
        "files": sum(unit.files for unit in units),
        "units": len(units),
    }


# ---------------------------------------------------------------- deletion


def delete_roots() -> tuple[Path, ...]:
    """Roots a deletion may touch, resolved and de-duplicated."""
    roots = [PROJECT / relative for relative in _DELETE_ROOTS]
    for root in STORAGE_ROOTS.values():
        base = Path(root)
        if not base.is_absolute():
            base = PROJECT / base
        roots.extend((base, base / ".cache", base / ".tmp"))
    data_base = _data_disk_base()
    if data_base is not None:
        roots.append(data_base)
    resolved = []
    for root in roots:
        try:
            candidate = root.resolve()
        except OSError:
            continue
        if candidate.exists():
            resolved.append(candidate)
    return tuple(dict.fromkeys(resolved))


def _delete_error(path: Path) -> str | None:
    """Why ``path`` must not be removed, or ``None`` when it is allowed."""
    try:
        real = path.resolve()
    except OSError as error:
        return f"{path}: {error}"
    if path.is_symlink() or real != path.absolute():
        return f"{path}: symlinks are not deleted"
    if real == PROJECT.resolve():
        return f"{path}: the project root is protected"
    if any(part == ".git" for part in real.parts):
        return f"{path}: repository metadata is protected"
    for denied in _DELETE_DENY:
        if real.is_relative_to((PROJECT / denied).resolve()):
            return f"{path}: protected location"
    if real.is_relative_to((PROJECT / "datasets").resolve()):
        return f"{path}: measured data is protected"
    inside = next(
        (root for root in delete_roots() if real.is_relative_to(root)),
        None,
    )
    if inside is None:
        return f"{path}: outside the delete roots"
    if real == inside:
        return f"{path}: the storage root itself is protected"
    return None


def delete_paths(paths: list[str]) -> tuple[list[str], int, list[str]]:
    """Delete files and directory trees, refusing anything outside the fence.

    Returns ``(removed, freed_bytes, errors)``.  A missing path is skipped
    silently: another session may have removed it between scan and click.
    """
    removed: list[str] = []
    errors: list[str] = []
    freed = 0
    for raw in dict.fromkeys(paths):
        path = Path(raw)
        error = _delete_error(path)
        if error:
            errors.append(error)
            continue
        if not path.exists():
            continue
        try:
            size = _size_of(path)
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            freed += size
            removed.append(raw)
        except OSError as error:
            errors.append(f"{raw}: {error}")
    return removed, freed, errors
