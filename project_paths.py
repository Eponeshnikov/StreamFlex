"""Resolve former StreamFlex storage paths without filesystem aliases."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
SCENES_PATH = PROJECT / "sionna-scenes"
ACQUISITION_SCENES = SCENES_PATH / "acquisitions"
RAYS_PATH = PROJECT / "output_data/rays"
CHANNEL_CACHE = PROJECT / ".cache/cir_generator"
MEASURED_PLANS = PROJECT / "output_data/plugins/positions/acquisitions"
ACQUISITION_INPUTS = PROJECT / "datasets/acquisitions"
RESULTSAVER_PATH = Path("output_data/plugins/resultsaver")
APP_LOCAL_DIR = PROJECT / "pages/local"
APP_CONFIG_DIR = APP_LOCAL_DIR / "configs"
DATA_DISK_MOUNT = Path("/mnt/data")
MOUNTED_DATA_ROOT = DATA_DISK_MOUNT / "streamflex"
PEAK_WINDOWS_DIR = "peak_windows"
PEAK_DATASETS_DIR = "peak_datasets"
PEAK_WINDOWS_PATH = Path("output_data") / PEAK_WINDOWS_DIR
PEAK_DATASETS_PATH = Path("output_data") / PEAK_DATASETS_DIR


def config_path(relative: str | Path) -> Path:
    """Resolve configuration stored beside the installed application."""
    return APP_CONFIG_DIR / relative


def secondary_data_root() -> Path:
    if DATA_DISK_MOUNT.is_mount():
        return MOUNTED_DATA_ROOT
    return APP_LOCAL_DIR / "data_disk"


@lru_cache(maxsize=4)
def _read_aliases(path: Path, stamp: int) -> dict[Path, Path]:
    del stamp
    with path.open(encoding="utf-8") as stream:
        entries = json.load(stream)
    return {Path(old): PROJECT / new for old, new in entries.items()}


def _aliases() -> dict[Path, Path]:
    path = config_path("path_aliases.json")
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return {}
    return _read_aliases(path, stamp)


@lru_cache(maxsize=1)
def _read_origin_records(
    files: tuple[Path, ...],
) -> tuple[tuple[Path, str], ...]:
    origins = {}
    for path in files:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        for root, name in entry.items():
            if root not in {"project", "data_disk"} or not isinstance(
                name, str
            ):
                continue
            origin = Path(name)
            if origin.is_absolute() and origin != Path(origin.anchor):
                origins[origin] = root
    return tuple(sorted(origins.items(), key=lambda item: -len(item[0].parts)))


_PROJECT_ASSETS = frozenset(
    {"datasets", "output_data", "sionna-scenes", "snapshots"}
)


def rebase_saved_path(path: Path) -> Path:
    """Translate saved data paths from this installation's backup origins."""
    if not path.is_absolute():
        return path
    path = Path(os.path.abspath(path))
    if path.is_relative_to(PROJECT):
        return path
    data_disk = secondary_data_root()
    if path.is_relative_to(MOUNTED_DATA_ROOT):
        return data_disk / path.relative_to(MOUNTED_DATA_ROOT)
    if path.is_relative_to(data_disk):
        return path
    records = tuple(sorted(config_path("restored_roots").glob("*.json")))
    for origin, root in _read_origin_records(records):
        if not path.is_relative_to(origin):
            continue
        suffix = path.relative_to(origin)
        if not suffix.parts:
            continue
        if root == "project" and suffix.parts[0] == "configs":
            return config_path(suffix.relative_to("configs"))
        if root == "project" and (
            suffix.parts[0] in _PROJECT_ASSETS
            or suffix.is_relative_to("pages/local/configs")
        ):
            return PROJECT / suffix
        if root == "data_disk" and suffix.parts[0] in {
            "output_data",
            "archive",
        }:
            return data_disk / suffix
    return path


def resolve_project_path(
    path: str | Path, *, additional_aliases: dict[Path, Path] | None = None
) -> Path:
    """Return the current path for an absolute or project-relative name.

    Keep saved selection names and cache keys at the caller. Resolve here
    when accessing the filesystem. Paths outside this checkout are untouched.
    Callers with their own catalogs can supply additional mappings.
    """
    candidate = rebase_saved_path(Path(os.path.abspath(PROJECT / path)))
    aliases = _aliases()
    if additional_aliases is not None:
        aliases = additional_aliases | aliases
    visited: set[Path] = set()
    while candidate.is_relative_to(PROJECT):
        for ancestor in (candidate, *candidate.parents):
            key = ancestor.relative_to(PROJECT)
            target = aliases.get(key)
            if target is not None:
                if key in visited:
                    raise ValueError(f"Circular StreamFlex path: {path}")
                visited.add(key)
                candidate = target / candidate.relative_to(ancestor)
                break
            if ancestor == PROJECT:
                # Archived studies can mix XML and meshes with results in a
                # single folder. Only the geometry moved, preserving its tree.
                output = PROJECT / "output_data"
                if (
                    candidate.suffix.lower() in {".xml", ".ply", ".obj"}
                    and candidate.is_relative_to(output)
                    and not candidate.exists()
                ):
                    archived = (
                        SCENES_PATH
                        / "_archive"
                        / candidate.relative_to(output)
                    )
                    if archived.is_file():
                        return archived
                return candidate
    return candidate


def _storage_roots() -> tuple[Path, ...]:
    roots = []
    data_disk = secondary_data_root()
    if configured := os.environ.get("STREAMFLEX_STORAGE_ROOT"):
        storage = resolve_project_path(configured)
        if DATA_DISK_MOUNT.is_mount() or not storage.is_relative_to(
            DATA_DISK_MOUNT
        ):
            roots.append(storage)
    if data_disk.is_dir():
        roots.append(data_disk / "output_data")
    return tuple(dict.fromkeys(roots))


def _peak_stage_suffix(path: Path, output: Path) -> Path | None:
    if path.is_relative_to(output / PEAK_WINDOWS_DIR) or path.is_relative_to(
        output / PEAK_DATASETS_DIR
    ):
        return path.relative_to(output)
    return None


def data_path_candidates(path: str | Path) -> tuple[Path, ...]:
    """Canonical location and storage roots for a logical output-data path."""
    logical = rebase_saved_path(Path(os.path.abspath(PROJECT / path)))
    canonical = resolve_project_path(logical)
    output = PROJECT / "output_data"
    storage_roots = _storage_roots()
    if not logical.is_relative_to(output):
        for root in storage_roots:
            if logical.is_relative_to(root):
                relocated = resolve_project_path(
                    output / logical.relative_to(root)
                )
                if suffix := _peak_stage_suffix(relocated, output):
                    return (root / suffix,)
        return (canonical,)
    relative = _peak_stage_suffix(canonical, output) or logical.relative_to(
        output
    )
    return tuple(
        dict.fromkeys(
            [canonical, *(root / relative for root in storage_roots)]
        )
    )


def resolve_data_path(path: str | Path) -> Path:
    """Find a saved artifact without interpreting relative paths from cwd."""
    candidates = data_path_candidates(path)
    return next(
        (candidate for candidate in candidates if candidate.exists()),
        candidates[0],
    )
