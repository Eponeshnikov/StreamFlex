"""Resolve former StreamFlex storage paths without filesystem aliases."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
PEAK_WINDOWS_DIR = "peak_windows"
PEAK_DATASETS_DIR = "peak_datasets"
PEAK_WINDOWS_PATH = Path("output_data") / PEAK_WINDOWS_DIR
PEAK_DATASETS_PATH = Path("output_data") / PEAK_DATASETS_DIR


@lru_cache(maxsize=1)
def _aliases() -> dict[Path, Path]:
    with (PROJECT / "configs/path_aliases.json").open(encoding="utf-8") as stream:
        entries = json.load(stream)
    research = PROJECT / "research/tools/artifact_layout.json"
    if research.is_file():
        with research.open(encoding="utf-8") as stream:
            layout = json.load(stream)
        entries = layout["migrated"] | layout["aliases"] | entries
    return {Path(old): PROJECT / new for old, new in entries.items()}


def resolve_project_path(path: str | Path) -> Path:
    """Return the current path for an absolute or project-relative name.

    Keep saved selection names and cache keys at the caller. Resolve here
    when accessing the filesystem. Paths outside this checkout are untouched.
    """
    candidate = Path(os.path.abspath(PROJECT / path))
    aliases = _aliases()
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
                return candidate
    return candidate


def _storage_roots() -> tuple[Path, ...]:
    roots = []
    mounted = os.path.ismount("/mnt/data")
    if configured := os.environ.get("STREAMFLEX_STORAGE_ROOT"):
        storage = resolve_project_path(configured)
        if mounted or not storage.is_relative_to(Path("/mnt/data")):
            roots.append(storage)
    if mounted:
        roots.append(Path("/mnt/data/streamflex/output_data"))
    return tuple(dict.fromkeys(roots))


def _peak_stage_suffix(path: Path, output: Path) -> Path | None:
    if path.is_relative_to(output / PEAK_WINDOWS_DIR) or path.is_relative_to(
        output / PEAK_DATASETS_DIR
    ):
        return path.relative_to(output)
    return None


def data_path_candidates(path: str | Path) -> tuple[Path, ...]:
    """Canonical location and storage roots for a logical output-data path."""
    logical = Path(os.path.abspath(PROJECT / path))
    canonical = resolve_project_path(logical)
    output = PROJECT / "output_data"
    storage_roots = _storage_roots()
    if not logical.is_relative_to(output):
        for root in storage_roots:
            if logical.is_relative_to(root):
                relocated = resolve_project_path(output / logical.relative_to(root))
                if suffix := _peak_stage_suffix(relocated, output):
                    return (root / suffix,)
        return (canonical,)
    relative = _peak_stage_suffix(canonical, output) or logical.relative_to(output)
    return tuple(dict.fromkeys([canonical, *(root / relative for root in storage_roots)]))


def resolve_data_path(path: str | Path) -> Path:
    """Find a saved artifact without interpreting relative paths from cwd."""
    candidates = data_path_candidates(path)
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])
