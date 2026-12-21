"""Grouping metadata for the scene selector.

``sionna-scenes/catalog.json`` says which scenes belong to a measurement
(an indoor room or an outdoor campaign) and which are standalone models.
Catalog IDs stay stable when their XML files move. Pass the ID-derived
path to code that caches a CIR, and use the asset path for filesystem I/O.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from project_paths import SCENES_PATH, resolve_project_path

SCENES_DIR = str(SCENES_PATH)
CATALOG_FILE = os.path.join(SCENES_DIR, "catalog.json")

#: Display order of the groups; anything unknown goes last.
GROUP_ORDER = (
    "acquisitions",
    "measured/indoor",
    "measured/outdoor",
    "standalone",
)

GROUP_LABELS = {
    "acquisitions": "CIR Lab · RT",
    "measured/indoor": "Измерения · комната 1405",
    "measured/outdoor": "Измерения · улица",
    "standalone": "Самостоятельные сцены",
}

_CACHE: tuple[int, dict] | None = None


def _catalog() -> dict:
    global _CACHE
    try:
        stamp = os.stat(CATALOG_FILE).st_mtime_ns
    except OSError:
        return {}
    if _CACHE is not None and _CACHE[0] == stamp:
        return _CACHE[1]
    try:
        with open(CATALOG_FILE, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    by_path = {}
    for entry in payload.get("scenes") or []:
        if isinstance(entry, dict) and entry.get("path"):
            by_path[str(entry["path"]).replace(os.sep, "/").lstrip("./")] = (
                entry
            )
    _CACHE = (stamp, by_path)
    return by_path


def _key(name: str) -> str:
    text = str(name).replace(os.sep, "/")
    if os.path.isabs(text):
        text = os.path.relpath(text, SCENES_DIR).replace(os.sep, "/")
    text = text.lstrip("./")
    prefix = "sionna-scenes/"
    text = text.removeprefix(prefix)
    return text


def entry_for(scene_name: str) -> dict | None:
    """Catalog entry for an XML path, a display name or an absolute path."""
    key = _key(scene_name)
    catalog = _catalog()
    if key in catalog:
        return catalog[key]
    return next(
        (
            entry
            for entry in catalog.values()
            if key in (entry.get("asset_path"), entry.get("solver_path"))
        ),
        None,
    )


def scene_selection_path(path: str) -> str:
    """Keep the original scene value stored in snapshots and cache keys."""
    entry = entry_for(path)
    if entry and entry.get("asset_path"):
        return os.path.join(SCENES_DIR, entry["path"])
    return path


def scene_pair(path: str | Path) -> tuple[Path, Path]:
    """Return solver and presentation XML for one scene, in that order.

    The catalog can link arbitrary file names. Prepared acquisitions use
    sibling solver.xml and scene.xml. Never guess a pair across directories.
    """
    file = resolve_project_path(path)
    entry = entry_for(str(file)) or {}
    if entry.get("solver_path"):
        solver = SCENES_PATH / entry["solver_path"]
        visual = SCENES_PATH / (entry.get("asset_path") or entry["path"])
    elif file.name in {"solver.xml", "scene.xml"}:
        solver, visual = (
            file.with_name("solver.xml"),
            file.with_name("scene.xml"),
        )
    else:
        return file, file
    if solver.is_file() and visual.is_file():
        return solver, visual
    return file, file


def discover_scene_files(directory: str | Path) -> dict[str, str]:
    """List scene IDs and their actual XML files."""
    root = Path(directory)
    if not root.is_dir():
        return {}
    scenes: dict[str, str] = {}
    catalogued_assets = set()
    if os.path.abspath(root) == SCENES_DIR:
        for key, entry in _catalog().items():
            asset = entry.get("asset_path")
            if entry.get("solver_path") and (root / (asset or key)).is_file():
                catalogued_assets.add(entry["solver_path"])
            if entry.get("archived"):
                # XMLs can share meshes with active studies. Exclude both the
                # alias and its target from discovery, keep explicit paths valid.
                catalogued_assets.update((key, asset or key))
                continue
            if asset and (root / asset).is_file():
                scenes[key] = str(root / asset)
                catalogued_assets.add(asset)

    def add(path: Path) -> None:
        key = path.relative_to(root).as_posix()
        if path.name == "solver.xml" and path.with_name("scene.xml").is_file():
            return
        if (
            key not in scenes
            and key not in catalogued_assets
            and path.is_file()
        ):
            scenes[key] = str(path)

    for current, directories, files in os.walk(root):
        folder = Path(current)
        descendants = []
        for name in sorted(directories):
            if name.startswith(".") or name == "__pycache__":
                continue
            if folder == root and name in {"measurement_sources", "_archive"}:
                continue
            child = folder / name
            if child.is_symlink():
                if child.is_dir():
                    for item in sorted(child.glob("*.xml")):
                        add(item)
            else:
                descendants.append(name)
        directories[:] = descendants
        for name in sorted(files):
            if name.endswith(".xml"):
                add(folder / name)
    return scenes


def group_of(scene_name: str) -> str:
    if _key(scene_name).startswith("acquisitions/"):
        return "acquisitions"
    entry = entry_for(scene_name)
    return str(entry.get("group") or "standalone") if entry else "standalone"


def group_label(group: str) -> str:
    return GROUP_LABELS.get(group, group)


def label_for(scene_name: str) -> str:
    """``group · display`` for a selector; the value itself is left alone."""
    if _key(scene_name).startswith("acquisitions/"):
        return f"CIR Lab · RT · {Path(scene_name).parent.name}"
    entry = entry_for(scene_name)
    if not entry:
        return str(scene_name)
    return f"{group_label(entry.get('group') or 'standalone')} · {scene_name}"


def sorted_items(items: dict) -> dict:
    """Reorder ``{display: path}`` by group, leaving keys and paths intact."""
    order = {name: i for i, name in enumerate(GROUP_ORDER)}

    def sort_key(item):
        display, path = item
        group = group_of(path)
        return (order.get(group, len(order)), group, display)

    return dict(sorted(items.items(), key=sort_key))
