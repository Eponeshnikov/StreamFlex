"""Path attribution. A path counts once per distinct object, material or class."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

FAMILIES = ("operator", "vehicle", "tree", "carriage", "gantry", "other")
_FAMILY_TAGS = {
    "operator": ("operator", "person", "human", "pedestrian"),
    "vehicle": ("vehicle", "car", "cars", "truck", "van", "bus"),
    "tree": ("tree", "trees", "crown", "canopy", "trunk", "trunks", "foliage"),
    "carriage": ("carriage", "moving_plate"),
    "gantry": ("gantry",),
}


def family(record):
    """Explicit scene annotations take precedence over standard mesh tags."""
    if record.get("family") in FAMILIES:
        return record["family"]
    tokens = "_".join(
        str(record.get(k, "")) for k in ("id", "name", "material")
    ).lower()
    return _family(tokens)


@lru_cache(maxsize=8192)
def _family(tokens):
    for key, names in _FAMILY_TAGS.items():
        if any(
            re.search(rf"(?:^|[^a-z]){name}(?:$|[^a-z])", tokens)
            for name in names
        ):
            return key
    return "other"


def _totals(rows, ids, n, power):
    """Repeated bounces on one surface do not inflate its power share."""
    if not len(rows):
        return np.empty((0, 4), dtype=np.float64)
    unique = np.unique(rows * n + ids)
    ray, group = np.divmod(unique, n)
    counts = np.bincount(group, minlength=n)
    used = np.flatnonzero(counts)
    # The participating powers may overlap. The second power column partitions
    # every path equally among distinct entries and is therefore additive.
    weights = power[ray]
    shares = weights / np.bincount(ray)[ray]
    return np.column_stack(
        (
            used,
            counts[used],
            np.bincount(group, weights)[used],
            np.bincount(group, shares)[used],
        )
    )


def summary(data, catalog, power):
    """Numbers refer to append-only object IDs. Material IDs are first object IDs."""
    codes = data["interactions"]
    direct = ~np.any(codes, axis=1)
    result = {
        "total_power": power.sum(),
        "direct_power": power[direct].sum(),
        "direct_count": direct.sum(),
    }
    if "objects" not in data:
        return result
    paths, slots = np.nonzero(codes)
    objects = data["objects"][paths, slots].astype(np.int64)
    if np.any((objects < 0) | (objects >= len(catalog))):
        raise ValueError("Missing object identity for interaction")
    materials = {}
    mat = np.array(
        [
            materials.setdefault(r["material"], i)
            for i, r in enumerate(catalog)
        ],
        dtype=np.int64,
    )
    category = np.array(
        [FAMILIES.index(family(r)) for r in catalog], dtype=np.int64
    )
    result.update(
        by_object=_totals(paths, objects, len(catalog), power),
        by_material=_totals(paths, mat[objects], len(catalog), power),
        by_family=_totals(paths, category[objects], len(FAMILIES), power),
    )
    return result
