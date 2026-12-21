"""Lossless SISO ray blocks. Only the optional XYZ prefix is subject to a budget.

A .ray reference addresses a slot inside an eight-position .sfr container.
Each slot can depend on the block's first slot only. Exact repeated paths
share vertices. Float deltas are modular differences of their IEEE words.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pyarrow as pa

from . import ray_objects

BLOCK = 8
VERSION = 1


@dataclass(frozen=True)
class Budget:
    """None means no maximum. A zero maximum disables just the coordinates."""

    maximum: int | None = None
    mode: str = "all"
    percent: float = 100.0

    def __post_init__(self):
        if (
            self.mode not in ("all", "power", "count")
            or not 0 < self.percent <= 100
        ):
            raise ValueError("Invalid ray coordinate selection")
        if self.maximum is not None and (
            not isinstance(self.maximum, int) or self.maximum < 0
        ):
            raise ValueError("Invalid ray coordinate maximum")

    def count(self, ranked_power):
        n = len(ranked_power)
        if n and self.percent < 100:
            if self.mode == "count":
                n = math.ceil(n * self.percent / 100)
            elif self.mode == "power":
                acc = np.cumsum(ranked_power, dtype=np.float64)
                if acc[-1] > 0:
                    n = 1 + int(
                        np.searchsorted(acc, acc[-1] * (self.percent / 100))
                    )
                else:
                    n = 0
        return n if self.maximum is None else min(n, self.maximum)

    @classmethod
    def from_config(cls, config):
        if spec := config.get("ray_coordinates"):
            return cls(**spec)
        return cls(int(config.get("ray_geometry_limit", 0)))


def power_of(gains):
    a = np.asarray(gains, dtype=np.complex128)
    return a.real**2 + a.imag**2


def rank(gains, budget):
    power = power_of(gains)
    order = np.argsort(-power, kind="stable")
    return order, budget.count(power[order])


def scene_objects(scene, xml=None):
    """IDs in Paths.objects live only for this process. Persist mesh identities."""
    labels = {}
    if xml and Path(xml).is_file():
        for shape in ET.parse(xml).iter("shape"):
            key = shape.get("id", "")
            labels[key] = shape.get("name") or key
    table = {}
    for key, obj in scene.objects.items():
        name = obj.mi_mesh.id()
        table[int(obj.object_id)] = {
            "id": key,
            "name": labels.get(name) or labels.get(key) or key,
            "material": obj.radio_material.name,
            "triangles": int(obj.mi_mesh.face_count()),
        }
    return table


def bind_objects(data, lookup):
    """Map transient solver IDs to local stable object rows before writing."""
    codes = data["interactions"]
    valid = codes != 0
    objects = np.full(codes.shape, -1, np.int32)
    ids, inverse = np.unique(data["objects"][valid], return_inverse=True)
    records = [lookup.get(int(i)) for i in ids]
    if any(r is None for r in records):
        raise ValueError("Sionna returned an object outside the active scene")
    objects[valid] = inverse
    primitives = np.where(valid, data["primitives"].astype(np.int64), -1)
    sizes = np.asarray([r["triangles"] for r in records], dtype=np.int64)
    if np.any((primitives[valid] < 0) | (primitives[valid] >= sizes[inverse])):
        raise ValueError("Intersection outside the object's triangle table")
    # Include the passive meshes as well. This distinguishes a real zero in
    # attribution from an object that was absent from the solver scene.
    used = set(map(int, ids))
    records.extend(record for key, record in lookup.items() if key not in used)
    data.update(
        objects=objects,
        primitives=primitives.astype(np.int32),
        catalog=records,
    )


def ref(folder, index, side):
    return Path(folder) / f"{index:08d}-{side}.ray"


def location(path):
    if path.suffix != ".ray":
        return path
    index = int(path.stem.split("-")[0])
    return path.with_name(f"{index // BLOCK * BLOCK:08d}.sfr")


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def _lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _json(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


@lru_cache(maxsize=24)
def _catalog(path, stamp):
    return json.loads(path.read_bytes())["objects"]


def catalog(folder):
    path = folder / "objects.json"
    return _catalog(path, path.stat().st_mtime_ns) if path.is_file() else []


def _register(folder, frames):
    table = list(catalog(folder))
    numbers = {row["id"]: i for i, row in enumerate(table)}
    before = len(table)
    for data in frames.values():
        if "objects" not in data:
            continue
        indices = []
        for record in data.pop("catalog"):
            oid = record["id"]
            if oid not in numbers:
                numbers[oid] = len(table)
                table.append(record)
            elif table[numbers[oid]] != record:
                raise ValueError(
                    f"Object changed within a frozen trace: {oid}"
                )
            indices.append(numbers[oid])
        indices.append(-1)
        data["objects"] = np.asarray(indices, np.int32)[data["objects"]]
    if before != len(table):
        _atomic(
            folder / "objects.json",
            lambda f: f.write(_json({"version": VERSION, "objects": table})),
        )


def _matches(data, base):
    """Only reuse paths whose entire saved chain and coordinate bits agree."""

    def keys(d):
        parts = []
        for key in ("vertices", "interactions", "objects", "primitives"):
            if key in d:
                value = d[key][: len(d["vertices"])]
                parts.append(
                    np.ascontiguousarray(value)
                    .view("u1")
                    .reshape(len(value), -1)
                )
        row = np.column_stack(parts)
        return row.view(f"V{row.shape[1]}").ravel()

    if (
        base is None
        or not len(base["vertices"])
        or not len(data["vertices"])
        or not data["interactions"].shape[1]
        or any(
            (k in data) != (k in base)
            or (
                k in data
                and (
                    data[k].shape[1:] != base[k].shape[1:]
                    or data[k].dtype != base[k].dtype
                )
            )
            for k in (
                "a",
                "tau",
                "vertices",
                "interactions",
                "objects",
                "primitives",
            )
        )
    ):
        return None
    _, local, parent = np.intersect1d(
        keys(data), keys(base), return_indices=True
    )
    if len(local) < max(1, len(data["vertices"]) // 32):
        return None
    refs = np.zeros(len(data["vertices"]), np.uint32)
    refs[local] = parent + 1
    return refs


def _pack(arrays):
    fields, raw = {}, bytearray()
    for key, value in arrays.items():
        x = np.asarray(value)
        if x.dtype.kind not in "iufcb":
            raise ValueError(f"Unsupported field {key}")
        fields[key] = [x.dtype.str, x.shape]
        # Separate byte planes so exponent and high mantissa bytes compress together.
        raw.extend(
            np.ascontiguousarray(x)
            .view("u1")
            .reshape(-1, x.dtype.itemsize)
            .T.tobytes()
        )
    codec = pa.Codec("zstd", compression_level=5)
    meta = _json([fields, len(raw)])
    return (
        len(meta).to_bytes(4, "little")
        + meta
        + codec.compress(raw).to_pybytes()
    )


def _unpack(blob):
    end = 4 + int.from_bytes(blob[:4], "little")
    fields, length = json.loads(blob[4:end])
    if not 0 <= length <= 2**31:
        raise ValueError("Invalid ray block size")
    raw = pa.Codec("zstd").decompress(blob[end:], length)
    result, start = {}, 0
    for key, (kind, shape) in fields.items():
        dtype = np.dtype(kind)
        if dtype.kind not in "iufcb":
            raise ValueError(f"Unsupported field {key}")
        size = math.prod(shape) * dtype.itemsize
        planes = np.frombuffer(raw, "u1", size, start).reshape(
            dtype.itemsize, -1
        )
        result[key] = planes.T.copy().ravel().view(dtype).reshape(shape)
        start += size
    if start != length:
        raise ValueError("Inconsistent ray block size")
    return result


def _delta(value, indices, prev, *, restore=False):
    bits = value.view("u4").reshape(len(value), -1).copy()
    old = prev.view("u4").reshape(len(prev), -1)
    rows, parent = indices
    if restore:
        bits[rows] += old[parent]
    else:
        bits[rows] -= old[parent]
    return bits.ravel().view(value.dtype)


def _encode(data, base):
    n, depth = data["interactions"].shape
    k = len(data["vertices"])
    if (
        k > n
        or data["vertices"].shape != (k, depth, 3)
        or data["a"].shape != (n,)
    ):
        raise ValueError("Inconsistent ray and vertex counts")
    unique = np.ones(n, bool)
    out = {}
    refs = _matches(data, base)
    if refs is not None:
        rows = np.flatnonzero(refs)
        parent = refs[rows] - 1
        unique[rows] = False
        out["refs"] = refs.astype("u2" if refs.max() <= 65535 else "u4")
    for key in ("a", "tau"):
        if key in data:
            value = np.ascontiguousarray(data[key])
            if value.shape != (n,):
                raise ValueError(f"Invalid ray {key}")
            out[key] = (
                _delta(value, (rows, parent), base[key])
                if refs is not None
                else value
            )
    codes = data["interactions"][unique]
    if np.any(codes > 15) or np.any(codes < 0):
        raise ValueError("Unsupported interaction")
    valid = codes != 0
    out["layout"] = np.packbits(valid, axis=1)
    out["types"] = codes[valid].astype("u1")
    for key in ("objects", "primitives"):
        if key in data:
            v = data[key][unique][valid]
            out[key] = v.astype("u2" if v.max(initial=0) <= 65535 else "u4")
    xyz = data["vertices"][unique[:k]]
    out["xyz"] = xyz[valid[: len(xyz)]].T
    for key in ("tx", "rx", "relative_taps_error", "relative_cfr_error"):
        if key in data:
            out[key] = data[key]
    return _pack(out), refs is not None


def _decode(blob, info, base):
    d = _unpack(blob)
    n, k, depth = info["paths"], info["xyz"], info["depth"]
    unique = np.ones(n, bool)
    if "refs" in d:
        refs = d.pop("refs")
        rows = np.flatnonzero(refs)
        parent = refs[rows] - 1
        unique[rows] = False
        for key in ("a", "tau"):
            if key in d:
                d[key] = _delta(
                    d[key], (rows, parent), base[key], restore=True
                )
    layout = np.unpackbits(d.pop("layout"), axis=1, count=depth).astype(bool)
    for key in ("interactions", "objects", "primitives"):
        if key != "interactions" and key not in d:
            continue
        v = np.full(
            (n, depth),
            0 if key == "interactions" else -1,
            "u1" if key == "interactions" else "i4",
        )
        mask = np.zeros_like(v, bool)
        mask[unique] = layout
        v[mask] = d.pop("types" if key == "interactions" else key)
        if base is not None:
            v[rows] = base[key][parent]
        d[key] = v
    xyz = d.pop("xyz")
    vertices = np.full((k, depth, 3), np.nan, xyz.dtype)
    vertices[mask[:k]] = xyz.T
    if base is not None:
        vertices[rows] = base["vertices"][parent]
    d.update(vertices=vertices, archive_path_count=info["total"])
    return d


@lru_cache(maxsize=512)
def _index(path, stamp):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("index.json"))
        if meta["version"] != VERSION:
            raise ValueError(f"Unsupported ray format in {path}")
        return meta["frames"]


def index(path):
    return _index(path, path.stat().st_mtime_ns)


def inventory(folder):
    for block in folder.glob("*.sfr"):
        for stem in index(block):
            yield block.with_name(stem + ".ray")


def info(path):
    block = location(path)
    if not block.is_file() or block == path:
        return None
    return index(block).get(path.stem)


def available(path, *, coordinates=False):
    if path is None:
        return False
    if path.suffix != ".ray":
        return path.is_file()
    meta = info(path)
    return bool(meta and (not coordinates or meta["xyz"]))


def _read(z, frames, key):
    meta = frames[key]
    base = _read(z, frames, meta["base"]) if meta.get("base") else None
    return _decode(z.read(key), meta, base)


def read(path, *, stats=False):
    if path.suffix != ".ray":
        with np.load(path, allow_pickle=False) as z:
            return dict(z)
    block = location(path)
    with zipfile.ZipFile(block) as z:
        header = json.loads(z.read("index.json"))
        if header["version"] != VERSION:
            raise ValueError(f"Unsupported ray format in {block}")
        frames = header["frames"]
        key = path.stem
        if key not in frames:
            raise FileNotFoundError(path)
        if stats:
            stats_data = _unpack(z.read(key + ".stats"))
            if "total_power" not in stats_data:
                stats_data.update(
                    _statistics(_read(z, frames, key), catalog(path.parent))
                )
            return stats_data
        data = _read(z, frames, key)
        data["catalog"] = catalog(path.parent)
        return data


def _statistics(data, table):
    power = power_of(data["a"])
    codes = data["interactions"]
    flags = np.bitwise_or.reduce(codes, axis=1, initial=0)
    bins = 16 * np.count_nonzero(codes, axis=1) + flags.astype(np.intp)
    size = 16 * (1 + codes.shape[1])
    if np.any(flags > 15):
        raise ValueError("Unsupported interaction")
    return {
        "count_by_depth_flags": np.bincount(bins, minlength=size).reshape(
            -1, 16
        ),
        "power_by_depth_flags": np.bincount(
            bins, power, minlength=size
        ).reshape(-1, 16),
        **ray_objects.summary(data, table, power),
    }


def write(frames):
    """Atomically update complete or sparsely replayed points, grouped by block."""
    groups = {}
    for path, data in frames.items():
        groups.setdefault(location(path), {})[path.stem] = dict(data)
    for block, updates in groups.items():
        for d in updates.values():
            d["interactions"] = d["interactions"].astype(np.uint8, copy=False)
        with _lock(block.parent):
            _register(block.parent, updates)
            previous = {}
            payload = {}
            if block.exists():
                with zipfile.ZipFile(block) as z:
                    previous = json.loads(z.read("index.json"))["frames"]
                    for key, meta in previous.items():
                        if key in updates:
                            continue
                        if meta.get("base") in updates:
                            # Replacing a reference slot must never invalidate its dependents.
                            data = _read(z, previous, key)
                            data.update(_unpack(z.read(key + ".stats")))
                            updates[key] = data
                        else:
                            payload[key] = z.read(key), z.read(key + ".stats")
            root = min(payload.keys() | updates.keys())
            base = updates.get(root)
            if base is None:
                with zipfile.ZipFile(block) as z:
                    base = _read(z, previous, root)
            entries = {k: previous[k] for k in payload}
            for key, d in sorted(updates.items()):
                stats = _statistics(d, catalog(block.parent))
                n, depth = d["interactions"].shape
                k = len(d["vertices"])
                data, linked = _encode(d, base if key != root else None)
                entries[key] = {
                    "paths": n,
                    "total": int(d.get("archive_path_count", n)),
                    "xyz": k,
                    "depth": depth,
                    "coverage": float(
                        power_of(d["a"][:k]).sum() / power_of(d["a"]).sum()
                    )
                    if np.any(d["a"])
                    else 1.0,
                    "base": root if linked else None,
                }
                stats["archive_path_count"] = entries[key]["total"]
                payload[key] = data, _pack(stats)

            def save(f, entries=entries, payload=payload):
                with zipfile.ZipFile(f, "w") as z:
                    z.writestr(
                        "index.json",
                        _json({"version": VERSION, "frames": entries}),
                    )
                    for key, (body, stats) in sorted(payload.items()):
                        z.writestr(key, body)
                        z.writestr(key + ".stats", stats)

            _atomic(block, save)


@contextmanager
def open_frame(path, *, stats=False):
    if path.suffix == ".ray":
        yield read(path, stats=stats)
    else:
        with np.load(path, allow_pickle=False) as z:
            yield z


@lru_cache(maxsize=24)
def _size_sample(path, stamp):
    """Measure one independent slot without coordinates or cross-slot sharing."""
    data = read(path)
    body, _ = _encode({**data, "vertices": data["vertices"][:0]}, None)
    with zipfile.ZipFile(location(path)) as archive:
        stats_bytes = archive.getinfo(path.stem + ".stats").file_size
    hits = np.count_nonzero(data["interactions"], axis=1)
    # Include two ZIP entries plus the per-slot JSON index in the estimate.
    return len(body) + stats_bytes + 512, power_of(data["a"]), np.cumsum(hits)


def estimate_slot_bytes(path, budget):
    """Estimated standalone size using float32 XYZ for each selected hit."""
    fixed, power, hits = _size_sample(path, location(path).stat().st_mtime_ns)
    count = budget.count(power)
    return fixed + (int(hits[count - 1]) * 12 if count else 0)


def satisfies(path, budget):
    """Reuse a richer recording. A stricter limit never truncates an earlier capture."""
    entry = info(path)
    if entry is None or entry["total"] != entry["paths"]:
        return False
    n, k = entry["paths"], entry["xyz"]
    if k >= n or budget.maximum is not None and k >= budget.maximum:
        return True
    if budget.mode == "power" and budget.percent < 100:
        return entry["coverage"] >= budget.percent / 100
    return k >= budget.count(range(n))
