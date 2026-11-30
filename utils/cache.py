"""File pickle cache (cache_result) and cached parquet reads."""

import hashlib
import inspect
import marshal
import os
import pickle
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import streamlit as st

from utils.storage import resolve_cache_dir

_CACHE_FORMAT = "v2"
_CACHE_MAX_BYTES = 8 * 1024**3
_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60


class _DigestWriter:
    def __init__(self, digest):
        self._digest = digest

    def write(self, data):
        self._digest.update(data)


@lru_cache(maxsize=64)
def _module_digest(path: str, stamp: int, changed: int, size: int) -> str:
    del stamp, changed, size
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _function_version(func):
    code = getattr(func, "__code__", None) or getattr(getattr(func, "call", None), "__code__", None)
    source = getattr(code, "co_filename", None)
    if source is None:
        try:
            source = inspect.getsourcefile(type(func))
        except TypeError:
            source = None
    if source and os.path.isfile(source):
        stat = os.stat(source)
        return _module_digest(source, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    return hashlib.sha256(marshal.dumps(code)).hexdigest() if code else "builtin"


class _CacheSizeLimit(Exception):
    pass


class _CacheWriter:
    def __init__(self, stream):
        self.stream = stream
        self.bytes_written = 0

    def write(self, data):
        # Pickle protocol 5 can pass an array as a PickleBuffer.
        with memoryview(data) as buffer:
            self.bytes_written += buffer.nbytes
            if self.bytes_written > _CACHE_MAX_BYTES:
                raise _CacheSizeLimit
            return self.stream.write(buffer)


def _prune_file_cache(folder):
    entries = []
    now = time.time()
    for path in Path(folder).glob(f"*^{_CACHE_FORMAT}-*.pickle"):
        try:
            entries.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue
    total = 0
    for stamp, path in sorted(entries, reverse=True):
        try:
            total += path.stat().st_size
            if now - stamp > _CACHE_TTL_SECONDS or total > _CACHE_MAX_BYTES:
                path.unlink()
        except FileNotFoundError:
            continue


def generate_cache_filename(cache_dir, func, *args, **kwargs):
    """
    Generate a unique cache filename based on the function name, arguments, and keyword arguments.

    This function takes a function object, positional arguments, and keyword arguments as input.
    It combines the function name, arguments, and keyword arguments into a tuple, serializes the tuple,
    and computes the SHA-256 hash of the serialized data. The hash is then used to generate a unique
    filename with a '.pickle' extension. The filename is returned as a string.

    ``cache_dir`` is only joined onto the result, never hashed, so the same
    call keys to the same filename on whichever disk the cache lives.

    Parameters
    ----------
    cache_dir (str): Directory the cache file belongs in.
    func (function): The function object for which the cache filename is being generated.
    *args (tuple): Positional arguments passed to the function.
    **kwargs (dict): Keyword arguments passed to the function.

    Returns:
    str: A unique cache filename based on the function name, arguments, and keyword arguments.
    """
    combined_data = (
        _CACHE_FORMAT,
        getattr(func, "__module__", type(func).__module__),
        getattr(func, "__qualname__", type(func).__qualname__),
        _function_version(func), args, kwargs,
    )
    hash_object = hashlib.sha256()
    # Hash without allocating a second array-sized pickle buffer.
    pickle.Pickler(_DigestWriter(hash_object), protocol=pickle.HIGHEST_PROTOCOL).dump(combined_data)
    name = getattr(func, "__name__", type(func).__name__)
    filename = f"{name}^{_CACHE_FORMAT}-{hash_object.hexdigest()}.pickle"
    return os.path.join(cache_dir, filename)


def parquet_paths(path: str | os.PathLike[str]) -> list[str]:
    """Resolve a single Parquet file or its data shards, excluding sidecars."""
    source = Path(path)
    if not source.is_dir():
        return [os.fspath(source)]
    files = sorted(str(part) for part in source.glob("*.parquet") if part.is_file())
    if not files:
        raise FileNotFoundError(f"No Parquet shards in {source}")
    return files


def parquet_signature(path: str) -> tuple:
    """Sizes and mtimes of a parquet file, or of a folder of part files.

    A cheap cache key that changes when the data does: a rebuilt dataset or
    a re-saved run keys differently without anyone clearing a cache.
    """
    entries = [(entry, os.stat(entry)) for entry in parquet_paths(path)]
    return tuple((entry, stat.st_size, stat.st_mtime_ns) for entry, stat in entries)


@st.cache_resource(max_entries=2, ttl="30m", show_spinner="Reading parquet…")
def _read_parquet_cached(path: str, signature: tuple):
    del signature  # only part of the cache key
    import polars as pl

    return pl.read_parquet(parquet_paths(path))


def read_parquet_cached(path: str):
    """``pl.read_parquet(path)``, read once per file version, not per rerun.

    For pages that load a whole table and then slice it by widgets: every
    interaction used to re-read the file, which for a ResultsSaver run is
    gigabytes. ``cache_resource`` returns the same frame without a copy
    (polars frames are immutable), keyed on :func:`parquet_signature`; the
    TTL lets an idle page give the memory back.
    """
    return _read_parquet_cached(path, parquet_signature(path))


def cache_result(reset=False, cache_dir=None):
    """
    A decorator function that caches the results of a function and stores them in a cache file.

    Parameters
    ----------
    reset (bool): If True, the cache file will be deleted and the function will be executed again.
                If False (default), the function will attempt to load the result from the cache file.
    cache_dir (str): Where the cache files live. None resolves at call time
                from the scratch root (see :func:`resolve_cache_dir`), so a
                plugin can hand its own choice down to a loky worker through
                the per-config payload.

    Returns:
    function: The decorated function, which will either return the cached result or execute the function
            and store the result in the cache file.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            folder = cache_dir or resolve_cache_dir()
            cache_file = generate_cache_filename(folder, func, *args, **kwargs)
            if not reset:
                try:
                    if time.time() - os.path.getmtime(cache_file) <= _CACHE_TTL_SECONDS:
                        with open(cache_file, "rb") as file:
                            return pickle.load(file)
                except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError):
                    pass
            result = func(*args, **kwargs)
            temporary = None
            try:
                os.makedirs(folder, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix=".cache-", dir=folder)
                with os.fdopen(fd, "wb") as file:
                    pickle.dump(result, _CacheWriter(file), protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, cache_file)
                _prune_file_cache(folder)
            except (_CacheSizeLimit, OSError):
                # Retaining a cache entry is optional after a successful run.
                pass
            finally:
                if temporary is not None and os.path.exists(temporary):
                    os.unlink(temporary)

            return result

        return wrapper

    return decorator
