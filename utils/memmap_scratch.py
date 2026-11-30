"""Ownership for worker memmaps and arrays published to the application bus."""

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

PRIVATE_MEMMAP_DIR = re.compile(
    r"streamflex-memmap-work-(?P<pid>[1-9]\d*)-[\w]+", re.ASCII
)


@contextmanager
def private_memmap_directory(parent, *, enabled):
    """Give a single worker call a private, recoverable scratch directory."""
    if not enabled:
        yield None
        return
    root = Path(parent).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=root, prefix=f"streamflex-memmap-work-{os.getpid()}-"
    ) as staging:
        yield Path(staging)


def retain_result_memmaps(payload, directory: Path):
    """Move only returned, worker-owned maps out of the private directory.

    The receiver can publish a memmap without writing a separate result
    file. Its backing file must stay shareable by later jobs and may outlive
    the producer process. Cache hits and externally owned arrays are passed
    through as-is.
    """
    output = None
    moved: dict[Path, Path] = {}

    def retain(value):
        nonlocal output
        filename = (
            getattr(value, "filename", None)
            if isinstance(value, np.memmap)
            else None
        )
        if filename:
            path = Path(os.fsdecode(filename))
            if path.parent != directory:
                return value
            backing = value
            while isinstance(backing.base, np.ndarray):
                backing = backing.base
            if (
                not isinstance(backing, np.memmap)
                or backing.mode == "c"
                or not (value.flags.c_contiguous or value.flags.f_contiguous)
            ):
                # Current block results are whole, directly backed maps. A
                # COW or strided view requires a separate publication format.
                raise ValueError(
                    "Cannot publish a strided or copy-on-write worker memmap"
                )
            # NumPy slices inherit .offset from the original memmap, even
            # when the first element has advanced into the file.
            offset = backing.offset + (
                value.__array_interface__["data"][0]
                - backing.__array_interface__["data"][0]
            )
            if path not in moved:
                if output is None:
                    output = Path(
                        tempfile.mkdtemp(
                            dir=directory.parent,
                            prefix="streamflex-memmap-live-",
                        )
                    )
                target = output / path.name
                value.flush()
                path.rename(target)
                moved[path] = target
            return np.memmap(
                moved[path],
                dtype=value.dtype,
                mode="r+" if value.flags.writeable else "r",
                offset=offset,
                shape=value.shape,
                order="F" if value.flags.f_contiguous else "C",
            )
        if isinstance(value, dict):
            return {key: retain(item) for key, item in value.items()}
        if isinstance(value, list):
            return [retain(item) for item in value]
        if isinstance(value, tuple):
            return tuple(retain(item) for item in value)
        return value

    try:
        return retain(payload)
    except BaseException:
        if output is not None:
            shutil.rmtree(output)
        raise
