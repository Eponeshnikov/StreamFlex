"""Coverage for the source-file cleanup around ResultsSaver streaming:
streaming reports every "save results to file" artifact it inlines, and the
deletion helper removes exactly those — never anything outside
output_data/plugins/."""

import importlib.util
import os
import pickle

import numpy as np
import polars as pl
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "resultsaver_plugin",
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


class _SilentContainer:
    """Minimal stand-in for a Streamlit container (no runtime in pytest)."""

    def progress(self, *args, **kwargs):
        return self

    def success(self, *args, **kwargs):
        return None

    warning = info = error = success

    def popover(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def toggle(self, *args, **kwargs):
        return False

    def json(self, *args, **kwargs):
        return None


def _make_run_dir(tmp_path):
    run_dir = tmp_path / "output_data" / "plugins" / "optimal_receiver" / "ts"
    run_dir.mkdir(parents=True)
    return run_dir


def _write_sources(run_dir):
    """Write one memmap (.bin) and one pickle source file, as the plugins do."""
    signal = np.arange(4, dtype=np.float32)
    bin_path = run_dir / "signal.bin"
    np.memmap(bin_path, dtype=np.float32, mode="w+", shape=(4,))[:] = signal

    peaks_path = run_dir / "peaks.pickle"
    with open(peaks_path, "wb") as f:
        pickle.dump([1, 2, 3], f)
    return str(bin_path), str(peaks_path)


def _raw_frame(bin_path, peaks_path):
    return pl.DataFrame(
        {
            "optimal_receiver.results": [
                {
                    "signal": {"data": bin_path, "save_file": True},
                    "peaks": {"data": peaks_path, "save_file": True},
                }
            ],
            "optimal_receiver.output_signal_shape": [[4]],
            "optimal_receiver.signal_dtype": ["float32"],
            "optimal_receiver.output_peaks_shape": [[3]],
            "optimal_receiver.peaks_dtype": ["int64"],
        }
    ).lazy()


def test_streaming_reports_inlined_source_files(tmp_path):
    run_dir = _make_run_dir(tmp_path)
    bin_path, peaks_path = _write_sources(run_dir)

    consumed = rsp.stream_process_to_parquet_truly_optimized(
        lazy_df=_raw_frame(bin_path, peaks_path),
        output_path=str(tmp_path / "processed.parquet"),
        target_keys=["optimal_receiver.results"],
        path_prefix="",
        batch_size=10,
        streamlit_container=_SilentContainer(),
    )

    assert sorted(consumed) == sorted([bin_path, peaks_path])
    # The data really made it into the processed parquet.
    processed = pl.read_parquet(
        str(tmp_path / "processed.parquet" / "batch_0000.parquet")
    )
    signal = processed["optimal_receiver.results"][0]["signal"]["data"]
    assert list(signal) == [0.0, 1.0, 2.0, 3.0]
    # Sources are only reported, never deleted by the streaming pass itself.
    assert os.path.exists(bin_path) and os.path.exists(peaks_path)


def test_delete_source_files_removes_sources_and_prunes_run_dir(tmp_path):
    run_dir = _make_run_dir(tmp_path)
    bin_path, peaks_path = _write_sources(run_dir)
    plugin_root = str(tmp_path / "output_data" / "plugins")

    size = rsp.source_files_size([bin_path, peaks_path])
    removed, freed, errors = rsp.delete_source_files(
        [bin_path, peaks_path], roots=[plugin_root]
    )

    assert sorted(removed) == sorted([bin_path, peaks_path])
    assert freed == size and not errors
    assert not run_dir.exists()  # emptied run folder is pruned


@pytest.mark.parametrize("relative", [False, True])
def test_delete_source_files_refuses_paths_outside_plugin_root(
    tmp_path, relative, monkeypatch
):
    _make_run_dir(tmp_path)
    plugin_root = str(tmp_path / "output_data" / "plugins")
    dataset = tmp_path / "output_data" / "dataset"
    dataset.mkdir(parents=True)
    keep = dataset / "keep.parquet"
    keep.write_bytes(b"data")

    target = str(keep)
    if relative:
        monkeypatch.chdir(tmp_path)
        target = os.path.join("output_data", "dataset", "keep.parquet")

    removed, freed, errors = rsp.delete_source_files(
        [target], roots=[plugin_root]
    )

    assert removed == [] and freed == 0
    assert errors and "skipped" in errors[0]
    assert keep.exists()


def test_delete_source_files_tolerates_missing_files(tmp_path):
    run_dir = _make_run_dir(tmp_path)
    plugin_root = str(tmp_path / "output_data" / "plugins")

    removed, freed, errors = rsp.delete_source_files(
        [str(run_dir / "gone.bin")], roots=[plugin_root]
    )

    assert (removed, freed, errors) == ([], 0, [])
