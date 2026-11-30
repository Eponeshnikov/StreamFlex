import sys

"""Coverage for the bounded-memory raw write: the saver flattens and writes
the payload in batches instead of materializing one frame for the whole run
(a 2160-config run OOM-killed the app at that step), and the save controls no
longer depend on the preview table having been built."""

import errno
import importlib.util
import os

import polars as pl
import pytest
from testlib import (
    assert_clean,
    gold_ws,
    merge,
    run_app,
    saver_ws,
    shared_data,
)

_spec = importlib.util.spec_from_file_location(
    "results_saver_plugin", "plugins/ResultsSaverPlugin/plugin.py"
)
assert _spec is not None and _spec.loader is not None
saver = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = saver
_spec.loader.exec_module(saver)


def _batch_files(out_path):
    assert os.path.isdir(out_path), f"{out_path} is not a batch directory"
    return sorted(f for f in os.listdir(out_path) if f.endswith(".parquet"))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux clone ioctl")
@pytest.mark.parametrize("clone_supported", [True, False])
def test_chunked_copy_works_with_older_python_headers(tmp_path, monkeypatch, clone_supported):
    import fcntl

    source = tmp_path / "source"
    source.mkdir()
    batch = source / "batch_0000.parquet"
    payload = b"original batch"
    batch.write_bytes(payload)
    batch.chmod(0o640)
    calls = []

    def clone(target, request, original):
        calls.append(request)
        if not clone_supported:
            raise OSError(errno.EXDEV, "different filesystem")
        os.write(target, os.read(original, len(payload)))

    monkeypatch.delattr(fcntl, "FICLONE", raising=False)
    monkeypatch.setattr(fcntl, "ioctl", clone)
    output = tmp_path / "output"
    saved = output / batch.name
    assert saver._streaming.copy_chunked_batches(str(source), str(output)) == [str(saved)]
    assert calls == [0x40049409]
    assert saved.read_bytes() == payload
    assert saved.stat().st_mode & 0o777 == 0o640
    saved.write_bytes(b"updated copy")
    assert batch.read_bytes() == payload


@pytest.mark.parametrize(
    # The first batch is always one row — the probe that the rest are sized
    # from — so a ceiling of 50 over 5 rows is 1 + 4, not 5 in one go.
    # Starting at the ceiling is starting at a number nothing has measured
    # against this data, and on a ray-tracing run that first batch is the
    # one that kills the process before any measurement can happen.
    "batch_size, expected_batches",
    [(1, 5), (2, 3), (50, 2), (0, 2)],
)
def test_raw_write_splits_into_batches(batch_size, expected_batches, tmp_path):
    """Rows are written batch-by-batch; the directory reads back as one table."""
    out_file = str(tmp_path / "gold_batched.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0-4", fmt="binary"),
        saver_ws("gold_codes", out_file),
    )
    states["Save Results Plugin"]["batch_size"] = batch_size
    # A ceiling only applies in Manual mode; 0 is the automatic default,
    # which is what the plugin ships with.
    states["Save Results Plugin"]["batch_mode"] = 1 if batch_size else 0
    at = run_app(["gold", "saver"], states)
    assert_clean(at)

    files = _batch_files(out_file)
    assert len(files) == expected_batches
    # Whatever the ceiling, the first batch is the one-row probe.
    first = pl.read_parquet(os.path.join(out_file, files[0]))
    assert first.height == 1
    df = pl.read_parquet(out_file)
    assert df.height == 5
    assert sorted(df["gold_codes.index"].to_list()) == [0, 1, 2, 3, 4]


def test_save_does_not_require_preview(tmp_path):
    """The preview toggle is off in every saver_ws state: saving must still
    cover the whole payload (it used to be gated on the built frame)."""
    out_file = str(tmp_path / "receiver_no_preview.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0-2", fmt="binary"),
        saver_ws("gold_codes", out_file),
    )
    assert states["Save Results Plugin"]["toggle_compute_df"] is False
    states["Save Results Plugin"]["batch_size"] = 2
    at = run_app(["gold", "saver"], states)
    assert_clean(at)
    assert pl.read_parquet(out_file).height == len(
        shared_data(at)["gold_codes"]
    )


def test_preview_is_bounded_by_preview_rows(tmp_path):
    """Preview builds only `preview_rows` configs while the file keeps all."""
    out_file = str(tmp_path / "gold_preview.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0-4", fmt="binary"),
        saver_ws("gold_codes", out_file),
    )
    states["Save Results Plugin"]["toggle_compute_df"] = True
    states["Save Results Plugin"]["preview_rows"] = 2
    at = run_app(["gold", "saver"], states)
    assert_clean(at)

    # at.dataframe also holds the CodeGenerator's own table; the saver preview
    # is the one carrying the flattened `<key>.results` column.
    previews = [
        df.value
        for df in at.dataframe
        if "gold_codes.results" in list(df.value.columns)
    ]
    assert previews, "preview table was not rendered"
    assert [len(df) for df in previews] == [2]
    assert pl.read_parquet(out_file).height == 5


def test_harmonize_widens_divergent_batch_schemas(tmp_path):
    """Batches infer their schema independently: a column missing from one
    batch and a Null leaf in another must be widened to the union, otherwise
    scanning the directory fails."""
    first = str(tmp_path / "batch_0000.parquet")
    second = str(tmp_path / "batch_0001.parquet")
    pl.DataFrame(
        {"a": [1], "peaks": [None]},
        schema={"a": pl.Int64, "peaks": pl.List(pl.Null)},
    ).write_parquet(first)
    pl.DataFrame(
        {"a": [2], "peaks": [[1.5]], "extra": ["x"]},
        schema={"a": pl.Int64, "peaks": pl.List(pl.Float64), "extra": pl.Utf8},
    ).write_parquet(second)

    union = {"a": pl.Int64, "peaks": pl.List(pl.Float64), "extra": pl.Utf8}
    saver._harmonize_batch_files(
        [
            (first, pl.Schema({"a": pl.Int64, "peaks": pl.List(pl.Null)})),
            (
                second,
                pl.Schema(
                    {
                        "a": pl.Int64,
                        "peaks": pl.List(pl.Float64),
                        "extra": pl.Utf8,
                    }
                ),
            ),
        ],
        union,
    )

    df = pl.read_parquet(str(tmp_path))
    assert df.height == 2
    assert df.schema["peaks"] == pl.List(pl.Float64)
    assert df.schema["extra"] == pl.Utf8
    assert df.columns == ["a", "peaks", "extra"]


# ---------------------------------------------------------------------------
# Schema inference: no single row is authoritative
# ---------------------------------------------------------------------------

#: A 15-bounce interaction chain, one interaction per nibble — ~6.1e17, well
#: past the 2^53 where float64 stops counting integers exactly.
DEEPEST_CHAIN = 0x888888888888888


def _results_row(with_chain=True, n_paths=4):
    """One config's payload, shaped like a CIR-Generator row.

    ``some_optional`` is ``None`` in every row on purpose: that is what
    leaves the column with no ``Null``-free row at all, which is the case
    the old per-row inference fell back to row 0 for.
    """
    import numpy as np

    results = {
        "tau": np.zeros((1, 3, 1, 1, 1, n_paths)),
        "some_optional": None,
    }
    if with_chain:
        results["path_interaction_chain"] = np.full(
            (1, 3, 1, 1, 1, n_paths), DEEPEST_CHAIN, dtype=np.int64
        )
    return {"cir_generator.results": results}


def _chain_dtype(schema):
    fields = {f.name: f.dtype for f in schema["cir_generator.results"].fields}
    return fields["path_interaction_chain"]


def _chain_values(df):
    column = df["cir_generator.results"].struct.field(
        "path_interaction_chain"
    )
    flat = []

    def walk(v):
        if isinstance(v, list):
            for item in v:
                walk(item)
        elif v is not None:
            flat.append(v)

    walk(column.to_list())
    return flat


def test_a_row_missing_an_optional_field_does_not_type_the_column():
    """The failure that killed a 314-config save on its third batch.

    4 of those configs returned no ray-interaction annotation. The column's
    dtype was taken from one row — the first with no ``Null`` leaf anywhere
    — and a struct this wide always has one field that is ``None`` in every
    row, so the fallback took row 0 verbatim. A row that merely *lacked*
    the field therefore declared it ``Null`` for the whole column, and the
    next row failed with "could not append value ... to the builder".
    """
    for order in ([False, True], [True, False]):
        rows = [_results_row(with_chain=flag) for flag in order]
        df, schema = saver.rows_to_frame(rows)
        assert _chain_dtype(schema) == pl.List(
            pl.List(pl.List(pl.List(pl.List(pl.List(pl.Int64)))))
        ), order
        assert DEEPEST_CHAIN in _chain_values(df)


def test_an_empty_row_does_not_make_an_integer_column_float():
    """The empty-leaf placeholder must not cost the column its exactness.

    It used to be ``0.0``, so one config with no paths typed the whole
    column f64 — and a packed interaction chain is far past the 2^53 where
    f64 still counts integers exactly, so the codes came back wrong rather
    than missing.
    """
    for order in ([0, 4], [4, 0]):
        rows = [_results_row(n_paths=n) for n in order]
        df, schema = saver.rows_to_frame(rows)
        assert _chain_dtype(schema) == pl.List(
            pl.List(pl.List(pl.List(pl.List(pl.List(pl.Int64)))))
        ), order
        assert DEEPEST_CHAIN in _chain_values(df)


def test_a_genuinely_float_column_still_widens():
    """Widening is the point; the integer placeholder must not block it."""
    merged = saver._merge_dtypes(pl.Int64(), pl.Float64())
    assert merged == pl.Float64()
    assert saver._merge_dtypes(pl.Float64(), pl.Int64()) == pl.Float64()
    # A conflict that is not numeric keeps the established side, as before.
    assert saver._merge_dtypes(pl.String(), pl.Int64()) == pl.String()


def test_a_field_only_one_row_carries_still_reaches_the_schema():
    """Folding must visit every row, not stop at the first clean one."""
    rows = [
        _results_row(with_chain=False),
        _results_row(with_chain=False),
        _results_row(with_chain=True),
    ]
    _df, schema = saver.rows_to_frame(rows)
    names = {f.name for f in schema["cir_generator.results"].fields}
    assert "path_interaction_chain" in names


# --- The preview must not cost more than the save ------------------------
#
# `convert_ndarrays_to_lists` is the expensive half of this plugin:
# `tolist()` turns a 4-byte float32 into a ~32-byte Python object and breaks
# the sharing of an upstream array across every row referencing it. Measured
# at ~26 MB/row on light runs; on a ray-tracing run whose sources carry a
# 500 MB CIR it is gigabytes, and a ten-row *preview* came to ~59 GiB — the
# app was OOM-killed on 2026-09-22 at 14:48 with the whole chain already
# computed and only the preview left to draw.


def test_preview_truncates_array_cells():
    import numpy as np

    from plugins.ResultsSaverPlugin.plugin import (
        PREVIEW_MAX_ARRAY_ELEMENTS,
        convert_ndarrays_to_lists,
    )

    big = np.arange(PREVIEW_MAX_ARRAY_ELEMENTS * 4, dtype=np.float32)
    out = convert_ndarrays_to_lists(
        {"cell": big}, max_elements=PREVIEW_MAX_ARRAY_ELEMENTS
    )

    assert len(out["cell"]) == PREVIEW_MAX_ARRAY_ELEMENTS
    # The first values, in flat order — a preview cell is read as "what
    # sort of numbers are in here".
    assert out["cell"][0] == 0.0
    assert out["cell"][-1] == float(PREVIEW_MAX_ARRAY_ELEMENTS - 1)


def test_truncation_reaches_arrays_nested_in_sources():
    import numpy as np

    from plugins.ResultsSaverPlugin.plugin import convert_ndarrays_to_lists

    # Upstream payloads arrive nested, and they are the ones that are big.
    row = {
        "source_info": [
            {"results": {"a": {"re": np.zeros(100, dtype=np.float32)}}}
        ]
    }
    out = convert_ndarrays_to_lists(row, max_elements=10)
    assert len(out["source_info"][0]["results"]["a"]["re"]) == 10


def test_the_written_table_is_never_truncated():
    import numpy as np

    from plugins.ResultsSaverPlugin.plugin import rows_to_frame

    # The batched writer passes no cap, and must not acquire one by
    # default: a parquet quietly holding the first 4096 values of every
    # array is worse than no parquet.
    rows = [{"x.results": np.arange(9_000, dtype=np.float32)}]
    df, _schema = rows_to_frame(rows)
    assert len(df["x.results"][0]) == 9_000

    capped, _ = rows_to_frame(rows, max_array_elements=128)
    assert len(capped["x.results"][0]) == 128


# --- Sizing the batch ----------------------------------------------------
#
# Peak RAM here follows the batch, not the run, so the batch is the number
# that decides whether a save finishes or the kernel takes the process. It
# used to be typed in: 100 rows of a ray-tracing run is tens of gigabytes,
# because one CIR cell is 27 million elements — 1.0 GiB once `tolist()` has
# turned each float32 into a Python object — and a row carries several of
# them plus its whole upstream chain.


def test_batch_shrinks_when_a_row_is_large(monkeypatch):
    import plugins.ResultsSaverPlugin.plugin as saver

    monkeypatch.setattr(saver._streaming, "available_memory_bytes", lambda: 40 * 1024**3)

    # 40 GiB * 0.25 = 10 GiB to spend on a batch.
    assert saver.plan_batch_rows(1024**3, remaining=1000) == 10
    # 10 GiB / 100 MiB = 102.4, floored.
    assert saver.plan_batch_rows(100 * 1024**2, remaining=1000) == 102
    # A row bigger than the whole budget still gets its own batch: one at a
    # time is the smallest this can do, and refusing to proceed would be
    # worse than trying.
    assert saver.plan_batch_rows(50 * 1024**3, remaining=1000) == 1


def test_batch_never_exceeds_what_is_left(monkeypatch):
    import plugins.ResultsSaverPlugin.plugin as saver

    monkeypatch.setattr(saver._streaming, "available_memory_bytes", lambda: 400 * 1024**3)
    assert saver.plan_batch_rows(1024, remaining=7) == 7


def test_the_typed_in_size_is_a_ceiling_not_a_floor(monkeypatch):
    import plugins.ResultsSaverPlugin.plugin as saver

    monkeypatch.setattr(saver._streaming, "available_memory_bytes", lambda: 40 * 1024**3)

    # Asking for fewer than fits is honoured...
    assert saver.plan_batch_rows(1024, remaining=1000, ceiling=5) == 5
    # ...asking for more than fits is not. This is the OOM.
    assert saver.plan_batch_rows(1024**3, remaining=1000, ceiling=100) == 10


def test_expansion_factor_matches_what_tolist_costs():
    import numpy as np

    import plugins.ResultsSaverPlugin.plugin as saver

    # Measured at 40.1 B/element on a 5M-element float32 array, i.e. 10x.
    # The factor must not drift below what the conversion actually costs,
    # or every batch is planned against a budget that is not there.
    a = np.zeros(200_000, dtype=np.float32)
    as_list = saver.convert_ndarrays_to_lists({"c": a})["c"]
    # A Python float object plus the list's pointer to it.
    measured = (sys.getsizeof(as_list) + len(as_list) * 24) / a.nbytes
    assert saver.LIST_EXPANSION_FACTOR >= measured * 0.9


def test_a_row_of_python_lists_is_invisible_to_the_array_measure():
    import numpy as np

    import plugins.ResultsSaverPlugin.plugin as saver
    from utils import payload_array_bytes

    # This is the regression that killed two runs. "Save as object" turns
    # every 1-D array into a Python list inside `_build_rows`, i.e. before
    # anything downstream measures the batch — so counting ndarrays reports
    # a row that costs hundreds of megabytes as weighing nothing, and the
    # planner takes the ceiling. Measured: 0.0 MiB by the array walk
    # against 310.8 MiB of resident memory for one 76 MiB array.
    a = np.zeros(100_000, dtype=np.float32)
    row = {
        "x.results": saver.SaveResultsPlugin.convert_complex(
            a, "Save as object"
        )
    }

    assert isinstance(row["x.results"], list)
    assert payload_array_bytes(row) == 0, (
        "the array measure now sees lists — the RSS measurement may no "
        "longer be needed, but check before removing it"
    )


def test_resident_memory_is_readable_here():
    from utils import process_rss_bytes

    # The batch planner falls back to the array measure when this returns
    # 0, and that fallback is exactly the blind one — so if this ever
    # starts returning 0 on the deployment platform, batches go back to
    # being sized by a number that cannot see Python lists.
    assert process_rss_bytes() > 0


def test_row_cost_never_falls_back_to_zero(monkeypatch):
    import plugins.ResultsSaverPlugin.plugin as saver

    monkeypatch.setattr(saver._streaming, "available_memory_bytes", lambda: 60 * 1024**3)

    # The allocator does not return freed arenas promptly, so a later
    # batch can measure a delta near zero while costing as much as the
    # first. The running cost is a maximum for that reason: if it could
    # fall back to zero, the batch after it goes to the ceiling.
    expensive = 4 * 1024**3
    assert saver.plan_batch_rows(expensive, remaining=116, ceiling=100) == 3
    assert saver.plan_batch_rows(max(expensive, 0.0), remaining=116) == 3


def test_the_next_batch_grows_from_the_last_one_not_from_the_probe(monkeypatch):
    import plugins.ResultsSaverPlugin.plugin as saver

    monkeypatch.setattr(saver._streaming, "available_memory_bytes", lambda: 400 * 1024**3)

    # A probe row that read as nearly free must not send the next batch to
    # the whole run: 1 probe row, then 163 rows of a ray-tracing run, was
    # the post-processing OOM at the 100 GiB cgroup.
    growth = saver._streaming.MAX_BATCH_GROWTH
    assert saver.plan_batch_rows(1024, remaining=163, previous=1) == growth
    assert saver.plan_batch_rows(1024, remaining=163, previous=growth) == growth**2
    # Without a previous batch nothing changes.
    assert saver.plan_batch_rows(1024, remaining=163) == 163


class _SilentContainer:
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

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def test_streaming_row_cost_counts_the_python_expansion(monkeypatch, tmp_path):
    import numpy as np

    import plugins.ResultsSaverPlugin.plugin as saver

    streaming = saver._streaming
    src = str(tmp_path / "raw.parquet")
    pl.DataFrame(
        {
            "x.results": [
                {"v": np.zeros(20_000, dtype=np.float32).tolist()}
                for _ in range(6)
            ]
        }
    ).write_parquet(src)
    arrow_per_row = pl.read_parquet(src).estimated_size() / 6

    # Resident memory that does not move: the allocator reusing the arenas
    # the raw save just freed. The Arrow size is then the only measure
    # left, and it has to be the expanded one.
    monkeypatch.setattr(streaming, "process_rss_bytes", lambda: 1)
    seen = []
    real = streaming.plan_batch_rows

    def spy(cost, **kwargs):
        seen.append(cost)
        return real(cost, **kwargs)

    monkeypatch.setattr(streaming, "plan_batch_rows", spy)
    streaming.stream_process_to_parquet_truly_optimized(
        lazy_df=pl.scan_parquet(src),
        output_path=str(tmp_path / "processed.parquet"),
        target_keys=["x.results"],
        path_prefix="",
        batch_size=0,
        streamlit_container=_SilentContainer(),
    )

    assert seen
    assert seen[0] >= arrow_per_row * saver.LIST_EXPANSION_FACTOR * 0.99


def test_quoted_paths_are_unquoted():
    import plugins.ResultsSaverPlugin.plugin as saver

    # Pasted with its shell quotes, a path used to be taken literally and
    # the run was written to ./'output_data/... beside the real directory.
    assert (
        saver.clean_path_input(" 'output_data/plugins/resultsaver/a.parquet' ")
        == "output_data/plugins/resultsaver/a.parquet"
    )
    assert saver.clean_path_input('"x.parquet"') == "x.parquet"
    assert saver.clean_path_input("x.parquet") == "x.parquet"
    assert saver.clean_path_input(None) is None


def test_a_stale_saved_ceiling_does_not_bind_in_automatic_mode(tmp_path):
    """A number nobody chose for this run must not cap it.

    The saved `batch_size` survives from whenever it was last typed in, and
    it had been 100 since long before these runs existed. Automatic is the
    default, so the number stays on the widget and stops applying — the
    alternative, silently rewriting the user's saved value, destroys a
    setting they may want back in Manual mode.
    """
    out_file = str(tmp_path / "gold_stale_ceiling.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0-4", fmt="binary"),
        saver_ws("gold_codes", out_file),
    )
    states["Save Results Plugin"]["batch_size"] = 100
    # No `batch_mode`: the plugin's own default, which is Automatic.
    at = run_app(["gold", "saver"], states)
    assert_clean(at)

    files = _batch_files(out_file)
    # A ceiling of 100 over 5 rows would be a single batch; automatic
    # always probes with one row first.
    assert len(files) == 2
    assert pl.read_parquet(os.path.join(out_file, files[0])).height == 1
    assert pl.read_parquet(out_file).height == 5


@pytest.mark.parametrize("scalar_first", [False, True])
def test_list_and_scalar_rows_of_one_field_are_both_kept(scalar_first):
    """A field that is a list in one row and a float in another used to die
    in polars with "object of type 'float' has no len()" when the list came
    first -- and, worse, store the float as null without a word when it came
    second. Both orders now keep both values, the scalar as ``[x]``."""
    rows = [
        {"p": {"x": [1.0, 2.0], "y": 1}, "q": [[1.0], 0.5]},
        {"p": {"x": 3.0, "y": 2}, "q": [[2.0]]},
    ]
    if scalar_first:
        rows.reverse()
    df, schema = saver.rows_to_frame(rows)
    assert schema["p"] == pl.Struct({"x": pl.List(pl.Float64), "y": pl.Int64})
    got = {r["p"]["y"]: (r["p"]["x"], r["q"]) for r in df.to_dicts()}
    assert got == {1: ([1.0, 2.0], [[1.0], [0.5]]), 2: ([3.0], [[2.0]])}


# ---------------------------------------------------------------------------
# Empty lists are stored as empty lists
# ---------------------------------------------------------------------------


def test_an_empty_list_parameter_reads_back_empty(tmp_path):
    """``[]`` must not come back as ``[0]``.

    It used to: the placeholder that kept ``from_dicts`` from panicking was a
    value, so ``tx_precoding_weights = []`` read back as ``[0]`` and a channel
    rebuilt from the stored parameters scaled every path amplitude by zero.
    """
    rows = [
        {"w": [], "pos": [[1.0, 2.0]], "sel": []},
        {"w": [], "pos": [], "sel": [3]},
    ]
    df, schema = saver.rows_to_frame(rows)
    path = str(tmp_path / "t.parquet")
    df.write_parquet(path)
    back = pl.read_parquet(path)
    assert back["w"].to_list() == [[], []]
    assert back["pos"].to_list() == [[[1.0, 2.0]], []]
    assert back["sel"].to_list() == [[], [3]]
    assert schema["pos"] == pl.List(pl.List(pl.Float64))
    assert schema["sel"] == pl.List(pl.Int64)


def test_empty_leaves_at_any_depth_mix_with_populated_rows():
    """A config with no paths next to one with paths, either order."""
    import numpy as np

    full = {"a": {"re": np.ones((2, 1, 3)).tolist()}, "tau": [[[0.1, 0.2]]]}
    empty = {"a": {"re": [[[]], [[]]]}, "tau": [[[]]]}
    for order in ([full, empty], [empty, full]):
        df, schema = saver.rows_to_frame([{"r": x} for x in order])
        assert schema["r"].to_schema()["tau"] == pl.List(
            pl.List(pl.List(pl.Float64))
        )
        values = [v["tau"] for v in df["r"].to_list()]
        assert [[[]]] in values and [[[0.1, 0.2]]] in values


def test_a_batch_of_only_empty_lists_harmonizes_with_a_populated_one(tmp_path):
    """The batch that is empty everywhere lands on List(Null); scanning the
    directory still has to give one schema and the empty values back."""
    written, union = [], None
    for i, rows in enumerate(
        [[{"w": [], "p": [[]]}], [{"w": [1.5], "p": [[2.0]]}]]
    ):
        df, schema = saver.rows_to_frame(rows)
        path = str(tmp_path / f"batch_{i:04d}.parquet")
        df.write_parquet(path)
        written.append((path, schema))
        union = (
            dict(schema)
            if union is None
            else {k: saver._merge_dtypes(union.get(k), v) for k, v in schema.items()}
        )
    assert written[0][1]["w"] == pl.List(pl.Null)
    saver._harmonize_batch_files(written, union)
    back = pl.read_parquet(str(tmp_path))
    assert back.schema["w"] == pl.List(pl.Float64)
    assert back["w"].to_list() == [[], [1.5]]
    assert back["p"].to_list() == [[[]], [[2.0]]]


def test_duplex_and_forward_only_batches_harmonize(tmp_path):
    """Bob (duplex) and his Eve twin (forward-only) land in separate batches:
    a field that is one value per side in one is a scalar in the other, and
    the impairment struct is nested by direction in one and flat in the
    other. Polars cannot cast Float64 to List, so the scalar has to be
    wrapped as `[x]` -- exactly what a single mixed batch does -- or the
    save fails and streaming then scans a directory of mismatched files."""
    imp = {"seed": 0, "dc_offset": [0.003, 0.003]}
    rows_per_batch = [
        [
            {
                "rms": [1.0, 2.0],
                "imp": {"mode": "duplex", "forward_mobile_rx": imp, **imp},
            }
        ],
        [{"rms": 3.0, "imp": {**imp, "dc_offset": 0.5}}],
        [{"rms": None, "imp": None}],
    ]
    written, union = [], {}
    for i, rows in enumerate(rows_per_batch):
        df, schema = saver.rows_to_frame(rows)
        path = str(tmp_path / f"batch_{i:04d}.parquet")
        df.write_parquet(path)
        written.append((path, schema))
        for k, v in schema.items():
            union[k] = saver._merge_dtypes(union.get(k), v)
    saver._harmonize_batch_files(written, union)

    back = pl.scan_parquet(str(tmp_path)).collect()
    assert back["rms"].to_list() == [[1.0, 2.0], [3.0], None]
    imps = back["imp"].to_list()
    assert imps[0]["mode"] == "duplex"
    assert imps[1]["mode"] is None and imps[1]["dc_offset"] == [0.5]
    assert imps[1]["forward_mobile_rx"] is None
    assert imps[2] is None
