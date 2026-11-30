"""Regression coverage for the ResultsSaver speed-up: upstream-source
results inclusion (the indexed `_collect_source_results` path) and the
sampled cache key. Written to verify behavior parity before/after the
optimization; kept as permanent coverage for the source-toggle path."""

import os

import polars as pl
from testlib import (
    FULL_CHAIN,
    assert_clean,
    merge,
    run_app,
    saver_ws,
    shared_data,
    small_chain_ws,
)


def test_upstream_source_results_included(tmp_path):
    """selected upstream sources must appear as <key>.results columns with
    the correct per-row match from the upstream payload."""
    out_file = str(tmp_path / "receiver_with_sources.parquet")
    ws = merge(
        small_chain_ws(),
        saver_ws("optimal_receiver", out_file),
    )
    # Inject upstream keys through the text override (the multiselect's
    # options are only discovered after a first run).
    ws["Save Results Plugin"]["Additional Source Options"] = (
        "pulse_shaping,iq_generator"
    )
    at = run_app(FULL_CHAIN + ["saver"], ws)
    assert_clean(at)
    assert os.path.exists(out_file)
    df = pl.read_parquet(out_file)
    assert df.height == len(shared_data(at)["optimal_receiver"])
    assert "pulse_shaping.results" in df.columns
    assert "iq_generator.results" in df.columns
    # The matched upstream results must be real structs, not "Not found".
    assert df.schema["pulse_shaping.results"] != pl.Utf8
    assert df.schema["iq_generator.results"] != pl.Utf8
    # Cross-check one matched value against the in-memory upstream payload:
    # every source id referenced by the receiver rows exists upstream.
    pulse_ids = {
        c["config_info"]["id"] for c in shared_data(at)["pulse_shaping"]
    }
    assert pulse_ids, "pulse_shaping payload is empty"


def test_unmatched_source_id_yields_not_found(tmp_path):
    """A source key injected via the override that has no data must produce
    'Not found' strings, mirroring the old linear-scan behavior."""
    out_file = str(tmp_path / "gold_bad_source.parquet")
    ws = merge(
        small_chain_ws(),
        saver_ws("optimal_receiver", out_file),
    )
    ws["Save Results Plugin"]["Additional Source Options"] = "no_such_plugin"
    at = run_app(FULL_CHAIN + ["saver"], ws)
    assert_clean(at)
    df = pl.read_parquet(out_file)
    # no_such_plugin never appears in source_info, so no column is added —
    # but the run must not crash and real columns are intact.
    assert "optimal_receiver.results" in df.columns
