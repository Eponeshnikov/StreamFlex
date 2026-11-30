"""streamlit.testing coverage for ResultsSaver: autosave of every pipeline
stage's payload to Parquet, serialization-mode matrix, and the custom-key
override path."""

import os

import polars as pl
import pytest
from testlib import (
    FULL_CHAIN,
    assert_clean,
    chan_ws,
    gold_ws,
    merge,
    run_app,
    saver_ws,
    shared_data,
    small_chain_ws,
)

STAGE_CHAINS = {
    "gold_codes": ["gold"],
    "iq_generator": ["gold", "iq"],
    "pulse_shaping": ["gold", "iq", "pulse"],
    "cir_generator": ["cir"],
    "signal_channelizer": ["gold", "iq", "pulse", "cir", "channel"],
    "optimal_receiver": FULL_CHAIN,
}


def _run_saver(
    source_key,
    tmp_path,
    results_handling="Save as object",
    param_handling="Save as object",
):
    out_file = str(tmp_path / f"{source_key}.parquet")
    states = merge(
        small_chain_ws(),
        saver_ws(
            source_key,
            out_file,
            param_handling=param_handling,
            results_handling=results_handling,
        ),
    )
    at = run_app(STAGE_CHAINS[source_key] + ["saver"], states)
    assert_clean(at)
    return at, out_file


@pytest.mark.parametrize("source_key", sorted(STAGE_CHAINS))
def test_autosave_each_stage_to_parquet(source_key, tmp_path):
    at, out_file = _run_saver(
        source_key, tmp_path, results_handling="Save as object"
    )
    payload = shared_data(at)[source_key]
    assert os.path.exists(out_file), "autosave did not write the parquet"
    df = pl.read_parquet(out_file)
    assert df.height == len(payload)
    results_cols = [c for c in df.columns if c.endswith(".results")]
    assert f"{source_key}.results" in results_cols
    # Flattened parameters are prefixed with the source key.
    assert any(
        c.startswith(f"{source_key}.") and c != f"{source_key}.results"
        for c in df.columns
    )


@pytest.mark.parametrize(
    "handling", ["Convert to string", "Save as object", "Skip"]
)
def test_results_serialization_modes(handling, tmp_path):
    at, out_file = _run_saver(
        "gold_codes", tmp_path, results_handling=handling
    )
    df = pl.read_parquet(out_file)
    assert df.height == len(shared_data(at)["gold_codes"])
    col = "gold_codes.results"
    if handling == "Convert to string":
        assert df.schema[col] == pl.Utf8
    elif handling == "Save as object":
        assert df.schema[col] != pl.Utf8
    else:
        assert col not in df.columns


def test_param_string_serialization_keeps_primitives(tmp_path):
    _at, out_file = _run_saver(
        "gold_codes", tmp_path, param_handling="Convert to string"
    )
    df = pl.read_parquet(out_file)
    # degree/index are primitives and must survive as numbers.
    assert df["gold_codes.degree"].to_list() == [5]
    assert df.schema["gold_codes.poly1"] == pl.Utf8


def test_receiver_save_as_object_writes_parquet(tmp_path):
    # In-memory OptiReceiver results carry empty peak-property structs on the
    # imaginary side; the saver must collapse those Struct({}) leaves to null
    # so parquet can store them as objects.
    at, out_file = _run_saver(
        "optimal_receiver", tmp_path, results_handling="Save as object"
    )
    assert os.path.exists(out_file)
    df = pl.read_parquet(out_file)
    assert df.height == len(shared_data(at)["optimal_receiver"])


def test_lineage_columns_flattened_from_source_info(tmp_path):
    _at, out_file = _run_saver(
        "optimal_receiver", tmp_path, results_handling="Save as object"
    )
    df = pl.read_parquet(out_file)
    prefixes = {c.split(".")[0] for c in df.columns}
    # Receiver rows must carry parameters inherited from every upstream stage.
    assert {
        "optimal_receiver",
        "signal_channelizer",
        "pulse_shaping",
        "iq_generator",
    } <= prefixes


def test_multiple_rows_for_multiple_codes(tmp_path):
    out_file = str(tmp_path / "gold_multi.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0-4", fmt="binary"),
        saver_ws("gold_codes", out_file),
    )
    at = run_app(["gold", "saver"], states)
    assert_clean(at)
    df = pl.read_parquet(out_file)
    assert df.height == 5
    assert sorted(df["gold_codes.index"].to_list()) == [0, 1, 2, 3, 4]


def test_unknown_key_saves_nothing(tmp_path):
    out_file = str(tmp_path / "nothing.parquet")
    states = merge(
        gold_ws(degrees=(5,), indices="0", fmt="binary"),
        saver_ws("no_such_key", out_file),
    )
    at = run_app(["gold", "saver"], states)
    assert not at.exception
    assert not os.path.exists(out_file)


def test_thermal_snr_columns_reach_the_parquet(tmp_path):
    """The thermal model's measured SNR must survive flattening.

    `signal_channelizer.snr` used to come out Null for every thermal run —
    the parameter was only ever set under Fixed SNR — which took
    `snr_proportional` down with it in the offline peaks pipeline.
    """
    out_file = str(tmp_path / "thermal.parquet")
    states = merge(
        small_chain_ws(
            chan=chan_ws(
                noise_model="Thermal Noise + Noise Figure",
                noise_figure_db=3.0,
            )
        ),
        saver_ws(
            "signal_channelizer", out_file, results_handling="Save as object"
        ),
    )
    at = run_app(STAGE_CHAINS["signal_channelizer"] + ["saver"], states)
    assert_clean(at)
    df = pl.read_parquet(out_file)
    assert df["signal_channelizer.snr"].dtype == pl.Float64
    assert df["signal_channelizer.snr"].null_count() == 0
    results = df["signal_channelizer.results"].struct.unnest()
    assert results["snr_db_per_measurement"].null_count() == 0
