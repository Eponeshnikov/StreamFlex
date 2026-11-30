"""End-to-end streamlit.testing runs of the whole plugin pipeline
(CodeGenerator → IQ → Pulse-Shaping → CIR → SignalChannelizer →
OptiReceiver [→ ResultsSaver]) with several parameter presets, exercising
the DataManager bus and the global trigger exactly as the app does."""

import json
import os

import numpy as np
import polars as pl
import pytest
from testlib import (
    BACKEND_SIONNA,
    FULL_CHAIN,
    assert_clean,
    chan_ws,
    cir_tdl_ws,
    cir_test_ws,
    gold_ws,
    iq_ws,
    kasami_ws,
    merge,
    mseq_ws,
    pulse_ws,
    recv_ws,
    run_app,
    saver_ws,
    shared_data,
    small_chain_ws,
)

ALL_KEYS = [
    "gold_codes",
    "iq_generator",
    "pulse_shaping",
    "cir_generator",
    "signal_channelizer",
    "optimal_receiver",
]


def _assert_chain_complete(sd, keys=ALL_KEYS):
    for key in keys:
        assert sd.get(key), f"stage '{key}' produced no data"


def test_baseline_chain():
    at = run_app(FULL_CHAIN, small_chain_ws())
    assert_clean(at)
    _assert_chain_complete(shared_data(at))


def test_releasing_global_generate_keeps_results_and_visualizers(monkeypatch):
    at = run_app(FULL_CHAIN, small_chain_ws())
    assert_clean(at)
    before = {key: len(shared_data(at)[key]) for key in ALL_KEYS}
    spec = json.loads(os.environ["STREAMFLEX_TEST_SPEC"])
    spec["global_trigger"] = False
    monkeypatch.setenv("STREAMFLEX_TEST_SPEC", json.dumps(spec))

    at.run()

    assert_clean(at)
    assert {key: len(shared_data(at)[key]) for key in ALL_KEYS} == before
    assert not any(
        "No results available to visualize" in item.value for item in at.error
    )


def test_chain_with_noise_wavelet_and_rician():
    states = small_chain_ws(
        chan=chan_ws(snr=20.0, noise_model="Fixed SNR"),
        recv=recv_ws(
            wavelet="sym4",
            wavelet_threshold=0.05,
            wavelet_level=2,
            norm="rician_aware",
        ),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd)
    entry = sd["optimal_receiver"][0]
    assert entry["config_info"]["parameters"]["normalization"] == (
        "rician_aware"
    )


def test_chain_qam_rc_tdl_sionna_backend():
    states = small_chain_ws(
        iq=iq_ws(modulation="QAM", bits=2, mode="bits", bit_len=64),
        pulse=pulse_ws(
            filter_type="RaisedCosine", span=8, sps=4, window="hann", beta=0.35
        ),
        cir=cir_tdl_ws(models=("A",), batch=2, steps=1, delay_spread=300e-9),
        chan=chan_ws(
            backends=(BACKEND_SIONNA,),
            symbol_rate=1e6,
            device="cpu",
            sinc_guard=8,
        ),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd)
    # TDL batch of 2 flows through to the channelized signal batch axis.
    sig = sd["signal_channelizer"][0]["results"]["signal"]["data"]
    assert np.asarray(sig["re"]).shape[0] == 2


def test_chain_from_mseq_source():
    states = merge(
        small_chain_ws(
            iq=iq_ws(
                sources=("M-Sequence",),
                modulation="PAM",
                bits=1,
                mode="bits",
                bit_len=32,
            )
        ),
        mseq_ws(degrees=(5,), indices="1", fmt="field"),
    )
    at = run_app(["mseq"] + FULL_CHAIN[1:], states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd, keys=["m_sequences"] + ALL_KEYS[1:])
    source = sd["iq_generator"][0]["config_info"]["source_info"]
    assert source["plugin_key"] == "m_sequences"


def test_chain_from_kasami_source():
    states = merge(
        small_chain_ws(
            iq=iq_ws(
                sources=("Kasami Code",),
                modulation="PAM",
                bits=1,
                mode="bits",
                bit_len=32,
            )
        ),
        kasami_ws(degrees=(4,), indices="0", fmt="binary"),
    )
    at = run_app(["kasami"] + FULL_CHAIN[1:], states)
    assert_clean(at)
    _assert_chain_complete(
        shared_data(at), keys=["kasami_codes"] + ALL_KEYS[1:]
    )


def test_chain_multiplies_configurations():
    # 2 gold codes × 1 IQ config flow into 2 pulse records; the channelizer
    # pairs each with the single CIR → 2 outputs, receiver follows.
    states = small_chain_ws(
        gold=gold_ws(degrees=(5,), indices="0-1", fmt="binary"),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    sd = shared_data(at)
    assert len(sd["gold_codes"]) == 2
    assert len(sd["iq_generator"]) == 2
    assert len(sd["pulse_shaping"]) == 2
    assert len(sd["signal_channelizer"]) == 2
    assert len(sd["optimal_receiver"]) == 2


def test_global_trigger_off_blocks_generation():
    at = run_app(FULL_CHAIN, small_chain_ws(), global_trigger=False)
    assert not at.exception
    sd = shared_data(at)
    # CodeGenerator has no trigger gate — codes are always produced.
    assert sd.get("gold_codes")
    # Every triggered stage must stay silent.
    for key in ALL_KEYS[1:]:
        assert not sd.get(key), f"stage '{key}' ran without a trigger"


def test_chain_with_saver_roundtrip(tmp_path):
    out_file = str(tmp_path / "chain.parquet")
    states = merge(small_chain_ws(), saver_ws("optimal_receiver", out_file))
    at = run_app(FULL_CHAIN + ["saver"], states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd)
    df = pl.read_parquet(out_file)
    assert df.height == len(sd["optimal_receiver"])


def test_double_sided_cir_flows_to_receiver():
    states = small_chain_ws(
        cir=cir_test_ws(batch=1, steps=1, delay2=2e-6, double_sided=True),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd)
    a = np.asarray(sd["cir_generator"][0]["results"]["a"]["re"])
    assert a.shape[0] == 2  # duplicated Alice/Bob batch
    sig = sd["signal_channelizer"][0]["results"]["signal"]["data"]
    assert np.asarray(sig["re"]).shape[0] == 2


def test_widget_states_round_trip_like_snapshot():
    # The WidgetManager must persist exactly the states we seeded — this is
    # what StateManager snapshots pickle and restore.
    states = small_chain_ws()
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    persisted = at.session_state["widget_states"]
    for plugin_name, ws in states.items():
        if plugin_name.startswith("_"):
            continue
        for widget, value in ws.items():
            assert persisted[plugin_name][widget] == value, (
                f"{plugin_name}.{widget} drifted: "
                f"{persisted[plugin_name][widget]!r} != {value!r}"
            )


@pytest.mark.parametrize("snr_db", [5.0, 15.0, 30.0])
def test_chain_snr_sweep_presets(snr_db):
    states = small_chain_ws(
        chan=chan_ws(snr=snr_db, noise_model="Fixed SNR"),
        recv=recv_ws(norm="rician_aware"),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    sd = shared_data(at)
    _assert_chain_complete(sd)
    params = sd["signal_channelizer"][0]["config_info"]["parameters"]
    assert params["snr"] == pytest.approx(snr_db)
