"""streamlit.testing coverage for Pulse-Shaping: every filter family ×
window, samples-per-symbol / span / roll-off sweeps, custom upsampling and
TX hardware impairments — all fed from a real CodeGenerator→IQGenerator
run through the DataManager."""

import numpy as np
import pytest
from testlib import (
    PULSE_FILTERS,
    PULSE_WINDOWS,
    assert_clean,
    gold_ws,
    iq_ws,
    merge,
    pulse_ws,
    run_app,
    shared_data,
    to_complex,
)

N_SYMBOLS = 32
UPSTREAM = merge(
    gold_ws(degrees=(5,), indices="0", fmt="binary"),
    iq_ws(modulation="PAM", bits=1, mode="bits", bit_len=N_SYMBOLS),
)


def _run_pulse(pulse_states):
    at = run_app(["gold", "iq", "pulse"], merge(UPSTREAM, pulse_states))
    assert_clean(at)
    return shared_data(at)["pulse_shaping"]


@pytest.mark.parametrize("filter_type", PULSE_FILTERS)
@pytest.mark.parametrize("window", PULSE_WINDOWS)
def test_filter_window_matrix(filter_type, window):
    entries = _run_pulse(
        pulse_ws(
            filter_type=filter_type, span=8, sps=4, window=window, beta=0.25
        )
    )
    assert len(entries) == 1
    entry = entries[0]
    params = entry["config_info"]["parameters"]
    assert params["filter_type"] == filter_type
    assert params["window"] == window
    signal = to_complex(entry["results"])
    assert np.isfinite(signal).all()
    assert params["energy"] > 0
    assert tuple(params["output_shape"]) == signal.shape
    # Full convolution of the upsampled signal with the span·sps+1 filter.
    assert signal.shape[0] == N_SYMBOLS * 4 + 8 * 4


@pytest.mark.parametrize("sps", [2, 4, 8])
def test_samples_per_symbol_scaling(sps):
    entries = _run_pulse(
        pulse_ws(filter_type="RootRaisedCosine", span=8, sps=sps, beta=0.25)
    )
    signal = to_complex(entries[0]["results"])
    assert signal.shape[0] == N_SYMBOLS * sps + 8 * sps


@pytest.mark.parametrize("span", [8, 16, 32])
def test_span_scaling(span):
    entries = _run_pulse(
        pulse_ws(filter_type="RaisedCosine", span=span, sps=4, beta=0.25)
    )
    signal = to_complex(entries[0]["results"])
    assert signal.shape[0] == N_SYMBOLS * 4 + span * 4


@pytest.mark.parametrize("beta", [0.1, 0.5, 0.9])
def test_rolloff_recorded_and_finite(beta):
    entries = _run_pulse(
        pulse_ws(filter_type="RootRaisedCosine", span=8, sps=4, beta=beta)
    )
    params = entries[0]["config_info"]["parameters"]
    assert params["beta"] == pytest.approx(beta)
    assert np.isfinite(to_complex(entries[0]["results"])).all()


def test_different_beta_changes_waveform():
    a = to_complex(_run_pulse(pulse_ws(beta=0.1))[0]["results"])
    b = to_complex(_run_pulse(pulse_ws(beta=0.9))[0]["results"])
    assert a.shape == b.shape
    assert not np.allclose(a, b)


def test_custom_upsampling_overrides_sps():
    entries = _run_pulse(
        pulse_ws(
            filter_type="RootRaisedCosine",
            span=8,
            sps=4,
            beta=0.25,
            custom_upsampling=8,
        )
    )
    signal = to_complex(entries[0]["results"])
    reference = _run_pulse(
        pulse_ws(filter_type="RootRaisedCosine", span=8, sps=8, beta=0.25)
    )[0]
    assert entries[0]["config_info"]["parameters"]["samples_per_symbol"] == 8
    assert signal.shape[0] == (N_SYMBOLS + 8) * 8
    np.testing.assert_allclose(signal, to_complex(reference["results"]))


def test_tx_clipping_bounds_amplitude():
    entries = _run_pulse(
        pulse_ws(
            filter_type="RootRaisedCosine",
            span=8,
            sps=4,
            beta=0.25,
            tx_hw={"clipping_amplitude": 0.4},
        )
    )
    signal = to_complex(entries[0]["results"])
    assert np.max(np.abs(signal)) <= 0.4 + 1e-6
    impairments = entries[0]["config_info"]["parameters"]["tx_impairments"]
    assert impairments["clipping_amplitude"] == pytest.approx(0.4)


def test_tx_phase_noise_reproducible_by_seed():
    hw = {"phase_noise_std_rad": 0.05}
    a = to_complex(_run_pulse(pulse_ws(tx_hw=hw, seed=7))[0]["results"])
    b = to_complex(_run_pulse(pulse_ws(tx_hw=hw, seed=7))[0]["results"])
    c = to_complex(_run_pulse(pulse_ws(tx_hw=hw, seed=8))[0]["results"])
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


def test_lineage_carries_iq_and_code_config():
    entries = _run_pulse(pulse_ws())
    source = entries[0]["config_info"]["source_info"]
    assert source["plugin_key"] == "iq_generator"
    assert source["source_info"]["plugin_key"] == "gold_codes"


def test_without_iq_data_warns_and_produces_nothing():
    at = run_app(["pulse"], pulse_ws())
    assert not at.exception
    assert any("No IQ" in str(w.value) for w in at.warning)
    assert not shared_data(at).get("pulse_shaping")
