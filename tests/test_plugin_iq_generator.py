"""streamlit.testing coverage for IQGenerator: it must consume the code
batches from the DataManager bus and emit `iq_generator` payloads for
every modulation / bits-per-symbol / rotation / length-mode combination."""

import numpy as np
import pytest
from testlib import (
    assert_clean,
    gold_ws,
    iq_ws,
    merge,
    mseq_ws,
    run_app,
    shared_data,
    to_complex,
)

GOLD_BINARY = gold_ws(degrees=(5,), indices="0", fmt="binary")  # 31 chips


def _run_iq(iq_states, extra_gold=None):
    states = merge(extra_gold or GOLD_BINARY, iq_states)
    at = run_app(["gold", "iq"], states)
    assert_clean(at)
    return shared_data(at)["iq_generator"]


@pytest.mark.parametrize(
    "modulation,bits",
    [("PAM", 1), ("PAM", 2), ("QAM", 2), ("QAM", 4), ("QAM", 6)],
)
def test_modulation_symbol_count(modulation, bits):
    # 96 target bits divides evenly by every bits-per-symbol used here.
    entries = _run_iq(
        iq_ws(modulation=modulation, bits=bits, mode="bits", bit_len=96)
    )
    assert len(entries) == 1
    entry = entries[0]
    params = entry["config_info"]["parameters"]
    assert params["modulation"] == modulation
    assert params["bits_per_symbol"] == bits
    symbols = to_complex(entry["results"])
    assert symbols.shape == (96 // bits,)
    assert np.isfinite(symbols).all()
    constellation = to_complex(params["constellation"])
    assert constellation.shape == (2**bits,)


@pytest.mark.parametrize("repetitions", [1, 2, 3])
def test_repetition_mode_length(repetitions):
    entries = _run_iq(
        iq_ws(
            modulation="PAM",
            bits=1,
            mode="repetitions",
            repetitions=repetitions,
        )
    )
    symbols = to_complex(entries[0]["results"])
    assert symbols.shape == (31 * repetitions,)


@pytest.mark.parametrize("bit_len", [32, 96, 128])
def test_bits_mode_length(bit_len):
    entries = _run_iq(
        iq_ws(modulation="PAM", bits=1, mode="bits", bit_len=bit_len)
    )
    symbols = to_complex(entries[0]["results"])
    assert symbols.shape == (bit_len,)


@pytest.mark.parametrize("rotation", [45.0, 90.0, 180.0])
def test_rotation_is_pure_phase_shift(rotation):
    base = to_complex(
        _run_iq(
            iq_ws(
                modulation="QAM", bits=2, rotation=0.0, mode="bits", bit_len=96
            )
        )[0]["results"]
    )
    rotated = to_complex(
        _run_iq(
            iq_ws(
                modulation="QAM",
                bits=2,
                rotation=rotation,
                mode="bits",
                bit_len=96,
            )
        )[0]["results"]
    )
    expected = base * np.exp(1j * np.deg2rad(rotation))
    np.testing.assert_allclose(rotated, expected, atol=1e-5)


def test_pam_symbols_are_real_axis():
    symbols = to_complex(
        _run_iq(
            iq_ws(
                modulation="PAM", bits=1, rotation=0.0, mode="bits", bit_len=64
            )
        )[0]["results"]
    )
    np.testing.assert_allclose(symbols.imag, 0.0, atol=1e-6)
    # Normalized BPSK levels are ±1.
    np.testing.assert_allclose(np.abs(symbols.real), 1.0, atol=1e-5)


def test_qam_average_power_normalized():
    # 64 symbols of QPSK from a balanced-ish gold code: every symbol lies
    # on the unit circle for a normalized 4-QAM constellation.
    symbols = to_complex(
        _run_iq(iq_ws(modulation="QAM", bits=2, mode="bits", bit_len=128))[0][
            "results"
        ]
    )
    np.testing.assert_allclose(np.abs(symbols), 1.0, atol=1e-5)


def test_entry_per_upstream_code_batch():
    gold3 = gold_ws(degrees=(5,), indices="0-2", fmt="binary")
    entries = _run_iq(
        iq_ws(modulation="PAM", bits=1, mode="bits", bit_len=32),
        extra_gold=gold3,
    )
    assert len(entries) == 3
    ids = [e["config_info"]["id"] for e in entries]
    assert set(ids) == {0}  # one parameter set → same config id


def test_multiple_code_sources():
    states = merge(
        gold_ws(degrees=(5,), indices="0", fmt="binary"),
        mseq_ws(degrees=(5,), indices="1", fmt="field"),
        iq_ws(
            sources=("Gold Code", "M-Sequence"),
            modulation="PAM",
            bits=1,
            mode="bits",
            bit_len=32,
        ),
    )
    at = run_app(["gold", "mseq", "iq"], states)
    assert_clean(at)
    entries = shared_data(at)["iq_generator"]
    assert len(entries) == 2


def test_lineage_carries_code_config():
    entries = _run_iq(iq_ws(modulation="PAM", bits=1, mode="bits", bit_len=32))
    source = entries[0]["config_info"]["source_info"]
    assert source["plugin_key"] == "gold_codes"
    assert source["parameters"]["degree"] == 5


def test_no_codes_shows_error_and_no_output():
    at = run_app(["iq"], iq_ws(sources=(), modulation="PAM", bits=1))
    assert not at.exception
    assert any("No code batches found" in str(e.value) for e in at.error)
    assert not shared_data(at).get("iq_generator")
