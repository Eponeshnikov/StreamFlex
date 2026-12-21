"""streamlit.testing coverage for SignalChannelizer: channel backends,
noise models, SNR sweeps and CFO — driven end-to-end from the real
CodeGenerator→IQ→Pulse→CIR chain over the DataManager."""

import os
from pathlib import Path

import numpy as np
import pytest
from testlib import (
    BACKEND_DAS,
    BACKEND_SIONNA,
    CHAN,
    assert_clean,
    chain_sample_rate_hz,
    chan_ws,
    cir_test_ws,
    run_app,
    shared_data,
    small_chain_ws,
    to_complex,
)

from utils import storage
from utils.config_display import format_config_summary

CHAIN = ["gold", "iq", "pulse", "cir", "channel"]

# Test (Demo) channel: ray 1 (gain 1.0) at 0 s, ray 2 (gain 0.5) at 2 µs.
# fs = symbol_rate (1e6) × sps (4) = 4 MHz → ray-2 delay is 8 samples.
DELAY_SAMPLES = 8


def test_result_labels_identify_the_upstream_ray_tracer():
    cir = {
        "plugin_key": "cir_generator",
        "parameters": {
            "model_type": "Sionna Ray Tracing",
            "rt_engine": "DiffeRT",
        },
    }
    channel = {
        "plugin_key": "signal_channelizer",
        "parameters": {"channel_backend": "delay_and_sum"},
        "source_info": [cir],
    }
    receiver = {"plugin_key": "optimal_receiver", "source_info": [channel]}
    for config in (channel, receiver):
        label = format_config_summary(config, 0)
        assert "RT Engine: DiffeRT" in label
        assert "Channel Backend: Delay And Sum" in label
        assert "Sionna Ray Tracing" not in label


def _run_channel(chan_states=None, cir_states=None):
    states = small_chain_ws(
        **({"chan": chan_states} if chan_states else {}),
        **({"cir": cir_states} if cir_states else {}),
    )
    at = run_app(CHAIN, states)
    assert_clean(at)
    return at


def _signal(entry):
    block = entry["results"]["signal"]
    assert block["save_file"] is False
    return to_complex(block["data"])


def test_channel_workers_can_create_the_same_run_folder(monkeypatch, tmp_path):
    """Another config wins mkdir after this worker checked the run path."""
    monkeypatch.setitem(
        storage.STORAGE_ROOTS, storage.DEFAULT_STORAGE_LABEL, str(tmp_path)
    )
    parent = tmp_path / "plugins" / "signal_channelizer"
    mkdir = os.mkdir
    raced = []

    def competing_mkdir(path, *args, **kwargs):
        if Path(path).parent == parent and not raced:
            mkdir(path, *args, **kwargs)
            raced.append(Path(path))
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", competing_mkdir)
    config = chan_ws()
    config[CHAN]["enable_cache_save_file"] = [
        "Save Results in File",
        "Use np.memmap",
    ]
    at = _run_channel(config)
    paths = shared_data(at)["signal_channelizer"][0]["results"]["signal"][
        "data"
    ]
    assert len(raced) == 1
    for part in ("re", "im"):
        file = Path(paths[part])
        assert file.parent == raced[0] and file.stat().st_size > 0


def test_delay_and_sum_is_exact_two_ray_convolution():
    at = _run_channel()
    sd = shared_data(at)
    x = to_complex(sd["pulse_shaping"][0]["results"])
    y = np.squeeze(_signal(sd["signal_channelizer"][0]))
    assert y.shape[0] == x.shape[0] + DELAY_SAMPLES
    expected = np.zeros(y.shape[0], complex)
    expected[: len(x)] += x
    expected[DELAY_SAMPLES : DELAY_SAMPLES + len(x)] += 0.5 * x
    np.testing.assert_allclose(y, expected, atol=1e-4)


@pytest.mark.parametrize("backend", [BACKEND_DAS, BACKEND_SIONNA])
def test_backends_produce_finite_output(backend):
    at = _run_channel(chan_ws(backends=(backend,), device="cpu"))
    entries = shared_data(at)["signal_channelizer"]
    assert len(entries) == 1
    y = np.squeeze(_signal(entries[0]))
    assert np.isfinite(y).all()
    assert y.shape[0] >= 156  # at least the pulse-shaped length


def test_both_backends_selected_yield_two_results():
    at = _run_channel(
        chan_ws(backends=(BACKEND_DAS, BACKEND_SIONNA), device="cpu")
    )
    entries = shared_data(at)["signal_channelizer"]
    assert len(entries) == 2
    backends = {
        e["config_info"]["parameters"]["channel_backend"] for e in entries
    }
    assert backends == {"delay_and_sum", "sionna_time_channel"}


@pytest.mark.parametrize("snr_db", [0.0, 10.0, 30.0])
def test_fixed_snr_adds_noise(snr_db):
    clean = np.squeeze(
        _signal(shared_data(_run_channel())["signal_channelizer"][0])
    )
    at = _run_channel(chan_ws(snr=snr_db, noise_model="Fixed SNR"))
    entry = shared_data(at)["signal_channelizer"][0]
    params = entry["config_info"]["parameters"]
    assert params["noise_model"] == "Fixed SNR"
    assert params["snr"] == pytest.approx(snr_db)
    noisy = np.squeeze(_signal(entry))
    assert noisy.shape == clean.shape
    assert not np.allclose(noisy, clean, atol=1e-6)


def test_lower_snr_means_more_noise():
    clean = np.squeeze(
        _signal(shared_data(_run_channel())["signal_channelizer"][0])
    )

    def noise_power(snr_db):
        at = _run_channel(chan_ws(snr=snr_db, noise_model="Fixed SNR"))
        y = np.squeeze(_signal(shared_data(at)["signal_channelizer"][0]))
        return np.mean(np.abs(y - clean) ** 2)

    assert noise_power(0.0) > noise_power(30.0) * 10


def test_thermal_noise_model_records_variance():
    at = _run_channel(
        chan_ws(
            noise_model="Thermal Noise + Noise Figure",
            temperature_k=290.0,
            noise_figure_db=3.0,
            rx_gain_db=10.0,
        )
    )
    params = shared_data(at)["signal_channelizer"][0]["config_info"][
        "parameters"
    ]
    assert params["noise_model"] == "Thermal Noise + Noise Figure"
    assert params["noise_variance_complex_baseband"] > 0
    # B is the sample rate, not a widget: the AWGN is one i.i.d. complex
    # sample per output sample, so it is white across the whole Nyquist band
    # and only B = fs makes kTB the noise power of a kT-per-Hz floor.
    assert params["sample_rate_hz"] == chain_sample_rate_hz()
    expected = (
        1.380649e-23 * 290.0 * chain_sample_rate_hz() * 10 ** (13.0 / 10.0)
    )
    assert params["noise_variance_complex_baseband"] == pytest.approx(
        expected, rel=1e-3
    )


def test_snr_list_mode_sweeps_configs():
    states = chan_ws(snr=10.0, noise_model="Fixed SNR")
    states[CHAN]["1_multi_toggle_snr"] = True
    states[CHAN]["SNR 1"] = "[10.0, 20.0]"
    at = _run_channel(states)
    entries = shared_data(at)["signal_channelizer"]
    assert len(entries) == 2
    assert {e["config_info"]["parameters"]["snr"] for e in entries} == {
        10.0,
        20.0,
    }


def test_cfo_rotates_signal():
    clean = np.squeeze(
        _signal(shared_data(_run_channel())["signal_channelizer"][0])
    )
    at = _run_channel(chan_ws(cfo_hz=100e3))
    entry = shared_data(at)["signal_channelizer"][0]
    shifted = np.squeeze(_signal(entry))
    assert entry["config_info"]["parameters"]["cfo_hz"] == pytest.approx(100e3)
    assert not np.allclose(shifted, clean, atol=1e-4)
    # CFO preserves magnitude sample-by-sample.
    np.testing.assert_allclose(np.abs(shifted), np.abs(clean), atol=1e-4)


def test_cfo_drift_follows_cir_capture_timeline():
    at = _run_channel(
        chan_ws(cfo_hz=1.0, cfo_drift_hz_per_s=2.0),
        cir_test_ws(batch=1, steps=3, fs=10.0),
    )
    entry = shared_data(at)["signal_channelizer"][0]
    params = entry["config_info"]["parameters"]
    assert params["cfo_drift_hz_per_s"] == pytest.approx(2.0)
    assert params["cfo_capture_time_max_s"] == pytest.approx(0.2)
    assert params["cfo_at_last_capture_hz"] == pytest.approx(1.4)


def test_batch_cir_produces_batched_signal():
    at = _run_channel(cir_states=cir_test_ws(batch=3, steps=1, delay2=2e-6))
    y = _signal(shared_data(at)["signal_channelizer"][0])
    assert y.shape[0] == 3


def test_lineage_carries_pulse_and_cir_sources():
    at = _run_channel()
    info = shared_data(at)["signal_channelizer"][0]["config_info"]
    source_keys = [s.get("plugin_key") for s in info["source_info"]]
    assert "pulse_shaping" in source_keys
    assert "cir_generator" in source_keys


def test_without_upstream_data_warns():
    at = run_app(["channel"], chan_ws())
    assert not at.exception
    assert any("No pulse shaping data" in str(w.value) for w in at.warning)
    assert not shared_data(at).get("signal_channelizer")


def _thermal_entry(**kwargs):
    at = _run_channel(
        chan_ws(noise_model="Thermal Noise + Noise Figure", **kwargs)
    )
    return shared_data(at)["signal_channelizer"][0]


def test_thermal_noise_energy_is_a_window_energy_not_a_variance():
    """Both noise models must report `noise_energy` in the same units.

    The Fixed-SNR path sums the noise over the time axis, so a bare kTBF
    variance here made the peaks pipeline — which divides the whole-burst path
    energy |a|^2 * E_in by it — overstate every per-ray SNR by 10log10(N).
    """
    entry = _thermal_entry(noise_figure_db=3.0)
    params = entry["config_info"]["parameters"]
    num_samples = params["output_signal_shape"][-1]
    noise_energy = np.asarray(entry["results"]["noise_energy"])
    # One entry per measurement, i.e. the signal shape without its time axis.
    assert noise_energy.shape == tuple(params["output_signal_shape"][:-1])
    np.testing.assert_allclose(
        noise_energy,
        params["noise_variance_complex_baseband"] * num_samples,
        rtol=1e-9,
    )


def test_thermal_noise_reports_measured_snr():
    """`snr` is None only when no noise model can imply one."""
    noise_figure_db = 3.0
    noise_bw = chain_sample_rate_hz()
    entry = _thermal_entry(noise_figure_db=noise_figure_db)
    params = entry["config_info"]["parameters"]
    reported = params["snr"]
    assert reported is not None and np.isfinite(reported)

    clean = _signal(
        shared_data(_run_channel(chan_ws(noise_model="Disabled")))[
            "signal_channelizer"
        ][0]
    )
    variance = 1.380649e-23 * 290.0 * noise_bw * 10 ** (noise_figure_db / 10.0)
    # float64 throughout: the stored waveform is complex64, and summing and
    # taking log10 in that precision quantises the answer to ~1e-5 dB, which
    # is coarser than the agreement being asserted.
    clean = np.asarray(clean, dtype=np.complex128)
    expected = 10.0 * np.log10(
        np.sum(np.abs(clean) ** 2) / (variance * clean.shape[-1])
    )
    assert reported == pytest.approx(expected, abs=1e-6)

    per_measurement = np.asarray(entry["results"]["snr_db_per_measurement"])
    assert per_measurement.shape == tuple(params["output_signal_shape"][:-1])
    # The scalar is the mean over the finite entries, in dB.
    assert per_measurement[np.isfinite(per_measurement)].mean() == (
        pytest.approx(reported)
    )


def test_thermal_snr_is_invariant_to_receiver_gain():
    """Gain lifts the signal and the input-referred noise by equal amounts.

    `thermal_noise_variance` folds `rx_gain_db` into the noise figure while
    `add_noise` scales the waveform, so the measured SNR must not move — it
    only does if the two sides are referred to opposite ends of the amplifier.
    """
    without = _thermal_entry(rx_gain_db=0.0)["config_info"]["parameters"]
    with_gain = _thermal_entry(rx_gain_db=20.0)["config_info"]["parameters"]
    assert (
        with_gain["noise_variance_complex_baseband"]
        > (without["noise_variance_complex_baseband"])
    )
    assert with_gain["snr"] == pytest.approx(without["snr"], abs=1e-6)


def test_fixed_snr_still_reports_the_configured_value():
    entry = shared_data(
        _run_channel(chan_ws(snr=12.0, noise_model="Fixed SNR"))
    )["signal_channelizer"][0]
    params = entry["config_info"]["parameters"]
    assert params["snr"] == 12.0
    # Reported per measurement under both models; here the block hits the
    # configured value exactly, so the array is that constant.
    per_measurement = np.asarray(entry["results"]["snr_db_per_measurement"])
    assert per_measurement.shape == tuple(params["output_signal_shape"][:-1])
    np.testing.assert_allclose(per_measurement, 12.0)


RAY_GAIN = 0.7


def test_input_signal_energy_reconstructs_the_received_energy():
    """`|a|^2 * input_signal_energy` must be a path's real received energy.

    That product is the numerator of every offline per-ray SNR, and the
    reference it uses has to carry everything the plugin does to the waveform
    that the CIR coefficients do not see — `apply_tx_impairments`, and the
    unit-RMS renormalisation a per-side transmit power triggers. Substituting
    `pulse_shaping.energy` for it, as the peaks pipeline used to, silently
    drops both.

    Driven with a single ray and no noise so the identity is exact: two
    overlapping rays of the demo channel carry a cross term worth several dB,
    and on this chain's ~100-sample waveform so does the signal-noise one.
    """
    entry = shared_data(
        _run_channel(
            chan_ws(noise_model="Disabled"),
            cir_test_ws(re1=RAY_GAIN, re2=0.0),
        )
    )["signal_channelizer"][0]
    reference = np.asarray(entry["results"]["input_signal_energy"])
    assert reference.shape == tuple(
        entry["config_info"]["parameters"]["output_signal_shape"][:-1]
    )
    measured = float(np.sum(np.abs(np.squeeze(_signal(entry))) ** 2))
    assert measured == pytest.approx(
        RAY_GAIN**2 * float(reference.reshape(-1)[0]), rel=1e-5
    )
    assert entry["results"]["noise_energy"] is None


def test_input_signal_energy_does_not_depend_on_the_noise_model():
    """It describes the transmitter, so no noise model may move it."""
    references = [
        float(
            np.asarray(
                shared_data(_run_channel(states))["signal_channelizer"][0][
                    "results"
                ]["input_signal_energy"]
            ).reshape(-1)[0]
        )
        for states in (
            chan_ws(noise_model="Disabled"),
            chan_ws(noise_model="Thermal Noise + Noise Figure"),
            chan_ws(snr=12.0, noise_model="Fixed SNR"),
        )
    ]
    assert references[0] > 0
    assert references[1] == pytest.approx(references[0])
    assert references[2] == pytest.approx(references[0])
