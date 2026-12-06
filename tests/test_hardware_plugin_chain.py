"""Numerical and Streamlit integration tests for the physical plugin chain."""

from __future__ import annotations

import importlib.util
import sys
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest


def load(name, path):
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location(name, path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    cast(SourceFileLoader, spec.loader).exec_module(module)
    return module


pulse = load("test_pulse_impairments", "plugins/Pulse-Shaping/impairments.py")
channel = load(
    "test_channel_physics", "plugins/SignalChannelizer/channel_physics.py"
)
receiver = load(
    "test_receiver_impairments", "plugins/OptiReceiver/impairments.py"
)


def test_tx_effects_are_reproducible_and_clip():
    x = np.ones(256, complex)
    a, meta = pulse.apply_tx_impairments(
        x, phase_noise_std_rad=0.02, clipping_amplitude=0.4, seed=17
    )
    b, _ = pulse.apply_tx_impairments(
        x, phase_noise_std_rad=0.02, clipping_amplitude=0.4, seed=17
    )
    np.testing.assert_array_equal(a, b)
    assert np.max(np.abs(a)) <= 0.4000001
    assert meta["phase_noise_std_rad"] == 0.02


def test_channel_power_noise_cfo_and_bandwidth():
    x = channel.scale_waveform_to_power(np.ones(1024, complex), 0.0)
    assert np.isclose(np.mean(np.abs(x) ** 2), 1e-3)
    shifted = channel.apply_cfo(x, 1024.0, 128.0, 1)
    peak = np.fft.fftshift(np.fft.fftfreq(1024, 1 / 1024))[
        np.argmax(np.abs(np.fft.fftshift(np.fft.fft(shifted))))
    ]
    assert peak == 128.0
    noisy, variance = channel.add_noise(
        np.zeros(200_000, complex),
        model="Thermal Noise + Noise Figure",
        temperature_k=290,
        bandwidth_hz=1e6,
        noise_figure_db=3,
        rx_gain_db=10,
        seed=3,
    )
    expected = 1.380649e-23 * 290 * 1e6 * 10 ** (13 / 10)
    assert np.isclose(variance, expected)
    assert np.isclose(np.mean(np.abs(noisy) ** 2), expected, rtol=0.02)
    assert (
        channel.occupied_power_bandwidth(shifted, 1024, 0.99)["fraction"]
        == 0.99
    )


def test_cfo_drift_uses_each_capture_time():
    sample_rate = 10_000.0
    x = np.ones((2, 1000), complex)
    y = channel.apply_cfo(
        x,
        sample_rate,
        100.0,
        drift_hz_per_s=20.0,
        capture_time_s=np.array([0.0, 2.0]),
    )
    instantaneous = [
        np.mean(np.diff(np.unwrap(np.angle(row))))
        * sample_rate
        / (2 * np.pi)
        for row in y
    ]
    # Mean frequency includes half of the 0.1 s capture's linear chirp.
    assert instantaneous[0] == pytest.approx(101.0, abs=0.02)
    assert instantaneous[1] == pytest.approx(141.0, abs=0.02)


def test_receiver_agc_adc_and_clock_effects():
    n = np.arange(512)
    x = np.exp(2j * np.pi * 0.03 * n)
    y, meta = receiver.apply_rx_impairments(
        x,
        agc_target_rms=0.25,
        sampling_clock_offset_ppm=100,
        jitter_std_samples=0.01,
        adc_full_scale=0.5,
        adc_bits=8,
        seed=4,
    )
    assert y.shape == x.shape
    assert np.max(np.abs(y.real)) <= 0.5
    assert meta["adc_bits"] == 8


def test_positive_sfo_uses_the_faster_receiver_clock_grid():
    """Positive SFO means F_rx > F_nominal, hence sample_at=n/(1+eps)."""
    n = np.arange(4096, dtype=float)
    normalized_tone = 0.08
    x = np.exp(2j * np.pi * normalized_tone * n)
    ppm = 10_000.0
    y, meta = receiver.apply_rx_impairments(
        x, sampling_clock_offset_ppm=ppm, sample_rate_hz=800e6
    )
    measured = np.mean(np.diff(np.unwrap(np.angle(y)))) / (2 * np.pi)
    assert measured == pytest.approx(normalized_tone / 1.01, rel=2e-5)
    expected_drift = (len(x) - 1) * (1 / 1.01 - 1)
    assert meta["sampling_clock_ratio"] == pytest.approx(1.01)
    assert meta["accumulated_clock_drift_samples"] == pytest.approx(
        expected_drift
    )
    assert meta["accumulated_clock_drift_seconds"] == pytest.approx(
        expected_drift / 800e6
    )


def test_sfo_accumulates_between_captures_and_periodic_reset_clears_it():
    x = np.tile(np.exp(2j * np.pi * 0.03 * np.arange(256)), (3, 1))
    capture_times = np.array([0.0, 0.5, 1.0])
    _, free = receiver.apply_rx_impairments(
        x,
        sample_rate_hz=1e6,
        sampling_clock_offset_ppm=10.0,
        capture_time_s=capture_times,
        timing_resync_interval_s=0.0,
    )
    assert free["timing_resync_mode"] == "free_running"
    assert free["timing_error_at_capture_samples_min"] == pytest.approx(
        1.0e6 * (1 / 1.00001 - 1), rel=1e-8
    )

    _, periodic = receiver.apply_rx_impairments(
        x,
        sample_rate_hz=1e6,
        sampling_clock_offset_ppm=10.0,
        capture_time_s=capture_times,
        timing_resync_interval_s=1.0,
    )
    assert periodic["timing_resync_mode"] == "periodic"
    # t=1 s is an exact PPS boundary, so only the t=0.5 s snapshot drifts.
    assert periodic["timing_error_at_capture_samples_min"] == pytest.approx(
        0.5e6 * (1 / 1.00001 - 1), rel=1e-8
    )
    assert periodic["time_since_sync_s_max"] == pytest.approx(0.5)


def test_per_capture_resync_removes_inter_snapshot_sfo_accumulation():
    x = np.ones((3, 64), complex)
    _, meta = receiver.apply_rx_impairments(
        x,
        sample_rate_hz=10e6,
        sampling_clock_offset_ppm=5.0,
        capture_time_s=np.array([0.0, 1.0, 10.0]),
        timing_resync_interval_s=-1.0,
    )
    assert meta["timing_resync_mode"] == "per_capture"
    assert meta["time_since_sync_s_max"] == 0.0
    assert meta["timing_error_at_capture_samples_min"] == 0.0
    assert meta["timing_error_at_capture_samples_max"] == 0.0


def test_cfo_reduces_noiseless_tdl_matched_filter_peak():
    """Pin the coherent CFO loss on a deterministic multipath TDL profile."""
    rng = np.random.default_rng(19)
    symbol_rate = 200e6
    samples_per_symbol = 4
    sample_rate = symbol_rate * samples_per_symbol
    symbols = (2 * rng.integers(0, 2, 1024) - 1).astype(complex)
    reference = np.repeat(symbols, samples_per_symbol)

    # A sparse deterministic realization of a tapped-delay-line profile.
    # Tap phases deliberately differ, as they do in a sampled TDL channel.
    taps = np.zeros(96, complex)
    taps[[0, 13, 37, 71]] = [
        1.0,
        0.43 * np.exp(0.7j),
        0.25 * np.exp(-1.1j),
        0.12 * np.exp(2.0j),
    ]
    propagated = np.convolve(reference, taps)

    def peak(cfo_hz):
        shifted = channel.apply_cfo(propagated, sample_rate, cfo_hz)
        response = np.convolve(shifted, np.conj(reference[::-1]))
        return float(np.max(np.abs(response)))

    peak_0 = peak(0.0)
    peak_25k = peak(25e3)
    peak_100k = peak(100e3)
    assert peak_0 > peak_25k > peak_100k
    # With a long pseudo-random sounding sequence, the dominant-tap peak
    # follows |sinc(CFO*Tcorr)| even though the weaker TDL taps remain.
    duration = len(symbols) / symbol_rate
    assert peak_25k / peak_0 == pytest.approx(
        abs(np.sinc(25e3 * duration)), abs=0.025
    )
    assert peak_100k / peak_0 == pytest.approx(
        abs(np.sinc(100e3 * duration)), abs=0.035
    )


HARNESS = r"""
import importlib.util, sys
import numpy as np
import streamlit as st

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

pulse = load("chain_pulse", "plugins/Pulse-Shaping/impairments.py")
channel = load("chain_channel", "plugins/SignalChannelizer/channel_physics.py")
receiver = load("chain_receiver", "plugins/OptiReceiver/impairments.py")

noise_model = st.selectbox("Noise model", ["Disabled", "Fixed SNR", "Thermal Noise + Noise Figure"])
cfo_direction = st.selectbox("CFO direction", ["Positive", "Negative"])
enable_rx = st.checkbox("RX impairments", True)

# IQ Generator output and a short pulse-shaped reference waveform.
symbols = np.array([1, -1, 1, 1, -1, 1, -1, -1], dtype=complex)
reference = np.repeat(symbols, 4)
tx, tx_meta = pulse.apply_tx_impairments(
    reference, iq_gain_imbalance_db=0.2, phase_noise_std_rad=0.001,
    pa_saturation_amplitude=1.2, clipping_amplitude=1.0, seed=11,
)

# CIR Generator contract: two physical paths, then SignalChannelizer.
cir = np.zeros(7, complex); cir[[0, 6]] = [1.0, 0.25j]
propagated = np.convolve(tx, cir)
propagated = channel.apply_cfo(
    propagated, 4e6, 1000, 1 if cfo_direction == "Positive" else -1
)
propagated, noise_variance = channel.add_noise(
    propagated, model=noise_model, snr_db=30, temperature_k=290,
    bandwidth_hz=2e6, noise_figure_db=5, seed=22,
)
bw = channel.occupied_power_bandwidth(propagated, 4e6, 0.99)

# OptiReceiver front-end is applied before its matched filter.
if enable_rx:
    rx, rx_meta = receiver.apply_rx_impairments(
        propagated, phase_noise_std_rad=0.001, agc_target_rms=0.5,
        adc_full_scale=1.0, adc_bits=10, seed=33,
    )
else:
    rx, rx_meta = propagated, {}
matched = np.convolve(rx, np.conj(reference[::-1]))
st.session_state.result = {
    "tx_len": len(tx), "channel_len": len(propagated),
    "matched_len": len(matched), "finite": bool(np.isfinite(matched).all()),
    "noise_variance": noise_variance, "bandwidth": bw,
    "tx_meta": tx_meta, "rx_meta": rx_meta,
}
st.success("full chain complete")
"""


def test_full_plugin_chain_with_streamlit_testing():
    app = AppTest.from_string(HARNESS).run(timeout=30)
    app.selectbox[0].select("Thermal Noise + Noise Figure")
    app.selectbox[1].select("Negative")
    app.run(timeout=30)
    assert list(app.exception) == []
    result = app.session_state["result"]
    assert result["finite"]
    assert result["channel_len"] == result["tx_len"] + 6
    assert (
        result["matched_len"] == result["channel_len"] + result["tx_len"] - 1
    )
    assert result["noise_variance"] > 0
    assert result["bandwidth"]["fraction"] == 0.99
    assert result["rx_meta"]["adc_bits"] == 10


def test_real_signal_channelizer_compute_contract():
    plugin = load(
        "test_real_signal_channelizer", "plugins/SignalChannelizer/plugin.py"
    )
    ps = {
        "results": {
            "re": np.ones(16, np.float32),
            "im": np.zeros(16, np.float32),
        },
        "config_info": {
            "parameters": {"samples_per_symbol": 1},
            "source_info": {"parameters": {"bits_length": 16}},
        },
    }
    a = np.ones((1, 1, 1, 1, 1, 1, 1), np.float32)
    cir = {
        "results": {
            "a": {"re": a, "im": np.zeros_like(a)},
            "tau": np.zeros((1, 1, 1, 1, 1, 1), np.float32),
            "valid_path_mask": np.ones((1, 1, 1, 1, 1, 1), bool),
            "duplex_metadata": {},
        },
        "config_info": {},
    }
    payload = {
        "ps_item": ps,
        "cir_item": cir,
        "symbol_rate": 1e6,
        "snr": None,
        "config_id": 0,
        "save_results_file": False,
        "enable_cache": False,
        "reset_cache": False,
        "use_memmap": False,
        "output_folder": "/tmp",
        "channel_backend": "delay_and_sum",
        "batch_size": 1,
        "time_step_size": 1,
        "device": "cpu",
        "noise_model": "Thermal Noise + Noise Figure",
        "temperature_k": 290.0,
        "noise_bandwidth_hz": 1e6,
        "noise_figure_db": 3.0,
        "rx_gain_db": 0.0,
        "noise_seed": 2,
        "cfo_hz": 100.0,
        "cfo_direction": 1,
        "bandwidth_fraction": 0.99,
    }
    result = plugin._channelize_one_config(payload, show_progress=False)
    assert result["results"]["signal"]["data"]["re"].shape == (
        1,
        1,
        1,
        1,
        1,
        1,
        16,
    )
    params = result["config_info"]["parameters"]
    assert params["noise_model"] == "Thermal Noise + Noise Figure"
    assert params["noise_variance_complex_baseband"] > 0


UI_HARNESS = r"""
import importlib.util, sys
import streamlit as st
from widget_manager import WidgetManager

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Stub widget manager: hands back the default, plus the two answers this
# harness needs to reach the thermal-noise widgets. Noise has to be enabled
# at all ("Add noise"), and the model has to be the thermal one. The stored
# value is read through the plugin's legacy mapping over
# ["Disabled", "Fixed SNR", "Thermal Noise + Noise Figure"], so the thermal
# model is 2 even though the live selectbox only lists the last two.
class WM(WidgetManager):
    def load_widget_state(self, plugin, name, default):
        if name == "generate_trigger": return [], True
        if name.endswith("_multi_enable_snr"): return True, True
        if name.startswith("noise_model_"): return 2, True
        return default, True
    def peek_widget_state(self, plugin, name, default=None):
        return self.load_widget_state(plugin, name, default)[0]
    def save_widget_state(self, *args): return True

class DM:
    def get_data(self, key, default=None): return [] if default is None else default
    def set_data(self, key, value): pass

st.session_state.global_trigger = False
wm = WM()
pulse_plugin = load("ui_pulse_plugin", "plugins/Pulse-Shaping/plugin.py")
channel_plugin = load("ui_channel_plugin", "plugins/SignalChannelizer/plugin.py")

pulse_plugin.PulseShaping().run(DM(), wm)
channel_plugin.ChannelApplication().create_configuration_widgets(wm, 1)
st.success("plugin UIs rendered")
"""


def test_actual_pulse_and_channelizer_hardware_ui():
    app = AppTest.from_string(UI_HARNESS).run(timeout=60)
    assert list(app.exception) == [], [x.value for x in app.exception]
    labels = [x.label for x in app.number_input]
    assert "Phase-noise step σ, rad" in labels
    assert "CFO, Hz" in labels
    # No noise-bandwidth widget: B is the sample rate, derived per config.
    assert "Effective noise bandwidth, Hz" not in labels
    assert any(x.label == "Noise model" for x in app.selectbox)
    assert any(x.label == "Bandwidth estimation" for x in app.selectbox)
