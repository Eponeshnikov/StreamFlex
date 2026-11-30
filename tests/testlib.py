"""Shared helpers for the streamlit.testing plugin-chain suite.

Each helper builds the *serialized* widget-state dict for one plugin
(the exact form WidgetManager stores: selectbox → option index,
multiselect/pills/segmented control → raw selection, number/text input →
raw value). `run_app` seeds those states into the harness app
(tests/apps/chain_app.py) and executes the requested plugins in order
through the real DataManager/WidgetManager pair.
"""

from __future__ import annotations

import json
import os

import numpy as np
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(__file__), "apps", "chain_app.py")

# Plugin display names — the keys widget states are stored under.
GOLD = "Code Generator/Gold Code"
MSEQ = "Code Generator/M-Sequence"
KASAMI = "Code Generator/Kasami Code"
IQ = "IQ Generator"
PULSE = "Pulse-Shaping"
CIR = "CIR Generator"
CHAN = "Signal Channelizer"
RECV = "Optimal Receiver"
SAVER = "Save Results Plugin"

CIR_MODELS = ["TDL", "Test (Demo)", "Experimental JSON", "Sionna Ray Tracing"]
NOISE_MODELS = ["Disabled", "Fixed SNR", "Thermal Noise + Noise Figure"]
# Experimental JSON: where side 1 comes from, and what sets the noise floor.
EXPERIMENT_REVERSE = [
    "Auto (measured S12, else AWGN)",
    "Measured S12",
    "Simulated (independent AWGN)",
    "None (forward link only)",
    "Measured S12 only",
]
EXPERIMENT_NOISE = [
    "SNR (dB) knob",
    "Measured noise floor",
    "None (clean measurement)",
]
EXPERIMENT_POSITIONS = ["All measured points", "JSON File"]
# Where the time axis' step comes from after the RX -> time transfer.
EXPERIMENT_TIME_DT = ["Trajectory JSON dt", "Measured scan cadence"]
BANDWIDTH_METHODS = [
    "Occupied power 90%",
    "Occupied power 95%",
    "Occupied power 99%",
    "First spectral nulls",
]
DEVICES = ["auto", "cpu", "gpu"]
BACKEND_DAS = "DelayAndSum (integer delays)"
BACKEND_SIONNA = "Sionna TimeChannel (fractional delays)"


# Pseudo-plugin key inside widget-state dicts holding direct
# st.session_state seeds (full widget keys → widget values). Used for the
# few widgets whose create_widget value_param doesn't match the widget
# signature, so their WidgetManager state is ignored by the plugin code.
SESSION = "_session_state"


def run_app(plugins, widget_states=None, global_trigger=True, timeout=600):
    """Run the harness app once with the given spec and return the AppTest."""
    widget_states = dict(widget_states or {})
    session_state = widget_states.pop(SESSION, {})
    spec = {
        "plugins": list(plugins),
        "widget_states": widget_states,
        "session_state": session_state,
        "global_trigger": bool(global_trigger),
    }
    os.environ["STREAMFLEX_TEST_SPEC"] = json.dumps(spec)
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    at.run()
    return at


def shared_data(at):
    return at.session_state["shared_data"]


def assert_clean(at):
    """No uncaught exceptions and no st.error banners in the run."""
    assert not at.exception, "\n\n".join(
        f"{e.value}\n{''.join(e.stack_trace)}" for e in at.exception
    )
    errors = [e.value for e in at.error]
    assert not errors, f"st.error banners: {errors}"


def merge(*states):
    """Merge several {plugin_name: {widget: value}} dicts."""
    out = {}
    for st_dict in states:
        for plugin, ws in st_dict.items():
            out.setdefault(plugin, {}).update(ws)
    return out


def to_complex(block):
    """re/im split dict → complex ndarray."""
    return np.asarray(block["re"]) + 1.0j * np.asarray(block["im"])


# --------------------------------------------------------------------------
# CodeGenerator
# --------------------------------------------------------------------------

GOLD_FORMATS = ["binary", "field", "bipolar"]
MSEQ_FORMATS = ["decimal", "field", "bipolar"]


def gold_ws(degrees=(5,), indices="0", fmt="bipolar"):
    return {
        GOLD: {
            "poly_mode": "Auto Generate",
            "auto_degrees": list(degrees),
            "code_indices": indices,
            "output_format": GOLD_FORMATS.index(fmt),
        }
    }


def gold_manual_ws(
    degree=5, poly1="101001", poly2="111101", indices="0", fmt="bipolar"
):
    return {
        GOLD: {
            "poly_mode": "Specify Polynomials",
            "manual_num_pairs": 1,
            "manual_degree_0": degree,
            "poly1_bin_0": poly1,
            "poly2_bin_0": poly2,
            "code_indices": indices,
            "output_format": GOLD_FORMATS.index(fmt),
        }
    }


def mseq_ws(degrees=(5,), indices="1", fmt="bipolar"):
    return {
        MSEQ: {
            "mseq_poly_mode": "Auto Generate",
            "mseq_auto_degrees": list(degrees),
            "mseq_indices": indices,
            "mseq_output_format": MSEQ_FORMATS.index(fmt),
        }
    }


def kasami_ws(degrees=(4,), indices="0", fmt="binary"):
    return {
        KASAMI: {
            "mseq_poly_mode": "Auto Generate",
            "mseq_auto_degrees": list(degrees),
            "kasami_indices": indices,
            "kasami_output": GOLD_FORMATS.index(fmt),
        }
    }


# --------------------------------------------------------------------------
# IQGenerator
# --------------------------------------------------------------------------


def iq_ws(
    sources=("Gold Code",),
    modulation="PAM",
    bits=1,
    rotation=0.0,
    mode="repetitions",
    repetitions=1,
    bit_len=1000,
):
    ws = {
        "code_sources": list(sources),
        "num_configs": 1,
        "mod_type_0": ["PAM", "QAM"].index(modulation),
        "bits_sym_0": int(bits),
        "rotation_0": float(rotation),
        "bits_or_repetitions_0": mode,
    }
    if mode == "bits":
        ws["bit_len_0"] = int(bit_len)
    else:
        ws["repetitions_0"] = int(repetitions)
    return {IQ: ws}


# --------------------------------------------------------------------------
# Pulse-Shaping
# --------------------------------------------------------------------------

PULSE_FILTERS = ["RootRaisedCosine", "RaisedCosine", "Sinc", "Rectangle"]
PULSE_WINDOWS = [None, "hann", "hamming", "blackman"]


def pulse_ws(
    filter_type="RootRaisedCosine",
    span=8,
    sps=4,
    window=None,
    beta=0.22,
    custom_upsampling=None,
    tx_hw=None,
    seed=0,
    station="base",
):
    """Pulse-Shaping widget state.

    TX impairments are per station (`tx_base_*` / `tx_mobile_*`): the
    forward path transmits from the base station, so that is the default.
    """
    ws = {
        "num_filter_configs": 1,
        "filter_type_0": PULSE_FILTERS.index(filter_type),
        "span_in_symbols_0": int(span),
        "samples_per_symbol_0": int(sps),
        "window_0": PULSE_WINDOWS.index(window),
        "custom_upsampling_0": custom_upsampling is not None,
        f"tx_{station}_impairment_seed_0": int(seed),
    }
    if filter_type in ("RaisedCosine", "RootRaisedCosine"):
        ws["rolloff_factor_0"] = float(beta)
    if custom_upsampling is not None:
        ws["custom_upsampling_value_0"] = int(custom_upsampling)
    for name, value in (tx_hw or {}).items():
        ws[f"tx_{station}_{name}_0"] = float(value)
    return {PULSE: ws}


# --------------------------------------------------------------------------
# CIR-Generator
# --------------------------------------------------------------------------


def _cir_common(batch, steps, fs, double_sided, freq_points):
    return {
        "num_configs": 1,
        "config_0_batch_size_single": int(batch),
        "config_0_num_time_steps_single": int(steps),
        "config_0_sampling_frequency_single": float(fs),
        "config_0_double_sided_cir_single": bool(double_sided),
        "config_0_freq_start_single": 0.0,
        "config_0_freq_stop_single": 10e6,
        "config_0_num_freq_points_single": int(freq_points),
    }


def cir_tdl_ws(
    models=("A",),
    delay_spread=300e-9,
    carrier=2.4e9,
    num_sinusoids=8,
    min_speed=0.0,
    max_speed="None",
    num_rx_ant=1,
    num_tx_ant=1,
    batch=2,
    steps=1,
    fs=1e6,
    double_sided=False,
    duplex_interval=0.001,
    freq_points=64,
):
    ws = _cir_common(batch, steps, fs, double_sided, freq_points)
    ws.update(
        {
            "config_0_model_type": CIR_MODELS.index("TDL"),
            "config_0_model_multi": list(models),
            "config_0_delay_spread_single": float(delay_spread),
            "config_0_carrier_frequency_single": float(carrier),
            "config_0_num_sinusoids_single": int(num_sinusoids),
            "config_0_los_angle_of_arrival_single": 0.785,
            "config_0_min_speed_single": float(min_speed),
            "config_0_max_speed_single": str(max_speed),
            "config_0_num_rx_ant_single": int(num_rx_ant),
            "config_0_num_tx_ant_single": int(num_tx_ant),
            "config_0_tdl_duplex_interval_single": float(duplex_interval),
        }
    )
    return {CIR: ws}


def cir_test_ws(
    re1=1.0,
    im1=0.0,
    re2=0.5,
    im2=0.0,
    delay2=2e-6,
    num_rx_ant=1,
    num_tx_ant=1,
    batch=1,
    steps=1,
    fs=1e6,
    double_sided=False,
    freq_points=64,
):
    ws = _cir_common(batch, steps, fs, double_sided, freq_points)
    ws.update(
        {
            "config_0_model_type": CIR_MODELS.index("Test (Demo)"),
            "config_0_real_amp_ray1_single": float(re1),
            "config_0_imag_amp_ray1_single": float(im1),
            "config_0_real_amp_ray2_single": float(re2),
            "config_0_imag_amp_ray2_single": float(im2),
            "config_0_delay_ray2_single": float(delay2),
            "config_0_num_rx_ant_single": int(num_rx_ant),
            "config_0_num_tx_ant_single": int(num_tx_ant),
        }
    )
    return {CIR: ws}


def cir_experiment_ws(
    files=(),
    reverse="Auto (measured S12, else AWGN)",
    noise="SNR (dB) knob",
    positions="All measured points",
    two_sided=True,
    snr_db=30.0,
    noise_seed=0,
    tx=(0.0, 0.0, 1.0),
    rx_z=1.0,
    freq_points=64,
    rx_to_time_axis=False,
    time_axis_dt_source="Trajectory JSON dt",
):
    """Experimental JSON (measured VNA scans) widget state.

    ``files`` are paths relative to the measurement library root — point
    ``STREAMFLEX_EXPERIMENT_ROOT`` at a fixture folder to use synthetic
    scans. Batch size follows the number of sides the model emits, so it
    is derived from ``two_sided`` exactly as the plugin derives it.
    """
    ws = _cir_common(2 if two_sided else 1, 1, 1e6, two_sided, freq_points)
    ws.update(
        {
            "config_0_model_type": CIR_MODELS.index("Experimental JSON"),
            "config_0_measurement_files_multi": list(files),
            "config_0_normalize_taps_single": True,
            "config_0_apply_window_single": False,
            "config_0_reverse_source_single": EXPERIMENT_REVERSE.index(
                reverse
            ),
            "config_0_noise_source_single": EXPERIMENT_NOISE.index(noise),
            "config_0_position_source_single": EXPERIMENT_POSITIONS.index(
                positions
            ),
            "config_0_snr_db_single": float(snr_db),
            "config_0_noise_seed_single": int(noise_seed),
            "config_0_tx_x_single": float(tx[0]),
            "config_0_tx_y_single": float(tx[1]),
            "config_0_tx_z_single": float(tx[2]),
            "config_0_rx_z_single": float(rx_z),
            "config_0_rx_to_time_axis_single": bool(rx_to_time_axis),
            "config_0_time_axis_dt_source_single": (
                EXPERIMENT_TIME_DT.index(time_axis_dt_source)
            ),
        }
    )
    return {CIR: ws}


# --------------------------------------------------------------------------
# SignalChannelizer
# --------------------------------------------------------------------------


def chain_sample_rate_hz(symbol_rate=1e6, sps=4):
    """Sample rate of the small chain, i.e. its thermal noise bandwidth."""
    return float(symbol_rate) * float(sps)


def chan_ws(
    snr=None,
    symbol_rate=1e6,
    backends=(BACKEND_DAS,),
    noise_model=None,
    cfo_hz=0.0,
    cfo_drift_hz_per_s=0.0,
    cfo_negative=False,
    device="cpu",
    batch=8,
    sinc_guard=8,
    temperature_k=290.0,
    noise_figure_db=0.0,
    rx_gain_db=0.0,
    noise_seed=0,
    bandwidth_method="Occupied power 99%",
):
    if noise_model is None:
        noise_model = "Fixed SNR" if snr is not None else "Disabled"
    # "Disabled" is the "Add noise" toggle, not an entry in the noise-model
    # selectbox — it left that list when the toggle was added.
    enable_noise = noise_model != "Disabled"
    ws = {
        "batch_size": int(batch),
        "time_step_size": 1,
        "num_configurations": 1,
        "enable_cache_save_file": [],
        "1_multi_enable_snr": enable_noise,
        "symbol_rate_config_1": float(symbol_rate),
        "channel_backends_config_1": list(backends),
        "sinc_guard_taps_config_1": int(sinc_guard),
        "cfo_hz_1": float(cfo_hz),
        "cfo_drift_hz_per_s_1": float(cfo_drift_hz_per_s),
        "cfo_direction_1": 1 if cfo_negative else 0,
        "delay_sum_device": DEVICES.index(device),
        "n_jobs": 1,
    }
    if enable_noise:
        # Stored by name: an index only means something next to the option
        # list that produced it, and that list has changed once already.
        ws["noise_model_1"] = noise_model
    if snr is not None:
        ws["1_multi_toggle_snr"] = False
        ws["SNR 1"] = float(snr)
    # The thermal noise bandwidth is not a widget: it is the sample rate,
    # `symbol_rate * samples_per_symbol` of the pulse item this config is
    # paired with — `chain_sample_rate_hz()` for the small chain.
    # Thermal-noise fields are per receiving station (alice = base,
    # bob = mobile) and 1-based like every other per-config widget here.
    # They go through create_widget, so they belong in the widget state
    # rather than straight into session_state.
    for _station in ("alice", "bob"):
        ws.update(
            {
                f"{_station}_temperature_1": float(temperature_k),
                f"{_station}_noise_figure_1": float(noise_figure_db),
                f"{_station}_rx_gain_1": float(rx_gain_db),
                f"{_station}_noise_seed_1": int(noise_seed),
            }
        )
    ws["bandwidth_method_1"] = BANDWIDTH_METHODS.index(bandwidth_method)
    return {CHAN: ws}


# --------------------------------------------------------------------------
# OptiReceiver
# --------------------------------------------------------------------------

PEAK_TABS = ["Height", "Threshold", "Distance", "Prominence", "Width", "Wlen"]
NORM_MODES = ["max", "rician_aware", "ml_first_component"]


def recv_ws(
    wavelet=None,
    wavelet_threshold=0.1,
    wavelet_level=2,
    thresh_mode="Fixed",
    level_mode="Fixed",
    norm="max",
    top_n=5,
    peak_height=None,
    max_peaks=64,
    device="cpu",
    save_signal=True,
    rx_impairments=None,
    station="mobile",
    n_jobs=1,
):
    ws = {
        "batch_size_Convolution": 32,
        "time_step_sizeConvolution": 1,
        "enable_cache_save_file_Convolution": [],
        "convolution_device": DEVICES.index(device),
        "peak_norm_mode_1": NORM_MODES.index(norm),
        "batch_size_Wavelet Denoising": 32,
        "time_step_sizeWavelet Denoising": 1,
        "enable_cache_save_file_Wavelet Denoising": [],
        "num_config_wave_den": 1,
        "1_multi_enable_wavelet_denoising": wavelet is not None,
        "batch_size_Peak Detection": 32,
        "time_step_sizePeak Detection": 1,
        "enable_cache_save_file_Peak Detection": [],
        "num_config_peaks": 1,
        "max_peaks": int(max_peaks),
        # >1 runs every config in a loky worker (see the parallel path in
        # OptimalReceiver.compute) instead of on the script thread.
        "n_jobs": int(n_jobs),
        "results_saving": ["Peaks indicies", "Peaks properties"]
        + (["Signal"] if save_signal else []),
    }
    if wavelet is not None:
        ws.update(
            {
                "1_multi_thresh_mode": thresh_mode,
                "1_multi_toggle_wavelet_denoising_thresh": False,
                "threshold_wavelet_denoising_thresh_1_False": float(
                    wavelet_threshold
                ),
                "1_multi_level_mode": level_mode,
                "1_multi_toggle_wavelet_denoising_level": False,
                "levelold_wavelet_denoising_level_1_False": int(wavelet_level),
                "threshold_wavelet_denoising_wavelet_1": [wavelet],
            }
        )
    if peak_height is not None:
        # Explicit numeric height instead of the default "mode1" auto mode.
        ws["peak_Height_1"] = str(peak_height)
        ws["Height_peak_modes_1"] = []
    if norm == "rician_aware":
        ws.update(
            {
                "peak_top_n_1": int(top_n),
                "peak_json_min_idx_1": 0,
                "peak_crop_pre_onset_1": False,
                "peak_crop_tolerance_samples_1": 0,
            }
        )
    # RX impairments are per station (`rx_imp_base_*` / `rx_imp_mobile_*`):
    # the forward path is received by the mobile, so that is the default.
    for name, value in (rx_impairments or {}).items():
        ws[f"rx_imp_{station}_{name}"] = (
            int(value) if name in ("adc_bits", "seed") else float(value)
        )
    return {RECV: ws}


# --------------------------------------------------------------------------
# ResultsSaver
# --------------------------------------------------------------------------

HANDLING = ["Convert to string", "Save as object", "Skip"]


def saver_ws(
    source_key,
    file_path,
    param_handling="Save as object",
    results_handling="Save as object",
    stream=False,
):
    trigger = [":material/flash_on: Save"]
    if stream:
        trigger.append(":material/stream: Stream")
    else:
        trigger.append(":material/password_2_off: Skip stream trigger")
    return {
        SAVER: {
            "file_path_input": file_path,
            "processed_file_path": file_path.replace(
                ".parquet", "_processed.parquet"
            ),
            "batch_size": 50,
            "autosave_trigger": trigger,
            "Additional data key": source_key,
            "param_handling": HANDLING.index(param_handling),
            "results_handling": HANDLING.index(results_handling),
            "Additional Source Options": "",
            "selected_sources": [],
            "Additional Target Keys": "",
            "toggle_lazy_execution": False,
            "toggle_compute_df": False,
        }
    }


# --------------------------------------------------------------------------
# Small, fast chain presets (Gold degree 5 → 31 chips) shared by the
# downstream-stage tests.
# --------------------------------------------------------------------------

CHAIN_PREFIX = ["gold", "iq", "pulse"]
FULL_CHAIN = ["gold", "iq", "pulse", "cir", "channel", "receiver"]


def small_chain_ws(**overrides):
    """Baseline widget states for a tiny full chain; kwargs allow swapping
    any single stage's states (gold=..., iq=..., pulse=..., cir=...,
    chan=..., recv=...)."""
    states = merge(
        overrides.get(
            "gold", gold_ws(degrees=(5,), indices="0", fmt="binary")
        ),
        overrides.get(
            "iq",
            iq_ws(
                modulation="PAM",
                bits=1,
                rotation=0.0,
                mode="repetitions",
                repetitions=1,
            ),
        ),
        overrides.get(
            "pulse",
            pulse_ws(
                filter_type="RootRaisedCosine",
                span=8,
                sps=4,
                window=None,
                beta=0.25,
            ),
        ),
        overrides.get(
            "cir", cir_test_ws(re1=1.0, re2=0.5, delay2=2e-6, batch=1, steps=1)
        ),
        overrides.get(
            "chan",
            chan_ws(
                snr=None,
                symbol_rate=1e6,
                backends=(BACKEND_DAS,),
                device="cpu",
            ),
        ),
        overrides.get("recv", recv_ws(wavelet=None, norm="max", device="cpu")),
    )
    return states
