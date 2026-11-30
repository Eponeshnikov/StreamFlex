"""streamlit.testing coverage for OptiReceiver: matched filter, wavelet
denoising variants, peak detection parameters, normalization modes and RX
impairments — always through the full plugin chain over the DataManager."""

import importlib.util
import pathlib
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import numpy as np
import pytest
from testlib import (
    FULL_CHAIN,
    assert_clean,
    chan_ws,
    cir_test_ws,
    recv_ws,
    run_app,
    shared_data,
    small_chain_ws,
    to_complex,
)

# Test (Demo) channel puts ray 2 (gain 0.5) 8 samples after ray 1 (gain 1.0)
# at the channelizer's 4 MHz sample rate.
DELAY_SAMPLES = 8


def _load_receiver_plugin_module():
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "plugins"
        / ("OptiReceiver")
        / "plugin.py"
    )
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location("opti_receiver_plugin", path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    cast(SourceFileLoader, spec.loader).exec_module(module)
    return module


def test_display_cir_taps_drop_padding_sentinel():
    module = _load_receiver_plugin_module()
    tau = np.array([0.0, 2e-9, -1.0, np.nan])
    amp = np.array([1.0 + 0j, 0.5 + 0j, 0.0 + 0j, 1.0 + 0j])
    valid = np.array([True, True, False, False])

    clean_tau, clean_amp = module._filter_display_cir_taps(tau, amp, valid)

    np.testing.assert_allclose(clean_tau, [0.0, 2e-9])
    np.testing.assert_allclose(clean_amp, [1.0 + 0j, 0.5 + 0j])


def _run_receiver(recv_states=None, chan_states=None, cir_states=None):
    states = small_chain_ws(
        **({"recv": recv_states} if recv_states else {}),
        **({"chan": chan_states} if chan_states else {}),
        **({"cir": cir_states} if cir_states else {}),
    )
    at = run_app(FULL_CHAIN, states)
    assert_clean(at)
    return shared_data(at)


def _response_mag(entry):
    return np.abs(np.squeeze(to_complex(entry["results"]["response"]["data"])))


def _valid_peaks(entry):
    peaks = np.asarray(entry["results"]["peaks"]["data"]["re"]).ravel()
    return np.unique(peaks[peaks > 0])


def test_matched_filter_finds_both_rays():
    sd = _run_receiver()
    entry = sd["optimal_receiver"][0]
    response = _response_mag(entry)
    main_peak = int(np.argmax(response))
    # The second ray must produce a strong response exactly DELAY_SAMPLES
    # later. The reference is the whole pulse-shaped code waveform, so the
    # code's own aperiodic ACF at a 2-symbol lag rides on top of the 0.5×
    # echo — allow a generous amplitude window around 0.5.
    echo = response[main_peak + DELAY_SAMPLES]
    assert 0.3 * response[main_peak] < echo < 0.8 * response[main_peak]
    peaks = _valid_peaks(entry)
    assert main_peak in peaks
    assert main_peak + DELAY_SAMPLES in peaks


def test_output_contract():
    sd = _run_receiver()
    entry = sd["optimal_receiver"][0]
    results = entry["results"]
    for key in (
        "response",
        "peaks",
        "peaks_properties",
        "los_indices",
        "k_factors",
        "first_component_idx_true",
        "k_factors_true",
        "rss_db",
    ):
        assert key in results, key
    # Receiver RSS: one finite value per capture, same grid as the LoS verdict.
    rss = np.asarray(results["rss_db"])
    assert rss.shape == np.asarray(results["los_indices"]).shape
    assert np.isfinite(rss).all()
    params = entry["config_info"]["parameters"]
    assert tuple(params["output_peaks_shape"])[-1] == 64  # max_peaks default
    assert params["direct_taps"] is False
    assert params["reference_signal_len"] > 0


@pytest.mark.parametrize("wavelet", ["sym4", "db4", "coif2"])
def test_wavelet_families(wavelet):
    sd = _run_receiver(
        recv_ws(wavelet=wavelet, wavelet_threshold=0.05, wavelet_level=2)
    )
    entry = sd["optimal_receiver"][0]
    params = entry["config_info"]["parameters"]
    assert params["enable_wavelet_denoising"] is True
    assert params["wavelet"] == wavelet
    assert np.isfinite(_response_mag(entry)).all()


def test_wavelet_auto_threshold_and_level():
    sd = _run_receiver(
        recv_ws(wavelet="sym4", thresh_mode="Auto", level_mode="Auto")
    )
    entry = sd["optimal_receiver"][0]
    params = entry["config_info"]["parameters"]
    assert params["threshold"] == "auto"
    assert params["level"] == "auto"


def test_wavelet_disabled_records_flag():
    sd = _run_receiver(recv_ws(wavelet=None))
    params = sd["optimal_receiver"][0]["config_info"]["parameters"]
    assert params["enable_wavelet_denoising"] is False


def test_peak_height_threshold_prunes_peaks():
    low = _run_receiver(recv_ws(peak_height=0.05))["optimal_receiver"][0]
    high = _run_receiver(recv_ws(peak_height=0.9))["optimal_receiver"][0]
    assert low["config_info"]["parameters"]["height"] == 0.05
    assert high["config_info"]["parameters"]["height"] == 0.9
    assert len(_valid_peaks(high)) < len(_valid_peaks(low))


def test_max_peaks_bounds_output_shape():
    sd = _run_receiver(recv_ws(max_peaks=16))
    params = sd["optimal_receiver"][0]["config_info"]["parameters"]
    assert tuple(params["output_peaks_shape"])[-1] == 16


def test_rician_normalization_detects_los():
    sd = _run_receiver(recv_ws(norm="rician_aware", top_n=5))
    entry = sd["optimal_receiver"][0]
    params = entry["config_info"]["parameters"]
    assert params["normalization"] == "rician_aware"
    los = np.asarray(entry["results"]["los_indices"]).ravel()
    k = np.asarray(entry["results"]["k_factors"]).ravel()
    # Ray-power ratio is 1 : 0.25 → strongly LOS-dominant.
    assert los.size and los[0] >= 0
    assert k[0] > 1.0


def test_ground_truth_k_factor_from_cir():
    sd = _run_receiver()
    entry = sd["optimal_receiver"][0]
    k_true = np.asarray(entry["results"]["k_factors_true"]).ravel()
    # True K = |1.0|² / |0.5|² = 4.
    assert k_true[0] == pytest.approx(4.0, rel=1e-3)


def test_rx_impairments_recorded_and_finite():
    sd = _run_receiver(
        recv_ws(
            rx_impairments={
                "agc_target_rms": 0.5,
                "adc_full_scale": 1.0,
                "adc_bits": 10,
                "seed": 3,
            }
        )
    )
    entry = sd["optimal_receiver"][0]
    impairments = entry["config_info"]["parameters"]["rx_impairments"]
    assert impairments["adc_bits"] == 10
    assert impairments["agc_target_rms"] == pytest.approx(0.5)
    assert np.isfinite(_response_mag(entry)).all()


def test_free_running_sfo_moves_peaks_across_cir_snapshots():
    cir = cir_test_ws(batch=1, steps=3, fs=1000.0)
    free = _run_receiver(
        recv_ws(
            rx_impairments={
                "sampling_clock_offset_ppm": 1000.0,
                "timing_resync_interval_s": 0.0,
            }
        ),
        cir_states=cir,
    )["optimal_receiver"][0]
    per_capture = _run_receiver(
        recv_ws(
            rx_impairments={
                "sampling_clock_offset_ppm": 1000.0,
                "timing_resync_interval_s": -1.0,
            }
        ),
        cir_states=cir,
    )["optimal_receiver"][0]

    free_mag = _response_mag(free).reshape(3, -1)
    reset_mag = _response_mag(per_capture).reshape(3, -1)
    free_peaks = np.argmax(free_mag, axis=1)
    reset_peaks = np.argmax(reset_mag, axis=1)
    assert free_peaks[-1] - free_peaks[0] >= 7
    assert np.ptp(reset_peaks) == 0


def test_noisy_chain_still_detects_main_peak():
    sd = _run_receiver(chan_states=chan_ws(snr=20.0, noise_model="Fixed SNR"))
    clean_sd = _run_receiver()
    noisy_peak = int(np.argmax(_response_mag(sd["optimal_receiver"][0])))
    clean_peak = int(np.argmax(_response_mag(clean_sd["optimal_receiver"][0])))
    assert abs(noisy_peak - clean_peak) <= 1


def test_lineage_reaches_back_to_code_generator():
    sd = _run_receiver()
    info = sd["optimal_receiver"][0]["config_info"]
    sources = info["source_info"]
    keys = {s.get("plugin_key") for s in sources if isinstance(s, dict)}
    assert "pulse_shaping" in keys or "signal_channelizer" in keys


def test_without_channelizer_data_warns():
    at = run_app(["receiver"], recv_ws())
    assert not at.exception
    assert any("signal_channelizer" in str(w.value) for w in at.warning)
    assert not shared_data(at).get("optimal_receiver")


def test_parallel_path_matches_sequential():
    """`n_jobs > 1` takes the loky path: same payload, same ids, same peaks.

    The parallel branch collects outcomes in *completion* order (so the
    progress bar can advance as configs land) and only then appends them by
    config id — this pins that the stored results are still what the
    sequential path produces.
    """
    sequential = _run_receiver()["optimal_receiver"]
    parallel = _run_receiver(recv_states=recv_ws(n_jobs=2))[
        "optimal_receiver"
    ]

    assert len(parallel) == len(sequential)
    assert [e["config_info"]["id"] for e in parallel] == [
        e["config_info"]["id"] for e in sequential
    ]
    for par, seq in zip(parallel, sequential):
        np.testing.assert_allclose(
            _response_mag(par), _response_mag(seq), rtol=1e-6, atol=1e-9
        )
        np.testing.assert_array_equal(
            np.asarray(par["results"]["peaks"]["data"]["re"]),
            np.asarray(seq["results"]["peaks"]["data"]["re"]),
        )


def test_subsample_offsets_find_the_apex_between_samples():
    module = _load_receiver_plugin_module()
    n = np.arange(200, dtype=float)
    for true_delay in (100.0, 100.3, 100.5, 99.8):
        magnitude = np.abs(np.sinc(0.25 * (n - true_delay)))
        # A peak found one sample off the apex (Re/Im of a rotated pulse)
        # still climbs to the apex of |y|.
        for found in (int(np.floor(true_delay)), int(np.floor(true_delay)) + 1):
            offset = module._subsample_offsets(magnitude, np.array([found]))[0]
            assert abs(found + offset - true_delay) < 0.02
