"""The per-ray SNR the offline pipeline reports must be the real one.

`pages/private_peaks_processing.calculate_snr_per_path_correct` divides a
path's energy by the noise energy, and takes both from what SignalChannelizer
stored. Until 2026-08-26 it used `pulse_shaping.energy` for the transmitted
side, which misses everything the plugin does to the waveform after the pulse
shaper hands it over: `apply_tx_impairments`, and — on a duplex run with
per-side transmit powers — the renormalisation to unit RMS plus the
`sqrt(10^((P_dBm-30)/10))` folded into the CIR coefficients instead. On the
44 dBm trajectory runs that was a flat 20.09 dB missing from every value.

These tests pin the whole chain end to end: the plugin's own per-measurement
SNR, the offline per-ray SNRs, and the fact that the latter add back up to the
former.
"""

import importlib.util
import sys
import tempfile
import unittest
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import numpy as np
from numpy.typing import NDArray

_spec = cast(ModuleSpec, importlib.util.spec_from_file_location(
    "signal_channelizer_plugin", "plugins/SignalChannelizer/plugin.py"
))
sc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = sc
cast(SourceFileLoader, _spec.loader).exec_module(sc)

from pages.peaks_processing.snr import (
    calculate_snr_per_component_np,
    calculate_snr_per_path_correct,
)

FORWARD_DBM = 44.0
REVERSE_DBM = 20.0
LENGTH = 64
GAINS = (0.5, 0.25)
# Far enough apart that the two rays do not overlap in the 64-sample burst, so
# the received energy is exactly the sum of the per-path energies.
SECOND_DELAY_S = 128e-6
SAMPLE_RATE_HZ = 4e6  # symbol_rate 1e6 x samples_per_symbol 4


def _channelize(
    *,
    noise_model,
    snr=None,
    gains=GAINS,
    power_scaling=True,
    rx_gain_db=0.0,
    cfo_hz=0.0,
    use_memmap=False,
    output_folder=None,
):
    """Run one duplex config and return its output entry plus the stored CIR."""
    batch, num_rx, rx_ant, num_tx, tx_ant = 2, 1, 1, 1, 1
    paths, num_time = len(gains), 1
    shape = (batch, num_rx, rx_ant, num_tx, tx_ant, paths, num_time)
    coeffs = cast(NDArray[np.complex128], np.zeros(shape, dtype=complex))
    delays = np.zeros(shape)
    for p, gain in enumerate(gains):
        coeffs[..., p, :] = gain
        delays[..., p, :] = 0.0 if p == 0 else SECOND_DELAY_S
    signal = cast(NDArray[np.complex128], np.ones(LENGTH, dtype=complex))

    duplex_metadata = {
        "side_order": ["forward_ab_t0", "reverse_ba_t_plus_dt"],
        "base_batch_size": 1,
    }
    if power_scaling:
        duplex_metadata["side_tx_power_dbm"] = [[FORWARD_DBM], [REVERSE_DBM]]
    stored_a = {
        "re": np.swapaxes(coeffs.real, -1, -2),
        "im": np.swapaxes(coeffs.imag, -1, -2),
    }
    payload = {
        "ps_item": {
            "config_info": {
                "parameters": {"samples_per_symbol": 4},
                "source_info": {"parameters": {"bits_length": LENGTH}},
            },
            "results": {"re": signal.real, "im": signal.imag},
        },
        "cir_item": {
            "config_info": {"id": 0, "parameters": {}},
            "results": {
                "a": stored_a,
                "tau": delays,
                "duplex_metadata": duplex_metadata,
            },
        },
        "symbol_rate": 1e6,
        "snr": snr,
        "noise_model": noise_model,
        "noise_bandwidth_hz": 1e6,
        "bob_noise_figure_db": 3.0,
        "alice_noise_figure_db": 3.0,
        "bob_rx_gain_db": rx_gain_db,
        "alice_rx_gain_db": rx_gain_db,
        "config_id": 0,
        "save_results_file": bool(output_folder),
        "enable_cache": False,
        "reset_cache": False,
        "use_memmap": use_memmap,
        "output_folder": str(output_folder or "/tmp"),
        "cfo_hz": cfo_hz,
        "batch_size": 4,
        "time_step_size": num_time,
        "device": "cpu",
        "channel_backend": "delay_and_sum",
    }
    out = sc._channelize_one_config(payload, show_progress=False)
    return out, stored_a


def _offline_per_ray_snr(out, stored_a):
    """What the peaks pipeline computes, from the stored payload alone."""
    results = out["results"]
    return np.asarray(
        calculate_snr_per_path_correct(
            results["input_signal_energy"],
            stored_a["re"],
            stored_a["im"],
            results["noise_energy"],
            out["config_info"]["parameters"]["snr"],
        )
    )


def _sum_db(snr_db, axis=-1):
    return 10.0 * np.log10(np.sum(10.0 ** (np.asarray(snr_db) / 10.0), axis))


class InputSignalEnergyTest(unittest.TestCase):
    def test_reference_energy_carries_the_transmit_power(self):
        out, _ = _channelize(noise_model="Thermal Noise + Noise Figure")
        reference = np.asarray(out["results"]["input_signal_energy"])
        # The waveform is renormalised to unit RMS, so its energy is its
        # sample count; the transmit power then rides on the coefficients.
        for side, dbm in ((0, FORWARD_DBM), (1, REVERSE_DBM)):
            np.testing.assert_allclose(
                reference[side],
                LENGTH * 10.0 ** ((dbm - 30.0) / 10.0),
                rtol=1e-9,
            )

    def test_reference_energy_without_power_scaling_is_the_waveform(self):
        out, _ = _channelize(
            noise_model="Thermal Noise + Noise Figure", power_scaling=False
        )
        reference = np.asarray(out["results"]["input_signal_energy"])
        np.testing.assert_allclose(reference, float(LENGTH), rtol=1e-9)

    def test_reference_energy_reconstructs_the_received_energy(self):
        """|a|^2 * reference, summed over resolvable paths, is the output."""
        out, _ = _channelize(noise_model="Disabled")
        reference = np.asarray(out["results"]["input_signal_energy"])
        expected = sum(g**2 for g in GAINS) * reference

        stored = out["results"]["signal"]
        data = stored.get("data", stored)
        y = np.asarray(data["re"]) + 1j * np.asarray(data["im"])
        np.testing.assert_allclose(
            np.sum(np.abs(y) ** 2, axis=-1), expected, rtol=1e-5
        )


class PerRaySnrTest(unittest.TestCase):
    def test_offline_per_ray_snr_matches_the_plugin_under_thermal_noise(self):
        out, stored_a = _channelize(noise_model="Thermal Noise + Noise Figure")
        per_ray = _offline_per_ray_snr(out, stored_a)
        plugin = np.asarray(out["results"]["snr_db_per_measurement"])
        # Resolvable paths, so the ray SNRs add up to the measurement's.
        np.testing.assert_allclose(_sum_db(per_ray), plugin, atol=1e-6)

        # And the split between them follows the path powers.
        strongest = per_ray[..., 0] - per_ray[..., 1]
        np.testing.assert_allclose(
            strongest,
            10.0 * np.log10(GAINS[0] ** 2 / GAINS[1] ** 2),
            atol=1e-9,
        )

    def test_offline_per_ray_snr_is_invariant_to_receiver_gain(self):
        """Both sides of the ratio must sit on the same side of the amplifier.

        `thermal_noise_variance` folds `rx_gain_db` into the noise figure and
        `add_noise` scales the waveform, so the reported reference energy has
        to carry the gain too — otherwise every offline per-ray SNR comes out
        low by exactly the gain.
        """
        out, stored_a = _channelize(noise_model="Thermal Noise + Noise Figure")
        amplified, amplified_a = _channelize(
            noise_model="Thermal Noise + Noise Figure", rx_gain_db=20.0
        )
        self.assertGreater(
            amplified["config_info"]["parameters"][
                "noise_variance_complex_baseband"
            ],
            out["config_info"]["parameters"][
                "noise_variance_complex_baseband"
            ],
        )
        np.testing.assert_allclose(
            _offline_per_ray_snr(amplified, amplified_a),
            _offline_per_ray_snr(out, stored_a),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            np.asarray(amplified["results"]["snr_db_per_measurement"]),
            np.asarray(out["results"]["snr_db_per_measurement"]),
            atol=1e-9,
        )

    def test_the_two_duplex_sides_differ_by_their_transmit_powers(self):
        out, stored_a = _channelize(noise_model="Thermal Noise + Noise Figure")
        per_ray = _offline_per_ray_snr(out, stored_a)
        forward, reverse = per_ray[0].ravel(), per_ray[1].ravel()
        np.testing.assert_allclose(
            forward - reverse,
            FORWARD_DBM - REVERSE_DBM,
            atol=1e-9,
        )

    def test_offline_per_ray_snr_matches_the_plugin_under_fixed_snr(self):
        configured = 12.0
        out, stored_a = _channelize(
            noise_model="Fixed SNR", snr=configured, gains=(0.5,)
        )
        per_ray = _offline_per_ray_snr(out, stored_a)
        plugin = np.asarray(out["results"]["snr_db_per_measurement"])
        np.testing.assert_allclose(plugin, configured)
        # One ray, so it carries the whole measurement's SNR. The realised
        # AWGN energy wanders around its target on a 64-sample burst.
        np.testing.assert_allclose(per_ray[..., 0], configured, atol=1.5)

    def test_pulse_shaping_energy_would_understate_a_power_scaled_run(self):
        """The regression itself, stated as the size of the error.

        `pulse_shaping.energy` is the energy of the waveform *before* the
        unit-RMS renormalisation, and knows nothing of the transmit power.
        """
        out, stored_a = _channelize(noise_model="Thermal Noise + Noise Figure")
        results = out["results"]
        correct = _offline_per_ray_snr(out, stored_a)
        pulse_shaping_energy = float(LENGTH)  # |signal| == 1 for LENGTH taps
        stale = np.asarray(
            calculate_snr_per_path_correct(
                pulse_shaping_energy,
                stored_a["re"],
                stored_a["im"],
                results["noise_energy"],
            )
        )
        np.testing.assert_allclose(
            (correct - stale)[0].ravel(), FORWARD_DBM - 30.0, atol=1e-9
        )


def _load_saved_signal(out):
    """Read back what the plugin actually handed to OptiReceiver."""
    params = out["config_info"]["parameters"]
    shape = tuple(int(v) for v in params["output_signal_shape"])
    dtype = np.dtype(params["signal_dtype"])
    data = out["results"]["signal"]["data"]
    real = np.memmap(data["re"], dtype=dtype, mode="r", shape=shape)
    imag = np.memmap(data["im"], dtype=dtype, mode="r", shape=shape)
    return np.asarray(real, dtype=np.float64) + 1j * np.asarray(
        imag, dtype=np.float64
    )


def _quiet_gap(saved):
    """The stretch between the two rays, where only noise can live.

    Ray 0 starts at sample 0 and ray 1 at `SECOND_DELAY_S`, both `LENGTH`
    samples long, so everything in between is signal-free by construction.
    """
    second = round(SECOND_DELAY_S * SAMPLE_RATE_HZ)
    return saved[..., LENGTH:second]


class MemmapOutputTest(unittest.TestCase):
    """What gets saved must be what the reported SNR describes.

    The thermal noise and the CFO are applied *outside* the channel block, to
    the array it returns. The memmap save path used to copy the block's own
    file instead, so a memmap run — which is every trajectory-sized run —
    shipped a noiseless, CFO-free signal downstream while its metadata
    advertised the noise. Peaks then resolved perfectly at a reported SNR of
    -169 dB.
    """

    def test_saved_memmap_carries_the_thermal_noise(self):
        with tempfile.TemporaryDirectory() as folder:
            out, _ = _channelize(
                noise_model="Thermal Noise + Noise Figure",
                use_memmap=True,
                output_folder=folder,
            )
            gap = _quiet_gap(_load_saved_signal(out))
        variance = out["config_info"]["parameters"][
            "noise_variance_complex_baseband"
        ]
        self.assertGreater(gap.size, 100)
        self.assertAlmostEqual(
            float(np.mean(np.abs(gap) ** 2)) / variance, 1.0, delta=0.2
        )

    def test_the_quiet_gap_is_silent_without_a_noise_model(self):
        """Proves the check above can fail — it is not measuring the signal."""
        with tempfile.TemporaryDirectory() as folder:
            out, _ = _channelize(
                noise_model="Disabled",
                use_memmap=True,
                output_folder=folder,
            )
            gap = _quiet_gap(_load_saved_signal(out))
        self.assertEqual(float(np.abs(gap).max()), 0.0)

    def test_saved_memmap_carries_the_cfo(self):
        with tempfile.TemporaryDirectory() as folder:
            without, _ = _channelize(
                noise_model="Disabled",
                use_memmap=True,
                output_folder=f"{folder}/a",
            )
            spun, _ = _channelize(
                noise_model="Disabled",
                cfo_hz=1e5,
                use_memmap=True,
                output_folder=f"{folder}/b",
            )
            plain = _load_saved_signal(without)
            rotated = _load_saved_signal(spun)
        # A CFO is a phase ramp: same magnitudes, different samples.
        np.testing.assert_allclose(
            np.abs(rotated), np.abs(plain), rtol=1e-5, atol=1e-12
        )
        self.assertGreater(float(np.abs(rotated - plain).max()), 0.0)


class ProportionalSnrTest(unittest.TestCase):
    """The legacy proportional split, normalised per measurement.

    It used to divide each ray's power by the total over the *whole* config,
    so a run's rays shared one measurement's worth of SNR between them: with
    900 trajectory points every value came out ~30 dB low, and a weak point
    was starved by whichever point happened to be strongest.
    """

    def setUp(self):
        # [B, Rx, RxA, Tx, TxA, TS, paths] — two measurements along TS, two
        # rays each; the second measurement is 10x weaker overall.
        amplitudes = np.array([[1.0, 0.5], [0.1, 0.05]], dtype=float).reshape(
            1, 1, 1, 1, 1, 2, 2
        )
        self.amps_re = amplitudes
        self.amps_im = np.zeros_like(amplitudes)
        self.meas_shape = amplitudes.shape[:-1]

    def _split(self, snr_db):
        return np.asarray(
            calculate_snr_per_component_np(snr_db, self.amps_re, self.amps_im)
        )

    def test_each_measurement_gets_the_whole_snr(self):
        split = self._split(20.0)
        np.testing.assert_allclose(_sum_db(split), 20.0, atol=1e-9)

    def test_a_weak_measurement_is_not_starved_by_a_strong_one(self):
        split = self._split(20.0)
        # Both measurements split the same budget the same way, however far
        # apart their absolute path powers are.
        np.testing.assert_allclose(split[..., 0, :], split[..., 1, :])

    def test_it_accepts_a_per_measurement_snr(self):
        per_measurement = np.full(self.meas_shape, 20.0)
        per_measurement[..., 1] = 5.0
        split = self._split(per_measurement)
        np.testing.assert_allclose(
            _sum_db(split).ravel(), [20.0, 5.0], atol=1e-9
        )

    def test_a_measurement_with_no_power_is_minus_inf(self):
        self.amps_re = np.zeros_like(self.amps_re)
        split = self._split(20.0)
        self.assertTrue(np.all(np.isneginf(split)))


if __name__ == "__main__":
    unittest.main()
