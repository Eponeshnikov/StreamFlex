"""Very high configured SNR must still yield a usable per-ray SNR.

At SNR = 1000 dB the AWGN standard deviation underflows the float32 working
precision, so the noise actually added is bit-exactly zero and so is its
measured energy. The peaks pipeline reads a zero noise energy as "no noise",
collapses every per-ray SNR to -inf, and the worker drops non-finite values —
which emptied the dataset's ``snr`` column and silenced the visualizer's
"SNR: … dB" annotations.
"""

import importlib.util
import sys
import unittest
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import numpy as np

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

# Ray-tracing-scale path gains: |a|^2 * E_in is already ~1e-13, so dividing by
# 10^100 lands far below the float32 subnormal floor.
GAINS = np.array([1e-8, 4e-9, 1e-9], dtype=np.complex64)
# The test waveform is normalized to unit energy, so |a|^2 * INPUT_ENERGY is
# the true per-path energy. The strongest ray then sits at the configured SNR
# minus its share of the total path power.
INPUT_ENERGY = 1.0
STRONGEST_RAY_OFFSET_DB = float(
    10.0 * np.log10(np.abs(GAINS[0]) ** 2 / np.sum(np.abs(GAINS) ** 2))
)


def _run_block(snr_db):
    """Channelize a one-measurement, three-path CIR and return noise energy."""
    p, ts, length = len(GAINS), 1, 32
    rng = np.random.default_rng(0)
    sig = (
        rng.standard_normal(length) + 1j * rng.standard_normal(length)
    ).astype(np.complex64)
    sig /= np.sqrt(np.sum(np.abs(sig) ** 2))
    delays = np.zeros((1, 1, 1, 1, 1, p), dtype=np.float32)
    delays[0, 0, 0, 0, 0] = [0.0, 2e-9, 5e-9]
    coeffs = np.zeros((1, 1, 1, 1, 1, p, ts), dtype=np.complex64)
    coeffs[0, 0, 0, 0, 0, :, 0] = GAINS

    block = sc.DelayAndSumBlock(
        precision="single",
        device="cpu",
        show_progress=False,
        chunk_mode="manual",
        use_memmap=False,
    )
    try:
        _out, _files, noise_energy = block(
            sig, delays, coeffs, 1.25e-9, length + 8, snr_db, 2047
        )
    finally:
        block.__del__()
    return np.asarray(noise_energy)


def _amplitudes():
    re = np.real(GAINS).reshape(1, 1, 1, 1, 1, 1, len(GAINS))
    return re, np.imag(GAINS).reshape(re.shape)


class HighSnrNoiseEnergyTest(unittest.TestCase):
    def test_channelizer_reports_positive_float64_noise_energy(self):
        for snr_db in (20.0, 1000.0):
            with self.subTest(snr_db=snr_db):
                noise_energy = _run_block(snr_db)
                self.assertEqual(noise_energy.dtype, np.float64)
                self.assertTrue(
                    np.all(noise_energy > 0.0),
                    f"noise energy collapsed to zero at {snr_db} dB",
                )

    def test_per_ray_snr_stays_finite_at_1000_db(self):
        noise_energy = _run_block(1000.0)
        amps_re, amps_im = _amplitudes()
        snr = np.asarray(
            calculate_snr_per_path_correct(
                INPUT_ENERGY, amps_re, amps_im, noise_energy
            )
        )
        self.assertTrue(np.all(np.isfinite(snr)))
        # Loose tolerance: the block references the *measured* post-channel
        # energy, which carries inter-path cross terms the closed form omits.
        self.assertAlmostEqual(
            float(snr.max()), 1000.0 + STRONGEST_RAY_OFFSET_DB, delta=1.0
        )
        self.assertTrue(np.all(np.diff(snr.ravel()) < 0))

    def test_zero_noise_energy_is_reconstructed_from_configured_snr(self):
        """Datasets produced before the float64 fix still process."""
        amps_re, amps_im = _amplitudes()
        stored_zero = np.zeros(amps_re.shape[:-1], dtype=np.float64)

        without = np.asarray(
            calculate_snr_per_path_correct(
                INPUT_ENERGY, amps_re, amps_im, stored_zero
            )
        )
        self.assertFalse(np.any(np.isfinite(without)))

        with_snr = np.asarray(
            calculate_snr_per_path_correct(
                INPUT_ENERGY, amps_re, amps_im, stored_zero, 1000.0
            )
        )
        self.assertTrue(np.all(np.isfinite(with_snr)))
        self.assertAlmostEqual(
            float(with_snr.max()), 1000.0 + STRONGEST_RAY_OFFSET_DB, delta=0.1
        )

    def test_measured_noise_energy_is_not_overridden(self):
        """The fallback only fills entries that underflowed to zero."""
        amps_re, amps_im = _amplitudes()
        measured = np.full(amps_re.shape[:-1], 1e-3, dtype=np.float64)
        baseline = np.asarray(
            calculate_snr_per_path_correct(
                INPUT_ENERGY, amps_re, amps_im, measured
            )
        )
        with_snr = np.asarray(
            calculate_snr_per_path_correct(
                INPUT_ENERGY, amps_re, amps_im, measured, 1000.0
            )
        )
        np.testing.assert_array_equal(baseline, with_snr)

    def test_proportional_snr_does_not_overflow_float32(self):
        amps_re, amps_im = _amplitudes()
        snr = np.asarray(
            calculate_snr_per_component_np(1000.0, amps_re, amps_im)
        )
        self.assertTrue(np.all(np.isfinite(snr)))
        self.assertAlmostEqual(
            float(snr.max()), 1000.0 + STRONGEST_RAY_OFFSET_DB, delta=0.1
        )


if __name__ == "__main__":
    unittest.main()
