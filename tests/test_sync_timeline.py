"""The experiment timeline the CFO/SFO models are read off, and the duplex
consistency of everything that rides on it.

``num_time_steps`` is the axis both TDL and ray tracing evolve along, and in
trajectory mode it *is* the walked points — so it is the clock every
time-dependent impairment uses. These tests pin the three ways that clock
used to be silently wrong: a duplex gap the consumers could not find, a
station seed shared by both ends of the link, and a timeline that collapses
to zero without saying so.
"""

import importlib.util
import sys
import tomllib
import unittest
from importlib.machinery import ModuleSpec, SourceFileLoader
from pathlib import Path
from typing import cast

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = cast(ModuleSpec, importlib.util.spec_from_file_location(name, ROOT / relative))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    cast(SourceFileLoader, spec.loader).exec_module(module)
    return module


rx_impairments = _load(
    "sync_timeline_rx_impairments", "plugins/OptiReceiver/impairments.py"
)
channel_physics = _load(
    "sync_timeline_channel_physics",
    "plugins/SignalChannelizer/channel_physics.py",
)


def _duplex_side_gap_s(metadata):
    """The helper both consumers define, re-implemented for a plain import.

    Importing either plugin pulls Streamlit and Sionna, which this file has
    no use for; the contract under test is the key lookup order, and
    ``test_both_plugins_agree_on_the_side_gap_helper`` checks the real
    implementations still match this one.
    """
    metadata = metadata or {}
    for key in ("side_time_offset_s", "duplex_interval_s"):
        value = metadata.get(key)
        if value:
            return float(value)
    return 0.0


class DuplexSideGapTest(unittest.TestCase):
    def test_ray_traced_runs_expose_their_gap_under_the_other_name(self):
        # TDL writes side_time_offset_s; ray tracing and the measured scans
        # write duplex_interval_s for the same quantity. Reading only the
        # first name gave every ray-traced duplex run a gap of zero.
        self.assertEqual(
            _duplex_side_gap_s({"side_time_offset_s": 0.004}), 0.004
        )
        self.assertEqual(
            _duplex_side_gap_s({"duplex_interval_s": 0.010}), 0.010
        )
        self.assertEqual(
            _duplex_side_gap_s(
                {"side_time_offset_s": 0.004, "duplex_interval_s": 0.010}
            ),
            0.004,
        )
        self.assertEqual(_duplex_side_gap_s({"duplex_interval_s": 0.0}), 0.0)
        self.assertEqual(_duplex_side_gap_s(None), 0.0)

    def test_both_plugins_agree_on_the_side_gap_helper(self):
        cases = [
            {"side_time_offset_s": 0.004},
            {"duplex_interval_s": 0.010},
            {"side_time_offset_s": 0.0, "duplex_interval_s": 0.010},
            {},
        ]
        for relative in (
            "plugins/SignalChannelizer",
            "plugins/OptiReceiver",
        ):
            # The helper may live in any module of the plugin's folder.
            source = "".join(
                path.read_text() for path in sorted((ROOT / relative).glob("*.py"))
            )
            self.assertIn(
                'for key in ("side_time_offset_s", "duplex_interval_s"):',
                source,
                f"{relative} no longer falls back to duplex_interval_s",
            )
        for case in cases:
            self.assertIsInstance(_duplex_side_gap_s(case), float)


class StationSeedTest(unittest.TestCase):
    """Both ends of a duplex link must not draw the same noise."""

    def _timing_error(self, seed):
        signal = np.zeros((4, 256), dtype=complex)
        signal[:, 100] = 1.0
        _, meta = rx_impairments.apply_rx_impairments(
            signal,
            sample_rate_hz=8e8,
            capture_time_s=np.arange(4) * 0.02,
            timing_resync_interval_s=0.01,
            timing_resync_residual_std_s=2e-8,
            jitter_std_seconds=2e-12,
            seed=seed,
        )
        return (
            meta["timing_error_at_capture_samples_min"],
            meta["timing_error_at_capture_samples_max"],
        )

    def test_one_seed_makes_the_two_sides_bit_identical(self):
        # The regression this guards: with both stations on the preset's own
        # seed the post-resync timing residual — the term that is supposed to
        # decorrelate the ends — was the same draw on both, so it cancelled
        # exactly in tau_A - tau_B.
        self.assertEqual(self._timing_error(0), self._timing_error(0))

    def test_offset_seeds_draw_independently(self):
        forward = self._timing_error(0)
        reverse = self._timing_error(1000)
        self.assertNotAlmostEqual(forward[0], reverse[0], places=6)
        self.assertNotAlmostEqual(forward[1], reverse[1], places=6)

    def test_the_registries_hand_the_two_stations_different_seeds(self):
        presets = _load(
            "sync_timeline_rx_presets",
            "plugins/OptiReceiver/hardware_presets.py",
        )
        self.assertGreater(presets.STATION_SEED_OFFSET, 0)
        source = (ROOT / "plugins/Pulse-Shaping/plugin.py").read_text()
        self.assertIn('0 if station_key == "base" else 1000', source)


class SamplingClockOffsetTest(unittest.TestCase):
    def test_the_burst_is_stretched_and_not_only_shifted(self):
        # SFO is a clock *ratio*, so the whole capture is resampled: two
        # events inside one burst move apart, they do not slide together.
        length = 4096
        signal = np.zeros((1, length), dtype=complex)
        signal[0, 100] = 1.0
        signal[0, length - 100] = 1.0
        ppm = 1000.0
        out, _ = rx_impairments.apply_rx_impairments(
            signal,
            sample_rate_hz=8e8,
            sampling_clock_offset_ppm=ppm,
            capture_time_s=0.0,
        )
        magnitude = np.abs(out[0])
        early = int(np.argmax(magnitude[: length // 2]))
        late = int(np.argmax(magnitude[length // 2 :])) + length // 2
        span_in = (length - 100) - 100
        # The peaks land on the integer sample grid, so a 3.9-sample stretch
        # is only resolvable to within half a sample — but it is a stretch:
        # the two events move apart, they do not slide together.
        self.assertAlmostEqual(
            float(late - early), span_in * (1.0 + ppm * 1e-6), delta=0.5
        )
        self.assertEqual(early, 100)

    def test_a_faster_adc_makes_the_signal_arrive_early(self):
        signal = np.zeros((1, 1024), dtype=complex)
        signal[0, 500] = 1.0
        out, meta = rx_impairments.apply_rx_impairments(
            signal,
            sample_rate_hz=8e8,
            sampling_clock_offset_ppm=100.0,
            timing_resync_interval_s=0.0,
            capture_time_s=1.0,
        )
        # 100 ppm free-running for 1 s is 100 us of accumulated error, far
        # more than the burst, so the pulse is resampled out of the window.
        self.assertLess(meta["timing_error_at_capture_samples_max"], 0)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)


class LnaCompressionTest(unittest.TestCase):
    def test_compression_acts_on_the_envelope_not_on_i_and_q(self):
        # Rail-by-rail tanh gave a constant-envelope input 8% of purely
        # phase-dependent AM, which no receiver does and which the TX side
        # (Rapp on |x|) never did.
        phases = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        signal = np.exp(1j * phases)[None, :]
        out, _ = rx_impairments.apply_rx_impairments(
            signal, lna_saturation_amplitude=1.3
        )
        magnitudes = np.abs(out[0])
        self.assertAlmostEqual(
            float(magnitudes.max() - magnitudes.min()), 0.0, places=12
        )
        self.assertLess(float(magnitudes[0]), 1.0)
        np.testing.assert_allclose(
            np.angle(out[0]), np.angle(signal[0]), atol=1e-12
        )


class SyncPresetCoherenceTest(unittest.TestCase):
    """CFO and SFO are one clock error expressed twice."""

    def test_every_preset_quotes_a_cfo_coherent_with_its_ppm(self):
        registry = tomllib.load(
            (ROOT / "plugins/SignalChannelizer/hardware_presets.toml").open(
                "rb"
            )
        )
        carrier = float(registry["reference_carrier_hz"])
        self.assertGreater(carrier, 0.0)
        for preset in registry["sync_presets"]:
            expected = (
                float(preset["sampling_clock_offset_ppm"]) * 1e-6 * carrier
            )
            self.assertAlmostEqual(
                float(preset["cfo_hz"]),
                expected,
                places=6,
                msg=(
                    f"{preset['name']}: cfo_hz and "
                    "sampling_clock_offset_ppm describe different clocks"
                ),
            )

    def test_rx_devices_carry_no_clock_offset_of_their_own(self):
        registry = tomllib.load(
            (ROOT / "plugins/OptiReceiver/hardware_presets.toml").open("rb")
        )
        for preset in registry["rx_presets"]:
            self.assertEqual(
                float(
                    preset["rx_impairments"]["sampling_clock_offset_ppm"]
                ),
                0.0,
                msg=(
                    f"{preset['name']}: SFO is a link property and belongs "
                    "to the sync registry, not to one device"
                ),
            )


class CaptureTimelineTest(unittest.TestCase):
    """CFO/SFO have to accumulate along num_time_steps, and say so."""

    def test_cfo_drift_integrates_over_the_time_step_axis(self):
        steps, dt, drift = 21, 1e-3, 100.0
        signal = np.ones((1, 1, 1, 1, 1, steps, 64), dtype=complex)
        times = (np.arange(steps) * dt).reshape(1, 1, 1, 1, steps)
        out = channel_physics.apply_cfo(
            signal, 8e8, 0.0, drift_hz_per_s=drift, capture_time_s=times
        )
        start_phase = np.unwrap(np.angle(out[0, 0, 0, 0, 0, :, 0]))
        expected = 2 * np.pi * 0.5 * drift * (np.arange(steps) * dt) ** 2
        np.testing.assert_allclose(start_phase, expected, atol=1e-9)

    def test_a_flat_timeline_freezes_every_snapshot_at_the_same_offset(self):
        # This is what a CIR with no dt and no sampling_frequency produces,
        # and why the resolved timeline is reported rather than assumed.
        steps = 8
        signal = np.ones((1, 1, 1, 1, 1, steps, 64), dtype=complex)
        out = channel_physics.apply_cfo(
            signal, 8e8, 10.0, drift_hz_per_s=100.0, capture_time_s=0.0
        )
        first = out[0, 0, 0, 0, 0, 0, :]
        for step in range(1, steps):
            np.testing.assert_allclose(out[0, 0, 0, 0, 0, step, :], first)

    def test_the_reverse_side_is_sounded_one_gap_later(self):
        steps, dt, gap = 4, 1e-3, 4e-4
        signal = np.ones((1, 1, 1, 1, 1, steps, 32), dtype=complex)
        times = (np.arange(steps) * dt).reshape(1, 1, 1, 1, steps)
        forward = channel_physics.apply_cfo(
            signal, 8e8, 1000.0, 1, capture_time_s=times
        )
        reverse = channel_physics.apply_cfo(
            signal, 8e8, 1000.0, -1, capture_time_s=times + gap
        )
        # Opposite signs and a gap: the product of the two sides carries
        # exactly the phase the gap is worth, on every time step.
        residual = np.angle(
            forward[0, 0, 0, 0, 0, :, 0] * reverse[0, 0, 0, 0, 0, :, 0]
        )
        np.testing.assert_allclose(
            residual, np.full(steps, -2 * np.pi * 1000.0 * gap), atol=1e-9
        )


if __name__ == "__main__":
    unittest.main()


class BandLimitedResamplingTest(unittest.TestCase):
    """The clock offset reads the waveform between samples band-limited.

    Linear interpolation made the receiver's output depend on its clock
    phase: at a half-sample offset it halved the noise power and flattened
    the matched-filter peak, a different amount at each end of a duplex
    link, which rounded the same component to different samples.
    """

    def test_half_sample_shift_keeps_noise_power(self):
        rng = np.random.default_rng(0)
        noise = (rng.normal(size=(64, 2048)) + 1j * rng.normal(size=(64, 2048))) / np.sqrt(2)
        at = np.arange(2048, dtype=float)[None, :] + 0.5
        out = rx_impairments._resample_bandlimited(noise, np.broadcast_to(at, noise.shape))
        self.assertAlmostEqual(float(np.mean(np.abs(out[:, 64:-64]) ** 2)), 1.0, delta=0.03)

    def test_fractional_delay_matches_the_band_limited_waveform(self):
        n = np.arange(1024, dtype=float)

        def pulse(t):
            return np.sinc(0.5 * (t - 512.0))

        for shift in (0.25, 0.5, -3.7):
            at = n + shift
            out = rx_impairments._resample_bandlimited(pulse(n)[None], at[None])[0]
            core = slice(300, 724)
            np.testing.assert_allclose(out[core].real, pulse(at)[core], atol=2e-4)
