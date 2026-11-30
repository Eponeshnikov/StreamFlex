
import importlib.util
import sys
import unittest
from importlib.machinery import ModuleSpec, SourceFileLoader
from typing import cast

import numpy as np

_spec = cast(ModuleSpec, importlib.util.spec_from_file_location(
    "cir_generator_channel_physics", "plugins/CIR-Generator/channel_physics.py"
))
physics = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = physics
cast(SourceFileLoader, _spec.loader).exec_module(physics)
automatic_device_batch_sizes = physics.automatic_device_batch_sizes
duplex_grid_time = physics.duplex_grid_time
interpolate_trajectory = physics.interpolate_trajectory
random_velocity_vectors = physics.random_velocity_vectors
resolve_duplex_timing = physics.resolve_duplex_timing
scale_waveform_to_power = physics.scale_waveform_to_power
split_tdl_duplex_windows = physics.split_tdl_duplex_windows
thermal_noise_variance = physics.thermal_noise_variance
from utils import duplex_batch_labels


class ChannelPhysicsTest(unittest.TestCase):
    def test_automatic_batches_account_for_physical_tx_elements(self):
        self.assertEqual(
            automatic_device_batch_sizes(
                num_tx=20,
                num_rx=100,
                max_num_paths_per_src=1_000_000,
                tx_antennas=4,
                synthetic_array=False,
                target_capacity_per_rx=10_000,
                max_buffer_entries=8_000_000,
                safety_factor=2,
            ),
            (2, 50),
        )

    def test_trajectory_interpolation_and_knot_tangent(self):
        state = interpolate_trajectory(
            [[0, 0, 0], [1, 0, 0], [1, 2, 0]], [0, 1, 3], 1
        )
        np.testing.assert_allclose(state.position, [1, 0, 0])
        np.testing.assert_allclose(state.velocity, [1 / 3, 2 / 3, 0])
        with self.assertRaises(ValueError):
            interpolate_trajectory([[0, 0, 0], [1, 0, 0]], [0, 1], 2)

    def test_random_velocity_is_reproducible_and_has_requested_speed(self):
        a = random_velocity_vectors(8, 2, 2, seed=7)
        b = random_velocity_vectors(8, 2, 2, seed=7)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(np.linalg.norm(a[:, :2], axis=1), 2)

    def test_power_noise_and_duplex_conventions(self):
        y = scale_waveform_to_power(np.ones(16, complex), 0)
        self.assertAlmostEqual(float(np.mean(np.abs(y) ** 2)), 1e-3)
        self.assertAlmostEqual(
            thermal_noise_variance(290, 1e6, 0), 1.380649e-23 * 290e6
        )
        index, actual, error = duplex_grid_time(0.26, 10)
        self.assertEqual(index, 3)
        self.assertAlmostEqual(actual, 0.3)
        self.assertAlmostEqual(error, 0.04)

    def test_duplex_timing_windows_time_division(self):
        # N = 1 with Δt > 0: two-point grid at fs = 1/Δt, reverse at index 1.
        single = resolve_duplex_timing("Time Division Duplex", 1, None, 0.002)
        self.assertEqual(single.output_time_steps, 1)
        self.assertEqual(single.internal_time_steps, 2)
        self.assertEqual(single.internal_sampling_frequency, 500.0)
        self.assertEqual(single.reverse_window_start, 1)
        # Δt = 0 degenerates to reciprocal-at-same-time: one shared instant.
        same_time = resolve_duplex_timing("Time Division Duplex", 1, None, 0.0)
        self.assertEqual(same_time.internal_time_steps, 1)
        self.assertEqual(same_time.reverse_window_start, 0)
        # N > 1: both directions are N-step series; Δt rounds onto the grid.
        series = resolve_duplex_timing("Time Division Duplex", 14, 1e3, 0.0026)
        self.assertEqual(series.output_time_steps, 14)
        self.assertEqual(series.reverse_window_start, 3)
        self.assertEqual(series.internal_time_steps, 17)
        self.assertAlmostEqual(series.actual_interval_s, 0.003)
        self.assertAlmostEqual(series.interval_error_s, 0.0004)
        with self.assertRaises(ValueError):
            resolve_duplex_timing("Time Division Duplex", 14, None, 0.001)
        with self.assertRaises(ValueError):
            resolve_duplex_timing("Time Division Duplex", 1, None, -0.001)
        with self.assertRaises(ValueError):
            resolve_duplex_timing("Disabled", 2, 0, 0.001)

    def test_duplex_timing_accepts_legacy_mode_names(self):
        # Old labels normalize onto Time Division Duplex; "Reciprocal at
        # Same Time" forces Δt = 0 regardless of the stored interval.
        reciprocal = resolve_duplex_timing(
            "Reciprocal at Same Time", 1, 1e6, 0.001
        )
        self.assertEqual(reciprocal.internal_time_steps, 1)
        self.assertEqual(reciprocal.reverse_window_start, 0)
        separated = resolve_duplex_timing(
            "Time-Separated Duplex", 1, None, 0.002
        )
        self.assertEqual(separated.internal_time_steps, 2)
        self.assertEqual(separated.internal_sampling_frequency, 500.0)
        model, dt = physics.normalize_duplex_model(
            "Reciprocal at Same Time", 0.5
        )
        self.assertEqual((model, dt), ("Time Division Duplex", 0.0))
        self.assertEqual(
            physics.normalize_duplex_evolution(
                "Motion-aware position update + geometry recomputation"
            ),
            "Doppler + geometry recomputation",
        )

    def test_duplex_batch_labels_use_two_halves(self):
        value = {
            "config_info": {
                "source_info": [
                    {
                        "parameters": {
                            "duplex_metadata": {
                                "side_order": ["forward_ab", "reverse_ba"],
                                "base_batch_size": 3,
                            }
                        }
                    }
                ]
            }
        }
        self.assertEqual(
            duplex_batch_labels(value, 6),
            # Duplex directions are named after the stations, matching the
            # base/mobile convention the TX and RX chains use everywhere
            # else -- "TX"/"RX" was ambiguous once both sides do both.
            [
                "Base → Mobile — batch 0",
                "Base → Mobile — batch 1",
                "Base → Mobile — batch 2",
                "Mobile → Base — batch 0",
                "Mobile → Base — batch 1",
                "Mobile → Base — batch 2",
            ],
        )

    def test_tdl_windows_are_packed_as_batch_halves(self):
        a = np.arange(2 * 4).reshape(2, 1, 1, 1, 1, 1, 4)
        tau = np.zeros((2, 1, 1, 1, 1, 1))
        packed, packed_tau = split_tdl_duplex_windows(a, tau, 2)
        self.assertEqual(packed.shape, (4, 1, 1, 1, 1, 1, 2))
        np.testing.assert_array_equal(packed[:2], a[..., :2])
        np.testing.assert_array_equal(packed[2:], a[..., 2:4])
        self.assertEqual(packed_tau.shape[0], 4)
        offset_packed, _ = split_tdl_duplex_windows(a, tau, 1, 3)
        np.testing.assert_array_equal(offset_packed[:2], a[..., :1])
        np.testing.assert_array_equal(offset_packed[2:], a[..., 3:4])


if __name__ == "__main__":
    unittest.main()
