"""Per-device duplex transmit powers must follow the RX points.

The CIR generator's rx→time swap (trajectory RX positions, JSON walks) leaves
a single-RX tensor whose *time steps* are the RX points — scene_metadata rows
included. The reverse (RX→TX) transmit powers stay one per trajectory point,
so scaling them against CIR axis 1 raised "RX transmit-power count does not
match CIR RX axis" for every trajectory run with a duplex model.
"""

import importlib.util
import sys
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

FORWARD_DBM = 44.0
REVERSE_DBM = [20.0, 20.0, 20.0, 30.0]


def _amplitude(dbm):
    """Field amplitude of a dBm transmit power (1 W == 30 dBm)."""
    return 10.0 ** ((dbm - 30.0) / 20.0)


def _ratio(delta_db):
    return 10.0 ** (delta_db / 20.0)


def _channelize(num_rx, num_time, reverse_powers):
    """Run one duplex config and return the per-time-step output RMS."""
    batch, rx_ant, num_tx, tx_ant, paths, length = 2, 1, 1, 1, 2, 32
    coeffs = cast(NDArray[np.complex128], np.full(
        (batch, num_rx, rx_ant, num_tx, tx_ant, paths, num_time),
        0.5,
        dtype=complex,
    ))
    delays = np.zeros(
        (batch, num_rx, rx_ant, num_tx, tx_ant, paths, num_time)
    )
    delays[..., 1, :] = 1e-8
    signal = cast(NDArray[np.complex128], np.ones(length, dtype=complex))

    payload = {
        "ps_item": {
            "config_info": {
                "parameters": {"samples_per_symbol": 4},
                "source_info": {"parameters": {"bits_length": length}},
            },
            "results": {"re": signal.real, "im": signal.imag},
        },
        "cir_item": {
            "config_info": {"id": 0, "parameters": {}},
            "results": {
                "a": {
                    "re": np.swapaxes(coeffs.real, -1, -2),
                    "im": np.swapaxes(coeffs.imag, -1, -2),
                },
                "tau": delays,
                "duplex_metadata": {
                    "side_order": ["forward_ab_t0", "reverse_ba_t_plus_dt"],
                    "base_batch_size": 1,
                    "side_tx_power_dbm": [[FORWARD_DBM], reverse_powers],
                },
            },
        },
        "symbol_rate": 1e6,
        "snr": None,
        "config_id": 0,
        "save_results_file": False,
        "enable_cache": False,
        "reset_cache": False,
        "use_memmap": False,
        "output_folder": "/tmp",
        "batch_size": 4,
        "time_step_size": num_time,
        "device": "cpu",
        "channel_backend": "delay_and_sum",
        "noise_model": "Ideal (no noise)",
    }
    out = sc._channelize_one_config(payload, show_progress=False)
    stored = out["results"]["signal"]
    data = stored.get("data", stored)
    y = np.asarray(data["re"]) + 1j * np.asarray(data["im"])
    return np.sqrt(np.mean(np.abs(y) ** 2, axis=-1))


class DuplexPowerScalingAxisTest(unittest.TestCase):
    def test_reverse_powers_follow_the_time_axis_after_rx_to_time_swap(self):
        rms = _channelize(1, len(REVERSE_DBM), REVERSE_DBM)
        forward, reverse = rms[0].ravel(), rms[1].ravel()

        # The forward side is one TX at a fixed power for every time step.
        np.testing.assert_allclose(
            forward, _amplitude(FORWARD_DBM), rtol=1e-6
        )
        # The reverse side transmits from the trajectory point of that
        # time step, so the last one is 10 dB louder than the first three.
        np.testing.assert_allclose(
            reverse / reverse[0],
            [_ratio(p - REVERSE_DBM[0]) for p in REVERSE_DBM],
            rtol=1e-6,
        )

    def test_static_multi_rx_still_scales_along_the_rx_axis(self):
        rms = _channelize(3, 1, [20.0, 20.0, 30.0])
        reverse = rms[1].ravel()
        np.testing.assert_allclose(
            reverse / reverse[0], [1.0, 1.0, _ratio(10.0)], rtol=1e-6
        )

    def test_a_power_count_matching_neither_axis_is_rejected(self):
        with self.assertRaises(ValueError) as caught:
            _channelize(4, 1, [20.0, 20.0])
        self.assertIn("RX transmit-power count", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
