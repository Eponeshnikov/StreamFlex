"""Snapshot smoothing between the matched filter and the peak finder
(plugins/OptiReceiver/smoothing.py). Pure numpy, no run on disk."""

from __future__ import annotations

import numpy as np

from plugin import load_sibling

smoothing = load_sibling("plugins/OptiReceiver/plugin.py", "smoothing.py")


def _captures(shifts, spike_at=None, n=256):
    """One ray at 100 + shift per capture (unit power), an optional spike."""
    out = np.zeros((len(shifts), n), np.complex64)
    for t, s in enumerate(shifts):
        out[t, 100 + s] = 1.0
        out[t, 101 + s] = 0.5j
    if spike_at is not None:
        out[spike_at, 180] = 0.9
    return out


def test_off_returns_the_input_unchanged():
    x = _captures([0, 0, 0])
    assert smoothing.smooth_snapshots(x, 0) is x


def test_a_one_capture_spike_is_flattened_and_the_ray_kept():
    x = _captures([0] * 5, spike_at=2)
    y = smoothing.smooth_snapshots(x, 1)
    assert y.shape == x.shape
    assert np.abs(y[2, 100]) == np.float32(1.0)  # the ray, in every neighbour
    assert np.abs(y[2, 180]) < 0.9 / np.sqrt(3) + 1e-6  # the spike, in one of three
    # The phase is the centre capture's own.
    assert np.angle(y[2, 101]) == np.angle(x[2, 101])


def test_alignment_follows_the_timing_of_each_capture():
    # Each capture's timing moves the whole response; unaligned averaging
    # smears the ray, aligned averaging keeps it in one sample.
    x = _captures([0, 3, -2, 5, 1])
    smeared = smoothing.smooth_snapshots(x, 2)
    aligned = smoothing.smooth_snapshots(x, 2, align_samples=8)
    assert np.abs(aligned[2, 98]) == np.float32(1.0)
    assert np.abs(smeared[2, 98]) < 0.6
    # Leading axes (sides, antennas) are processed independently.
    both = smoothing.smooth_snapshots(np.stack([x, x[:, ::-1]]), 2, align_samples=8)
    assert np.allclose(both[0], aligned)
