"""The smooth-animation mode must not build a figure the websocket can't send.

One frame per time step is fine for a handful of steps and ruinous for a
trajectory run, where the time axis *is* the RX walk: 3000 points made a
361 MB delta, the client failed to drain it and the disconnect took a running
OptiReceiver stage with it (2026-09-07).
"""

from utils import (
    MAX_ANIMATION_FRAMES,
    MAX_ANIMATION_PAYLOAD_BYTES,
    decimate_animation_indices,
)


class FakeUI:
    def __init__(self):
        self.captions = []

    def caption(self, text):
        self.captions.append(text)


def test_short_animations_are_untouched():
    ui = FakeUI()
    assert decimate_animation_indices(0, 10, None, ui) == list(range(10))
    assert ui.captions == []


def test_flat_frame_cap_applies_without_a_cost_estimate():
    ui = FakeUI()
    indices = decimate_animation_indices(0, 3000, None, ui)

    assert len(indices) <= MAX_ANIMATION_FRAMES
    assert indices[0] == 0
    # Strided over the whole span, not truncated to the first N steps.
    assert indices[-1] > 3000 - 2 * (indices[1] - indices[0])
    assert ui.captions, "the user has to be told the animation is coarser"


def test_offset_start_is_preserved():
    """Trajectory segments start partway into the axis."""
    indices = decimate_animation_indices(500, 3000, None, FakeUI())
    assert indices[0] == 500
    assert max(indices) < 3500


def test_payload_estimate_beats_the_flat_cap_for_heavy_frames():
    """A 7566-sample duplex frame is ~240 KB; 200 of them is still 48 MB."""
    frame_bytes = 7566 * 8 * 2 * 2
    indices = decimate_animation_indices(0, 3000, frame_bytes, FakeUI())

    assert len(indices) < MAX_ANIMATION_FRAMES
    assert len(indices) * frame_bytes <= MAX_ANIMATION_PAYLOAD_BYTES
    # The incident payload was 361 MB; this has to be a fraction of it.
    assert len(indices) * frame_bytes < 0.1 * 361 * 1024**2


def test_a_single_huge_frame_still_yields_one_frame():
    """Never return an empty animation, however expensive one frame is."""
    indices = decimate_animation_indices(0, 3000, 10 * 1024**3, FakeUI())
    assert indices == [0]
