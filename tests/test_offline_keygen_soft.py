"""Bob's soft decoder: which bit is shaky, and what he learns about it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from pages.offline_keygen.distributions import EmpiricalCDF
from pages.offline_keygen.domain import (
    BitRecord,
    LDPCBlockResult,
    SessionResult,
)
from pages.offline_keygen.ldpc import (
    RELIABILITY_CLASSES,
    reliability_classes,
    soft_bit_errors,
)
from pages.offline_keygen.pipeline import _bob_edge_bit
from pages.offline_keygen.quantization import quantize_value


def _gray(index: int) -> int:
    return index ^ (index >> 1)


@pytest.mark.parametrize("bits", [2, 3, 5])
def test_the_edge_bit_is_the_one_a_neighbouring_bin_flips(bits):
    model = EmpiricalCDF()
    for index in range(2000):
        model.add(index / 2000.0)
    levels = 1 << bits
    for value in np.linspace(0.001, 0.999, 97):
        side = quantize_value(float(value), model, bits, 0.0)
        offset, distance = _bob_edge_bit(side)
        frac = side.cdf_value * levels - side.bin_index
        upward = frac >= 0.5
        if side.bin_index == levels - 1:
            upward = False
        if side.bin_index == 0:
            upward = True
        neighbour = side.bin_index + (1 if upward else -1)
        differs = _gray(side.bin_index) ^ _gray(neighbour)
        # Exactly one bit differs, and it is the one reported.
        assert differs.bit_count() == 1
        assert differs >> (bits - 1 - offset) == 1
        expected = (1.0 - frac) if upward else frac
        assert distance == pytest.approx(expected, abs=1e-9)


def _record(edge: bool, distance: float) -> BitRecord:
    return BitRecord(
        session_id="s",
        time_idx=0,
        profile_index=0,
        bit_offset=0,
        alice=0,
        bob=0,
        eve=None,
        profile_version=0,
        bob_edge_bit=edge,
        bob_edge_distance=distance,
    )


def test_reliability_classes_split_the_edge_bit_by_distance():
    classes = reliability_classes(
        [
            _record(False, 0.05),
            _record(True, 0.05),
            _record(True, 0.15),
            _record(True, 0.45),
        ]
    )
    assert classes[0] == 0
    assert 0 < classes[1] < classes[2] < classes[3] < RELIABILITY_CLASSES


def _block(classes, wrong, confirmed=True) -> LDPCBlockResult:
    classes = np.asarray(classes, dtype=np.int8)
    return cast(
        LDPCBlockResult,
        SimpleNamespace(
            confirmation_ok=confirmed,
            bob_reliability_class=classes,
            bob_raw_bits=np.zeros(classes.size, dtype=np.uint8),
            bob_reconciled_bits=np.asarray(wrong, dtype=np.uint8),
        ),
    )


def test_no_confirmed_evidence_means_flat_llrs():
    classes = np.array([0, 1, 0, 1], dtype=np.int8)
    assert soft_bit_errors(classes, 0.02, [], 64.0) is None
    failed = _block([0, 1] * 50, [0, 1] * 50, confirmed=False)
    assert soft_bit_errors(classes, 0.02, [failed], 64.0) is None


def test_a_learnt_edge_bit_gets_less_trust_and_the_mean_is_kept():
    # History: the edge bit (class 1) is wrong 20% of the time and the
    # rest never -- the shape measured on the reference walks, sharpened.
    block = _block([0] * 800 + [1] * 200, [0] * 800 + [1] * 40 + [0] * 160)
    classes = np.array([0] * 80 + [1] * 20, dtype=np.int8)
    per_bit = soft_bit_errors(classes, 0.03, [block], 64.0)
    assert per_bit is not None
    assert per_bit[classes == 1].min() > 5 * per_bit[classes == 0].max()
    # Redistribution only: the block's mean is the controller's estimate.
    assert float(np.mean(per_bit)) == pytest.approx(0.03, rel=0.05)


def _eve_block(
    eve_bits, alice_bits, classes, *, confirmed, eve_ok
) -> LDPCBlockResult:
    return cast(
        LDPCBlockResult,
        SimpleNamespace(
            confirmation_ok=confirmed,
            eve_decoder_success=eve_ok,
            eve_bits=np.asarray(eve_bits, dtype=np.float64),
            alice_bits=np.asarray(alice_bits, dtype=np.uint8),
            eve_reliability_class=np.asarray(classes, dtype=np.int8),
            eve_variant_decoder_success={},
            eve_variant_bits={},
            eve_variant_reliability_class={},
        ),
    )


def test_eve_learns_from_her_verified_decodes_or_from_the_oracle():
    from pages.offline_keygen.ldpc import _eve_history, eve_soft_bit_errors

    # Confirmed for the parties, never decoded by Eve; one unobserved bit.
    block = _eve_block(
        [1, 0, np.nan, 1], [0, 0, 1, 1], [1, 0, 0, 0],
        confirmed=True, eve_ok=False,
    )
    assert _eve_history([block], None, "verified") == []
    history = _eve_history([block], None, "oracle")
    assert len(history) == 1
    classes, wrong = history[0]
    # Only her observed bits count, scored against Alice's word.
    assert classes.tolist() == [1, 0, 0]
    assert wrong.tolist() == [True, False, False]
    per_bit = eve_soft_bit_errors(
        np.array([0, 1], dtype=np.int8), history, 1.0
    )
    assert per_bit is not None and per_bit[1] > per_bit[0]


def test_the_public_channel_reads_the_novelty_section_of_a_mask():
    from pages.offline_keygen.domain import ErasureMaskEvent
    from pages.offline_keygen.explain import (
        describe_payload,
        frame_kind,
        novelty_mask_frames,
        novelty_mask_summary,
    )

    event = ErasureMaskEvent(
        session_id="s",
        time_idx=5,
        profile_indices=(),
        alice_flags=(),
        bob_flags=(),
        payload_bytes=12,
        delivered=True,
        leakage_bits=0,
        stale_profile_indices=(0, 1, 2),
        alice_stale=(True, False, True),
        bob_stale=(True, False, False),
    )
    summary = novelty_mask_summary(cast(SessionResult, SimpleNamespace(erasure_masks=[event])))
    assert summary["covered"] == 3
    assert (summary["both"], summary["fresh"], summary["alice"]) == (1, 1, 1)
    union = novelty_mask_frames(event)[-1]
    assert (union["Δτ1"], union["Δτ2"], union["Δτ3"]) == (1, 0, 1)
    # Soft decoding: no guard-band section, only the novelty flags.
    payload = (
        b"EM2"
        + (5).to_bytes(4, "big")
        + (0).to_bytes(2, "big")
        + (3).to_bytes(2, "big")
        + bytes([0b10100000])
    )
    assert frame_kind("erasure mask") == "Erasure mask"
    assert frame_kind("guard-band erasure mask") == "Erasure mask"
    text = describe_payload("erasure mask", payload)
    assert "guard band" not in text and "101" in text
