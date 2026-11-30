from __future__ import annotations

import json
import math
import threading
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict, cast
from xml.etree import ElementTree

import numpy as np
import polars as pl
import pytest

from pages.filter_specs import (
    FilterSelection,
    apply_param_filters,
    keep_whole_experiments,
)
from pages.offline_keygen import viz
from pages.offline_keygen.config import (
    DependenceLagUnit,
    EveAttackMode,
    EveConfig,
    EveHybridSelections,
    GeneratorConfig,
    LDPCConfig,
    MPCConfig,
    PrivacyAmplificationMode,
    ServiceMCS,
    eve_hybrid_selections,
)
from pages.offline_keygen.diagrams import (
    adaptive_bits_diagram,
    adaptive_code_rate_diagram,
    eve_dtau_decision_diagram,
    mpc_publication_diagram,
    public_phy_diagram,
    publication_payload_json,
    quantization_ledger_rows,
    raw_window_rows,
)
from pages.offline_keygen.distributions import OnlineProfile, ProfilePool
from pages.offline_keygen.domain import (
    BitRecord,
    ChannelCIR,
    EveObservation,
    LDPCBlockResult,
    LinkContext,
    PeakCandidate,
    PublishedCandidate,
    QuantizationEvent,
    QuantizedSide,
    SessionInput,
    Snapshot,
)
from pages.offline_keygen.eve import (
    EveScore,
    SpacingModel,
    blind_selection_floor,
    combine_intervals,
    confidence_matched_delays,
    empirical_blind_selection_floor,
    eve_intervals,
    own_path_delays,
    regressed_rank_delays,
    statistical_intervals,
    transcript_aligned_intervals,
)
from pages.offline_keygen.eve import (
    observe as eve_observe,
)
from pages.offline_keygen.ingest import (
    inspect_dataset,
    list_datasets,
    load_sessions,
    select_trajectories,
    trajectory_availability,
)
from pages.offline_keygen.ldpc import (
    RawBufferBank,
    choose_code_rate,
    finish_block,
    parse_helper_payload,
    prepare_block,
)
from pages.offline_keygen.pipeline import (
    PublicLinkState,
    run_experiment,
    spatial_lag_indices,
)
from pages.offline_keygen.public_channel import (
    LinkAdapter,
    PublicServiceChannel,
)
from pages.offline_keygen.quantization import quantize_value
from pages.offline_keygen.reconciliation import (
    _needleman_wunsch,
    adjacent_intervals,
    align_and_decide,
    decode_publication,
    encode_publication,
    parse_publication,
    publish_candidates,
    reconcile_candidates,
    retained_public_indices,
)
from pages.offline_keygen.security import (
    dependence_profile,
    lagged_pairs,
    party_min_entropy,
    source_dependence_factor,
    toeplitz_extract,
)


class _SnapshotLinks(TypedDict):
    link_a_to_b: LinkContext
    link_b_to_a: LinkContext


def _peaks(delays, confidences):
    return [
        PeakCandidate(index, float(delay), 1.0, float(confidence))
        for index, (delay, confidence) in enumerate(zip(delays, confidences))
    ]


def _reconcile(alice, bob):
    config = MPCConfig()
    pub_a, payload_a = publish_candidates(alice, config)
    pub_b, payload_b = publish_candidates(bob, config)
    return reconcile_candidates(
        session_id="test",
        time_idx=0,
        alice_candidates=alice,
        bob_candidates=bob,
        published_alice=pub_a,
        published_bob=pub_b,
        alice_message_bits=len(payload_a) * 8,
        bob_message_bits=len(payload_b) * 8,
        config=config,
    )


def test_false_middle_peak_is_removed_before_dtau():
    alice = _peaks([1.0, 2.0, 3.0], [0.98, 0.95, 0.93])
    bob = _peaks([1.0, 2.0, 3.0], [0.97, 0.10, 0.92])
    event = _reconcile(alice, bob)
    assert [peak.delay_s for peak in event.retained_alice] == [1.0, 3.0]
    assert [peak.delay_s for peak in event.retained_bob] == [1.0, 3.0]
    intervals = adjacent_intervals(event)
    assert len(intervals) == 1
    assert intervals[0].alice_dtau_s == pytest.approx(2.0)
    assert intervals[0].bob_dtau_s == pytest.approx(2.0)


def test_extra_false_peak_does_not_shift_later_candidates():
    alice = _peaks([1, 2, 3, 4], [0.98, 0.95, 0.93, 0.90])
    bob = _peaks([1, 1.5, 2, 3, 4], [0.97, 0.10, 0.94, 0.92, 0.89])
    event = _reconcile(alice, bob)
    assert [peak.delay_s for peak in event.retained_alice] == [1, 2, 3, 4]
    assert [peak.delay_s for peak in event.retained_bob] == [1, 2, 3, 4]


def test_a_peak_below_the_publish_threshold_never_reaches_the_wire():
    """Omission is a DROP nobody can override, so there is no ``k`` field."""
    config = MPCConfig()
    candidates = _peaks([1, 2, 3], [0.99, 0.10, 0.95])
    published, payload = publish_candidates(candidates, config)
    assert [item.original_index for item in published] == [0, 2]
    assert [item.order for item in published] == [0, 1]

    # The frame is packed, not JSON: a 5-byte header, then i as an LEB128
    # gap from the previous index, then the confidence codes bit-packed.
    # There is no KEEP field and no position field -- the vote is
    # `q >= local_keep_threshold` and the position is where the record sits.
    frame = decode_publication(payload)
    assert frame.confidence_bits == config.confidence_bits
    # i skips the peak that stayed home.
    assert [index for index, _ in frame.records] == [0, 2]
    bits = frame.confidence_bits
    assert len(payload) == 5 + 2 + -(-2 * bits // 8)

    parsed = parse_publication(payload, config)
    assert [item.original_index for item in parsed] == [0, 2]
    assert parsed == published


def test_the_keep_vote_is_derived_from_the_published_confidence():
    """Lower the publish threshold and the DROP votes appear on the wire."""
    config = MPCConfig(publish_threshold=0.05)
    candidates = _peaks([1, 2, 3], [0.99, 0.10, 0.95])
    published, payload = publish_candidates(candidates, config)
    assert [item.original_index for item in published] == [0, 1, 2]
    assert [item.local_keep for item in published] == [True, False, True]
    # The vote still is not a field: the reader recomputes it from q.
    frame = decode_publication(payload)
    assert [index for index, _ in frame.records] == [0, 1, 2]
    assert parse_publication(payload, config) == published


def test_a_published_drop_vote_refuses_the_pair():
    """A peak on the wire that its own party voted DROP cannot survive."""
    config = MPCConfig(publish_threshold=0.05)
    # Close enough that the alignment pairs them rather than gapping both.
    alice = _peaks([1e-9, 2e-9], [0.99, 0.40])
    bob = _peaks([1e-9, 2e-9], [0.99, 0.30])
    pub_a, payload_a = publish_candidates(alice, config)
    pub_b, payload_b = publish_candidates(bob, config)
    event = reconcile_candidates(
        session_id="test",
        time_idx=0,
        alice_candidates=alice,
        bob_candidates=bob,
        published_alice=pub_a,
        published_bob=pub_b,
        alice_message_bits=len(payload_a) * 8,
        bob_message_bits=len(payload_b) * 8,
        config=config,
    )
    second = event.decisions[1]
    assert second.alice_local_keep and not second.bob_local_keep
    assert not second.final_keep
    assert second.reason == "strict_drop"
    assert [peak.delay_s for peak in event.retained_alice] == [1e-9]


def test_the_hole_a_dropped_peak_leaves_keeps_the_alignment_in_register():
    """Alice drops her first peak, so both lists must not slide one over.

    Without the hole the pass sees two 0.95 entries against Bob's
    0.4/0.95/0.4 and pairs them one register early — Alice's 2 ns peak onto
    Bob's 1 ns one. Reconstructing the skipped index from the published ``i``
    puts a placeholder back in that slot and the pairing lands square.

    This is a reduction, not a guarantee: the public path carries no delays
    at all, so nothing in the alignment can *detect* a slide. Over the
    validation trajectories the holes take pairs more than 5 ns apart from
    198 down to 123, against 58 when every candidate was still published.
    """
    alice = _peaks([1e-9, 2e-9, 3e-9], [0.10, 0.95, 0.95])
    bob = _peaks([1e-9, 2e-9, 3e-9], [0.40, 0.95, 0.40])
    event = _reconcile(alice, bob)
    assert [item.original_index for item in event.published_alice] == [1, 2]

    paired = [
        (item.alice.delay_s, item.bob.delay_s)
        for item in event.decisions
        if item.alice is not None and item.bob is not None
    ]
    assert paired == [(2e-9, 2e-9), (3e-9, 3e-9)]

    # The same two publications aligned without the reconstructed hole are
    # what the register slide looks like.
    flat = _needleman_wunsch(
        event.published_alice, event.published_bob, MPCConfig()
    )
    slid = [
        (
            event.published_alice[ia].original_index,
            event.published_bob[ib].original_index,
        )
        for ia, ib in flat
        if ia is not None and ib is not None
    ]
    assert slid == [(1, 0), (2, 1)]


def test_a_truncated_or_padded_publication_is_refused():
    """The packed frame has to account for every byte it declares.

    ``o`` used to be a field checked against the record's position; the
    packed frame has no position field because the position *is* ``o``.
    What replaces the check is arithmetic: the header declares a
    candidate count, and the confidence codes occupy exactly
    ``ceil(count . bits / 8)`` bytes after the index deltas. A frame that
    lost bytes or gained them cannot satisfy that, and the padding bits
    of the last byte must be zero.
    """
    _, payload = publish_candidates(
        _peaks([1, 2, 3], [0.9, 0.8, 0.7]), MPCConfig()
    )
    assert parse_publication(payload, MPCConfig())
    with pytest.raises(ValueError, match="confidence bytes"):
        parse_publication(payload[:-1], MPCConfig())
    with pytest.raises(ValueError, match="confidence bytes"):
        parse_publication(payload + b"\x00", MPCConfig())
    with pytest.raises(ValueError, match="padding bits"):
        parse_publication(payload[:-1] + bytes([payload[-1] | 0x01]), MPCConfig())
    with pytest.raises(ValueError, match="speaks format"):
        parse_publication(bytes([99]) + payload[1:], MPCConfig())


def test_a_repeated_candidate_index_cannot_be_encoded_at_all():
    """``i`` must strictly increase: its gaps announce the dropped peaks.

    The frame stores ``i`` as a gap minus one, so a repeat or a reversal
    has no representation -- the encoder refuses it rather than the
    parser having to catch it downstream. Every index the decoder emits
    is therefore strictly greater than the one before it, by
    construction.
    """
    published, _ = publish_candidates(_peaks([1, 2], [0.9, 0.8]), MPCConfig())
    repeated = [
        published[0],
        replace(published[1], original_index=published[0].original_index),
    ]
    with pytest.raises(ValueError, match="must strictly increase"):
        encode_publication(repeated, MPCConfig().confidence_bits)


def test_the_packed_frame_is_a_fraction_of_the_json_it_replaced():
    """Frame length is a link-budget quantity, so this is a PHY property.

    A JSON record spelled one candidate as ``{"i":10,"o":0,"q":4095}``;
    the packed frame spends one varint and 12 bits. The service PHY's
    CRC cliff moves about 3 dB between the two sizes, which is what makes
    the encoding worth a test rather than a comment.
    """
    published, payload = publish_candidates(
        _peaks(list(range(1, 21)), [0.9] * 20), MPCConfig()
    )
    legacy = publication_payload_json(published, MPCConfig().confidence_bits)
    assert len(published) == 20
    assert len(payload) < len(legacy) / 5
    assert parse_publication(payload, MPCConfig()) == published


def test_the_frame_carries_the_sender_s_own_rss():
    """The rung has to be agreed exactly, so the RSS is published, not guessed.

    Two parties each predicting the other's SNR from their own RSS agree
    to the reciprocity error, which is small but not zero -- and a
    prediction that lands on the far side of a modulation boundary loses
    the frame the adaptation existed to protect. Publishing the
    measurement at 1 dB makes the receiver's SNR a public quantity both
    ends read identically.
    """
    config = MPCConfig()
    candidates = _peaks([1, 2], [0.9, 0.8])
    _, payload = publish_candidates(candidates, config, -73.4)
    assert decode_publication(payload).rss_dbm == pytest.approx(-73.0)
    # One byte, whatever the candidate list does.
    _, without = publish_candidates(candidates, config)
    assert len(payload) == len(without)
    assert decode_publication(without).rss_dbm is None
    # Out of range clips rather than wrapping into a plausible value.
    _, floor = publish_candidates(candidates, config, -400.0)
    assert decode_publication(floor).rss_dbm == pytest.approx(-160.0)


def test_the_mcs_rung_follows_the_published_receive_snr():
    """A public RSS and a public noise figure make the rung common knowledge."""
    config = GeneratorConfig().public_channel
    adapter = LinkAdapter(config, margin_db=0.0)
    ladder = {rung.name: rung for rung in config.mcs_ladder}
    best, worst = config.mcs_ladder[0], config.mcs_ladder[-1]
    assert adapter.select(best.required_snr_db + 1.0) is best
    assert adapter.select(worst.required_snr_db - 30.0) is worst
    assert set(ladder) == {rung.name for rung in config.mcs_ladder}
    # A link with no absolute reference cannot be scheduled and falls back
    # to the configured fixed setting rather than guessing a rung.
    # No absolute reference in the run at all: the configured fixed
    # setting carries every frame, because there is nothing to schedule on.
    fallback = adapter.select(None, reference=False)
    assert fallback.modulation == config.modulation
    assert fallback.code_rate == pytest.approx(config.communication_code_rate)
    # A reference that exists but no current reading -- acquisition, or an
    # announcement that did not arrive -- is the opposite case: it means
    # the most robust rung, not the configured one.
    assert adapter.select(None) is worst
    # The margin is AIMD on delivery outcomes, which both parties see.
    before = adapter.margin_db
    adapter.record(delivered=False)
    assert cast(float, adapter.margin_db) > cast(float, before)
    for _ in range(100):
        adapter.record(delivered=True)
    assert adapter.margin_db == 0.0


def test_spreading_buys_the_processing_gain_it_claims():
    """DSSS end to end: N chips per symbol, 10*log10(N) better.

    The frame is spread with a 3GPP Gold sequence and despread at the far
    end, so this checks the two things that make it worth having — the
    payload survives a round trip it would not survive unspread, and the
    gain is the processing gain rather than a lucky seed.
    """
    import torch

    from pages.offline_keygen.public_channel import (
        _despread,
        _spread,
        _spreading_code,
    )

    # The code itself: +-1 chips, balanced enough to correlate against.
    chips = _spreading_code(16)
    assert chips.shape == (16,)
    assert set(np.unique(chips)) <= {-1.0, 1.0}

    # Spread then despread is the identity on the symbols, which is what
    # lets every stage downstream stay unaware that spreading happened.
    symbols = torch.as_tensor(
        np.asarray([1 + 0j, -1 + 0j, 1j, -1j], dtype=np.complex64)
    )
    round_trip = _despread(_spread(symbols, chips), chips)
    assert np.allclose(
        round_trip.numpy(), symbols.numpy(), atol=1e-5
    )

    config = GeneratorConfig().public_channel
    config.mode = "realistic"
    config.link_adaptation = False
    config.max_retries = 0
    link = LinkContext(
        cir=ChannelCIR(
            np.asarray([0.0, 0.12e-6, 0.43e-6]),
            np.asarray([1.0 + 0j, 0.38 - 0.21j, 0.19 + 0.11j]),
            source="unit-test-cir",
        ),
        # Hopeless unspread, comfortable at x8: the ladder's own rungs put
        # 10% frame error at -1.8 dB and -10.8 dB respectively.
        snr_db=-8.0,
    )
    payload = bytes(range(48))
    plain = ServiceMCS("plain", "BPSK", 0.5, -1.8, 1)
    spread = ServiceMCS("spread", "BPSK", 0.5, -10.8, 8)
    delivered = {1: 0, 8: 0}
    trials = 12
    for trial in range(trials):
        for mcs in (plain, spread):
            result = PublicServiceChannel(
                config, seed=8192 + 29 * trial
            ).transmit(
                payload,
                link=link,
                direction="A",
                time_idx=trial,
                purpose="t",
                mcs=mcs,
            )
            if result.crc_ok and result.decoded_payload == payload:
                delivered[mcs.spreading] += 1
    assert delivered[1] <= trials // 3
    assert delivered[8] >= trials - 1


def test_the_receive_snr_comes_from_the_peer_s_published_rss():
    """`RSS - noise figure`, both public, so no reciprocity error enters."""
    state = PublicLinkState()
    snapshot = SimpleNamespace(
        link_a_to_b=LinkContext(noise_floor_dbm=-95.0),
        link_b_to_a=LinkContext(noise_floor_dbm=-101.0),
    )
    state.observe(cast(Snapshot, snapshot))
    assert state.has_reference("Alice \u2192 Bob")
    state.announce("Alice \u2192 Bob", -80.0, 4)
    assert state.receive_snr("Alice \u2192 Bob", 4) == pytest.approx(15.0)
    # The next snapshot may still use it -- the candidate frames of a step
    # are the exchange, so they can only lean on the previous one.
    assert state.receive_snr("Alice \u2192 Bob", 5) == pytest.approx(15.0)
    # Older than that it expires, which is what stops a fade from pinning
    # the ladder at whatever the link was before it collapsed: the fade
    # destroys the very publication that would have reported it.
    assert state.receive_snr("Alice \u2192 Bob", 6) is None
    # An announcement carrying no RSS is a positive statement of absence.
    state.announce("Alice \u2192 Bob", None, 6)
    assert state.receive_snr("Alice \u2192 Bob", 6) is None


def test_chase_combining_adds_the_attempts_instead_of_replacing_them():
    """The mechanism, not a delivery claim — because the gain is not there.

    Adding a failed attempt's LLRs to the retry's is the maximum-ratio
    combination of two observations of one codeword, and this pins that
    it is what happens: the decoder is handed a sum whose magnitude is
    roughly the two attempts' together, and the frame records how many
    attempts went into it.

    What it deliberately does **not** assert is that the frame then
    arrives more often. Measured over 500 frames at 48 bytes, of the
    first attempts that failed the retry alone recovered 30.3% at −5 dB
    and 57.1% at −4 dB against 36.8% and 54.3% combined — a few points
    either way with the sign depending on the SNR. The textbook 3 dB
    assumes both observations carry a correct channel estimate, and this
    receiver re-estimates timing, phase and gain per attempt. That is why
    `harq_combining` defaults to False, and a test asserting the opposite
    would be pinning noise.
    """
    config = GeneratorConfig().public_channel
    config.mode = "realistic"
    config.link_adaptation = False
    link = LinkContext(
        cir=ChannelCIR(
            np.asarray([0.0, 0.12e-6, 0.43e-6]),
            np.asarray([1.0 + 0j, 0.38 - 0.21j, 0.19 + 0.11j]),
            source="unit-test-cir",
        ),
        snr_db=-4.0,
    )
    payload = bytes(range(48))
    channel = PublicServiceChannel(config, seed=4096)
    first = channel.transmit(
        payload, link=link, direction="A", time_idx=0, purpose="t"
    )
    alone = channel.transmit(
        payload, link=link, direction="A", time_idx=0, purpose="t"
    )
    combined = channel.transmit(
        payload,
        link=link,
        direction="A",
        time_idx=0,
        purpose="t",
        combine_llr=first.soft_output,
        combined_attempts=2,
    )
    assert first.soft_output is not None
    assert first.combined_attempts == 1
    assert alone.combined_attempts == 1
    assert combined.combined_attempts == 2
    # Independent noise per attempt, so the two soft outputs differ...
    assert not np.allclose(first.soft_output, cast(np.ndarray[Any, np.dtype[np.float64]], alone.soft_output))
    # ...and the combined decode was handed their sum, not one of them.
    magnitude = np.abs(cast(np.ndarray[Any, np.dtype[np.float64]], combined.soft_output)).mean()
    assert magnitude > 1.5 * np.abs(first.soft_output).mean()


def _rss_session(length: int = 60, *, fade_at: int = 30) -> SessionInput:
    """A short walk whose RSS is known and whose middle is a deep fade.

    The peaks themselves are stable so that anything the run does
    differently across the fade is attributable to the link, not to the
    detector.
    """
    rng = np.random.default_rng(23)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray([0.0, 4.0, 11.0, 19.0, 26.0])
            + np.asarray([0.0, 0.4, 0.9, 0.6, 0.3])
            * np.sin(time_idx * 0.21)
        ) * 1e-9
        faded = abs(time_idx - fade_at) < 6
        snr = -8.0 if faded else 22.0
        floor = -101.0
        links: _SnapshotLinks = {
            "link_a_to_b": LinkContext(
                snr_db=snr,
                rss_dbm=snr + floor,
                noise_floor_dbm=floor,
                tx_power_dbm=22.0,
            ),
            # The reverse end transmits 7 dB lower, so its RSS is 7 dB
            # lower on the same path -- which is exactly the asymmetry the
            # loader used to lose by reading the forward power on both
            # sides.
            "link_b_to_a": LinkContext(
                snr_db=snr - 7.0,
                rss_dbm=snr - 7.0 + floor,
                noise_floor_dbm=floor,
                tx_power_dbm=15.0,
            ),
        }
        snapshots.append(
            Snapshot(
                "rss-walk",
                time_idx,
                time_idx * 0.5,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.9] * 5),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.9] * 5),
                **links,
            )
        )
    return SessionInput("rss-walk", "trajectory-0", "base-0", snapshots)


def test_rss_drives_the_rung_and_the_fade_is_visible_in_the_transcript():
    """End to end: the scheduled rung follows the published RSS.

    Everything the feature rests on in one run — the RSS reaches the
    frames, the two ends schedule from the *published* value rather than
    a private prediction, and a deep fade moves the ladder rather than
    simply losing the frames.
    """
    config = GeneratorConfig()
    config.eve.enabled = False
    config.security.run_nist = False
    config.public_channel.mode = "realistic"
    config.public_channel.link_policy = "rss"
    config.public_channel.max_retries = 0
    # A perfectly calibrated radio: the reciprocity check below is about
    # the exchange, not about the RSSI register's own error, which
    # `test_the_published_rss_is_the_receiver_s_own_reading` covers.
    config.public_channel.rssi_calibration_error_db = 0.0
    result = run_experiment([_rss_session()], config)
    session = result.sessions[0]
    frames = session.transmissions
    assert frames

    # The RSS the frames record is the receiver's own, and it is the one
    # the loader derived — 7 dB apart between the two directions because
    # the two ends transmit 7 dB apart over one reciprocal path.
    forward = [f for f in frames if f.direction.startswith("Alice")]
    reverse = [f for f in frames if f.direction.startswith("Bob")]
    assert forward and reverse
    assert {round(cast(float, f.rss_dbm)) for f in forward} == {-79, -109}
    assert {round(cast(float, f.rss_dbm)) for f in reverse} == {-86, -116}

    # A rung was scheduled, and the fade moved it down the ladder.
    ladder = [rung.name for rung in config.public_channel.mcs_ladder]
    used = {f.mcs for f in frames}
    assert used <= set(ladder)
    clear = {f.mcs for f in frames if f.snr_db > 0}
    faded = {f.mcs for f in frames if f.snr_db < 0}
    assert clear and faded
    assert ladder.index(min(clear, key=ladder.index)) < ladder.index(
        max(faded, key=ladder.index)
    )

    # The prediction the sender would have used without the exchange is
    # recorded beside the SNR the frame actually met, so the reciprocity
    # error is a measurable quantity rather than an assumption.
    errors = [
        f.predicted_snr_db - f.snr_db
        for f in frames
        if f.predicted_snr_db is not None and np.isfinite(f.snr_db)
    ]
    assert errors
    # This walk is exactly reciprocal, so the only disagreement is the
    # one-snapshot lag at the fade edges.
    assert np.median(np.abs(errors)) < 1.0


def test_a_run_without_an_absolute_reference_schedules_nothing():
    """No RSS, no rung: the configured fixed setting carries every frame."""
    config = GeneratorConfig()
    config.eve.enabled = False
    config.security.run_nist = False
    config.public_channel.mode = "realistic"
    config.public_channel.link_policy = "rss"
    config.public_channel.max_retries = 0
    session = _rss_session(length=20)
    for snapshot in session.snapshots:
        for name in ("link_a_to_b", "link_b_to_a"):
            link = getattr(snapshot, name)
            link.rss_dbm = None
            link.noise_floor_dbm = None
    result = run_experiment([session], config)
    frames = result.sessions[0].transmissions
    assert frames
    assert {f.mcs for f in frames} == {"fixed"}
    assert all(f.rss_dbm is None for f in frames)
    assert all(f.predicted_snr_db is None for f in frames)


def test_the_keep_cut_can_move_on_a_snapshot_budget():
    """The cut's second clock, which is opt-in.

    `keep_eval_snapshots` lets the keep cut move on a budget of
    snapshots rather than only on confirmed blocks — the block span
    doubles to a 256-snapshot cap, so waiting for blocks alone makes one
    threshold experiment cost more than a walk has. It ships at 0
    because it was measured to extract less key at every starting cut
    tried (VALIDATION.md), so this pins the mechanism, not the default.
    """
    from pages.offline_keygen.adaptive import AdaptiveController

    config = GeneratorConfig()
    config.adaptation.keep_relax_patience = 8
    config.adaptation.keep_eval_snapshots = 4
    controller = AdaptiveController(config)
    controller.window_blocks = 1
    controller.window_snapshots = 4
    controller.previous_rate = 1.0
    controller.window_value = 0.0
    before = controller.keep_threshold
    controller.decide_current_snapshot([], [], time_idx=0)
    assert controller.audit[-1]["control_regime"] != "hold"
    assert controller.keep_threshold != before

    # With the snapshot clock off, the same state holds: one closed block
    # is far short of the eight the block clock is waiting for.
    config.adaptation.keep_eval_snapshots = 0
    blocked = AdaptiveController(config)
    blocked.window_blocks = 1
    blocked.window_snapshots = 4
    blocked.previous_rate = 1.0
    held = blocked.keep_threshold
    blocked.decide_current_snapshot([], [], time_idx=0)
    assert blocked.keep_threshold == held


def test_decisions_follow_the_published_index_not_its_position():
    """A subset publication must still address the peaks it names.

    Alice publishes only her last two peaks, so position 0 on the wire is
    candidate ``i=1``.  Pairing by position would reconcile Bob against
    Alice's *first* peak and hand the wrong delays to the interval stage.
    """
    alice = _peaks([1.0, 2.0, 3.0], [0.99, 0.97, 0.95])
    bob = _peaks([2.0, 3.0], [0.98, 0.96])
    config = MPCConfig()
    published_alice, _ = publish_candidates(alice[1:], config)
    published_bob, _ = publish_candidates(bob, config)
    assert [item.original_index for item in published_alice] == [1, 2]
    assert [item.order for item in published_alice] == [0, 1]

    event = reconcile_candidates(
        session_id="test",
        time_idx=0,
        alice_candidates=alice,
        bob_candidates=bob,
        published_alice=published_alice,
        published_bob=published_bob,
        alice_message_bits=0,
        bob_message_bits=0,
        config=config,
    )
    assert [peak.delay_s for peak in event.retained_alice] == [2.0, 3.0]
    assert [peak.delay_s for peak in event.retained_bob] == [2.0, 3.0]
    assert adjacent_intervals(event)[0].alice_left_index == 1


def test_a_publication_naming_an_unheld_peak_fails_the_step_closed():
    alice = _peaks([1.0, 2.0], [0.99, 0.97])
    bob = _peaks([1.0, 2.0], [0.98, 0.96])
    config = MPCConfig()
    published_alice, _ = publish_candidates(alice, config)
    published_bob, _ = publish_candidates(bob, config)
    published_alice[1].original_index = 77

    event = reconcile_candidates(
        session_id="test",
        time_idx=0,
        alice_candidates=alice,
        bob_candidates=bob,
        published_alice=published_alice,
        published_bob=published_bob,
        alice_message_bits=0,
        bob_message_bits=0,
        config=config,
    )
    assert not event.delivered
    assert event.decisions == []
    assert event.retained_alice == [] and event.retained_bob == []
    assert adjacent_intervals(event) == []


def test_reconciliation_has_no_temporal_peak_identity():
    first = _reconcile(
        _peaks([1, 2, 3], [0.98, 0.96, 0.94]),
        _peaks([1.01, 2.01, 3.01], [0.97, 0.95, 0.93]),
    )
    second = _reconcile(
        _peaks([40, 70], [0.99, 0.97]),
        _peaks([41, 71], [0.98, 0.96]),
    )
    assert [peak.delay_s for peak in first.retained_alice] == [1, 2, 3]
    assert [peak.delay_s for peak in second.retained_alice] == [40, 70]
    assert adjacent_intervals(second)[0].alice_dtau_s == pytest.approx(30)


def test_causal_profile_activation_and_versioning():
    config = GeneratorConfig()
    config.distribution.min_samples_per_profile = 3
    config.quantization.min_samples_per_bin = 1
    profile = OnlineProfile(0, config.distribution, config.quantization)
    for value in (1.0, 2.0, 3.0):
        assert not profile.active
        profile.update_after_quantization(value, value + 0.01, 0.9)
    assert profile.active
    model_a, _ = profile.models()
    version_before = model_a.version
    quantized = quantize_value(2.5, model_a, 1, 0.0)
    assert quantized.profile_version == version_before
    profile.update_after_quantization(2.5, 2.51, 0.9)
    assert model_a.version == version_before + 1


def test_distribution_freezes_after_warmup():
    config = GeneratorConfig()
    config.distribution.min_samples_per_profile = 3
    config.distribution.continue_distribution_update = False
    profile = OnlineProfile(0, config.distribution, config.quantization)
    for value in range(10):
        profile.update_after_quantization(value, value, 0.9)
    assert profile.sample_count == 3
    assert profile.models()[0].version == 3


def test_profiles_activate_independently_and_late_profile_stays_warm():
    config = GeneratorConfig()
    config.distribution.min_samples_per_profile = 4
    early = OnlineProfile(0, config.distribution, config.quantization)
    late = OnlineProfile(3, config.distribution, config.quantization)
    for value in range(4):
        early.update_after_quantization(value, value, 0.95)
        if value < 2:
            late.update_after_quantization(value, value, 0.80)
    assert early.active
    assert not late.active
    assert early.sample_count == 4
    assert late.sample_count == 2


def test_manual_width_is_static_and_limited_only_by_public_support():
    """Manual mode is the static arm: the configured width, narrower only
    while the profile's own history cannot address it. Disagreement is
    never an input -- the pairs below disagree wildly and the width does
    not move."""
    config = GeneratorConfig()
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.quantization.max_bits_per_profile = 3
    profile = OnlineProfile(0, config.distribution, config.quantization)
    for value in range(4):
        profile.update_after_quantization(value, value, 0.99)
    profile.maybe_adapt_bits(4)
    # 4 samples at one per bin support 2 bits, not the configured 3.
    assert profile.current_bits == 2
    rng = np.random.default_rng(11)
    for step, value in enumerate(range(4, 40), start=4):
        profile.update_after_quantization(
            float(value), float(value) + rng.normal(0.0, 40.0), 0.99
        )
        profile.maybe_adapt_bits(step)
    assert profile.current_bits == 3
    assert [bits for _, bits in profile.bit_history] == [2, 3]


def _quantized_side(bits, *, dtau=1e-9, cdf=0.25, bin_index=0):
    gray = bin_index ^ (bin_index >> 1)
    return QuantizedSide(
        dtau_s=dtau,
        cdf_value=cdf,
        bits_per_symbol=len(bits),
        bin_index=bin_index,
        gray_symbol=gray,
        bits=tuple(bits),
        profile_version=7,
        boundary_distance=0.25,
        erased=False,
    )


def test_quantization_ledger_explains_raw_and_reconciled_order():
    events = [
        QuantizationEvent(
            "s",
            10,
            0,
            0.9,
            _quantized_side((0, 1)),
            _quantized_side((1, 1)),
            None,
            None,
            True,
        ),
        QuantizationEvent(
            "s",
            10,
            1,
            0.9,
            _quantized_side((1, 0), bin_index=3),
            _quantized_side((1, 0), bin_index=3),
            None,
            None,
            True,
        ),
    ]
    records = {
        profile: [
            BitRecord("s", 10, profile, offset, bit, bit, None, 7)
            for offset, bit in enumerate(bits)
        ]
        for profile, bits in ((0, (0, 1)), (1, (1, 0)))
    }
    # Per-profile buffering may complete profile 1 before profile 0 even
    # though profile 0 appears first in the chronological raw stream.
    session = SimpleNamespace(
        quantization_events=events,
        ldpc_blocks=[
            SimpleNamespace(
                block_id=0,
                records=records[1],
                confirmation_ok=True,
            ),
            SimpleNamespace(
                block_id=1,
                records=records[0],
                confirmation_ok=False,
            ),
        ],
        pending_records=[],
    )
    rows = quantization_ledger_rows(session, 0.35)
    assert [row["Raw slice [start:stop)"] for row in rows] == [
        "[0:2)",
        "[2:4)",
    ]
    assert rows[0]["LDPC destination per bit"] == (
        "b0: block 1 → DROP; b1: block 1 → DROP"
    )
    assert rows[0]["Reconciled offsets"] == "—"
    assert rows[1]["Reconciled offsets"] == "b0→0, b1→1"
    assert len(raw_window_rows(session, 0.35, start=1, width=2)) == 2


def test_protocol_svgs_embed_actual_config_and_causal_functions():
    config = GeneratorConfig()
    config.mpc.confidence_bits = 9
    config.public_channel.mode = "ideal"
    config.quantization.max_bits_per_profile = 3
    rendered = config.as_dict()
    assert "q=9-bit-grid code, bit-packed" in mpc_publication_diagram(
        rendered
    )
    ideal = public_phy_diagram(rendered)
    assert "does not synthesize a waveform" in ideal
    assert "CIR, AWGN, CFO" in ideal
    assert "b = 3" in adaptive_bits_diagram(rendered)
    assert "static width" in adaptive_bits_diagram(rendered)
    assert "select_code_rate" in adaptive_code_rate_diagram(rendered)

    rendered["public_channel"]["mode"] = "realistic"
    realistic = public_phy_diagram(rendered)
    assert "Measured CIR" in realistic
    assert "complex-baseband radio path" in realistic

    for svg in (
        mpc_publication_diagram(rendered),
        ideal,
        adaptive_bits_diagram(rendered),
        adaptive_code_rate_diagram(rendered),
        realistic,
    ):
        assert ElementTree.fromstring(svg).tag.endswith("svg")
        assert "currentColor" in svg
        assert "background:transparent" in svg
        assert "#FFFFFF" not in svg


@pytest.mark.parametrize("mode", ["per_profile", "pooled"])
def test_raw_buffers_support_both_reconciliation_modes(mode):
    config = LDPCConfig(
        reconciliation_mode=mode,
        target_raw_bits_per_block=16,
        minimum_raw_bits_per_block=12,
    )
    bank = RawBufferBank(config)
    records = [
        BitRecord("s", index, index % 2, 0, 0, 0, None, 1)
        for index in range(32)
    ]
    bank.push(records)
    ready = bank.pop_ready()
    assert sum(len(item[2]) for item in ready) == 32
    if mode == "pooled":
        assert all(item[0] == "pooled" for item in ready)
    else:
        assert {item[0] for item in ready} == {"profile:0", "profile:1"}


def test_sionna_code_offset_ldpc_reconciles_low_bdr():
    config = LDPCConfig(
        candidate_rates=(0.33,),
        target_raw_bits_per_block=256,
        minimum_raw_bits_per_block=128,
        decoder_iterations=40,
    )
    records = []
    for index in range(256):
        alice = index % 2
        bob = alice ^ int(index in {7, 41, 99, 171})
        records.append(BitRecord("s", index, 0, 0, alice, bob, None, 1))
    prepared = prepare_block(
        block_id=0,
        buffer_id="profile:0",
        profile_index=0,
        records=records,
        previous=[],
        config=config,
        rng=np.random.default_rng(12),
        shortened=False,
    )
    delivered = parse_helper_payload(prepared.payload(), 256)
    result = finish_block(prepared, delivered, config)
    assert result.decoder_success
    assert result.post_bdr == 0.0
    assert result.information_leakage_bits == result.n - result.k
    assert result.eve_bits.size == result.n
    assert np.all(np.isnan(result.eve_bits))
    assert result.eve_observed_fraction == 0.0
    # Even with only erasures Eve can form a full candidate from the public
    # helper and the code constraint; whether it is right is shown separately.
    assert result.eve_reconciled_bits.size == result.n
    assert np.all(np.isfinite(result.eve_reconciled_bits))


@pytest.mark.parametrize("input_bits,output_bits", [(31, 17), (256, 128)])
def test_fft_toeplitz_matches_direct_binary_matrix(
    input_bits: int, output_bits: int
):
    rng = np.random.default_rng(321)
    bits = rng.integers(0, 2, size=input_bits, dtype=np.uint8)
    seed = rng.integers(
        0, 2, size=input_bits + output_bits - 1, dtype=np.uint8
    )
    first_column = seed[:output_bits]
    first_row = np.concatenate((seed[:1], seed[output_bits:]))
    expected = np.fromiter(
        (
            sum(
                int(bits[column])
                * int(
                    first_column[row - column]
                    if row >= column
                    else first_row[column - row]
                )
                for column in range(input_bits)
            )
            % 2
            for row in range(output_bits)
        ),
        dtype=np.uint8,
        count=output_bits,
    )
    actual = toeplitz_extract(bits, output_bits, seed, device="cpu")
    assert np.array_equal(actual, expected)


def test_adaptive_ldpc_rate_uses_previous_confidence_and_erasures():
    config = LDPCConfig()
    reliable = SimpleNamespace(
        raw_bdr=0.02,
        decoder_success=True,
        average_confidence=0.99,
        observed_erasure_rate=0.01,
    )
    weak = SimpleNamespace(
        raw_bdr=0.02,
        decoder_success=True,
        average_confidence=0.50,
        observed_erasure_rate=0.30,
    )
    reliable_rate, reliable_estimate = choose_code_rate(config, [cast(LDPCBlockResult, reliable)])
    weak_rate, weak_estimate = choose_code_rate(config, [cast(LDPCBlockResult, weak)])
    assert reliable_rate > weak_rate
    assert reliable_estimate < weak_estimate


@pytest.mark.parametrize("modulation", ["BPSK", "QPSK"])
def test_ideal_service_channel(modulation):
    config = GeneratorConfig().public_channel
    config.mode = "ideal"
    config.modulation = modulation
    result = PublicServiceChannel(config, seed=9).transmit(
        b"public helper",
        link=LinkContext(),
        direction="Alice -> Bob",
        time_idx=0,
        purpose="test",
    )
    assert result.crc_ok
    assert result.ber == 0.0
    assert result.decoded_payload == b"public helper"
    assert np.array_equal(result.tx_symbols, result.equalized_symbols)


def test_realistic_service_channel_uses_supplied_cir():
    config = GeneratorConfig().public_channel
    config.mode = "realistic"
    config.modulation = "QPSK"
    link = LinkContext(
        cir=ChannelCIR(
            np.asarray([0.0, 0.2e-6, 0.7e-6]),
            np.asarray([1.0 + 0j, 0.25 + 0.1j, 0.12 - 0.05j]),
            source="unit-test-cir",
        ),
        snr_db=40.0,
        cfo_hz=50.0,
    )
    result = PublicServiceChannel(config, seed=11).transmit(
        b"realistic public helper",
        link=link,
        direction="Alice -> Bob",
        time_idx=0,
        purpose="test",
    )
    assert result.crc_ok
    assert result.decoded_payload == b"realistic public helper"
    assert result.channel_source == "unit-test-cir"


def test_eve_spatial_lag_uses_distance_not_time_offset():
    distances = [0.0, 1.0, 3.0, 6.0, 10.0]
    snapshots = [
        Snapshot(
            "s",
            index,
            float(index),
            distance,
            np.asarray([distance, 0.0, 0.0]),
            _peaks([0, 1], [0.9, 0.9]),
            _peaks([0, 1], [0.9, 0.9]),
        )
        for index, distance in enumerate(distances)
    ]
    assert spatial_lag_indices(snapshots, 4.0) == [0, 0, 0, 1, 3]


def _eve_snapshot(alice, bob, *, own=None):
    return Snapshot(
        "eve",
        0,
        0.0,
        0.0,
        np.asarray([0.0, 0.0, 0.0]),
        alice,
        own if own is not None else bob,
    )


def test_the_public_transcript_alone_determines_the_retained_peaks():
    """A passive listener needs no secret to know *which* peaks survived.

    Not a property of the eavesdropper -- a property of the protocol. The
    decision reads published indices and quantized confidence and nothing
    else, so anyone holding both frames reproduces it bit for bit. What the
    wire withholds is the delays, which is the whole of what Eve has to
    guess.
    """
    alice = _peaks([1.0, 2.0, 3.0, 4.0], [0.98, 0.10, 0.95, 0.93])
    bob = _peaks([1.0, 2.0, 3.0, 4.0], [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    overheard = retained_public_indices(
        align_and_decide(
            event.published_alice, event.published_bob, MPCConfig()
        )
    )
    assert [index for index, _ in overheard] == [
        peak.original_index for peak in event.retained_alice
    ]
    assert [index for _, index in overheard] == [
        peak.original_index for peak in event.retained_bob
    ]
    assert 1 not in [index for index, _ in overheard]


def test_transcript_eve_addresses_the_interval_the_parties_quantized():
    """The register slip is what the transcript buys her out of.

    Alice votes DROP on peak 1, so the common list skips it and profile 0 is
    the gap from peak 0 to peak 2. Eve's own front end sees peak 1 perfectly
    well: taking her own adjacent gaps gives her 0 -> 1 instead, and every
    later profile inherits the offset. Reading the transcript she uses ranks
    0 and 2 of her own list, which is the interval Alice actually quantized.
    """
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.02, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    truth = [item.alice_dtau_s for item in adjacent_intervals(event)]
    assert truth == [4.0, 4.0]

    observed = _eve_snapshot(alice, bob)
    aligned = transcript_aligned_intervals(
        observed,
        event.published_alice,
        event.published_bob,
        mpc=MPCConfig(),
        observation="detected_peaks",
    )
    assert aligned == truth

    independent = eve_intervals(
        observed=observed,
        published_alice=event.published_alice,
        published_bob=event.published_bob,
        delivered=True,
        eve=EveConfig(attack_modes=("independent_ordinal",)),
        mpc=MPCConfig(),
    )
    assert independent[0] != truth[0]


def test_transcript_eve_keeps_the_full_detection_list_for_ranking():
    """Her own threshold must not renumber her peaks.

    ``original_index`` is a rank in the party's whole delay-ordered list, so
    dropping her weak detections would shift every rank after the first gap
    -- the same register slip the alignment's reconstructed holes exist to
    avoid, reintroduced on her side.
    """
    candidates = _peaks([1.0, 2.0, 5.0, 9.0], [0.98, 0.01, 0.95, 0.93])
    observed = _eve_snapshot(candidates, candidates)
    assert own_path_delays(
        observed, observation="detected_peaks"
    ).tolist() == [1.0, 2.0, 5.0, 9.0]
    assert own_path_delays(
        observed, observation="detected_peaks", threshold=0.35
    ).tolist() == [1.0, 5.0, 9.0]


def test_eve_reports_a_miss_rather_than_a_guess_beyond_her_own_paths():
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.95, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    short = _eve_snapshot(alice, bob, own=_peaks([1.0, 2.2], [0.9, 0.9]))
    aligned = transcript_aligned_intervals(
        short,
        event.published_alice,
        event.published_bob,
        mpc=MPCConfig(),
        observation="detected_peaks",
    )
    assert aligned[0] is not None
    assert aligned[1] is None and aligned[2] is None


def _eve_observe(observed, event, eve_config, *, reference=None, model=None):
    return eve_observe(
        observed=observed,
        source_ordinal=0,
        session_id="test",
        time_idx=0,
        distance_m=0.0,
        published_alice=event.published_alice,
        published_bob=event.published_bob,
        delivered=True,
        eve=eve_config,
        mpc=MPCConfig(),
        spacing_model=model,
        reference_intervals=reference,
    )


def test_her_spacing_statistic_is_the_mean_gap_of_her_own_paths():
    """The one thing the equipment tells her without a channel.

    She runs the parties' receiver, so how far apart two paths it separates
    typically sit is hers to measure. Non-positive gaps are dropped: a CIR
    can carry two rays at one delay and a zero would pull the statistic to a
    spacing no detector could resolve.
    """
    model = SpacingModel("session_mean")
    model.observe([0.0, 1.0, 3.0, 6.0])
    assert model.spacing() == pytest.approx(2.0)
    model.observe([0.0, 0.0, 4.0])
    assert model.spacing() == pytest.approx((1 + 2 + 3 + 4) / 4)
    median = SpacingModel("session_median")
    median.observe([0.0, 1.0, 3.0, 30.0])
    assert median.spacing() == pytest.approx(2.0)


def test_spacing_scaling_multiplies_the_published_rank_gap():
    """The transcript alone gives a profile, up to Eve's own scale.

    Peak 1 was dropped, so profile 0 spans ranks 0 -> 2 -- two detector
    slots, stated in the clear -- and two slots are two spacings. No path of
    her own is needed under either rank, which is the whole point.
    """
    retained = [(0, 0), (2, 2), (3, 3)]
    assert statistical_intervals(retained, 2.0) == [4.0, 2.0]
    assert statistical_intervals(retained, None) == [None, None]


def test_the_fit_answers_the_rank_her_receiver_missed():
    """Which delay belongs to which rank, read off her own pairs.

    Rank 2 is a hole in her mapping. Delay against rank is monotone, so the
    local line through the neighbours puts a delay under it -- between the
    two it sits between, never outside them -- while the ranks she did
    match come back unchanged.
    """
    by_rank = {0: 1.0, 1: 2.0, 3: 4.0, 4: 5.0}
    fitted = regressed_rank_delays(by_rank, [0, 1, 2, 3, 4], window=2)
    assert fitted[0] == 1.0 and fitted[3] == 4.0
    assert 2.0 < fitted[2] < 4.0
    assert fitted[2] == pytest.approx(3.0)


def test_the_fit_follows_the_local_density_not_the_whole_list():
    """A global slope is set by the sparse tail and misses the cluster.

    Ten paths inside 10 ns and one reflector at 800 ns: the mean spacing is
    ~80 ns, six times anything in the cluster. The local fit interpolates
    the hole from its neighbours instead, which is the difference between a
    usable Δτ and a wrong one.
    """
    by_rank = {index: float(index) for index in range(10)}
    by_rank[10] = 800.0
    del by_rank[5]
    fitted = regressed_rank_delays(by_rank, [5], window=3)
    assert fitted[5] == pytest.approx(5.0, abs=0.5)
    # The mean-spacing view of the same list.
    spacing = (800.0 - 0.0) / 10
    assert spacing > 70.0


def test_reconstruction_answers_the_profile_her_receiver_missed():
    """Where the aligned method reports a miss, the others still speak."""
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.95, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    short = _eve_snapshot(alice, bob, own=_peaks([1.0, 2.2], [0.9, 0.9]))
    config = EveConfig(
        attack_modes=("transcript_aligned", "spacing_scaled"),
        hybrid_chunk_profiles=1,
        hybrid_selection="self_consistency",
    )
    record = _eve_observe(short, event, config)

    aligned = record.method_intervals_s["transcript_aligned"]
    assert aligned[1] is None and aligned[2] is None
    assert all(value is not None for value in record.intervals_s)
    assert record.interval_source == [
        "transcript_aligned",
        "spacing_scaled",
        "spacing_scaled",
    ]
    assert record.selection_mode == "self_consistency"
    assert set(record.selection_variants) == {"self_consistency"}
    # One rank slot on her own list, and every retained pair is one apart.
    assert record.own_spacing_s == pytest.approx(1.2)
    assert record.method_intervals_s["spacing_scaled"] == [
        pytest.approx(1.2),
        pytest.approx(1.2),
        pytest.approx(1.2),
    ]


def test_a_single_method_reproduces_the_plain_attack():
    """Ticking one method must be exactly that method, not a blend."""
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.95, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    short = _eve_snapshot(alice, bob, own=_peaks([1.0, 2.2], [0.9, 0.9]))
    record = _eve_observe(
        short, event, EveConfig(attack_modes=("transcript_aligned",))
    )
    assert record.intervals_s == [
        value
        for value in transcript_aligned_intervals(
            short,
            event.published_alice,
            event.published_bob,
            mpc=MPCConfig(),
            observation="detected_peaks",
        )
    ]
    assert list(record.method_intervals_s) == ["transcript_aligned"]


def test_gluing_keeps_the_better_method_of_each_chunk():
    """Chunking is the point: one choice for the step loses half the truth.

    The first two profiles belong to the aligned method, the last two to the
    spacing one. Either method taken for the whole sequence carries the
    other half's error; the glued sequence carries neither.
    """
    estimates: dict[str, list[float | None]] = {
        "transcript_aligned": [1.0, 1.0, 9.0, 9.0],
        "spacing_scaled": [4.0, 4.0, 2.0, 2.0],
    }
    reference: list[float | None] = [1.0, 1.0, 2.0, 2.0]
    values, sources, _ = combine_intervals(
        estimates,
        profiles=4,
        chunk=2,
        selection="oracle_best",
        reference=reference,
    )
    assert values == reference
    assert sources == [
        "transcript_aligned",
        "transcript_aligned",
        "spacing_scaled",
        "spacing_scaled",
    ]
    whole = combine_intervals(
        estimates,
        profiles=4,
        chunk=4,
        selection="oracle_best",
        reference=reference,
    )[0]
    assert whole != reference


def test_oracle_gluing_optimises_actual_gray_bits_not_nearest_dtau():
    """The closest delay can quantize to a worse Gray word near a boundary."""
    estimates: dict[str, list[float | None]] = {"near": [1.01], "far": [1.30]}

    def bit_score(index, value, reference):
        del index, reference
        if value == pytest.approx(1.01):
            return EveScore(2.0, 2, True, "two wrong bits", (0, 0), (1, 1))
        return EveScore(1.0, 2, True, "one wrong bit", (0, 0), (0, 1))

    values, sources, audit = combine_intervals(
        estimates,
        profiles=1,
        chunk=1,
        selection="oracle_best",
        reference=[1.0],
        score_fn=bit_score,
    )
    assert values == [pytest.approx(1.30)]
    assert sources == ["far"]
    assert cast(list[dict[str, Any]], audit["chunks"])[0]["criterion"].startswith("Gray-bit")


def test_oracle_skips_a_winning_delay_when_no_gray_word_exists():
    estimates: dict[str, list[float | None]] = {"erased": [1.0], "usable": [1.2]}

    def bit_score(index, value, reference):
        del index, reference
        if value == pytest.approx(1.0):
            return EveScore(0.5, 2, False, "guard-band erasure", (0, 0), None)
        return EveScore(2.0, 2, True, "usable", (0, 0), (1, 1))

    values, sources, _ = combine_intervals(
        estimates,
        profiles=1,
        chunk=1,
        selection="oracle_best",
        reference=[1.0],
        score_fn=bit_score,
    )
    assert values == [pytest.approx(1.2)]
    assert sources == ["usable"]


def test_glue_keeps_a_finite_method_choice_when_no_gray_word_exists():
    estimates: dict[str, list[float | None]] = {"cdf_not_ready": [1.0], "missing": [None]}

    def bit_score(index, value, reference):
        del index, reference
        return EveScore(
            1.0,
            2,
            False,
            (
                "Eve CDF is not ready; no quantizable Gray word"
                if value is not None
                else "no finite delay estimate"
            ),
            (0, 0),
            None,
        )

    values, sources, _ = combine_intervals(
        estimates,
        profiles=1,
        chunk=1,
        selection="oracle_best",
        reference=[1.0],
        score_fn=bit_score,
    )
    assert values == [pytest.approx(1.0)]
    assert sources == ["cdf_not_ready"]


def test_three_methods_can_beat_any_two_of_them():
    """The set is the point, not a pair.

    Each method owns one chunk and is wrong on the others, so only running
    all three recovers the whole sequence -- which is exactly the worst case
    a secrecy claim has to survive.
    """
    estimates: dict[str, list[float | None]] = {
        "transcript_aligned": [1.0, 9.0, 9.0],
        "spacing_scaled": [9.0, 2.0, 9.0],
        "rank_delay_regression": [9.0, 9.0, 3.0],
    }
    reference: list[float | None] = [1.0, 2.0, 3.0]
    values, sources, _ = combine_intervals(
        estimates,
        profiles=3,
        chunk=1,
        selection="oracle_best",
        reference=reference,
    )
    assert values == reference
    assert sources == [
        "transcript_aligned",
        "spacing_scaled",
        "rank_delay_regression",
    ]
    for dropped in estimates:
        subset = {k: v for k, v in estimates.items() if k != dropped}
        partial, _, _ = combine_intervals(
            subset,
            profiles=3,
            chunk=1,
            selection="oracle_best",
            reference=reference,
        )
        assert partial != reference


def test_a_missed_profile_is_scored_as_a_miss_not_skipped():
    """A method covering one profile of four cannot win the chunk on it.

    Otherwise a chunk is decided by the single profile a nearly blind method
    happened to answer, while the fill from the others does the real work
    and the label says the opposite.
    """
    estimates: dict[str, list[float | None]] = {
        "transcript_aligned": [1.0, None, None, None],
        "spacing_scaled": [1.4, 1.4, 1.4, 1.4],
    }
    reference: list[float | None] = [1.0, 1.5, 1.5, 1.5]
    values, sources, _ = combine_intervals(
        estimates,
        profiles=4,
        chunk=4,
        selection="oracle_best",
        reference=reference,
    )
    assert sources[0] == "spacing_scaled"
    assert values[0] == pytest.approx(1.4)


def test_self_consistency_needs_nothing_of_alice():
    """The rule Eve can actually run: coverage first, then agreement.

    The aligned method answers one profile of four and the other two agree
    with each other throughout, so the chunk keeps one of those -- decided
    with no sight of Alice at all.
    """
    estimates: dict[str, list[float | None]] = {
        "transcript_aligned": [40.0, None, None, None],
        "spacing_scaled": [2.0, 2.0, 2.0, 2.0],
        "rank_delay_regression": [2.1, 1.9, 2.0, 2.05],
    }
    values, sources, _ = combine_intervals(
        estimates,
        profiles=4,
        chunk=4,
        selection="self_consistency",
        reference=None,
        spacing=2.0,
    )
    assert "transcript_aligned" not in sources
    assert all(value is not None for value in values)


def test_the_oracle_glue_beats_every_method_on_its_own():
    """End to end over a noisy draw, which is the claim that matters.

    Not a theorem: filling a hole in the winning chunk from a losing method
    can in principle drag that profile past where a miss would have scored.
    It does not happen at any realistic error ratio, and the point of the
    mode is that the glued sequence is the strongest reading of this
    adversary, not a bound proved chunk by chunk.
    """
    rng = np.random.default_rng(11)
    reference = list(rng.uniform(1.0, 5.0, 24))
    estimates: dict[str, list[float | None]] = {
        "transcript_aligned": [
            value + float(rng.normal(0.0, 0.4)) if index % 3 else None
            for index, value in enumerate(reference)
        ],
        "spacing_scaled": [
            value + float(rng.normal(0.0, 1.1)) for value in reference
        ],
        "rank_delay_regression": [
            value + float(rng.normal(0.0, 0.7)) for value in reference
        ],
    }
    glued, _, _ = combine_intervals(
        estimates,
        profiles=24,
        chunk=4,
        selection="oracle_best",
        reference=reference,
    )

    def error(values):
        return sum(
            abs(value - truth) if value is not None else abs(truth)
            for value, truth in zip(values, reference, strict=True)
        )

    assert error(glued) <= min(error(v) for v in estimates.values())


def test_a_step_that_never_reconciled_gives_transcript_eve_nothing():
    alice = _peaks([1.0, 2.0, 3.0], [0.98, 0.95, 0.93])
    bob = _peaks([1.0, 2.0, 3.0], [0.97, 0.96, 0.92])
    event = _reconcile(alice, bob)
    config = GeneratorConfig()
    assert (
        eve_intervals(
            observed=_eve_snapshot(alice, bob),
            published_alice=event.published_alice,
            published_bob=event.published_bob,
            delivered=False,
            eve=config.eve,
            mpc=config.mpc,
        )
        == []
    )


def test_confidence_matching_reproduces_plain_numbering_when_it_holds():
    """It must cost nothing in the case where position was already right."""
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.95, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    observed = _eve_snapshot(alice, bob)
    assert confidence_matched_delays(
        observed, event.published_alice, MPCConfig()
    ) == {0: 1.0, 1: 2.0, 2: 5.0, 3: 9.0}


def test_confidence_matching_absorbs_a_peak_only_eve_detected():
    """Her own confidence earns its keep here and nowhere else.

    A weak false detection ahead of the first real path costs her every
    index if she trusts position. Alice's confidences are published at every
    rank, her own detector scores her peaks the same way, so the alignment
    gaps the spurious one instead of letting it consume a rank.
    """
    delays = [1.0, 2.0, 5.0, 9.0]
    alice = _peaks(delays, [0.98, 0.95, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.94, 0.92])
    event = _reconcile(alice, bob)
    spurious = _peaks(
        [-1.0, 1.0, 2.0, 5.0, 9.0], [0.15, 0.97, 0.96, 0.94, 0.92]
    )
    observed = _eve_snapshot(alice, bob, own=spurious)

    assert confidence_matched_delays(
        observed, event.published_alice, MPCConfig()
    ) == {0: 1.0, 1: 2.0, 2: 5.0, 3: 9.0}

    truth = [item.alice_dtau_s for item in adjacent_intervals(event)]
    by_confidence = transcript_aligned_intervals(
        observed,
        event.published_alice,
        event.published_bob,
        mpc=MPCConfig(),
        observation="detected_peaks",
        match="confidence",
    )
    by_rank = transcript_aligned_intervals(
        observed,
        event.published_alice,
        event.published_bob,
        mpc=MPCConfig(),
        observation="detected_peaks",
        match="rank",
    )
    assert by_confidence == truth
    assert by_rank != truth


def test_a_raw_cir_receiver_falls_back_to_matching_by_number():
    """CIR paths carry no confidence, so there is nothing to align on."""
    delays = [1.0, 2.0, 5.0]
    alice = _peaks(delays, [0.98, 0.95, 0.93])
    bob = _peaks(delays, [0.97, 0.96, 0.92])
    event = _reconcile(alice, bob)
    observed = Snapshot(
        "eve",
        0,
        0.0,
        0.0,
        np.asarray([0.0, 0.0, 0.0]),
        alice,
        bob,
        link_a_to_b=LinkContext(
            cir=ChannelCIR(
                delays_s=np.asarray([1.0, 2.0, 5.0]),
                gains=np.asarray([1 + 0j, 1 + 0j, 1 + 0j], dtype=np.complex64),
            )
        ),
    )
    for match in ("rank", "confidence"):
        assert transcript_aligned_intervals(
            observed,
            event.published_alice,
            event.published_bob,
            mpc=MPCConfig(),
            observation="own_cir",
            match=match,
        ) == [1.0, 3.0]


def _eve_asymmetry_session(length: int = 200) -> SessionInput:
    """Alice rejects a middle peak that Eve's own receiver sees clearly."""
    rng = np.random.default_rng(11)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray(
                [
                    0.0,
                    3.0 + 0.5 * np.sin(time_idx * 0.2),
                    8.0 + np.sin(time_idx * 0.13),
                    15.0 + 0.7 * np.cos(time_idx * 0.17),
                    22.0 + 0.4 * np.sin(time_idx * 0.31),
                ]
            )
            * 1e-9
        )
        snapshots.append(
            Snapshot(
                "eve-asymmetry",
                time_idx,
                time_idx * 0.5,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(
                    base + rng.normal(0, 0.02e-9, base.size),
                    [0.97, 0.97, 0.02, 0.97, 0.97],
                ),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.97] * 5),
            )
        )
    return SessionInput("eve-asymmetry", "trajectory-0", "base-0", snapshots)


def _eve_spurious_session(length: int = 200) -> SessionInput:
    """Eve's receiver invents one weak peak ahead of the first real path."""
    rng = np.random.default_rng(11)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray(
                [
                    0.0,
                    3.0 + 0.5 * np.sin(time_idx * 0.2),
                    8.0 + np.sin(time_idx * 0.13),
                    15.0 + 0.7 * np.cos(time_idx * 0.17),
                    22.0 + 0.4 * np.sin(time_idx * 0.31),
                ]
            )
            * 1e-9
        )
        own = np.concatenate(
            ([-1.0e-9], base + rng.normal(0, 0.02e-9, base.size))
        )
        snapshots.append(
            Snapshot(
                "eve-spurious",
                time_idx,
                time_idx * 0.5,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.97] * 5),
                _peaks(own, [0.15] + [0.97] * 5),
            )
        )
    return SessionInput("eve-spurious", "trajectory-0", "base-0", snapshots)


def _eve_bdr(
    attack: EveAttackMode,
    follow_distance_m: float,
    session: SessionInput | None = None,
) -> float:
    config = GeneratorConfig(seed=7)
    # Manual, so the symbol shape is held still. These tests measure an
    # *attack* -- whether Eve's ordinals line up with Alice's -- and the
    # numbers they assert are bit disagreement rates, which move with the
    # symbol width whatever the attack does. Under the adaptive
    # controller the width is chosen from the run's own feedback, so a
    # colocated Eve's 0.09 becomes 0.13 on wider symbols without her
    # alignment having changed at all. Pinning the quantizer keeps the
    # assertion attributable to the thing under test.
    config.adaptation.mode = "manual"
    config.distribution.min_samples_per_profile = 5
    config.quantization.guard_band_fraction = 0.0
    config.quantization.min_samples_per_bin = 1
    # The walk moves slowly, so the novelty gate would thin the symbols the
    # disagreement rate is measured over; the attack is the subject here.
    config.quantization.novelty_gate = False
    config.ldpc.target_raw_bits_per_block = 64
    config.ldpc.minimum_raw_bits_per_block = 32
    config.security.run_nist = False
    config.security.min_eve_comparisons = 8
    config.eve.attack_modes = (attack,)
    session = session or _eve_asymmetry_session()
    if follow_distance_m > 0.0:
        config.eve.geometry = "own_walk"
        session = _with_parallel_eve(session, follow_distance_m)
    result = run_experiment([session], config)
    return cast(float, result.sessions[0].security.raw_bdr_ae)


def _with_parallel_eve(session: SessionInput, offset_m: float) -> SessionInput:
    """Eve walking beside Bob, ``offset_m`` off his track, at his instants.

    Her channel is the walk's own snapshot ``offset_m`` of path earlier --
    what a receiver that far from Bob sees on a channel that decorrelates
    over metres. Her *position* is beside him, so ``eve_sources`` pairs each
    of his steps with hers at the same instant: the distance is what
    protects the key, not a replay of an older channel.
    """
    bob = session.snapshots
    distances = np.asarray([snap.distance_m for snap in bob])
    eve = []
    for snap in bob:
        source = int(
            np.clip(
                np.searchsorted(distances, snap.distance_m - offset_m),
                0,
                len(bob) - 1,
            )
        )
        eve.append(
            replace(
                bob[source],
                time_idx=snap.time_idx,
                elapsed_s=snap.elapsed_s,
                distance_m=snap.distance_m,
                mobile_position=np.asarray(snap.mobile_position, dtype=float)
                + np.asarray([0.0, offset_m, 0.0]),
            )
        )
    return replace(session, eve_snapshots=eve)


def test_a_colocated_transcript_eve_recovers_the_raw_stream():
    """The measurement the old attack was getting wrong.

    Standing on top of the mobile, Eve holds essentially Alice's own channel
    and the transcript that says which peaks were kept -- she should have the
    raw bits. The independent attack reported ~0.5 disagreement for exactly
    this eavesdropper, which is not secrecy: it is her ordinals sitting one
    register off Alice's because of the peak Alice rejected.
    """
    assert _eve_bdr("transcript_aligned", 0.0) < 0.10
    assert _eve_bdr("independent_ordinal", 0.0) > 0.35


def test_confidence_matching_survives_a_detector_that_disagrees():
    """End to end, the case that separates the two interception modes.

    Matching by number reports ~0.5 disagreement for an Eve holding the
    mobile's own channel -- the false-security reading again, this time
    caused by her own spurious detection rather than a rejected peak.
    """
    spurious = _eve_spurious_session()
    assert _eve_bdr("transcript_confidence_aligned", 0.0, spurious) < 0.10
    assert _eve_bdr("transcript_aligned", 0.0, spurious) > 0.35
    assert _eve_bdr("transcript_confidence_aligned", 5.0, spurious) > 0.25


def test_distance_still_protects_the_key_against_the_stronger_eve():
    """The stronger attack must not be strong regardless of geometry.

    If it were, it would be measuring a bookkeeping artifact rather than the
    channel -- the same failure in the other direction.
    """
    assert _eve_bdr("transcript_aligned", 5.0) > 0.25


def _synthetic_session(seed: int = 4) -> SessionInput:
    rng = np.random.default_rng(seed)
    snapshots = []
    for time_idx in range(48):
        base = (
            np.asarray(
                [
                    0.0,
                    3.0 + 0.5 * np.sin(time_idx * 0.2),
                    8.0 + np.sin(time_idx * 0.13),
                    15.0 + 0.7 * np.cos(time_idx * 0.17),
                ]
            )
            * 1e-9
        )
        alice = _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.97] * 4)
        bob = _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.96] * 4)
        snapshots.append(
            Snapshot(
                "synthetic",
                time_idx,
                time_idx * 0.5,
                time_idx * 1.0,
                np.asarray([time_idx, 0.0, 0.0]),
                alice,
                bob,
            )
        )
    return SessionInput("synthetic", "trajectory-0", "base-0", snapshots)


def _confidence_skew_session() -> SessionInput:
    snapshots = []
    for time_idx in range(12):
        delays = np.asarray([0.0, 3.0, 8.0]) * 1e-9
        snapshots.append(
            Snapshot(
                "confidence-skew",
                time_idx,
                float(time_idx),
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(delays, [0.55, 0.99, 0.99]),
                _peaks(delays + 0.01e-9, [0.55, 0.99, 0.99]),
            )
        )
    return SessionInput("confidence-skew", "trajectory-0", "base-0", snapshots)


def test_ordinal_profile_sample_counts_cannot_overtake_earlier_profiles():
    config = GeneratorConfig(seed=123)
    # This is a regression for the fixed schema-1.5 profile path. Automatic
    # mode intentionally pools sparse neighbouring profiles.
    config.adaptation.mode = "manual"
    config.distribution.min_samples_per_profile = 3
    config.quantization.minimum_interval_confidence = 0.80
    config.quantization.guard_band_fraction = 0.0
    config.quantization.min_samples_per_bin = 1
    # The fixture's delays never move, which the novelty gate would stop
    # after one symbol -- and would stop adding to the CDF, which is the
    # count this test is about.
    config.quantization.novelty_gate = False
    config.ldpc.target_raw_bits_per_block = 64
    config.ldpc.minimum_raw_bits_per_block = 32
    config.security.run_nist = False
    config.eve.enabled = False
    result = run_experiment([_confidence_skew_session()], config).sessions[0]
    counts = [profile.sample_count_alice for profile in result.profiles]
    assert counts == sorted(counts, reverse=True)
    assert counts == [12, 12]
    assert result.profiles[0].raw_bits_generated == 0
    assert result.profiles[1].raw_bits_generated > 0
    assert all(profile.state_history for profile in result.profiles)


@pytest.mark.parametrize(
    "eve_mode", ["known_ab_distributions", "own_distribution"]
)
def test_generator_modes_are_reproducible(eve_mode):
    config = GeneratorConfig(seed=123)
    config.distribution.min_samples_per_profile = 6
    config.quantization.min_samples_per_bin = 1
    config.quantization.max_bits_per_profile = 2
    config.ldpc.target_raw_bits_per_block = 32
    config.ldpc.minimum_raw_bits_per_block = 12
    config.ldpc.shortened_final_block = True
    config.security.run_nist = False
    config.eve.distribution_mode = eve_mode
    first = run_experiment([_synthetic_session()], config).sessions[0]
    second = run_experiment([_synthetic_session()], config).sessions[0]
    assert np.array_equal(first.raw_alice, second.raw_alice)
    assert np.array_equal(first.reconciled_bob, second.reconciled_bob)
    assert [item.current_bits for item in first.profiles] == [
        item.current_bits for item in second.profiles
    ]
    accepted_bits = sum(
        block.n for block in first.ldpc_blocks if block.confirmation_ok
    )
    assert first.reconciled_alice.size == accepted_bits
    if accepted_bits:
        assert first.security.post_ldpc_bdr_ab == 0.0


def test_results_rt_path_layout_and_side_mapping():
    dataset = Path("output_data/dataset/results_rt_path_5.parquet")
    model = Path("output_data/models/rt_weight_2.ubj")
    if not dataset.exists() or not model.exists():
        pytest.skip("project integration dataset is not available")
    sessions = load_sessions(
        dataset,
        model,
        row_indices=[0],
        max_time_idx=1,
    )
    assert len(sessions) == 3
    assert all(len(session.snapshots) == 2 for session in sessions)
    assert {session.trajectory_id for session in sessions} == {
        "trajectory-0",
        "trajectory-1",
        "trajectory-2",
    }
    assert all(
        session.transmitter_id == "base-station-0" for session in sessions
    )
    assert sessions[0].snapshots[0].source_time_idx == 0
    assert sessions[1].snapshots[0].source_time_idx == 300
    assert sessions[2].snapshots[0].source_time_idx == 600
    assert "Alice" in sessions[0].provenance["side_mapping"]["side_1"]
    candidates = [
        peak
        for session in sessions
        for snapshot in session.snapshots
        for peak in snapshot.alice_candidates + snapshot.bob_candidates
    ]
    assert candidates
    assert all(np.isfinite(peak.amplitude) for peak in candidates)
    assert all(peak.oracle_label != 2 for peak in candidates)


def test_lost_oracle_row_is_excluded_before_xgboost():
    dataset = Path("output_data/dataset/results_rt_path_5.parquet")
    model = Path("output_data/models/rt_weight_2.ubj")
    if not dataset.exists() or not model.exists():
        pytest.skip("project integration dataset is not available")
    sessions = load_sessions(
        dataset,
        model,
        row_indices=[4],
        max_time_idx=61,
    )
    target = next(
        session
        for session in sessions
        if session.trajectory_id == "trajectory-1"
    )
    bob = target.snapshots[61].bob_candidates
    assert not any(abs(peak.delay_s * 1e9 - 2582.565) < 0.01 for peak in bob)
    assert all(peak.oracle_label != 2 for peak in bob)


# --- Dataset listing, trajectory selection and data filters -----------------

INTEGRATION_DATASET = Path("output_data/dataset/results_rt_path_5.parquet")
INTEGRATION_MODEL = Path("output_data/models/rt_weight_2.ubj")


def _require_integration_inputs():
    if not INTEGRATION_DATASET.exists() or not INTEGRATION_MODEL.exists():
        pytest.skip("project integration dataset is not available")


def test_dataset_listing_finds_directory_datasets(tmp_path):
    # ResultsSaver writes a dataset as a *directory* of batch parts, so a
    # file-only listing would show an empty picker on a real install.
    (tmp_path / "run_a.parquet").mkdir()
    (tmp_path / "run_a.parquet" / "batch_0000.parquet").write_bytes(b"")
    (tmp_path / "run_b.parquet").write_bytes(b"")
    (tmp_path / "run_b.parquet.manifest.json").write_text("{}")
    (tmp_path / "notes.txt").write_text("ignored")
    assert [path.name for path in list_datasets(tmp_path)] == [
        "run_a.parquet",
        "run_b.parquet",
    ]


def test_dataset_listing_tolerates_a_missing_folder(tmp_path):
    assert list_datasets(tmp_path / "absent") == []


def test_trajectory_specs_describe_every_segment():
    _require_integration_inputs()
    info = inspect_dataset(INTEGRATION_DATASET)
    assert len(info.trajectories) == 18  # 6 rows x 3 concatenated walks
    first = info.trajectories[0]
    assert (first.row_idx, first.trajectory_id, first.start) == (0, 0, 0)
    starts = [item.start for item in info.trajectories if item.row_idx == 0]
    assert starts == [0, 300, 600]
    assert first.key == "0:0"
    assert first.session_id == "row-0/bs-0/trajectory-0"
    assert "trajectory 0" in first.label and "300 points" in first.label
    # Every trajectory of one row shares its base station.
    assert {item.base_station for item in info.trajectories} == {0, 1, 2}


def test_selecting_one_trajectory_excludes_its_row_mates():
    _require_integration_inputs()
    info = inspect_dataset(INTEGRATION_DATASET)
    chosen = select_trajectories(info, trajectory_keys=["0:1"])
    assert [item.key for item in chosen] == ["0:1"]
    # The older whole-row selection still resolves to all of that row's walks.
    assert [
        item.key for item in select_trajectories(info, row_indices=[0])
    ] == [
        "0:0",
        "0:1",
        "0:2",
    ]


def test_load_sessions_honours_individual_trajectory_keys():
    _require_integration_inputs()
    sessions = load_sessions(
        INTEGRATION_DATASET,
        INTEGRATION_MODEL,
        trajectory_keys=["0:1", "4:2"],
        points_per_trajectory=4,
    )
    assert [session.session_id for session in sessions] == [
        "row-0/bs-0/trajectory-1",
        "row-4/bs-2/trajectory-2",
    ]
    assert all(len(session.snapshots) == 4 for session in sessions)
    # The point budget is local to each walk, so the loaded range starts at
    # that walk's own offset in the concatenated axis.
    assert sessions[0].snapshots[0].source_time_idx == 300
    assert sessions[1].snapshots[0].source_time_idx == 600
    assert sessions[0].provenance["source_time_range"] == [300, 303]
    assert sessions[0].provenance["trajectory_key"] == "0:1"


def test_link_snr_uses_the_per_measurement_column():
    _require_integration_inputs()
    session = load_sessions(
        INTEGRATION_DATASET,
        INTEGRATION_MODEL,
        trajectory_keys=["0:0"],
        points_per_trajectory=3,
    )[0]
    values = [snapshot.link_a_to_b.snr_db for snapshot in session.snapshots]
    # `signal_channelizer.snr` is the run-level dB-domain mean (1.6 dB here);
    # the measurements themselves sit near 37.5 dB and are not constant.
    assert all(value > 20.0 for value in values)
    assert len(set(values)) > 1


def test_frame_filter_narrows_the_slice_and_keeps_both_duplex_sides():
    _require_integration_inputs()
    info = inspect_dataset(INTEGRATION_DATASET)
    columns = info.column_names
    bounds = (
        pl.scan_parquet(INTEGRATION_DATASET)
        .select(
            pl.col("signal_snr").min().alias("lo"),
            pl.col("signal_snr").max().alias("hi"),
        )
        .collect()
        .row(0)
    )
    cut = float(bounds[0]) + 0.5 * (float(bounds[1]) - float(bounds[0]))
    selections: dict[str, FilterSelection] = {"snr": {"min": cut, "max": float(bounds[1])}}

    def frame_filter(lazy):
        return keep_whole_experiments(
            apply_param_filters(lazy, selections), columns, len(info.sides)
        )

    filtered = load_sessions(
        INTEGRATION_DATASET,
        INTEGRATION_MODEL,
        trajectory_keys=["0:0"],
        points_per_trajectory=60,
        frame_filter=frame_filter,
        filter_summary=selections,
    )[0]
    unfiltered = load_sessions(
        INTEGRATION_DATASET,
        INTEGRATION_MODEL,
        trajectory_keys=["0:0"],
        points_per_trajectory=60,
    )[0]
    assert 0 < len(filtered.snapshots) <= len(unfiltered.snapshots)
    # A per-measurement filter can cut one duplex side loose; every surviving
    # snapshot must still carry both.
    assert all(
        snapshot.alice_candidates and snapshot.bob_candidates
        for snapshot in filtered.snapshots
    )
    assert filtered.provenance["data_filters"] == selections


def test_trajectory_availability_counts_only_surviving_points():
    _require_integration_inputs()
    info = inspect_dataset(INTEGRATION_DATASET)
    columns = info.column_names
    unfiltered = trajectory_availability(INTEGRATION_DATASET, info)
    # Nothing removed: every declared walk still has all of its time steps.
    assert unfiltered == {item.key: item.count for item in info.trajectories}

    bounds = (
        pl.scan_parquet(INTEGRATION_DATASET)
        .select(
            pl.col("signal_snr").min().alias("lo"),
            pl.col("signal_snr").max().alias("hi"),
        )
        .collect()
        .row(0)
    )
    cut = float(bounds[0]) + 0.9 * (float(bounds[1]) - float(bounds[0]))
    selections: dict[str, FilterSelection] = {"snr": {"min": cut, "max": float(bounds[1])}}

    def frame_filter(lazy):
        return keep_whole_experiments(
            apply_param_filters(lazy, selections), columns, len(info.sides)
        )

    counts = trajectory_availability(
        INTEGRATION_DATASET, info, frame_filter=frame_filter
    )
    assert set(counts) == set(unfiltered)
    assert all(counts[key] <= unfiltered[key] for key in counts)
    # This cut empties at least one walk, which is the case the selection
    # widget must stop offering.
    assert any(value == 0 for value in counts.values())
    assert any(value > 0 for value in counts.values())

    # A walk the count calls empty really does load nothing, and one it calls
    # non-empty loads exactly the time steps it promised.
    empty_key = next(key for key, value in counts.items() if value == 0)
    with pytest.raises(ValueError, match="selected dataset slice is empty"):
        load_sessions(
            INTEGRATION_DATASET,
            INTEGRATION_MODEL,
            trajectory_keys=[empty_key],
            frame_filter=frame_filter,
        )
    live_key = max(counts, key=cast(Callable[[str], int], counts.get))
    session = load_sessions(
        INTEGRATION_DATASET,
        INTEGRATION_MODEL,
        trajectory_keys=[live_key],
        frame_filter=frame_filter,
    )[0]
    assert len(session.snapshots) == counts[live_key]


def test_load_sessions_rejects_an_empty_trajectory_selection():
    _require_integration_inputs()
    with pytest.raises(ValueError, match="no trajectory is selected"):
        load_sessions(
            INTEGRATION_DATASET, INTEGRATION_MODEL, trajectory_keys=[]
        )


# --- Figures ----------------------------------------------------------------


def _reconciled_session(seed: int = 4, *, guard_band: bool = False):
    config = GeneratorConfig(seed=seed)
    # Soft decoding (the default) replaces the guard band; a test about
    # the band itself has to ask for the erasure rule back.
    config.ldpc.soft_decoding = not guard_band
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.ldpc.target_raw_bits_per_block = 32
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    return run_experiment([_synthetic_session(seed)], config).sessions[0]


def test_the_run_records_both_of_eves_estimates_and_the_glue():
    """The views read the record instead of re-deriving the attack.

    Every profile of every step must carry a source label, empty ones
    included, or a chart that indexes by profile silently shifts.
    """
    session = _reconciled_session()
    assert eve_hybrid_selections(GeneratorConfig().eve.hybrid_selection) == (
        "oracle_best",
        "self_consistency",
        "mobile_replay",
    )
    assert session.active_eve_selection == "oracle_best"
    assert set(session.eve_strategy_results) == {
        "oracle_best",
        "self_consistency",
        "mobile_replay",
    }
    oracle_bits = session.eve_strategy_results["oracle_best"]
    realistic_bits = session.eve_strategy_results["self_consistency"]
    assert oracle_bits.raw_eve_aligned.size == session.raw_alice.size
    assert realistic_bits.raw_eve_aligned.size == session.raw_alice.size
    assert oracle_bits.reconciled_eve.size == session.reconciled_alice.size
    assert realistic_bits.reconciled_eve.size == session.reconciled_alice.size
    assert (
        oracle_bits.security.raw_bdr_ae != realistic_bits.security.raw_bdr_ae
    )
    realistic_session = viz.eve_strategy_session_view(
        session, "self_consistency"
    )
    assert realistic_session.active_eve_selection == "self_consistency"
    assert realistic_session.security is realistic_bits.security
    assert realistic_session.raw_eve is realistic_bits.raw_eve
    assert realistic_session.reconciled_eve is realistic_bits.reconciled_eve
    assert session.active_eve_selection == "oracle_best"
    for record in session.eve_observations:
        assert len(record.interval_source) == len(record.intervals_s)
        for value, source in zip(
            record.intervals_s, record.interval_source, strict=True
        ):
            assert (value is None) == (source == "none")
    assert any(record.interval_source for record in session.eve_observations)
    assert viz.has_eve_method_rows(session)

    rows = viz.eve_estimate_mix_rows(session)
    assert rows
    steps = len(session.eve_observations)
    for row in rows:
        counted = sum(
            value for key, value in row.items() if key != "profile_index"
        )
        assert counted <= steps
    assert cast(tuple[Any, ...], viz.eve_estimate_mix_figure(session).data)

    record = next(
        item for item in session.eve_observations if item.method_intervals_s
    )
    assert record.selection_mode == "oracle_best"
    assert set(record.selection_variants) == {
        "oracle_best",
        "self_consistency",
        "mobile_replay",
    }
    realistic = viz.eve_selection_view(record, "self_consistency")
    assert realistic is not record
    assert realistic.selection_mode == "self_consistency"
    assert (
        realistic.selection_chunks
        == record.selection_variants["self_consistency"]["selection_chunks"]
    )
    assert record.selection_mode == "oracle_best"
    event = next(
        item for item in session.mpc_events if item.time_idx == record.time_idx
    )
    figure = viz.eve_method_figure(record, event)
    names = [trace.name for trace in cast(tuple[Any, ...], figure.data)]
    assert names[:3] == [
        "Alice → selected Eve value",
        "Alice Δτ (reference)",
        "Bob Δτ (reader reference)",
    ]
    assert "Eve's bits wrong (share of the word)" in names
    rows = viz.eve_method_rows(record, event)
    assert len(rows) == len(record.intervals_s)
    assert {
        "public endpoints",
        "selected method",
        "Eve selected (ns)",
        "|Eve−Alice| (ns)",
        "Alice Gray bits",
        "Eve Gray bits",
        "why this value",
    } <= rows[0].keys()
    selection_rows = viz.eve_selection_rows(record)
    assert selection_rows
    assert "ranking" in selection_rows[0]

    # CIR & symbols has a dedicated profile/Δτ row.  It must include every
    # evaluated method, including direct methods that cannot honestly be
    # anchored to an absolute delay on Eve's CIR row.
    cir_method_specs = viz.eve_method_cir_trace_specs(session, record.time_idx)
    cir_method_names = {str(spec["name"]) for spec in cir_method_specs}
    assert {
        f"Eve method · {viz.attack_label(mode)}"
        for mode in record.method_intervals_s
    } <= cir_method_names
    cir = viz.cir_duplex_figure(session, record.time_idx, list(viz.CIR_LAYERS))
    assert any(
        str(trace.name).startswith("Eve method ·") for trace in cast(tuple[Any, ...], cir.data)
    )
    assert cir.layout.yaxis4.title.text == "Method output Δτ (ns)"
    guard_trace = next(
        spec
        for spec in cir_method_specs
        if str(spec["name"]).startswith("Eve guard-band hit")
    )
    assert guard_trace["marker"]["symbol"] == "circle-open"

    guard_hits = [
        (mode, profile)
        for mode, audits in record.method_quantizer_audit.items()
        for profile, audit in enumerate(audits)
        if audit.get("guard_band_hit")
    ]
    for mode, profile in guard_hits:
        assert record.method_bit_words[mode][profile] is not None

    # The endpoint chart must not imply that regression supplied a value
    # when a direct spacing estimate was the selected source.
    record.interval_source = ["spacing_scaled"] * len(record.intervals_s)
    rank_names = [
        trace.name for trace in cast(tuple[Any, ...], viz.eve_rank_delay_figure(record, event).data)
    ]
    assert not any("delay-vs-rank fit" in str(name) for name in rank_names)


def test_every_dtau_has_a_dynamic_eve_decision_diagram():
    session = _reconciled_session(guard_band=True)
    record = next(
        item
        for item in session.eve_observations
        if item.intervals_s
        and item.selection_chunks
        and any(word is not None for word in item.alice_bit_words)
    )
    event = next(
        item for item in session.mpc_events if item.time_idx == record.time_idx
    )
    config = GeneratorConfig(seed=4).as_dict()
    for profile in range(len(record.intervals_s)):
        svg = eve_dtau_decision_diagram(record, event, profile, config)
        assert ElementTree.fromstring(svg).tag.endswith("svg")
        assert f"Eve output Δτ{profile + 1}" in svg
        assert "Public transcript" in svg
        assert "Simulator audit — not on wire" in svg
        assert "Every enabled method runs" in svg
        assert "Chunk selector" in svg
        assert "SELECTED OUTPUT" in svg
        assert "INPUT ·" in svg
        assert "→ OUTPUT" in svg
        root = ElementTree.fromstring(svg)
        classes = [item.attrib.get("class") for item in root.iter()]
        assert classes.count("mini-algorithm-card") == len(
            record.method_intervals_s
        )
        assert classes.count("mini-algorithm-edge") >= 3 * len(
            record.method_intervals_s
        )
        assert classes.count("mini-algorithm-node") >= 4 * len(
            record.method_intervals_s
        )
        view_box = root.attrib["viewBox"].split()
        assert int(view_box[-1]) >= 1_000

    realistic = viz.eve_selection_view(record, "self_consistency")
    realistic_svg = eve_dtau_decision_diagram(realistic, event, 0, config)
    assert "selector does not see this" in realistic_svg
    assert "coverage + agreement among Eve estimates" in realistic_svg

    guard_record = next(
        item
        for item in session.eve_observations
        if any(
            audit.get("guard_band_hit")
            for audits in item.method_quantizer_audit.values()
            for audit in audits
        )
    )
    guard_profile = next(
        profile
        for audits in guard_record.method_quantizer_audit.values()
        for profile, audit in enumerate(audits)
        if audit.get("guard_band_hit")
    )
    guard_event = next(
        item
        for item in session.mpc_events
        if item.time_idx == guard_record.time_idx
    )
    guard_svg = eve_dtau_decision_diagram(
        guard_record, guard_event, guard_profile, config
    )
    assert "GUARD GUESS" in guard_svg
    assert "raw Gray guess retained" in guard_svg


def test_the_bit_ladder_puts_eve_on_alices_index_axis():
    """``raw_eve`` is the paired subset; its index is not Alice's.

    Drawing the two side by side compares unrelated bits. The ladder pads
    Eve to Alice's axis with blanks, so column *i* is the same interval in
    every row -- and the blanks must stay blank rather than becoming zeros,
    which would read as agreement she never had.
    """
    session = _reconciled_session()
    assert session.reconciled_eve.size == session.reconciled_alice.size
    assert session.final_eve.size == session.final_alice.size
    streams = viz.aligned_raw_streams(session)
    assert streams["Alice"].size == streams["Eve"].size
    assert np.array_equal(
        streams["Alice"].astype(int), session.raw_alice.astype(int)
    )
    present = streams["Eve"][np.isfinite(streams["Eve"])].astype(int)
    assert np.array_equal(present, session.raw_eve.astype(int))
    assert present.size < streams["Eve"].size or not np.any(
        ~np.isfinite(streams["Eve"])
    )

    counts = viz.raw_disagreement_summary(session, 0, streams["Alice"].size)
    alice = streams["Alice"]
    eve = streams["Eve"]
    seen = np.isfinite(alice) & np.isfinite(eve)
    assert counts["eve"] == int(np.sum(alice[seen] != eve[seen]))
    assert counts["eve_blank"] == int(np.sum(np.isfinite(alice) & ~seen))

    figure = viz.bit_ladder_figure(session, 0, 64)
    # One heatmap plus one legend swatch per state -- the blank included.
    # An empty cell is the state a reader is most likely to misread as
    # agreement, so it has to be named in the legend like the others.
    assert len(cast(tuple[Any, ...], figure.data)) == 1 + len(viz.BIT_STATES) + 1
    names = [str(trace.name) for trace in cast(tuple[Any, ...], figure.data)[1:]]
    assert names == [name for name, _ in viz.BIT_STATES] + [
        viz.BIT_BLANK_STATE[0]
    ]
    # Every comparison state names what it is compared against; the blank
    # is the one state that is not a comparison at all.
    assert all("Alice" in name for name, _ in viz.BIT_STATES)
    assert "no bit" in viz.BIT_BLANK_STATE[0]
    # The label carries the window's mismatch count after the party name.
    rows = [str(label).split(" · ")[:2] for label in cast(tuple[Any, ...], figure.data)[0].y]
    assert rows == [
        ["Raw", "Alice (reference)"],
        ["Raw", "Bob"],
        ["Raw", "Eve"],
        ["Reconciled", "Alice (reference)"],
        ["Reconciled", "Bob"],
        ["Reconciled", "Eve"],
        ["Final", "Alice (reference)"],
        ["Final", "Bob"],
        ["Final", "Eve"],
    ]

    # Hiding Eve is a layer switch, not a redraw of the comparison: the
    # remaining rows keep their stage, their order and their reference.
    without_eve = viz.bit_ladder_figure(session, 0, 64, include_eve=False)
    assert [str(label).split(" · ")[1] for label in cast(tuple[Any, ...], without_eve.data)[0].y] == [
        "Alice (reference)",
        "Bob",
    ] * 3


def _budget_walk_session(length: int = 200, seed: int = 5) -> SessionInput:
    """A walk whose channel moves fast enough to leave Eve behind.

    The other fixtures put Eve essentially on top of the mobile, which is
    the right stress test for the attacks and useless for the extraction
    budget: no positive budget means no group ever extracts, and a
    grouping test that only ever sees zeros proves nothing.
    """
    rng = np.random.default_rng(seed)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray(
                [
                    0.0,
                    3.0 + 2.5 * np.sin(time_idx * 0.9),
                    8.0 + 3.0 * np.sin(time_idx * 0.63),
                    15.0 + 2.7 * np.cos(time_idx * 0.77),
                    22.0 + 2.4 * np.sin(time_idx * 1.31),
                ]
            )
            * 1e-9
        )
        snapshots.append(
            Snapshot(
                "budget-walk",
                time_idx,
                time_idx * 0.5,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.97] * 5),
                _peaks(base + rng.normal(0, 0.02e-9, base.size), [0.97] * 5),
            )
        )
    return SessionInput("budget-walk", "trajectory-0", "base-0", snapshots)


def _budget_session(
    mode: PrivacyAmplificationMode,
    block_bits: int = 512,
    seed: int = 5,
    *,
    assumed_eve_bdr: float | None = None,
    follow_distance_m: float = 20.0,
    hybrid_selection: EveHybridSelections = "oracle_best",
    dependence_horizon: float | None = None,
    dependence_lag_unit: DependenceLagUnit | None = None,
    bit_window: int | None = None,
    pin_shape: bool = False,
    emission_lags: int | None = None,
):
    config = GeneratorConfig(seed=seed)
    # These tests are about the privacy-amplification *grouping* -- when a
    # group closes, what it can pay for, what it reports -- so the sizes
    # have to be the test's, not the controller's. That is what `pinned`
    # is for: the rest of the rule engine keeps adapting around them.
    config.adaptation.pinned = ("block_bits", "group_bits")
    if pin_shape:
        # Where the *stream's* structure is the subject rather than the
        # controller's choices, the quantizer has to be held still: which
        # lag carries the worst dependence is a property of how wide the
        # symbols are, and auto rewidens them from run to run. Manual is
        # the right way to freeze that -- pinning the width would freeze
        # it at the one-bit reference value, and a one-bit symbol has no
        # intra-symbol neighbours for the bit window to find.
        config.adaptation.mode = "manual"
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.ldpc.target_raw_bits_per_block = 128
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    config.security.min_eve_comparisons = 8
    config.eve.follow_distance_m = follow_distance_m
    config.eve.hybrid_selection = hybrid_selection
    if assumed_eve_bdr is not None:
        config.security.assumed_eve_bdr = assumed_eve_bdr
    if dependence_horizon is not None:
        config.security.dependence_horizon = dependence_horizon
    if dependence_lag_unit is not None:
        config.security.dependence_lag_unit = dependence_lag_unit
    if bit_window is not None:
        config.security.dependence_bit_window = bit_window
    if emission_lags is not None:
        config.security.dependence_emission_lags = emission_lags
    config.security.privacy_amplification_mode = mode
    config.security.privacy_amplification_block_bits = block_bits
    session = _budget_walk_session(seed=seed)
    if follow_distance_m > 0.0:
        # An Eve that far from Bob, on a walk of her own: the ideal
        # follower (distance 0) would hold his channel and his key.
        config.eve.geometry = "own_walk"
        session = _with_parallel_eve(session, follow_distance_m)
    return run_experiment([session], config).sessions[0]


def _last_confirmed_time(session) -> int:
    return max(
        block.end_time_idx
        for block in session.ldpc_blocks
        if block.confirmation_ok
    )


def test_parallel_sessions_are_bit_identical_to_sequential_execution():
    sessions = [
        _budget_walk_session(length=90, seed=5),
        _budget_walk_session(length=90, seed=7),
    ]
    for index, session in enumerate(sessions):
        session.session_id = f"parallel-{index}"

    config = GeneratorConfig()
    config.adaptation.mode = "auto"
    config.public_channel.mode = "ideal"
    config.security.run_nist = False
    config.distribution.min_samples_per_profile = 8
    config.quantization.min_samples_per_bin = 1
    config.ldpc.reconciliation_mode = "pooled"
    config.ldpc.target_raw_bits_per_block = 128
    config.ldpc.minimum_raw_bits_per_block = 12
    config.ldpc.shortened_final_block = True
    config.security.privacy_amplification_block_bits = 512

    sequential_config = deepcopy(config)
    sequential_config.compute.parallel_sessions = 1
    parallel_config = deepcopy(config)
    parallel_config.compute.parallel_sessions = 2
    sequential = run_experiment(sessions, sequential_config)
    parallel = run_experiment(sessions, parallel_config)

    for expected, actual in zip(
        sequential.sessions, parallel.sessions, strict=True
    ):
        assert np.array_equal(expected.raw_alice, actual.raw_alice)
        assert np.array_equal(
            expected.reconciled_alice, actual.reconciled_alice
        )
        assert np.array_equal(expected.final_alice, actual.final_alice)
        assert expected.bit_yield == actual.bit_yield


def test_a_session_wide_extraction_is_one_group_on_the_last_snapshot():
    """The behaviour the block mode replaces, kept reachable.

    Hashing the whole reconciled stream once can only credit the key at
    the end of the walk, which is what made the final key-rate curve a
    single spike with nothing under it.
    """
    session = _budget_session("session")
    assert len(session.privacy_groups) == 1
    group = session.privacy_groups[0]
    assert group.extractable_bits > 0
    assert group.reconciled_bits == session.reconciled_alice.size
    # The one group is confirmed by its tag on the last snapshot, so that
    # is when its key exists -- after the last confirmed block, never
    # before it.
    assert group.end_time_idx == session.session.snapshots[-1].time_idx
    assert group.end_time_idx >= _last_confirmed_time(session)
    credited = [
        (int(row["time_idx"]), int(row["final_bits"]))
        for row in session.kgr_rows
        if row["final_bits"]
    ]
    assert credited == [(group.end_time_idx, session.final_alice.size)]


def test_block_extraction_credits_key_material_along_the_walk():
    """Each group's bits exist at the snapshot that group closed on.

    A group is a contiguous run of confirmed LDPC blocks, so its bits are
    available as soon as the last of them is confirmed -- there is no
    reason to withhold them until the trajectory ends, and crediting them
    at the end is what hid the shape of the key rate.
    """
    session = _budget_session("block", block_bits=512)
    groups = session.privacy_groups
    assert len(groups) > 1
    # Credited along the walk: several groups extract, at their own ends.
    # Not necessarily every one -- a group holding a block that needed
    # re-coding pays both helpers, and may be left with nothing.
    assert sum(group.extractable_bits > 0 for group in groups) > 1
    assert [group.group_id for group in groups] == list(range(len(groups)))
    # Every confirmed block belongs to exactly one group, in order.
    confirmed = [
        block.block_id
        for block in session.ldpc_blocks
        if block.confirmation_ok
    ]
    assert [
        block_id for group in groups for block_id in group.block_ids
    ] == confirmed
    assert sum(group.reconciled_bits for group in groups) == (
        session.reconciled_alice.size
    )
    # Group ends are non-decreasing and the key is credited at each of them.
    ends = [group.end_time_idx for group in groups]
    assert ends == sorted(ends)
    credited = {
        int(row["time_idx"]): int(row["final_bits"])
        for row in session.kgr_rows
        if row["final_bits"]
    }
    for group in groups:
        if group.extractable_bits:
            assert credited[group.end_time_idx] >= group.extractable_bits
    assert sum(credited.values()) == session.final_alice.size
    assert session.final_alice.size == sum(
        group.extractable_bits for group in groups
    )
    assert np.array_equal(session.final_alice, session.final_bob)


def test_a_group_that_cannot_pay_its_overhead_extracts_nothing():
    """A deficit is never paid out of another group's surplus.

    Every group pays the extractor safety term and its own confirmation
    tags whatever its length, so a small group can cost more than its
    entropy. Letting that negative number into the session total would
    quietly shorten a key that other groups had honestly earned.
    """
    session = _budget_session("block", block_bits=128)
    groups = session.privacy_groups
    assert any(group.status == "ABORT" for group in groups)
    assert groups
    for group in groups:
        budget = (
            group.conditional_min_entropy_bits
            - group.total_leakage_bits
            - group.extractor_safety_bits
        )
        if group.status == "KEY_CONFIRMED":
            assert group.extractable_bits == int(np.floor(budget))
        else:
            assert group.extractable_bits == 0
    assert session.final_alice.size == sum(
        group.extractable_bits for group in groups
    )


def test_smaller_groups_deliver_bits_earlier_and_fewer_of_them():
    """The trade the group-size control makes, measured.

    The fixed costs do not shrink with the group, so this is the whole
    reason the size is a knob rather than a constant -- and the reason the
    default is not the smallest available.
    """
    whole = _budget_session("session")
    split = _budget_session("block", block_bits=512)
    assert len(split.privacy_groups) > len(whole.privacy_groups)
    assert split.final_alice.size <= whole.final_alice.size
    first_split = min(
        group.end_time_idx
        for group in split.privacy_groups
        if group.extractable_bits
    )
    assert first_split < whole.privacy_groups[0].end_time_idx


def test_the_budget_waterfall_lands_exactly_on_the_final_key():
    """The chart is the arithmetic, not an illustration of it.

    Its steps have to add up to the key that was actually extracted,
    including the write-off step that absorbs per-group flooring and any
    aborted group.
    """
    session = _budget_session("block", block_bits=512)
    totals = viz.bit_budget_totals(session)
    assert totals["reconciled"] == session.reconciled_alice.size
    assert totals["final"] == session.final_alice.size
    figure = viz.bit_budget_waterfall_figure(session)
    (trace,) = cast(tuple[Any, ...], figure.data)
    values = list(trace.y)
    # Every relative step plus the opening absolute equals the total.
    assert sum(values[:-1]) == pytest.approx(values[-1], abs=1e-6)
    assert values[-1] == pytest.approx(session.final_alice.size)
    # The charges are subtractions, never credits.
    assert all(value <= 0 for value in values[1:5])


def test_every_extraction_group_is_in_the_budget_ledger():
    session = _budget_session("block", block_bits=512)
    rows = viz.bit_budget_rows(session)
    assert len(rows) == len(session.privacy_groups)
    for row, group in zip(rows, session.privacy_groups, strict=True):
        assert row["Reconciled bits"] == group.reconciled_bits
        assert row["= Final bits"] == group.extractable_bits
        assert row["− Extractor safety"] == group.extractor_safety_bits
    figure = viz.bit_budget_group_figure(session)
    # Ceiling, estimate, cost, survivor, plus the closing-time row.
    assert len(cast(tuple[Any, ...], figure.data)) == 5


def test_the_party_budget_never_reads_the_eavesdropper():
    """The key length must not depend on which Eve was simulated.

    This is the whole point of the party basis. `BDR(A, E)` is measured
    against the simulator's copy of Eve's bits, so a budget built on it
    is a number no deployed pair of parties could arrive at -- and it
    moved with the attacker, which meant the "key length" was partly a
    statement about the eavesdropper's luck. Here two runs that differ
    *only* in Eve (a follower 20 m behind versus one on top of the
    mobile, and a different winner rule) have to agree on every term of
    the budget.
    """
    far = _budget_session("block", block_bits=512, follow_distance_m=20.0)
    near = _budget_session(
        "block",
        block_bits=512,
        follow_distance_m=0.5,
        hybrid_selection="self_consistency",
    )
    assert far.final_alice.size == near.final_alice.size > 0
    assert [group.extractable_bits for group in far.privacy_groups] == [
        group.extractable_bits for group in near.privacy_groups
    ]
    for a, b in zip(far.privacy_groups, near.privacy_groups, strict=True):
        assert a.conditional_min_entropy_bits == pytest.approx(
            b.conditional_min_entropy_bits
        )
        assert a.party_min_entropy_bits == pytest.approx(
            b.party_min_entropy_bits
        )
    # And the two runs did see different eavesdroppers, so the invariance
    # above is not two identical simulations agreeing with each other.
    assert far.security.measured_min_entropy_bits != pytest.approx(
        near.security.measured_min_entropy_bits
    )


def test_the_party_budget_is_built_from_the_parties_own_bits():
    """Every factor of the party H_min is reproducible from Alice's stream.

    Reproduced here from the reconciled bits and the two policy numbers
    alone -- no Eve array is touched, which is the property the field
    formula has to have.
    """
    session = _budget_session("block", block_bits=512, assumed_eve_bdr=0.4)
    config = session.security
    assert config.assumed_eve_bdr == pytest.approx(0.4)
    for group in session.privacy_groups:
        alice = np.asarray(group.alice_bits)
        assert group.reconciled_bits > 0
        members = [
            block
            for block in session.ldpc_blocks
            if block.block_id in group.block_ids
        ]
        # The dependence scan is part of the party formula, so it has to
        # be reproduced too -- including where each bit was measured,
        # which the mobile knows from its own motion.
        distance_by_time = {
            snapshot.time_idx: float(snapshot.distance_m)
            for snapshot in session.session.snapshots
        }
        positions = np.asarray(
            [
                distance_by_time[record.time_idx]
                for block in members
                for record in block.records
            ],
            dtype=np.float64,
        )
        lags = tuple(np.linspace(1.0 / 8, 1.0, 8))
        # The bit window defaults to the group's widest symbol, which is
        # what `bit_offset` counts.
        width = 1 + max(
            record.bit_offset for block in members for record in block.records
        )
        (
            expected_entropy,
            expected_per_bit,
            assumed,
            bias,
            worst_mi,
            worst_lag,
            worst_unit,
            adjacent_mi,
        ) = party_min_entropy(
            np.concatenate(
                [np.asarray(block.alice_bits) for block in members]
            ),
            group.reconciled_bits,
            0.4,
            0.80,
            positions,
            lags,
            tuple(range(1, width + 1)),
            # The same-slot scan: each bit's (profile, offset) key, paired
            # across the profile's next four emissions.
            np.asarray(
                [
                    record.profile_index * 64 + record.bit_offset
                    for block in members
                    for record in block.records
                ]
            ),
            (1, 2, 3, 4),
        )
        assert group.party_min_entropy_bits == pytest.approx(expected_entropy)
        assert group.conditional_min_entropy_bits == pytest.approx(
            expected_entropy
        )
        assert group.party_per_bit_entropy == pytest.approx(expected_per_bit)
        assert group.assumed_per_bit_entropy == pytest.approx(assumed)
        assert group.source_bias_per_bit_entropy == pytest.approx(bias)
        assert group.lag_one_mutual_information == pytest.approx(adjacent_mi)
        assert group.dependence_mutual_information == pytest.approx(worst_mi)
        assert group.dependence_worst_lag == pytest.approx(worst_lag)
        assert group.dependence_scan_unit == "metre"
        assert group.dependence_lag_unit == (
            "metre" if worst_unit == "position" else worst_unit
        )
        # The credited entropy per bit is the assumption capped by the
        # stream's own bias: a distant Eve cannot manufacture entropy a
        # biased quantizer never produced.
        assert group.party_per_bit_entropy == pytest.approx(min(assumed, bias))
        del alice


def test_a_generous_eve_assumption_is_reported_as_violated():
    """The measured estimate becomes a check instead of an input.

    Alice and Bob cannot measure Eve, so the party basis makes them
    declare a bound -- and the simulation's job is then to say whether the
    bound held. Assuming perfect decorrelation against an Eve who is
    correlated has to be flagged, with the excess quantified, and the
    safety factor must not be able to paper over it (it multiplies both
    estimates and cancels).
    """
    generous = _budget_session(
        "block", block_bits=512, assumed_eve_bdr=0.5, follow_distance_m=0.5
    )
    assert generous.security.assumption_violated_groups > 0
    assert generous.security.over_credited_bits > 0.0
    for group in generous.privacy_groups:
        if group.assumption_violated:
            assert group.party_per_bit_entropy > group.measured_per_bit_entropy
            assert group.over_credited_bits == pytest.approx(
                group.party_min_entropy_bits - group.measured_min_entropy_bits
            )
    # Declaring what the run actually measured clears the check.
    measured_bdr = min(
        group.measured_eve_bdr for group in generous.privacy_groups
    )
    honest = _budget_session(
        "block",
        block_bits=512,
        # Clamped: a 0.5 m Eve now holds nearly Bob's own channel, so what
        # she measurably achieved can sit within 0.05 of zero.
        assumed_eve_bdr=max(round(measured_bdr - 0.05, 2), 0.0),
        follow_distance_m=0.5,
    )
    assert honest.security.assumption_violated_groups == 0
    assert honest.security.over_credited_bits == pytest.approx(0.0)
    assert honest.final_alice.size < generous.final_alice.size


def test_a_party_group_is_never_refused_for_want_of_eve_comparisons():
    """`min_eve_comparisons` cannot reach the party budget.

    Aborting a group because the *eavesdropper* was not overheard often
    enough would put her back into the key length by the back door: an
    Eve who simply says nothing would shorten the parties' key.
    """
    config = GeneratorConfig(seed=5)
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.ldpc.target_raw_bits_per_block = 128
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    config.security.privacy_amplification_mode = "block"
    config.security.privacy_amplification_block_bits = 512
    config.security.min_eve_comparisons = 10**9
    config.eve.follow_distance_m = 20.0
    session = run_experiment([_budget_walk_session(seed=5)], config).sessions[
        0
    ]
    assert session.final_alice.size > 0
    assert all(
        "Alice/Eve comparisons" not in group.reason
        for group in session.privacy_groups
    )
    # Nothing is checkable at that threshold, so nothing is claimed --
    # neither "held" nor "violated".
    assert session.security.assumption_violated_groups == 0
    assert session.security.assumption_checked_groups == 0
    assert viz.bit_budget_totals(session)["comparable_groups"] == 0
    assert all(
        row["Assumption held"] == "not checked"
        for row in viz.bit_budget_rows(session)
    )


def test_the_budget_ledger_states_both_estimates_and_the_verdict():
    session = _budget_session("block", block_bits=512)
    rows = viz.bit_budget_rows(session)
    assert rows
    for row, group in zip(rows, session.privacy_groups, strict=True):
        assert row["Basis"] == "parties"
        assert row["Assumed A/E BDR"] == pytest.approx(group.assumed_eve_bdr)
        assert row["Assumption held"] == (
            "not checked"
            if not group.assumption_checked
            else "no"
            if group.assumption_violated
            else "yes"
        )
        assert row["H_min used"] == pytest.approx(
            round(group.party_min_entropy_bits, 1)
        )
    figure = viz.entropy_assumption_figure(session)
    # Credited, achieved, and the over-credit column.
    assert len(cast(tuple[Any, ...], figure.data)) == 3
    credited, achieved, over = cast(tuple[Any, ...], figure.data)
    assert list(credited.y) == pytest.approx(
        [group.party_per_bit_entropy for group in session.privacy_groups]
    )
    assert list(achieved.y) == pytest.approx(
        [group.measured_per_bit_entropy for group in session.privacy_groups]
    )
    assert list(over.y) == pytest.approx(
        [group.over_credited_bits for group in session.privacy_groups]
    )


def test_the_waterfall_names_the_eve_term_after_whose_knowledge_it_is():
    """A declared assumption must not be drawn as a measurement."""
    parties = viz.bit_budget_waterfall_figure(
        _budget_session("block", block_bits=512)
    )
    assert list(cast(tuple[Any, ...], parties.data)[0].x)[1] == "Assumed Eve knowledge + discounts"


def test_the_dependence_penalty_catches_a_lag_the_adjacent_bit_misses():
    """A lag of one bit is the wrong place to look for this.

    The penalty exists because correlated measurements inflate the
    entropy of the stream, and that correlation lives on the channel's
    coherence scale -- not between neighbouring bits. A stream can be
    adjacent-independent and still repeat itself ten positions later,
    and the lag-one term scores that as perfect independence.
    """
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    # Copy each bit onto the one ten positions later, most of the time:
    # neighbours stay independent, the ten-lag pair does not.
    for index in range(10, bits.size):
        if rng.random() < 0.9:
            bits[index] = bits[index - 10]
    positions = np.arange(bits.size, dtype=np.float64)

    (
        adjacent_factor,
        adjacent_mi,
        adjacent_lag,
        adjacent_unit,
        _,
    ) = source_dependence_factor(bits)
    assert (adjacent_lag, adjacent_unit) == (1.0, "bit")
    assert adjacent_mi < 0.05
    assert adjacent_factor > 0.95

    (
        factor,
        worst_mi,
        worst_lag,
        worst_unit,
        also_adjacent,
    ) = source_dependence_factor(
        bits, positions, tuple(float(lag) for lag in range(1, 13))
    )
    assert worst_lag == pytest.approx(10.0)
    assert worst_unit == "position"
    assert worst_mi > 0.4
    assert factor < 0.6
    # The adjacent-bit value is still reported under its own name.
    assert also_adjacent == pytest.approx(adjacent_mi)
    # Scanning wider can only tighten the estimate, never loosen it.
    assert factor <= adjacent_factor


def test_a_spatial_lag_cannot_see_inside_a_symbol_so_bits_are_scanned_too():
    """The trap a horizon in metres walks into on its own.

    The bits of one quantized symbol are neighbours in the stream and
    **zero metres apart**, so no lag in metres pairs them and an
    intra-symbol dependence is invisible to a purely spatial scan --
    which would make metres *less* conservative than the lag-one term
    they replace. This is measured, not hypothetical: on the reference
    walk the worst dependence sits at a lag of four bits.
    """
    # Four bits per symbol, one symbol per metre. Inside a symbol the
    # pattern is [a, b, a, b] with a and b independent: **adjacent bits
    # are independent** and the copy sits two bits away, so this is a
    # dependence that neither the lag-one term nor any spatial lag can
    # reach -- only a bit window wider than one.
    rng = np.random.default_rng(3)
    first = rng.integers(0, 2, 500).astype(np.uint8)
    second = rng.integers(0, 2, 500).astype(np.uint8)
    bits = np.stack([first, second, first, second], axis=1).ravel()
    positions = np.repeat(np.arange(first.size, dtype=np.float64), 4)

    spatial_only = dependence_profile(
        bits, positions, (1.0, 2.0, 3.0), bit_lags=()
    )
    # Lag 1 is always kept, and it is the only bit row asked for here.
    assert [(row[0], row[1]) for row in spatial_only] == [
        ("bit", 1.0),
        ("position", 1.0),
        ("position", 2.0),
        ("position", 3.0),
    ]
    # Neither the metre lags nor the adjacent bit see anything.
    assert all(row[2] < 0.05 for row in spatial_only)

    # The symbol is four bits wide, so scanning that window finds the
    # copies two bits apart that the metre lags stepped straight over.
    scanned = dependence_profile(
        bits, positions, (1.0, 2.0, 3.0), bit_lags=(1, 2, 3, 4)
    )
    worst = max(scanned, key=lambda row: row[2])
    assert worst[0] == "bit"
    assert worst[1] == 2.0
    # Half the lag-two pairs are copies and half cross into the next
    # symbol and are independent, so the pooled joint gives
    # `0.75·log2(1.5) − 0.25 = 0.189` bits -- worth pinning against the
    # theory rather than a round number.
    assert worst[2] == pytest.approx(0.189, abs=0.02)
    (
        factor,
        worst_mi,
        worst_lag,
        worst_unit,
        adjacent_mi,
    ) = source_dependence_factor(
        bits, positions, (1.0, 2.0, 3.0), bit_lags=(1, 2, 3, 4)
    )
    assert (worst_unit, worst_lag) == ("bit", 2.0)
    assert worst_mi == pytest.approx(0.189, abs=0.02)
    assert factor == pytest.approx(1.0 - worst_mi)
    # The adjacent-bit term, on its own, would have called this stream
    # independent and charged nothing.
    assert adjacent_mi < 0.05


def test_a_lag_in_metres_ignores_how_many_bits_a_symbol_produced():
    """The horizon is physical, so bit packing must not stretch it.

    A lag of one metre has to pair a bit with the bit one metre later
    whatever the symbol widths in between were.
    """
    # Three symbols of 4, 1 and 4 bits, at 0 m, 1 m and 2 m.
    positions = np.asarray([0.0] * 4 + [1.0] + [2.0] * 4, dtype=np.float64)
    left, right = lagged_pairs(positions, 1.0)
    # Every bit of the 0 m symbol pairs with the single 1 m bit, and
    # that bit pairs with the first bit at 2 m.
    assert list(zip(left.tolist(), right.tolist(), strict=True)) == [
        (0, 4),
        (1, 4),
        (2, 4),
        (3, 4),
        (4, 5),
    ]
    # A two-metre lag reaches from the first symbol to the third.
    left, right = lagged_pairs(positions, 2.0)
    assert list(zip(left.tolist(), right.tolist(), strict=True)) == [
        (0, 5),
        (1, 5),
        (2, 5),
        (3, 5),
    ]


def test_a_lag_with_too_few_pairs_is_skipped_not_quoted():
    """A worst-of scan must not be allowed to pick up estimator noise.

    Mutual information estimated from a handful of pairs is mostly bias,
    and it is always positive -- so a scan that takes the maximum would
    find its noise at the far end of the horizon every single time and
    charge the key for it.
    """
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 200).astype(np.uint8)
    positions = np.arange(bits.size, dtype=np.float64)
    # A lag of 190 leaves 10 pairs, below the floor; 100 leaves 100.
    rows = dependence_profile(bits, positions, (100.0, 190.0))
    assert [(row[0], row[1]) for row in rows] == [
        ("bit", 1.0),
        ("position", 100.0),
    ]
    permissive = dependence_profile(
        bits, positions, (100.0, 190.0), min_pairs=1
    )
    assert [row[1] for row in permissive] == [1.0, 100.0, 190.0]
    # The adjacent-bit row is exempt from the floor: it is the estimate's
    # own floor and has to be there even when nothing else is.
    short = dependence_profile(bits[:5], positions[:5], (3.0,))
    assert [(row[0], row[1]) for row in short] == [("bit", 1.0)]


def test_the_dependence_horizon_is_a_sidebar_knob_that_reaches_the_run():
    """Metres, steps or bits -- and zero restores the lag-one estimate."""
    lag_one = _budget_session("block", block_bits=512, dependence_horizon=0.0)
    scanned = _budget_session("block", block_bits=512, dependence_horizon=3.0)
    assert lag_one.security.dependence_horizon == 0.0
    assert scanned.security.dependence_horizon == pytest.approx(3.0)
    # A zero horizon scans no spatial lag, but the bit window and the
    # same-slot scan are never switched off by it, so the discount is
    # whatever the symbol width and the profiles' own repeats hold.
    for group in lag_one.privacy_groups:
        assert group.dependence_scan_unit == "metre"
        assert group.dependence_lag_unit in ("bit", "emission")
    assert scanned.security.party_min_entropy_bits <= (
        lag_one.security.party_min_entropy_bits
    )
    assert scanned.final_alice.size <= lag_one.final_alice.size
    # Which coordinate the spatial scan ran in follows the control; a
    # walk carrying travelled distance is measured in metres, and asking
    # for steps switches the unit rather than silently reinterpreting.
    assert all(
        group.dependence_scan_unit == "metre"
        for group in scanned.privacy_groups
    )
    stepped = _budget_session(
        "block",
        block_bits=512,
        dependence_horizon=3.0,
        dependence_lag_unit="step",
    )
    assert all(
        group.dependence_scan_unit == "step"
        for group in stepped.privacy_groups
    )


def test_lags_that_pair_the_same_bits_are_one_measurement():
    """A grid finer than the walk is not a finer scan.

    With one snapshot per metre, every lag from 0.125 m to 1 m reaches
    the first bit of the *next* snapshot: eight grid points, one pair
    set. Evaluating it eight times would waste the work and report the
    finest grid point as the worst lag, when what actually reached the
    partner was the smallest distance that got there.
    """
    # Four bits per symbol, one symbol per metre.
    positions = np.repeat(np.arange(40, dtype=np.float64), 4)
    bits = np.random.default_rng(7).integers(0, 2, positions.size)
    bits = bits.astype(np.uint8)
    grid = tuple(np.linspace(1.0 / 8, 1.0, 8))

    partners = [lagged_pairs(positions, lag)[1] for lag in grid]
    assert all(np.array_equal(partner, partners[0]) for partner in partners)
    rows = dependence_profile(bits, positions, grid, bit_lags=(1,))
    # One bit row plus a single position row, at the smallest lag that
    # reaches the next snapshot.
    assert [(row[0], row[1]) for row in rows] == [
        ("bit", 1.0),
        ("position", pytest.approx(0.125)),
    ]

    # A positioner-scale lattice resolves the whole grid: 30 mm between
    # points, so every grid point lands on a different partner.
    fine = np.repeat(np.arange(400, dtype=np.float64) * 0.03, 4)
    fine_bits = np.random.default_rng(8).integers(0, 2, fine.size)
    fine_rows = dependence_profile(
        fine_bits.astype(np.uint8), fine, grid, bit_lags=(1,)
    )
    assert [row[1] for row in fine_rows[1:]] == pytest.approx(list(grid))


def test_the_bit_window_charges_a_dependence_no_horizon_would_have_found():
    """The reference walk's worst dependence is inside the symbol.

    Left to a spatial horizon alone the budget credited 16 bits it had
    not earned, and every unit -- metres, steps, bit offsets -- has to
    charge them, because the effect is the quantizer's rather than the
    geometry's.
    """
    adjacent_only = _budget_session(
        "block",
        block_bits=512,
        dependence_horizon=0.0,
        bit_window=1,
        pin_shape=True,
        emission_lags=0,
    )
    # The same-slot scan is off throughout: it is a third, separate scale
    # (a profile against its own next symbols), and this test is about
    # the two it does not replace.
    default = _budget_session(
        "block", block_bits=512, pin_shape=True, emission_lags=0
    )
    assert adjacent_only.security.dependence_worst_lag == 1.0
    assert default.security.dependence_lag_unit == "bit"
    assert default.security.dependence_worst_lag > 1.0
    assert (
        default.security.dependence_mutual_information
        > adjacent_only.security.dependence_mutual_information
    )
    assert default.final_alice.size < adjacent_only.final_alice.size
    # Every scan unit finds it, since the window does not depend on the
    # spatial coordinate.
    for unit in ("metre", "step", "bit"):
        run = _budget_session(
            "block",
            block_bits=512,
            dependence_horizon=3.0,
            dependence_lag_unit=unit,
            pin_shape=True,
            emission_lags=0,
        )
        assert run.security.dependence_lag_unit == "bit"
        assert run.final_alice.size == default.final_alice.size


def test_the_extractor_safety_term_follows_the_configured_epsilon():
    """The key length is policy as much as channel, so the policy is a knob.

    2*log2(1/eps) bits are charged per group; halving eps must show up in
    the report rather than staying a hard-coded 64.
    """
    strict = GeneratorConfig()
    strict.security.extractor_epsilon = 2.0**-64
    relaxed = GeneratorConfig()
    relaxed.security.extractor_epsilon = 2.0**-16
    strict.validate()
    relaxed.validate()
    assert (
        math.ceil(2 * math.log2(1 / strict.security.extractor_epsilon)) == 128
    )
    assert (
        math.ceil(2 * math.log2(1 / relaxed.security.extractor_epsilon)) == 32
    )
    session = _budget_session("session")
    assert session.security.extractor_safety_bits == 64
    assert all(
        group.extractor_safety_bits == 64 for group in session.privacy_groups
    )


def test_both_parties_gray_words_are_readable_at_a_time_step():
    """The honest quantizer had no view of its own.

    Alice's and Bob's Gray words existed only inside Eve's audit table,
    which read as if the eavesdropper were where the bits came from.
    """
    session = _reconciled_session()
    event = next(item for item in session.quantization_events if item.accepted)
    rows = viz.party_symbol_rows(session, event.time_idx)
    assert rows
    row = next(
        item
        for item in rows
        if item["Profile"] == f"Δτ{event.profile_index + 1}"
    )
    assert row["Alice Gray"] == "".join(str(bit) for bit in event.alice.bits)
    assert row["Bob Gray"] == "".join(str(bit) for bit in event.bob.bits)
    assert row["Alice bin"] == event.alice.bin_index
    assert row["Bit errors"] == sum(
        a != b for a, b in zip(event.alice.bits, event.bob.bits, strict=True)
    )
    # Agreement is decided in the CDF domain, so the chart is drawn there.
    figure = viz.party_symbol_figure(session, event.time_idx, 0.06)
    alice_trace = next(trace for trace in cast(tuple[Any, ...], figure.data) if trace.name == "Alice")
    assert all(0.0 <= value <= 1.0 for value in alice_trace.x)
    assert len(alice_trace.x) == len(rows)
    assert any(trace.name == "Bin edges" and trace.x for trace in cast(tuple[Any, ...], figure.data))


def test_hiding_eve_leaves_the_honest_protocol_intact():
    """The switch is a layer control, not a different computation.

    Every chart she appears in must lose exactly her traces and keep the
    reciprocal pair's own rows, ordering and reference unchanged.
    """
    session = _reconciled_session()
    time_idx = session.session.snapshots[len(session.session.snapshots) // 2]
    time_idx = time_idx.time_idx
    layers = list(viz.CIR_LAYERS)

    with_eve = viz.cir_duplex_figure(session, time_idx, layers)
    without = viz.cir_duplex_figure(
        session, time_idx, layers, include_eve=False
    )
    assert len(without.layout.annotations) == 2
    assert len(with_eve.layout.annotations) > 2
    assert [str(item.text) for item in without.layout.annotations] == [
        str(item.text) for item in with_eve.layout.annotations[:2]
    ]

    assert (
        len(viz.link_snr_figure(session, include_eve=False).layout.annotations)
        == 2
    )
    assert len(viz.link_snr_figure(session).layout.annotations) == 3

    report = session.profiles[0]
    hidden = viz.profile_distribution_figure(report, 4, include_eve=False)
    assert all("Eve" not in str(trace.name) for trace in cast(tuple[Any, ...], hidden.data))

    assert [
        party
        for _, party, _ in viz.bit_ladder_streams(session, include_eve=False)
    ] == ["Alice", "Bob"] * 3


def test_profile_charts_bound_browser_payload_for_long_runs():
    report = _reconciled_session().profiles[0]
    point = report.state_history[0]
    history = [replace(point, time_idx=index) for index in range(20_000)]
    long_report = replace(report, state_history=history)
    lifecycle = viz.profile_history_figure([long_report], 4, 100)
    assert len(cast(tuple[Any, ...], lifecycle.data)) == 3
    assert all(len(trace.x) <= 12_000 for trace in cast(tuple[Any, ...], lifecycle.data))
    assert cast(tuple[Any, ...], lifecycle.data)[0].x[0] == 0
    assert cast(tuple[Any, ...], lifecycle.data)[0].x[-1] == 19_999

    values = np.linspace(0, 1e-8, 100_000)
    long_report = replace(
        long_report, values_alice=values, values_bob=values, values_eve=values
    )
    distribution = viz.profile_distribution_figure(long_report, 4)
    for name in ("Alice", "Bob", "Eve"):
        histogram = next(trace for trace in cast(tuple[Any, ...], distribution.data) if trace.name == name)
        cdf = next(trace for trace in cast(tuple[Any, ...], distribution.data) if trace.name == f"F {name}")
        assert len(histogram.x) == 80
        assert sum(histogram.y) == pytest.approx(1)
        assert len(cdf.x) <= 2_000
        assert cdf.y[-1] == 1


def test_the_eve_animation_frames_match_their_base_figure():
    """`include_eve` has to reach the frames as well as the base figure.

    Animated figures swap traces by *position*, so a frame carrying Eve's
    rows against a base figure built without them draws her data into
    Bob's subplot.
    """
    session = _reconciled_session()
    layers = list(viz.CIR_LAYERS)
    for include_eve in (True, False):
        figure = viz.cir_animation_figure(
            session, layers, include_eve=include_eve
        )
        assert figure.frames
        for frame in figure.frames:
            assert len(cast(tuple[Any, ...], frame.data)) == len(cast(tuple[Any, ...], figure.data))


def test_best_of_several_methods_reports_a_floor_below_one_half():
    """Selection fits noise, and the metric has to say so.

    An Eve who knows nothing still reads well under 0.5 once the oracle
    picks the closest of several methods per chunk -- about 0.30 for five
    methods,
    chunks of four, two bits a profile, which is the same range a real run
    reports. Without this floor beside it the number reads as knowledge.
    """
    assert blind_selection_floor(1, 4, 2) == 0.5
    five = blind_selection_floor(5, 4, 2)
    three = blind_selection_floor(3, 4, 2)
    assert 0.28 < five < 0.33
    assert five < three < 0.5
    # A longer chunk has less room to fit; the whole session has almost none.
    assert (
        blind_selection_floor(5, 1, 2) < five < blind_selection_floor(5, 64, 2)
    )
    assert blind_selection_floor(5, 64, 2) > 0.44


def test_empirical_floor_preserves_correlation_between_methods():
    """Two identical methods are one guess, not two independent chances."""
    identical = [(0, 1), (1, 1), (0, 0), (1, 0)]
    record = SimpleNamespace(
        alice_bit_words=[(0, 0)] * 4,
        method_bit_words={"first": identical, "copy": identical.copy()},
        attack_modes=("first", "copy"),
        selection_chunks=[{"start": 0, "stop": 4}],
    )
    floor = empirical_blind_selection_floor([cast(EveObservation, record)], trials=4000)
    assert floor is not None
    assert 0.48 < floor < 0.52


def test_the_floor_is_reported_only_where_selection_happens():
    session = _reconciled_session()
    config = GeneratorConfig()
    base = config.as_dict()
    assert viz.eve_selection_floor(session, base) is not None

    single = GeneratorConfig()
    single.eve.attack_modes = ("transcript_confidence_aligned",)
    assert viz.eve_selection_floor(session, single.as_dict()) is None

    unaided = GeneratorConfig()
    unaided.eve.hybrid_selection = "self_consistency"
    assert viz.eve_selection_floor(session, unaided.as_dict()) is None
    assert viz.eve_selection_note(session, unaided.as_dict()) is None
    note = viz.eve_selection_note(session, base)
    assert note is not None and "floor" in note


def test_cir_figure_separates_the_reconciliation_outcomes():
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    figure = viz.cir_figure(session, time_idx, "Alice", list(viz.CIR_LAYERS))
    names = [trace.name for trace in cast(tuple[Any, ...], figure.data)]
    for style in viz.PEAK_CATEGORIES.values():
        assert style["name"] in names
    # Every candidate ends up in exactly one category trace.
    marker_points = sum(
        len(trace.x)
        for trace in cast(tuple[Any, ...], figure.data)
        if trace.name in {s["name"] for s in viz.PEAK_CATEGORIES.values()}
        and trace.mode is not None
        and "markers" in trace.mode
    )
    snapshot = next(
        item for item in session.session.snapshots if item.time_idx == time_idx
    )
    assert marker_points == len(snapshot.alice_candidates)


def test_cir_layers_can_be_switched_off():
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    bare = viz.cir_figure(session, time_idx, "Alice", ["MPC decision"])
    assert viz.GROUND_TRUTH_STYLE["name"] not in [
        trace.name for trace in cast(tuple[Any, ...], bare.data)
    ]
    assert "Ordinal Δτ intervals" not in [trace.name for trace in cast(tuple[Any, ...], bare.data)]


def test_an_ideal_cir_receiver_is_reported_rather_than_drawn_empty():
    """A single-path fallback CIR is a data problem, and says so.

    The synthetic snapshots carry no CIR, so `own_cir` falls back to
    `ChannelCIR.ideal()` -- one path, from which no interval can be built.
    Every profile then comes back empty, and an empty chart would read as
    "Eve got nothing" rather than "her receiver had nothing to resolve".
    """
    config = GeneratorConfig(seed=4)
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.ldpc.target_raw_bits_per_block = 32
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    config.eve.observation = "own_cir"
    session = run_experiment([_synthetic_session(4)], config).sessions[0]
    assert all(profile.eve_bdr is None for profile in session.profiles)
    note = viz.eve_resolution_note(session)
    assert note is not None and "single path" in note
    # The realistic receiver on the same session has nothing to report.
    assert viz.eve_resolution_note(_reconciled_session()) is None


def test_the_cir_view_gains_eve_cir_and_method_rows():
    session = _reconciled_session()
    assert viz.has_eve_rows(session)
    time_idx = session.session.snapshots[-1].time_idx
    figure = viz.cir_duplex_figure(session, time_idx, list(viz.CIR_LAYERS))
    assert len({trace.yaxis for trace in cast(tuple[Any, ...], figure.data)}) == 4
    assert any(
        str(trace.name).startswith("Eve method ·") for trace in cast(tuple[Any, ...], figure.data)
    )
    names = [trace.name for trace in cast(tuple[Any, ...], figure.data)]
    # Her categories are prefixed so the shared legend keeps them apart from
    # the identically-shaped Alice/Bob outcomes.
    for style in viz.EVE_PEAK_CATEGORIES.values():
        assert f"Eve · {style['name']}" in names
    # Every one of her peaks lands in exactly one category.
    record = viz.eve_observation_at(session, time_idx)
    assert record is not None
    category_names = {
        f"Eve · {style['name']}" for style in viz.EVE_PEAK_CATEGORIES.values()
    }
    drawn = sum(
        len(trace.x)
        for trace in cast(tuple[Any, ...], figure.data)
        if trace.name in category_names and trace.mode == "markers"
    )
    assert drawn == record.own_delays_s.size


def test_eves_cir_traces_keep_a_constant_layout_across_time():
    """Her row animates by trace position like every other row."""
    session = _reconciled_session()
    counts = {
        len(
            viz.eve_cir_trace_specs(
                session,
                snapshot.time_idx,
                list(viz.CIR_LAYERS),
                rich_hover=False,
            )
        )
        for snapshot in session.session.snapshots
    }
    assert len(counts) == 1


def test_the_snr_chart_adds_the_position_eve_listens_from():
    session = _reconciled_session()
    figure = viz.link_snr_figure(session)
    assert len({trace.yaxis for trace in cast(tuple[Any, ...], figure.data)}) == 3


def test_eve_alignment_figure_draws_one_connector_per_matched_rank():
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    record = viz.eve_observation_at(session, time_idx)
    event = next(
        item for item in session.mpc_events if item.time_idx == time_idx
    )
    assert record is not None and record.rank_to_own
    figure = viz.eve_alignment_figure(
        record, event.published_alice, event.original_alice
    )
    published = {item.original_index for item in event.published_alice}
    drawn = sum(
        len(trace.x) // 3 for trace in cast(tuple[Any, ...], figure.data) if trace.mode == "lines"
    )
    assert drawn == len(
        [rank for rank in record.rank_to_own if rank in published]
    )


def test_profile_reports_carry_eves_side_of_each_profile():
    session = _reconciled_session()
    assert any(profile.values_eve.size for profile in session.profiles)
    for profile in session.profiles:
        if profile.eve_bdr is None:
            assert profile.values_eve.size == 0
        else:
            assert 0.0 <= profile.eve_bdr <= 1.0
    figure = viz.eve_profile_figure(session.profiles)
    assert cast(tuple[Any, ...], figure.data)


@pytest.mark.parametrize(
    "builder",
    [
        lambda session: viz.cir_animation_figure(
            session, list(viz.CIR_LAYERS)
        ),
        lambda session: viz.mpc_agreement_animation(
            session, local_threshold=0.35, final_threshold=0.5
        ),
        lambda session: viz.public_phy_animation_figure(session),
    ],
)
def test_animation_frames_keep_a_constant_trace_layout(builder):
    # Plotly swaps frames by trace *position*: a frame with a different trace
    # count silently draws the wrong data into the wrong subplot.
    figure = builder(_reconciled_session())
    assert figure.frames
    assert {len(cast(tuple[Any, ...], frame.data)) for frame in figure.frames} == {len(cast(tuple[Any, ...], figure.data))}
    assert [frame.name for frame in figure.frames] == [
        str(index) for index in range(len(figure.frames))
    ]


def _diagonal_event():
    """Three candidates each, aligned one-to-one, middle pair refused.

    Bob's middle peak clears the local threshold, so it is published and the
    alignment pairs the lists diagonally, but it misses the common
    threshold. That makes the middle pair the ``below_common_threshold``
    case with both peaks on the wire and both votes KEEP -- distinct from
    ``strict_drop``, where one party voted DROP. A peak *under* the local
    threshold is not published at all and can never reach either branch.
    """
    alice = _peaks([0.0, 3e-9, 8e-9], [0.99, 0.90, 0.95])
    bob = _peaks([0.0, 3e-9, 8e-9], [0.98, 0.40, 0.94])
    return _reconcile(alice, bob)


def test_mpc_agreement_figure_draws_one_connector_per_aligned_pair():
    event = _diagonal_event()
    figure = viz.mpc_agreement_figure(
        event, local_threshold=0.35, final_threshold=0.5
    )
    by_name = {trace.name: trace for trace in cast(tuple[Any, ...], figure.data)}
    # Each connector is a two-point segment terminated by a None separator.
    kept = len(by_name["Agreed KEEP"].x) // 3
    dropped = len(by_name["Agreed DROP"].x) // 3
    unmatched = len(by_name["No counterpart"].x) // 3
    assert kept == sum(item.final_keep for item in event.decisions)
    assert kept + dropped + unmatched == len(event.decisions)
    assert (kept, dropped, unmatched) == (2, 1, 0)
    assert "Alice confidence" in by_name and "Bob confidence" in by_name
    # The connector really joins the two peaks it decided on, not their order.
    keep_x = [value for value in by_name["Agreed KEEP"].x if value is not None]
    assert keep_x[:2] == [
        cast(PeakCandidate, event.decisions[0].alice).delay_s * 1e9,
        cast(PeakCandidate, event.decisions[0].bob).delay_s * 1e9,
    ]


def test_mpc_agreement_figure_marks_a_candidate_without_a_counterpart():
    event = _reconcile(
        _peaks([0.0, 3e-9, 8e-9], [0.99, 0.99, 0.99]),
        _peaks([0.0, 3e-9, 8e-9], [0.99, 0.10, 0.99]),
    )
    unmatched = sum(
        item.alice is None or item.bob is None for item in event.decisions
    )
    assert unmatched == 1  # Bob never published his middle peak
    figure = viz.mpc_agreement_figure(
        event, local_threshold=0.35, final_threshold=0.5
    )
    by_name = {trace.name: trace for trace in cast(tuple[Any, ...], figure.data)}
    assert len(by_name["No counterpart"].x) // 3 == unmatched


def test_mpc_decision_rows_report_both_publications():
    event = _diagonal_event()
    rows = viz.mpc_decision_rows(event)
    assert len(rows) == len(event.decisions) == 3
    assert rows[0]["Agreed"] == "KEEP"
    assert rows[0]["Alice published"] == rows[0]["Bob published"] == "KEEP"
    # Everything on the wire is an offer, so both parties published the
    # middle pair and the common threshold is what refused it. The table
    # reports both publications rather than only the verdict.
    assert rows[1]["Alice published"] == "KEEP"
    assert rows[1]["Bob published"] == "KEEP"
    assert rows[1]["Agreed"] == "DROP"
    # The rule reaches the table in words, not as the protocol's own key --
    # and it names *which* rule refused the pair. Both parties voted KEEP
    # here, so the refusal is the common threshold, not one party's DROP.
    assert (
        rows[1]["Rule"]
        == viz.DECISION_REASON_LABELS["below_common_threshold"]
    )
    assert rows[1]["Delay gap (ns)"] == 0.0


def test_constellation_duplex_figure_stacks_both_directions():
    session = _reconciled_session()
    grouped = viz.transmissions_by_time(session)
    time_idx = min(grouped)
    figure = viz.constellation_duplex_figure(
        grouped[time_idx], time_idx=time_idx
    )
    assert len(cast(tuple[Any, ...], figure.data)) == 6  # three traces per direction
    axes = {trace.yaxis for trace in cast(tuple[Any, ...], figure.data)}
    assert axes == {"y", "y2"}
    titles = [item.text for item in figure.layout.annotations]
    assert titles[0].startswith(viz.DIRECTION_ALICE_TO_BOB)
    assert titles[1].startswith(viz.DIRECTION_BOB_TO_ALICE)


def test_constellation_thinning_keeps_the_cloud_but_shrinks_it():
    session = _reconciled_session()
    grouped = viz.transmissions_by_time(session)
    time_idx = min(grouped)
    full = viz.constellation_duplex_figure(
        grouped[time_idx], time_idx=time_idx
    )
    thin = viz.constellation_duplex_figure(
        grouped[time_idx], time_idx=time_idx, max_points=8
    )
    assert len(cast(tuple[Any, ...], full.data)) == len(cast(tuple[Any, ...], thin.data))
    assert all(len(trace.x) <= 8 for trace in cast(tuple[Any, ...], thin.data))
    assert any(
        len(a.x) > len(b.x) for a, b in zip(cast(tuple[Any, ...], full.data), cast(tuple[Any, ...], thin.data), strict=True)
    )


def test_link_snr_figure_breaks_the_line_on_a_blocked_measurement():
    session_input = _synthetic_session()
    session_input.snapshots[3].link_a_to_b = LinkContext(
        cir=ChannelCIR.ideal(), snr_db=float("-inf")
    )
    config = GeneratorConfig(seed=1)
    config.distribution.min_samples_per_profile = 4
    config.security.run_nist = False
    config.eve.enabled = False
    session = run_experiment([session_input], config).sessions[0]
    figure = viz.link_snr_figure(session)
    forward = cast(tuple[Any, ...], figure.data)[0]
    assert forward.y[3] is None  # a gap, not a -inf spike off the axis
    assert any(trace.name.startswith("No finite SNR") for trace in cast(tuple[Any, ...], figure.data))


# --- Off-thread figure building ---------------------------------------------


def test_async_figure_builds_in_the_background_then_serves_from_cache():
    import plotly.graph_objects as go

    from pages.offline_keygen.async_figures import (
        async_figure,
        figure_is_ready,
    )

    started = threading.Event()
    release = threading.Event()
    calls = []

    def builder():
        calls.append(1)
        started.set()
        release.wait(timeout=10)
        return go.Figure()

    key = ("test", uuid.uuid4().hex)
    assert not figure_is_ready(key)
    # The first call returns immediately instead of blocking the page.
    assert async_figure(key, builder) is None
    assert started.wait(timeout=10)
    release.set()
    figure: go.Figure | None = None
    for _ in range(200):
        figure = async_figure(key, builder)
        if figure is not None:
            break
        time.sleep(0.05)
    assert figure is not None
    assert figure_is_ready(key)
    # A second request reuses the cached figure rather than rebuilding it.
    assert async_figure(key, builder) is figure
    assert len(calls) == 1


def test_async_figure_can_build_synchronously():
    import plotly.graph_objects as go

    from pages.offline_keygen.async_figures import async_figure

    key = ("sync", uuid.uuid4().hex)
    figure = async_figure(key, lambda: go.Figure(), background=False)
    assert figure is not None


def test_a_failed_build_is_remembered_until_it_is_cleared():
    import plotly.graph_objects as go

    from pages.offline_keygen.async_figures import (
        async_figure,
        clear_figure_failure,
    )

    key = ("failing", uuid.uuid4().hex)
    with pytest.raises(RuntimeError):
        async_figure(key, _raise_runtime_error, background=False)
    # The failure is re-raised without re-running the builder: an automatic
    # retry would fail identically and the poller would spin on it.
    with pytest.raises(RuntimeError):
        async_figure(key, lambda: go.Figure(), background=False)
    # Only an explicit retry arms the next attempt.
    clear_figure_failure(key)
    assert async_figure(key, lambda: go.Figure(), background=False) is not None


def _raise_runtime_error():
    raise RuntimeError("build failed")


# --- Lazy per-view rendering (the page under Streamlit) ---------------------

PAGE = Path("pages/private_offline_keygen.py")


def _generated_page(points: int = 12):
    """Run the real page up to a finished generation, the way a user would."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PAGE.resolve()), default_timeout=900)
    at.run()
    at.session_state["offline_xgb_model__selectbox"] = str(INTEGRATION_MODEL)
    at.session_state["offline_trajectory_keys"] = ["0:0"]
    at.session_state["offline_points_per_trajectory"] = points
    at.run()
    button = next(item for item in at.button if "Generate" in item.label)
    button.click().run()
    assert not at.exception, [item.value for item in at.exception]
    return at


def test_pending_counts_are_maintained_not_rescanned():
    """The bookkeeping must match a scan, because it replaced one.

    `pending_by_profile` is asked for every profile twice on every
    snapshot, so scanning the queues to answer it is quadratic in the run
    -- ~10^8 record visits on a 1000-snapshot walk with 50 profiles, for a
    number the protocol never uses. It is now a counter kept in step with
    the pushes and pops, which is only safe if it agrees with the scan it
    replaced.
    """
    from pages.offline_keygen.config import LDPCConfig
    from pages.offline_keygen.ldpc import RawBufferBank

    def scan(bank, profile_index):
        return sum(
            record.profile_index == profile_index
            for queue in bank.queues.values()
            for record in queue
        )

    def record(profile_index, confidence):
        return BitRecord(
            session_id="s",
            time_idx=0,
            profile_index=profile_index,
            bit_offset=0,
            alice=0,
            bob=0,
            eve=None,
            profile_version=1,
            interval_confidence=confidence,
        )

    for mode in ("per_profile", "pooled", "quality"):
        config = LDPCConfig(
            reconciliation_mode=mode,
            target_raw_bits_per_block=32,
            minimum_raw_bits_per_block=12,
            shortened_final_block=True,
        )
        bank = RawBufferBank(config)
        for step in range(200):
            bank.note_snapshot()
            bank.push(
                [
                    record(step % 5, 0.99 if step % 2 else 0.001)
                    for _ in range(3)
                ]
            )
            bank.pop_ready()
            bank.pop_stale(50)
            for index in range(5):
                assert bank.pending_by_profile(index) == scan(bank, index), (
                    mode,
                    step,
                    index,
                )
        bank.pop_shortened()
        for index in range(5):
            assert bank.pending_by_profile(index) == scan(bank, index), mode


def test_auto_chooses_its_own_reconciliation_layout():
    """Auto owns the buffer layout; the manual default must not leak in.

    `LDPCConfig.reconciliation_mode` ships as `per_profile` for the manual
    path, and having auto inherit it is not a neutral fallback: on three
    reference walks per-profile buffers extracted **nothing** where the
    same run at `quality` extracted 119 bits, because most buffers never
    reach a codeable size.
    """
    from pages.offline_keygen.adaptive import AdaptiveController

    config = GeneratorConfig()
    assert config.ldpc.reconciliation_mode == "per_profile"
    controller = AdaptiveController(config)
    assert controller.ldpc_config().reconciliation_mode == "quality"
    assert controller.ldpc_config().shortened_final_block is True


def test_the_guard_band_is_announced_before_a_symbol_is_kept():
    """A joint rule needs an exchange, and the exchange is charged.

    A symbol dies when *either* party's sample lands in its guard band,
    and neither can see the other's -- so without a published mask the two
    raw streams would differ in length wherever exactly one side erased
    (measured: one symbol in five). The mask is a real frame on the public
    PHY, its bits are charged to the group that owns the snapshots it
    covers, and a profile running a zero guard is not in it at all.
    """
    config = GeneratorConfig(seed=4)
    config.adaptation.mode = "manual"
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.quantization.guard_band_fraction = 0.20
    # The static width at which this 48-step walk still closes a group.
    config.quantization.max_bits_per_profile = 3
    # Soft decoding replaces the guard band, and the band is the subject.
    config.ldpc.soft_decoding = False
    # A 48-step fixture; the novelty gate would leave too few bits to close
    # a block, and the guard-band section of the mask is the subject.
    config.quantization.novelty_gate = False
    config.ldpc.target_raw_bits_per_block = 32
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    # The mask is a frame like any other and the realistic PHY charges a
    # 30-iteration LDPC decode for each one; what this test is about is
    # the rule, not the modem, and the ideal channel runs it in seconds
    # instead of minutes. `test_a_lost_erasure_mask_refuses_the_snapshot`
    # covers what happens when a mask does not arrive.
    config.public_channel.mode = "ideal"
    session = run_experiment(
        [_synthetic_session(4)], config
    ).sessions[0]

    masks = [
        item
        for item in session.transmissions
        if item.purpose == "erasure mask"
    ]
    assert masks, "a guarded run has to publish its erasure flags"
    assert {item.direction for item in masks} == {
        "Alice → Bob",
        "Bob → Alice",
    }
    # Every symbol that died with exactly one party inside its band is one
    # the parties could not have agreed on without the mask.
    split = [
        event
        for event in session.quantization_events
        if event.alice.erased != event.bob.erased
    ]
    assert split, "fixture must exercise the asymmetric case"
    assert all(not event.accepted for event in split)
    # The exact charge is zero -- see `charge_erasure_mask_bits` -- so by
    # default the frames fly and the ledger row reads nothing.
    assert (
        sum(
            group.erasure_mask_leakage_bits
            for group in session.privacy_groups
        )
        == 0
    )
    config.security.charge_erasure_mask_bits = True
    bounded = run_experiment([_synthetic_session(4)], config).sessions[0]
    assert (
        sum(
            group.erasure_mask_leakage_bits
            for group in bounded.privacy_groups
        )
        > 0
    )
    assert all(
        group.total_leakage_bits >= group.erasure_mask_leakage_bits
        for group in bounded.privacy_groups
    )
    config.security.charge_erasure_mask_bits = False

    config.quantization.guard_band_fraction = 0.0
    unguarded = run_experiment([_synthetic_session(4)], config).sessions[0]
    assert not [
        item
        for item in unguarded.transmissions
        if item.purpose == "erasure mask"
    ]
    assert (
        sum(
            group.erasure_mask_leakage_bits
            for group in unguarded.privacy_groups
        )
        == 0
    )


def test_a_lost_erasure_mask_refuses_the_snapshot(monkeypatch):
    """Without the peer's flags there is nothing to agree on.

    Guessing which symbols the other side dropped is how the two raw
    streams end up different lengths, so a snapshot whose masks did not
    arrive emits nothing -- and the ledger says *that*, rather than
    blaming the confidence test, which passed.
    """
    from pages.offline_keygen import pipeline as pipeline_module

    original = pipeline_module._transmit_with_retries

    def lose_masks(service, payload, **kwargs):
        result = original(service, payload, **kwargs)
        if kwargs.get("purpose") == "erasure mask":
            result.crc_ok = False
            result.decoded_payload = None
        return result

    monkeypatch.setattr(
        pipeline_module, "_transmit_with_retries", lose_masks
    )
    config = GeneratorConfig(seed=4)
    config.adaptation.mode = "manual"
    config.distribution.min_samples_per_profile = 4
    config.quantization.min_samples_per_bin = 1
    config.quantization.guard_band_fraction = 0.20
    config.ldpc.target_raw_bits_per_block = 32
    config.ldpc.minimum_raw_bits_per_block = 12
    config.security.run_nist = False
    config.public_channel.mode = "ideal"

    session = run_experiment([_synthetic_session(4)], config).sessions[0]

    assert session.bit_yield["raw_bits"] == 0
    assert session.bit_yield["erasure_mask_loss_bits"] > 0
    # The confidence bucket keeps its own meaning: these symbols were
    # confident enough, the service channel simply lost the frame.
    assert session.bit_yield["confidence_rejection_loss_bits"] == 0
    assert all(
        not event.accepted and not event.mask_delivered
        for event in session.quantization_events
    )


def test_the_mask_charge_reaches_the_symbol_shape_optimiser():
    """Two published bits per symbol have to be in the shape's own sum.

    Otherwise the optimiser keeps choosing a guard band whose whole cost
    lands somewhere it cannot see, and the run pays for erasures it never
    valued.
    """
    from pages.offline_keygen.adaptive import best_symbol_shape, symbol_yield

    free = symbol_yield(3, 0.09, 0.02, None, 0.0)
    charged = symbol_yield(3, 0.09, 0.02, None, 2.0)
    assert charged == pytest.approx(free - 2.0)
    # A zero guard is never charged: there is nothing to announce.
    assert symbol_yield(3, 0.0, 0.02, None, 2.0) == symbol_yield(
        3, 0.0, 0.02, None, 0.0
    )
    _, guard_free, _ = best_symbol_shape(0.02, max_bits=6)
    _, guard_charged, _ = best_symbol_shape(0.02, max_bits=6, mask_bits=2.0)
    assert guard_free > 0.0
    assert guard_charged == 0.0


def test_eve_uses_the_erasure_mask_she_overheard():
    """The announcement is public, so she is given the use of it.

    Told that a symbol survived, she knows the true rank is at least a
    guard band away from every edge -- so an estimate of hers that lands
    inside one is an estimate she knows to be wrong, and the nearer
    admissible value is the better guess. It can move her across a bin
    boundary, which is exactly the information the flag carried.
    """
    from pages.offline_keygen.distributions import EmpiricalCDF

    model = EmpiricalCDF()
    for index in range(1000):
        model.add(index / 1000.0)
    # Just inside the band below the edge between bin 1 and bin 2.
    value = 0.5 - 0.002
    naive = quantize_value(value, model, 2, 0.10)
    informed = quantize_value(value, model, 2, 0.10, outside_guard=True)
    assert naive.erased and informed.erased
    assert naive.bin_index == 1
    # 0.475 is nearer than 0.525, so she stays in bin 1 but off the edge.
    assert informed.bin_index == 1
    assert informed.boundary_distance == pytest.approx(0.10, abs=1e-6)

    above = 0.5 + 0.002
    moved = quantize_value(above, model, 2, 0.10, outside_guard=True)
    assert moved.bin_index == 2
    assert moved.boundary_distance == pytest.approx(0.10, abs=1e-6)


def test_a_pooled_profile_never_reports_the_pool_as_its_own_history():
    """A later ordinal slot cannot have been observed more often.

    Interval `i` exists at a snapshot only if interval `i-1` does, so the
    per-profile sample counts are non-increasing in the ordinal index by
    construction. The progress panel showed them increasing -- Δτ1 at 39
    while Δτ2, Δτ3 and Δτ4 all read exactly 81 -- because a profile still
    below its warm-up borrows its group's shared CDF and was reporting
    *that* count under its own name. Three equal numbers across three
    slots is the signature.
    """
    config = GeneratorConfig()
    config.distribution.min_samples_per_profile = 30
    pool = ProfilePool(min_samples=4)
    profile = OnlineProfile(
        7, config.distribution, config.quantization, fallback_pool=pool
    )
    for value in range(5):
        profile.update_after_quantization(float(value), float(value), 0.9)
    for value in range(80):
        pool.add(float(value), float(value))

    assert profile.local_sample_count == 5
    assert profile.pool_sample_count == 80
    assert profile.pooled is True
    # The width rule asks how finely the model *in use* can be addressed,
    # so that one keeps the pool's count.
    assert profile.sample_count == 80
    assert profile.active is True


def test_a_keep_cut_that_admits_nothing_relaxes_anyway():
    """The one state the hill-climb cannot observe from acknowledgements.

    Every other rule moves at the block rate, and a cut strict enough to
    admit no bits closes no block -- so the relaxation rule never becomes
    ready and the run produces nothing for the whole walk. Zero production
    over a block span is public on both sides, so it relaxes without
    waiting for evidence that cannot arrive.
    """
    from pages.offline_keygen.adaptive import AdaptiveController

    controller = AdaptiveController(GeneratorConfig())
    start = controller.keep_bucket
    weak = [
        PublishedCandidate(
            original_index=0, order=0, confidence=0.02,
            confidence_code=1, local_keep=False,
        )
    ]
    span = round(controller.snapshots_per_block)
    for time_idx in range(span + 1):
        controller.decide_current_snapshot(weak, weak, time_idx=time_idx)

    assert controller.keep_bucket < start
    assert (
        controller.keep_threshold
        < GeneratorConfig().adaptation.initial_keep_threshold
    )
    assert "starve" in {
        entry["control_regime"] for entry in controller.audit
    }
    # A run that *is* producing never enters the branch.
    busy = AdaptiveController(GeneratorConfig())
    for time_idx in range(span + 1):
        busy.note_production(8)
        busy.decide_current_snapshot(weak, weak, time_idx=time_idx)
    assert busy.keep_bucket == start


def test_a_losing_window_is_never_scored_as_an_improvement():
    """The hysteresis margin has to stay above the rate it guards.

    As a relative factor it flips sign with the value it multiplies:
    `-100 * 1.02` is `-102`, so a window that lost 101 bits counted as an
    improvement on one that lost 100 and the search kept walking the way
    it was already going -- exactly when it had to turn around.
    """
    from pages.offline_keygen.adaptive import AdaptiveController

    controller = AdaptiveController(GeneratorConfig())
    controller.keep_bucket = 3
    controller.keep_direction = -1
    controller.previous_rate = -100.0
    # This snapshot is the window's first, so the realised rate is the
    # whole value: a window that lost one more bit than the last one.
    controller.window_value = -101.0
    controller.window_snapshots = 0
    controller.window_blocks = int(
        GeneratorConfig().adaptation.keep_relax_patience
    )
    strong = [
        PublishedCandidate(
            original_index=0, order=0, confidence=0.99,
            confidence_code=4095, local_keep=True,
        )
    ]

    controller.decide_current_snapshot(strong, strong, time_idx=1)

    assert controller.keep_direction == 1
    assert controller.keep_bucket == 4


def test_the_yield_waterfall_closes_on_every_checkpoint():
    """The funnel must be an accounting identity, not an illustration.

    Its whole job is to answer "where did the bits go?", and a bar chart
    whose drops do not add up to its totals answers it wrongly while
    looking authoritative. The three ``total`` bars are the checkpoints the
    pipeline's own stages hand each other, so each must equal the running
    sum of everything to its left.
    """
    from pages.offline_keygen.viz import protocol_yield_waterfall_figure

    bit_yield = {
        "observed_potential_bits": 100_000,
        "candidate_asymmetry_loss_bits": 20_000,
        "mpc_selection_loss_bits": 60_000,
        "profile_warmup_loss_bits": 2_000,
        "quantizer_width_loss_bits": 3_000,
        "confidence_rejection_loss_bits": 100,
        "guard_band_loss_bits": 900,
        "raw_bits": 14_000,
        "ldpc_pending_loss_bits": 500,
        "ldpc_rejected_loss_bits": 1_500,
        "reconciled_bits": 12_000,
        "accounted_public_leakage_bits": 6_000,
        "extractor_safety_bits": 64,
        "final_bits": 3_000,
    }
    trace = cast(tuple[Any, ...], protocol_yield_waterfall_figure(bit_yield).data)[0]
    running = float(bit_yield["observed_potential_bits"])
    totals = []
    for label, value, measure in zip(
        trace.x, trace.y, trace.measure, strict=True
    ):
        if measure == "relative":
            running += float(value)
        elif measure == "total":
            assert running == pytest.approx(float(value)), label
            totals.append(label)
    assert totals == ["Raw bits", "Reconciled bits", "Final secret bits"]


def test_the_mode_control_switches_the_whole_rule_engine():
    """Auto and manual are a *mode*, not two sets of numbers.

    The generator used to ship three presets, and "automatic" was one of
    them -- a preset that happened to write the hand-tuned high-rate
    numbers and then enable the controller on top. That made the good
    result a property of the numbers rather than of the adaptation, and it
    is exactly what this page is supposed to stop needing. The presets are
    gone; what is left is a mode, and the controller has to earn its
    numbers from the run.
    """
    from streamlit.testing.v1 import AppTest

    _require_integration_inputs()
    at = AppTest.from_file(str(PAGE.resolve()), default_timeout=900)
    at.run()
    assert not at.exception, [item.value for item in at.exception]

    assert not [item for item in at.selectbox if item.label == "Preset"]
    mode = next(item for item in at.radio if item.label == "Mode")
    assert list(mode.options) == [
        "Automatic — every reference point derived as it runs",
        "Manual — you set the reference points and triggers",
    ]

    mode.set_value(mode.options[1]).run()
    assert not at.exception, [item.value for item in at.exception]
    assert at.session_state["offline_adaptation_mode"] == "manual"

    mode.set_value(mode.options[0]).run()
    assert not at.exception, [item.value for item in at.exception]
    assert at.session_state["offline_adaptation_mode"] == "auto"


def test_a_pinned_knob_is_the_only_one_that_stops_moving():
    """`pinned` freezes one axis without turning the controller off."""
    from pages.offline_keygen.adaptive import AdaptiveController

    config = GeneratorConfig()
    config.adaptation.pinned = ("symbol_width", "guard_band")
    controller = AdaptiveController(config)
    state = controller.shape_state(0)
    state.bits, state.guard = 3, 0.04
    state.rank_error = 1e-6
    assert controller.symbol_shape(
        0, samples=4096, samples_per_bin=1.0, confidence=0.99
    ) == (3, 0.04)

    free = AdaptiveController(GeneratorConfig())
    free.shape_state(0).rank_error = 1e-6
    bits, _ = free.symbol_shape(
        0, samples=4096, samples_per_bin=1.0, confidence=0.99
    )
    assert bits > 3


def test_an_unknown_pin_is_refused_rather_than_ignored():
    config = GeneratorConfig()
    config.adaptation.pinned = ("symbol_width", "not_a_knob")
    with pytest.raises(ValueError, match="not_a_knob"):
        config.validate()


# Which chart keys belong to which view. The funnel in the summary above the
# strip is the only chart outside it.
VIEW_CHART_PREFIXES = {
    # The map is one SVG: no Plotly chart may appear with it.
    "Process map": (),
    "How a bit is made": ("offline_trace_",),
    "Public channel": ("offline_phy_",),
    "LDPC": ("offline_ldpc_",),
    "Eve's attack": ("offline_eve_",),
    "Adaptation": ("offline_timeline_", "offline_profile"),
    "Key budget": (
        "offline_budget_",
        "offline_kgr_",
        "offline_bdr_",
        "offline_yield_",
    ),
    "Streams & export": ("offline_bits_", "offline_nist_"),
}


def test_only_the_open_analysis_view_is_rendered():
    # The keyed Streamlit 1.63 tab strip exposes its open container. With
    # figures running to megabytes, closed tabs must stay empty and only the
    # selected one may draw.
    _require_integration_inputs()
    at = _generated_page()
    for name, prefixes in VIEW_CHART_PREFIXES.items():
        at.session_state["offline_result_tabs"] = name
        at.run()
        assert not at.exception, (name, [e.value for e in at.exception])
        keys = [
            str(chart.key)
            for chart in at.get("plotly_chart")
            if not str(chart.key).startswith("offline_funnel_")
        ]
        stray = [key for key in keys if not key.startswith(prefixes)]
        assert not stray, (name, stray)


def test_the_sidebar_actually_reaches_the_privacy_amplification_config():
    """The controls have to change the run, not just the screen.

    `format_func` only changes what a widget *shows*; it still returns the
    option itself. Comparing the return value against a label instead of a
    key silently pinned the extraction mode, which no chart would have
    revealed -- both modes draw the same views.
    """
    _require_integration_inputs()
    at = _generated_page(points=20)
    security = at.session_state["offline_keygen_result"].config["security"]
    assert security["privacy_amplification_mode"] == "block"
    # The sidebar's own default, not a preset's. With the presets gone
    # this control ships at the `SecurityConfig` default; in auto the size
    # actually used is solved from the declared overhead target, and the
    # config records what the sidebar offered.
    assert security["privacy_amplification_block_bits"] == 1024
    assert security["entropy_safety_factor"] == pytest.approx(0.80)
    assert security["extractor_epsilon"] == pytest.approx(2.0**-32)
    assert security["min_eve_comparisons"] == 64
    assert security["assumed_eve_bdr"] == pytest.approx(0.50)

    mode = next(item for item in at.radio if item.label == "Extract")
    mode.set_value("session").run()
    assert not at.exception, [item.value for item in at.exception]
    button = next(item for item in at.button if "Generate" in item.label)
    button.click().run()
    assert not at.exception, [item.value for item in at.exception]
    rerun = at.session_state["offline_keygen_result"]
    assert rerun.config["security"]["privacy_amplification_mode"] == "session"
    assert all(len(item.privacy_groups) <= 1 for item in rerun.sessions)


def test_the_eve_switch_is_on_by_default_and_clears_the_honest_views():
    """Eve is a layer over the honest protocol, not part of its views.

    The switch removes her from the honest parties' views at once without
    touching what was computed. It stays on by default -- the attack is the
    reason the pipeline exists -- and her own two views ignore it, so
    switching her off cannot empty the pages whose subject she is.
    """
    _require_integration_inputs()
    at = _generated_page(points=20)
    at.session_state["offline_result_tabs"] = "Streams & export"
    at.run()
    assert at.session_state["offline_show_eve"] is True
    toggle = next(item for item in at.toggle if item.label == "Show Eve")
    with_eve = [item.label for item in at.metric]
    assert any("Eve" in label for label in with_eve)

    toggle.set_value(False).run()
    assert not at.exception, [item.value for item in at.exception]
    assert all("Eve" not in item.label for item in at.metric)

    # Her own views keep working with the switch off.
    for name in ("Eve's attack", "Key budget"):
        at.session_state["offline_result_tabs"] = name
        at.run()
        assert not at.exception, (name, [e.value for e in at.exception])
    at.session_state["offline_result_tabs"] = "Eve's attack"
    at.run()
    assert any("Eve" in item.label for item in at.metric)


def test_the_trace_view_renders_eve_s_dtau_decision_explainer():
    _require_integration_inputs()
    at = _generated_page(points=40)
    result = at.session_state["offline_keygen_result"]
    session = result.sessions[0]
    record = next(
        item
        for item in reversed(session.eve_observations)
        if item.retained_ranks
        and any(
            value is not None
            for values in item.method_intervals_s.values()
            for value in values
        )
    )
    at.session_state["offline_result_tabs"] = "How a bit is made"
    at.session_state["offline_trace_time"] = record.time_idx
    at.session_state["offline_trace_stage"] = "eve"
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    assert any(item.label == "Δτ" for item in at.selectbox)
    assert any(
        item.label.startswith("Eve's decision for one Δτ")
        for item in at.expander
    )


def _in_view(at, name: str):
    """Select a result view for the next run.

    AppTest does not carry the tab strip's selection from one run to the
    next the way the browser does, so a test that runs twice on one view
    has to name it each time; otherwise the second run falls back to the
    first tab.
    """
    at.session_state["offline_result_tabs"] = name
    return at


def _background_messages(at) -> list[str]:
    return [item.value for item in at.info if "background" in item.value]


def test_the_animation_is_built_only_while_its_view_is_open():
    _require_integration_inputs()
    at = _generated_page()
    at.session_state["offline_trace_animate"] = True
    at.session_state["offline_result_tabs"] = "How a bit is made"
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    building = _background_messages(at)
    assert len(building) <= 1, building

    for _ in range(240):
        _in_view(at, "How a bit is made").run()
        if not _background_messages(at):
            break
        time.sleep(0.25)
    keys = [str(chart.key) for chart in at.get("plotly_chart")]
    assert any(key.startswith("offline_trace_anim_") for key in keys), keys

    # Leaving and reopening the view must serve the cached figure: no second
    # build, and nothing to poll for.
    at.session_state["offline_result_tabs"] = "LDPC"
    at.run()
    assert not _background_messages(at)
    at.session_state["offline_result_tabs"] = "How a bit is made"
    at.run()
    assert not _background_messages(at)


def test_leaving_a_view_and_returning_keeps_its_controls():
    # Lazy views mean a view's widgets are not rendered while another is open,
    # and Streamlit drops the state of a widget it did not render. Without
    # `_keep_view_widget_state` the time step and the layers would snap back
    # to their defaults on every visit.
    _require_integration_inputs()
    at = _generated_page(points=20)
    at.session_state["offline_result_tabs"] = "How a bit is made"
    at.run()
    slider = next(
        item for item in at.select_slider if item.label == "Time step"
    )
    chosen = slider.options[len(slider.options) // 2]
    _in_view(at, "How a bit is made")
    slider.set_value(chosen).run()
    layers = next(item for item in at.multiselect if item.label == "Layers")
    _in_view(at, "How a bit is made")
    layers.set_value(["MPC decision"]).run()

    at.session_state["offline_result_tabs"] = "Key budget"
    at.run()
    at.session_state["offline_result_tabs"] = "How a bit is made"
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    # AppTest renders select_slider options as their labels; the stored value
    # is the option itself.
    assert str(at.session_state["offline_trace_time"]) == str(chosen)
    assert at.session_state["offline_trace_layers"] == ["MPC decision"]


def test_a_failed_build_stops_the_polling_timer():
    from pages.offline_keygen.async_figures import (
        async_figure,
        figure_needs_polling,
    )

    key = ("poll", uuid.uuid4().hex)
    assert figure_needs_polling(key)
    with pytest.raises(RuntimeError):
        async_figure(key, _raise_runtime_error, background=False)
    # A fragment that kept its timer here would rerun forever against a build
    # that never lands, and every tick is a round trip the browser must make.
    assert not figure_needs_polling(key)


def test_the_chart_is_never_drawn_inside_the_polling_fragment():
    """The invariant that keeps a 3 MB figure from being re-sent forever.

    Streamlit enqueues a fragment's ``auto_rerun`` from the decorator call,
    which only a full script run executes; a fragment's own tick re-runs the
    wrapped function and never re-reads ``run_every``. So anything drawn
    inside a timer-driven fragment is re-sent on every tick for as long as the
    fragment lives. The figure must therefore be drawn by the script run, and
    the fragment must exist only while the build is still pending.
    """
    import plotly.graph_objects as go
    import streamlit as st

    from pages.offline_keygen import async_figures

    calls: dict[str, int] = {"fragment": 0, "chart": 0}
    release = threading.Event()

    def builder() -> go.Figure:
        release.wait(timeout=10)
        return go.Figure()

    def fake_fragment(*args, **kwargs):
        calls["fragment"] += 1
        return lambda func: lambda *a, **k: None

    def fake_chart(*args, **kwargs):
        calls["chart"] += 1

    key = ("render", uuid.uuid4().hex)
    original = (st.fragment, st.plotly_chart, st.info)
    st.fragment, st.plotly_chart, st.info = (
        fake_fragment,
        fake_chart,
        lambda *a, **k: None,
    )
    try:
        # Build pending: a poller, and nothing heavy on the wire.
        async_figures.render_async_figure(
            key, builder, chart_key="test", message="building"
        )
        assert calls == {"fragment": 1, "chart": 0}

        release.set()
        for _ in range(200):
            if async_figures.figure_is_ready(key):
                break
            async_figures.async_figure(key, builder)
            time.sleep(0.05)
        assert async_figures.figure_is_ready(key)

        # Built: the chart is drawn by the script run and no timer is armed.
        async_figures.render_async_figure(
            key, builder, chart_key="test", message="building"
        )
        assert calls == {"fragment": 1, "chart": 1}
    finally:
        st.fragment, st.plotly_chart, st.info = original


@pytest.mark.parametrize(
    ("name", "builder", "budget_mb"),
    [
        (
            "cir",
            lambda session: viz.cir_animation_figure(
                session, list(viz.CIR_LAYERS)
            ),
            6.0,
        ),
        (
            "mpc",
            lambda session: viz.mpc_agreement_animation(
                session, local_threshold=0.35, final_threshold=0.5
            ),
            6.0,
        ),
        (
            "phy",
            lambda session: viz.public_phy_animation_figure(session),
            8.0,
        ),
    ],
)
def test_animation_payloads_stay_within_budget(name, builder, budget_mb):
    # Every byte here crosses the websocket in one message. Formatted hover
    # strings repeated per frame once made this 16 MB for the CIR figure
    # alone, which filled the browser's receive queue and dropped the session.
    import plotly.io as pio

    session = _reconciled_session()
    figure = builder(session)
    megabytes = len(cast(str, pio.to_json(figure))) / 1e6
    per_frame = megabytes / max(len(figure.frames), 1)
    assert megabytes < budget_mb, f"{name}: {megabytes:.2f} MB"
    assert per_frame < 0.05, f"{name}: {per_frame * 1000:.1f} kB per frame"


def test_animation_frames_keep_their_trace_types():
    # Frame traces are validated as plain `scatter` when they carry no `type`,
    # which would turn the constellations' `scattergl` and the agreement
    # chart's `bar` traces into scatters as the animation advanced.
    session = _reconciled_session()
    for figure in (
        viz.public_phy_animation_figure(session),
        viz.mpc_agreement_animation(
            session, local_threshold=0.35, final_threshold=0.5
        ),
    ):
        expected = [trace.type for trace in cast(tuple[Any, ...], figure.data)]
        assert expected
        for frame in figure.frames:
            assert [trace.type for trace in cast(tuple[Any, ...], frame.data)] == expected


def test_long_trajectories_are_sampled_down_to_a_frame_ceiling():
    values = list(range(1000))
    sampled = viz.animation_steps(values)
    assert len(sampled) <= viz.MAX_ANIMATION_FRAMES
    assert sampled[0] == 0
    # An even stride, so the sample still spans the whole trajectory.
    strides = {b - a for a, b in pairwise(sampled)}
    assert len(strides) == 1
    assert sampled[-1] >= values[-1] - strides.pop()
    # Short runs are untouched.
    assert viz.animation_steps([1, 2, 3]) == [1, 2, 3]


def test_animation_sliders_ask_plotly_to_redraw():
    # `redraw=False` updates traces in place and skips a replot, which works
    # for plain scatter data and nothing else: a frame that changes the layout
    # (the title, a subplot annotation) or carries WebGL traces is not
    # repainted at all, so the chart sits on frame 0 while the slider moves.

    import plotly.io as pio

    session = _reconciled_session()
    for figure in (
        viz.cir_animation_figure(session, list(viz.CIR_LAYERS)),
        viz.mpc_agreement_animation(
            session, local_threshold=0.35, final_threshold=0.5
        ),
        viz.public_phy_animation_figure(session),
    ):
        document = json.loads(cast(str, pio.to_json(figure)))
        steps = document["layout"]["sliders"][0]["steps"]
        assert all(step["args"][1]["frame"]["redraw"] for step in steps)
        play = document["layout"]["updatemenus"][0]["buttons"][0]
        assert play["args"][1]["frame"]["redraw"]
        # And the frames really do carry different data step to step.
        first, last = document["frames"][0], document["frames"][-1]
        changed = sum(
            json.dumps(a.get("x")) != json.dumps(b.get("x"))
            for a, b in zip(first["data"], last["data"], strict=True)
        )
        assert changed, "the animation frames are identical"
        assert first["layout"]["title"] != last["layout"]["title"]


def test_cir_trace_specs_match_the_figure_they_build():
    # The animation builds frames from the specs directly, skipping the
    # `go.Figure` construction that was 6.6 s of a 7.6 s build. The two paths
    # have to stay in step or the frames land on the wrong traces.
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    specs = viz.cir_trace_specs(
        session, time_idx, "Alice", list(viz.CIR_LAYERS)
    )
    figure = viz.cir_figure(session, time_idx, "Alice", list(viz.CIR_LAYERS))
    assert len(specs) == len(cast(tuple[Any, ...], figure.data))
    assert [spec["name"] for spec in specs] == [
        trace.name for trace in cast(tuple[Any, ...], figure.data)
    ]


def test_every_peak_type_keeps_a_legend_entry():
    # The taxonomy is the point: a group with no peaks at this time step still
    # has to say it exists, or the legend silently changes as time advances.
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    figure = viz.cir_duplex_figure(session, time_idx, list(viz.CIR_LAYERS))
    legend = [trace.name for trace in cast(tuple[Any, ...], figure.data) if trace.showlegend]
    for style in viz.PEAK_CATEGORIES.values():
        assert style["name"] in legend
    assert viz.GROUND_TRUTH_STYLE["name"] in legend
    assert "Ordinal Δτ intervals" in legend
    # One entry per name, not one per subplot row.
    assert len(legend) == len(set(legend))


def test_every_peak_category_explains_itself_in_the_chart():
    # The taxonomy lives in the Plotly legend, and what a group *means* lives
    # in the marker's own hover -- not in a table beside the chart.
    session = _reconciled_session()
    time_idx = session.session.snapshots[-1].time_idx
    figure = viz.cir_figure(
        session, time_idx, "Alice", list(viz.CIR_LAYERS), rich_hover=False
    )
    templates = " ".join(trace.hovertemplate or "" for trace in cast(tuple[Any, ...], figure.data))
    for style in viz.PEAK_CATEGORIES.values():
        assert style["explanation"].strip()
        assert style["explanation"] in templates


def test_animation_frames_carry_their_own_marker_colours():
    """The bug behind red dots on a frame whose BER was zero.

    The constellation colours every equalized symbol by whether its bits
    decoded wrong. That colour array is per point, so it has to travel in the
    frame: without it every frame was painted with frame 0's mask, and where a
    later step carried more symbols than that mask had entries the surplus
    points fell off the end of the array and came out in the colorscale's top
    colour -- red, on a step with no errors at all.
    """
    session = _reconciled_session()
    figure = viz.public_phy_animation_figure(session)
    coloured = 0
    for frame in figure.frames:
        for trace in cast(tuple[Any, ...], frame.data):
            colours = getattr(getattr(trace, "marker", None), "color", None)
            if colours is None:
                continue
            coloured += 1
            points = np.asarray(trace.x if trace.x is not None else []).size
            assert np.asarray(colours).size == points
    # The two equalized traces of every frame, and nothing silently dropped.
    assert coloured == 2 * len(figure.frames)

    # And each frame shows *its own* step's errors. The mask cannot disagree
    # with the reported BER -- `mapped_bits` is `coded_bits` padded, and the
    # LLRs are truncated to `coded_bits`, so the two comparisons are the same
    # one -- which is what made frame 0's mask leaking into every later frame
    # visible as red symbols on a step whose BER was 0.
    grouped = viz.transmissions_by_time(session)
    times = viz.animation_steps(sorted(grouped))
    for frame, time_idx in zip(figure.frames, times, strict=True):
        items = grouped[time_idx][viz.DIRECTION_ALICE_TO_BOB]
        expected = any(item.erroneous_symbol_mask.any() for item in items)
        colours = np.asarray(cast(tuple[Any, ...], frame.data)[2].marker.color)
        assert bool(colours.any()) == expected, (
            f"time step {time_idx}: frame colours disagree with its own mask"
        )


def test_an_error_free_step_has_no_error_coloured_symbol():
    session = _reconciled_session()
    grouped = viz.transmissions_by_time(session)
    for time_idx, directions in grouped.items():
        figure = viz.constellation_duplex_figure(
            directions, time_idx=time_idx, max_points=200
        )
        for row, direction in enumerate(
            (viz.DIRECTION_ALICE_TO_BOB, viz.DIRECTION_BOB_TO_ALICE)
        ):
            items = directions.get(direction) or []
            if not items or any(
                item.erroneous_symbol_mask.any() for item in items
            ):
                continue
            colours = np.asarray(cast(tuple[Any, ...], figure.data)[row * 3 + 2].marker.color)
            assert not colours.any(), (
                f"time step {time_idx} {direction}: symbols marked as bit "
                "errors on a frame that had none"
            )


def test_the_public_channel_view_shows_the_whole_run_in_seconds_and_a_frame_layout():
    _require_integration_inputs()
    at = _generated_page(points=20)
    at.session_state["offline_result_tabs"] = "Public channel"
    at.session_state["offline_phy_span"] = None
    at.session_state["offline_phy_time_axis"] = "seconds"
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    keys = [str(chart.key) for chart in at.get("plotly_chart")]
    assert any(key.startswith("offline_phy_timeline_events_None_seconds_") for key in keys)
    # The popover's body renders with the page: the layout bars and the
    # field tables of the chosen message.
    assert any(key.startswith("offline_phy_layout_") for key in keys)
    columns = [list(frame.value.columns) for frame in at.dataframe]
    assert ["Level", "Field", "Size", "What it is"] in columns
    assert ["Bytes", "Field", "Value", "Meaning"] in columns


def test_the_published_rss_is_the_receiver_s_own_reading():
    """The RSS byte is an RSSI measurement, never the simulator's value.

    Each receiver reads the power of the frames it received (signal plus
    noise, through a constant calibration offset of its own) and publishes
    the power mean of the previous step's readings; the controller's
    link-quality feed-forward reads those numbers and no SNR.
    """
    from pages.offline_keygen.reconciliation import decode_publication

    config = GeneratorConfig()
    config.eve.enabled = False
    config.security.run_nist = False
    config.public_channel.mode = "realistic"
    config.public_channel.rssi_calibration_error_db = 0.0
    session = run_experiment([_rss_session()], config).sessions[0]
    frames = session.transmissions
    assert all(f.rssi_dbm is not None for f in frames)
    clear = [f for f in frames if f.snr_db > 20]
    faded = [f for f in frames if f.snr_db < 0]
    # Well above the floor the reading is the received power itself.
    assert np.median([cast(float, f.rssi_dbm) - cast(float, f.rss_dbm) for f in clear]) == pytest.approx(0.0, abs=0.3)
    # Below the floor it reads the floor: 10 log10(1 + 1/SNR) over the RSS.
    expected = [10 * np.log10(1 + 10 ** (-f.snr_db / 10)) for f in faded]
    assert np.median([cast(float, f.rssi_dbm) - cast(float, f.rss_dbm) for f in faded]) == pytest.approx(
        float(np.median(expected)), abs=0.5
    )

    # What goes in the candidate frame is the step before's reading of the
    # link the sender receives on -- nothing at the first step.
    from pages.offline_keygen.pipeline import _measured_rss

    publications = [
        f for f in frames if f.purpose == "MPC candidate publication" and f.retries == 0
    ]
    first = decode_publication(cast(bytes, publications[0].sent_payload))
    assert first.rss_dbm is None
    for frame in publications[2:]:
        received_on = "Bob → Alice" if frame.direction.startswith("Alice") else "Alice → Bob"
        index = frames.index(frame)
        reading = _measured_rss(frames[:index], received_on, frame.time_idx)
        published = decode_publication(cast(bytes, frame.sent_payload)).rss_dbm
        if reading is None:
            assert published is None
        else:
            assert published == pytest.approx(round(reading), abs=0.5)

    # A calibration error is one offset per radio, the same all session.
    config.public_channel.rssi_calibration_error_db = 3.0
    offset = run_experiment([_rss_session(length=16)], config).sessions[0]
    for direction in ("Alice → Bob", "Bob → Alice"):
        mine = [
            cast(float, f.rssi_dbm) - cast(float, f.rss_dbm)
            for f in offset.transmissions
            if f.direction == direction and f.snr_db > 10
        ]
        assert np.ptp(mine) < 0.5
        assert abs(np.median(mine)) > 0.05


def test_every_group_is_confirmed_on_the_step_it_closes():
    """One tag per group, on the air when the group closes, not at the end.

    A single session tag at the end made every group's key conditional on
    the last one; the group size and the block-tag width both assume a
    per-group tag, so that is what goes out.
    """
    session = _budget_session("block", block_bits=512)
    groups = session.privacy_groups
    assert len(groups) > 1
    tags = [
        frame
        for frame in session.transmissions
        if frame.purpose.startswith("key confirmation")
        and (frame.crc_ok or frame.retries == 0)
    ]
    delivered = {
        int(frame.purpose.split()[-1]): frame.time_idx
        for frame in session.transmissions
        if frame.purpose.startswith("key confirmation") and frame.crc_ok
    }
    assert tags
    assert sorted(delivered) == [group.group_id for group in groups]
    for group in groups:
        assert delivered[group.group_id] == group.end_time_idx
        assert group.session_confirmation_leakage_bits == 32
    # Closed while the walk was still going: the key is usable before the end.
    last = session.session.snapshots[-1].time_idx
    assert min(group.end_time_idx for group in groups) < last


def test_a_failed_group_tag_voids_that_group_only(monkeypatch):
    from pages.offline_keygen import pipeline

    original = pipeline._group_confirmation

    def fail_second(members, snapshot, group_id, **kwargs):
        ok, bits = original(members, snapshot, group_id, **kwargs)
        return (ok and group_id != 1), bits

    monkeypatch.setattr(pipeline, "_group_confirmation", fail_second)
    session = _budget_session("block", block_bits=512)
    groups = session.privacy_groups
    assert len(groups) > 2
    assert groups[1].status == "ABORT"
    assert groups[1].reason == "key confirmation failed"
    assert groups[1].extractable_bits == 0
    survivors = [group for group in groups if group.group_id != 1]
    assert any(group.extractable_bits > 0 for group in survivors)
    assert all(group.reason != "key confirmation failed" for group in survivors)
    assert not session.security.confirmation_ok
    assert session.final_alice.size == sum(g.extractable_bits for g in groups)


def test_the_ideal_follower_reproduces_the_key_bit_for_bit():
    """The reviewer's case: an Eve walking Bob's exact path.

    She records every step's transcript and replays it when she reaches
    the point Bob measured at, so her channel is his. Running the mobile's
    own chain on it (``mobile_replay``: Bob's side of the common list, his
    CDF, his LLR rule) she must hold his raw word and the final key exactly
    -- anything less would be secrecy manufactured by the simulator.
    """
    session = _budget_session(
        "block",
        block_bits=512,
        follow_distance_m=0.0,
        hybrid_selection=("oracle_best", "self_consistency", "mobile_replay"),
    )
    replay = session.eve_strategy_results["mobile_replay"]
    assert replay.raw_eve.size == replay.raw_bob.size > 0
    np.testing.assert_array_equal(replay.raw_eve, replay.raw_bob)
    assert session.final_alice.size > 0
    final_eve = replay.final_eve[: replay.final_alice.size]
    assert np.all(np.isfinite(final_eve))
    np.testing.assert_array_equal(
        final_eve.astype(np.uint8), replay.final_alice
    )
    assert all(
        record.geometry == "ideal_follower"
        and record.source_time_idx == record.time_idx
        for record in session.eve_observations
    )
