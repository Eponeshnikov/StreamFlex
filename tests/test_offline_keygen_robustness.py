"""Service-link fallback, block re-coding and the frozen-channel guarantees.

Three properties of the offline key generator that no aggregate number
shows on its own:

* the service PHY picks its rung by retrying -- two attempts, then one
  rung more spreading -- and never needs an SNR estimate to do it;
* a reconciliation block that fails is re-coded at a lower rung instead
  of being thrown away, and every helper it cost is charged;
* a channel that does not change produces no new key material, both at
  the protocol (the novelty gate) and in the entropy budget (the
  same-slot dependence scan), each on its own.
"""

from __future__ import annotations

from itertools import pairwise
from typing import cast

import numpy as np
import pytest

from pages.offline_keygen.adaptive import AdaptiveController
from pages.offline_keygen.config import GeneratorConfig
from pages.offline_keygen.distributions import EmpiricalCDF
from pages.offline_keygen.domain import (
    ArqDecision,
    LinkContext,
    PeakCandidate,
    SessionInput,
    Snapshot,
)
from pages.offline_keygen.pipeline import _next_retry_rate, run_experiment
from pages.offline_keygen.public_channel import ArqRungAdapter
from pages.offline_keygen.quantization import is_stale
from pages.offline_keygen.security import (
    dependence_profile,
    party_min_entropy,
)


def _peaks(delays, confidences):
    return [
        PeakCandidate(index, float(delay), 1.0, float(confidence))
        for index, (delay, confidence) in enumerate(zip(delays, confidences))
    ]


def _config(*, realistic: bool = False) -> GeneratorConfig:
    config = GeneratorConfig(seed=11)
    config.eve.enabled = False
    config.security.run_nist = False
    config.compute.parallel_sessions = 1
    config.public_channel.mode = "realistic" if realistic else "ideal"
    return config


# -- the service link: retry, then spread -----------------------------------


def test_a_message_gets_two_attempts_per_rung_on_the_way_down():
    config = GeneratorConfig().public_channel
    ladder = config.mcs_ladder
    arq = ArqRungAdapter(config)
    schedule = arq.schedule()
    assert [rung.name for rung in schedule[:4]] == [
        ladder[0].name,
        ladder[0].name,
        ladder[1].name,
        ladder[1].name,
    ]
    assert len(schedule) == 2 * len(ladder)
    # Delivered on the third attempt: the link now sits on the rung that
    # worked, and the next message starts there.
    arq.record(attempts=3, delivered=True)
    assert arq.rung == 1
    assert arq.schedule()[0] is ladder[1]
    # Nothing arrived at any rung: the next message starts at the bottom.
    arq.record(attempts=len(arq.schedule()), delivered=False)
    assert arq.rung == len(ladder) - 1


def test_the_link_probes_upward_and_backs_off_a_failed_probe():
    config = GeneratorConfig().public_channel
    arq = ArqRungAdapter(config, rung=2)
    patience = arq.step_up_after
    for _ in range(patience):
        arq.record(attempts=1, delivered=True)
    assert arq.rung == 1 and arq.probing
    # The probe needed a retry and fell back to rung 2: the faster rung was
    # wrong, and the link waits twice as long before trying it again.
    arq.record(attempts=3, delivered=True)
    assert arq.rung == 2
    assert arq.step_up_after == 2 * patience
    for _ in range(2 * patience - 1):
        arq.record(attempts=1, delivered=True)
    assert arq.rung == 2
    arq.record(attempts=1, delivered=True)
    assert arq.rung == 1


def _fade_session(length: int = 40, *, fade: tuple[int, int] = (14, 26)):
    rng = np.random.default_rng(3)
    snapshots = []
    for time_idx in range(length):
        base = np.asarray([0.0, 4.0, 11.0, 19.0]) * 1e-9 * (
            1.0 + 0.05 * np.sin(time_idx * 0.4)
        )
        snr = -9.0 if fade[0] <= time_idx < fade[1] else 25.0
        snapshots.append(
            Snapshot(
                "fade",
                time_idx,
                0.5 * time_idx,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(base + rng.normal(0, 0.02e-9, 4), [0.97] * 4),
                _peaks(base + rng.normal(0, 0.02e-9, 4), [0.97] * 4),
                # No RSS and no noise floor anywhere: the fallback needs
                # neither, where the RSS scheduler could only fall back to
                # the fixed setting on such a run.
                link_a_to_b=LinkContext(snr_db=snr),
                link_b_to_a=LinkContext(snr_db=snr),
            )
        )
    return SessionInput("fade", "trajectory-0", "base-0", snapshots)


def test_a_fade_is_crossed_by_spreading_with_no_snr_estimate():
    config = _config(realistic=True)
    session = run_experiment([_fade_session()], config).sessions[0]
    frames = session.transmissions
    assert all(frame.predicted_snr_db is None for frame in frames)
    ladder = [rung.name for rung in config.public_channel.mcs_ladder]
    faded = [frame for frame in frames if frame.snr_db < 0]
    clear = [frame for frame in frames if frame.snr_db > 0]
    # Every faded message that got through did so on a spread rung, and it
    # reached that rung by failing twice on each faster one first.
    delivered_in_fade = [frame for frame in faded if frame.crc_ok]
    assert delivered_in_fade
    assert all(frame.mcs != ladder[0] for frame in delivered_in_fade)
    # Out of the fade the link climbs back to the fastest rung.
    assert clear[-1].mcs == ladder[0]
    candidate_frames = [
        frame for frame in faded if frame.purpose.startswith("MPC")
    ]
    assert np.mean([frame.crc_ok for frame in candidate_frames]) > 0.5


# -- reconciliation: a failed block is re-coded ----------------------------


def test_the_retry_rung_is_strictly_lower_and_stops_at_the_bottom():
    config = GeneratorConfig()
    ladder = sorted(config.ldpc.candidate_rates)
    step = _next_retry_rate(0.95, 0.001, controller=None, ldpc_config=config.ldpc)
    assert step is not None
    rate, bdr = step
    assert rate < 0.95 and bdr > 0.001
    assert _next_retry_rate(
        ladder[0], 0.3, controller=None, ldpc_config=config.ldpc
    ) is None


def _noisy_session(length: int = 160, noise_ps: float = 60.0) -> SessionInput:
    rng = np.random.default_rng(5)
    snapshots = []
    for time_idx in range(length):
        base = (
            np.asarray([0.0, 3.0, 8.0, 15.0, 23.0, 30.0])
            + np.asarray([0.0, 0.6, 1.1, 0.8, 1.3, 0.9])
            * np.sin(time_idx * np.asarray([0, 0.3, 0.21, 0.17, 0.26, 0.11]))
        ) * 1e-9
        snapshots.append(
            Snapshot(
                "noisy",
                time_idx,
                0.5 * time_idx,
                float(time_idx),
                np.asarray([time_idx, 0.0, 0.0]),
                _peaks(base + rng.normal(0, noise_ps * 1e-12, 6), [0.97] * 6),
                _peaks(base + rng.normal(0, noise_ps * 1e-12, 6), [0.97] * 6),
            )
        )
    return SessionInput("noisy", "trajectory-0", "base-0", snapshots)


def test_a_block_coded_too_high_is_rescued_and_every_helper_is_charged(
    monkeypatch,
):
    # An estimator that is badly optimistic: every first attempt is coded
    # at the top of the ladder, far above what these bits carry.
    monkeypatch.setattr(
        AdaptiveController,
        "predicted_block_bdr",
        lambda self, confidences, *, bound=True: 0.0005,
    )
    config = _config()
    session = run_experiment([_noisy_session()], config).sessions[0]
    retried = [block for block in session.ldpc_blocks if block.attempts > 1]
    assert retried, "no block needed a second attempt"
    rescued = [block for block in retried if block.confirmation_ok]
    assert rescued, "a re-coded block never confirmed"
    for block in retried:
        rates = block.attempt_rates
        assert len(rates) == block.attempts
        assert all(b < a for a, b in pairwise(rates))
        # (n - k1) + (n - k2) + ...: every helper went out over these bits.
        expected = sum(block.n - round(rate * block.n) for rate in rates)
        assert abs(block.information_leakage_bits - expected) <= block.attempts
        assert block.retry_leakage_bits > 0
    retry_frames = [
        frame for frame in session.transmissions if "retry" in frame.purpose
    ]
    assert retry_frames

    config.ldpc.max_block_retries = 0
    baseline = run_experiment([_noisy_session()], config).sessions[0]
    assert all(block.attempts == 1 for block in baseline.ldpc_blocks)
    assert int(session.reconciled_alice.size) > int(
        baseline.reconciled_alice.size
    )


# -- a channel that does not change ------------------------------------------


def _frozen_session(length: int = 150, *, drift: float = 0.0) -> SessionInput:
    delays = np.asarray([0.0, 3.1, 7.9, 12.4, 20.2, 26.7]) * 1e-9
    snapshots = []
    for time_idx in range(length):
        now = delays * (1.0 + drift * time_idx)
        snapshots.append(
            Snapshot(
                "frozen",
                time_idx,
                0.1 * time_idx,
                0.0,
                np.zeros(3),
                _peaks(now, [0.97] * delays.size),
                _peaks(now, [0.97] * delays.size),
            )
        )
    return SessionInput("frozen", "trajectory-0", "base-0", snapshots)


def test_stale_is_a_rank_distance_not_a_value_distance():
    model = EmpiricalCDF()
    for value in np.linspace(1e-9, 2e-9, 100):
        model.add(float(value))
    assert is_stale(1.5e-9, 1.5e-9, model, 2, 0.5)
    assert is_stale(1.5e-9 + 1e-15, 1.5e-9, model, 2, 0.5)
    assert not is_stale(1.9e-9, 1.5e-9, model, 2, 0.5)
    assert not is_stale(1.5e-9, None, model, 2, 0.5)


def _frozen_config() -> GeneratorConfig:
    # A replayed interval ranks at the middle of its own spike, which is a
    # bin edge; left to itself the guard band would erase every symbol and
    # the gate would have nothing to decide. Pinning the guard at zero is
    # what lets the frozen symbols out, as a pooled real profile does.
    config = _config()
    config.adaptation.initial_guard_band = 0.0
    config.adaptation.pinned = ("guard_band",)
    return config


@pytest.mark.parametrize("drift", [0.0, 1e-6])
def test_a_frozen_channel_pays_out_once_per_profile(drift):
    config = _frozen_config()
    session = run_experiment([_frozen_session(drift=drift)], config).sessions[0]
    accepted = [event for event in session.quantization_events if event.accepted]
    per_profile: dict[int, int] = {}
    for event in accepted:
        per_profile[event.profile_index] = (
            per_profile.get(event.profile_index, 0) + 1
        )
    assert per_profile and max(per_profile.values()) == 1
    assert session.bit_yield["novelty_loss_bits"] > 0
    assert int(session.final_alice.size) == 0


def test_without_the_gate_the_budget_still_refuses_a_frozen_channel():
    config = _frozen_config()
    config.quantization.novelty_gate = False
    session = run_experiment([_frozen_session()], config).sessions[0]
    # The symbols do come out now, again and again, and they reconcile
    # perfectly -- the entropy budget is what has to say they are one
    # measurement repeated.
    assert int(session.reconciled_alice.size) > 0
    assert int(session.final_alice.size) == 0


def test_the_same_slot_scan_sees_a_profile_repeating_itself():
    rng = np.random.default_rng(0)
    # Eight profiles of three bits each, every snapshot: the words are
    # random across profiles but each profile repeats its own word.
    words = rng.integers(0, 2, size=(8, 3))
    snapshots = 60
    bits = np.tile(words.ravel(), snapshots).astype(np.uint8)
    keys = np.tile(
        np.asarray([p * 64 + b for p in range(8) for b in range(3)]), snapshots
    )
    positions = np.repeat(np.arange(snapshots, dtype=np.float64), 24)
    blind = dependence_profile(bits, positions, lags=(1.0,), bit_lags=(1, 2, 3))
    assert max(row[2] for row in blind) < 0.2
    seen = dependence_profile(
        bits,
        positions,
        lags=(1.0,),
        bit_lags=(1, 2, 3),
        symbol_keys=keys,
        emission_lags=(1, 2),
    )
    emission = [row for row in seen if row[0] == "emission"]
    assert emission and min(row[2] for row in emission) > 0.9
    entropy = party_min_entropy(
        bits,
        bits.size,
        0.5,
        1.0,
        positions,
        (1.0,),
        (1, 2, 3),
        keys,
        (1, 2),
    )[0]
    assert entropy < 0.1 * bits.size


def test_the_positional_scan_reads_block_order_as_measurement_order():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, size=400).astype(np.uint8)
    positions = np.arange(400, dtype=np.float64)
    # Two quality buffers: the second block restarts at step 0.
    order = np.r_[np.arange(0, 400, 2), np.arange(1, 400, 2)]
    shuffled = dependence_profile(bits[order], positions[order], lags=(1.0,))
    straight = dependence_profile(bits, positions, lags=(1.0,))
    assert [row for row in shuffled if row[0] == "position"] == [
        row for row in straight if row[0] == "position"
    ]


def test_every_frame_records_why_its_message_started_on_its_rung():
    from pages.offline_keygen.explain import arq_story, frame_groups

    config = _config(realistic=True)
    session = run_experiment([_fade_session()], config).sessions[0]
    frames = session.transmissions
    assert all(frame.arq is not None for frame in frames)
    for direction in {frame.direction for frame in frames}:
        # One decision object per message, in air order.
        decisions = []
        for frame in frames:
            assert frame.arq is not None
            if frame.direction == direction and (
                not decisions or frame.arq is not decisions[-1]
            ):
                decisions.append(frame.arq)
        assert decisions[0].start_rung == config.public_channel.mcs_ladder[0].name
        for before, after in pairwise(decisions):
            # A message starts exactly where the previous one left the link.
            assert after.start_rung == before.next_rung
            assert after.streak == before.next_streak
            assert after.step_up_after == before.next_step_up_after
        assert all(decision.reason for decision in decisions)
    # The attempts of one message went out in the order of its plan.
    for frame in frames:
        assert frame.mcs == cast(ArqDecision, frame.arq).schedule[frame.retries]
    step = next(frame.time_idx for frame in frames if frame.retries)
    group = next(
        group
        for group in frame_groups([f for f in frames if f.time_idx == step])
        if len(group) > 1
    )
    story = cast(str, arq_story(group))
    assert "Tries:" in story
    assert cast(ArqDecision, group[0].arq).start_rung in story
