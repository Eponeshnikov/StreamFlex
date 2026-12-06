"""The calibration phase, the 90B budget and the methodology report.

What the reviewer asked the generator to show, pinned on synthetic walks
whose answers are known in advance:

* no key bit is produced before a calibration of decorrelated Δτ exists,
  and the key phase keeps the same decorrelation lag;
* the lag found is the one the synthetic autocorrelation implies;
* the SP 800-90B estimators read a fair coin as ~1 bit, a constant as 0
  and a Markov chain near its own entropy rate;
* labels shifted by a receiver timing residual are recovered;
* the export holds every trajectory.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from itertools import pairwise
from typing import cast

import numpy as np
import polars as pl
import pytest

from pages.offline_keygen import methodology, sp800_90b
from pages.offline_keygen.config import GeneratorConfig
from pages.offline_keygen.domain import PeakCandidate, SessionInput, Snapshot
from pages.offline_keygen.export import export_experiment
from pages.offline_keygen.ingest import realign_component_labels
from pages.offline_keygen.pipeline import run_experiment

# -- SP 800-90B ---------------------------------------------------------------


def test_a_fair_coin_reads_close_to_one_bit():
    bits = np.random.default_rng(1).integers(0, 2, 20_000)
    estimate = sp800_90b.estimate(bits)
    # The collision estimator's own 99% bound is what sets the minimum on
    # a 20k-bit stream; every other estimator is above 0.9.
    assert estimate.min_entropy > 0.75
    assert estimate.markov > 0.9 and estimate.most_common_value > 0.9


def test_a_constant_stream_has_no_entropy():
    assert sp800_90b.estimate(np.zeros(5000, dtype=np.uint8)).min_entropy < 0.01


def test_a_markov_chain_reads_near_its_entropy_rate():
    rng = np.random.default_rng(2)
    bits = np.zeros(20_000, dtype=np.uint8)
    for i in range(1, bits.size):
        bits[i] = bits[i - 1] if rng.random() < 0.9 else 1 - bits[i - 1]
    estimate = sp800_90b.estimate(bits)
    # min-entropy rate of a flip-0.1 chain is -log2(0.9) = 0.152
    assert estimate.min_entropy < 0.2
    assert estimate.markov == pytest.approx(0.152, abs=0.05)


def test_bias_is_charged():
    bits = (np.random.default_rng(3).random(20_000) < 0.75).astype(np.uint8)
    assert sp800_90b.estimate(bits).min_entropy < -math.log2(0.74)


# -- dependence and calibration statistics ----------------------------------


def _ar1(n: int, rho: float, rng) -> np.ndarray:
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + math.sqrt(1 - rho * rho) * rng.normal()
    return x


def test_the_decorrelation_lag_is_where_the_acf_crosses_rho_max():
    rng = np.random.default_rng(4)
    ordinals = np.arange(4000)
    values = _ar1(4000, 0.9, rng)
    series = methodology.rank_series(ordinals, np.zeros(4000, dtype=int), values)
    acf = methodology.autocorrelation(series)
    lag, worst = methodology.decorrelation_lag(acf, 0.3)
    expected = math.ceil(math.log(0.3) / math.log(0.9))  # 12
    assert lag is not None and abs(lag - expected) <= 3
    assert cast(float, worst) <= 0.3


def test_dkw_bound():
    assert methodology.dkw_epsilon(1000) == pytest.approx(0.0429, abs=1e-3)
    assert methodology.dkw_required(0.01) == pytest.approx(18445, abs=5)


# -- the calibration phase inside a run -----------------------------------------


def _peaks(delays, confidences):
    return [
        PeakCandidate(index, float(delay), 1.0, float(confidence))
        for index, (delay, confidence) in enumerate(zip(delays, confidences))
    ]


def _walk(length: int = 900, rho: float = 0.8, seed: int = 6) -> SessionInput:
    """Six paths whose gaps drift as AR(1) processes, seen by both ends."""
    rng = np.random.default_rng(seed)
    gaps = np.stack([_ar1(length, rho, rng) for _ in range(5)], axis=1)
    base = np.asarray([3.0, 5.0, 7.0, 8.0, 6.0])
    snapshots = []
    for t in range(length):
        spacing = (base + 1.2 * gaps[t]).clip(0.6) * 1e-9
        delays = np.concatenate([[0.0], np.cumsum(spacing)])
        snapshots.append(
            Snapshot(
                f"walk-{seed}",
                t,
                0.1 * t,
                0.5 * t,
                np.asarray([0.5 * t, 0.0, 0.0]),
                _peaks(delays + rng.normal(0, 20e-12, 6), [0.97] * 6),
                _peaks(delays + rng.normal(0, 20e-12, 6), [0.97] * 6),
            )
        )
    return SessionInput(f"walk-{seed}", f"trajectory-{seed}", "base-0", snapshots)


def _config(mode: str, intervals: int = 300) -> GeneratorConfig:
    config = GeneratorConfig(seed=5)
    config.eve.enabled = False
    config.security.run_nist = False
    config.compute.parallel_sessions = 1
    config.public_channel.mode = "ideal"
    config.initialization.decorrelation = mode
    config.initialization.min_intervals = intervals
    return config


@pytest.fixture(scope="module")
def thin_run():
    return run_experiment([_walk()], _config("thin_bits"))


def test_no_bit_is_made_during_calibration(thin_run):
    session = thin_run.sessions[0]
    init = session.initialization
    assert init["complete"]
    assert init["admitted_intervals"] >= 300
    end = init["end_time_idx"]
    assert session.quantization_events, "no symbol after calibration"
    assert min(event.time_idx for event in session.quantization_events) > end


def test_the_lag_follows_the_synthetic_acf(thin_run):
    init = thin_run.sessions[0].initialization
    expected = math.ceil(math.log(0.3) / math.log(0.8))  # 6
    assert abs(init["decorrelation_lag_steps"] - expected) <= 3


def test_every_snapshot_is_measured_but_only_decorrelated_bits_are_kept(thin_run):
    """Collect everything, drop correlated bits before reconciliation."""
    session = thin_run.sessions[0]
    init = session.initialization
    lag = init["decorrelation_lag_steps"]
    end = init["end_time_idx"]
    # Every key-phase snapshot was published and quantized...
    key_mpc = sorted({e.time_idx for e in session.mpc_events if e.time_idx > end})
    walk = [s.time_idx for s in thin_run.sessions[0].session.snapshots if s.time_idx > end]
    assert key_mpc == walk
    assert any(event.thinned for event in session.quantization_events)
    # ...but the bits that reached LDPC come from snapshots a lag apart.
    kept = sorted({e.time_idx for e in session.quantization_events if e.accepted})
    assert kept and all(b - a >= lag for a, b in pairwise(kept))
    reconciled_times = {
        record.time_idx for block in session.ldpc_blocks for record in block.records
    }
    assert reconciled_times <= set(kept)
    assert not any(e.accepted and e.thinned for e in session.quantization_events)
    assert init["key_snapshots_skipped"] > 0
    assert session.bit_yield["decorrelation_thinning_loss_bits"] == sum(
        len(e.alice.bits) for e in session.quantization_events if e.thinned
    )
    assert session.bit_yield["calibration_loss_bits"] > 0


def test_keep_all_reconciles_the_thinned_bits_too():
    session = run_experiment([_walk()], _config("keep_all")).sessions[0]
    assert not any(event.thinned for event in session.quantization_events)
    assert session.bit_yield["decorrelation_thinning_loss_bits"] == 0


def test_the_estimated_mi_caps_the_symbol_width(thin_run):
    session = thin_run.sessions[0]
    init = session.initialization
    assert init["mi_pooled_bits"] and init["mi_pooled_bits"] > 0
    cap = init["bits_cap_rank0"]
    widths = [len(e.alice.bits) for e in session.quantization_events if e.profile_index == 0]
    assert cap is not None and widths and max(widths) <= cap


def test_kgr_after_calibration_counts_the_key_phase_only(thin_run):
    aggregate = thin_run.aggregate
    session = thin_run.sessions[0]
    end = session.initialization["end_time_idx"]
    snaps = session.session.snapshots
    start = next(s for s in snaps if s.time_idx >= end)
    span = snaps[-1].elapsed_s - start.elapsed_s
    assert aggregate["key_phase_seconds"] == pytest.approx(span)
    assert aggregate["aggregate_bits_per_second_after_init"] == pytest.approx(
        aggregate["final_bits"] / span
    )


def test_keep_all_counts_independent_samples_but_uses_every_snapshot():
    session = run_experiment([_walk(900)], _config("keep_all", 150)).sessions[0]
    init = session.initialization
    assert init["complete"]
    # Calibration ends on 150 *independent* intervals (lag > 1) ...
    assert init["decorrelation_lag_steps"] > 1
    assert init["admitted_intervals"] >= 150
    # ... every recorded interval seeds the CDF ...
    assert init["seeded_intervals"] > init["admitted_intervals"]
    # ... and no key-phase snapshot is skipped.
    assert init["key_snapshots_skipped"] == 0
    raw = run_experiment(
        [_walk(900)],
        _config("keep_all", 150),
    )
    assert raw.sessions[0].initialization["end_time_idx"] == init["end_time_idx"]


def test_a_group_is_never_credited_above_the_90b_estimate(thin_run):
    for group in thin_run.sessions[0].privacy_groups:
        if math.isfinite(group.sp800_90b_per_bit_entropy):
            assert group.conditional_min_entropy_bits <= (
                group.reconciled_bits * group.sp800_90b_per_bit_entropy + 1e-6
            )


# -- oracle label realignment -------------------------------------------------


def test_labels_shifted_by_a_timing_residual_are_recovered():
    rng = np.random.default_rng(7)
    dt = 1.25e-9
    rows_det, rows_comp = [], []
    for t in range(300):
        epoch = t // 100
        offset = [14e-9, -22e-9, 5e-9][epoch] + 10e-9 * (t % 100) / 100
        comps = np.sort(rng.uniform(0, 300e-9, 4))
        for index, delay in enumerate(comps):
            rows_comp.append(
                {"row_idx": 0, "time_idx": t, "side_idx": 0,
                 "matched_true_index": index, "matched_true_delay": delay,
                 "matched_true_height": 1.0, "component_margin_db": 10.0}
            )
            # detected on the receiver's grid, shifted by the residual
            rows_det.append(
                {"row_idx": 0, "time_idx": t, "side_idx": 0,
                "time": round(float(delay + offset) / dt) * dt,
                 "current_amp_mag": 1.0, "label": 0}
            )
        rows_det.append(
            {"row_idx": 0, "time_idx": t, "side_idx": 0,
             "time": round(rng.uniform(0, 300e-9) / dt) * dt,
             "current_amp_mag": 0.05, "label": 0}
        )
    detected = pl.DataFrame(rows_det)
    components = pl.DataFrame(rows_comp)
    fixed, lost = realign_component_labels(
        detected, components, epoch_steps=100, tolerance_s=2 * dt
    )
    strong = fixed.filter(pl.col("current_amp_mag") == 1.0)
    assert cast(float, strong["label"].mean()) > 0.97
    assert lost.height < 0.03 * components.height


# -- export ---------------------------------------------------------------------


def test_the_export_holds_every_trajectory():
    result = run_experiment(
        [_walk(500, seed=8), _walk(500, seed=9)], _config("thin_bits", 150)
    )
    blob = export_experiment(result, dataset="synthetic", with_methodology=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = set(archive.namelist())
        for required in (
            "manifest.json", "trajectories.csv", "snapshots.parquet",
            "intervals.parquet", "keys.csv", "initialization.csv",
        ):
            assert required in names
        trajectories = pl.read_csv(io.BytesIO(archive.read("trajectories.csv")))
        assert trajectories.height == 2
        assert "m.decorrelation_lag_steps_rho" in trajectories.columns
        snapshots = pl.read_parquet(io.BytesIO(archive.read("snapshots.parquet")))
        assert snapshots["session_id"].n_unique() == 2
        assert snapshots.height == 1000
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["config_hash"]
        assert len([n for n in names if n.startswith("methodology/")]) == 2


def test_a_chained_session_starts_in_the_key_phase():
    config = _config("thin_bits", 200)
    config.compute.calibration_chains = 1
    result = run_experiment([_walk(700, seed=10), _walk(700, seed=11)], config)
    first, second = result.sessions
    assert first.initialization["complete"]
    assert not first.initialization["carried_from_previous_session"]
    assert second.initialization["carried_from_previous_session"]
    # No calibration of its own: symbols from its first snapshots on.
    assert min(e.time_idx for e in second.quantization_events) < 20
    assert (
        second.initialization["decorrelation_lag_steps"]
        == first.initialization["decorrelation_lag_steps"]
    )


def test_a_windowed_cdf_forgets_old_values():
    from pages.offline_keygen.distributions import EmpiricalCDF

    model = EmpiricalCDF(window=3)
    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        model.add(value)
    assert model.values == [3.0, 4.0, 5.0]
    assert model.cdf(3.5) == pytest.approx(1 / 3)


def test_the_key_never_exceeds_the_information_bound(thin_run):
    groups = thin_run.sessions[0].privacy_groups
    assert groups
    credited = 0.0
    for group in groups:
        assert math.isfinite(group.information_bound_bits)
        # What this group was credited never exceeds what the bound still
        # allowed when it closed.
        assert group.conditional_min_entropy_bits <= group.information_bound_bits + 1e-6
        credited += group.conditional_min_entropy_bits
    report = methodology.session_report(thin_run.sessions[0], bootstrap_reps=50)
    assert report["information_bound"]["upper_bound_bits"] > 0


def test_the_public_matched_count_is_charged(thin_run):
    groups = thin_run.sessions[0].privacy_groups
    assert all(group.matched_count_leakage_bits >= 0 for group in groups)
    for group in groups:
        assert group.total_leakage_bits >= group.matched_count_leakage_bits


def test_an_unfinished_calibration_is_continued_along_the_chain():
    # 400-point walks at lag ~6 hold ~330 independent intervals each: one
    # walk cannot reach 500, two can.
    config = _config("thin_bits", 500)
    config.compute.calibration_chains = 1
    first, second = run_experiment(
        [_walk(400, seed=12), _walk(400, seed=13)], config
    ).sessions
    assert not first.initialization["complete"]
    assert first.final_alice.size == 0
    assert second.initialization["carried_from_previous_session"]
    assert second.initialization["complete"]
    assert second.initialization["admitted_intervals"] >= 500


def test_benchmark_eve_columns_are_aligned_per_selection_rule():
    # The ideal follower replaying the transcript as the mobile holds Bob's
    # own observation, so her raw bits *are* Bob's: on Alice's symbol axis
    # her disagreement with Alice is exactly Bob's. A comparison of her
    # compacted stream with Alice's prefix would not reproduce it.
    from pages.offline_keygen.benchmark import session_row

    config = _config("keep_all", 150)
    config.eve.enabled = True
    config.eve.geometry = "ideal_follower"
    result = run_experiment([_walk(500, seed=11)], config).sessions[0]
    row = session_row(result, with_methodology=False)
    assert row["eve.mobile_replay.raw_eve_coverage"] == pytest.approx(1.0)
    assert row["eve.mobile_replay.raw_bdr_ae"] == pytest.approx(row["raw_bdr_ab"])
    for rule in ("oracle_best", "self_consistency"):
        assert f"eve.{rule}.raw_bdr_ae" in row
    assert row["raw_bdr_ae"] == row[f"eve.{result.active_eve_selection}.raw_bdr_ae"]


# -- protocol-free limits (fundamental.py) -----------------------------------


def _field_walk(length: int = 1200, step_m: float = 0.1, corr_m: float = 2.0, seed: int = 3):
    """Gaps that are a smooth function of position with correlation ``corr_m``.

    A straight walk; both ends see the same field plus small independent
    jitter, so I(A;B) is large at d = 0 and falls with distance on the
    field's own scale.
    """
    rng = np.random.default_rng(seed)
    rho = math.exp(-step_m / corr_m)
    gaps = np.stack([_ar1(length, rho, rng) for _ in range(3)], axis=1)
    snapshots = []
    for t in range(length):
        spacing = (np.asarray([4.0, 6.0, 5.0]) + 1.5 * gaps[t]).clip(0.6) * 1e-9
        delays = np.concatenate([[0.0], np.cumsum(spacing)])
        snapshots.append(
            Snapshot(
                "field", t, 0.01 * t, step_m * t, np.asarray([step_m * t, 0.0, 0.0]),
                _peaks(delays + rng.normal(0, 30e-12, 4), [0.97] * 4),
                _peaks(delays + rng.normal(0, 30e-12, 4), [0.97] * 4),
            )
        )
    return SessionInput("field", "trajectory-0", "base-0", snapshots)


def test_partner_at_distance_prefers_the_point_behind():
    from pages.offline_keygen.fundamental import partner_at_distance

    xyz = np.stack([np.arange(50) * 0.1, np.zeros(50), np.zeros(50)], axis=1)
    partner = partner_at_distance(xyz, 1.0, 0.04)
    assert partner[20] == 10  # behind
    assert partner[3] == 13  # nothing 1 m behind: ahead
    assert (partner_at_distance(xyz, 0.0, 0.04) == np.arange(50)).all()


def test_information_falls_with_distance_and_bounds_are_consistent():
    from pages.offline_keygen.fundamental import session_limits

    result = session_limits(
        _field_walk(), ranks=3, distances=(0.0, 0.5, 2.0, 10.0, 30.0), reps=40
    )
    mi = result["mutual_information"]
    rank0 = mi.filter(pl.col("rank") == 0).sort("distance_m")
    values = rank0["mi_copula_bits"].to_list()
    assert values[0] > 2.0
    assert values[0] > values[2] > values[-1]
    assert values[-1] < 0.2
    assert (mi["s_lower_bits"].drop_nulls() >= 0).all()
    assert (
        mi["s_lower_conservative_bits"].drop_nulls() <= mi["s_lower_bits"].drop_nulls() + 1e-12
    ).all()
    d_c = result["summary"]["decorrelation_distance_m"]
    assert d_c is not None and 0.5 < d_c <= 10.0


def test_joint_copula_mi_matches_the_gaussian_formula():
    # Two independent coordinates, each with correlation 0.9 between the
    # ends: I = 2 * -0.5 log2(1 - 0.81) = 2.40 bits. Continuous values, so
    # the lattice cap does not bind.
    from pages.offline_keygen.fundamental import joint_copula_mi

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 2))
    y = 0.9 * x + math.sqrt(1 - 0.81) * rng.normal(size=(20000, 2))
    assert joint_copula_mi(x, y) == pytest.approx(2 * -0.5 * math.log2(0.19), abs=0.05)
    assert joint_copula_mi(x, rng.normal(size=(20000, 2))) < 0.01
