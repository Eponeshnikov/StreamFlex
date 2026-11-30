"""The receiver-visible ground truth (component_visibility.py).

Pure numpy: a synthetic Gold-11 / RRC reference and hand-placed rays, no
Sionna and no run on disk. What is pinned is the definition itself -- what
merges, what is buried, what is a sidelobe -- since every detection rate the
offline pages report is normalised on it.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import polars as pl
import pytest

from pages import component_visibility as cv

DT = 1.25e-9
SPS = 4


@pytest.fixture(scope="module")
def kernel():
    # A random +-1 code of Gold-11 length: same sidelobe statistics, and it
    # keeps the test independent of the sdr/galois code generators.
    rng = np.random.default_rng(7)
    code = rng.choice([-1.0, 1.0], size=2047)
    taps = cv.pulse_taps("RootRaisedCosine", SPS, 32, 0.22)
    return cv.ReceiverKernel.from_reference(
        cv.reference_from_symbols(code, taps, SPS)
    )


def test_kernel_is_the_normalised_autocorrelation_at_fractional_lags(kernel):
    n = kernel.near
    q = kernel.oversample // 4  # a quarter sample late
    assert kernel.table[0, n].real == pytest.approx(1.0)
    # g(m - 1/4): the sample after the ray is closer than the one before it.
    assert abs(kernel.table[q, n + 1]) > abs(kernel.table[q, n - 1])
    # RRC pair -> raised cosine: first null one symbol out.
    assert kernel.main_lobe == pytest.approx(SPS)
    # A +-1 code of length N has ~1/N sidelobe power; the RRC takes ~3 dB.
    assert -40.0 < kernel.sidelobe_rms_db < -33.0


def test_isochronous_rays_are_one_component(kernel):
    # Fifty rays inside a quarter of a sample: one peak, not fifty misses.
    rng = np.random.default_rng(1)
    tau = 100e-9 + rng.uniform(0, 0.25 * DT, 50)
    a = rng.normal(size=50) + 1j * rng.normal(size=50)
    out = cv.link_components(a, tau, kernel, DT)
    visible = out["margin_db"] >= 0
    assert visible.sum() == 1
    assert out["n_rays"][visible][0] == 50
    assert out["delay"][visible][0] == pytest.approx(100e-9, abs=DT)


def test_resolvable_rays_stay_separate(kernel):
    tau = np.array([0.0, 20e-9, 60e-9])
    a = np.array([1.0, 0.5, 0.3], dtype=complex)
    out = cv.link_components(a, tau, kernel, DT)
    vis = out["margin_db"] >= 0
    np.testing.assert_allclose(out["delay"][vis], tau, atol=0.3 * DT)
    np.testing.assert_array_equal(out["ray_index"][vis], [0, 1, 2])
    np.testing.assert_allclose(out["dominant_fraction"][vis], 1.0)


def test_a_ray_under_the_pedestal_is_not_visible(kernel):
    # The pedestal is rho * sqrt(E); 50 dB down is far under it.
    tau = np.array([0.0, 200e-9])
    a = np.array([1.0, 10 ** (-50 / 20)], dtype=complex)
    out = cv.link_components(a, tau, kernel, DT)
    assert list(out["ray_index"][out["margin_db"] >= 0]) == [0]
    assert 1 not in out["ray_index"]


def test_a_shoulder_on_a_stronger_component_is_not_visible(kernel):
    # 5.5 samples behind a unit ray, a 0.3 ray makes a local maximum 10 dB
    # over the floor -- but the notch between the two is shallower than the
    # floor, so no receiver could call it a second path.
    shoulder = cv.link_components(
        np.array([1.0, 0.3], dtype=complex), np.array([0.0, 5.5 * DT]),
        kernel, DT, store_margin_db=-60.0,
    )
    j = list(shoulder["ray_index"]).index(1)
    assert shoulder["height_margin_db"][j] > 6.0
    assert shoulder["dip_margin_db"][j] < 0.0
    assert shoulder["margin_db"][j] == shoulder["dip_margin_db"][j]
    # Two samples further out the notch is deep and it is a path again.
    apart = cv.link_components(
        np.array([1.0, 0.3], dtype=complex), np.array([0.0, 7.0 * DT]),
        kernel, DT,
    )
    assert list(apart["ray_index"][apart["margin_db"] >= 0]) == [0, 1]


def test_noise_raises_the_floor(kernel):
    tau = np.array([0.0, 50e-9])
    a = np.array([1.0, 0.05], dtype=complex)  # -26 dB
    quiet = cv.link_components(a, tau, kernel, DT)
    noisy = cv.link_components(a, tau, kernel, DT, noise_var_norm=1e-2)
    assert (quiet["margin_db"] >= 0).sum() == 2
    assert (noisy["margin_db"] >= 0).sum() == 1
    assert noisy["floor"] > quiet["floor"]


def test_a_sidelobe_of_a_strong_ray_is_not_a_component(kernel):
    # Alone, a ray's kernel has local maxima off its main lobe; none of them
    # may come back as a path of its own, even with the floor at zero.
    out = cv.link_components(
        np.array([1.0 + 0j]), np.array([0.0]), kernel, DT,
        store_margin_db=-200.0,
    )
    assert out["delay"].size == 1


def test_pruning_never_changes_the_visible_set(kernel):
    # A strong sparse structure plus thousands of tiny diffuse rays: the ones
    # the triangle-inequality bound skips must not move any component.
    rng = np.random.default_rng(3)
    tau = np.concatenate([[0.0, 30e-9, 90e-9], rng.uniform(0, 400e-9, 5000)])
    a = np.concatenate(
        [[1.0, 0.4, 0.2], 1e-5 * (rng.normal(size=5000) + 1j * rng.normal(size=5000))]
    ).astype(complex)
    pruned = cv.link_components(a, tau, kernel, DT)
    saved = cv.PRUNE_FRACTION
    try:
        cv.PRUNE_FRACTION = 0.0
        full = cv.link_components(a, tau, kernel, DT)
    finally:
        cv.PRUNE_FRACTION = saved
    vp, vf = pruned["margin_db"] >= 0, full["margin_db"] >= 0
    np.testing.assert_array_equal(pruned["ray_index"][vp], full["ray_index"][vf])
    np.testing.assert_allclose(pruned["delay"][vp], full["delay"][vf], atol=1e-12)


def test_padding_and_masked_paths_are_ignored(kernel):
    tau = np.array([0.0, -1.0, 40e-9, 80e-9])
    a = np.array([1.0, 1.0, 0.0, 0.5], dtype=complex)
    valid = np.array([True, True, True, False])
    out = cv.link_components(a, tau, kernel, DT, valid=valid)
    assert list(out["ray_index"]) == [0]


def test_measurement_block_pads_and_unpads(kernel):
    # [B=1, Rx=2, RxA=1, Tx=1, TxA=1, T=1, P=3], second link empty.
    a = np.zeros((1, 2, 1, 1, 1, 1, 3), dtype=complex)
    a[0, 0, 0, 0, 0, 0] = [1.0, 0.5, 0.0]
    tau = np.full((1, 2, 1, 1, 1, 3), -1.0)
    tau[0, 0, 0, 0, 0] = [0.0, 30e-9, -1.0]
    chain = np.zeros((1, 2, 1, 1, 1, 3), dtype=np.int64)
    chain[0, 0, 0, 0, 0] = [0, 0x21, 0]
    block = cv.measurement_components(a, tau, kernel, DT, chain=chain)
    assert block["delay"].shape[:-1] == (1, 2, 1, 1, 1, 1)
    assert list(block["count"].ravel()) == [2, 0]
    one = cv.unpad(block, (0, 0, 0, 0, 0, 0))
    assert list(one["chain"]) == [0, 0x21]
    assert cv.unpad(block, (0, 1, 0, 0, 0, 0))["delay"].size == 0


def test_rx_time_layout_reads_tau_per_time_step(kernel):
    # On an rx->time run tau carries the time axis last: [.., P, T].
    a = np.ones((1, 1, 1, 1, 1, 2, 1), dtype=complex)
    tau = np.zeros((1, 1, 1, 1, 1, 1, 2))
    tau[..., 0, 1] = 40e-9
    block = cv.measurement_components(a, tau, kernel, DT)
    d = block["delay"][0, 0, 0, 0, 0, :, 0]
    np.testing.assert_allclose(d, [0.0, 40e-9], atol=0.3 * DT)


def test_kappa_matches_the_rayleigh_tail():
    k = cv.kappa_from_pfa(1e-3)
    assert np.exp(-(k**2)) == pytest.approx(1e-3)
    assert 20 * np.log10(k) == pytest.approx(8.39, abs=0.01)


def test_rebuilt_gold_reference_matches_the_run_length():
    params = {
        "gold_codes.degree": 11,
        "gold_codes.poly1": "Poly(x^11 + x^2 + 1, GF(2))",
        "gold_codes.poly2": "Poly(x^11 + x^5 + x^3 + x + 1, GF(2))",
        "gold_codes.index": 0,
        "iq_generator.bits_length": 2047,
        "iq_generator.bits_per_symbol": 1,
        "pulse_shaping.filter_type": "RootRaisedCosine",
        "pulse_shaping.samples_per_symbol": 4,
        "pulse_shaping.span_in_symbols": 32,
        "pulse_shaping.beta": 0.22,
    }
    k = cv.kernel_from_params(params)
    assert k.source == "rebuilt_gold"
    # Measured off the reference of the results_rt_snr_2000 run.
    assert k.sidelobe_rms_db == pytest.approx(-36.6, abs=0.3)
    # Unknown code -> the labelled fallback, never an exception.
    fallback = cv.kernel_from_params({"pulse_shaping.beta": 0.22})
    assert fallback.source == "raised_cosine_random_code"


@pytest.mark.parametrize(
    "prefix,poly",
    [
        ("gold_codes", "poly1"),
        ("m_sequences", "poly"),
        ("kasami_codes", "poly"),
    ],
)
def test_missing_code_degree_returns_rebuild_reason(prefix, poly):
    code, reason = cv.code_from_params({f"{prefix}.{poly}": "x + 1"})
    assert code is None
    assert f"missing {prefix}.degree" in reason


def _rows(label, margin, chain):
    return pl.DataFrame(
        {
            "label": label,
            "component_margin_db": margin,
            "component_chain": chain,
        },
        schema={
            "label": pl.Int64,
            "component_margin_db": pl.Float64,
            "component_chain": pl.Int64,
        },
    ).lazy()


def test_truth_cut_drops_true_rows_and_keeps_false_detections():
    from pages.filter_specs.truth import TruthCut, apply_recognisability_cut

    lf = _rows(
        [1, 1, 2, 2, 0],
        [5.0, -3.0, 1.0, -2.0, None],
        [0, 0x12, 0x2, 0x1, None],
    )
    cols = lf.collect_schema().names()
    out = apply_recognisability_cut(lf, cols, TruthCut("component_margin_db", 0.0))
    # The sub-floor hit leaves (not demoted to a false detection), the
    # sub-floor miss leaves, the false detection stays.
    assert out.collect()["label"].to_list() == [1, 2, 0]
    no_diffuse = apply_recognisability_cut(
        lf, cols, TruthCut("component_margin_db", -6.0, ("Diffuse",))
    )
    # 0x12 and 0x2 carry a diffuse bounce.
    assert no_diffuse.collect()["label"].to_list() == [1, 2, 0]
    only_los = apply_recognisability_cut(
        lf, cols,
        TruthCut("component_margin_db", -6.0, ("Specular", "Diffuse")),
    )
    assert only_los.collect()["label"].to_list() == [1, 0]


def test_json_values_normalise_to_the_same_cut():
    from pages.filter_specs.truth import TruthCut, truth_cut_from_value

    cols = ["label", "component_margin_db"]
    assert truth_cut_from_value([], cols) == TruthCut("component_margin_db", 0.0)
    assert truth_cut_from_value(3, cols) == TruthCut("component_margin_db", 3.0)
    assert truth_cut_from_value([], ["label", "recognisability"]) is None
    assert cast(TruthCut, truth_cut_from_value(0.9, ["recognisability"])).column == (
        "recognisability"
    )


def test_keep_detections_drops_only_missed_components():
    from pages.filter_specs.truth import TruthCut, apply_recognisability_cut

    lf = _rows([1, 1, 2, 2, 0], [5.0, -3.0, 1.0, -2.0, None], [0] * 4 + [None])
    out = apply_recognisability_cut(
        lf, lf.collect_schema().names(),
        TruthCut("component_margin_db", 0.0), keep_detections=True,
    )
    # The sub-floor hit stays (a real path the receiver output), the
    # sub-floor miss leaves.
    assert out.collect()["label"].to_list() == [1, 1, 2, 0]


def test_pair_sides_keeps_a_component_visible_on_either_end():
    from pages.filter_specs.truth import TruthCut, apply_recognisability_cut

    lf = pl.DataFrame(
        {
            "row_idx": [0] * 6,
            "rx_idx": [0] * 6,
            "side_idx": [0, 1, 0, 1, 0, 1],
            "matched_true_index": [7, 7, 9, 9, None, None],
            "label": [1, 2, 2, 2, 0, 0],
            # Ray 7 clears the floor on side 0 only; ray 9 on neither side.
            "component_margin_db": [2.0, -1.0, -2.0, -3.0, None, None],
        }
    ).lazy()
    cols = lf.collect_schema().names()
    cut = TruthCut("component_margin_db", 0.0)
    rowwise = apply_recognisability_cut(lf, cols, cut).collect()
    paired = apply_recognisability_cut(lf, cols, cut, pair_sides=True).collect()
    # Row by row, side 1 loses ray 7 and it turns into a one-sided event.
    assert rowwise.filter(pl.col("matched_true_index") == 7).height == 1
    # Paired, ray 7 is kept on both ends and ray 9 leaves both.
    assert sorted(
        paired.filter(pl.col("label") > 0)["matched_true_index"].to_list()
    ) == [7, 7]
    assert paired.filter(pl.col("label") == 0).height == 2
