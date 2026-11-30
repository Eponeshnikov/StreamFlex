"""streamlit.testing coverage for the CodeGenerator plugins
(Gold / M-Sequence / Kasami) across selection modes, degrees, index
specs and output formats."""

import numpy as np
import pytest
from testlib import (
    GOLD_FORMATS,
    MSEQ_FORMATS,
    assert_clean,
    gold_manual_ws,
    gold_ws,
    kasami_ws,
    merge,
    mseq_ws,
    run_app,
    shared_data,
)


def _values(fmt, results):
    arr = np.asarray(results, dtype=float)
    return arr


@pytest.mark.parametrize("degree", [5, 6, 7])
@pytest.mark.parametrize("fmt", GOLD_FORMATS)
def test_gold_auto_degree_format(degree, fmt):
    at = run_app(["gold"], gold_ws(degrees=(degree,), indices="0-1", fmt=fmt))
    assert_clean(at)
    codes = shared_data(at)["gold_codes"]
    assert len(codes) == 2
    for i, code in enumerate(codes):
        info = code["config_info"]
        assert info["plugin_key"] == "gold_codes"
        assert info["id"] == i
        assert info["parameters"]["degree"] == degree
        arr = _values(fmt, code["results"])
        assert arr.shape == (2**degree - 1,)
        expected = {-1.0, 1.0} if fmt == "bipolar" else {0.0, 1.0}
        assert set(np.unique(arr)) <= expected


@pytest.mark.parametrize(
    "indices,expected",
    [("0", 1), ("0-4", 5), ("0,2,7", 3), ("1-3,5", 4), ("30", 1)],
)
def test_gold_index_specs(indices, expected):
    at = run_app(
        ["gold"], gold_ws(degrees=(5,), indices=indices, fmt="binary")
    )
    assert_clean(at)
    codes = shared_data(at)["gold_codes"]
    assert len(codes) == expected
    got = [c["config_info"]["parameters"]["index"] for c in codes]
    assert got == sorted(got)


def test_gold_out_of_range_indices_are_dropped():
    # Degree 5 → max index 30; 31+ must be ignored, not crash.
    at = run_app(
        ["gold"], gold_ws(degrees=(5,), indices="29-35", fmt="binary")
    )
    assert_clean(at)
    codes = shared_data(at)["gold_codes"]
    assert [c["config_info"]["parameters"]["index"] for c in codes] == [29, 30]


def test_gold_multiple_degrees_in_one_run():
    at = run_app(["gold"], gold_ws(degrees=(5, 6), indices="0", fmt="binary"))
    assert_clean(at)
    codes = shared_data(at)["gold_codes"]
    assert {c["config_info"]["parameters"]["degree"] for c in codes} == {5, 6}
    lengths = {len(np.asarray(c["results"])) for c in codes}
    assert lengths == {31, 63}


def test_gold_manual_preferred_pair():
    at = run_app(
        ["gold"],
        gold_manual_ws(
            degree=5, poly1="101001", poly2="111101", indices="0-2"
        ),
    )
    assert_clean(at)
    codes = shared_data(at)["gold_codes"]
    assert len(codes) == 3
    params = codes[0]["config_info"]["parameters"]
    assert str(params["poly1"]) != str(params["poly2"])


def test_gold_manual_invalid_pair_reports_error():
    # Same polynomial twice is not a preferred pair → error, no codes.
    at = run_app(
        ["gold"], gold_manual_ws(degree=5, poly1="101001", poly2="101001")
    )
    assert not at.exception
    assert any("preferred pair" in str(e.value) for e in at.error)
    assert not shared_data(at).get("gold_codes")


def test_gold_bipolar_autocorrelation_peak():
    at = run_app(["gold"], gold_ws(degrees=(6,), indices="0", fmt="bipolar"))
    assert_clean(at)
    code = np.asarray(shared_data(at)["gold_codes"][0]["results"], dtype=float)
    n = len(code)
    acf = np.array([np.dot(code, np.roll(code, k)) for k in range(n)])
    assert acf[0] == n
    # Gold codes: off-peak periodic correlation bounded by t(m)=2^((m+2)/2)+1.
    bound = 2 ** ((6 + 2) // 2) + 1
    assert np.max(np.abs(acf[1:])) <= bound


@pytest.mark.parametrize("degree", [4, 5, 6])
@pytest.mark.parametrize("fmt", MSEQ_FORMATS)
def test_mseq_degree_format(degree, fmt):
    at = run_app(["mseq"], mseq_ws(degrees=(degree,), indices="1", fmt=fmt))
    assert_clean(at)
    codes = shared_data(at)["m_sequences"]
    assert len(codes) == 1
    arr = np.asarray(codes[0]["results"], dtype=float)
    assert arr.shape == (2**degree - 1,)
    if fmt == "bipolar":
        assert set(np.unique(arr)) <= {-1.0, 1.0}


def test_mseq_ideal_autocorrelation():
    # Bipolar m-sequences have exact -1 off-peak periodic autocorrelation.
    at = run_app(["mseq"], mseq_ws(degrees=(6,), indices="1", fmt="bipolar"))
    assert_clean(at)
    code = np.asarray(
        shared_data(at)["m_sequences"][0]["results"], dtype=float
    )
    n = len(code)
    acf = np.array([np.dot(code, np.roll(code, k)) for k in range(n)])
    assert acf[0] == n
    assert np.allclose(acf[1:], -1.0)


def test_mseq_multiple_indices():
    at = run_app(["mseq"], mseq_ws(degrees=(5,), indices="1,3", fmt="bipolar"))
    assert_clean(at)
    assert len(shared_data(at)["m_sequences"]) == 2


@pytest.mark.parametrize("degree", [4, 6])
@pytest.mark.parametrize("fmt", ["binary", "bipolar"])
def test_kasami_degree_format(degree, fmt):
    at = run_app(
        ["kasami"], kasami_ws(degrees=(degree,), indices="0", fmt=fmt)
    )
    assert_clean(at)
    codes = shared_data(at)["kasami_codes"]
    assert len(codes) >= 1
    arr = np.asarray(codes[0]["results"], dtype=float)
    assert arr.shape == (2**degree - 1,)
    expected = {-1.0, 1.0} if fmt == "bipolar" else {0.0, 1.0}
    assert set(np.unique(arr)) <= expected


def test_all_three_generators_share_data_manager():
    states = merge(
        gold_ws(degrees=(5,), indices="0", fmt="binary"),
        mseq_ws(degrees=(5,), indices="1", fmt="bipolar"),
        kasami_ws(degrees=(4,), indices="0", fmt="binary"),
    )
    at = run_app(["gold", "mseq", "kasami"], states)
    assert_clean(at)
    sd = shared_data(at)
    assert sd["gold_codes"] and sd["m_sequences"] and sd["kasami_codes"]
