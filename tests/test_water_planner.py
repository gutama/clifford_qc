"""Forward planning, contaminated contrast, and family-level inference checks."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_water_planner import calibration, decisions, summarize
from benchmarks.h2o_endpoint_variance import pattern
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA
from benchmarks.run_ordinary_followup import assignment, probes
from benchmarks.run_water_planner import (
    CASES, EARLY_PROBE, assignment_counts, gate_counts, planning_inputs,
)


@pytest.mark.parametrize("case", CASES)
def test_charged_gate_probes_and_calibration(case):
    i = 1003
    rates = pattern(i, 10)
    _, rate = CASES[case]
    early = gate_counts(i, EARLY_PROBE, rates, rate)
    np.testing.assert_array_equal(early, probes(i, 5, rates, rate)[[0, 10]])
    e = [gate_counts(i, j, rates*d, rate).tolist() for j, d in enumerate(DRIFT, 1)]
    row = dict(assignment=assignment_counts(i, rate).tolist(), early=early.tolist(), refresh=e)
    var = calibration(row, i, rate)
    assert np.shape(var) == (3, 50)
    assert np.all(np.asarray(var) > 0)
    row["refresh"][1][0][0] += 1
    with pytest.raises(AssertionError):
        calibration(row, i, rate)


def test_contaminated_gate_contrast_cancels_common_preparation_at_population():
    # A gate probe has just one intended excitation in its one branch.
    a, b = ALPHA[:10], BETA[:10]
    for _, rate in CASES.values():
        for decay in (.64, .91):
            flip = (1-decay)/2
            transition = np.array([[1-flip, flip], [flip, 1-flip]])
            prep = np.array([[1., rate], [0., 1-rate]])
            for alpha, beta in zip(a, b, strict=True):
                read = np.array([[1-alpha, beta], [alpha, 1-beta]])
                assignment_matrix = read @ prep
                probe_matrix = read @ transition @ prep
                assert (np.linalg.det(probe_matrix)/np.linalg.det(assignment_matrix)
                        == pytest.approx(decay))


def test_forward_planning_uses_row_totals_and_fitted_assignment_only():
    # A bare one-qubit |1> register gives an independently known model row.
    setting = SimpleNamespace(clifford=SimpleNamespace(gates=[]))
    bank = SimpleNamespace(probs=np.array([[0., 1.]]), n=1, b={"settings": [setting]})
    early = SimpleNamespace(log_inverse=np.zeros(2))
    cal = assignment(np.array([.03]), np.array([.05]))
    for h in (np.array([[3, 97]]), np.array([[9, 91]])):
        empirical, model = planning_inputs(bank, h, cal, early)
        np.testing.assert_array_equal(empirical, h)
        np.testing.assert_allclose(model, [[5., 95.]])


def test_decision_requires_all_channels_and_family_interval():
    x = np.ones(32)
    y = np.r_[np.full(24, .5), np.ones(8)]
    assert decisions(x, y, [.9]*3, [24]*3)["passed"]
    assert not decisions(x, y, [.9, .901, .9], [32]*3)["precision"]
    result = decisions(x, y, [.8]*3, [32, 23, 32])
    assert result["precision"] and not result["passed"]
    y[0] = 1.
    assert not decisions(x, y, [.8]*3, [32]*3)["precision"]
    y = np.r_[np.full(31, .8), 5.]
    result = decisions(x, y, [.8]*3, [32]*3)
    assert result["loss_ratio"] < 1 <= result["interval"][1]
    assert not result["precision"]


def test_realized_hits_are_distinct_from_conditional_loss():
    def arm(variance, errors):
        obs = [dict(estimate=e/1000, calibration_var=4.e-6,
                    population=dict(delta_var=variance, estimate=.0005)) for e in errors]
        return dict(observations=obs)

    rows = [dict(info=dict(root=0.), arms=dict(
        empirical=arm(1.e-6, [1.6, 2., 0.]), model=arm(.8e-6, [2., -1.6, 0.]))) for _ in range(32)]
    r = summarize(rows)
    assert r["decision"]["wins"] == 32
    assert r["decision"]["precision"] and not r["decision"]["accuracy"]
    assert r["gains"] == [0, 32, 0] and r["losses"] == [32, 0, 0]
    assert r["model"]["mean_loss"] == pytest.approx(1.05)
    assert r["empirical"]["mean_loss"] == pytest.approx(1.25)
    assert r["model"]["calibration_se"] == [2.]*3
