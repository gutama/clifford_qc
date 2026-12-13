"""Independent physics, pairing, pilot and receipt checks for the transfer study."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_h2o_gate_transfer import (
    FILE, calibration, old, summarize, unique_counts,
)
from benchmarks.h2o_gate_scores import exposures
from benchmarks.h2o_gate_transfer import DRIFT, paired, pilot_root, spatial
from benchmarks.h2o_contrast_trials import corrected_table
from benchmarks.h2o_pooled_design import draw


def test_spatial_forward_distribution_against_individual_backward_readers():
    p = np.random.default_rng(6).dirichlet(np.ones(16))
    gates = [("H", (0,)), ("CZ", (0, 1)), ("CZ", (2, 0)), ("H", (2,)),
             ("S", (1,)), ("CZ", (2, 3)), ("SDG", (0,)), ("H", (3,))]
    # Hand-declared probabilities include the calibration pair and both kinds of held-out sites.
    rates = [.001, .003, .0021, .0007, .0013, .0039, .001, .0013]
    parity = corrected_table(np.zeros(4), np.zeros(4))
    masks = np.arange(16)
    forward = spatial(p, gates, 4)
    assert np.all(forward >= 0)
    np.testing.assert_allclose(forward.sum(axis=1), 1.)
    for d, prob in zip(DRIFT, forward, strict=True):
        expected = p @ parity
        for i, (gate, rate) in enumerate(zip(gates, rates, strict=True)):
            hit = exposures(4, gates[i:], masks) - exposures(4, gates[i+1:], masks)
            decay = (1-16*rate*d/15)**2 if gate[0] == "CZ" else 1-4*rate*d/3
            expected *= decay**hit.sum(axis=1)
        np.testing.assert_allclose(prob @ parity, expected, rtol=1e-12, atol=1e-14)


def test_paired_draw_common_prefix_and_marginal_cost():
    p = np.array([[.5, .5], [.25, .75], [.2, .8]])
    counts = [np.array([80, 30, 50]), np.array([50, 60, 50])]
    a, b = paired(p, counts, [1, 2, 3])
    common = draw(p, [50, 30, 50], 1)
    np.testing.assert_array_equal(a, common + draw(p, [30, 0, 0], 2))
    np.testing.assert_array_equal(b, common + draw(p, [0, 30, 0], 3))
    np.testing.assert_array_equal(a.sum(axis=1), counts[0])
    np.testing.assert_array_equal(b.sum(axis=1), counts[1])
    assert unique_counts(counts) == 190


def test_pilot_attenuates_assigned_words_once_before_solve(monkeypatch):
    bank = SimpleNamespace(group=np.array([1, 0]), mask=np.array([0, 1]), sgn=np.array([1, -1]),
                           b=dict(constants=np.array([1., 2.]), transform=np.eye(2),
                                  record={"labels": ["x"]}),
                           layout=SimpleNamespace(matrix=lambda a: np.array([[a[0]]])))
    seen = []

    def capture(entries, *args):
        seen.append(entries)
        return SimpleNamespace(ritz_vector=lambda: np.ones(1), ground_energy=entries[1]/entries[0])

    monkeypatch.setattr(old.pilot, "solve", capture)
    means = np.array([[0., .2], [.3, 0.]])
    pilot_root(bank, means, 1.)
    _, v, _ = pilot_root(bank, means, np.array([1.5, 2.]))
    np.testing.assert_allclose(seen, [[1.3, 1.8], [1.45, 1.6]])
    np.testing.assert_allclose(v, [1/np.sqrt(1.45)])


def test_calibration_checks_seed_and_shared_primitive_variance():
    row = old.baseline.framework.load_record(FILE)["rows"][0]
    calibration(row)
    row["calibration"]["primitive_variances"][-1] *= 2
    with pytest.raises(AssertionError):
        calibration(row)
    row["calibration"]["primitive_variances"][-1] /= 2
    row["seeds"][0] += 1
    with pytest.raises(AssertionError):
        calibration(row)


def test_unresolved_observations_never_count_as_bank_hits():
    rows = old.baseline.framework.load_record(FILE)["rows"]
    for row in rows:
        row["full"]["channels"][1]["on"]["estimate"] = None
    result = summarize(rows, -74.76424125480017)
    assert not result["decisions"]["full_pilot"]
    assert result["decisions"]["full"] == {"robust": False, "accuracy": False}
    for budget in result["budgets"].values():
        stats = budget["full"]["lower"]["on"]
        assert stats["hits"] == stats["resolved"] == 0
        assert stats["bank"] is stats["endpoint"] is None


def test_decision_requires_each_budget_and_each_channel():
    rows = old.baseline.framework.load_record(FILE)["rows"]
    root = -74.
    for r in rows:
        for policy, gap in (("endpoint", .001), ("full", .0008)):
            plan = r[policy]
            plan["exact"] = root+gap
            for channel in plan["channels"]:
                for key in ("off", "on"):
                    channel[key].update(estimate=root+gap)
                    channel[key]["population"].update(estimate=root+gap, delta_var=1e-5)

    def decisions():
        return summarize(rows, root)["decisions"]

    assert decisions()["full_pilot"]
    assert decisions()["full"] == {"robust": True, "accuracy": True}
    for row in rows[:3]:
        row["full"]["exact"] = root+.0011
    assert not decisions()["full_pilot"]  # five wins at 4M, eight at 16M
    for row in rows[-5:]:
        row["full"]["channels"][2]["on"]["population"]["delta_var"] *= 1.26
    assert not decisions()["full"]["robust"]
    for row in rows[-2:]:
        row["full"]["channels"][0]["on"]["estimate"] = root+.002
    assert decisions()["full"]["accuracy"]
    rows[-3]["full"]["channels"][0]["on"]["estimate"] = root+.002
    assert not decisions()["full"]["accuracy"]
    assert decisions()["endpoint"] == {"robust": True, "accuracy": True}
