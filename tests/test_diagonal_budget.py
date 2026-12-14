"""Independent checks of actual preparation, paired acquisition and decisions."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_diagonal_budget import counts, decide, metrics
from benchmarks.h2o_endpoint_variance import prefixes
from benchmarks.noisy_readout_product import assignment_probabilities
from benchmarks.run_diagonal_budget import PILOT, mixed, preparation, site


@pytest.mark.parametrize("q", [0, 1])
def test_noisy_preparation_matches_two_dense_circuit_inputs(q):
    # The second H converts the phase from CZ into a bit. A flip after
    # measurement or after asymmetric assignment gives a different law.
    h = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
    b = np.kron(np.eye(2), h)
    u = b @ np.diag([1, 1, 1, -1]) @ b
    gates = [("H", (1,)), ("CZ", (0, 1)), ("H", (1,))]
    setting = SimpleNamespace(clifford=SimpleNamespace(gates=gates))
    ideal = abs(u[:, 2])**2
    other = abs(u[:, 2 ^ (2 >> q)])**2
    bank = SimpleNamespace(n=2, probs=ideal[None].copy(), b={"settings": [setting]})
    alpha, beta = np.array([.01, .02]), np.array([.04, .05])

    def read(p):
        return assignment_probabilities(p, alpha, beta)

    for f in (0., .001, .01, 1.):
        got = preparation(bank, q, f).probs[0]
        np.testing.assert_allclose(got, (1-f)*ideal+f*other, atol=1e-14)
        np.testing.assert_allclose(read(got), (1-f)*read(ideal)+f*read(other), atol=1e-14)
    np.testing.assert_array_equal(bank.probs[0], ideal)
    with pytest.raises(ValueError):
        preparation(bank, q, 1.1)


def test_gain_and_loss_balance_and_endpoint_counts():
    for n, endpoints in ((8, [7280000, 11200000, 13160000]), (10, [7160000, 11080000, 13040000])):
        assert sum(site(n, k) < n-4 for k in range(8)) == 4
        assert [16000000-400000-60000*n-p for p in PILOT] == endpoints
    with pytest.raises(AssertionError):
        counts([10, 20], 2, 31)


def test_paired_prefixes_allow_crossing_and_ties():
    c = np.array([[10, 4], [4, 20], [4, 8], [8, 20], [15, 6], [11, 3]])
    obs = np.array(prefixes(np.array([[.4, .6], [.9, .1]]), c, 73, 16))
    np.testing.assert_array_equal(obs.sum(2), c)
    for g in range(2):
        order = np.argsort(c[:, g])
        assert np.all(np.diff(obs[order, g], axis=0) >= 0)


def test_mixed_ratio_and_loss_have_distinct_targets():
    assert mixed([[0, 1], [2, 4]], 1., .5) == pytest.approx(1.4)
    with pytest.raises(ArithmeticError):
        mixed([[1, 0], [1, 0]], 0., .01)
    # 2 mHa physical shift and 1 mHa shot SE. Shared calibration
    # variance is reported independently and is not added to this loss.
    obs = dict(estimate=.002, calibration_var=.0001,
               population=dict(estimate=.002, delta_var=1e-6))
    arm = dict(effective=.002, channels=[obs]*3)
    fit = dict(mixed=.002, arms=dict(diagonal=arm))
    m, _ = metrics([fit]*8, "diagonal", 0.)
    assert m["loss"] == pytest.approx([5.]*8)
    assert m["mixed_hits"] == [8]*3 and m["bank_hits"] == [0]*3
    obs["estimate"] = None
    m, _ = metrics([fit]*8, "diagonal", 0.)
    assert not m["resolved"] and m["mixed_hits"] == [0]*3


def test_promotion_requires_paired_wins_at_each_level():
    def cell(loss):
        return dict(diagonal=dict(resolved=True, loss=loss, maximum=0.),
                    sector=dict(resolved=True), ratio=[1.3]*3)
    levels = [[cell([1.]*8), cell([.8]*8), cell([.6]*8)] for _ in range(3)]
    assert decide(levels)["pilot"] == 1960000
    levels[2][2] = cell([.2]*5+[1.]*3)
    assert decide(levels)["pilot"] == 3920000
    levels[0][1] = cell([.9]*7+[2.])
    levels[1][0]["ratio"][2] = 1.51
    result = decide(levels)
    assert result["pilot"] == 7840000 and result["operator"] and not result["practical"]
