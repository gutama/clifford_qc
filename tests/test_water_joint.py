"""Independent inverse, probe, and uncertainty checks for the paired water experiment."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_water_joint import assignment_covariance
from benchmarks.h2o_contrast_trials import corrected_table
from benchmarks.h2o_gate_scores import rescale, shared_gradient
from benchmarks.h2o_pooled_design import ALPHA, BETA
from benchmarks.run_ordinary_followup import assignment
from benchmarks.run_water_crosstalk import EXCESS, assignment_hist, assignment_marginals, pair_matrix
from benchmarks.water_joint import BITS, SITES, exposures, extra_logs, joint_fit, pair_statistics


@pytest.mark.parametrize("fault", [0., .001])
def test_joint_inverse_and_probe_decay(fault):
    a, b = ALPHA, BETA
    eps = np.linspace(0, EXCESS, 5)
    q = a[SITES]+(1-a-b)[SITES]*(1-(1-2*fault)**64)/2
    logs, _ = extra_logs(a, b, eps, q)
    for k in range(5):
        sl = slice(2*k, 2*k+2)
        mat = pair_matrix(a[sl], b[sl], eps[k])
        table = corrected_table(a[sl], b[sl])
        table[:, 3] *= np.exp(logs[k])
        np.testing.assert_allclose(mat.T @ table, corrected_table(np.zeros(2), np.zeros(2)), atol=1e-13)
    np.testing.assert_allclose(np.exp(logs[5:])*(1-2*fault), 1.)
    assert np.all(extra_logs(a, b, eps, a[SITES]-.001)[0][5:] < 0)
    with pytest.raises(ArithmeticError):
        extra_logs(a, b, eps, np.ones(5))


def test_only_odd_spectator_overlap_counts():
    # X2 propagates to X2 X3. The last CZ's spectator wraps to site 0.
    gates = [("CZ", (0, 1)), ("CZ", (3, 2)), ("H", (3,)), ("CZ", (8, 9))]
    hits = exposures(gates, [192, 128, 512, 32], np.zeros((4, 15), int))
    expected = np.zeros((4, 10))
    expected[[0, 1, 2, 3], [1, 5, 9, 6]] = 1
    np.testing.assert_array_equal(hits[:, 15:], expected)


def test_shared_moments_against_finite_differences():
    rng = np.random.default_rng(17)
    hist = assignment_hist(998, EXCESS)
    a, b = assignment_marginals(hist)/160000
    cal = assignment(a, b)
    gate = rng.integers(500, 2100, (15, 2))
    idle = rng.integers(1100, 3000, 5)
    fit, cov = joint_fit(cal, hist, gate, idle)
    expected = assignment_covariance(hist)
    p = np.r_[gate.ravel()/20000, idle/40000]
    ids = np.r_[20:50, 55:60]
    expected[ids, ids] = p*(1-p)/np.r_[np.full(30, 20000), np.full(5, 40000)]
    np.testing.assert_allclose(cov, expected, atol=1e-19)
    assert cov[0, 50] > 0 and cov[0, 1] > 0

    masks = [np.array([3, 768, 128, 1023]), np.array([192, 48, 12, 7])]
    sign = [np.array([1, -1, 1, 1]), np.array([-1, 1, 1, -1])]
    bank = SimpleNamespace(masks=masks, sign=sign, sizes=[4, 4])
    h = rng.integers(1, 20, (2, 1024))
    h[:, 0] += 3000
    gates = [("CZ", (i, i+1)) for i in range(0, 10, 2)]
    hits = [exposures(gates, m, rng.integers(0, 6, (4, 15))) for m in masks]
    weights = rng.normal(size=(2, 4, 2))
    jac = shared_gradient(bank, rescale(weights, hits, fit.log_inverse), cal, h, hits, fit)

    def moments(x):
        # Direct products on observed strings and raw contrast ratios.
        alpha, beta, errors = x[:10], x[10:20], x[20:50].reshape(15, 2)
        d = 1-alpha-beta
        idx = np.r_[0:10, 0:10:2]
        active = (d[idx]/(1-errors.sum(1)))**(1/np.r_[np.full(10, 128), np.full(5, 64)])
        pair = 1/(1+4*x[50:55]/(d[::2]*d[1::2]))
        spec = (1-2*(x[55:]-alpha[SITES])/d[SITES])**(-1/64)
        factors = np.r_[active, pair, spec]
        singles = (1-2*BITS+alpha-beta)/d
        total = np.zeros(2)
        for j, m in enumerate(masks):
            table = np.where(BITS[m, None, :], singles, 1.).prod(2)
            means = table @ h[j]/h[j].sum()
            total += (means*sign[j]*(factors**hits[j]).prod(1)) @ weights[j]
        return total

    x = np.r_[a, b, gate.ravel()/20000, pair_statistics(hist[0])[0], idle/40000]
    numeric = np.array([(moments(x+dx)-moments(x-dx))/2e-6 for dx in np.eye(60)*1e-6])
    np.testing.assert_allclose(jac, numeric, atol=3e-9, rtol=1e-7)
    np.testing.assert_allclose(jac.T @ cov @ jac, numeric.T @ expected @ numeric, rtol=1e-7)
