"""Independent moment identities, pairing and decision boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_ordinary_sequence import compare, verify_fit
from benchmarks.run_ordinary_confirmation import BUDGETS, decision, endpoint
from benchmarks.run_ordinary_followup import (
    CENSUS, EARLY_PROBE, N, corrected, identify, mixture, paired_calibration, transfer,
)


def test_known_single_toggle_mixture_recovers_ideal_quotient():
    diag = np.array([[.04, .8], [.2, 2.], [-.08, .1]])
    pi = np.array([.007, .003])
    mean = np.r_[1-pi.sum(), pi] @ diag
    shift = -2.
    assert mixture(diag, shift, pi) == pytest.approx(shift+mean[0]/mean[1])
    value, gradient = corrected(mean, shift, diag, pi)
    assert value == pytest.approx(-1.95)
    for j in (0, 1):
        step = np.eye(2)[j]*1e-6
        slope = (corrected(mean+step, shift, diag, pi)[0]-corrected(mean-step, shift, diag, pi)[0])/2e-6
        assert slope == pytest.approx(gradient[j])
    with pytest.raises(ArithmeticError):
        corrected([1., .01], shift, diag, pi)


def test_repeated_moments_break_single_read_degeneracy():
    a, beta, failure = .98, .013, .004
    marginal = failure*a+(1-failure)*beta
    joint = failure*a*a+(1-failure)*beta*beta
    pair = np.array([[joint, marginal-joint, marginal-joint, 1-2*marginal+joint]])
    data = dict(pair=pair*N, zero=[(1-a)*N], hf1=[marginal*N], hf2=[marginal*N])
    _, first, fitted, naive, separate = identify(data)
    np.testing.assert_allclose([first[0], fitted[0], naive[0], separate[0]],
                               [marginal, beta, 0., failure], atol=1e-14)
    data["hf2"] = [0]
    assert identify(data)[3][0] < 0
    assert identify(data)[4][0] == separate[0]


def test_draw_accounting_and_streams():
    for n in (8, 10):
        c = paired_calibration(n, n-4, .001, np.random.default_rng(14))
        p, s = np.array(c["pair"]), np.array(c["relaxed"])
        np.testing.assert_array_equal(p.sum(1), np.full(n, N))
        np.testing.assert_array_equal(s.reshape(n, 2, 2).sum(2), p.reshape(n, 2, 2).sum(2))
        assert (s[:, 0] >= p[:, 0]).all() and (s[:, 2] > p[:, 2]).all()
        blocks = [set(range(100*j, 100*j+3*n)) for j in (1, 2, 3, EARLY_PROBE)]
        assert len(set.union(*blocks, {400, 401})) == 12*n+2
        for pilot in BUDGETS:
            total = endpoint(SimpleNamespace(n=n), pilot)
            counts = np.array([2, 40000, total-40002])
            _, lower = transfer((None, counts))
            assert np.all((lower >= 2) & (lower <= counts))
            assert lower.sum()+CENSUS+pilot+400000+60000*n == 16000000
    assert CENSUS == 2*N


def test_decisions_require_both_levels_and_every_drift():
    def fit(v):
        return dict(observations=[dict(variance=v, population=0.)]*3)

    def rows(wins):
        return [dict(info=dict(root=0.), fits=[fit(1.), fit(.4 if k < wins else 1.)]) for k in range(32)]

    assert decision([rows(32), rows(24)])["pilot"] == 3920000
    assert decision([rows(32), rows(23)])["pilot"] == 7840000
    x, y = np.array([.2]*6+[1.]*2), np.ones(8)
    assert compare(x, y, np.array([.9]*3))["passed"]
    assert not compare(x, y, np.array([.8, .91, .8]))["passed"]
    assert not compare(x+np.array([0.]*7+[6.]), y)["passed"]
    assert not compare(np.r_[x[1:], 1.], y)["passed"]


def test_reject_bad_endpoint_receipt():
    h = "01"*32
    arm = dict(cert=dict(matrix=0., steps=[[h, h, 0., 200, 2]]*3),
               observations=[dict(hist=h, oracle=0., variance=.02, shot=.01, cal=.01,
                                  mean=[1., 2.], estimate=.5)]*3)
    verify_fit(arm, 1, 0., 200)
    with pytest.raises(AssertionError):
        verify_fit(arm, 1, 0., 201)
    arm["observations"][0]["mean"][1] = 1.
    with pytest.raises(AssertionError):
        verify_fit(arm, 1, 0., 200)
