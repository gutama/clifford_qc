"""Numerical invariants of the pooled-covariance and contrast screen."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import h2o_contrast_trials as trials
from benchmarks.h2o_pooled_design import G, K, N, Bank, estimate, ridge, stream, walsh
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration, _scores


def test_walsh_word_and_joint_score_conventions():
    rng = np.random.default_rng(290)
    x = rng.standard_normal((2, K))
    np.testing.assert_allclose(walsh(walsh(x))/K, x, atol=1e-14)
    b = SimpleNamespace(masks=[np.array([512, 3, 515])], sign=[np.array([-1., 1., -1.])])
    h = np.zeros((1, K))
    h[0, [0, 1, 512, 513]] = [3, 5, 2, 1]
    z = np.repeat([0, 1, 512, 513], [3, 5, 2, 1])
    direct = np.array([[-(-1.)**(v >> 9), (-1.)**(v & 1), -(-1.)**((v >> 9)+(v & 1))] for v in z])
    cov = Bank.moments(b, h)[0][0]
    np.testing.assert_allclose(cov, np.cov(direct.T))
    means, blocks = estimate(h, [walsh(np.eye(K)[[i]]) for i in (512, 3)], np.zeros(2))
    np.testing.assert_allclose(means, (direct[:, :2]*[-1, 1]).mean(axis=0))
    np.testing.assert_allclose(blocks[:, :, 0], np.cov((direct[:, :2]*[-1, 1]).T)/len(z))


def test_corrected_scores_and_shared_calibration_match_reference(monkeypatch):
    monkeypatch.setattr(trials, "G", 2)
    cal = ReadoutCalibration("test", 1, tuple(range(10, 20)), tuple(range(24, 34)), 1000, 1000)
    model = trials.Calibration(cal)
    h = np.zeros((2, K))
    h[:, [0, 1, 512, 513]] = [[3, 5, 2, 1], [7, 2, 9, 2]]
    b = SimpleNamespace(masks=[np.array([512, 3, 515])]*2, sign=[np.array([-1., 1., -1.])]*2)
    setting = SimpleNamespace(n=N, readouts={1: (-1, (0,)), 2: (1, (8, 9)), 3: (-1, (0, 8, 9))})
    cov, jac, ranges, pvar = model.moments(b, h)
    for i, row in enumerate(h):
        group = SimpleNamespace(hist={format(x, "010b"): row[x] for x in np.flatnonzero(row)},
                                shots=int(row.sum()))
        ref = _scores(group, setting, cal)
        np.testing.assert_allclose(cov[i], ref.covariance, atol=1e-13)
        np.testing.assert_allclose(jac[i], ref.jacobian, atol=1e-13)
        np.testing.assert_allclose(ranges[i], ref.ranges)
    total = sum(jac)
    np.testing.assert_allclose(model.shared(b, h, [np.eye(3)]*2), (total*pvar) @ total.T)


def test_contrast_uses_cross_covariance_and_respects_denominator_guard():
    mean = np.array([0., 1., -.01, 1., -.05, .04])
    cov = np.diag([1., 0., .001**2, 0., .001**2, 0.])
    choice, contrasts = trials.select(mean, cov, [0., 0., 0.])
    assert choice == 1 and contrasts[0][1] == pytest.approx(.001)
    assert contrasts[1] is None
    cov[2, 2] = .01**2
    assert trials.select(mean, cov, [0., 0., 0.])[0] == 0


def test_shrinkage_streams_and_shot_totals():
    np.testing.assert_allclose(ridge(np.array([80, 80, 80]), np.array([11, 201, 2001])),
                               [.35, .1, .025])
    seeds = [stream(phase, cell, i, k) for phase in (2, 3, 4)
             for cell in range(3) for i in range(32) for k in range(8)]
    assert len(seeds) == len(set(seeds))
    ans = trials.protected(100000, [np.ones((1, 1))]*G, [np.zeros((1, 1))]*G, None, [1.])
    assert ans.sum() == 100000 and ans.min() >= 2


def test_audit_rejects_a_changed_switch_or_inconsistent_contrast():
    from benchmarks.check_h2o_pooled_contrast import check_selection

    mean = np.array([0., 1., -.01, 1., -.05, .04])
    cov = np.diag([1., 0., .001**2, 0., .001**2, 0.])
    shifts = [0., 0., 0.]
    choice, pairs = trials.select(mean, cov, shifts)
    validation = dict(mean=mean, shot_cov=cov, calibration_cov=np.zeros_like(cov), contrasts=pairs)
    row = dict(validation=validation, choice=choice, shifts=shifts)
    check_selection(row)
    with pytest.raises(AssertionError):
        check_selection({**row, "choice": 0})
    pairs[0][1] = 0.
    with pytest.raises(AssertionError):
        check_selection(row)


def test_audit_checks_endpoint_numerics_and_budget():
    from benchmarks.check_h2o_pooled_contrast import check_endpoint

    direction = np.stack([np.eye(7)[0], np.zeros(7)], axis=-1).tolist()
    cov = np.eye(2)*1e-4
    diag = dict(iterations=[1, 2], residual=[1e-10]*2, conservation=0., gap=0.,
                weights_sha256="a"*64)
    row = dict(direction=direction, shift=1., exact=1., selection=0., estimate=1.,
               shot_cov=cov, predicted_cov=cov, calibration_cov=np.zeros_like(cov),
               delta_var=1e-4, mean=[0., 1.], shots=2*G, counts=[2]*G, solver=diag,
               seed=99, hist_sha256="b"*64, population=1., population_var=1e-4)
    args = (2*G, 99, direction, 1., np.eye(7), np.eye(7), 1., False)
    check_endpoint(row, *args)
    for change in (dict(estimate=0.), dict(counts=[3]*G), dict(shot_cov=-cov),
                   dict(delta_var=1.), dict(solver={**diag, "residual": [.1, 0.]})):
        with pytest.raises(AssertionError):
            check_endpoint({**row, **change}, *args)
