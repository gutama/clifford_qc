"""Independent checks of the attenuation model and joint score derivatives."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.h2o_contrast_trials import corrected_table
from benchmarks.h2o_gate_scores import (
    DEPTHS, SHOTS, correct_moments, exposures, fit_decay, rescale, shared_gradient,
)
from benchmarks.noisy_readout_product import gate_noisy_probabilities
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration


def test_all_backward_masks_agree_with_independent_forward_noise():
    rng = np.random.default_rng(120)
    parity = corrected_table(np.zeros(3), np.zeros(3))
    p = rng.dirichlet(np.ones(8))
    gates = [("H", (2,)), ("CZ", (1, 2)), ("S", (1,)), ("H", (1,)),
             ("CZ", (0, 1)), ("SDG", (0,)), ("H", (0,))]
    for end in range(1, len(gates)+1):
        noisy = gate_noisy_probabilities(p, 3, gates[:end], .012, .023, routing=2.)
        counts = exposures(3, gates[:end], np.arange(8))
        decay = np.exp(counts @ np.log([1-4*.012/3, (1-16*.023/15)**2]))
        np.testing.assert_allclose(noisy @ parity, (p @ parity)*decay, atol=1e-14)
        assert counts[0].tolist() == [0, 0]
    with pytest.raises(ValueError):
        exposures(3, [("T", (0,))], np.arange(8))


def test_calibration_contrast_validation():
    cal = ReadoutCalibration("ref", 3, (100,), (200,), 10000, 10000)
    fit = fit_decay(cal, [[200, 400], [2000, 3000]])
    np.testing.assert_allclose(fit.log_inverse, [0., -np.log(.75/.97)/64], atol=1e-15)
    with pytest.raises(ArithmeticError, match="nonpositive"):
        fit_decay(cal, [[10000, 10000], [1, 1]])
    with pytest.raises(ValueError):
        fit_decay(cal, [[.5, .5], [1, 1]])


def test_shared_gate_readout_gradient_includes_reused_contrast():
    readout = ReadoutCalibration("ref", 3, (100, 170), (210, 270), 10000, 10000)
    errors = np.array([[1800, 1900], [3400, 3600]])
    fit = fit_decay(readout, errors)
    bank = SimpleNamespace(sizes=[2, 2], masks=[np.array([1, 3]), np.array([2, 3])],
                           sign=[np.array([1., -1.]), np.array([-1., 1.])])
    hits = [np.array([[0, 1], [3, 1]]), np.array([[1, 0], [2, 2]])]
    rows = [np.array([[1., -.1], [.5, .3]]), np.array([[2., 1.], [-.4, .2]])]
    h = np.array([[.5, .1, .15, .25], [.16, .29, .03, .52]])
    rates = np.r_[readout.alpha, readout.beta, errors.ravel()/SHOTS]

    def target(r):
        means = h @ corrected_table(r[:2], r[2:4])
        contrast = 1-r[4:].reshape(2, 2).sum(axis=1)
        log = -np.log(contrast/(1-r[0]-r[2]))/DEPTHS
        return sum((means[i, bank.masks[i]]*bank.sign[i]*np.exp(hits[i] @ log)) @ rows[i]
                   for i in range(2))

    cal = SimpleNamespace(cal=readout, means=lambda x: x @ corrected_table(rates[:2], rates[2:4]))
    actual = shared_gradient(bank, rescale(rows, hits, fit.log_inverse), cal, h, hits, fit)
    eps = 1e-6
    expected = np.array([(target(rates+x)-target(rates-x))/(2*eps) for x in eps*np.eye(8)])
    np.testing.assert_allclose(actual, expected, atol=2e-9)
    cov, jac, ranges = correct_moments((np.eye(2), np.zeros((2, 4)), np.ones(2)),
                                       np.ones(2), hits[0], fit)
    factors = np.exp(hits[0] @ fit.log_inverse)
    np.testing.assert_allclose(cov, np.diag(factors**2))
    np.testing.assert_allclose(ranges, factors)
    np.testing.assert_allclose(jac, factors[:, None]*(hits[0] @ fit.gradient))


def test_archive_rejects_wrong_gate_counts_and_shared_error():
    from benchmarks.check_h2o_gate_mitigation import (
        FILE, PARENT, check_calibration, check_observation, old,
    )
    row = old.baseline.framework.load_record(FILE)["rows"][0]
    prior = next(r for r in old.baseline.framework.load_record(PARENT)["fresh"]
                 if (r["phase"], r["cell"], r["replica"]) == (4, 1, 0))
    var = check_calibration(row, prior)
    row["gate_errors"][0][0] += 1
    with pytest.raises(AssertionError):
        check_calibration(row, prior)
    draw = row["gate"]["draws"][0]
    check_observation(draw, row["shift"], var)
    draw["shared_cov"][0][0] += 1e-5
    with pytest.raises(AssertionError):
        check_observation(draw, row["shift"], var)


def test_denominator_guard_uses_shared_error():
    from benchmarks.check_h2o_gate_mitigation import check_observation
    obs = dict(shot_cov=np.zeros((2, 2)), shared_cov=np.diag([0., .01]),
               mean=[0., .2], gradient=[[0., 1.]], estimate=None, shot_var=None, calibration_var=None)
    check_observation(obs, 0., np.array([.01]))
    obs["estimate"] = 0.
    with pytest.raises(AssertionError):
        check_observation(obs, 0., np.array([.01]))
