"""Endpoint inverse and shared first-order uncertainty on five disjoint pairs."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_gate_scores import GateFit, rescale, shared_gradient
from benchmarks.h2o_pooled_design import digest, estimate
from benchmarks.h2o_spatial_refresh import spatial_fit
from benchmarks.run_h2o_gate_mitigation import population
from benchmarks.run_water_crosstalk import spectator_masks

BITS = (np.arange(1024)[:, None] >> np.arange(9, -1, -1)) & 1
PARITY = BITS.sum(1) & 1
SITES = np.array([2, 4, 6, 8, 0])
N = 160000
DEPTH = 64
SHOTS = 40000


def pair_statistics(zero):
    """Pair covariance, Pearson correlation, and centered influence functions."""
    p = np.asarray(zero, float)/N
    a = p @ BITS
    centered = BITS-a
    both = centered[:, ::2]*centered[:, 1::2]
    excess = p @ both
    v = a*(1-a)
    rho = excess/np.sqrt(v[::2]*v[1::2])
    return excess, rho, np.column_stack((centered, both-excess))


def calibration_covariance(hist, gate, idle):
    """Coordinates: alpha, beta, active gate errors, pair excess, idle reports."""
    hist = np.asarray(hist)
    assert hist.shape == (2, 1024) and np.all(hist.sum(1) == N)
    idx = np.r_[0:10, 50:55]
    cov = np.zeros((60, 60))
    _, _, z = pair_statistics(hist[0])
    one = (1-BITS)-hist[1] @ (1-BITS)/N
    cov[np.ix_(idx, idx)] = (z.T*hist[0]) @ z/N**2
    cov[10:20, 10:20] = (one.T*hist[1]) @ one/N**2
    p = np.asarray(gate).ravel()/20000
    cov[20:50, 20:50] = np.diag(p*(1-p)/20000)
    q = np.asarray(idle)/SHOTS
    cov[55:, 55:] = np.diag(q*(1-q)/SHOTS)
    return cov


def extra_logs(alpha, beta, excess, reports):
    """Additional log score multipliers and derivatives in the 60 coordinates."""
    d = 1-alpha-beta
    base = d[::2]*d[1::2]
    joint = base+4*excess
    contrast = 1+alpha[SITES]-beta[SITES]-2*reports
    if np.any(d <= 0) or np.any(joint <= 0) or np.any(contrast <= 0):
        raise ArithmeticError("singular assignment or spectator contrast")
    # In the joint assignment law the product parity score is inflated
    # by 1 + 4*excess/(d1*d2). Single-site scores are unchanged.
    value = np.r_[np.log(base/joint), np.log(d[SITES]/contrast)/DEPTH]
    jac = np.zeros((10, 60))
    for k, q in enumerate(SITES):
        for t in (2*k, 2*k+1):
            jac[k, [t, t+10]] = -4*excess[k]/(joint[k]*d[t])
        jac[k, 50+k] = -4/joint[k]
        jac[k+5, q] = (-1/d[q]-1/contrast[k])/DEPTH
        jac[k+5, q+10] = (-1/d[q]+1/contrast[k])/DEPTH
        jac[k+5, 55+k] = 2/(DEPTH*contrast[k])
    return value, jac


def joint_fit(cal, hist, gate, idle):
    original = spatial_fit(cal.cal, gate)
    excess = pair_statistics(hist[0])[0]
    extra, grad = extra_logs(cal.cal.alpha, cal.cal.beta, excess, idle/SHOTS)
    covariance = calibration_covariance(hist, gate, idle)
    jac = np.vstack((np.pad(original.gradient, ((0, 0), (0, 10))), grad))
    return GateFit(np.r_[original.log_inverse, extra], jac, covariance.diagonal()), covariance


def exposures(gates, masks, loc):
    """Indices 15:20 mark joint parity, 20:25 count harmful spectator flips."""
    masks = np.asarray(masks, dtype=np.int64)
    pair = (BITS[masks, ::2]*BITS[masks, 1::2])
    hits = np.zeros_like(pair)
    edges = [min(qs)//2 for name, qs in gates if name == "CZ"]
    for k, flip in zip(edges, spectator_masks(gates, 10), strict=True):
        hits[:, k] += PARITY[masks & flip]
    return np.column_stack((loc, pair, hits))


def score(bank, cal, fit, covariance, hits, design, const, shift, sample, probs):
    weights, counts = design
    assert np.array_equal(counts, sample.sum(1))
    corrected = rescale(weights, hits, fit.log_inverse)
    tables = bank.score_tables(corrected, cal.scores)
    mu, blocks = estimate(sample, tables, const)
    shot = blocks.sum(2)
    jac = shared_gradient(bank, corrected, cal, sample, hits, fit)
    shared = jac.T @ covariance @ jac
    r, d = mu
    if d-1.645*np.sqrt(max(0., shot[1, 1]+shared[1, 1])) <= .05:
        raise ArithmeticError("unresolved corrected denominator")
    g = np.array([1/d, -r/d**2])
    # Two same-sample ablations. Keep the direction, weights and counts fixed.
    means = cal.means(sample)
    weighted = np.vstack(weights)*np.concatenate(bank.sign)[:, None]
    signed = np.concatenate([a[b] for a, b in zip(means, bank.masks, strict=True)])
    exposure = np.vstack(hits)
    stages = {}
    for key, n in (("product", 15), ("pairs", 20), ("full", 25)):
        factor = np.exp(exposure[:, :n] @ fit.log_inverse[:n])
        residual, denom = const+(signed*factor) @ weighted
        if denom <= .05:
            raise ArithmeticError("unresolved diagnostic denominator")
        stages[key] = [float(residual), float(denom)]
    np.testing.assert_allclose(stages.pop("full"), mu, rtol=1e-9, atol=1e-10)
    return dict(hist=digest(sample), mean=mu.tolist(), shot_cov=shot.tolist(), gradient=jac.tolist(),
                shared_cov=shared.tolist(), estimate=float(shift+r/d), shot_var=float(g @ shot @ g),
                calibration_var=float(g @ shared @ g), ablations=stages,
                population=population(probs, tables, const, counts, shift))
