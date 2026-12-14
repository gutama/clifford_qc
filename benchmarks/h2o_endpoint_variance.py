"""Pilot-only ratio allocation and paired acquisition for the stretched-water screen."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_contrast_trials import assigned, owned_moments, proportional, uniform
from benchmarks.h2o_gate_scores import planning_moments, rescale
from benchmarks.h2o_gate_transfer import pilot_root, spatial
from benchmarks.h2o_pooled_design import (
    ALPHA, BETA, N, digest, draw, estimate, old, ridge,
)
from benchmarks.h2o_spatial_refresh import allocations, locations
from benchmarks.noisy_readout_product import assignment_probabilities
from benchmarks.run_h2o_gate_mitigation import plan

ARMS = ("control", "counts", "refit")
BUDGET = 16000000
ENDPOINT = 7160000
STAGE = 1960000


def seed(i, k):
    return int(np.random.SeedSequence([2026121401, i, k]).generate_state(1, np.uint64)[0])


def pattern(i, n=N):
    factors = np.random.default_rng(seed(i, 0)).choice([.7, 1.3], len(locations(n)))
    factors[[0, n]] = 1.
    return factors*np.array([.001]*n+[.003]*(n//2))


def channels(bank, rates):
    n = len(rates)*2//3
    lookup = dict(zip(locations(n), rates, strict=True))

    def rate(qs):
        return lookup[tuple(sorted(qs))]

    result = []
    for p, setting in zip(bank.probs, bank.b["settings"], strict=True):
        noise = spatial(p, setting.clifford.gates, n, rate_fn=rate)
        result.append([assignment_probabilities(x, ALPHA[:n], BETA[:n]) for x in noise])
    return np.array(result).transpose(1, 0, 2).copy()


def refresh(i, j, rates):
    n = len(rates)*2//3
    decay = np.r_[1-4*rates[:n]/3, (1-16*rates[n:]/15)**2]
    flip = (1-decay**np.array([128]*n+[64]*(n//2)))/2
    errors = np.empty((len(locations(n)), 2), dtype=np.int64)
    for l_idx, q in enumerate(loc[0] for loc in locations(n)):
        for b, p in enumerate((ALPHA[q], BETA[q])):
            rng = np.random.default_rng(seed(i, 100*j+2*l_idx+b))
            errors[l_idx, b] = rng.binomial(20000, p+flip[l_idx]*(1-ALPHA[q]-BETA[q]))
    return errors


def pilot(bank, p, cal, i):
    pooled = np.zeros_like(p, dtype=np.int64)
    halves = []
    for k in (10, 20):
        h = draw(p, uniform(STAGE, len(p)), seed(i, k))
        point, _, _ = pilot_root(bank, cal.means(h), 1.)
        counts = uniform(STAGE, len(p))
        if point.effective_rank >= 2:
            coords, scales = old.pilot.allocation_targets(point, bank.layout, "direction", .05)
            cov, _, widths, _ = owned_moments(bank, h, cal)
            counts = assigned(bank, (coords @ bank.b["transform"]).T, STAGE, scales, cov, widths)
        second = draw(p, counts, seed(i, k+1))
        pooled += h+second
        halves.append(dict(first=digest(h), counts=counts.tolist(), second=digest(second)))
    return pooled, halves


def delta(mean, blocks):
    r, d = mean
    if not np.isfinite(mean).all() or d <= .05:
        raise ArithmeticError("unresolved planning or population denominator")
    gradient = np.array([1/d, -r/d**2])
    v = np.einsum("i,ijk,j->k", gradient, blocks, gradient)
    if not np.isfinite(v).all() or np.min(v) < -1e-12:
        raise ArithmeticError("invalid setting variance")
    return np.maximum(0., v)


def allocate(sd, previous):
    previous = np.asarray(previous)
    extra = int(previous.sum())-2*len(previous)
    if (previous.shape != np.shape(sd) or np.any(previous < 2) or
            not np.isfinite(sd).all() or np.any(np.asarray(sd) < 0)):
        raise ValueError("invalid allocation input")
    guard = extra//20
    if not np.any(sd):
        return previous.copy()
    return 2+proportional(sd, extra-guard)+proportional(previous, guard)


def design(bank, cal, fit, hits, h):
    """Only early calibration and pilot statistics enter the allocation."""
    means = cal.means(h)
    _, v, shift = pilot_root(bank, means, 1.)
    target, const = bank.target(v, shift)
    moments = planning_moments(bank, cal.moments(bank, h), means, hits, fit)
    weights, base, solver = plan(bank, target, h, moments, 7760000)
    c = allocations(base)[-1]
    plans = [(weights, c)]
    trace = []
    penalty = ridge(bank.sizes, h.sum(axis=1))
    for step in range(4):
        if step:
            weights, solver = bank.split(target, c, moments, penalty)
        tables = bank.score_tables(rescale(weights, hits, fit.log_inverse), cal.scores)
        mu, blocks = estimate(h, tables, const)
        # estimate returns sample covariance divided by setting sample size.
        sd = np.sqrt(delta(mu, blocks)*h.sum(axis=1))
        c = allocate(sd, c)
        trace.append(dict(solver=solver, sd=sd.tolist(), counts=c.tolist()))
        if step in (0, 3):
            plans.append((weights, c))
    record = dict(pilot=digest(h), direction=old.baseline.encode(v), shift=shift,
                  protected=base.tolist(), control=plans[0][1].tolist(), trace=trace)
    return plans, record, const, v


def prefixes(p, counts, i, j):
    """Couple arms by setting even when their relative orders vary across settings."""
    counts = np.asarray(counts)
    ordered = np.sort(counts, axis=0)
    h = np.zeros_like(p, dtype=np.int64)
    result = [np.zeros_like(h) for _ in counts]
    for k, c in enumerate(ordered):
        inc = c if k == 0 else c-ordered[k-1]
        h += draw(p, inc, seed(i, 100*j+40+k))
        for out, plan_counts in zip(result, counts, strict=True):
            match = plan_counts == c
            out[match] = h[match]
    return result
