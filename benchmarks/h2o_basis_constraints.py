"""Matched graph and local product endpoints for a fixed-spin reference."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_endpoint_variance import ENDPOINT, allocate, delta
from benchmarks.h2o_gate_scores import planning_moments, rescale
from benchmarks.h2o_pooled_design import ALPHA, BETA, Bank, N, digest, estimate, ridge
from benchmarks.h2o_sector_split import SectorSplit, aggregate, projected_matrix
from benchmarks.h2o_spatial_refresh import location_hits
from benchmarks.run_h2o_gate_transfer import observe

PROBE = 128
ARMS = ("graph_word", "graph_sector", "product_word", "product_sector")


def seed(i, k):
    return int(np.random.SeedSequence([2026121404, i, k]).generate_state(1, np.uint64)[0])


class Product:
    """One setting per distinct X/Y pattern, Z on all spectators."""
    n = N
    score_tables = Bank.score_tables

    def __init__(self, words):
        self.words = words
        letters = (np.asarray(words)[:, None] >> (2*np.arange(N))) & 3
        axes = np.where(letters == 3, 0, letters)
        codes = axes @ (4**np.arange(N))
        _, starts, group = np.unique(codes, return_index=True, return_inverse=True)
        self.axes = axes[starts]
        self.idx = [np.flatnonzero(group == g) for g in range(len(starts))]
        masks = (letters != 0) @ (1 << np.arange(N-1, -1, -1))
        self.masks = [masks[i] for i in self.idx]
        self.sizes = np.bincount(group)
        self.sign = [np.ones(n) for n in self.sizes]
        self.locations = []
        for axis, m in zip(self.axes, self.masks, strict=True):
            gates = []
            for q, x in enumerate(axis):
                if x == 2:
                    gates.append(("SDG", (q,)))
                if x:
                    gates.append(("H", (q,)))
            self.locations.append(location_hits(gates, m))

    def probabilities(self, hf):
        # Determinant Z outcomes are deterministic before assignment.
        # X and Y outcomes are fair even after local depolarization.
        occupied = (hf >> np.arange(N-1, -1, -1)) & 1
        one = np.where(self.axes != 0, .5*(ALPHA+1-BETA), np.where(occupied, 1-BETA, ALPHA))
        p = np.ones((len(one), 1))
        for col in one.T:
            p = np.stack([p*(1-col[:, None]), p*col[:, None]], axis=2).reshape(len(one), -1)
        return p


def planning(bank, h, cal, early, locations):
    """Build only the observed reader rows of the assignment Jacobian."""
    n = cal.cal.n
    means = cal.means(h)
    cov, jac, widths, hits = [], [], [], []
    for g, (m, sign, loc) in enumerate(zip(bank.masks, bank.sign, locations, strict=True)):
        used = np.flatnonzero(h[g])
        z = (cal.table[np.ix_(used, m)]-means[g, m])*sign
        cov.append((z.T*h[g, used]) @ z/(h[g].sum()-1))
        j = np.zeros((len(m), 2*n))
        for q, det in enumerate(cal.cal.determinants):
            bit = 1 << (n-1-q)
            active = (m & bit) != 0
            here = means[g, m[active]]
            rest = means[g, m[active] ^ bit]
            j[active, q] = (here+rest)/det
            j[active, q+n] = (here-rest)/det
        jac.append(j*sign[:, None])
        widths.append(cal.width[m])
        hits.append(np.column_stack([loc[:, :n].sum(1), loc[:, n:].sum(1)]))
    base = cov, jac, widths, cal.cal.parameter_variance
    return planning_moments(bank, base, means, hits, early), hits


def build(bank, a, h, cal, early, loc, target, const, initial=None, *, sectors=None):
    moments, hits = planning(bank, h, cal, early, loc)

    def update(weights, prev):
        tables = bank.score_tables(rescale(weights, hits, early.log_inverse), cal.scores)
        mu, blocks = estimate(h, tables, const)
        sd = np.sqrt(delta(mu, blocks)*h.sum(1))
        return allocate(sd, prev)

    word = None
    if initial is None:
        weights = [target[i] for i in bank.idx]
        n = len(weights)
        total = ENDPOINT-PROBE*n
        initial = update(weights, total//n+(np.arange(n) < total % n))
        word = weights, initial
    solver = SectorSplit(bank.idx, moments, ridge(bank.sizes, h.sum(1)), a)
    trace, counts = [], initial
    for _ in range(3):
        weights, cert = solver.solve(target, counts)
        counts = update(weights, counts)
        trace.append(dict(**cert, counts=counts.tolist(), weights=digest(np.vstack(weights))))
    diff = aggregate(bank.idx, weights, len(target))-target
    if sectors is None:
        sectors = [None]
    defect = max(float(np.max(np.abs(projected_matrix(bank.words, diff, cal.cal.n, basis))))
                 for basis in sectors)
    if defect >= 1e-8:
        raise ArithmeticError("independent sector reconstruction failed")
    return word, (weights, counts), dict(start=initial.tolist(), trace=trace,
                                          max_matrix_error=defect,
                                          max_word_change=float(np.max(np.abs(diff))))


def evaluate(bank, p, cal, fit, loc, plan, h, const, shift, exact, rates):
    w, counts = plan
    assert np.array_equal(h.sum(1), counts)
    obs = observe(bank, cal, fit, loc, w, h, p, const, shift)
    n = cal.cal.n
    truth = -np.log(np.r_[1-4*rates[:n]/3, (1-16*rates[n:]/15)**2])
    tables = bank.score_tables(rescale(w, loc, truth), cal.true_scores)
    (r, d), _ = estimate(p, tables, const, population=True)
    error = float(abs(shift+r/d-exact))
    if d <= .05 or error >= 1e-8:
        raise ArithmeticError("oracle diagnostic failed")
    return dict(hist=digest(h), oracle_error=error, **obs)
