"""Fresh independent half pilots, covariance-aware validation and budget screens."""
from __future__ import annotations

import numpy as np

from benchmarks.h2o_pooled_design import (
    ALPHA, BETA, DECL, G, K, N, digest, draw, endpoint, estimate, old, ridge, stream, walsh,
)


def uniform(budget, groups=G):
    n, remainder = divmod(budget, groups)
    return n + (np.arange(groups) < remainder).astype(np.int64)


def proportional(weights, total):
    if not np.any(weights):
        return uniform(total)
    raw = total * weights / weights.sum()
    counts = np.floor(raw).astype(np.int64)
    order = np.argsort(counts - raw, kind="stable")
    counts[order[:total-counts.sum()]] += 1
    return counts


def protected(budget, weights, covariance, ranges, scales):
    """Range-protected allocation using the covariance of each joint setting."""
    extra = budget - 2*len(weights)
    assert extra >= 0
    guard = extra // 4
    var, width = np.empty(len(weights)), np.empty(len(weights))
    for i, (x, c) in enumerate(zip(weights, covariance, strict=True)):
        row = x * scales
        var[i] = np.sqrt(max(0., float(np.sum(row * (c @ row)))))
        w = np.abs(row)
        width[i] = np.linalg.norm(2*w.sum(axis=0) if ranges is None else ranges[i] @ w)
    ans = 2 + proportional(var, extra-guard) + proportional(width, guard)
    assert ans.sum() == budget and ans.min() >= 2
    return ans


def assigned(bank, target, budget, scales, cov, ranges):
    rows = [target[i[o]] for i, o in zip(bank.idx, bank.owner, strict=True)]
    return protected(budget, rows, cov, ranges, scales)


def corrected_table(alpha, beta):
    """Rows are measured bit strings. Columns are masks of inverse-channel products."""
    t = np.ones((1, 1))
    for a, b in zip(alpha, beta, strict=True):
        det = 1-a-b
        t = np.kron(t, [[1., (1+a-b)/det], [1., (-1+a-b)/det]])
    return t


class Calibration:
    def __init__(self, cal):
        self.cal = cal
        self.table = corrected_table(cal.alpha, cal.beta)
        self.oracle = corrected_table(ALPHA[:cal.n], BETA[:cal.n])
        self.width = 2*np.max(np.abs(self.table), axis=0)

    def scores(self, rows):
        return rows @ self.table.T

    def true_scores(self, rows):
        return rows @ self.oracle.T

    def means(self, h):
        return (h / h.sum(axis=1)[:, None]) @ self.table

    def derivatives(self, mean):
        # d phi / d alpha = (phi+1)/det, d phi / d beta = (phi-1)/det.
        n = self.cal.n
        j = np.zeros((*mean.shape, 2*n))
        masks = np.arange(1 << n)
        for q, det in enumerate(self.cal.determinants):
            bit = 1 << (n-1-q)
            m = masks[(masks & bit) != 0]
            j[:, m, q] = (mean[:, m] + mean[:, m ^ bit])/det
            j[:, m, q+n] = (mean[:, m] - mean[:, m ^ bit])/det
        return j

    def shared(self, bank, h, weights):
        jac = self.derivatives(self.means(h))
        total = sum((jac[i, m].T * s) @ x for i, (m, s, x) in enumerate(
            zip(bank.masks, bank.sign, weights, strict=True)))
        return (total.T * self.cal.parameter_variance) @ total

    def moments(self, bank, h, owned=False):
        means = self.means(h)
        jac = None if owned else self.derivatives(means)
        cov, derivatives, widths = [], [], []
        for g, (m, sign, row) in enumerate(zip(bank.masks, bank.sign, h, strict=True)):
            if owned:
                m, sign = m[bank.owner[g]], sign[bank.owner[g]]
            used = np.flatnonzero(row)
            z = (self.table[np.ix_(used, m)] - means[g, m]) * sign
            cov.append((z.T * row[used]) @ z / (row.sum() - 1))
            widths.append(self.width[m])
            if not owned:
                derivatives.append(jac[g, m] * sign[:, None])
        return cov, derivatives, widths, self.cal.parameter_variance


def owned_moments(bank, h, cal):
    if cal:
        return cal.moments(bank, h, True)
    z = walsh(h)
    n = z[:, 0].copy()
    z /= n[:, None]
    cov = []
    for i, own in enumerate(bank.owner):
        m, s = bank.masks[i][own], bank.sign[i][own]
        v = z[i, m]
        cov.append((z[i, m[:, None] ^ m] - np.outer(v, v)) * np.outer(s, s) * (n[i]/(n[i]-1)))
    return cov, None, None, None


def fit(bank, h, cal):
    if cal:
        means = cal.means(h)[bank.group, bank.mask] * bank.sgn
        entries = bank.b["constants"] + bank.b["transform"] @ means
    else:
        entries = bank.entries(h)
    point = old.pilot.solve(entries, bank.b["record"]["labels"], DECL["solver"])
    if point is None:
        raise ArithmeticError("missing pilot root")
    v = point.ritz_vector()
    v = v / np.sqrt((v.conj() @ bank.layout.matrix(entries[:49]) @ v).real)
    return point, v, float(point.ground_energy)


def half(bank, budget, seed, cal):
    first = draw(bank.probs, uniform(budget), seed[0])
    point, _, _ = fit(bank, first, cal)
    if point.effective_rank < 2:
        counts = uniform(budget)
    else:
        coords, scales = old.pilot.allocation_targets(point, bank.layout, "direction", .05)
        cov, _, widths, _ = owned_moments(bank, first, cal)
        counts = assigned(bank, (coords @ bank.b["transform"]).T, budget, scales, cov, widths)
    second = draw(bank.probs, counts, seed[1])
    return first + second, dict(histograms=[digest(first), digest(second)], counts=counts.tolist())


def select(mean, covariance, shifts):
    """Use the delta variance of the difference, retaining all cross terms."""
    back = np.eye(6)
    back[2::2, 0] = 1.
    y = back @ mean
    cov = back @ covariance @ back.T
    grads = np.zeros((3, 6))
    values = []
    for i, shift in enumerate(shifts):
        j = 2*i
        r, d = y[j:j+2]
        if d-1.96*np.sqrt(max(0., cov[j+1, j+1])) <= .05:
            values.append(None)
        else:
            values.append(float(shift+r/d))
            grads[i, j:j+2] = [1/d, -r/d**2]
    choices, contrasts = [(0., 0)], []
    for i in (1, 2):
        if values[i] is None or values[0] is None:
            contrasts.append(None)
            continue
        diff = values[i]-values[0]
        g = grads[i]-grads[0]
        se = float(np.sqrt(max(0., g @ cov @ g)))
        contrasts.append([diff, se])
        choices.append((diff+1.96*se, i))
    return min(choices)[1], contrasts


def trial(bank, phase, cell, replica, budget):
    seeds = [stream(phase, cell, replica, i) for i in range(8)]
    result = dict(phase=phase, cell=cell, replica=replica, seeds=seeds, budget=budget)
    calibration = None
    if phase == 4:
        cal, _ = bank.sim.calibrate(bank.b["provider"].reference_identity, budget//100, seeds[0])
        calibration = Calibration(cal)
        result.update(calibration=dict(shots=cal.shots, alpha=cal.alpha.tolist(), beta=cal.beta.tolist()))
    n = budget - (calibration.cal.shots if calibration else 0)
    assert n % 40 == 0
    a, b = half(bank, n//8, seeds[1:3], calibration), half(bank, n//8, seeds[3:5], calibration)
    pooled = a[0] + b[0]
    result.update(halves=[a[1], b[1]], pilot_shots=int(pooled.sum()))
    candidates = [fit(bank, h, calibration) for h in (pooled, a[0], b[0])]
    targets = [bank.target(v, shift) for _, v, shift in candidates]
    shifts = [shift for _, _, shift in candidates]
    design = np.concatenate([x for x, _ in targets], axis=1)
    constant = np.concatenate([z for _, z in targets])
    design[:, 2::2] -= design[:, :1]
    constant[2::2] -= constant[0]
    cov, _, widths, _ = owned_moments(bank, pooled, calibration)
    counts = assigned(bank, design, n//10, [.1, .1, 1., .1, 1., .1], cov, widths)
    weights = []
    for idx, own in zip(bank.idx, bank.owner, strict=True):
        w = np.zeros((len(idx), 6))
        w[own] = design[idx[own]]
        weights.append(w)
    tables = bank.score_tables(weights, calibration.scores if calibration else walsh)
    h = draw(bank.probs, counts, seeds[5])
    mean, blocks = estimate(h, tables, constant)
    shot = blocks.sum(axis=2)
    shared = calibration.shared(bank, h, weights) if calibration else np.zeros_like(shot)
    choice, contrasts = select(mean, shot+shared, shifts)
    result.update(validation=dict(counts=counts.tolist(), hist_hash=digest(h), mean=mean.tolist(),
                                  shot_cov=shot.tolist(), calibration_cov=shared.tolist(),
                                  contrasts=contrasts), shifts=shifts, choice=choice,
                  directions=[old.baseline.encode(v) for _, v, _ in candidates],
                  errors=[float(1000*(bank.exact(v)-bank.root)) for _, v, _ in candidates])
    if phase == 2:
        return result
    moments = calibration.moments(bank, pooled) if calibration else bank.moments(pooled)
    penalty = ridge(bank.sizes, pooled.sum(axis=1))
    for name, k, size, seed in (("selected", choice, 2*n//5, seeds[6]),
                                ("control", 0, n//2, seeds[7])):
        target, const = targets[k]
        initial = assigned(bank, target, size, [1., .1], cov, widths)
        rows, diag = bank.split(target, initial, moments, penalty)
        allocation = protected(size, rows, moments[0], moments[2], [1., .1])
        result[name] = endpoint(bank, candidates[k][1], shifts[k], rows, allocation, moments,
                                seed, const, calibration)
        result[name]["solver"] = diag
    return result
