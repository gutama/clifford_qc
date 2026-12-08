"""Convex robust splitting on the coefficient-conservation affine space.

Each target column is an independent problem

    minimize   x^T P x + lam * (b^T |x|)^2   subject to   A x = c,

with P the (ridge-stabilized) covariance proxy, b the per-reader gate
envelope and A the word-sum map. Columns are solved separately by relaxed
ADMM, refined by a feature-sign active-set polish (exact on a fixed
support and sign pattern), and certified by a Fenchel dual bound built from
the incumbent itself, which is tight at the optimum.
"""
from __future__ import annotations

import numpy as np

TOLERANCE = 1e-4
MAX_ITERATIONS = 4000
_CHECK = 25
_POLISH = 100
_ROUNDS = 12


def _sum_words(xs, indices, shape):
    out = np.zeros(shape)
    for x, ii in zip(xs, indices, strict=True):
        np.add.at(out, ii, x)
    return out


def _affine_solver(qs, us, indices, shape):
    """Cache the block/Woodbury word-dual inverse for repeated affine solves."""
    w = shape[0]
    r = us[0].shape[1]
    m = np.zeros((w, w))
    t = np.zeros((w, r))
    k = np.eye(r)
    inv = []
    cross = []
    for q, u, ii in zip(qs, us, indices, strict=True):
        qi = np.linalg.solve(q, np.eye(len(ii)))
        qu = qi @ u
        inv.append(qi)
        cross.append(qu)
        m[np.ix_(ii, ii)] += qi
        t[ii] += qu
        k += u.T @ qu
    kt = np.linalg.solve(k, t.T)
    m -= t @ kt
    mi = np.linalg.solve((m + m.T) / 2, np.eye(w))

    def solve(rhs, linear):
        # argmin 1/2 x^T P x - linear^T x subject to A x = rhs.
        v = [qi @ a for qi, a in zip(inv, linear, strict=True)]
        u0 = sum((u.T @ a for u, a in zip(us, v, strict=True)), np.zeros((r, shape[1])))
        u0 = np.linalg.solve(k, u0)
        v = [a - qu @ u0 for a, qu in zip(v, cross, strict=True)]
        lam = mi @ (rhs - _sum_words(v, indices, shape))
        zz = kt @ lam
        return [a + qi @ lam[ii] - qu @ zz
                for a, qi, qu, ii in zip(v, inv, cross, indices, strict=True)]

    return solve


def _prox_squared_l1(v, b, weight):
    """Prox of weight/2 * (b^T |z|)^2, independently for each column.

    The threshold t solves t = weight * sum b_i max(|v_i|-t*b_i,0).
    Sort the breakpoints; zero-bound entries are left exactly untouched.
    """
    pos = b > 0
    if not np.any(pos):
        return v.copy()
    bp = b[pos, None]
    vp = np.abs(v[pos])
    order = np.argsort(-(vp / bp), axis=0)
    s = np.take_along_axis(vp * bp, order, axis=0).cumsum(axis=0)
    d = np.take_along_axis(np.broadcast_to(bp**2, vp.shape), order, axis=0).cumsum(axis=0)
    t = s / (1 / weight + d)
    threshold = np.max(t, axis=0)
    out = v.copy()
    out[pos] = np.sign(v[pos]) * np.maximum(vp - bp * threshold, 0.)
    return out


class _Column:
    """One target column: risk, feasibility repair, certificate and polish."""

    def __init__(self, qs, us, indices, sizes, b, word, owners, c, weight, solve):
        self.qs, self.us, self.indices, self.sizes = qs, us, indices, sizes
        self.b, self.word, self.c, self.weight, self.solve = b, word, c, weight, solve
        self.offsets = np.concatenate([[0], np.cumsum(sizes)])
        self.owner = owners  # flat variable index of each word's assigned reader
        self.w = len(c)
        pos = b > 0
        self.pos = pos
        order = np.flatnonzero(pos)[np.argsort(word[pos], kind="stable")]
        self.order = order
        words = word[order]
        self.starts = np.flatnonzero(np.r_[True, words[1:] != words[:-1]]) if len(words) else words
        self.pos_words = words[self.starts] if len(words) else words
        zero = ~pos
        self.zsum_idx = word[zero]
        self.zcnt = np.bincount(word[zero], minlength=self.w)

    def split(self, x):
        return np.split(x, self.offsets[1:-1])

    def pdot(self, x):
        xs = self.split(x)
        uu = sum((u.T @ a for u, a in zip(self.us, xs, strict=True)),
                 np.zeros(self.us[0].shape[1]))
        return np.concatenate([q @ a + u @ uu for q, u, a in zip(self.qs, self.us, xs, strict=True)])

    def risk(self, x):
        return float(x @ self.pdot(x) + self.weight * (self.b @ np.abs(x))**2)

    def covariance(self, x):
        return float(x @ self.pdot(x))

    def project(self, x):
        err = self.c - np.bincount(self.word, weights=x, minlength=self.w)
        out = x.copy()
        out[self.owner] += err
        return out

    def _intervals(self, g, m):
        lo = np.full(self.w, -np.inf)
        hi = np.full(self.w, np.inf)
        if len(self.order):
            gb = g[self.order]
            bb = self.b[self.order]
            lo[self.pos_words] = np.maximum.reduceat(gb - m * bb, self.starts)
            hi[self.pos_words] = np.minimum.reduceat(gb + m * bb, self.starts)
        return lo, hi

    def certificate(self, x):
        """Weak-duality lower bound on the risk from y = nu[word] - P x.

        For y_i = 0 wherever b_i = 0, the bound
        min_{Ax=c}[x^T P x + 2 y^T x] - max_i(|y_i|/b_i)^2/lam
        holds for any y. Choose nu per word to maximize it on the
        multiplier family that is exact at the optimum, then evaluate
        exactly with one affine solve.
        """
        g = self.pdot(x)
        c = self.c
        pinned = self.zcnt > 0
        fixed = np.zeros(self.w)
        if np.any(pinned):
            fixed = np.bincount(self.zsum_idx, weights=g[~self.pos], minlength=self.w)
            fixed = fixed / np.maximum(self.zcnt, 1)
        need = np.zeros(self.w, bool)
        need[self.pos_words] = True
        need |= pinned

        def nu_of(m):
            lo, hi = self._intervals(g, m)
            ok = np.where(pinned, (lo <= fixed) & (fixed <= hi), lo <= hi)
            nu = np.where(pinned, fixed, np.where(c > 0, hi, np.where(c < 0, lo, np.where(
                np.isfinite(lo), lo, 0.))))
            return nu, bool(np.all(ok[need]))

        def dual(m):
            nu, ok = nu_of(m)
            return c @ nu - m * m / (2 * self.weight) if ok else -np.inf

        hi_m = max(self.weight * float(self.b @ np.abs(x)), 1e-300)
        while not nu_of(hi_m)[1] and hi_m < 1e300:
            hi_m *= 2
        lo_m = 0.
        if not nu_of(lo_m)[1]:
            for _ in range(80):
                mid = (lo_m + hi_m) / 2
                if nu_of(mid)[1]:
                    hi_m = mid
                else:
                    lo_m = mid
        a, top = hi_m, 2 * hi_m
        while dual(top) > dual(a) and top < 1e300:
            a, top = top, 2 * top
        a = hi_m
        for _ in range(80):  # golden section on the concave dual over [a, top]
            m1 = a + (top - a) * 0.381966
            m2 = a + (top - a) * 0.618034
            if dual(m1) < dual(m2):
                a = m1
            else:
                top = m2
        m = max((hi_m, a, top), key=dual)
        nu, ok = nu_of(m)
        if not ok:
            return -np.inf
        y = np.where(self.pos, nu[self.word] - g, 0.)
        xy = self.project(np.concatenate(self.solve(self.c[:, None], [-a[:, None] for a in self.split(y)]))[:, 0])
        norm = float(np.max(np.abs(y[self.pos]) / self.b[self.pos])) if np.any(self.pos) else 0.
        return float(xy @ self.pdot(xy) + 2 * y @ xy - norm**2 / self.weight)

    def restricted(self, support, h):
        """Exact minimizer of x^T P x + lam (h^T x)^2 with x off support zero."""
        keep, ind, qs, us = [], [], [], []
        for g in range(len(self.sizes)):
            s = support[self.offsets[g]:self.offsets[g + 1]]
            if not s.any():
                continue
            keep.append((g, np.flatnonzero(s)))
            qs.append(self.qs[g][np.ix_(s, s)])
            hs = h[self.offsets[g]:self.offsets[g + 1]][s, None]
            us.append(np.hstack([self.us[g][s], np.sqrt(self.weight) * hs]))
            ind.append(self.indices[g][s])
        used = np.unique(np.concatenate(ind))
        if np.any(self.c[np.setdiff1d(np.arange(self.w), used)] != 0):
            return None
        remap = np.full(self.w, -1)
        remap[used] = np.arange(len(used))
        ind = [remap[i] for i in ind]
        # Block inverses, then one dual solve (no explicit word-dual inverse).
        inv = [np.linalg.inv(q) for q in qs]
        r = us[0].shape[1]
        m = np.zeros((len(used), len(used)))
        t = np.zeros((len(used), r))
        kk = np.eye(r)
        cross = []
        for k, (u, ii) in enumerate(zip(us, ind, strict=True)):
            qi = inv[k]
            qu = qi @ u
            cross.append(qu)
            m[np.ix_(ii, ii)] += qi
            t[ii] += qu
            kk += u.T @ qu
        kt = np.linalg.solve(kk, t.T)
        m -= t @ kt
        lam = np.linalg.solve((m + m.T) / 2, self.c[used])
        zz = kt @ lam
        x = np.zeros(len(support))
        for k, ((g, jj), qu, ii) in enumerate(zip(keep, cross, ind, strict=True)):
            x[self.offsets[g] + jj] = inv[k] @ lam[ii] - qu @ zz
        return self.project(x)

    def polish(self, z, best, best_r):
        """Feature-sign rounds from a sparse point; returns the best feasible point."""
        b = self.b
        sigma = np.sign(z)
        support = (z != 0) | (b == 0)
        for _ in range(_ROUNDS):
            covered = np.zeros(self.w, bool)
            covered[self.word[support]] = True
            missing = (~covered) & (self.c != 0)
            support[self.owner[missing]] = True
            sigma[self.owner[missing]] = np.sign(self.c[missing])
            x = self.restricted(support, b * sigma)
            if x is None:
                break
            r = self.risk(x)
            if r < best_r:
                best, best_r = x, r
            flips = (b > 0) & support & (x * sigma < 0)
            if np.any(flips):
                support &= ~flips
                continue
            g = self.pdot(x)
            m = self.weight * float(b @ np.abs(x))
            on = (x != 0) | (b == 0)
            val = np.where(b > 0, g + m * b * np.sign(x), g)
            counts = np.bincount(self.word[on], minlength=self.w)
            nu = np.bincount(self.word[on], weights=val[on], minlength=self.w) / np.maximum(counts, 1)
            y = nu[self.word] - g
            viol = (~on) & (counts[self.word] > 0) & (np.abs(y) > m * b)
            if not np.any(viol):
                break
            sigma = np.where(viol, np.sign(y), np.sign(x))
            support = on | viol
        return best, best_r


def robust_split(qs, js, pvar, indices, rhs, assigned, baseline, variance, bounds, weight,
                 *, tolerance=TOLERANCE, max_iterations=MAX_ITERATIONS):
    """Per-target relaxed ADMM with active-set polish and a primal-derived certificate.

    All objectives returned are unscaled, per column. Each column stops when
    its incumbent is within `tolerance` (relative) of its certified lower
    bound, or after `max_iterations` ADMM steps; the largest step count is
    returned. A cap is not a claim of convergence: retain the best feasible
    incumbent and report its gap. No terminal measurement is consulted.
    """
    shape = rhs.shape
    sizes = [len(a) for a in baseline]
    bounds = np.asarray(bounds, float)
    b = np.repeat(bounds, sizes)
    us = [j * np.sqrt(pvar) for j in js]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    word = np.concatenate(indices) if indices else np.zeros(0, int)
    owners = np.zeros(shape[0], int)
    for i, (g, j) in enumerate(assigned):
        owners[i] = offsets[g] + j

    def risk(xs, blocks, updates, lam):
        u = sum((j.T @ a for j, a in zip(updates, xs, strict=True)),
                np.zeros((updates[0].shape[1], shape[1])))
        cov = sum((np.sum(a * (q @ a), axis=0) for a, q in zip(xs, blocks, strict=True)),
                  np.sum(u * u, axis=0))
        bias = b @ np.abs(np.concatenate(xs, axis=0))
        return cov + lam * bias**2, bias

    ar, ab = risk(baseline, qs, us, weight)
    vr, vb = risk(variance, qs, us, weight)
    best = np.where((vr < ar)[None, :], np.concatenate(variance, axis=0),
                    np.concatenate(baseline, axis=0))
    best_r = np.minimum(ar, vr)
    if not np.any(b) or sum(sizes) == shape[0]:
        opt, ob = risk(np.split(best, offsets[1:-1]), qs, us, weight)
        return np.split(best, offsets[1:-1]), ar, vr, opt, ab, vb, ob, np.zeros_like(opt), 0

    # Cheapest-reader assignment attains the minimum possible envelope.
    min_b = bounds[[g for g, _ in assigned]].astype(float)
    cheapest = owners.copy()
    for g, ii in enumerate(indices):
        for j, w in enumerate(ii):
            if bounds[g] < min_b[w]:
                min_b[w] = bounds[g]
                cheapest[w] = offsets[g] + j
    bias_only = np.zeros_like(best)
    bias_only[cheapest] = rhs
    br, _ = risk(np.split(bias_only, offsets[1:-1]), qs, us, weight)
    best[:, br < best_r] = bias_only[:, br < best_r]
    best_r = np.minimum(best_r, br)
    # The separate minima bound the joint one. Compute the covariance minimum
    # here rather than trusting the caller's variance split to be optimal.
    solve = _affine_solver(qs, us, indices, (shape[0], 1))
    floor = np.zeros(shape[1])
    for t in range(shape[1]):
        v = np.concatenate(solve(rhs[:, [t]], [np.zeros((n, 1)) for n in sizes]))[:, 0]
        parts = np.split(v[:, None], offsets[1:-1])
        floor[t] = risk(parts, qs, us, 0.)[0][0]
    floor += weight * (min_b @ np.abs(rhs))**2
    lower = np.minimum(best_r, floor)

    scale = float(np.median(np.concatenate([np.diag(q) for q in qs])))
    q = [a / scale for a in qs]
    u = [a / np.sqrt(scale) for a in us]
    lam = weight / scale
    steps = 0
    for t in range(shape[1]):
        col = _Column(qs, us, indices, sizes, b, word, owners, rhs[:, t], weight, solve)
        x0, r0 = best[:, t].copy(), float(best_r[t])

        def certify(x, r):
            return max(float(lower[t]), min(r, col.certificate(x)))

        lower[t] = certify(x0, r0)
        if r0 - lower[t] > tolerance * r0:
            x0, r0 = col.polish(x0, x0, r0)
            lower[t] = certify(x0, r0)
        step = 0
        if r0 - lower[t] > tolerance * r0:
            cut = offsets[1:-1]
            rho = float(np.clip(np.sqrt(1. + lam * (b @ b)), 1., 1e4))
            shifted = _affine_solver([a + rho * np.eye(len(a)) for a in q], u, indices, (shape[0], 1))
            z = x0.copy()
            dual = np.zeros_like(z)
            c = rhs[:, [t]]
            tried = b""

            for step in range(1, max_iterations + 1):
                x = col.project(np.concatenate(shifted(c, np.split((rho * (z - dual))[:, None], cut)))[:, 0])
                r = col.risk(x)
                if r < r0:
                    x0, r0 = x, r
                relaxed = 1.6 * x - 0.6 * z
                previous = z
                z = _prox_squared_l1((relaxed + dual)[:, None], b, lam / rho)[:, 0]
                dual += relaxed - z
                if step % _POLISH == 0:
                    pattern = np.sign(z).tobytes()
                    if pattern != tried:
                        tried = pattern
                        x0, r0 = col.polish(z, x0, r0)
                if step % _CHECK == 0:
                    lower[t] = certify(x0, r0)
                    if r0 - lower[t] <= tolerance * r0:
                        break
                    primal = np.linalg.norm(x - z) / max(np.linalg.norm(x), np.linalg.norm(z), 1e-300)
                    dual_res = np.linalg.norm(z - previous) / max(np.linalg.norm(dual), 1e-300)
                    new = 2 * rho if primal > 10 * dual_res else rho / 2 if dual_res > 10 * primal else rho
                    new = float(np.clip(new, 1e-6, 1e8))
                    if new != rho:
                        dual *= rho / new
                        rho = new
                        shifted = _affine_solver([a + rho * np.eye(len(a)) for a in q], u, indices,
                                                 (shape[0], 1))
        best[:, t], best_r[t] = x0, r0
        lower[t] = certify(x0, r0)
        steps = max(steps, step)
    xs = np.split(best, offsets[1:-1])
    opt, ob = risk(xs, qs, us, weight)
    return xs, ar, vr, opt, ab, vb, ob, np.maximum(0., opt - lower), steps
