"""Convex robust splitting on the coefficient-conservation affine space."""
from __future__ import annotations

import numpy as np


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


def robust_split(qs, js, pvar, indices, rhs, assigned, baseline, variance, bounds, weight):
    """ADMM with feasible incumbents and an affine quadratic dual lower bound.

    All objectives returned are unscaled, per column. A finite iteration cap
    is not a claim of convergence: retain the best feasible incumbent and
    report its gap to the dual bound. No terminal measurement is consulted.
    """
    shape = rhs.shape
    sizes = [len(a) for a in baseline]
    cuts = np.cumsum(sizes)[:-1]
    b = np.repeat(bounds, sizes)
    us = [j * np.sqrt(pvar) for j in js]
    owners = [[] for _ in sizes]
    for i, (g, j) in enumerate(assigned):
        owners[g].append((j, i))
    owner_indices = [(np.array([a for a, _ in pairs],dtype=int),
                      np.array([b for _, b in pairs],dtype=int)) for pairs in owners]

    def project(xs):
        err = rhs - _sum_words(xs, indices, shape)
        for x, (jj, ii) in zip(xs, owner_indices, strict=True):
            x[jj] += err[ii]
        return xs

    def covariance(xs, blocks, updates):
        u = sum((j.T @ a for j, a in zip(updates, xs, strict=True)),
                np.zeros((updates[0].shape[1], shape[1])))
        return sum((np.sum(a * (q @ a), axis=0) for a, q in zip(xs, blocks, strict=True)),
                   np.sum(u*u, axis=0))

    def risk(xs, blocks, updates, lam):
        bias = b @ np.abs(np.concatenate(xs, axis=0))
        return covariance(xs, blocks, updates) + lam * bias**2, bias

    ar, ab = risk(baseline, qs, us, weight)
    vr, vb = risk(variance, qs, us, weight)
    best = [np.where((vr < ar)[None, :], v, a).copy()
            for a, v in zip(baseline, variance, strict=True)]
    best_r = np.minimum(ar, vr)
    if not np.any(b) or sum(sizes) == shape[0]:
        opt, ob = risk(best, qs, us, weight)
        return best, ar, vr, opt, ab, vb, ob, np.zeros_like(opt), 0

    # Independent lower bound from the two component minima. The minimum
    # possible envelope is sum_w |c_w| min_{g reads w} epsilon_g, attained
    # by assigning each word to a cheapest reader (ties prefer its owner).
    # This cheap feasible candidate is especially useful at very high shots.
    cheapest = list(assigned)
    min_b = np.array([bounds[g] for g, _ in assigned])
    for g, ii in enumerate(indices):
        for j, w in enumerate(ii):
            if bounds[g] < min_b[w]:
                min_b[w] = bounds[g]
                cheapest[w] = (g, j)
    min_bias = min_b @ np.abs(rhs)
    bias_only = [np.zeros_like(a) for a in baseline]
    for w, (g, j) in enumerate(cheapest):
        bias_only[g][j] = rhs[w]
    br, _ = risk(bias_only, qs, us, weight)
    for a, v in zip(best, bias_only, strict=True):
        a[:, br < best_r] = v[:, br < best_r]
    best_r = np.minimum(best_r, br)
    lower = np.minimum(best_r, covariance(variance, qs, us) + weight*min_bias**2)
    if np.all(best_r-lower <= 1e-5*np.maximum(best_r, 1e-12)):
        opt, ob = risk(best, qs, us, weight)
        return best, ar, vr, opt, ab, vb, ob, np.maximum(0., opt-lower), 0

    # Rescale the quadratic to avoid shot-count-dependent ADMM penalties.
    scale = float(np.median(np.concatenate([np.diag(q) for q in qs])))
    q = [a / scale for a in qs]
    u = [a / np.sqrt(scale) for a in us]
    lam = weight / scale
    # Balance the covariance curvature with an upper bound on the squared
    # envelope curvature. Adapt only at deterministic certificate checks.
    rho = float(np.clip(np.sqrt(1. + lam*(b@b)), 1., 1e4))
    solve = _affine_solver(q, u, indices, shape)
    shifted = _affine_solver([a + rho*np.eye(len(a)) for a in q], u, indices, shape)
    z = np.concatenate(best, axis=0)
    dual = np.zeros_like(z)
    for step in range(1, 401):
        x = project(shifted(rhs, np.split(rho*(z-dual), cuts)))
        new_r, _ = risk(x, qs, us, weight)
        improved = new_r < best_r
        for a, v in zip(best, x, strict=True):
            a[:, improved] = v[:, improved]
        best_r = np.minimum(best_r, new_r)
        xflat = np.concatenate(x, axis=0)
        previous_z = z
        z = _prox_squared_l1(xflat + dual, b, lam/rho)
        dual += xflat - z
        if step % 20 == 0:
            # Fenchel dual: f(x)=x^T P x/2 + I(Ax=c),
            # g*(y)=max_i(|y_i|/b_i)^2/(2*lam). Terms with b=0
            # must have y=0; project these exactly before the certificate.
            y = rho*dual
            y[b == 0] = 0.
            ys = np.split(y, cuts)
            xy = project(solve(rhs, [-a for a in ys]))
            norm = np.max(np.abs(y[b > 0]) / b[b > 0, None], axis=0)
            lb = scale * (covariance(xy, q, u) +
                          2*np.sum(y*np.concatenate(xy, axis=0), axis=0) - norm**2/lam)
            # Numerical allowance; not a rigorous floating-point certificate.
            lower = np.maximum(lower, np.minimum(best_r, lb))
            if np.all(best_r-lower <= 1e-5*np.maximum(best_r, 1e-12)):
                break
            primal = float(np.linalg.norm(xflat-z))
            dual_residual = float(rho*np.linalg.norm(z-previous_z))
            new_rho = min(2*rho,1e6) if primal>10*dual_residual else (
                      max(rho/2,1e-4) if dual_residual>10*primal else rho)
            if new_rho!=rho:
                dual *= rho/new_rho
                rho = new_rho
                shifted = _affine_solver([a + rho*np.eye(len(a)) for a in q], u, indices, shape)
    opt, ob = risk(best, qs, us, weight)
    return best, ar, vr, opt, ab, vb, ob, np.maximum(0., opt-lower), step
