"""Retrospective fixed-graph delta intervals from the same calibration shots."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from benchmarks.h2o_pooled_design import digest, estimate, walsh
from benchmarks.h2o_spatial_refresh import locations, GateFit
from benchmarks.mixed_channel import apply, bits, calibration
from benchmarks.run_mixed_channel import ARMS, SYSTEMS, assignment
from paper_calibrated_subspace.replay import records


def spatial_fit(readout, errors, shots):
    """Local count-aware version of h2o_spatial_refresh.spatial_fit."""
    if not isinstance(shots,(int,np.integer)) or shots<=0: raise ValueError("invalid branch count")
    n = readout.n
    probes = np.array([loc[0] for loc in locations(n)])
    length = np.array([128]*n+[64]*(n//2))
    e = np.asarray(errors)
    if (e.shape != (len(probes), 2) or e.dtype.kind not in "iu"
            or np.any((e < 0) | (e > shots))):
        raise ValueError("invalid spatial calibration counts")
    p = e/shots
    contrast = 1-p.sum(axis=1)
    det = readout.determinants[probes]
    if np.any(det <= 0) or np.any(contrast <= 0):
        raise ArithmeticError("nonpositive calibration contrast")
    inv = np.log(det/contrast)/length
    var = np.r_[readout.parameter_variance, (p*(1-p)/shots).ravel()]
    jac = np.zeros((len(probes), len(var)))
    for k, q in enumerate(probes):
        jac[k, [q, q+n]] = -1/(length[k]*det[k])
        jac[k, 2*n+2*k:2*n+2*k+2] = 1/(length[k]*contrast[k])
    return GateFit(inv, jac, var)


def local_view(x, group, n):
    axes = [0]+[q+1 for q in range(n) if q not in group]+[q+1 for q in group]
    return x.reshape((len(x),)+(2,)*n).transpose(axes).reshape(-1, 1 << len(group))


def block_gradient(prob, score, blocks, n):
    """Derivative wrt each output-by-input block, holding other blocks fixed.

    For each spectator context t, d(score_t) = -B^{-T} dB^T score_t.
    Contract with observed frequencies first and sum across all settings.
    """
    for group, mat in blocks:
        u = local_view(prob, group, n)
        v = local_view(score, group, n)
        yield group, -(v.T @ u) @ np.linalg.inv(mat).T


def lift(partials, n):
    """Adjoint of uniform marginalization, up to per-input constants."""
    x = bits(n)
    grad = np.zeros((len(x), len(x)))
    for group, derivative in partials:
        j = x[:, group] @ (1 << np.arange(len(group)-1, -1, -1))
        grad += derivative[j, j[:, None]]*(len(derivative)/len(x))
    return grad


def register_variance(hist, grad):
    """Independent multinomial strata, including within-register cross terms."""
    size = hist.sum(1)
    p = hist/size[:, None]
    z = grad-np.einsum('ij,ij->i', p, grad)[:, None]
    return float((np.einsum('ij,ij,ij->i', z, z, p)/size).sum())


def gate_partials(fit, exposure, moments, n):
    """Return derivatives wrt the assignment register and active refresh rates."""
    sensitivities = (moments @ exposure) @ fit.gradient
    matrices = [([i], np.array([[0., sensitivities[n+i]], [sensitivities[i], 0.]]))
                for i in range(n)]
    return lift(matrices, n), sensitivities[2*n:]


class Analysis:
    def __init__(self, data):
        self.hist, self.refresh = data["hist"], data["refresh"]
        self.n = len(self.hist).bit_length()-1
        self.w, self.loc, self.const = data["w"], data["loc"], data["const"]
        self.size = len(data["sizes"])
        self.g = np.repeat(np.arange(self.size), data["sizes"])
        self.masks = data["masks"]
        self.sign = data["sign"]
        self.shape = (self.size, 1 << self.n)
        self.sites, self.learned, self.edges, _, self.alpha = calibration(self.hist)
        cal = assignment(*np.array([[b[1, 0], b[0, 1]] for _, b in self.sites]).T)
        self.refresh_shots=data.get("refresh_shots",20000)
        self.fit = spatial_fit(cal.cal, self.refresh, self.refresh_shots)

    def arm(self, name):
        self.masked = name == "trex"
        self.gates = name != "no_gate"
        self.blocks = self.sites if name == "product" else self.learned
        self.dual = [(g, np.linalg.inv(m)) for g, m in self.blocks]
        scale = np.exp(self.loc @ self.fit.log_inverse) if self.gates else 1.
        self.weights = self.w*(self.sign*scale)[:, None]
        self.tables = []
        for col in self.weights.T:
            values = np.zeros(self.shape)
            values[self.g, self.masks] = col
            if self.masked:
                t = walsh(values/self.alpha)
            else:
                t = apply(walsh(values), self.blocks, inverse=True)
            self.tables.append(t)

    def gradients(self, h, *, denominator=False):
        """Gradients of the actual shifted ratio, independent of the reference energy."""
        (r, d), cov = estimate(h, self.tables, self.const)
        assert d > .05
        g = np.array([0., 1.]) if denominator else np.array([1/d, -r/d**2])
        p = h/h.sum(1)[:, None]
        w = self.weights @ g
        if self.masked:
            # alpha is the Walsh spectrum of uniformly averaged XOR errors.
            means = walsh(p)/self.alpha
            moments = means[self.g, self.masks]*w
            dalpha = -np.bincount(self.masks, weights=moments, minlength=len(self.alpha))/self.alpha
            idx = np.arange(len(self.alpha))
            grad = walsh(dalpha[None])[0, idx[:, None] ^ idx]/len(idx)
        else:
            score = self.tables[0]*g[0]+self.tables[1]*g[1]
            grad = lift(block_gradient(p, score, self.blocks, self.n), self.n)
            if self.gates:
                means = walsh(apply(p, self.dual))
                moments = means[self.g, self.masks]*w
        if self.gates:
            shared, de = gate_partials(self.fit, self.loc, moments, self.n)
            grad += shared
        else:
            de = np.zeros(self.refresh.size)
        return r/d, d, float(g @ cov.sum(2) @ g), grad, de

    def interval(self, h):
        ratio, denom, shot, grad, de = self.gradients(h)
        reg = register_variance(self.hist, grad)
        p = self.refresh.ravel()/self.refresh_shots
        gate = float((de**2) @ (p*(1-p)/self.refresh_shots))
        # Variance components in squared millihartree.
        return ratio, denom, np.array([shot, reg, gate])*1e6


def analyze(path, row):
    with np.load(path) as archive:
        data = dict(archive)
    a = Analysis(data)
    assert a.edges == row["fitted"] and digest(a.hist) == row["register"]
    assert a.refresh.tolist() == row["refresh"]
    assert digest(a.w) == row["plan"]["steps"][-1][1]
    result = {}
    for arm in ARMS:
        a.arm(arm)
        components = []
        key = "masked" if a.masked else "observed"
        for obs in row["results"]:
            h = data[f"{key}_{obs['budget']}"].astype(np.int64)
            assert digest(h) == obs[key] and h.sum() == obs["shots"]
            ratio, d, variance = a.interval(h)
            assert np.isfinite(variance).all() and variance.min() >= 0
            # Post-fit replay check only. Neither training families nor the root enter a.interval.
            check = [1000*(data["shift"]+ratio-row["root"]), np.sqrt(variance[0]), d]
            np.testing.assert_allclose(check, obs[arm], atol=1e-8, rtol=1e-10)
            components.append(variance.tolist())
        result[arm] = components
    return dict(system=row["system"], family=row["family"], components=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    assert __debug__ and 0 <= args.part < args.parts
    args.dest.mkdir(exist_ok=True, parents=True)
    for name in SYSTEMS:
        for row in records(name)[args.part::args.parts]:
            stem = f"{name}_{row['family']}"
            path = args.dest/(stem+".json")
            if not path.exists():
                result = analyze(args.cache/(stem+".npz"), row)
                path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
                path.with_suffix(".tmp").replace(path)
            print(stem, flush=True)
