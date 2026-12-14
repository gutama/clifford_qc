"""Frozen-bank histogram and covariance primitives for the 13 December screen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from benchmarks import run_h2o_split_endpoint as old
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from clifford_qc.measurement._scalable_split import solve_scalable_covariance_split

ROOT = old.ROOT
DATA = ROOT / "docs/restart"
DECL = old.declaration()
PROTOCOL = "167ad44a879e057878223685772b248e191c2a56"
G = 1344
N = 10
K = 1 << N
ALPHA = np.resize([.010, .015, .020], N)
BETA = np.resize([.025, .030, .035], N)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stream(phase, cell, replica, number):
    return int(np.random.SeedSequence([2026121309, phase, cell, replica, number])
               .generate_state(1, np.uint64)[0])


def draw(probs, counts, seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.multinomial(int(n), p) for p, n in zip(probs, counts, strict=True)])


def walsh(rows):
    x = np.array(rows, dtype=float, order="C", copy=True)
    for b in range(x.shape[1].bit_length()-1):
        y = x.reshape(len(x), -1, 2, 1 << b)
        a, z = y[:, :, 0], y[:, :, 1]
        a[:], z[:] = a + z, a - z
    return x


def ridge(p, n):
    return np.clip(.25 * p / (n - 1), .025, .35)


class Bank:
    def __init__(self, cache):
        self.initialize(old._build_with_cache(DECL, cache))

    def initialize(self, b):
        self.b = b
        self.n = n = b["record"]["n_qubits"]
        self.root = b["record"]["exact_bank_root"]
        self.layout = b["layout"]
        self.words = words = b["words"]
        self.idx, self.masks, self.sign, self.owner = [], [], [], []
        index = {w: i for i, w in enumerate(words)}
        self.pos = [None] * len(index)
        for g, s in enumerate(b["settings"]):
            codes = sorted(w for w in s.readouts if w in index)
            ii = np.array([index[w] for w in codes])
            masks = [sum(1 << (n - 1 - q) for q in s.readouts[w][1]) for w in codes]
            self.idx.append(ii)
            self.masks.append(np.array(masks))
            self.sign.append(np.array([s.readouts[w][0] for w in codes], float))
            own = np.flatnonzero(b["assigned"][ii] == g)
            self.owner.append(own)
            for j in own:
                self.pos[ii[j]] = (g, j)
        self.group = np.array([ij[0] for ij in self.pos])
        self.mask = np.array([self.masks[g][j] for g, j in self.pos])
        self.sgn = np.array([self.sign[g][j] for g, j in self.pos])
        self.sizes = np.array(list(map(len, self.idx)))
        if n == N:
            assert (len(self.idx), len(index), self.sizes.sum()) == (G, 16811, 108019)
        assert all(len(set(m)) == len(m) for m in self.masks)
        self.state = np.zeros(1 << n, complex)
        self.state[b["record"]["hf_index"]] = 1.
        self.device(-1)

    def device(self, channel):
        self.sim = ProductReadoutSimulator(
            self.state, self.n, ALPHA[:self.n] if channel >= 0 else np.zeros(self.n),
            BETA[:self.n] if channel >= 0 else np.zeros(self.n),
            p1=.001 if channel == 1 else 0., p2=.003 if channel == 1 else 0., routing=2.)
        self.probs = np.array([self.sim.probabilities(s) for s in self.b["settings"]])

    def entries(self, h):
        values = walsh(h)
        means = values[self.group, self.mask] * self.sgn / values[self.group, 0]
        return self.b["constants"] + self.b["transform"] @ means

    def target(self, vector, shift):
        phi = self.layout.features(vector)
        coords = np.array([np.r_[-shift * phi, phi], np.r_[phi, np.zeros_like(phi)]])
        return (coords @ self.b["transform"]).T, coords @ self.b["constants"]

    def exact(self, vector):
        return old.baseline.quotient(self.b["S"], self.b["H"], vector)

    def moments(self, h):
        z = walsh(h)
        n = z[:, 0].copy()
        z /= n[:, None]
        cov = []
        for a, m, s, size in zip(z, self.masks, self.sign, n, strict=True):
            v = a[m]
            cov.append((a[m[:, None] ^ m] - np.outer(v, v)) * np.outer(s, s) * (size / (size - 1)))
        return cov, None, None, np.zeros(2 * (h.shape[1].bit_length()-1))

    def split(self, target, counts, moments, penalty):
        cov, jac, ranges, pvar = moments
        q = []
        for g, c in enumerate(cov):
            a = c.copy()
            scale = 1. if ranges is None else np.maximum(1., (ranges[g] / 2) ** 2)
            a.flat[::len(c)+1] += penalty[g] * scale
            q.append(a / counts[g])
        if jac is None:
            jac = [np.zeros((len(i), 0)) for i in self.idx]
            pvar = np.zeros(0)
        weights, diag = solve_scalable_covariance_split(
            q, jac, pvar, self.idx, target, self.pos, ridge=float(np.median(penalty)),
            tol=1e-8, max_iterations=8000, backend="scipy_csr")
        assert diag.converged and diag.max_conservation_error < 1e-9
        return weights, dict(iterations=diag.iterations, residual=diag.relative_residual,
                             conservation=diag.max_conservation_error, gap=diag.relative_duality_gap,
                             ridge_quantiles=np.quantile(penalty, [0., .5, 1.]).tolist(),
                             weights_sha256=digest(np.vstack(weights)), fit_counts=digest(counts))

    def score_tables(self, weights, transform=walsh):
        # Signed coefficient -> score for each observed bit string.
        tables = []
        for k in range(weights[0].shape[1]):
            a = np.zeros((len(self.masks), 1 << self.n))
            for g, x in enumerate(weights):
                a[g, self.masks[g]] = x[:, k] * self.sign[g]
            tables.append(transform(a))
        return tables


def estimate(h, tables, constant, population=False):
    """Within-setting joint moments of a small number of linear targets."""
    n = h.sum(axis=1)
    p = h / n[:, None]
    means = np.array([np.einsum("ij,ij->i", p, t) for t in tables])
    cov = np.empty((len(tables), len(tables), len(h)))
    for i, t in enumerate(tables):
        for j in range(i + 1):
            c = np.einsum("ij,ij,ij->i", p, t, tables[j]) - means[i] * means[j]
            cov[i, j] = cov[j, i] = c if population else c / (n - 1)
    return constant + means.sum(axis=1), cov


def variance(weights, counts, cov):
    return sum(x.T @ c @ x / n for x, n, c in zip(weights, counts, cov, strict=True))


def endpoint(bank, vector, shift, weights, counts, moments, seed, constant, cal=None):
    tables = bank.score_tables(weights) if cal is None else bank.score_tables(weights, cal.scores)
    h = draw(bank.probs, counts, seed)
    mean, blocks = estimate(h, tables, constant)
    shot = blocks.sum(axis=2)
    pred = variance(weights, counts, moments[0])
    a = np.zeros_like(shot) if cal is None else cal.shared(bank, h, weights)
    r, d = mean
    available = bool(d - 1.645 * np.sqrt(max(0., shot[1, 1] + a[1, 1])) > .05)
    grad = np.array([1/d, -r/d**2]) if available else None
    # Evaluation only, after sampling the endpoint.
    true = bank.exact(vector)
    pop, pc = estimate(bank.probs, tables, constant, population=True)
    out = dict(seed=seed, shots=int(counts.sum()), counts=counts.tolist(), hist_sha256=digest(h),
               direction=old.baseline.encode(vector), shift=shift, exact=true,
               selection=1000*(true-bank.root), mean=mean.tolist(), shot_cov=shot.tolist(),
               calibration_cov=a.tolist(), predicted_cov=pred.tolist(),
               estimate=float(shift+r/d) if available else None,
               population=float(shift+pop[0]/pop[1]), population_var=float(pc[0, 0] @ (1/counts)),
               delta_var=float(grad @ shot @ grad) if available else None)
    if cal is not None:
        raw = estimate(h, bank.score_tables(weights), constant)[0]
        correct = estimate(bank.probs, bank.score_tables(weights, cal.true_scores), constant, True)[0]
        out.update(raw=float(shift + raw[0]/raw[1]) if raw[1] > .05 else None,
                   true_cal_population=float(shift+correct[0]/correct[1]))
    return out


def retained(bank, dest):
    rec = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    meta = rec["pilot_histograms"]
    path = DATA / meta["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
    hist = old.baseline.framework.load_record(path)
    assert rec["system"]["audit"] == bank.b["record"]["audit"]
    for i, (row, hr) in enumerate(zip(rec["rows"], hist["rows"], strict=True)):
        if all((dest / f"a{i:02}_{arm}.json").exists() for arm in (1, 2)):
            continue
        assert row["replica"] == hr["replica"] == i
        h = np.zeros((G, K), dtype=np.int64)
        for key in ("stage1", "stage2_direction"):
            x = np.zeros_like(h)
            for g, flat in enumerate(hr[key]["histograms"]):
                x[g, flat[::2]] = flat[1::2]
            assert np.array_equal(x.sum(axis=1), hr[key]["counts"])
            z = walsh(x)
            plus = (z[bank.group, 0] + bank.sgn*z[bank.group, bank.mask])/2
            assert np.array_equal(plus, row[key]["plus"])
            h += x
        assert h.sum() == 499968
        v = np.array(row["direction"]["coefficients"]) @ np.array([1., 1j])
        shift = row["direction"]["sampled_root"]
        target, const = bank.target(v, shift)
        source = row["arms"]["split_regularized"]
        assert abs(bank.exact(v) - source["endpoint"]["exact_quotient"]) < 1e-10
        counts = np.array(source["plan"]["counts"])
        moments = bank.moments(h)
        for arm in (1, 2):
            file = dest / f"a{i:02}_{arm}.json"
            if file.exists():
                continue
            start = time.monotonic()
            pen = np.full(G, .1) if arm == 1 else ridge(bank.sizes, h.sum(axis=1))
            weights, diag = bank.split(target, counts, moments, pen)
            result = endpoint(bank, v, shift, weights, counts, moments,
                              stream(1, 0, i, arm), const)
            result.update(solver=diag, phase=1, replica=i, arm=arm, pilot_hash=digest(h))
            save(file, result)
            print(file.name, round(time.monotonic()-start, 2), flush=True)


def save(file, row):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")))
    tmp.replace(file)


def setup(dest):
    assert (platform.python_version(), np.__version__, scipy.__version__) == (
        "3.12.16", "2.5.5", "1.18.1")
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    return Bank(dest.parent / "cache.json"), dest
