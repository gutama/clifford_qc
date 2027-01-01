"""Adaptive rank, coupling-targeted pilots and independent validation at equal total shots.

Every arm of a cell spends the same number of shots, calibration included. Readout is the only
device error: correlated asymmetric assignment blocks that step to new rates after the first
calibration. Gate noise, preparation loss and coherent ZZ are off, so differences between arms
come from the three ingredients under test:

  rank rule   full      keep every generator (overlap eigenvalues above 1e-10, the repository default)
              overlap   keep overlap eigenmodes that stand 3 standard errors above zero
              coupling  forward selection on the off-diagonal coupling to the current Ritz vector
  pilot       uniform or coupling-targeted second stage
  validation  plug-in Ritz value, fresh endpoint shots, or fresh shots and a fresh calibration

Coupling rule. Let (E, v) be the Ritz pair of the selected generators and x a candidate direction,
S-orthogonal to them and normalized. With g = x'(H - E S)v and gap D = x'Hx - E, leaving x out costs
g^2/D to leading order and including it with an estimated amplitude costs Var(g)/D. An unbiased
estimate of g^2 is ghat^2 - Var(ghat), so x is added when ghat^2 > 2 Var(ghat). The variance covers
pilot shots, calibration and a 10% readout-drift prior. A small norm inflates Var(ghat) and needs
no separate cutoff; the estimated norm only has to be positive.

See RANK_COUPLING_STUDY.md. Simulation only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from benchmarks import mixed_channel as mc
from benchmarks import run_mixed_channel as t
from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.correlated_combined import SCENARIOS, apply_readout_drift, correlated_drift_jacobian
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_pooled_design import DECL, ROOT, Bank, draw, estimate, ridge, walsh
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from benchmarks.sccg_core import word_bitmasks
from benchmarks.sccg_readout_groups import scaled_calibration
from benchmarks.sccg_state_loss import beh2_case
from benchmarks.sector_pilot import blocks

SCHEMA = "rank_coupling_study.v1"
CASES = ("beh2_q20", "beh2_q45", "h2o_hf", "h2o_corr")
BUDGETS = (1_000_000, 4_000_000, 16_000_000)
DRIFT = 0.10  # prior standard deviation of each relative readout-rate change, and of one common change
FLOOR = 3.0  # standard errors required by the overlap rule
PENALTY = 2.0  # an estimate x is used when x^2 > PENALTY * Var(x)
GUARD = 0.0  # standard errors required of a candidate's norm: none beyond a positive estimate
RELATIVE = 1e-10
STEPS = 4
DEN_FLOOR = 0.05
Z95 = 1.959963984540054
# name: (pilot, rank rule, validation)
ARMS = {
    "plugin/full": ("plugin", "full", "plugin"),
    "plugin/coupling": ("plugin", "coupling", "plugin"),
    "uniform/full": ("uniform", "full", "shared"),
    "targeted/full": ("targeted", "full", "shared"),
    "targeted/overlap": ("targeted", "overlap", "shared"),
    "targeted/coupling": ("targeted", "coupling", "shared"),
    "fresh/full": ("split", "full", "fresh"),
    "fresh/coupling": ("split", "coupling", "fresh"),
}


class Design:
    """A bank on one reference state, with readers grouped by flip mask."""

    def __init__(self, name: str, cache: Path) -> None:
        self.name = name
        if name.startswith("beh2"):
            bank, _, psi, _ = beh2_case(int(name[-2:]) / 100)
        else:
            bank = Bank(cache)
            psi = bank.state.copy()
            if name == "h2o_corr":
                # Two-determinant CI of Hartree-Fock and its most strongly coupled determinant.
                src = json.loads((ROOT / DECL["system"]["source"]).read_text())["systems"][DECL["system"]["id"]]
                h = pauli_operator(bank.n, [(int(x[0]), float(x[1])) for x in src["hamiltonian_terms"]])
                hf = int(bank.b["record"]["hf_index"])
                other = max((int(j) for j in blocks(bank.n)[0] if j != hf), key=lambda j: abs(h[j, hf]))
                pair = [hf, other]
                psi[pair] = np.linalg.eigh(h[np.ix_(pair, pair)])[1][:, 0]
        self.bank, self.n, self.psi = bank, bank.n, psi
        zero = np.zeros(self.n)
        sim = ProductReadoutSimulator(psi, self.n, zero, zero, p1=0.0, p2=0.0, routing=2.0)
        self.ideal = np.array([sim.probabilities(s) for s in bank.b["settings"]])

        size = bank.layout.size
        m = size * size
        unit = np.array([bank.layout.matrix(e) for e in np.eye(m)])  # (m, M, M)
        assert np.abs(bank.entries(self.ideal)).max() > 0
        self.unit = unit
        self.size = size
        entries = bank.entries(self.ideal)
        self.s, self.h = bank.layout.matrix(entries[:m]), bank.layout.matrix(entries[m:])
        self.root = ritz(self.s, self.h, np.arange(size))[0]

        self.groups = len(bank.idx)
        self.owner = np.repeat(np.arange(self.groups), bank.sizes)
        self.word = np.concatenate(bank.idx)
        self.mask = np.concatenate(bank.masks)
        self.sign = np.concatenate(bank.sign)
        a = t.restrictions(bank.words, self.n, blocks(self.n)[:1]).tocsr()
        a = a.real.tocsr() if np.iscomplexobj(a) else a
        flip = word_bitmasks(np.asarray(bank.words), self.n)[0]
        row_flip = flip[a.indices[a.indptr[:-1]]]
        self.parts = []
        for f in np.unique(row_flip):
            rows, words = np.flatnonzero(row_flip == f), np.flatnonzero(flip == f)
            local = np.full(len(flip), -1)
            local[words] = np.arange(len(words))
            readers = np.flatnonzero(flip[self.word] == f)  # ascending, hence sorted by setting
            dense = a[rows][:, words].toarray()
            self.parts.append((words, dense, readers, dense[:, local[self.word[readers]]]))
        # Pairs of readers sharing setting and flip mask, bucketed by block size.
        self.buckets: dict[int, list[np.ndarray]] = {}
        for _, _, readers, _ in self.parts:
            cuts = np.flatnonzero(np.diff(self.owner[readers])) + 1
            for block in np.split(readers, cuts):
                self.buckets.setdefault(len(block), []).append(block)
        self.stacks = [np.array(v) for v in self.buckets.values()]

    def functional(self, x: np.ndarray, v: np.ndarray, shift: float) -> tuple[np.ndarray, float]:
        """Word weights and constant of Re x'(H - shift S)v; shift=inf selects Re x'Sv."""
        phi = np.einsum("i,kij,j->k", x.conj(), self.unit, v).real
        coords = np.r_[phi, 0 * phi] if np.isinf(shift) else np.r_[-shift * phi, phi]
        return coords @ self.bank.b["transform"], float(coords @ self.bank.b["constants"])

    def exact(self, v: np.ndarray) -> float:
        return float((v.conj() @ self.h @ v).real / (v.conj() @ self.s @ v).real)


def ritz(s: np.ndarray, h: np.ndarray, keep: np.ndarray) -> tuple[float, np.ndarray]:
    """Lowest Ritz pair on the generators `keep` with the repository's default overlap cutoff."""
    scale = np.sqrt(np.maximum(s.diagonal().real[keep], 0.0))
    keep, scale = keep[scale > 1e-14], scale[scale > 1e-14]
    lam, u = np.linalg.eigh(s[np.ix_(keep, keep)] / np.outer(scale, scale))
    good = lam > RELATIVE
    return in_frame(h, (u[:, good] / np.sqrt(lam[good])) / scale[:, None], keep)


def in_frame(h: np.ndarray, frame: np.ndarray, keep: np.ndarray) -> tuple[float, np.ndarray]:
    e, y = np.linalg.eigh(frame.conj().T @ h[np.ix_(keep, keep)] @ frame)
    v = np.zeros(len(h), dtype=complex)
    v[keep] = frame @ y[:, 0]
    return float(e[0]), v


class Calibration:
    """Learned assignment blocks and the factor of their sampling covariance."""

    def __init__(self, hist: np.ndarray) -> None:
        self.n = len(hist).bit_length() - 1
        self.shots = int(hist.sum())
        self.sites, self.blocks, self.edges, _, _ = scaled_calibration(hist)
        self.dual = [(g, np.linalg.inv(m)) for g, m in self.blocks]
        self.alpha, self.beta = np.array([[b[1, 0], b[0, 1]] for _, b in self.sites]).T
        self.scores = mc.apply(walsh(np.eye(1 << self.n)), self.blocks, inverse=True)  # mask x outcome
        self.single = self.scores.astype(np.float32)

    def jacobian(self, d: Design, prob: np.ndarray, drift: float) -> np.ndarray:
        """Standard-deviation-scaled response of each reader mean to calibration and drift."""
        z = walsh(mc.apply(prob, self.dual))
        bits = mc.bits(self.n)
        out = []
        for sites, mat in self.blocks:
            k = len(mat)
            w = walsh(np.eye(k))
            bit = 1 << (self.n - 1 - np.array(sites))
            local = mc.bits(len(sites)) @ bit
            rest = d.mask & ~int(bit.sum())
            partial = z[d.owner[:, None], rest[:, None] | local] @ w / k
            index = bits[d.mask][:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
            score = np.linalg.solve(mat.T, w).T[index]
            # d(mean)/dA[i, j] = -score_i partial_j; column j is a multinomial from shots / k inputs.
            for j in range(k):
                p = mat[:, j]
                lam, u = np.linalg.eigh((np.diag(p) - np.outer(p, p)) * k / self.shots)
                root = (u * np.sqrt(np.maximum(lam, 0.0)))[:, 1:]  # probability is conserved
                out.append(-(score @ root) * partial[:, j, None])
        if drift:
            b = d.bank
            zero = [np.zeros((len(m), 1)) for m in b.masks]
            jac = correlated_drift_jacobian(self.n, prob, self.dual, self.alpha, self.beta, b.masks,
                                            [np.ones(len(m)) for m in b.masks], zero, np.zeros(1))
            out.append(drift * np.vstack(jac))
        return np.hstack(out) * d.sign[:, None]


class Gls:
    """Sector-constrained least squares with calibration and drift treated as correlated noise.

    Shot covariance enters the weights through blocks of readers that share a setting and a flip mask.
    Reported variances use the full within-setting covariance.
    """

    def __init__(self, d: Design, cal: Calibration, hist: np.ndarray, drift: float) -> None:
        self.d, self.cal = d, cal
        self.pilot = hist.sum(1)
        self.prob = hist / self.pilot[:, None]
        mean = walsh(mc.apply(self.prob, cal.dual))[d.owner, d.mask]
        self.y = mean * d.sign
        pen = ridge(d.bank.sizes, self.pilot)
        width = np.maximum(1.0, (np.ptp(cal.scores, axis=1) / 2) ** 2)
        self.inverse = []
        for stack in d.stacks:
            g, k = d.owner[stack[:, 0]], stack.shape[1]
            inv = np.empty((len(stack), k, k))
            for lo in range(0, len(stack), 2048):
                sl = slice(lo, lo + 2048)
                x = cal.single[d.mask[stack[sl]]] * d.sign[stack[sl], None].astype(np.float32)
                px = x * self.prob[g[sl], None].astype(np.float32)
                mu = px.sum(2)
                q = (px @ x.transpose(0, 2, 1) - mu[:, :, None] * mu[:, None]).astype(float)
                q = 0.5 * (q + q.transpose(0, 2, 1))
                q[:, np.arange(k), np.arange(k)] += pen[g[sl], None] * width[d.mask[stack[sl]]]
                inv[sl] = np.linalg.inv(q)
            self.inverse.append(inv)
        self.jac = cal.jacobian(d, self.prob, drift)
        self.load(self.pilot)

    def q_inverse(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for stack, inv in zip(self.d.stacks, self.inverse, strict=True):
            out[stack] = inv @ x[stack]
        return out * self.counts[self.d.owner, None]

    def load(self, counts: np.ndarray, *, shared: bool = True) -> None:
        """Factor the normal equations for these counts."""
        self.counts = counts.astype(float)
        weight = self.counts[self.d.owner]
        lookup = np.empty(len(self.d.owner), dtype=int)
        place = np.empty(len(self.d.owner), dtype=int)
        for b, stack in enumerate(self.d.stacks):
            lookup[stack], place[stack] = b, np.arange(len(stack))[:, None]
        self.factors = []
        for _, _, readers, rows in self.d.parts:
            x = np.empty((len(readers), len(rows)))
            first = np.r_[True, np.diff(self.d.owner[readers]) != 0]
            size = np.diff(np.r_[np.flatnonzero(first), len(readers)])
            for k in np.unique(size):
                at = np.flatnonzero(first)[size == k][:, None] + np.arange(k)
                b = lookup[readers[at[0, 0]]]
                x[at] = self.inverse[b][place[readers[at[:, 0]]]] @ rows.T[at]
            x *= weight[readers, None]
            normal = rows @ x
            self.factors.append((x, np.linalg.inv(0.5 * (normal + normal.T))))
        self.shared = shared
        if shared:
            kj = self.project(self.jac)
            self.core = np.linalg.inv(np.eye(kj.shape[1]) + self.jac.T @ kj)
            self.kj = kj

    def project(self, x: np.ndarray) -> np.ndarray:
        """Q^-1 x - Q^-1 B'(B Q^-1 B')^-1 B Q^-1 x."""
        out = self.q_inverse(x)
        for (_, _, readers, rows), (half, inv) in zip(self.d.parts, self.factors, strict=True):
            out[readers] -= half @ (inv @ (rows @ out[readers]))
        return out

    def weights(self, target: np.ndarray) -> np.ndarray:
        """Reader weights that reproduce word targets (words x k) on the spin sector."""
        w = np.zeros((len(self.d.owner), target.shape[1]))
        for (words, dense, readers, _), (half, inv) in zip(self.d.parts, self.factors, strict=True):
            w[readers] = half @ (inv @ (dense @ target[words]))
        return w - self.kj @ (self.core @ (self.jac.T @ w)) if self.shared else w

    def words(self, y: np.ndarray | None = None) -> np.ndarray:
        """All word means; equal to weights(c)'y for every target c."""
        out = np.zeros(len(self.d.bank.words))
        y = self.y if y is None else y
        if self.shared:  # the correction acts on the data side by symmetry
            y = y - self.jac @ (self.core @ (self.kj.T @ y))
        for (words, dense, readers, _), (half, inv) in zip(self.d.parts, self.factors, strict=True):
            out[words] = dense.T @ (inv @ (half.T @ y[readers]))
        return out

    def reader_rows(self, col: np.ndarray) -> np.ndarray:
        v = np.zeros((self.d.groups, 1 << self.d.n))
        v[self.d.owner, self.d.mask] = col * self.d.sign
        return v

    def tables(self, w: np.ndarray) -> list[np.ndarray]:
        """Score of every outcome, per setting, for each column of reader weights."""
        return [self.reader_rows(col) @ self.cal.scores for col in w.T]

    def single_shot(self, w: np.ndarray) -> np.ndarray:
        """Per-setting variance of one shot (settings x columns). Single precision suffices here."""
        out = np.empty((self.d.groups, w.shape[1]))
        for k, col in enumerate(w.T):
            x = self.reader_rows(col).astype(np.float32) @ self.cal.single
            out[:, k] = np.maximum((self.prob * x**2).sum(1) - (self.prob * x).sum(1) ** 2, 0.0)
        return out

    def variance(self, targets: list[np.ndarray]) -> np.ndarray:
        """Total variance (shots, calibration, drift prior) of linear functionals of the pilot."""
        w = self.weights(np.array(targets).T)
        return (self.single_shot(w) / (self.pilot - 1)[:, None]).sum(0) + np.sum((self.jac.T @ w) ** 2, axis=0)

    def allocate(self, target: np.ndarray, shots: int, *, prior: np.ndarray | None = None,
                 shared: bool = False) -> np.ndarray:
        """Neyman shares for the summed target variance. `prior` are counts already collected."""
        g = self.d.groups
        prior = np.zeros(g) if prior is None else prior
        share = np.full(g, 1 / g)
        for _ in range(STEPS):
            self.load(prior + share * shots, shared=shared)
            sd = np.sqrt(self.single_shot(self.weights(target)).sum(1))
            want = np.maximum(sd / sd.sum() * (shots + prior.sum()) - prior, 0.0)
            share = 0.95 * want / want.sum() + 0.05 / g
        return 2 + proportional(share, shots - 2 * g)


def candidates(s: np.ndarray, d: Design, gls: Gls, keep: list[int]) -> dict[int, tuple[np.ndarray, float, float]]:
    """Each unused generator made S-orthogonal to `keep`: (vector, squared norm, standard error)."""
    out = {}
    left = [k for k in range(len(s)) if k not in keep]
    if not left:
        return out
    vectors = []
    for k in left:
        x = np.zeros(len(s), dtype=complex)
        x[k] = 1.0
        x[keep] = -np.linalg.solve(s[np.ix_(keep, keep)], s[keep, k])
        vectors.append(x)
    noise = np.sqrt(gls.variance([d.functional(x, x, np.inf)[0] for x in vectors]))
    for k, x, se in zip(left, vectors, noise, strict=True):
        out[k] = x, float((x.conj() @ s @ x).real), float(se)
    return out


def coupling_rank(s: np.ndarray, h: np.ndarray, d: Design, gls: Gls) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Forward selection: add a generator when its squared coupling exceeds twice its variance."""
    keep, log = [0], []
    while True:
        energy, v = ritz(s, h, np.array(keep))
        usable = [(k, x / np.sqrt(norm)) for k, (x, norm, se) in candidates(s, d, gls, keep).items()
                  if norm > GUARD * se]
        if not usable:
            break
        var = gls.variance([d.functional(x, v, energy)[0] for _, x in usable])
        best = None
        for (k, x), noise in zip(usable, var, strict=True):
            g = float((x.conj() @ (h - energy * s) @ v).real)
            gap = float((x.conj() @ h @ x).real) - energy
            net = g * g - PENALTY * noise
            if net > 0:
                gain = np.sqrt(gap**2 / 4 + net) - gap / 2
                if best is None or gain > best[0]:
                    best = gain, dict(added=k, coupling=g, se=float(np.sqrt(noise)), gap=gap)
        if best is None:
            break
        keep.append(best[1]["added"])
        log.append(best[1])
    return np.array(sorted(keep)), log


def overlap_rank(s: np.ndarray, h: np.ndarray, d: Design, gls: Gls) -> tuple[float, np.ndarray, int]:
    """Eigenmodes of the normalized overlap that stand FLOOR standard errors above zero."""
    diag = s.diagonal().real
    norms = [d.functional(e, e, np.inf)[0] for e in np.eye(len(s))]
    keep = np.flatnonzero(diag > FLOOR * np.sqrt(gls.variance(norms)))
    scale = np.sqrt(diag[keep])
    lam, u = np.linalg.eigh(s[np.ix_(keep, keep)] / np.outer(scale, scale))
    weights = []
    for k in range(len(lam)):
        x = np.zeros(len(s), dtype=complex)
        x[keep] = u[:, k] / scale
        motion = lam[k] * np.abs(u[:, k]) ** 2 / scale**2  # the normalization is measured too
        weights.append(d.functional(x, x, np.inf)[0] - motion @ np.array(norms)[keep])
    sel = (lam > FLOOR * np.sqrt(gls.variance(weights))) & (lam > RELATIVE)
    energy, v = in_frame(h, (u[:, sel] / np.sqrt(lam[sel])) / scale[:, None], keep)
    return energy, v, int(sel.sum())


def coupling_targets(s: np.ndarray, h: np.ndarray, d: Design, gls: Gls) -> np.ndarray:
    """Couplings of the Ritz vector to the other Ritz vectors, scaled so variances add up to energy.

    Only generators resolved against the earlier ones (pivoted) span the frame.
    """
    keep = [0]
    while cands := candidates(s, d, gls, keep):
        k = max(cands, key=lambda j: cands[j][1] / cands[j][2])
        if cands[k][1] <= PENALTY**0.5 * cands[k][2]:
            break
        keep.append(k)
    idx = np.array(keep)
    lam, u = np.linalg.eigh(s[np.ix_(idx, idx)])
    frame = u / np.sqrt(lam)
    e, y = np.linalg.eigh(frame.conj().T @ h[np.ix_(idx, idx)] @ frame)
    vec = np.zeros((len(s), len(idx)), dtype=complex)
    vec[idx] = frame @ y
    rows = [d.functional(vec[:, k], vec[:, 0], e[0])[0] / np.sqrt(max(e[k] - e[0], 0.05)) for k in range(1, len(e))]
    return np.array(rows if rows else [d.functional(vec[:, 0], vec[:, 0], e[0])[0]]).T


def crossfit(gls: Gls, hist: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Word means whose weights never see the shots they average.

    Calibration and drift errors scale the measured moments, so a covariance built from the same
    histogram carries the sample's own noise and biases the fit (Peelle's pertinent puzzle). Here it
    moved stretched-H2O pilot energies by +19 mHa at 2M shots. A random split of the shots gives two
    independent halves, each weighted by the other.
    """
    half = np.array([rng.multivariate_hypergeometric(row, int(row.sum()) // 2, method="marginals") for row in hist])
    parts = [Gls(gls.d, gls.cal, x, DRIFT) for x in (half, hist - half)]
    return 0.5 * (parts[0].words(parts[1].y) + parts[1].words(parts[0].y))


def matrices(d: Design, words: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = d.bank.b["constants"] + d.bank.b["transform"] @ words
    m = len(e) // 2
    return d.bank.layout.matrix(e[:m]), d.bank.layout.matrix(e[m:])


def spread(total: int, size: int) -> np.ndarray:
    return total // size + (np.arange(size) < total % size)


def register(truth: list, n: int, shots: int, rng: np.random.Generator) -> np.ndarray:
    law = mc.apply(np.eye(1 << n), truth)
    return np.array([rng.multinomial(c, p) for c, p in zip(spread(shots, 1 << n), law, strict=True)])


def direction(d: Design, gls: Gls, rule: str, s: np.ndarray, h: np.ndarray) -> dict[str, Any]:
    log: list[dict[str, Any]] = []
    if rule == "overlap":
        energy, v, rank = overlap_rank(s, h, d, gls)
    else:
        keep = np.arange(d.size)
        if rule == "coupling":
            keep, log = coupling_rank(s, h, d, gls)
        energy, v = ritz(s, h, keep)
        rank = len(keep)
    return dict(energy=energy, v=v, rank=rank, log=log, selection=1e3 * (d.exact(v) - d.root))


def plugin(d: Design, gls: Gls, pick: dict[str, Any]) -> dict[str, Any]:
    weight, _ = d.functional(pick["v"], pick["v"], pick["energy"])
    half = 1e3 * Z95 * np.sqrt(gls.variance([weight])[0])
    error = 1e3 * (pick["energy"] - d.root)
    return dict(failed=False, error=error, half=half, own=error - pick["selection"])


def endpoint(d: Design, gls: Gls, pick: dict[str, Any], shots: int, law: np.ndarray, seed: list[int]) -> dict[str, Any]:
    """Fixed-direction quotient from shots that played no part in choosing the direction."""
    target, const = d.bank.target(pick["v"], pick["energy"])
    counts = gls.allocate(target[:, :1], shots)
    gls.load(counts)
    w = gls.weights(target)
    tables = gls.tables(w)
    (r0, d0), c0 = estimate(law, tables, const, population=True)
    hist = draw(law, counts, np.random.default_rng(seed))
    (r, den), cov = estimate(hist, tables, const)
    gls.load(gls.pilot)
    assert int(counts.sum()) == shots
    base = 1e3 * (pick["energy"] - d.root)
    if den <= DEN_FLOOR or d0 <= DEN_FLOOR:
        return dict(failed=True)
    grad = np.array([1 / den, -r / den**2])
    g0 = np.array([1 / d0, -r0 / d0**2])
    shared = float(np.sum((gls.jac.T @ (w @ grad)) ** 2))
    shot = float(grad @ cov.sum(2) @ grad)
    error = base + 1e3 * r / den
    mean = base + 1e3 * r0 / d0
    true_shot = 1e6 * float(g0 @ (c0 / counts).sum(2) @ g0)
    return dict(failed=False, error=error, half=1e3 * Z95 * np.sqrt(shot + shared), own=error - pick["selection"],
                mean=mean, shot=true_shot, mse=mean**2 + true_shot)


def run_cell(d: Design, budget: int, family: int) -> dict[str, Any]:
    """All arms and drift scenarios of one family. Arms share draws wherever their plans agree."""
    n = d.n
    key = [20270101, CASES.index(d.name), budget // 1_000_000, family]
    rng = np.random.default_rng(key)
    a0, b0 = t.device(n)
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
    before = [(g, t.channel(a0[g], b0[g], True)) for g in groups]
    cal_shots, pilot_shots = budget // 20, budget // 8
    end_shots = budget - cal_shots - pilot_shots
    half = register(before, n, cal_shots // 2, rng)
    shared_cal = Calibration(half + register(before, n, cal_shots - cal_shots // 2, rng))
    split_cal = Calibration(half)

    out: dict[str, Any] = {}
    for si, label in enumerate(SCENARIOS):
        name = label.split("/")[-1]
        _, _, after = apply_readout_drift(a0, b0, before, name, int(np.random.SeedSequence(key).generate_state(1)[0]))
        law = mc.apply(d.ideal, after)
        srng = np.random.default_rng([*key, si, 1])
        first = draw(law, spread(pilot_shots // 2, d.groups), srng)
        fresh_cal = Calibration(register(after, n, cal_shots - cal_shots // 2, srng))

        pilots: dict[str, tuple[Gls, np.ndarray, np.ndarray]] = {}
        stage: dict[int, tuple[Gls, np.ndarray]] = {}
        for kind in ("uniform", "targeted", "split", "plugin"):
            cal = split_cal if kind == "split" else shared_cal
            more = (budget - cal_shots if kind == "plugin" else pilot_shots) - int(first.sum())
            if kind == "uniform":
                counts = spread(more, d.groups)
            else:
                if id(cal) not in stage:
                    g1 = Gls(d, cal, first, DRIFT)
                    stage[id(cal)] = g1, coupling_targets(*matrices(d, g1.words()), d, g1)
                g1, target = stage[id(cal)]
                counts = g1.allocate(target, more, prior=first.sum(1))
                g1.load(g1.pilot)
            hist = first + draw(law, counts, np.random.default_rng([*key, si, 2]))
            gls = Gls(d, cal, hist, DRIFT)
            words = crossfit(gls, hist, np.random.default_rng([*key, si, 4]))
            pilots[kind] = gls, *matrices(d, words)
        arms: dict[str, Any] = {}
        finals: dict[str, Gls] = {}
        done: dict[tuple, dict[str, Any]] = {}  # arms that chose the same direction share one endpoint
        for arm, (kind, rule, how) in ARMS.items():
            gls, s, h = pilots[kind]
            pick = direction(d, gls, rule, s, h)
            if how == "plugin":
                res = plugin(d, gls, pick)
            else:
                if how == "fresh":
                    if "fresh" not in finals:
                        finals["fresh"] = Gls(d, fresh_cal, (gls.prob * gls.pilot[:, None]).round(), 0.0)
                    gls = finals["fresh"]
                tag = id(gls), pick["v"].tobytes()
                if tag not in done:
                    done[tag] = endpoint(d, gls, pick, end_shots, law, [*key, si, 3])
                res = dict(done[tag])
            res.update(rank=pick["rank"], selection=pick["selection"], log=pick["log"])
            arms[arm] = res
        out[label] = arms
    return dict(family=family, scenarios=out)


_DESIGN: dict[str, Design] = {}


def _work(task: tuple[str, str, int, int]) -> dict[str, Any]:
    case, cache, budget, family = task
    if case not in _DESIGN:
        _DESIGN[case] = Design(case, Path(cache))
    return run_cell(_DESIGN[case], budget, family)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=CASES, required=True)
    ap.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--cache", type=Path, required=True, help="H2O circuit cache (created on first use)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    start = time.monotonic()
    d = _DESIGN[args.case] = Design(args.case, args.cache)
    tasks = [(args.case, str(args.cache), args.budget, f) for f in range(args.start, args.start + args.count)]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(_work, tasks))
    else:
        rows = [_work(x) for x in tasks]
    lam = np.linalg.eigvalsh(d.s)
    out = dict(schema=SCHEMA, case=args.case, budget=args.budget, families=[args.start, args.start + args.count],
               root=d.root, overlap_eigenvalues=lam.tolist(), settings=d.groups, words=len(d.bank.words), rows=rows)
    args.output.write_text(json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    print(args.output, round(time.monotonic() - start, 1), "s")


if __name__ == "__main__":
    main()
