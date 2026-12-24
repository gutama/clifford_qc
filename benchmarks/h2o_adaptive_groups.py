"""Exploratory screen: do pilot-chosen measurement groups help the molecular banks?

Every existing group is a product of one commuting two-qubit set on each fixed qubit pair (five for
water, four for H4, LiH and BeH2), with at most one CZ per pair. All 15**pairs such products form the candidate pool, so new groups obey the
same per-circuit gate limit. Arms share the pilot, calibrations and endpoint shots:

  deployed  existing groups, three weight and shot refits (the archived planner)
  fixed     existing groups, refits run to convergence
  library   as many groups, chosen once, for another family, then refit
  adaptive  as many groups, chosen for this family's pilot direction, then refit

Simulation only. Archived code and records are not changed.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_basis_constraints import planning
from benchmarks.h2o_contrast_trials import uniform
from benchmarks.h2o_endpoint_variance import allocate, delta
from benchmarks.h2o_gate_scores import rescale
from benchmarks.h2o_gate_transfer import spatial
from benchmarks.h2o_pooled_design import Bank, estimate, ridge
from benchmarks.h2o_sector_split import SectorSplit
from benchmarks.h2o_spatial_refresh import location_hits
from benchmarks.noisy_readout_product import assignment_probabilities
from benchmarks.sccg_core import load_bank_state
from benchmarks.sccg_readout_groups import scaled_calibration

RIDGE = 0.025  # the planner's floor
SHARE = 1 / 300  # finite shot share used to score a candidate
ADD = 1000
SOURCES = ("gates", "readout", "zz", "loss")
Group = tuple[int, ...]
Gates = tuple[tuple[str, tuple[int, ...]], ...]
PAULI = (np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
CIRCUITS = Path(__file__).resolve().with_name("h2o_adaptive_groups_library.json")
GATE = {"H": np.array([[1, 1], [1, -1]]) / 2**0.5, "S": np.diag([1, 1j]), "SDG": np.diag([1, -1j])}


def unitary(gates: Gates) -> np.ndarray:
    u = np.eye(4, dtype=complex)
    for name, qs in gates:
        if name == "CZ":
            u = np.diag([1, 1, 1, -1]) @ u
        else:
            u = (np.kron(GATE[name], np.eye(2)) if qs[0] == 0 else np.kron(np.eye(2), GATE[name])) @ u
    return u


def readouts(gates: Gates) -> list[tuple[int, int, int]]:
    """Pauli letters (0..3 for I, X, Y, Z) and sign that each output parity measures."""
    u, out = unitary(gates), []
    for m in range(4):
        w = u.conj().T @ np.kron(PAULI[3 if m & 2 else 0], PAULI[3 if m & 1 else 0]) @ u
        for a, b in itertools.product(range(4), repeat=2):
            c = np.trace(np.kron(PAULI[a], PAULI[b]) @ w).real / 4
            if abs(c) > 0.5:
                out.append((a, b, round(c)))
    assert len(out) == 4
    return out


def pair_gates(setting: Any, k: int) -> Gates:
    return tuple((name, tuple(q - 2 * k for q in qs)) for name, qs in setting.clifford.gates if qs[0] // 2 == k)


def commuting_set(gates: Gates) -> frozenset:
    return frozenset((a, b) for a, b, _ in readouts(gates))


def pair_circuits() -> list[Gates]:
    """One circuit for each of the 15 commuting two-qubit sets, taken from the water bank."""
    return [tuple((name, tuple(qs)) for name, qs in g) for g in json.loads(CIRCUITS.read_bytes())["pair_circuits"]]


def endpoint_shots(n: int) -> int:
    return 16000000 - t.PILOT - 400000 - 60000 * n


def catalogue(settings: Sequence[Any], pairs: int) -> list[Gates]:
    """Cheapest circuit in the bank for each commuting two-qubit set."""
    best: dict[frozenset, tuple] = {}
    seen = {pair_gates(s, k) for s in settings for k in range(pairs)}
    for g in seen:
        key, cost = commuting_set(g), (sum(x[0] == "CZ" for x in g), len(g), g)
        if key not in best or cost < best[key]:
            best[key] = cost
    return sorted((v[2] for v in best.values()), key=lambda g: (sum(x[0] == "CZ" for x in g), g))


def digits(masks: Any, k: int, n: int) -> Any:
    """Outcome bits of pair k."""
    return (masks >> (n - 2 - 2 * k)) & 3


class Model:
    """Planned covariance of every product group, from the intended state and early calibration."""

    def __init__(self, bank: Any, sets: list[Gates], cal: Any, early: Any) -> None:
        self.n, self.pairs = bank.n, bank.n // 2
        self.sets, self.reads = sets, [readouts(g) for g in sets]
        self.index = np.full(4**self.n, -1)
        self.index[np.asarray(bank.words)] = np.arange(len(bank.words))
        log, hf = early.log_inverse, bank.b["record"]["hf_index"]
        rates = planned_rates(early)
        self.second = np.zeros((self.pairs, len(sets), 4, 4))
        self.mean = np.zeros((self.pairs, len(sets), 4))
        for k in range(self.pairs):
            alpha, beta = (x[2 * k:2 * k + 2] for x in (cal.cal.alpha, cal.cal.beta))
            score = [np.array([1 - q + p, p - q - 1]) / (1 - p - q) for p, q in zip(alpha, beta, strict=True)]
            for j, g in enumerate(sets):
                ideal = np.abs(unitary(g)[:, digits(hf, k, self.n)])**2
                p = spatial(ideal, g, 2, drift=(1.,), rate_fn=lambda qs: rates[len(qs) - 1])[0]
                p = assignment_probabilities(p, alpha, beta)
                hits = location_hits(g, range(4), 2)
                gain = np.exp(hits[:, :2].sum(1) * log[0] + hits[:, 2] * log[1])
                z = np.array([np.kron(score[0] if m & 2 else np.ones(2), score[1] if m & 1 else np.ones(2))
                              * gain[m] * self.reads[j][m][2] for m in range(4)])
                self.second[k, j], self.mean[k, j] = (z * p) @ z.T, z @ p
        self.code = np.array([[[(a << (4 * k)) | (b << (4 * k + 2)) for a, b, _ in r] for r in self.reads]
                              for k in range(self.pairs)])

    def words(self, group: Group) -> tuple[np.ndarray, np.ndarray]:
        """Bank word indices this group reads, and their output masks."""
        codes = np.zeros(1, int)
        for k, j in enumerate(group):
            codes = (codes[:, None] + self.code[k, j]).ravel()
        i = self.index[codes]
        masks = np.flatnonzero(i >= 0)
        return i[masks], masks

    def covariance(self, group: Group) -> tuple[np.ndarray, np.ndarray]:
        i, masks = self.words(group)
        second, mean = np.ones((len(i), len(i))), np.ones(len(i))
        for k, j in enumerate(group):
            d = digits(masks, k, self.n)
            second *= self.second[k, j][np.ix_(d, d)]
            mean *= self.mean[k, j][d]
        return i, second - np.outer(mean, mean)


def planned_rates(early: Any) -> tuple[float, float]:
    log = np.maximum(early.log_inverse, 0.)
    return .75 * (1 - np.exp(-log[0])), 15 / 16 * (1 - np.exp(-log[1] / 2))


def existing_groups(bank: Any, model: Model) -> list[Group]:
    keys = {frozenset((a, b) for a, b, _ in r): j for j, r in enumerate(model.reads)}
    return [tuple(keys[commuting_set(pair_gates(s, k))] for k in range(model.pairs)) for s in bank.b["settings"]]


class Design:
    """Optimal shares and weights for a set of groups, one small system per occupation-flip mask."""

    def __init__(self, model: Model, sector: Any, words: Sequence[int]) -> None:
        self.model, self.cache = model, {}
        letters = (np.asarray(words)[:, None] >> (2 * np.arange(model.n))) & 3
        x = ((letters == 1) | (letters == 2)) @ (1 << np.arange(model.n - 1, -1, -1))
        self.flip = np.unique(x, return_inverse=True)[1]
        self.at, self.rows, a = np.empty(len(words), int), [], sector.tocsc()
        for f in range(self.flip.max() + 1):
            i = np.flatnonzero(self.flip == f)
            self.at[i] = np.arange(len(i))
            block = a[:, i].toarray()
            self.rows.append(block[np.abs(block).sum(1) > 0])
        self.width = max(b.shape[1] for b in self.rows)
        height = max(len(b) for b in self.rows)
        self.a = np.zeros((len(self.rows), height, self.width))
        self.pad = np.zeros((len(self.rows), height, height))
        for f, b in enumerate(self.rows):
            self.a[f, :len(b), :b.shape[1]] = b
            self.pad[f] = np.diag((np.arange(height) >= len(b)).astype(float))

    def part(self, group: Group) -> tuple[np.ndarray, ...]:
        if group not in self.cache:
            i, cov = self.model.covariance(group)
            f = self.flip[i]
            same = f[:, None] == f
            if np.abs(cov[~same]).max(initial=0) > 1e-12:
                raise ArithmeticError("covariance couples different flip masks")
            inv = np.linalg.inv(np.where(same, cov, 0.) + RIDGE * np.eye(len(i)))
            a, b = np.nonzero(same)
            self.cache[group] = ((f[a] * self.width + self.at[i[a]]) * self.width + self.at[i[b]],
                                 inv[a, b], i[a], i[b])
        return self.cache[group]

    def load(self, groups: Sequence[Group]) -> None:
        parts = [self.part(g) for g in groups]
        self.key, self.value, self.left, self.right = (np.concatenate(x) for x in zip(*parts, strict=True))
        self.owner = np.repeat(np.arange(len(groups)), [len(p[0]) for p in parts])
        self.size = len(groups)

    def solve(self, target: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Dual word values, variance times shots, and each group's price."""
        shape = (len(self.rows), self.width, self.width)
        info = np.bincount(self.key, self.value * share[self.owner], np.prod(shape)).reshape(shape)
        u = np.zeros(shape[:2])
        u[self.flip, self.at] = target
        normal = self.a @ info @ self.a.transpose(0, 2, 1) + self.pad
        rhs = np.einsum("frl,fl->fr", self.a, u)
        y = np.linalg.solve(normal, rhs[:, :, None])[:, :, 0]
        dual = np.einsum("frl,fr->fl", self.a, y)[self.flip, self.at]
        price = np.bincount(self.owner, dual[self.left] * self.value * dual[self.right], self.size)
        return dual, float((y * rhs).sum()), price, normal

    def optimize(self, target: np.ndarray, share: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, float]:
        for _ in range(steps):
            price = self.solve(target, share)[2]
            share = share * np.sqrt(np.maximum(price, 0.))
            share = np.maximum(share / share.sum(), 1e-9)
            share /= share.sum()
        dual, value, _, normal = self.solve(target, share)
        self.spread = self.a.transpose(0, 2, 1) @ np.linalg.solve(normal, self.a)
        return share, dual, value

    def prune(self, groups: Sequence[Group], share: np.ndarray, size: int) -> list[int]:
        """Largest shares, after the groups needed to reach every sector equation."""
        basis = [np.zeros((0, len(b))) for b in self.rows]
        order, need = np.argsort(-share).tolist(), []
        for j in order:
            i = self.model.words(groups[j])[0]
            useful = False
            for f in np.unique(self.flip[i]):
                block, q = self.rows[f], basis[f]
                if len(q) == len(block):
                    continue
                v = block[:, self.at[i[self.flip[i] == f]]].T
                _, values, vt = np.linalg.svd(v - (v @ q.T) @ q, full_matrices=False)
                if np.any(values > 1e-7):
                    basis[f], useful = np.vstack([q, vt[values > 1e-7]]), True
            if useful:
                need.append(j)
        if any(len(q) != len(b) for q, b in zip(basis, self.rows, strict=True)):
            raise ArithmeticError("groups do not reach every sector equation")
        if len(need) > size:
            raise ArithmeticError("too many groups needed for coverage")
        kept = set(need)
        return (need + [j for j in order if j not in kept])[:size]


def candidate_scores(design: Design, dual: np.ndarray, groups: np.ndarray, share: float = SHARE) -> np.ndarray:
    """Score each candidate as if it received `share` of the shots.

    The plain price (share = 0) rewards words that have almost no shots. It picked poor groups.
    """
    model = design.model
    codes = np.zeros((len(groups), 1), int)
    for k in range(model.pairs):
        codes = (codes[:, :, None] + model.code[k, groups[:, k]][:, None, :]).reshape(len(groups), -1)
    words = model.index[codes]
    present = words >= 0
    size, out = present.sum(1), np.empty(len(groups))
    for q in np.array_split(np.argsort(size), max(1, len(groups) // 256)):
        width = size[q].max()
        masks = np.argsort(~present[q], axis=1, kind="stable")[:, :width]
        real = np.take_along_axis(present[q], masks, 1)
        r = np.arange(len(q))[:, None]
        second, mean = np.ones((len(q), width, width)), np.ones((len(q), width))
        for k in range(model.pairs):
            d = digits(masks, k, model.n)
            second *= model.second[k, groups[q, k]][r[:, :, None], d[:, :, None], d[:, None, :]]
            mean *= model.mean[k, groups[q, k]][r, d]
        i = np.where(real, np.take_along_axis(words[q], masks, 1), 0)
        f, a = design.flip[i], design.at[i]
        both = real[:, :, None] & real[:, None, :] & (f[:, :, None] == f[:, None, :])
        matrix = second - mean[:, :, None] * mean[:, None, :]
        matrix += share * design.spread[f[:, :, None], a[:, :, None], a[:, None, :]]
        matrix = np.where(both, matrix, 0.)
        matrix[:, np.arange(width), np.arange(width)] += np.where(real, RIDGE, 1.)
        v = np.where(real, dual[i], 0.)
        out[q] = np.einsum("ij,ij->i", v, np.linalg.solve(matrix, v[:, :, None])[:, :, 0])
    return out


def _score(job: tuple) -> np.ndarray:
    return candidate_scores(*job)


def choose_groups(design: Design, target: np.ndarray, start: Iterable[Group], size: int,
                  rounds: int, processes: int = 1) -> tuple[list[Group], list[float]]:
    """Add the best-scoring candidates, reoptimize, prune to `size` groups, repeat."""
    every = np.array(list(itertools.product(range(len(design.model.sets)), repeat=design.model.pairs)), dtype=np.int8)
    groups = list(dict.fromkeys(start))
    design.load(groups)
    share, dual, value = design.optimize(target, np.full(len(groups), 1 / len(groups)), 150)
    trace = [value]
    for _ in range(rounds):
        design.cache = {g: design.cache[g] for g in groups}
        slim = Design.__new__(Design)
        slim.model, slim.flip, slim.at, slim.spread = design.model, design.flip, design.at, design.spread
        jobs = [(slim, dual, c) for c in np.array_split(every, 400)]
        if processes > 1:
            with Pool(processes) as pool:
                score = np.concatenate(pool.map(_score, jobs, chunksize=4))
        else:
            score = np.concatenate([_score(j) for j in jobs])
        seen = set(groups)
        ranked = (tuple(int(x) for x in every[j]) for j in np.argsort(-score))
        groups += list(itertools.islice((g for g in ranked if g not in seen), ADD))
        design.load(groups)
        share, dual, value = design.optimize(target, np.r_[.6 * share, np.full(ADD, .4 / ADD)], 150)
        keep = design.prune(groups, share, size)
        groups, share = [groups[j] for j in keep], share[keep] / share[keep].sum()
        design.load(groups)
        share, dual, value = design.optimize(target, share, 30)
        trace.append(value)
    return groups, trace


class Groups:
    """Bank-like view of a list of product groups, with their circuits and state distributions."""
    score_tables = Bank.score_tables

    def __init__(self, bank: Any, model: Model, groups: Sequence[Group], loss: Any) -> None:
        """`loss` is one rate for every orbital, or one per orbital."""
        self.words, self.groups, self.n = bank.words, groups, bank.n
        hf = bank.b["record"]["hf_index"]
        rates = np.broadcast_to(loss, self.n)
        lost = [(1 << (self.n - 1 - q), rates[q]) for q in range(self.n) if hf >> (self.n - 1 - q) & 1]
        kept = 1 - sum(rate for _, rate in lost)
        laws = [np.abs(unitary(g))**2 for g in model.sets]

        def outcome(group: Group, state: int) -> np.ndarray:
            p = np.ones(1)
            for k, j in enumerate(group):
                p = np.kron(p, laws[j][:, digits(state, k, self.n)])
            return p

        self.gates = [[(name, tuple(q + 2 * k for q in qs)) for k, j in enumerate(g) for name, qs in model.sets[j]]
                      for g in groups]
        read = [model.words(g) for g in groups]
        self.idx, self.masks = [r[0] for r in read], [r[1] for r in read]
        signs = np.array([[x[2] for x in r] for r in model.reads])
        self.sign = [np.prod([signs[j][digits(m, k, self.n)] for k, j in enumerate(g)], axis=0).astype(float)
                     for g, m in zip(groups, self.masks, strict=True)]
        self.sizes = np.array([len(i) for i in self.idx])
        self.ideal = np.array([outcome(g, hf) for g in groups])
        self.lossy = np.array([kept * p + sum(rate * outcome(g, hf ^ q) for q, rate in lost)
                               for g, p in zip(groups, self.ideal, strict=True)])
        self.loc = [location_hits(g, m, self.n) for g, m in zip(self.gates, self.masks, strict=True)]
        self.zz = [t.zz_masks(g, self.n) for g in self.gates]
        self.cz = np.array([sum(name == "CZ" for name, _ in g) for g in self.gates])


def noisy(gates: Sequence[Any], probs: np.ndarray, rates: dict[tuple[int, ...], float]) -> np.ndarray:
    n = probs.shape[1].bit_length() - 1
    return np.array([spatial(p, g, n, drift=(1.,), rate_fn=lambda qs: rates[tuple(sorted(qs))])[0]
                     for p, g in zip(probs, gates, strict=True)])


def refit(groups: Groups, sector: Any, fam: dict[str, Any], target: np.ndarray, const: np.ndarray,
          counts: np.ndarray, steps: int) -> tuple[list[np.ndarray], np.ndarray]:
    """The archived planner on any groups. It also penalizes calibration error."""
    cal, early = fam["cal"], fam["early"]
    rates = planned_rates(early)
    planned = noisy(groups.gates, groups.ideal, {q: rates[len(q) - 1] for q in t.locations(groups.n)})
    h = np.array([assignment_probabilities(p, cal.cal.alpha, cal.cal.beta) for p in planned])
    h *= t.PILOT / len(h)
    moments, hits = planning(groups, h, cal, early, groups.loc)
    solver = SectorSplit(groups.idx, moments, ridge(groups.sizes, h.sum(1)), sector)
    for _ in range(steps):
        weights, _ = solver.solve(target, counts)
        mu, blocks = estimate(h, groups.score_tables(rescale(weights, hits, early.log_inverse), cal.scores), const)
        counts = allocate(np.sqrt(delta(mu, blocks) * h.sum(1)), counts)
    return weights, counts


def converge(groups: Groups, design: Design, sector: Any, fam: dict[str, Any], target: np.ndarray,
             const: np.ndarray, shots: int) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Optimal shares for shot noise, then four archived refits."""
    size = len(groups.groups)
    design.load(groups.groups)
    share, _, plan = design.optimize(target[:, 0], np.full(size, 1 / size), 150)
    counts = 2 + np.floor(share * (shots - 2 * size)).astype(int)
    counts[np.argmax(counts)] += shots - counts.sum()
    return *refit(groups, sector, fam, target, const, counts, 4), plan


def evaluate(groups: Groups, fam: dict[str, Any], weights: list[np.ndarray], counts: np.ndarray,
             const: np.ndarray, root: float, exact: Iterable[str] = ()) -> tuple[float, float]:
    """Error before endpoint shot noise (mHa) and shot variance (mHa^2) under the simulated truth.

    `exact` removes error sources: "gates", "readout" (true rates), "zz", "loss" (no fault).
    """
    exact = set(exact)
    n = groups.n
    rng = np.random.default_rng([20261225, fam["seed"]])
    alpha, beta = t.device(n)
    rates = fam["rates"] * fam["drift"]
    fit = t.spatial_fit(fam["cal"].cal, t.probe(alpha, beta, rates, fam["loss"], rng)).log_inverse
    if "gates" in exact:
        fit = -np.log(np.r_[1 - 4 * rates[:n] / 3, (1 - 16 * rates[n:] / 15)**2])
    learned = fam["truth"] if "readout" in exact else scaled_calibration(fam["hist"])[1]
    tables = [t.apply(x, learned, inverse=True)
              for x in groups.score_tables(rescale(weights, groups.loc, fit))]
    p = noisy(groups.gates, groups.ideal if "loss" in exact else groups.lossy, dict(zip(t.locations(n), rates, strict=True)))
    p = t.apply(p if "zz" in exact else t.twirl_zz(p, groups.zz), fam["truth"])
    (r, d), cov = estimate(p * counts[:, None], tables, const, population=True)
    g = np.array([1 / d, -r / d**2])
    return 1000 * float(fam["shift"] + r / d - root), 1e6 * float((np.einsum("i,ijk,j->k", g, cov, g) / counts).sum())


def simulate_family(state: tuple, system: str, family: int, readout: int = 1) -> dict[str, Any]:
    """Pilot and calibration draws, as in run_mixed_channel.trial, for a new family.

    `readout` multiplies the 320,000 readout calibration shots. Larger sets contain the smaller ones.
    """
    bank, sector, gates, _, masks, prepared, loss = state
    n = bank.n
    alpha, beta = t.device(n)
    key = family + 10000 * (1 + t.SYSTEMS.index(system))
    rng = np.random.default_rng([20261214, key])
    perm = rng.permutation(n).tolist()
    groups = [perm[:3], perm[3:6]] + [perm[q:q + 2] for q in range(6, n, 2)]
    truth = [(g, t.channel(alpha[g], beta[g], True)) for g in groups]
    rates = t.pattern(key, n)
    drift = float(rng.choice([.8, 1., 1.2]))
    p = noisy(gates, prepared, dict(zip(t.locations(n), rates, strict=True)))
    p = t.apply(t.twirl_zz(p, masks), truth)
    hist = t.register(truth, n, loss, rng)
    more = np.random.default_rng([20261226, key])
    for _ in range(readout - 1):
        hist = hist + t.register(truth, n, loss, more)
    cal = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in t.calibration(hist)[0]]).T)
    cal.cal.parameter_variance = cal.cal.parameter_variance / readout
    early = t.fit_decay(cal.cal, t.probe(alpha, beta, rates, loss, rng, True))
    (h,), _ = t.pilot_data(bank, p, cal, key, 10, (t.PILOT,))
    v, shift = t.directions(bank, h, cal, sector)[-1]
    return dict(seed=family if system == "water" else key, truth=truth, rates=rates, drift=drift,
                hist=hist, cal=cal, early=early, v=v, shift=shift, loss=loss)


def prepare(state: tuple, system: str, family: int, readout: int = 1) -> tuple[
        dict[str, Any], Model, Design, list[Group], np.ndarray, np.ndarray]:
    bank, sector = state[:2]
    fam = simulate_family(state, system, family, readout)
    model = Model(bank, pair_circuits(), fam["cal"], fam["early"])
    target, const = bank.target(fam["v"], fam["shift"])
    return fam, model, Design(model, sector, bank.words), existing_groups(bank, model), target, const


def run_family(state: tuple, system: str, family: int, library: list[Group] | None, rounds: int, processes: int, sources: bool = False) -> tuple[dict[str, Any], list[Group]]:
    """Without a library, search from the existing groups and return the choice as a new library.

    `sources` adds the post-hoc `long_refit` arm (40 archived refits) and a breakdown of each error.
    """
    bank, sector = state[:2]
    fam, model, design, existing, target, const = prepare(state, system, family)
    size, shots = len(existing), endpoint_shots(bank.n)
    start = existing if library is None else library + existing
    chosen, trace = choose_groups(design, target[:, 0], start, size, rounds, processes)
    pools = dict(deployed=existing, fixed=existing, adaptive=chosen)
    if library is not None:
        pools["library"] = library
    if sources:
        pools["long_refit"] = existing
    arms = {}
    for name, pool in pools.items():
        groups = Groups(bank, model, pool, fam["loss"])
        if name in ("deployed", "long_refit"):
            plan, steps = None, 3 if name == "deployed" else 40
            weights, counts = refit(groups, sector, fam, target, const, uniform(shots, len(pool)), steps)
        else:
            weights, counts, plan = converge(groups, design, sector, fam, target, const, shots)
        error, shot = evaluate(groups, fam, weights, counts, const, bank.root)
        assert counts.sum() == shots and len(pool) == size and groups.cz.max() <= model.pairs
        arms[name] = dict(error=error, shot=shot, plan=plan, cz_per_shot=float(groups.cz @ counts / shots),
                          cz_max=int(groups.cz.max()), new_groups=len(set(pool) - set(existing)))
        if sources:
            arms[name]["sources"] = {k: error - evaluate(groups, fam, weights, counts, const, bank.root, [k])[0]
                                     for k in SOURCES}
    selection = 1000 * float(bank.exact(fam["v"]) - bank.root)
    return dict(system=system, family=family, selection=selection, trace=trace, arms=arms), chosen


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for arm in rows[0]["arms"]:
        error, shot, cz = (np.array([r["arms"][arm][k] for r in rows]) for k in ("error", "shot", "cz_per_shot"))
        out[arm] = dict(shot=float(shot.mean()), bias=float(error.mean()), error_sd=float(error.std(ddof=1)),
                        rmse=float(np.sqrt(np.mean(error**2 + shot))), cz_per_shot=float(cz.mean()))
        parts = [r["arms"][arm].get("sources") for r in rows]
        if all(parts):
            for k in SOURCES:
                x = np.array([part[k] for part in parts])
                out[arm] |= {f"{k}_mean": float(x.mean()), f"{k}_sd": float(x.std(ddof=1))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=t.SYSTEMS, default="water")
    ap.add_argument("--family", type=int, nargs="+", required=True)
    ap.add_argument("--library", type=Path, help="library to test; omit to search for one")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--cache", type=Path, required=True, help="directory for the compiled bank")
    ap.add_argument("--output", type=Path, required=True, help="directory for one record per family")
    ap.add_argument("--save-library", type=Path)
    ap.add_argument("--sources", action="store_true", help="post-hoc error breakdown")
    args = ap.parse_args()
    library = None
    if args.library:
        library = [tuple(g) for g in json.loads(args.library.read_bytes())["groups"]]
    if args.save_library and len(args.family) != 1:
        ap.error("--save-library takes one family")
    state, _ = load_bank_state(args.system, args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    for family in args.family:
        row, chosen = run_family(state, args.system, family, library, args.rounds, args.processes, args.sources)
        (args.output / f"{args.system}_{family}.json").write_text(json.dumps(row) + "\n")
        print(args.system, family, json.dumps(row["arms"]), flush=True)
        if args.save_library:
            args.save_library.write_text(json.dumps(dict(system=args.system, family=family, pair_circuits=pair_circuits(),
                                                         groups=chosen), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
