"""Crossed marginal-preserving readout errors and CZ spectator faults on water."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import evaluate
from benchmarks.h2o_endpoint_variance import pattern, prefixes, seed
from benchmarks.h2o_gate_scores import fit_decay, rescale
from benchmarks.h2o_gate_transfer import DRIFT, spatial
from benchmarks.h2o_pooled_design import ALPHA, BETA, digest, old
from benchmarks.h2o_spatial_refresh import locations, spatial_fit
from benchmarks.noisy_readout_product import _propagate
from benchmarks.run_diagonal_budget import setup
from benchmarks.run_h2o_gate_mitigation import population
from benchmarks.run_ordinary_confirmation import pilot_data, plan, registered, run
from benchmarks.run_ordinary_followup import EARLY_PROBE, N, assignment, mixture, prepare_losses
from benchmarks.run_water_planner import ARMS, PILOT, gate_counts, planning_inputs
from benchmarks.sector_pilot import directions

PROTOCOL = "43dd87cf5e07c7617f7a56f6bd7a653857311c24"
RATE = .001/6
EXCESS = .002
SPECTATOR = .001
FRACTIONS = np.r_[np.full(6, RATE), np.zeros(4)]
CASES = ("control", "readout", "gate", "both")


def pair_matrix(alpha, beta, excess):
    """Columns are true bits in big-endian order, rows are reported bits."""
    a, b = [np.array([[1-x, y], [x, 1-y]]) for x, y in zip(alpha, beta, strict=True)]
    parity = np.array([1., -1., -1., 1.])
    matrix = np.kron(a, b)+excess*np.outer(parity, parity)
    if np.any(matrix < 0):
        raise ValueError("infeasible pair covariance")
    return matrix


def readout(p, excess, alpha=ALPHA, beta=BETA):
    n = len(alpha)
    assert n == len(beta) and n % 2 == 0 and p.shape[-1] == 1 << n
    out = p
    for q in range(0, n, 2):
        mat = pair_matrix(alpha[q:q+2], beta[q:q+2], excess)
        out = (mat @ out.reshape(-1, 4, 1 << (n-2-q))).reshape(p.shape)
    assert np.isfinite(out).all() and out.min() >= 0.
    return out/out.sum(axis=-1, keepdims=True)


def assignment_hist(i, excess):
    """Integrate over mutually exclusive preparation losses before sampling."""
    rng = np.random.default_rng(seed(i, 1))
    states = np.zeros((2, 1024))
    states[0, 0] = 1.
    states[1, -1] = 1-10*RATE
    states[1, 1023 ^ (1 << np.arange(10))] = RATE
    return np.array([rng.multinomial(N, p) for p in readout(states, excess)])


def assignment_marginals(hist):
    bits = (np.arange(1024)[:, None] >> np.arange(9, -1, -1)) & 1
    return np.stack([hist[0] @ bits, hist[1] @ (1-bits)])


def spectator_masks(gates, n):
    """Propagate each physical spectator X through the suffix of its circuit."""
    flips = []
    for k, (name, qs) in enumerate(gates):
        if name == "CZ":
            a, b = sorted(qs)
            assert n >= 4 and a % 2 == 0 and b == a+1
            q = (b+1) % n
            flips.append(sum(1 << (n-1-x) for x in _propagate([q], [], gates[k+1:])))
    return flips


def spectators(p, masks, rates):
    """All propagated Pauli channels act by commuting XOR convolutions."""
    out = p.copy()
    indices = np.arange(p.shape[-1])
    r = np.asarray(rates)[:, None]
    for mask in masks:
        if mask:
            out += r*(out[:, indices ^ mask]-out)
    return out


def before_readout(prepared, rates):
    lookup = dict(zip(locations(10), rates, strict=True))
    out = np.empty((3, *prepared.probs.shape))
    for j, (p, setting) in enumerate(zip(prepared.probs, prepared.b["settings"], strict=True)):
        out[:, j] = spatial(p, setting.clifford.gates, 10, rate_fn=lambda qs: lookup[tuple(sorted(qs))])
    return out


def family(bank, loc, sector, i, prob, reference, excess):
    rates = pattern(i, 10)
    hist = assignment_hist(i, excess)
    counts = assignment_marginals(hist)
    cal = assignment(*(counts/N))
    initial = gate_counts(i, EARLY_PROBE, rates, RATE)
    early = fit_decay(cal.cal, initial)
    (h,), halves = pilot_data(bank, prob[0], cal, i, 10, (PILOT,))
    v, shift = directions(bank, h, cal, sector)[-1]
    designs, arms = [], {}
    for key, inputs in zip(ARMS, planning_inputs(bank, h, cal, early), strict=True):
        design, const, diag, cert = plan(bank, loc, sector, inputs, cal, early, PILOT, v, shift)
        designs.append((design, const, mixture(diag, shift, FRACTIONS)))
        arms[key] = dict(inputs=digest(inputs), cert=cert, counts=design[1].tolist(),
                         diagonal=diag.tolist(), effective=designs[-1][2], observations=[])
    refresh = []
    for j, (p, baseline, drift) in enumerate(zip(prob, reference, DRIFT, strict=True), 1):
        e = gate_counts(i, j, rates*drift, RATE)
        refresh.append(e.tolist())
        fit = spatial_fit(cal.cal, e)
        samples = prefixes(p, [d[1] for d, _, _ in designs], i, 13+j)
        for key, (design, const, effective), sample in zip(ARMS, designs, samples, strict=True):
            # Sample moments use the actual draw. The model oracle identity holds
            # only on the control law, evaluated with the very same fitted plan.
            obs = evaluate(bank, baseline, cal, fit, loc, design, sample, const, shift, effective, rates*drift)
            if obs["estimate"] is None:
                raise ArithmeticError("unresolved endpoint")
            obs["control_oracle_error"] = obs.pop("oracle_error")
            obs["counterfactual"] = obs.pop("population")
            tables = bank.score_tables(rescale(design[0], loc, fit.log_inverse), cal.scores)
            obs["population"] = population(p, tables, const, design[1], shift)
            arms[key]["observations"].append(obs)
    return dict(assignment_hist=hist.tolist(), assignment=counts.tolist(), early=initial.tolist(),
                refresh=refresh, distributions=[digest(p) for p in prob], halves=halves,
                vector=old.baseline.encode(v), ideal=bank.exact(v), shift=shift, arms=arms)


def acquire(bank, loc, sector, families, sha, dest):
    prepared = prepare_losses(bank, FRACTIONS)
    masks = [spectator_masks(s.clifford.gates, 10) for s in bank.b["settings"]]
    for i in families:
        raw = before_readout(prepared, pattern(i, 10))
        baseline = readout(raw, 0.)
        for case in CASES:
            if case == "gate":
                for j, flips in enumerate(masks):
                    raw[:, j] = spectators(raw[:, j], flips, SPECTATOR*np.array(DRIFT))
            excess = EXCESS if case in ("readout", "both") else 0.
            prob = baseline if case == "control" else readout(raw, excess)
            info = dict(commit=sha, family=i, case=case, root=bank.root)
            run(dest/f"cross_{i}_{case}.json", info, family, bank, loc, sector, i, prob, baseline, excess)
            del prob
        del baseline, raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(240, 272), default=range(240, 272))
    args = ap.parse_args()
    sha = registered(ap, args, PROTOCOL)
    bank, loc, matrices, _ = setup("water", args.dest)
    assert bank.n == 10 and bank.b["record"]["hf_index"] == 0b1111110000
    acquire(bank, loc, matrices[0], args.families, sha, args.dest)
