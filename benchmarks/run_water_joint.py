"""Joint two-bit readout inversion and simultaneous spectator calibration."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_endpoint_variance import pattern, prefixes, seed
from benchmarks.h2o_gate_scores import fit_decay, rescale
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, digest, estimate, old
from benchmarks.run_diagonal_budget import setup
from benchmarks.run_ordinary_confirmation import pilot_data, plan, registered, run
from benchmarks.run_ordinary_followup import EARLY_PROBE, N, assignment, mixture, prepare_losses
from benchmarks.run_water_crosstalk import (
    CASES, EXCESS, FRACTIONS, RATE, SPECTATOR, assignment_hist, assignment_marginals,
    before_readout, readout, spectator_masks, spectators,
)
from benchmarks.run_water_planner import ARMS, PILOT, gate_counts, planning_inputs
from benchmarks.sector_pilot import directions
from benchmarks.water_joint import DEPTH, SHOTS, SITES, exposures, joint_fit, score

PROTOCOL = "1bad22e740f2f5aea3e824538b878ffeb4bbb0cf"


def idle_counts(i, j, fault):
    # Each edge probe observes its initially zero spectator on both
    # branches. Its readout pair is distinct from the measured active pair.
    flip = (1-(1-2*fault)**DEPTH)/2
    p = ALPHA[SITES]+flip*(1-ALPHA[SITES]-BETA[SITES])
    return np.random.default_rng(seed(i, 600+j)).binomial(SHOTS, p)


def oracle(bank, cal, hits, design, const, shift, probs, rates, excess, fault, effective):
    """Truth enters this post-scoring check only."""
    det = 1-ALPHA-BETA
    log = np.r_[-np.log(1-4*rates[:10]/3), -2*np.log(1-16*rates[10:]/15),
                -np.log1p(4*excess/(det[::2]*det[1::2])), np.full(5, -np.log1p(-2*fault))]
    tables = bank.score_tables(rescale(design[0], hits, log), cal.true_scores)
    (r, d), _ = estimate(probs, tables, const, population=True)
    if d <= .05 or abs(shift+r/d-effective) >= 1e-8:
        raise ArithmeticError("joint inverse identity failed")
    return float(abs(shift+r/d-effective))


def family(bank, loc, sector, hits, i, prob, excess, fault):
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
    refresh, idle = [], []
    for j, (p, drift) in enumerate(zip(prob, DRIFT, strict=True), 1):
        e = gate_counts(i, j, rates*drift, RATE)
        z = idle_counts(i, j, fault*drift)
        refresh.append(e.tolist())
        idle.append(z.tolist())
        fit, cov = joint_fit(cal, hist, e, z)
        samples = prefixes(p, [d[1] for d, _, _ in designs], i, 13+j)
        for key, (design, const, effective), sample in zip(ARMS, designs, samples, strict=True):
            obs = score(bank, cal, fit, cov, hits, design, const, shift, sample, p)
            obs["oracle_error"] = oracle(bank, cal, hits, design, const, shift, p, rates*drift,
                                         excess, fault*drift, effective)
            arms[key]["observations"].append(obs)
    return dict(assignment_hist=hist.tolist(), assignment=counts.tolist(), early=initial.tolist(),
                refresh=refresh, idle=idle, distributions=[digest(p) for p in prob], halves=halves,
                vector=old.baseline.encode(v), ideal=bank.exact(v), shift=shift, arms=arms)


def acquire(bank, loc, sector, families, sha, dest):
    prepared = prepare_losses(bank, FRACTIONS)
    masks = [spectator_masks(s.clifford.gates, 10) for s in bank.b["settings"]]
    hits = [exposures(s.clifford.gates, m, l)
            for s, m, l in zip(bank.b["settings"], bank.masks, loc, strict=True)]
    for i in families:
        raw = before_readout(prepared, pattern(i, 10))
        for case in CASES:
            if case == "gate":
                for j, flips in enumerate(masks):
                    raw[:, j] = spectators(raw[:, j], flips, SPECTATOR*np.array(DRIFT))
            excess = EXCESS if case in ("readout", "both") else 0.
            fault = SPECTATOR if case in ("gate", "both") else 0.
            prob = readout(raw, excess)
            info = dict(commit=sha, family=i, case=case, root=bank.root)
            run(dest/f"joint_{i}_{case}.json", info, family, bank, loc, sector, hits, i, prob, excess, fault)
            del prob
        del raw


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(272, 304), default=range(272, 304))
    args = ap.parse_args()
    sha = registered(ap, args, PROTOCOL)
    bank, loc, matrices, _ = setup("water", args.dest)
    assert bank.n == 10 and bank.b["record"]["hf_index"] == 0b1111110000
    acquire(bank, loc, matrices[0], args.families, sha, args.dest)
