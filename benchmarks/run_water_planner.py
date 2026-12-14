"""Paired confirmation of forward and empirical allocation on stretched water."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import evaluate
from benchmarks.h2o_endpoint_variance import channels, pattern, prefixes, seed
from benchmarks.h2o_gate_scores import fit_decay
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA, digest, old
from benchmarks.h2o_spatial_refresh import spatial_fit
from benchmarks.run_diagonal_budget import setup
from benchmarks.run_ordinary_confirmation import pilot_data, plan, registered, run
from benchmarks.run_ordinary_followup import (
    EARLY_PROBE, N, assignment, forward, mixture, prepare_losses, probes,
)
from benchmarks.sector_pilot import directions

PROTOCOL = "aaa7ebc32569eb35f685b9da33fcde2d957b2281"
PILOT = 3920000
CASES = {"clean": (0., 0.), "shared": (.001, .001/6), "mismatch": (.001, .003/6)}
ARMS = ("empirical", "model")


def assignment_counts(i, rate):
    """Marginal error counts with mutually exclusive losses on the all-one input."""
    rng = np.random.default_rng(seed(i, 1))
    a, b = ALPHA[:10], BETA[:10]
    zero = rng.binomial(N, a)
    failed = rng.multinomial(N, [rate]*10+[1-10*rate])[:10]
    one = rng.binomial(failed, 1-a)+rng.binomial(N-failed, b)
    return np.stack([zero, one])


def gate_counts(i, block, rates, rate):
    # The early fit consumes just the probe on site 0 and edge (0, 1).
    if block != EARLY_PROBE:
        return probes(i, block, rates, rate)
    errors = []
    for k, decay in ((0, (1-4*rates[0]/3)**128), (10, (1-16*rates[10]/15)**128)):
        flip = (1-decay)/2
        det = 1-ALPHA[0]-BETA[0]
        means = (ALPHA[0]+flip*det, BETA[0]+(flip+rate*decay)*det)
        errors.append([int(np.random.default_rng(seed(i, 100*block+2*k+b)).binomial(20000, v))
                       for b, v in enumerate(means)])
    return np.array(errors)


def planning_inputs(bank, h, cal, early):
    model = forward(bank, cal, early)*h.sum(1)[:, None]
    assert np.isfinite(model).all() and np.all(model >= 0.)
    np.testing.assert_allclose(model.sum(1), h.sum(1), atol=1e-8, rtol=1e-12)
    return h, model


def family(bank, loc, sector, i, case):
    total, rate = CASES[case]
    fractions = np.r_[np.full(6, total/6), np.zeros(4)]
    rates = pattern(i, 10)
    prob = channels(prepare_losses(bank, fractions) if total else bank, rates)
    counts = assignment_counts(i, rate)
    cal = assignment(*(counts/N))
    initial = gate_counts(i, EARLY_PROBE, rates, rate)
    early = fit_decay(cal.cal, initial)
    (h,), halves = pilot_data(bank, prob[0], cal, i, 10, (PILOT,))
    v, shift = directions(bank, h, cal, sector)[-1]
    designs, arms = [], {}
    for key, inputs in zip(ARMS, planning_inputs(bank, h, cal, early), strict=True):
        design, const, diag, cert = plan(bank, loc, sector, inputs, cal, early, PILOT, v, shift)
        designs.append((design, const, mixture(diag, shift, fractions)))
        arms[key] = dict(inputs=digest(inputs), cert=cert, counts=design[1].tolist(),
                         diagonal=diag.tolist(), effective=designs[-1][2], observations=[])
    refresh = []
    for j, (p, drift) in enumerate(zip(prob, DRIFT, strict=True), 1):
        e = gate_counts(i, j, rates*drift, rate)
        refresh.append(e.tolist())
        fit = spatial_fit(cal.cal, e)
        samples = prefixes(p, [d[1] for d, _, _ in designs], i, 13+j)
        for key, (design, const, effective), sample in zip(ARMS, designs, samples, strict=True):
            obs = evaluate(bank, p, cal, fit, loc, design, sample, const, shift, effective, rates*drift)
            if obs["estimate"] is None:
                raise ArithmeticError("unresolved endpoint")
            arms[key]["observations"].append(obs)
    return dict(assignment=counts.tolist(), early=initial.tolist(), refresh=refresh,
                halves=halves, vector=old.baseline.encode(v), ideal=bank.exact(v), shift=shift,
                arms=arms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(208, 240), default=range(208, 240))
    args = ap.parse_args()
    sha = registered(ap, args, PROTOCOL)
    bank, loc, matrices, _ = setup("water", args.dest)
    assert bank.n == 10 and bank.b["record"]["hf_index"] == 0b1111110000
    for i in args.families:
        for case in CASES:
            info = dict(commit=sha, family=i, case=case, root=bank.root)
            run(args.dest/f"water_{i}_{case}.json", info, family, bank, loc, matrices[0], i, case)
