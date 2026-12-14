"""Registered paired pilot and held-out endpoint experiment under spatial gate errors."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_contrast_trials import Calibration
from benchmarks.h2o_gate_scores import exposures, fit_decay, planning_moments, rescale, shared_gradient
from benchmarks.h2o_gate_transfer import BUDGETS, POLICIES, channels, paired, pilot_root, pilots, seed
from benchmarks.h2o_pooled_design import (
    ALPHA, BETA, DATA, N, ProductReadoutSimulator, digest, estimate, old, save, setup,
)
from benchmarks.noisy_readout_product import assignment_probabilities, gate_noisy_probabilities
from benchmarks.run_h2o_gate_mitigation import plan, population

PROTOCOL = "95720d5716728c376e0b9f2bd036a698037849ee"
STREAMS = [*range(5), *range(10, 14), *range(20, 24), *range(30, 33),
           *range(40, 43), *range(50, 53)]


def calibrate(bank, budget, seeds):
    n = len(bank.state).bit_length()-1
    sim = ProductReadoutSimulator(bank.state, n, ALPHA[:n], BETA[:n])
    readout, _ = sim.calibrate(bank.b["provider"].reference_identity, budget//100, seeds[0])
    errors = []
    for k, (gate, depth) in enumerate(((("H", (0,)), 128), (("CZ", (0, 1)), 64))):
        pair = []
        for bit in (0, 1):
            p = gate_noisy_probabilities(np.eye(4)[2*bit], 2, [gate]*depth, .001, .003, routing=2.)
            mismatch = assignment_probabilities(p, ALPHA[:2], BETA[:2]).reshape(2, 2)[1-bit].sum()
            rng = np.random.default_rng(seeds[1+2*k+bit])
            pair.append(int(rng.binomial(20000, mismatch)))
        errors.append(pair)
    fit = fit_decay(readout, errors)
    return Calibration(readout), fit, dict(alpha=readout.alpha.tolist(), beta=readout.beta.tolist(),
                                          gate_errors=errors, log_inverse=fit.log_inverse.tolist(),
                                          primitive_variances=fit.variances.tolist())


def design(bank, cal, fit, hits, h, scale, budget):
    means = cal.means(h)
    _, v, shift = pilot_root(bank, means, scale)
    moments = planning_moments(bank, cal.moments(bank, h), means, hits, fit)
    target, const = bank.target(v, shift)
    weights, counts, diag = plan(bank, target, h, moments, budget*49//100 - 80000)
    receipt = dict(pilot=digest(h), direction=old.baseline.encode(v), shift=shift,
                   counts=counts.tolist(), solver=diag, channels=[])
    return receipt, v, counts, weights, const


def observe(bank, cal, fit, hits, weights, h, probs, const, shift):
    rows = rescale(weights, hits, fit.log_inverse) if fit else weights
    tables = bank.score_tables(rows, cal.scores)
    mu, blocks = estimate(h, tables, const)
    shot = blocks.sum(axis=2)
    jac = shared_gradient(bank, rows, cal, h, hits, fit)
    var = fit.variances if fit else cal.cal.parameter_variance
    shared = (jac.T * var) @ jac
    r, d = mu
    ok = d - 1.645*math.sqrt(max(0., shot[1, 1]+shared[1, 1])) > .05
    g = np.array([1/d, -r/d**2]) if ok else None
    return dict(mean=mu.tolist(), shot_cov=shot.tolist(), gradient=jac.tolist(),
                shared_cov=shared.tolist(), estimate=float(shift+r/d) if ok else None,
                shot_var=float(g @ shot @ g) if ok else None,
                calibration_var=float(g @ shared @ g) if ok else None,
                population=population(probs, tables, const, h.sum(axis=1), shift))


def family(bank, probs, hits, budget, seeds):
    cal, fit, record = calibrate(bank, budget, seeds)
    pooled, halves, factors = pilots(bank, probs[0], cal, fit, hits, budget, seeds)
    designs = [design(bank, cal, fit, hits, h, scale, budget)
               for h, scale in zip(pooled, (1., factors), strict=True)]
    result = dict(calibration=record, halves=halves)
    for name, (receipt, v, _, _, _) in zip(POLICIES, designs, strict=True):
        receipt["exact"] = bank.exact(v)
        result[name] = receipt
    for start, p in zip((30, 40, 50), probs, strict=True):
        draws = paired(p, [d[2] for d in designs], [seeds[k] for k in range(start, start+3)])
        for (receipt, _, _, weights, const), h in zip(designs, draws, strict=True):
            channel = dict(hist=digest(h))
            for key, correction in (("off", None), ("on", fit)):
                channel[key] = observe(bank, cal, correction, hits, weights, h,
                                       p, const, receipt["shift"])
            receipt["channels"].append(channel)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--registered-commit", required=True)
    args = parser.parse_args()
    if any(os.environ.get(name+"_NUM_THREADS") != "1" for name in ("OMP", "MKL", "OPENBLAS")):
        parser.error("use a single numerical thread")

    def git(*a):
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "HEAD")
    if (sha != args.registered_commit or git("rev-parse", "HEAD^") != PROTOCOL
            or git("status", "--porcelain", "--", "clifford_qc", "benchmarks",
                   "docs/restart/H2O_GATE_TRANSFER_PROTOCOL.md")):
        parser.error("execute at the clean registered revision")
    bank, dest = setup(args.dest)
    prior = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    assert prior["system"]["audit"] == bank.b["record"]["audit"]
    probs = channels(bank)
    hits = [exposures(N, s.clifford.gates, m)
            for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    for budget in BUDGETS:
        for i in range(8):
            start = time.monotonic()
            file = dest / f"b{budget}_{i}.json"
            seeds = {k: seed(budget, i, k) for k in STREAMS}
            meta = dict(commit=sha, budget=budget, family=i, seeds=list(seeds.values()))
            if file.exists():
                row = json.loads(file.read_bytes())
                assert all(row[k] == v for k, v in meta.items())
                continue
            try:
                row = family(bank, probs, hits, budget, seeds)
            except ArithmeticError as exc:
                row = dict(failure=str(exc))
            save(file, {**row, **meta})
            print(file.name, round(time.monotonic()-start, 2), row.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
