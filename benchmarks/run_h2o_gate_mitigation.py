"""Calibrated gate mitigation on the frozen combined-noise families of #213."""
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

from benchmarks.h2o_contrast_trials import Calibration, assigned, protected, uniform
from benchmarks.h2o_gate_scores import (
    DEPTHS, SHOTS, exposures, fit_decay, planning_moments, rescale, shared_gradient,
)
from benchmarks.h2o_pooled_design import (
    ALPHA, BETA, DATA, N, digest, draw, estimate, old, ridge, save, setup, variance,
)
from benchmarks.noisy_readout_product import assignment_probabilities, gate_noisy_probabilities

PROTOCOL = "1b989452089c59c19d2326b7c6ffde44563ef633"
PARENT = DATA / "h2o_pooled_contrast_results.json.gz"
REPEATS = 16


def seed(family, stream):
    return int(np.random.SeedSequence([2026121317, family, stream]).generate_state(1, np.uint64)[0])


def calibration_errors(i):
    """Draw only the measured q0 marginal of each repeated identity circuit."""
    out = []
    for k, (name, qs) in enumerate((("H", (0,)), ("CZ", (0, 1)))):
        seq = [(name, qs)]*int(DEPTHS[k])
        pair = []
        for bit in (0, 1):
            # |00> and |10>, with the second qubit the CZ partner.
            ideal = np.eye(4)[2*bit]
            noisy = gate_noisy_probabilities(ideal, 2, seq, .001, .003, routing=2.)
            p = assignment_probabilities(noisy, ALPHA[:2], BETA[:2])
            mismatch = p.reshape(2, 2)[1-bit].sum()
            rng = np.random.default_rng(seed(i, 2*k + bit))
            pair.append(int(rng.binomial(SHOTS, mismatch)))
        out.append(pair)
    return out


def replay(bank, parent):
    seeds = parent["seeds"]
    readout, _ = bank.sim.calibrate(bank.b["provider"].reference_identity, 40000, seeds[0])
    assert readout.alpha.tolist() == parent["calibration"]["alpha"]
    assert readout.beta.tolist() == parent["calibration"]["beta"]
    h = np.zeros_like(bank.probs, dtype=np.int64)
    for k, half in enumerate(parent["halves"]):
        for j, counts in enumerate((uniform(490000), half["counts"])):
            x = draw(bank.probs, counts, seeds[1+2*k+j])
            assert digest(x) == half["histograms"][j], "pilot replay changed"
            h += x
    assert h.sum() == 1960000
    return h, Calibration(readout)


def plan(bank, target, pilot, moments, budget):
    cov, _, widths, _ = moments
    local = [c[np.ix_(o, o)] for c, o in zip(cov, bank.owner, strict=True)]
    bounds = [w[o] for w, o in zip(widths, bank.owner, strict=True)]
    counts = assigned(bank, target, budget, [1., .1], local, bounds)
    rows, receipt = bank.split(target, counts, moments, ridge(bank.sizes, pilot.sum(axis=1)))
    allocation = protected(budget, rows, cov, widths, [1., .1])
    return rows, allocation, receipt


def population(probs, tables, const, counts, shift):
    mu, blocks = estimate(probs, tables, const, population=True)
    cov = blocks @ (1/counts)
    r, d = mu
    if d <= .05:
        raise ArithmeticError("population denominator unresolved")
    g = np.array([1/d, -r/d**2])
    return dict(mean=mu.tolist(), estimate=float(shift+r/d), shot_cov=cov.tolist(),
                delta_var=float(g @ cov @ g))


def score(bank, cal, hits, fit, pilot, moments, vector, shift, i):
    budget = 1880000 if fit else 1960000
    target, const = bank.target(vector, shift)
    rows, counts, diag = plan(bank, target, pilot, moments, budget)
    corrected = rescale(rows, hits, fit.log_inverse) if fit else rows
    tables = bank.score_tables(corrected, cal.scores)
    off = bank.score_tables(rows, cal.scores) if fit else None
    pvar = fit.variances if fit else cal.cal.parameter_variance
    draws = []
    for k in range(REPEATS):
        s = seed(i, (200 if fit else 100)+k)
        h = draw(bank.probs, counts, s)
        mu, blocks = estimate(h, tables, const)
        shot = blocks.sum(axis=2)
        jac = shared_gradient(bank, corrected, cal, h, hits, fit)
        shared = (jac.T*pvar) @ jac
        r, d = mu
        ok = d-1.645*math.sqrt(max(0., shot[1, 1]+shared[1, 1])) > .05
        g = np.array([1/d, -r/d**2]) if ok else None
        obs = dict(seed=s, hist=digest(h), mean=mu.tolist(), shot_cov=shot.tolist(),
                   gradient=jac.tolist(), shared_cov=shared.tolist(),
                   estimate=float(shift+r/d) if ok else None,
                   shot_var=float(g @ shot @ g) if ok else None,
                   calibration_var=float(g @ shared @ g) if ok else None)
        if off is not None:
            uncorrected = estimate(h, off, const)[0]
            obs["off_mean"] = uncorrected.tolist()
            obs["off"] = float(shift+uncorrected[0]/uncorrected[1]) if uncorrected[1] > .05 else None
        draws.append(obs)
    # Simulation-only diagnostics. No access to these during planning.
    pop = population(bank.probs, tables, const, counts, shift)
    out = dict(counts=counts.tolist(), solver=diag, population=pop, draws=draws,
               predicted_shot_cov=variance(rows, counts, moments[0]).tolist())
    if fit:
        for label, mult in (("off", 0.), ("low", .8), ("high", 1.2)):
            scaled = rescale(rows, hits, fit.log_inverse * mult)
            out[label] = population(bank.probs, bank.score_tables(scaled, cal.scores),
                                    const, counts, shift)
        truth = -np.log([1-4*.001/3, (1-16*.003/15)**2])
        oracle = rescale(rows, hits, truth)
        out["oracle"] = population(bank.probs, bank.score_tables(oracle, cal.true_scores),
                                   const, counts, shift)
    return out


def run_family(bank, hits, parent):
    i = parent["replica"]
    pilot, cal = replay(bank, parent)
    vector = np.array(parent["directions"][0]) @ np.array([1., 1j])
    shift = parent["shifts"][0]
    errors = calibration_errors(i)
    fit = fit_decay(cal.cal, errors)
    base = cal.moments(bank, pilot)
    control = score(bank, cal, hits, None, pilot, base, vector, shift, i)
    assert control["counts"] == parent["control"]["counts"], "control allocation drift"
    assert control["solver"]["weights_sha256"] == parent["control"]["solver"]["weights_sha256"]
    corrected = planning_moments(bank, base, cal.means(pilot), hits, fit)
    gate = score(bank, cal, hits, fit, pilot, corrected, vector, shift, i)
    return dict(family=i, shift=shift, exact=bank.exact(vector), pilot=digest(pilot),
                gate_errors=errors, log_inverse=fit.log_inverse.tolist(),
                primitive_variances=fit.variances.tolist(), control=control, gate=gate)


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
    if sha != args.registered_commit or git("status", "--porcelain", "--", "clifford_qc", "benchmarks",
                                           "docs/restart/H2O_GATE_MITIGATION_PROTOCOL.md", str(PARENT)):
        parser.error("execute only at the clean registered revision")
    bank, dest = setup(args.dest)
    source = old.baseline.framework.load_record(PARENT)
    prior = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    assert prior["system"]["audit"] == bank.b["record"]["audit"]
    parents = [r for r in source["fresh"] if (r["phase"], r["cell"]) == (4, 1)]
    assert [r["replica"] for r in parents] == list(range(8))
    bank.device(1)
    hits = [exposures(N, s.clifford.gates, m)
            for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    for r in parents:
        start = time.monotonic()
        file = dest / f"family_{r['replica']}.json"
        if file.exists():
            prev = json.loads(file.read_bytes())
            assert prev["commit"] == sha and prev["family"] == r["replica"]
            continue
        try:
            row = run_family(bank, hits, r)
        except ArithmeticError as exc:
            row = dict(family=r["replica"], failure=str(exc))
        save(file, {**row, "commit": sha})
        print(file.name, round(time.monotonic()-start, 2), row.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
