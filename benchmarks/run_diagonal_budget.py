"""Fixed-cost paired graph endpoints with preparation errors in every acquisition."""
from __future__ import annotations

import argparse
from copy import copy
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_basis_constraints import build, evaluate
from benchmarks.h2o_basis_diagnostics import diagonals
from benchmarks.h2o_contrast_trials import assigned, owned_moments, uniform
from benchmarks.h2o_endpoint_variance import BUDGET, channels, pattern, prefixes, refresh, seed
from benchmarks.h2o_gate_transfer import DRIFT, pilot_root
from benchmarks.h2o_pooled_design import DATA, digest, old, save
from benchmarks.h2o_sector_split import aggregate, restrictions
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.noisy_readout_product import _propagate
from benchmarks.run_h2o_gate_transfer import calibrate
from benchmarks.sector_diagonal import guards
from benchmarks.sector_pilot import SYSTEMS, blocks, directions, prepare

PROTOCOL = "891d57b7a337a85008d34ee3ec8240b5356fe5dd"
PILOT = (7840000, 3920000, 1960000)
LEVELS = (0., .001, .01)
ARMS = ("sector", "diagonal")


def site(n, k):
    return (0, 1, 2, 3, 6, 7, 8, 9)[k] if n == 10 else k


def preparation(bank, q, fraction):
    """Push an input X through each Clifford, mixing probabilities before readout."""
    if not 0 <= q < bank.n or not 0 <= fraction <= 1:
        raise ValueError("invalid preparation")
    prepared = copy(bank)
    prepared.probs = np.empty_like(bank.probs)
    indices = np.arange(1 << bank.n)
    for g, setting in enumerate(bank.b["settings"]):
        x = _propagate([q], [], setting.clifford.gates)
        flip = sum(1 << (bank.n-1-j) for j in x)
        p = bank.probs[g]
        prepared.probs[g] = (1-fraction)*p + fraction*p[indices ^ flip]
    return prepared


def adaptive(bank, first, cal, stage):
    point, _, _ = pilot_root(bank, cal.means(first), 1.)
    if point.effective_rank < 2:
        return uniform(stage, len(first))
    coords, scales = old.pilot.allocation_targets(point, bank.layout, "direction", .05)
    cov, _, widths, _ = owned_moments(bank, first, cal)
    return assigned(bank, (coords @ bank.b["transform"]).T, stage, scales, cov, widths)


def pilots(bank, p, cal, i, stream):
    stages = [b//4 for b in PILOT]
    counts = [uniform(s, len(p)) for s in stages]
    hist = [np.zeros_like(p, dtype=np.int64) for _ in PILOT]
    halves = []
    for k in (0, 2):
        first = prefixes(p, counts, i, stream+k)
        second_counts = [adaptive(bank, h, cal, s) for h, s in zip(first, stages, strict=True)]
        second = prefixes(p, second_counts, i, stream+k+1)
        half = []
        for total, h, c, v in zip(hist, first, second_counts, second, strict=True):
            assert np.array_equal(c, v.sum(1))
            total += h+v
            half.append(dict(first=digest(h), counts=c.tolist(), second=digest(v)))
        halves.append(half)
    assert [int(h.sum()) for h in hist] == list(PILOT)
    return hist, halves


def mixed(pair, shift, fraction):
    r, d = np.array([1-fraction, fraction]) @ np.asarray(pair)
    if not np.isfinite([r, d]).all() or d <= .05:
        raise ArithmeticError("unresolved mixture")
    return float(shift+r/d)


def design(bank, h, cal, early, loc, matrices, z, budget):
    v, shift = directions(bank, h, cal, matrices[0])[-1]
    target, const = bank.target(v, shift)
    initial = uniform(BUDGET-400000-60000*bank.n-budget, len(loc))
    plans, records = [], {}
    for arm, a in zip(ARMS, matrices, strict=True):
        _, plan, record = build(bank, a, h, cal, early, loc, target, const, initial,
                                sectors=blocks(bank.n)[:1])
        coeff = aggregate(bank.idx, plan[0], len(target))
        defect = float(np.max(np.abs(coeff[z]-target[z])))
        if arm == "diagonal" and defect >= 1e-8:
            raise ArithmeticError("Z-word conservation failed")
        # The initial counts are deterministic. Keep each refit allocation.
        del record["start"]
        records[arm] = dict(**record, z_defect=defect, channels=[])
        plans.append((plan, coeff))
    return v, shift, target, const, plans, dict(pilot=budget, hist=digest(h),
            vector=old.baseline.encode(v), shift=shift, arms=records)


def family(bank, loc, matrices, z, i, q, level):
    fraction = LEVELS[level]
    rates = pattern(i, bank.n)
    probs = channels(preparation(bank, q, fraction), rates)
    cal, early, receipt = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    # Each independent stage consumes stream*100+40,...,+45. Calibration
    # and spatial refresh streams occupy indices below 340.
    stream = 10*(level+1)
    hist, halves = pilots(bank, probs[0], cal, i, stream)
    fits = [design(bank, h, cal, early, loc, matrices, z, b)
            for b, h in zip(PILOT, hist, strict=True)]
    del hist
    # Scoring begins only after all plans freeze. No leakage metadata in design.
    flat = []
    hf = bank.b["record"]["hf_index"]
    for v, shift, target, const, plans, row in fits:
        def pair(coeff):
            return diagonals(bank.words, coeff, const, hf, bank.n)[[0, q+1]].tolist()

        row["ideal"] = bank.exact(v)
        row["original"] = pair(target)
        row["mixed"] = mixed(row["original"], shift, fraction)
        assert abs(mixed(row["original"], shift, 0)-row["ideal"]) < 1e-8
        for arm, (plan, coeff) in zip(ARMS, plans, strict=True):
            rec = row["arms"][arm]
            rec["operator"] = pair(coeff)
            rec["effective"] = mixed(rec["operator"], shift, fraction)
            flat.append((plan, const, shift, rec))
    errors = []
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        e = refresh(i, j, rates*drift)
        errors.append(e.tolist())
        fit = spatial_fit(cal.cal, e)
        samples = prefixes(p, [plan[1] for plan, *_ in flat], i, stream+3+j)
        for (plan, const, shift, rec), sample in zip(flat, samples, strict=True):
            obs = evaluate(bank, p, cal, fit, loc, plan, sample, const, shift,
                           rec["effective"], rates*drift)
            rec["channels"].append(obs)
    return dict(calibration=receipt, rates=rates.tolist(), errors=errors, halves=halves,
                fits=[f[-1] for f in fits], distributions=[digest(p) for p in probs])


def setup(name, dest):
    bank = prepare(name, dest)
    if name == "water":
        assert bank.b["record"]["audit"] == old.baseline.framework.load_record(
            DATA/"h2o_split_endpoint_results.json.gz")["system"]["audit"]
    loc = [location_hits(s.clifford.gates, m, bank.n)
           for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    z, (_, guard) = guards(bank.words, bank.n, bank.b["record"]["hf_index"])
    core = restrictions(bank.words, bank.n, blocks(bank.n)[:1])
    return bank, loc, (core, guard), z


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(8), default=range(8))
    ap.add_argument("--levels", type=int, nargs="+", choices=range(3), default=range(3))
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "HEAD")
    if (sha != args.registered_commit or git("rev-parse", "HEAD^") != PROTOCOL
            or git("status", "--porcelain", "--", "benchmarks", "clifford_qc", "docs/restart")):
        ap.error("use the clean registered producer")
    if not __debug__ or any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("MKL", "OPENBLAS", "OMP")):
        ap.error("use assertions and one numerical thread")
    assert (platform.python_version(), np.__version__, scipy.__version__) == (
        "3.12.16", "2.5.5", "1.18.1")
    args.dest.mkdir(exist_ok=True, parents=True)
    name = args.system
    bank, loc, matrices, z = setup(name, args.dest)
    for k in args.families:
        i = 32+8*SYSTEMS.index(name)+k
        q = site(bank.n, k)
        for level in args.levels:
            path = args.dest/f"{name}_{k}_{level}.json"
            info = dict(system=name, family=i, site=q, fraction=LEVELS[level], commit=sha,
                        root=bank.root, circuit=bank.b["provider"].circuit_identity)
            if path.exists():
                prior = json.loads(path.read_bytes())
                assert prior["info"] == info
                continue
            start = time.monotonic()
            try:
                result = family(bank, loc, matrices, z, i, q, level)
            except ArithmeticError as exc:
                result = dict(failure=str(exc))
            save(path, dict(info=info, family=i, **result))
            print(name, k, level, round(time.monotonic()-start, 2), result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
