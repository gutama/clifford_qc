"""Run the registered fixed-spin selection and adjacent-sector experiment."""
from __future__ import annotations

import argparse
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
from benchmarks.h2o_contrast_trials import uniform
from benchmarks.h2o_endpoint_variance import (
    BUDGET, channels, pattern, pilot, prefixes, refresh, seed,
)
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import DATA, digest, old, save
from benchmarks.h2o_sector_split import aggregate
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_gate_transfer import calibrate
from benchmarks.sector_pilot import ARMS, PILOTS, SYSTEMS, blocks, designs, directions, prepare

PROTOCOL = "e5a30f71b8cec82f547c1967b08c73bfd3e88884"


def family(bank, matrices, loc, i):
    n = bank.n
    rates = pattern(i, n)
    probs = channels(bank, rates)
    cal, early, receipt = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    h, halves = pilot(bank, probs[0], cal, i)
    choices = directions(bank, h, cal, matrices[0])
    initial = uniform(7760000-40000*len(rates), len(loc))
    plans, records = [], {}
    bases = blocks(n)
    for arm, (v, shift) in zip(ARMS, (choices[0], choices[2], choices[2]), strict=True):
        guard = arm == "adjacent"
        target, const = bank.target(v, shift)
        _, plan, record = build(bank, matrices[int(guard)], h, cal, early, loc, target, const,
                                initial, sectors=bases if guard else bases[:1])
        coeff = aggregate(bank.idx, plan[0], len(target))
        record["diagonals"] = [diagonals(bank.words, x, const, bank.b["record"]["hf_index"], n).tolist()
                               for x in (target, coeff)]
        records[arm] = record
        plans.append((plan, const, shift, v))

    # The following diagnostics never enter acquisition, selection or design.
    selected = {key: dict(vector=old.baseline.encode(v), shift=shift, exact=bank.exact(v))
                for key, (v, shift) in zip(PILOTS, choices, strict=True)}
    result = dict(rates=rates.tolist(), calibration=receipt, halves=halves, pilot=digest(h),
                  selected=selected, designs=records, channels=[])
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        errors = refresh(i, j, rates*drift)
        fit = spatial_fit(cal.cal, errors)
        samples = prefixes(p, [plan[1] for plan, *_ in plans], i, j)
        row = dict(errors=errors.tolist())
        for arm, (plan, const, shift, v), sample in zip(ARMS, plans, samples, strict=True):
            row[arm] = evaluate(bank, p, cal, fit, loc, plan, sample,
                                const, shift, bank.exact(v), rates*drift)
        result["channels"].append(row)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(8), default=range(8))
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
    bank = prepare(name, args.dest)
    record = bank.b["record"]
    if name == "water":
        assert record["audit"] == old.baseline.framework.load_record(
            DATA/"h2o_split_endpoint_results.json.gz")["system"]["audit"]
    matrices = designs(bank)
    loc = [location_hits(s.clifford.gates, m, bank.n)
           for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    info = dict(system=name, commit=sha, n=bank.n, words=len(bank.words), settings=len(loc),
                readers=int(bank.sizes.sum()), constraints=[a.shape[0] for a in matrices],
                circuit=bank.b["provider"].circuit_identity, root=bank.root,
                ground=record["exact_ground"], hf=record["hf_index"])
    print(info, flush=True)
    for k in args.families:
        i = 8*(1+SYSTEMS.index(name))+k
        path = args.dest/f"{name}_{k}.json"
        if path.exists():
            prior = json.loads(path.read_bytes())
            assert prior["info"] == info and prior["family"] == i
            continue
        start = time.monotonic()
        try:
            result = family(bank, matrices, loc, i)
        except ArithmeticError as exc:
            result = dict(failure=str(exc))
        save(path, dict(family=i, info=info, **result))
        print(i, round(time.monotonic()-start, 2), result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
