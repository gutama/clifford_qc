"""Execute the registered allocation comparison at the frozen producer commit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.h2o_endpoint_variance import (
    ARMS, BUDGET, ENDPOINT, channels, delta, design, pattern, pilot, prefixes, refresh, seed,
)
from benchmarks.h2o_gate_scores import exposures, rescale
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import DATA, N, digest, estimate, old, save, setup
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_gate_transfer import calibrate, observe

PROTOCOL = "6f4e033e3d2407dceb8af69626469df6e8519982"


def family(bank, hits, locations, i):
    rates = pattern(i)
    probs = channels(bank, rates)
    cal, early, receipt = calibrate(bank, BUDGET, {k: seed(i, k+1) for k in range(5)})
    h, halves = pilot(bank, probs[0], cal, i)
    plans, row, const, v = design(bank, cal, early, hits, h)
    row.update(family=i, rates=rates.tolist(), calibration=receipt, halves=halves,
               exact=bank.exact(v), channels=[])
    counts = [c for _, c in plans]
    assert all(c.sum() == ENDPOINT and c.min() >= 2 for c in counts)
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        errors = refresh(i, j, rates*drift)
        fit = spatial_fit(cal.cal, errors)
        draws = prefixes(p, counts, i, j)
        block = dict(errors=errors.tolist())
        for arm, (w, c), draw in zip(ARMS, plans, draws, strict=True):
            assert np.array_equal(draw.sum(1), c)
            obs = observe(bank, cal, fit, locations, w, draw, p, const, row["shift"])
            tables = bank.score_tables(rescale(w, locations, fit.log_inverse), cal.scores)
            mu, cov = estimate(p, tables, const, population=True)
            per_setting = delta(mu, cov)
            assert np.isclose(per_setting @ (1/c), obs["population"]["delta_var"],
                              rtol=1e-10, atol=1e-15)
            block[arm] = dict(hist=digest(draw), per_setting=per_setting.tolist(), **obs)
        row["channels"].append(block)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--families", type=int, nargs="+", choices=range(8), default=range(8))
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "HEAD")
    if (args.registered_commit != sha or git("rev-parse", "HEAD^") != PROTOCOL
            or git("status", "--porcelain", "--", "clifford_qc", "benchmarks", "docs/restart")):
        ap.error("use the clean registered producer revision")
    if not __debug__ or any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("OMP", "MKL", "OPENBLAS")):
        ap.error("use assertions and one numerical thread")
    bank, dest = setup(args.dest)
    prior = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    assert prior["system"]["audit"] == bank.b["record"]["audit"]
    hits, locations = [], []
    for setting, m in zip(bank.b["settings"], bank.masks, strict=True):
        gates = setting.clifford.gates
        a, b = exposures(N, gates, m), location_hits(gates, m)
        assert np.array_equal(a, np.column_stack((b[:, :N].sum(1), b[:, N:].sum(1))))
        hits.append(a)
        locations.append(b)
    for i in args.families:
        path = dest / f"family_{i}.json"
        if path.exists():
            prev = json.loads(path.read_bytes())
            assert prev["commit"] == sha and prev["family"] == i
            continue
        start = time.monotonic()
        try:
            row = family(bank, hits, locations, i)
        except ArithmeticError as exc:
            row = dict(family=i, failure=str(exc))
        save(path, {**row, "commit": sha})
        print(i, round(time.monotonic()-start, 2), row.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
