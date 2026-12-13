"""Replay #215 designs and independently evaluate four gate calibration schedules."""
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

from benchmarks.h2o_gate_scores import exposures, fit_decay
from benchmarks.h2o_gate_transfer import DRIFT, channels, pilots
from benchmarks.h2o_pooled_design import DATA, N, digest, old, save, setup
from benchmarks.h2o_spatial_refresh import (
    ARMS, EDGES, allocations, calibrations, location_hits, nested, omit, spatial_fit, true_logs,
)
from benchmarks.run_h2o_gate_transfer import STREAMS, calibrate, design, observe

PROTOCOL = "8a8aaa9bd336e7cb33be0c200d7da7f4f98872ed"
PARENT = DATA / "h2o_gate_transfer_results.json.gz"


def replay(bank, probs, hits, prior):
    seeds = dict(zip(STREAMS, prior["seeds"], strict=True))
    budget = prior["budget"]
    cal, fit, receipt = calibrate(bank, budget, seeds)
    assert receipt == prior["calibration"]
    pooled, halves, _ = pilots(bank, probs, cal, fit, hits, budget, seeds)
    assert halves == prior["halves"]
    saved = prior["endpoint"]
    plan, _, counts, weights, const = design(bank, cal, fit, hits, pooled[0], 1., budget)
    for key in ("pilot", "shift", "direction", "counts"):
        assert plan[key] == saved[key], key
    assert plan["solver"]["weights_sha256"] == saved["solver"]["weights_sha256"]
    return cal, fit, allocations(counts), weights, const


def diagnostics(bank, p, cal, fit, hits, weights, const, shift, drift):
    """Population-only ablations using the same signed readers as the fixed design."""
    g = np.repeat(np.arange(len(bank.idx)), bank.sizes)
    m = np.concatenate(bank.masks)
    signed = np.vstack(weights)*np.concatenate(bank.sign)[:, None]
    exposure = np.vstack(hits)

    def quotient(values, logs):
        r, d = const + (values * np.exp(exposure @ logs)) @ signed
        if d <= .05:
            raise ArithmeticError("diagnostic denominator failed")
        return float(shift+r/d)

    fitted = cal.means(p)[g, m]
    ideal = (p @ cal.oracle)[g, m]
    truth = true_logs(drift)
    return dict(omitted=[quotient(fitted, omit(fit.log_inverse, j)) for j in range(len(EDGES))],
                all_sites=quotient(fitted, fit.log_inverse),
                true_gate=quotient(fitted, truth), oracle=quotient(ideal, truth))


def run(bank, probs, hits, locations, prior):
    i = prior["family"]
    cal, single, counts, weights, const = replay(bank, probs[0], hits, prior)
    early = calibrations(i, 0, 1., prior["calibration"]["gate_errors"])
    spatial = spatial_fit(cal.cal, early)
    ref = prior["endpoint"]
    row = dict(early=early.tolist(), pilot=ref["pilot"], weights=ref["solver"]["weights_sha256"],
               counts=[c.tolist() for c in counts], channels=[])
    for epoch, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        late = calibrations(i, epoch, drift)
        local = spatial_fit(cal.cal, late)
        schedules = [(single, hits), (fit_decay(cal.cal, late[[0, N]]), hits),
                     (spatial, locations), (local, locations)]
        block = dict(late=late.tolist())
        for name, (fit, exposure), h in zip(reversed(ARMS), reversed(schedules),
                                            nested(p, counts, i, epoch), strict=True):
            obs = observe(bank, cal, fit, exposure, weights, h, p, const, ref["shift"])
            block[name] = dict(hist=digest(h), **obs)
        block["diagnostics"] = diagnostics(bank, p, cal, local, locations, weights,
                                           const, ref["shift"], drift)
        row["channels"].append(block)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--registered-commit", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "HEAD")
    if (args.registered_commit != sha or git("rev-parse", "HEAD^") != PROTOCOL
            or git("status", "--porcelain", "--", "benchmarks", "clifford_qc", str(PARENT),
                   "docs/restart/H2O_SPATIAL_REFRESH_PROTOCOL.md")):
        ap.error("use the clean registered revision")
    if any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("OMP", "MKL", "OPENBLAS")):
        ap.error("use one numerical thread")
    bank, dest = setup(args.dest)
    prior = old.baseline.framework.load_record(DATA / "h2o_split_endpoint_results.json.gz")
    assert prior["system"]["audit"] == bank.b["record"]["audit"]
    probs = channels(bank)
    hits, locations = [], []
    for setting, m in zip(bank.b["settings"], bank.masks, strict=True):
        gates = setting.clifford.gates
        a, b = exposures(N, gates, m), location_hits(gates, m)
        assert np.array_equal(a, np.column_stack((b[:, :N].sum(1), b[:, N:].sum(1))))
        hits.append(a)
        locations.append(b)
    parents = [p for p in old.baseline.framework.load_record(PARENT)["rows"]
               if p["budget"] == 16000000]
    assert [p["family"] for p in parents] == list(range(8))
    for parent in parents:
        i = parent["family"]
        path = dest / f"family_{i}.json"
        if path.exists():
            prev = json.loads(path.read_bytes())
            assert prev["commit"] == sha and prev["family"] == i
            continue
        start = time.monotonic()
        try:
            row = run(bank, probs, hits, locations, parent)
        except ArithmeticError as exc:
            row = dict(failure=str(exc))
        save(path, {**row, "family": i, "commit": sha})
        print(i, round(time.monotonic()-start, 2), row.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
