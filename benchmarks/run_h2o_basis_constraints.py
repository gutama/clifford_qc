"""Registered matched comparison on the eight frozen endpoint-variance families."""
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

from benchmarks.h2o_basis_constraints import PROBE, Product, build, evaluate, seed
from benchmarks.h2o_endpoint_variance import BUDGET, channels, pilot, seed as parent_seed
from benchmarks.h2o_gate_transfer import DRIFT, paired
from benchmarks.h2o_pooled_design import DATA, digest, draw, old, save, setup
from benchmarks.h2o_sector_split import restrictions
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.run_h2o_gate_transfer import calibrate

PROTOCOL = "9152354477c6f8f2e8a0318abb8cb6208a5ff9b0"
PARENT = DATA / "h2o_endpoint_variance_results.json.gz"


def family(bank, loc, product, p_local, a, parent):
    i = parent["family"]
    rates = np.array(parent["rates"])
    probs = channels(bank, rates)
    cal, early, receipt = calibrate(bank, BUDGET, {k: parent_seed(i, k+1) for k in range(5)})
    assert receipt == parent["calibration"]
    h, halves = pilot(bank, probs[0], cal, i)
    assert halves == parent["halves"] and digest(h) == parent["pilot"]
    v = np.array(parent["direction"]) @ np.array([1., 1j])
    shift = parent["shift"]
    target, const = bank.target(v, shift)
    c = np.array(parent["trace"][0]["counts"])
    _, graph, g_record = build(bank, a, h, cal, early, loc, target, const, c)
    pre = draw(p_local, np.full(len(p_local), PROBE), seed(i, 0))
    word, sector, p_record = build(product, a, pre, cal, early, product.locations, target, const)
    row = dict(graph=g_record, product=p_record, probe=digest(pre), channels=[])
    for j, (p, drift) in enumerate(zip(probs, DRIFT, strict=True), 1):
        fit = spatial_fit(cal.cal, np.array(parent["channels"][j-1]["errors"]))
        h = draw(p, graph[1], seed(i, 10*j))
        args = const, shift, parent["exact"], rates*drift
        obs = evaluate(bank, p, cal, fit, loc, graph, h, *args)
        block = dict(graph_sector=obs)
        draws = paired(p_local, [word[1], sector[1]], [seed(i, 10*j+k) for k in (1, 2, 3)])
        for arm, plan, obs_h in zip(("product_word", "product_sector"), (word, sector), draws, strict=True):
            block[arm] = evaluate(product, p_local, cal, fit, product.locations, plan, obs_h, *args)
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
    if (sha != args.registered_commit or git("rev-parse", "HEAD^") != PROTOCOL
            or git("status", "--porcelain", "--", "benchmarks", "clifford_qc", "docs/restart")):
        ap.error("use the clean registered producer")
    if not __debug__ or any(os.environ.get(k+"_NUM_THREADS") != "1" for k in ("MKL", "OPENBLAS", "OMP")):
        ap.error("use assertions and a single numerical thread")
    bank, dest = setup(args.dest)
    assert bank.b["record"]["audit"] == old.baseline.framework.load_record(
        DATA / "h2o_split_endpoint_results.json.gz")["system"]["audit"]
    parents = old.baseline.framework.load_record(PARENT)["rows"]
    loc = [location_hits(s.clifford.gates, m) for s, m in zip(bank.b["settings"], bank.masks, strict=True)]
    product = Product(bank.words)
    p_local = product.probabilities(bank.b["record"]["hf_index"])
    a = restrictions(bank.words)
    assert a.shape == (4832, 16811) and len(p_local) == 4131
    for i in args.families:
        path = dest/f"family_{i}.json"
        if path.exists():
            prior = json.loads(path.read_bytes())
            assert prior["commit"] == sha and prior["family"] == i
            continue
        start = time.monotonic()
        try:
            result = family(bank, loc, product, p_local, a, parents[i])
        except ArithmeticError as exc:
            result = dict(failure=str(exc))
        save(path, dict(family=i, commit=sha, **result))
        print(i, round(time.monotonic()-start, 2), result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    main()
