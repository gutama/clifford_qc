"""Resume the fixed H2O screen in a fresh working directory, one family per shard."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from benchmarks.h2o_contrast_trials import trial
from benchmarks.h2o_pooled_design import DATA, PROTOCOL, ROOT, retained, save, setup


CELLS = {2: (1000000,), 3: (1000000, 4000000, 16000000), 4: (4000000, 4000000)}


def sources():
    paths = ["benchmarks/h2o_pooled_design.py", "benchmarks/h2o_contrast_trials.py",
             "benchmarks/run_h2o_pooled_contrast.py", "benchmarks/run_h2o_split_endpoint.py",
             "benchmarks/run_h2o_direction_pilot.py", "benchmarks/noisy_readout_product.py",
             "benchmarks/run_sampled_ratio.py", "docs/restart/H2O_POOLED_CONTRAST_PROTOCOL.md",
             "docs/restart/h2o_split_endpoint_results.json.gz",
             "docs/restart/h2o_split_endpoint_pilot_histograms.json.gz"]
    if subprocess.check_output(["git", "status", "--porcelain", "--", "clifford_qc", *paths], cwd=ROOT):
        raise ValueError("commit scientific sources before execution")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}
    hashes["package"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD:clifford_qc"], cwd=ROOT, text=True).strip()
    hashes["protocol"] = PROTOCOL
    return hashes


def cases():
    for phase, cells in CELLS.items():
        for cell, budget in enumerate(cells):
            for replica in range(32 if phase == 2 else 8):
                yield phase, cell, replica, budget


def run(dest, phases):
    if any(os.environ.get(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("set all three numerical thread counts to one")
    if dest.resolve() == DATA.resolve():
        raise ValueError("use a separate replay directory")
    hashes = sources()
    bank, dest = setup(dest)
    if 1 in phases:
        retained(bank, dest)
    channel = -1
    for phase, cell, replica, budget in cases():
        if phase not in phases:
            continue
        file = dest / f"p{phase}_{cell}_{replica:02}.json"
        if file.exists():
            prev = json.loads(file.read_bytes())
            assert prev["source"] == hashes
            assert (prev["phase"], prev["cell"], prev["replica"]) == (phase, cell, replica)
            continue
        if phase == 4 and channel != cell:
            bank.device(cell)
            channel = cell
        start = time.monotonic()
        try:
            result = trial(bank, phase, cell, replica, budget)
        except ArithmeticError as exc:
            result = dict(phase=phase, cell=cell, replica=replica, budget=budget, failure=str(exc))
        save(file, {**result, "source": hashes})
        print(file.name, round(time.monotonic()-start, 2), result.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--phases", type=int, choices=list(range(1, 5)), nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()
    run(args.dest, args.phases)
