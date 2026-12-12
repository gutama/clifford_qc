"""Exploratory: how the two-stage combination rule changes the H2O direction pilot.

Not preregistered. Re-draws every family of the declared H2O direction-pilot
campaign from its recorded seeds, checks that each stage's entry vector and
each second-stage allocation match the record exactly, and then rebuilds each
arm's pilot pencil two further ways on the same draws:

* ``shot_weighted``: each word pooled over both stages, total +1 counts over
  total shots;
* ``stage2_only``: the second stage alone.

Each rebuilt pencil gets the same raw lowest-Ritz solve, and its direction is
scored by its exact quotient. The declared equal-weight result is recomputed
for comparison. Fresh seeds and a preregistration are needed before any of
these numbers supports a claim.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_h2o_direction_pilot as pilot
from clifford_qc.measurement.calibrated_readout import readout_moments
from clifford_qc.measurement.ratio import uniform_setting_plan

RECORD = ROOT/"docs/restart/h2o_direction_pilot_results.json.gz"
RULES = ("equal", "shot_weighted", "stage2_only")
STATE = {}


def pooled(system, batches):
    words = system["words"]
    shots = np.array([sum(b.shots.get(w, 0) for b in batches) for w in words], float)
    plus = np.array([sum(b.plus_counts.get(w, 0) for b in batches) for w in words], float)
    return system["constants"]+system["transform"]@((2*plus-shots)/shots)


def family(replica):
    system, record, d = pilot.SYSTEM, STATE["record"], STATE["declaration"]
    provider, settings = system["provider"], system["settings"]
    S, H = system["S"], system["H"]
    root, labels = system["record"]["exact_bank_root"], system["record"]["labels"]
    row = record["rows"][replica]
    seeds = {name: pilot.baseline.seed(d, replica, s) for name, s in d["streams"].items()}
    assert seeds == row["seeds"]
    uniform = uniform_setting_plan(settings, d["shots_per_stage"])
    first = provider.reference.sample(settings, uniform, seed=seeds["shared"])
    first_entries = pilot.measured_entries(system, first)
    assert np.array_equal(first_entries, np.asarray(row["shared_entries"])), "stage one differs from the record"
    point = pilot.solve(first_entries, labels, d["solver"])
    moments = readout_moments(settings, first, include_overlaps=False)
    out = {"replica": replica}
    for arm in d["arms"]:
        counts, _ = pilot.second_stage_counts(d, system, arm, point, moments, uniform)
        assert list(counts) == row["arms"][arm]["counts"], f"{arm}: allocation differs from the record"
        second = provider.reference.sample(settings, counts, seed=seeds[arm])
        entries = pilot.measured_entries(system, second)
        assert np.array_equal(entries, np.asarray(row["arms"][arm]["entries"])), f"{arm}: stage two differs"
        pencils = {"equal": (first_entries+entries)/2., "shot_weighted": pooled(system, (first.batch, second.batch)),
                   "stage2_only": entries}
        out[arm] = {}
        for rule, pencil in pencils.items():
            point_ = pilot.solve(pencil, labels, d["solver"])
            out[arm][rule] = None if point_ is None else \
                1000*(pilot.baseline.quotient(S, H, point_.ritz_vector())-root)
        recorded = row["arms"][arm]["combined"]["error_mHa"]
        assert math.isclose(out[arm]["equal"], recorded, rel_tol=0, abs_tol=1e-6)
    return out


def summarize(rows, arms):
    def sign(w, l):
        n, k = w+l, min(w, l)
        return min(1., 2*sum(math.comb(n, i) for i in range(k+1))/2**n) if n else None
    uniform = np.array([r["uniform"]["equal"] for r in rows])
    table = []
    for arm in arms:
        for rule in RULES:
            x = np.array([r[arm][rule] for r in rows], float)
            wins, losses = int(np.sum(x < uniform)), int(np.sum(x > uniform))
            table.append({"arm": arm, "rule": rule, "median_mHa": float(np.median(x)),
                          "p90_mHa": float(np.quantile(x, .9)), "within_1p6": int(np.sum(x <= 1.6)),
                          "wins_vs_pooled_uniform": wins, "losses": losses, "sign_test_p": sign(wins, losses)})
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    STATE["declaration"] = pilot.declaration()
    STATE["record"] = pilot.baseline.framework.load_record(RECORD)
    assert STATE["record"]["declaration"] == STATE["declaration"]
    pilot.SYSTEM.update(pilot.build(STATE["declaration"]))
    with mp.get_context("fork").Pool(args.jobs) as pool:
        rows = sorted(pool.map(family, range(STATE["declaration"]["replicas"])), key=lambda r: r["replica"])
    result = {"schema": "clifford_qc.h2o_direction_pilot_pooling.exploratory.v1",
              "preregistered": False, "record": str(RECORD.relative_to(ROOT)),
              "summary": summarize(rows, STATE["declaration"]["arms"]), "rows": rows}
    for line in result["summary"]:
        print(json.dumps(line))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
