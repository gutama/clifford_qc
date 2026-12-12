"""Stretched H2O: pooled two-stage Ritz pilot followed by a held-out endpoint.

Preregistered follow-up to the H2O direction pilot. One shared uniform first
stage (249,984 shots on the 1,344 current settings) plans three second
stages of the same size: uniform, endpoint-targeted and direction-targeted.
Four arms freeze a raw lowest-Ritz direction from their pilot pencil:
uniform (both stages pooled), endpoint-targeted with shot-weighted pooling,
direction-targeted with shot-weighted pooling, and direction-targeted from
the second stage alone. Each arm then measures its frozen direction with the
current covariance-aware endpoint on 500,032 fresh shots, so every arm spends
1,000,000 shots. Ideal joint shots from the Hartree-Fock reference; no
readout or gate noise and no calibration. Exact quantities are assessment
only. Per-word +1 tallies of every pilot stage (each word read from its assigned
setting) are retained so pooling and directions can be audited without a
replay.

Default is a dry run; ``--execute`` requires committed, unchanged sources,
the registered commit and the declared numerical environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_h2o_direction_pilot as pilot
from benchmarks import run_h2o_naive_baseline as baseline
from benchmarks.ci_gates import dependencies
from clifford_qc.measurement.calibrated_readout import (
    evaluate_readout_plan, plan_readout_measurement, readout_moments,
)
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.measurement.ratio import uniform_setting_plan

DECL = "docs/restart/h2o_pooled_pilot_declaration.json"
SCHEMA = "clifford_qc.h2o_pooled_pilot.results.v1"
SYSTEM = {}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d, registered):
    git = baseline.git
    if git("rev-parse", "HEAD") != registered:
        raise ValueError("execute at the registered commit")
    files = dependencies(ROOT, [["benchmarks/run_h2o_pooled_pilot.py"]])
    files |= {DECL, d["system"]["source"], *baseline.framework.CONFIG_FILES}
    paths = sorted(str(p) for p in files if not str(p).startswith("clifford_qc/"))
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *paths):
        raise ValueError("execute only committed, unchanged scientific sources")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": 1}
    if env != d["environment"] or any(os.getenv(k) != "1" for k in
                                       ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError(f"numerical environment mismatch: {env}")
    return {"commit": registered, "package_tree": git("rev-parse", "HEAD:clifford_qc"),
            "environment": env,
            "sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}


def build(d):
    system = pilot.build(d)
    index = {w: k for k, w in enumerate(system["words"])}
    assigned = np.full(len(index), -1)
    for s, setting in enumerate(system["settings"]):
        for code in setting.assigned_word_codes:
            if code in index:
                if assigned[index[code]] >= 0:
                    raise AssertionError("a word has two assigned settings")
                assigned[index[code]] = s
    if np.any(assigned < 0):
        raise AssertionError("a word has no assigned setting")
    system["assigned"] = assigned
    T = system["transform"].tocoo()
    system["record"]["audit"] = {
        "words": [int(w) for w in system["words"]],
        "constants": system["constants"].tolist(),
        "transform": {"rows": T.row.tolist(), "cols": T.col.tolist(), "values": T.data.tolist(),
                      "shape": list(T.shape)},
        "assigned_setting": assigned.tolist(),
    }
    return system


def word_shots(system, counts):
    """Each word is read once, from its assigned setting."""
    return np.asarray(counts, int)[system["assigned"]]


def tally(system, observations, counts):
    """Per-word +1 counts aligned with ``system['words']``; checks shot totals."""
    batch = observations.batch
    shots = word_shots(system, counts)
    recorded = np.array([batch.shots.get(w, 0) for w in system["words"]])
    if not np.array_equal(shots, recorded):
        raise AssertionError("per-word shots disagree with the assigned settings")
    return np.array([batch.plus_counts.get(w, 0) for w in system["words"]], int), shots


def entries_from(system, plus, shots):
    return system["constants"]+system["transform"]@((2.*plus-shots)/shots)


def functionals(system, direction, shift):
    """Residual c*(H - a S)c and denominator c*S c as Pauli-word functionals."""
    phi = system["layout"].features(direction)
    out = []
    for coords in (np.r_[-shift*phi, phi], np.r_[phi, np.zeros_like(phi)]):
        row = coords@system["transform"]
        out.append(WordFunctional({w: float(v) for w, v in zip(system["words"], row, strict=True) if v != 0},
                                  float(coords@system["constants"])))
    return tuple(out)


def assess(point, entries, S, H, root):
    """Frozen raw direction, normalized so its pilot denominator is one."""
    if point is None:
        return None, None
    c = point.ritz_vector()
    layout = SYSTEM["layout"]
    m = layout.size**2
    S_hat = layout.matrix(entries[:m])
    c = c/np.sqrt(float((c.conj()@S_hat@c).real))
    return c, {"rank": int(point.effective_rank), "sampled_root": float(point.ground_energy),
               "coefficients": baseline.encode(c),
               "selection_error_mHa": 1000*(baseline.quotient(S, H, c)-root)}


def run_family(task):
    d, replica = task
    system = SYSTEM
    provider, settings = system["provider"], system["settings"]
    S, H = system["S"], system["H"]
    root, labels = system["record"]["exact_bank_root"], system["record"]["labels"]
    seeds = {name: baseline.seed(d, replica, stream) for name, stream in d["streams"].items()}
    stage = d["shots_per_stage"]
    uniform = uniform_setting_plan(settings, stage)
    first = provider.reference.sample(settings, uniform, seed=seeds["stage1"])
    plus1, shots1 = tally(system, first, uniform)
    entries1 = entries_from(system, plus1, shots1)
    point1 = pilot.solve(entries1, labels, d["solver"])
    moments = readout_moments(settings, first, include_overlaps=False)
    row = {"replica": replica, "seeds": seeds,
           "stage1": {"observation": first.identity, "plus": plus1.tolist(),
                      "direction": assess(point1, entries1, S, H, root)[1]},
           "stage2": {}, "arms": {}}
    second = {}
    for allocation in d["second_stage"]:
        counts, fallback = pilot.second_stage_counts(d, system, allocation, point1, moments, uniform)
        counts = tuple(int(x) for x in counts)
        if sum(counts) != stage or min(counts) < d["allocation"]["minimum"]:
            raise ValueError(f"{allocation}: unbalanced second-stage budget")
        obs = provider.reference.sample(settings, counts, seed=seeds[f"stage2_{allocation}"])
        plus2, shots2 = tally(system, obs, counts)
        second[allocation] = (plus2, shots2)
        row["stage2"][allocation] = {"counts": list(counts), "fallback": fallback,
                                     "observation": obs.identity, "plus": plus2.tolist()}
    plus2, shots2 = second["uniform"]
    row["stage2"]["uniform"]["direction"] = assess(
        pilot.solve(entries_from(system, plus2, shots2), labels, d["solver"]),
        entries_from(system, plus2, shots2), S, H, root)[1]
    for arm, spec in d["arms"].items():
        plus2, shots2 = second[spec["allocation"]]
        if spec["combination"] == "shot_weighted":
            entries = entries_from(system, plus1+plus2, shots1+shots2)
        elif spec["combination"] == "stage2_only":
            entries = entries_from(system, plus2, shots2)
        else:
            raise ValueError(spec["combination"])
        direction, scored = assess(pilot.solve(entries, labels, d["solver"]), entries, S, H, root)
        out = {"direction": scored, "plan": None, "evaluation": None, "endpoint": None,
               "total_shots": 2*stage}
        if direction is not None:
            shift = scored["sampled_root"]
            targets = functionals(system, direction, shift)
            plan = plan_readout_measurement(
                moments, targets, d["endpoint_shots"], split=False, allocation="protected",
                minimum=d["allocation"]["minimum"], range_fraction=d["allocation"]["range_fraction"],
                delta=d["delta"], target_weights=d["endpoint_target_weights"])
            obs = provider.reference.sample(plan.settings, plan.counts, seed=seeds[f"endpoint_{arm}"])
            ev = evaluate_readout_plan(plan, obs)
            out.update(plan=baseline.plan_record(plan), evaluation=baseline.eval_record(ev),
                       endpoint=baseline.endpoint_from(ev, shift, d["denominator_floor"], d["z"]),
                       total_shots=2*stage+int(sum(plan.counts)))
            out["endpoint"]["exact_quotient"] = baseline.quotient(S, H, direction)
        row["arms"][arm] = out
    row["physical_shots"] = (1+len(d["second_stage"]))*stage+sum(
        (a["evaluation"] or {}).get("shots", 0) for a in row["arms"].values())
    return row


def _values(rows, arm, root, ground):
    out = []
    for r in rows:
        a = r["arms"][arm]
        e, s = a["endpoint"], a["direction"]
        est = None if not e or e.get("estimate") is None else e["estimate"]
        out.append({"selection": None if s is None else s["selection_error_mHa"],
                    "estimate": est, "status": None if not e else e["status"],
                    "endpoint_error": None if est is None else 1000*(est-e["exact_quotient"]),
                    "bank_error": None if est is None else 1000*(est-root),
                    "below_ground": est is not None and est < ground-1e-9,
                    "interval": None if not e else e.get("interval"),
                    "covered": None if not e or e.get("interval") is None else
                    e["interval"][0] <= e["exact_quotient"] <= e["interval"][1],
                    "se": None if not e or e.get("shot_variance") is None else
                    1000*float(np.sqrt(e["shot_variance"]))})
    return out


def compare(base, candidate, key):
    """Paired decrease in |key|; a missing value loses to an available one."""
    a = [np.inf if x[key] is None else abs(x[key]) for x in base]
    b = [np.inf if x[key] is None else abs(x[key]) for x in candidate]
    gains = [p-q for p, q in zip(a, b, strict=True) if np.isfinite(p) and np.isfinite(q)]
    wins = sum(q < p for p, q in zip(a, b, strict=True))
    losses = sum(q > p for p, q in zip(a, b, strict=True))
    return {"wins": wins, "losses": losses, "ties": len(a)-wins-losses, "paired_available": len(gains),
            "median_gain_mHa": baseline.median(gains), "sign_test_p": baseline.sign_test(wins, losses)}


def summarize(rows, system, d):
    root, ground = system["exact_bank_root"], system["exact_ground"]
    tol = d["tolerance_mHa"]
    values = {arm: _values(rows, arm, root, ground) for arm in d["arms"]}
    arms = {}
    for arm, v in values.items():
        sel = [x["selection"] for x in v if x["selection"] is not None]
        pts = [x for x in v if x["estimate"] is not None]
        bounded = [x for x in pts if x["interval"] is not None]
        arms[arm] = {
            "directions": len(sel), "selection_median_mHa": baseline.median(sel),
            "selection_p90_mHa": baseline.quantile(sel, .9),
            "selection_within_tolerance": sum(x <= tol for x in sel),
            "statuses": {s: sum(x["status"] == s for x in v)
                         for s in ("resolved", "point_only", "denominator_unresolved")},
            "endpoint_median_abs_mHa": baseline.median([abs(x["endpoint_error"]) for x in pts]),
            "endpoint_p90_abs_mHa": baseline.quantile([abs(x["endpoint_error"]) for x in pts], .9),
            "bank_median_abs_mHa": baseline.median([abs(x["bank_error"]) for x in pts]),
            "bank_p90_abs_mHa": baseline.quantile([abs(x["bank_error"]) for x in pts], .9),
            "bank_within_tolerance": sum(abs(x["bank_error"]) <= tol for x in pts),
            "below_exact_ground": sum(x["below_ground"] for x in pts),
            "bounded": len(bounded), "covered": sum(x["covered"] for x in bounded),
            "median_width_mHa": baseline.median([1000*(x["interval"][1]-x["interval"][0]) for x in bounded]),
            "median_se_mHa": baseline.median([x["se"] for x in pts if x["se"] is not None]),
            "total_shots": sorted({r["arms"][arm]["total_shots"] for r in rows})}
    halves = [r[k]["direction"]["selection_error_mHa"] for r in rows
              for k in ("stage1",) if r[k]["direction"] is not None]
    halves2 = [r["stage2"]["uniform"]["direction"]["selection_error_mHa"] for r in rows
               if r["stage2"]["uniform"]["direction"] is not None]
    pilot_shots = 2*d["shots_per_stage"]
    extrapolation = {}
    for arm, a in arms.items():
        sel, end = a["selection_median_mHa"], a["endpoint_median_abs_mHa"]
        extrapolation[arm] = {
            "pilot_shots_for_selection": None if sel is None else pilot_shots*sel/tol,
            "endpoint_shots_for_endpoint": None if end is None else d["endpoint_shots"]*(end/tol)**2}
    comparisons = {name: {key: compare(values[a], values[b], key) for key in ("selection", "bank_error")}
                   for name, (a, b) in d["comparisons"].items()}
    alpha = d["decision"]["alpha"]
    p1 = comparisons["primary"]["selection"]
    p2 = comparisons["primary"]["bank_error"]
    passes = {k: c["wins"] > c["losses"] and c["sign_test_p"] is not None and c["sign_test_p"] < alpha
              for k, c in (("selection", p1), ("bank_error", p2))}
    outcome = ("adopt" if passes["selection"] and passes["bank_error"] else
               "endpoint_limited" if passes["selection"] else "not_improved")
    return {"families": len(rows), "arms": arms, "comparisons": comparisons,
            "scaling_check": {"stage1_only_median_mHa": baseline.median(halves),
                              "stage2_uniform_only_median_mHa": baseline.median(halves2),
                              "pooled_uniform_median_mHa": arms["uniform"]["selection_median_mHa"]},
            "extrapolation": extrapolation,
            "decision": {"selection_passes": passes["selection"], "bank_error_passes": passes["bank_error"],
                         "outcome": outcome, "next": d["decision"]["next"][outcome]},
            "physical_shots": sum(r["physical_shots"] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--registered-commit")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    d = declaration()
    print(json.dumps({"families": d["replicas"], "arms": list(d["arms"]),
                      "shots_per_arm": 2*d["shots_per_stage"]+d["endpoint_shots"],
                      "execute": args.execute}), flush=True)
    if not args.execute:
        return 0
    if not args.registered_commit or args.output is None or args.jobs < 1:
        ap.error("--execute requires --registered-commit, --output and a positive --jobs")
    if args.output.exists():
        ap.error("record already exists")
    source = source_identity(d, args.registered_commit)
    SYSTEM.update(build(d))
    tasks = [(d, r) for r in range(d["replicas"])]
    rows = []
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(run_family, tasks):
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)} families", flush=True)
    rows.sort(key=lambda r: r["replica"])
    system = SYSTEM["record"]
    system["exact_entries"] = np.r_[pilot.hermitian_parameters(SYSTEM["S"]),
                                    pilot.hermitian_parameters(SYSTEM["H"])].tolist()
    del system["exact_overlap"], system["exact_hamiltonian"]
    record = {"schema": SCHEMA, "source": source, "declaration": d, "system": system, "rows": rows,
              "summary": summarize(rows, system, d)}
    json.dumps(record, sort_keys=True, allow_nan=False)  # fail before writing anything partial
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline.framework.write_record(args.output, record)
    print(json.dumps(record["summary"], indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
