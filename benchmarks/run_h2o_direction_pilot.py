"""Preregistered matched-shot comparison of three stretched-H2O pilot allocations."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_h2o_naive_baseline as baseline
from benchmarks.ci_gates import dependencies
from clifford_qc.measurement.calibrated_readout import plan_readout_measurement, readout_moments
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.measurement.ratio import uniform_setting_plan
from clifford_qc.subspace.linalg import solve_projected
from clifford_qc.subspace.pencil import _HermitianLayout, hermitian_parameters

DECL = "docs/restart/h2o_direction_pilot_declaration.json"
SCHEMA = "clifford_qc.h2o_direction_pilot.results.v1"
SYSTEM = {}


def declaration():
    return json.loads((ROOT / DECL).read_text())


def source_identity(d, registered):
    git = baseline.git
    if git("rev-parse", "HEAD") != registered:
        raise ValueError("execute at the published declaration commit")
    files = dependencies(ROOT, [["benchmarks/run_h2o_direction_pilot.py"]])
    files |= {DECL, d["system"]["source"], *baseline.framework.CONFIG_FILES}
    paths = sorted(str(path) for path in files if not str(path).startswith("clifford_qc/"))
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *paths):
        raise ValueError("execute only on committed unchanged scientific sources")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": 1}
    thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    if env != d["environment"] or any(os.getenv(key) != "1" for key in thread_variables):
        raise ValueError(f"numerical environment mismatch: {env}")
    return {"commit": registered, "package_tree": git("rev-parse", "HEAD:clifford_qc"),
            "environment": env,
            "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}


def build(d):
    system = baseline.build(d)
    provider = system["providers"]["current"]
    settings = provider.plan.settings
    if len(settings) != d["system"]["settings"]:
        raise ValueError("the frozen measurement settings changed")
    words = sorted(word.code for word in provider.session.words)
    index = {word: k for k, word in enumerate(words)}
    entries = provider.session.entry_functionals()
    row, col, value = [], [], []
    for k, entry in enumerate(entries):
        for word, coefficient in entry.coefficients.items():
            row.append(k)
            col.append(index[word])
            value.append(coefficient)
    system.update(provider=provider, settings=settings, words=words,
                  constants=np.array([entry.constant for entry in entries]),
                  transform=csr_matrix((value, (row, col)), shape=(len(entries), len(words))),
                  layout=_HermitianLayout(len(provider.session.indices)))
    return system


def solve(entries, labels, options):
    layout = _HermitianLayout(len(labels))
    m = layout.size**2
    try:
        return solve_projected(layout.matrix(entries[:m]), layout.matrix(entries[m:]),
                               labels, **options)
    except (ValueError, np.linalg.LinAlgError, ArithmeticError):
        return None


def transition_features(layout, left, right):
    """Complex coefficients of left* M right in real Hermitian coordinates."""
    upper = left[layout.rows].conj() * right[layout.cols]
    lower = left[layout.cols].conj() * right[layout.rows]
    return np.where(layout.diagonal, upper,
                    np.where(layout.imaginary, 1j * (upper - lower), upper + lower))


def allocation_targets(point, layout, arm, gap_floor):
    ground = point.ritz_vector()
    energy = point.ground_energy
    if arm == "endpoint":
        phi = layout.features(ground)
        return np.array([np.r_[-energy * phi, phi], np.r_[phi, np.zeros_like(phi)]]), [1., .1]

    targets, weights = [], []
    for i in range(1, point.effective_rank):
        feature = transition_features(layout, point.ritz_vector(i), ground)
        residual = np.r_[-energy * feature, feature]
        weight = 1. / np.sqrt(max(point.energies[i] - energy, gap_floor))
        targets.extend((residual.real, residual.imag))
        weights.extend((weight, weight))
    return np.asarray(targets), weights


def second_stage_counts(d, system, arm, point, moments, uniform):
    if arm == "uniform":
        return uniform, None
    if point is None or (arm == "direction" and point.effective_rank < 2):
        return uniform, "first-stage Ritz targets unavailable"
    a = d["allocation"]
    coordinates, weights = allocation_targets(point, system["layout"], arm, a["gap_floor_Ha"])
    coefficients = coordinates @ system["transform"]
    constants = coordinates @ system["constants"]
    targets = [WordFunctional({word: float(v) for word, v in zip(system["words"], row, strict=True)
                               if v != 0}, float(constant))
               for row, constant in zip(coefficients, constants, strict=True)]
    needed = set().union(*(target.coefficients for target in targets))
    if not needed:
        return uniform, "deterministic Ritz targets"
    settings = system["settings"]
    inactive = sum(needed.isdisjoint(setting.assigned_word_codes) for setting in settings)
    plan = plan_readout_measurement(
        moments, targets, d["shots_per_stage"] - inactive * a["minimum"],
        split=False, allocation="protected", minimum=a["minimum"],
        range_fraction=a["range_fraction"], target_weights=weights,
    )
    counts = {setting.key: count for setting, count in zip(plan.settings, plan.counts, strict=True)}
    return tuple(counts.get(setting.key, a["minimum"]) for setting in settings), None


def measured_entries(system, observations):
    means = np.fromiter((observations.batch.mean(w) for w in system["words"]),
                        dtype=float, count=len(system["words"]))
    return system["constants"] + system["transform"] @ means


def assess(point, S, H, root):
    if point is None:
        return None
    direction = point.ritz_vector()
    return {"rank": point.effective_rank, "sampled_root": point.ground_energy,
            "coefficients": baseline.encode(direction),
            "error_mHa": 1000 * (baseline.quotient(S, H, direction) - root)}


def run_family(task):
    d, replica = task
    system = SYSTEM
    provider, settings = system["provider"], system["settings"]
    S, H = system["S"], system["H"]
    root, labels = system["record"]["exact_bank_root"], system["record"]["labels"]
    seeds = {name: baseline.seed(d, replica, stream) for name, stream in d["streams"].items()}
    uniform = uniform_setting_plan(settings, d["shots_per_stage"])
    first = provider.reference.sample(settings, uniform, seed=seeds["shared"])
    first_entries = measured_entries(system, first)
    point = solve(first_entries, labels, d["solver"])
    moments = readout_moments(settings, first, include_overlaps=False)
    arms = {}
    for arm in d["arms"]:
        counts, fallback = second_stage_counts(d, system, arm, point, moments, uniform)
        if sum(counts) != d["shots_per_stage"] or min(counts) < d["allocation"]["minimum"]:
            raise ValueError(f"{arm}: unbalanced second-stage budget")
        second = provider.reference.sample(settings, counts, seed=seeds[arm])
        entries = measured_entries(system, second)
        combined = solve((first_entries + entries) / 2., labels, d["solver"])
        arms[arm] = {"counts": counts, "observation": second.identity, "entries": entries.tolist(),
                     "fallback": fallback, "combined": assess(combined, S, H, root)}
    second_uniform = solve(np.array(arms["uniform"]["entries"]), labels, d["solver"])
    return {"replica": replica, "seeds": seeds, "shared_observation": first.identity,
            "shared_entries": first_entries.tolist(), "shared": assess(point, S, H, root),
            "uniform_second": assess(second_uniform, S, H, root), "arms": arms}


def error(point):
    return None if point is None else point["error_mHa"]


def comparison(baseline_errors, candidate_errors):
    changes = [a-b for a, b in zip(baseline_errors, candidate_errors, strict=True)
               if a is not None and b is not None]
    available_a = [float("inf") if x is None else x for x in baseline_errors]
    available_b = [float("inf") if x is None else x for x in candidate_errors]
    wins = sum(b < a for a, b in zip(available_a, available_b, strict=True))
    losses = sum(b > a for a, b in zip(available_a, available_b, strict=True))
    return {"paired_available": len(changes), "median_gain_mHa": baseline.median(changes),
            "wins": wins, "losses": losses, "ties": len(baseline_errors)-wins-losses,
            "sign_test_p": baseline.sign_test(wins, losses)}


def summarize(rows, d):
    errors = {arm: [error(row["arms"][arm]["combined"]) for row in rows] for arm in d["arms"]}
    arms = {}
    for arm, values in errors.items():
        observed = [x for x in values if x is not None]
        ranks = [row["arms"][arm]["combined"]["rank"] for row in rows
                 if row["arms"][arm]["combined"] is not None]
        arms[arm] = {"available": len(observed), "median_mHa": baseline.median(observed),
                     "p90_mHa": baseline.quantile(observed, .9),
                     "within_1p6": sum(x <= d["tolerance_mHa"] for x in observed),
                     "ranks": {str(rank): ranks.count(rank) for rank in sorted(set(ranks))},
                     "fallbacks": sum(row["arms"][arm]["fallback"] is not None for row in rows)}
    gains, material, oracle = [], 0, []
    for row, pooled in zip(rows, errors["uniform"], strict=True):
        halves = [x for x in (error(row["shared"]), error(row["uniform_second"])) if x is not None]
        portfolio = halves + ([pooled] if pooled is not None else [])
        if portfolio:
            oracle.append(min(portfolio))
        if pooled is None:
            material += bool(halves)
        else:
            gain = pooled - min(portfolio)
            gains.append(gain)
            material += gain >= d["contrast"]["material_gain_mHa"]
    return {"families": len(rows), "arms": arms,
            "primary": comparison(errors["uniform"], errors["direction"]),
            "endpoint_vs_uniform": comparison(errors["uniform"], errors["endpoint"]),
            "direction_vs_endpoint": comparison(errors["endpoint"], errors["direction"]),
            "half_pilot_oracle": {"median_mHa": baseline.median(oracle),
                                 "median_gain_mHa": baseline.median(gains),
                                 "material_families": material,
                                 "qualifies": material >= d["contrast"]["families_required"]},
            "shots_per_arm": 2 * d["shots_per_stage"],
            "distinct_shots": len(rows) * (1 + len(arms)) * d["shots_per_stage"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--registered-commit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--preflight", action="store_true",
                        help="check one reduced-budget off-seed family before evaluation")
    args = parser.parse_args()
    d = declaration()
    if not args.execute:
        print(json.dumps({"families": d["replicas"], "arms": list(d["arms"]),
                          "shots_per_arm": 2*d["shots_per_stage"], "execute": False}))
        return
    if not args.registered_commit or args.output is None or args.jobs < 1:
        parser.error("--execute requires --registered-commit, --output and a positive --jobs")
    if args.output.exists():
        parser.error("record already exists")
    source = source_identity(d, args.registered_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    SYSTEM.update(build(d))
    if args.preflight:
        check = {**d, "seed_root": 8127301, "shots_per_stage": 64 * len(SYSTEM["settings"])}
        run_family((check, 0))
        print("Reduced-budget off-seed preflight passed", flush=True)
    tasks = [(d, replica) for replica in range(d["replicas"])]
    rows = []
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(run_family, tasks):
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)} families", flush=True)
    rows.sort(key=lambda row: row["replica"])
    system = SYSTEM["record"]
    # Retain only the independent real coordinates of the exact pencil.
    system["exact_entries"] = np.r_[hermitian_parameters(SYSTEM["S"]),
                                    hermitian_parameters(SYSTEM["H"])].tolist()
    del system["exact_overlap"], system["exact_hamiltonian"]
    summary = summarize(rows, d)
    baseline.framework.write_record(args.output, {"schema": SCHEMA, "source": source,
        "system": system, "declaration": d, "rows": rows, "summary": summary})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
