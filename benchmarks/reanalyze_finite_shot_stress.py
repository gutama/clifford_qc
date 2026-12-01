"""Post-hoc diagnostic: replay all natural stress receipts, compare overlap floors.

No new physical shots or confirmatory tests. The original acquisition results
remain immutable; the replay regenerates ideal observations by committed seeds
and verifies their identities before solving alternative fixed-data pencils.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks import run_finite_shot_framework as framework
from benchmarks import run_finite_shot_validation as validation

SYSTEMS = {}
POLICIES = {
    "raw": {},
    "modewise_noise_truncate": {"calibrate_overlap": True},
    "modewise_noise_ridge": {"calibrate_overlap": True, "overlap_regularizer": "ridge"},
    "fixed_tau_0_01": {"tau_s": .01},
}


def reanalyze(path):
    row = framework.load_record(path)
    p, meta = SYSTEMS[row["case"]]
    cache = p.session.new_cache()
    observed = []
    for request in row["requests"]:
        if request["status"] != "confirmed":
            continue
        observation = p.reference.sample(p.plan.settings, request["counts"], seed=request["seed"])
        assert observation.identity == request["observation_identity"]
        observed.append(observation.identity)
        cache.add_batch(observation.batch)
    assert observed == row["observation_ids"] and cache.total_shots == row["shots"]
    arms = []
    for key, options in POLICIES.items():
        try:
            point = p.session.solve(cache, **{**validation.declaration()["solver"], **options})
            energy = float(point.ground_energy)
            arms.append({"policy": key, "energy": energy, "rank": point.effective_rank,
                         "span_error_mHa": 1000*abs(energy-meta["exact_span_root"]), "failure": None})
        except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
            arms.append({"policy": key, "energy": None, "rank": None,
                         "span_error_mHa": None, "failure": f"{type(exc).__name__}: {exc}"})
    raw = arms[0]
    if raw["energy"] is not None and "raw_energy" in row["looks"][-1]:
        assert np.isclose(raw["energy"], row["looks"][-1]["raw_energy"], rtol=1e-8, atol=1e-8)
    return {"case": row["case"], "replica": row["replica"], "allocation_arm": row["arm"],
            "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shots": cache.total_shots, "additional_physical_shots": 0,
            "replayed_observations": len(observed), "arms": arms}


def summary(rows):
    result = []
    for ci in sorted({r["case"] for r in rows}):
        for allocation in sorted({r["allocation_arm"] for r in rows if r["case"] == ci}):
            for key in POLICIES:
                arms = [a for r in rows if r["case"] == ci and r["allocation_arm"] == allocation
                        for a in r["arms"] if a["policy"] == key]
                errors = [a["span_error_mHa"] for a in arms if a["failure"] is None]
                result.append({"case": ci, "allocation_arm": allocation, "policy": key,
                               "attempts": len(arms), "successes": len(errors),
                               "full_rank_count": sum(a["rank"] == 3 for a in arms),
                               "median_abs_error_mHa": float(np.median(errors)) if errors else None,
                               "p90_abs_error_mHa": float(np.quantile(errors,.9)) if errors else None,
                               "within_1_6mHa": sum(e <= 1.6 for e in errors)})
    return result


def verify_replay_source(d, recorded):
    """Require unchanged working-tree inputs and the original replay environment.

    The current commit may contain later evidence files, but its package tree,
    acquisition producer dependencies and frozen preparation inputs must agree
    exactly with the acquisition record.
    """
    current = validation.identity(d)
    for key in ("package_tree", "environment", "sha256"):
        if current[key] != recorded[key]:
            raise ValueError(f"replay source differs from acquisition: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    header = framework.load_record(args.receipts/"header.json.gz")
    d = validation.declaration()
    paths = sorted(args.receipts.glob("[23]-*.json.gz"))
    assert len(paths) == 96 and header["declaration"] == d
    verify_replay_source(d, header["source"])
    for ci in (2,3):
        SYSTEMS[ci] = validation.build(d["cases"][ci], d)
        assert SYSTEMS[ci][1] == header["systems"][ci]
    with mp.get_context("fork").Pool(args.jobs) as pool:
        rows = list(pool.imap(reanalyze, paths, chunksize=1))
    result = {"schema": "clifford_qc.finite_shot_stress_posthoc.v1",
              "evidence_scope": "post-hoc same-data raw Ritz sensitivity diagnostic; not coverage or full-span certification",
              "source": header["source"], "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "policies": POLICIES, "rows": rows, "summary": summary(rows)}
    framework.write_record(args.output, result)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
