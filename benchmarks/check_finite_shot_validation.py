"""Audit validation receipts and produce a compact source-bound result index.

Raw compressed histograms remain outside the tracked reference archive.
This gate checks structural/cost/seed/value consistency, not strict numerical
replay of the optimization on every histogram.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks import run_finite_shot_framework as prd
from benchmarks import run_finite_shot_validation as validation


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_source(source):
    commit = source["commit"]
    def run(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    assert run("rev-parse", f"{commit}:clifford_qc").decode().strip() == source["package_tree"]
    for path, expected in source["sha256"].items():
        assert sha(run("show", f"{commit}:{path}")) == expected, path


def check_prd_arms(row, policy):
    """Recompute the per-arm evidence in either raw or compact receipt form."""
    assert set(a["estimator"] for a in row["arms"]) == set(prd.ARMS) and len(row["arms"]) == 5
    exact, span = row["exact_ground_energy"], row["exact_span_energy"]
    assert np.isfinite(exact) and np.isfinite(span)
    for arm in row["arms"]:
        assert arm["status"] in {"ok", "failed"}
        if arm["status"] != "ok":
            assert arm["energy"] is None and arm["bootstrap"] is None
            continue
        energy = arm["energy"]
        assert np.isfinite(energy)
        assert abs(arm["ground_error_mHa"]-1000*abs(energy-exact)) < 1e-8
        assert abs(arm["span_error_mHa"]-1000*abs(energy-span)) < 1e-8
        assert arm["below_ground"] == (energy < exact-1e-9)
        if arm["bootstrap"] is not None:
            b = arm["bootstrap"]
            assert len(b["draws"]) == policy["bootstrap_draws"]
            assert np.all(np.isfinite(b["draws"]))
            for level in (.68, .95):
                lo, hi = b["intervals"][str(level)]
                assert np.allclose([lo, hi], np.quantile(b["draws"], [(1-level)/2,(1+level)/2]),
                                   rtol=0, atol=1e-10)
                assert b["span_coverage"][str(level)] == (lo <= span <= hi)


def check_prd(folder, *, allow_partial=False):
    manifest = prd.prd.suite.load_manifest(prd.prd.DEFAULT_CONFIG)
    expected = {t["task_id"]: t for t in prd.prd.build_tasks(manifest)}
    rows, receipts, groups = [], {}, defaultdict(list)
    policy = prd.policy()
    source = None
    for path in sorted(folder.glob("*.json.gz")):
        row = prd.load_record(path)
        tid = row["task"]["task_id"]
        assert tid in expected and tid not in receipts
        assert row["task"] == expected[tid] and row["policy"] == policy
        assert row["source"]["commit"] == validation.declaration()["scientific_main"]
        if source is None:
            source = row["source"]
            verify_source(source)
        assert row["source"] == source
        spec = manifest["finite_shot_tier"]["frozen_bases"][row["task"]["system"]]
        assert row["basis_sha256"] == spec["expected_basis_sha256"]
        assert abs(row["exact_span_energy"]-spec["expected_exact_packet_energy"]) < 1e-7
        assert row["physical_shots"] == row["task"]["shot_budget"]
        assert row["pooling"] == "assigned"
        seen = set()
        for setting in row["groups"]:
            counts = setting["hist"]
            assert all(len(k) == len(setting["support"]) and set(k) <= {"0", "1"}
                       for k in counts)
            assert all(type(n) is int and n > 0 for n in counts.values())
            assert sum(counts.values()) == setting["shots"]
            assert not seen.intersection(setting["word_codes"])
            seen.update(setting["word_codes"])
        assert sum(g["shots"] for g in row["groups"]) == row["physical_shots"]
        assert row["circuits"] == len(row["groups"])
        check_prd_arms(row, policy)
        post, part = row["posterior"], row["partitioned"]
        if "accepted" in post:
            assert post["accepted"]+sum(post["rejections"].values()) == post["draws"]
            assert post["additional_shots"] == 0
        if "blocks" in part:
            assert part["failed_blocks"] == sum(b["error"] is not None for b in part["blocks"])
            assert part["additional_shots"] == 0
        groups[(row["task"]["system"], row["task"]["shot_budget"])].append(
            {k:row[k] for k in ("partitioned", "posterior", "exact_ground_energy", "exact_span_energy")})
        receipts[tid] = {"file": path.name, "sha256": sha(path.read_bytes()),
                         "bytes": path.stat().st_size}
        rows.append({k: row[k] for k in ("task", "exact_ground_energy", "exact_span_energy",
                    "exact_kappa_s", "physical_shots", "circuits", "basis_sha256",
                    "arms", "posterior", "partitioned")})
    complete = set(receipts) == set(expected)
    assert complete or allow_partial, f"PRD incomplete: {len(receipts)}/{len(expected)}"
    comparators = []
    for (system, budget), rs in sorted(groups.items()):
        partition = [r for r in rs if r["partitioned"]["status"] == "completed"]
        posterior = [r for r in rs if r["posterior"]["status"] == "completed"]
        partition_errors = [1000*abs(r["partitioned"]["energy"]-r["exact_ground_energy"]) for r in partition]
        posterior_errors = [1000*abs(r["posterior"]["posterior_interval"]["median"]-r["exact_ground_energy"])
                            for r in posterior]
        comparators.append({"system": system, "budget": budget, "cells": len(rs),
                            "partition_valid": len(partition), "posterior_valid": len(posterior),
                            "partition_median_ground_error_mHa": float(np.median(partition_errors)) if partition else None,
                            "posterior_median_ground_error_mHa": float(np.median(posterior_errors)) if posterior else None,
                            "posterior_span_interval_inclusions": sum(
                                r["posterior"]["posterior_interval"]["lower"] <= r["exact_span_energy"]
                                <= r["posterior"]["posterior_interval"]["upper"] for r in posterior),
                            "posterior_total_accepted": sum(r["posterior"].get("accepted",0) for r in rs)})
    return {"complete": complete, "expected": len(expected), "completed": len(rows),
            "source": source, "policy": policy, "receipts": receipts, "rows": rows,
            "summary": prd.summarize(rows), "comparators": comparators}


def check_acquisition(folder, *, allow_partial=False):
    header = prd.load_record(folder/"header.json.gz")
    source, d, systems = header["source"], header["declaration"], header["systems"]
    assert d == validation.declaration()
    verify_source(source)
    assert len(systems) == len(d["cases"])
    expected = {(ci, ri, arm) for ci, c in enumerate(d["cases"])
                for ri in range(c["replicas"]) for arm in c["arms"]}
    rows, receipts, pilots = [], {}, {}
    for path in sorted(folder.glob("[0-9]-*.json.gz")):
        row = prd.load_record(path)
        ci, ri, arm = row["case"], row["replica"], row["arm"]
        key = (ci, ri, arm)
        assert key in expected and key not in receipts and row["source"] == source
        assert row["measurement_seed"] == validation.seed(d, ci, ri, 0)
        assert row["bootstrap_seed"] == validation.seed(d, ci, ri, 1)
        confirmed = [r for r in row["requests"] if r["status"] == "confirmed"]
        assert sum(r["requested_shots"] for r in confirmed) == row["shots"]
        assert [r["observation_identity"] for r in confirmed] == row["observation_ids"]
        w = systems[ci]["settings"]
        assert all(len(r["counts"]) == w and sum(r["counts"]) == r["requested_shots"] for r in row["requests"])
        assert row["circuits"] == sum(sum(x > 0 for x in r["counts"]) for r in confirmed)
        if confirmed:
            pilot = confirmed[0]
            assert len(set(pilot["counts"])) == 1
            assert pilot["counts"][0] == d["cases"][ci]["cumulative_shots_per_setting"][0]
            assert pilots.setdefault((ci,ri),pilot["observation_identity"]) == pilot["observation_identity"]
        assert row["shots"] <= w*d["cases"][ci]["cumulative_shots_per_setting"][-1]
        assert row["status"] in {"failed","schedule_exhausted","target_met"}
        if row["status"] == "target_met":
            terminal = row["looks"][-1]
            assert terminal["rank_guard"]["passed"] and terminal["std_error"] <= d["target_std_error_Ha"]
            assert terminal["bootstrap_completed"] == d["cases"][ci]["bootstrap"]
            assert terminal["confidence_width_passed"]
        if row["interval"] is not None:
            assert row["interval"]["evidence"] == "heuristic"
            assert row["interval"]["estimate"] == row["estimate"]
        for look in row["looks"]:
            cs = look.get("confidence_sequence", {})
            if cs.get("interval") is not None:
                assert cs["status"] == "bounded" and cs["overlap_lower_bound"] > 0
                assert cs["interval"]["lower"] <= cs["interval"]["estimate"] <= cs["interval"]["upper"]
        receipts[key] = {"file": path.name, "sha256": sha(path.read_bytes()),
                         "bytes": path.stat().st_size}
        rows.append({k:v for k,v in row.items() if k != "source"})
    complete = set(receipts) == expected
    assert complete or allow_partial, f"acquisition incomplete: {len(rows)}/{len(expected)}"
    summary = validation.summarize(rows,systems,d)
    return {"complete": complete, "expected": len(expected), "completed": len(rows),
            "source": source, "declaration": d, "systems": systems,
            "receipts": list(receipts.values()), "summary": summary,
            "stress_pairs": stress_pairs(rows, systems, d), "rows": rows}


def stress_pairs(rows, systems, d):
    """Descriptive matched-seed error/cost comparisons, no superiority test."""
    by_key = {(r["case"],r["replica"],r["arm"]):r for r in rows}
    results = []
    for ci, case in enumerate(d["cases"]):
        if case["kind"] != "stress":
            continue
        truth = systems[ci]["exact_span_root"]
        for other in ("targeted_cv", "guarded_cv"):
            pairs = [(by_key[(ci, ri, other)], by_key[(ci, ri, "uniform_cv")])
                     for ri in range(case["replicas"])
                     if (ci, ri, other) in by_key and (ci, ri, "uniform_cv") in by_key]
            valid = [(a,b) for a,b in pairs if a["estimate"] is not None and b["estimate"] is not None]
            aerr = [1000*abs(a["estimate"]-truth) for a,_ in valid]
            berr = [1000*abs(b["estimate"]-truth) for _,b in valid]
            results.append({"case":case["name"],"arm":other,"baseline":"uniform_cv",
                            "paired_attempts":len(pairs),"finite_pairs":len(valid),
                            "paired_arm_median_abs_error_mHa":float(np.median(aerr)) if valid else None,
                            "paired_baseline_median_abs_error_mHa":float(np.median(berr)) if valid else None,
                            "paired_arm_p90_error_mHa":float(np.quantile(aerr,.90)) if valid else None,
                            "paired_baseline_p90_error_mHa":float(np.quantile(berr,.90)) if valid else None,
                            "arm_lower_error_count":sum(a<b for a,b in zip(aerr,berr)),
                            "arm_lower_cost_count":sum(a["shots"]<b["shots"] for a,b in pairs),
                            "equal_cost_count":sum(a["shots"]==b["shots"] for a,b in pairs)})
    return results


def numeric_equal(left, right):
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            numeric_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list):
        return isinstance(right, list) and len(left) == len(right) and all(
            numeric_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return isinstance(right, (float, int)) and bool(np.isclose(left, right, rtol=1e-9, atol=1e-10))
    return left == right


def check_posthoc_arms(row, system, policies):
    """Derive span errors, rather than accepting cached post-hoc errors."""
    assert len(row["arms"]) == len(policies)
    assert {arm["policy"] for arm in row["arms"]} == set(policies)
    truth = system["exact_span_root"]
    assert np.isfinite(truth)
    for arm in row["arms"]:
        if arm["failure"] is not None:
            assert arm["energy"] is None and arm["rank"] is None and arm["span_error_mHa"] is None
            continue
        assert np.isfinite(arm["energy"])
        assert type(arm["rank"]) is int and 0 < arm["rank"] <= system["rank"]
        assert abs(arm["span_error_mHa"]-1000*abs(arm["energy"]-truth)) < 1e-8


def check_index(path, posthoc=None):
    """CI: rederive compact statistics and census, without external raw receipts."""
    index = prd.load_record(path)
    assert index["schema"] == "clifford_qc.finite_shot_validation_index.v1"
    campaign, acquisition = index["prd"], index["acquisition"]
    d = validation.declaration()
    for section in (campaign, acquisition):
        assert section["complete"] and section["completed"] == section["expected"] == len(section["rows"])
        verify_source(section["source"])
    assert campaign["source"]["commit"] == d["scientific_main"]
    assert campaign["policy"] == prd.policy() and acquisition["declaration"] == d
    manifest = prd.prd.suite.load_manifest(prd.prd.DEFAULT_CONFIG)
    expected = {t["task_id"]:t for t in prd.prd.build_tasks(manifest)}
    seen = {row["task"]["task_id"]:row for row in campaign["rows"]}
    assert len(seen) == campaign["expected"] == 180 and seen.keys() == expected.keys()
    assert all(row["task"] == expected[tid] and row["physical_shots"] == row["task"]["shot_budget"]
               for tid, row in seen.items())
    assert seen.keys() == campaign["receipts"].keys()
    for row in campaign["rows"]:
        spec = manifest["finite_shot_tier"]["frozen_bases"][row["task"]["system"]]
        assert row["basis_sha256"] == spec["expected_basis_sha256"]
        assert abs(row["exact_span_energy"]-spec["expected_exact_packet_energy"]) < 1e-7
        check_prd_arms(row, campaign["policy"])
    assert numeric_equal(prd.summarize(campaign["rows"]), campaign["summary"])
    expected = {(ci, ri, arm) for ci, c in enumerate(d["cases"])
                for ri in range(c["replicas"]) for arm in c["arms"]}
    seen = {(r["case"],r["replica"],r["arm"]) for r in acquisition["rows"]}
    assert len(seen) == acquisition["expected"] == len(expected) and seen == expected
    assert len(acquisition["receipts"]) == len(seen)
    for r in acquisition["rows"]:
        assert r["measurement_seed"] == validation.seed(d,r["case"],r["replica"],0)
        assert r["bootstrap_seed"] == validation.seed(d,r["case"],r["replica"],1)
        assert sum(x["requested_shots"] for x in r["requests"] if x["status"] == "confirmed") == r["shots"]
        if r["status"] == "target_met":
            look = r["looks"][-1]
            assert look["rank_guard"]["passed"] and look["confidence_width_passed"]
            assert look["std_error"] <= d["target_std_error_Ha"]
    assert numeric_equal(validation.summarize(acquisition["rows"], acquisition["systems"], d),
                         acquisition["summary"])
    assert numeric_equal(stress_pairs(acquisition["rows"], acquisition["systems"], d),
                         acquisition["stress_pairs"])
    if posthoc is not None:
        from benchmarks import reanalyze_finite_shot_stress as diagnostic

        r = prd.load_record(posthoc)
        assert r["source"] == acquisition["source"]
        assert r["producer_sha256"] == sha(Path(diagnostic.__file__).read_bytes())
        assert r["policies"] == diagnostic.POLICIES
        originals = {x["file"]:x["sha256"] for x in acquisition["receipts"]}
        seen = {(x["case"],x["replica"],x["allocation_arm"]) for x in r["rows"]}
        assert len(seen) == len(r["rows"]) == 96
        for x in r["rows"]:
            assert x["case"] in (2,3) and x["additional_physical_shots"] == 0
            assert x["receipt_sha256"] == originals[
                f'{x["case"]}-{x["replica"]:03d}-{x["allocation_arm"]}.json.gz']
            check_posthoc_arms(x, acquisition["systems"][x["case"]], diagnostic.POLICIES)
        assert numeric_equal(diagnostic.summary(r["rows"]), r["summary"])
    print("finite-shot index: 180 PRD cells and 608 acquisition attempts; compact census/statistics verified")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, help="verify compact committed index without raw archive")
    p.add_argument("--posthoc", type=Path, help="verify separate same-data diagnostic with --index")
    p.add_argument("--prd", type=Path)
    p.add_argument("--acquisition", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args(argv)
    if a.index is not None:
        if any(x is not None for x in (a.prd, a.acquisition, a.output)) or a.allow_partial:
            p.error("--index is a separate complete-index verification mode")
        check_index(a.index, a.posthoc)
        return
    if a.posthoc is not None:
        p.error("--posthoc requires --index")
    if any(x is None for x in (a.prd,a.acquisition,a.output)):
        p.error("raw audit requires --prd, --acquisition and --output")
    result = {"schema": "clifford_qc.finite_shot_validation_index.v1",
              "prd": check_prd(a.prd, allow_partial=a.allow_partial),
              "acquisition": check_acquisition(a.acquisition, allow_partial=a.allow_partial)}
    prd.write_record(a.output, result)
    print(json.dumps({k: {x:v for x,v in r.items() if x in
                          ("complete","expected","completed","summary","comparators")}
                      for k,r in result.items() if k != "schema"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
