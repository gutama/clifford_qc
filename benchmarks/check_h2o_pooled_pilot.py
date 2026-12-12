"""Audit of the stretched-H2O pooled two-stage pilot record.

Rebuilds the exact bank independently from the frozen record and checks the
recorded word-to-entry transform against exact Hartree-Fock word means. From
the recorded per-word tallies it rebuilds every pilot pencil (the shared
first stage, each second stage and both combination rules), re-solves each,
and checks the frozen direction, its scaling and its exact selection error.
It also checks seeds, budgets, uniform counts, endpoint plan ledgers,
interval centring, the quotient rule, coverage, the summary and the declared
decision. Second-stage allocations and endpoint histograms are not
recomputed; replay the registered commit for those.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_h2o_pooled_pilot as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from benchmarks.check_h2o_naive_baseline import check_endpoint, check_evaluation, decode, exact_bank
from clifford_qc.subspace.pencil import _HermitianLayout, hermitian_parameters

SOURCE = "4321f48dca1f0e2ac3c8b3de02aa0013790e09ba"
RESULT = ROOT/"docs/restart/h2o_pooled_pilot_results.json.gz"


def hf_word_means(words, n, hf):
    """Exact <HF|w|HF>: zero unless w is diagonal, else the Z-parity of the occupations."""
    bits = [(hf >> (n-1-q)) & 1 for q in range(n)]
    out = np.zeros(len(words))
    for k, code in enumerate(words):
        letters = [(code >> (2*q)) & 3 for q in range(n)]
        if all(x in (0, 3) for x in letters):
            out[k] = (-1)**sum(b for x, b in zip(letters, bits, strict=True) if x == 3)
    return out


def check_direction(recorded, entries, labels, d, S, H, root, layout):
    point = campaign.pilot.solve(entries, labels, d["solver"])
    if point is None:
        assert recorded is None
        return None
    assert recorded is not None and recorded["rank"] == point.effective_rank
    assert math.isclose(recorded["sampled_root"], point.ground_energy, rel_tol=0, abs_tol=1e-9)
    m = layout.size**2
    expected = point.ritz_vector()
    expected = expected/np.sqrt(float((expected.conj()@layout.matrix(entries[:m])@expected).real))
    vector = decode(recorded["coefficients"])
    pivot = int(np.argmax(np.abs(expected)))
    phase = vector[pivot]/expected[pivot]
    assert math.isclose(abs(phase), 1., rel_tol=0, abs_tol=1e-8)
    assert np.allclose(vector, phase*expected, rtol=0, atol=1e-8)
    q = float((vector.conj()@H@vector).real/(vector.conj()@S@vector).real)
    assert q >= root-1e-9
    assert math.isclose(recorded["selection_error_mHa"], 1000*(q-root), rel_tol=0, abs_tol=1e-6)
    return vector, q


def check(path=RESULT, verbose=True):
    record = campaign.baseline.framework.load_record(path)
    raw = (ROOT / campaign.DECL).read_bytes()
    d = json.loads(raw)
    assert record["schema"] == campaign.SCHEMA and record["declaration"] == d
    source = record["source"]
    assert source["commit"] == SOURCE and source["environment"] == d["environment"]
    # verify_source checks the recorded digest against Git. Bind the bytes
    # used for this audit to that same digest, even for a replay file.
    assert hashlib.sha256(raw).hexdigest() == source["sha256"].get(campaign.DECL), (
        "declaration differs from registered source")
    verify_source(source)
    S, H, root, ground, hf = exact_bank(d)
    system = record["system"]
    assert system["hf_index"] == hf and system["directions"] == len(S) == 7
    exact_entries = np.r_[hermitian_parameters(S), hermitian_parameters(H)]
    assert np.allclose(system["exact_entries"], exact_entries, rtol=0, atol=1e-8)
    assert abs(system["exact_bank_root"]-root) < 1e-7 and abs(system["exact_ground"]-ground) < 1e-8
    audit = system["audit"]
    words = audit["words"]
    t = audit["transform"]
    T = csr_matrix((t["values"], (t["rows"], t["cols"])), shape=tuple(t["shape"]))
    constants = np.asarray(audit["constants"])
    assert T.shape == (len(exact_entries), len(words)) and len(set(words)) == len(words) == 16811
    exact_from_words = constants+T@hf_word_means(words, system["n_qubits"], hf)
    assert np.allclose(exact_from_words, exact_entries, rtol=0, atol=1e-8)
    assert all(type(i) is int for i in audit["assigned_setting"])
    assigned = np.asarray(audit["assigned_setting"])
    n_settings = d["system"]["settings"]
    assert assigned.shape == (len(words),) and assigned.min() >= 0 and assigned.max() < n_settings
    layout = _HermitianLayout(len(S))
    labels = system["labels"]
    stage, endpoint_shots = d["shots_per_stage"], d["endpoint_shots"]
    minimum = d["allocation"]["minimum"]
    quotient, remainder = divmod(stage, n_settings)
    uniform = [quotient+(i < remainder) for i in range(n_settings)]

    def entries(plus, counts):
        assert all(type(x) is int for x in plus), "non-integer pilot tally"
        shots = np.asarray(counts)[assigned]
        plus = np.asarray(plus)
        assert plus.shape == shots.shape and np.all((plus >= 0) & (plus <= shots))
        return plus, shots

    rows = record["rows"]
    assert [r["replica"] for r in rows] == list(range(d["replicas"]))
    observations, seen_seeds = set(), set()

    def register_observation(identity):
        assert isinstance(identity, str) and identity and identity not in observations, (
            "invalid or reused observation")
        observations.add(identity)

    for row in rows:
        seeds = {name: campaign.baseline.seed(d, row["replica"], s) for name, s in d["streams"].items()}
        assert row["seeds"] == seeds and len(set(seeds.values())) == len(seeds)
        assert seen_seeds.isdisjoint(seeds.values()), "reused seed across families"
        seen_seeds.update(seeds.values())
        assert set(row["arms"]) == set(d["arms"])
        register_observation(row["stage1"]["observation"])
        plus1, shots1 = entries(row["stage1"]["plus"], uniform)
        e1 = constants+T@((2.*plus1-shots1)/shots1)
        check_direction(row["stage1"]["direction"], e1, labels, d, S, H, root, layout)
        tallies = {}
        for allocation, stage2 in row["stage2"].items():
            counts = stage2["counts"]
            assert all(type(x) is int for x in counts), "non-integer stage-two count"
            assert len(counts) == n_settings and sum(counts) == stage and min(counts) >= minimum
            if allocation == "uniform" or stage2["fallback"] is not None:
                assert counts == uniform
            tallies[allocation] = entries(stage2["plus"], counts)
            register_observation(stage2["observation"])
        assert set(tallies) == set(d["second_stage"])
        p2, s2 = tallies["uniform"]
        check_direction(row["stage2"]["uniform"]["direction"], constants+T@((2.*p2-s2)/s2),
                        labels, d, S, H, root, layout)
        spent = (1+len(tallies))*stage
        for arm, spec in d["arms"].items():
            p2, s2 = tallies[spec["allocation"]]
            plus, shots = (plus1+p2, shots1+s2) if spec["combination"] == "shot_weighted" else (p2, s2)
            a = row["arms"][arm]
            found = check_direction(a["direction"], constants+T@((2.*plus-shots)/shots),
                                    labels, d, S, H, root, layout)
            if found is None:
                assert a["plan"] is None and a["evaluation"] is None
                assert a["endpoint"] is None and a["total_shots"] == 2*stage
                continue
            _, q = found
            plan, ev = a["plan"], a["evaluation"]
            assert plan["allocation"] == "protected" and plan["prior_seeds"] == [seeds["stage1"]]
            assert plan["prior_observations"] == [row["stage1"]["observation"]] and plan["prior_shots"] == stage
            assert plan["delta"] == d["delta"] and plan["confidence_bound"] == "hoeffding"
            assert all(type(x) is int for x in plan["counts"]), "non-integer endpoint count"
            assert sum(plan["counts"]) == endpoint_shots and min(plan["counts"]) >= minimum
            assert len(plan["counts"]) <= n_settings and ev["plan_identity"] == plan["identity"]
            check_evaluation(ev, plan["counts"], seeds[f"endpoint_{arm}"], stage)
            check_endpoint(a["endpoint"], ev, a["direction"]["sampled_root"], d)
            assert math.isclose(a["endpoint"]["exact_quotient"], q, rel_tol=0, abs_tol=1e-9)
            assert a["total_shots"] == 2*stage+endpoint_shots == 1_000_000
            register_observation(ev["observation_identity"])
            spent += endpoint_shots
        assert row["physical_shots"] == spent
    summary = campaign.summarize(rows, system, d)
    assert numeric_equal(summary, record["summary"])
    # Independent recount of the two primary sign tests.
    alpha = d["decision"]["alpha"]
    base, primary = d["comparisons"]["primary"]
    passed = {}
    for key in ("selection", "bank_error"):
        def value(r, arm):
            a = r["arms"][arm]
            if key == "selection":
                return math.inf if a["direction"] is None else abs(a["direction"]["selection_error_mHa"])
            e = a["endpoint"]
            return math.inf if not e or e.get("estimate") is None else abs(1000*(e["estimate"]-root))
        wins = sum(value(r, primary) < value(r, base) for r in rows)
        losses = sum(value(r, primary) > value(r, base) for r in rows)
        n, k = wins+losses, min(wins, losses)
        p = min(1., 2*sum(math.comb(n, i) for i in range(k+1))/2**n)
        c = summary["comparisons"]["primary"][key]
        assert (wins, losses) == (c["wins"], c["losses"]) and math.isclose(p, c["sign_test_p"], rel_tol=1e-12)
        passed[key] = wins > losses and p < alpha
    decision = summary["decision"]
    assert decision["selection_passes"] == passed["selection"]
    assert decision["bank_error_passes"] == passed["bank_error"]
    outcome = ("adopt" if all(passed.values()) else
               "endpoint_limited" if passed["selection"] else "not_improved")
    assert decision["outcome"] == outcome and decision["next"] == d["decision"]["next"][outcome]
    if verbose:
        report(summary)
    return summary


def report(s):
    fmt = (lambda x: "—" if x is None else f"{x:.2f}")
    print("| Arm | Median selection (mHa) | p90 | Median absolute endpoint error | Median absolute bank error | p90 bank | "
          "Bank within 1.6 | Below ground | Covered | Median width | Median SE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, a in s["arms"].items():
        print(f"| {arm} | {fmt(a['selection_median_mHa'])} | {fmt(a['selection_p90_mHa'])} | "
              f"{fmt(a['endpoint_median_abs_mHa'])} | {fmt(a['bank_median_abs_mHa'])} | "
              f"{fmt(a['bank_p90_abs_mHa'])} | {a['bank_within_tolerance']} | {a['below_exact_ground']} | "
              f"{a['covered']}/{a['bounded']} | {fmt(a['median_width_mHa'])} | {fmt(a['median_se_mHa'])} |")
    for name, c in s["comparisons"].items():
        print(name, {k: (v["wins"], v["losses"], f"{v['sign_test_p']:.3g}", fmt(v["median_gain_mHa"]))
                     for k, v in c.items()})
    print("scaling", s["scaling_check"])
    print("extrapolation", {k: {kk: (None if vv is None else round(vv)) for kk, vv in v.items()}
                            for k, v in s["extrapolation"].items()})
    print("decision", s["decision"])
    print("physical shots", s["physical_shots"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", type=Path, default=RESULT)
    args = ap.parse_args()
    check(args.result)
    print("OK: H2O pooled-pilot record audited")


if __name__ == "__main__":
    main()
