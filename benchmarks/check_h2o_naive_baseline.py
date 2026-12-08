"""Audit of the stretched-H2O naive-baseline screen.

Rebuilds the exact seven-direction bank independently from the frozen record
(the packets' determinant vectors and a dense Pauli Hamiltonian, without the
package's multivector algebra), recomputes every frozen candidate's exact
quotient and selected-span root, and checks the source binding, seeds, plan
and observation identities, shot ledgers, the uniform naive counts, interval
centring, the quotient rule and status of every endpoint, coverage, the
summary and the declared decision. It does not rebuild word functionals or
resample histograms; replay the source commit for that.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks import run_h2o_naive_baseline as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source

SOURCE = "f1e66af82b6ad09693e08ac74335ef720c162c06"
RESULT = ROOT/"docs/restart/h2o_naive_baseline_results.json.gz"


def decode(a):
    a = np.asarray(a, float)
    return a[..., 0]+1j*a[..., 1]


def pauli_operator(n, terms):
    """Dense operator of signed Pauli words; qubit 0 is the leading bit.

    Letters per qubit j are ``(code >> 2j) & 3`` with 1 = X, 2 = Y, 3 = Z.
    """
    dim = 1 << n
    index = np.arange(dim)
    out = np.zeros((dim, dim), complex)
    for code, coefficient in terms:
        x = z = 0
        ys = 0
        for q in range(n):
            letter = (code >> (2*q)) & 3
            bit = 1 << (n-1-q)
            if letter in (1, 2):
                x |= bit
            if letter in (2, 3):
                z |= bit
            ys += letter == 2
        parity = np.array([bin(i & z).count("1") & 1 for i in range(dim)])
        out[index ^ x, index] += coefficient*(1j**ys)*(1-2*parity)
    return out


def exact_bank(d):
    """S, H, bank root and sector ground from the frozen record alone."""
    record = json.loads((ROOT/d["system"]["source"]).read_text())["systems"][d["system"]["id"]]
    n = int(record["n_qubits"])
    H = pauli_operator(n, [(int(c), complex(re, im)) for c, re, im in record["hamiltonian_terms"]])
    assert np.allclose(H, H.conj().T, atol=1e-12)
    occupied = set(record["reference_occupied"])
    hf = int("".join("1" if q in occupied else "0" for q in range(n)), 2)
    columns = [np.eye(1 << n)[hf].astype(complex)]
    for packet in record["packets"]:
        v = np.zeros(1 << n, complex)
        for mask, coefficient in zip(packet["masks"], packet["real_coefficients"], strict=True):
            v[int(mask)] += coefficient
        columns.append(v)
    V = np.column_stack(columns)
    S, Hm = V.conj().T@V, V.conj().T@H@V
    root = campaign.span_root(S, Hm, np.eye(V.shape[1]))
    assert record["spin_ordering"] == "interleaved"
    keep = []
    for i in range(1 << n):
        bits = format(i, f"0{n}b")
        alpha, beta = bits[0::2].count("1"), bits[1::2].count("1")
        if alpha+beta == int(record["n_electrons"]) and alpha-beta == round(2*float(record["sz"])):
            keep.append(i)
    ground = float(np.linalg.eigvalsh(H[np.ix_(keep, keep)])[0])
    return S, Hm, root, ground, hf


def endpoint(ev, shift, d):
    """The declared quotient rule from the recorded estimates."""
    r, s = ev["means"]
    (ra, rb), (sa, sb) = ev["intervals"]
    cov = np.asarray(ev["shot_covariance"])
    floor, z = d["denominator_floor"], d["z"]
    raw = shift+r/s if s != 0 else None
    if s-z*math.sqrt(max(0., cov[1, 1])) > floor or sa > floor:
        bounded = sa > floor
        corners = [shift+x/y for x in (ra, rb) for y in (sa, sb)] if bounded else []
        g = np.array([1/s, -r/s**2])
        return {"status": "resolved" if bounded else "point_only", "estimate": raw,
                "interval": [min(corners), max(corners)] if bounded else None,
                "shot_variance": max(0., float(g@cov@g))}
    return {"status": "denominator_unresolved", "estimate": None, "interval": None, "shot_variance": None}


def check_evaluation(ev, counts, seed, prior_shots):
    assert ev["seed"] == seed and ev["shots"] == sum(counts) and ev["prior_shots"] == prior_shots
    assert ev["scope"] == "observed_setting_targets"
    means, radii = np.asarray(ev["means"]), np.asarray(ev["shot_radii"])
    assert means.shape == radii.shape == (2,) and np.all(radii > 0)
    assert np.allclose(np.asarray(ev["intervals"]), np.column_stack((means-radii, means+radii)),
                       rtol=0, atol=1e-9*max(1., float(np.max(np.abs(means)))))
    cov = np.asarray(ev["shot_covariance"])
    assert cov.shape == (2, 2) and np.allclose(cov, cov.T) and np.all(np.linalg.eigvalsh(cov) >= -1e-15)


def check_endpoint(recorded, ev, shift, d):
    expected = endpoint(ev, shift, d)
    assert recorded["status"] == expected["status"]
    for key in ("estimate", "interval", "shot_variance"):
        assert numeric_equal(expected[key], recorded[key]), key
    assert math.isclose(recorded["shift"], shift, rel_tol=0, abs_tol=1e-12)


def check(path=RESULT, verbose=True):
    result = campaign.framework.load_record(path)
    d = campaign.declaration()
    assert result["schema"] == campaign.SCHEMA and result["declaration"] == d
    assert result["source"]["commit"] == SOURCE and result["source"]["environment"] == d["environment"]
    verify_source(result["source"])
    assert hashlib.sha256((ROOT/campaign.DECL).read_bytes()).hexdigest() == result["source"]["sha256"][campaign.DECL]
    system = result["system"]
    S, H, root, ground, hf = exact_bank(d)
    assert system["hf_index"] == hf and system["directions"] == S.shape[0] == 7
    assert np.allclose(decode(system["exact_overlap"]), S, rtol=0, atol=1e-10)
    assert np.allclose(decode(system["exact_hamiltonian"]), H, rtol=0, atol=1e-8)
    assert abs(root-d["system"]["exact_bank_root"]) < 1e-9
    assert abs(system["exact_bank_root"]-root) < 1e-7 and abs(system["exact_ground"]-ground) < 1e-8
    providers = system["providers"]
    for meta in providers.values():
        assert meta["sampling_defect"] <= 1e-9 and meta["words"] == 16811
        assert meta["split_capacity"]["active_words"] > meta["split_capacity"]["max_split_words"]
    current, naive = providers["current"]["settings"], providers["naive"]["settings"]
    budget = d["budget_per_arm"]
    pilot_shots = int(budget*d["pilot_fraction"])//current*current
    endpoint_budget = budget-pilot_shots
    quotient, remainder = divmod(endpoint_budget, naive)
    uniform = [quotient+(i < remainder) for i in range(naive)]
    rows = result["rows"]
    assert [r["replica"] for r in rows] == list(range(d["replicas"]))
    pilots, observations = set(), set()
    for row in rows:
        streams = {name: campaign.seed(d, row["replica"], stream) for name, stream in d["streams"].items()}
        assert row["streams"] == streams and len(set(streams.values())) == len(streams)
        pilot = row["pilot"]
        assert pilot["seed"] == streams["pilot"] and pilot["shots"] == pilot_shots
        assert pilot["observation_identity"] not in pilots
        pilots.add(pilot["observation_identity"])
        labels = [c["label"] for c in row["candidates"]]
        assert len(labels) == len(set(labels))
        for c in row["candidates"]:
            coefficients, frame = decode(c["coefficients"]), decode(c["frame"])
            assert frame.shape == (7, c["rank"]) and np.linalg.matrix_rank(frame) == c["rank"]
            if c["label"] == "raw":
                assert pilot["rank"] == c["rank"], f"replica {row['replica']}: raw pilot rank"
            q = campaign.quotient(S, H, coefficients)
            assert math.isclose(c["exact_fixed_quotient"], q, rel_tol=0, abs_tol=1e-9)
            assert c["exact_fixed_quotient"] >= root-1e-9
            assert math.isclose(c["exact_selected_root"], campaign.span_root(S, H, frame), rel_tol=0, abs_tol=1e-9)
            assert c["exact_selected_root"] <= c["exact_fixed_quotient"]+1e-9
        assert row["selected"] == ("raw" if "raw" in labels else None)
        chosen = next((c for c in row["candidates"] if c["label"] == row["selected"]), None)
        cov_arm, naive_arm = row["arms"]["covariance_endpoint"], row["arms"]["naive_qwc_uniform"]
        if chosen is None:
            assert row["status"] == "direction_unavailable" and cov_arm["endpoint"] is None
            assert naive_arm["endpoint"] is None and naive_arm["total_shots"] == pilot_shots
            assert row["actual_shots"] == pilot_shots
            continue
        plan, ev = cov_arm["plan"], cov_arm["evaluation"]
        assert plan["allocation"] == "protected" and plan["prior_seeds"] == [pilot["seed"]]
        assert plan["prior_observations"] == [pilot["observation_identity"]] and plan["prior_shots"] == pilot_shots
        assert plan["delta"] == d["delta"] and plan["confidence_bound"] == "hoeffding"
        assert sum(plan["counts"]) == endpoint_budget and min(plan["counts"]) >= d["minimum_shots"]
        assert len(plan["counts"]) <= current and ev["plan_identity"] == plan["identity"]
        check_evaluation(ev, plan["counts"], streams["covariance_endpoint"], pilot_shots)
        check_endpoint(cov_arm["endpoint"], ev, chosen["shift"], d)
        assert row["status"] == cov_arm["endpoint"]["status"] and cov_arm["total_shots"] == budget
        assert cov_arm["endpoint"]["direction_identity"] == chosen["identity"]
        assert naive_arm["counts"] == uniform and naive_arm["circuit_identity"] == providers["naive"]["circuit_identity"]
        check_evaluation(naive_arm["evaluation"], uniform, streams["naive_endpoint"], 0)
        check_endpoint(naive_arm["endpoint"], naive_arm["evaluation"], chosen["shift"], d)
        assert naive_arm["shots"] == endpoint_budget and naive_arm["total_shots"] == budget
        for e in (ev, naive_arm["evaluation"]):
            assert e["observation_identity"] not in observations | pilots
            observations.add(e["observation_identity"])
        assert row["actual_shots"] == pilot_shots+2*endpoint_budget
    assert result["actual_shots"] == sum(r["actual_shots"] for r in rows)
    summary = campaign.summarize(rows, system, d)
    assert numeric_equal(summary, result["summary"])
    # Independent recount of the two counts that drive the declared rule.
    tol, need = d["tolerance_mHa"], d["decision"]["families_required"]
    selected = [next((1000*(c["exact_fixed_quotient"]-root) for c in r["candidates"]
                      if c["label"] == r["selected"]), None) for r in rows]
    within = sum(x is not None and x <= tol for x in selected)
    assert within == summary["selection"]["within_tolerance"]
    endpoint_counts = {}
    for arm in d["arms"]:
        count = 0
        for r, target in zip(rows, selected, strict=True):
            e = r["arms"][arm]["endpoint"]
            if target is not None and e and e["estimate"] is not None:
                q = root+target/1000
                count += abs(1000*(e["estimate"]-q)) <= tol
        endpoint_counts[arm] = count
        assert count == summary["arms"][arm]["endpoint_within_tolerance"]
    decision = summary["decision"]
    assert decision["selection_adequate"] == (within >= need)
    assert decision["endpoint_adequate"] == (max(endpoint_counts.values()) >= need)
    if verbose:
        report(summary)
    return summary


def report(s):
    sel, head = s["selection"], s["rescue_headroom"]
    print(f"Families {s['families']}; exact bank root {s['exact_bank_root']:.9f} Ha, "
          f"exact ground {s['exact_ground']:.9f} Ha")
    print(f"Selection: {sel['within_tolerance']}/{s['families']} raw directions within 1.6 mHa; "
          f"median {sel['median_mHa']:.3f} mHa, p90 {sel['p90_mHa']:.3f} mHa, max {sel['max_mHa']:.3f} mHa")
    print(f"Pilot point estimate: median |error| {s['pilot_point']['median_abs_mHa']:.2f} mHa, "
          f"{s['pilot_point']['below_exact_ground']} below the exact ground energy")
    print(f"Rescue headroom (assessment only): joint available {head['joint_available']}, "
          f"best frozen candidate within 1.6 mHa in {head['best_candidate_within_tolerance']}")
    print("| Arm | Resolved | Point only | Unresolved | Median endpoint error (mHa) | p90 | Within 1.6 | "
          "Median bank error | Covered/bounded | Median width (mHa) | Median SE (mHa) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, a in s["arms"].items():
        st = a["statuses"]
        fmt = (lambda x: "—" if x is None else f"{x:.3f}")
        print(f"| {arm} | {st['resolved']} | {st['point_only']} | {st['denominator_unresolved']} | "
              f"{fmt(a['endpoint_median_abs_mHa'])} | {fmt(a['endpoint_p90_abs_mHa'])} | "
              f"{a['endpoint_within_tolerance']} | {fmt(a['bank_median_abs_mHa'])} | "
              f"{a['covered']}/{a['bounded']} | {fmt(a['median_width_mHa'])} | {fmt(a['median_se_mHa'])} |")
    p = s["paired"]
    print(f"Paired: covariance better in {p['covariance_better']}/{p['pairs']}, naive better in "
          f"{p['naive_better']}; sign test p = {p['sign_test_p']}; median SE ratio naive/covariance "
          f"{p['median_se_ratio_naive_over_covariance']}; median width ratio {p['median_width_ratio_naive_over_covariance']}")
    print(f"Decision: {s['decision']['outcome']} -> {s['decision']['next']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", type=Path, default=RESULT)
    args = ap.parse_args()
    check(args.result)
    print("OK: H2O naive-baseline record audited")


if __name__ == "__main__":
    main()
