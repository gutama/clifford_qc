"""Audit of the stretched-H2O scalable covariance-split endpoint record.

Rebuilds the exact stretched-H2O bank independently from the frozen config and
verifies:
- declaration digest and committed result-free source tree;
- companion pilot-histograms SHA-256 binding, schema, integer counts, and
  per-setting shot totals, signed word tallies and observation digests for both stages;
- global seed and observation identity uniqueness;
- exact Hartree-Fock word-to-entry transform parity;
- independent reconstruction of stage1 and shot-weighted pooled pilot pencils,
  frozen Ritz directions, normalization and exact selection errors;
- per-arm endpoint ledgers, solver convergence/conservation diagnostics,
  interval centring, quotient rule, exact coverage, predicted-vs-observed
  variance fields, summary metrics and independent recount of the primary
  paired exact sign test and 25% practical threshold decision.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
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

from benchmarks import run_h2o_split_endpoint as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from benchmarks.check_h2o_naive_baseline import check_endpoint, check_evaluation, exact_bank
from benchmarks.check_h2o_pooled_pilot import check_direction, hf_word_means
from clifford_qc.reference_states import _digest
from clifford_qc.subspace.pencil import _HermitianLayout, hermitian_parameters

SOURCE = "1847821a5fc687ff2ac063342ae08d45f9fd34bf"
RESULT = ROOT / "docs/restart/h2o_split_endpoint_results.json.gz"


@lru_cache(maxsize=1)
def _frozen_readouts(raw_declaration):
    """Compile once from the frozen bank, independently of both evidence files."""
    system = campaign.build(json.loads(raw_declaration))
    return (system["settings"], system["record"]["audit"],
            system["provider"].reference_identity)


def _check_pilot_tallies(settings, words, rows, hrows, n_qubits, reference_id):
    """Reconstruct the exact inputs to both pencil solves from signed parities."""
    stages = [(row[key], hr[key]) for row, hr in zip(rows, hrows, strict=True)
              for key in ("stage1", "stage2_direction")]
    index = {w: i for i, w in enumerate(words)}
    bins = 1 << n_qubits
    plus = np.empty((len(stages), len(words)), dtype=np.int64)
    for g, setting in enumerate(settings):
        counts = np.zeros((len(stages), bins), dtype=np.int64)
        for j, (_, stage) in enumerate(stages):
            flat = stage["histograms"][g]
            counts[j, flat[::2]] = flat[1::2]
        # A Walsh-Hadamard transform computes the even-minus-odd count
        # for every mask in all 64 pilots, without expanding individual shots.
        for bit in range(n_qubits):
            view = counts.reshape(len(stages), -1, 2, 1 << bit)
            left, right = view[:, :, 0], view[:, :, 1]
            left[:], right[:] = left + right, left - right
        for code in setting.assigned_word_codes:
            sign, positions = setting.readouts[code]
            mask = sum(1 << (n_qubits - 1 - q) for q in positions)
            plus[:, index[code]] = (counts[:, 0] + sign * counts[:, mask]) // 2
    bits = [format(i, f"0{n_qubits}b") for i in range(bins)]
    for recovered, (stage, hist) in zip(plus, stages, strict=True):
        assert np.array_equal(recovered, stage["plus"]), "pilot histogram/tally mismatch"
        # Marginal tallies alone cannot detect changes to joint correlations.
        groups = [[s.key, [(bits[i], n) for i, n in zip(flat[::2], flat[1::2], strict=True)]]
                  for s, flat in zip(settings, hist["histograms"], strict=True)]
        identity = _digest([reference_id, hist["seed"], campaign.FROZEN_CIRCUIT_IDENTITY,
                            hist["counts"], groups])
        assert identity == stage["observation"], "pilot histogram observation mismatch"


def _check_solver(plan, spec, d, coefficient_scale):
    """Check each target and the historical v1 certificate against the declared solve."""
    dg = plan["split_diagnostics"]
    cfg = d["split_solver"]
    assert dg is not None and dg["solver"] == cfg["solver"]
    assert dg["backend"] == cfg["backend"] and dg["converged"] is True
    assert dg["ridge"] == spec["ridge"]
    assert dg["active_words"] == d["system"]["active_words"]
    assert dg["alternate_readers"] == d["system"]["alternate_readers"] == plan["split_variables"]
    assert type(dg["overlapping_words"]) is int and 0 < dg["overlapping_words"] <= dg["active_words"]
    n = len(d["endpoint_target_weights"])
    assert len(dg["iterations"]) == len(dg["relative_residual"]) == n
    assert all(type(i) is int and 0 <= i <= cfg["cg_max_iterations"] for i in dg["iterations"]), (
        "invalid CG iterations"
    )

    def finite(value):
        return type(value) in (float, int) and math.isfinite(value)

    assert all(finite(r) and 0 <= r <= cfg["cg_tol"] for r in dg["relative_residual"]), (
        "invalid CG residual"
    )
    before, after = dg["max_conservation_error_before_repair"], dg["max_conservation_error"]
    assert finite(before) and 0 <= before <= max(1e-12, cfg["cg_tol"] * coefficient_scale)
    assert finite(after) and 0 <= after < 1e-9
    primal, dual = plan["split_optimal_proxy"], dg["dual_lower_bound"]
    assert finite(primal) and primal > 0 and finite(dual) and dual <= primal, "invalid dual bound"
    gap = primal - dual
    # Registered v1 used a unit floor in the denominator. Preserve its bytes.
    if "absolute_duality_gap" in dg:
        assert finite(dg["absolute_duality_gap"]) and dg["absolute_duality_gap"] == gap
        expected = gap / primal
    else:
        expected = gap / max(1.0, primal)
    reported = dg["relative_duality_gap"]
    assert finite(reported) and reported >= 0 and math.isclose(
        reported, expected, rel_tol=1e-12, abs_tol=0.0
    ), "inconsistent duality gap"


def _check_histograms(hist_meta, result_path, record, d, n_settings, n_qubits):
    assert isinstance(hist_meta, dict)
    assert hist_meta["schema"] == campaign.HIST_SCHEMA
    hist_path = result_path.parent / hist_meta["path"]
    assert hist_path.exists(), f"missing companion pilot histograms: {hist_path}"
    actual_sha = hashlib.sha256(hist_path.read_bytes()).hexdigest()
    assert actual_sha == hist_meta["sha256"], "pilot histograms SHA-256 mismatch"
    hist_record = campaign.baseline.framework.load_record(hist_path)
    assert hist_record["schema"] == campaign.HIST_SCHEMA
    assert hist_record["source"] == record["source"]
    assert hist_record["circuit_identity"] == record["system"]["providers"]["current"]["circuit_identity"]
    assert hist_record["reference_identity"] == record["system"]["providers"]["current"]["reference_identity"]
    assert hist_record["n_qubits"] == n_qubits and hist_record["settings"] == n_settings
    rows = record["rows"]
    hrows = hist_record["rows"]
    assert [r["replica"] for r in hrows] == [r["replica"] for r in rows]
    max_outcome = (1 << n_qubits) - 1
    quotient, remainder = divmod(d["shots_per_stage"], n_settings)
    uniform = [quotient + (i < remainder) for i in range(n_settings)]
    for row, hrow in zip(rows, hrows, strict=True):
        for stage_key, expected_counts in (
            ("stage1", uniform),
            ("stage2_direction", row["stage2_direction"]["counts"]),
        ):
            stage_h = hrow[stage_key]
            assert stage_h["seed"] == row["seeds"][stage_key]
            assert stage_h["observation"] == row[stage_key]["observation"]
            assert stage_h["counts"] == expected_counts
            hists = stage_h["histograms"]
            assert len(hists) == n_settings
            for flat, expected_n in zip(hists, expected_counts, strict=True):
                assert len(flat) >= 2 and len(flat) % 2 == 0
                prev = -1
                total = 0
                for idx in range(0, len(flat), 2):
                    outcome, cnt = flat[idx], flat[idx + 1]
                    assert type(outcome) is int and type(cnt) is int
                    assert 0 <= outcome <= max_outcome and outcome > prev
                    assert cnt >= 1
                    prev = outcome
                    total += cnt
                assert total == expected_n
    settings, frozen, reference_id = _frozen_readouts(json.dumps(d, sort_keys=True))
    assert frozen == record["system"]["audit"], "frozen word transform or assignment changed"
    assert hist_record["circuit_identity"] == campaign.FROZEN_CIRCUIT_IDENTITY
    assert hist_record["reference_identity"] == reference_id
    _check_pilot_tallies(settings, frozen["words"], rows, hrows, n_qubits, reference_id)


def check(path=RESULT, registered_commit=None, verbose=True):
    path = Path(path)
    record = campaign.baseline.framework.load_record(path)
    raw = (ROOT / campaign.DECL).read_bytes()
    d = json.loads(raw)
    assert record["schema"] == campaign.SCHEMA and record["declaration"] == d
    source = record["source"]
    expected_commit = registered_commit or SOURCE
    if expected_commit:
        assert source["commit"] == expected_commit
    assert source["environment"] == d["environment"]
    assert hashlib.sha256(raw).hexdigest() == source["sha256"].get(campaign.DECL), (
        "declaration differs from registered source"
    )
    verify_source(source)

    S, H, root, ground, hf = exact_bank(d)
    system = record["system"]
    assert system["hf_index"] == hf and system["directions"] == len(S) == 7
    exact_entries = np.r_[hermitian_parameters(S), hermitian_parameters(H)]
    assert np.allclose(system["exact_entries"], exact_entries, rtol=0, atol=1e-8)
    assert abs(system["exact_bank_root"] - root) < 1e-7
    assert abs(system["exact_ground"] - ground) < 1e-8

    audit = system["audit"]
    words = audit["words"]
    t = audit["transform"]
    T = csr_matrix((t["values"], (t["rows"], t["cols"])), shape=tuple(t["shape"]))
    constants = np.asarray(audit["constants"])
    assert T.shape == (len(exact_entries), len(words))
    assert len(set(words)) == len(words) == d["system"]["active_words"] == 16811
    exact_from_words = constants + T @ hf_word_means(words, system["n_qubits"], hf)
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
    uniform = [quotient + (i < remainder) for i in range(n_settings)]

    def entries(plus, counts):
        assert all(type(x) is int for x in plus), "non-integer pilot tally"
        shots = np.asarray(counts)[assigned]
        plus_arr = np.asarray(plus)
        assert plus_arr.shape == shots.shape and np.all((plus_arr >= 0) & (plus_arr <= shots))
        return plus_arr, shots

    rows = record["rows"]
    assert [r["replica"] for r in rows] == list(range(d["replicas"]))

    observations, seen_seeds = set(), set()

    def register_observation(identity):
        assert isinstance(identity, str) and identity and identity not in observations, (
            "invalid or reused observation"
        )
        observations.add(identity)

    for row in rows:
        seeds = {
            name: campaign.baseline.seed(d, row["replica"], s)
            for name, s in d["streams"].items()
        }
        assert row["seeds"] == seeds and len(set(seeds.values())) == len(seeds)
        assert seen_seeds.isdisjoint(seeds.values()), "reused seed across families"
        seen_seeds.update(seeds.values())
        assert set(row["arms"]) == set(d["arms"])

        register_observation(row["stage1"]["observation"])
        plus1, shots1 = entries(row["stage1"]["plus"], uniform)
        e1 = constants + T @ ((2.0 * plus1 - shots1) / shots1)
        check_direction(row["stage1"]["direction"], e1, labels, d, S, H, root, layout)

        stage2 = row["stage2_direction"]
        counts2 = stage2["counts"]
        assert all(type(x) is int for x in counts2), "non-integer stage-two count"
        assert len(counts2) == n_settings and sum(counts2) == stage and min(counts2) >= minimum
        if stage2["fallback"] is not None:
            assert counts2 == uniform
        plus2, shots2 = entries(stage2["plus"], counts2)
        register_observation(stage2["observation"])

        e_pooled = constants + T @ ((2.0 * (plus1 + plus2) - (shots1 + shots2)) / (shots1 + shots2))
        found = check_direction(row["direction"], e_pooled, labels, d, S, H, root, layout)

        spent = 2 * stage
        for arm, spec in d["arms"].items():
            a = row["arms"][arm]
            if found is None:
                assert a["status"] == "direction_unavailable"
                assert a["plan"] is None and a["evaluation"] is None and a["endpoint"] is None
                assert a["total_shots"] == 2 * stage
                continue
            if a["status"] == "solver_failed":
                assert a["plan"] is None and a["evaluation"] is None and a["endpoint"] is None
                assert isinstance(a["error"], dict) and a["error"].get("message")
                assert a["total_shots"] == 2 * stage
                continue

            direction, q = found
            plan, ev, ep = a["plan"], a["evaluation"], a["endpoint"]
            assert plan is not None and ev is not None and ep is not None
            assert plan["allocation"] == "protected"
            assert plan["prior_seeds"] == [seeds["stage1"]]
            assert plan["prior_observations"] == [row["stage1"]["observation"]]
            assert plan["prior_shots"] == stage
            assert plan["delta"] == d["delta"] and plan["confidence_bound"] == "hoeffding"
            assert all(type(x) is int for x in plan["counts"]), "non-integer endpoint count"
            assert sum(plan["counts"]) == endpoint_shots and min(plan["counts"]) >= minimum
            assert len(plan["counts"]) <= n_settings and ev["plan_identity"] == plan["identity"]
            assert all(math.isfinite(plan[k]) and plan[k] >= 0
                       for k in ("split_assigned_proxy", "split_optimal_proxy"))
            assert plan["split_optimal_proxy"] <= plan["split_assigned_proxy"] + 1e-9 * max(
                1.0, plan["split_assigned_proxy"]
            )
            pred_cov = np.asarray(plan["pilot_predicted_target_covariance"], dtype=float)
            assert pred_cov.shape == (2, 2) and np.allclose(pred_cov, pred_cov.T)
            assert math.isclose(
                plan["pilot_predicted_residual_se_mHa"],
                1000.0 * math.sqrt(max(0.0, float(pred_cov[0, 0]))),
                rel_tol=1e-12, abs_tol=1e-12,
            )
            if spec["split"]:
                phi = layout.features(direction)
                shift = row["direction"]["sampled_root"]
                residual = np.r_[-shift * phi, phi] @ T
                denominator = np.r_[phi, np.zeros_like(phi)] @ T
                scale = max(1.0, np.max(np.abs(residual)), np.max(np.abs(denominator)))
                _check_solver(plan, spec, d, scale)
            else:
                assert plan["split_variables"] == 0 and plan["split_diagnostics"] is None

            check_evaluation(ev, plan["counts"], seeds[f"endpoint_{arm}"], stage)
            check_endpoint(ep, ev, row["direction"]["sampled_root"], d)
            assert a["status"] == ep["status"]
            assert math.isclose(ep["exact_quotient"], q, rel_tol=0, abs_tol=1e-9)
            assert a["total_shots"] == 2 * stage + endpoint_shots == 1_000_000
            register_observation(ev["observation_identity"])
            spent += endpoint_shots
        assert row["physical_shots"] == spent

    _check_histograms(record["pilot_histograms"], path, record, d, n_settings, system["n_qubits"])
    summary = campaign.summarize(rows, system, d)
    assert numeric_equal(summary, record["summary"])

    # Independent recount of the primary paired sign test and 25% threshold decision.
    alpha = d["decision"]["alpha"]
    threshold = d["decision"]["practical_reduction_fraction"]
    base_arm, primary_arm = d["comparisons"]["primary"]

    def endpoint_abs(row, arm):
        e = row["arms"][arm]["endpoint"]
        if not e or e.get("estimate") is None:
            return math.inf
        return abs(1000.0 * (e["estimate"] - e["exact_quotient"]))

    base_vals = [endpoint_abs(r, base_arm) for r in rows]
    prim_vals = [endpoint_abs(r, primary_arm) for r in rows]
    wins = sum(q < p for p, q in zip(base_vals, prim_vals, strict=True))
    losses = sum(q > p for p, q in zip(base_vals, prim_vals, strict=True))
    n_non_tie, k = wins + losses, min(wins, losses)
    p_val = 1.0 if n_non_tie == 0 else min(
        1.0, 2.0 * sum(math.comb(n_non_tie, i) for i in range(k + 1)) / (2 ** n_non_tie)
    )
    c_prim = summary["comparisons"]["primary"]["endpoint_error"]
    assert (wins, losses) == (c_prim["wins"], c_prim["losses"])
    assert math.isclose(p_val, c_prim["sign_test_p"], rel_tol=1e-12)
    stat_pass = wins > losses and p_val < alpha
    med_base = float(np.median(base_vals))
    med_prim = float(np.median(prim_vals))
    rel_red = (
        None if (not math.isfinite(med_base) or med_base <= 0.0 or not math.isfinite(med_prim))
        else (med_base - med_prim) / med_base
    )
    practical_pass = stat_pass and rel_red is not None and rel_red >= threshold
    outcome = (
        "adopt_regularized" if practical_pass
        else "statistically_improved_below_threshold" if stat_pass
        else "not_improved"
    )
    dec = summary["decision"]
    assert dec["statistical_passes"] == stat_pass
    assert dec["practical_passes"] == practical_pass
    assert dec["outcome"] == outcome and dec["next"] == d["decision"]["next"][outcome]
    if verbose:
        report(summary)
        pairs = [(p["split_optimal_proxy"], p["split_diagnostics"]["dual_lower_bound"])
                 for row in rows for arm in row["arms"].values()
                 if (p := arm["plan"]) and p["split_diagnostics"]]
        if pairs:
            print("Max absolute duality gap", max(x - y for x, y in pairs))
            print("Max primal-relative duality gap", max((x - y) / x for x, y in pairs))
    return summary


def report(s):
    fmt = lambda x: "—" if x is None else f"{x:.2f}"
    print(f"Pilot selection median: {fmt(s['pilot']['selection_median_mHa'])} mHa "
          f"(p90 {fmt(s['pilot']['selection_p90_mHa'])} mHa)")
    print("| Arm | Avail | Fail | Med EP (mHa) | p90 EP | RMSE EP | Med Bank | RMSE Bank | "
          "Covered | Width | Pred SE | Obs SE | Obs/Pred Var | Eff vs Assigned | Max CG iters |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, a in s["arms"].items():
        print(
            f"| {arm} | {a['available']} | {a['solver_failures']} | "
            f"{fmt(a['endpoint_median_abs_mHa'])} | {fmt(a['endpoint_p90_abs_mHa'])} | "
            f"{fmt(a['endpoint_rmse_mHa'])} | {fmt(a['bank_median_abs_mHa'])} | "
            f"{fmt(a['bank_rmse_mHa'])} | {a['covered']}/{a['bounded']} | "
            f"{fmt(a['median_width_mHa'])} | {fmt(a['median_pilot_predicted_se_mHa'])} | "
            f"{fmt(a['median_observed_se_mHa'])} | "
            f"{fmt(a['median_observed_to_predicted_var_ratio'])} | "
            f"{fmt(a['implied_shot_efficiency_vs_assigned'])}x | {a['max_cg_iterations']} |"
        )
    for name, comp in s["comparisons"].items():
        print(name, {
            k: (v["wins"], v["losses"], f"{v['sign_test_p']:.3g}", fmt(v["median_gain_mHa"]),
                "—" if v["relative_median_reduction"] is None else f"{100*v['relative_median_reduction']:.1f}%")
            for k, v in comp.items()
        })
    print("decision", s["decision"])
    print("physical shots", s["physical_shots"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--result", type=Path, default=RESULT)
    ap.add_argument("--registered-commit")
    args = ap.parse_args()
    check(args.result, registered_commit=args.registered_commit)
    print("OK: H2O scalable-split endpoint record audited")


if __name__ == "__main__":
    main()
