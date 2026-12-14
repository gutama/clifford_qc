"""Stretched H2O: matched-budget comparison of assigned vs scalable covariance splitting.

Preregistered follow-up to PR #210 (H2O_POOLED_PILOT.md). Thirty-two fresh
paired families each run one shared two-stage direction-targeted, shot-weighted
pilot (249,984 uniform stage-one shots + 249,984 direction-targeted stage-two
shots = 499,968 pilot shots) and freeze one raw lowest-Ritz direction scaled so
its pilot denominator is one. Three endpoint arms then measure that identical
frozen direction on 500,032 fresh independent shots each (1,000,000 shots/arm,
64,002,048 distinct simulated shots in total):

- ``assigned`` (control): assigned coefficients, protected allocation.
- ``split_default`` (benchmark): scalable covariance-optimal split, ridge=0.001.
- ``split_regularized`` (primary): scalable covariance-optimal split, ridge=0.10.

All three endpoint plans use only stage-one uniform moments (186 shots/setting,
unbiased fixed-design sample covariance; ``include_overlaps=True`` for split
arms). Lossless joint histograms for both pilot stages are written to a
SHA-256-bound companion file for future pooled-covariance studies without
regenerating pilot draws.

Default is a dry run; ``--execute`` requires committed, unchanged sources,
the registered commit and the declared numerical environment.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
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

from scipy.sparse import csr_matrix

from benchmarks import run_h2o_direction_pilot as pilot
from benchmarks import run_h2o_naive_baseline as baseline
from benchmarks import run_h2o_pooled_pilot as pooled
from benchmarks import run_preconditioned_expansion as pe
from benchmarks.check_h2o_naive_baseline import exact_bank
from benchmarks.ci_gates import dependencies
from clifford_qc.ir import PauliSum
from clifford_qc.measurement.calibrated_readout import (
    MAX_SPLIT_WORDS, _split_arrays, evaluate_readout_plan, plan_readout_measurement,
    readout_moments, split_capacity,
)
from clifford_qc.measurement.ratio import uniform_setting_plan
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import identity_generator
from clifford_qc.subspace.pencil import _HermitianLayout
from clifford_qc.subspace.sampled import SampledProjectedProvider

DECL = "docs/restart/h2o_split_endpoint_declaration.json"
SCHEMA = "clifford_qc.h2o_split_endpoint.results.v1"
HIST_SCHEMA = "clifford_qc.h2o_split_endpoint.pilot_histograms.v1"
FROZEN_CIRCUIT_IDENTITY = "e261af05cf57713774049163930192cb05cd486c7c6375b6145c786f59c8bd8b"
SYSTEM: dict = {}


def declaration():
    return json.loads((ROOT / DECL).read_text())


def source_identity(d, registered):
    git = baseline.git
    if git("rev-parse", "HEAD") != registered:
        raise ValueError("execute at the registered commit")
    files = dependencies(ROOT, [["benchmarks/run_h2o_split_endpoint.py"]])
    files |= {DECL, d["system"]["source"], *baseline.framework.CONFIG_FILES}
    paths = sorted(str(p) for p in files if not str(p).startswith("clifford_qc/"))
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *paths):
        raise ValueError("execute only committed, unchanged scientific sources")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": 1}
    if env != d["environment"] or any(
        os.getenv(k) != "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        raise ValueError(f"numerical environment mismatch: {env}")
    return {
        "commit": registered,
        "package_tree": git("rev-parse", "HEAD:clifford_qc"),
        "environment": env,
        "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
    }


def build(d):
    """Build the frozen stretched-H2O provider directly, matching PR #208/#210 bit-for-bit."""
    sys_id = d["system"]["id"]
    frozen = json.loads((ROOT / d["system"]["source"]).read_text())
    declared = frozen["systems"][sys_id]
    return compile_bank(d, declared, exact_bank(d), frozen_water=True)


def compile_bank(d, declared, exact, *, frozen_water=False):
    """Compile a finite-shot packet bank and verify both exact projected matrices."""
    sys_id = d["system"]["id"]
    n = int(declared["n_qubits"])
    hamiltonian = PauliSum(n, {
        int(code): complex(float(re), float(im))
        for code, re, im in declared["hamiltonian_terms"]
    })
    occupied = declared["reference_occupied"]
    compiled = []
    for step, packet in enumerate(declared["packets"]):
        pairs = pe._packet_generators(
            occupied, [int(m) for m in packet["masks"]], n,
            f"finite_pkt{step}", packet["real_coefficients"],
        )
        compiled.append(pe._compile_packet(pairs, f"packet[step={step}]"))
    generators = [identity_generator(n)] + compiled

    S_exact, H_exact, root, ground, hf_index = exact
    if frozen_water and abs(root - d["system"]["exact_bank_root"]) > 1e-7:
        raise AssertionError("frozen bank root changed")

    state = np.zeros(1 << n, complex)
    state[hf_index] = 1.0
    simulator = baseline.JointShotSimulator(state, n)
    reference = PreparedSampledReference(
        n, f"{sys_id}-hf-ideal-v1", simulator.draw,
        spin_ordering=declared["spin_ordering"],
    )
    arm = d["providers"]["current"]
    provider = SampledProjectedProvider(
        reference, hamiltonian, generators,
        block_size=arm["block_size"], grouping=arm["grouping"], method=arm["method"],
    )
    if frozen_water and (provider.circuit_identity != FROZEN_CIRCUIT_IDENTITY):
        raise AssertionError(
            f"compiled circuit_identity drifted: {provider.circuit_identity} != {FROZEN_CIRCUIT_IDENTITY}"
        )
    S_chk, H_chk = baseline._exact_entry_means(provider, simulator)
    defect = float(max(np.max(np.abs(S_chk - S_exact)), np.max(np.abs(H_chk - H_exact))))
    if defect > 1e-9:
        raise AssertionError(f"sampled reference does not reproduce exact bank (defect={defect})")

    settings = provider.plan.settings
    if frozen_water and (len(settings) != d["system"]["settings"]):
        raise ValueError("the frozen measurement settings changed")
    cap_words, cap_readers = split_capacity(settings, provider.session.entry_functionals())
    if frozen_water and (cap_words != d["system"]["active_words"] or cap_readers != d["system"]["alternate_readers"]):
        raise AssertionError(f"split capacity drifted: ({cap_words}, {cap_readers})")

    words = sorted(word.code for word in provider.session.words)
    index = {word: k for k, word in enumerate(words)}
    entries = provider.session.entry_functionals()
    r_idx, c_idx, vals = [], [], []
    for k, entry in enumerate(entries):
        for word, coeff in entry.coefficients.items():
            r_idx.append(k)
            c_idx.append(index[word])
            vals.append(coeff)
    transform = csr_matrix((vals, (r_idx, c_idx)), shape=(len(entries), len(words)))
    constants = np.array([entry.constant for entry in entries])
    assigned = np.full(len(index), -1)
    for s_i, setting in enumerate(settings):
        for code in setting.assigned_word_codes:
            if code in index:
                if assigned[index[code]] >= 0:
                    raise AssertionError("a word has two assigned settings")
                assigned[index[code]] = s_i
    if np.any(assigned < 0):
        raise AssertionError("a word has no assigned setting")

    T_coo = transform.tocoo()
    record = {
        "id": sys_id,
        "n_qubits": n,
        "directions": len(generators),
        "labels": [g.label for g in generators],
        "basis_sha256": declared["basis_sha256"],
        "exact_bank_root": root,
        "exact_ground": ground,
        "exact_overlap": baseline.encode(S_exact),
        "exact_hamiltonian": baseline.encode(H_exact),
        "hf_index": hf_index,
        "providers": {
            "current": {
                "settings": len(settings),
                "words": len(words),
                "split_capacity": {
                    "active_words": cap_words,
                    "alternate_readers": cap_readers,
                    "max_split_words": MAX_SPLIT_WORDS,
                },
                "circuit_identity": provider.circuit_identity,
                "reference_identity": provider.reference_identity,
                "sampling_defect": defect,
            }
        },
        "audit": {
            "words": [int(w) for w in words],
            "constants": constants.tolist(),
            "transform": {
                "rows": T_coo.row.tolist(),
                "cols": T_coo.col.tolist(),
                "values": T_coo.data.tolist(),
                "shape": list(T_coo.shape),
            },
            "assigned_setting": assigned.tolist(),
        },
    }
    return {
        "providers": {"current": provider},
        "provider": provider,
        "settings": settings,
        "words": words,
        "constants": constants,
        "transform": transform,
        "assigned": assigned,
        "layout": _HermitianLayout(len(generators)),
        "S": S_exact,
        "H": H_exact,
        "record": record,
    }


def encode_histograms(settings, observations):
    """Lossless compact encoding: per setting, flat [outcome_int, count, ...] sorted by outcome."""
    groups = {g.setting_key: g for g in observations.batch.groups}
    out = []
    for s in settings:
        g = groups[s.key]
        pairs = sorted((int(bits, 2), int(cnt)) for bits, cnt in g.hist.items())
        flat = []
        for outcome, cnt in pairs:
            flat.append(outcome)
            flat.append(cnt)
        out.append(flat)
    return out


def pilot_predicted_target_covariance(moments, plan):
    """Un-ridged stage-one sample covariance prediction for the frozen endpoint plan."""
    groups = {g.setting.key: g for g in moments.groups}
    selected = tuple(groups[s.key] for s in plan.settings)
    k = len(plan.targets)
    cov = np.zeros((k, k), dtype=float)
    for (g, ii, x), count in zip(_split_arrays(selected, plan.split), plan.counts, strict=True):
        if len(ii):
            cov += (x.T @ g.covariance[np.ix_(ii, ii)] @ x) / count
    return cov


def split_plan_record(plan, moments):
    rec = baseline.plan_record(plan)
    rec["split_optimal_proxy"] = float(plan.split.optimal_proxy)
    rec["split_assigned_proxy"] = float(plan.split.assigned_proxy)
    rec["split_diagnostics"] = (
        None if plan.split.diagnostics is None else asdict(plan.split.diagnostics)
    )
    pred_cov = pilot_predicted_target_covariance(moments, plan)
    rec["pilot_predicted_target_covariance"] = pred_cov.tolist()
    rec["pilot_predicted_residual_se_mHa"] = 1000.0 * math.sqrt(max(0.0, float(pred_cov[0, 0])))
    return rec


def run_family(task):
    d, replica = task
    system = SYSTEM
    provider, settings = system["provider"], system["settings"]
    S, H = system["S"], system["H"]
    root, labels = system["record"]["exact_bank_root"], system["record"]["labels"]
    seeds = {name: baseline.seed(d, replica, stream) for name, stream in d["streams"].items()}
    stage = d["shots_per_stage"]

    # Shared stage 1: uniform
    uniform = uniform_setting_plan(settings, stage)
    first = provider.reference.sample(settings, uniform, seed=seeds["stage1"])
    plus1, shots1 = pooled.tally(system, first, uniform)
    entries1 = pooled.entries_from(system, plus1, shots1)
    point1 = pilot.solve(entries1, labels, d["solver"])

    # Stage-one moments (unbiased fixed-design covariance; strictly independent of endpoints)
    moments_assigned = readout_moments(settings, first, None, include_overlaps=False)
    moments_overlaps = readout_moments(settings, first, None, include_overlaps=True)

    # Shared stage 2: direction-targeted (exact PR #210 rule)
    counts2, fallback2 = pilot.second_stage_counts(d, system, "direction", point1, moments_assigned, uniform)
    counts2 = tuple(int(x) for x in counts2)
    if sum(counts2) != stage or min(counts2) < d["allocation"]["minimum"]:
        raise ValueError("direction stage2: unbalanced second-stage budget")
    second = provider.reference.sample(settings, counts2, seed=seeds["stage2_direction"])
    plus2, shots2 = pooled.tally(system, second, counts2)

    # Shot-weighted pooled pilot direction
    entries_pooled = pooled.entries_from(system, plus1 + plus2, shots1 + shots2)
    pooled.SYSTEM.update(system)
    direction1_scored = pooled.assess(point1, entries1, S, H, root)[1]
    direction, scored = pooled.assess(
        pilot.solve(entries_pooled, labels, d["solver"]), entries_pooled, S, H, root
    )

    row = {
        "replica": replica,
        "seeds": seeds,
        "stage1": {
            "observation": first.identity,
            "plus": plus1.tolist(),
            "direction": direction1_scored,
        },
        "stage2_direction": {
            "counts": list(counts2),
            "fallback": fallback2,
            "observation": second.identity,
            "plus": plus2.tolist(),
        },
        "direction": scored,
        "arms": {},
    }
    hist_row = {
        "replica": replica,
        "stage1": {
            "seed": seeds["stage1"],
            "observation": first.identity,
            "counts": list(uniform),
            "histograms": encode_histograms(settings, first),
        },
        "stage2_direction": {
            "seed": seeds["stage2_direction"],
            "observation": second.identity,
            "counts": list(counts2),
            "histograms": encode_histograms(settings, second),
        },
    }

    sp_cfg = d["split_solver"]
    spent_endpoints = 0
    for arm, spec in d["arms"].items():
        out: dict = {
            "status": "direction_unavailable",
            "plan": None,
            "evaluation": None,
            "endpoint": None,
            "error": None,
            "total_shots": 2 * stage,
        }
        if direction is not None:
            shift = scored["sampled_root"]
            targets = pooled.functionals(system, direction, shift)
            use_split = bool(spec["split"])
            arm_moments = moments_overlaps if use_split else moments_assigned
            plan_kwargs: dict = dict(
                split=use_split,
                allocation="protected",
                minimum=d["allocation"]["minimum"],
                range_fraction=d["allocation"]["range_fraction"],
                iterations=sp_cfg["iterations"],
                delta=d["delta"],
                target_weights=d["endpoint_target_weights"],
            )
            if use_split:
                plan_kwargs.update(
                    ridge=float(spec["ridge"]),
                    max_variables=sp_cfg["max_variables"],
                    solver=sp_cfg["solver"],
                    cg_tol=float(sp_cfg["cg_tol"]),
                    cg_max_iterations=int(sp_cfg["cg_max_iterations"]),
                    cg_backend=sp_cfg["backend"],
                )
            try:
                plan = plan_readout_measurement(
                    arm_moments, targets, d["endpoint_shots"], **plan_kwargs
                )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                out["status"] = "solver_failed"
                out["error"] = {"type": type(exc).__name__, "message": str(exc)}
            else:
                obs = provider.reference.sample(
                    plan.settings, plan.counts, seed=seeds[f"endpoint_{arm}"]
                )
                ev = evaluate_readout_plan(plan, obs)
                end = baseline.endpoint_from(ev, shift, d["denominator_floor"], d["z"])
                end["exact_quotient"] = baseline.quotient(S, H, direction)
                out.update(
                    status=end["status"],
                    plan=split_plan_record(plan, arm_moments),
                    evaluation=baseline.eval_record(ev),
                    endpoint=end,
                    total_shots=2 * stage + int(sum(plan.counts)),
                )
                spent_endpoints += int(sum(plan.counts))
        row["arms"][arm] = out

    row["physical_shots"] = 2 * stage + spent_endpoints
    return row, hist_row


def _arm_values(rows, arm, root, ground):
    out = []
    for r in rows:
        a = r["arms"][arm]
        e = a["endpoint"]
        p = a["plan"]
        est = None if not e or e.get("estimate") is None else float(e["estimate"])
        obs_var = None if not e or e.get("shot_variance") is None else float(e["shot_variance"])
        pred_se = None if not p else float(p["pilot_predicted_residual_se_mHa"])
        pred_var = None if not p else float(p["pilot_predicted_target_covariance"][0][0])
        diag = None if not p else p.get("split_diagnostics")
        out.append({
            "status": a["status"],
            "estimate": est,
            "endpoint_error": None if est is None else 1000.0 * (est - e["exact_quotient"]),
            "bank_error": None if est is None else 1000.0 * (est - root),
            "below_ground": est is not None and est < ground - 1e-9,
            "interval": None if not e else e.get("interval"),
            "covered": (
                None if not e or e.get("interval") is None else
                e["interval"][0] <= e["exact_quotient"] <= e["interval"][1]
            ),
            "observed_var": obs_var,
            "observed_se_mHa": None if obs_var is None else 1000.0 * math.sqrt(obs_var),
            "predicted_var": pred_var,
            "predicted_se_mHa": pred_se,
            "obs_to_pred_var_ratio": (
                None if (obs_var is None or pred_var is None or pred_var <= 0.0)
                else obs_var / pred_var
            ),
            "diagnostics": diag,
            "total_shots": a["total_shots"],
        })
    return out


def compare(base, candidate, key):
    """Paired decrease in |key|; any missing/failed/unresolved value loses to an available one."""
    a = [math.inf if x[key] is None else abs(x[key]) for x in base]
    b = [math.inf if x[key] is None else abs(x[key]) for x in candidate]
    gains = [p - q for p, q in zip(a, b, strict=True) if math.isfinite(p) and math.isfinite(q)]
    wins = sum(q < p for p, q in zip(a, b, strict=True))
    losses = sum(q > p for p, q in zip(a, b, strict=True))
    med_a = baseline.median(a)
    med_b = baseline.median(b)
    rel_red = (
        None if (med_a is None or med_b is None or not math.isfinite(med_a) or med_a <= 0.0)
        else (-math.inf if not math.isfinite(med_b) else (med_a - med_b) / med_a)
    )
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(a) - wins - losses,
        "paired_available": len(gains),
        "median_gain_mHa": baseline.median(gains),
        "relative_median_reduction": None if (rel_red is None or not math.isfinite(rel_red)) else rel_red,
        "sign_test_p": baseline.sign_test(wins, losses),
    }


def _rmse(values):
    if not values:
        return None
    return float(math.sqrt(sum(v * v for v in values) / len(values)))


def summarize(rows, system, d):
    root, ground = system["exact_bank_root"], system["exact_ground"]
    tol = d["tolerance_mHa"]
    sel_errors = [
        r["direction"]["selection_error_mHa"] for r in rows if r["direction"] is not None
    ]
    values = {arm: _arm_values(rows, arm, root, ground) for arm in d["arms"]}
    arms = {}
    for arm, v in values.items():
        pts = [x for x in v if x["estimate"] is not None]
        bounded = [x for x in pts if x["interval"] is not None]
        ep_errs = [x["endpoint_error"] for x in pts]
        bk_errs = [x["bank_error"] for x in pts]
        ep_abs = [abs(x) for x in ep_errs]
        bk_abs = [abs(x) for x in bk_errs]
        obs_vars = [x["observed_var"] for x in pts if x["observed_var"] is not None]
        pred_ses = [x["predicted_se_mHa"] for x in v if x["predicted_se_mHa"] is not None]
        obs_ses = [x["observed_se_mHa"] for x in pts if x["observed_se_mHa"] is not None]
        ratios = [x["obs_to_pred_var_ratio"] for x in pts if x["obs_to_pred_var_ratio"] is not None]
        diags = [x["diagnostics"] for x in v if x["diagnostics"] is not None]
        max_iters_per_fam = [max(dg["iterations"]) for dg in diags] if diags else []
        ep_med = baseline.median(ep_abs)
        ep_rmse = _rmse(ep_errs)
        obs_var_med_mha2 = (
            None if not obs_vars else 1e6 * baseline.median(obs_vars)
        )
        arms[arm] = {
            "available": len(pts),
            "solver_failures": sum(x["status"] == "solver_failed" for x in v),
            "statuses": {
                s: sum(x["status"] == s for x in v)
                for s in ("resolved", "point_only", "denominator_unresolved",
                          "solver_failed", "direction_unavailable")
            },
            "endpoint_median_abs_mHa": ep_med,
            "endpoint_p90_abs_mHa": baseline.quantile(ep_abs, 0.9),
            "endpoint_rmse_mHa": ep_rmse,
            "endpoint_median_signed_mHa": baseline.median(ep_errs),
            "endpoint_within_tolerance": sum(x <= tol for x in ep_abs),
            "bank_median_abs_mHa": baseline.median(bk_abs),
            "bank_p90_abs_mHa": baseline.quantile(bk_abs, 0.9),
            "bank_rmse_mHa": _rmse(bk_errs),
            "bank_within_tolerance": sum(x <= tol for x in bk_abs),
            "below_exact_ground": sum(x["below_ground"] for x in pts),
            "bounded": len(bounded),
            "covered": sum(x["covered"] for x in bounded),
            "median_width_mHa": baseline.median(
                [1000.0 * (x["interval"][1] - x["interval"][0]) for x in bounded]
            ),
            "median_pilot_predicted_se_mHa": baseline.median(pred_ses),
            "median_observed_se_mHa": baseline.median(obs_ses),
            "median_observed_to_predicted_var_ratio": baseline.median(ratios),
            "empirical_mse_to_median_observed_var_ratio": (
                None if (ep_rmse is None or not obs_var_med_mha2)
                else (ep_rmse ** 2) / obs_var_med_mha2
            ),
            "implied_endpoint_shots_for_1p6": (
                None if ep_med is None else d["endpoint_shots"] * (ep_med / tol) ** 2
            ),
            "solver_converged": sum(bool(dg["converged"]) for dg in diags),
            "median_cg_iterations": baseline.median(max_iters_per_fam),
            "max_cg_iterations": max(max_iters_per_fam) if max_iters_per_fam else None,
            "max_conservation_error": (
                max(dg["max_conservation_error"] for dg in diags) if diags else None
            ),
            "max_relative_duality_gap": (
                max(dg["relative_duality_gap"] for dg in diags) if diags else None
            ),
            "total_shots": sorted({x["total_shots"] for x in v}),
        }

    assigned_med = arms["assigned"]["endpoint_median_abs_mHa"]
    for arm, a in arms.items():
        med = a["endpoint_median_abs_mHa"]
        a["implied_shot_efficiency_vs_assigned"] = (
            None if (assigned_med is None or med is None or med <= 0.0)
            else (assigned_med / med) ** 2
        )

    comparisons = {
        name: {key: compare(values[a], values[b], key) for key in ("endpoint_error", "bank_error")}
        for name, (a, b) in d["comparisons"].items()
    }
    alpha = d["decision"]["alpha"]
    threshold = d["decision"]["practical_reduction_fraction"]
    primary = comparisons["primary"]["endpoint_error"]
    stat_pass = (
        primary["wins"] > primary["losses"]
        and primary["sign_test_p"] is not None
        and primary["sign_test_p"] < alpha
    )
    rel_red = primary["relative_median_reduction"]
    practical_pass = (
        stat_pass
        and rel_red is not None
        and rel_red >= threshold
    )
    outcome = (
        "adopt_regularized" if practical_pass
        else "statistically_improved_below_threshold" if stat_pass
        else "not_improved"
    )
    return {
        "families": len(rows),
        "pilot": {
            "directions": len(sel_errors),
            "selection_median_mHa": baseline.median(sel_errors),
            "selection_p90_mHa": baseline.quantile(sel_errors, 0.9),
            "selection_within_tolerance": sum(x <= tol for x in sel_errors),
        },
        "arms": arms,
        "comparisons": comparisons,
        "decision": {
            "statistical_passes": stat_pass,
            "practical_passes": practical_pass,
            "relative_median_reduction": rel_red,
            "outcome": outcome,
            "next": d["decision"]["next"][outcome],
        },
        "physical_shots": sum(r["physical_shots"] for r in rows),
    }


def _build_with_cache(d, cache_path: Path | None):
    """Build or fast-reconstruct the frozen system, always asserting exact circuit identity."""
    if cache_path is None or not cache_path.exists():
        sys_info = build(d)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_data = {
                "circuit_identity": sys_info["provider"].circuit_identity,
                "reference_identity": sys_info["provider"].reference_identity,
                "words": sys_info["words"],
                "assigned_groups": [list(s.assigned_word_codes) for s in sys_info["settings"]],
                "record": sys_info["record"],
            }
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache_data, separators=(",", ":")))
            tmp.replace(cache_path)
        return sys_info

    from clifford_qc.measurement.graph_state import compile_graph_settings
    from clifford_qc.sampled_reference import settings_identity

    cached = json.loads(cache_path.read_text())
    if cached["circuit_identity"] != FROZEN_CIRCUIT_IDENTITY:
        raise AssertionError("cached circuit_identity mismatch")
    sys_id = d["system"]["id"]
    frozen = json.loads((ROOT / d["system"]["source"]).read_text())
    declared = frozen["systems"][sys_id]
    n = int(declared["n_qubits"])
    words = [int(w) for w in cached["words"]]
    w_index = {w: i for i, w in enumerate(words)}
    groups = [[w_index[int(w)] for w in grp] for grp in cached["assigned_groups"]]
    settings, _ = compile_graph_settings(n, words, groups, d["providers"]["current"]["block_size"])
    if settings_identity(settings) != FROZEN_CIRCUIT_IDENTITY:
        raise AssertionError("reconstructed circuit_identity mismatch")

    S_exact, H_exact, root, ground, hf_index = exact_bank(d)
    state = np.zeros(1 << n, complex)
    state[hf_index] = 1.0
    simulator = baseline.JointShotSimulator(state, n)
    reference = PreparedSampledReference(
        n, f"{sys_id}-hf-ideal-v1", simulator.draw,
        spin_ordering=declared["spin_ordering"],
    )
    if reference.metadata.identity != cached["reference_identity"]:
        raise AssertionError("reconstructed reference_identity mismatch")

    rec = cached["record"]
    t_info = rec["audit"]["transform"]
    transform = csr_matrix(
        (t_info["values"], (t_info["rows"], t_info["cols"])),
        shape=tuple(t_info["shape"]),
    )
    constants = np.asarray(rec["audit"]["constants"], dtype=float)
    assigned = np.asarray(rec["audit"]["assigned_setting"], dtype=int)

    class _LightProvider:
        def __init__(self, ref, circuit_id, ref_id):
            self.reference = ref
            self.circuit_identity = circuit_id
            self.reference_identity = ref_id

    light = _LightProvider(reference, FROZEN_CIRCUIT_IDENTITY, reference.metadata.identity)
    return {
        "providers": {"current": light},
        "provider": light,
        "settings": settings,
        "words": words,
        "constants": constants,
        "transform": transform,
        "assigned": assigned,
        "layout": _HermitianLayout(len(rec["labels"])),
        "S": S_exact,
        "H": H_exact,
        "record": rec,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--preflight", action="store_true",
                    help="run one reduced-budget off-seed plumbing family (no declared seeds)")
    ap.add_argument("--registered-commit")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--histograms-output", type=Path)
    ap.add_argument("--checkpoint-dir", type=Path,
                    help="optional directory for deterministic per-family shard checkpoints")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="max remaining families to run in this invocation when using --checkpoint-dir (0 = all)")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    d = declaration()
    print(json.dumps({
        "families": d["replicas"],
        "arms": list(d["arms"]),
        "shots_per_arm": 2 * d["shots_per_stage"] + d["endpoint_shots"],
        "execute": args.execute,
        "preflight": args.preflight,
    }), flush=True)
    if args.preflight and args.execute:
        ap.error("choose either --preflight or --execute, not both")
    if args.preflight:
        SYSTEM.update(build(d))
        n_settings = len(SYSTEM["settings"])
        check = {
            **d,
            "seed_root": 777,
            "shots_per_stage": 64 * n_settings,
            "endpoint_shots": 128 * n_settings,
        }
        row, hist_row = run_family((check, 0))
        summary = summarize([row], SYSTEM["record"], check)
        payload = json.dumps(hist_row, separators=(",", ":"), allow_nan=False).encode()
        import gzip
        gz_bytes = len(gzip.compress(payload))
        print(json.dumps({
            "preflight": "ok",
            "hist_row_gzip_bytes": gz_bytes,
            "estimated_32_families_hist_MB": round(32 * gz_bytes / 1e6, 2),
            "summary": summary,
        }, indent=2, allow_nan=False), flush=True)
        return 0
    if not args.execute:
        return 0
    if not args.registered_commit or args.output is None or args.jobs < 1:
        ap.error("--execute requires --registered-commit, --output and a positive --jobs")
    hist_path = (
        args.histograms_output if args.histograms_output is not None
        else args.output.with_name(args.output.name.replace("_results.json.gz", "_pilot_histograms.json.gz"))
    )
    if hist_path == args.output:
        hist_path = args.output.with_suffix(".histograms.json.gz")
    if args.output.exists() or hist_path.exists():
        ap.error("output record or histograms file already exists")

    source = source_identity(d, args.registered_commit)
    ckpt = args.checkpoint_dir
    cache_path = None
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)
        meta_path = ckpt / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["source"] != source or meta["declaration"] != d:
                raise ValueError("checkpoint directory belongs to a different source or declaration")
        else:
            meta_path.write_text(json.dumps({"source": source, "declaration": d}, sort_keys=True))
        cache_path = ckpt / "system_cache.json"

    SYSTEM.update(_build_with_cache(d, cache_path))

    if ckpt is None:
        tasks = [(d, r) for r in range(d["replicas"])]
        rows, hist_rows = [], []
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for row, hist_row in pool.imap_unordered(run_family, tasks):
                rows.append(row)
                hist_rows.append(hist_row)
                print(f"{len(rows)}/{len(tasks)} families", flush=True)
    else:
        pending = [r for r in range(d["replicas"]) if not (ckpt / f"family_{r:02d}.json.gz").exists()]
        if args.batch_size > 0:
            pending = pending[: args.batch_size]
        if pending:
            tasks = [(d, r) for r in pending]
            done_before = d["replicas"] - sum(
                not (ckpt / f"family_{r:02d}.json.gz").exists() for r in range(d["replicas"])
            )
            completed = 0
            with mp.get_context("fork").Pool(args.jobs) as pool:
                for row, hist_row in pool.imap_unordered(run_family, tasks):
                    shard = ckpt / f"family_{row['replica']:02d}.json.gz"
                    tmp = ckpt / f"family_{row['replica']:02d}.tmp.json.gz"
                    baseline.framework.write_record(tmp, {"row": row, "hist_row": hist_row})
                    tmp.replace(shard)
                    completed += 1
                    print(f"{done_before + completed}/{d['replicas']} families (replica {row['replica']})", flush=True)
        missing = [r for r in range(d["replicas"]) if not (ckpt / f"family_{r:02d}.json.gz").exists()]
        if missing:
            print(f"Checkpointed {d['replicas'] - len(missing)}/{d['replicas']} families; remaining: {missing}", flush=True)
            return 0
        rows, hist_rows = [], []
        for r in range(d["replicas"]):
            shard_data = baseline.framework.load_record(ckpt / f"family_{r:02d}.json.gz")
            rows.append(shard_data["row"])
            hist_rows.append(shard_data["hist_row"])

    rows.sort(key=lambda r: r["replica"])
    hist_rows.sort(key=lambda r: r["replica"])

    hist_record = {
        "schema": HIST_SCHEMA,
        "source": source,
        "n_qubits": SYSTEM["record"]["n_qubits"],
        "settings": len(SYSTEM["settings"]),
        "circuit_identity": SYSTEM["record"]["providers"]["current"]["circuit_identity"],
        "reference_identity": SYSTEM["record"]["providers"]["current"]["reference_identity"],
        "rows": hist_rows,
    }
    json.dumps(hist_record, sort_keys=True, allow_nan=False)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    baseline.framework.write_record(hist_path, hist_record)
    hist_sha = hashlib.sha256(hist_path.read_bytes()).hexdigest()

    system = SYSTEM["record"]
    system["exact_entries"] = np.r_[
        pilot.hermitian_parameters(SYSTEM["S"]),
        pilot.hermitian_parameters(SYSTEM["H"]),
    ].tolist()
    del system["exact_overlap"], system["exact_hamiltonian"]
    record = {
        "schema": SCHEMA,
        "source": source,
        "declaration": d,
        "system": system,
        "pilot_histograms": {
            "path": hist_path.name,
            "sha256": hist_sha,
            "schema": HIST_SCHEMA,
        },
        "rows": rows,
        "summary": summarize(rows, system, d),
    }
    json.dumps(record, sort_keys=True, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline.framework.write_record(args.output, record)
    print(json.dumps(record["summary"], indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
