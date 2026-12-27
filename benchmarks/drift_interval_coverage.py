"""Confidence interval coverage under readout drift for the drift-aware planner and efficient pilot.

Evaluates three nested 95% Wald confidence intervals (z = 1.96) built strictly from measurement-only
quantities (observed endpoint histogram, calibration register, spatial gate refresh probes):

  standard     sqrt(V_shot + V_reg + V_gate)                         [archived fixed-fit interval]
  drift_aware  sqrt(V_shot + V_reg + V_gate + V_drift(0.10))         [adds planner's 10% drift prior]
  full_prior   sqrt(V_shot + V_reg + V_gate + V_drift + V_loss(1e-3))[adds drift + separate loss prior]

Arms (all 16M total shots, matching joint_planner_confirmatory.py):
  current/1    archived pilot, archived planner, existing groups, fixed 320k readout calibration
  current      archived pilot, drift-aware planner (10% prior), fixed library, auto cal split
  new          half-size efficient pilot, drift-aware planner (10% prior), fixed library, auto cal split

Scenarios: base, before/drift_random_10, before/drift_common_10, before/drift_jump.
Reports both single-draw empirical coverage (with exact Clopper-Pearson 95% CIs) and analytical
conditional coverage over endpoint shot noise, for both the bank root (root) and the pilot-selected
direction (sel), along with mean interval widths, variance decompositions, and mean squared pulls.

Simulation only. Archived code and records are not changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import norm

from benchmarks import drift_aware_planner as drift
from benchmarks import efficient_pilot as ep
from benchmarks import h2o_adaptive_groups as study
from benchmarks import multi_budget_validation as mb
from benchmarks import pilot_drift as pd
from benchmarks import planner_stress as stress
from benchmarks import run_mixed_channel as t
from benchmarks.h2o_gate_scores import rescale
from benchmarks.h2o_pooled_design import draw, estimate, walsh
from benchmarks.loss_aware_planner import PRIOR as LOSS_PRIOR
from benchmarks.loss_aware_planner import loss_jacobian
from benchmarks.readout_shot_split import REGISTER
from benchmarks.sccg_readout_groups import scaled_calibration
from benchmarks.sccg_rp08_confirmatory import clopper_pearson_ci95
from paper_calibrated_subspace.covariance import (
    block_gradient,
    gate_partials,
    lift,
    register_variance,
    spatial_fit,
)

SCHEMA_VERSION = "drift_interval_coverage_v3"
SCENARIOS = ("base", "before/drift_random_10", "before/drift_common_10", "before/drift_jump")
ARMS = ("current/1", "current", "new")
INTERVALS = ("standard", "drift_aware", "full_prior")
SYSTEMS = pd.SYSTEMS
Z95 = 1.96
DEN_FLOOR = 0.05
_CACHE: dict[tuple[str, str], tuple[tuple, list[study.Group]]] = {}


def observed_drift_variance(
    groups: study.Groups,
    p_obs: np.ndarray,
    dual: list[tuple[list[int], np.ndarray]],
    alpha: np.ndarray,
    beta: np.ndarray,
    gain: list[np.ndarray],
    w_lin: np.ndarray,
    drift_prior: float = drift.DRIFT,
) -> float:
    """Measurement-only first-order readout-drift variance of r/d in mHa^2."""
    n = groups.n
    moments = walsh(t.apply(p_obs, dual))
    bit = 1 << np.arange(n - 1, -1, -1)
    keep = 1.0 - alpha - beta
    cols = 2 * n + 1
    sens = np.zeros(cols, dtype=float)
    cuts = np.cumsum(groups.sizes)[:-1]
    for g, (masks, w_g) in enumerate(zip(groups.masks, np.split(w_lin, cuts), strict=True)):
        inside = (masks[:, None] & bit) != 0
        full = moments[g][masks][:, None]
        rest = moments[g][masks[:, None] ^ bit]
        up = np.where(inside, -(rest + full) * alpha / keep, 0.0)
        down = np.where(inside, (rest - full) * beta / keep, 0.0)
        each = np.hstack([up, down])
        j_g = np.hstack([each, each.sum(1, keepdims=True)]) * (groups.sign[g] * gain[g])[:, None]
        sens += w_g @ j_g
    return float(1e6 * (drift_prior**2) * float(sens @ sens))


def observed_loss_variance(
    groups: study.Groups,
    p_obs: np.ndarray,
    dual: list[tuple[list[int], np.ndarray]],
    hf: int,
    gain: list[np.ndarray],
    w_lin: np.ndarray,
    loss_prior: float = LOSS_PRIOR,
) -> float:
    """Measurement-only first-order separate calibration/endpoint loss variance of r/d in mHa^2."""
    before_hat = t.apply(p_obs, dual)
    gain_col = [g[:, None] for g in gain]
    j_list = loss_jacobian(groups, before_hat, hf, gain_col, separate=True)
    sens = w_lin @ np.vstack(j_list)
    return float(1e6 * (loss_prior**2) * float(sens @ sens))


def groups_interval(
    groups: study.Groups,
    reg_hist: np.ndarray,
    refresh: np.ndarray,
    weights: list[np.ndarray],
    const: np.ndarray,
    h_end: np.ndarray,
    hf: int,
    *,
    refresh_shots: int = 20_000,
    drift_prior: float = drift.DRIFT,
    loss_prior: float = LOSS_PRIOR,
) -> dict[str, Any]:
    """Compute ratio estimate and all five variance components (mHa^2) from observed data only."""
    n = groups.n
    sites, blocks, _, _, _ = scaled_calibration(reg_hist)
    dual = [(g, np.linalg.inv(m)) for g, m in blocks]
    alpha, beta = np.array([[m[1, 0], m[0, 1]] for _, m in sites]).T
    cal = t.assignment(alpha, beta)
    fit = spatial_fit(cal.cal, refresh, refresh_shots)
    gain = [np.exp(loc @ fit.log_inverse) for loc in groups.loc]
    tables = [t.apply(x, blocks, inverse=True) for x in groups.score_tables(rescale(weights, groups.loc, fit.log_inverse))]
    (r, d), cov = estimate(h_end, tables, const)
    if (not np.isfinite([r, d]).all()) or d <= DEN_FLOOR:
        return dict(failed=True, denominator=float(d), tables=tables)

    g_vec = np.array([1.0 / d, -r / (d**2)])
    p_obs = h_end / h_end.sum(1)[:, None]
    w_all = np.vstack(weights)
    w_lin = w_all @ g_vec
    scale = np.concatenate(groups.sign) * np.concatenate(gain)
    scaled_w_lin = w_lin * scale

    score = tables[0] * g_vec[0] + tables[1] * g_vec[1]
    grad = lift(block_gradient(p_obs, score, blocks, n), n)

    g_arr = np.repeat(np.arange(len(groups.sizes)), groups.sizes)
    m_arr = np.concatenate(groups.masks).astype(np.int64)
    loc_arr = np.vstack(groups.loc)
    means = walsh(t.apply(p_obs, dual))
    moments_lin = means[g_arr, m_arr] * scaled_w_lin
    shared, de = gate_partials(fit, loc_arr, moments_lin, n)
    grad += shared

    shot_var = float(1e6 * (g_vec @ cov.sum(2) @ g_vec))
    reg_var = float(1e6 * register_variance(reg_hist, grad))
    p_ref = refresh.ravel() / float(refresh_shots)
    gate_var = float(1e6 * float((de**2) @ (p_ref * (1.0 - p_ref) / float(refresh_shots))))
    drift_var = observed_drift_variance(groups, p_obs, dual, alpha, beta, gain, w_lin, drift_prior)
    loss_var = observed_loss_variance(groups, p_obs, dual, hf, gain, w_lin, loss_prior)

    return dict(
        failed=False,
        ratio=float(r / d),
        denominator=float(d),
        shot=shot_var,
        reg=reg_var,
        gate=gate_var,
        drift_var=drift_var,
        loss_var=loss_var,
        tables=tables,
    )


def evaluate_with_coverage(
    groups: study.Groups,
    p_pre: np.ndarray,
    final: dict[str, Any],
    weights: list[np.ndarray],
    counts: np.ndarray,
    const: np.ndarray,
    root: float,
    exact_v: float,
    hf: int,
    rng_end: np.random.Generator,
) -> dict[str, Any]:
    """Population error, single fresh draw with full intervals, and analytical conditional coverage."""
    rng_ref = np.random.default_rng([20261225, final["seed"]])
    alpha_end, beta_end = final["alpha"], final["beta"]
    rates = final["rates"] * final["drift"]
    refresh = t.probe(alpha_end, beta_end, rates, final["loss"], rng_ref)
    p_true = t.apply(p_pre, final["truth"])

    h_obs = draw(p_true, counts, rng_end).astype(np.int64)
    iv = groups_interval(groups, final["hist"], refresh, weights, const, h_obs, hf)
    tables = iv["tables"]
    (r_pop, d_pop), c_pop = estimate(p_true * counts[:, None], tables, const, population=True)
    g_pop = np.array([1.0 / d_pop, -r_pop / (d_pop**2)])
    pop_err_root = 1000.0 * float(final["shift"] + r_pop / d_pop - root)
    pop_err_sel = 1000.0 * float(final["shift"] + r_pop / d_pop - exact_v)
    pop_shot = 1e6 * float((np.einsum("i,ijk,j->k", g_pop, c_pop, g_pop) / counts).sum())

    if iv["failed"]:
        return dict(
            failed=True,
            pop_error=pop_err_root,
            pop_error_sel=pop_err_sel,
            pop_shot=pop_shot,
            direction=1000.0 * float(exact_v - root),
            calibration=int(final["hist"].sum()),
        )

    draw_root = 1000.0 * float(final["shift"] + iv["ratio"] - root)
    draw_sel = 1000.0 * float(final["shift"] + iv["ratio"] - exact_v)

    base_v = iv["shot"] + iv["reg"] + iv["gate"]
    vars_by_kind = dict(
        standard=base_v,
        drift_aware=base_v + iv["drift_var"],
        full_prior=base_v + iv["drift_var"] + iv["loss_var"],
    )

    iv_pop = groups_interval(groups, final["hist"], refresh, weights, const, p_true * counts[:, None], hf)
    pop_base_v = iv_pop["shot"] + iv_pop["reg"] + iv_pop["gate"] if not iv_pop["failed"] else base_v
    pop_vars = dict(
        standard=pop_base_v,
        drift_aware=pop_base_v + (iv_pop["drift_var"] if not iv_pop["failed"] else iv["drift_var"]),
        full_prior=pop_base_v
        + (iv_pop["drift_var"] + iv_pop["loss_var"] if not iv_pop["failed"] else iv["drift_var"] + iv["loss_var"]),
    )
    sd_shot = math.sqrt(max(pop_shot, 1e-18))

    def cond_cov(mu: float, hw_p: float) -> float:
        return float(norm.cdf((hw_p - mu) / sd_shot) - norm.cdf((-hw_p - mu) / sd_shot))

    intervals: dict[str, Any] = {}
    for kind, v_obs in vars_by_kind.items():
        hw = Z95 * math.sqrt(max(v_obs, 0.0))
        hw_pop = Z95 * math.sqrt(max(pop_vars[kind], 0.0))
        intervals[kind] = dict(
            var=float(v_obs),
            half_width=float(hw),
            covered_root=bool(abs(draw_root) <= hw),
            covered_sel=bool(abs(draw_sel) <= hw),
            pull_root=float((draw_root**2) / max(v_obs, 1e-18)),
            pull_sel=float((draw_sel**2) / max(v_obs, 1e-18)),
            mc_cov_root=cond_cov(pop_err_root, hw_pop),
            mc_cov_sel=cond_cov(pop_err_sel, hw_pop),
        )

    return dict(
        failed=False,
        denominator=iv["denominator"],
        pop_error=pop_err_root,
        pop_error_sel=pop_err_sel,
        pop_shot=pop_shot,
        draw_root=draw_root,
        draw_sel=draw_sel,
        direction=1000.0 * float(exact_v - root),
        calibration=int(final["hist"].sum()),
        components=dict(
            shot=iv["shot"],
            reg=iv["reg"],
            gate=iv["gate"],
            drift=iv["drift_var"],
            loss=iv["loss_var"],
        ),
        intervals=intervals,
    )


def run_family(
    state: tuple,
    system: str,
    family: int,
    library: list[study.Group],
    cache_dir: Path | None = None,
    *,
    post_drift_seed_offset: int = 0,
) -> dict[str, Any]:
    """Run all three arms with strictly causal Epoch-1 pre-drift calibration and full interval evaluation."""
    name = "water" if system == pd.EQUILIBRIUM else system
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam, p_pilot_arch_pre = mb.simulate_base(state, name, family, REGISTER, 20_000, t.PILOT)
    key = family + 10000 * (1 + t.SYSTEMS.index(name))
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    design = study.Design(model, sector, bank.words)
    old, new = (
        study.Groups(bank, model, g, fam["endpoint_loss"])
        for g in (mb.cached_existing_groups(bank, model, cache_dir), library)
    )
    rates_pilot = dict(zip(t.locations(n), fam["rates"], strict=True))
    rates_end = dict(zip(t.locations(n), fam["rates"] * fam["drift"], strict=True))
    p_pilot_new_pre = t.twirl_zz(study.noisy(new.gates, new.lossy, rates_pilot), new.zz)
    p_end_old_pre = t.twirl_zz(study.noisy(old.gates, old.lossy, rates_end), old.zz)
    p_end_new_pre = t.twirl_zz(study.noisy(new.gates, new.lossy, rates_end), new.zz)

    refitter = mb.ReusableRefit(old, sector, fam, t.PILOT, flip=design.flip)
    drift_planner = mb.ReusableDriftPlanner(new, design, sector, fam, hf, reg_0=REGISTER, pilot_shots=t.PILOT)
    pilot_obj = ep.Pilot(bank, new, design, fam)

    size = study.endpoint_shots(n)
    start = study.uniform(size, len(old.groups))
    saved = t.PILOT - int(pd.SCALE * t.PILOT)
    pool_current = size + REGISTER
    pool_new = size + REGISTER + saved

    # --- EPOCH 1 (STRICTLY PRE-DRIFT ON truth_cal) ---
    pre_cal_shots = mb.choose_pre_drift_calibration(
        bank, drift_planner, {"current": pool_current, "new": pool_new}
    )
    pre_fam = {
        "current/1": fam,
        "current": mb.collect_pre_drift_register(fam, n, pre_cal_shots["current"], REGISTER),
        "new": mb.collect_pre_drift_register(fam, n, pre_cal_shots["new"], REGISTER),
    }
    pre_drift_audit = {
        arm: dict(shots=int(pre_fam[arm]["hist"].sum()), hist_sha256=mb._hist_sha256(pre_fam[arm]["hist"]))
        for arm in ARMS
    }

    # --- EPOCH 2 (POST-DRIFT ON truth_end; pre-drift calibration is locked!) ---
    scenarios: dict[str, dict[str, Any]] = {}
    for s_idx, seen in enumerate((None, *pd.DRIFTS)):
        label = "base" if seen is None else f"before/{seen}"
        scenario = "base" if seen is None else seen
        shown_truth = fam["truth"] if seen is None else mb.apply_post_drift_channel(fam, n, seen)["truth"]
        if seen is None and post_drift_seed_offset == 0:
            v, shift = fam["v"], fam["shift"]
        else:
            arch_key = key + 997 * post_drift_seed_offset
            (h_arch,), _ = t.pilot_data(bank, t.apply(p_pilot_arch_pre, shown_truth), fam["cal"], arch_key, 10, (t.PILOT,))
            v, shift = t.directions(bank, h_arch, fam["cal"], sector)[-1]
        better = pilot_obj.run(
            t.apply(p_pilot_new_pre, shown_truth), int(pd.SCALE * t.PILOT), fam["seed"] + 997 * post_drift_seed_offset
        )
        plans: dict[str, tuple] = {}
        for arm, (a, b), pool in (("current", (v, shift), pool_current), ("new", better, pool_new)):
            target, const = bank.target(a, b)
            if arm == "current":
                this_c1 = pre_fam["current/1"] | dict(v=a, shift=b)
                plans["current/1"] = (old, p_end_old_pre, this_c1, const, *refitter.refit(target, const, start, 3), REGISTER)
            locked_cal = pre_cal_shots[arm]
            this_arm = pre_fam[arm] | dict(v=a, shift=b)
            w_p, c_p, s_p = drift_planner.plan(target, pool, locked_cal)
            assert int(s_p) == locked_cal
            assert int(c_p.sum()) + int(s_p) == pool
            plans[arm] = (new, p_end_new_pre, this_arm, const, w_p, c_p, int(s_p))

        arms_out: dict[str, Any] = {}
        for a_idx, arm in enumerate(ARMS):
            groups, p_pre, this, const, weights, counts, shots = plans[arm]
            final = mb.apply_post_drift_channel(this, n, scenario)
            rng_end = np.random.default_rng([20261231, fam["seed"], s_idx, a_idx, post_drift_seed_offset])
            arms_out[arm] = evaluate_with_coverage(
                groups, p_pre, final, weights, counts, const, bank.root, float(bank.exact(this["v"])), hf, rng_end
            )
        scenarios[label] = arms_out
    return dict(
        system=system,
        family=family,
        pre_drift_calibration=pre_drift_audit,
        scenarios=scenarios,
    )


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    n = len(rows)
    for sc in rows[0]["scenarios"]:
        sc_out: dict[str, Any] = {}
        for arm in ARMS:
            recs = [r["scenarios"][sc][arm] for r in rows]
            n_fail = sum(1 for r in recs if r["failed"])
            ok = [r for r in recs if not r["failed"]]
            dr = np.array([r["draw_root"] for r in ok])
            ds = np.array([r["draw_sel"] for r in ok])
            pe = np.array([r["pop_error"] for r in ok])
            ps = np.array([r["pop_shot"] for r in ok])
            arm_summary: dict[str, Any] = dict(
                n=n,
                den_failures=n_fail,
                sampled_rmse_root=float(np.sqrt(np.mean(dr**2))) if len(ok) else float("nan"),
                sampled_rmse_sel=float(np.sqrt(np.mean(ds**2))) if len(ok) else float("nan"),
                pred_rmse_root=float(np.sqrt(np.mean(pe**2 + ps))) if len(ok) else float("nan"),
                bias_root=float(np.mean(pe)) if len(ok) else float("nan"),
                bias_sel=float(np.mean([r["pop_error_sel"] for r in ok])) if len(ok) else float("nan"),
                direction=float(np.mean([r["direction"] for r in ok])) if len(ok) else float("nan"),
                calibration=float(np.mean([r["calibration"] for r in ok])) if len(ok) else float("nan"),
                components={
                    k: float(np.mean([r["components"][k] for r in ok])) if len(ok) else float("nan")
                    for k in ("shot", "reg", "gate", "drift", "loss")
                },
                intervals={},
            )
            for kind in INTERVALS:
                hits_root = sum(1 for r in ok if r["intervals"][kind]["covered_root"])
                hits_sel = sum(1 for r in ok if r["intervals"][kind]["covered_sel"])
                arm_summary["intervals"][kind] = dict(
                    mean_width=float(np.mean([2.0 * r["intervals"][kind]["half_width"] for r in ok])) if len(ok) else float("nan"),
                    hits_root=hits_root,
                    cov_root=hits_root / n,
                    cov_root_ci95=clopper_pearson_ci95(hits_root, n),
                    hits_sel=hits_sel,
                    cov_sel=hits_sel / n,
                    cov_sel_ci95=clopper_pearson_ci95(hits_sel, n),
                    mc_cov_root=float(np.mean([r["intervals"][kind]["mc_cov_root"] for r in ok])) if len(ok) else float("nan"),
                    mc_cov_sel=float(np.mean([r["intervals"][kind]["mc_cov_sel"] for r in ok])) if len(ok) else float("nan"),
                    mean_pull_root=float(np.mean([r["intervals"][kind]["pull_root"] for r in ok])) if len(ok) else float("nan"),
                    mean_pull_sel=float(np.mean([r["intervals"][kind]["pull_sel"] for r in ok])) if len(ok) else float("nan"),
                )
            sc_out[arm] = arm_summary
        out[sc] = sc_out
    return out


def _one(task: tuple[str, int, str, str]) -> dict[str, Any]:
    system, family, cache, part_dir = task
    f_file = Path(part_dir) / f"fam_{system}_{family}.json"
    cached = mb.read_cached_rows(f_file, SCHEMA_VERSION, system, [family])
    if cached is not None:
        return cached[0]
    key = (system, cache)
    if key not in _CACHE:
        _CACHE[key] = pd.load(system, Path(cache))
    state, library = _CACHE[key]
    row = run_family(state, system, family, library, cache_dir=Path(cache))
    mb.write_cached_rows(f_file, SCHEMA_VERSION, [row])
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    ap.add_argument("--start", type=int, default=9840)
    ap.add_argument("--n-mol", type=int, default=64)
    ap.add_argument("--n-water", type=int, default=16)
    ap.add_argument("--families", type=int, nargs="+", help="optional explicit family list to precompute into part-dir")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/clifford_qc_multibudget_cache"))
    ap.add_argument("--part-dir", type=Path, default=Path("/tmp/clifford_qc_coverage_parts_v3"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/drift_interval_coverage.json"))
    args = ap.parse_args()

    args.part_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    result: dict[str, Any] = dict(
        schema_version=SCHEMA_VERSION,
        calibration_timing=mb.CALIBRATION_TIMING,
        total_shots=16_000_000,
        drift_prior=drift.DRIFT,
        loss_prior=LOSS_PRIOR,
        pilot_scale=pd.SCALE,
        systems={},
    )
    for system in args.systems:
        count = args.n_water if system in ("water", pd.EQUILIBRIUM) else args.n_mol
        fams = list(args.families) if args.families else list(range(args.start, args.start + count))
        pfile = args.part_dir / f"{system}.json"
        ts = time.monotonic()
        rows = None if args.families else mb.read_cached_rows(pfile, SCHEMA_VERSION, system, fams)
        if rows is None:
            sys_cache = args.cache / system
            pd.load(system, sys_cache)
            tasks = [(system, f, str(sys_cache), str(args.part_dir)) for f in fams]
            if args.jobs > 1:
                with ProcessPoolExecutor(args.jobs) as pool:
                    rows = list(pool.map(_one, tasks))
            else:
                rows = [_one(task) for task in tasks]
            if not args.families:
                mb.write_cached_rows(pfile, SCHEMA_VERSION, rows)
        if args.families:
            print(f"=== {system} families {fams} cached ({round(time.monotonic()-ts,1)}s) ===", flush=True)
            continue
        summary = summarize_rows(rows)
        s_rec = dict(families=fams, elapsed_s=round(time.monotonic() - ts, 1), summary=summary, rows=rows)
        result["systems"][system] = s_rec
        print(f"=== {system} (N={count}, {round(time.monotonic()-ts,1)}s) ===", flush=True)
        for sc in SCENARIOS:
            c1 = summary[sc]["current/1"]["intervals"]
            nw = summary[sc]["new"]["intervals"]
            print(
                f"  {sc:24s} | cur/1 std={100*c1['standard']['cov_root']:4.1f}% (cond {100*c1['standard']['mc_cov_root']:4.1f}%, W={c1['standard']['mean_width']:.2f}) "
                f"| new std={100*nw['standard']['cov_root']:4.1f}% (cond {100*nw['standard']['mc_cov_root']:4.1f}%, W={nw['standard']['mean_width']:.2f}) "
                f"| new driftCI={100*nw['drift_aware']['cov_root']:4.1f}% (cond {100*nw['drift_aware']['mc_cov_root']:4.1f}%, W={nw['drift_aware']['mean_width']:.2f})",
                flush=True,
            )
    if args.families:
        return  # Precomputation must leave the published record intact.
    result["elapsed_s"] = round(time.monotonic() - t0, 1)
    args.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(f"wrote {args.output} ({result['elapsed_s']}s)")


if __name__ == "__main__":
    main()
