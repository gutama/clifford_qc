"""RP-08 untouched confirmatory evaluation with BCa/studentized/t UCLs, safety gates, and Holm-Bonferroni."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm
from scipy.stats import t as student_t

from benchmarks.h2o_pooled_design import estimate, ridge
from benchmarks.sccg_core import (
    ExpandedBank,
    ambient_rhs,
    build_ambient_word_matrix,
    build_beh2_stresses,
    build_reader_aggregation,
    evaluate_general,
    evaluate_stresses,
    load_bank_state,
    moments_for_readers,
    pad_target,
    score_tables_general,
    simulate_family,
)
from benchmarks.sccg_greedy import run_sccg_path
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sccg_rp06_dev import eval_path_snapshot, snapshot_best_val

PUBLISHED_AND_DEV_RANGES = (
    (304, 382),
    (500, 539),
    (900, 939),
    (1200, 1239),
    (1600, 1799),
    (2000, 2019),
    (2100, 2119),
)


def verify_disjoint_families(families: list[int]) -> None:
    """Assert confirmatory family indices are strictly in [0, 9999] and disjoint from all prior cohorts."""
    assert len(families) == len(set(families)), "duplicate confirmatory family index"
    for fid in families:
        if not (0 <= fid < 10000):
            raise ValueError(f"family {fid} outside safe [0, 9999] RNG range")
        for lo, hi in PUBLISHED_AND_DEV_RANGES:
            if lo <= fid <= hi:
                raise ValueError(f"family {fid} overlaps forbidden cohort [{lo}, {hi}]")


def clopper_pearson_ci95(hits: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    lo = 0.0 if hits == 0 else float(beta_dist.ppf(0.025, hits, n - hits + 1))
    hi = 1.0 if hits == n else float(beta_dist.ppf(0.975, hits + 1, n - hits))
    return [lo, hi]


def paired_confirmatory_stats(
    cand_sq: np.ndarray,
    base_sq: np.ndarray,
    *,
    margin: float,
    n_boot: int = 10000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Compute paired delta MSE with BCa, studentized-t, paired-t, and percentile one-sided 97.5% UCLs."""
    diff = np.asarray(cand_sq, dtype=float) - np.asarray(base_sq, dtype=float)
    n = len(diff)
    assert n >= 5
    theta = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / math.sqrt(n)

    # 1. Paired t test against H0: mean(diff) >= -margin
    t_stat = (theta + margin) / max(se, 1e-18)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    t_ucl975 = theta + t_crit * se
    t_pval_margin = float(student_t.cdf(t_stat, df=n - 1))
    t_pval_zero = float(student_t.cdf(theta / max(se, 1e-18), df=n - 1))

    # 2. Bootstrap resamples (shared across percentile, BCa, studentized)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = diff[idx]
    b_means = samples.mean(axis=1)
    b_sds = samples.std(axis=1, ddof=1)
    b_ses = np.maximum(b_sds / math.sqrt(n), 1e-18)

    pct_lo, pct_hi = [float(x) for x in np.quantile(b_means, [0.025, 0.975])]

    # 3. Exact Efron BCa one-sided 97.5% UCL (and 2.5% LCL)
    prop_lt = float(np.mean(b_means < theta))
    prop_lt = min(max(prop_lt, 1.0 / (2 * n_boot)), 1.0 - 1.0 / (2 * n_boot))
    z0 = float(norm.ppf(prop_lt))
    # Jackknife acceleration a
    jack = (np.sum(diff) - diff) / (n - 1)
    jack_mean = float(np.mean(jack))
    j_diff = jack_mean - jack
    denom = 6.0 * (float(np.sum(j_diff ** 2)) ** 1.5)
    acc = float(np.sum(j_diff ** 3)) / denom if denom > 1e-30 else 0.0

    def bca_quantile(alpha: float) -> float:
        za = float(norm.ppf(alpha))
        adj = z0 + (z0 + za) / max(1.0 - acc * (z0 + za), 1e-9)
        q = float(norm.cdf(adj))
        q = min(max(q, 0.0), 1.0)
        return float(np.quantile(b_means, q))

    bca_lo = bca_quantile(0.025)
    bca_ucl975 = bca_quantile(0.975)

    # 4. Studentized (t-pivot) bootstrap one-sided 97.5% UCL
    t_pivots = (b_means - theta) / b_ses
    q_piv_lo = float(np.quantile(t_pivots, 0.025))
    q_piv_hi = float(np.quantile(t_pivots, 0.975))
    stud_lo = theta - q_piv_hi * se
    stud_ucl975 = theta - q_piv_lo * se

    return dict(
        n=n,
        mean_delta_mse=theta,
        sd_delta_mse=sd,
        se_delta_mse=se,
        margin=margin,
        percentile_ci95=[pct_lo, pct_hi],
        bca_ci95=[bca_lo, bca_ucl975],
        studentized_ci95=[stud_lo, stud_ucl975],
        paired_t_ci95=[theta - t_crit * se, t_ucl975],
        ucl975_bca=bca_ucl975,
        ucl975_studentized=stud_ucl975,
        ucl975_paired_t=t_ucl975,
        ucl975_percentile=pct_hi,
        p_value_vs_margin_t=t_pval_margin,
        p_value_vs_zero_t=t_pval_zero,
        passes_all_ucls=bool(
            bca_ucl975 < -margin and stud_ucl975 < -margin and t_ucl975 < -margin and pct_hi < -margin
        ),
    )


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni multiplicity adjustment across named secondary claims."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (name, pv) in enumerate(items):
        p_adj = min(1.0, (m - rank) * pv)
        running_max = max(running_max, p_adj)
        adj[name] = dict(raw_p=pv, holm_p=running_max, significant_0025=bool(running_max < 0.025))
    return adj


def summarize_confirmatory_arm(
    rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    *,
    margin: float,
    stress_names: list[str] | None = None,
) -> dict[str, Any]:
    """Complete RP-08 decomposition: root MSE, endpoint MSE, sel^2, cross term, tails, CI, stresses."""
    dr = np.array([r["draw"] for r in rows])
    de = np.array([r["draw_endpoint"] for r in rows])
    sel = np.array([r["selection_error"] for r in rows])
    sq_root = dr ** 2
    sq_end = de ** 2
    sq_pred = np.array([r["mse"] for r in rows])

    base_root = np.array([r["draw"] ** 2 for r in base_rows])
    base_end = np.array([r["draw_endpoint"] ** 2 for r in base_rows])
    base_pred = np.array([r["mse"] for r in base_rows])

    n = len(rows)
    root_hits = int(sum(1 for r in rows if r["covered_root"]))
    sel_hits = int(sum(1 for r in rows if r["covered_sel"]))
    den_fail = int(sum(1 for r in rows if r["draw_failed"] or r["pop_failed"]))

    out: dict[str, Any] = dict(
        n=n,
        mean_added=float(np.mean([r["added"] for r in rows])),
        mean_n_active=float(np.mean([r["n_active"] for r in rows])),
        shot_var=float(np.mean([r["shot"] for r in rows])),
        cal_var=float(np.mean([r["cal"] for r in rows])),
        cal_ep2_var=float(np.mean([r["cal_ep2"] for r in rows])),
        bank_root_mse=float(np.mean(sq_root)),
        bank_root_rmse=float(np.sqrt(np.mean(sq_root))),
        pred_mse=float(np.mean(sq_pred)),
        pred_rmse=float(np.sqrt(np.mean(sq_pred))),
        endpoint_only_mse=float(np.mean(sq_end)),
        endpoint_only_rmse=float(np.sqrt(np.mean(sq_end))),
        selection_mse=float(np.mean(sel ** 2)),
        cross_term_2E_sel_end=float(2.0 * np.mean(sel * de)),
        # Verify exact identity: bank_root_mse == selection_mse + endpoint_only_mse + cross_term
        decomposition_check_err=float(
            abs(np.mean(sq_root) - (np.mean(sel ** 2) + np.mean(sq_end) + 2.0 * np.mean(sel * de)))
        ),
        mean_bias=float(np.mean(dr)),
        mean_endpoint_bias=float(np.mean(de)),
        mean_loss_shift=float(np.mean([r["loss"] for r in rows])),
        median_abs_err=float(np.quantile(np.abs(dr), 0.50)),
        p90_abs_err=float(np.quantile(np.abs(dr), 0.90)),
        p95_abs_err=float(np.quantile(np.abs(dr), 0.95)),
        max_abs_err=float(np.max(np.abs(dr))),
        mean_width=float(np.mean([2.0 * r["half_width"] for r in rows])),
        root_hits=root_hits,
        root_coverage=root_hits / n,
        root_coverage_ci95=clopper_pearson_ci95(root_hits, n),
        sel_hits=sel_hits,
        sel_coverage=sel_hits / n,
        sel_coverage_ci95=clopper_pearson_ci95(sel_hits, n),
        den_failures=den_fail,
        paired_bank_root_mse=paired_confirmatory_stats(sq_root, base_root, margin=margin),
        paired_endpoint_mse=paired_confirmatory_stats(sq_end, base_end, margin=margin),
        paired_pred_mse=paired_confirmatory_stats(sq_pred, base_pred, margin=margin),
    )

    if stress_names:
        st_agg: dict[str, Any] = {}
        for sk in stress_names:
            st_rows = [r["stresses"][sk] for r in rows]
            base_st = [r["stresses"][sk] for r in base_rows]
            sq_st = np.array([s["mse"] for s in st_rows])
            sq_st_base = np.array([s["mse"] for s in base_st])
            st_agg[sk] = dict(
                rmse=float(np.sqrt(np.mean(sq_st))),
                mean_shift=float(np.mean([s["shift"] for s in st_rows])),
                mean_abs_shift=float(np.mean([abs(s["shift"]) for s in st_rows])),
                paired_pred_mse_vs_E=paired_confirmatory_stats(sq_st, sq_st_base, margin=0.0),
            )
        out["stresses"] = st_agg
    return out


VALID_PLAN_OMEGA_MODES = ("zero", "pilot")


def estimate_pilot_omega(
    eb: ExpandedBank,
    est: Any,
    factor: np.ndarray,
    prob_fit: np.ndarray,
    sz_fit: np.ndarray,
    counts: np.ndarray,
    pen_fit: np.ndarray,
    target: np.ndarray,
    const: np.ndarray,
    *,
    den_floor: float = 0.1,
) -> float:
    """Estimate residual ratio R_hat / D_hat strictly from fit-half pilot counts and calibration."""
    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
    tpad = pad_target(target, len(eb.all_words))
    r1 = ambient_rhs(a1, ns1, nl1, tpad, const)
    cov_e, jac_e, wid_e = moments_for_readers(est, prob_fit, factor, t_m, t_s, t_l, sz_fit)
    st_e = build_qp_state(cov_e, wid_e, pen_fit, counts, jac_e, b_e, r1, cal_weight=1.0)
    w_e_g = list(np.split(st_e.w0, st_e.cuts))
    tables, _ = score_tables_general(est, w_e_g, t_m, t_s, t_l)
    (r_hat, d_hat), _ = estimate(prob_fit, tables, const, population=True)
    if (not np.isfinite(r_hat)) or (not np.isfinite(d_hat)) or abs(float(d_hat)) <= den_floor:
        return 0.0
    return float(r_hat / d_hat)


def plan_sccg_candidate(
    eb: ExpandedBank,
    est: Any,
    factor: np.ndarray,
    prob_full: np.ndarray,
    sz_full: np.ndarray,
    pen_full: np.ndarray,
    prob_fit: np.ndarray,
    sz_fit: np.ndarray,
    pen_split: np.ndarray,
    prob_val: np.ndarray,
    sz_val: np.ndarray,
    counts: np.ndarray,
    target: np.ndarray,
    const: np.ndarray,
    cand_cfg: dict[str, Any],
    *,
    seed: int,
    plan_omega_mode: str = "zero",
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Measurement-only SCCG planning and validation selection (strictly blind to exact_v and endpoint truth).

    When ``split_pilot=True``, the 50/50 split applies to covariance fitting (half-1) and
    validation variance scoring (half-2). The subspace direction, target, and endpoint shot
    allocation come from the combined pilot (matching the comparator Arm E setup).
    """
    if plan_omega_mode not in VALID_PLAN_OMEGA_MODES:
        raise ValueError(f"unsupported plan_omega_mode={plan_omega_mode!r}; expected one of {VALID_PLAN_OMEGA_MODES}")

    use_split = bool(cand_cfg["split_pilot"])
    prob_plan = prob_fit if use_split else prob_full
    sz_plan = sz_fit if use_split else sz_full
    pen_plan = pen_split if use_split else pen_full

    if plan_omega_mode == "zero":
        plan_omega = 0.0
    else:
        plan_omega = estimate_pilot_omega(
            eb, est, factor, prob_plan, sz_plan, counts, pen_plan, target, const
        )

    res_g = run_sccg_path(
        eb,
        est,
        factor,
        prob_plan,
        sz_plan,
        counts,
        pen_plan,
        target,
        const,
        omega=plan_omega,
        pool=str(cand_cfg["pool"]),
        method="sccg",
        max_added=int(cand_cfg["max_added"]),
        batch_size=int(cand_cfg["batch_size"]),
        allow_blocks=bool(cand_cfg["allow_blocks"]),
        hard_two_loss=bool(cand_cfg["hard_two_loss"]),
        rel_gain_tol=float(cand_cfg["rel_gain_tol"]),
        seed=seed,
        val_est=est if use_split else None,
        val_factor=factor if use_split else None,
        prob_val=prob_val if use_split else None,
        pilot_counts_val=sz_val if use_split else None,
    )
    sn_g = snapshot_best_val(res_g["path"]) if use_split else res_g["path"][-1]
    return res_g, sn_g, plan_omega


def run_confirmatory_family(
    eb: ExpandedBank,
    bank: Any,
    fam: dict[str, Any],
    fam_id: int,
    cand_cfg: dict[str, Any],
    *,
    a1: Any,
    ns1: int,
    nl1: int,
    a2: Any,
    ns2: int,
    nl2: int,
    t_m: list[np.ndarray],
    t_s: list[np.ndarray],
    t_l: list[np.ndarray],
    pz_m: list[np.ndarray],
    pz_s: list[np.ndarray],
    pz_l: list[np.ndarray],
    b_e: Any,
    b_f: Any,
    q_e: np.ndarray | None = None,
    q_f: np.ndarray | None = None,
    beh2_stresses: dict[str, np.ndarray] | None = None,
    plan_omega_mode: str = "zero",
) -> dict[str, Any]:
    """Run comparator, measurement-only SCCG candidate, and oracle reference on one family.

    Planning strictly consumes pilot and calibration inputs; exact_v and true laws enter
    only during post-hoc evaluation after active masks and weights are fixed.
    """
    est, factor = fam["est"], fam["factor"]
    counts = fam["counts"]
    h_full = fam["h_full"]
    sz_full = h_full.sum(1)
    prob_full = h_full / sz_full[:, None]
    pen_full = ridge(bank.sizes, sz_full)

    h_fit, h_val = fam["h_half1"], fam["h_half2"]
    sz_fit, sz_val = h_fit.sum(1), h_val.sum(1)
    prob_fit, prob_val = h_fit / sz_fit[:, None], h_val / sz_val[:, None]
    pen_split = ridge(bank.sizes, sz_fit)

    tpad = pad_target(fam["target"], len(eb.all_words))
    r1 = ambient_rhs(a1, ns1, nl1, tpad, fam["const"])
    r2 = ambient_rhs(a2, ns2, nl2, tpad, fam["const"])

    # --- Measurement-only planning stage (no exact_v, dirty_law, clean_law, or hist) ---
    cov_e, jac_e, wid_e = moments_for_readers(est, prob_full, factor, t_m, t_s, t_l, sz_full)
    st_e = build_qp_state(cov_e, wid_e, pen_full, counts, jac_e, b_e, r1, cal_weight=1.0, q_b=q_e)
    w_e_g = list(np.split(st_e.w0, st_e.cuts))

    res_g, sn_g, plan_omega = plan_sccg_candidate(
        eb,
        est,
        factor,
        prob_full,
        sz_full,
        pen_full,
        prob_fit,
        sz_fit,
        pen_split,
        prob_val,
        sz_val,
        counts,
        fam["target"],
        fam["const"],
        cand_cfg,
        seed=fam_id + 9000,
        plan_omega_mode=plan_omega_mode,
    )

    cov_f, jac_f, wid_f = moments_for_readers(est, prob_full, factor, pz_m, pz_s, pz_l, sz_full)
    st_f = build_qp_state(cov_f, wid_f, pen_full, counts, jac_f, b_f, r2, cal_weight=1.0, q_b=q_f)
    w_f_g = list(np.split(st_f.w0, st_f.cuts))

    # --- Evaluation stage (uses exact_v, exact laws, endpoint hist, and Epoch-2 cal truth) ---
    eval_omega = float(fam["exact_v"] - fam["shift"])
    noisy_stresses = (
        {k: fam["dist_fn"](p, fam["drift"]) for k, p in beh2_stresses.items()}
        if beh2_stresses is not None
        else None
    )

    ev_e = evaluate_general(
        est, w_e_g, t_m, t_s, t_l, fam["const"],
        fam["dirty_law"], fam["clean_law"], counts,
        fam["shift"], bank.root, fam["exact_v"], fam["hist"],
    )
    w_e_infl = st_e.w0[:, 0] - eval_omega * st_e.w0[:, 1]
    _, jac2_e, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], t_m, t_s, t_l, None)
    ev_e["cal_ep2"] = 1e6 * float(np.sum((w_e_infl @ np.vstack([j for j in jac2_e if len(j)])) ** 2))
    ev_e["added"] = 0
    ev_e["n_active"] = st_e.n_readers
    ev_e["family"] = fam_id
    if noisy_stresses is not None:
        ev_e["stresses"] = evaluate_stresses(
            ev_e["tables"], fam["const"], counts, fam["shift"], bank.root,
            ev_e["error"] - ev_e["loss"], noisy_stresses,
        )
    ev_e.pop("tables", None)

    ev_g = eval_path_snapshot(sn_g, res_g, fam, bank)
    ev_g["family"] = fam_id
    if noisy_stresses is not None:
        ev_g["stresses"] = evaluate_stresses(
            ev_g["tables"], fam["const"], counts, fam["shift"], bank.root,
            ev_g["error"] - ev_g["loss"], noisy_stresses,
        )
    ev_g.pop("tables", None)

    tel_entry = dict(
        family=fam_id,
        elapsed_s=res_g["elapsed_s"],
        seed_added=res_g["seed_added"],
        added_selected=int(sn_g["added"]),
        post_seed_added_selected=int(sn_g.get("post_seed_added", sn_g["added"] - res_g["seed_added"])),
        block_accepts=res_g["block_accepts"],
        prune_rate=res_g["prune_rate"],
        plan_omega=float(plan_omega),
    )

    ev_f = evaluate_general(
        est, w_f_g, pz_m, pz_s, pz_l, fam["const"],
        fam["dirty_law"], fam["clean_law"], counts,
        fam["shift"], bank.root, fam["exact_v"], fam["hist"],
    )
    w_f_infl = st_f.w0[:, 0] - eval_omega * st_f.w0[:, 1]
    _, jac2_f, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], pz_m, pz_s, pz_l, None)
    ev_f["cal_ep2"] = 1e6 * float(np.sum((w_f_infl @ np.vstack([j for j in jac2_f if len(j)])) ** 2))
    ev_f["added"] = st_f.n_readers - st_e.n_readers
    ev_f["n_active"] = st_f.n_readers
    ev_f["family"] = fam_id
    if noisy_stresses is not None:
        ev_f["stresses"] = evaluate_stresses(
            ev_f["tables"], fam["const"], counts, fam["shift"], bank.root,
            ev_f["error"] - ev_f["loss"], noisy_stresses,
        )
    ev_f.pop("tables", None)

    return dict(
        ev_e=ev_e,
        ev_g=ev_g,
        ev_f=ev_f,
        tel_g=tel_entry,
        q_e=st_e.q_b,
        q_f=st_f.q_b,
        selected_masks=[m.copy() for m in sn_g["active_masks"]],
        selected_w_rd=sn_g["w_rd"].copy(),
        plan_omega=float(plan_omega),
    )


def run_confirmatory_cohort(
    bank_name: str,
    profile: str,
    families: list[int],
    cand_cfg: dict[str, Any],
    *,
    margin: float,
    run_stresses: bool = False,
    plan_omega_mode: str = "zero",
) -> dict[str, Any]:
    """Run frozen comparator (E_both_full) and measurement-only SCCG candidate (+ oracle F reference)."""
    if plan_omega_mode not in VALID_PLAN_OMEGA_MODES:
        raise ValueError(f"unsupported plan_omega_mode={plan_omega_mode!r}; expected one of {VALID_PLAN_OMEGA_MODES}")
    verify_disjoint_families(families)
    t0 = time.monotonic()
    state, eb = load_bank_state(bank_name)
    bank = state[0]
    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)

    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
    b_f = (a2 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
    q_e = q_f = None

    beh2_stresses = build_beh2_stresses(state) if (run_stresses and bank_name == "beh2") else None
    stress_names = sorted(beh2_stresses.keys()) if beh2_stresses else None

    rows_e: list[dict[str, Any]] = []
    rows_g: list[dict[str, Any]] = []
    rows_f: list[dict[str, Any]] = []
    tel_g: list[dict[str, Any]] = []

    for fam_id in families:
        fam = simulate_family(state, bank_name, fam_id, profile=profile, extra_cal_epoch=True)
        out_f = run_confirmatory_family(
            eb,
            bank,
            fam,
            fam_id,
            cand_cfg,
            a1=a1,
            ns1=ns1,
            nl1=nl1,
            a2=a2,
            ns2=ns2,
            nl2=nl2,
            t_m=t_m,
            t_s=t_s,
            t_l=t_l,
            pz_m=pz_m,
            pz_s=pz_s,
            pz_l=pz_l,
            b_e=b_e,
            b_f=b_f,
            q_e=q_e,
            q_f=q_f,
            beh2_stresses=beh2_stresses,
            plan_omega_mode=plan_omega_mode,
        )
        if q_e is None:
            q_e = out_f["q_e"]
        if q_f is None:
            q_f = out_f["q_f"]
        rows_e.append(out_f["ev_e"])
        rows_g.append(out_f["ev_g"])
        rows_f.append(out_f["ev_f"])
        tel_g.append(out_f["tel_g"])

    return dict(
        bank=bank_name,
        profile=profile,
        plan_omega_mode=plan_omega_mode,
        families=[families[0], families[-1]],
        n_families=len(families),
        elapsed_s=round(time.monotonic() - t0, 2),
        arms=dict(
            E_both_full=summarize_confirmatory_arm(rows_e, rows_e, margin=margin, stress_names=stress_names),
            G_sccg_frozen=summarize_confirmatory_arm(rows_g, rows_e, margin=margin, stress_names=stress_names),
            F_purez_hard2l=summarize_confirmatory_arm(rows_f, rows_e, margin=margin, stress_names=stress_names),
        ),
        telemetry=dict(
            mean_elapsed_s=float(np.mean([v["elapsed_s"] for v in tel_g])),
            mean_added_selected=float(np.mean([v["added_selected"] for v in tel_g])),
            mean_post_seed_added_selected=float(np.mean([v["post_seed_added_selected"] for v in tel_g])),
            mean_prune_rate=float(np.mean([v["prune_rate"] for v in tel_g])),
            mean_block_accepts=float(np.mean([v["block_accepts"] for v in tel_g])),
            mean_seed_added=float(np.mean([v["seed_added"] for v in tel_g])),
        ),
        per_family_compact=[
            dict(
                family=rows_e[i]["family"],
                E_draw=rows_e[i]["draw"],
                G_draw=rows_g[i]["draw"],
                F_draw=rows_f[i]["draw"],
                E_draw_end=rows_e[i]["draw_endpoint"],
                G_draw_end=rows_g[i]["draw_endpoint"],
                sel_err=rows_e[i]["selection_error"],
                E_width=2.0 * rows_e[i]["half_width"],
                G_width=2.0 * rows_g[i]["half_width"],
                E_cov=rows_e[i]["covered_root"],
                G_cov=rows_g[i]["covered_root"],
            )
            for i in range(len(families))
        ],
        _raw_rows=dict(E_both_full=rows_e, G_sccg_frozen=rows_g, F_purez_hard2l=rows_f),
        _raw_tel=tel_g,
    )


def build_stage_provenance(
    *,
    declaration_sha256: str,
    stage: str,
    bank: str,
    profile: str,
    expected_families: list[int],
    shard_families: list[int],
    shard_index: int,
    n_shards: int,
    margin: float,
    run_stresses: bool,
    candidate_config: dict[str, Any],
    plan_omega_mode: str,
) -> dict[str, Any]:
    """Build strict provenance record binding a staged part or shard to its declaration and run config."""
    return dict(
        schema_version=2,
        declaration_sha256=declaration_sha256,
        stage=stage,
        bank=bank,
        profile=profile,
        expected_families=[int(f) for f in expected_families],
        shard_families=[int(f) for f in shard_families],
        shard_index=int(shard_index),
        n_shards=int(n_shards),
        margin=float(margin),
        run_stresses=bool(run_stresses),
        candidate_config=candidate_config,
        plan_omega_mode=plan_omega_mode,
    )


def validate_stage_provenance(
    rec: dict[str, Any],
    *,
    expected_declaration_sha256: str,
    expected_stage: str,
    expected_bank: str,
    expected_profile: str,
    expected_families: list[int],
    expected_shard_families: list[int],
    expected_shard_index: int,
    expected_n_shards: int,
    expected_margin: float,
    expected_run_stresses: bool,
    expected_candidate_config: dict[str, Any],
    expected_plan_omega_mode: str,
    source_label: str,
) -> None:
    """Validate that a part or shard strictly matches the active declaration hash and run configuration."""
    prov = rec.get("_provenance")
    if not isinstance(prov, dict):
        raise ValueError(f"{source_label}: missing _provenance metadata; refuse to certify unbound part")
    if prov.get("declaration_sha256") != expected_declaration_sha256:
        raise ValueError(
            f"{source_label}: declaration_sha256 mismatch "
            f"({prov.get('declaration_sha256')} != {expected_declaration_sha256})"
        )
    if prov.get("stage") != expected_stage:
        raise ValueError(f"{source_label}: stage mismatch ({prov.get('stage')} != {expected_stage})")
    if prov.get("bank") != expected_bank or rec.get("bank") != expected_bank:
        raise ValueError(f"{source_label}: bank mismatch ({prov.get('bank')}/{rec.get('bank')} != {expected_bank})")
    if prov.get("profile") != expected_profile or rec.get("profile") != expected_profile:
        raise ValueError(
            f"{source_label}: profile mismatch ({prov.get('profile')}/{rec.get('profile')} != {expected_profile})"
        )
    if not math.isclose(float(prov.get("margin", float("nan"))), float(expected_margin), rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(f"{source_label}: margin mismatch ({prov.get('margin')} != {expected_margin})")
    if bool(prov.get("run_stresses")) != bool(expected_run_stresses):
        raise ValueError(
            f"{source_label}: run_stresses mismatch ({prov.get('run_stresses')} != {expected_run_stresses})"
        )
    if prov.get("candidate_config") != expected_candidate_config:
        raise ValueError(f"{source_label}: candidate_config mismatch against active declaration")
    if prov.get("plan_omega_mode") != expected_plan_omega_mode:
        raise ValueError(
            f"{source_label}: plan_omega_mode mismatch ({prov.get('plan_omega_mode')} != {expected_plan_omega_mode})"
        )
    if int(prov.get("shard_index", -1)) != int(expected_shard_index) or int(prov.get("n_shards", -1)) != int(
        expected_n_shards
    ):
        raise ValueError(
            f"{source_label}: shard metadata mismatch "
            f"({prov.get('shard_index')}/{prov.get('n_shards')} != {expected_shard_index}/{expected_n_shards})"
        )
    if prov.get("expected_families") != expected_families:
        raise ValueError(f"{source_label}: expected_families list does not match declaration")
    if prov.get("shard_families") != expected_shard_families:
        raise ValueError(f"{source_label}: shard_families list does not match expected split")


def validate_cohort_result(
    res: dict[str, Any],
    *,
    expected_bank: str,
    expected_profile: str,
    expected_families: list[int],
    expected_margin: float,
    required_stresses: tuple[str, ...] = (),
    source_label: str = "cohort",
) -> None:
    """Verify exact family IDs, arm completeness, margin consistency, and compact arm pairing."""
    if res.get("bank") != expected_bank or res.get("profile") != expected_profile:
        raise ValueError(f"{source_label}: cohort bank/profile mismatch")
    if int(res.get("n_families", -1)) != len(expected_families):
        raise ValueError(f"{source_label}: n_families={res.get('n_families')} != {len(expected_families)}")
    if res.get("families") != [expected_families[0], expected_families[-1]]:
        raise ValueError(f"{source_label}: family range {res.get('families')} != [{expected_families[0]}, {expected_families[-1]}]")

    compact = res.get("per_family_compact")
    if not isinstance(compact, list) or [int(r["family"]) for r in compact] != expected_families:
        raise ValueError(f"{source_label}: per_family_compact family IDs do not exactly match declaration")

    arms = res.get("arms")
    if not isinstance(arms, dict):
        raise ValueError(f"{source_label}: missing arms mapping")
    for arm_name in ("E_both_full", "G_sccg_frozen", "F_purez_hard2l"):
        if arm_name not in arms:
            raise ValueError(f"{source_label}: missing arm {arm_name}")
        if int(arms[arm_name].get("n", -1)) != len(expected_families):
            raise ValueError(f"{source_label}: arm {arm_name} count {arms[arm_name].get('n')} != {len(expected_families)}")

    paired_g = arms["G_sccg_frozen"]["paired_bank_root_mse"]
    if not math.isclose(float(paired_g["margin"]), float(expected_margin), rel_tol=0.0, abs_tol=1e-15):
        raise ValueError(
            f"{source_label}: stored paired_bank_root_mse margin {paired_g['margin']} != {expected_margin}"
        )
    # Cross-check paired arm alignment against per_family_compact draws
    compact_d_mse = float(
        np.mean([float(r["G_draw"]) ** 2 - float(r["E_draw"]) ** 2 for r in compact])
    )
    if not math.isclose(compact_d_mse, float(paired_g["mean_delta_mse"]), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"{source_label}: per_family_compact paired delta MSE ({compact_d_mse}) "
            f"disagrees with arm summary ({paired_g['mean_delta_mse']})"
        )

    for st_key in required_stresses:
        for arm_name in ("E_both_full", "G_sccg_frozen"):
            if st_key not in arms[arm_name].get("stresses", {}):
                raise ValueError(f"{source_label}: missing required stress {st_key!r} on arm {arm_name}")


def merge_confirmatory_shards(
    shards: list[dict[str, Any]],
    *,
    margin: float,
    expected_families: list[int] | None = None,
) -> dict[str, Any]:
    """Merge disjoint family shards into one exact full-cohort confirmatory result with arm-pairing checks."""
    if not shards:
        raise ValueError("cannot merge empty shard list")
    bank0 = shards[0].get("bank")
    prof0 = shards[0].get("profile")
    mode0 = shards[0].get("plan_omega_mode", "zero")

    rows_e: list[dict[str, Any]] = []
    rows_g: list[dict[str, Any]] = []
    rows_f: list[dict[str, Any]] = []
    tel_g: list[dict[str, Any]] = []

    for idx_sh, sh in enumerate(shards):
        if sh.get("bank") != bank0 or sh.get("profile") != prof0:
            raise ValueError(f"shard {idx_sh}: bank/profile mismatch against shard 0")
        if sh.get("plan_omega_mode", "zero") != mode0:
            raise ValueError(f"shard {idx_sh}: plan_omega_mode mismatch against shard 0")
        raw = sh.get("_raw_rows")
        if not isinstance(raw, dict) or not {"E_both_full", "G_sccg_frozen", "F_purez_hard2l"}.issubset(raw):
            raise ValueError(f"shard {idx_sh}: missing required _raw_rows arms")
        re_s = raw["E_both_full"]
        rg_s = raw["G_sccg_frozen"]
        rf_s = raw["F_purez_hard2l"]
        tg_s = sh.get("_raw_tel")
        if not isinstance(tg_s, list):
            raise ValueError(f"shard {idx_sh}: missing _raw_tel")
        fe = [int(r["family"]) for r in re_s]
        fg = [int(r["family"]) for r in rg_s]
        ff = [int(r["family"]) for r in rf_s]
        ft = [int(r["family"]) for r in tg_s]
        if not (fe == fg == ff == ft):
            raise ValueError(f"shard {idx_sh}: arm/telemetry family pairing mismatch ({fe} vs {fg} vs {ff} vs {ft})")
        prov = sh.get("_provenance")
        if isinstance(prov, dict) and prov.get("shard_families") != fe:
            raise ValueError(f"shard {idx_sh}: row family IDs {fe} != provenance shard_families {prov.get('shard_families')}")
        rows_e.extend(re_s)
        rows_g.extend(rg_s)
        rows_f.extend(rf_s)
        tel_g.extend(tg_s)

    fams = [int(r["family"]) for r in rows_e]
    verify_disjoint_families(fams)
    order = np.argsort(fams)
    rows_e = [rows_e[i] for i in order]
    rows_g = [rows_g[i] for i in order]
    rows_f = [rows_f[i] for i in order]
    tel_g = [tel_g[i] for i in order]
    sorted_fams = [int(r["family"]) for r in rows_e]
    if expected_families is not None and sorted_fams != [int(f) for f in expected_families]:
        raise ValueError(f"merged shard family IDs {sorted_fams} != expected {expected_families}")

    stress_names = sorted(rows_e[0]["stresses"].keys()) if "stresses" in rows_e[0] else None
    for idx_r in range(len(rows_e)):
        has_st = "stresses" in rows_e[idx_r]
        if (stress_names is not None) != has_st:
            raise ValueError("inconsistent stress evaluation presence across merged shards")

    return dict(
        bank=bank0,
        profile=prof0,
        plan_omega_mode=mode0,
        families=[sorted_fams[0], sorted_fams[-1]],
        n_families=len(rows_e),
        elapsed_s=round(sum(float(sh["elapsed_s"]) for sh in shards), 2),
        arms=dict(
            E_both_full=summarize_confirmatory_arm(rows_e, rows_e, margin=margin, stress_names=stress_names),
            G_sccg_frozen=summarize_confirmatory_arm(rows_g, rows_e, margin=margin, stress_names=stress_names),
            F_purez_hard2l=summarize_confirmatory_arm(rows_f, rows_e, margin=margin, stress_names=stress_names),
        ),
        telemetry=dict(
            mean_elapsed_s=float(np.mean([v["elapsed_s"] for v in tel_g])),
            mean_added_selected=float(np.mean([v["added_selected"] for v in tel_g])),
            mean_post_seed_added_selected=float(
                np.mean([v.get("post_seed_added_selected", v["added_selected"] - v["seed_added"]) for v in tel_g])
            ),
            mean_prune_rate=float(np.mean([v["prune_rate"] for v in tel_g])),
            mean_block_accepts=float(np.mean([v["block_accepts"] for v in tel_g])),
            mean_seed_added=float(np.mean([v["seed_added"] for v in tel_g])),
        ),
        per_family_compact=[
            dict(
                family=rows_e[i]["family"],
                E_draw=rows_e[i]["draw"],
                G_draw=rows_g[i]["draw"],
                F_draw=rows_f[i]["draw"],
                E_draw_end=rows_e[i]["draw_endpoint"],
                G_draw_end=rows_g[i]["draw_endpoint"],
                sel_err=rows_e[i]["selection_error"],
                E_width=2.0 * rows_e[i]["half_width"],
                G_width=2.0 * rows_g[i]["half_width"],
                E_cov=rows_e[i]["covered_root"],
                G_cov=rows_g[i]["covered_root"],
            )
            for i in range(len(rows_e))
        ],
    )


def load_validated_stage_result(
    part_dir: Path,
    *,
    stage_id: str,
    decl_sha256: str,
    bank: str,
    profile: str,
    expected_families: list[int],
    margin: float,
    run_stresses: bool,
    candidate_config: dict[str, Any],
    plan_omega_mode: str,
    required_stresses: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Load and validate a single stage from either one full part or a complete set of shards.

    Rejects ambiguous mixtures of full parts and shards, mismatched shard counts, stale
    declarations/margins/configs, and any family ID or arm-pairing mismatch.
    """
    full_p = part_dir / f"sccg_rp08_part_{stage_id}.json"
    sh_files = sorted(part_dir.glob(f"sccg_rp08_part_{stage_id}_sh*of*.json"))
    if full_p.exists() and sh_files:
        raise ValueError(
            f"Ambiguous mixture for stage {stage_id}: found both full part {full_p.name} "
            f"and {len(sh_files)} shard file(s) {[p.name for p in sh_files]}"
        )
    if not full_p.exists() and not sh_files:
        raise FileNotFoundError(f"Missing part or shards for stage {stage_id} in {part_dir}")

    if full_p.exists():
        res = json.loads(full_p.read_text())
        validate_stage_provenance(
            res,
            expected_declaration_sha256=decl_sha256,
            expected_stage=stage_id,
            expected_bank=bank,
            expected_profile=profile,
            expected_families=expected_families,
            expected_shard_families=expected_families,
            expected_shard_index=0,
            expected_n_shards=1,
            expected_margin=margin,
            expected_run_stresses=run_stresses,
            expected_candidate_config=candidate_config,
            expected_plan_omega_mode=plan_omega_mode,
            source_label=full_p.name,
        )
        validate_cohort_result(
            res,
            expected_bank=bank,
            expected_profile=profile,
            expected_families=expected_families,
            expected_margin=margin,
            required_stresses=required_stresses,
            source_label=full_p.name,
        )
        return res

    pat = re.compile(rf"^sccg_rp08_part_{re.escape(stage_id)}_sh(\d+)of(\d+)\.json$")
    parsed: list[tuple[int, int, Path]] = []
    for p in sh_files:
        m = pat.match(p.name)
        if m is None:
            raise ValueError(f"Unrecognized shard filename {p.name} for stage {stage_id}")
        parsed.append((int(m.group(1)), int(m.group(2)), p))

    n_shards_set = {ns for _, ns, _ in parsed}
    if len(n_shards_set) != 1:
        raise ValueError(f"Ambiguous mixed shard counts {sorted(n_shards_set)} for stage {stage_id}")
    n_shards = next(iter(n_shards_set))
    if n_shards <= 1:
        raise ValueError(f"Invalid shard count n_shards={n_shards} for stage {stage_id}")
    seen_indices = [si for si, _, _ in parsed]
    if sorted(seen_indices) != list(range(n_shards)):
        raise ValueError(
            f"Incomplete or duplicate shard indices {sorted(seen_indices)} for stage {stage_id} (expected 0..{n_shards - 1})"
        )

    loaded_shards: list[dict[str, Any]] = []
    for si, ns, p in sorted(parsed, key=lambda x: x[0]):
        sh = json.loads(p.read_text())
        expected_sh_fams = expected_families[si::ns]
        validate_stage_provenance(
            sh,
            expected_declaration_sha256=decl_sha256,
            expected_stage=stage_id,
            expected_bank=bank,
            expected_profile=profile,
            expected_families=expected_families,
            expected_shard_families=expected_sh_fams,
            expected_shard_index=si,
            expected_n_shards=ns,
            expected_margin=margin,
            expected_run_stresses=run_stresses,
            expected_candidate_config=candidate_config,
            expected_plan_omega_mode=plan_omega_mode,
            source_label=p.name,
        )
        loaded_shards.append(sh)

    merged = merge_confirmatory_shards(loaded_shards, margin=margin, expected_families=expected_families)
    validate_cohort_result(
        merged,
        expected_bank=bank,
        expected_profile=profile,
        expected_families=expected_families,
        expected_margin=margin,
        required_stresses=required_stresses,
        source_label=f"{stage_id}(merged {n_shards} shards)",
    )
    return merged


def finalize_confirmatory_results(
    declaration_path: Path,
    part_dir: Path,
    *,
    output_path: Path | None = None,
    plan_omega_mode: str = "zero",
) -> dict[str, Any]:
    """Validate all staged parts/shards against the declaration and evaluate Holm-Bonferroni + safety gates."""
    if plan_omega_mode not in VALID_PLAN_OMEGA_MODES:
        raise ValueError(f"unsupported plan_omega_mode={plan_omega_mode!r}; expected one of {VALID_PLAN_OMEGA_MODES}")
    decl_bytes = declaration_path.read_bytes()
    decl_sha256 = hashlib.sha256(decl_bytes).hexdigest()
    decl = json.loads(decl_bytes.decode("utf-8"))
    prim = decl["primary"]
    prim_fams = list(range(int(prim["family_start"]), int(prim["family_end"]) + 1))

    prim_res = load_validated_stage_result(
        part_dir,
        stage_id="primary",
        decl_sha256=decl_sha256,
        bank=prim["bank"],
        profile=prim["profile"],
        expected_families=prim_fams,
        margin=float(prim["practical_mse_margin_mha2"]),
        run_stresses=True,
        candidate_config=decl["candidate"],
        plan_omega_mode=plan_omega_mode,
        required_stresses=("double", "pair_coh_0", "pair_coh_pi"),
    )

    sec_results: dict[str, Any] = {}
    sec_pvals: dict[str, float] = {}
    for s_cfg in decl["secondary_claims"]:
        s_id = s_cfg["id"]
        if s_cfg["kind"] == "primary_stress":
            st_key = s_cfg["stress"]
            pv = prim_res["arms"]["G_sccg_frozen"]["stresses"][st_key]["paired_pred_mse_vs_E"]["p_value_vs_zero_t"]
            sec_pvals[s_id] = float(pv)
            sec_results[s_id] = prim_res["arms"]["G_sccg_frozen"]["stresses"][st_key]
        else:
            s_fams = list(range(int(s_cfg["family_start"]), int(s_cfg["family_end"]) + 1))
            req_st = ("double",) if s_cfg.get("also_test_two_loss") else ()
            s_res = load_validated_stage_result(
                part_dir,
                stage_id=s_id,
                decl_sha256=decl_sha256,
                bank=s_cfg["bank"],
                profile=s_cfg["profile"],
                expected_families=s_fams,
                margin=float(s_cfg["practical_mse_margin_mha2"]),
                run_stresses=bool(s_cfg.get("run_stresses", False)),
                candidate_config=decl["candidate"],
                plan_omega_mode=plan_omega_mode,
                required_stresses=req_st,
            )
            sec_results[s_id] = s_res
            sec_pvals[s_id] = float(
                s_res["arms"]["G_sccg_frozen"]["paired_bank_root_mse"]["p_value_vs_margin_t"]
            )
            if s_cfg.get("also_test_two_loss"):
                sec_pvals[f"{s_id}__two_loss"] = float(
                    s_res["arms"]["G_sccg_frozen"]["stresses"]["double"]["paired_pred_mse_vs_E"]["p_value_vs_zero_t"]
                )

    holm = holm_bonferroni(sec_pvals)

    g_arm = prim_res["arms"]["G_sccg_frozen"]
    e_arm = prim_res["arms"]["E_both_full"]
    gates_cfg = decl["safety_gates"]
    gates_eval = dict(
        primary_mse_all_ucls=bool(g_arm["paired_bank_root_mse"]["passes_all_ucls"]),
        den_failures_ok=bool(g_arm["den_failures"] <= int(gates_cfg["max_den_failures"])),
        width_narrower_ok=bool(g_arm["mean_width"] < e_arm["mean_width"]),
        coverage_floor_ok=bool(g_arm["root_coverage"] >= float(gates_cfg["min_primary_root_coverage"])),
        two_loss_better_ok=bool(
            g_arm["stresses"]["double"]["rmse"] < e_arm["stresses"]["double"]["rmse"]
        ),
        coherent_phase_safe_ok=bool(
            abs(
                g_arm["stresses"]["pair_coh_0"]["mean_shift"]
                - g_arm["stresses"]["pair_coh_pi"]["mean_shift"]
            )
            < float(gates_cfg["max_coherent_phase_diff_mha"])
        ),
    )
    gates_eval["ALL_PRIMARY_GATES_PASSED"] = all(gates_eval.values())

    out = dict(
        declaration_path=str(declaration_path),
        declaration_sha256=decl_sha256,
        plan_omega_mode=plan_omega_mode,
        declaration=decl,
        primary_result=prim_res,
        primary_gates=gates_eval,
        secondary_results=sec_results,
        secondary_holm_bonferroni=holm,
    )
    if output_path is not None:
        output_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return out


def _write_stage_part(
    part_dir: Path,
    *,
    stage_id: str,
    decl_sha256: str,
    bank: str,
    profile: str,
    all_fams: list[int],
    cand_cfg: dict[str, Any],
    margin: float,
    run_stresses: bool,
    shard: int,
    n_shards: int,
    plan_omega_mode: str,
) -> Path:
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    if not (0 <= shard < n_shards):
        raise ValueError(f"shard={shard} out of range for n_shards={n_shards}")
    if n_shards > 1:
        s_fams = all_fams[shard::n_shards]
        out_file = part_dir / f"sccg_rp08_part_{stage_id}_sh{shard}of{n_shards}.json"
    else:
        s_fams = all_fams
        out_file = part_dir / f"sccg_rp08_part_{stage_id}.json"

    res = run_confirmatory_cohort(
        bank,
        profile,
        s_fams,
        cand_cfg,
        margin=margin,
        run_stresses=run_stresses,
        plan_omega_mode=plan_omega_mode,
    )
    res["_provenance"] = build_stage_provenance(
        declaration_sha256=decl_sha256,
        stage=stage_id,
        bank=bank,
        profile=profile,
        expected_families=all_fams,
        shard_families=s_fams,
        shard_index=shard,
        n_shards=n_shards,
        margin=margin,
        run_stresses=run_stresses,
        candidate_config=cand_cfg,
        plan_omega_mode=plan_omega_mode,
    )
    if n_shards == 1:
        res.pop("_raw_rows", None)
        res.pop("_raw_tel", None)
    out_file.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(f"Saved {out_file} ({res['elapsed_s']}s, N={len(s_fams)})", flush=True)
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--declaration",
        type=Path,
        default=Path("benchmarks/sccg_confirmatory_declaration.json"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/sccg_rp08_confirmatory.json"),
    )
    ap.add_argument(
        "--stage",
        choices=("all", "primary", "S2_beh2_boston_16M", "S3_lih_guadalupe_16M", "finalize"),
        default="all",
    )
    ap.add_argument("--part-dir", type=Path, default=Path("benchmarks"))
    ap.add_argument("--shard", type=int, default=0, help="0-indexed shard id (only used if --n-shards > 1)")
    ap.add_argument("--n-shards", type=int, default=1, help="Split cohort families across N shards")
    ap.add_argument(
        "--plan-omega-mode",
        choices=VALID_PLAN_OMEGA_MODES,
        default="zero",
        help="Measurement-only planning omega policy ('zero' or 'pilot'; exact_v is never used in planning)",
    )
    args = ap.parse_args()

    decl_bytes = args.declaration.read_bytes()
    decl_sha256 = hashlib.sha256(decl_bytes).hexdigest()
    decl = json.loads(decl_bytes.decode("utf-8"))
    prim = decl["primary"]

    if args.stage in ("all", "primary"):
        prim_fams = list(range(int(prim["family_start"]), int(prim["family_end"]) + 1))
        _write_stage_part(
            args.part_dir,
            stage_id="primary",
            decl_sha256=decl_sha256,
            bank=prim["bank"],
            profile=prim["profile"],
            all_fams=prim_fams,
            cand_cfg=decl["candidate"],
            margin=float(prim["practical_mse_margin_mha2"]),
            run_stresses=True,
            shard=args.shard if args.stage == "primary" else 0,
            n_shards=args.n_shards if args.stage == "primary" else 1,
            plan_omega_mode=args.plan_omega_mode,
        )
        if args.stage == "primary":
            return

    for s_cfg in decl["secondary_claims"]:
        s_id = s_cfg["id"]
        if s_cfg["kind"] != "cohort":
            continue
        if args.stage in ("all", s_id):
            all_fams = list(range(int(s_cfg["family_start"]), int(s_cfg["family_end"]) + 1))
            _write_stage_part(
                args.part_dir,
                stage_id=s_id,
                decl_sha256=decl_sha256,
                bank=s_cfg["bank"],
                profile=s_cfg["profile"],
                all_fams=all_fams,
                cand_cfg=decl["candidate"],
                margin=float(s_cfg["practical_mse_margin_mha2"]),
                run_stresses=bool(s_cfg.get("run_stresses", False)),
                shard=args.shard if args.stage == s_id else 0,
                n_shards=args.n_shards if args.stage == s_id else 1,
                plan_omega_mode=args.plan_omega_mode,
            )
            if args.stage == s_id:
                return

    out = finalize_confirmatory_results(
        args.declaration,
        args.part_dir,
        output_path=args.output,
        plan_omega_mode=args.plan_omega_mode,
    )
    prim_res = out["primary_result"]
    gates_eval = out["primary_gates"]
    holm = out["secondary_holm_bonferroni"]

    print(
        f"\n=== RP-08 CONFIRMATORY PRIMARY: {prim['bank']} ({prim['profile']}, N={prim_res['n_families']}, plan_omega={args.plan_omega_mode}) ===",
        flush=True,
    )
    for arm_name in ("E_both_full", "G_sccg_frozen", "F_purez_hard2l"):
        a = prim_res["arms"][arm_name]
        p = a["paired_bank_root_mse"]
        print(
            f"  {arm_name:16s} +{a['mean_added']:5.1f} | rootRMSE={a['bank_root_rmse']:.4f} endRMSE={a['endpoint_only_rmse']:.4f} "
            f"W={a['mean_width']:.3f} cov={a['root_hits']}/{a['n']} ({100*a['root_coverage']:.1f}% CI={np.round(a['root_coverage_ci95'],3).tolist()}) "
            f"fail={a['den_failures']} | dMSE={p['mean_delta_mse']:+.5f} "
            f"UCL975(BCa/stud/t)=({p['ucl975_bca']:+.5f}/{p['ucl975_studentized']:+.5f}/{p['ucl975_paired_t']:+.5f})",
            flush=True,
        )
    print("  PRIMARY GATES:", json.dumps(gates_eval, indent=2), flush=True)
    print("  SECONDARY HOLM-BONFERRONI:", json.dumps(holm, indent=2), flush=True)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
