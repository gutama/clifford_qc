"""RP-08 untouched confirmatory evaluation with BCa/studentized/t UCLs, safety gates, and Holm-Bonferroni."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import norm
from scipy.stats import t as student_t

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_beh2_stresses,
    build_reader_aggregation,
    evaluate_general,
    evaluate_stresses,
    load_bank_state,
    moments_for_readers,
    pad_target,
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


def run_confirmatory_cohort(
    bank_name: str,
    profile: str,
    families: list[int],
    cand_cfg: dict[str, Any],
    *,
    margin: float,
    run_stresses: bool = False,
) -> dict[str, Any]:
    """Run frozen comparator (E_both_full) and frozen candidate (SCCG + oracle F reference) on untouched families."""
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
        omega = float(fam["exact_v"] - fam["shift"])
        noisy_stresses = (
            {k: fam["dist_fn"](p, fam["drift"]) for k, p in beh2_stresses.items()}
            if beh2_stresses is not None
            else None
        )

        # 1. Full-pilot comparator E_both_full
        cov_e, jac_e, wid_e = moments_for_readers(est, prob_full, factor, t_m, t_s, t_l, sz_full)
        st_e = build_qp_state(cov_e, wid_e, pen_full, counts, jac_e, b_e, r1, cal_weight=1.0, q_b=q_e)
        if q_e is None:
            q_e = st_e.q_b
        w_e_g = list(np.split(st_e.w0, st_e.cuts))
        ev_e = evaluate_general(
            est, w_e_g, t_m, t_s, t_l, fam["const"],
            fam["dirty_law"], fam["clean_law"], counts,
            fam["shift"], bank.root, fam["exact_v"], fam["hist"],
        )
        w_e_infl = st_e.w0[:, 0] - omega * st_e.w0[:, 1]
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
        rows_e.append(ev_e)

        # 2. Frozen primary candidate: SCCG per committed declaration
        use_split = bool(cand_cfg["split_pilot"])
        res_g = run_sccg_path(
            eb, est, factor,
            prob_fit if use_split else prob_full,
            sz_fit if use_split else sz_full,
            counts,
            pen_split if use_split else pen_full,
            fam["target"], fam["const"],
            omega=omega,
            pool=str(cand_cfg["pool"]),
            method="sccg",
            max_added=int(cand_cfg["max_added"]),
            batch_size=int(cand_cfg["batch_size"]),
            allow_blocks=bool(cand_cfg["allow_blocks"]),
            hard_two_loss=bool(cand_cfg["hard_two_loss"]),
            rel_gain_tol=float(cand_cfg["rel_gain_tol"]),
            seed=fam_id + 9000,
            val_est=est if use_split else None,
            val_factor=factor if use_split else None,
            prob_val=prob_val if use_split else None,
            pilot_counts_val=sz_val if use_split else None,
        )
        sn_g = snapshot_best_val(res_g["path"]) if use_split else res_g["path"][-1]
        ev_g = eval_path_snapshot(sn_g, res_g, fam, bank)
        ev_g["family"] = fam_id
        if noisy_stresses is not None:
            ev_g["stresses"] = evaluate_stresses(
                ev_g["tables"], fam["const"], counts, fam["shift"], bank.root,
                ev_g["error"] - ev_g["loss"], noisy_stresses,
            )
        ev_g.pop("tables", None)
        rows_g.append(ev_g)
        tel_g.append(
            dict(
                family=fam_id,
                elapsed_s=res_g["elapsed_s"],
                seed_added=res_g["seed_added"],
                added_selected=int(sn_g["added"]),
                block_accepts=res_g["block_accepts"],
                prune_rate=res_g["prune_rate"],
            )
        )

        # 3. Direct oracle reference F_purez_hard2l (full pilot) for transparency
        cov_f, jac_f, wid_f = moments_for_readers(est, prob_full, factor, pz_m, pz_s, pz_l, sz_full)
        st_f = build_qp_state(cov_f, wid_f, pen_full, counts, jac_f, b_f, r2, cal_weight=1.0, q_b=q_f)
        if q_f is None:
            q_f = st_f.q_b
        w_f_g = list(np.split(st_f.w0, st_f.cuts))
        ev_f = evaluate_general(
            est, w_f_g, pz_m, pz_s, pz_l, fam["const"],
            fam["dirty_law"], fam["clean_law"], counts,
            fam["shift"], bank.root, fam["exact_v"], fam["hist"],
        )
        w_f_infl = st_f.w0[:, 0] - omega * st_f.w0[:, 1]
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
        rows_f.append(ev_f)

    return dict(
        bank=bank_name,
        profile=profile,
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


def merge_confirmatory_shards(shards: list[dict[str, Any]], *, margin: float) -> dict[str, Any]:
    """Merge disjoint family shards into one exact full-cohort confirmatory result."""
    rows_e = [r for sh in shards for r in sh["_raw_rows"]["E_both_full"]]
    rows_g = [r for sh in shards for r in sh["_raw_rows"]["G_sccg_frozen"]]
    rows_f = [r for sh in shards for r in sh["_raw_rows"]["F_purez_hard2l"]]
    tel_g = [t_r for sh in shards for t_r in sh["_raw_tel"]]
    fams = [r["family"] for r in rows_e]
    verify_disjoint_families(fams)
    order = np.argsort(fams)
    rows_e = [rows_e[i] for i in order]
    rows_g = [rows_g[i] for i in order]
    rows_f = [rows_f[i] for i in order]
    tel_g = [tel_g[i] for i in order]
    stress_names = sorted(rows_e[0]["stresses"].keys()) if "stresses" in rows_e[0] else None
    return dict(
        bank=shards[0]["bank"],
        profile=shards[0]["profile"],
        families=[rows_e[0]["family"], rows_e[-1]["family"]],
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


def main():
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
    args = ap.parse_args()

    decl_bytes = args.declaration.read_bytes()
    decl_sha256 = hashlib.sha256(decl_bytes).hexdigest()
    decl = json.loads(decl_bytes.decode("utf-8"))
    prim = decl["primary"]
    prim_file = args.part_dir / "sccg_rp08_part_primary.json"

    if args.stage in ("all", "primary"):
        prim_fams = list(range(int(prim["family_start"]), int(prim["family_end"]) + 1))
        prim_res = run_confirmatory_cohort(
            prim["bank"], prim["profile"], prim_fams, decl["candidate"],
            margin=float(prim["practical_mse_margin_mha2"]),
            run_stresses=True,
        )
        prim_res.pop("_raw_rows", None)
        prim_res.pop("_raw_tel", None)
        prim_file.write_text(json.dumps(prim_res, indent=2, sort_keys=True) + "\n")
        print(f"Saved {prim_file} ({prim_res['elapsed_s']}s)", flush=True)
        if args.stage == "primary":
            return

    for s_cfg in decl["secondary_claims"]:
        s_id = s_cfg["id"]
        if s_cfg["kind"] != "cohort":
            continue
        if args.stage in ("all", s_id):
            all_fams = list(range(int(s_cfg["family_start"]), int(s_cfg["family_end"]) + 1))
            if args.n_shards > 1:
                s_fams = all_fams[args.shard :: args.n_shards]
                sf = args.part_dir / f"sccg_rp08_part_{s_id}_sh{args.shard}of{args.n_shards}.json"
            else:
                s_fams = all_fams
                sf = args.part_dir / f"sccg_rp08_part_{s_id}.json"
            s_res = run_confirmatory_cohort(
                s_cfg["bank"], s_cfg["profile"], s_fams, decl["candidate"],
                margin=float(s_cfg["practical_mse_margin_mha2"]),
                run_stresses=bool(s_cfg.get("run_stresses", False)),
            )
            if args.n_shards == 1:
                s_res.pop("_raw_rows", None)
                s_res.pop("_raw_tel", None)
            sf.write_text(json.dumps(s_res, indent=2, sort_keys=True) + "\n")
            print(f"Saved {sf} ({s_res['elapsed_s']}s, N={len(s_fams)})", flush=True)
            if args.stage == s_id:
                return

    # Finalize: assemble primary + all secondary receipts (merging shards if present) and apply Holm-Bonferroni
    prim_res = json.loads(prim_file.read_text())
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
            full_p = args.part_dir / f"sccg_rp08_part_{s_id}.json"
            if full_p.exists():
                s_res = json.loads(full_p.read_text())
            else:
                sh_files = sorted(args.part_dir.glob(f"sccg_rp08_part_{s_id}_sh*of*.json"))
                assert sh_files, f"missing part or shards for {s_id}"
                s_res = merge_confirmatory_shards(
                    [json.loads(p.read_text()) for p in sh_files],
                    margin=float(s_cfg["practical_mse_margin_mha2"]),
                )
                assert s_res["n_families"] == int(s_cfg["n_families"]), (
                    f"incomplete shard merge for {s_id}: {s_res['n_families']} != {s_cfg['n_families']}"
                )
                full_p.write_text(json.dumps(s_res, indent=2, sort_keys=True) + "\n")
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
        declaration_path=str(args.declaration),
        declaration_sha256=decl_sha256,
        declaration=decl,
        primary_result=prim_res,
        primary_gates=gates_eval,
        secondary_results=sec_results,
        secondary_holm_bonferroni=holm,
    )
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    print(f"\n=== RP-08 CONFIRMATORY PRIMARY: {prim['bank']} ({prim['profile']}, N={prim_res['n_families']}) ===", flush=True)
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
