"""RP-06 development statistical selection: SCCG vs G-controls, pilot splitting, epoch-2 transfer, and power."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_reader_aggregation,
    evaluate_general,
    load_bank_state,
    moments_for_readers,
    pad_target,
    simulate_family,
)
from benchmarks.sccg_greedy import run_sccg_path
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers


def paired_ci_summary(cand_sq: np.ndarray, base_sq: np.ndarray, seed: int = 20261220) -> dict[str, Any]:
    """Paired delta MSE with percentile bootstrap, BCa-style studentized/t UCL, and power estimate."""
    diff = np.asarray(cand_sq, dtype=float) - np.asarray(base_sq, dtype=float)
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(4000, n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # Paired t one-sided 97.5% UCL (matches upper limit of two-sided 95% t-CI)
    from scipy.stats import t as student_t

    t_crit = float(student_t.ppf(0.975, df=max(n - 1, 1)))
    t_ucl = mean + t_crit * se
    # Power estimate for N needed so one-sided 97.5% UCL < -margin (at margin = 0.5 * |mean|)
    z_req = 1.959963984540054 + 2.3263478740408408  # 97.5% one-sided + 99% power
    n_99_zero = int(math.ceil((z_req * sd / abs(mean)) ** 2)) if abs(mean) > 1e-12 else 9999
    n_99_half = int(math.ceil((z_req * sd / (0.5 * abs(mean))) ** 2)) if abs(mean) > 1e-12 else 9999
    return dict(
        mean=mean,
        sd=sd,
        se=se,
        boot_ci95=[float(lo), float(hi)],
        t_ucl975=float(t_ucl),
        n_for_99pct_power_vs_0=n_99_zero,
        n_for_99pct_power_vs_half_effect=n_99_half,
    )


def eval_path_snapshot(
    snap: dict[str, Any],
    res_path: dict[str, Any],
    fam: dict[str, Any],
    bank: Any,
) -> dict[str, Any]:
    """Evaluate a snapshot from run_sccg_path on the locked endpoint AND independent cal Epoch 2."""
    n_g = len(res_path["masks_all"])
    act = snap["active_masks"]
    m_g = [res_path["masks_all"][g][act[g]] for g in range(n_g)]
    s_g = [res_path["signs_all"][g][act[g]] for g in range(n_g)]
    l_g = [res_path["loc_all"][g][act[g]] for g in range(n_g)]
    sizes = [len(x) for x in m_g]
    cuts = np.cumsum(sizes)[:-1]
    w_by_g = list(np.split(snap["w_rd"], cuts))

    ev = evaluate_general(
        fam["est"], w_by_g, m_g, s_g, l_g, fam["const"],
        fam["dirty_law"], fam["clean_law"], fam["counts"],
        fam["shift"], bank.root, fam["exact_v"], fam["hist"],
    )
    # Independent calibration epoch-2 variance on the exact same weights
    omega = float(fam["exact_v"] - fam["shift"])
    w_infl = snap["w_rd"][:, 0] - omega * snap["w_rd"][:, 1]
    _, jac_ep2, _ = moments_for_readers(
        fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], m_g, s_g, l_g, None
    )
    u_ep2 = np.vstack([j for j in jac_ep2 if len(j)])
    cal_ep2 = 1e6 * float(np.sum((w_infl @ u_ep2) ** 2))
    ev["cal_ep2"] = cal_ep2
    ev["added"] = int(snap["added"])
    ev["n_active"] = int(snap["n_active"])
    ev["obj_mha2"] = float(snap["obj_mha2"])
    ev["val_var_mha2"] = None if snap["val_var_mha2"] is None else float(snap["val_var_mha2"])
    return ev


def snapshot_at_cap(path: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    """Return the last snapshot in path with added <= cap."""
    chosen = path[0]
    for s in path:
        if s["added"] <= cap:
            chosen = s
    return chosen


def snapshot_best_val(path: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the single whole-path snapshot minimizing held-out validation variance."""
    scored = [s for s in path if s["val_var_mha2"] is not None]
    assert scored, "no validation scores recorded on path"
    return min(scored, key=lambda s: float(s["val_var_mha2"]))


def run_rp06_cohort(
    bank_name: str,
    profile: str,
    families: list[int],
    *,
    include_safe: bool = True,
    max_added: int = 120,
    batch_size: int = 10,
    caps: tuple[int, ...] = (20, 40, 60, 120),
) -> dict[str, Any]:
    """Run RP-06 development comparison across full/split incumbents, oracle F, SCCG, and G-controls."""
    t0 = time.monotonic()
    state, eb = load_bank_state(bank_name)
    bank = state[0]
    n_g = len(eb.target_idx)

    a_1l, n_sec1, n_l1 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False
    )
    a_2l, n_sec2, n_l2 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True
    )

    # Prebuild target and pure_z pool specs for direct E and F solves
    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    p_t = build_reader_aggregation(t_idx, len(eb.all_words))
    p_pz = build_reader_aggregation(pz_idx, len(eb.all_words))
    b_e = (a_1l @ p_t).tocsr()
    b_f = (a_2l @ p_pz).tocsr()
    q_b_e = q_b_f = None

    arm_rows: dict[str, list[dict[str, Any]]] = {}
    telemetry: dict[str, list[dict[str, Any]]] = {
        "sccg_purez_full": [],
        "sccg_purez_split": [],
        "grad_purez_split": [],
        "rand_purez_split": [],
    }
    if include_safe:
        telemetry["sccg_safe_split"] = []

    def add_row(name: str, row: dict[str, Any]) -> None:
        arm_rows.setdefault(name, []).append(row)

    for fam_id in families:
        fam = simulate_family(state, bank_name, fam_id, profile=profile, extra_cal_epoch=True)
        est, factor = fam["est"], fam["factor"]
        counts = fam["counts"]
        h_full = fam["h_full"]
        sizes_full = h_full.sum(1)
        prob_full = h_full / sizes_full[:, None]
        pen_full = ridge(bank.sizes, sizes_full)

        # Exact 1.96M + 1.96M pilot split (same split for all split arms and controls!)
        h_fit, h_val = fam["h_half1"], fam["h_half2"]
        sizes_fit = h_fit.sum(1)
        sizes_val = h_val.sum(1)
        prob_fit = h_fit / sizes_fit[:, None]
        prob_val = h_val / sizes_val[:, None]
        pen_split = ridge(bank.sizes, sizes_fit)

        target_pad = pad_target(fam["target"], len(eb.all_words))
        rhs_1l = ambient_rhs(a_1l, n_sec1, n_l1, target_pad, fam["const"])
        rhs_2l = ambient_rhs(a_2l, n_sec2, n_l2, target_pad, fam["const"])
        eval_omega = float(fam["exact_v"] - fam["shift"])
        plan_omega = 0.0

        # 1. Full-pilot and split-pilot Arm E incumbents
        for tag, prob_u, sc_u, pen_u in (
            ("E_both_full", prob_full, sizes_full, pen_full),
            ("E_both_split", prob_fit, sizes_fit, pen_split),
        ):
            cov_e, jac_e, wid_e = moments_for_readers(est, prob_u, factor, t_m, t_s, t_l, sc_u)
            st_e = build_qp_state(cov_e, wid_e, pen_u, counts, jac_e, b_e, rhs_1l, cal_weight=1.0, q_b=q_b_e)
            if q_b_e is None:
                q_b_e = st_e.q_b
            w_g = list(np.split(st_e.w0, st_e.cuts))
            ev = evaluate_general(
                est, w_g, t_m, t_s, t_l, fam["const"],
                fam["dirty_law"], fam["clean_law"], counts,
                fam["shift"], bank.root, fam["exact_v"], fam["hist"],
            )
            w_infl = st_e.w0[:, 0] - eval_omega * st_e.w0[:, 1]
            _, jac_ep2, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], t_m, t_s, t_l, None)
            u_ep2 = np.vstack([j for j in jac_ep2 if len(j)])
            ev["cal_ep2"] = 1e6 * float(np.sum((w_infl @ u_ep2) ** 2))
            ev["added"] = 0
            ev["n_active"] = st_e.n_readers
            ev["obj_mha2"] = 2e6 * float(st_e.obj_quad[0])  # note: R only, compute infl obj below
            add_row(tag, ev)

        # 2. Direct Oracle F_purez_hard2l (full pilot & split pilot)
        f_obj_full = 0.0
        for tag, prob_u, sc_u, pen_u in (
            ("F_purez_hard2l_full", prob_full, sizes_full, pen_full),
            ("F_purez_hard2l_split", prob_fit, sizes_fit, pen_split),
        ):
            t_f0 = time.monotonic()
            cov_f, jac_f, wid_f = moments_for_readers(est, prob_u, factor, pz_m, pz_s, pz_l, sc_u)
            st_f = build_qp_state(cov_f, wid_f, pen_u, counts, jac_f, b_f, rhs_2l, cal_weight=1.0, q_b=q_b_f)
            if q_b_f is None:
                q_b_f = st_f.q_b
            f_time = time.monotonic() - t_f0
            w_g = list(np.split(st_f.w0, st_f.cuts))
            ev = evaluate_general(
                est, w_g, pz_m, pz_s, pz_l, fam["const"],
                fam["dirty_law"], fam["clean_law"], counts,
                fam["shift"], bank.root, fam["exact_v"], fam["hist"],
            )
            w_infl = st_f.w0[:, 0] - eval_omega * st_f.w0[:, 1]
            _, jac_ep2, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], pz_m, pz_s, pz_l, None)
            u_ep2 = np.vstack([j for j in jac_ep2 if len(j)])
            ev["cal_ep2"] = 1e6 * float(np.sum((w_infl @ u_ep2) ** 2))
            ev["added"] = st_f.n_readers - int(sum(len(x) for x in t_idx))
            ev["n_active"] = st_f.n_readers
            ev["elapsed_s"] = round(f_time, 3)
            # Compute planning objective at F_purez_hard2l_full for gain-recovery ratio
            if tag == "F_purez_hard2l_full":
                st_fi = build_qp_state(
                    cov_f, wid_f, pen_u, counts, jac_f, b_f, rhs_2l[:, 0] - plan_omega * rhs_2l[:, 1],
                    cal_weight=1.0, q_b=q_b_f,
                )
                f_obj_full = 2e6 * float(st_fi.obj_quad[0])
                ev["obj_mha2"] = f_obj_full
            add_row(tag, ev)

        # 3. SCCG pure_z hard2l on FULL pilot (track peak memory on first family)
        measure_mem = (fam_id == families[0])
        if measure_mem:
            tracemalloc.start()
        res_full = run_sccg_path(
            eb, est, factor, prob_full, sizes_full, counts, pen_full,
            fam["target"], fam["const"], omega=plan_omega, pool="pure_z", method="sccg",
            max_added=max_added, batch_size=batch_size, allow_blocks=True, hard_two_loss=True,
            seed=fam_id,
        )
        peak_mb_full = tracemalloc.get_traced_memory()[1] / (1024 * 1024) if measure_mem else None
        if measure_mem:
            tracemalloc.stop()

        obj0 = res_full["path"][0]["obj_mha2"]
        denom_gain = max(obj0 - f_obj_full, 1e-12)
        gain_rec_caps = {}
        for c in caps:
            sn = snapshot_at_cap(res_full["path"], c)
            add_row(f"G_sccg_pz_full_c{c}", eval_path_snapshot(sn, res_full, fam, bank))
            gain_rec_caps[str(c)] = float((obj0 - sn["obj_mha2"]) / denom_gain)
        telemetry["sccg_purez_full"].append(
            dict(
                family=fam_id,
                elapsed_s=res_full["elapsed_s"],
                seed_added=res_full["seed_added"],
                added=res_full["added"],
                block_accepts=res_full["block_accepts"],
                prune_rate=res_full["prune_rate"],
                peak_mb=peak_mb_full,
                gain_recovery_vs_F=gain_rec_caps,
            )
        )

        # 4. Split-pilot SCCG + fair G-controls (grad_only, random_feasible) on pure_z + hard2l
        for m_key, m_name, prefix in (
            ("sccg_purez_split", "sccg", "G_sccg_pz_split"),
            ("grad_purez_split", "grad_only", "G_grad_pz_split"),
            ("rand_purez_split", "random_feasible", "G_rand_pz_split"),
        ):
            res_sp = run_sccg_path(
                eb, est, factor, prob_fit, sizes_fit, counts, pen_split,
                fam["target"], fam["const"], omega=plan_omega, pool="pure_z", method=m_name,
                max_added=max_added, batch_size=batch_size, allow_blocks=True, hard_two_loss=True,
                seed=fam_id + 777,
                val_est=est, val_factor=factor, prob_val=prob_val, pilot_counts_val=sizes_val,
            )
            # Evaluate at matched caps AND at validation-selected snapshot!
            for c in caps:
                sn = snapshot_at_cap(res_sp["path"], c)
                add_row(f"{prefix}_c{c}", eval_path_snapshot(sn, res_sp, fam, bank))
            sn_val = snapshot_best_val(res_sp["path"])
            add_row(f"{prefix}_val", eval_path_snapshot(sn_val, res_sp, fam, bank))
            telemetry[m_key].append(
                dict(
                    family=fam_id,
                    elapsed_s=res_sp["elapsed_s"],
                    seed_added=res_sp["seed_added"],
                    added_final=res_sp["added"],
                    added_val_selected=int(sn_val["added"]),
                    block_accepts=res_sp["block_accepts"],
                    prune_rate=res_sp["prune_rate"],
                )
            )

        # 5. Split-pilot SCCG on coherence_safe + hard2l (BeH2 only)
        if include_safe:
            if measure_mem:
                tracemalloc.start()
            res_sf = run_sccg_path(
                eb, est, factor, prob_fit, sizes_fit, counts, pen_split,
                fam["target"], fam["const"], omega=plan_omega, pool="coherence_safe", method="sccg",
                max_added=max_added, batch_size=batch_size, allow_blocks=True, hard_two_loss=True,
                seed=fam_id + 999,
                val_est=est, val_factor=factor, prob_val=prob_val, pilot_counts_val=sizes_val,
            )
            peak_mb_sf = tracemalloc.get_traced_memory()[1] / (1024 * 1024) if measure_mem else None
            if measure_mem:
                tracemalloc.stop()
            for c in (40, 120):
                sn = snapshot_at_cap(res_sf["path"], c)
                add_row(f"G_sccg_safe_split_c{c}", eval_path_snapshot(sn, res_sf, fam, bank))
            sn_val = snapshot_best_val(res_sf["path"])
            add_row("G_sccg_safe_split_val", eval_path_snapshot(sn_val, res_sf, fam, bank))
            telemetry["sccg_safe_split"].append(
                dict(
                    family=fam_id,
                    elapsed_s=res_sf["elapsed_s"],
                    seed_added=res_sf["seed_added"],
                    added_val_selected=int(sn_val["added"]),
                    block_accepts=res_sf["block_accepts"],
                    prune_rate=res_sf["prune_rate"],
                    peak_mb=peak_mb_sf,
                )
            )

    # Summarize all arms vs full-pilot incumbent E_both_full
    e_sq_samp = np.array([r["draw"] ** 2 for r in arm_rows["E_both_full"]])
    e_sq_pred = np.array([r["mse"] for r in arm_rows["E_both_full"]])

    summary: dict[str, Any] = {}
    for name, rows in arm_rows.items():
        dr = np.array([r["draw"] for r in rows])
        de = np.array([r["draw_endpoint"] for r in rows])
        sel = np.array([r["selection_error"] for r in rows])
        sq_s = dr ** 2
        sq_p = np.array([r["mse"] for r in rows])
        summary[name] = dict(
            n=len(rows),
            mean_added=float(np.mean([r["added"] for r in rows])),
            mean_n_active=float(np.mean([r["n_active"] for r in rows])),
            shot_var=float(np.mean([r["shot"] for r in rows])),
            cal_var=float(np.mean([r["cal"] for r in rows])),
            cal_ep2_var=float(np.mean([r["cal_ep2"] for r in rows])),
            pred_rmse=float(np.sqrt(np.mean(sq_p))),
            sampled_rmse=float(np.sqrt(np.mean(sq_s))),
            endpoint_rmse=float(np.sqrt(np.mean(de ** 2))),
            mean_bias=float(np.mean(dr)),
            p90_abs_err=float(np.quantile(np.abs(dr), 0.90)),
            max_abs_err=float(np.max(np.abs(dr))),
            mean_width=float(np.mean([2.0 * r["half_width"] for r in rows])),
            root_hits=int(sum(1 for r in rows if r["covered_root"])),
            sel_hits=int(sum(1 for r in rows if r["covered_sel"])),
            den_failures=int(sum(1 for r in rows if r["draw_failed"] or r["pop_failed"])),
            mean_sel_sq=float(np.mean(sel ** 2)),
            cross_sel_end=float(2.0 * np.mean(sel * de)),
            delta_sampled_mse_vs_E=paired_ci_summary(sq_s, e_sq_samp),
            delta_pred_mse_vs_E=paired_ci_summary(sq_p, e_sq_pred),
        )

    # Aggregate telemetry
    tel_summary: dict[str, Any] = {}
    for k, vals in telemetry.items():
        if not vals:
            continue
        ts: dict[str, Any] = dict(
            mean_elapsed_s=float(np.mean([v["elapsed_s"] for v in vals])),
            mean_prune_rate=float(np.mean([v["prune_rate"] for v in vals])),
            mean_block_accepts=float(np.mean([v["block_accepts"] for v in vals])),
            mean_seed_added=float(np.mean([v["seed_added"] for v in vals])),
        )
        if "added_val_selected" in vals[0]:
            ts["mean_added_val_selected"] = float(np.mean([v["added_val_selected"] for v in vals]))
        if "peak_mb" in vals[0] and vals[0]["peak_mb"] is not None:
            ts["peak_mb_fam0"] = round(float(vals[0]["peak_mb"]), 2)
        if "gain_recovery_vs_F" in vals[0]:
            ts["mean_gain_recovery_vs_F"] = {
                ck: float(np.mean([v["gain_recovery_vs_F"][ck] for v in vals]))
                for ck in vals[0]["gain_recovery_vs_F"]
            }
        tel_summary[k] = ts

    return dict(
        bank=bank_name,
        profile=profile,
        families=families,
        elapsed_s=round(time.monotonic() - t0, 2),
        n_settings=n_g,
        summary=summary,
        telemetry=tel_summary,
    )


def print_cohort(rec: dict[str, Any]) -> None:
    print(
        f"\n=== RP-06 {rec['bank']} ({rec['profile']}, {len(rec['families'])} dev fams, {rec['elapsed_s']}s) ===",
        flush=True,
    )
    for name, s in rec["summary"].items():
        ds = s["delta_sampled_mse_vs_E"]
        print(
            f"  {name:24s} +{s['mean_added']:5.1f} | shot={s['shot_var']:.4f} cal1={s['cal_var']:.4f} "
            f"cal2={s['cal_ep2_var']:.4f} | pRMSE={s['pred_rmse']:.4f} sRMSE={s['sampled_rmse']:.4f} "
            f"W={s['mean_width']:.3f} hit={s['root_hits']:2d}/{s['n']} | "
            f"dSMSE={ds['mean']:+.5f} [{ds['boot_ci95'][0]:+.5f},{ds['boot_ci95'][1]:+.5f}] N99={ds['n_for_99pct_power_vs_half_effect']}",
            flush=True,
        )
    print("  Telemetry:", json.dumps(rec["telemetry"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/sccg_rp06_dev.json"))
    ap.add_argument("--cohort", choices=("all", "beh2_guadalupe", "beh2_boston", "lih_guadalupe"), default="all")
    ap.add_argument("--n-beh2", type=int, default=20)
    ap.add_argument("--n-lih", type=int, default=10)
    args = ap.parse_args()

    out: dict[str, Any] = json.loads(args.output.read_text()) if args.output.exists() else {}
    if args.cohort in ("all", "beh2_guadalupe"):
        out["beh2_guadalupe"] = run_rp06_cohort(
            "beh2", "guadalupe", list(range(2000, 2000 + args.n_beh2)), include_safe=True
        )
        print_cohort(out["beh2_guadalupe"])

    if args.cohort in ("all", "beh2_boston"):
        out["beh2_boston"] = run_rp06_cohort(
            "beh2", "boston", list(range(2000, 2000 + args.n_beh2)), include_safe=True
        )
        print_cohort(out["beh2_boston"])

    if args.cohort in ("all", "lih_guadalupe"):
        out["lih_guadalupe"] = run_rp06_cohort(
            "lih", "guadalupe", list(range(2000, 2000 + args.n_lih)),
            include_safe=False, max_added=120, batch_size=20, caps=(20, 40, 80, 120),
        )
        print_cohort(out["lih_guadalupe"])

    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
