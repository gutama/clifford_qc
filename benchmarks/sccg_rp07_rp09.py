"""RP-07 (budget curves & Neyman count reallocation) and RP-09 (LiH, H4, H2O, correlated & Hubbard transfer)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from benchmarks import run_mixed_channel as t
from benchmarks.check_h2o_naive_baseline import pauli_operator
from benchmarks.h2o_contrast_trials import proportional
from benchmarks.h2o_pooled_design import Bank, DECL, draw, old, ridge
from benchmarks.h2o_sector_split import restrictions
from benchmarks.h2o_spatial_refresh import location_hits, spatial_fit
from benchmarks.mixed_channel import apply, bits, calibration, channel, device, register, twirl_zz, zz_masks
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_expanded_bank,
    build_reader_aggregation,
    device_profile,
    evaluate_general,
    load_bank_state,
    moments_for_readers,
    pad_target,
    simulate_family,
    single_loss_states,
    two_loss_states,
)
from benchmarks.sccg_greedy import run_sccg_path
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import extended_rp01_summary, select_pool_readers
from benchmarks.sccg_rp06_dev import eval_path_snapshot, paired_ci_summary, snapshot_best_val
from benchmarks.sector_pilot import blocks
from clifford_qc.models.lattice import hubbard
from paper_calibrated_subspace.cancellation import features
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.oracle import law
from paper_calibrated_subspace.review_stress import amplitudes


def _summarize_arm_rows(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]]) -> dict[str, Any]:
    dr = np.array([r["draw"] for r in rows])
    de = np.array([r["draw_endpoint"] for r in rows])
    sel = np.array([r["selection_error"] for r in rows])
    sq_s = dr ** 2
    sq_p = np.array([r["mse"] for r in rows])
    base_s = np.array([r["draw"] ** 2 for r in base_rows])
    base_p = np.array([r["mse"] for r in base_rows])
    out = dict(
        n=len(rows),
        shot_var=float(np.mean([r["shot"] for r in rows])),
        cal_var=float(np.mean([r["cal"] for r in rows])),
        cal_ep2_var=float(np.mean([r["cal_ep2"] for r in rows])) if "cal_ep2" in rows[0] else None,
        pred_rmse=float(np.sqrt(np.mean(sq_p))),
        sampled_rmse=float(np.sqrt(np.mean(sq_s))),
        endpoint_rmse=float(np.sqrt(np.mean(de ** 2))),
        mean_bias=float(np.mean(dr)),
        mean_loss=float(np.mean([r["loss"] for r in rows])),
        mean_width=float(np.mean([2.0 * r["half_width"] for r in rows])),
        root_hits=int(sum(1 for r in rows if r["covered_root"])),
        sel_hits=int(sum(1 for r in rows if r["covered_sel"])),
        den_failures=int(sum(1 for r in rows if r["draw_failed"] or r["pop_failed"])),
        mean_sel_sq=float(np.mean(sel ** 2)),
        cross_sel_end=float(2.0 * np.mean(sel * de)),
        delta_sampled_mse_vs_E=paired_ci_summary(sq_s, base_s),
        delta_pred_mse_vs_E=paired_ci_summary(sq_p, base_p),
    )
    if "two_loss_rmse" in rows[0]:
        out["two_loss_rmse"] = float(np.sqrt(np.mean([r["two_loss_rmse"] ** 2 for r in rows])))
        out["two_loss_abs_shift"] = float(np.mean([abs(r["two_loss_shift"]) for r in rows]))
    if "elapsed_s" in rows[0]:
        out["mean_elapsed_s"] = float(np.mean([r["elapsed_s"] for r in rows]))
    return out


# ---------------------------------------------------------------------------
# PART 1: RP-07 Budget Curves (6..64M) & Neyman Count Reallocation (16M)
# ---------------------------------------------------------------------------

def run_rp07_budget_and_realloc(families: list[int]) -> dict[str, Any]:
    """Verify actual budget curves (6..64M) and 3-iter Neyman count reallocation at 16M on BeH2."""
    t0 = time.monotonic()
    state, eb = load_bank_state("beh2")
    bank = state[0]
    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)

    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
    b_f = (a2 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
    q_b_e = q_b_f = None

    out: dict[str, Any] = {}
    for profile in ("guadalupe", "boston"):
        budgets_data: dict[str, dict[str, list[dict[str, Any]]]] = {
            str(b): {"E_both": [], "F_purez_hard2l": []} for b in t.BUDGETS
        }
        realloc_rows: dict[str, list[dict[str, Any]]] = {
            "E_fixed": [],
            "E_realloc": [],
            "F_fixed": [],
            "F_realloc": [],
        }

        for fam_id in families:
            fam = simulate_family(state, "beh2", fam_id, profile=profile, extra_cal_epoch=False)
            est, factor = fam["est"], fam["factor"]
            h_full = fam["h_full"]
            sizes = h_full.sum(1)
            prob = h_full / sizes[:, None]
            pen = ridge(bank.sizes, sizes)
            tpad = pad_target(fam["target"], len(eb.all_words))
            r1 = ambient_rhs(a1, ns1, nl1, tpad, fam["const"])
            r2 = ambient_rhs(a2, ns2, nl2, tpad, fam["const"])
            omega = float(fam["exact_v"] - fam["shift"])

            cov_e, jac_e, wid_e = moments_for_readers(est, prob, factor, t_m, t_s, t_l, sizes)
            cov_f, jac_f, wid_f = moments_for_readers(est, prob, factor, pz_m, pz_s, pz_l, sizes)

            # 1. Budget curves across 6, 8, 12, 16, 24, 32, 64M
            for bud in t.BUDGETS:
                h_b = fam["data"][f"observed_{bud}"].astype(np.int64)
                c_b = h_b.sum(1).astype(np.int64)
                for arm_name, cov_u, jac_u, wid_u, b_u, r_u, m_u, s_u, l_u, is_e in (
                    ("E_both", cov_e, jac_e, wid_e, b_e, r1, t_m, t_s, t_l, True),
                    ("F_purez_hard2l", cov_f, jac_f, wid_f, b_f, r2, pz_m, pz_s, pz_l, False),
                ):
                    st_u = build_qp_state(
                        cov_u, wid_u, pen, c_b, jac_u, b_u, r_u, cal_weight=1.0,
                        q_b=q_b_e if is_e else q_b_f,
                    )
                    if is_e and q_b_e is None:
                        q_b_e = st_u.q_b
                    elif (not is_e) and q_b_f is None:
                        q_b_f = st_u.q_b
                    w_g = list(np.split(st_u.w0, st_u.cuts))
                    ev = evaluate_general(
                        est, w_g, m_u, s_u, l_u, fam["const"],
                        fam["dirty_law"], fam["clean_law"], c_b,
                        fam["shift"], bank.root, fam["exact_v"], h_b,
                    )
                    ev["n_end"] = int(c_b.sum())
                    ev["n_tot"] = int(bud * 1_000_000)
                    budgets_data[str(bud)][arm_name].append(ev)

            # 2. Neyman count reallocation at 16M (3 alternating QP + allocation refits)
            c16 = fam["counts"].copy()
            n_end16 = int(c16.sum())
            n_g = len(c16)
            for tag_fix, tag_re, cov_u, jac_u, wid_u, b_u, r_u, m_u, s_u, l_u, q_u in (
                ("E_fixed", "E_realloc", cov_e, jac_e, wid_e, b_e, r1, t_m, t_s, t_l, q_b_e),
                ("F_fixed", "F_realloc", cov_f, jac_f, wid_f, b_f, r2, pz_m, pz_s, pz_l, q_b_f),
            ):
                # Fixed counts evaluation
                st_fix = build_qp_state(cov_u, wid_u, pen, c16, jac_u, b_u, r_u, cal_weight=1.0, q_b=q_u)
                ev_fix = evaluate_general(
                    est, list(np.split(st_fix.w0, st_fix.cuts)), m_u, s_u, l_u, fam["const"],
                    fam["dirty_law"], fam["clean_law"], c16,
                    fam["shift"], bank.root, fam["exact_v"], fam["hist"],
                )
                realloc_rows[tag_fix].append(ev_fix)

                # 3 alternating Neyman refits (recomputing QP objective after allocation changes!)
                c_cur = c16.copy()
                st_cur = st_fix
                for _ in range(3):
                    w_infl = st_cur.w0[:, 0] - omega * st_cur.w0[:, 1]
                    w_sp = np.split(w_infl, st_cur.cuts)
                    # Per-setting standard deviation sqrt(w_g^T (C_g + lam_g R_g) w_g)
                    s_std = np.empty(n_g, dtype=float)
                    for g_i in range(n_g):
                        q_raw = np.array(cov_u[g_i], dtype=float, copy=True)
                        q_raw.flat[:: len(q_raw) + 1] += float(pen[g_i]) * np.maximum(1.0, (wid_u[g_i] / 2.0) ** 2)
                        s_std[g_i] = math.sqrt(max(float(w_sp[g_i] @ q_raw @ w_sp[g_i]), 1e-18))
                    c_cur = 2 + proportional(s_std, n_end16 - 2 * n_g)
                    st_cur = build_qp_state(cov_u, wid_u, pen, c_cur, jac_u, b_u, r_u, cal_weight=1.0, q_b=q_u)

                rng_re = np.random.default_rng([20261221, fam_id, 0 if tag_re == "E_realloc" else 1])
                h_re = draw(fam["dirty_law"], c_cur, rng_re).astype(np.int64)
                ev_re = evaluate_general(
                    est, list(np.split(st_cur.w0, st_cur.cuts)), m_u, s_u, l_u, fam["const"],
                    fam["dirty_law"], fam["clean_law"], c_cur,
                    fam["shift"], bank.root, fam["exact_v"], h_re,
                )
                realloc_rows[tag_re].append(ev_re)

        # Summarize budget curves + realloc
        b_summary = {}
        for bud in t.BUDGETS:
            e_r = budgets_data[str(bud)]["E_both"]
            f_r = budgets_data[str(bud)]["F_purez_hard2l"]
            n_end_b = e_r[0]["n_end"]
            n_tot_b = e_r[0]["n_tot"]
            # Ratio of endpoint shot variance (f_shot) and total MSE ratio (f_tot)
            shot_e = float(np.mean([r["shot"] for r in e_r]))
            shot_f = float(np.mean([r["shot"] for r in f_r]))
            f_shot = shot_e / max(shot_f, 1e-12)
            # Naive shot-only theoretical savings formula (N_end/N_tot)*(1 - 1/f_shot)
            naive_sav = (n_end_b / n_tot_b) * (1.0 - 1.0 / f_shot)
            b_summary[str(bud)] = dict(
                n_end=n_end_b,
                n_tot=n_tot_b,
                end_frac=n_end_b / n_tot_b,
                shot_var_ratio_f=f_shot,
                naive_formula_savings=naive_sav,
                E_both=_summarize_arm_rows(e_r, e_r),
                F_purez_hard2l=_summarize_arm_rows(f_r, e_r),
            )

        re_summary = {
            k: _summarize_arm_rows(realloc_rows[k], realloc_rows["E_fixed"])
            for k in ("E_fixed", "E_realloc", "F_fixed", "F_realloc")
        }
        out[profile] = dict(budget_curves=b_summary, reallocation_16M=re_summary)

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out["families"] = families
    return out


# ---------------------------------------------------------------------------
# PART 2: RP-09 Transfer on LiH (Guadalupe & Boston) and H4 (Guadalupe)
# ---------------------------------------------------------------------------

def _two_loss_eval(
    bank: Any,
    fam: dict[str, Any],
    w_by_g: list[np.ndarray],
    m_g: list[np.ndarray],
    s_g: list[np.ndarray],
    l_g: list[np.ndarray],
    base_err: float,
) -> tuple[float, float]:
    """Evaluate 0.2% uniform two-electron-loss stress for any 8-qubit bank."""
    n = bank.n
    hf = int(bank.b["record"]["hf_index"])
    tl = two_loss_states(n, hf)
    p2 = np.zeros(1 << n, dtype=float)
    p2[tl] = 1.0 / len(tl)
    # Build two-loss noisy distribution via bank settings (same as build_beh2_stresses)
    probs_2l = []
    for s_obj in bank.b["settings"]:
        # Projective probabilities of computational-basis mixture p2 under Clifford setting s_obj!
        # Since p2 is diagonal in computational basis, simulate each basis state |x> in tl:
        p_mix = np.zeros(1 << n, dtype=float)
        for st_idx in tl:
            psi = np.zeros(1 << n, dtype=complex)
            psi[st_idx] = 1.0
            bank.sim.state = psi
            p_mix += bank.sim.probabilities(s_obj) / len(tl)
        probs_2l.append(p_mix)
    # Restore bank.sim.state
    bank.sim.state = bank.state
    raw_2l = np.array(probs_2l)
    src = 0.998 * fam["clean_law"] * 0.0  # build from raw prepared + 0.002 * raw_2l
    # Actually use clean bank.probs mixed with 0.002 * raw_2l through fam["dist_fn"]!
    law_2l = fam["dist_fn"](0.998 * bank.probs + 0.002 * raw_2l, fam["drift"])
    ev = evaluate_general(
        fam["est"], w_by_g, m_g, s_g, l_g, fam["const"],
        law_2l, fam["clean_law"], fam["counts"],
        fam["shift"], bank.root, fam["exact_v"], fam["hist"],
    )
    return float(math.sqrt(max(ev["mse"], 0.0))), float(ev["error"] - base_err)


def run_rp09_transfer_cohort(
    bank_name: str,
    profile: str,
    families: list[int],
    *,
    test_2loss_stress: bool = False,
    max_added: int = 120,
    batch_size: int = 20,
) -> dict[str, Any]:
    """Run RP-09 transfer on LiH or H4 (fresh families 2100-2119)."""
    t0 = time.monotonic()
    state, eb = load_bank_state(bank_name)
    bank = state[0]
    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)

    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    p_t = build_reader_aggregation(t_idx, len(eb.all_words))
    p_pz = build_reader_aggregation(pz_idx, len(eb.all_words))
    b_e = (a1 @ p_t).tocsr()
    b_f1 = (a1 @ p_pz).tocsr()
    b_f2 = (a2 @ p_pz).tocsr()
    q_e = q_f1 = q_f2 = None

    # Precompute pure 2-loss raw probabilities once for the bank (if requested)
    raw_2l: np.ndarray | None = None
    if test_2loss_stress:
        from benchmarks.noisy_readout_product import ProductReadoutSimulator

        tl = two_loss_states(bank.n, eb.hf)
        z0 = np.zeros(bank.n, dtype=float)
        raw_2l = np.zeros((len(bank.b["settings"]), 1 << bank.n), dtype=float)
        for st_idx in tl:
            psi_tl = np.zeros(1 << bank.n, dtype=complex)
            psi_tl[st_idx] = 1.0
            sim_tl = ProductReadoutSimulator(psi_tl, bank.n, z0, z0, p1=0.0, p2=0.0, routing=2.0)
            raw_2l += np.array([sim_tl.probabilities(s) for s in bank.b["settings"]]) / len(tl)

    arm_rows: dict[str, list[dict[str, Any]]] = {}
    sccg_tel: list[dict[str, Any]] = []

    def add_row(name: str, row: dict[str, Any]) -> None:
        arm_rows.setdefault(name, []).append(row)

    for fam_id in families:
        fam = simulate_family(state, bank_name, fam_id, profile=profile, extra_cal_epoch=True)
        est, factor = fam["est"], fam["factor"]
        counts = fam["counts"]
        h_full = fam["h_full"]
        sizes = h_full.sum(1)
        prob = h_full / sizes[:, None]
        pen = ridge(bank.sizes, sizes)
        h_fit, h_val = fam["h_half1"], fam["h_half2"]
        sz_fit, sz_val = h_fit.sum(1), h_val.sum(1)
        prob_fit, prob_val = h_fit / sz_fit[:, None], h_val / sz_val[:, None]
        pen_sp = ridge(bank.sizes, sz_fit)

        tpad = pad_target(fam["target"], len(eb.all_words))
        r1 = ambient_rhs(a1, ns1, nl1, tpad, fam["const"])
        r2 = ambient_rhs(a2, ns2, nl2, tpad, fam["const"])
        omega = float(fam["exact_v"] - fam["shift"])
        law_2l = fam["dist_fn"](0.998 * bank.probs + 0.002 * raw_2l, fam["drift"]) if raw_2l is not None else None

        def score_weights(
            w_rd: np.ndarray, cuts: np.ndarray, m_u: list[np.ndarray], s_u: list[np.ndarray], l_u: list[np.ndarray],
            elapsed: float,
        ) -> dict[str, Any]:
            w_g = list(np.split(w_rd, cuts))
            ev = evaluate_general(
                est, w_g, m_u, s_u, l_u, fam["const"],
                fam["dirty_law"], fam["clean_law"], counts,
                fam["shift"], bank.root, fam["exact_v"], fam["hist"],
            )
            w_infl = w_rd[:, 0] - omega * w_rd[:, 1]
            _, jac2, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], m_u, s_u, l_u, None)
            u2 = np.vstack([j for j in jac2 if len(j)])
            ev["cal_ep2"] = 1e6 * float(np.sum((w_infl @ u2) ** 2))
            ev["elapsed_s"] = round(elapsed, 3)
            if law_2l is not None:
                ev2 = evaluate_general(
                    est, w_g, m_u, s_u, l_u, fam["const"],
                    law_2l, fam["clean_law"], counts,
                    fam["shift"], bank.root, fam["exact_v"], fam["hist"],
                )
                ev["two_loss_rmse"] = float(math.sqrt(max(ev2["mse"], 0.0)))
                ev["two_loss_shift"] = float(ev2["error"] - ev["error"])
            return ev

        # Direct E_both, F_purez (1-loss), F_purez_hard2l (2-loss)
        ts = time.monotonic()
        cov_e, jac_e, wid_e = moments_for_readers(est, prob, factor, t_m, t_s, t_l, sizes)
        st_e = build_qp_state(cov_e, wid_e, pen, counts, jac_e, b_e, r1, cal_weight=1.0, q_b=q_e)
        if q_e is None:
            q_e = st_e.q_b
        add_row("E_both", score_weights(st_e.w0, st_e.cuts, t_m, t_s, t_l, time.monotonic() - ts))

        ts = time.monotonic()
        cov_p, jac_p, wid_p = moments_for_readers(est, prob, factor, pz_m, pz_s, pz_l, sizes)
        st_f1 = build_qp_state(cov_p, wid_p, pen, counts, jac_p, b_f1, r1, cal_weight=1.0, q_b=q_f1)
        if q_f1 is None:
            q_f1 = st_f1.q_b
        add_row("F_purez", score_weights(st_f1.w0, st_f1.cuts, pz_m, pz_s, pz_l, time.monotonic() - ts))

        ts = time.monotonic()
        st_f2 = build_qp_state(cov_p, wid_p, pen, counts, jac_p, b_f2, r2, cal_weight=1.0, q_b=q_f2)
        if q_f2 is None:
            q_f2 = st_f2.q_b
        add_row("F_purez_hard2l", score_weights(st_f2.w0, st_f2.cuts, pz_m, pz_s, pz_l, time.monotonic() - ts))

        # SCCG pure_z hard2l (split-pilot val-selected, measurement-only planning omega=0.0)
        res_g = run_sccg_path(
            eb, est, factor, prob_fit, sz_fit, counts, pen_sp,
            fam["target"], fam["const"], omega=0.0, pool="pure_z", method="sccg",
            max_added=max_added, batch_size=batch_size, allow_blocks=True, hard_two_loss=True,
            seed=fam_id + 333,
            val_est=est, val_factor=factor, prob_val=prob_val, pilot_counts_val=sz_val,
        )
        sn_val = snapshot_best_val(res_g["path"])
        ev_g = eval_path_snapshot(sn_val, res_g, fam, bank)
        ev_g["elapsed_s"] = res_g["elapsed_s"]
        if law_2l is not None:
            act = sn_val["active_masks"]
            mg = [res_g["masks_all"][g][act[g]] for g in range(len(act))]
            sg = [res_g["signs_all"][g][act[g]] for g in range(len(act))]
            lg = [res_g["loc_all"][g][act[g]] for g in range(len(act))]
            cuts_g = np.cumsum([len(x) for x in mg])[:-1]
            ev2 = evaluate_general(
                est, list(np.split(sn_val["w_rd"], cuts_g)), mg, sg, lg, fam["const"],
                law_2l, fam["clean_law"], counts,
                fam["shift"], bank.root, fam["exact_v"], fam["hist"],
            )
            ev_g["two_loss_rmse"] = float(math.sqrt(max(ev2["mse"], 0.0)))
            ev_g["two_loss_shift"] = float(ev2["error"] - ev_g["error"])
        add_row("G_sccg_pz_hard2l_split", ev_g)
        sccg_tel.append(
            dict(
                family=fam_id,
                elapsed_s=res_g["elapsed_s"],
                added_val=int(sn_val["added"]),
                prune_rate=res_g["prune_rate"],
                block_accepts=res_g["block_accepts"],
            )
        )

    summary = {k: _summarize_arm_rows(rows, arm_rows["E_both"]) for k, rows in arm_rows.items()}
    return dict(
        bank=bank_name,
        profile=profile,
        families=families,
        elapsed_s=round(time.monotonic() - t0, 2),
        summary=summary,
        sccg_telemetry=dict(
            mean_elapsed_s=float(np.mean([v["elapsed_s"] for v in sccg_tel])),
            mean_added_val=float(np.mean([v["added_val"] for v in sccg_tel])),
            mean_prune_rate=float(np.mean([v["prune_rate"] for v in sccg_tel])),
            mean_block_accepts=float(np.mean([v["block_accepts"] for v in sccg_tel])),
        ),
    )


# ---------------------------------------------------------------------------
# PART 3: RP-09 Correlated References (Native BeH2 corr_q20/q50 + 4-Site Hubbard)
# ---------------------------------------------------------------------------

def _compile_hubbard4_bank() -> tuple[Any, list[tuple[int, float]], np.ndarray, float]:
    """Compile 4-site half-filled Hubbard(t=1, U=4) measurement bank + exact Mott ground state."""
    mod = hubbard(4, t=1.0, U=4.0)
    terms = [(int(code), float(coeff.real)) for code, coeff in mod.hamiltonian.terms.items() if abs(coeff.real) > 1e-14]
    h = pauli_operator(8, terms)
    basis = blocks(8)[0]
    h_sec = h[np.ix_(basis, basis)]
    evals, evecs = np.linalg.eigh(h_sec)
    gs_sec = evecs[:, 0]
    order = np.argsort(-np.abs(gs_sec) ** 2)
    idx = [int(basis[k]) for k in order[:7]]
    small = h[np.ix_(idx, idx)]
    exact = (np.eye(len(idx)), small, float(np.linalg.eigvalsh(small)[0]), float(evals[0]), idx[0])
    occ = [q for q in range(8) if idx[0] & (1 << (7 - q))]
    data = dict(
        n_qubits=8,
        reference_occupied=occ,
        spin_ordering="interleaved",
        hamiltonian_terms=[[w, c, 0.0] for w, c in terms],
        packets=[dict(masks=[j], real_coefficients=[1.0]) for j in idx[1:]],
        basis_sha256=hashlib.sha256(json.dumps(idx).encode()).hexdigest(),
    )
    bank = Bank.__new__(Bank)
    bank.initialize(old.compile_bank(dict(DECL, system=dict(DECL["system"], id="hubbard4")), data, exact))
    # Full 256-dim exact Mott ground state vector
    psi_mott = np.zeros(1 << 8, dtype=complex)
    psi_mott[basis] = gs_sec
    return bank, terms, psi_mott, float(evals[0])


def _state_probabilities(bank: Any, psi: np.ndarray, loss_total: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean_probs, prepared_with_1loss_probs) for an arbitrary pure state psi in N_e sector."""
    from benchmarks.noisy_readout_product import ProductReadoutSimulator

    n = bank.n
    z0 = np.zeros(n, dtype=float)
    sim_clean = ProductReadoutSimulator(psi, n, z0, z0, p1=0.0, p2=0.0, routing=2.0)
    clean_p = np.array([sim_clean.probabilities(s) for s in bank.b["settings"]])
    # Single-electron annihilation mixture weighted by occupation probabilities of psi
    probs_x = np.abs(psi) ** 2
    loss_weights = np.zeros(1 << n, dtype=float)
    for x in np.flatnonzero(probs_x > 1e-14):
        occ_bits = [q for q in range(n) if int(x) & (1 << q)]
        if occ_bits:
            for q in occ_bits:
                loss_weights[int(x) ^ (1 << q)] += probs_x[x] / len(occ_bits)
    loss_weights /= max(loss_weights.sum(), 1e-15)
    loss_p = np.zeros_like(clean_p)
    for lx in np.flatnonzero(loss_weights > 1e-14):
        v_lx = np.zeros(1 << n, dtype=complex)
        v_lx[lx] = 1.0
        sim_l = ProductReadoutSimulator(v_lx, n, z0, z0, p1=0.0, p2=0.0, routing=2.0)
        loss_p += loss_weights[lx] * np.array([sim_l.probabilities(s) for s in bank.b["settings"]])
    prep_p = (1.0 - loss_total) * clean_p + loss_total * loss_p
    return clean_p, prep_p


def _hamiltonian_target(
    words: np.ndarray, h_terms: list[tuple[int, float]], shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact (target, const) for R = H - shift * I and D = I in the bank's target-word coordinates."""
    w_map = {int(w): i for i, w in enumerate(words)}
    target = np.zeros((len(words), 2), dtype=float)
    c0 = 0.0
    for code, coeff in h_terms:
        if code == 0:
            c0 += float(coeff)
        else:
            if code not in w_map:
                raise KeyError(f"Hamiltonian word {code} not covered by bank target words")
            target[w_map[code], 0] += float(coeff)
    const = np.array([c0 - float(shift), 1.0], dtype=float)
    return target, const


def run_correlated_benchmark(
    label: str,
    bank: Any,
    h_terms: list[tuple[int, float]],
    psi: np.ndarray,
    exact_energy: float,
    families: list[int],
    *,
    profile: str = "guadalupe",
    loss_mode: str = "hf_1l",
) -> dict[str, Any]:
    """Measure direct Hamiltonian energy <psi|H|psi> when BOTH pilot and endpoint prepare correlated psi."""
    t0 = time.monotonic()
    eb = build_expanded_bank(label, bank)
    n = bank.n
    gates = [s.clifford.gates for s in bank.b["settings"]]
    masks = [zz_masks(g, n) for g in gates]
    clean_raw, prep_raw = _state_probabilities(bank, psi, loss_total=0.001)

    # Sanity check: exact noiseless expectation of H on clean_raw MUST match exact_energy to 1e-10!
    from benchmarks.h2o_pooled_design import walsh

    tgt_check, const_check = _hamiltonian_target(bank.words, h_terms, 0.0)
    w_clean = walsh(clean_raw)
    means_t = w_clean[bank.group, bank.mask] * bank.sgn
    e_check = float(const_check[0] + tgt_check[:, 0] @ means_t)
    assert abs(e_check - exact_energy) < 1e-10, f"{label}: clean H expectation {e_check} != {exact_energy}"

    # Build ambient constraint matrix: spin sector + (single-loss states of HF OR full Ne-1 loss sector)
    a1, ns1, nl1 = build_ambient_word_matrix(n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)
    if loss_mode == "full_1l":
        from scipy.sparse import vstack as sp_vstack
        from benchmarks.sccg_core import loss_diagonal_matrix

        all_1l = np.concatenate([blocks(n)[1], blocks(n)[3]])
        a_sec_only, ns0, _ = build_ambient_word_matrix(n, eb.basis, eb.hf, eb.all_words, single_loss=False, two_loss=False)
        l_full = loss_diagonal_matrix(n, all_1l.tolist(), eb.all_words)
        a1 = sp_vstack([a_sec_only, l_full], format="csr")
        ns1, nl1 = ns0, l_full.shape[0]
        l_2 = loss_diagonal_matrix(n, two_loss_states(n, eb.hf).tolist(), eb.all_words)
        a2 = sp_vstack([a1, l_2], format="csr")
        ns2, nl2 = ns1, nl1 + l_2.shape[0]
    elif loss_mode == "sector_only":
        a1, ns1, nl1 = build_ambient_word_matrix(n, eb.basis, eb.hf, eb.all_words, single_loss=False, two_loss=False)
        a2, ns2, nl2 = build_ambient_word_matrix(n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)

    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    sf_idx, sf_m, sf_s, sf_l, _ = select_pool_readers(eb, "coherence_safe")
    fl_idx, fl_m, fl_s, fl_l, _ = select_pool_readers(eb, "full")

    pools_cfg = [
        ("E_both", t_idx, t_m, t_s, t_l, a1, ns1, nl1),
        ("F_purez", pz_idx, pz_m, pz_s, pz_l, a1, ns1, nl1),
        ("F_purez_hard2l", pz_idx, pz_m, pz_s, pz_l, a2, ns2, nl2),
        ("F_safe_hard2l", sf_idx, sf_m, sf_s, sf_l, a2, ns2, nl2),
        ("F_full_hard2l", fl_idx, fl_m, fl_s, fl_l, a2, ns2, nl2),
    ]
    b_mats = {name: (a_u @ build_reader_aggregation(idx_u, len(eb.all_words))).tocsr() for name, idx_u, _, _, _, a_u, _, _ in pools_cfg}
    q_cache: dict[str, Any] = {}
    arm_rows: dict[str, list[dict[str, Any]]] = {name: [] for name, *_ in pools_cfg}

    with device_profile(profile):
        a0_dev, b0_dev = t.device(n)
        n_g = len(bank.idx)
        n_pilot = t.PILOT
        n_end = 16_000_000 - n_pilot - 400_000 - 60_000 * n
        counts_pilot = np.full(n_g, n_pilot // n_g, dtype=np.int64)
        counts_pilot[: n_pilot % n_g] += 1
        counts_end = np.full(n_g, n_end // n_g, dtype=np.int64)
        counts_end[: n_end % n_g] += 1

        for fam_id in families:
            key = fam_id + 80000
            rng = np.random.default_rng([20261222, key])
            perm = rng.permutation(n).tolist()
            groups = [perm[:3], perm[3:6]] + [perm[q : q + 2] for q in range(6, n, 2)]
            truth = [(g, channel(a0_dev[g], b0_dev[g], True)) for g in groups]
            rates = t.pattern(key, n)
            drift = float(rng.choice([0.8, 1.0, 1.2]))

            def dist(src: np.ndarray, df: float) -> np.ndarray:
                return apply(twirl_zz(law(src, gates, rates, n, df), masks), truth)

            pilot_law = dist(prep_raw, 1.0)
            dirty_law = dist(prep_raw, drift)
            clean_law = dist(clean_raw, drift)

            loss_p = 0.001 / 4.0
            reg_hist = register(truth, n, loss_p, rng)
            refresh = t.probe(a0_dev, b0_dev, rates * drift, loss_p, rng)
            h_pilot = draw(pilot_law, counts_pilot, rng).astype(np.int64)
            h_end = draw(dirty_law, counts_end, rng).astype(np.int64)

            shift = float(exact_energy + rng.normal(0.0, 1e-4))
            target, const = _hamiltonian_target(bank.words, h_terms, shift)
            tpad = pad_target(target, len(eb.all_words))

            data_stub = dict(
                hist=reg_hist,
                refresh=refresh,
                w=np.zeros((int(bank.sizes.sum()), 2)),
                loc=np.vstack(eb.target_loc),
                const=const,
                shift=shift,
                sizes=bank.sizes,
                masks=np.concatenate(bank.masks),
                sign=np.concatenate(bank.sign),
            )
            est = Analysis(data_stub)
            est.arm("learned")
            factor = features(est)

            rng2 = np.random.default_rng([20261223, key])
            est2 = Analysis(dict(data_stub, hist=register(truth, n, loss_p, rng2), refresh=t.probe(a0_dev, b0_dev, rates * drift, loss_p, rng2)))
            est2.arm("learned")
            factor2 = features(est2)

            prob_p = h_pilot / counts_pilot[:, None]
            pen = ridge(bank.sizes, counts_pilot)
            omega = float(exact_energy - shift)

            for name, idx_u, m_u, s_u, l_u, a_u, ns_u, nl_u in pools_cfg:
                rhs_u = ambient_rhs(a_u, ns_u, nl_u, tpad, const)
                cov_u, jac_u, wid_u = moments_for_readers(est, prob_p, factor, m_u, s_u, l_u, counts_pilot)
                try:
                    st_u = build_qp_state(cov_u, wid_u, pen, counts_end, jac_u, b_mats[name], rhs_u, cal_weight=1.0, q_b=q_cache.get(name))
                except ValueError:
                    arm_rows[name].append(dict(infeasible=True))
                    continue
                if name not in q_cache:
                    q_cache[name] = st_u.q_b
                w_g = list(np.split(st_u.w0, st_u.cuts))
                ev = evaluate_general(
                    est, w_g, m_u, s_u, l_u, const,
                    dirty_law, clean_law, counts_end,
                    shift, exact_energy, exact_energy, h_end,
                )
                w_infl = st_u.w0[:, 0] - omega * st_u.w0[:, 1]
                _, jac2, _ = moments_for_readers(est2, dirty_law, factor2, m_u, s_u, l_u, None)
                u2 = np.vstack([j for j in jac2 if len(j)])
                ev["cal_ep2"] = 1e6 * float(np.sum((w_infl @ u2) ** 2))
                arm_rows[name].append(ev)

    summary = {}
    base_ok = [r for r in arm_rows["E_both"] if not r.get("infeasible")]
    for name, rows in arm_rows.items():
        if any(r.get("infeasible") for r in rows):
            summary[name] = dict(infeasible_count=sum(1 for r in rows if r.get("infeasible")), n=len(rows))
        else:
            summary[name] = _summarize_arm_rows(rows, base_ok if base_ok else rows)
    return dict(
        label=label,
        profile=profile,
        loss_mode=loss_mode,
        exact_energy_ha=exact_energy,
        max_det_weight=float(np.max(np.abs(psi) ** 2)),
        n_active_dets=int(np.count_nonzero(np.abs(psi) ** 2 > 1e-6)),
        elapsed_s=round(time.monotonic() - t0, 2),
        summary=summary,
    )


def run_rp09_correlated_suite(families: list[int]) -> dict[str, Any]:
    """Run native correlated BeH2 (q=0.20, q=0.50) and 4-site Hubbard Mott ground state benchmarks."""
    out: dict[str, Any] = {}
    # 1. Native correlated BeH2 (q=0.20 and q=0.50)
    st_b, _ = load_bank_state("beh2")
    bank_b = st_b[0]
    src = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/configs/phase19_banks/beh2.json").read_bytes())
    h_terms_b = [(int(w), float.fromhex(c)) for w, c in src["coefficients_hex"]]
    h_b = pauli_operator(8, h_terms_b)
    hf = int(bank_b.b["record"]["hf_index"])
    basis = blocks(8)[0]
    dbl_idx = max((int(j) for j in basis if j != hf), key=lambda j: abs(h_b[j, hf]))
    for q_val in (0.20, 0.50):
        psi_q = np.zeros(1 << 8, dtype=complex)
        psi_q[hf] = math.sqrt(1.0 - q_val)
        psi_q[dbl_idx] = -math.sqrt(q_val) if h_b[dbl_idx, hf].real > 0 else math.sqrt(q_val)
        e_q = float(np.real(psi_q.conj() @ (h_b @ psi_q)))
        tag = f"beh2_corr_q{int(round(100 * q_val))}"
        out[tag] = run_correlated_benchmark(tag, bank_b, h_terms_b, psi_q, e_q, families, loss_mode="hf_1l")

    # 2. 4-site half-filled Hubbard(t=1, U=4) Mott ground state
    bank_h, h_terms_h, psi_mott, e_mott = _compile_hubbard4_bank()
    out["hubbard4_mott_sector_only"] = run_correlated_benchmark(
        "hubbard4", bank_h, h_terms_h, psi_mott, e_mott, families, loss_mode="sector_only"
    )
    out["hubbard4_mott_full1l"] = run_correlated_benchmark(
        "hubbard4", bank_h, h_terms_h, psi_mott, e_mott, families, loss_mode="full_1l"
    )
    return out


# ---------------------------------------------------------------------------
# PART 4: RP-09 Stretched H2O Scale, Ridge-Unclipping, and Transfer (5 families)
# ---------------------------------------------------------------------------

def run_rp09_water(families: list[int], cache_dir: Path) -> dict[str, Any]:
    """Run Stretched H2O scale, ridge-unclipping, memory, and pure-Z transfer benchmark."""
    t0 = time.monotonic()
    state, eb = load_bank_state("water", cache_dir)
    bank = state[0]
    rp01_w = extended_rp01_summary(state, eb)

    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)

    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
    b_f1 = (a1 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
    b_f2 = (a2 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
    q_e = q_f1 = q_f2 = None

    arm_rows: dict[str, list[dict[str, Any]]] = {
        "E_both_full": [],
        "F_purez_full": [],
        "F_purez_hard2l_full": [],
        "E_both_split": [],
        "F_purez_hard2l_split": [],
    }
    ridge_stats: list[dict[str, float]] = []

    for fam_id in families:
        fam = simulate_family(state, "water", fam_id, profile="guadalupe", extra_cal_epoch=True)
        est, factor = fam["est"], fam["factor"]
        counts = fam["counts"]
        h_full = fam["h_full"]
        sz_full = h_full.sum(1)
        prob_full = h_full / sz_full[:, None]
        pen_full = ridge(bank.sizes, sz_full)

        h_fit = fam["h_half1"]
        sz_fit = h_fit.sum(1)
        prob_fit = h_fit / sz_fit[:, None]
        pen_sp = ridge(bank.sizes, sz_fit)

        # Log ridge unclipping regime explicitly (per Plan v2)
        raw_full = 0.25 * bank.sizes / (sz_full - 1.0)
        raw_sp = 0.25 * bank.sizes / (sz_fit - 1.0)
        pz_sizes = np.array([len(x) for x in pz_idx])
        raw_pz_full = 0.25 * pz_sizes / (sz_full - 1.0)
        ridge_stats.append(
            dict(
                target_full_frac_above_floor=float(np.mean(raw_full > 0.025)),
                target_split_frac_above_floor=float(np.mean(raw_sp > 0.025)),
                purez_full_frac_above_floor=float(np.mean(raw_pz_full > 0.025)),
                target_full_max_raw=float(raw_full.max()),
                target_split_max_raw=float(raw_sp.max()),
                purez_full_max_raw=float(raw_pz_full.max()),
            )
        )

        tpad = pad_target(fam["target"], len(eb.all_words))
        r1 = ambient_rhs(a1, ns1, nl1, tpad, fam["const"])
        r2 = ambient_rhs(a2, ns2, nl2, tpad, fam["const"])
        omega = float(fam["exact_v"] - fam["shift"])

        for tag, is_pz, is_2l, prob_u, sz_u, pen_u in (
            ("E_both_full", False, False, prob_full, sz_full, pen_full),
            ("F_purez_full", True, False, prob_full, sz_full, pen_full),
            ("F_purez_hard2l_full", True, True, prob_full, sz_full, pen_full),
            ("E_both_split", False, False, prob_fit, sz_fit, pen_sp),
            ("F_purez_hard2l_split", True, True, prob_fit, sz_fit, pen_sp),
        ):
            ts = time.monotonic()
            m_u, s_u, l_u = (pz_m, pz_s, pz_l) if is_pz else (t_m, t_s, t_l)
            b_u = (b_f2 if is_2l else b_f1) if is_pz else b_e
            r_u = r2 if is_2l else r1
            q_hint = (q_f2 if is_2l else q_f1) if is_pz else q_e
            cov_u, jac_u, wid_u = moments_for_readers(est, prob_u, factor, m_u, s_u, l_u, sz_u)
            st_u = build_qp_state(cov_u, wid_u, pen_u, counts, jac_u, b_u, r_u, cal_weight=1.0, q_b=q_hint)
            if not is_pz and q_e is None:
                q_e = st_u.q_b
            elif is_pz and (not is_2l) and q_f1 is None:
                q_f1 = st_u.q_b
            elif is_pz and is_2l and q_f2 is None:
                q_f2 = st_u.q_b
            dt = time.monotonic() - ts
            w_g = list(np.split(st_u.w0, st_u.cuts))
            ev = evaluate_general(
                est, w_g, m_u, s_u, l_u, fam["const"],
                fam["dirty_law"], fam["clean_law"], counts,
                fam["shift"], bank.root, fam["exact_v"], fam["hist"],
            )
            w_infl = st_u.w0[:, 0] - omega * st_u.w0[:, 1]
            _, jac2, _ = moments_for_readers(fam["est_cal2"], fam["dirty_law"], fam["factor_cal2"], m_u, s_u, l_u, None)
            u2 = np.vstack([j for j in jac2 if len(j)])
            ev["cal_ep2"] = 1e6 * float(np.sum((w_infl @ u2) ** 2))
            ev["elapsed_s"] = round(dt, 3)
            ev["primal_defect"] = st_u.primal_defect
            arm_rows[tag].append(ev)

    import resource

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {k: _summarize_arm_rows(rows, arm_rows["E_both_full"]) for k, rows in arm_rows.items()}
    return dict(
        bank="water",
        profile="guadalupe",
        families=families,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_memory_mb=round(peak_mb, 1),
        rp01_extended=rp01_w,
        ridge_unclipping_mean={k: float(np.mean([r[k] for r in ridge_stats])) for k in ridge_stats[0]},
        summary=summary,
        raw_arm_rows={k: [{kk: vv for kk, vv in r.items() if kk != "tables"} for r in v] for k, v in arm_rows.items()},
        raw_ridge_stats=ridge_stats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--part",
        choices=("all", "rp07", "lih_h4", "lih_guad", "lih_bost", "h4_guad", "correlated", "water"),
        default="all",
    )
    ap.add_argument("--output", type=Path, default=Path("benchmarks/sccg_rp07_rp09.json"))
    ap.add_argument("--water-cache", type=Path, default=Path("/tmp/sccg_water_cache"))
    ap.add_argument("--water-start", type=int, default=2100)
    ap.add_argument("--n-water", type=int, default=2)
    args = ap.parse_args()

    out: dict[str, Any] = json.loads(args.output.read_text()) if args.output.exists() else {}

    def save_now() -> None:
        args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    if args.part in ("all", "rp07"):
        out["rp07"] = run_rp07_budget_and_realloc(list(range(2000, 2020)))
        save_now()
        for prof in ("guadalupe", "boston"):
            print(f"\n=== RP-07 BeH2 ({prof}) Budget Curves & 16M Reallocation ===", flush=True)
            for b_str, bd in out["rp07"][prof]["budget_curves"].items():
                e_s, f_s = bd["E_both"], bd["F_purez_hard2l"]
                print(
                    f"  B={b_str:>2s}M (end={bd['end_frac']:.2f}) | "
                    f"E: shot={e_s['shot_var']:.4f} cal={e_s['cal_var']:.4f} pRMSE={e_s['pred_rmse']:.4f} sRMSE={e_s['sampled_rmse']:.4f} | "
                    f"F_pz2l: shot={f_s['shot_var']:.4f} cal={f_s['cal_var']:.4f} pRMSE={f_s['pred_rmse']:.4f} sRMSE={f_s['sampled_rmse']:.4f} "
                    f"| f_shot={bd['shot_var_ratio_f']:.2f} naive_sav={bd['naive_formula_savings']:.3f}",
                    flush=True,
                )
            for rk, rs in out["rp07"][prof]["reallocation_16M"].items():
                print(
                    f"  [16M {rk:10s}] shot={rs['shot_var']:.5f} cal={rs['cal_var']:.5f} pRMSE={rs['pred_rmse']:.4f} sRMSE={rs['sampled_rmse']:.4f} W={rs['mean_width']:.3f}",
                    flush=True,
                )

    def _print_transfer(tag: str, rec: dict[str, Any]) -> None:
        print(f"\n=== {tag} ({len(rec['families'])} fresh fams, {rec['elapsed_s']}s) ===", flush=True)
        for arm, s in rec["summary"].items():
            ds = s["delta_sampled_mse_vs_E"]
            extra = f" 2lRMSE={s['two_loss_rmse']:.3f}" if "two_loss_rmse" in s else ""
            print(
                f"  {arm:24s} | shot={s['shot_var']:.4f} cal1={s['cal_var']:.4f} cal2={s['cal_ep2_var']:.4f} "
                f"| pRMSE={s['pred_rmse']:.4f} sRMSE={s['sampled_rmse']:.4f} W={s['mean_width']:.3f} hit={s['root_hits']}/{s['n']} "
                f"| dSMSE={ds['mean']:+.5f}[{ds['boot_ci95'][0]:+.5f},{ds['boot_ci95'][1]:+.5f}]{extra}",
                flush=True,
            )

    if args.part in ("all", "lih_h4", "lih_guad"):
        out["rp09_lih_guadalupe"] = run_rp09_transfer_cohort(
            "lih", "guadalupe", list(range(2100, 2120)), test_2loss_stress=True
        )
        save_now()
        _print_transfer("rp09_lih_guadalupe", out["rp09_lih_guadalupe"])
    if args.part in ("all", "lih_h4", "lih_bost"):
        out["rp09_lih_boston"] = run_rp09_transfer_cohort(
            "lih", "boston", list(range(2100, 2120)), test_2loss_stress=True
        )
        save_now()
        _print_transfer("rp09_lih_boston", out["rp09_lih_boston"])
    if args.part in ("all", "lih_h4", "h4_guad"):
        out["rp09_h4_guadalupe"] = run_rp09_transfer_cohort(
            "h4", "guadalupe", list(range(2100, 2120)), test_2loss_stress=False
        )
        save_now()
        _print_transfer("rp09_h4_guadalupe", out["rp09_h4_guadalupe"])

    if args.part in ("all", "correlated"):
        out["rp09_correlated"] = run_rp09_correlated_suite(list(range(2100, 2110)))
        save_now()
        for tag, rec in out["rp09_correlated"].items():
            print(
                f"\n=== RP-09 Correlated {tag} (max_det_w={rec['max_det_weight']:.3f}, n_dets={rec['n_active_dets']}, {rec['elapsed_s']}s) ===",
                flush=True,
            )
            for arm, s in rec["summary"].items():
                if "infeasible_count" in s:
                    print(f"  {arm:18s} | INFEASIBLE ({s['infeasible_count']}/{s['n']})", flush=True)
                else:
                    ds = s["delta_sampled_mse_vs_E"]
                    print(
                        f"  {arm:18s} | shot={s['shot_var']:.4f} cal1={s['cal_var']:.4f} cal2={s['cal_ep2_var']:.4f} "
                        f"| pRMSE={s['pred_rmse']:.4f} sRMSE={s['sampled_rmse']:.4f} W={s['mean_width']:.3f} hit={s['root_hits']}/{s['n']} "
                        f"| dSMSE={ds['mean']:+.5f}[{ds['boot_ci95'][0]:+.5f},{ds['boot_ci95'][1]:+.5f}]",
                        flush=True,
                    )

    if args.part in ("all", "water"):
        out["rp09_water"] = run_rp09_water(
            list(range(args.water_start, args.water_start + args.n_water)), args.water_cache
        )
        save_now()
        rec = out["rp09_water"]
        print(
            f"\n=== RP-09 Stretched H2O ({len(rec['families'])} fresh fams, {rec['elapsed_s']}s, peak={rec['peak_memory_mb']} MB) ===",
            flush=True,
        )
        print("  Ridge unclipping:", rec["ridge_unclipping_mean"], flush=True)
        for arm, s in rec["summary"].items():
            ds = s["delta_sampled_mse_vs_E"]
            print(
                f"  {arm:22s} ({s['mean_elapsed_s']:.2f}s) | shot={s['shot_var']:.4f} cal1={s['cal_var']:.4f} cal2={s['cal_ep2_var']:.4f} "
                f"| pRMSE={s['pred_rmse']:.4f} sRMSE={s['sampled_rmse']:.4f} W={s['mean_width']:.3f} hit={s['root_hits']}/{s['n']} "
                f"| dSMSE={ds['mean']:+.5f}[{ds['boot_ci95'][0]:+.5f},{ds['boot_ci95'][1]:+.5f}]",
                flush=True,
            )

    save_now()
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
