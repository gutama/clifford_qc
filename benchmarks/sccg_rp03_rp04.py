"""RP-03/04: BeH2 protected oracle, full ablations (A-F), 2-loss soft/hard crossing, and stress suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, eye, vstack

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_beh2_stresses,
    build_reader_aggregation,
    evaluate_general,
    evaluate_stresses,
    load_bank_state,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
    simulate_family,
    two_loss_states,
)
from benchmarks.sccg_pricing import build_qp_state
from benchmarks.sccg_rp01_rp02 import select_pool_readers


def paired_bootstrap_ci(
    diff: np.ndarray, seed: int = 17, n_draws: int = 10000
) -> tuple[float, float, float]:
    """Return (mean, 2.5% percentile, 97.5% percentile) over family resamples."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(n_draws, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def run_beh2_oracle(profile: str, families: list[int]) -> dict[str, Any]:
    """Run full BeH2 ablation suite (Original, A..F, soft/hard 2-loss, stresses) on dev families."""
    t0 = time.monotonic()
    state, eb = load_bank_state("beh2")
    bank = state[0]
    stress_ideal = build_beh2_stresses(state)

    # Ambient constraint matrices (1-loss and 1+2-loss)
    a_sec_only, n_sec0, _ = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=False, two_loss=False
    )
    a_1l, n_sec1, n_l1 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False
    )
    a_2l, n_sec2, n_l2 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True
    )
    l_2loss_word = loss_diagonal_matrix(eb.n, two_loss_states(eb.n, eb.hf), eb.all_words)

    # Precompute pool specs and cached Q_B bases
    pools_needed = ("target", "pure_z", "pt0", "coherence_safe", "full")
    pool_data: dict[str, dict[str, Any]] = {}
    for pname in pools_needed:
        idx_g, m_g, s_g, l_g, extra_pt0 = select_pool_readers(eb, pname)
        p_mat = build_reader_aggregation(idx_g, len(eb.all_words))
        b_1l = (vstack([a_1l, extra_pt0], format="csr") @ p_mat).tocsr() if extra_pt0 is not None else (a_1l @ p_mat).tocsr()
        b_2l = (vstack([a_2l, extra_pt0], format="csr") @ p_mat).tocsr() if extra_pt0 is not None else (a_2l @ p_mat).tocsr()
        t_2l = (l_2loss_word @ p_mat).tocsr()
        pool_data[pname] = dict(
            idx_g=idx_g,
            m_g=m_g,
            s_g=s_g,
            l_g=l_g,
            p_mat=p_mat,
            n_readers=int(sum(len(x) for x in idx_g)),
            n_extra_pt0=0 if extra_pt0 is None else extra_pt0.shape[0],
            b_1l=b_1l,
            b_2l=b_2l,
            t_2l=t_2l,
            q_b_1l=None,
            q_b_2l=None,
        )

    # Word-equality constraint for Arm A (target words only)
    p_target = pool_data["target"]["p_mat"]
    b_word = p_target[: eb.n_target_words].tocsr()
    b_sec_t = (a_sec_only @ p_target).tocsr()
    qb_cache: dict[str, np.ndarray | None] = dict(word=None, sec=None)

    gamma_phys = (0.001**2) / 6.0
    gamma_strong = 100.0 * gamma_phys

    arm_order = [
        "original",
        "A_word",
        "B_off",
        "C_on",
        "D_loss",
        "E_both",
        "E_both_soft2l_phys",
        "E_both_soft2l_strong",
        "F_pt0_fin",
        "F_purez_fin",
        "F_safe_fin",
        "F_full_fin",
        "F_full_fin_r10",
        "F_purez_soft2l_strong",
        "F_safe_soft2l_strong",
        "F_purez_hard2l_fin",
        "F_safe_hard2l_fin",
        "F_full_hard2l_fin",
        # Exact endpoint-law diagnostics (pure representation ceiling)
        "E_both_exact",
        "F_pt0_exact",
        "F_purez_exact",
        "F_safe_exact",
        "F_full_exact",
        "F_purez_hard2l_exact",
    ]

    records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_order}
    infeasible_e_hard2l_count = 0

    for fam_id in families:
        fam = simulate_family(state, "beh2", fam_id, profile=profile)
        est = fam["est"]
        factor = fam["factor"]
        counts = fam["counts"]
        h = fam["h_full"]
        sizes = h.sum(1)
        prob_fin = h / sizes[:, None]
        prob_end = fam["dirty_law"]
        pen = ridge(bank.sizes, sizes)
        target_pad = pad_target(fam["target"], len(eb.all_words))
        const = fam["const"]
        rhs_sec = ambient_rhs(a_sec_only, n_sec0, 0, target_pad, const)
        rhs_1l = ambient_rhs(a_1l, n_sec1, n_l1, target_pad, const)
        rhs_2l = ambient_rhs(a_2l, n_sec2, n_l2, target_pad, const)
        d_2l = np.tile(-const[None, :], (l_2loss_word.shape[0], 1))

        # Noisy stress distributions for this family
        noisy_stresses = {tag: fam["dist_fn"](src, fam["drift"]) for tag, src in stress_ideal.items()}

        # Verify Arm E hard 2-loss infeasibility explicitly on family 0
        try:
            cov_t_fin, jac_t_fin, wid_t_fin = moments_for_readers(
                est, prob_fin, factor,
                pool_data["target"]["m_g"], pool_data["target"]["s_g"], pool_data["target"]["l_g"], sizes,
            )
            build_qp_state(
                cov_t_fin, wid_t_fin, pen, counts, jac_t_fin, pool_data["target"]["b_2l"], rhs_2l,
                cal_weight=1.0,
            )
        except ValueError:
            infeasible_e_hard2l_count += 1

        # Precompute moments per pool & law
        mom_cache: dict[tuple[str, str], tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {}
        mom_cache[("target", "fin")] = (cov_t_fin, jac_t_fin, wid_t_fin)
        for pname in pools_needed:
            pd = pool_data[pname]
            if (pname, "fin") not in mom_cache:
                mom_cache[(pname, "fin")] = moments_for_readers(
                    est, prob_fin, factor, pd["m_g"], pd["s_g"], pd["l_g"], sizes
                )
            mom_cache[(pname, "exact")] = moments_for_readers(
                est, prob_end, factor, pd["m_g"], pd["s_g"], pd["l_g"], None
            )

        def eval_arm(arm_name: str, pname: str, w_flat: np.ndarray) -> None:
            pd = pool_data[pname]
            cuts = np.cumsum([len(x) for x in pd["m_g"]])[:-1]
            w_by_g = list(np.split(w_flat, cuts))
            ev = evaluate_general(
                est, w_by_g, pd["m_g"], pd["s_g"], pd["l_g"], const,
                fam["dirty_law"], fam["clean_law"], counts, fam["shift"],
                fam["root"], fam["exact_v"], fam["hist"],
            )
            clean_err = ev["error"] - ev["loss"]
            st_res = evaluate_stresses(
                ev["tables"], const, counts, fam["shift"], fam["root"], clean_err, noisy_stresses
            )
            ev.pop("tables")
            ev["family"] = fam_id
            ev["stresses"] = st_res
            records_by_arm[arm_name].append(ev)

        # 0. Original registered early-model policy
        eval_arm("original", "target", fam["data"]["w"])

        # A..E on target pool
        cov_t, jac_t, wid_t = mom_cache[("target", "fin")]
        st_a = build_qp_state(
            cov_t, wid_t, pen, counts, jac_t, b_word, fam["target"], cal_weight=0.0, q_b=qb_cache["word"]
        )
        qb_cache["word"] = st_a.q_b
        eval_arm("A_word", "target", st_a.w0)

        st_b = build_qp_state(
            cov_t, wid_t, pen, counts, jac_t, b_sec_t, rhs_sec, cal_weight=0.0, q_b=qb_cache["sec"]
        )
        qb_cache["sec"] = st_b.q_b
        eval_arm("B_off", "target", st_b.w0)

        st_c = build_qp_state(
            cov_t, wid_t, pen, counts, jac_t, b_sec_t, rhs_sec, cal_weight=1.0, q_b=qb_cache["sec"]
        )
        eval_arm("C_on", "target", st_c.w0)

        pd_t = pool_data["target"]
        st_d = build_qp_state(
            cov_t, wid_t, pen, counts, jac_t, pd_t["b_1l"], rhs_1l, cal_weight=0.0, q_b=pd_t["q_b_1l"]
        )
        pd_t["q_b_1l"] = st_d.q_b
        eval_arm("D_loss", "target", st_d.w0)

        st_e = build_qp_state(
            cov_t, wid_t, pen, counts, jac_t, pd_t["b_1l"], rhs_1l, cal_weight=1.0, q_b=pd_t["q_b_1l"]
        )
        eval_arm("E_both", "target", st_e.w0)

        # Soft 2-loss on E
        for aname, gam in (("E_both_soft2l_phys", gamma_phys), ("E_both_soft2l_strong", gamma_strong)):
            st_s = build_qp_state(
                cov_t, wid_t, pen, counts, jac_t, pd_t["b_1l"], rhs_1l,
                cal_weight=1.0, penalty_t=pd_t["t_2l"], penalty_d=d_2l, gamma=gam, q_b=pd_t["q_b_1l"],
            )
            eval_arm(aname, "target", st_s.w0)

        # Helper to solve pool arm
        def solve_pool(
            arm_name: str,
            pname: str,
            law_tag: str,
            *,
            hard_2l: bool = False,
            gamma_2l: float = 0.0,
            ridge_mult: float = 1.0,
        ) -> None:
            pd = pool_data[pname]
            cov_p, jac_p, wid_p = mom_cache[(pname, law_tag)]
            b_use = pd["b_2l"] if hard_2l else pd["b_1l"]
            rhs_base = rhs_2l if hard_2l else rhs_1l
            rhs_use = (
                np.vstack([rhs_base, np.zeros((pd["n_extra_pt0"], 2))])
                if pd["n_extra_pt0"]
                else rhs_base
            )
            qb_key = "q_b_2l" if hard_2l else "q_b_1l"
            st_p = build_qp_state(
                cov_p, wid_p, pen * ridge_mult, counts, jac_p, b_use, rhs_use,
                cal_weight=1.0,
                penalty_t=pd["t_2l"] if gamma_2l > 0 else None,
                penalty_d=d_2l if gamma_2l > 0 else None,
                gamma=gamma_2l,
                q_b=pd[qb_key],
            )
            pd[qb_key] = st_p.q_b
            eval_arm(arm_name, pname, st_p.w0)

        # Finite-pilot expanded arms
        solve_pool("F_pt0_fin", "pt0", "fin")
        solve_pool("F_purez_fin", "pure_z", "fin")
        solve_pool("F_safe_fin", "coherence_safe", "fin")
        solve_pool("F_full_fin", "full", "fin")
        solve_pool("F_full_fin_r10", "full", "fin", ridge_mult=10.0)
        solve_pool("F_purez_soft2l_strong", "pure_z", "fin", gamma_2l=gamma_strong)
        solve_pool("F_safe_soft2l_strong", "coherence_safe", "fin", gamma_2l=gamma_strong)
        solve_pool("F_purez_hard2l_fin", "pure_z", "fin", hard_2l=True)
        solve_pool("F_safe_hard2l_fin", "coherence_safe", "fin", hard_2l=True)
        solve_pool("F_full_hard2l_fin", "full", "fin", hard_2l=True)

        # Exact endpoint-law diagnostics
        solve_pool("E_both_exact", "target", "exact")
        solve_pool("F_pt0_exact", "pt0", "exact")
        solve_pool("F_purez_exact", "pure_z", "exact")
        solve_pool("F_safe_exact", "coherence_safe", "exact")
        solve_pool("F_full_exact", "full", "exact")
        solve_pool("F_purez_hard2l_exact", "pure_z", "exact", hard_2l=True)

    # Summarize every arm including paired contrasts vs E_both (finite) and E_both_exact (exact)
    e_mse = np.array([r["mse"] for r in records_by_arm["E_both"]])
    e_draw2 = np.array([r["draw"] ** 2 for r in records_by_arm["E_both"]])
    e_ex_mse = np.array([r["mse"] for r in records_by_arm["E_both_exact"]])

    summary: dict[str, Any] = {}
    for arm in arm_order:
        rows = records_by_arm[arm]
        mse = np.array([r["mse"] for r in rows])
        draw2 = np.array([r["draw"] ** 2 for r in rows])
        shot = np.array([r["shot"] for r in rows])
        cal = np.array([r["cal"] for r in rows])
        loss = np.array([r["loss"] for r in rows])
        err = np.array([r["error"] for r in rows])
        hw = np.array([r["half_width"] for r in rows])
        hits_r = int(sum(r["covered_root"] for r in rows))
        hits_s = int(sum(r["covered_sel"] for r in rows))
        den_fail = int(sum(r["pop_failed"] or r["draw_failed"] for r in rows))

        ref_mse = e_ex_mse if arm.endswith("_exact") else e_mse
        dmse_mean, dmse_lo, dmse_hi = paired_bootstrap_ci(mse - ref_mse)
        ds_mean, ds_lo, ds_hi = paired_bootstrap_ci(draw2 - e_draw2)

        stress_summary = {}
        for tag in stress_ideal:
            smse = np.array([r["stresses"][tag]["mse"] for r in rows])
            sshift = np.array([r["stresses"][tag]["shift"] for r in rows])
            sshot = np.array([r["stresses"][tag]["shot"] for r in rows])
            stress_summary[tag] = dict(
                rmse=float(np.sqrt(np.mean(smse))),
                mean_shift=float(np.mean(sshift)),
                mean_abs_shift=float(np.mean(np.abs(sshift))),
                mean_shot_var=float(np.mean(sshot)),
            )

        summary[arm] = dict(
            n=len(rows),
            den_failures=den_fail,
            shot_var=float(np.mean(shot)),
            cal_var=float(np.mean(cal)),
            mean_loss=float(np.mean(loss)),
            mean_error=float(np.mean(err)),
            pred_rmse=float(np.sqrt(np.mean(mse))),
            sampled_rmse=float(np.sqrt(np.mean(draw2))),
            mean_width=float(2.0 * np.mean(hw)),
            root_hits=hits_r,
            sel_hits=hits_s,
            delta_pred_mse_vs_E=[dmse_mean, dmse_lo, dmse_hi],
            delta_sampled_mse_vs_E=[ds_mean, ds_lo, ds_hi],
            stresses=stress_summary,
        )

    return dict(
        bank="beh2",
        profile=profile,
        families=families,
        infeasible_e_hard2l_count=infeasible_e_hard2l_count,
        elapsed_s=round(time.monotonic() - t0, 2),
        summary=summary,
        per_arm_rows=records_by_arm,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/sccg_rp03_rp04.json"))
    ap.add_argument("--n-families", type=int, default=20)
    args = ap.parse_args()

    fams = list(range(2000, 2000 + args.n_families))
    out = {}
    for prof in ("guadalupe", "boston"):
        rec = run_beh2_oracle(prof, fams)
        out[prof] = rec
        print(f"\n=== RP-03/04 BeH2 ({prof}, {len(fams)} dev families, {rec['elapsed_s']}s; "
              f"E_hard2l infeasible={rec['infeasible_e_hard2l_count']}/{len(fams)}) ===", flush=True)
        for arm, s in rec["summary"].items():
            dm = s["delta_pred_mse_vs_E"]
            ds = s["delta_sampled_mse_vs_E"]
            st = s["stresses"]
            print(
                f"  {arm:22s} | shot={s['shot_var']:.4f} cal={s['cal_var']:.4f} "
                f"pRMSE={s['pred_rmse']:.4f} sRMSE={s['sampled_rmse']:.4f} "
                f"W={s['mean_width']:.3f} hits={s['root_hits']:2d}/{s['n']} | "
                f"dPMSE={dm[0]:+.4f}[{dm[1]:+.4f},{dm[2]:+.4f}] "
                f"2loss={st['double']['rmse']:.3f} pairMix={st['pair_mix']['rmse']:.3f} "
                f"pairCoh0={st['pair_coh_0']['rmse']:.3f} (sh={st['pair_coh_0']['mean_abs_shift']:.3f})",
                flush=True,
            )

    # Save compact summary + family metrics (strip per-stress nested redundancy if huge? Keep all!)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
