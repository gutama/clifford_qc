"""RP-01 extended 5-class inventory and RP-02 marginal calibration sensitivity & Pareto frontier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, vstack

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    FIVE_CLASSES,
    ExpandedBank,
    ambient_rhs,
    build_ambient_word_matrix,
    build_reader_aggregation,
    load_bank_state,
    moments_for_readers,
    pad_target,
    simulate_family,
)
from benchmarks.sccg_pricing import build_qp_state, calibration_pareto_frontier


def select_pool_readers(
    eb: ExpandedBank,
    pool: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], csr_matrix | None]:
    """Return (idx_by_g, masks_by_g, signs_by_g, loc_by_g, extra_pt0_rows) for a named pool.

    Pools:
      - target:         existing target readers only (Arm E)
      - pure_z:         target + all off-list pure-Z readers (flip == 0)
      - pt0:            target + multi-setting off-list readers constrained to Pt = 0
      - coherence_safe: target + all non-dead off-list readers with zero HF<->(1l/2l/vac) cross-block
      - full:           target + all non-dead off-list readers
    """
    n_g = len(eb.target_idx)
    if pool == "target":
        return (
            [x.copy() for x in eb.target_idx],
            [x.copy() for x in eb.target_masks],
            [x.copy() for x in eb.target_signs],
            [x.copy() for x in eb.target_loc],
            None,
        )

    non_dead_word = eb.word_class_protected != 4
    if pool == "pure_z":
        keep_word = non_dead_word & eb.off_is_pure_z
    elif pool == "pt0":
        keep_word = eb.off_slot_multiplicity >= 2
    elif pool == "coherence_safe":
        keep_word = non_dead_word & eb.off_coherence_safe
    elif pool == "full":
        keep_word = non_dead_word
    else:
        raise ValueError(f"unknown pool: {pool}")

    idx_by_g, masks_by_g, signs_by_g, loc_by_g = [], [], [], []
    for g in range(n_g):
        off_w_local = eb.off_idx[g] - eb.n_target_words
        mask_g = keep_word[off_w_local]
        idx_by_g.append(np.concatenate([eb.target_idx[g], eb.off_idx[g][mask_g]]))
        masks_by_g.append(np.concatenate([eb.target_masks[g], eb.off_masks[g][mask_g]]))
        signs_by_g.append(np.concatenate([eb.target_signs[g], eb.off_signs[g][mask_g]]))
        loc_by_g.append(np.vstack([eb.target_loc[g], eb.off_loc[g][mask_g]]))

    extra_pt0: csr_matrix | None = None
    if pool == "pt0":
        # Constrain sum_{g reading off-list word w} w_{g,w} = 0 for every kept off-list word
        pt0_word_ids = eb.n_target_words + np.flatnonzero(keep_word)
        extra_pt0 = csr_matrix(
            (np.ones(len(pt0_word_ids), dtype=float), (np.arange(len(pt0_word_ids)), pt0_word_ids)),
            shape=(len(pt0_word_ids), len(eb.all_words)),
        )
    return idx_by_g, masks_by_g, signs_by_g, loc_by_g, extra_pt0


def extended_rp01_summary(state: Any, eb: ExpandedBank) -> dict[str, Any]:
    """Compute 5-class decomposition, coherent cross-block counts, and 2-loss feasibility."""
    bank = state[0]
    w_cls = np.bincount(eb.word_class_protected, minlength=5).tolist()
    s_cls = np.bincount(eb.slot_class_protected, minlength=5).tolist()
    pt0_dims = int(np.sum(np.maximum(eb.off_slot_multiplicity - 1, 0)))

    # Hard 2-loss feasibility check at exact bank root
    v0 = eigh(bank.b["H"], bank.b["S"])[1][:, 0]
    target, const = bank.target(v0, bank.root)
    target_pad = pad_target(target, len(eb.all_words))

    a2, n_sec, n_loss2 = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True
    )
    rhs2 = ambient_rhs(a2, n_sec, n_loss2, target_pad, const)
    # Check target-only vs all-Z feasibility on pure-Z block
    is_z_all = np.zeros(len(eb.all_words), dtype=bool)
    is_z_all[eb.n_target_words :] = eb.off_is_pure_z
    p_t = (np.asarray(bank.words, dtype=np.int64)[:, None] >> (2 * np.arange(eb.n))) & 3
    is_z_t = np.all((p_t == 0) | (p_t == 3), axis=1)
    is_z_all[: eb.n_target_words] = is_z_t

    z_rows = np.unique(a2[:, is_z_all].tocoo().row)
    a2_zt = a2[z_rows][:, np.flatnonzero(is_z_all[: eb.n_target_words])].toarray()
    a2_za = a2[z_rows][:, np.flatnonzero(is_z_all)].toarray()
    rhs_z = rhs2[z_rows]
    sol_t, *_ = np.linalg.lstsq(a2_zt, rhs_z, rcond=None)
    sol_a, *_ = np.linalg.lstsq(a2_za, rhs_z, rcond=None)
    res_t = np.max(np.abs(a2_zt @ sol_t - rhs_z), axis=0)
    res_a = np.max(np.abs(a2_za @ sol_a - rhs_z), axis=0)

    # Ridge clipping check at 3.92M average pilot count
    avg_n = 3920000.0 / len(bank.idx)
    raw_r_target = 0.25 * bank.sizes / (avg_n - 1.0)
    raw_r_full = 0.25 * ((1 << eb.n) - 1) / (avg_n - 1.0)

    return dict(
        bank=eb.name,
        n_qubits=eb.n,
        settings=len(bank.idx),
        target_words=eb.n_target_words,
        target_slots=int(bank.sizes.sum()),
        offlist_words=len(eb.all_words) - eb.n_target_words,
        offlist_slots=len(eb.off_rows),
        rank_sector=list(eb.rank_sector),
        rank_protected=list(eb.rank_protected),
        five_class_words=dict(zip(FIVE_CLASSES, w_cls, strict=True)),
        five_class_slots=dict(zip(FIVE_CLASSES, s_cls, strict=True)),
        pt0_contrast_dims=pt0_dims,
        offlist_pure_z_words=int(eb.off_is_pure_z.sum()),
        coherent_cross_block_words=dict(
            hits_1loss=int(eb.off_hits_1loss.sum()),
            hits_2loss=int(eb.off_hits_2loss.sum()),
            hits_fixed_pair=int(eb.off_hits_fixed_pair.sum()),
            hits_vacuum=int(eb.off_hits_vacuum.sum()),
            coherence_safe=int(eb.off_coherence_safe.sum()),
        ),
        hard_two_loss_residual_ha=dict(
            target_only_R=float(res_t[0]),
            target_only_D=float(res_t[1]),
            all_z_R=float(res_a[0]),
            all_z_D=float(res_a[1]),
        ),
        ridge_clip_at_3920k=dict(
            avg_Ng=avg_n,
            target_frac_floor=float(np.mean(raw_r_target <= 0.025)),
            target_max_raw=float(raw_r_target.max()),
            full_masks_raw=float(raw_r_full),
        ),
    )


def run_rp02_bank(
    bank_name: str,
    profile: str,
    families: list[int],
    pools: list[str],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run RP-02 marginal calibration sensitivity, Pareto frontier, and epoch-2 transfer."""
    t0 = time.monotonic()
    state, eb = load_bank_state(bank_name, cache_dir)
    bank = state[0]
    a_amb, n_sec, n_loss = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False
    )

    # Pre-build pool reader tables and ambient B matrices + Q_B once per bank!
    pool_specs: dict[str, dict[str, Any]] = {}
    for pool in pools:
        idx_g, m_g, s_g, l_g, extra_pt0 = select_pool_readers(eb, pool)
        p_mat = build_reader_aggregation(idx_g, len(eb.all_words))
        if extra_pt0 is not None:
            a_use = vstack([a_amb, extra_pt0], format="csr")
        else:
            a_use = a_amb
        b_mat = (a_use @ p_mat).tocsr()
        pool_specs[pool] = dict(
            idx_g=idx_g,
            m_g=m_g,
            s_g=s_g,
            l_g=l_g,
            n_readers=int(sum(len(x) for x in idx_g)),
            n_extra_rows=0 if extra_pt0 is None else extra_pt0.shape[0],
            b_mat=b_mat,
            q_b=None,
        )

    taus = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 200.0, 1000.0])
    per_family: list[dict[str, Any]] = []

    for fam_id in families:
        fam = simulate_family(state, bank_name, fam_id, profile=profile, extra_cal_epoch=True)
        est = fam["est"]
        factor = fam["factor"]
        est2 = fam["est_cal2"]
        factor2 = fam["factor_cal2"]
        counts = fam["counts"]
        h = fam["h_full"]
        sizes = h.sum(1)
        prob_fin = h / sizes[:, None]
        prob_end = fam["dirty_law"]

        target_pad = pad_target(fam["target"], len(eb.all_words))
        rhs_base = ambient_rhs(a_amb, n_sec, n_loss, target_pad, fam["const"])

        # Planning ratio omega = R0 / D0 from exact bank direction (or pilot estimate near 0)
        # Note on pilot direction v, R_pilot / D_pilot ~ 0; use clean pilot ratio at target weights
        omega = float(fam["exact_v"] - fam["shift"])
        d0 = 1.0
        # Keep old target ridge values frozen (per plan v2: freeze old ridge values; define new = 0.025 floor / same setting ridge)
        pen_target = ridge(bank.sizes, sizes)

        fam_rec: dict[str, Any] = dict(family=fam_id, omega=omega, pools={})
        for pool in pools:
            sp = pool_specs[pool]
            rhs_use = (
                np.vstack([rhs_base, np.zeros((sp["n_extra_rows"], 2))])
                if sp["n_extra_rows"]
                else rhs_base
            )
            fam_rec["pools"][pool] = {}
            for law_name, prob, pc in (("endpoint", prob_end, None), ("finite", prob_fin, sizes)):
                cov, jac, widths = moments_for_readers(
                    est, prob, factor, sp["m_g"], sp["s_g"], sp["l_g"], pc
                )
                # Freeze ridge per setting at target's setting ridge (0.025 on 8-qubit banks)
                front = calibration_pareto_frontier(
                    cov, widths, pen_target, counts, jac, sp["b_mat"], rhs_use,
                    omega=omega, d0=d0, taus=taus, q_b=sp["q_b"],
                )
                # Cache Q_B after first family
                if sp["q_b"] is None:
                    b_infl = (rhs_use[:, 0] - omega * rhs_use[:, 1]) / d0
                    st_tmp = build_qp_state(
                        cov, widths, pen_target, counts, jac, sp["b_mat"], b_infl, cal_weight=1.0
                    )
                    sp["q_b"] = st_tmp.q_b

                # Also compute actual unregularized endpoint counting var + independent cal epoch-2 var
                b_infl = (rhs_use[:, 0] - omega * rhs_use[:, 1]) / d0
                st_prot = build_qp_state(
                    cov, widths, pen_target, counts, jac, sp["b_mat"], b_infl,
                    cal_weight=1.0, q_b=sp["q_b"],
                )
                w_prot = st_prot.w0[:, 0]
                # Unregularized endpoint counting var under dirty_law
                cov_end, jac_end, _ = moments_for_readers(
                    est, prob_end, factor, sp["m_g"], sp["s_g"], sp["l_g"], None
                )
                w_splits = np.split(w_prot, st_prot.cuts)
                unreg_shot_end = float(
                    sum(wg @ cg @ wg / float(ng) for wg, cg, ng in zip(w_splits, cov_end, counts, strict=True))
                )
                u_end = np.vstack([j for j in jac_end if len(j)])
                cal_ep1_end = float(np.sum((w_prot @ u_end) ** 2))

                # Epoch-2 independent calibration variance on the SAME weights w_prot
                _, jac_ep2, _ = moments_for_readers(
                    est2, prob_end, factor2, sp["m_g"], sp["s_g"], sp["l_g"], None
                )
                u_ep2 = np.vstack([j for j in jac_ep2 if len(j)])
                cal_ep2_end = float(np.sum((w_prot @ u_ep2) ** 2))

                fam_rec["pools"][pool][law_name] = dict(
                    # All variances scaled to mHa^2 (* 1e6)
                    proxy_shot_prot=1e6 * front["v_shot_prot"],
                    proxy_cal_prot=1e6 * front["v_cal_prot"],
                    proxy_total_prot=1e6 * front["v_total_prot"],
                    unreg_shot_end=1e6 * unreg_shot_end,
                    cal_ep1_end=1e6 * cal_ep1_end,
                    cal_ep2_end=1e6 * cal_ep2_end,
                    total_ep1_end=1e6 * (unreg_shot_end + cal_ep1_end),
                    total_ep2_end=1e6 * (unreg_shot_end + cal_ep2_end),
                    removable_frac_prot=front["removable_frac_prot"],
                    cal_floor=1e6 * front["cal_floor"],
                    whitened_rank=front["whitened_rank"],
                    v_shot_curve=[1e6 * x for x in front["v_shot_curve"]],
                    v_cal_curve=[1e6 * x for x in front["v_cal_curve"]],
                )
        per_family.append(fam_rec)

    # Aggregate means across development families
    summary: dict[str, Any] = {}
    for pool in pools:
        summary[pool] = dict(n_readers=pool_specs[pool]["n_readers"])
        for law_name in ("endpoint", "finite"):
            rows = [f["pools"][pool][law_name] for f in per_family]
            keys = (
                "proxy_shot_prot", "proxy_cal_prot", "proxy_total_prot",
                "unreg_shot_end", "cal_ep1_end", "cal_ep2_end",
                "total_ep1_end", "total_ep2_end", "removable_frac_prot", "cal_floor",
            )
            agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
            agg["v_shot_curve_mean"] = np.mean([r["v_shot_curve"] for r in rows], axis=0).tolist()
            agg["v_cal_curve_mean"] = np.mean([r["v_cal_curve"] for r in rows], axis=0).tolist()
            summary[pool][law_name] = agg

    return dict(
        bank=bank_name,
        profile=profile,
        families=families,
        taus=taus.tolist(),
        elapsed_s=round(time.monotonic() - t0, 2),
        summary=summary,
        per_family=per_family,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("benchmarks/sccg_rp01_rp02.json"))
    ap.add_argument("--n-families", type=int, default=10)
    args = ap.parse_args()

    # 1. Extended RP-01 on BeH2, LiH, H4
    rp01_ext = {}
    for name in ("beh2", "lih", "h4"):
        st, eb = load_bank_state(name)
        rp01_ext[name] = extended_rp01_summary(st, eb)
        print(f"RP-01 ext [{name}]: 5-class words={rp01_ext[name]['five_class_words']}, "
              f"Pt0={rp01_ext[name]['pt0_contrast_dims']}, "
              f"2loss_res_R(target/allZ)=({rp01_ext[name]['hard_two_loss_residual_ha']['target_only_R']:.3e}, "
              f"{rp01_ext[name]['hard_two_loss_residual_ha']['all_z_R']:.3e})", flush=True)

    # 2. RP-02 on BeH2 (Guadalupe + Boston) and LiH (Guadalupe)
    dev_fams = list(range(2000, 2000 + args.n_families))
    rp02 = {}
    rp02["beh2_guadalupe"] = run_rp02_bank(
        "beh2", "guadalupe", dev_fams, ["target", "pure_z", "pt0", "coherence_safe", "full"]
    )
    rp02["beh2_boston"] = run_rp02_bank(
        "beh2", "boston", dev_fams, ["target", "pure_z", "pt0", "coherence_safe", "full"]
    )
    # On LiH, full has 54k readers; compare target, pure_z, and pt0 (fast) + check pure_z/coherence_safe
    rp02["lih_guadalupe"] = run_rp02_bank(
        "lih", "guadalupe", dev_fams, ["target", "pure_z"]
    )

    for tag, rec in rp02.items():
        print(f"\n=== RP-02 {tag} ({len(dev_fams)} dev families, {rec['elapsed_s']}s) ===", flush=True)
        for pool, pdata in rec["summary"].items():
            for law_name in ("endpoint", "finite"):
                s = pdata[law_name]
                print(
                    f"  {pool:15s} [{law_name:8s}] n={pdata['n_readers']:5d} | "
                    f"unreg_shot={s['unreg_shot_end']:.5f} cal_ep1={s['cal_ep1_end']:.5f} "
                    f"cal_ep2={s['cal_ep2_end']:.5f} tot_ep1={s['total_ep1_end']:.5f} "
                    f"tot_ep2={s['total_ep2_end']:.5f} | rem_frac={s['removable_frac_prot']:.4f} "
                    f"floor={s['cal_floor']:.6f}",
                    flush=True,
                )

    out = dict(rp01_extended=rp01_ext, rp02=rp02)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
