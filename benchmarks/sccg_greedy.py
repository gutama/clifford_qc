"""Greedy SCCG column + block generation with safe screening, G-controls, and validation-path selection."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, vstack

from benchmarks.sccg_core import (
    ExpandedBank,
    ambient_rhs,
    build_ambient_word_matrix,
    build_reader_aggregation,
    loss_diagonal_matrix,
    moments_for_readers,
    pad_target,
    two_loss_states,
    word_bitmasks,
)
from benchmarks.sccg_pricing import (
    RANK_TOL,
    QPState,
    build_qp_state,
    price_block_outside_span,
    safe_screen_single_candidates,
)
from benchmarks.sccg_rp01_rp02 import select_pool_readers


def eval_validation_variance(
    w_rd: np.ndarray,
    omega: float,
    d0: float,
    cov_val_by_g: list[np.ndarray],
    jac_val_by_g: list[np.ndarray],
    counts: np.ndarray,
    cuts: np.ndarray,
    *,
    penalty_t: csr_matrix | None = None,
    penalty_d: np.ndarray | None = None,
    gamma: float = 0.0,
) -> float:
    """Unregularized out-of-sample first-order variance (+ optional soft penalty) on validation pilot."""
    w_infl = (w_rd[:, 0] - omega * w_rd[:, 1]) / d0
    w_splits = np.split(w_infl, cuts)
    v_shot = float(
        sum(wg @ cg @ wg / float(ng) for wg, cg, ng in zip(w_splits, cov_val_by_g, counts, strict=True) if len(wg))
    )
    u_val = np.vstack([j for j in jac_val_by_g if len(j)])
    v_cal = float(np.sum((w_infl @ u_val) ** 2))
    v_pen = 0.0
    if penalty_t is not None and gamma > 0.0:
        d_infl = np.zeros(penalty_t.shape[0]) if penalty_d is None else (penalty_d[:, 0] - omega * penalty_d[:, 1]) / d0
        res = penalty_t @ w_infl - d_infl
        v_pen = float(gamma * (res @ res))
    return v_shot + v_cal + v_pen


def run_sccg_path(
    eb: ExpandedBank,
    est: Any,
    factor: np.ndarray,
    prob_fit: np.ndarray,
    pilot_counts_fit: np.ndarray | None,
    counts: np.ndarray,
    ridge_by_g: np.ndarray,
    target: np.ndarray,
    const: np.ndarray,
    *,
    omega: float = 0.0,
    d0: float = 1.0,
    pool: str = "coherence_safe",
    method: str = "sccg",
    max_added: int = 200,
    batch_size: int = 10,
    allow_blocks: bool = True,
    hard_two_loss: bool = False,
    gamma_2l: float = 0.0,
    rel_gain_tol: float = 1e-6,
    seed: int = 42,
    # Optional validation data for path scoring
    val_est: Any | None = None,
    val_factor: np.ndarray | None = None,
    prob_val: np.ndarray | None = None,
    pilot_counts_val: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run iterative SCCG (or matched random_feasible / grad_only G-control) along a sparsity path.

    Starts from target readers (Arm E) — or target + pure-Z minimal basis if hard_two_loss=True
    on a bank where Arm E alone is infeasible — and adds up to max_added readers in batches.
    Returns the full trajectory of active sets, weights, objective values, safe-screening stats,
    and optional out-of-sample validation variances.
    """
    t_start = time.monotonic()
    n_g = len(eb.target_idx)
    rng = np.random.default_rng(seed)

    # 1. Build full eligible pool (target + eligible off-list) and precompute moments once
    idx_all, masks_all, signs_all, loc_all, extra_pt0 = select_pool_readers(eb, pool)
    # Identify target vs off-list local positions inside each setting
    n_t_by_g = [len(x) for x in eb.target_idx]
    n_tot_by_g = [len(x) for x in idx_all]
    target_slots = int(sum(n_t_by_g))

    cov_full, jac_full, wid_full = moments_for_readers(
        est, prob_fit, factor, masks_all, signs_all, loc_all, pilot_counts_fit
    )
    if prob_val is not None:
        cov_val_full, jac_val_full, _ = moments_for_readers(
            val_est or est,
            prob_val,
            val_factor if val_factor is not None else factor,
            masks_all,
            signs_all,
            loc_all,
            pilot_counts_val,
        )
    else:
        cov_val_full = jac_val_full = None

    # Precompute frozen diagonal ridges per setting for ALL pool slots
    diag_ridge_full = [
        float(ridge_by_g[g]) * np.maximum(1.0, (wid_full[g] / 2.0) ** 2)
        for g in range(n_g)
    ]

    # Ambient word constraint matrix
    a_amb, n_sec, n_loss = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=hard_two_loss
    )
    target_pad = pad_target(target, len(eb.all_words))
    rhs_base = ambient_rhs(a_amb, n_sec, n_loss, target_pad, const)
    if extra_pt0 is not None:
        a_use = vstack([a_amb, extra_pt0], format="csr")
        rhs_rd = np.vstack([rhs_base, np.zeros((extra_pt0.shape[0], 2))])
    else:
        a_use = a_amb
        rhs_rd = rhs_base
    rhs_infl = (rhs_rd[:, 0] - omega * rhs_rd[:, 1]) / d0

    l_2l_word = loss_diagonal_matrix(eb.n, two_loss_states(eb.n, eb.hf), eb.all_words) if gamma_2l > 0.0 else None
    d_2l_rd = np.tile(-const[None, :], (l_2l_word.shape[0], 1)) if l_2l_word is not None else None
    d_2l_infl = (
        (d_2l_rd[:, 0] - omega * d_2l_rd[:, 1]) / d0 if d_2l_rd is not None else None
    )

    # Precompute per-slot ambient columns & (flip, #Y mod 2) keys for off-list candidates
    # Represent active mask per setting as boolean array over 0..n_tot_by_g[g]-1
    active_by_g = [np.zeros(n_tot_by_g[g], dtype=bool) for g in range(n_g)]
    for g in range(n_g):
        active_by_g[g][: n_t_by_g[g]] = True

    # If hard_two_loss=True and Arm E alone is infeasible, seed with the MINIMAL subset of
    # pure-Z off-list readers needed to place rhs_rd inside range(B) (1 reader on BeH2 & LiH).
    seed_added = 0
    if hard_two_loss:
        from benchmarks.sccg_pricing import orthonormal_range_basis

        p_t = build_reader_aggregation([idx_all[g][: n_t_by_g[g]] for g in range(n_g)], len(eb.all_words))
        b_t = (a_use @ p_t).tocsr()
        q_cur = orthonormal_range_basis(b_t)
        r_perp = rhs_rd - q_cur @ (q_cur.T @ rhs_rd)
        if float(np.linalg.norm(r_perp)) > 1e-10:
            flip_all, _, _ = word_bitmasks(eb.all_words, eb.n)
            # Collect first-available off-list reader per pure-Z off-list word
            z_slots: list[tuple[int, int, int]] = []
            seen_z: set[int] = set()
            for g in range(n_g):
                for loc_i in range(n_t_by_g[g], n_tot_by_g[g]):
                    wid = int(idx_all[g][loc_i])
                    if flip_all[wid] == 0 and wid not in seen_z:
                        z_slots.append((g, loc_i, wid))
                        seen_z.add(wid)
            a_z = a_use[:, [w for _, _, w in z_slots]].toarray()
            while True:
                r_perp = rhs_rd - q_cur @ (q_cur.T @ rhs_rd)
                if float(np.linalg.norm(r_perp)) <= 1e-10:
                    break
                az_perp = a_z - q_cur @ (q_cur.T @ a_z)
                norms = np.linalg.norm(az_perp, axis=0)
                valid = norms > 1e-10
                if not np.any(valid):
                    raise ValueError("hard_two_loss remains infeasible even with all pure-Z off-list words")
                scores = np.zeros(len(z_slots), dtype=float)
                scores[valid] = np.linalg.norm(az_perp[:, valid].T @ r_perp, axis=1) / norms[valid]
                j_best = int(np.argmax(scores))
                g_b, loc_b, _ = z_slots[j_best]
                active_by_g[g_b][loc_b] = True
                seed_added += 1
                u_new = az_perp[:, j_best] / norms[j_best]
                q_cur = np.column_stack([q_cur, u_new])
    if seed_added > max_added:
        raise ValueError(f"hard_two_loss required {seed_added} seed readers, exceeding max_added={max_added}")

    # Precompute word flip/quadrature keys for block grouping
    flip_w, _, yc_w = word_bitmasks(eb.all_words, eb.n)
    bucket_of_word = 2 * flip_w + (yc_w % 2)

    def solve_active(q_b_hint: np.ndarray | None = None) -> tuple[QPState, QPState, list[np.ndarray]]:
        act_idx = [idx_all[g][active_by_g[g]] for g in range(n_g)]
        act_cov = [cov_full[g][np.ix_(active_by_g[g], active_by_g[g])] for g in range(n_g)]
        act_jac = [jac_full[g][active_by_g[g]] for g in range(n_g)]
        act_wid = [wid_full[g][active_by_g[g]] for g in range(n_g)]
        act_diag = [diag_ridge_full[g][active_by_g[g]] for g in range(n_g)]
        p_act = build_reader_aggregation(act_idx, len(eb.all_words))
        b_act = (a_use @ p_act).tocsr()
        t_act = (l_2l_word @ p_act).tocsr() if l_2l_word is not None else None
        st_infl = build_qp_state(
            act_cov, act_wid, ridge_by_g, counts, act_jac, b_act, rhs_infl,
            cal_weight=1.0, penalty_t=t_act, penalty_d=d_2l_infl, gamma=gamma_2l,
            q_b=q_b_hint, extra_diag_by_g=act_diag,
        )
        st_rd = build_qp_state(
            act_cov, act_wid, ridge_by_g, counts, act_jac, b_act, rhs_rd,
            cal_weight=1.0, penalty_t=t_act, penalty_d=d_2l_rd, gamma=gamma_2l,
            q_b=st_infl.q_b, extra_diag_by_g=act_diag,
        )
        # Verify R/D vs influence linearity
        w_comb = (st_rd.w0[:, 0] - omega * st_rd.w0[:, 1]) / d0
        assert float(np.max(np.abs(w_comb - st_infl.w0[:, 0]))) < 1e-8
        return st_infl, st_rd, act_idx

    def snapshot(step: int, added_count: int, st_infl: QPState, st_rd: QPState,
                 act_idx: list[np.ndarray], round_info: dict[str, Any]) -> dict[str, Any]:
        # Compute full objective including constant 1/2 gamma ||d||^2
        const_pen = 0.5 * gamma_2l * float(d_2l_infl @ d_2l_infl) if (gamma_2l > 0 and d_2l_infl is not None) else 0.0
        obj_val = float(st_infl.obj_quad[0]) + const_pen
        val_var = None
        if cov_val_full is not None and jac_val_full is not None:
            v_cov = [cov_val_full[g][np.ix_(active_by_g[g], active_by_g[g])] for g in range(n_g)]
            v_jac = [jac_val_full[g][active_by_g[g]] for g in range(n_g)]
            p_act = build_reader_aggregation(act_idx, len(eb.all_words))
            t_act = (l_2l_word @ p_act).tocsr() if l_2l_word is not None else None
            val_var = 1e6 * eval_validation_variance(
                st_rd.w0, omega, d0, v_cov, v_jac, counts, st_rd.cuts,
                penalty_t=t_act, penalty_d=d_2l_rd, gamma=gamma_2l,
            )
        return dict(
            step=step,
            added=added_count,
            n_active=st_infl.n_readers,
            rank=st_infl.rank,
            obj_mha2=2e6 * obj_val,  # unhalved proxy variance in mHa^2
            val_var_mha2=val_var,
            primal_defect=st_infl.primal_defect,
            w_rd=st_rd.w0.copy(),
            active_masks=[m.copy() for m in active_by_g],
            **round_info,
        )

    st_infl, st_rd, act_idx = solve_active()
    n_init = st_infl.n_readers
    assert n_init == target_slots + seed_added
    path: list[dict[str, Any]] = [
        snapshot(
            0,
            n_init - target_slots,
            st_infl,
            st_rd,
            act_idx,
            dict(kind="init", pruned=0, evaluated=0, post_seed_added=0),
        )
    ]
    prev_obj = path[0]["obj_mha2"]

    # Cache dense Q_B^T A_use once per rank change for fast column span projection
    q_b_cached = st_infl.q_b
    a_use_csc = a_use.tocsc()
    cached_block_rank = -1
    cached_comp_blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # Cache word-level span status & a0 per Q_B version (invalidated only when a block expands Q_B)
    q_b_version = 0
    span_cache_ver = -1
    w_in_span_all = np.zeros(len(eb.all_words), dtype=bool)
    a0_all_words = np.zeros((0, 0), dtype=float)
    a_uniq_pool: np.ndarray | None = None
    pool_uniq_w = np.unique(np.concatenate([idx_all[g][n_t_by_g[g] :] for g in range(n_g)])) if any(n_tot_by_g[g] > n_t_by_g[g] for g in range(n_g)) else np.zeros(0, dtype=np.int64)
    w_to_pool_col = np.full(len(eb.all_words), -1, dtype=np.int32)
    if len(pool_uniq_w):
        w_to_pool_col[pool_uniq_w] = np.arange(len(pool_uniq_w), dtype=np.int32)
        a_uniq_pool = a_use_csc[:, pool_uniq_w].toarray()

    step = 0
    total_evaluated = 0
    total_pruned = 0
    block_accepts = 0

    while (st_infl.n_readers - target_slots) < max_added:
        step += 1
        rem_budget = max_added - (st_infl.n_readers - target_slots)
        k_take = min(batch_size, rem_budget)

        # Gather all inactive candidates across settings
        cand_g_list = []
        cand_loc_list = []
        cand_wid_list = []
        for g in range(n_g):
            inact = np.flatnonzero(~active_by_g[g])
            if len(inact):
                cand_g_list.append(np.full(len(inact), g, dtype=np.int32))
                cand_loc_list.append(inact.astype(np.int32))
                cand_wid_list.append(idx_all[g][inact].astype(np.int32))
        if not cand_g_list:
            break
        cand_g = np.concatenate(cand_g_list)
        cand_loc = np.concatenate(cand_loc_list)
        cand_wid = np.concatenate(cand_wid_list)

        # Recompute word-level span membership ONLY when Q_B changes!
        if span_cache_ver != q_b_version:
            assert a_uniq_pool is not None
            a0_pool = q_b_cached.T @ a_uniq_pool  # (r, n_pool_uniq)
            perp_pool = a_uniq_pool - q_b_cached @ a0_pool
            col_norms_u = np.linalg.norm(a_uniq_pool, axis=0)
            perp_norms_u = np.linalg.norm(perp_pool, axis=0)
            in_span_u = perp_norms_u <= RANK_TOL * np.maximum(1.0, col_norms_u)
            w_in_span_all = np.zeros(len(eb.all_words), dtype=bool)
            w_in_span_all[pool_uniq_w] = in_span_u
            a0_all_words = a0_pool
            span_cache_ver = q_b_version
            cached_block_rank = -1

        in_span = w_in_span_all[cand_wid]
        single_pos = np.flatnonzero(in_span)
        out_pos = np.flatnonzero(~in_span)

        # Option A: Score individually compensable candidates
        best_single_gain = 0.0
        chosen_single: list[tuple[int, int]] = []
        round_eval = 0
        round_pruned = 0

        if len(single_pos):
            sg = cand_g[single_pos]
            sloc = cand_loc[single_pos]
            swid = cand_wid[single_pos]
            sa0 = a0_all_words[:, w_to_pool_col[swid]]

            # Build per-setting cross covariance blocks and low-rank vectors
            v_cross_by_g: dict[int, np.ndarray] = {}
            v_diag = np.empty(len(single_pos), dtype=float)
            h_list = np.zeros(len(single_pos), dtype=float)
            t_cand_cols = l_2l_word[:, swid].toarray() if l_2l_word is not None else None

            for g in np.unique(sg):
                g_int = int(g)
                p_sub = np.flatnonzero(sg == g_int)
                locs_sub = sloc[p_sub]
                act_locs = np.flatnonzero(active_by_g[g_int])
                v_cross_by_g[g_int] = cov_full[g_int][np.ix_(act_locs, locs_sub)] / float(counts[g_int])
                v_diag[p_sub] = (
                    np.diag(cov_full[g_int])[locs_sub] + diag_ridge_full[g_int][locs_sub]
                ) / float(counts[g_int])
            u_cal = np.vstack([jac_full[int(g)][int(loc_i)] for g, loc_i in zip(sg, sloc, strict=True)])
            if t_cand_cols is not None and gamma_2l > 0.0:
                u_lr_cand = np.hstack([u_cal, np.sqrt(gamma_2l) * t_cand_cols.T])
                assert d_2l_infl is not None
                h_list = gamma_2l * (t_cand_cols.T @ d_2l_infl)
            else:
                u_lr_cand = u_cal

            if method == "sccg":
                top_s, sc_stats = safe_screen_single_candidates(
                    st_infl, sg, v_cross_by_g, v_diag, u_lr_cand, h_list, sa0, top_k=k_take
                )
                round_eval = sc_stats["evaluated"]
                round_pruned = sc_stats["pruned"]
                total_evaluated += round_eval
                total_pruned += round_pruned
                if top_s:
                    best_single_gain = float(top_s[0]["gain"])
                    chosen_single = [(int(sg[e["cand_idx"]]), int(sloc[e["cand_idx"]])) for e in top_s]
            elif method == "grad_only":
                w0_splits = np.split(st_infl.w0[:, 0], st_infl.cuts)
                z0 = st_infl.u_lr.T @ st_infl.w0[:, 0] if st_infl.u_lr.shape[1] else np.zeros(0)
                nu0 = st_infl.nu0[:, 0]
                psi_all = np.empty(len(single_pos), dtype=float)
                for g_int, vc_g in v_cross_by_g.items():
                    p_sub = np.flatnonzero(sg == g_int)
                    pg = vc_g.T @ w0_splits[g_int] if len(w0_splits[g_int]) else np.zeros(len(p_sub))
                    if st_infl.u_lr.shape[1]:
                        pg = pg + u_lr_cand[p_sub] @ z0
                    psi_all[p_sub] = pg - h_list[p_sub] - (sa0[:, p_sub].T @ nu0)
                top_idx = np.argsort(-np.abs(psi_all))[:k_take]
                best_single_gain = float(np.max(np.abs(psi_all[top_idx]))) if len(top_idx) else 0.0
                chosen_single = [(int(sg[i]), int(sloc[i])) for i in top_idx]
                round_eval = len(single_pos)
            elif method == "random_feasible":
                pick = rng.choice(len(single_pos), size=min(k_take, len(single_pos)), replace=False)
                chosen_single = [(int(sg[i]), int(sloc[i])) for i in pick]
                best_single_gain = 1.0
            else:
                raise ValueError(f"unknown method: {method}")

        # Option B: Check compensable out-of-span blocks (sharing W_C across sccg, grad_only, random_feasible)
        best_block_score = 0.0
        chosen_block: list[tuple[int, int]] = []
        chosen_block_total_gain = 0.0
        feasible_rand_blocks: list[list[tuple[int, int]]] = []
        if allow_blocks and len(out_pos) >= 2 and rem_budget >= 2:
            if cached_block_rank != q_b_version:
                cached_comp_blocks = []
                out_g = cand_g[out_pos]
                out_loc = cand_loc[out_pos]
                out_wid = cand_wid[out_pos]
                out_bkt = bucket_of_word[out_wid]
                assert a_uniq_pool is not None
                for bkt_id in np.unique(out_bkt):
                    b_pos = np.flatnonzero(out_bkt == bkt_id)
                    if len(b_pos) < 2:
                        continue
                    sub_blocks = []
                    if len(b_pos) <= 24:
                        sub_blocks.append(b_pos)
                    else:
                        w_in_b = out_wid[b_pos]
                        uw_b, cnt_b = np.unique(w_in_b, return_counts=True)
                        for w_rep in uw_b[cnt_b >= 2][:4]:
                            sub_blocks.append(b_pos[w_in_b == w_rep][:2])
                        if int(bkt_id) == 0:
                            _, first_idx = np.unique(w_in_b, return_index=True)
                            if len(first_idx) >= 2:
                                sub_blocks.append(b_pos[first_idx[:24]])
                    for sb in sub_blocks:
                        bg = out_g[sb]
                        bloc = out_loc[sb]
                        bwid = out_wid[sb]
                        c_amb_b = a_uniq_pool[:, w_to_pool_col[bwid]]
                        c_in_b = a0_all_words[:, w_to_pool_col[bwid]]
                        c_perp_b = c_amb_b - q_b_cached @ c_in_b
                        _, sp_b, vt_b = np.linalg.svd(c_perp_b, full_matrices=True)
                        rk_b = int(np.count_nonzero(sp_b > RANK_TOL * max(1.0, float(sp_b[0])))) if len(sp_b) else 0
                        if rk_b < len(sb):
                            w_c = vt_b[rk_b:].T
                            a0_b = c_in_b @ w_c
                            cached_comp_blocks.append((bg, bloc, bwid, c_amb_b, w_c, a0_b))
                cached_block_rank = q_b_version

            w0_vec = st_infl.w0[:, 0]
            nu0_vec = st_infl.nu0[:, 0]
            w0_splits_b = np.split(w0_vec, st_infl.cuts)
            z0_b = st_infl.u_lr.T @ w0_vec if st_infl.u_lr.shape[1] else np.zeros(0)

            # Fast pre-scoring of cached compensable blocks by ||psi_c|| to skip zero-gradient blocks!
            scored_blocks: list[tuple[float, int, np.ndarray]] = []
            for b_i, (bg, bloc, bwid, c_amb_b, w_c, a0_b) in enumerate(cached_comp_blocks):
                m_b = len(bg)
                if m_b > rem_budget:
                    continue
                if method == "random_feasible":
                    feasible_rand_blocks.append([(int(bg[j]), int(bloc[j])) for j in range(m_b)])
                    continue
                # Fast dot-product E^T w0 without materializing full n_readers x m_b matrix
                ew0 = np.empty(m_b, dtype=float)
                u_cal_b = np.vstack([jac_full[int(g)][int(li)] for g, li in zip(bg, bloc, strict=True)])
                if l_2l_word is not None and gamma_2l > 0.0:
                    t_b = l_2l_word[:, bwid].toarray()
                    u_lr_b = np.hstack([u_cal_b, np.sqrt(gamma_2l) * t_b.T])
                    assert d_2l_infl is not None
                    h_b = gamma_2l * (t_b.T @ d_2l_infl)
                else:
                    u_lr_b = u_cal_b
                    h_b = np.zeros(m_b, dtype=float)
                for j_idx in range(m_b):
                    g_j = int(bg[j_idx])
                    l_j = int(bloc[j_idx])
                    act_locs_g = np.flatnonzero(active_by_g[g_j])
                    v_dot = float(cov_full[g_j][act_locs_g, l_j] @ w0_splits_b[g_j]) / float(counts[g_j]) if len(act_locs_g) else 0.0
                    ew0[j_idx] = v_dot
                if st_infl.u_lr.shape[1] > 0:
                    ew0 += u_lr_b @ z0_b
                psi_c = w_c.T @ (ew0 - h_b) - a0_b.T @ nu0_vec
                g_score = float(np.linalg.norm(psi_c) / np.sqrt(m_b))
                if method == "grad_only":
                    if g_score > best_block_score:
                        best_block_score = g_score
                        chosen_block_total_gain = g_score
                        chosen_block = [(int(bg[j]), int(bloc[j])) for j in range(m_b)]
                elif g_score > 1e-12:
                    scored_blocks.append((g_score, b_i, h_b))

            if method == "sccg" and scored_blocks:
                # Evaluate exact Schur gain on top gradient blocks (always includes pure-Z flip=0!)
                scored_blocks.sort(key=lambda item: -item[0])
                for _, b_i, h_b in scored_blocks[:12]:
                    bg, bloc, bwid, c_amb_b, w_c, a0_b = cached_comp_blocks[b_i]
                    m_b = len(bg)
                    e_cross = np.zeros((st_infl.n_readers, m_b), dtype=float)
                    k_cand = np.zeros((m_b, m_b), dtype=float)
                    for j_idx in range(m_b):
                        g_j = int(bg[j_idx])
                        l_j = int(bloc[j_idx])
                        start_g = int(sum(st_infl.sizes[:g_j]))
                        act_locs_g = np.flatnonzero(active_by_g[g_j])
                        if len(act_locs_g):
                            e_cross[start_g : start_g + len(act_locs_g), j_idx] = (
                                cov_full[g_j][act_locs_g, l_j] / float(counts[g_j])
                            )
                        k_cand[j_idx, j_idx] = (
                            cov_full[g_j][l_j, l_j] + diag_ridge_full[g_j][l_j]
                        ) / float(counts[g_j])
                        for j2 in range(j_idx + 1, m_b):
                            if int(bg[j2]) == g_j:
                                cov_12 = cov_full[g_j][l_j, int(bloc[j2])] / float(counts[g_j])
                                k_cand[j_idx, j2] = k_cand[j2, j_idx] = cov_12
                    u_cal_b = np.vstack([jac_full[int(g)][int(li)] for g, li in zip(bg, bloc, strict=True)])
                    if l_2l_word is not None and gamma_2l > 0.0:
                        t_b = l_2l_word[:, bwid].toarray()
                        u_lr_b = np.hstack([u_cal_b, np.sqrt(gamma_2l) * t_b.T])
                    else:
                        u_lr_b = u_cal_b
                    if st_infl.u_lr.shape[1] > 0:
                        e_cross += st_infl.u_lr @ u_lr_b.T
                        k_cand += u_lr_b @ u_lr_b.T
                    blk_res = price_block_outside_span(st_infl, e_cross, k_cand, h_b, c_amb_b)
                    if blk_res["feasible"] and not blk_res.get("degenerate", False):
                        g_per_col = blk_res["gain"] / float(m_b)
                        if g_per_col > best_block_score:
                            best_block_score = g_per_col
                            chosen_block_total_gain = float(blk_res["gain"])
                            chosen_block = [(int(bg[j]), int(bloc[j])) for j in range(m_b)]

        # Decide whether to add best block or top single batch
        if method == "random_feasible":
            if feasible_rand_blocks and (not chosen_single or rng.random() < 0.5):
                chosen_block = feasible_rand_blocks[int(rng.integers(len(feasible_rand_blocks)))]
                use_block = True
            else:
                use_block = False
        else:
            use_block = bool(chosen_block) and (best_block_score > best_single_gain or not chosen_single)
        if use_block:
            for g_i, l_i in chosen_block:
                active_by_g[g_i][l_i] = True
            block_accepts += 1
            # Recompute Q_B because out-of-span columns may expand range(B)!
            st_infl, st_rd, act_idx = solve_active(q_b_hint=None)
            q_b_cached = st_infl.q_b
            q_b_version += 1
            round_kind = f"block({len(chosen_block)})"
            pred_gain = 2e6 * chosen_block_total_gain
        elif chosen_single:
            for g_i, l_i in chosen_single:
                active_by_g[g_i][l_i] = True
            # All chosen_single are in range(Q_B), so Q_B is unchanged!
            st_infl, st_rd, act_idx = solve_active(q_b_hint=q_b_cached)
            round_kind = f"single({len(chosen_single)})"
            pred_gain = 2e6 * best_single_gain
        else:
            break

        snap = snapshot(
            step,
            st_infl.n_readers - target_slots,
            st_infl,
            st_rd,
            act_idx,
            dict(
                kind=round_kind,
                pred_gain_mha2=pred_gain,
                evaluated=round_eval,
                pruned=round_pruned,
                post_seed_added=st_infl.n_readers - n_init,
            ),
        )
        # Verify monotonicity on frozen objective (up to numerical tolerance)
        assert snap["obj_mha2"] <= prev_obj + 1e-8, (
            f"non-monotone objective: {snap['obj_mha2']} > {prev_obj}"
        )
        rel_drop = (prev_obj - snap["obj_mha2"]) / max(prev_obj, 1e-12)
        prev_obj = snap["obj_mha2"]
        path.append(snap)

        if method == "sccg" and rel_drop < rel_gain_tol and not use_block:
            break

    return dict(
        method=method,
        pool=pool,
        elapsed_s=round(time.monotonic() - t_start, 3),
        target_slots=target_slots,
        seed_added=seed_added,
        n_init=n_init,
        n_final=st_infl.n_readers,
        added=st_infl.n_readers - target_slots,
        post_seed_added=st_infl.n_readers - n_init,
        block_accepts=block_accepts,
        total_evaluated=total_evaluated,
        total_pruned=total_pruned,
        prune_rate=float(total_pruned / max(total_evaluated + total_pruned, 1)),
        path=path,
        idx_all=idx_all,
        masks_all=masks_all,
        signs_all=signs_all,
        loc_all=loc_all,
    )
