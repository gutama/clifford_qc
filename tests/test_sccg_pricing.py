"""RP-05 verification suite for SCCG pricing, ambient constraints, Pareto frontier, and off-list moments."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import ridge
from benchmarks.h2o_sector_split import SectorSplit, projected_matrix
from benchmarks.sccg_core import (
    ambient_rhs,
    build_ambient_word_matrix,
    build_reader_aggregation,
    load_bank_state,
    moments_for_readers,
    pad_target,
    simulate_family,
)
from benchmarks.sccg_pricing import (
    build_qp_state,
    calibration_pareto_frontier,
    orthonormal_range_basis,
    price_block_outside_span,
    price_single_column,
    safe_screen_single_candidates,
)
from paper_calibrated_subspace.cancellation import moments, protected


def _direct_kkt(k_mat, h_vec, b_mat, b_rhs):
    """Reference dense KKT solver on compressed range(B)."""
    q_b = orthonormal_range_basis(b_mat)
    b0 = q_b.T @ b_mat
    rhs0 = q_b.T @ b_rhs
    p, r = k_mat.shape[0], b0.shape[0]
    kkt = np.block([[k_mat, -b0.T], [b0, np.zeros((r, r))]])
    sol = np.linalg.solve(kkt, np.concatenate([h_vec, rhs0]))
    w = sol[:p]
    assert np.max(np.abs(b_mat @ w - b_rhs)) < 1e-9
    val = float(0.5 * w @ k_mat @ w - h_vec @ w)
    return w, val


def test_rp05_scalar_pricing_100_random_centered():
    """Verify single-column Schur pricing against direct KKT on 100 random centered problems."""
    rng = np.random.default_rng(20261219)
    max_gain_err = 0.0
    max_t_err = 0.0
    for _ in range(100):
        sizes = [5, 7, 6]
        p = sum(sizes)
        g_new = int(rng.integers(0, len(sizes)))
        # Build block-diagonal counting covariance for old + 1 new column in setting g_new
        covs = []
        v_cross_full = np.zeros(p)
        offset = 0
        v_diag_new = 0.0
        for g, sz in enumerate(sizes):
            extra = 1 if g == g_new else 0
            x = rng.normal(size=(sz + extra, sz + extra + 4))
            mat = x @ x.T / (sz + 1) + 0.05 * np.eye(sz + extra)
            covs.append(mat[:sz, :sz])
            if extra:
                v_cross_full[offset : offset + sz] = mat[:sz, sz]
                v_diag_new = float(mat[sz, sz])
            offset += sz

        counts = rng.uniform(5.0, 20.0, size=len(sizes))
        widths = [np.ones(sz) for sz in sizes]
        ridges = np.full(len(sizes), 0.05)
        n_cal = 4
        jac_all = rng.normal(size=(p + 1, n_cal)) * 0.3
        jac_old = np.split(jac_all[:p], np.cumsum(sizes)[:-1])
        u_new = jac_all[p]

        n_pen = 3
        t_all = rng.normal(size=(n_pen, p + 1))
        d_vec = rng.normal(size=n_pen)
        gamma = float(rng.uniform(0.0, 4.0))

        m = 7
        b_all = rng.normal(size=(m, p + 1))
        b_old, a_new = b_all[:, :p], b_all[:, p]
        b_rhs = b_old @ rng.normal(size=p)

        st = build_qp_state(
            covs, widths, ridges, counts, jac_old, b_old, b_rhs,
            cal_weight=1.0, penalty_t=t_all[:, :p], penalty_d=d_vec, gamma=gamma,
        )
        # New column ridge (frozen old ridges; predefined new ridge = 0.05)
        v_cross = v_cross_full / counts[g_new]
        v_diag = (v_diag_new + 0.05) / counts[g_new]
        k_col = v_cross + jac_all[:p] @ u_new + gamma * (t_all[:, :p].T @ t_all[:, p])
        q_val = v_diag + float(u_new @ u_new) + gamma * float(t_all[:, p] @ t_all[:, p])
        h_c = gamma * float(t_all[:, p] @ d_vec)

        res = price_single_column(st, k_col, q_val, h_c, a_new)
        assert res["feasible"] and not res["degenerate"]
        assert res["gain"] <= res["ub_gain"] + 1e-12

        # Direct augmented KKT solve
        k_old_dense = np.zeros((p, p))
        off = 0
        for q_g in st.q_blocks:
            sz = len(q_g)
            k_old_dense[off : off + sz, off : off + sz] = q_g
            off += sz
        k_old_dense += st.u_lr @ st.u_lr.T
        k_aug = np.block([[k_old_dense, k_col[:, None]], [k_col[None, :], np.array([[q_val]])]])
        h_aug = np.concatenate([st.h[:, 0], [h_c]])
        w_aug, f_aug = _direct_kkt(k_aug, h_aug, b_all, b_rhs)

        gain_true = float(st.obj_quad[0]) - f_aug
        max_gain_err = max(max_gain_err, abs(res["gain"] - gain_true))
        max_t_err = max(max_t_err, abs(res["t_star"] - w_aug[-1]))

    assert max_gain_err < 1e-11
    assert max_t_err < 1e-10


def test_rp05_block_outside_span_100_random_centered():
    """Verify out-of-span block pricing (pairs, triples, general blocks) on 100 centered problems."""
    rng = np.random.default_rng(20261220)
    max_gain_err = 0.0
    max_t_err = 0.0
    for _ in range(100):
        sizes = [6, 8, 6]
        p = sum(sizes)
        q_blk = 5
        m, r = 13, 7
        u_orth, _ = np.linalg.qr(rng.normal(size=(m, m)))
        b_old = u_orth[:, :r] @ rng.normal(size=(r, p))
        # Candidate block with 2-dim out-of-span subspace across 5 columns -> nullity 3
        c_amb = u_orth[:, :r] @ rng.normal(size=(r, q_blk)) + (
            u_orth[:, r:] @ (rng.normal(size=(m - r, 2)) @ rng.normal(size=(2, q_blk)))
        )
        b_all = np.hstack([b_old, c_amb])
        b_rhs = b_old @ rng.normal(size=p)

        # Build joint SPD V_aug
        x = rng.normal(size=(p + q_blk, p + q_blk + 5))
        v_aug = x @ x.T / p + 0.05 * np.eye(p + q_blk)
        # Put V_old in one setting block for exactness of block_diag Q_g
        counts = np.array([1.0])
        widths = [np.zeros(p)]
        ridges = np.array([0.0])

        n_pen = 4
        t_all = rng.normal(size=(n_pen, p + q_blk))
        d_vec = rng.normal(size=n_pen)
        gamma = float(rng.uniform(0.0, 5.0))

        st = build_qp_state(
            [v_aug[:p, :p]], widths, ridges, counts, None, b_old, b_rhs,
            cal_weight=0.0, penalty_t=t_all[:, :p], penalty_d=d_vec, gamma=gamma,
            extra_diag_by_g=[np.zeros(p)],
        )
        e_cross = v_aug[:p, p:] + gamma * (t_all[:, :p].T @ t_all[:, p:])
        k_cand = v_aug[p:, p:] + gamma * (t_all[:, p:].T @ t_all[:, p:])
        h_cand = gamma * (t_all[:, p:].T @ d_vec)

        res = price_block_outside_span(st, e_cross, k_cand, h_cand, c_amb)
        assert res["feasible"] and not res["degenerate"] and res["null_dim"] == 3

        k_aug = v_aug + gamma * (t_all.T @ t_all)
        h_aug = gamma * (t_all.T @ d_vec)
        w_aug, f_aug = _direct_kkt(k_aug, h_aug, b_all, b_rhs)
        gain_true = float(st.obj_quad[0]) - f_aug

        max_gain_err = max(max_gain_err, abs(res["gain"] - gain_true))
        max_t_err = max(max_t_err, float(np.max(np.abs(res["t_star"] - w_aug[p:]))))

    assert max_gain_err < 1e-11
    assert max_t_err < 1e-11


def test_rp05_zero_ridge_duplicate_guard_and_positive_ridge_exact():
    """Guard zero-ridge duplicate (g~0, s~0) and verify positive-ridge duplicate matches KKT."""
    rng = np.random.default_rng(7)
    p, m = 10, 4
    x = rng.normal(size=(p, p + 4))
    v = x @ x.T + 0.1 * np.eye(p)
    b = rng.normal(size=(m, p))
    b_rhs = b @ rng.normal(size=p)
    st = build_qp_state([v], [np.ones(p)], [0.0], np.array([1.0]), None, b, b_rhs, extra_diag_by_g=[np.zeros(p)])

    # Zero-ridge exact duplicate of column 0 -> degenerate guard triggers
    res_zero = price_single_column(st, v[:, 0], float(v[0, 0]), 0.0, b[:, 0])
    assert res_zero["degenerate"] and res_zero["gain"] == 0.0

    # Positive-ridge duplicate -> strictly positive curvature and exact match
    r_new = 0.025
    res_pos = price_single_column(st, v[:, 0], float(v[0, 0]) + r_new, 0.0, b[:, 0])
    assert res_pos["feasible"] and not res_pos["degenerate"]
    k_aug = np.block([[v, v[:, :1]], [v[:1, :], np.array([[v[0, 0] + r_new]])]])
    b_aug = np.hstack([b, b[:, :1]])
    w_aug, f_aug = _direct_kkt(k_aug, np.zeros(p + 1), b_aug, b_rhs)
    assert abs(res_pos["gain"] - (float(st.obj_quad[0]) - f_aug)) < 1e-12
    assert abs(res_pos["t_star"] - w_aug[-1]) < 1e-12


def test_rp05_multi_round_out_of_span_basis_growth():
    """Accepting an out-of-span pair grows range(B), making a 3rd column individually compensable."""
    rng = np.random.default_rng(11)
    p, m, r = 10, 8, 5
    u, _ = np.linalg.qr(rng.normal(size=(m, m)))
    b_old = u[:, :r] @ rng.normal(size=(r, p))
    out_dir = u[:, r]  # single out-of-span direction
    # Opposite-sign pair outside range(B) + a 3rd column sharing out_dir
    c1 = u[:, :r] @ rng.normal(size=r) + out_dir
    c2 = u[:, :r] @ rng.normal(size=r) - out_dir
    c3 = u[:, :r] @ rng.normal(size=r) + 2.0 * out_dir
    c_pair = np.column_stack([c1, c2])

    x = rng.normal(size=(p + 3, p + 8))
    v_all = x @ x.T / p + 0.1 * np.eye(p + 3)
    b_rhs = b_old @ rng.normal(size=p)

    # Round 0: c3 alone is NOT compensable
    st0 = build_qp_state([v_all[:p, :p]], [np.ones(p)], [0.0], np.array([1.0]), None, b_old, b_rhs, extra_diag_by_g=[np.zeros(p)])
    assert not price_single_column(st0, v_all[:p, p + 2], float(v_all[p + 2, p + 2]), 0.0, c3)["feasible"]

    # Round 1: pair (c1, c2) IS compensable as a block (null_dim == 1)
    blk = price_block_outside_span(st0, v_all[:p, p : p + 2], v_all[p : p + 2, p : p + 2], np.zeros(2), c_pair)
    assert blk["feasible"] and blk["null_dim"] == 1

    # Appending individual columns [b_old, c1, c2] grows rank from r to r + 1
    b_r1 = np.hstack([b_old, c_pair])
    st1 = build_qp_state([v_all[: p + 2, : p + 2]], [np.ones(p + 2)], [0.0], np.array([1.0]), None, b_r1, b_rhs, extra_diag_by_g=[np.zeros(p + 2)])
    assert st1.rank == r + 1
    assert st1.primal_defect < 1e-11
    assert abs((float(st0.obj_quad[0]) - float(st1.obj_quad[0])) - blk["gain"]) < 1e-11

    # Round 2: with updated Q_B, c3 is NOW individually compensable!
    res3 = price_single_column(st1, v_all[: p + 2, p + 2], float(v_all[p + 2, p + 2]), 0.0, c3)
    assert res3["feasible"] and not res3["degenerate"]
    b_r2 = np.hstack([b_r1, c3[:, None]])
    w_r2, f_r2 = _direct_kkt(v_all, np.zeros(p + 3), b_r2, b_rhs)
    assert abs((float(st1.obj_quad[0]) - f_r2) - res3["gain"]) < 1e-11
    assert abs(w_r2[-1] - res3["t_star"]) < 1e-11


def test_rp05_separate_rd_vs_influence_linearity_and_safe_screening():
    """Verify separate R/D solves equal influence solve by linearity and safe screening is exact."""
    rng = np.random.default_rng(19)
    sizes = [6, 8, 6]
    p = sum(sizes)
    covs = []
    for sz in sizes:
        x = rng.normal(size=(sz, sz + 5))
        covs.append(x @ x.T / sz + 0.05 * np.eye(sz))
    counts = np.array([10.0, 15.0, 12.0])
    widths = [np.ones(sz) for sz in sizes]
    ridges = np.full(len(sizes), 0.025)
    jac = [rng.normal(size=(sz, 5)) * 0.2 for sz in sizes]
    b = rng.normal(size=(6, p))
    t_mat = rng.normal(size=(3, p))
    d_rd = rng.normal(size=(3, 2))
    b_rd = b @ rng.normal(size=(p, 2))
    gamma = 1.5
    omega, d0 = 0.07, 0.98

    st_rd = build_qp_state(
        covs, widths, ridges, counts, jac, b, b_rd,
        cal_weight=1.0, penalty_t=t_mat, penalty_d=d_rd, gamma=gamma,
    )
    b_infl = (b_rd[:, 0] - omega * b_rd[:, 1]) / d0
    d_infl = (d_rd[:, 0] - omega * d_rd[:, 1]) / d0
    st_infl = build_qp_state(
        covs, widths, ridges, counts, jac, b, b_infl,
        cal_weight=1.0, penalty_t=t_mat, penalty_d=d_infl, gamma=gamma,
    )
    w_comb = (st_rd.w0[:, 0] - omega * st_rd.w0[:, 1]) / d0
    np.testing.assert_allclose(w_comb, st_infl.w0[:, 0], atol=1e-11, rtol=1e-11)

    # Test safe screening vs exhaustive single-column pricing on 40 candidates
    n_cand = 40
    cand_g = rng.integers(0, len(sizes), size=n_cand)
    v_cross_by_g = {}
    v_diag = np.zeros(n_cand)
    u_lr = rng.normal(size=(n_cand, st_infl.u_lr.shape[1])) * 0.2
    h_c = rng.normal(size=n_cand) * 0.1
    a_amb = b @ rng.normal(size=(p, n_cand))  # all in range(B)
    a0 = st_infl.q_b.T @ a_amb
    for g in range(len(sizes)):
        pos = np.flatnonzero(cand_g == g)
        if not len(pos):
            continue
        # Ensure PSD cross block with setting g
        sz = sizes[g]
        c_cross = rng.normal(size=(sz, len(pos))) * 0.05
        v_cross_by_g[g] = c_cross / counts[g]
        v_diag[pos] = (1.5 + rng.uniform(0.1, 1.0, size=len(pos))) / counts[g]

    top, stats = safe_screen_single_candidates(
        st_infl, cand_g, v_cross_by_g, v_diag, u_lr, h_c, a0, top_k=3
    )
    # Exhaustive reference
    ex = []
    for i in range(n_cand):
        g = int(cand_g[i])
        lpos = int(np.searchsorted(np.flatnonzero(cand_g == g), i))
        k_full = np.zeros(p)
        start = int(sum(sizes[:g]))
        k_full[start : start + sizes[g]] = v_cross_by_g[g][:, lpos]
        k_full += st_infl.u_lr @ u_lr[i]
        q_val = float(v_diag[i] + u_lr[i] @ u_lr[i])
        r_i = price_single_column(st_infl, k_full, q_val, float(h_c[i]), a_amb[:, i])
        ex.append((r_i["gain"], i, r_i["t_star"]))
    ex.sort(reverse=True)
    assert stats["evaluated"] <= n_cand
    for k_rank in range(3):
        assert top[k_rank]["cand_idx"] == ex[k_rank][1]
        assert abs(top[k_rank]["gain"] - ex[k_rank][0]) < 1e-12
        assert abs(top[k_rank]["t_star"] - ex[k_rank][2]) < 1e-12


def test_rp05_pareto_frontier_matches_direct_tau_solves():
    """Verify matrix-free closed-form Pareto frontier matches direct QP solves across tau."""
    rng = np.random.default_rng(31)
    sizes = [8, 10]
    p = sum(sizes)
    covs = [((x := rng.normal(size=(sz, sz + 5))) @ x.T / sz + 0.05 * np.eye(sz)) for sz in sizes]
    counts = np.array([10.0, 14.0])
    widths = [np.ones(sz) for sz in sizes]
    ridges = np.array([0.025, 0.025])
    jac = [rng.normal(size=(sz, 7)) * 0.3 for sz in sizes]
    b = rng.normal(size=(5, p))
    b_rhs = b @ rng.normal(size=(p, 2))
    taus = np.array([0.0, 0.25, 1.0, 4.0, 50.0])

    front = calibration_pareto_frontier(
        covs, widths, ridges, counts, jac, b, b_rhs, omega=0.05, d0=0.95, taus=taus
    )
    m_t = np.vstack(jac)
    b_infl = (b_rhs[:, 0] - 0.05 * b_rhs[:, 1]) / 0.95
    st0 = build_qp_state(covs, widths, ridges, counts, jac, b, b_infl, cal_weight=0.0)
    for idx_t, tau in enumerate(taus):
        st_tau = build_qp_state(covs, widths, ridges, counts, jac, b, b_infl, cal_weight=float(tau))
        w = st_tau.w0[:, 0]
        vs = float(w @ st0.k_matvec(w))
        vc = float(np.sum((m_t.T @ w) ** 2))
        assert abs(vs - front["v_shot_curve"][idx_t]) < 1e-11
        assert abs(vc - front["v_cal_curve"][idx_t]) < 1e-11


def test_rp05_beh2_ambient_constraints_and_offlist_moments_fd():
    """Verify ambient constraints match projected_matrix + SectorSplit, and off-list moments match FD."""
    state, eb = load_bank_state("beh2")
    fam = simulate_family(state, "beh2", 2000, profile="guadalupe")
    bank = state[0]
    a_sec = state[1]
    est = fam["est"]
    factor = fam["factor"]
    h = fam["h_full"]
    sizes = h.sum(1)
    prob = h / sizes[:, None]

    # 1. Verify moments_for_readers matches cancellation.moments on target readers
    cov_ref, jac_ref, widths_ref, var_ref = moments(est, prob, factor, sizes)
    cov_new, jac_new, widths_new = moments_for_readers(
        est, prob, factor, eb.target_masks, eb.target_signs, eb.target_loc, sizes
    )
    for g in range(len(cov_ref)):
        np.testing.assert_allclose(cov_new[g], cov_ref[g], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(jac_new[g], jac_ref[g], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(widths_new[g], widths_ref[g], atol=1e-12, rtol=1e-12)

    # 2. Verify build_qp_state matches SectorSplit on BeH2 protected fit (Arm E)
    pen = ridge(bank.sizes, sizes)
    b_prot, rhs_prot = protected(bank, a_sec, fam["target"], fam["const"])
    w_ref, _ = SectorSplit(bank.idx, (cov_ref, jac_ref, widths_ref, var_ref), pen, b_prot).solve(
        rhs_prot, fam["counts"]
    )
    a_amb, n_sec, n_loss = build_ambient_word_matrix(
        eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False
    )
    p_target = build_reader_aggregation(eb.target_idx, len(eb.all_words))
    target_pad = pad_target(fam["target"], len(eb.all_words))
    rhs_amb = ambient_rhs(a_amb, n_sec, n_loss, target_pad, fam["const"])
    st_e = build_qp_state(
        cov_new, widths_new, pen, fam["counts"], jac_new, a_amb @ p_target, rhs_amb, cal_weight=1.0
    )
    np.testing.assert_allclose(st_e.w0, np.vstack(w_ref), atol=1e-8, rtol=1e-8)

    # Also verify projected_matrix agrees with target on sector
    c_sol = p_target @ st_e.w0
    diff_mat = projected_matrix(eb.all_words, c_sol - target_pad, eb.n, eb.basis)
    assert float(np.max(np.abs(diff_mat))) < 1e-9

    # 3. Finite-difference verification of off-list moments_for_readers (X/Y and high-weight Z)
    # Pick 12 off-list readers across settings (mix of pure-Z high weight and zero-mean X/Y)
    g_sel = [0, 5, 12]
    m_sel = [eb.off_masks[g][:4] for g in g_sel]
    s_sel = [eb.off_signs[g][:4] for g in g_sel]
    l_sel = [eb.off_loc[g][:4] for g in g_sel]
    masks_sub = [m_sel[g_sel.index(g)] if g in g_sel else np.zeros(0, dtype=np.int64) for g in range(len(eb.gates))]
    signs_sub = [s_sel[g_sel.index(g)] if g in g_sel else np.zeros(0, dtype=float) for g in range(len(eb.gates))]
    locs_sub = [l_sel[g_sel.index(g)] if g in g_sel else np.zeros((0, eb.target_loc[0].shape[1]), dtype=np.int64) for g in range(len(eb.gates))]

    _, jac_off, _ = moments_for_readers(est, prob, factor, masks_sub, signs_sub, locs_sub, sizes)
    u_off = np.vstack([j for j in jac_off if len(j)])  # (12, p_cal)
    # Random linear functional on those 12 off-list readers; compare ||w^T U||^2 against
    # full-register + refresh central finite differences through Analysis!
    rng = np.random.default_rng(123)
    w_test = rng.normal(size=len(u_off))
    var_analytic = float(np.sum((w_test @ u_off) ** 2))

    # Build direct mean evaluator as a function of register frequencies & refresh rates
    g_flat = np.repeat(g_sel, 4)
    m_flat = np.concatenate(m_sel)
    s_flat = np.concatenate(s_sel)
    l_flat = np.vstack(l_sel)

    # Check assignment-register derivative by central finite differences on a block entry
    # holding learned graph structure fixed!
    from benchmarks.mixed_channel import bits as mbits

    eps_reg = 1e-6
    hist_f = fam["data"]["hist"].astype(float)
    row_sizes = hist_f.sum(1)
    p_reg = hist_f / row_sizes[:, None]
    bits_n = mbits(eb.n)
    sites_list = [sites for sites, _ in est.blocks]

    def eval_from_p_reg(p_mat: np.ndarray) -> float:
        # Marginalize p_mat into fixed block matrices + singleton rates (matching calibration())
        blocks_eval = []
        for sites in sites_list:
            k = 1 << len(sites)
            idx_loc = bits_n[:, sites] @ (1 << np.arange(len(sites) - 1, -1, -1))
            mat_b = np.zeros((k, k), dtype=float)
            for a_i in range(k):
                rows_a = idx_loc == a_i
                for b_j in range(k):
                    cols_b = idx_loc == b_j
                    mat_b[b_j, a_i] = p_mat[np.ix_(rows_a, cols_b)].sum() * (k / len(p_mat))
            blocks_eval.append((sites, mat_b))
        # Singleton rates from same register
        a_s = np.zeros(eb.n)
        b_s = np.zeros(eb.n)
        for q_i in range(eb.n):
            is_one = bits_n[:, q_i] == 1
            a_s[q_i] = p_mat[np.ix_(~is_one, is_one)].sum() * (2.0 / len(p_mat))
            b_s[q_i] = p_mat[np.ix_(is_one, ~is_one)].sum() * (2.0 / len(p_mat))
        det_s = 1.0 - a_s - b_s
        p_r = fam["data"]["refresh"].astype(float) / est.refresh_shots
        contrast = 1.0 - p_r.sum(axis=1)
        probes = np.array([loc[0] for loc in t.locations(eb.n)])
        lengths = np.array([128] * eb.n + [64] * (eb.n // 2))
        log_inv = np.log(det_s[probes] / contrast) / lengths
        dual_eval = [(g_s, np.linalg.inv(m_s)) for g_s, m_s in blocks_eval]
        z_cur = t.walsh(t.apply(prob, dual_eval))
        sc = s_flat * np.exp(l_flat @ log_inv)
        return float((z_cur[g_flat, m_flat] * sc) @ w_test)

    # Check directional derivative along a random zero-row-sum perturbation of p_reg
    delta_p = rng.normal(size=p_reg.shape)
    delta_p -= delta_p.mean(axis=1, keepdims=True)
    fd_dir = (eval_from_p_reg(p_reg + eps_reg * delta_p) - eval_from_p_reg(p_reg - eps_reg * delta_p)) / (
        2.0 * eps_reg
    )

    # Compare against analytic gradient from interval_general on synthetic (W_R=w_test, W_D=0, const_D=1)
    w_by_g = []
    ptr = 0
    for g in range(len(eb.gates)):
        k_g = len(masks_sub[g])
        if k_g:
            col = np.column_stack([w_test[ptr : ptr + k_g], np.zeros(k_g)])
            ptr += k_g
        else:
            col = np.zeros((0, 2))
        w_by_g.append(col)
    from benchmarks.sccg_core import interval_general, score_tables_general
    from paper_calibrated_subspace.covariance import block_gradient, gate_partials, lift

    tables, scaled_w = score_tables_general(est, w_by_g, masks_sub, signs_sub, locs_sub)
    grad_an = lift(block_gradient(prob, tables[0], est.blocks, eb.n), eb.n)
    z_base = t.walsh(t.apply(prob, est.dual))
    sc_base = s_flat * np.exp(l_flat @ est.fit.log_inverse)
    shared_an, _ = gate_partials(est.fit, l_flat, z_base[g_flat, m_flat] * sc_base * w_test, eb.n)
    grad_an += shared_an
    an_dir = float(np.sum(grad_an * delta_p))
    np.testing.assert_allclose(an_dir, fd_dir, rtol=1e-6, atol=1e-10)

    # Check refresh derivatives by central differences on refresh counts
    eps_ref = 1e-4
    ref_base = fam["data"]["refresh"].astype(float)
    p_ref = ref_base.ravel() / est.refresh_shots
    fd_ref_var = 0.0
    for idx_r in range(ref_base.size):
        r_plus = ref_base.copy().ravel()
        r_minus = ref_base.copy().ravel()
        r_plus[idx_r] += eps_ref * est.refresh_shots
        r_minus[idx_r] -= eps_ref * est.refresh_shots

        def eval_ref(r_vec):
            p_r = r_vec.reshape(ref_base.shape) / est.refresh_shots
            contrast = 1.0 - p_r.sum(axis=1)
            probes = np.array([loc[0] for loc in t.locations(eb.n)])
            lengths = np.array([128] * eb.n + [64] * (eb.n // 2))
            cal_s = t.assignment(*np.array([[m[1, 0], m[0, 1]] for _, m in est.sites]).T)
            log_inv = np.log(cal_s.cal.determinants[probes] / contrast) / lengths
            z_cur = t.walsh(t.apply(prob, est.dual))
            sc = s_flat * np.exp(l_flat @ log_inv)
            return float((z_cur[g_flat, m_flat] * sc) @ w_test)

        deriv = (eval_ref(r_plus) - eval_ref(r_minus)) / (2.0 * eps_ref)
        fd_ref_var += (deriv**2) * p_ref[idx_r] * (1.0 - p_ref[idx_r]) / est.refresh_shots

    var_ref_analytic = float(np.sum((w_test @ u_off[:, -ref_base.size :]) ** 2))
    np.testing.assert_allclose(var_ref_analytic, fd_ref_var, rtol=1e-6, atol=1e-12)

    _, _, parts = interval_general(
        est, prob * fam["counts"][:, None], tables, scaled_w, masks_sub, locs_sub, np.array([0.0, 1.0])
    )
    assert parts is not None
    np.testing.assert_allclose(1e6 * var_analytic, float(parts[1] + parts[2]), rtol=1e-7, atol=1e-10)


def test_safe_screen_near_zero_and_negative_unconstrained_curvature() -> None:
    """Near-zero sigma_unc must get +inf UB and evaluate exact constrained curvature; negative sigma_unc is non-PSD."""
    # Exact scalar counterexample: K = B = b = 1, k = 0.5, q = 0.25 + 1e-12, a = 1, h = 0
    # Unconstrained curvature sigma_unc = 1e-12 <= curv_rel_tol, but constrained sigma = 0.25 + 1e-12 and gain = 0.5.
    st = build_qp_state(
        cov_by_g=[np.array([[1.0]])],
        widths_by_g=[np.array([0.0])],
        ridge_by_g=[0.0],
        counts=np.array([1.0]),
        jac_by_g=[np.zeros((1, 0))],
        b_amb=np.array([[1.0]]),
        b_rhs=np.array([[1.0]]),
        cal_weight=0.0,
    )
    a_amb = np.array([1.0])
    a0 = st.q_b.T @ a_amb  # [[1.0]] or [1.0]

    exact_near_zero = price_single_column(st, np.array([0.5]), 0.25 + 1e-12, 0.0, a_amb)
    assert exact_near_zero["feasible"] is True
    assert exact_near_zero["non_psd"] is False
    assert exact_near_zero["degenerate"] is False
    assert np.isinf(exact_near_zero["ub_gain"])
    np.testing.assert_allclose(exact_near_zero["sigma"], 0.25 + 1e-12, rtol=1e-10)
    np.testing.assert_allclose(exact_near_zero["gain"], 0.5, rtol=1e-10)

    top_nz, stats_nz = safe_screen_single_candidates(
        st,
        cand_settings=np.array([0]),
        cand_v_cross_by_g={0: np.array([[0.5]])},
        cand_v_diag=np.array([0.25 + 1e-12]),
        cand_u_lr=np.zeros((1, 0)),
        cand_h=np.array([0.0]),
        cand_a0=a0.reshape(1, 1),
        top_k=1,
    )
    assert len(top_nz) == 1
    assert np.isinf(top_nz[0]["ub"])
    np.testing.assert_allclose(top_nz[0]["sigma"], exact_near_zero["sigma"], rtol=1e-12)
    np.testing.assert_allclose(top_nz[0]["gain"], exact_near_zero["gain"], rtol=1e-12)
    assert stats_nz == dict(total=1, evaluated=1, pruned=0, non_psd=0)

    # Materially negative unconstrained curvature (sigma_unc = -1e-3) is classified as non_psd, not pruned
    exact_neg = price_single_column(st, np.array([0.5]), 0.25 - 1e-3, 0.0, a_amb)
    assert exact_neg["non_psd"] is True
    assert exact_neg["gain"] == 0.0

    top_mix, stats_mix = safe_screen_single_candidates(
        st,
        cand_settings=np.array([0, 0]),
        cand_v_cross_by_g={0: np.array([[0.5, 0.5]])},
        cand_v_diag=np.array([0.25 - 1e-3, 0.25 + 1e-12]),
        cand_u_lr=np.zeros((2, 0)),
        cand_h=np.array([0.0, 0.0]),
        cand_a0=np.hstack([a0.reshape(1, 1), a0.reshape(1, 1)]),
        top_k=2,
    )
    assert len(top_mix) == 1
    assert top_mix[0]["cand_idx"] == 1
    np.testing.assert_allclose(top_mix[0]["gain"], 0.5, rtol=1e-10)
    assert stats_mix == dict(total=2, evaluated=1, pruned=0, non_psd=1)

