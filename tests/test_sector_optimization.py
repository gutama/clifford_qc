"""Unit and mathematical theorem tests for sector QP, calibrated group pricing, and SCCG."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clifford_qc.measurement import (
    GroupPricingContext,
    ambient_rhs,
    build_ambient_constraint_matrix,
    build_reader_aggregation,
    price_candidate_group,
    price_offlist_column,
    run_sccg_expansion,
    safe_screen_offlist,
    sector_basis,
    sector_restriction_matrix,
    select_calibrated_groups,
    solve_sector_qp,
)
import clifford_qc.measurement.sector_optimization as sec_mod
from clifford_qc.multivector import label_to_code


def _synthetic_qp_problem(seed: int = 11, *, k_lr: int = 5, with_soft_penalty: bool = False):
    rng = np.random.default_rng(seed)
    sizes = [4, 5, 4]
    n_r = sum(sizes)
    m_amb = 6
    covs = []
    widths = []
    jacs = []
    for sz in sizes:
        a = rng.normal(size=(sz, sz))
        covs.append(a @ a.T + 0.5 * np.eye(sz))
        widths.append(np.full(sz, 2.0))
        jacs.append(rng.normal(scale=0.3, size=(sz, k_lr)))
    counts = np.array([1000.0, 1500.0, 1200.0])
    ridges = np.array([0.05, 0.05, 0.05])
    # Rank-4 ambient constraint matrix embedded in m_amb=6 rows
    basis = rng.normal(size=(m_amb, 4))
    b_amb = basis @ rng.normal(size=(4, n_r))
    w_feas = rng.normal(size=(n_r, 2))
    b_rhs = b_amb @ w_feas

    if with_soft_penalty:
        t_mat = rng.normal(size=(3, n_r))
        d_vec = rng.normal(size=(3, 2))
        gamma = 0.7
    else:
        t_mat = None
        d_vec = None
        gamma = 0.0
    return covs, widths, ridges, counts, jacs, b_amb, b_rhs, t_mat, d_vec, gamma, basis


@pytest.mark.parametrize("with_soft_penalty", [False, True])
def test_price_candidate_group_exact_woodbury_schur_identity(with_soft_penalty):
    """Exact match (< 1e-9) between price_candidate_group and re-solving the augmented QP."""
    covs, widths, ridges, counts, jacs, b_amb, b_rhs, t_mat, d_vec, gamma, basis = _synthetic_qp_problem(
        seed=23, k_lr=6, with_soft_penalty=with_soft_penalty
    )
    state = solve_sector_qp(
        covs, widths, ridges, counts, jacs, b_amb, b_rhs,
        cal_weight=1.0, penalty_t=t_mat, penalty_d=d_vec, gamma=gamma,
    )
    ctx = GroupPricingContext(state, target_col=0)

    # Candidate group with 4 readers, correlated local covariance, shared U_1, and constraint columns in range(B_0)
    rng = np.random.default_rng(99)
    m1 = 4
    a1 = rng.normal(size=(m1, m1))
    cov1 = a1 @ a1.T + 0.4 * np.eye(m1)
    wid1 = np.full(m1, 2.0)
    lam1 = 0.05
    n1 = 500.0
    q1 = (cov1 + lam1 * np.eye(m1)) / n1
    u1_cal = rng.normal(scale=0.3, size=(m1, 6))
    b1_amb = basis @ rng.normal(size=(4, m1))

    if with_soft_penalty:
        assert t_mat is not None and d_vec is not None
        t1 = rng.normal(size=(3, m1))
        u1_full = np.hstack([u1_cal, math.sqrt(gamma) * t1.T])
        h1 = gamma * (t1.T @ d_vec[:, 0])
        t_aug = np.hstack([t_mat, t1])
    else:
        u1_full = u1_cal
        h1 = None
        t_aug = None

    score = price_candidate_group(ctx, q1, b1_amb, u1_full, h1=h1)

    # Re-solve the exact augmented QP with the candidate group appended
    state_aug = solve_sector_qp(
        covs + [cov1],
        widths + [wid1],
        np.r_[ridges, lam1],
        np.r_[counts, n1],
        jacs + [u1_cal],
        np.hstack([b_amb, b1_amb]),
        b_rhs,
        cal_weight=1.0,
        penalty_t=t_aug,
        penalty_d=d_vec,
        gamma=gamma,
    )
    expected_drop = 2.0 * float(state.obj_quad[0] - state_aug.obj_quad[0])
    assert math.isclose(score.delta_variance, expected_drop, rel_tol=1e-9, abs_tol=1e-10)
    w_aug_new = state_aug.weights_by_setting()[-1][:, 0]
    assert np.allclose(score.optimal_weights, w_aug_new, atol=1e-9)


def test_price_candidate_group_projects_out_of_range_constraints():
    """Candidate group hitting out-of-range rows restricts w_1 to ker(B_1^perp) cleanly."""
    covs, widths, ridges, counts, jacs, b_amb, b_rhs, _, _, _, basis = _synthetic_qp_problem(seed=5, k_lr=3)
    state = solve_sector_qp(covs, widths, ridges, counts, jacs, b_amb, b_rhs)
    ctx = GroupPricingContext(state, target_col=0)

    rng = np.random.default_rng(77)
    m1 = 4
    cov1 = np.eye(m1)
    q1 = (cov1 + 0.05 * np.eye(m1)) / 400.0
    u1 = rng.normal(scale=0.2, size=(m1, 3))
    # Build an out-of-range vector orthogonal to range(B_0)
    perp_vec = np.ones(b_amb.shape[0]) - state.q_b @ (state.q_b.T @ np.ones(b_amb.shape[0]))
    perp_vec /= np.linalg.norm(perp_vec)
    # Give two readers equal out-of-range component so their difference is feasible!
    b1_amb = basis @ rng.normal(size=(4, m1))
    b1_amb += np.outer(perp_vec, np.array([1.0, 1.0, 0.0, 0.0]))

    score = price_candidate_group(ctx, q1, b1_amb, u1)
    # Out-of-range constraint must hold: w_1[0] + w_1[1] == 0
    assert abs(float(score.optimal_weights[0] + score.optimal_weights[1])) < 1e-10

    state_aug = solve_sector_qp(
        covs + [cov1],
        widths + [np.full(m1, 2.0)],
        np.r_[ridges, 0.05],
        np.r_[counts, 400.0],
        jacs + [u1],
        np.hstack([b_amb, b1_amb]),
        b_rhs,
    )
    expected_drop = 2.0 * float(state.obj_quad[0] - state_aug.obj_quad[0])
    assert math.isclose(score.delta_variance, expected_drop, rel_tol=1e-9, abs_tol=1e-10)


def test_calibrated_group_pricing_beats_shot_only_when_calibration_dominates():
    """Calibration-aware pricing picks a calibration-canceling group over a lower-shot-variance one."""
    # Single word target w_0 + w_new = 1; incumbent has large shared calibration sensitivity z_0 = +10
    cov0 = np.array([[1.0]])
    wid0 = np.array([2.0])
    u0 = np.array([[10.0]])  # huge calibration/drift sensitivity
    b0 = np.array([[1.0]])
    rhs = np.array([1.0])
    state = solve_sector_qp([cov0], [wid0], [0.025], [1000.0], [u0], b0, rhs)
    ctx = GroupPricingContext(state)

    # Candidate A: tiny shot variance (0.1) but SAME huge calibration sensitivity (+10.0) -> cannot cancel cal!
    score_a = price_candidate_group(ctx, np.array([[0.125 / 500.0]]), np.array([[1.0]]), np.array([[10.0]]))
    # Candidate B: larger shot variance (2.0) but ZERO calibration sensitivity (0.0) -> eliminates cal error!
    score_b = price_candidate_group(ctx, np.array([[2.025 / 500.0]]), np.array([[1.0]]), np.array([[0.0]]))
    assert score_b.delta_variance > score_a.delta_variance * 10.0

    # Also test select_calibrated_groups chooses Candidate B over Candidate A
    pool = [
        (cov0, wid0, u0, b0, 0.0),
        (np.array([[0.1]]), wid0, np.array([[10.0]]), b0, 0.0),
        (np.array([[2.0]]), wid0, np.array([[0.0]]), b0, 0.0),
    ]
    sel = select_calibrated_groups(
        pool,
        initial_indices=[0],
        build_group_spec=lambda item: item,
        b_rhs=rhs,
        total_endpoint_shots=2000.0,
        max_groups=1,
        rounds=1,
        add_per_round=2,
        probe_share=0.25,
    )
    assert sel.selected_indices == (2,)
    assert sel.objective_trace[-1] < sel.objective_trace[0] * 0.05


def test_sector_constrained_objective_strictly_dominates_wordwise_theorem():
    """Verify exact theoretical inequality: J^*_sector <= J^*_wordwise on a 4-qubit spin sector."""
    n = 4
    sec = sector_basis(n, alpha=1, beta=1)
    assert len(sec) == 4  # C(2,1) * C(2,1) = 4 states
    # All pure-Z single and two-body operators (10 words, redundant on fixed (N_a, N_b)!)
    labels = ["ZIII", "IZII", "IIZI", "IIIZ", "ZZII", "ZIZI", "ZIIZ", "IZZI", "IZIZ", "IIZZ"]
    words = np.array([label_to_code(lbl) for lbl in labels], dtype=np.int64)
    a_sec = sector_restriction_matrix(words, n, [sec])
    assert a_sec.shape[0] < len(words)  # nontrivial sector nullspace!

    # Target observable and single setting reading all 10 words with heterogeneous variance + cal sensitivity
    target = np.linspace(-1.0, 1.5, len(words))
    rng = np.random.default_rng(17)
    cov = np.diag(np.linspace(0.5, 4.0, len(words)))
    widths = np.full(len(words), 2.0)
    jac = rng.normal(scale=0.5, size=(len(words), 4))
    p_mat = build_reader_aggregation([np.arange(len(words))], len(words))

    st_word = solve_sector_qp([cov], [widths], [0.025], [1000.0], [jac], p_mat, target)
    st_sec = solve_sector_qp([cov], [widths], [0.025], [1000.0], [jac], a_sec @ p_mat, a_sec @ target)
    assert float(st_sec.obj_quad[0]) <= float(st_word.obj_quad[0]) + 1e-12
    assert float(st_sec.obj_quad[0]) < float(st_word.obj_quad[0]) - 1e-4


def test_offlist_sccg_pricing_safe_screening_and_numpy_fallback(monkeypatch):
    """Exact SCCG pricing matches augmented QP, safe screening matches brute force, and NumPy matches SciPy."""
    n = 4
    sec = sector_basis(n, alpha=1, beta=1)
    hf = int(sec[0])
    # Target pure-Z words + off-list 3-body and 4-body pure-Z words
    t_labels = ["ZIII", "IZII", "IIZI", "IIIZ", "ZZII", "IIZZ"]
    off_labels = ["ZIZI", "ZIIZ", "IZZI", "IZIZ", "ZZZI", "ZZIZ", "ZIZZ", "IZZZ", "ZZZZ"]
    all_words = np.array([label_to_code(lbl) for lbl in t_labels + off_labels], dtype=np.int64)
    a_amb, n_sec, n_loss = build_ambient_constraint_matrix(n, sec, hf, all_words, single_loss=True)

    n_t = len(t_labels)
    n_tot = len(all_words)
    rng = np.random.default_rng(31)
    # 2 settings, each reading all target + off-list Z words with different covariances & cal sensitivities
    cov_full = []
    wid_full = []
    jac_full = []
    idx_full = [np.arange(n_tot, dtype=np.int64), np.arange(n_tot, dtype=np.int64)]
    for _ in range(2):
        m = rng.normal(scale=0.25, size=(n_tot, n_tot))
        cov_full.append(m @ m.T + 0.8 * np.eye(n_tot))
        wid_full.append(np.full(n_tot, 2.0))
        jac_full.append(rng.normal(scale=0.4, size=(n_tot, 5)))
    counts = np.array([2000.0, 2000.0])
    ridges = np.array([0.025, 0.025])
    target_pad = np.zeros(n_tot)
    target_pad[:n_t] = np.array([0.8, -0.5, 0.6, -0.7, 0.4, 0.3])
    b_rhs = ambient_rhs(a_amb, n_sec, n_loss, target_pad, const=0.2)

    # Solve SciPy path first
    res_scipy = run_sccg_expansion(
        cov_full, wid_full, ridges, counts, jac_full, idx_full,
        n_target_by_g=[n_t, n_t], a_amb=a_amb, b_rhs=b_rhs,
        max_added=10, batch_size=3,
    )
    assert res_scipy.added_count > 0
    assert res_scipy.objective_trace[-1] < res_scipy.objective_trace[0]
    # Check monotonic non-increase along path
    for a, b in zip(res_scipy.objective_trace, res_scipy.objective_trace[1:]):
        assert b <= a + 1e-10

    # Check exact single-column pricing against explicit re-solve on target state
    st0 = solve_sector_qp(
        [c[:n_t, :n_t] for c in cov_full],
        [w[:n_t] for w in wid_full],
        ridges, counts,
        [j[:n_t] for j in jac_full],
        a_amb @ build_reader_aggregation([np.arange(n_t), np.arange(n_t)], n_tot),
        b_rhs,
    )
    g = 0
    in_range_locs = []
    out_of_range_locs = []
    for cand_loc in range(n_t, n_tot):
        c_col_i = cov_full[g][:n_t, cand_loc]
        diag_i = float(cov_full[g][cand_loc, cand_loc] + ridges[g])
        b_col_i = sec_mod.to_dense_matrix(a_amb[:, cand_loc]).ravel()
        cp_i = price_offlist_column(st0, g, c_col_i, diag_i, counts[g], jac_full[g][cand_loc], b_col_i)
        if cp_i.in_range:
            in_range_locs.append((cand_loc, cp_i))
        else:
            out_of_range_locs.append((cand_loc, cp_i))
    assert in_range_locs and out_of_range_locs
    assert out_of_range_locs[0][1].delta_variance == 0.0
    loc, cp = in_range_locs[0]
    act_idx = [np.r_[np.arange(n_t), loc], np.arange(n_t)]
    st1 = solve_sector_qp(
        [cov_full[0][np.ix_(act_idx[0], act_idx[0])], cov_full[1][:n_t, :n_t]],
        [wid_full[0][act_idx[0]], wid_full[1][:n_t]],
        ridges, counts,
        [jac_full[0][act_idx[0]], jac_full[1][:n_t]],
        a_amb @ build_reader_aggregation(act_idx, n_tot),
        b_rhs,
    )
    assert math.isclose(cp.delta_variance, 2.0 * float(st0.obj_quad[0] - st1.obj_quad[0]), rel_tol=1e-9, abs_tol=1e-10)

    # Safe screening must return exact same top-3 as brute-force pricing
    cands = [
        (
            g_i,
            cov_full[g_i][:n_t, loc_i],
            float(cov_full[g_i][loc_i, loc_i] + ridges[g_i]),
            jac_full[g_i][loc_i],
            sec_mod.to_dense_matrix(a_amb[:, loc_i]).ravel(),
            0.0,
        )
        for g_i in range(2)
        for loc_i in range(n_t, n_tot)
    ]
    screened, _ = safe_screen_offlist(st0, cands, counts, top_k=3)
    brute = sorted(
        [
            (
                price_offlist_column(st0, g_i, cc, dv, counts[g_i], ur, bc).delta_variance,
                i,
            )
            for i, (g_i, cc, dv, ur, bc, _) in enumerate(cands)
        ],
        key=lambda p: (-p[0], p[1]),
    )[:3]
    assert [idx for _, idx in screened] == [idx for _, idx in brute]
    for (s1, _), (s2, _) in zip(screened, brute, strict=True):
        assert math.isclose(s1, s2, rel_tol=1e-11, abs_tol=1e-12)

    # Force NumPy-only fallback (_HAS_SCIPY = False) and assert exact parity
    a_dense = sec_mod.to_dense_matrix(a_amb)
    monkeypatch.setattr(sec_mod, "_HAS_SCIPY", False)
    res_numpy = run_sccg_expansion(
        cov_full, wid_full, ridges, counts, jac_full, idx_full,
        n_target_by_g=[n_t, n_t], a_amb=a_dense, b_rhs=b_rhs,
        max_added=10, batch_size=3,
    )
    assert res_numpy.added_count == res_scipy.added_count
    assert np.allclose(res_numpy.objective_trace, res_scipy.objective_trace, rtol=1e-9, atol=1e-10)
    assert np.allclose(res_numpy.final_state.w0, res_scipy.final_state.w0, rtol=1e-8, atol=1e-9)


def test_select_calibrated_groups_rejects_oversized_initial_set():
    spec = (np.eye(2), np.full(2, 2.0), np.zeros((2, 0)), np.eye(2), 0.0)
    with pytest.raises(ValueError, match="max_groups"):
        select_calibrated_groups(
            [spec] * 4, [0, 1, 2, 3], lambda item: item, np.array([1.0, 0.5]),
            total_endpoint_shots=1000.0, max_groups=2,
        )
