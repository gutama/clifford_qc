"""Finite-difference, causality, and integration tests for adaptive_planner.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clifford_qc.measurement import (
    StatevectorCovariance,
    SubspaceGLSPilot,
    design_decoupled_bases,
    direction_transition_targets,
    electron_loss_jacobian,
    optimal_calibration_fraction,
    plan_adaptive_endpoint,
    readout_block_jacobian,
    readout_drift_jacobian,
    sector_basis,
    sector_restriction_matrix,
    titterington_optimal_shares,
    walsh_transform,
)
from clifford_qc.multivector import label_to_code
from clifford_qc.subspace.pencil import hermitian_parameters


def _apply_blocks(probs: np.ndarray, blocks: list[tuple[list[int], np.ndarray]], n: int, *, inverse: bool = False) -> np.ndarray:
    """Apply block-factorized readout transition matrices (or their inverses) to (G, 2**n) rows."""
    out = np.array(probs, dtype=float, copy=True)
    for sites, mat in blocks:
        m_use = np.linalg.inv(mat) if inverse else mat
        k = len(sites)
        rest = [q for q in range(n) if q not in sites]
        perm = sites + rest
        inv_perm = np.argsort(perm)
        shape = (len(out),) + (2,) * n
        view = out.reshape(shape).transpose([0] + [1 + q for q in perm]).reshape(len(out), 1 << k, -1)
        out = np.einsum("oi,giw->gow", m_use, view).reshape(
            (len(out),) + (2,) * n
        ).transpose([0] + [1 + int(q) for q in inv_perm]).reshape(len(out), 1 << n)
    return out


def test_readout_block_and_drift_jacobians_match_finite_differences():
    """Verify readout_block_jacobian and readout_drift_jacobian against central finite differences."""
    n = 4
    rng = np.random.default_rng(101)
    probs_before = rng.dirichlet(np.ones(1 << n), size=2)
    alpha = np.array([0.012, 0.018, 0.010, 0.022])
    beta = np.array([0.028, 0.031, 0.020, 0.035])

    # Build correlated 2x2 pair blocks on [0, 1] and [2, 3]
    blocks = []
    for pair in ([0, 1], [2, 3]):
        m0 = np.array([[1 - alpha[pair[0]], beta[pair[0]]], [alpha[pair[0]], 1 - beta[pair[0]]]])
        m1 = np.array([[1 - alpha[pair[1]], beta[pair[1]]], [alpha[pair[1]], 1 - beta[pair[1]]]])
        m = np.kron(m0, m1)
        # Add marginal-preserving correlation
        corr = np.array([[1, -1, -1, 1], [-1, 1, 1, -1], [-1, 1, 1, -1], [1, -1, -1, 1]], dtype=float)
        m = m + 0.001 * corr
        blocks.append((pair, m))

    masks_by_g = [np.array([0b1000, 0b0100, 0b1100, 0b1011]), np.array([0b0011, 0b1111])]
    signs_by_g = [np.array([1.0, -1.0, 1.0, -1.0]), np.array([-1.0, 1.0])]
    gain_by_g = [np.array([1.02, 1.01, 1.05, 1.03]), np.array([1.04, 1.08])]

    # 1. Check readout_block_jacobian variance matches exact multinomial propagation
    jac_ro, scale_ro = readout_block_jacobian(n, probs_before, blocks, masks_by_g, signs_by_g, gain_by_g)
    eps = 1e-6
    n_cal = 100000.0
    # Compute variance of first reader in setting 0 via exact finite-difference perturbation of block columns
    def _eval_reader(pert_blocks):
        p_obs = _apply_blocks(probs_before, blocks, n, inverse=False)
        p_inv = _apply_blocks(p_obs, pert_blocks, n, inverse=True)
        w = walsh_transform(p_inv)
        return float(w[0, masks_by_g[0][2]] * signs_by_g[0][2] * gain_by_g[0][2])

    fd_var = 0.0
    for b_idx, (sites, mat) in enumerate(blocks):
        sz = len(mat)
        for col in range(sz):
            p_col = mat[:, col]
            grad_col = np.zeros(sz)
            for row in range(sz):
                b_plus = [(s, m.copy()) for s, m in blocks]
                b_minus = [(s, m.copy()) for s, m in blocks]
                b_plus[b_idx][1][row, col] += eps
                b_minus[b_idx][1][row, col] -= eps
                grad_col[row] = (_eval_reader(b_plus) - _eval_reader(b_minus)) / (2 * eps)
            # Multinomial covariance of column col at n_cal / sz shots
            cov_col = (np.diag(p_col) - np.outer(p_col, p_col)) * (sz / n_cal)
            fd_var += float(grad_col @ cov_col @ grad_col)

    ana_var = float((jac_ro[0][2] ** 2) @ (scale_ro / n_cal))
    assert math.isclose(ana_var, fd_var, rel_tol=1e-6, abs_tol=1e-10)

    # 2. Check readout_drift_jacobian against central finite differences of drifted product readout
    prod_blocks = [
        ([q], np.array([[1 - alpha[q], beta[q]], [alpha[q], 1 - beta[q]]])) for q in range(n)
    ]
    jac_dr = readout_drift_jacobian(n, probs_before, alpha, beta, masks_by_g, signs_by_g, gain_by_g)

    def _eval_drifted(a_new, b_new):
        dr_blocks = [([q], np.array([[1 - a_new[q], b_new[q]], [a_new[q], 1 - b_new[q]]])) for q in range(n)]
        p_obs = _apply_blocks(probs_before, dr_blocks, n, inverse=False)
        p_inv = _apply_blocks(p_obs, prod_blocks, n, inverse=True)
        w = walsh_transform(p_inv)
        return [w[g, masks_by_g[g]] * signs_by_g[g] * gain_by_g[g] for g in range(2)]

    for q in range(n):
        da = np.zeros(n)
        da[q] = eps * alpha[q]
        vp, vm = _eval_drifted(alpha + da, beta), _eval_drifted(alpha - da, beta)
        for g in range(2):
            assert np.allclose(jac_dr[g][:, q], (vp[g] - vm[g]) / (2 * eps), atol=1e-7, rtol=1e-6)
        db = np.zeros(n)
        db[q] = eps * beta[q]
        vp, vm = _eval_drifted(alpha, beta + db), _eval_drifted(alpha, beta - db)
        for g in range(2):
            assert np.allclose(jac_dr[g][:, n + q], (vp[g] - vm[g]) / (2 * eps), atol=1e-7, rtol=1e-6)
    # Common mode column = sum of all 2n columns
    vp, vm = _eval_drifted(alpha * (1 + eps), beta * (1 + eps)), _eval_drifted(alpha * (1 - eps), beta * (1 - eps))
    for g in range(2):
        assert np.allclose(jac_dr[g][:, 2 * n], (vp[g] - vm[g]) / (2 * eps), atol=1e-7, rtol=1e-6)


def test_correlated_electron_loss_jacobian_matches_finite_differences():
    """Verify electron_loss_jacobian on a correlated 2-determinant superposition."""
    n = 4
    sec = sector_basis(n, alpha=1, beta=1)
    pops = np.array([0.75, 0.0, 0.0, 0.25])  # 2-determinant correlated state in (1,1) sector
    # Pure Z measurement setting (Z basis): probs_before = sum_x pop[x] |x><x|
    probs_before = np.zeros((1, 1 << n), dtype=float)
    probs_before[0, sec] = pops
    labels = ["ZIII", "IZII", "IIZI", "IIIZ", "ZZII", "ZIIZ", "ZZZZ"]
    words = np.array([label_to_code(lbl) for lbl in labels], dtype=np.int64)
    masks = [np.array([0b1000, 0b0100, 0b0010, 0b0001, 0b1100, 0b1001, 0b1111])]
    signs = [np.ones(len(labels))]
    idx_by_g = [np.arange(len(labels), dtype=np.int64)]

    jac_local = electron_loss_jacobian(
        n, probs_before, words, idx_by_g, masks, signs, None,
        basis=sec, populations=pops, separate=True, loss_model="local_decay",
    )[0]
    jac_global = electron_loss_jacobian(
        n, probs_before, words, idx_by_g, masks, signs, None,
        basis=sec, populations=pops, separate=True, loss_model="global_mixture",
    )[0]

    # Finite difference for both loss models on pure-Z observables
    eps = 1e-6
    for q in range(n):
        bit = 1 << (n - 1 - q)
        p_local = probs_before.copy()
        occ_q = sum(float(probs_before[0, x]) for x in sec if x & bit)
        p_global = (1.0 - eps * occ_q) * probs_before.copy()
        for x in sec:
            if x & bit:
                p_local[0, x] -= eps * probs_before[0, x]
                p_local[0, x ^ bit] += eps * probs_before[0, x]
                p_global[0, x ^ bit] += eps * probs_before[0, x]
        w_base = walsh_transform(probs_before)[0, masks[0]]
        fd_local = (walsh_transform(p_local)[0, masks[0]] - w_base) / eps
        fd_global = (walsh_transform(p_global)[0, masks[0]] - w_base) / eps
        assert np.allclose(jac_local[:, q], fd_local, atol=1e-7, rtol=1e-6)
        assert np.allclose(jac_global[:, q], fd_global, atol=1e-7, rtol=1e-6)


def test_optimal_calibration_fraction_and_adaptive_endpoint_planner():
    """Verify closed-form calibration split, regret identity, and budget/causality invariants."""
    cal_coeff = 9.0
    sds = np.array([1.0, 2.0])
    pool = 10000
    diag = optimal_calibration_fraction(cal_coeff, sds, pool, min_calibration_shots=200)
    # sqrt(C) = 3, sum(d_g) = 3 -> exact x_* = 0.5
    assert math.isclose(diag.unconstrained_fraction, 0.5, abs_tol=1e-12)
    assert diag.calibration_shots == 5000
    assert diag.endpoint_shots == 5000
    assert diag.lock_regret < 1e-12

    # Locking at x = 0.2 incurs exact analytical regret L(0.2) - L(0.5)
    locked = optimal_calibration_fraction(cal_coeff, sds, pool, min_calibration_shots=200, locked_calibration_shots=2000)
    l_opt = cal_coeff / 5000.0 + (sds.sum() ** 2) / 5000.0
    l_loc = cal_coeff / 2000.0 + (sds.sum() ** 2) / 8000.0
    assert math.isclose(locked.lock_regret, l_loc - l_opt, rel_tol=1e-10)

    # Adaptive endpoint planner: calibration-heavy problem allocates more cal shots than shot-heavy problem
    covs = [np.eye(2), np.eye(2)]
    wids = [np.full(2, 2.0), np.full(2, 2.0)]
    ridges = [0.025, 0.025]
    b_amb = np.hstack([np.eye(2), np.eye(2)])
    b_rhs = np.array([1.0, -0.5])
    scale = np.array([4.0, 4.0])

    plan_cal_heavy = plan_adaptive_endpoint(
        covs, wids, ridges, b_amb, b_rhs, pool_shots=100_000, min_calibration_shots=2_000,
        readout_jac_by_g=[np.full((2, 2), 3.0), np.full((2, 2), 3.0)],
        readout_unit_scale=scale,
    )
    plan_shot_heavy = plan_adaptive_endpoint(
        covs, wids, ridges, b_amb, b_rhs, pool_shots=100_000, min_calibration_shots=2_000,
        readout_jac_by_g=[np.full((2, 2), 0.01), np.full((2, 2), 0.01)],
        readout_unit_scale=scale,
    )
    assert int(plan_cal_heavy.counts.sum()) + plan_cal_heavy.calibration_shots == 100_000
    assert int(plan_shot_heavy.counts.sum()) + plan_shot_heavy.calibration_shots == 100_000
    assert plan_cal_heavy.calibration_shots > plan_shot_heavy.calibration_shots * 5

    # Causal lock invariance: fixed_calibration_shots is honored exactly
    plan_locked = plan_adaptive_endpoint(
        covs, wids, ridges, b_amb, b_rhs, pool_shots=100_000, min_calibration_shots=2_000,
        readout_jac_by_g=[np.full((2, 2), 3.0), np.full((2, 2), 3.0)],
        readout_unit_scale=scale,
        fixed_calibration_shots=12_345,
    )
    assert plan_locked.calibration_shots == 12_345
    assert int(plan_locked.counts.sum()) == 100_000 - 12_345


def test_subspace_gls_pilot_recovers_correlated_state_and_titterington_reduces_variance():
    """SubspaceGLSPilot works on correlated states (no HF assumption) and beats uniform Stage 2."""
    n = 4
    sec = sector_basis(n, alpha=1, beta=1)
    # Correlated multi-determinant distribution over 4 basis states in (1,1)
    probs = np.zeros((2, 1 << n), dtype=float)
    probs[0, sec] = np.array([0.45, 0.25, 0.20, 0.10])
    probs[1, sec] = np.array([0.45, 0.25, 0.20, 0.10])
    labels = ["ZIII", "IZII", "IIZI", "IIIZ", "ZZII", "IIZZ"]
    words = np.array([label_to_code(lbl) for lbl in labels], dtype=np.int64)
    masks = [np.array([0b1000, 0b0100, 0b0010, 0b0001, 0b1100, 0b0011])] * 2
    signs = [np.ones(len(labels))] * 2
    idx_by_g = [np.arange(len(labels), dtype=np.int64)] * 2
    a_sec = sector_restriction_matrix(words, n, [sec])

    # Exact population means
    true_means = walsh_transform(probs)[0, masks[0]]

    pilot = SubspaceGLSPilot(n, a_sec, idx_by_g, masks, signs)
    # Noiseless population histograms recover exact word means
    mu_exact, prec_list = pilot.estimate_words(probs * 1e6)
    assert np.allclose(a_sec @ mu_exact, a_sec @ true_means, atol=1e-7)

    # Titterington optimal shares reduce Tr(L_p I(p)^{-1} L_p^T) vs uniform when settings differ
    prec_asym = [prec_list[0] * 4.0, prec_list[1] * 0.25]
    # Synthetic 2-dim subspace pencil (H, S) -> direction_transition_targets
    h_mat = np.array([[-1.0, 0.25], [0.25, 0.5]])
    s_mat = np.array([[1.0, 0.1], [0.1, 1.0]])
    entry_to_word = np.zeros((2 * 4, len(words)))
    entry_to_word[4, 0] = 1.0
    entry_to_word[5, 1] = 0.8
    entry_to_word[6, 1] = 0.8
    entry_to_word[7, 2] = -0.6
    targets = direction_transition_targets(h_mat, s_mat, entry_to_word, gap_floor=0.05)
    assert len(targets) >= 1

    opt_shares = titterington_optimal_shares(a_sec, idx_by_g, prec_asym, targets, steps=60)
    assert opt_shares[0] > opt_shares[1]  # higher-precision setting receives higher share
    assert math.isclose(float(opt_shares.sum()), 1.0, abs_tol=1e-12)

    # Full stochastic 2-stage pilot run
    rng = np.random.default_rng(2026)
    est = pilot.run(
        probs,
        total_shots=40_000,
        rng=rng,
        target_builder=lambda _mu: targets,
    )
    assert int(est.histograms.sum()) == 40_000
    assert not est.used_fallback
    assert np.allclose(a_sec @ est.word_means, a_sec @ true_means, atol=0.03)


def test_decoupled_pilot_and_endpoint_bases_specialize_to_their_targets():
    """G_pilot (multi-objective transitions) and G_endpoint (ratio influence) specialize independently."""
    n = 3
    codes = [
        label_to_code("ZII"),
        label_to_code("IZI"),
        label_to_code("IIZ"),
        label_to_code("XII"),
        label_to_code("IXI"),
        label_to_code("XXI"),
    ]
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0b101] = math.sqrt(0.6)
    psi[0b010] = math.sqrt(0.4)
    cov = StatevectorCovariance(psi, n)

    # Pilot cares heavily about X/XX transitions; endpoint cares heavily about Z/ZZ energy ratio
    pilot_targets = [
        {codes[3]: 2.0, codes[4]: -1.8, codes[5]: 1.5, codes[0]: 0.1},
        {codes[3]: 1.2, codes[5]: -1.9, codes[1]: 0.1},
    ]
    end_r = {codes[0]: 2.5, codes[1]: -2.0, codes[2]: 1.5, codes[3]: 0.05}
    end_d = {codes[0]: 0.4, codes[1]: 0.4}

    dec = design_decoupled_bases(
        n,
        codes,
        block_size=3,
        pilot_targets=pilot_targets,
        endpoint_numerator=end_r,
        endpoint_denominator=end_d,
        r_estimate=0.2,
        d_estimate=1.0,
        planning_covariance=cov,
        validation_covariance=cov,
        apply_adhoc_repacking=True,
    )
    assert dec.pilot_repacking is not None
    assert dec.endpoint_repacking is not None
    assert dec.pilot_selection.winner.objective <= dec.pilot_selection.candidates["si"].objective + 1e-12
    assert dec.endpoint_selection.winner.objective <= dec.endpoint_selection.candidates["si"].objective + 1e-12


def test_transition_targets_follow_the_declared_hermitian_layout():
    """Target rows reproduce v_j^H (dH - E0 dS) v_0 for both coordinate orders."""
    m = 3
    rng = np.random.default_rng(7)

    def _hermitian(*, real: bool) -> np.ndarray:
        a = rng.normal(size=(m, m)) + (0.0 if real else 1j * rng.normal(size=(m, m)))
        return a + a.conj().T

    for layout in ("hermitian", "full_real"):
        real = layout == "full_real"
        h_mat, ds, dh = (_hermitian(real=real) for _ in range(3))
        rows = direction_transition_targets(h_mat, np.eye(m), np.eye(2 * m * m), layout=layout)
        pack = np.ravel if real else hermitian_parameters
        got = float(np.sum((rows @ np.concatenate([pack(ds), pack(dh)])) ** 2))
        evals, vecs = np.linalg.eigh(h_mat)
        want = sum(
            abs(vecs[:, j].conj() @ (dh - evals[0] * ds) @ vecs[:, 0]) ** 2 / max(evals[j] - evals[0], 0.05)
            for j in range(1, m)
        )
        assert math.isclose(got, want, rel_tol=1e-10)

    with pytest.raises(ValueError, match="requires real"):
        direction_transition_targets(_hermitian(real=False), np.eye(m), np.eye(2 * m * m), layout="full_real")
    with pytest.raises(ValueError, match="rows"):
        direction_transition_targets(np.eye(m), np.eye(m), np.eye(m * m))


def test_local_decay_jacobian_on_words_with_x_and_y():
    """X/Y sites respond by -mean/2 and sites outside the word do not respond."""
    n = 4
    sec = sector_basis(n, alpha=1, beta=1)
    psi = np.zeros(1 << n)
    psi[sec] = np.sqrt([0.4, 0.3, 0.2, 0.1])
    # Setting with X on qubits 0 and 2, Z elsewhere
    had, eye = np.array([[1, 1], [1, -1]]) / math.sqrt(2), np.eye(2)
    unitary = np.kron(np.kron(had, eye), np.kron(had, eye))
    probs = np.abs(unitary @ psi) ** 2
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    words = {"XIXI": (0b1010, (x, eye, x, eye)), "XZXI": (0b1110, (x, z, x, eye))}
    occ = (psi[sec] ** 2) @ ((sec[:, None] >> np.arange(n - 1, -1, -1)) & 1)
    eps = 1e-6
    for label, (mask, factors) in words.items():
        jac = electron_loss_jacobian(
            n, probs[None], [label_to_code(label)], [np.array([0])], [np.array([mask])], [np.ones(1)], None,
            basis=sec, populations=psi[sec] ** 2, loss_model="local_decay",
        )[0][0, :n]
        op = np.eye(1)
        for f in factors:
            op = np.kron(op, f)
        for q in range(n):
            kraus = [np.diag([1, math.sqrt(1 - eps)]), np.array([[0, math.sqrt(eps)], [0, 0]])]
            lifted = [np.kron(np.kron(np.eye(1 << q), k), np.eye(1 << (n - 1 - q))) for k in kraus]
            decayed = sum(float((k @ psi) @ op @ (k @ psi)) for k in lifted)
            exact = (decayed - float(psi @ op @ psi)) / eps
            if label[q] == "Z":  # documented factorization
                exact = -2.0 * float(psi @ op @ psi) * occ[q]
            assert math.isclose(jac[q], exact, abs_tol=1e-5)


def test_planner_keeps_calibration_lock_and_accepts_zero_calibration():
    args = ([np.eye(2)], [np.full(2, 2.0)], [0.025], np.eye(2), np.array([1.0, 0.5]))
    readout = dict(readout_jac_by_g=[np.ones((2, 1))], readout_unit_scale=np.array([1.0]))
    plan = plan_adaptive_endpoint(*args, 100_000, 20_000, fixed_calibration_shots=5_000, **readout)
    assert plan.calibration_shots == 5_000
    assert int(plan.counts.sum()) == 95_000
    for bad in (-1, 0, 99_999):
        with pytest.raises(ValueError, match="fixed_calibration_shots"):
            plan_adaptive_endpoint(*args, 100_000, 20_000, fixed_calibration_shots=bad, **readout)

    free = plan_adaptive_endpoint(*args, 1_000, 0)
    assert free.calibration_shots == 0
    assert int(free.counts.sum()) == 1_000
    assert free.split_diagnostics.predicted_calibration_variance == 0.0

    locked_zero = plan_adaptive_endpoint(*args, 1_000, 0, fixed_calibration_shots=0)
    assert locked_zero.calibration_shots == 0
    assert int(locked_zero.counts.sum()) == 1_000
    assert locked_zero.split_diagnostics.predicted_calibration_variance == 0.0
