"""Sector-constrained column generation (SCCG) QP solver, exact Schur pricing, and Pareto frontier."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix, csr_matrix, hstack, issparse
from scipy.sparse.csgraph import connected_components

RANK_TOL = 1e-10
PRIMAL_TOL = 1e-8
CURV_REL_TOL = 1e-11


def orthonormal_range_basis(b_mat: np.ndarray | csr_matrix, tol: float = RANK_TOL) -> np.ndarray:
    """Compute an orthonormal basis Q_B for range(B) in ambient coordinates.

    For large sparse B, decomposes into connected row components (e.g., independent
    (flip, #Y mod 2) action buckets) so SVD stays small and fast even on H2O.
    """
    m, p = b_mat.shape
    if m == 0 or p == 0:
        return np.zeros((m, 0), dtype=float)
    if not issparse(b_mat) or m <= 200:
        arr = b_mat.toarray() if issparse(b_mat) else np.asarray(b_mat, dtype=float)
        u, s, _ = np.linalg.svd(arr, full_matrices=False)
        keep = s > tol * max(1.0, float(s[0])) if len(s) else np.zeros(0, dtype=bool)
        return u[:, keep]

    b_csr = b_mat.tocsr()
    # Row adjacency via shared nonzero columns
    adj = (b_csr @ b_csr.T).tocsr()
    n_comp, labels = connected_components(adj, directed=False)
    basis_cols: list[np.ndarray] = []
    for c_id in range(n_comp):
        rows = np.flatnonzero(labels == c_id)
        sub = b_csr[rows]
        if sub.nnz == 0:
            continue
        col_mask = np.unique(sub.indices)
        dense = sub[:, col_mask].toarray()
        u_sub, s_sub, _ = np.linalg.svd(dense, full_matrices=False)
        keep = s_sub > tol * max(1.0, float(s_sub[0]))
        if np.any(keep):
            u_keep = u_sub[:, keep]
            full_cols = np.zeros((m, u_keep.shape[1]), dtype=float)
            full_cols[rows] = u_keep
            basis_cols.append(full_cols)
    if not basis_cols:
        return np.zeros((m, 0), dtype=float)
    return np.hstack(basis_cols)


@dataclass
class QPState:
    """Factored constrained QP state for 1/2 w^T K w - h^T w s.t. B w = b."""

    # Per-setting Cholesky factors of Q_g = (C_g + lambda_g R_g) / n_g
    q_blocks: list[np.ndarray]
    q_factors: list[tuple[np.ndarray, bool]]
    sizes: list[int]
    cuts: np.ndarray
    # Low-rank factor U_lr (shape: n_readers x k_lr) so K = block_diag(Q_g) + U_lr @ U_lr.T
    u_lr: np.ndarray
    y_lr: np.ndarray  # Q^{-1} U_lr
    wb_factor: tuple[np.ndarray, bool] | None  # Cholesky of I + U_lr^T Q^{-1} U_lr
    # Ambient and compressed constraints
    b_amb: np.ndarray | csr_matrix
    q_b: np.ndarray  # orthonormal basis of range(B), shape (m_amb, r)
    b0: np.ndarray  # Q_B^T B, shape (r, n_readers), full row rank
    b0_t_sparse: csr_matrix | None
    dual_factor: tuple[np.ndarray, bool]  # Cholesky of B0 K^{-1} B0^T
    # Solution for current target(s)
    w0: np.ndarray  # shape (n_readers, n_rhs)
    nu0: np.ndarray  # shape (r, n_rhs)
    h: np.ndarray  # shape (n_readers, n_rhs)
    b_rhs: np.ndarray  # ambient RHS, shape (m_amb, n_rhs)
    primal_defect: float
    obj_quad: np.ndarray  # 1/2 w0^T K w0 - h^T w0 per target column

    @property
    def n_readers(self) -> int:
        return int(sum(self.sizes))

    @property
    def rank(self) -> int:
        return int(self.q_b.shape[1])

    def q_inv(self, x: np.ndarray) -> np.ndarray:
        """Apply block-diagonal Q^{-1} to vector or matrix x."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        parts = []
        for fac, chunk in zip(self.q_factors, np.split(x2, self.cuts), strict=True):
            if len(chunk) == 0:
                parts.append(np.zeros((0, x2.shape[1]), dtype=float))
            else:
                parts.append(cho_solve(fac, chunk))
        out = np.vstack(parts)
        return out[:, 0] if is_1d else out

    def k_inv(self, x: np.ndarray) -> np.ndarray:
        """Apply exact K^{-1} via Woodbury identity."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        qinv_x = self.q_inv(x2)
        if self.wb_factor is None or self.u_lr.shape[1] == 0:
            return qinv_x[:, 0] if is_1d else qinv_x
        ut_qinv_x = self.u_lr.T @ qinv_x
        corr = cho_solve(self.wb_factor, ut_qinv_x)
        out = qinv_x - self.y_lr @ corr
        return out[:, 0] if is_1d else out

    def k_matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply K = block_diag(Q_g) + U_lr U_lr^T to vector or matrix x."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        parts = [
            (qb @ chunk) if len(chunk) else np.zeros((0, x2.shape[1]), dtype=float)
            for qb, chunk in zip(self.q_blocks, np.split(x2, self.cuts), strict=True)
        ]
        out = np.vstack(parts)
        if self.u_lr.shape[1] > 0:
            out = out + self.u_lr @ (self.u_lr.T @ x2)
        return out[:, 0] if is_1d else out


def build_qp_state(
    cov_by_g: list[np.ndarray],
    widths_by_g: list[np.ndarray],
    ridge_by_g: np.ndarray | list[float],
    counts: np.ndarray,
    jac_by_g: list[np.ndarray] | None,
    b_amb: np.ndarray | csr_matrix,
    b_rhs: np.ndarray,
    *,
    cal_weight: float = 1.0,
    penalty_t: np.ndarray | csr_matrix | None = None,
    penalty_d: np.ndarray | None = None,
    gamma: float = 0.0,
    q_b: np.ndarray | None = None,
    extra_diag_by_g: list[np.ndarray] | None = None,
) -> QPState:
    """Factor K = block_diag(Q_g) + U_lr U_lr^T and solve min 1/2 w^T K w - h^T w s.t. B w = b.

    Here Q_g = (C_g + lambda_g diag(max(1, (width/2)^2))) / n_g (half-range squared).
    If extra_diag_by_g is provided, it replaces the computed ridge diagonal directly
    (used to freeze old diagonal ridge entries during pricing rounds).
    """
    q_blocks: list[np.ndarray] = []
    q_factors: list[tuple[np.ndarray, bool]] = []
    sizes: list[int] = []
    for g, (c_mat, width, lam, n_g) in enumerate(
        zip(cov_by_g, widths_by_g, ridge_by_g, counts, strict=True)
    ):
        sz = len(c_mat)
        sizes.append(sz)
        if sz == 0:
            q_blocks.append(np.zeros((0, 0), dtype=float))
            q_factors.append((np.zeros((0, 0), dtype=float), True))
            continue
        q_g = np.array(c_mat, dtype=float, copy=True)
        if extra_diag_by_g is not None:
            q_g.flat[:: sz + 1] += extra_diag_by_g[g]
        else:
            q_g.flat[:: sz + 1] += float(lam) * np.maximum(1.0, (np.asarray(width) / 2.0) ** 2)
        q_g = 0.5 * (q_g + q_g.T) / float(n_g)
        q_blocks.append(q_g)
        q_factors.append(cho_factor(q_g, lower=True))

    n_readers = sum(sizes)
    cuts = np.cumsum(sizes)[:-1]

    b_rhs_2d = b_rhs[:, None] if b_rhs.ndim == 1 else np.asarray(b_rhs, dtype=float)
    n_rhs = b_rhs_2d.shape[1]

    lr_parts: list[np.ndarray] = []
    if jac_by_g is not None and cal_weight > 0.0:
        u_cal = np.vstack([j for j in jac_by_g if len(j) > 0]) if n_readers else np.zeros((0, 0))
        if u_cal.shape[1] > 0:
            lr_parts.append(np.sqrt(cal_weight) * u_cal)

    h = np.zeros((n_readers, n_rhs), dtype=float)
    if penalty_t is not None and gamma > 0.0:
        t_dense = penalty_t.toarray() if issparse(penalty_t) else np.asarray(penalty_t, dtype=float)
        lr_parts.append(np.sqrt(gamma) * t_dense.T)
        if penalty_d is not None:
            d_2d = penalty_d[:, None] if penalty_d.ndim == 1 else np.asarray(penalty_d, dtype=float)
            h = gamma * (t_dense.T @ d_2d)

    u_lr = np.hstack(lr_parts) if lr_parts else np.zeros((n_readers, 0), dtype=float)

    # Compute Y_lr = Q^{-1} U_lr and Woodbury Cholesky
    if u_lr.shape[1] > 0:
        y_parts = [
            cho_solve(fac, chunk) if len(chunk) else np.zeros((0, u_lr.shape[1]), dtype=float)
            for fac, chunk in zip(q_factors, np.split(u_lr, cuts), strict=True)
        ]
        y_lr = np.vstack(y_parts)
        cap = np.eye(u_lr.shape[1]) + u_lr.T @ y_lr
        cap = 0.5 * (cap + cap.T)
        wb_factor: tuple[np.ndarray, bool] | None = cho_factor(cap, lower=True)
    else:
        y_lr = np.zeros((n_readers, 0), dtype=float)
        wb_factor = None

    # Compress ambient constraints onto range(B)
    if q_b is None:
        q_b = orthonormal_range_basis(b_amb)
    r = q_b.shape[1]

    # Check feasibility of ambient RHS b_rhs in range(B)
    b0_rhs = q_b.T @ b_rhs_2d
    rhs_out = b_rhs_2d - q_b @ b0_rhs
    if rhs_out.size and float(np.max(np.abs(rhs_out))) > PRIMAL_TOL:
        raise ValueError(
            f"infeasible ambient constraint RHS: max out-of-range residual "
            f"{float(np.max(np.abs(rhs_out))):.3e}"
        )

    use_sparse_b0 = issparse(b_amb) and (r * n_readers > 5_000_000)
    if use_sparse_b0:
        q_b_sp = csr_matrix(q_b)
        b0_csc = (q_b_sp.T @ b_amb.tocsc()).tocsc()
        dual_mat = np.zeros((r, r), dtype=float)
        ut_qb = np.zeros((u_lr.shape[1], r), dtype=float)
        offset = 0
        for g_idx, (fac, sz) in enumerate(zip(q_factors, sizes, strict=True)):
            if sz == 0:
                continue
            sub_sp = b0_csc[:, offset : offset + sz]
            r_idx = np.unique(sub_sp.indices)
            if len(r_idx) > 0:
                bg_sub = sub_sp[r_idx].toarray()  # (len(r_idx), sz)
                qinv_bgt = cho_solve(fac, bg_sub.T)  # (sz, len(r_idx))
                dual_mat[np.ix_(r_idx, r_idx)] += bg_sub @ qinv_bgt
                if wb_factor is not None:
                    ut_qb[:, r_idx] += u_lr[offset : offset + sz].T @ qinv_bgt
            offset += sz
        if wb_factor is not None:
            dual_mat -= ut_qb.T @ cho_solve(wb_factor, ut_qb)
        dual_mat = 0.5 * (dual_mat + dual_mat.T)
        dual_factor = cho_factor(dual_mat, lower=True)

        qinv_h = np.vstack(
            [
                cho_solve(fac, chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
                for fac, chunk in zip(q_factors, np.split(h, cuts), strict=True)
            ]
        )
        if wb_factor is not None:
            k_inv_h = qinv_h - y_lr @ cho_solve(wb_factor, u_lr.T @ qinv_h)
        else:
            k_inv_h = qinv_h

        nu0 = cho_solve(dual_factor, b0_rhs - b0_csc @ k_inv_h)
        b0t_nu0 = b0_csc.T @ nu0
        qinv_bt = np.vstack(
            [
                cho_solve(fac, chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
                for fac, chunk in zip(q_factors, np.split(b0t_nu0, cuts), strict=True)
            ]
        )
        if wb_factor is not None:
            k_inv_bt = qinv_bt - y_lr @ cho_solve(wb_factor, u_lr.T @ qinv_bt)
        else:
            k_inv_bt = qinv_bt
        w0 = k_inv_h + k_inv_bt
        b0: Any = b0_csc
    else:
        b0 = (q_b.T @ b_amb) if not issparse(b_amb) else (b_amb.T @ q_b).T
        b0 = np.asarray(b0, dtype=float)

        # Compute B0 K^{-1} B0^T via block solves + Woodbury
        qinv_b0t_parts = [
            cho_solve(fac, chunk) if len(chunk) else np.zeros((0, r), dtype=float)
            for fac, chunk in zip(q_factors, np.split(b0.T, cuts), strict=True)
        ]
        qinv_b0t = np.vstack(qinv_b0t_parts)
        if wb_factor is not None:
            ut_qb = u_lr.T @ qinv_b0t
            k_inv_b0t = qinv_b0t - y_lr @ cho_solve(wb_factor, ut_qb)
        else:
            k_inv_b0t = qinv_b0t

        dual_mat = b0 @ k_inv_b0t
        dual_mat = 0.5 * (dual_mat + dual_mat.T)
        dual_factor = cho_factor(dual_mat, lower=True)

        # Solve KKT: B0 K^{-1} B0^T nu0 = b0_rhs - B0 K^{-1} h
        qinv_h = np.vstack(
            [
                cho_solve(fac, chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
                for fac, chunk in zip(q_factors, np.split(h, cuts), strict=True)
            ]
        )
        if wb_factor is not None:
            k_inv_h = qinv_h - y_lr @ cho_solve(wb_factor, u_lr.T @ qinv_h)
        else:
            k_inv_h = qinv_h

        nu0 = cho_solve(dual_factor, b0_rhs - b0 @ k_inv_h)
        w0 = k_inv_h + k_inv_b0t @ nu0

    # Verify primal residual in ORIGINAL ambient coordinates
    amb_res = (b_amb @ w0) - b_rhs_2d
    defect = float(np.max(np.abs(amb_res))) if amb_res.size else 0.0
    if defect >= PRIMAL_TOL:
        raise ArithmeticError(f"ambient primal constraint residual {defect:.3e} >= {PRIMAL_TOL}")

    # Quadratic objective 1/2 w0^T K w0 - h^T w0 (omitting constant 1/2 gamma ||d||^2)
    kw0_parts = [
        (qb @ chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
        for qb, chunk in zip(q_blocks, np.split(w0, cuts), strict=True)
    ]
    kw0 = np.vstack(kw0_parts)
    if u_lr.shape[1] > 0:
        kw0 = kw0 + u_lr @ (u_lr.T @ w0)
    obj_quad = 0.5 * np.einsum("ij,ij->j", w0, kw0) - np.einsum("ij,ij->j", h, w0)

    return QPState(
        q_blocks=q_blocks,
        q_factors=q_factors,
        sizes=sizes,
        cuts=cuts,
        u_lr=u_lr,
        y_lr=y_lr,
        wb_factor=wb_factor,
        b_amb=b_amb,
        q_b=q_b,
        b0=b0,
        b0_t_sparse=None,
        dual_factor=dual_factor,
        w0=w0,
        nu0=nu0,
        h=h,
        b_rhs=b_rhs_2d,
        primal_defect=defect,
        obj_quad=obj_quad,
    )


def price_single_column(
    state: QPState,
    k: np.ndarray,
    q: float,
    h_c: float,
    a_amb: np.ndarray,
    *,
    rhs_col: int = 0,
    curv_rel_tol: float = CURV_REL_TOL,
) -> dict[str, Any]:
    """Exact single-column Schur pricing for an individually compensable column.

    Checks ambient span membership (I - Q_B Q_B^T) a == 0, computes safe-screening
    unconstrained curvature sigma_unc = q - k^T K^{-1} k, and exact constrained
    curvature sigma = sigma_unc + u^T (B0 K^{-1} B0^T)^{-1} u.
    """
    a0 = state.q_b.T @ a_amb
    a_perp = a_amb - state.q_b @ a0
    if float(np.linalg.norm(a_perp)) > RANK_TOL * max(1.0, float(np.linalg.norm(a_amb))):
        return dict(feasible=False, gain=0.0, t_star=0.0, psi=0.0, sigma=0.0, sigma_unc=0.0)

    w0 = state.w0[:, rhs_col]
    nu0 = state.nu0[:, rhs_col]
    psi = float(k @ w0 - h_c - a0 @ nu0)
    k_inv_k = state.k_inv(k)
    sigma_unc = float(q - k @ k_inv_k)
    if sigma_unc < -curv_rel_tol * max(abs(q), 1.0):
        return dict(
            feasible=True,
            non_psd=True,
            gain=0.0,
            t_star=0.0,
            psi=psi,
            sigma=sigma_unc,
            sigma_unc=sigma_unc,
        )
    u = a0 - state.b0 @ k_inv_k
    sigma = float(sigma_unc + u @ cho_solve(state.dual_factor, u))
    if sigma <= curv_rel_tol * max(abs(q), 1.0):
        return dict(
            feasible=True,
            degenerate=True,
            gain=0.0,
            t_star=0.0,
            psi=psi,
            sigma=sigma,
            sigma_unc=sigma_unc,
        )
    t_star = -psi / sigma
    gain = (psi * psi) / (2.0 * sigma)
    return dict(
        feasible=True,
        degenerate=False,
        non_psd=False,
        gain=float(gain),
        t_star=float(t_star),
        psi=psi,
        sigma=sigma,
        sigma_unc=sigma_unc,
        ub_gain=float((psi * psi) / (2.0 * sigma_unc)) if sigma_unc > curv_rel_tol * max(abs(q), 1.0) else float("inf"),
    )


def price_block_outside_span(
    state: QPState,
    e_cross: np.ndarray,
    k_cand: np.ndarray,
    h_cand: np.ndarray,
    c_amb: np.ndarray,
    *,
    rhs_col: int = 0,
    rank_tol: float = RANK_TOL,
    curv_rel_tol: float = CURV_REL_TOL,
) -> dict[str, Any]:
    """Exact out-of-span block Schur pricing with W_C = ker[(I - Q_B Q_B^T) C].

    Parameters
    ----------
    e_cross : shape (n_readers, m_cand) — old/new cross Hessian block (including gamma T^T T_C).
    k_cand  : shape (m_cand, m_cand) — candidate Hessian block (including gamma T_C^T T_C).
    h_cand  : shape (m_cand,) — candidate linear vector gamma T_C^T d.
    c_amb   : shape (m_amb, m_cand) — candidate ambient constraint block.
    """
    c_in = state.q_b.T @ c_amb
    c_perp = c_amb - state.q_b @ c_in
    if c_perp.size == 0 or float(np.linalg.norm(c_perp)) <= rank_tol:
        w_c = np.eye(c_amb.shape[1], dtype=float)
    else:
        _, s_perp, vt = np.linalg.svd(c_perp, full_matrices=True)
        rk = int(np.count_nonzero(s_perp > rank_tol * max(1.0, float(s_perp[0]))))
        w_c = vt[rk:].T
    if w_c.shape[1] == 0:
        return dict(feasible=False, null_dim=0, gain=0.0, t_star=np.zeros(c_amb.shape[1]))

    a0 = c_in @ w_c
    e0 = e_cross @ w_c
    k_inv_e0 = state.k_inv(e0)
    u0 = a0 - state.b0 @ k_inv_e0

    w0 = state.w0[:, rhs_col]
    nu0 = state.nu0[:, rhs_col]
    psi_c = e0.T @ w0 - w_c.T @ h_cand - a0.T @ nu0

    s_unc = w_c.T @ k_cand @ w_c - e0.T @ k_inv_e0
    s_c = s_unc + u0.T @ cho_solve(state.dual_factor, u0)
    s_c = 0.5 * (s_c + s_c.T)

    scale = max(float(np.max(np.abs(np.diag(w_c.T @ k_cand @ w_c)))), 1.0)
    eigvals = np.linalg.eigvalsh(s_c)
    if float(eigvals[0]) <= curv_rel_tol * scale:
        return dict(
            feasible=True,
            degenerate=True,
            null_dim=int(w_c.shape[1]),
            min_eig=float(eigvals[0]),
            gain=0.0,
            t_star=np.zeros(c_amb.shape[1]),
            w_c=w_c,
        )

    s_fac = cho_factor(s_c, lower=True)
    y_star = cho_solve(s_fac, -psi_c)
    t_star = w_c @ y_star
    gain = float(-0.5 * (psi_c @ y_star))
    return dict(
        feasible=True,
        degenerate=False,
        null_dim=int(w_c.shape[1]),
        min_eig=float(eigvals[0]),
        gain=gain,
        t_star=t_star,
        y_star=y_star,
        psi_c=psi_c,
        w_c=w_c,
    )


def safe_screen_single_candidates(
    state: QPState,
    cand_settings: np.ndarray,
    cand_v_cross_by_g: dict[int, np.ndarray],
    cand_v_diag: np.ndarray,
    cand_u_lr: np.ndarray,
    cand_h: np.ndarray,
    cand_a0: np.ndarray,
    *,
    rhs_col: int = 0,
    top_k: int = 1,
    curv_rel_tol: float = CURV_REL_TOL,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Exact branch-and-bound safe screening over individually compensable candidates.

    Computes the unconstrained upper bound psi^2 / (2 sigma_unc) in fast setting-local
    blocks without touching B0 K^{-1} B0^T, sorts descending, and evaluates exact
    constrained curvature sigma = sigma_unc + u^T S_dual^{-1} u only while UB > kth best.
    """
    n_cand = len(cand_settings)
    if n_cand == 0:
        return [], dict(total=0, evaluated=0, pruned=0, non_psd=0)

    w0 = state.w0[:, rhs_col]
    nu0 = state.nu0[:, rhs_col]
    w0_splits = np.split(w0, state.cuts)
    u_lr_splits = np.split(state.u_lr, state.cuts)
    z0 = state.u_lr.T @ w0 if state.u_lr.shape[1] > 0 else np.zeros(0)
    gram_lr = state.u_lr.T @ state.y_lr if state.u_lr.shape[1] > 0 else np.zeros((0, 0))

    psi = np.empty(n_cand, dtype=float)
    sigma_unc = np.empty(n_cand, dtype=float)
    q_diag = cand_v_diag + np.sum(cand_u_lr**2, axis=1) if cand_u_lr.shape[1] else cand_v_diag.copy()

    # Fast setting-batched computation of psi and sigma_unc
    for g, v_cross_g in cand_v_cross_by_g.items():
        pos = np.flatnonzero(cand_settings == g)
        if not len(pos):
            continue
        u_c = cand_u_lr[pos]  # (m_g, k_lr)
        # psi = v_cross^T w0_g + u_c @ z0 - h_c - a0^T nu0
        psi_g = (v_cross_g.T @ w0_splits[g]) if len(w0_splits[g]) else np.zeros(len(pos))
        if state.u_lr.shape[1] > 0:
            psi_g = psi_g + u_c @ z0
        psi_g = psi_g - cand_h[pos] - (cand_a0[:, pos].T @ nu0)
        psi[pos] = psi_g

        # k^T K^{-1} k via setting-local Cholesky + small Woodbury
        if len(w0_splits[g]):
            qinv_v = cho_solve(state.q_factors[g], v_cross_g)  # (|g|, m_g)
            quad_v = np.einsum("ij,ij->j", v_cross_g, qinv_v)
            ut_qinv_v = u_lr_splits[g].T @ qinv_v if state.u_lr.shape[1] else np.zeros((0, len(pos)))
        else:
            quad_v = np.zeros(len(pos))
            ut_qinv_v = np.zeros((state.u_lr.shape[1], len(pos)))

        if state.u_lr.shape[1] > 0:
            gram_uc = gram_lr @ u_c.T  # (k_lr, m_g)
            ut_qinv_k = ut_qinv_v + gram_uc
            quad_k = (
                quad_v
                + 2.0 * np.einsum("ij,ji->i", u_c, ut_qinv_v)
                + np.einsum("ij,ji->i", u_c, gram_uc)
                - np.einsum("ij,ij->j", ut_qinv_k, cho_solve(state.wb_factor, ut_qinv_k))
            )
        else:
            quad_k = quad_v
        sigma_unc[pos] = q_diag[pos] - quad_k

    curv_tol = curv_rel_tol * np.maximum(np.abs(q_diag), 1.0)
    non_psd = sigma_unc < -curv_tol
    pos_unc = sigma_unc > curv_tol
    near_zero_unc = (~pos_unc) & (~non_psd)

    # Valid finite UB when sigma_unc > curv_tol; uninformative (+inf) when sigma_unc is near zero
    # (so constrained curvature is evaluated explicitly); exclude materially negative (non-PSD) rows.
    ub = np.full(n_cand, -1.0, dtype=float)
    ub[pos_unc] = (psi[pos_unc] * psi[pos_unc]) / (2.0 * sigma_unc[pos_unc])
    ub[near_zero_unc] = np.where(np.abs(psi[near_zero_unc]) > 0.0, np.inf, 0.0)
    order = np.argsort(-ub, kind="stable")

    # Precompute B0_g slices and candidate local-index maps once
    starts = np.r_[0, state.cuts]
    ends = np.r_[state.cuts, state.n_readers]
    b0_is_sp = issparse(state.b0)
    b0_splits = (
        [state.b0[:, int(s) : int(e)] for s, e in zip(starts, ends, strict=True)]
        if b0_is_sp
        else np.split(state.b0, state.cuts, axis=1)
    )
    pos_by_g = {int(g): np.flatnonzero(cand_settings == int(g)) for g in cand_v_cross_by_g}
    b0_y_lr = (
        np.asarray(state.b0 @ state.y_lr, dtype=float)
        if state.u_lr.shape[1] > 0
        else np.zeros((state.rank, 0))
    )
    best: list[dict[str, Any]] = []
    evaluated = 0
    for idx_i in order:
        i = int(idx_i)
        if non_psd[i]:
            continue
        threshold = best[-1]["gain"] if len(best) >= top_k else 0.0
        if ub[i] <= threshold:
            break
        evaluated += 1
        g = int(cand_settings[i])
        local_pos = int(np.searchsorted(pos_by_g[g], i))
        v_col = cand_v_cross_by_g[g][:, local_pos]
        u_row = cand_u_lr[i]
        if len(w0_splits[g]):
            qinv_v = cho_solve(state.q_factors[g], v_col)
            b0_qinv_k = np.asarray(b0_splits[g] @ qinv_v, dtype=float).ravel()
            ut_qinv_v = u_lr_splits[g].T @ qinv_v if state.u_lr.shape[1] else np.zeros(0)
        else:
            b0_qinv_k = np.zeros(state.rank)
            ut_qinv_v = np.zeros(state.u_lr.shape[1])
        if state.u_lr.shape[1] > 0:
            ut_qinv_k = ut_qinv_v + gram_lr @ u_row
            b0_kinv_k = b0_qinv_k + b0_y_lr @ (u_row - cho_solve(state.wb_factor, ut_qinv_k))
        else:
            b0_kinv_k = b0_qinv_k
        u_vec = cand_a0[:, i] - b0_kinv_k
        sigma = float(sigma_unc[i] + u_vec @ cho_solve(state.dual_factor, u_vec))
        if sigma <= float(curv_tol[i]):
            continue
        gain = float((psi[i] * psi[i]) / (2.0 * sigma))
        entry = dict(
            cand_idx=i,
            gain=gain,
            ub=float(ub[i]),
            psi=float(psi[i]),
            sigma=sigma,
            sigma_unc=float(sigma_unc[i]),
            t_star=float(-psi[i] / sigma),
        )
        best.append(entry)
        best.sort(key=lambda d: -d["gain"])
        if len(best) > top_k:
            best.pop()

    n_non_psd = int(np.sum(non_psd))
    stats = dict(
        total=n_cand,
        evaluated=evaluated,
        pruned=n_cand - evaluated - n_non_psd,
        non_psd=n_non_psd,
    )
    return best, stats


def calibration_pareto_frontier(
    cov_by_g: list[np.ndarray],
    widths_by_g: list[np.ndarray],
    ridge_by_g: np.ndarray | list[float],
    counts: np.ndarray,
    jac_by_g: list[np.ndarray],
    b_amb: np.ndarray | csr_matrix,
    b_rhs: np.ndarray,
    *,
    omega: float = 0.0,
    d0: float = 1.0,
    taus: np.ndarray | None = None,
    q_b: np.ndarray | None = None,
) -> dict[str, Any]:
    """Matrix-free calibration sensitivity projection and exact counting-cost Pareto frontier.

    Uses the identity G_{Cs} = M Cs^{-1} M^T - (M Cs^{-1} B0^T)(B0 Cs^{-1} B0^T)^{-1}(B0 Cs^{-1} M^T)
    (size p_cal x p_cal, zero dense Z!) to compute:
      1. Exact removable squared-sensitivity fraction ||Pi_{range(MZ)} r||^2 / ||r||^2 at w_protected (tau=1);
      2. Exact closed-form (V_shot(tau), V_cal(tau)) frontier for all tau >= 0 centered at w_unc = w(0).
    Evaluates on the scalar influence target (R - omega D) / d0.
    """
    # Build uncoupled (tau=0) and protected (tau=1) QP states on the influence RHS
    b_infl = (b_rhs[:, 0] - omega * b_rhs[:, 1]) / d0
    st_unc = build_qp_state(
        cov_by_g, widths_by_g, ridge_by_g, counts, jac_by_g, b_amb, b_infl,
        cal_weight=0.0, q_b=q_b,
    )
    st_prot = build_qp_state(
        cov_by_g, widths_by_g, ridge_by_g, counts, jac_by_g, b_amb, b_infl,
        cal_weight=1.0, q_b=st_unc.q_b,
    )

    m_t = np.vstack([j for j in jac_by_g if len(j) > 0])  # shape (n_readers, p_cal) = M^T
    p_cal = m_t.shape[1]
    w_unc = st_unc.w0[:, 0]
    w_prot = st_prot.w0[:, 0]
    r_unc = m_t.T @ w_unc  # M w(0)
    r_prot = m_t.T @ w_prot  # M w(1)

    v_shot_unc = float(w_unc @ st_unc.k_matvec(w_unc))
    v_cal_unc = float(r_unc @ r_unc)
    v_shot_prot = float(w_prot @ st_unc.k_matvec(w_prot))
    v_cal_prot = float(r_prot @ r_prot)

    # Tiny p_cal x p_cal counting-whitened Gram matrix G_{Cs} = M Cs^{-1/2} P_N Cs^{-1/2} M^T
    cs_inv_mt = st_unc.q_inv(m_t)
    b0_cs_inv_mt = st_unc.b0 @ cs_inv_mt
    g_cs = m_t.T @ cs_inv_mt - b0_cs_inv_mt.T @ cho_solve(st_unc.dual_factor, b0_cs_inv_mt)
    g_cs = 0.5 * (g_cs + g_cs.T)

    eigvals, eigvecs = np.linalg.eigh(g_cs)
    scale = max(float(eigvals[-1]), 1.0) if p_cal else 1.0
    keep = eigvals > RANK_TOL * scale
    lam = eigvals[keep]
    u_rem = eigvecs[:, keep]

    # Exact removable squared-sensitivity fraction at w_protected
    norm_r_prot_sq = float(r_prot @ r_prot)
    proj_prot_sq = float(np.sum((u_rem.T @ r_prot) ** 2)) if len(lam) else 0.0
    removable_frac_prot = proj_prot_sq / norm_r_prot_sq if norm_r_prot_sq > 1e-30 else float("nan")
    floor_cal = float(max(0.0, norm_r_prot_sq - proj_prot_sq))

    # Closed-form frontier for all tau >= 0 using c_i = u_i^T r_unc
    c_unc = u_rem.T @ r_unc if len(lam) else np.zeros(0)
    floor_cal_unc = float(max(0.0, v_cal_unc - float(np.sum(c_unc**2))))

    if taus is None:
        taus = np.array([0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 200.0, 1000.0])
    v_shot_curve = []
    v_cal_curve = []
    for tau in taus:
        denom = 1.0 + tau * lam
        vs = v_shot_unc + float(np.sum(((tau * tau * lam) / (denom * denom)) * (c_unc * c_unc)))
        vc = floor_cal_unc + float(np.sum((1.0 / (denom * denom)) * (c_unc * c_unc)))
        v_shot_curve.append(vs)
        v_cal_curve.append(vc)

    return dict(
        v_shot_unc=v_shot_unc,
        v_cal_unc=v_cal_unc,
        v_shot_prot=v_shot_prot,
        v_cal_prot=v_cal_prot,
        v_total_prot=v_shot_prot + v_cal_prot,
        r_prot_norm=float(np.sqrt(norm_r_prot_sq)),
        removable_frac_prot=float(removable_frac_prot),
        residual_frac_prot=float(1.0 - removable_frac_prot) if np.isfinite(removable_frac_prot) else float("nan"),
        cal_floor=floor_cal,
        cal_floor_unc=floor_cal_unc,
        whitened_rank=int(len(lam)),
        top_singular_values=np.sqrt(lam[::-1][:10]).tolist() if len(lam) else [],
        taus=taus.tolist(),
        v_shot_curve=v_shot_curve,
        v_cal_curve=v_cal_curve,
    )
