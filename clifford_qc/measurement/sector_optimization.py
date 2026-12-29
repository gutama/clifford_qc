"""Sector-constrained QP solver, off-list SCCG, and calibration-aware basis pricing.

This module promotes the sector-constrained measurement optimization layer into the
core ``clifford_qc.measurement`` package and extends it to calibration-, drift-,
loss-, and gate-aware measurement basis discovery:

- **Physical-sector & leakage constraints** (:func:`sector_basis`,
  :func:`sector_restriction_matrix`, :func:`build_ambient_constraint_matrix`,
  :func:`loss_diagonal_matrix`): construct exact compressed constraint rows ``A``
  enforcing ``A P w = A c`` on fixed ``(N_alpha, N_beta)`` sectors plus optional
  one- and two-electron-loss diagonals.
- **Factored block-diagonal + low-rank constrained QP** (:class:`SectorQPState`,
  :func:`solve_sector_qp`): solves
  ``min_{B w = b} 1/2 w^T (block_diag(Q_g) + U U^T) w - h^T w`` using per-setting
  Cholesky blocks, a low-rank Woodbury capacitance factor for shared calibration /
  drift / leakage / gate sensitivities ``U``, and orthonormal constraint-range
  compression.
- **Exact calibrated candidate-group pricing** (:class:`GroupPricingContext`,
  :func:`price_candidate_group`, :func:`select_calibrated_groups`): scores any
  candidate measurement setting at finite shot share ``alpha`` by its **exact**
  Woodbury + Schur-complement reduction in the full calibrated objective
  ``V_shot + V_cal + B_drift^2 + B_loss^2 + B_gate^2`` (minus optional 2Q gate
  cost penalties), closing the gap where group search previously saw shot variance
  alone.
- **Off-list sector-constrained column generation (SCCG)** (:func:`price_offlist_column`,
  :func:`safe_screen_offlist`, :func:`run_sccg_expansion`): adds zero-extra-circuit
  off-list parity readers to existing settings via exact Schur pricing and safe
  screening, strictly measurement-only.

NumPy is the only required dependency; SciPy sparse/Cholesky routines are used
automatically when available with exact NumPy fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Callable, Sequence

import numpy as np

try:
    from scipy.linalg import cho_factor as _scipy_cho_factor
    from scipy.linalg import cho_solve as _scipy_cho_solve
    from scipy.sparse import csr_matrix as _csr_matrix
    from scipy.sparse import issparse as _issparse
    from scipy.sparse import vstack as _sp_vstack
    from scipy.sparse.csgraph import connected_components as _connected_components
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - exercised in NumPy-only CI job
    _HAS_SCIPY = False

RANK_TOL = 1e-10
PRIMAL_TOL = 1e-8
CURV_REL_TOL = 1e-11


# ---------------------------------------------------------------------------
# NumPy / SciPy Cholesky & matrix utilities
# ---------------------------------------------------------------------------


def cholesky_factor(mat: np.ndarray) -> tuple[np.ndarray, bool]:
    """Symmetric positive-definite Cholesky factorization (SciPy if installed, else NumPy)."""
    sym = 0.5 * (mat + mat.T)
    if _HAS_SCIPY:
        return _scipy_cho_factor(sym, lower=True)
    return (np.linalg.cholesky(sym), True)


def cholesky_solve(fac: tuple[np.ndarray, bool], rhs: np.ndarray) -> np.ndarray:
    """Solve ``A x = rhs`` from a :func:`cholesky_factor` factorization."""
    if _HAS_SCIPY:
        return _scipy_cho_solve(fac, rhs)
    chol = fac[0]
    y = np.linalg.solve(chol, rhs)
    return np.linalg.solve(chol.T, y)


def to_dense_matrix(mat: Any) -> np.ndarray:
    """Convert dense or sparse matrix to a float64 NumPy array."""
    if _HAS_SCIPY and bool(_issparse(mat)):
        return np.asarray(mat.toarray(), dtype=float)
    return np.asarray(mat, dtype=float)


_chol_factor = cholesky_factor
_chol_solve = cholesky_solve
_to_dense = to_dense_matrix


def _is_sparse(mat: Any) -> bool:
    return _HAS_SCIPY and bool(_issparse(mat))


def _matmul(mat: Any, rhs: np.ndarray) -> np.ndarray:
    return np.asarray(mat @ rhs, dtype=float)


def _build_sparse_or_dense(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
) -> Any:
    if _HAS_SCIPY:
        return _csr_matrix((data, (rows, cols)), shape=shape)
    out = np.zeros(shape, dtype=float)
    if len(data):
        np.add.at(out, (rows, cols), data)
    return out


# ---------------------------------------------------------------------------
# Physical-sector, bitmask, and leakage constraint builders
# ---------------------------------------------------------------------------


def word_bitmasks(words: Sequence[int] | np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(flip_x, phase_z, y_count)`` in MSB-first qubit ordering (qubit 0 = bit ``n-1``)."""
    w = np.asarray(words, dtype=np.int64)
    if len(w) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    letters = (w[:, None] >> (2 * np.arange(n, dtype=np.int64))) & 3
    bit_wts = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
    flip = ((letters == 1) | (letters == 2)) @ bit_wts
    phase = (letters >= 2) @ bit_wts
    y_count = (letters == 2).sum(axis=1)
    return flip, phase, y_count


def sector_basis(n: int, alpha: int, beta: int) -> np.ndarray:
    """Computational basis indices with fixed ``(N_alpha, N_beta)`` in interleaved JW order."""
    if n < 2 or n % 2 != 0 or not (0 <= alpha <= n // 2 and 0 <= beta <= n // 2):
        raise ValueError("invalid interleaved spin sector specification")
    mask = ((1 << n) - 1) // 3
    return np.array(
        [
            b
            for b in range(1 << n)
            if (b & mask).bit_count() == beta and (b & (mask << 1)).bit_count() == alpha
        ],
        dtype=np.int64,
    )


def single_loss_states(n: int, occupied_state: int) -> np.ndarray:
    """Basis indices obtained by removing one occupied electron from ``occupied_state``."""
    return np.array(
        [occupied_state ^ (1 << q) for q in range(n - 1, -1, -1) if occupied_state & (1 << q)],
        dtype=np.int64,
    )


def two_loss_states(n: int, occupied_state: int) -> np.ndarray:
    """Basis indices obtained by removing any unordered pair of occupied electrons."""
    occ = [q for q in range(n - 1, -1, -1) if occupied_state & (1 << q)]
    return np.array(
        [occupied_state ^ (1 << a) ^ (1 << b) for a, b in itertools.combinations(occ, 2)],
        dtype=np.int64,
    )


def loss_diagonal_matrix(n: int, loss_states: Sequence[int] | np.ndarray, words: Sequence[int] | np.ndarray) -> Any:
    """Pure-Z evaluation matrix ``L[s, w] = <s | P_w | s>`` on ``loss_states``."""
    states = np.asarray(loss_states, dtype=np.int64)
    w_arr = np.asarray(words, dtype=np.int64)
    if len(states) == 0 or len(w_arr) == 0:
        return _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (len(states), len(w_arr)),
        )
    flip, phase, _ = word_bitmasks(w_arr, n)
    z_ids = np.flatnonzero(flip == 0)
    if len(z_ids) == 0:
        return _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (len(states), len(w_arr)),
        )
    parity = np.array([i.bit_count() & 1 for i in range(1 << n)], dtype=np.int8)
    vals = 1.0 - 2.0 * parity[states[:, None] & phase[z_ids][None, :]]
    rows = np.repeat(np.arange(len(states), dtype=np.int64), len(z_ids))
    cols = np.tile(z_ids.astype(np.int64), len(states))
    return _build_sparse_or_dense(vals.ravel(), rows, cols, (len(states), len(w_arr)))


def sector_restriction_matrix(
    words: Sequence[int] | np.ndarray,
    n: int,
    sectors: Sequence[np.ndarray],
    *,
    tol: float = RANK_TOL,
) -> Any:
    """Orthonormal compressed sector-action matrix ``A``, block-separated by XOR flip mask."""
    w_arr = np.asarray(words, dtype=np.int64)
    if len(w_arr) == 0:
        return _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (0, 0),
        )
    flip, phase_z, y_count = word_bitmasks(w_arr, n)
    phase = (1j) ** y_count
    parity = np.array([i.bit_count() & 1 for i in range(1 << n)], dtype=np.int8)
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    row_offset = 0
    for fval in np.unique(flip):
        idx = np.flatnonzero(flip == fval)
        inp_parts = [
            sec[np.isin(sec ^ fval, sec) & (sec <= (sec ^ fval))]
            for sec in sectors
        ]
        inputs = np.concatenate(inp_parts) if inp_parts else np.zeros(0, dtype=np.int64)
        if len(inputs) == 0:
            continue
        mat = (1.0 - 2.0 * parity[inputs[:, None] & phase_z[idx]]) * phase[idx]
        stacked = np.vstack([mat.real, mat.imag])
        _, svals, vt = np.linalg.svd(stacked, full_matrices=False)
        keep = vt[svals > tol]
        if len(keep) == 0:
            continue
        r_k, c_k = keep.shape
        rr = np.repeat(np.arange(row_offset, row_offset + r_k, dtype=np.int64), c_k)
        cc = np.tile(idx.astype(np.int64), r_k)
        row_chunks.append(rr)
        col_chunks.append(cc)
        val_chunks.append(keep.ravel())
        row_offset += r_k
    if not row_chunks:
        return _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (0, len(w_arr)),
        )
    return _build_sparse_or_dense(
        np.concatenate(val_chunks),
        np.concatenate(row_chunks),
        np.concatenate(col_chunks),
        (row_offset, len(w_arr)),
    )


def build_ambient_constraint_matrix(
    n: int,
    basis: np.ndarray,
    ref_state: int,
    words: Sequence[int] | np.ndarray,
    *,
    single_loss: bool = True,
    two_loss: bool = False,
) -> tuple[Any, int, int]:
    """Build exact un-compressed ambient constraint matrix ``A_amb`` on ``words``.

    Rows are ordered as:
      1. Exact spin-sector real/imaginary action entries separated by ``(flip, #Y mod 2)``.
      2. Optional single-electron-loss diagonals on ``single_loss_states(n, ref_state)``.
      3. Optional two-electron-loss diagonals on ``two_loss_states(n, ref_state)``.

    Returns ``(A_amb, n_sector_rows, n_loss_rows)``.
    """
    w_arr = np.asarray(words, dtype=np.int64)
    n_w = len(w_arr)
    flip, phase_z, y_count = word_bitmasks(w_arr, n)
    key = 2 * flip + (y_count % 2)
    parity = np.array([i.bit_count() & 1 for i in range(1 << n)], dtype=np.int8)
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    row_offset = 0
    order = np.argsort(key, kind="stable")
    if n_w:
        splits = np.flatnonzero(np.diff(key[order])) + 1
        for group in np.split(order, splits):
            x = int(flip[group[0]])
            inputs = basis[np.isin(basis ^ x, basis) & (basis <= (basis ^ x))]
            if len(inputs) == 0:
                continue
            mat = 1.0 - 2.0 * parity[inputs[:, None] & phase_z[group][None, :]]
            sign_y = 1.0 - 2.0 * ((y_count[group] // 2) % 2)
            mat = mat * sign_y[None, :]
            r_k, c_k = mat.shape
            row_chunks.append(np.repeat(np.arange(row_offset, row_offset + r_k, dtype=np.int64), c_k))
            col_chunks.append(np.tile(group.astype(np.int64), r_k))
            val_chunks.append(mat.ravel())
            row_offset += r_k
    n_sec = row_offset
    loss_parts: list[np.ndarray] = []
    if single_loss:
        loss_parts.append(single_loss_states(n, ref_state))
    if two_loss:
        loss_parts.append(two_loss_states(n, ref_state))
    if loss_parts:
        l_states = np.concatenate(loss_parts)
        l_mat = loss_diagonal_matrix(n, l_states, w_arr)
        n_loss = len(l_states)
        sec_mat = (
            _build_sparse_or_dense(
                np.concatenate(val_chunks),
                np.concatenate(row_chunks),
                np.concatenate(col_chunks),
                (n_sec, n_w),
            )
            if row_chunks
            else _build_sparse_or_dense(
                np.zeros(0, dtype=float),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.int64),
                (0, n_w),
            )
        )
        if _HAS_SCIPY:
            a_amb = _sp_vstack([sec_mat, l_mat], format="csr")
        else:
            a_amb = np.vstack([sec_mat, l_mat])
        return a_amb, n_sec, n_loss

    a_amb = (
        _build_sparse_or_dense(
            np.concatenate(val_chunks),
            np.concatenate(row_chunks),
            np.concatenate(col_chunks),
            (n_sec, n_w),
        )
        if row_chunks
        else _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (0, n_w),
        )
    )
    return a_amb, n_sec, 0


def build_reader_aggregation(idx_by_g: Sequence[Sequence[int] | np.ndarray], n_words: int) -> Any:
    """Build reader-to-word aggregation matrix ``P`` of shape ``(n_words, n_readers)``."""
    cols_list: list[np.ndarray] = []
    rows_list: list[np.ndarray] = []
    offset = 0
    for idx in idx_by_g:
        arr = np.asarray(idx, dtype=np.int64)
        m = len(arr)
        if m:
            rows_list.append(arr)
            cols_list.append(np.arange(offset, offset + m, dtype=np.int64))
            offset += m
    if not rows_list:
        return _build_sparse_or_dense(
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            (n_words, 0),
        )
    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    return _build_sparse_or_dense(np.ones(len(rows), dtype=float), rows, cols, (n_words, offset))


def ambient_rhs(
    a_amb: Any,
    n_sec: int,
    n_loss: int,
    target: np.ndarray,
    const: np.ndarray | float | None = None,
) -> np.ndarray:
    """Right-hand side ``b`` matching ``A_amb (P w) = b`` (loss rows equal ``-const``)."""
    t_arr = np.asarray(target, dtype=float)
    is_1d = t_arr.ndim == 1
    t2 = t_arr[:, None] if is_1d else t_arr
    rhs = _matmul(a_amb, t2)
    if n_loss > 0:
        if const is None:
            rhs[n_sec : n_sec + n_loss, :] = 0.0
        else:
            c_arr = np.asarray(const, dtype=float)
            c_row = np.broadcast_to(c_arr, (t2.shape[1],)) if c_arr.ndim <= 1 else c_arr
            rhs[n_sec : n_sec + n_loss, :] = -c_row[None, :]
    return rhs[:, 0] if is_1d else rhs


def orthonormal_range_basis(b_mat: Any, tol: float = RANK_TOL) -> np.ndarray:
    """Orthonormal basis ``Q_B`` for ``range(B)`` in ambient coordinates."""
    m, p = b_mat.shape
    if m == 0 or p == 0:
        return np.zeros((m, 0), dtype=float)
    if not _is_sparse(b_mat) or m <= 200:
        arr = _to_dense(b_mat)
        u, s, _ = np.linalg.svd(arr, full_matrices=False)
        keep = s > tol * max(1.0, float(s[0])) if len(s) else np.zeros(0, dtype=bool)
        return u[:, keep]
    b_csr = b_mat.tocsr()
    adj = (b_csr @ b_csr.T).tocsr()
    n_comp, labels = _connected_components(adj, directed=False)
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
    return np.hstack(basis_cols) if basis_cols else np.zeros((m, 0), dtype=float)


# ---------------------------------------------------------------------------
# Factored block-diagonal + low-rank sector-constrained QP
# ---------------------------------------------------------------------------


@dataclass
class SectorQPState:
    """Factored constrained QP state for ``min_{B w = b} 1/2 w^T K w - h^T w``.

    Here ``K = block_diag(Q_g) + U_lr U_lr^T``, where ``Q_g`` holds per-setting
    regularized shot covariances ``(C_g + lambda_g D_g) / n_g`` and ``U_lr`` stacks
    shared calibration, readout-drift, electron-loss, gate-probe, and soft-penalty
    sensitivities.
    """

    q_blocks: list[np.ndarray]
    q_factors: list[tuple[np.ndarray, bool]]
    sizes: list[int]
    cuts: np.ndarray
    u_lr: np.ndarray
    y_lr: np.ndarray  # Q^{-1} U_lr
    wb_factor: tuple[np.ndarray, bool] | None  # Cholesky of W_0 = I + U_lr^T Q^{-1} U_lr
    b_amb: Any
    q_b: np.ndarray  # (m_amb, r) orthonormal range basis
    b0: np.ndarray  # (r, n_readers) full row rank compressed constraints
    dual_factor: tuple[np.ndarray, bool]  # Cholesky of M_0 = B_0 K^{-1} B_0^T
    w0: np.ndarray  # (n_readers, n_rhs)
    nu0: np.ndarray  # (r, n_rhs)
    h: np.ndarray  # (n_readers, n_rhs)
    b_rhs: np.ndarray  # (m_amb, n_rhs)
    primal_defect: float
    obj_quad: np.ndarray  # 1/2 w0^T K w0 - h^T w0 per target column

    @property
    def n_readers(self) -> int:
        return int(sum(self.sizes))

    @property
    def rank(self) -> int:
        return int(self.q_b.shape[1])

    def weights_by_setting(self) -> list[np.ndarray]:
        """Split ``w0`` into per-setting arrays aligned with ``sizes``."""
        if not self.sizes:
            return []
        return list(np.split(self.w0, self.cuts))

    def q_inv(self, x: np.ndarray) -> np.ndarray:
        """Apply block-diagonal ``Q^{-1}`` to vector or matrix ``x``."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        parts = [
            _chol_solve(fac, chunk) if len(chunk) else np.zeros((0, x2.shape[1]), dtype=float)
            for fac, chunk in zip(self.q_factors, np.split(x2, self.cuts), strict=True)
        ]
        out = np.vstack(parts) if parts else np.zeros((0, x2.shape[1]), dtype=float)
        return out[:, 0] if is_1d else out

    def k_inv(self, x: np.ndarray) -> np.ndarray:
        """Apply exact ``K^{-1} = (Q + U_lr U_lr^T)^{-1}`` via Woodbury."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        qinv_x = self.q_inv(x2)
        if self.wb_factor is None or self.u_lr.shape[1] == 0:
            return qinv_x[:, 0] if is_1d else qinv_x
        corr = _chol_solve(self.wb_factor, self.u_lr.T @ qinv_x)
        out = qinv_x - self.y_lr @ corr
        return out[:, 0] if is_1d else out

    def k_matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``K = block_diag(Q_g) + U_lr U_lr^T``."""
        is_1d = x.ndim == 1
        x2 = x[:, None] if is_1d else x
        parts = [
            (qb @ chunk) if len(chunk) else np.zeros((0, x2.shape[1]), dtype=float)
            for qb, chunk in zip(self.q_blocks, np.split(x2, self.cuts), strict=True)
        ]
        out = np.vstack(parts) if parts else np.zeros((0, x2.shape[1]), dtype=float)
        if self.u_lr.shape[1] > 0:
            out = out + self.u_lr @ (self.u_lr.T @ x2)
        return out[:, 0] if is_1d else out

    def shared_sensitivity(self) -> np.ndarray:
        """Return ``z_0 = U_lr^T w_0`` of shape ``(k_lr, n_rhs)``."""
        if self.u_lr.shape[1] == 0:
            return np.zeros((0, self.w0.shape[1]), dtype=float)
        return self.u_lr.T @ self.w0


def solve_sector_qp(
    cov_by_g: Sequence[np.ndarray],
    widths_by_g: Sequence[np.ndarray],
    ridge_by_g: Sequence[float] | np.ndarray,
    counts: Sequence[float] | np.ndarray,
    jac_by_g: Sequence[np.ndarray] | None,
    b_amb: Any,
    b_rhs: np.ndarray,
    *,
    cal_weight: float = 1.0,
    penalty_t: Any | None = None,
    penalty_d: np.ndarray | None = None,
    gamma: float = 0.0,
    q_b: np.ndarray | None = None,
    extra_diag_by_g: Sequence[np.ndarray] | None = None,
) -> SectorQPState:
    """Factor ``K = block_diag(Q_g) + U_lr U_lr^T`` and solve the sector-constrained QP.

    Each block is ``Q_g = (C_g + lambda_g diag(max(1, (width_g / 2)^2))) / n_g`` unless
    ``extra_diag_by_g`` overrides the additive diagonal explicitly.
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
        if float(n_g) <= 0.0:
            raise ValueError("setting shot counts/shares must be positive")
        q_g = np.array(c_mat, dtype=float, copy=True)
        if extra_diag_by_g is not None:
            q_g.flat[:: sz + 1] += np.asarray(extra_diag_by_g[g], dtype=float)
        else:
            q_g.flat[:: sz + 1] += float(lam) * np.maximum(1.0, (np.asarray(width, dtype=float) / 2.0) ** 2)
        q_g = 0.5 * (q_g + q_g.T) / float(n_g)
        q_blocks.append(q_g)
        q_factors.append(_chol_factor(q_g))

    n_readers = sum(sizes)
    cuts = np.cumsum(sizes)[:-1] if sizes else np.zeros(0, dtype=int)

    b_rhs_arr = np.asarray(b_rhs, dtype=float)
    b_rhs_2d = b_rhs_arr[:, None] if b_rhs_arr.ndim == 1 else b_rhs_arr
    n_rhs = b_rhs_2d.shape[1]

    lr_parts: list[np.ndarray] = []
    if jac_by_g is not None and cal_weight > 0.0:
        non_empty = [np.asarray(j, dtype=float) for j in jac_by_g if len(j) > 0]
        if non_empty:
            u_cal = np.vstack(non_empty)
            if u_cal.shape[1] > 0:
                lr_parts.append(math.sqrt(cal_weight) * u_cal)

    h = np.zeros((n_readers, n_rhs), dtype=float)
    if penalty_t is not None and gamma > 0.0:
        t_dense = _to_dense(penalty_t)
        lr_parts.append(math.sqrt(gamma) * t_dense.T)
        if penalty_d is not None:
            d_arr = np.asarray(penalty_d, dtype=float)
            d_2d = d_arr[:, None] if d_arr.ndim == 1 else d_arr
            h = gamma * (t_dense.T @ d_2d)

    u_lr = np.hstack(lr_parts) if lr_parts else np.zeros((n_readers, 0), dtype=float)

    if u_lr.shape[1] > 0 and n_readers > 0:
        y_parts = [
            _chol_solve(fac, chunk) if len(chunk) else np.zeros((0, u_lr.shape[1]), dtype=float)
            for fac, chunk in zip(q_factors, np.split(u_lr, cuts), strict=True)
        ]
        y_lr = np.vstack(y_parts)
        cap = np.eye(u_lr.shape[1]) + u_lr.T @ y_lr
        wb_factor: tuple[np.ndarray, bool] | None = _chol_factor(cap)
    else:
        y_lr = np.zeros((n_readers, u_lr.shape[1]), dtype=float)
        wb_factor = None

    if q_b is None:
        q_b = orthonormal_range_basis(b_amb)
    r = q_b.shape[1]

    b0_rhs = q_b.T @ b_rhs_2d
    rhs_out = b_rhs_2d - q_b @ b0_rhs
    if rhs_out.size and float(np.max(np.abs(rhs_out))) > PRIMAL_TOL:
        raise ValueError(
            f"infeasible sector constraint RHS: max out-of-range residual {float(np.max(np.abs(rhs_out))):.3e}"
        )

    b0_full = _to_dense(q_b.T @ b_amb) if _is_sparse(b_amb) else (q_b.T @ np.asarray(b_amb, dtype=float))

    # Build dual matrix M_0 = B_0 K^{-1} B_0^T block-by-block + Woodbury rank-k_lr update
    dual_mat = np.zeros((r, r), dtype=float)
    ut_qb = np.zeros((u_lr.shape[1], r), dtype=float)
    offset = 0
    for fac, sz in zip(q_factors, sizes, strict=True):
        if sz == 0:
            continue
        bg = b0_full[:, offset : offset + sz]
        nz_rows = np.flatnonzero(np.any(bg != 0.0, axis=1))
        if len(nz_rows) == 0:
            offset += sz
            continue
        if len(nz_rows) * 2 < r:
            bg_sub = bg[nz_rows]
            qinv_sub = _chol_solve(fac, bg_sub.T)
            dual_mat[np.ix_(nz_rows, nz_rows)] += bg_sub @ qinv_sub
            if wb_factor is not None:
                ut_qb[:, nz_rows] += u_lr[offset : offset + sz].T @ qinv_sub
        else:
            qinv_bgt = _chol_solve(fac, bg.T)
            dual_mat += bg @ qinv_bgt
            if wb_factor is not None:
                ut_qb += u_lr[offset : offset + sz].T @ qinv_bgt
        offset += sz
    if wb_factor is not None:
        dual_mat -= ut_qb.T @ _chol_solve(wb_factor, ut_qb)
    dual_factor = _chol_factor(dual_mat) if r > 0 else (np.zeros((0, 0), dtype=float), True)

    # Solve K w0 - h = B0^T nu0, B0 w0 = b0_rhs
    if n_readers > 0:
        qinv_h = np.vstack(
            [
                _chol_solve(fac, chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
                for fac, chunk in zip(q_factors, np.split(h, cuts), strict=True)
            ]
        )
        kinv_h = (
            qinv_h - y_lr @ _chol_solve(wb_factor, u_lr.T @ qinv_h)
            if wb_factor is not None
            else qinv_h
        )
    else:
        kinv_h = np.zeros((0, n_rhs), dtype=float)

    if r > 0:
        nu0 = _chol_solve(dual_factor, b0_rhs - b0_full @ kinv_h)
        rhs_primal = b0_full.T @ nu0 + h
    else:
        nu0 = np.zeros((0, n_rhs), dtype=float)
        rhs_primal = h

    if n_readers > 0:
        qinv_p = np.vstack(
            [
                _chol_solve(fac, chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
                for fac, chunk in zip(q_factors, np.split(rhs_primal, cuts), strict=True)
            ]
        )
        w0 = (
            qinv_p - y_lr @ _chol_solve(wb_factor, u_lr.T @ qinv_p)
            if wb_factor is not None
            else qinv_p
        )
    else:
        w0 = np.zeros((0, n_rhs), dtype=float)

    primal_res = _matmul(b_amb, w0) - b_rhs_2d
    defect = float(np.max(np.abs(primal_res))) if primal_res.size else 0.0
    if defect > PRIMAL_TOL:
        raise ArithmeticError(f"sector QP primal constraint defect {defect:.3e} exceeds tolerance")

    # Compute 1/2 w0^T K w0 - h^T w0
    kw0 = np.zeros_like(w0)
    if n_readers > 0:
        kw_parts = [
            (qb @ chunk) if len(chunk) else np.zeros((0, n_rhs), dtype=float)
            for qb, chunk in zip(q_blocks, np.split(w0, cuts), strict=True)
        ]
        kw0 = np.vstack(kw_parts)
        if u_lr.shape[1] > 0:
            kw0 = kw0 + u_lr @ (u_lr.T @ w0)
    obj_quad = 0.5 * np.sum(w0 * kw0, axis=0) - np.sum(h * w0, axis=0)

    return SectorQPState(
        q_blocks=q_blocks,
        q_factors=q_factors,
        sizes=sizes,
        cuts=cuts,
        u_lr=u_lr,
        y_lr=y_lr,
        wb_factor=wb_factor,
        b_amb=b_amb,
        q_b=q_b,
        b0=b0_full,
        dual_factor=dual_factor,
        w0=w0,
        nu0=nu0,
        h=h,
        b_rhs=b_rhs_2d,
        primal_defect=defect,
        obj_quad=obj_quad,
    )


# ---------------------------------------------------------------------------
# Exact Calibration-, Drift-, Loss-, and Gate-Aware Candidate Group Pricing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateGroupScore:
    """Exact Woodbury+Schur pricing diagnostic for one candidate measurement group."""

    delta_variance: float  # exact reduction 2*(f_0 - f_1) in combined calibrated objective
    net_score: float  # delta_variance minus optional gate-cost penalty
    reduced_grad_norm: float  # ||B_1^T nu_0 - U_1 z_0 + h_1||_2
    shot_dual_norm: float  # ||B_1^T nu_0||_2
    calibration_pull_norm: float  # ||U_1 z_0||_2
    optimal_weights: np.ndarray  # optimal reader weights w_1^* at finite share alpha


class GroupPricingContext:
    """Precomputed Woodbury + dual operators for fast exact scoring of many candidate groups.

    Given a solved :class:`SectorQPState` for ``K_0 = Q_0 + U_0 U_0^T``, precomputes:
      - ``nu = nu_0[:, col]`` (sector dual vector),
      - ``z = U_0^T w_0[:, col]`` (current design's total calibration/drift/loss/gate sensitivity),
      - ``w_inv = (I + U_0^T Q_0^{-1} U_0)^{-1}`` (Woodbury inverse capacitance),
      - ``b0_kinv_u0 = B_0 K_0^{-1} U_0`` (coupling between sector constraints and shared sensitivities).

    Then for any candidate group ``(Q_1, B_1_amb, U_1)`` at finite shot share ``alpha``,
    :func:`price_candidate_group` computes the **exact** reduction in the full calibrated
    objective ``V_shot + V_cal + B_drift^2 + B_loss^2 + B_gate^2`` without re-solving the
    global QP.
    """

    def __init__(self, state: SectorQPState, *, target_col: int = 0) -> None:
        self.state = state
        self.target_col = int(target_col)
        self.nu = state.nu0[:, self.target_col].copy()
        self.q_b = state.q_b
        self.dual_factor = state.dual_factor
        self.k_lr = state.u_lr.shape[1]
        if self.k_lr > 0 and state.wb_factor is not None:
            self.z = state.u_lr.T @ state.w0[:, self.target_col]
            eye_k = np.eye(self.k_lr, dtype=float)
            self.w_inv = _chol_solve(state.wb_factor, eye_k)
            # K_0^{-1} U_0 = Q_0^{-1} U_0 W_0^{-1} = y_lr @ w_inv
            kinv_u0 = state.y_lr @ self.w_inv
            self.b0_kinv_u0 = state.b0 @ kinv_u0  # shape (r, k_lr)
        else:
            self.z = np.zeros(0, dtype=float)
            self.w_inv = np.zeros((0, 0), dtype=float)
            self.b0_kinv_u0 = np.zeros((state.rank, 0), dtype=float)


def price_candidate_group(
    ctx: GroupPricingContext,
    q1: np.ndarray,
    b1_amb: Any,
    u1: np.ndarray | None = None,
    *,
    h1: np.ndarray | None = None,
    gate_cost_penalty: float = 0.0,
) -> CandidateGroupScore:
    """Compute exact calibrated objective drop from adding a candidate measurement group.

    Parameters
    ----------
    ctx:
        Precomputed :class:`GroupPricingContext` from the incumbent :class:`SectorQPState`.
    q1:
        Regularized local shot-covariance block ``(C_1 + lambda_1 D_1) / n_1`` of shape
        ``(m_1, m_1)``, symmetric positive definite.
    b1_amb:
        Ambient sector-constraint columns for the candidate group's ``m_1`` readers,
        shape ``(m_amb, m_1)``.
    u1:
        Shared calibration, drift, electron-loss, and gate sensitivity rows for the
        candidate group's ``m_1`` readers, shape ``(m_1, k_lr)`` (matching ``state.u_lr``).
    h1:
        Optional linear term of shape ``(m_1,)`` (present only when a nonzero soft-target
        penalty ``gamma ||T w - d||^2`` is active).
    gate_cost_penalty:
        Optional non-negative circuit/2Q-gate penalty subtracted from ``delta_variance``
        to form ``net_score``.

    Returns
    -------
    CandidateGroupScore
        Contains the exact unhalved combined-objective drop ``delta_variance = 2*(f_0 - f_1)``
        (verified algebraically and numerically against re-solving the augmented QP).
    """
    q1_arr = 0.5 * (np.asarray(q1, dtype=float) + np.asarray(q1, dtype=float).T)
    m1 = q1_arr.shape[0]
    if m1 == 0:
        return CandidateGroupScore(0.0, -float(gate_cost_penalty), 0.0, 0.0, 0.0, np.zeros(0))
    b1_dense = _to_dense(b1_amb)
    b1 = ctx.q_b.T @ b1_dense  # (r, m1)
    b1_perp = b1_dense - ctx.q_b @ b1

    if u1 is None or ctx.k_lr == 0:
        u1_arr = np.zeros((m1, 0), dtype=float)
        cal_pull = np.zeros(m1, dtype=float)
    else:
        u1_arr = np.asarray(u1, dtype=float)
        if u1_arr.shape != (m1, ctx.k_lr):
            raise ValueError(f"u1 must have shape {(m1, ctx.k_lr)}, got {u1_arr.shape}")
        cal_pull = u1_arr @ ctx.z

    shot_dual = b1.T @ ctx.nu if ctx.nu.size else np.zeros(m1, dtype=float)
    h1_arr = np.zeros(m1, dtype=float) if h1 is None else np.asarray(h1, dtype=float)
    r1 = shot_dual - cal_pull + h1_arr

    # Effective projected constraint coupling B_tilde = B_1 - (B_0 K_0^{-1} U_0) U_1^T
    if ctx.k_lr > 0:
        b_tilde = b1 - ctx.b0_kinv_u0 @ u1_arr.T
        h_mat = q1_arr + u1_arr @ (ctx.w_inv @ u1_arr.T)
    else:
        b_tilde = b1
        h_mat = q1_arr.copy()

    if b_tilde.shape[0] > 0:
        h_mat = h_mat + b_tilde.T @ _chol_solve(ctx.dual_factor, b_tilde)
    h_mat = 0.5 * (h_mat + h_mat.T)

    # If the candidate hits constraint rows outside range(B_0), restrict w_1 to ker(B_1^perp)
    if b1_perp.size and float(np.max(np.abs(b1_perp))) > RANK_TOL:
        _, s_p, vt_p = np.linalg.svd(b1_perp, full_matrices=True)
        rk_p = int(np.count_nonzero(s_p > RANK_TOL * max(1.0, float(s_p[0]))))
        if rk_p >= m1:
            return CandidateGroupScore(
                0.0,
                -float(gate_cost_penalty),
                float(np.linalg.norm(r1)),
                float(np.linalg.norm(shot_dual)),
                float(np.linalg.norm(cal_pull)),
                np.zeros(m1, dtype=float),
            )
        null_basis = vt_p[rk_p:].T  # (m1, m1 - rk_p)
        r_sub = null_basis.T @ r1
        h_sub = null_basis.T @ (h_mat @ null_basis)
        w_sub = _chol_solve(_chol_factor(h_sub), r_sub)
        w_opt = null_basis @ w_sub
        delta_var = max(0.0, float(r_sub @ w_sub))
    else:
        w_opt = _chol_solve(_chol_factor(h_mat), r1)
        delta_var = max(0.0, float(r1 @ w_opt))

    return CandidateGroupScore(
        delta_variance=delta_var,
        net_score=delta_var - float(gate_cost_penalty),
        reduced_grad_norm=float(np.linalg.norm(r1)),
        shot_dual_norm=float(np.linalg.norm(shot_dual)),
        calibration_pull_norm=float(np.linalg.norm(cal_pull)),
        optimal_weights=w_opt,
    )


@dataclass(frozen=True)
class CalibratedGroupSelectionResult:
    """Selected measurement settings and objective trace from calibrated basis discovery."""

    selected_indices: tuple[int, ...]
    objective_trace: tuple[float, ...]
    selected_scores: tuple[float, ...]
    final_state: SectorQPState
    final_shares: np.ndarray


def _gram_is_full_rank(gram_sum: np.ndarray, thresh: float) -> bool:
    """Return True iff symmetric PSD ``gram_sum`` has minimum eigenvalue strictly above ``thresh``."""
    r = gram_sum.shape[0]
    if r == 0:
        return True
    shifted = gram_sum.copy()
    shifted.flat[:: r + 1] -= thresh
    try:
        np.linalg.cholesky(shifted)
        return True
    except np.linalg.LinAlgError:
        return False


def _prune_preserving_rank(
    b_cols_by_g: Sequence[np.ndarray],
    shares: np.ndarray,
    max_groups: int,
    target_rank: int,
    *,
    fallback_indices: Sequence[int] | None = None,
    tol: float = 1e-7,
) -> list[int]:
    """Prune groups to at most ``max_groups`` while preserving ``target_rank`` on the feasible subspace."""
    n_tot = len(b_cols_by_g)
    if n_tot <= max_groups:
        return list(range(n_tot))

    # 1. Fast forward pass prioritized by descending shot share
    order = np.argsort(-shares).tolist()
    basis_q = np.zeros((b_cols_by_g[0].shape[0], 0), dtype=float) if b_cols_by_g else np.zeros((0, 0))
    required: list[int] = []
    for g in order:
        if basis_q.shape[1] >= target_rank:
            break
        v = b_cols_by_g[g]
        if v.shape[1] == 0:
            continue
        proj = v - basis_q @ (basis_q.T @ v) if basis_q.shape[1] else v
        u, s, _ = np.linalg.svd(proj, full_matrices=False)
        keep = s > tol
        if np.any(keep):
            basis_q = np.hstack([basis_q, u[:, keep]])
            required.append(g)
    if len(required) <= max_groups and basis_q.shape[1] >= target_rank:
        req_set = set(required)
        extras = [g for g in order if g not in req_set]
        return (required + extras)[:max_groups]

    # Precompute per-group Gram matrices B_g B_g^T (r x r) for O(r^3) exact Cholesky rank tests
    grams = [b @ b.T for b in b_cols_by_g]
    g_cur = np.sum(grams, axis=0)
    lam_max = float(np.max(np.linalg.eigvalsh(g_cur))) if target_rank > 0 else 1.0
    thresh = (tol * tol) * max(1.0, lam_max)

    # 2. Backward elimination: drop lowest-share groups that leave target_rank intact
    kept = list(range(n_tot))
    for g in np.argsort(shares).tolist():
        if len(kept) <= max_groups:
            break
        g_trial = g_cur - grams[g]
        if _gram_is_full_rank(g_trial, thresh):
            kept.remove(g)
            g_cur = g_trial
    if len(kept) <= max_groups:
        return kept

    # 3. Guaranteed feasible fallback: start from prior feasible set and accept rank-preserving swaps
    if fallback_indices is not None and len(fallback_indices) <= max_groups:
        curr = list(fallback_indices)
        curr_set = set(curr)
        g_curr = np.sum([grams[i] for i in curr], axis=0)
        new_cands = [g for g in order if g not in curr_set]
        for cand in new_cands:
            if len(curr) < max_groups:
                curr.append(cand)
                curr_set.add(cand)
                g_curr = g_curr + grams[cand]
                continue
            for old in sorted(curr, key=lambda idx: float(shares[idx]))[:20]:
                if float(shares[old]) >= float(shares[cand]):
                    break
                g_trial = g_curr - grams[old] + grams[cand]
                if _gram_is_full_rank(g_trial, thresh):
                    curr = [cand if x == old else x for x in curr]
                    curr_set.remove(old)
                    curr_set.add(cand)
                    g_curr = g_trial
                    break
        return curr

    raise ArithmeticError(
        f"pruning requires at least {len(kept)} groups for full sector rank, exceeding {max_groups}"
    )


def select_calibrated_groups(
    candidate_pool: Sequence[Any],
    initial_indices: Sequence[int],
    build_group_spec: Callable[[Any], tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]],
    b_rhs: np.ndarray,
    *,
    total_endpoint_shots: float,
    max_groups: int,
    ridge_fn: Callable[[int, float], float] | None = None,
    rounds: int = 2,
    add_per_round: int = 8,
    probe_share: float = 1.0 / 20.0,
    refit_steps: int = 8,
    gate_cost_weight: float = 0.0,
    target_col: int = 0,
) -> CalibratedGroupSelectionResult:
    """Iteratively select measurement groups minimizing the full calibrated objective.

    Each candidate ``cand`` in ``candidate_pool`` is mapped by ``build_group_spec(cand)`` to
    ``(cov_g, widths_g, u_g, b_amb_g, gate_cost_g)``.

    Every round:
      1. Solves the alternating weight + Neyman share QP on the active groups with full
         shared calibration, drift, loss, and gate Jacobians ``U``.
      2. Prices every inactive candidate using :func:`price_candidate_group` at finite share
         ``probe_share`` (with optional ``gate_cost_weight * gate_cost_g`` penalty).
      3. Adds the top ``add_per_round`` positively-scoring candidates, re-optimizes weights
         and shares, and prunes back to ``max_groups`` while preserving the feasible sector
         subspace and monotonic descent of the calibrated objective.
    """
    if not initial_indices:
        raise ValueError("initial_indices must be non-empty")
    if probe_share <= 0.0 or probe_share >= 1.0:
        raise ValueError("probe_share must lie in (0, 1)")
    active = list(dict.fromkeys(int(i) for i in initial_indices))
    if len(active) > max_groups:
        raise ValueError(f"initial_indices has {len(active)} groups, exceeding max_groups={max_groups}")
    spec_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]] = {}

    def _get_spec(idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, float]:
        if idx not in spec_cache:
            spec_cache[idx] = build_group_spec(candidate_pool[idx])
        return spec_cache[idx]

    def _default_ridge(m: int, n_g: float) -> float:
        return float(np.clip(0.25 * m / max(n_g - 1.0, 1.0), 0.025, 0.35))

    r_fn = _default_ridge if ridge_fn is None else ridge_fn

    def _fit_active(
        idxs: list[int],
        init_shares: np.ndarray | None = None,
        q_b_hint: np.ndarray | None = None,
    ) -> tuple[SectorQPState, np.ndarray]:
        specs = [_get_spec(i) for i in idxs]
        covs = [s[0] for s in specs]
        widths = [s[1] for s in specs]
        us = [s[2] for s in specs]
        if specs and _is_sparse(specs[0][3]) and _HAS_SCIPY:
            from scipy.sparse import hstack as _sp_hstack

            b_amb: Any = _sp_hstack([s[3] for s in specs], format="csr")
        else:
            b_amb = np.hstack([_to_dense(s[3]) for s in specs])
        shares = (
            np.full(len(idxs), 1.0 / len(idxs), dtype=float)
            if init_shares is None
            else np.asarray(init_shares, dtype=float) / float(np.sum(init_shares))
        )
        state: SectorQPState | None = None
        q_b_cur = q_b_hint
        for step in range(refit_steps):
            counts = np.maximum(shares * float(total_endpoint_shots), 2.0)
            ridges = [r_fn(len(c), float(cnt)) for c, cnt in zip(covs, counts, strict=True)]
            state = solve_sector_qp(
                covs, widths, ridges, counts, us, b_amb, b_rhs, cal_weight=1.0, q_b=q_b_cur
            )
            q_b_cur = state.q_b
            if step < refit_steps - 1:
                w_splits = state.weights_by_setting()
                sds = np.array(
                    [
                        math.sqrt(max(0.0, float(wg[:, target_col] @ cg @ wg[:, target_col])))
                        for wg, cg in zip(w_splits, covs, strict=True)
                    ],
                    dtype=float,
                )
                sd_sum = float(sds.sum())
                if sd_sum > 0.0:
                    shares = np.maximum(0.85 * (sds / sd_sum) + 0.15 * shares, 1e-6)
                    shares /= shares.sum()
        assert state is not None
        return state, shares

    state, shares = _fit_active(active)
    q_required = state.q_b
    r_required = state.rank
    trace: list[float] = [2.0 * float(state.obj_quad[target_col])]
    last_scores: list[float] = []
    probe_shots = max(2.0, probe_share * float(total_endpoint_shots))

    for _round in range(rounds):
        ctx = GroupPricingContext(state, target_col=target_col)
        active_set = set(active)
        scored: list[tuple[float, int]] = []
        for cand_i in range(len(candidate_pool)):
            if cand_i in active_set:
                continue
            cov_c, wid_c, u_c, b_c, gcost_c = _get_spec(cand_i)
            lam_c = r_fn(len(cov_c), probe_shots)
            q1 = np.array(cov_c, dtype=float, copy=True)
            q1.flat[:: len(q1) + 1] += lam_c * np.maximum(1.0, (np.asarray(wid_c, dtype=float) / 2.0) ** 2)
            q1 /= probe_shots
            res = price_candidate_group(
                ctx,
                q1,
                b_c,
                u_c,
                gate_cost_penalty=gate_cost_weight * gcost_c,
            )
            if res.net_score > 1e-14:
                scored.append((res.net_score, cand_i))
        if not scored:
            break
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        chosen_new = [idx for _, idx in scored[:add_per_round]]
        last_scores = [sc for sc, _ in scored[:add_per_round]]
        n_new = len(chosen_new)
        expanded = active + chosen_new
        init_sh = np.r_[0.75 * shares, np.full(n_new, 0.25 / n_new)]
        state_exp, shares_exp = _fit_active(expanded, init_sh)
        if len(expanded) > max_groups:
            b_cols = [q_required.T @ _to_dense(_get_spec(i)[3]) for i in expanded]
            keep_local = _prune_preserving_rank(
                b_cols,
                shares_exp,
                max_groups,
                r_required,
                fallback_indices=list(range(len(active))),
            )
            cand_active = [expanded[j] for j in keep_local]
            pruned_sh = shares_exp[keep_local]
            cand_state, cand_shares = _fit_active(cand_active, pruned_sh)
        else:
            cand_active = expanded
            cand_state, cand_shares = state_exp, shares_exp
        cand_obj = 2.0 * float(cand_state.obj_quad[target_col])
        if cand_obj <= trace[-1] + 1e-12:
            active = cand_active
            state, shares = cand_state, cand_shares
            trace.append(cand_obj)
        else:
            break

    return CalibratedGroupSelectionResult(
        selected_indices=tuple(active),
        objective_trace=tuple(trace),
        selected_scores=tuple(last_scores),
        final_state=state,
        final_shares=shares,
    )


# ---------------------------------------------------------------------------
# Off-list Sector-Constrained Column Generation (SCCG) promoted to core
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnPriceResult:
    """Exact 1D Schur-complement pricing of one off-list reader column."""

    delta_variance: float  # exact unhalved drop 2*(f_0 - f_1)
    curvature: float
    reduced_gradient: float
    in_range: bool


def price_offlist_column(
    state: SectorQPState,
    setting_g: int,
    cov_col: np.ndarray,
    diag_val: float,
    n_g: float,
    u_row: np.ndarray | None,
    b_col_amb: np.ndarray,
    *,
    h_val: float = 0.0,
    target_col: int = 0,
) -> ColumnPriceResult:
    """Exact Schur-complement objective drop for adding one off-list reader to setting ``g``.

    Zero new circuits and zero extra shots: the candidate reader is an unused output
    parity already measured inside setting ``g``, correlated with existing readers via
    ``cov_col`` and coupled to shared calibration/drift/loss parameters via ``u_row``.
    """
    b_col = np.asarray(b_col_amb, dtype=float).ravel()
    b_proj = state.q_b.T @ b_col
    b_perp = b_col - state.q_b @ b_proj
    if float(np.linalg.norm(b_perp)) > RANK_TOL:
        return ColumnPriceResult(0.0, 0.0, 0.0, False)

    # Coupling vector k = [0, ..., cov_col / n_g, ..., 0] + U_lr @ u_row
    n_r = state.n_readers
    k_vec = np.zeros(n_r, dtype=float)
    start = int(state.cuts[setting_g - 1]) if setting_g > 0 else 0
    end = start + state.sizes[setting_g]
    if end > start:
        k_vec[start:end] = np.asarray(cov_col, dtype=float) / float(n_g)
    u_r = np.zeros(state.u_lr.shape[1], dtype=float) if u_row is None else np.asarray(u_row, dtype=float).ravel()
    if state.u_lr.shape[1] > 0:
        k_vec += state.u_lr @ u_r

    kappa = float(diag_val) / float(n_g) + float(u_r @ u_r)
    w_t = state.w0[:, target_col]
    nu_t = state.nu0[:, target_col]
    grad = float(h_val + b_proj @ nu_t - k_vec @ w_t)

    kinv_k = state.k_inv(k_vec)
    b_tilde = b_proj - state.b0 @ kinv_k
    m_term = float(b_tilde @ _chol_solve(state.dual_factor, b_tilde)) if state.rank > 0 else 0.0
    curv = kappa - float(k_vec @ kinv_k) + m_term
    if curv <= CURV_REL_TOL * max(1.0, abs(kappa)):
        return ColumnPriceResult(0.0, float(curv), grad, True)
    return ColumnPriceResult(float((grad * grad) / curv), float(curv), grad, True)


def safe_screen_offlist(
    state: SectorQPState,
    candidates: Sequence[tuple[int, np.ndarray, float, np.ndarray | None, np.ndarray, float]],
    counts: Sequence[float] | np.ndarray,
    *,
    top_k: int = 10,
    target_col: int = 0,
) -> tuple[list[tuple[float, int]], int]:
    """Safe-screen off-list single-column candidates using exact curvature lower bounds.

    Each element of ``candidates`` is ``(setting_g, cov_col, diag_val, u_row, b_col_amb, h_val)``.
    Because ``curv >= diag_val / n_g - cov_col^T Q_g^{-1} cov_col / n_g^2`` (dropping the
    non-negative Woodbury and dual terms), ``grad^2 / curv_lb`` is a valid upper bound on
    exact ``delta_variance`` whenever ``curv_lb > 0``. Candidates whose upper bound lies
    below the current ``top_k``-th exact score are skipped safely with zero loss of optimality.

    Returns ``(ranked_exact_scores, n_pruned)``.
    """
    w_t = state.w0[:, target_col]
    nu_t = state.nu0[:, target_col]
    z_t = state.u_lr.T @ w_t if state.u_lr.shape[1] > 0 else np.zeros(0, dtype=float)
    w_splits = state.weights_by_setting()

    # Fast pass: compute exact reduced gradient + cheap safe upper bound
    bounds: list[tuple[float, int, float]] = []
    for c_idx, (g, cov_col, diag_val, u_row, b_col_amb, h_val) in enumerate(candidates):
        b_col = np.asarray(b_col_amb, dtype=float).ravel()
        b_proj = state.q_b.T @ b_col
        if float(np.linalg.norm(b_col - state.q_b @ b_proj)) > RANK_TOL:
            continue
        ng = float(counts[g])
        wg = w_splits[g][:, target_col]
        k_dot_w = float(np.asarray(cov_col, dtype=float) @ wg) / ng if len(wg) else 0.0
        u_r = np.zeros(state.u_lr.shape[1], dtype=float) if u_row is None else np.asarray(u_row, dtype=float).ravel()
        if state.u_lr.shape[1] > 0:
            k_dot_w += float(u_r @ z_t)
        grad = float(h_val + b_proj @ nu_t - k_dot_w)
        # Safe lower bound on Schur curvature using only local block Q_g^{-1}
        c_scaled = np.asarray(cov_col, dtype=float) / ng
        local_quad = (
            float(c_scaled @ _chol_solve(state.q_factors[g], c_scaled))
            if state.sizes[g] > 0
            else 0.0
        )
        curv_lb = float(diag_val) / ng - local_quad
        if curv_lb > CURV_REL_TOL * max(1.0, abs(float(diag_val) / ng)):
            ub = (grad * grad) / curv_lb
        else:
            ub = float("inf")
        bounds.append((ub, c_idx, grad))

    bounds.sort(key=lambda item: (-item[0], item[1]))
    exact_scores: list[tuple[float, int]] = []
    threshold = 0.0
    pruned = 0
    for ub, c_idx, _ in bounds:
        if len(exact_scores) >= top_k and ub <= threshold:
            pruned += 1
            continue
        g, cov_col, diag_val, u_row, b_col_amb, h_val = candidates[c_idx]
        res = price_offlist_column(
            state,
            g,
            cov_col,
            diag_val,
            float(counts[g]),
            u_row,
            b_col_amb,
            h_val=h_val,
            target_col=target_col,
        )
        if res.in_range and res.delta_variance > 0.0:
            exact_scores.append((res.delta_variance, c_idx))
            exact_scores.sort(key=lambda pair: (-pair[0], pair[1]))
            if len(exact_scores) > top_k:
                exact_scores = exact_scores[:top_k]
            if len(exact_scores) == top_k:
                threshold = exact_scores[-1][0]
    return exact_scores, pruned


@dataclass(frozen=True)
class SCCGResult:
    """Trajectory and selected active masks from off-list SCCG column generation."""

    active_masks: tuple[np.ndarray, ...]
    added_count: int
    objective_trace: tuple[float, ...]
    validation_trace: tuple[float, ...] | None
    pruned_total: int
    final_state: SectorQPState


def run_sccg_expansion(
    cov_full: Sequence[np.ndarray],
    widths_full: Sequence[np.ndarray],
    ridge_by_g: Sequence[float] | np.ndarray,
    counts: Sequence[float] | np.ndarray,
    jac_full: Sequence[np.ndarray] | None,
    idx_full: Sequence[np.ndarray],
    n_target_by_g: Sequence[int],
    a_amb: Any,
    b_rhs: np.ndarray,
    *,
    max_added: int = 60,
    batch_size: int = 10,
    rel_gain_tol: float = 1e-6,
    target_col: int = 0,
    val_cov_full: Sequence[np.ndarray] | None = None,
    val_jac_full: Sequence[np.ndarray] | None = None,
) -> SCCGResult:
    """Greedy measurement-only off-list SCCG expansion with safe screening and validation selection.

    Starts from the target readers ``0 .. n_target_by_g[g] - 1`` in each setting ``g``
    and iteratively adds up to ``max_added`` off-list readers (in batches of ``batch_size``)
    ranked by exact Schur-complement objective drop under the full calibrated QP.

    When ``val_cov_full`` is supplied (e.g. from a held-out pilot split), evaluates the
    unregularized validation variance along the sparsity path and returns the snapshot
    with minimum validation variance.
    """
    n_g = len(cov_full)
    active = [np.zeros(len(idx_full[g]), dtype=bool) for g in range(n_g)]
    for g in range(n_g):
        active[g][: int(n_target_by_g[g])] = True

    diag_ridge_full = [
        float(ridge_by_g[g]) * np.maximum(1.0, (np.asarray(widths_full[g], dtype=float) / 2.0) ** 2)
        for g in range(n_g)
    ]
    n_words = a_amb.shape[1]

    def _solve(mask_list: list[np.ndarray], q_b_hint: np.ndarray | None = None) -> SectorQPState:
        act_cov = [cov_full[g][np.ix_(mask_list[g], mask_list[g])] for g in range(n_g)]
        act_wid = [widths_full[g][mask_list[g]] for g in range(n_g)]
        act_diag = [diag_ridge_full[g][mask_list[g]] for g in range(n_g)]
        act_jac = (
            [jac_full[g][mask_list[g]] for g in range(n_g)] if jac_full is not None else None
        )
        act_idx = [idx_full[g][mask_list[g]] for g in range(n_g)]
        p_mat = build_reader_aggregation(act_idx, n_words)
        b_mat = a_amb @ p_mat
        return solve_sector_qp(
            act_cov,
            act_wid,
            ridge_by_g,
            counts,
            act_jac,
            b_mat,
            b_rhs,
            cal_weight=1.0,
            q_b=q_b_hint,
            extra_diag_by_g=act_diag,
        )

    def _eval_val(mask_list: list[np.ndarray], st: SectorQPState) -> float:
        assert val_cov_full is not None
        w_t = st.w0[:, target_col]
        w_splits = np.split(w_t, st.cuts)
        v_shot = sum(
            float(wg @ val_cov_full[g][np.ix_(mask_list[g], mask_list[g])] @ wg) / float(counts[g])
            for g, wg in enumerate(w_splits)
            if len(wg)
        )
        v_cal = 0.0
        if val_jac_full is not None:
            u_val = np.vstack([val_jac_full[g][mask_list[g]] for g in range(n_g) if np.any(mask_list[g])])
            if u_val.shape[1] > 0:
                v_cal = float(np.sum((w_t @ u_val) ** 2))
        return v_shot + v_cal

    state = _solve(active)
    obj_trace: list[float] = [2.0 * float(state.obj_quad[target_col])]
    val_trace: list[float] | None = [_eval_val(active, state)] if val_cov_full is not None else None
    best_masks = [m.copy() for m in active]
    best_state = state
    best_added = 0
    best_val = val_trace[0] if val_trace is not None else obj_trace[0]

    added = 0
    pruned_total = 0
    a_dense_cols = _to_dense(a_amb) if a_amb.shape[0] * a_amb.shape[1] <= 4_000_000 else None

    while added < max_added:
        cands: list[tuple[int, np.ndarray, float, np.ndarray | None, np.ndarray, float]] = []
        cand_locs: list[tuple[int, int]] = []
        for g in range(n_g):
            act_g = active[g]
            inact_pos = np.flatnonzero(~act_g)
            if len(inact_pos) == 0:
                continue
            for loc in inact_pos:
                loc_i = int(loc)
                cov_col = cov_full[g][act_g, loc_i]
                diag_val = float(cov_full[g][loc_i, loc_i]) + float(diag_ridge_full[g][loc_i])
                u_row = jac_full[g][loc_i] if jac_full is not None else None
                wid = int(idx_full[g][loc_i])
                if a_dense_cols is not None:
                    b_col = a_dense_cols[:, wid]
                else:
                    b_col = _to_dense(a_amb[:, wid]).ravel()
                cands.append((g, cov_col, diag_val, u_row, b_col, 0.0))
                cand_locs.append((g, loc_i))
        if not cands:
            break
        k_take = min(batch_size, max_added - added)
        ranked, pruned = safe_screen_offlist(state, cands, counts, top_k=k_take, target_col=target_col)
        pruned_total += pruned
        if not ranked:
            break
        prev_obj = obj_trace[-1]
        if ranked[0][0] <= rel_gain_tol * max(1e-12, abs(prev_obj)):
            break
        for _, c_idx in ranked:
            g_pick, loc_pick = cand_locs[c_idx]
            active[g_pick][loc_pick] = True
            added += 1
        state = _solve(active, q_b_hint=state.q_b)
        cur_obj = 2.0 * float(state.obj_quad[target_col])
        obj_trace.append(cur_obj)
        if val_trace is not None:
            cur_val = _eval_val(active, state)
            val_trace.append(cur_val)
            if cur_val < best_val:
                best_val = cur_val
                best_masks = [m.copy() for m in active]
                best_state = state
                best_added = added
        else:
            best_masks = [m.copy() for m in active]
            best_state = state
            best_added = added

    return SCCGResult(
        active_masks=tuple(best_masks),
        added_count=best_added,
        objective_trace=tuple(obj_trace),
        validation_trace=tuple(val_trace) if val_trace is not None else None,
        pruned_total=pruned_total,
        final_state=best_state,
    )


__all__ = [
    "CURV_REL_TOL",
    "PRIMAL_TOL",
    "RANK_TOL",
    "CalibratedGroupSelectionResult",
    "CandidateGroupScore",
    "ColumnPriceResult",
    "GroupPricingContext",
    "SCCGResult",
    "SectorQPState",
    "ambient_rhs",
    "build_ambient_constraint_matrix",
    "build_reader_aggregation",
    "cholesky_factor",
    "cholesky_solve",
    "loss_diagonal_matrix",
    "orthonormal_range_basis",
    "price_candidate_group",
    "price_offlist_column",
    "run_sccg_expansion",
    "safe_screen_offlist",
    "sector_basis",
    "sector_restriction_matrix",
    "select_calibrated_groups",
    "single_loss_states",
    "solve_sector_qp",
    "to_dense_matrix",
    "two_loss_states",
    "word_bitmasks",
]
