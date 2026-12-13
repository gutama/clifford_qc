"""Scalable covariance-optimal overlapping coefficient splitting.

Solves the equality-constrained ridge-stabilized quadratic problem

    minimize   sum_g x_g^T Q_g x_g + || sum_g U_g^T x_g ||_F^2
    subject to sum_{g: w in I_g} x_{g,w} = c_w   for every active word w,

without materializing a dense W x W word-dual matrix.

Exact structural reductions:
1. Degree-1 elimination: any word w read by only one setting has its
   coefficient fixed to c_w. Substituting x_{g, F_g} = c_{F_g} shifts the
   linear term of the overlapping words O_g in the same setting and reduces
   the dual system strictly to the overlapping word set O (deg(w) >= 2).
2. Block Cholesky + sparse/matrix-free Jacobi-PCG: each setting's overlapping
   block Q_{g, OO} is factored independently, and the SPD word-dual system
   (M_{0, O} - T_O K_O^{-1} T_O^T) lam_O = c_tilde is solved via
   Jacobi-preconditioned conjugate gradient, applying the rank-2n calibration
   Woodbury update matrix-free. When SciPy is available, M_{0, O} is assembled
   as a CSR matrix for fast C-level SpMV; otherwise a pure-NumPy block matvec
   with bincount scatter-add provides an identical fallback.
3. Primal-dual certification: any dual iterate lam_O yields both an exact
   unconstrained Lagrangian minimizer x_raw(lam_O) and an exact weak-duality
   lower bound d(lam_O) <= min_{Ax=c} J(x) <= J(x_repaired).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

try:
    from scipy.sparse import coo_matrix as _coo_matrix
except ImportError:  # pragma: no cover - exercised in NumPy-only CI job
    _coo_matrix = None  # type: ignore[assignment]

CG_TOLERANCE = 1e-10
CG_MAX_ITERATIONS = 4000
_REFRESH_INTERVAL = 200


@dataclass(frozen=True)
class SplitDiagnostics:
    """Numerical convergence and conservation receipt for a covariance split."""

    solver: str
    backend: str
    active_words: int
    overlapping_words: int
    alternate_readers: int
    ridge: float
    iterations: tuple[int, ...]
    converged: bool
    relative_residual: tuple[float, ...]
    max_conservation_error_before_repair: float
    max_conservation_error: float
    dual_lower_bound: float
    relative_duality_gap: float


def _invert_spd_block(matrix: np.ndarray) -> np.ndarray:
    """Invert a small symmetric positive definite block via Cholesky."""
    sym = 0.5 * (matrix + matrix.T)
    eye = np.eye(sym.shape[0], dtype=float)
    try:
        chol = np.linalg.cholesky(sym)
        inv_chol = np.linalg.solve(chol, eye)
        inv = inv_chol.T @ inv_chol
    except np.linalg.LinAlgError:
        inv = np.linalg.solve(sym, eye)
    return 0.5 * (inv + inv.T)


def _proxy_value(
    xs: Sequence[np.ndarray],
    qs: Sequence[np.ndarray],
    js: Sequence[np.ndarray],
    pvar: np.ndarray,
) -> float:
    local = sum(float(np.sum(x * (q @ x))) for x, q in zip(xs, qs, strict=True) if len(x))
    if not len(pvar) or not np.any(pvar > 0):
        return local
    n_targets = xs[0].shape[1] if xs else 0
    shared = sum(
        (j.T @ x for j, x in zip(js, xs, strict=True) if len(x)),
        np.zeros((len(pvar), n_targets), dtype=float),
    )
    return local + float(np.sum(pvar[:, None] * (shared ** 2)))


def solve_scalable_covariance_split(
    qs: Sequence[np.ndarray],
    js: Sequence[np.ndarray],
    pvar: np.ndarray,
    idx: Sequence[Sequence[int]],
    rhs: np.ndarray,
    assigned_pos: Sequence[tuple[int, int]],
    *,
    ridge: float,
    tol: float = CG_TOLERANCE,
    max_iterations: int = CG_MAX_ITERATIONS,
    backend: str = "auto",
    require_convergence: bool = True,
) -> tuple[list[np.ndarray], SplitDiagnostics]:
    """Solve the variance-only overlapping split without a dense W x W dual.

    Parameters
    ----------
    qs:
        Per-setting SPD quadratic blocks ``(cov_g + ridge * D_g) / N_g``.
    js:
        Per-setting calibration Jacobians ``[m_g, 2n]``.
    pvar:
        Diagonal calibration parameter variance vector of length ``2n``.
    idx:
        Per-setting word indices in ``0 .. W - 1`` (distinct within each group).
    rhs:
        Target coefficient matrix of shape ``(W, T)``.
    assigned_pos:
        For each word ``w in 0 .. W - 1``, ``(group_index, local_index)`` of its
        assigned reader.
    ridge:
        Ridge level recorded in the diagnostics receipt.
    tol:
        Relative Euclidean dual residual tolerance (also controls max-norm
        conservation error before repair).
    max_iterations:
        Maximum Jacobi-PCG iterations per target column.
    backend:
        ``"auto"`` (SciPy CSR when available, else NumPy block), ``"scipy_csr"``,
        or ``"numpy_block"``.
    require_convergence:
        If ``True``, raise ``ArithmeticError`` when any target column fails to
        meet the convergence tolerance within ``max_iterations``.
    """
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("cg_tol must be finite and positive")
    if isinstance(max_iterations, (bool, np.bool_)) or int(max_iterations) < 1:
        raise ValueError("cg_max_iterations must be a positive integer")
    max_iterations = int(max_iterations)
    if backend not in ("auto", "scipy_csr", "numpy_block"):
        raise ValueError(f"unknown scalable split backend: {backend!r}")
    use_csr = backend == "scipy_csr" or (backend == "auto" and _coo_matrix is not None)
    if use_csr and _coo_matrix is None:
        raise ValueError("scipy_csr backend requested but scipy.sparse is unavailable")
    backend_name = "scipy_csr" if use_csr else "numpy_block"

    n_words, n_targets = rhs.shape
    idx_arrays = [np.asarray(ii, dtype=int) for ii in idx]
    deg = np.zeros(n_words, dtype=int)
    for ii in idx_arrays:
        if len(ii):
            deg[ii] += 1
    total_readers = int(sum(len(ii) for ii in idx_arrays))
    alternate_readers = total_readers - n_words

    ov_mask = deg > 1
    ov_words = np.flatnonzero(ov_mask)
    n_ov = int(len(ov_words))
    if n_ov == 0:
        rows = [np.zeros((len(ii), n_targets), dtype=float) for ii in idx_arrays]
        for w, (k, j) in enumerate(assigned_pos):
            rows[k][j, :] = rhs[w, :]
        val = _proxy_value(rows, qs, js, pvar)
        diag = SplitDiagnostics(
            solver="iterative",
            backend=backend_name,
            active_words=n_words,
            overlapping_words=0,
            alternate_readers=alternate_readers,
            ridge=float(ridge),
            iterations=(0,) * n_targets,
            converged=True,
            relative_residual=(0.0,) * n_targets,
            max_conservation_error_before_repair=0.0,
            max_conservation_error=0.0,
            dual_lower_bound=val,
            relative_duality_gap=0.0,
        )
        return rows, diag

    ov_map = np.full(n_words, -1, dtype=int)
    ov_map[ov_words] = np.arange(n_ov, dtype=int)

    n_cal = len(pvar)
    has_shared = bool(
        n_cal
        and np.any(pvar > 0)
        and any(len(j) and np.any(j != 0) for j in js)
    )
    root_pvar = np.sqrt(pvar) if has_shared else np.zeros(0, dtype=float)

    q_oo_inv: list[np.ndarray | None] = []
    ov_idx: list[np.ndarray] = []
    v0_list: list[np.ndarray | None] = []
    hu_list: list[np.ndarray | None] = []
    partition_info: list[tuple[np.ndarray, np.ndarray, np.ndarray | None] | None] = []

    c_tilde = rhs[ov_words, :].copy()
    diag_m0 = np.zeros(n_ov, dtype=float)
    t_mat = np.zeros((n_ov, n_cal), dtype=float) if has_shared else np.zeros((0, 0), dtype=float)
    k_mat = np.eye(n_cal, dtype=float) if has_shared else np.zeros((0, 0), dtype=float)
    z0 = np.zeros((n_cal, n_targets), dtype=float) if has_shared else np.zeros((0, 0), dtype=float)

    coo_rows: list[np.ndarray] = []
    coo_cols: list[np.ndarray] = []
    coo_vals: list[np.ndarray] = []

    for q, j_mat, ii in zip(qs, js, idx_arrays, strict=True):
        m = len(ii)
        if m == 0:
            q_oo_inv.append(None)
            ov_idx.append(np.zeros(0, dtype=int))
            v0_list.append(None)
            hu_list.append(None)
            partition_info.append(None)
            continue
        is_ov = ov_mask[ii]
        o_pos = np.flatnonzero(is_ov)
        f_pos = np.flatnonzero(~is_ov)
        cf = rhs[ii[f_pos], :] if len(f_pos) else None
        if has_shared and cf is not None:
            u_f = j_mat[f_pos, :] * root_pvar
            z0 += u_f.T @ cf
        if len(o_pos) == 0:
            q_oo_inv.append(None)
            ov_idx.append(np.zeros(0, dtype=int))
            v0_list.append(None)
            hu_list.append(None)
            partition_info.append((o_pos, f_pos, cf))
            continue

        q_oo = q[np.ix_(o_pos, o_pos)]
        qi = _invert_spd_block(q_oo)
        oi = ov_map[ii[o_pos]]
        q_oo_inv.append(qi)
        ov_idx.append(oi)
        diag_m0[oi] += np.diag(qi)

        if use_csr:
            r_loc, c_loc = np.nonzero(qi)
            coo_rows.append(oi[r_loc].astype(np.int32, copy=False))
            coo_cols.append(oi[c_loc].astype(np.int32, copy=False))
            coo_vals.append(qi[r_loc, c_loc])

        if cf is not None:
            fg = q[np.ix_(o_pos, f_pos)] @ cf
            v0 = -(qi @ fg)
            c_tilde[oi, :] -= v0
            v0_list.append(v0)
        else:
            v0 = None
            v0_list.append(None)

        if has_shared:
            u_o = j_mat[o_pos, :] * root_pvar
            hu = qi @ u_o
            hu_list.append(hu)
            k_mat += u_o.T @ hu
            t_mat[oi, :] += hu
            if v0 is not None:
                z0 += u_o.T @ v0
        else:
            hu_list.append(None)

        partition_info.append((o_pos, f_pos, cf))

    if has_shared:
        k_mat = 0.5 * (k_mat + k_mat.T)
        k_inv_t_t = np.linalg.solve(k_mat, t_mat.T)
        k_inv_z0 = np.linalg.solve(k_mat, z0)
        c_tilde += t_mat @ k_inv_z0
        diag_m = diag_m0 - np.sum(t_mat * k_inv_t_t.T, axis=1)
    else:
        k_inv_t_t = np.zeros((0, 0), dtype=float)
        k_inv_z0 = np.zeros((0, 0), dtype=float)
        diag_m = diag_m0

    inv_diag = 1.0 / np.maximum(diag_m, 1e-30)

    if use_csr:
        m0_csr = _coo_matrix(
            (np.concatenate(coo_vals), (np.concatenate(coo_rows), np.concatenate(coo_cols))),
            shape=(n_ov, n_ov),
        ).tocsr()

        def matvec(vec: np.ndarray) -> np.ndarray:
            out = np.asarray(m0_csr.dot(vec), dtype=float)
            if has_shared:
                out -= t_mat @ (k_inv_t_t @ vec)
            return out
    else:
        active_blocks = [
            (qi, oi) for qi, oi in zip(q_oo_inv, ov_idx, strict=True) if qi is not None
        ]
        block_sizes = [len(oi) for _, oi in active_blocks]
        flat_oi = np.concatenate([oi for _, oi in active_blocks])
        buf = np.empty(len(flat_oi), dtype=float)
        slices = []
        offset = 0
        for size in block_sizes:
            slices.append((offset, offset + size))
            offset += size

        def matvec(vec: np.ndarray) -> np.ndarray:
            for (qi, oi), (a, b) in zip(active_blocks, slices, strict=True):
                buf[a:b] = qi @ vec[oi]
            out = np.bincount(flat_oi, weights=buf, minlength=n_ov).astype(float, copy=False)
            if has_shared:
                out -= t_mat @ (k_inv_t_t @ vec)
            return out

    lam = np.zeros((n_ov, n_targets), dtype=float)
    iterations_list: list[int] = []
    rel_residuals: list[float] = []
    all_converged = True

    for col in range(n_targets):
        b_vec = c_tilde[:, col]
        b_norm = float(np.linalg.norm(b_vec))
        c_scale = max(1.0, float(np.max(np.abs(rhs[:, col])))) if n_words else 1.0
        if b_norm == 0.0:
            iterations_list.append(0)
            rel_residuals.append(0.0)
            continue
        x_vec = np.zeros(n_ov, dtype=float)
        r_vec = b_vec.copy()
        z_vec = inv_diag * r_vec
        p_vec = z_vec.copy()
        rz = float(r_vec @ z_vec)
        converged = False
        it_done = 0
        for step in range(1, max_iterations + 1):
            it_done = step
            ap = matvec(p_vec)
            p_ap = float(p_vec @ ap)
            if not math.isfinite(p_ap) or p_ap <= 0.0:
                break
            alpha = rz / p_ap
            if not math.isfinite(alpha):
                break
            x_vec += alpha * p_vec
            if step % _REFRESH_INTERVAL == 0:
                r_vec = b_vec - matvec(x_vec)
            else:
                r_vec -= alpha * ap
            r_norm = float(np.linalg.norm(r_vec))
            max_r = float(np.max(np.abs(r_vec)))
            if r_norm <= tol * b_norm and max_r <= max(1e-12, tol * c_scale):
                # Recompute exact residual to rule out recursive floating-point drift.
                r_vec = b_vec - matvec(x_vec)
                r_norm = float(np.linalg.norm(r_vec))
                max_r = float(np.max(np.abs(r_vec)))
                if r_norm <= tol * b_norm and max_r <= max(1e-12, tol * c_scale):
                    converged = True
                    break
            z_vec = inv_diag * r_vec
            rz_new = float(r_vec @ z_vec)
            if not math.isfinite(rz_new) or rz == 0.0:
                break
            p_vec = z_vec + (rz_new / rz) * p_vec
            rz = rz_new
        r_final = b_vec - matvec(x_vec)
        rel_res = float(np.linalg.norm(r_final)) / b_norm
        max_final = float(np.max(np.abs(r_final)))
        if not converged and rel_res <= tol and max_final <= max(1e-12, tol * c_scale):
            converged = True
        lam[:, col] = x_vec
        iterations_list.append(it_done)
        rel_residuals.append(rel_res)
        all_converged = all_converged and converged

    z_sol = (k_inv_z0 + k_inv_t_t @ lam) if has_shared else np.zeros((0, 0), dtype=float)

    rows = []
    totals = np.zeros_like(rhs)
    for ii, qi, oi, v0, hu, part in zip(
        idx_arrays, q_oo_inv, ov_idx, v0_list, hu_list, partition_info, strict=True
    ):
        x_g = np.zeros((len(ii), n_targets), dtype=float)
        if part is not None:
            o_pos, f_pos, cf = part
            if qi is not None:
                xo = qi @ lam[oi, :]
                if v0 is not None:
                    xo = xo + v0
                if hu is not None:
                    xo = xo - hu @ z_sol
                x_g[o_pos, :] = xo
            if cf is not None:
                x_g[f_pos, :] = cf
        rows.append(x_g)
        if len(ii):
            totals[ii, :] += x_g

    residual_before = rhs - totals
    max_cons_before = float(np.max(np.abs(residual_before))) if n_words else 0.0

    # Exact weak-duality lower bound from the unconstrained Lagrangian minimizer x_raw(lam).
    raw_proxy = _proxy_value(rows, qs, js, pvar)
    dual_lower = raw_proxy + 2.0 * float(np.sum(lam * residual_before[ov_words, :]))

    # Repair tiny iterative conservation residuals onto each word's assigned reader.
    for w, (k, j) in enumerate(assigned_pos):
        rows[k][j, :] += residual_before[w, :]

    totals_after = np.zeros_like(rhs)
    for ii, x_g in zip(idx_arrays, rows, strict=True):
        if len(ii):
            totals_after[ii, :] += x_g
    max_cons_after = float(np.max(np.abs(rhs - totals_after))) if n_words else 0.0

    repaired_proxy = _proxy_value(rows, qs, js, pvar)
    if not math.isfinite(dual_lower) or dual_lower > repaired_proxy:
        # Tiny floating-point overshoot (e.g. ~1e-15) is clamped at the primal value.
        if math.isfinite(dual_lower) and dual_lower <= repaired_proxy + 1e-9 * max(1.0, repaired_proxy):
            dual_lower = repaired_proxy
        else:
            dual_lower = -math.inf
    rel_gap = (
        max(0.0, repaired_proxy - dual_lower) / max(1.0, abs(repaired_proxy))
        if math.isfinite(dual_lower)
        else math.inf
    )

    diag = SplitDiagnostics(
        solver="iterative",
        backend=backend_name,
        active_words=n_words,
        overlapping_words=n_ov,
        alternate_readers=alternate_readers,
        ridge=float(ridge),
        iterations=tuple(iterations_list),
        converged=all_converged,
        relative_residual=tuple(rel_residuals),
        max_conservation_error_before_repair=max_cons_before,
        max_conservation_error=max_cons_after,
        dual_lower_bound=dual_lower,
        relative_duality_gap=rel_gap,
    )

    if require_convergence and not all_converged:
        raise ArithmeticError(
            f"scalable split solver did not converge within {max_iterations} iterations "
            f"(relative residuals={rel_residuals}, max conservation err={max_cons_before:.3e})"
        )
    scale = max(1.0, float(np.max(np.abs(rhs)))) if n_words else 1.0
    if max_cons_after > 1e-9 * scale:
        raise ArithmeticError(
            f"scalable split conservation error {max_cons_after:.3e} exceeds tolerance"
        )
    return rows, diag
