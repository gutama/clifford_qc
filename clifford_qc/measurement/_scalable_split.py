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
from numbers import Integral, Real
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
    absolute_duality_gap: float


def validate_split_controls(ridge: float, tol: float, max_iterations: int) -> None:
    """Reject invalid solver options before any acquisition or backend dispatch."""
    for name, value in (("ridge", ridge), ("cg_tol", tol)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if (isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral)
            or max_iterations < 1):
        raise ValueError("cg_max_iterations must be a positive integer")


def duality_gaps(primal: float, dual: float) -> tuple[float, float, float]:
    """Return the numerical lower bound, absolute gap and primal-relative gap."""
    if (not math.isfinite(primal) or primal < 0 or not math.isfinite(dual)
            or dual > primal + 1e-9 * primal):
        raise ArithmeticError("invalid split duality bound")
    # A tiny roundoff overshoot cannot resolve a positive gap.
    bound = min(primal, dual)
    gap = primal - bound
    if primal == 0.0 and gap:
        raise ArithmeticError("nonzero split gap at zero primal objective")
    return bound, gap, gap / primal if primal else 0.0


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
    validate_split_controls(ridge, tol, max_iterations)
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
            absolute_duality_gap=0.0,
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
            if vec.ndim == 1:
                for (qi, oi), (a, b) in zip(active_blocks, slices, strict=True):
                    buf[a:b] = qi @ vec[oi]
                out = np.bincount(flat_oi, weights=buf, minlength=n_ov).astype(float, copy=False)
                if has_shared:
                    out -= t_mat @ (k_inv_t_t @ vec)
                return out
            ncols = vec.shape[1]
            out2 = np.zeros((n_ov, ncols), dtype=float)
            for (qi, oi) in active_blocks:
                out2[oi, :] += qi @ vec[oi, :]
            if has_shared:
                out2 -= t_mat @ (k_inv_t_t @ vec)
            return out2

    lam = np.zeros((n_ov, n_targets), dtype=float)
    iterations_list = [0] * n_targets
    rel_residuals = [0.0] * n_targets
    converged_flags = [False] * n_targets

    b_norms = np.linalg.norm(c_tilde, axis=0)
    c_scales = np.maximum(1.0, np.max(np.abs(rhs), axis=0)) if n_words else np.ones(n_targets)
    active_cols = [col for col in range(n_targets) if b_norms[col] > 0.0]
    for col in range(n_targets):
        if b_norms[col] == 0.0:
            converged_flags[col] = True

    if active_cols:
        act = np.array(active_cols, dtype=int)
        b_act = c_tilde[:, act]
        x_act = np.zeros_like(b_act)
        r_act = b_act.copy()
        z_act = inv_diag[:, None] * r_act
        p_act = z_act.copy()
        rz = np.sum(r_act * z_act, axis=0)
        still = np.ones(len(act), dtype=bool)

        for step in range(1, max_iterations + 1):
            live_pos = np.flatnonzero(still)
            if not len(live_pos):
                break
            p_live = p_act[:, live_pos]
            ap_live = matvec(p_live)
            p_ap = np.sum(p_live * ap_live, axis=0)
            valid = np.isfinite(p_ap) & (p_ap > 0.0)
            if not np.any(valid):
                break
            if not np.all(valid):
                still[live_pos[~valid]] = False
                live_pos = live_pos[valid]
                p_live = p_live[:, valid]
                ap_live = ap_live[:, valid]
                p_ap = p_ap[valid]

            alpha = rz[live_pos] / p_ap
            fin = np.isfinite(alpha)
            if not np.all(fin):
                still[live_pos[~fin]] = False
                live_pos = live_pos[fin]
                if not len(live_pos):
                    break
                p_live = p_live[:, fin]
                ap_live = ap_live[:, fin]
                alpha = alpha[fin]

            x_act[:, live_pos] += p_live * alpha[None, :]
            if step % _REFRESH_INTERVAL == 0:
                r_act[:, live_pos] = b_act[:, live_pos] - matvec(x_act[:, live_pos])
            else:
                r_act[:, live_pos] -= ap_live * alpha[None, :]

            for pos in live_pos:
                iterations_list[act[pos]] = step

            r_norms = np.linalg.norm(r_act[:, live_pos], axis=0)
            max_rs = np.max(np.abs(r_act[:, live_pos]), axis=0)
            tols_abs = np.maximum(1e-12, tol * c_scales[act[live_pos]])
            maybe = (r_norms <= tol * b_norms[act[live_pos]]) & (max_rs <= tols_abs)
            if np.any(maybe):
                chk_pos = live_pos[maybe]
                r_chk = b_act[:, chk_pos] - matvec(x_act[:, chk_pos])
                r_act[:, chk_pos] = r_chk
                r_chk_norms = np.linalg.norm(r_chk, axis=0)
                max_chk = np.max(np.abs(r_chk), axis=0)
                tols_chk = np.maximum(1e-12, tol * c_scales[act[chk_pos]])
                done = (r_chk_norms <= tol * b_norms[act[chk_pos]]) & (max_chk <= tols_chk)
                for pos, ok in zip(chk_pos, done, strict=True):
                    if ok:
                        still[pos] = False

            rem_pos = np.flatnonzero(still)
            if not len(rem_pos):
                break
            z_rem = inv_diag[:, None] * r_act[:, rem_pos]
            rz_new = np.sum(r_act[:, rem_pos] * z_rem, axis=0)
            good = np.isfinite(rz_new) & (rz[rem_pos] != 0.0)
            if not np.all(good):
                still[rem_pos[~good]] = False
                rem_pos = rem_pos[good]
                z_rem = z_rem[:, good]
                rz_new = rz_new[good]
            if len(rem_pos):
                beta = rz_new / rz[rem_pos]
                p_act[:, rem_pos] = z_rem + p_act[:, rem_pos] * beta[None, :]
                rz[rem_pos] = rz_new

        r_final = b_act - matvec(x_act)
        for idx_pos, col_idx in enumerate(act):
            c_id = int(col_idx)
            rel_res = float(np.linalg.norm(r_final[:, idx_pos])) / float(b_norms[c_id])
            max_final = float(np.max(np.abs(r_final[:, idx_pos])))
            converged_flags[c_id] = bool(
                rel_res <= tol and max_final <= max(1e-12, tol * c_scales[c_id])
            )
            lam[:, c_id] = x_act[:, idx_pos]
            rel_residuals[c_id] = rel_res

    all_converged = all(converged_flags)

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
    dual_lower, abs_gap, rel_gap = duality_gaps(repaired_proxy, dual_lower)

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
        absolute_duality_gap=abs_gap,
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
