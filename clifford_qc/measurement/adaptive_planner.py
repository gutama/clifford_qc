"""Adaptive calibration-aware endpoint planner, full-covariance GLS pilot, and decoupled basis design.

This module promotes the noise- and drift-aware measurement planning machinery into the
core ``clifford_qc.measurement`` package and unifies all four adaptive measurement levers:

1. **Correlated sensitivity Jacobians** (:func:`readout_block_jacobian`,
   :func:`readout_drift_jacobian`, :func:`electron_loss_jacobian`): first-order
   sensitivities of corrected Pauli expectations to correlated readout assignment blocks,
   post-calibration readout drift (independent per-site + common mode), and orbital
   electron loss (both Hartree--Fock and correlated multi-determinant states).
2. **Causal calibration/endpoint shot splitting & drift/loss-aware planning**
   (:func:`optimal_calibration_fraction`, :func:`plan_adaptive_endpoint`): jointly
   optimizes sector-constrained overlapping reader weights, Neyman setting counts, and
   pre-drift calibration budget ``N_cal`` under the combined calibrated objective
   ``V_shot + V_cal / N_cal + ||J_drift^T w||^2 + ||J_loss^T w||^2 + ||J_gate^T w||^2``.
3. **Full-covariance two-stage GLS subspace pilot** (:func:`direction_transition_targets`,
   :func:`titterington_optimal_shares`, :class:`SubspaceGLSPilot`): estimates all bank
   words jointly via sector-constrained generalized least squares without Hartree--Fock
   assumptions and allocates Stage-2 shots to minimize first-order subspace selection
   error ``sum_{j>1} |v_j^H (dH - E_1 dS) v_1|^2 / (E_j - E_1)``.
4. **Decoupled pilot vs. endpoint basis design** (:func:`design_decoupled_bases`):
   constructs distinct measurement basis sets ``G_pilot`` (targeting multi-objective
   transition functionals) and ``G_endpoint`` (targeting the calibrated ratio-influence
   observable ``O_eff``).

NumPy is the only required dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from .sector_optimization import (
    SectorQPState,
    cholesky_factor,
    cholesky_solve,
    solve_sector_qp,
    to_dense_matrix,
    word_bitmasks,
)
from .varsi import (
    CandidateSelectionResult,
    CovarianceProvider,
    RepackingResult,
    adhoc_repack,
    ratio_influence_coefficients,
    select_grouping_candidate,
)
from .weighted_planning import NoiseGatePolicy

DEFAULT_DRIFT_PRIOR = 0.10
DEFAULT_LOSS_PRIOR = 1e-3
DEFAULT_GAP_FLOOR = 0.05


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard transform, integer rounding, and ridge schedule
# ---------------------------------------------------------------------------


def walsh_transform(rows: np.ndarray) -> np.ndarray:
    """Fast Walsh--Hadamard transform along the last axis of a ``(G, 2**n)`` array."""
    x = np.array(rows, dtype=float, order="C", copy=True)
    if x.ndim == 1:
        n_bits = x.shape[0].bit_length() - 1
        if (1 << n_bits) != x.shape[0]:
            raise ValueError("walsh_transform length must be a power of two")
        for b in range(n_bits):
            view1 = x.reshape(-1, 2, 1 << b)
            left, right = view1[:, 0], view1[:, 1]
            left[:], right[:] = left + right, left - right
        return x
    if x.ndim != 2:
        raise ValueError("walsh_transform expects a 1D or 2D array")
    n_bits = x.shape[1].bit_length() - 1
    if (1 << n_bits) != x.shape[1]:
        raise ValueError("walsh_transform row width must be a power of two")
    for b in range(n_bits):
        view2 = x.reshape(len(x), -1, 2, 1 << b)
        left, right = view2[:, :, 0], view2[:, :, 1]
        left[:], right[:] = left + right, left - right
    return x


def adaptive_ridge(
    sizes: Sequence[int] | np.ndarray,
    counts: Sequence[float] | np.ndarray,
    *,
    floor: float = 0.025,
    ceiling: float = 0.35,
) -> np.ndarray:
    """Finite-sample covariance ridge ``clip(size / (4 * (N_g - 1)), floor, ceiling)``."""
    p = np.asarray(sizes, dtype=float)
    n = np.maximum(np.asarray(counts, dtype=float) - 1.0, 1.0)
    return np.clip(0.25 * p / n, floor, ceiling)


def proportional_integer_counts(
    weights: Sequence[float] | np.ndarray,
    total_shots: int,
    *,
    minimum: int = 2,
) -> np.ndarray:
    """Round continuous weights to exact integer counts summing to ``total_shots``."""
    w = np.asarray(weights, dtype=float)
    size = len(w)
    if size == 0:
        return np.zeros(0, dtype=np.int64)
    if total_shots < minimum * size:
        raise ValueError(
            f"total_shots={total_shots} cannot cover {size} settings at minimum={minimum}"
        )
    remaining = int(total_shots) - int(minimum) * size
    w_pos = np.maximum(w, 0.0)
    w_sum = float(w_pos.sum())
    if w_sum <= 0.0:
        q, r = divmod(remaining, size)
        extra = np.full(size, q, dtype=np.int64)
        extra[:r] += 1
        return minimum + extra
    raw = remaining * (w_pos / w_sum)
    extra = np.floor(raw).astype(np.int64)
    leftover = remaining - int(extra.sum())
    if leftover > 0:
        frac = raw - extra
        order = np.argsort(-frac, kind="stable")
        extra[order[:leftover]] += 1
    return minimum + extra


def _bit_table(k: int) -> np.ndarray:
    idx = np.arange(1 << k, dtype=np.int64)
    return ((idx[:, None] >> np.arange(k - 1, -1, -1, dtype=np.int64)) & 1).astype(np.int64)


# ---------------------------------------------------------------------------
# Sensitivity Jacobians: correlated readout, readout drift, and electron loss
# ---------------------------------------------------------------------------


def readout_block_jacobian(
    n: int,
    probs_before_readout: np.ndarray,
    blocks: Sequence[tuple[Sequence[int], np.ndarray]],
    masks_by_g: Sequence[np.ndarray],
    signs_by_g: Sequence[np.ndarray],
    gain_by_g: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], np.ndarray]:
    """First-order change of corrected word means with respect to fitted correlated readout blocks.

    Each entry of ``blocks`` is ``(sites, transition_matrix)`` where ``transition_matrix[o, i]``
    is ``P(observed=o | prepared=i)`` on ``sites``. Columns of the returned Jacobian correspond
    to independent unit-variance multinomial coordinates of each column of each block matrix;
    the second return value ``unit_var_scale`` gives their variance times ``N_cal`` (so scaling
    columns by ``sqrt(unit_var_scale / N_cal)`` produces the exact low-rank factor ``U_cal``).
    """
    moments = walsh_transform(probs_before_readout)
    n_g = len(masks_by_g)
    parts: list[list[np.ndarray]] = [[] for _ in range(n_g)]
    scales: list[np.ndarray] = []
    for sites, matrix in blocks:
        sites_list = [int(q) for q in sites]
        mat = np.asarray(matrix, dtype=float)
        size = len(mat)
        k = len(sites_list)
        if mat.shape != (1 << k, 1 << k):
            raise ValueError(f"block matrix shape {mat.shape} does not match {k} sites")
        bit = np.array([1 << (n - 1 - q) for q in sites_list], dtype=np.int64)
        x = _bit_table(k)
        spread = x @ bit
        sign = 1.0 - 2.0 * ((x @ x.T) % 2)
        score = sign @ np.linalg.inv(mat)
        noise = np.array([np.diag(np.sqrt(np.maximum(c, 0.0))) - np.outer(c, np.sqrt(np.maximum(c, 0.0))) for c in mat.T])
        effect = np.einsum("ao,ioz->aiz", score, noise)
        bit_wts = 1 << np.arange(k - 1, -1, -1, dtype=np.int64)
        site_mask_sum = int(bit.sum())
        for g in range(n_g):
            masks = np.asarray(masks_by_g[g], dtype=np.int64)
            inside = ((masks[:, None] & bit) != 0).astype(np.int64) @ bit_wts
            rest = masks & ~site_mask_sum
            joint = (moments[g][rest[:, None] | spread] @ sign) / float(size)
            val = -(joint[:, :, None] * effect[inside]).reshape(len(masks), -1)
            scale_g = np.asarray(signs_by_g[g], dtype=float)
            if gain_by_g is not None:
                scale_g = scale_g * np.asarray(gain_by_g[g], dtype=float).ravel()
            parts[g].append(val * scale_g[:, None])
        scales.append(np.full(size * size, float(size), dtype=float))
    jac_by_g = [
        np.hstack(p) if p else np.zeros((len(masks_by_g[g]), 0), dtype=float)
        for g, p in enumerate(parts)
    ]
    unit_scale = np.concatenate(scales) if scales else np.zeros(0, dtype=float)
    return jac_by_g, unit_scale


def readout_drift_jacobian(
    n: int,
    probs_before_readout: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    masks_by_g: Sequence[np.ndarray],
    signs_by_g: Sequence[np.ndarray],
    gain_by_g: Sequence[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """First-order shift of corrected word means per unit fractional readout-rate drift.

    Returns ``2n + 1`` columns per setting: ``n`` columns for ``P(1|0)`` fractional drift,
    ``n`` columns for ``P(0|1)`` fractional drift, and one common-mode column equal to
    their sum (matching Eq. (7) of ``paper_adaptive_measurement``).
    """
    moments = walsh_transform(probs_before_readout)
    a_arr = np.asarray(alpha, dtype=float)
    b_arr = np.asarray(beta, dtype=float)
    keep = 1.0 - a_arr - b_arr
    if np.any(keep <= 0.0):
        raise ValueError("assignment channel determinants 1 - alpha - beta must be positive")
    bit = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
    out: list[np.ndarray] = []
    for g, masks_raw in enumerate(masks_by_g):
        masks = np.asarray(masks_raw, dtype=np.int64)
        inside = (masks[:, None] & bit) != 0
        full = moments[g][masks][:, None]
        rest = moments[g][masks[:, None] ^ bit]
        up = np.where(inside, -(rest + full) * a_arr / keep, 0.0)
        down = np.where(inside, (rest - full) * b_arr / keep, 0.0)
        each = np.hstack([up, down])
        scale_g = np.asarray(signs_by_g[g], dtype=float)
        if gain_by_g is not None:
            scale_g = scale_g * np.asarray(gain_by_g[g], dtype=float).ravel()
        out.append(np.hstack([each, each.sum(axis=1, keepdims=True)]) * scale_g[:, None])
    return out


def electron_loss_jacobian(
    n: int,
    probs_before_readout: np.ndarray,
    words: Sequence[int] | np.ndarray,
    idx_by_g: Sequence[np.ndarray],
    masks_by_g: Sequence[np.ndarray],
    signs_by_g: Sequence[np.ndarray],
    gain_by_g: Sequence[np.ndarray] | None,
    *,
    basis: np.ndarray,
    populations: np.ndarray,
    separate: bool = True,
    loss_model: str = "local_decay",
) -> list[np.ndarray]:
    """First-order shift of corrected word means per unit orbital electron-loss rate.

    Works for both Hartree--Fock determinants (one-hot ``populations``) and arbitrary
    correlated multi-determinant states (fitted determinant weights ``populations`` over
    ``basis``). Supports two physical single-electron-loss models (identical on a single
    determinant):

    - ``loss_model="local_decay"``: independent orbital amplitude damping on orbital ``q``
      (``|1>_q -> |0>_q`` with rate ``eps_q``), giving
      ``d<W>/d(eps_q) = -2 * I(Z_q in W) * sum_{x: x_q=1} p(x) W(x)`` for pure-Z words.
      A word with X or Y letters responds by ``-<W> / 2`` where ``q`` carries X or Y and
      by ``0`` where ``q`` is outside its support. Where ``q`` carries Z, the exact
      response needs coherences that ``populations`` does not hold, so it is factorized
      as ``-2 * <W> * occ_q``.
    - ``loss_model="global_mixture"``: global state-mixture loss
      ``(1 - sum_q eps_q occ_q) rho + sum_q eps_q sum_{x_q=1} p(x) |x^e_q><x^e_q|``
      (matching ``benchmarks/correlated_combined.py``).

    When ``separate=True``, returns ``2n`` columns (``n`` endpoint loss columns followed by
    ``n`` calibration loss columns); when ``separate=False``, returns their sum.
    """
    if loss_model not in ("local_decay", "global_mixture"):
        raise ValueError("loss_model must be 'local_decay' or 'global_mixture'")
    moments = walsh_transform(probs_before_readout)
    w_arr = np.asarray(words, dtype=np.int64)
    basis_arr = np.asarray(basis, dtype=np.int64)
    pop = np.asarray(populations, dtype=float)
    if pop.shape != (len(basis_arr),):
        raise ValueError("populations length must match basis length")
    flip, phase_z, _ = word_bitmasks(w_arr, n)
    diag_mask = flip == 0
    z_ids = np.flatnonzero(diag_mask)
    parity = np.array([i.bit_count() & 1 for i in range(1 << n)], dtype=float)
    z_letters = (w_arr[:, None] >> (2 * np.arange(n, dtype=np.int64))) & 3

    occ_bits = ((basis_arr[:, None] >> (n - 1 - np.arange(n, dtype=np.int64))) & 1).astype(float)
    occ_q = pop @ occ_bits  # (n,)

    end_word_z = np.zeros((len(w_arr), n), dtype=float)
    if len(z_ids):
        w_on_basis = 1.0 - 2.0 * parity[basis_arr[:, None] & phase_z[z_ids][None, :]]
        z_has_q = (z_letters[z_ids] == 3).astype(float)
        weighted_occ = (occ_bits * pop[:, None]).T @ w_on_basis
        if loss_model == "local_decay":
            end_z = -2.0 * z_has_q.T * weighted_occ
        else:
            full_z_mean = pop @ w_on_basis
            end_z = weighted_occ * (1.0 - 2.0 * z_has_q.T) - occ_q[:, None] * full_z_mean[None, :]
        end_word_z[z_ids] = end_z.T

    # Endpoint response of X/Y-containing words, relative to their mean
    if loss_model == "local_decay":
        off_factor = np.where(
            (z_letters == 1) | (z_letters == 2), -0.5, np.where(z_letters == 3, -2.0 * occ_q, 0.0)
        )
    else:
        off_factor = np.broadcast_to(-occ_q, z_letters.shape)

    out: list[np.ndarray] = []
    for g, (idx_raw, masks_raw) in enumerate(zip(idx_by_g, masks_by_g, strict=True)):
        idx = np.asarray(idx_raw, dtype=np.int64)
        masks = np.asarray(masks_raw, dtype=np.int64)
        scale_g = np.asarray(signs_by_g[g], dtype=float)
        if gain_by_g is not None:
            scale_g = scale_g * np.asarray(gain_by_g[g], dtype=float).ravel()
        mean_est = moments[g][masks] * scale_g
        is_diag = diag_mask[idx]
        end_g = np.where(is_diag[:, None], end_word_z[idx], mean_est[:, None] * off_factor[idx])
        cal_cols = []
        for q in range(n):
            bit = 1 << (n - 1 - q)
            shift = np.where(masks & bit, moments[g][masks] - moments[g][masks ^ bit], 0.0)
            cal_cols.append(shift * scale_g)
        cal_g = np.column_stack(cal_cols) if cal_cols else np.zeros((len(masks), 0), dtype=float)
        out.append(np.hstack([end_g, cal_g]) if separate else (end_g + cal_g))
    return out


# ---------------------------------------------------------------------------
# Causal Calibration Split & Drift/Loss-Aware Endpoint Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationSplitDiagnostics:
    """Closed-form optimal calibration fraction and regret diagnostic."""

    unconstrained_fraction: float
    clipped_fraction: float
    calibration_shots: int
    endpoint_shots: int
    predicted_shot_variance: float
    predicted_calibration_variance: float
    predicted_fixed_penalty: float
    lock_regret: float


def optimal_calibration_fraction(
    cal_coeff: float,
    setting_sds: Sequence[float] | np.ndarray,
    pool_shots: int,
    min_calibration_shots: int,
    *,
    max_calibration_fraction: float = 0.5,
    locked_calibration_shots: int | None = None,
) -> CalibrationSplitDiagnostics:
    """Continuous optimal split ``x_* = sqrt(C) / (sqrt(C) + sum_g d_g)`` with lock regret.

    Implements Eqs. (3)--(4) of ``paper_adaptive_measurement/adaptive_measurement.tex``:
    minimizes ``C / N_cal + (sum_g d_g)^2 / (T - N_cal)`` over ``N_cal in [R_0, max_frac * T]``.
    """
    c_val = max(0.0, float(cal_coeff))
    sd_sum = float(np.sum(np.maximum(np.asarray(setting_sds, dtype=float), 0.0)))
    denom = math.sqrt(c_val) + sd_sum
    x_star = math.sqrt(c_val) / denom if denom > 0.0 else 0.0
    lo_frac = min(float(min_calibration_shots) / float(pool_shots), max_calibration_fraction)
    if locked_calibration_shots is not None:
        cal_shots = int(locked_calibration_shots)
        x_use = cal_shots / float(pool_shots)
    else:
        x_use = float(np.clip(x_star, lo_frac, max_calibration_fraction))
        cal_shots = int(round(x_use * pool_shots))
        cal_shots = max(int(min_calibration_shots), min(cal_shots, int(pool_shots * max_calibration_fraction)))
        x_use = cal_shots / float(pool_shots)
    end_shots = int(pool_shots) - cal_shots
    v_shot = (sd_sum * sd_sum) / max(float(end_shots), 1.0)
    v_cal = c_val / max(float(cal_shots), 1.0)
    # Lock regret L(x) - L(x_*) = (K^2 / T) * (x - x_*)^2 / (x * (1 - x))
    if 0.0 < x_use < 1.0 and denom > 0.0:
        regret = (denom * denom / float(pool_shots)) * ((x_use - x_star) ** 2) / (x_use * (1.0 - x_use))
    else:
        regret = 0.0
    return CalibrationSplitDiagnostics(
        unconstrained_fraction=x_star,
        clipped_fraction=x_use,
        calibration_shots=cal_shots,
        endpoint_shots=end_shots,
        predicted_shot_variance=v_shot,
        predicted_calibration_variance=v_cal,
        predicted_fixed_penalty=0.0,
        lock_regret=regret,
    )


@dataclass(frozen=True)
class AdaptiveEndpointPlan:
    """Output of the calibration-, drift-, loss-, and gate-aware endpoint planner."""

    weights_by_setting: tuple[np.ndarray, ...]
    counts: np.ndarray
    calibration_shots: int
    qp_state: SectorQPState
    split_diagnostics: CalibrationSplitDiagnostics
    objective_trace: tuple[float, ...]


def plan_adaptive_endpoint(
    cov_by_g: Sequence[np.ndarray],
    widths_by_g: Sequence[np.ndarray],
    ridge_by_g: Sequence[float] | np.ndarray,
    b_amb: Any,
    b_rhs: np.ndarray,
    pool_shots: int,
    min_calibration_shots: int,
    *,
    readout_jac_by_g: Sequence[np.ndarray] | None = None,
    readout_unit_scale: np.ndarray | None = None,
    fixed_jac_by_g: Sequence[np.ndarray] | None = None,
    fixed_calibration_shots: int | None = None,
    max_calibration_fraction: float = 0.5,
    min_shots_per_setting: int = 2,
    steps: int = 12,
    damping: float = 0.95,
    target_col: int = 0,
    q_b: np.ndarray | None = None,
    refit_at_integer_counts: bool = True,
) -> AdaptiveEndpointPlan:
    """Jointly optimize sector-constrained reader weights, endpoint counts, and ``N_cal``.

    Solves alternating updates of:
      1. Sector-constrained QP with ``U = [J_readout * sqrt(scale / N_cal), J_fixed]``,
         where ``J_fixed`` packs gate-probe, electron-loss, and readout-drift Jacobians
         (pre-scaled by their respective priors).
      2. Damped Neyman setting shares ``share <- damping * (sd / sum(sd)) + (1 - damping) * share``.
      3. Closed-form calibration budget ``N_cal`` (unless ``fixed_calibration_shots`` locks
         the Epoch-1 pre-drift calibration budget for strictly causal Epoch-2 planning).
    """
    n_g = len(cov_by_g)
    if n_g == 0:
        raise ValueError("at least one measurement setting is required")
    if pool_shots < min_calibration_shots + min_shots_per_setting * n_g:
        raise ValueError("pool_shots is too small for calibration floor and setting minimums")
    has_readout = readout_jac_by_g is not None and readout_unit_scale is not None and len(readout_unit_scale) > 0
    has_fixed = fixed_jac_by_g is not None and any(j.shape[1] > 0 for j in fixed_jac_by_g)
    min_locked = 1 if has_readout else 0
    if fixed_calibration_shots is not None and not (
        min_locked <= fixed_calibration_shots <= pool_shots - min_shots_per_setting * n_g
    ):
        raise ValueError(
            "fixed_calibration_shots must be positive when readout calibration is active "
            "and leave the setting minimums"
            if has_readout
            else "fixed_calibration_shots must be non-negative and leave the setting minimums"
        )
    scale_arr = np.asarray(readout_unit_scale, dtype=float) if has_readout else np.zeros(0, dtype=float)

    cal_shots_f = float(
        fixed_calibration_shots
        if fixed_calibration_shots is not None
        else min(max(float(min_calibration_shots), 0.1 * pool_shots), max_calibration_fraction * pool_shots)
    )
    shares = np.full(n_g, 1.0 / n_g, dtype=float)
    q_b_cached = q_b
    state: SectorQPState | None = None
    trace: list[float] = []

    def _assemble_jac(n_cal_val: float) -> list[np.ndarray] | None:
        if not has_readout and not has_fixed:
            return None
        out_j: list[np.ndarray] = []
        r_mult = np.sqrt(scale_arr / max(n_cal_val, 1.0)) if has_readout else None
        for g in range(n_g):
            parts: list[np.ndarray] = []
            if has_readout:
                assert readout_jac_by_g is not None and r_mult is not None
                parts.append(np.asarray(readout_jac_by_g[g], dtype=float) * r_mult[None, :])
            if has_fixed:
                assert fixed_jac_by_g is not None
                parts.append(np.asarray(fixed_jac_by_g[g], dtype=float))
            out_j.append(np.hstack(parts))
        return out_j

    for step in range(steps):
        end_budget = max(float(pool_shots) - cal_shots_f, float(min_shots_per_setting * n_g))
        cont_counts = np.maximum(shares * end_budget, float(min_shots_per_setting))
        jac_list = _assemble_jac(cal_shots_f)
        state = solve_sector_qp(
            cov_by_g,
            widths_by_g,
            ridge_by_g,
            cont_counts,
            jac_list,
            b_amb,
            b_rhs,
            cal_weight=1.0,
            q_b=q_b_cached,
        )
        q_b_cached = state.q_b
        trace.append(2.0 * float(state.obj_quad[target_col]))
        w_splits = state.weights_by_setting()
        sds = np.array(
            [
                math.sqrt(max(0.0, float(wg[:, target_col] @ cg @ wg[:, target_col])))
                for wg, cg in zip(w_splits, cov_by_g, strict=True)
            ],
            dtype=float,
        )
        if has_readout:
            assert readout_jac_by_g is not None
            j_ro = np.vstack([np.asarray(j, dtype=float) for j in readout_jac_by_g])
            slope_ro = state.w0[:, target_col] @ j_ro
            cal_coeff = float((slope_ro * slope_ro) @ scale_arr)
        else:
            cal_coeff = 0.0

        if step < steps - 1:
            sd_sum = float(sds.sum())
            if sd_sum > 0.0:
                shares = np.maximum(damping * (sds / sd_sum) + (1.0 - damping) * shares, 1e-9)
                shares /= shares.sum()
            if fixed_calibration_shots is None:
                diag_step = optimal_calibration_fraction(
                    cal_coeff,
                    sds,
                    pool_shots,
                    min_calibration_shots,
                    max_calibration_fraction=max_calibration_fraction,
                )
                cal_shots_f = float(diag_step.calibration_shots)

    assert state is not None
    w_splits = state.weights_by_setting()
    sds = np.array(
        [
            math.sqrt(max(0.0, float(wg[:, target_col] @ cg @ wg[:, target_col])))
            for wg, cg in zip(w_splits, cov_by_g, strict=True)
        ],
        dtype=float,
    )
    if has_readout:
        assert readout_jac_by_g is not None
        j_ro = np.vstack([np.asarray(j, dtype=float) for j in readout_jac_by_g])
        slope_ro = state.w0[:, target_col] @ j_ro
        cal_coeff = float((slope_ro * slope_ro) @ scale_arr)
    else:
        cal_coeff = 0.0

    if fixed_calibration_shots is not None:
        # Already-spent shots: never clamp a lock to the planning floor.
        final_cal = int(fixed_calibration_shots)
    else:
        final_cal = max(
            int(min_calibration_shots),
            min(int(round(cal_shots_f)), int(pool_shots) - min_shots_per_setting * n_g),
        )
    counts = proportional_integer_counts(shares, pool_shots - final_cal, minimum=min_shots_per_setting)

    if refit_at_integer_counts:
        state = solve_sector_qp(
            cov_by_g,
            widths_by_g,
            ridge_by_g,
            counts.astype(float),
            _assemble_jac(float(final_cal)),
            b_amb,
            b_rhs,
            cal_weight=1.0,
            q_b=q_b_cached,
        )
        w_splits = state.weights_by_setting()
        sds = np.array(
            [
                math.sqrt(max(0.0, float(wg[:, target_col] @ cg @ wg[:, target_col])))
                for wg, cg in zip(w_splits, cov_by_g, strict=True)
            ],
            dtype=float,
        )
        if has_readout:
            assert readout_jac_by_g is not None
            j_ro = np.vstack([np.asarray(j, dtype=float) for j in readout_jac_by_g])
            slope_ro = state.w0[:, target_col] @ j_ro
            cal_coeff = float((slope_ro * slope_ro) @ scale_arr)

    v_fixed = 0.0
    if has_fixed:
        assert fixed_jac_by_g is not None
        j_fx = np.vstack([np.asarray(j, dtype=float) for j in fixed_jac_by_g])
        v_fixed = float(np.sum((state.w0[:, target_col] @ j_fx) ** 2))

    split_diag = optimal_calibration_fraction(
        cal_coeff,
        sds,
        pool_shots,
        min_calibration_shots,
        max_calibration_fraction=max_calibration_fraction,
        locked_calibration_shots=final_cal,
    )
    split_diag = CalibrationSplitDiagnostics(
        unconstrained_fraction=split_diag.unconstrained_fraction,
        clipped_fraction=split_diag.clipped_fraction,
        calibration_shots=final_cal,
        endpoint_shots=int(counts.sum()),
        predicted_shot_variance=float(np.sum((sds * sds) / counts.astype(float))),
        predicted_calibration_variance=cal_coeff / max(float(final_cal), 1.0),
        predicted_fixed_penalty=v_fixed,
        lock_regret=split_diag.lock_regret,
    )
    return AdaptiveEndpointPlan(
        weights_by_setting=tuple(w_splits),
        counts=counts,
        calibration_shots=final_cal,
        qp_state=state,
        split_diagnostics=split_diag,
        objective_trace=tuple(trace),
    )


# ---------------------------------------------------------------------------
# Full-Covariance Two-Stage GLS Subspace Pilot (correlated-state general)
# ---------------------------------------------------------------------------


def _solve_generalized_hermitian(
    h_mat: np.ndarray,
    s_mat: np.ndarray,
    *,
    overlap_tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``H v = E S v`` in the retained positive-overlap subspace (NumPy-only)."""
    h_sym = 0.5 * (h_mat + h_mat.conj().T)
    s_sym = 0.5 * (s_mat + s_mat.conj().T)
    s_evals, s_evecs = np.linalg.eigh(s_sym)
    keep = s_evals > overlap_tol * max(1.0, float(s_evals[-1]))
    if not np.any(keep):
        raise ArithmeticError("overlap matrix S has no retained positive eigenvalues")
    u_ret = s_evecs[:, keep]
    inv_sqrt = 1.0 / np.sqrt(s_evals[keep])
    whitener = u_ret * inv_sqrt[None, :]
    h_white = whitener.conj().T @ h_sym @ whitener
    h_white = 0.5 * (h_white + h_white.conj().T)
    evals, y_vecs = np.linalg.eigh(h_white)
    evecs = whitener @ y_vecs
    return evals.real, evecs


def direction_transition_targets(
    h_mat: np.ndarray,
    s_mat: np.ndarray,
    entry_to_word: np.ndarray,
    *,
    gap_floor: float = DEFAULT_GAP_FLOOR,
    overlap_tol: float = 1e-10,
    layout: str = "hermitian",
) -> np.ndarray:
    """First-order direction-selection target rows ``L_p`` in Pauli-word coordinates.

    For ``S``-orthonormal generalized eigenvectors ``v_0, v_1, ...`` with eigenvalues
    ``E_0 <= E_1 <= ...``, each transition ``j > 0`` contributes real/imaginary rows of
    ``v_j^H (dH - E_0 dS) v_0 / sqrt(max(E_j - E_0, gap_floor))``, mapped to bank-word
    coordinates through ``entry_to_word`` (shape ``(2 * M^2, n_words)``, where the
    first half maps ``S`` and the second half maps ``H``).

    ``layout`` names the coordinate order of each half: ``"hermitian"`` is
    :func:`clifford_qc.subspace.pencil.hermitian_parameter_layout`, and ``"full_real"``
    is every entry of a real matrix in row-major order. Both have ``M^2`` coordinates,
    so the order cannot be inferred from the shape.
    """
    if layout not in ("hermitian", "full_real"):
        raise ValueError("layout must be 'hermitian' or 'full_real'")
    m = len(h_mat)
    if entry_to_word.shape[0] != 2 * m * m:
        raise ValueError(f"entry_to_word must have {2 * m * m} rows, got {entry_to_word.shape[0]}")
    if layout == "full_real" and (np.any(np.imag(h_mat)) or np.any(np.imag(s_mat))):
        raise ValueError("layout='full_real' requires real H and S")
    evals, evecs = _solve_generalized_hermitian(h_mat, s_mat, overlap_tol=overlap_tol)
    n_ret = len(evals)
    if n_ret < 2:
        return np.zeros((0, entry_to_word.shape[1]), dtype=float)
    e0 = float(evals[0])
    v0 = evecs[:, 0]
    rows: list[np.ndarray] = []

    def _pair_coords(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Real and imaginary linear coordinates of ``left^H M right`` for Hermitian ``M``."""
        mat = np.outer(left.conj(), right)
        if layout == "full_real":
            coords = mat.ravel()
        else:
            from ..subspace.pencil import hermitian_parameter_layout

            coords = np.array(
                [
                    mat[a, a]
                    if a == b
                    else (mat[a, b] + mat[b, a] if part == "real" else 1j * (mat[a, b] - mat[b, a]))
                    for a, b, part in hermitian_parameter_layout(m)
                ]
            )
        return np.real(coords), np.imag(coords)

    for j in range(1, n_ret):
        scale = 1.0 / math.sqrt(max(float(evals[j] - e0), float(gap_floor)))
        re_c, im_c = _pair_coords(evecs[:, j], v0)
        for vec in (re_c, im_c):
            if float(np.max(np.abs(vec))) <= 1e-12:
                continue
            full_coord = np.concatenate([-e0 * vec, vec])
            word_row = scale * (full_coord @ entry_to_word)
            if float(np.max(np.abs(word_row))) > 1e-12:
                rows.append(word_row)
    return np.vstack(rows) if rows else np.zeros((0, entry_to_word.shape[1]), dtype=float)


def titterington_optimal_shares(
    sector_a: np.ndarray,
    idx_by_g: Sequence[np.ndarray],
    prec_by_g: Sequence[np.ndarray],
    target_rows: np.ndarray,
    *,
    steps: int = 60,
    reg: float = 1e-12,
) -> np.ndarray:
    """Multiplicative-weight optimal shares minimizing ``Tr(L_p I(p)^{-1} L_p^T)``."""
    n_g = len(idx_by_g)
    if n_g == 0:
        return np.zeros(0, dtype=float)
    if len(target_rows) == 0:
        return np.full(n_g, 1.0 / n_g, dtype=float)
    a_mat = to_dense_matrix(sector_a)
    r_sec = a_mat.shape[0]
    a_blocks = [a_mat[:, idx] for idx in idx_by_g]
    info_blocks = [0.5 * ((ag @ prec) @ ag.T + ((ag @ prec) @ ag.T).T) for ag, prec in zip(a_blocks, prec_by_g, strict=True)]
    at = a_mat @ target_rows.T  # (r_sec, k_targets)
    eye_r = reg * np.eye(r_sec, dtype=float)
    share = np.full(n_g, 1.0 / n_g, dtype=float)
    for _ in range(steps):
        m_mat = eye_r.copy()
        for g in range(n_g):
            m_mat += float(share[g]) * info_blocks[g]
        sol = cholesky_solve(cholesky_factor(m_mat), at)
        dual = a_mat.T @ sol  # (n_w, k_targets)
        price = np.empty(n_g, dtype=float)
        for g, (idx, prec) in enumerate(zip(idx_by_g, prec_by_g, strict=True)):
            dg = dual[idx]
            price[g] = max(0.0, float(np.sum(dg * (prec @ dg))))
        share = np.maximum(share * np.sqrt(price), 1e-12)
        s_sum = float(share.sum())
        if s_sum <= 0.0:
            return np.full(n_g, 1.0 / n_g, dtype=float)
        share = np.maximum(share / s_sum, 1e-9)
        share /= share.sum()
    return share


@dataclass(frozen=True)
class PilotEstimate:
    """Pooled two-stage full-covariance GLS pilot output."""

    word_means: np.ndarray
    histograms: np.ndarray
    stage1_counts: np.ndarray
    stage2_counts: np.ndarray
    stage2_shares: np.ndarray
    used_fallback: bool
    direction: np.ndarray | None = None
    shift: float | None = None


class SubspaceGLSPilot:
    """Data-driven full-covariance sector-constrained GLS pilot for arbitrary states.

    Makes zero Hartree--Fock assumptions (retains full cross-flip-mask within-setting
    empirical covariances) and operates on *any* supplied pilot setting library
    ``(idx_by_g, masks_by_g, signs_by_g)``, allowing ``G_pilot`` to be optimized
    independently of the endpoint measurement bases ``G_endpoint``.
    """

    def __init__(
        self,
        n: int,
        sector_a: Any,
        idx_by_g: Sequence[np.ndarray],
        masks_by_g: Sequence[np.ndarray],
        signs_by_g: Sequence[np.ndarray],
        *,
        gain_by_g: Sequence[np.ndarray] | None = None,
        score_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        dual_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        steps: int = 60,
    ) -> None:
        self.n = int(n)
        self.sector_a = to_dense_matrix(sector_a)
        self.n_w = self.sector_a.shape[1]
        self.idx_by_g = [np.asarray(x, dtype=np.int64) for x in idx_by_g]
        self.masks_by_g = [np.asarray(x, dtype=np.int64) for x in masks_by_g]
        self.signs_by_g = [np.asarray(x, dtype=float) for x in signs_by_g]
        self.gain_by_g = (
            [np.ones(len(m), dtype=float) for m in self.masks_by_g]
            if gain_by_g is None
            else [np.asarray(x, dtype=float).ravel() for x in gain_by_g]
        )
        self.n_g = len(self.idx_by_g)
        self.sizes = np.array([len(m) for m in self.masks_by_g], dtype=np.int64)
        self.steps = int(steps)
        identity_tables = walsh_transform(np.eye(1 << self.n, dtype=float))
        self._tables_full = (
            identity_tables if score_transform is None else score_transform(identity_tables)
        )
        self._dual_transform = dual_transform

    def _empirical_group_stats(
        self,
        histograms: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        counts = histograms.sum(axis=1).astype(float)
        prob = histograms / np.maximum(counts[:, None], 1.0)
        pen = adaptive_ridge(self.sizes, counts)
        p_corr = prob if self._dual_transform is None else self._dual_transform(prob)
        z = walsh_transform(p_corr)
        means_list: list[np.ndarray] = []
        prec_list: list[np.ndarray] = []
        for g in range(self.n_g):
            masks = self.masks_by_g[g]
            scale = self.signs_by_g[g] * self.gain_by_g[g]
            y_g = z[g, masks] * scale
            table = self._tables_full[masks] * scale[:, None]
            centered = table - (table @ prob[g])[:, None]
            c_mat = (centered * prob[g]) @ centered.T * (counts[g] / max(counts[g] - 1.0, 1.0))
            widths = np.ptp(table, axis=1)
            q_mat = 0.5 * (c_mat + c_mat.T)
            q_mat.flat[:: len(masks) + 1] += float(pen[g]) * np.maximum(1.0, (widths / 2.0) ** 2)
            prec = cholesky_solve(cholesky_factor(q_mat), np.eye(len(masks), dtype=float))
            means_list.append(y_g)
            prec_list.append(prec)
        return means_list, prec_list

    def estimate_words(self, histograms: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Full-covariance constrained GLS estimate ``mu = A^T theta`` on the spin sector."""
        counts = histograms.sum(axis=1).astype(float)
        means_list, prec_list = self._empirical_group_stats(histograms)
        r = self.sector_a.shape[0]
        m_mat = 1e-12 * np.eye(r, dtype=float)
        rhs = np.zeros(r, dtype=float)
        for g, (idx, y_g, prec) in enumerate(zip(self.idx_by_g, means_list, prec_list, strict=True)):
            ag = self.sector_a[:, idx]
            m_mat += counts[g] * ((ag @ prec) @ ag.T)
            rhs += counts[g] * (ag @ (prec @ y_g))
        theta = cholesky_solve(cholesky_factor(m_mat), rhs)
        return self.sector_a.T @ theta, prec_list

    def run(
        self,
        probabilities: np.ndarray,
        total_shots: int,
        rng: np.random.Generator,
        *,
        target_builder: Callable[[np.ndarray], np.ndarray],
        direction_solver: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
    ) -> PilotEstimate:
        """Execute two-stage pilot: 50% uniform Stage 1, 50% Titterington-optimal Stage 2."""
        probs = np.asarray(probabilities, dtype=float)
        first = int(total_shots) // 2
        c1 = proportional_integer_counts(np.ones(self.n_g), first, minimum=2)
        h1 = np.array([rng.multinomial(int(cnt), p) for cnt, p in zip(c1, probs, strict=True)], dtype=np.int64)
        mu1, prec1 = self.estimate_words(h1)
        targets = target_builder(mu1)
        fallback = len(targets) == 0
        shares = (
            np.full(self.n_g, 1.0 / self.n_g, dtype=float)
            if fallback
            else titterington_optimal_shares(
                self.sector_a, self.idx_by_g, prec1, targets, steps=self.steps
            )
        )
        c2 = proportional_integer_counts(shares, int(total_shots) - first, minimum=2)
        h2 = np.array([rng.multinomial(int(cnt), p) for cnt, p in zip(c2, probs, strict=True)], dtype=np.int64)
        hist = h1 + h2
        mu, _ = self.estimate_words(hist)
        direction: np.ndarray | None = None
        shift: float | None = None
        if direction_solver is not None:
            direction, shift = direction_solver(mu)
        return PilotEstimate(
            word_means=mu,
            histograms=hist,
            stage1_counts=c1,
            stage2_counts=c2,
            stage2_shares=shares,
            used_fallback=fallback,
            direction=direction,
            shift=shift,
        )


# ---------------------------------------------------------------------------
# Decoupled Pilot vs. Endpoint Measurement Basis Design
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoupledBasisPlan:
    """Separate measurement basis sets optimized for pilot selection vs. endpoint estimation."""

    pilot_selection: CandidateSelectionResult
    endpoint_selection: CandidateSelectionResult
    pilot_repacking: RepackingResult | None
    endpoint_repacking: RepackingResult | None

    @property
    def pilot_groups(self) -> tuple[tuple[int, ...], ...]:
        return self.pilot_selection.winner.groups

    @property
    def endpoint_groups(self) -> tuple[tuple[int, ...], ...]:
        return self.endpoint_selection.winner.groups


def design_decoupled_bases(
    n: int,
    codes: Sequence[int],
    block_size: int,
    *,
    pilot_targets: Sequence[Any],
    endpoint_numerator: Any,
    endpoint_denominator: Any | None = None,
    r_estimate: float = 0.0,
    d_estimate: float = 1.0,
    planning_covariance: CovarianceProvider,
    validation_covariance: CovarianceProvider | None = None,
    pilot_target_weights: Sequence[float] | None = None,
    variants: Sequence[str] = ("si", "varsi_o", "varsi_r", "varsi_or"),
    max_sweeps: int = 20,
    apply_adhoc_repacking: bool = True,
    noise_gate: NoiseGatePolicy | None = None,
    gate_cost_weight: float = 0.0,
    max_active_words: int | None = None,
    ratio_source: str = "pilot",
) -> DecoupledBasisPlan:
    """Independently optimize ``G_pilot`` (for subspace selection) and ``G_endpoint`` (for ratio).

    - ``G_pilot`` minimizes the multi-objective variance of ``pilot_targets`` (e.g.,
      gap-weighted first-order transition functionals ``L_p`` from
      :func:`direction_transition_targets`).
    - ``G_endpoint`` minimizes the ratio-influence variance of
      ``O_eff = O_R / D - (R / D^2) O_D`` (or ``endpoint_numerator`` directly when
      ``endpoint_denominator is None``).
    - Both stages use multi-candidate portfolio selection on ``validation_covariance``
      and optionally apply Rowland ad-hoc repacking before downstream overlapping
      sector-constrained splitting.
    """
    pilot_sel = select_grouping_candidate(
        n,
        codes,
        block_size,
        pilot_targets,
        planning_covariance,
        validation_covariance,
        variants=variants,
        target_weights=pilot_target_weights,
        max_sweeps=max_sweeps,
        noise_gate=noise_gate,
        gate_cost_weight=gate_cost_weight,
        max_active_words=max_active_words,
    )
    if endpoint_denominator is not None:
        end_target: Any = ratio_influence_coefficients(
            endpoint_numerator,
            endpoint_denominator,
            r_estimate,
            d_estimate,
            source=ratio_source,
        )
    else:
        end_target = endpoint_numerator

    end_sel = select_grouping_candidate(
        n,
        codes,
        block_size,
        end_target,
        planning_covariance,
        validation_covariance,
        variants=variants,
        max_sweeps=max_sweeps,
        noise_gate=noise_gate,
        gate_cost_weight=gate_cost_weight,
        max_active_words=max_active_words,
    )

    val_cov = planning_covariance if validation_covariance is None else validation_covariance
    p_repack = (
        adhoc_repack(
            n,
            codes,
            block_size,
            pilot_sel.winner.groups,
            pilot_targets,
            val_cov,
            target_weights=pilot_target_weights,
            noise_gate=noise_gate,
        )
        if apply_adhoc_repacking
        else None
    )
    e_repack = (
        adhoc_repack(
            n,
            codes,
            block_size,
            end_sel.winner.groups,
            end_target,
            val_cov,
            noise_gate=noise_gate,
        )
        if apply_adhoc_repacking
        else None
    )
    return DecoupledBasisPlan(
        pilot_selection=pilot_sel,
        endpoint_selection=end_sel,
        pilot_repacking=p_repack,
        endpoint_repacking=e_repack,
    )


__all__ = [
    "DEFAULT_DRIFT_PRIOR",
    "DEFAULT_GAP_FLOOR",
    "DEFAULT_LOSS_PRIOR",
    "AdaptiveEndpointPlan",
    "CalibrationSplitDiagnostics",
    "DecoupledBasisPlan",
    "PilotEstimate",
    "SubspaceGLSPilot",
    "adaptive_ridge",
    "design_decoupled_bases",
    "direction_transition_targets",
    "electron_loss_jacobian",
    "optimal_calibration_fraction",
    "plan_adaptive_endpoint",
    "proportional_integer_counts",
    "readout_block_jacobian",
    "readout_drift_jacobian",
    "titterington_optimal_shares",
    "walsh_transform",
]
