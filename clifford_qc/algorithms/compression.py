"""Variational circuit compression via adaptive Clifford operator propagation.

Compresses a deep target IR :class:`~clifford_qc.ir.Program` ``U`` (e.g. a
multi-layer Trotterized time evolution) into a shallower parameterized ansatz
``V(theta)`` by minimizing the Heisenberg operator-matching loss on a probe
basis ``B`` (local Paulis or Majorana blades):

    L(theta) = (1 / |B|) * sum_{B in probes} (1 - <V(theta)^dag B V(theta), U^dag B U>_HS)

Gradients are evaluated via exact reverse-mode backpropagation through the
truncated ``PauliSoA`` Heisenberg trajectory (O(1) propagations in parameter
count), with an optional coarse-to-fine adaptive schedule that tightens the
truncation policy across optimization stages.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..clifford import gamma
from ..ir import NamedClifford, Parameter, Program, Rotor
from ..pauli_kernel import label_to_code
from ..propagation import (
    ObservableLike,
    TruncationPolicy,
    _as_soa,
    _commute_and_product_multiword,
    _commute_and_product_single,
    _propagate_step,
    _rotor_trig,
    conjugate_named_clifford_soa,
    conjugate_rotor_soa,
    propagate_operator,
    truncate_soa,
)
from ..soa_kernel import (
    PauliSoA,
    _intersect_sorted,
    _multiword_sort_key,
    int_codes_to_array,
    soa_hs_product,
)


# ---------------------------------------------------------------------------
# Probe basis builders
# ---------------------------------------------------------------------------


def local_pauli_probes(
    n: int, *, letters: Sequence[str] = ("X", "Y", "Z")
) -> list[PauliSoA]:
    """Single-qubit Pauli probes ``{P_j}`` for spin/lattice unitary compression."""
    probes: list[PauliSoA] = []
    for j in range(n):
        for ch in letters:
            lbl = "I" * j + ch + "I" * (n - j - 1)
            code = label_to_code(lbl, n)
            probes.append(
                PauliSoA(n, int_codes_to_array(n, [code]), np.array([1.0 + 0j]))
            )
    return probes


def majorana_probes(n: int) -> list[PauliSoA]:
    """The ``2n`` grade-1 Jordan-Wigner Majorana probes ``gamma_0, ..., gamma_{2n-1}``."""
    return [PauliSoA.from_mv(gamma(n, i)) for i in range(2 * n)]


# ---------------------------------------------------------------------------
# Configuration and result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressionConfig:
    """Configuration for coarse-to-fine variational circuit compression."""

    schedule: tuple[TruncationPolicy, ...] = (
        TruncationPolicy(threshold=1e-2),
        TruncationPolicy(threshold=1e-3),
    )
    maxiter: int = 80
    ftol: float = 1e-12
    method: str = "L-BFGS-B"

    def __post_init__(self) -> None:
        if not self.schedule:
            raise ValueError("schedule must contain at least one TruncationPolicy")
        if self.maxiter < 1:
            raise ValueError("maxiter must be positive")


@dataclass(frozen=True)
class CompressionResult:
    """Outcome of variational circuit compression."""

    program: Program
    parameters: tuple[float, ...]
    loss: float
    initial_loss: float
    peak_terms: int
    evaluations: int
    wall_seconds: float
    stage_history: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Vectorized reverse-mode backpropagation through truncated PauliSoA propagation
# ---------------------------------------------------------------------------


def _mask_soa_to_support(cot: PauliSoA, support_codes: np.ndarray) -> PauliSoA:
    """Restrict ``cot`` to the sorted unique Pauli codes in ``support_codes``."""
    if cot.codes.shape[0] == 0 or support_codes.shape[0] == 0:
        empty_codes = (
            np.empty((0, cot.codes.shape[1]), dtype=np.uint64)
            if cot.is_multiword
            else np.empty(0, dtype=cot.codes.dtype)
        )
        return PauliSoA(
            cot.n, empty_codes, np.empty(0, dtype=np.complex128), tol=0.0, is_sorted_unique=True
        )
    if cot.is_multiword:
        kc = _multiword_sort_key(cot.codes)
        ks = _multiword_sort_key(support_codes)
    else:
        kc = cot.codes
        ks = support_codes
    idx = np.searchsorted(ks, kc)
    valid = idx < ks.size
    valid_pos = np.flatnonzero(valid)
    if valid_pos.size == 0:
        empty_codes = (
            np.empty((0, cot.codes.shape[1]), dtype=np.uint64)
            if cot.is_multiword
            else np.empty(0, dtype=cot.codes.dtype)
        )
        return PauliSoA(
            cot.n, empty_codes, np.empty(0, dtype=np.complex128), tol=0.0, is_sorted_unique=True
        )
    hit = ks[idx[valid_pos]] == kc[valid_pos]
    kept = valid_pos[hit]
    return PauliSoA(
        cot.n,
        np.ascontiguousarray(cot.codes[kept]),
        cot.coeffs[kept].copy(),
        tol=0.0,
        is_sorted_unique=True,
    )


def _rotor_grad_dot(
    prev_soa: PauliSoA,
    cot_soa: PauliSoA,
    q_code: int,
    theta: float,
) -> float:
    """Compute ``Re <cot, d/dtheta (R_Q(theta)^dag prev R_Q(theta))>_HS`` vectorized."""
    if prev_soa.codes.shape[0] == 0 or cot_soa.codes.shape[0] == 0:
        return 0.0
    if prev_soa.is_multiword:
        anti_mask, prod_codes, i_phase = _commute_and_product_multiword(
            prev_soa.n, prev_soa.codes, q_code
        )
    else:
        anti_mask, prod_codes, i_phase = _commute_and_product_single(
            prev_soa.n, prev_soa.codes, q_code
        )
    if not bool(np.any(anti_mask)):
        return 0.0

    c, s = _rotor_trig(theta)
    anti_codes = prev_soa.codes[anti_mask]
    anti_coeffs = prev_soa.coeffs[anti_mask]

    # Term 1: -sin(theta) * prev_anti (already sorted unique!)
    term1 = 0.0
    if s != 0.0:
        vc, vp = _intersect_sorted(cot_soa.codes, cot_soa.coeffs, anti_codes, anti_coeffs)
        if vc.size:
            term1 = float((-s) * np.vdot(vc, vp).real)

    # Term 2: cos(theta) * (i * Q * prev_anti)
    term2 = 0.0
    if c != 0.0:
        if prev_soa.is_multiword:
            order = np.argsort(_multiword_sort_key(prod_codes), kind="quicksort")
        else:
            order = np.argsort(prod_codes, kind="quicksort")
        sorted_prod = np.ascontiguousarray(prod_codes[order])
        sorted_w = (anti_coeffs * i_phase)[order]
        vc, vp = _intersect_sorted(cot_soa.codes, cot_soa.coeffs, sorted_prod, sorted_w)
        if vc.size:
            term2 = float(c * np.vdot(vc, vp).real)

    return term1 + term2


def compression_loss_and_grad(
    ansatz: Program,
    theta: Sequence[float] | np.ndarray,
    probes: Sequence[ObservableLike],
    targets: Sequence[ObservableLike],
    *,
    policy: TruncationPolicy | None = None,
) -> tuple[float, np.ndarray, int]:
    """Evaluate operator-matching loss and exact reverse-mode gradient.

    Returns ``(loss, grad, peak_terms)`` where ``grad`` has length
    ``len(ansatz.parameters)``. The derivative holds truncation decisions
    fixed. A Clifford step uses the full rotor tangent even when a coefficient
    vanishes. Hard cutoffs can make the loss nonsmooth at policy changes.
    """
    n_params = len(ansatz.parameters)
    th = np.asarray(theta, dtype=float)
    if th.shape != (n_params,):
        raise ValueError(f"expected {n_params} parameter values, got shape {th.shape}")
    if len(probes) != len(targets) or not probes:
        raise ValueError("probes and targets must be non-empty sequences of equal length")

    pol = policy if policy is not None else TruncationPolicy()
    param_index = {name: i for i, name in enumerate(ansatz.parameters.names)}
    bindings = ansatz.parameters.bind(th.tolist())
    ops = ansatz.ops
    L = len(ops)
    m = len(probes)

    total_loss = 0.0
    total_grad = np.zeros(n_params, dtype=float)
    peak_terms = 0

    for probe_in, target_in in zip(probes, targets):
        B_init = _as_soa(probe_in)
        B_target = _as_soa(target_in)

        # Forward pass (Heisenberg backward through ansatz.ops): record trajectory
        traj: list[PauliSoA] = [B_init]
        if B_init.n != ansatz.n or B_target.n != ansatz.n:
            raise ValueError("probe and target widths must match the ansatz")
        clifford_steps: list[bool] = []
        peak_terms = max(peak_terms, len(B_init.coeffs))
        for op in reversed(ops):
            cur, is_clifford, _, _ = _propagate_step(traj[-1], op, bindings, pol)
            traj.append(cur)
            clifford_steps.append(is_clifford)
            peak_terms = max(peak_terms, len(cur.coeffs))

        O_final = traj[-1]
        overlap = float(soa_hs_product(O_final, B_target).real)
        total_loss += (1.0 - overlap) / m

        # Reverse pass (forward through ansatz.ops): O(1) w.r.t. parameter count
        cot = PauliSoA(
            B_target.n,
            B_target.codes.copy(),
            (-1.0 / m) * B_target.coeffs,
            tol=0.0,
            is_sorted_unique=True,
        )
        for rev_pos in range(L - 1, -1, -1):
            step_idx = L - 1 - rev_pos
            op = ops[step_idx]
            post_soa = traj[rev_pos + 1]
            prev_soa = traj[rev_pos]

            if isinstance(op, NamedClifford):
                cot = conjugate_named_clifford_soa(cot, op, adjoint=False)
            else:
                # A zero primal coefficient can have a nonzero derivative.
                # Project only when the forward policy actually imposes a
                # projection. Structural masks act on the cotangent itself.
                if not clifford_steps[rev_pos] and not pol.is_exact:
                    if (pol.threshold > 0 or pol.tol > 0 or
                            (pol.max_terms is not None and len(post_soa.coeffs) >= pol.max_terms) or
                            (pol.l2_drop_budget is not None and pol.l2_drop_budget > 0)):
                        cot = _mask_soa_to_support(cot, post_soa.codes)
                    elif pol.max_weight is not None or pol.max_grade is not None:
                        cot, _, _ = truncate_soa(cot, TruncationPolicy(
                            max_weight=pol.max_weight, max_grade=pol.max_grade))
                if isinstance(op.angle, Parameter):
                    p_idx = param_index[op.angle.name]
                    ang = float(th[p_idx])
                    total_grad[p_idx] += _rotor_grad_dot(prev_soa, cot, op.word.code, ang)
                else:
                    ang = float(op.angle)
                # Transpose of R_Q(ang)^dag (.) R_Q(ang) is R_Q(-ang)^dag (.) R_Q(-ang)
                cot = conjugate_rotor_soa(cot, op.word.code, -ang, tol=0.0)

    return total_loss, total_grad, peak_terms


# ---------------------------------------------------------------------------
# High-level coarse-to-fine circuit compressor
# ---------------------------------------------------------------------------


def _bind_program(ansatz: Program, theta: Sequence[float] | np.ndarray) -> Program:
    bindings = ansatz.parameters.bind(list(theta))
    bound = Program(ansatz.n)
    for op in ansatz.ops:
        if isinstance(op, Rotor):
            bound.append(Rotor(op.word, op.resolved_angle(bindings)))
        else:
            bound.append(op)
    return bound


def compress_program(
    target: Program,
    ansatz: Program,
    probes: Sequence[ObservableLike] | None = None,
    *,
    target_values: Sequence[float] | Mapping[str, float] | None = None,
    x0: Sequence[float] | None = None,
    config: CompressionConfig | None = None,
) -> CompressionResult:
    """Compress ``target`` into ``ansatz`` using adaptive Heisenberg propagation.

    Runs each :class:`TruncationPolicy` stage in ``config.schedule``
    sequentially (coarse-to-fine warm start), propagating both ``target`` and
    ``ansatz`` under the stage's policy and optimizing via L-BFGS-B with exact
    reverse-mode gradients.
    """
    from ..capabilities import require

    require("sparse_linalg", feature="clifford_qc.algorithms.compression.compress_program")
    from scipy.optimize import minimize

    if target.n != ansatz.n:
        raise ValueError(f"target has {target.n} qubits, ansatz has {ansatz.n}")
    cfg = config if config is not None else CompressionConfig()
    probe_list = (
        [_as_soa(p) for p in probes] if probes is not None else local_pauli_probes(target.n)
    )
    n_params = len(ansatz.parameters)
    cur_x = (
        np.zeros(n_params, dtype=float)
        if x0 is None
        else np.asarray(x0, dtype=float).copy()
    )
    if cur_x.shape != (n_params,):
        raise ValueError(f"expected {n_params} initial parameters, got {cur_x.shape}")

    t_start = time.perf_counter()
    total_evals = 0
    overall_peak = 0
    initial_loss = math.nan
    final_loss = math.nan
    history: list[dict[str, Any]] = []

    for stage_idx, pol in enumerate(cfg.schedule):
        stage_t0 = time.perf_counter()
        target_soas: list[PauliSoA] = []
        target_peak = 0
        max_target_drop = 0.0
        for p in probe_list:
            t_soa, rep = propagate_operator(target, p, target_values, policy=pol)
            target_soas.append(t_soa)
            target_peak = max(target_peak, rep.peak_terms)
            max_target_drop = max(max_target_drop, rep.cum_hs_drop)

        stage_evals = 0
        stage_peak = target_peak

        def objective(th: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal stage_evals, stage_peak
            stage_evals += 1
            loss_val, grad_val, pk = compression_loss_and_grad(
                ansatz, th, probe_list, target_soas, policy=pol
            )
            if pk > stage_peak:
                stage_peak = pk
            return loss_val, grad_val

        init_val, _ = objective(cur_x)
        if stage_idx == 0:
            initial_loss = init_val

        res = minimize(
            objective,
            cur_x,
            method=cfg.method,
            jac=True,
            options={"maxiter": cfg.maxiter, "ftol": cfg.ftol},
        )
        cur_x = np.asarray(res.x, dtype=float)
        final_loss = float(res.fun)
        total_evals += stage_evals
        overall_peak = max(overall_peak, stage_peak)
        history.append({
            "stage": stage_idx,
            "threshold": pol.threshold,
            "max_weight": pol.max_weight,
            "max_grade": pol.max_grade,
            "max_terms": pol.max_terms,
            "l2_drop_budget": pol.l2_drop_budget,
            "initial_loss": float(init_val),
            "final_loss": final_loss,
            "target_max_hs_drop": float(max_target_drop),
            "peak_terms": int(stage_peak),
            "evaluations": int(stage_evals),
            "wall_seconds": time.perf_counter() - stage_t0,
        })

    wall = time.perf_counter() - t_start
    return CompressionResult(
        program=_bind_program(ansatz, cur_x),
        parameters=tuple(float(v) for v in cur_x),
        loss=final_loss,
        initial_loss=initial_loss,
        peak_terms=int(overall_peak),
        evaluations=int(total_evals),
        wall_seconds=wall,
        stage_history=tuple(history),
        metadata={
            "n_qubits": target.n,
            "n_probes": len(probe_list),
            "target_ops": len(target.ops),
            "ansatz_ops": len(ansatz.ops),
            "n_parameters": n_params,
            "stages": len(cfg.schedule),
        },
    )
