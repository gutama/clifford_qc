r"""Exact operator-space generalization of the determinant tail bound.

For an A-CASE trial matrix of virtual operator-response states

.. math::

    B = [O_1 |\phi\rangle, \ldots, O_M |\phi\rangle], \qquad S = B^\dagger B,

and a normalized ground state :math:`|\psi_0\rangle` of a Hermitian Hamiltonian
:math:`H` with unique ground energy :math:`E_0 < E_1 \le \cdots \le E_{\max}`,
define the ground-state overlap vector :math:`g = B^\dagger |\psi_0\rangle` and
the residual ground-state weight outside the retained operator subspace

.. math::

    r_M = 1 - g^\dagger S^+ g = \|(I - P_M)|\psi_0\rangle\|_2^2 \in [0, 1],

where :math:`P_M = B S^+ B^\dagger` is the orthogonal projector onto
:math:`\operatorname{range}(B)`.  The lowest Ritz energy in the subspace then
satisfies the two-sided spectral bracket

.. math::

    \Delta r_M \le E_{\mathrm{Ritz}} - E_0 \le \Lambda r_M,

with spectral gap :math:`\Delta = E_1 - E_0 > 0` and spectral width
:math:`\Lambda = E_{\max} - E_0 \ge \Delta`.

When the columns of :math:`B` are orthonormal determinants (:math:`S = I`),
:math:`r_M = 1 - \sum_{i=1}^M |\langle D_i|\psi_0\rangle|^2` reduces identically
to the classical selected-CI determinant tail weight.  For general
non-orthogonal or rank-deficient operator subspaces, :math:`S^+` removes
redundancy and preserves exact basis invariance under invertible column
transformations :math:`B \mapsto B T`.

When :func:`~clifford_qc.subspace.linalg.solve_projected` truncates small
eigenvalues of the normalized overlap matrix :math:`\bar{S}`, the solved Ritz
energy lives on the *retained* subspace :math:`\mathcal{V}_M^{\mathrm{ret}}
\subseteq \operatorname{range}(B)` with truncated pseudoinverse
:math:`S_{\mathrm{ret}}^+`.  This module reports both the retained-subspace
residual weight :math:`r_M` (for which the bracket holds against the solved
``E_ritz``) and the full-span weight :math:`r_M^{\mathrm{full}}`, so their
difference :math:`r_M - r_M^{\mathrm{full}} \ge 0` isolates ground-state weight
lost specifically to overlap-conditioning truncation.

Because :math:`g` and :math:`(E_0, E_1, E_{\max})` require ground-state
information, every record emitted here is explicitly labelled as an exact
simulation oracle diagnostic rather than an implementable finite-shot bound.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..dense_reference import to_matrix
from ..multivector import MV
from .generator_core import as_generators
from .linalg import (
    DEFAULT_MAX_CONDITION,
    DEFAULT_NORM_FLOOR,
    DEFAULT_TAU_S,
    SubspaceResult,
    canonical_eigh,
    normalize_overlap,
    solve_projected,
)
from .reference import pure_statevector

OPERATOR_TAIL_BOUND_SCHEMA = "clifford_qc.operator_tail_bound.v1"
TAIL_BOUND_TRAJECTORY_SCHEMA = "clifford_qc.tail_bound_trajectory.v1"

_DEFAULT_GAP_TOL = 1e-12
_DEFAULT_BOUND_TOL = 1e-9
_DEFAULT_WEIGHT_TOL = 1e-9


def _finite_real(value: float, name: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _hermitian(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


@dataclass(frozen=True)
class SpectralReference:
    """Exact ground state and spectral endpoints ``(E_0, E_1, E_max)``.

    The theorem assumes a unique ground state (:math:`E_1 > E_0`) within the
    declared Hilbert space or :math:`H`-invariant symmetry sector.
    """

    ground_energy: float
    first_excited_energy: float
    max_energy: float
    ground_state: np.ndarray
    source: str

    def __post_init__(self) -> None:
        e0 = _finite_real(self.ground_energy, "ground_energy")
        e1 = _finite_real(self.first_excited_energy, "first_excited_energy")
        emax = _finite_real(self.max_energy, "max_energy")
        if e1 <= e0 + _DEFAULT_GAP_TOL:
            raise ValueError(
                "operator-space tail bound requires a unique ground state "
                f"(first_excited_energy={e1:.12g} must exceed ground_energy={e0:.12g})"
            )
        if emax < e1 - _DEFAULT_GAP_TOL:
            raise ValueError(
                f"max_energy ({emax:.12g}) cannot be below first_excited_energy ({e1:.12g})"
            )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must describe the exact spectral reference and its scope")
        psi0 = np.asarray(self.ground_state, dtype=complex).reshape(-1)
        if psi0.size == 0 or not np.all(np.isfinite(psi0)):
            raise ValueError("ground_state must be a nonempty finite 1-D vector")
        norm = float(np.linalg.norm(psi0))
        if abs(norm - 1.0) > 1e-8:
            raise ValueError(f"ground_state must have unit norm, got {norm:.6g}")
        psi0 = (psi0 / norm).copy()
        psi0.setflags(write=False)
        object.__setattr__(self, "ground_energy", e0)
        object.__setattr__(self, "first_excited_energy", e1)
        object.__setattr__(self, "max_energy", max(emax, e1))
        object.__setattr__(self, "ground_state", psi0)

    @property
    def spectral_gap(self) -> float:
        return self.first_excited_energy - self.ground_energy

    @property
    def spectral_width(self) -> float:
        return self.max_energy - self.ground_energy

    @property
    def dimension(self) -> int:
        return int(self.ground_state.size)

    @classmethod
    def from_matrix(
        cls,
        hamiltonian: np.ndarray,
        *,
        source: str = "exact_dense_diagonalization",
        gap_tol: float = _DEFAULT_GAP_TOL,
    ) -> "SpectralReference":
        """Diagonalize a Hermitian matrix and validate a unique ground state."""
        H = np.asarray(hamiltonian, dtype=complex)
        if H.ndim != 2 or H.shape[0] < 2 or H.shape[0] != H.shape[1]:
            raise ValueError("hamiltonian must be a square matrix of dimension >= 2")
        if not np.all(np.isfinite(H)):
            raise ValueError("hamiltonian must be finite")
        if not np.allclose(H, H.conj().T, atol=1e-10, rtol=0.0):
            raise ValueError("hamiltonian must be Hermitian")
        energies, vectors = canonical_eigh(_hermitian(H))
        e0 = float(energies[0])
        e1 = float(energies[1])
        emax = float(energies[-1])
        if e1 - e0 <= gap_tol:
            raise ValueError(
                f"ground state is degenerate within tolerance {gap_tol:g}: "
                f"E0={e0:.12g}, E1={e1:.12g}"
            )
        return cls(
            ground_energy=e0,
            first_excited_energy=e1,
            max_energy=emax,
            ground_state=vectors[:, 0],
            source=source,
        )

    @classmethod
    def from_sector(
        cls,
        backend,
        hamiltonian,
        *,
        target_spin: float | None = None,
        source: str | None = None,
        gap_tol: float = _DEFAULT_GAP_TOL,
    ) -> "SpectralReference":
        """Exact spectrum inside a ``SectorStatevectorBackend`` (optionally spin-projected).

        When ``target_spin`` is supplied, the spectrum is computed on the
        :math:`S^2 = S(S+1)` invariant subspace, while ``ground_state`` is
        embedded back into the full ``(N, S_z)`` sector coordinates so it pairs
        directly with sector trial matrices ``B``.
        """
        H_mat = backend.operator(hamiltonian).to_csr().toarray()
        H_mat = _hermitian(H_mat)
        if target_spin is None:
            label = source or f"exact_sector(N={backend.n_electrons},Sz={backend.sz})"
            return cls.from_matrix(H_mat, source=label, gap_tol=gap_tol)

        from .spin_packets import spin_squared_operator

        s_val = _finite_real(target_spin, "target_spin")
        if s_val < 0.0:
            raise ValueError("target_spin must be nonnegative")
        s2_target = s_val * (s_val + 1.0)
        s2_mat = _hermitian(backend.operator(spin_squared_operator(backend.n)).to_csr().toarray())
        s2_vals, s2_vecs = canonical_eigh(s2_mat)
        keep = np.abs(s2_vals - s2_target) < 1e-8
        if int(np.sum(keep)) < 2:
            raise ValueError(
                f"target spin S={s_val:g} subspace has dimension {int(np.sum(keep))} < 2"
            )
        Q = s2_vecs[:, keep]
        H_spin = _hermitian(Q.conj().T @ H_mat @ Q)
        leakage = float(np.linalg.norm(H_mat @ Q - Q @ H_spin))
        scale = max(1.0, float(np.linalg.norm(H_mat)))
        if leakage > 1e-8 * scale:
            raise ValueError("Hamiltonian does not preserve the requested S^2 eigenspace")
        energies, vecs = canonical_eigh(H_spin)
        e0, e1, emax = float(energies[0]), float(energies[1]), float(energies[-1])
        if e1 - e0 <= gap_tol:
            raise ValueError(
                f"spin-sector ground state is degenerate within {gap_tol:g}: "
                f"E0={e0:.12g}, E1={e1:.12g}"
            )
        psi0 = Q @ vecs[:, 0]
        label = source or f"exact_spin_sector(N={backend.n_electrons},Sz={backend.sz},S={s_val:g})"
        return cls(
            ground_energy=e0,
            first_excited_energy=e1,
            max_energy=emax,
            ground_state=psi0,
            source=label,
        )


@dataclass(frozen=True)
class OperatorTailBound:
    """Exact operator-space residual weight ``r_M`` and Ritz energy bracket."""

    basis_size: int
    numerical_rank: int
    retained_rank: int
    condition_number: float
    residual_weight: float
    raw_residual_weight: float
    captured_weight: float
    full_span_residual_weight: float
    truncation_weight_loss: float
    ritz_energy: float
    ground_energy: float
    first_excited_energy: float
    max_energy: float
    spectral_gap: float
    spectral_width: float
    energy_error: float
    lower_bound: float
    upper_bound: float
    bounds_satisfied: bool
    effective_excitation_energy: float | None
    lower_tightness_ratio: float | None
    upper_tightness_ratio: float | None
    ritz_ground_fidelity: float | None
    ritz_infidelity: float | None
    projected_ground_state_energy: float | None
    source: str
    overlap_threshold: float

    @property
    def r_m(self) -> float:
        """Alias for ``residual_weight`` matching the manuscript notation :math:`r_M`."""
        return self.residual_weight

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": OPERATOR_TAIL_BOUND_SCHEMA,
            "evidence_tier": "exact_numerical_simulation",
            "requires_ground_state_oracle": True,
            "source": self.source,
            "basis_size": int(self.basis_size),
            "numerical_rank": int(self.numerical_rank),
            "retained_rank": int(self.retained_rank),
            "condition_number": float(self.condition_number),
            "overlap_threshold": float(self.overlap_threshold),
            "residual_weight": float(self.residual_weight),
            "raw_residual_weight": float(self.raw_residual_weight),
            "captured_weight": float(self.captured_weight),
            "full_span_residual_weight": float(self.full_span_residual_weight),
            "truncation_weight_loss": float(self.truncation_weight_loss),
            "ritz_energy": float(self.ritz_energy),
            "ground_energy": float(self.ground_energy),
            "first_excited_energy": float(self.first_excited_energy),
            "max_energy": float(self.max_energy),
            "spectral_gap": float(self.spectral_gap),
            "spectral_width": float(self.spectral_width),
            "energy_error": float(self.energy_error),
            "lower_bound": float(self.lower_bound),
            "upper_bound": float(self.upper_bound),
            "bounds_satisfied": bool(self.bounds_satisfied),
            "effective_excitation_energy": (
                None if self.effective_excitation_energy is None
                else float(self.effective_excitation_energy)
            ),
            "lower_tightness_ratio": (
                None if self.lower_tightness_ratio is None
                else float(self.lower_tightness_ratio)
            ),
            "upper_tightness_ratio": (
                None if self.upper_tightness_ratio is None
                else float(self.upper_tightness_ratio)
            ),
            "ritz_ground_fidelity": (
                None if self.ritz_ground_fidelity is None
                else float(self.ritz_ground_fidelity)
            ),
            "ritz_infidelity": (
                None if self.ritz_infidelity is None
                else float(self.ritz_infidelity)
            ),
            "projected_ground_state_energy": (
                None if self.projected_ground_state_energy is None
                else float(self.projected_ground_state_energy)
            ),
        }


@dataclass(frozen=True)
class TailBoundTrajectory:
    """Step-by-step operator-space tail bounds across nested subspace prefixes."""

    steps: tuple[OperatorTailBound, ...]
    source: str

    @property
    def all_bounds_satisfied(self) -> bool:
        return all(step.bounds_satisfied for step in self.steps)

    @property
    def residual_weights(self) -> tuple[float, ...]:
        return tuple(step.residual_weight for step in self.steps)

    @property
    def energy_errors(self) -> tuple[float, ...]:
        return tuple(step.energy_error for step in self.steps)

    @property
    def fidelities(self) -> tuple[float | None, ...]:
        return tuple(step.ritz_ground_fidelity for step in self.steps)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": TAIL_BOUND_TRAJECTORY_SCHEMA,
            "evidence_tier": "exact_numerical_simulation",
            "requires_ground_state_oracle": True,
            "source": self.source,
            "all_bounds_satisfied": bool(self.all_bounds_satisfied),
            "steps": [step.as_dict() for step in self.steps],
        }


def _full_span_projector_weight(
    S: np.ndarray,
    g: np.ndarray,
    *,
    norm_floor: float = DEFAULT_NORM_FLOOR,
) -> tuple[float, int]:
    """Compute ``g^dagger S^+ g`` and numerical rank over the full span of ``S``."""
    frame = normalize_overlap(S, norm_floor=norm_floor)
    overlap_values, overlap_vectors = canonical_eigh(frame.matrix)
    largest = float(overlap_values[-1])
    if largest <= 0.0:
        raise ValueError("overlap matrix has no positive eigenvalue")
    num_keep = overlap_values > 1e-14 * largest
    numerical_rank = int(num_keep.sum())
    g_live = g[frame.indices] / frame.scaling[frame.indices]
    X_num = overlap_vectors[:, num_keep] / np.sqrt(overlap_values[num_keep])
    z_num = X_num.conj().T @ g_live
    captured_num = float(np.vdot(z_num, z_num).real)
    return captured_num, numerical_rank


def _retained_basis_matrix(
    S: np.ndarray,
    *,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
) -> tuple[np.ndarray, int, int, float, float]:
    """Construct the S-orthonormal retained basis matrix in generator coordinates."""
    frame = normalize_overlap(S, norm_floor=norm_floor)
    overlap_values, overlap_vectors = canonical_eigh(frame.matrix)
    largest = float(overlap_values[-1])
    if largest <= 0.0:
        raise ValueError("overlap matrix has no positive eigenvalue")
    cutoff = max(float(tau_s), float(rel_tau) * largest, largest / float(max_condition))
    keep = overlap_values > cutoff
    if not keep.any():
        raise ValueError(
            f"overlap threshold {cutoff:g} retained no direction; "
            f"largest overlap eigenvalue is {largest:g}"
        )
    kept_values = overlap_values[keep]
    condition = float(np.max(kept_values) / np.min(kept_values))
    retained_rank = int(keep.sum())
    numerical_rank = int((overlap_values > 1e-14 * largest).sum())
    C = np.zeros((S.shape[0], retained_rank), dtype=complex)
    X_ret = overlap_vectors[:, keep] / np.sqrt(kept_values)
    C[frame.indices, :] = X_ret / frame.scaling[frame.indices, None]
    return C, numerical_rank, retained_rank, condition, cutoff


def _retained_projector_weight(
    S: np.ndarray,
    g: np.ndarray,
    *,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
) -> tuple[float, float, int, int, float, float]:
    """Compute ``g^dagger S_ret^+ g`` and ``g^dagger S^+ g`` in normalized metric.

    Matches :func:`~clifford_qc.subspace.linalg.solve_projected`'s exact live-row
    normalization and cutoff logic so the retained subspace projector coincides
    with the solved Ritz subspace.
    """
    C_ret, numerical_rank, retained_rank, condition, cutoff = _retained_basis_matrix(
        S,
        tau_s=tau_s,
        rel_tau=rel_tau,
        max_condition=max_condition,
        norm_floor=norm_floor,
    )
    z_ret = C_ret.conj().T @ g
    captured_ret = float(np.vdot(z_ret, z_ret).real)
    captured_num, _ = _full_span_projector_weight(S, g, norm_floor=norm_floor)
    return captured_ret, captured_num, numerical_rank, retained_rank, condition, cutoff


def _finalize_tail_bound(
    *,
    basis_size: int,
    numerical_rank: int,
    retained_rank: int,
    condition_number: float,
    overlap_threshold: float,
    captured_ret: float,
    captured_full: float,
    ritz_energy: float,
    ground_energy: float,
    first_excited_energy: float,
    max_energy: float,
    ritz_ground_fidelity: float | None,
    projected_ground_state_energy: float | None,
    source: str,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> OperatorTailBound:
    gap = first_excited_energy - ground_energy
    width = max_energy - ground_energy
    if gap <= _DEFAULT_GAP_TOL:
        raise ValueError("spectral gap must be strictly positive (unique ground state required)")
    if width < gap - _DEFAULT_GAP_TOL:
        raise ValueError("spectral width cannot be smaller than spectral gap")

    if captured_ret < -_DEFAULT_WEIGHT_TOL or captured_ret > 1.0 + _DEFAULT_WEIGHT_TOL:
        raise ValueError(
            f"captured weight g^dagger S^+ g = {captured_ret:.6g} lies outside [0, 1]; "
            "check that S = B^dagger B, g = B^dagger |psi_0>, and ||psi_0|| = 1"
        )
    if captured_full < -_DEFAULT_WEIGHT_TOL or captured_full > 1.0 + _DEFAULT_WEIGHT_TOL:
        raise ValueError(
            f"full-span captured weight {captured_full:.6g} lies outside [0, 1]"
        )

    raw_r_m = 1.0 - captured_ret
    r_m = min(1.0, max(0.0, raw_r_m))
    captured_clipped = min(1.0, max(0.0, captured_ret))
    r_full = min(1.0, max(0.0, 1.0 - captured_full))
    trunc_loss = max(0.0, r_m - r_full)

    energy_error = ritz_energy - ground_energy
    scale = max(1.0, abs(ground_energy), abs(ritz_energy), width)
    tol = max(bound_tol, 1e-11 * scale)
    if energy_error < -tol:
        raise ValueError(
            f"Ritz energy {ritz_energy:.12g} falls below ground_energy {ground_energy:.12g} "
            f"by {-energy_error:.3e}; reference spectrum is inconsistent with (S, H)"
        )

    lower = gap * r_m
    upper = width * r_m
    bounds_ok = (energy_error >= lower - tol) and (energy_error <= upper + tol)

    eff_exc = (energy_error / r_m) if r_m > 1e-12 else None
    lower_ratio = (lower / energy_error) if energy_error > 1e-12 else None
    upper_ratio = (energy_error / upper) if upper > 1e-12 else None

    fidelity = None
    infidelity = None
    if ritz_ground_fidelity is not None:
        fid = _finite_real(ritz_ground_fidelity, "ritz_ground_fidelity")
        if fid < -_DEFAULT_WEIGHT_TOL or fid > 1.0 + _DEFAULT_WEIGHT_TOL:
            raise ValueError(f"ritz_ground_fidelity={fid:.6g} lies outside [0, 1]")
        fidelity = min(1.0, max(0.0, fid))
        infidelity = 1.0 - fidelity

    return OperatorTailBound(
        basis_size=int(basis_size),
        numerical_rank=int(numerical_rank),
        retained_rank=int(retained_rank),
        condition_number=float(condition_number),
        residual_weight=float(r_m),
        raw_residual_weight=float(raw_r_m),
        captured_weight=float(captured_clipped),
        full_span_residual_weight=float(r_full),
        truncation_weight_loss=float(trunc_loss),
        ritz_energy=float(ritz_energy),
        ground_energy=float(ground_energy),
        first_excited_energy=float(first_excited_energy),
        max_energy=float(max_energy),
        spectral_gap=float(gap),
        spectral_width=float(width),
        energy_error=float(energy_error),
        lower_bound=float(lower),
        upper_bound=float(upper),
        bounds_satisfied=bool(bounds_ok),
        effective_excitation_energy=eff_exc,
        lower_tightness_ratio=lower_ratio,
        upper_tightness_ratio=upper_ratio,
        ritz_ground_fidelity=fidelity,
        ritz_infidelity=infidelity,
        projected_ground_state_energy=projected_ground_state_energy,
        source=source,
        overlap_threshold=float(overlap_threshold),
    )


def operator_tail_bound_from_gram(
    overlap: np.ndarray,
    projected_hamiltonian: np.ndarray,
    ground_overlaps: np.ndarray,
    *,
    ground_energy: float,
    first_excited_energy: float,
    max_energy: float,
    source: str = "gram_matrix_exact_oracle",
    tau_s: float | None = None,
    rel_tau: float | None = None,
    max_condition: float | None = None,
    norm_floor: float | None = None,
    ritz_result: SubspaceResult | None = None,
    projected_ground_state_energy: float | None = None,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> OperatorTailBound:
    """Evaluate :math:`r_M = 1 - g^\\dagger S^+ g` and the two-sided Ritz bracket.

    Works directly from the projected matrices ``(S, H_M)`` and the ground-state
    overlap vector ``g = B^\\dagger |\\psi_0\\rangle`` without needing to hold
    full state vectors in memory.

    When ``ritz_result`` is supplied, the retained-subspace projector is derived
    directly from ``ritz_result.coefficients`` (which form an ``S``-orthonormal
    basis of the exact solved subspace whenever ``overlap_ridge == 0``), so the
    projector always matches the solved Ritz energy even under custom cutoffs or
    ``overlap_noise_floor``.  If explicit truncation keywords are also supplied
    alongside ``ritz_result``, they are checked for subspace compatibility and
    incompatible settings raise ``ValueError``.
    """
    S = np.asarray(overlap, dtype=complex)
    Hm = np.asarray(projected_hamiltonian, dtype=complex)
    g = np.asarray(ground_overlaps, dtype=complex).reshape(-1)
    if S.ndim != 2 or S.shape[0] == 0 or S.shape[0] != S.shape[1]:
        raise ValueError("overlap must be a nonempty square matrix")
    m = S.shape[0]
    if Hm.shape != (m, m):
        raise ValueError("projected_hamiltonian must match overlap shape")
    if g.shape != (m,):
        raise ValueError(f"ground_overlaps must have length {m}, got {g.shape[0]}")
    if not (np.all(np.isfinite(S)) and np.all(np.isfinite(Hm)) and np.all(np.isfinite(g))):
        raise ValueError("overlap, projected_hamiltonian, and ground_overlaps must be finite")

    e0 = _finite_real(ground_energy, "ground_energy")
    e1 = _finite_real(first_excited_energy, "first_excited_energy")
    emax = _finite_real(max_energy, "max_energy")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a nonempty string")

    explicit_truncation = any(
        val is not None for val in (tau_s, rel_tau, max_condition, norm_floor)
    )
    eff_tau_s = DEFAULT_TAU_S if tau_s is None else float(tau_s)
    eff_rel_tau = 0.0 if rel_tau is None else float(rel_tau)
    eff_max_condition = DEFAULT_MAX_CONDITION if max_condition is None else float(max_condition)
    eff_norm_floor = DEFAULT_NORM_FLOOR if norm_floor is None else float(norm_floor)

    if ritz_result is not None:
        ridge_max = float(ritz_result.resources.get("overlap_ridge", 0.0) or 0.0)
        ridge_vec = ritz_result.resources.get("overlap_ridge_per_mode")
        if ridge_max != 0.0 or (ridge_vec is not None and any(float(v) != 0.0 for v in ridge_vec)):
            raise ValueError(
                "operator tail bound refuses nonzero overlap_ridge because the ridged "
                "pencil modifies the subspace metric"
            )
        solved = ritz_result
        C = np.asarray(solved.coefficients, dtype=complex)
        ret_rank = int(solved.effective_rank)
        if C.ndim != 2 or C.shape != (m, ret_rank) or ret_rank < 1 or ret_rank > m:
            raise ValueError(
                f"supplied ritz_result coefficients must have shape ({m}, {ret_rank}), got {C.shape}"
            )
        if len(solved.energies) != ret_rank or not np.all(np.isfinite(C)):
            raise ValueError("supplied ritz_result has invalid energies or non-finite coefficients")

        cond = float(solved.condition_number)
        cond_scale = max(1.0, cond if math.isfinite(cond) else 1.0)
        gram_err = float(np.linalg.norm(C.conj().T @ S @ C - np.eye(ret_rank), ord=np.inf))
        gram_tol = max(1e-8, 1e-10 * cond_scale)
        if gram_err > gram_tol:
            raise ValueError(
                "supplied ritz_result coefficients are not S-orthonormal for the given overlap "
                f"matrix (||C^H S C - I||_inf = {gram_err:.3e} > {gram_tol:.3e})"
            )

        h_c = C.conj().T @ Hm @ C
        e_vec = np.asarray(solved.energies, dtype=complex)
        h_scale = max(
            1.0,
            float(np.linalg.norm(Hm, ord=np.inf)),
            float(np.max(np.abs(e_vec))),
        )
        h_err = float(np.linalg.norm(h_c - np.diag(e_vec), ord=np.inf))
        h_tol = max(1e-7, 1e-9 * h_scale * cond_scale)
        if h_err > h_tol:
            raise ValueError(
                "supplied ritz_result disagrees with projected_hamiltonian "
                f"(||C^H H_M C - diag(E)||_inf = {h_err:.3e} > {h_tol:.3e})"
            )

        if explicit_truncation:
            C_cut, _, cut_rank, _, _ = _retained_basis_matrix(
                S,
                tau_s=eff_tau_s,
                rel_tau=eff_rel_tau,
                max_condition=eff_max_condition,
                norm_floor=eff_norm_floor,
            )
            subspace_tol = max(1e-7, 1e-9 * cond_scale)
            if cut_rank != ret_rank:
                raise ValueError(
                    f"explicit truncation settings retain rank {cut_rank}, which disagrees "
                    f"with supplied ritz_result effective_rank={ret_rank}"
                )
            U = C.conj().T @ S @ C_cut
            proj_err = float(np.linalg.norm(U @ U.conj().T - np.eye(ret_rank), ord=np.inf))
            if proj_err > subspace_tol:
                raise ValueError(
                    "explicit truncation settings define a different retained subspace than "
                    f"supplied ritz_result (||U U^H - I||_inf = {proj_err:.3e})"
                )

        # Since B C is orthonormal (C^H S C = I_r), P_ret = B C C^H B^H and
        # ||P_ret |psi_0>||_2^2 = ||C^H g||_2^2 exactly.
        z_ret = C.conj().T @ g
        captured_ret = float(np.vdot(z_ret, z_ret).real)
        cutoff = float(solved.resources.get("overlap_threshold", 0.0))

        # Ensure full-span norm floor includes every row active in supplied ritz_result.
        full_nf = eff_norm_floor
        if norm_floor is None:
            active_rows = np.linalg.norm(C, axis=1) > 0.0
            if np.any(active_rows):
                diag_norms = np.sqrt(np.clip(np.real(np.diag(S))[active_rows], 0.0, None))
                min_active = float(np.min(diag_norms))
                if min_active <= full_nf:
                    full_nf = 0.5 * min_active
        captured_num, num_rank = _full_span_projector_weight(S, g, norm_floor=full_nf)
    else:
        solved = solve_projected(
            S,
            Hm,
            tau_s=eff_tau_s,
            rel_tau=eff_rel_tau,
            max_condition=eff_max_condition,
            norm_floor=eff_norm_floor,
        )
        captured_ret, captured_num, num_rank, ret_rank, cond, cutoff = _retained_projector_weight(
            S,
            g,
            tau_s=eff_tau_s,
            rel_tau=eff_rel_tau,
            max_condition=eff_max_condition,
            norm_floor=eff_norm_floor,
        )

    c0 = solved.ritz_vector(0)
    norm_sq = float(np.real(c0.conj() @ S @ c0))
    if norm_sq <= 0.0:
        raise ValueError("solved ground Ritz vector has non-positive S-norm")
    overlap_ritz = complex(np.vdot(g, c0))
    ritz_fidelity = float((abs(overlap_ritz) ** 2) / norm_sq)

    return _finalize_tail_bound(
        basis_size=m,
        numerical_rank=num_rank,
        retained_rank=ret_rank,
        condition_number=cond,
        overlap_threshold=cutoff,
        captured_ret=captured_ret,
        captured_full=captured_num,
        ritz_energy=float(solved.ground_energy),
        ground_energy=e0,
        first_excited_energy=e1,
        max_energy=emax,
        ritz_ground_fidelity=ritz_fidelity,
        projected_ground_state_energy=projected_ground_state_energy,
        source=source,
        bound_tol=bound_tol,
    )


def operator_tail_bound(
    trial_matrix: np.ndarray,
    hamiltonian: np.ndarray,
    *,
    spectrum: SpectralReference | None = None,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
    rcond: float = 1e-12,
    source: str | None = None,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> OperatorTailBound:
    """Evaluate the exact operator-space tail bound from ``B`` and ``H``.

    Computes ``S = B^\\dagger B``, ``H_M = B^\\dagger H B``, and
    ``g = B^\\dagger |\\psi_0\\rangle``.  The full-span residual weight
    ``full_span_residual_weight`` is evaluated via a thin SVD of ``B`` (which
    avoids squaring the condition number), while the retained-subspace residual
    weight ``residual_weight`` uses the exact truncated normalized overlap
    eigenspace of :func:`~clifford_qc.subspace.linalg.solve_projected`.
    """
    B = np.asarray(trial_matrix, dtype=complex)
    H = np.asarray(hamiltonian, dtype=complex)
    if B.ndim != 2 or B.shape[0] == 0 or B.shape[1] == 0:
        raise ValueError("trial_matrix must be a nonempty 2-D matrix (dim, M)")
    if H.ndim != 2 or H.shape != (B.shape[0], B.shape[0]):
        raise ValueError(
            f"hamiltonian shape {H.shape} does not match trial_matrix dimension {B.shape[0]}"
        )
    if not (np.all(np.isfinite(B)) and np.all(np.isfinite(H))):
        raise ValueError("trial_matrix and hamiltonian must be finite")

    ref = (
        SpectralReference.from_matrix(H, source=source or "exact_dense_diagonalization")
        if spectrum is None
        else spectrum
    )
    if ref.dimension != B.shape[0]:
        raise ValueError(
            f"spectrum dimension {ref.dimension} does not match trial_matrix rows {B.shape[0]}"
        )
    H_herm = _hermitian(H)
    S = _hermitian(B.conj().T @ B)
    Hm = _hermitian(B.conj().T @ (H_herm @ B))

    # Full-span projector via thin SVD of B avoids squaring kappa(B).
    U, singular_values, _ = np.linalg.svd(B, full_matrices=False)
    sigma_max = float(singular_values[0]) if singular_values.size else 0.0
    if sigma_max <= norm_floor:
        raise ValueError("trial_matrix has no column above norm_floor")
    svd_keep = singular_values > float(rcond) * sigma_max
    U_span = U[:, svd_keep]
    proj_coords = U_span.conj().T @ ref.ground_state
    captured_svd = float(np.vdot(proj_coords, proj_coords).real)

    # Retained subspace solve + exact projected ground-state energy <u|H|u>.
    solved = solve_projected(
        S,
        Hm,
        tau_s=tau_s,
        rel_tau=rel_tau,
        max_condition=max_condition,
        norm_floor=norm_floor,
    )
    frame = normalize_overlap(S, norm_floor=norm_floor)
    overlap_values, overlap_vectors = canonical_eigh(frame.matrix)
    largest = float(overlap_values[-1])
    cutoff = max(float(tau_s), float(rel_tau) * largest, largest / float(max_condition))
    keep = overlap_values > cutoff
    kept_values = overlap_values[keep]
    X_ret = overlap_vectors[:, keep] / np.sqrt(kept_values)
    # Q_ret has orthonormal columns spanning the exact retained subspace.
    B_live = B[:, frame.indices] / frame.scaling[None, frame.indices]
    Q_ret = B_live @ X_ret
    ret_coords = Q_ret.conj().T @ ref.ground_state
    captured_ret = float(np.vdot(ret_coords, ret_coords).real)

    projected_gs_energy: float | None = None
    if captured_ret > 1e-14:
        u_proj = Q_ret @ ret_coords
        u_proj = u_proj / np.linalg.norm(u_proj)
        projected_gs_energy = float(np.real(np.vdot(u_proj, H_herm @ u_proj)))

    psi_ritz = B @ solved.ritz_vector(0)
    ritz_norm = float(np.linalg.norm(psi_ritz))
    if ritz_norm <= 0.0:
        raise ValueError("reconstructed Ritz state has zero norm")
    psi_ritz = psi_ritz / ritz_norm
    ritz_fidelity = float(abs(np.vdot(ref.ground_state, psi_ritz)) ** 2)

    return _finalize_tail_bound(
        basis_size=B.shape[1],
        numerical_rank=int(svd_keep.sum()),
        retained_rank=int(keep.sum()),
        condition_number=float(np.max(kept_values) / np.min(kept_values)),
        overlap_threshold=float(cutoff),
        captured_ret=captured_ret,
        captured_full=captured_svd,
        ritz_energy=float(solved.ground_energy),
        ground_energy=ref.ground_energy,
        first_excited_energy=ref.first_excited_energy,
        max_energy=ref.max_energy,
        ritz_ground_fidelity=ritz_fidelity,
        projected_ground_state_energy=projected_gs_energy,
        source=source or ref.source,
        bound_tol=bound_tol,
    )


def tail_bound_trajectory(
    trial_matrix: np.ndarray,
    hamiltonian: np.ndarray,
    *,
    spectrum: SpectralReference | None = None,
    prefix_sizes: Sequence[int] | None = None,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
    rcond: float = 1e-12,
    source: str | None = None,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> TailBoundTrajectory:
    """Evaluate :func:`operator_tail_bound` across nested column prefixes of ``B``."""
    B = np.asarray(trial_matrix, dtype=complex)
    H = np.asarray(hamiltonian, dtype=complex)
    if B.ndim != 2 or B.shape[1] == 0:
        raise ValueError("trial_matrix must be a nonempty 2-D matrix")
    m = B.shape[1]
    sizes = tuple(range(1, m + 1)) if prefix_sizes is None else tuple(int(k) for k in prefix_sizes)
    if not sizes or any(k < 1 or k > m for k in sizes):
        raise ValueError(f"prefix_sizes must lie in [1, {m}]")
    ref = (
        SpectralReference.from_matrix(H, source=source or "exact_dense_diagonalization")
        if spectrum is None
        else spectrum
    )
    records = tuple(
        operator_tail_bound(
            B[:, :k],
            H,
            spectrum=ref,
            tau_s=tau_s,
            rel_tau=rel_tau,
            max_condition=max_condition,
            norm_floor=norm_floor,
            rcond=rcond,
            source=source or ref.source,
            bound_tol=bound_tol,
        )
        for k in sizes
    )
    return TailBoundTrajectory(steps=records, source=source or ref.source)


def _reference_sector_state(reference, sector) -> np.ndarray:
    """Embed a ``DeterminantReference`` or ``MV`` reference into ``sector``."""
    if hasattr(reference, "bits"):
        psi = np.zeros(sector.dimension, dtype=complex)
        psi[sector.index_of(reference.bits)] = 1.0
        return psi
    if isinstance(reference, MV):
        full = pure_statevector(reference)
        psi = full[sector.basis]
        norm = float(np.linalg.norm(psi))
        if abs(norm - 1.0) > 1e-8:
            raise ValueError(
                f"reference state is not supported in the requested sector (sector norm={norm:.6g})"
            )
        return psi / norm
    raise TypeError(
        "sector tail bound requires a DeterminantReference or pure MV reference"
    )


def build_trial_matrix(
    reference,
    generators: Sequence,
    *,
    sector=None,
) -> np.ndarray:
    """Materialize ``B = [O_1|phi>, ..., O_M|phi>]`` in full or sector coordinates."""
    gens = as_generators(generators)
    if sector is None:
        if isinstance(reference, MV):
            psi = pure_statevector(reference)
        elif hasattr(reference, "bits"):
            n = int(reference.n)
            idx = int(reference.bits, 2)
            psi = np.zeros(1 << n, dtype=complex)
            psi[idx] = 1.0
        else:
            raise TypeError("reference must be a pure MV or DeterminantReference")
        return np.column_stack([to_matrix(g.mv) @ psi for g in gens])

    psi_sec = _reference_sector_state(reference, sector)
    columns = []
    for gen in gens:
        op = sector.operator(gen.mv, precompute=False, validate_sector=False)
        columns.append(op.matvec(psi_sec))
    return np.column_stack(columns)


def _check_trial_spin_invariance(B: np.ndarray, sector, target_spin: float) -> None:
    """Reject a spin-projected spectral bound if the trial basis leaks out of ``target_spin``."""
    from .spin_packets import spin_squared_operator

    s2_target = float(target_spin) * (float(target_spin) + 1.0)
    s2_mat = _hermitian(sector.operator(spin_squared_operator(sector.n)).to_csr().toarray())
    defect = float(np.linalg.norm(s2_mat @ B - s2_target * B))
    scale = max(1.0, float(np.linalg.norm(B)) * max(1.0, s2_target))
    if defect > 1e-7 * scale:
        raise ValueError(
            f"trial matrix leaks outside target spin S={target_spin:g} "
            f"(||(S^2 - S(S+1)) B||_F = {defect:.3e}); spin-projected tail bounds require "
            "a spin-conserving trial subspace"
        )


def bank_tail_bound(
    bank,
    indices: Sequence[int] | None = None,
    *,
    sector=None,
    target_spin: float | None = None,
    spectrum: SpectralReference | None = None,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
    rcond: float = 1e-12,
    verify_gram_agreement: bool = True,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> OperatorTailBound:
    """Exact operator-space tail bound for a ``MatrixElementBank`` subspace.

    Uses full dense matrices when ``sector is None`` (small ``n``) and
    ``SectorStatevectorBackend`` when ``sector`` is supplied (scaling cleanly to
    molecular active spaces).  Cross-checks ``B^\\dagger B`` and
    ``B^\\dagger H B`` against the bank's own ``(S, H)`` when
    ``verify_gram_agreement=True``.
    """
    order = bank.resolve(indices)
    gens = [bank.generator(i) for i in order]
    B = build_trial_matrix(bank.reference, gens, sector=sector)
    if sector is None:
        if target_spin is not None:
            raise ValueError("target_spin requires a SectorStatevectorBackend")
        H_mat = _hermitian(to_matrix(bank.hamiltonian))
        ref = (
            SpectralReference.from_matrix(H_mat, source=f"exact_dense(n={bank.n})")
            if spectrum is None
            else spectrum
        )
    else:
        H_mat = _hermitian(sector.operator(bank.hamiltonian).to_csr().toarray())
        if target_spin is not None:
            _check_trial_spin_invariance(B, sector, target_spin)
        ref = (
            SpectralReference.from_sector(
                sector, bank.hamiltonian, target_spin=target_spin
            )
            if spectrum is None
            else spectrum
        )

    if verify_gram_agreement:
        S_bank, H_bank = bank.matrices(order)
        S_dense = _hermitian(B.conj().T @ B)
        H_dense = _hermitian(B.conj().T @ (H_mat @ B))
        s_scale = max(1.0, float(np.linalg.norm(S_bank)))
        h_scale = max(1.0, float(np.linalg.norm(H_bank)))
        if float(np.linalg.norm(S_dense - S_bank)) > 1e-7 * s_scale:
            raise ValueError(
                "trial matrix Gram S = B^dagger B disagrees with MatrixElementBank.matrices(); "
                "check whether generators conserve the declared sector"
            )
        if float(np.linalg.norm(H_dense - H_bank)) > 1e-7 * h_scale:
            raise ValueError(
                "trial matrix B^dagger H B disagrees with MatrixElementBank.matrices(); "
                "check whether generators conserve the declared sector"
            )

    return operator_tail_bound(
        B,
        H_mat,
        spectrum=ref,
        tau_s=tau_s,
        rel_tau=rel_tau,
        max_condition=max_condition,
        norm_floor=norm_floor,
        rcond=rcond,
        source=ref.source,
        bound_tol=bound_tol,
    )


def adaptive_tail_bound_trajectory(
    adaptive_result,
    *,
    sector=None,
    target_spin: float | None = None,
    spectrum: SpectralReference | None = None,
    prefix_sizes: Sequence[int] | None = None,
    tau_s: float = DEFAULT_TAU_S,
    rel_tau: float = 0.0,
    max_condition: float = DEFAULT_MAX_CONDITION,
    norm_floor: float = DEFAULT_NORM_FLOOR,
    rcond: float = 1e-12,
    bound_tol: float = _DEFAULT_BOUND_TOL,
) -> TailBoundTrajectory:
    """Evaluate exact tail bounds along the retained growth path of ``run_acase``."""
    bank = adaptive_result.bank
    order = tuple(adaptive_result.indices)
    gens = [bank.generator(i) for i in order]
    B = build_trial_matrix(bank.reference, gens, sector=sector)
    if sector is None:
        if target_spin is not None:
            raise ValueError("target_spin requires a SectorStatevectorBackend")
        H_mat = _hermitian(to_matrix(bank.hamiltonian))
        ref = (
            SpectralReference.from_matrix(H_mat, source=f"exact_dense(n={bank.n})")
            if spectrum is None
            else spectrum
        )
    else:
        H_mat = _hermitian(sector.operator(bank.hamiltonian).to_csr().toarray())
        if target_spin is not None:
            _check_trial_spin_invariance(B, sector, target_spin)
        ref = (
            SpectralReference.from_sector(
                sector, bank.hamiltonian, target_spin=target_spin
            )
            if spectrum is None
            else spectrum
        )
    return tail_bound_trajectory(
        B,
        H_mat,
        spectrum=ref,
        prefix_sizes=prefix_sizes,
        tau_s=tau_s,
        rel_tau=rel_tau,
        max_condition=max_condition,
        norm_floor=norm_floor,
        rcond=rcond,
        source=ref.source,
        bound_tol=bound_tol,
    )


__all__ = [
    "OPERATOR_TAIL_BOUND_SCHEMA",
    "TAIL_BOUND_TRAJECTORY_SCHEMA",
    "OperatorTailBound",
    "SpectralReference",
    "TailBoundTrajectory",
    "adaptive_tail_bound_trajectory",
    "bank_tail_bound",
    "build_trial_matrix",
    "operator_tail_bound",
    "operator_tail_bound_from_gram",
    "tail_bound_trajectory",
]
