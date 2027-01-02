r"""Adaptive orbital selection preprocessing stage for A-CASE.

Before A-CASE selects excitation operators, a spatial orbital rotation
:math:`b_p^\dagger = \sum_i W_{pi} a_i^\dagger` (:math:`W W^T = I`) leaves the
exact spectrum of a restricted molecular Hamiltonian invariant while changing:

1. the Hamiltonian Pauli support and 1-norm :math:`\lambda_H`;
2. the compactness of the ground state around the reference determinant;
3. the unique Pauli word universe, measurement setting count, and shot variance
   of the A-CASE projected matrix-element bank.

This module implements an oracle-free preprocessing stage that:

1. generates **canonical**, **Foster--Boys localized** (split occupied/virtual
   by default so the Hartree--Fock determinant and spin purity are preserved,
   with optional full-space localization and geometry-free
   Edmiston--Ruedenberg fallback), and **natural orbital** (variational pilot-CI
   or MP2 1-RDM) candidates;
2. evaluates an inexpensive **variational pilot** in each candidate basis
   (either direct small-budget A-CASE or fast determinant-excitation screening
   followed by exact pilot ``MatrixElementBank`` assembly);
3. estimates **operator support and measurement requirements** (Hamiltonian and
   pilot bank unique Pauli words, Ritz-sensitivity weighted grouping via
   :func:`~clifford_qc.measurement.weighted_planning.plan_measurement`, and
   variance-optimal shot estimates);
4. selects the orbital representation minimizing a transparent, configurable
   **predicted total cost** combining measurement cost with variational pilot
   excess energy :math:`\delta E_{\mathrm{pilot}}^{(b)} = E_{\mathrm{pilot}}^{(b)}
   - \min_{b'} E_{\mathrm{pilot}}^{(b')}` and unselected Epstein--Nesbet
   remaining-correlation tail :math:`|\Delta E_{\mathrm{PT2,rem}}^{(b)}|`.

Because orbital rotations are iso-spectral, lower variational pilot energy
strictly implies smaller error above :math:`E_0` without requiring an exact
ground-state oracle.  The core integral transformation, Jacobi localization,
pilot-CI/MP2 natural orbitals, fast Jordan--Wigner mapping, pilot evaluation,
and selection logic are pure NumPy; PySCF is imported lazily only inside
:func:`molecular_orbital_candidates`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..capabilities import require
from ..fermion import c_op, cdag_op
from ..ir import PauliSum
from ..measurement.functionals import ritz_functional
from ..measurement.weighted_planning import evaluate_plan_variance, plan_measurement
from ..multivector import MV
from ..reference_states import DeterminantReference
from ..selection import TIE_ATOL, TIE_RTOL, canonical_argmax
from ..subspace.adaptive import ACASEConfig, AdaptiveResult, run_acase
from ..subspace.fermionic_generators import determinant_excitations, occupied_spin_orbitals
from ..subspace.generators import identity_generator
from ..subspace.linalg import DEFAULT_MAX_CONDITION, DEFAULT_TAU_S, canonical_eigh
from ..subspace.projection import MatrixElementBank
from .fcidump import FCIDump, _reference_occupations, _reference_program
from .metadata import MOLECULAR, model_metadata
from .orbital import OrbitalBasis, as_basis, givens_network
from .spin import Model

ORBITAL_SELECTION_SCHEMA = "clifford_qc.orbital_selection.v1"

_PILOT_MODES = ("auto", "acase", "fast_determinant")
_BOYS_MODES = ("split", "full")
_NATURAL_SOURCES = ("pilot_ci", "mp2", "cisd")


def _finite_real(value: float, name: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _canonicalize_columns(U: np.ndarray) -> np.ndarray:
    """Fix each column's sign deterministically (largest-magnitude entry positive)."""
    out = np.array(U, dtype=float, copy=True)
    for col in range(out.shape[1]):
        vec = out[:, col]
        pivot = canonical_argmax(
            range(vec.size), lambda idx: float(abs(vec[idx])), rtol=TIE_RTOL, atol=TIE_ATOL
        )
        if vec[pivot] < 0.0:
            out[:, col] = -vec
    return out


def _fock_matrix(data: FCIDump) -> np.ndarray:
    """Restricted Fock matrix in the spatial-orbital basis of ``data``."""
    n_alpha = (data.n_electrons + data.ms2) // 2
    n_beta = data.n_electrons - n_alpha
    fock = np.array(data.one_body, dtype=float, copy=True)
    # Closed-shell / restricted open-shell average Fock operator:
    # F_pq = h_pq + sum_{i<n_a} [(pq|ii) - 0.5*(pi|iq)] + sum_{i<n_b} [(pq|ii) - 0.5*(pi|iq)]
    for occ_count in (n_alpha, n_beta):
        if occ_count <= 0:
            continue
        coulomb = np.einsum("pqii->pq", data.two_body[:, :, :occ_count, :occ_count])
        exchange = np.einsum("piiq->pq", data.two_body[:, :occ_count, :occ_count, :])
        fock += coulomb - 0.5 * exchange
    return 0.5 * (fock + fock.T)


# ------------------------------------------------------- integral transforms
def rotate_fcidump(
    data: FCIDump,
    basis: OrbitalBasis | np.ndarray | str,
    *,
    name: str | None = None,
) -> FCIDump:
    """Rotate restricted spatial-orbital integrals by orthogonal ``W``.

    Follows :mod:`clifford_qc.models.orbital`'s row convention
    :math:`b_p^\\dagger = \\sum_i W_{pi} a_i^\\dagger`, giving
    :math:`h' = W h W^T` and
    :math:`(pq|rs)' = \\sum_{ijkl} W_{pi} W_{qj} W_{rk} W_{sl} (ij|kl)`.
    """
    orbital_basis = as_basis(basis, data.n_orbitals)
    W = orbital_basis.matrix
    h1 = W @ data.one_body @ W.T
    h1 = 0.5 * (h1 + h1.T)
    h2 = np.einsum("pi,qj,rk,sl,ijkl->pqrs", W, W, W, W, data.two_body, optimize=True)
    # Enforce exact eightfold symmetry against tiny floating-point asymmetry.
    h2 = 0.5 * (h2 + np.swapaxes(h2, 0, 1))
    h2 = 0.5 * (h2 + np.swapaxes(h2, 2, 3))
    h2 = 0.5 * (h2 + np.transpose(h2, (2, 3, 0, 1)))
    label = name or f"{data.source_path}:{orbital_basis.name}"
    digest = hashlib.sha256(
        data.source_sha256.encode("utf-8") + b":" + orbital_basis.name.encode("utf-8")
        + W.astype(np.float64).tobytes()
    ).hexdigest()
    return FCIDump(
        n_orbitals=data.n_orbitals,
        n_electrons=data.n_electrons,
        ms2=data.ms2,
        one_body=h1,
        two_body=h2,
        core_energy=float(data.core_energy),
        orbsym=(1,) * data.n_orbitals,
        isym=1,
        source_path=label,
        source_sha256=digest,
    )


def fast_model_from_fcidump(
    data: FCIDump,
    *,
    name: str | None = None,
    n_electrons: int | None = None,
    ms2: int | None = None,
    integral_tolerance: float = 1e-12,
    basis_name: str | None = None,
    basis_metadata: Mapping[str, Any] | None = None,
) -> Model:
    r"""Map restricted chemist integrals to a JW ``Model`` via exact factorization.

    Uses the exact non-commutative identity

    .. math::

        \frac{1}{2}\sum_{pqrs}(pq|rs)\sum_{\sigma,\tau}
        a^\dagger_{p\sigma} a^\dagger_{r\tau} a_{s\tau} a_{q\sigma}
        = \frac{1}{2}\sum_{\alpha} \lambda_\alpha \hat{L}_\alpha^2
          - \frac{1}{2}\sum_{p,s}\Bigl(\sum_q (pq|qs)\Bigr)\hat{E}_{ps},

    where :math:`\hat{S}_{pq} = \hat{E}_{pp}` (:math:`p=q`) or
    :math:`\hat{E}_{pq} + \hat{E}_{qp}` (:math:`p<q`), and
    :math:`V_{\mu\nu} = \sum_\alpha \lambda_\alpha u_{\mu\alpha} u_{\nu\alpha}`
    is the symmetric eigendecomposition of the pair-indexed chemist ERI matrix.
    This requires only :math:`O(N_{\mathrm{orb}}^2)` multivector squarings
    instead of :math:`O(N_{\mathrm{orb}}^4)` four-operator products while
    reproducing :func:`~clifford_qc.models.fcidump.model_from_fcidump` to
    floating-point precision.
    """
    if integral_tolerance < 0.0 or not math.isfinite(integral_tolerance):
        raise ValueError("integral_tolerance must be non-negative and finite")
    electrons = data.n_electrons if n_electrons is None else int(n_electrons)
    spin_twice = data.ms2 if ms2 is None else int(ms2)
    occupied = _reference_occupations(data.n_orbitals, electrons, spin_twice)
    n_orb = data.n_orbitals
    n_qubits = 2 * n_orb

    # Build spin-summed Hermitian 1-body operators S_{pq} for p <= q.
    cdag = [cdag_op(n_qubits, q) for q in range(n_qubits)]
    c = [c_op(n_qubits, q) for q in range(n_qubits)]

    pairs: list[tuple[int, int]] = []
    pair_ops: list[MV] = []
    for p in range(n_orb):
        for q in range(p, n_orb):
            pairs.append((p, q))
            if p == q:
                op = cdag[2 * p] * c[2 * p] + cdag[2 * p + 1] * c[2 * p + 1]
            else:
                e_pq = cdag[2 * p] * c[2 * q] + cdag[2 * p + 1] * c[2 * q + 1]
                op = e_pq + e_pq.dagger()
            pair_ops.append(op)

    n_pairs = len(pairs)
    # Effective 1-body matrix: h_eff[p, s] = h[p, s] - 0.5 * sum_q (pq|qs)
    h_eff = data.one_body - 0.5 * np.einsum("pqqs->ps", data.two_body)
    h_eff = 0.5 * (h_eff + h_eff.T)

    # Accumulate directly in dict[int, float] to avoid repeated MV construction.
    acc: dict[int, float] = {0: float(data.core_energy)}
    for idx, (p, q) in enumerate(pairs):
        coeff = float(h_eff[p, q])
        if abs(coeff) <= integral_tolerance:
            continue
        for code, val in pair_ops[idx].terms.items():
            acc[code] = acc.get(code, 0.0) + coeff * float(val.real)

    # Symmetric pair-indexed 2-electron matrix V_{mu, nu} = (p_mu q_mu | p_nu q_nu).
    V = np.zeros((n_pairs, n_pairs), dtype=float)
    for mu, (p, q) in enumerate(pairs):
        for nu in range(mu, n_pairs):
            r, s = pairs[nu]
            val_2e = float(data.two_body[p, q, r, s])
            V[mu, nu] = val_2e
            V[nu, mu] = val_2e

    eigvals, eigvecs = np.linalg.eigh(V)
    for alpha in range(n_pairs):
        lam = float(eigvals[alpha])
        if abs(lam) <= integral_tolerance:
            continue
        vec = eigvecs[:, alpha]
        l_terms: dict[int, complex] = {}
        for mu in range(n_pairs):
            w = float(vec[mu])
            if abs(w) <= 1e-15:
                continue
            for code, val in pair_ops[mu].terms.items():
                l_terms[code] = l_terms.get(code, 0j) + w * val
        L_op = MV(n_qubits, l_terms)
        if L_op.is_zero(1e-14):
            continue
        sq = L_op * L_op
        half_lam = 0.5 * lam
        for code, val in sq.terms.items():
            acc[code] = acc.get(code, 0.0) + half_lam * float(val.real)

    terms: dict[int, complex] = {}
    for code, coeff in acc.items():
        if abs(coeff) > integral_tolerance:
            terms[code] = complex(float(coeff))
    hamiltonian = PauliSum(n_qubits, terms)

    label = name or f"fcidump({data.source_path})"
    extra: dict[str, Any] = {}
    if basis_name is not None:
        extra["orbital_basis"] = basis_name
    if basis_metadata is not None:
        extra["orbital_basis_metadata"] = dict(basis_metadata)

    metadata = model_metadata(
        MOLECULAR,
        spin_orbitals=n_qubits,
        n_spatial_orbitals=n_orb,
        n_electrons=electrons,
        sz=0.5 * spin_twice,
        spin_convention="interleaved",
        source="fcidump",
        source_kind="fcidump",
        path=data.source_path,
        source_sha256=data.source_sha256,
        ms2=spin_twice,
        core_energy=data.core_energy,
        orbsym=list(data.orbsym),
        isym=data.isym,
        energy_unit="hartree",
        reference_occupied_spin_orbitals=list(sorted(occupied)),
        integral_tolerance=integral_tolerance,
        pauli_words=len(hamiltonian.terms),
        **extra,
    )
    return Model(
        name=label.strip(),
        n=n_qubits,
        hamiltonian=hamiltonian,
        reference=_reference_program(n_qubits, occupied),
        hva_layers=(),
        metadata=metadata,
    )


# ------------------------------------------------------- orbital candidates
def canonical_orbital_basis(data: FCIDump, *, name: str = "canonical") -> OrbitalBasis:
    """Canonical Fock eigenbasis of ``data`` (ascending orbital energies)."""
    fock = _fock_matrix(data)
    energies, vecs = canonical_eigh(fock)
    U = _canonicalize_columns(vecs.real)
    return OrbitalBasis(name, U.T, {"orbital_energies": [float(e) for e in energies]})


def _jacobi_boys_block(
    dipole_block: np.ndarray,
    *,
    fock_block: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Maximize ``sum_p ||r'_pp||^2`` by deterministic 2x2 Jacobi sweeps."""
    m = int(dipole_block.shape[1])
    if m <= 1:
        obj = float(np.sum(dipole_block[:, 0, 0] ** 2)) if m == 1 else 0.0
        return np.eye(m, dtype=float), obj

    R = np.array(dipole_block, dtype=float, copy=True)
    U = np.eye(m, dtype=float)
    for _ in range(int(max_iter)):
        max_angle = 0.0
        for p in range(m):
            for q in range(p + 1, m):
                d = R[:, p, p] - R[:, q, q]
                v = R[:, p, q]
                a_cos = float(np.dot(d, d) - 4.0 * np.dot(v, v))
                b_sin = float(4.0 * np.dot(d, v))
                if abs(a_cos) < 1e-15 and abs(b_sin) < 1e-15:
                    continue
                angle = 0.25 * math.atan2(b_sin, a_cos)
                if abs(angle) > tol:
                    if abs(angle) > max_angle:
                        max_angle = abs(angle)
                    c_val, s_val = math.cos(angle), math.sin(angle)
                    up, uq = U[:, p].copy(), U[:, q].copy()
                    U[:, p] = c_val * up + s_val * uq
                    U[:, q] = -s_val * up + c_val * uq
                    for axis in range(3):
                        rp, rq = R[axis, :, p].copy(), R[axis, :, q].copy()
                        R[axis, :, p] = c_val * rp + s_val * rq
                        R[axis, :, q] = -s_val * rp + c_val * rq
                        rp2, rq2 = R[axis, p, :].copy(), R[axis, q, :].copy()
                        R[axis, p, :] = c_val * rp2 + s_val * rq2
                        R[axis, q, :] = -s_val * rp2 + c_val * rq2
        if max_angle <= tol:
            break

    # Order orbitals deterministically by diagonal Fock energy (if available),
    # breaking ties by spatial centroid (z, y, x).
    centroids = np.array([R[:, p, p] for p in range(m)], dtype=float)
    if fock_block is not None:
        diag_fock = np.diag(U.T @ fock_block @ U)
    else:
        diag_fock = np.zeros(m, dtype=float)
    order = sorted(
        range(m),
        key=lambda p: (
            round(float(diag_fock[p]), 8),
            round(float(centroids[p, 2]), 8),
            round(float(centroids[p, 1]), 8),
            round(float(centroids[p, 0]), 8),
        ),
    )
    U = _canonicalize_columns(U[:, order])
    R_final = np.einsum("pi,xpq,qi->xi", U, dipole_block, U)
    return U, float(np.sum(R_final ** 2))


def foster_boys_basis(
    dipole_integrals: np.ndarray,
    *,
    occupied_count: int | None = None,
    mode: str = "split",
    fock_matrix: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 200,
    name: str | None = None,
) -> OrbitalBasis:
    """Foster--Boys localized orbital basis from MO dipole integrals ``(3, M, M)``.

    ``mode="split"`` localizes the occupied block ``[0, occupied_count)`` and
    virtual block ``[occupied_count, M)`` separately, preserving the closed-shell
    Hartree--Fock Slater determinant and spin purity.  ``mode="full"`` localizes
    all spatial orbitals jointly.
    """
    dip = np.asarray(dipole_integrals, dtype=float)
    if dip.ndim != 3 or dip.shape[0] != 3 or dip.shape[1] != dip.shape[2] or dip.shape[1] < 1:
        raise ValueError("dipole_integrals must have shape (3, n_orbitals, n_orbitals)")
    for axis in range(3):
        if np.abs(dip[axis] - dip[axis].T).max() > 1e-9:
            raise ValueError(f"dipole_integrals[{axis}] must be symmetric")
    n_orb = int(dip.shape[1])
    if mode not in _BOYS_MODES:
        raise ValueError(f"mode must be one of {_BOYS_MODES}, got {mode!r}")
    fock = None if fock_matrix is None else np.asarray(fock_matrix, dtype=float)
    if fock is not None and fock.shape != (n_orb, n_orb):
        raise ValueError("fock_matrix shape does not match dipole_integrals")

    initial_obj = float(np.sum(np.diagonal(dip, axis1=1, axis2=2) ** 2))
    if mode == "split":
        if occupied_count is None:
            raise ValueError("mode='split' requires occupied_count")
        n_occ = int(occupied_count)
        if not 0 <= n_occ <= n_orb:
            raise ValueError("occupied_count must lie in [0, n_orbitals]")
        U = np.eye(n_orb, dtype=float)
        obj = 0.0
        if n_occ > 0:
            f_occ = None if fock is None else fock[:n_occ, :n_occ]
            u_occ, o_occ = _jacobi_boys_block(
                dip[:, :n_occ, :n_occ], fock_block=f_occ, tol=tol, max_iter=max_iter
            )
            U[:n_occ, :n_occ] = u_occ
            obj += o_occ
        if n_occ < n_orb:
            f_virt = None if fock is None else fock[n_occ:, n_occ:]
            u_virt, o_virt = _jacobi_boys_block(
                dip[:, n_occ:, n_occ:], fock_block=f_virt, tol=tol, max_iter=max_iter
            )
            U[n_occ:, n_occ:] = u_virt
            obj += o_virt
        label = name or "boys"
    else:
        U, obj = _jacobi_boys_block(dip, fock_block=fock, tol=tol, max_iter=max_iter)
        label = name or "boys_full"

    return OrbitalBasis(
        label,
        U.T,
        {
            "localization": "foster_boys",
            "mode": mode,
            "occupied_count": occupied_count,
            "boys_objective_initial": initial_obj,
            "boys_objective_final": obj,
        },
    )


def _jacobi_er_block(
    eri_block: np.ndarray,
    *,
    fock_block: np.ndarray | None = None,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> tuple[np.ndarray, float]:
    """Maximize Edmiston--Ruedenberg self-repulsion ``sum_p (pp|pp)`` via 2x2 Jacobi."""
    m = int(eri_block.shape[0])
    if m <= 1:
        obj = float(eri_block[0, 0, 0, 0]) if m == 1 else 0.0
        return np.eye(m, dtype=float), obj

    G = np.array(eri_block, dtype=float, copy=True)
    U = np.eye(m, dtype=float)
    for _ in range(int(max_iter)):
        max_angle = 0.0
        for p in range(m):
            for q in range(p + 1, m):
                g_pppp = float(G[p, p, p, p])
                g_qqqq = float(G[q, q, q, q])
                g_ppqq = float(G[p, p, q, q])
                g_pqpq = float(G[p, q, p, q])
                g_pppq = float(G[p, p, p, q])
                g_qqpq = float(G[q, q, p, q])
                a_cos = 0.25 * (g_pppp + g_qqqq - 2.0 * g_ppqq) - g_pqpq
                b_sin = g_pppq - g_qqpq
                if abs(a_cos) < 1e-15 and abs(b_sin) < 1e-15:
                    continue
                angle = 0.25 * math.atan2(b_sin, a_cos)
                if abs(angle) > tol:
                    if abs(angle) > max_angle:
                        max_angle = abs(angle)
                    c_val, s_val = math.cos(angle), math.sin(angle)
                    up, uq = U[:, p].copy(), U[:, q].copy()
                    U[:, p] = c_val * up + s_val * uq
                    U[:, q] = -s_val * up + c_val * uq
                    # Transform G along each of its 4 axes on the (p, q) plane.
                    for axis in range(4):
                        sl_p: list[slice | int] = [slice(None)] * 4
                        sl_q: list[slice | int] = [slice(None)] * 4
                        sl_p[axis] = p
                        sl_q[axis] = q
                        gp = G[tuple(sl_p)].copy()
                        gq = G[tuple(sl_q)].copy()
                        G[tuple(sl_p)] = c_val * gp + s_val * gq
                        G[tuple(sl_q)] = -s_val * gp + c_val * gq
        if max_angle <= tol:
            break

    if fock_block is not None:
        diag_fock = np.diag(U.T @ fock_block @ U)
        order = sorted(range(m), key=lambda p: (round(float(diag_fock[p]), 8), p))
        U = U[:, order]
    U = _canonicalize_columns(U)
    obj = float(sum(G[p, p, p, p] for p in range(m)))
    return U, obj


def edmiston_ruedenberg_basis(
    two_body: np.ndarray,
    *,
    occupied_count: int | None = None,
    mode: str = "split",
    fock_matrix: np.ndarray | None = None,
    tol: float = 1e-11,
    max_iter: int = 100,
    name: str | None = None,
) -> OrbitalBasis:
    """Geometry-free Edmiston--Ruedenberg localization maximizing ``sum_p (pp|pp)``."""
    eri = np.asarray(two_body, dtype=float)
    if eri.ndim != 4 or len(set(eri.shape)) != 1 or eri.shape[0] < 1:
        raise ValueError("two_body must have shape (n_orb, n_orb, n_orb, n_orb)")
    n_orb = int(eri.shape[0])
    if mode not in _BOYS_MODES:
        raise ValueError(f"mode must be one of {_BOYS_MODES}, got {mode!r}")
    fock = None if fock_matrix is None else np.asarray(fock_matrix, dtype=float)

    initial_obj = float(sum(eri[p, p, p, p] for p in range(n_orb)))
    if mode == "split":
        if occupied_count is None:
            raise ValueError("mode='split' requires occupied_count")
        n_occ = int(occupied_count)
        U = np.eye(n_orb, dtype=float)
        obj = 0.0
        if n_occ > 0:
            f_occ = None if fock is None else fock[:n_occ, :n_occ]
            u_occ, o_occ = _jacobi_er_block(
                eri[:n_occ, :n_occ, :n_occ, :n_occ], fock_block=f_occ, tol=tol, max_iter=max_iter
            )
            U[:n_occ, :n_occ] = u_occ
            obj += o_occ
        if n_occ < n_orb:
            f_virt = None if fock is None else fock[n_occ:, n_occ:]
            u_virt, o_virt = _jacobi_er_block(
                eri[n_occ:, n_occ:, n_occ:, n_occ:], fock_block=f_virt, tol=tol, max_iter=max_iter
            )
            U[n_occ:, n_occ:] = u_virt
            obj += o_virt
        label = name or "edmiston_ruedenberg"
    else:
        U, obj = _jacobi_er_block(eri, fock_block=fock, tol=tol, max_iter=max_iter)
        label = name or "edmiston_ruedenberg_full"

    return OrbitalBasis(
        label,
        U.T,
        {
            "localization": "edmiston_ruedenberg",
            "mode": mode,
            "occupied_count": occupied_count,
            "er_objective_initial": initial_obj,
            "er_objective_final": obj,
        },
    )


def natural_orbital_basis_from_rdm1(
    rdm1: np.ndarray,
    *,
    name: str = "natural",
    metadata: Mapping[str, Any] | None = None,
) -> OrbitalBasis:
    """Natural orbitals ordered by descending occupation from a spatial 1-RDM."""
    gamma = np.asarray(rdm1, dtype=float)
    if gamma.ndim != 2 or gamma.shape[0] != gamma.shape[1] or gamma.shape[0] < 1:
        raise ValueError("rdm1 must be a nonempty square matrix")
    if np.abs(gamma - gamma.T).max() > 1e-8:
        raise ValueError("rdm1 must be symmetric")
    gamma_sym = 0.5 * (gamma + gamma.T)
    occ_asc, vecs_asc = canonical_eigh(gamma_sym)
    # Reverse to descending natural occupation so Aufbau fills strongly occupied NOs.
    occ = occ_asc[::-1]
    U = _canonicalize_columns(vecs_asc[:, ::-1].real)
    meta = dict(metadata or {})
    meta["natural_occupations"] = [float(v) for v in occ]
    return OrbitalBasis(name, U.T, meta)


def mp2_natural_orbital_basis(
    data: FCIDump,
    *,
    level_shift: float = 0.0,
    denominator_floor: float = 1e-6,
    name: str = "natural_mp2",
) -> OrbitalBasis:
    """Pure-NumPy closed-shell unrelaxed RMP2 natural orbitals from ``FCIDump``."""
    if data.ms2 != 0 or data.n_electrons % 2 != 0:
        raise ValueError("mp2_natural_orbital_basis requires a closed-shell (ms2=0) FCIDump")
    shift = _finite_real(level_shift, "level_shift")
    if shift < 0.0:
        raise ValueError("level_shift must be nonnegative")
    n_orb = data.n_orbitals
    n_occ = data.n_electrons // 2
    n_virt = n_orb - n_occ
    if n_occ == 0 or n_virt == 0:
        return OrbitalBasis(name, np.eye(n_orb), {"source": "mp2_trivial"})

    # Work in the canonical Fock eigenbasis, then map the 1-RDM back to input orbitals.
    can_basis = canonical_orbital_basis(data)
    can_data = rotate_fcidump(data, can_basis)
    eps = np.asarray(can_basis.metadata["orbital_energies"], dtype=float)
    eps_o = eps[:n_occ]
    eps_v = eps[n_occ:]
    # Chemist (ia|jb)
    iajb = can_data.two_body[:n_occ, n_occ:, :n_occ, n_occ:]
    denom = (
        eps_o[:, None, None, None]
        + eps_o[None, None, :, None]
        - eps_v[None, :, None, None]
        - eps_v[None, None, None, :]
        - shift
    )
    safe_denom = np.where(np.abs(denom) >= denominator_floor, denom, -denominator_floor)
    t2 = iajb / safe_denom  # shape (o, v, o, v) with indices (i, a, j, b)
    t2_tilde = 2.0 * t2 - np.swapaxes(t2, 1, 3)

    gamma_can = np.zeros((n_orb, n_orb), dtype=float)
    gamma_can[:n_occ, :n_occ] = 2.0 * np.eye(n_occ)
    doo = -2.0 * np.einsum("iakb,jakb->ij", t2, t2_tilde, optimize=True)
    dvv = 2.0 * np.einsum("iajb,icjb->ac", t2, t2_tilde, optimize=True)
    gamma_can[:n_occ, :n_occ] += 0.5 * (doo + doo.T)
    gamma_can[n_occ:, n_occ:] += 0.5 * (dvv + dvv.T)

    # Map back to original orbital basis: gamma_orig = W^T gamma_can W
    W = can_basis.matrix
    gamma_orig = W.T @ gamma_can @ W
    return natural_orbital_basis_from_rdm1(
        gamma_orig,
        name=name,
        metadata={"source": "unrelaxed_rmp2", "level_shift": shift},
    )


# ----------------------------------------- pure-NumPy Slater-Condon pilot CI
def _det_to_occ_lists(mask: int, n_qubits: int) -> tuple[list[int], list[int]]:
    occ_a, occ_b = [], []
    for q in range(n_qubits):
        if (mask >> (n_qubits - 1 - q)) & 1:
            if q % 2 == 0:
                occ_a.append(q // 2)
            else:
                occ_b.append(q // 2)
    return occ_a, occ_b


def _parity_between(mask: int, n_qubits: int, q_low: int, q_high: int) -> int:
    """Count occupied spin-orbitals strictly between ``q_low`` and ``q_high``."""
    count = 0
    for q in range(q_low + 1, q_high):
        if (mask >> (n_qubits - 1 - q)) & 1:
            count += 1
    return -1 if (count & 1) else 1


def _excite_sign_and_mask(
    mask: int, n_qubits: int, annihilate: Sequence[int], create: Sequence[int]
) -> tuple[int, int]:
    """Compute sign and resulting determinant mask for ``prod(a^dag) prod(a) |mask>``."""
    cur = mask
    sign = 1
    # Annihilate in order (rightmost operator acts first -> caller passes desired order).
    for q in annihilate:
        bit = 1 << (n_qubits - 1 - q)
        # Count occupied orbitals with index < q
        higher_bits = cur >> (n_qubits - q)
        if higher_bits.bit_count() & 1:
            sign = -sign
        cur ^= bit
    for q in create:
        bit = 1 << (n_qubits - 1 - q)
        higher_bits = cur >> (n_qubits - q)
        if higher_bits.bit_count() & 1:
            sign = -sign
        cur |= bit
    return sign, cur


def _slater_condon_element(
    det_i: int,
    det_j: int,
    h1: np.ndarray,
    h2: np.ndarray,
    core_energy: float,
    n_qubits: int,
) -> float:
    """Exact Slater--Condon matrix element ``<det_i | H | det_j>`` for chemist ``h2``."""
    diff = det_i ^ det_j
    n_diff = diff.bit_count()
    if n_diff == 0:
        occ = [q for q in range(n_qubits) if (det_i >> (n_qubits - 1 - q)) & 1]
        energy = float(core_energy)
        for q in occ:
            p = q // 2
            energy += float(h1[p, p])
        for idx_a, qa in enumerate(occ):
            pa, sa = divmod(qa, 2)
            for qb in occ[idx_a + 1:]:
                pb, sb = divmod(qb, 2)
                energy += float(h2[pa, pa, pb, pb])
                if sa == sb:
                    energy -= float(h2[pa, pb, pb, pa])
        return energy

    if n_diff == 2:
        # Single excitation: j has q_from, i has q_to.
        from_mask = det_j & diff
        to_mask = det_i & diff
        q_from = n_qubits - 1 - (from_mask.bit_length() - 1)
        q_to = n_qubits - 1 - (to_mask.bit_length() - 1)
        p_to, s_to = divmod(q_to, 2)
        p_from, s_from = divmod(q_from, 2)
        if s_to != s_from:
            return 0.0
        sign, check = _excite_sign_and_mask(det_j, n_qubits, (q_from,), (q_to,))
        if check != det_i:  # pragma: no cover - structural
            return 0.0
        common = det_i & det_j
        val = float(h1[p_to, p_from])
        for q in range(n_qubits):
            if (common >> (n_qubits - 1 - q)) & 1:
                pr, sr = divmod(q, 2)
                val += float(h2[p_to, p_from, pr, pr])
                if sr == s_from:
                    val -= float(h2[p_to, pr, pr, p_from])
        return float(sign) * val

    if n_diff == 4:
        from_bits = [q for q in range(n_qubits) if ((det_j & diff) >> (n_qubits - 1 - q)) & 1]
        to_bits = [q for q in range(n_qubits) if ((det_i & diff) >> (n_qubits - 1 - q)) & 1]
        q1, q2 = from_bits[0], from_bits[1]
        r1, r2 = to_bits[0], to_bits[1]
        p_q1, s_q1 = divmod(q1, 2)
        p_q2, s_q2 = divmod(q2, 2)
        p_r1, s_r1 = divmod(r1, 2)
        p_r2, s_r2 = divmod(r2, 2)
        if (s_q1 + s_q2) != (s_r1 + s_r2):
            return 0.0
        # Apply a^dag_{r1} a^dag_{r2} a_{q2} a_{q1} |det_j> = sign |det_i>
        sign, check = _excite_sign_and_mask(det_j, n_qubits, (q1, q2), (r2, r1))
        if check != det_i:  # pragma: no cover - structural
            return 0.0
        val = 0.0
        if s_r1 == s_q1 and s_r2 == s_q2:
            val += float(h2[p_r1, p_q1, p_r2, p_q2])
        if s_r1 == s_q2 and s_r2 == s_q1:
            val -= float(h2[p_r1, p_q2, p_r2, p_q1])
        return float(sign) * val

    return 0.0


def _sd_determinants(n_qubits: int, occupied: Sequence[int]) -> tuple[list[int], list[str]]:
    """Reference determinant plus all S_z-conserving singles and doubles."""
    occ = tuple(sorted(occupied))
    virt = tuple(q for q in range(n_qubits) if q not in set(occ))
    ref = 0
    for q in occ:
        ref |= 1 << (n_qubits - 1 - q)
    dets = [ref]
    labels = ["I"]
    for i in occ:
        for a in virt:
            if (a - i) % 2 != 0:
                continue
            dets.append(ref ^ (1 << (n_qubits - 1 - i)) ^ (1 << (n_qubits - 1 - a)))
            labels.append(f"E({a}<-{i})")
    for idx_i, i in enumerate(occ):
        for j in occ[idx_i + 1:]:
            for idx_a, a in enumerate(virt):
                for b in virt[idx_a + 1:]:
                    if (i % 2 + j % 2) != (a % 2 + b % 2):
                        continue
                    mask = (
                        ref
                        ^ (1 << (n_qubits - 1 - i))
                        ^ (1 << (n_qubits - 1 - j))
                        ^ (1 << (n_qubits - 1 - a))
                        ^ (1 << (n_qubits - 1 - b))
                    )
                    dets.append(mask)
                    labels.append(f"E({a},{b}<-{i},{j})")
    return dets, labels


def _slater_condon_matrix(
    dets: Sequence[int], h1: np.ndarray, h2: np.ndarray, core_energy: float, n_qubits: int
) -> np.ndarray:
    m = len(dets)
    H = np.zeros((m, m), dtype=float)
    for i in range(m):
        H[i, i] = _slater_condon_element(dets[i], dets[i], h1, h2, core_energy, n_qubits)
        for j in range(i + 1, m):
            val = _slater_condon_element(dets[i], dets[j], h1, h2, core_energy, n_qubits)
            H[i, j] = val
            H[j, i] = val
    return H


def _slater_condon_s2_matrix(dets: Sequence[int], n_qubits: int) -> np.ndarray:
    """Exact S^2 matrix on a list of determinants (interleaved alpha/beta)."""
    m = len(dets)
    n_orb = n_qubits // 2
    det_index = {d: idx for idx, d in enumerate(dets)}
    S2 = np.zeros((m, m), dtype=float)
    for col, d in enumerate(dets):
        n_a = sum((d >> (n_qubits - 1 - 2 * p)) & 1 for p in range(n_orb))
        n_b = sum((d >> (n_qubits - 1 - (2 * p + 1))) & 1 for p in range(n_orb))
        sz = 0.5 * (n_a - n_b)
        # S^2 = S_z^2 + S_z + S_- S_+
        # Diagonal part of S_- S_+ counts unpaired beta electrons:
        # S_+ = sum_p a^dag_{p,a} a_{p,b}, S_- = sum_q a^dag_{q,b} a_{q,a}
        unpaired_b = 0
        for p in range(n_orb):
            a_occ = (d >> (n_qubits - 1 - 2 * p)) & 1
            b_occ = (d >> (n_qubits - 1 - (2 * p + 1))) & 1
            if b_occ and not a_occ:
                unpaired_b += 1
        S2[col, col] = sz * sz + sz + float(unpaired_b)
        # Off-diagonal spin swaps: p != q where d has (p_b=1, p_a=0) and (q_a=1, q_b=0)
        for p in range(n_orb):
            pa, pb = 2 * p, 2 * p + 1
            if not (((d >> (n_qubits - 1 - pb)) & 1) and not ((d >> (n_qubits - 1 - pa)) & 1)):
                continue
            for q in range(n_orb):
                if q == p:
                    continue
                qa, qb = 2 * q, 2 * q + 1
                if not (((d >> (n_qubits - 1 - qa)) & 1) and not ((d >> (n_qubits - 1 - qb)) & 1)):
                    continue
                # Apply a^dag_{qb} a_{qa} a^dag_{pa} a_{pb} |d>
                # = - a^dag_{qb} a^dag_{pa} a_{qa} a_{pb} |d>
                sign1, mid = _excite_sign_and_mask(d, n_qubits, (pb,), (pa,))
                sign2, target = _excite_sign_and_mask(mid, n_qubits, (qa,), (qb,))
                row = det_index.get(target)
                if row is not None:
                    S2[row, col] += float(sign1 * sign2)
    return 0.5 * (S2 + S2.T)


def _spatial_rdm1_from_ci(
    dets: Sequence[int], coeffs: np.ndarray, n_orb: int
) -> np.ndarray:
    """Spin-summed spatial 1-RDM ``gamma[p, q] = sum_sigma <Psi|a^dag_{p,s} a_{q,s}|Psi>``."""
    n_qubits = 2 * n_orb
    c = np.asarray(coeffs, dtype=float).reshape(-1)
    c = c / np.linalg.norm(c)
    gamma = np.zeros((n_orb, n_orb), dtype=float)
    det_index = {d: idx for idx, d in enumerate(dets)}
    for idx_j, det_j in enumerate(dets):
        cj = float(c[idx_j])
        if abs(cj) < 1e-14:
            continue
        for q in range(n_qubits):
            if not ((det_j >> (n_qubits - 1 - q)) & 1):
                continue
            pq, sq = divmod(q, 2)
            gamma[pq, pq] += cj * cj
            for p_orb in range(n_orb):
                if p_orb == pq:
                    continue
                p_spin = 2 * p_orb + sq
                if (det_j >> (n_qubits - 1 - p_spin)) & 1:
                    continue
                sign, target = _excite_sign_and_mask(det_j, n_qubits, (q,), (p_spin,))
                idx_i = det_index.get(target)
                if idx_i is not None:
                    gamma[p_orb, pq] += float(sign) * float(c[idx_i]) * cj
    return 0.5 * (gamma + gamma.T)


def pilot_ci_natural_orbital_basis(
    data: FCIDump,
    *,
    max_determinants: int = 128,
    target_spin: float | None = None,
    name: str = "natural",
) -> OrbitalBasis:
    """Pure-NumPy variational pilot-CI natural orbitals from ``FCIDump``.

    Solves the spin-filtered (by default :math:`S = |M_S|`) singles-and-doubles
    CI problem (screened to ``max_determinants`` by Epstein--Nesbet score when
    the SD space is larger) and diagonalizes its exact spatial 1-RDM.  Because
    the 1-RDM comes from a normalized variational CI state, its occupations are
    guaranteed to lie in ``[0, 2]`` even on strongly stretched bonds where MP2
    perturbation theory can diverge.

    Raises ``ValueError`` if the requested ``target_spin`` is incompatible with
    ``data.ms2`` or has no eigenstate in the (possibly screened) pilot-CI space,
    including trivial single-determinant spaces.
    """
    max_dets = int(max_determinants)
    if max_dets < 1:
        raise ValueError("max_determinants must be at least 1")

    ms_abs = abs(0.5 * data.ms2)
    if target_spin is None:
        spin = ms_abs
    else:
        spin = _finite_real(target_spin, "target_spin")
        if spin < 0.0:
            raise ValueError("target_spin must be nonnegative")
        if spin < ms_abs - 1e-9:
            raise ValueError(
                f"requested target_spin={spin:g} is incompatible with |M_S|={ms_abs:g}"
            )
    s2_target = spin * (spin + 1.0)

    n_orb = data.n_orbitals
    n_qubits = 2 * n_orb
    occupied = _reference_occupations(n_orb, data.n_electrons, data.ms2)
    all_dets, _ = _sd_determinants(n_qubits, occupied)
    dets = all_dets

    # Screen by Epstein-Nesbet score from reference if SD manifold exceeds cap.
    if len(dets) > max_dets:
        e_ref = _slater_condon_element(
            dets[0], dets[0], data.one_body, data.two_body, data.core_energy, n_qubits
        )
        scored: list[tuple[float, int]] = []
        for idx in range(1, len(dets)):
            h_i0 = _slater_condon_element(
                dets[idx], dets[0], data.one_body, data.two_body, data.core_energy, n_qubits
            )
            h_ii = _slater_condon_element(
                dets[idx], dets[idx], data.one_body, data.two_body, data.core_energy, n_qubits
            )
            en = (h_i0 * h_i0) / max(abs(h_ii - e_ref), 1e-10)
            scored.append((en, idx))
        scored.sort(key=lambda item: (-item[0], item[1]))
        keep = [0] + [idx for _, idx in scored[: max_dets - 1]]
        dets = [dets[idx] for idx in keep]

    S2_ci = _slater_condon_s2_matrix(dets, n_qubits)
    s2_vals, s2_vecs = canonical_eigh(S2_ci)
    match = np.abs(s2_vals - s2_target) < 1e-6
    if not np.any(match):
        available = ", ".join(f"{float(v):.4g}" for v in np.unique(np.round(s2_vals, 6)))
        hint = (
            f"; increase max_determinants (currently {max_dets} of {len(all_dets)} SD determinants)"
            if len(all_dets) > len(dets)
            else ""
        )
        raise ValueError(
            f"requested target_spin={spin:g} (S(S+1)={s2_target:g}) is not represented in the "
            f"{len(dets)}-determinant pilot-CI space (available S(S+1): [{available}]){hint}"
        )

    if len(dets) == 1:
        e_ref = _slater_condon_element(
            dets[0], dets[0], data.one_body, data.two_body, data.core_energy, n_qubits
        )
        return OrbitalBasis(
            name,
            np.eye(n_orb),
            {
                "source": "pilot_ci_trivial",
                "pilot_ci_determinants": 1,
                "pilot_ci_energy": float(e_ref),
                "target_spin": float(spin),
            },
        )

    H_ci = _slater_condon_matrix(dets, data.one_body, data.two_body, data.core_energy, n_qubits)
    Q = s2_vecs[:, match].real
    H_spin = 0.5 * (Q.T @ H_ci @ Q + (Q.T @ H_ci @ Q).T)
    evals, evecs = canonical_eigh(H_spin)
    ground_vec = Q @ evecs[:, 0].real
    pilot_e = float(evals[0])

    gamma = _spatial_rdm1_from_ci(dets, ground_vec, n_orb)
    return natural_orbital_basis_from_rdm1(
        gamma,
        name=name,
        metadata={
            "source": "pilot_ci",
            "pilot_ci_determinants": len(dets),
            "pilot_ci_energy": pilot_e,
            "target_spin": float(spin),
        },
    )


# ----------------------------------------- PySCF molecular candidate builder
def molecular_orbital_candidates(
    atom,
    basis: str = "sto-3g",
    *,
    charge: int = 0,
    spin: int = 0,
    occupied_indices: Sequence[int] | None = None,
    active_indices: Sequence[int] | None = None,
    include_full_boys: bool = False,
    natural_source: str = "pilot_ci",
    max_cycle: int = 300,
    name_prefix: str = "mol",
) -> tuple[FCIDump, dict[str, OrbitalBasis], np.ndarray]:
    """Generate canonical, Boys-localized, and natural orbital candidates via PySCF.

    Returns ``(base_fcidump, candidates_dict, mo_dipole_integrals)`` where
    ``base_fcidump`` is expressed in canonical RHF spatial orbitals (or the
    requested active space) and every ``OrbitalBasis`` in ``candidates_dict``
    is an exact orthogonal rotation of those spatial orbitals.
    """
    require("molecular_comparison", feature="molecular_orbital_candidates")
    if natural_source not in _NATURAL_SOURCES:
        raise ValueError(
            f"natural_source must be one of {_NATURAL_SOURCES}, got {natural_source!r}"
        )

    from pyscf import ao2mo, ci, gto, mcscf, mp, scf

    mol = gto.M(atom=atom, basis=basis, charge=int(charge), spin=int(spin),
                unit="Angstrom", verbose=0)
    if int(spin) != 0:
        raise ValueError("molecular_orbital_candidates currently supports closed-shell RHF (spin=0)")
    mf = scf.RHF(mol)
    mf.max_cycle = int(max_cycle)
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"{name_prefix}: RHF did not converge")

    C_can = np.asarray(mf.mo_coeff, dtype=float)
    n_total = C_can.shape[1]
    n_occ_total = mol.nelectron // 2
    ao_dip = np.asarray(mol.intor("int1e_r"), dtype=float)

    if active_indices is not None or occupied_indices is not None:
        frozen = tuple(sorted(int(i) for i in (occupied_indices or ())))
        if active_indices is None:
            active = tuple(i for i in range(n_total) if i not in set(frozen))
        else:
            active = tuple(int(i) for i in active_indices)
        n_act = len(active)
        n_act_elec = mol.nelectron - 2 * len(frozen)
        if n_act_elec < 0 or n_act_elec > 2 * n_act:
            raise ValueError("invalid frozen/active orbital specification")
        # Build CASCI effective 1e and 2e integrals using exact orbital ordering.
        rest = [i for i in range(n_total) if i not in set(frozen) and i not in set(active)]
        mo_order = list(frozen) + list(active) + rest
        C_ordered = C_can[:, mo_order]
        cas = mcscf.CASCI(mf, n_act, n_act_elec)
        h1_eff, e_core = cas.get_h1eff(C_ordered)
        h2_eff = ao2mo.restore(1, cas.get_h2eff(C_ordered), n_act)
        C_act = C_can[:, list(active)]
        r_mo = np.einsum("xuv,up,vq->xpq", ao_dip, C_act, C_act)
        n_occ = n_act_elec // 2
        h1 = np.asarray(h1_eff, dtype=float)
        h2 = np.asarray(h2_eff, dtype=float)
        core_energy = float(e_core)
        n_electrons = int(n_act_elec)
    else:
        h1 = C_can.T @ mf.get_hcore() @ C_can
        h2 = ao2mo.restore(1, ao2mo.kernel(mol.intor("int2e"), C_can), n_total)
        r_mo = np.einsum("xuv,up,vq->xpq", ao_dip, C_can, C_can)
        n_occ = n_occ_total
        core_energy = float(mol.energy_nuc())
        n_electrons = int(mol.nelectron)

    h1 = 0.5 * (h1 + h1.T)
    n_orb = int(h1.shape[0])
    digest = hashlib.sha256(
        f"{name_prefix}:{basis}:{charge}:{spin}".encode("utf-8")
        + h1.tobytes()
        + h2.tobytes()
    ).hexdigest()
    base = FCIDump(
        n_orbitals=n_orb,
        n_electrons=n_electrons,
        ms2=int(spin),
        one_body=h1,
        two_body=h2,
        core_energy=core_energy,
        orbsym=(1,) * n_orb,
        isym=1,
        source_path=f"{name_prefix}_canonical",
        source_sha256=digest,
    )
    fock = _fock_matrix(base)
    candidates: dict[str, OrbitalBasis] = {
        "canonical": OrbitalBasis(
            "canonical",
            np.eye(n_orb, dtype=float),
            {"orbital_energies": [float(v) for v in np.diag(fock)]},
        ),
        "boys": foster_boys_basis(
            r_mo, occupied_count=n_occ, mode="split", fock_matrix=fock, name="boys"
        ),
    }
    if include_full_boys:
        candidates["boys_full"] = foster_boys_basis(
            r_mo, occupied_count=n_occ, mode="full", fock_matrix=fock, name="boys_full"
        )

    if natural_source == "pilot_ci":
        candidates["natural"] = pilot_ci_natural_orbital_basis(base, name="natural")
    elif natural_source == "mp2":
        if active_indices is None and occupied_indices is None:
            pt = mp.MP2(mf).run(verbose=0)
            dm1 = np.asarray(pt.make_rdm1(), dtype=float)
            candidates["natural"] = natural_orbital_basis_from_rdm1(
                dm1, name="natural", metadata={"source": "pyscf_mp2"}
            )
        else:
            candidates["natural"] = mp2_natural_orbital_basis(base, name="natural")
    else:  # "cisd"
        if active_indices is None and occupied_indices is None:
            myci = ci.CISD(mf)
            myci.max_cycle = int(max_cycle)
            myci.run(verbose=0)
            dm1 = np.asarray(myci.make_rdm1(), dtype=float)
            candidates["natural"] = natural_orbital_basis_from_rdm1(
                dm1, name="natural", metadata={"source": "pyscf_cisd"}
            )
        else:
            candidates["natural"] = pilot_ci_natural_orbital_basis(base, name="natural")

    return base, candidates, r_mo


# ----------------------------------------- pilot evaluation & cost selection
@dataclass(frozen=True)
class OrbitalCostModel:
    """Transparent predicted-total-cost model for orbital basis selection.

    Combines variance-optimal pilot shot estimates with variational pilot excess
    energy ``delta_E = E_pilot(b) - min_b' E_pilot(b')`` and the unselected
    Epstein--Nesbet tail ``|Delta E_PT2,rem(b)|``.  All terms are oracle-free.
    The default ``accuracy_exponent=2.0`` matches the MSE trade-off
    ``Bias^2 + Variance`` relative to ``target_accuracy_ha``.
    """

    target_accuracy_ha: float = 1.6e-3
    pilot_size: int = 6
    pilot_mode: str = "auto"
    block_size: int = 1
    grouping: str = "sorted_insertion"
    energy_penalty_weight: float = 1.0
    pt2_tail_weight: float = 0.5
    accuracy_exponent: float = 2.0
    calibration_shots_per_setting: int = 0
    fixed_calibration_shots: int = 0
    setting_weight: float = 0.0
    word_weight: float = 0.0
    classical_time_weight: float = 0.0
    conditioning_penalty_threshold: float = 1e4
    tau_s: float = DEFAULT_TAU_S
    max_condition: float = DEFAULT_MAX_CONDITION

    def __post_init__(self) -> None:
        acc = _finite_real(self.target_accuracy_ha, "target_accuracy_ha")
        if acc <= 0.0:
            raise ValueError("target_accuracy_ha must be strictly positive")
        if isinstance(self.pilot_size, bool) or not isinstance(self.pilot_size, int) or self.pilot_size < 2:
            raise ValueError("pilot_size must be an integer >= 2")
        if self.pilot_mode not in _PILOT_MODES:
            raise ValueError(f"pilot_mode must be one of {_PILOT_MODES}, got {self.pilot_mode!r}")
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or self.block_size < 1:
            raise ValueError("block_size must be a positive integer")
        exp_val = _finite_real(self.accuracy_exponent, "accuracy_exponent")
        if exp_val <= 0.0:
            raise ValueError("accuracy_exponent must be strictly positive")
        for attr in (
            "energy_penalty_weight",
            "pt2_tail_weight",
            "setting_weight",
            "word_weight",
            "classical_time_weight",
        ):
            val = _finite_real(getattr(self, attr), attr)
            if val < 0.0:
                raise ValueError(f"{attr} must be nonnegative")
        for attr in ("calibration_shots_per_setting", "fixed_calibration_shots"):
            val_int = getattr(self, attr)
            if isinstance(val_int, bool) or not isinstance(val_int, int) or val_int < 0:
                raise ValueError(f"{attr} must be a nonnegative integer")
        thr = _finite_real(self.conditioning_penalty_threshold, "conditioning_penalty_threshold")
        if thr < 1.0:
            raise ValueError("conditioning_penalty_threshold must be >= 1")


@dataclass(frozen=True)
class OrbitalCandidateEvaluation:
    """Complete pilot, support, and measurement cost ledger for one orbital basis."""

    name: str
    basis: OrbitalBasis
    fcidump: FCIDump
    model: Model
    hamiltonian_pauli_words: int
    hamiltonian_l1_norm: float
    reference_energy: float
    pilot_basis_size: int
    pilot_energy: float
    pilot_correlation_lowering: float
    excess_pilot_energy_ha: float
    remaining_pt2_ha: float
    pilot_effective_rank: int
    pilot_condition_number: float
    pilot_word_universe: int
    pilot_max_element_support: int
    pilot_n_settings: int
    pilot_variance_proxy: float
    pilot_crawford_ratio: float
    predicted_pilot_shots: int
    predicted_calibration_shots: int
    predicted_total_shots: int
    givens_rotations: int
    preprocessing_seconds: float
    predicted_total_cost: float
    pilot_labels: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "basis_name": self.basis.name,
            "basis_metadata": dict(self.basis.metadata),
            "hamiltonian_pauli_words": int(self.hamiltonian_pauli_words),
            "hamiltonian_l1_norm": float(self.hamiltonian_l1_norm),
            "reference_energy": float(self.reference_energy),
            "pilot_basis_size": int(self.pilot_basis_size),
            "pilot_labels": list(self.pilot_labels),
            "pilot_energy": float(self.pilot_energy),
            "pilot_correlation_lowering": float(self.pilot_correlation_lowering),
            "excess_pilot_energy_ha": float(self.excess_pilot_energy_ha),
            "remaining_pt2_ha": float(self.remaining_pt2_ha),
            "pilot_effective_rank": int(self.pilot_effective_rank),
            "pilot_condition_number": float(self.pilot_condition_number),
            "pilot_word_universe": int(self.pilot_word_universe),
            "pilot_max_element_support": int(self.pilot_max_element_support),
            "pilot_n_settings": int(self.pilot_n_settings),
            "pilot_variance_proxy": float(self.pilot_variance_proxy),
            "pilot_crawford_ratio": float(self.pilot_crawford_ratio),
            "predicted_pilot_shots": int(self.predicted_pilot_shots),
            "predicted_calibration_shots": int(self.predicted_calibration_shots),
            "predicted_total_shots": int(self.predicted_total_shots),
            "givens_rotations": int(self.givens_rotations),
            "preprocessing_seconds": float(self.preprocessing_seconds),
            "predicted_total_cost": float(self.predicted_total_cost),
        }


@dataclass(frozen=True)
class OrbitalSelectionResult:
    """Outcome of the adaptive orbital selection preprocessing stage."""

    selected_name: str
    selected: OrbitalCandidateEvaluation
    evaluations: tuple[OrbitalCandidateEvaluation, ...]
    cost_model: OrbitalCostModel
    total_preprocessing_seconds: float

    def evaluation(self, name: str) -> OrbitalCandidateEvaluation:
        for item in self.evaluations:
            if item.name == name:
                return item
        raise KeyError(f"unknown orbital candidate {name!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": ORBITAL_SELECTION_SCHEMA,
            "evidence_tier": "exact_numerical_simulation",
            "oracle_free": True,
            "selected_name": self.selected_name,
            "total_preprocessing_seconds": float(self.total_preprocessing_seconds),
            "cost_model": {
                "target_accuracy_ha": float(self.cost_model.target_accuracy_ha),
                "pilot_size": int(self.cost_model.pilot_size),
                "pilot_mode": self.cost_model.pilot_mode,
                "block_size": int(self.cost_model.block_size),
                "grouping": self.cost_model.grouping,
                "energy_penalty_weight": float(self.cost_model.energy_penalty_weight),
                "pt2_tail_weight": float(self.cost_model.pt2_tail_weight),
                "accuracy_exponent": float(self.cost_model.accuracy_exponent),
                "calibration_shots_per_setting": int(self.cost_model.calibration_shots_per_setting),
                "fixed_calibration_shots": int(self.cost_model.fixed_calibration_shots),
                "setting_weight": float(self.cost_model.setting_weight),
                "word_weight": float(self.cost_model.word_weight),
                "classical_time_weight": float(self.cost_model.classical_time_weight),
            },
            "evaluations": [item.as_dict() for item in self.evaluations],
        }


def _fast_qwc_sorted_insertion(
    n: int, word_weights: Mapping[int, float]
) -> tuple[int, float, float]:
    """O(W * G) bitmask QWC sorted insertion returning ``(n_settings, grouped_var, r_hat)``.

    Avoids constructing an O(W^2) pairwise conflict matrix on large molecular
    banks while computing the exact Crawford state-independent optimal variance
    ``(sum_g sqrt(sum_{w in g} a_w^2))^2`` and variance ratio ``R_hat``.
    """
    if not word_weights:
        return 0, 0.0, 1.0
    lane_mask = 0
    for q in range(n):
        lane_mask |= 1 << (2 * q)

    ordered = sorted(word_weights.items(), key=lambda item: (-item[1], item[0]))
    group_codes: list[int] = []
    group_masks: list[int] = []
    group_l2_sq: list[float] = []
    ungrouped_l1 = 0.0

    for code, weight in ordered:
        ungrouped_l1 += weight
        supp = (code | (code >> 1)) & lane_mask
        mask2 = supp | (supp << 1)
        placed = False
        for g_idx in range(len(group_codes)):
            if ((code ^ group_codes[g_idx]) & mask2 & group_masks[g_idx]) == 0:
                group_codes[g_idx] |= code
                group_masks[g_idx] |= mask2
                group_l2_sq[g_idx] += weight * weight
                placed = True
                break
        if not placed:
            group_codes.append(code)
            group_masks.append(mask2)
            group_l2_sq.append(weight * weight)

    grouped_sigma = math.fsum(math.sqrt(v) for v in group_l2_sq)
    grouped_var = grouped_sigma * grouped_sigma
    ungrouped_var = ungrouped_l1 * ungrouped_l1
    r_hat = (ungrouped_var / grouped_var) if grouped_var > 0.0 else 1.0
    return len(group_codes), float(grouped_var), float(r_hat)


def _fast_determinant_pilot_indices(
    data: FCIDump,
    occupied: Sequence[int],
    pilot_size: int,
) -> tuple[list[str], float, float]:
    """Select up to ``pilot_size`` determinants by exact 2x2 lowering + EN tail.

    Returns ``(selected_labels, reference_energy, remaining_pt2_ha)``.
    """
    n_qubits = 2 * data.n_orbitals
    dets, labels = _sd_determinants(n_qubits, occupied)
    m_all = len(dets)
    H_sd = _slater_condon_matrix(dets, data.one_body, data.two_body, data.core_energy, n_qubits)
    diag = np.diag(H_sd)
    e_ref = float(diag[0])

    target = min(int(pilot_size), m_all)
    chosen = [0]
    live = np.ones(m_all, dtype=bool)
    live[0] = False

    for _ in range(1, target):
        sub_e, sub_v = canonical_eigh(H_sd[np.ix_(chosen, chosen)])
        e_cur = float(sub_e[0])
        v_cur = sub_v[:, 0].real
        coupling = H_sd[:, chosen] @ v_cur
        gap = diag - e_cur
        # Exact orthogonal 2x2 Ritz lowering
        lowering = np.hypot(0.5 * gap, coupling) - 0.5 * gap
        live_idx = np.flatnonzero(live)
        if live_idx.size == 0:
            break
        best_local = canonical_argmax(
            range(live_idx.size), lambda k: float(lowering[live_idx[k]]),
            rtol=TIE_RTOL, atol=TIE_ATOL,
        )
        best_idx = int(live_idx[best_local])
        if float(lowering[best_idx]) <= 1e-12:
            break
        chosen.append(best_idx)
        live[best_idx] = False

    # Estimate remaining Epstein-Nesbet PT2 tail outside the pilot subspace.
    sub_e, sub_v = canonical_eigh(H_sd[np.ix_(chosen, chosen)])
    e_pilot = float(sub_e[0])
    v_pilot = sub_v[:, 0].real
    rem_idx = np.flatnonzero(live)
    if rem_idx.size > 0:
        rem_coup = H_sd[np.ix_(rem_idx, chosen)] @ v_pilot
        rem_gap = np.maximum(np.abs(diag[rem_idx] - e_pilot), 1e-10)
        remaining_pt2 = float(np.sum((rem_coup ** 2) / rem_gap))
    else:
        remaining_pt2 = 0.0

    return [labels[i] for i in chosen], e_ref, remaining_pt2


def _evaluate_candidate(
    name: str,
    basis: OrbitalBasis,
    rotated_data: FCIDump,
    cost_model: OrbitalCostModel,
    *,
    pool_builder: Callable[[Model], Sequence] | None = None,
    kernel: str = "auto",
) -> dict[str, Any]:
    """Run variational pilot and measurement estimation on one candidate basis."""
    t0 = time.perf_counter()
    model = fast_model_from_fcidump(
        rotated_data,
        name=f"{rotated_data.source_path}",
        basis_name=name,
        basis_metadata=basis.metadata,
    )
    op = model.hamiltonian
    ham_words = sum(1 for code in op.terms if code != 0)
    ham_l1 = float(sum(abs(val) for code, val in op.terms.items() if code != 0))
    ref = DeterminantReference.from_program(model.reference)
    occupied = occupied_spin_orbitals(model)
    id_gen = identity_generator(model.n)

    if pool_builder is not None:
        all_candidates = list(pool_builder(model))
        use_fast = False
    else:
        all_candidates = determinant_excitations(model.n, occupied, max_rank=2)
        use_fast = (
            cost_model.pilot_mode == "fast_determinant"
            or (cost_model.pilot_mode == "auto" and (model.n >= 8 or len(all_candidates) > 20))
        )

    if not all_candidates:
        bank = MatrixElementBank(ref, op, [id_gen], kernel=kernel)
        pilot_res = bank.solve(tau_s=cost_model.tau_s, max_condition=cost_model.max_condition)
        pilot_indices = tuple(range(len(bank)))
        e_ref = float(pilot_res.ground_energy)
        remaining_pt2 = 0.0
    elif use_fast:
        selected_labels, e_ref, remaining_pt2 = _fast_determinant_pilot_indices(
            rotated_data, occupied, cost_model.pilot_size
        )
        by_label = {g.label: g for g in all_candidates}
        pilot_gens = [id_gen] + [by_label[lbl] for lbl in selected_labels[1:] if lbl in by_label]
        bank = MatrixElementBank(ref, op, pilot_gens, kernel=kernel)
        pilot_indices = tuple(range(len(bank)))
        pilot_res = bank.solve(
            pilot_indices, tau_s=cost_model.tau_s, max_condition=cost_model.max_condition
        )
    else:
        max_add = max(0, cost_model.pilot_size - 1)
        adaptive = run_acase(
            ref,
            op,
            all_candidates,
            config=ACASEConfig(
                max_size=max_add,
                tau_s=cost_model.tau_s,
                max_condition=cost_model.max_condition,
            ),
            kernel=kernel,
        )
        bank = adaptive.bank
        pilot_indices = tuple(adaptive.indices)
        pilot_res = adaptive.result
        e_ref = float(adaptive.energy_history[0])
        if pool_builder is None:
            _, _, remaining_pt2 = _fast_determinant_pilot_indices(
                rotated_data, occupied, len(pilot_indices)
            )
        else:
            remaining_pt2 = 0.0

    # Estimate measurement requirements from the exact pilot Ritz functional.
    rf = ritz_functional(bank, pilot_indices, pilot_res.ritz_vector(0), pilot_res.ground_energy)
    word_weights = {
        int(code): float(abs(coeff))
        for code, coeff in rf.coefficients.items()
        if int(code) != 0 and abs(coeff) > 1e-12
    }
    bank_res = bank.resources(pilot_indices)
    word_universe = int(bank_res["word_universe"])
    max_elem_support = int(bank_res["max_hamiltonian_element_support"])

    if word_weights:
        eff_block = min(cost_model.block_size, model.n)
        if eff_block == 1 and cost_model.grouping == "sorted_insertion":
            n_settings, var_proxy, crawford_ratio = _fast_qwc_sorted_insertion(
                model.n, word_weights
            )
        else:
            codes = sorted(word_weights.keys())
            plan = plan_measurement(
                model.n,
                codes,
                block_size=eff_block,
                strategy=cost_model.grouping,
                weights=word_weights,
            )
            metrics = evaluate_plan_variance(plan, word_weights, strategy=cost_model.grouping)
            n_settings = int(metrics.n_settings)
            var_proxy = float(metrics.grouped_variance)
            crawford_ratio = float(metrics.r_hat)
    else:
        n_settings = 0
        var_proxy = 0.0
        crawford_ratio = 1.0

    pilot_shots = int(math.ceil(var_proxy / (cost_model.target_accuracy_ha ** 2))) if var_proxy > 0 else 0
    cal_shots = int(
        cost_model.fixed_calibration_shots
        + cost_model.calibration_shots_per_setting * n_settings
    )
    total_shots = pilot_shots + cal_shots
    rotations, _ = givens_network(basis.matrix)
    elapsed = time.perf_counter() - t0

    return {
        "name": name,
        "basis": basis,
        "fcidump": rotated_data,
        "model": model,
        "hamiltonian_pauli_words": ham_words,
        "hamiltonian_l1_norm": ham_l1,
        "reference_energy": e_ref,
        "pilot_basis_size": len(pilot_indices),
        "pilot_energy": float(pilot_res.ground_energy),
        "pilot_correlation_lowering": max(0.0, e_ref - float(pilot_res.ground_energy)),
        "remaining_pt2_ha": float(remaining_pt2),
        "pilot_effective_rank": int(pilot_res.effective_rank),
        "pilot_condition_number": float(pilot_res.condition_number),
        "pilot_word_universe": word_universe,
        "pilot_max_element_support": max_elem_support,
        "pilot_n_settings": n_settings,
        "pilot_variance_proxy": var_proxy,
        "pilot_crawford_ratio": crawford_ratio,
        "predicted_pilot_shots": pilot_shots,
        "predicted_calibration_shots": cal_shots,
        "predicted_total_shots": total_shots,
        "givens_rotations": len(rotations),
        "preprocessing_seconds": float(elapsed),
        "pilot_labels": tuple(bank.generator(i).label for i in pilot_indices),
    }


def default_orbital_candidates(
    data: FCIDump,
    *,
    dipole_integrals: np.ndarray | None = None,
    rdm1: np.ndarray | None = None,
    include_full_boys: bool = False,
    natural_source: str = "pilot_ci",
) -> dict[str, OrbitalBasis]:
    """Build canonical, localized (Boys or ER), and natural orbital candidates from ``FCIDump``."""
    if natural_source not in ("pilot_ci", "mp2"):
        raise ValueError("natural_source for FCIDump must be 'pilot_ci' or 'mp2'")
    fock = _fock_matrix(data)
    n_occ = data.n_electrons // 2

    candidates: dict[str, OrbitalBasis] = {
        "canonical": canonical_orbital_basis(data, name="canonical"),
    }
    if dipole_integrals is not None:
        candidates["boys"] = foster_boys_basis(
            dipole_integrals,
            occupied_count=n_occ,
            mode="split",
            fock_matrix=fock,
            name="boys",
        )
        if include_full_boys:
            candidates["boys_full"] = foster_boys_basis(
                dipole_integrals,
                occupied_count=n_occ,
                mode="full",
                fock_matrix=fock,
                name="boys_full",
            )
    else:
        candidates["edmiston_ruedenberg"] = edmiston_ruedenberg_basis(
            data.two_body,
            occupied_count=n_occ,
            mode="split",
            fock_matrix=fock,
            name="edmiston_ruedenberg",
        )

    if rdm1 is not None:
        candidates["natural"] = natural_orbital_basis_from_rdm1(rdm1, name="natural")
    elif natural_source == "mp2":
        candidates["natural"] = mp2_natural_orbital_basis(data, name="natural")
    else:
        candidates["natural"] = pilot_ci_natural_orbital_basis(data, name="natural")
    return candidates


def select_orbital_basis(
    data: FCIDump,
    *,
    candidates: Mapping[str, OrbitalBasis | np.ndarray] | None = None,
    dipole_integrals: np.ndarray | None = None,
    rdm1: np.ndarray | None = None,
    include_full_boys: bool = False,
    natural_source: str = "pilot_ci",
    cost_model: OrbitalCostModel | None = None,
    pool_builder: Callable[[Model], Sequence] | None = None,
    kernel: str = "auto",
) -> OrbitalSelectionResult:
    """Evaluate candidate orbital representations and select the lowest-cost basis.

    Each candidate is evaluated through an inexpensive variational pilot and
    Ritz-weighted measurement plan without using an exact ground-state oracle.
    """
    t_total = time.perf_counter()
    model_cfg = OrbitalCostModel() if cost_model is None else cost_model
    if candidates is None:
        cand_map = default_orbital_candidates(
            data,
            dipole_integrals=dipole_integrals,
            rdm1=rdm1,
            include_full_boys=include_full_boys,
            natural_source=natural_source,
        )
    else:
        if not candidates:
            raise ValueError("candidates must be nonempty")
        cand_map = {
            str(name): as_basis(basis, data.n_orbitals)
            for name, basis in candidates.items()
        }

    raw_rows: list[dict[str, Any]] = []
    for name, basis in cand_map.items():
        rotated = rotate_fcidump(data, basis, name=f"{data.source_path}:{name}")
        raw_rows.append(
            _evaluate_candidate(
                name,
                basis,
                rotated,
                model_cfg,
                pool_builder=pool_builder,
                kernel=kernel,
            )
        )

    best_pilot_energy = min(row["pilot_energy"] for row in raw_rows)
    eps = model_cfg.target_accuracy_ha
    p_exp = model_cfg.accuracy_exponent
    evaluations: list[OrbitalCandidateEvaluation] = []
    for row in raw_rows:
        excess = max(0.0, float(row["pilot_energy"]) - float(best_pilot_energy))
        rem_pt2 = float(row["remaining_pt2_ha"])
        cond = float(row["pilot_condition_number"])
        cond_factor = (
            1.0 + math.log10(cond / model_cfg.conditioning_penalty_threshold)
            if cond > model_cfg.conditioning_penalty_threshold
            else 1.0
        )
        accuracy_multiplier = (
            1.0
            + model_cfg.energy_penalty_weight * ((excess / eps) ** p_exp)
            + model_cfg.pt2_tail_weight * ((rem_pt2 / eps) ** p_exp)
        )
        shot_base = max(1.0, float(row["predicted_total_shots"]))
        total_cost = (
            shot_base * accuracy_multiplier * cond_factor
            + model_cfg.setting_weight * float(row["pilot_n_settings"])
            + model_cfg.word_weight * float(row["pilot_word_universe"])
            + model_cfg.classical_time_weight * float(row["preprocessing_seconds"])
        )
        evaluations.append(
            OrbitalCandidateEvaluation(
                name=row["name"],
                basis=row["basis"],
                fcidump=row["fcidump"],
                model=row["model"],
                hamiltonian_pauli_words=row["hamiltonian_pauli_words"],
                hamiltonian_l1_norm=row["hamiltonian_l1_norm"],
                reference_energy=row["reference_energy"],
                pilot_basis_size=row["pilot_basis_size"],
                pilot_energy=row["pilot_energy"],
                pilot_correlation_lowering=row["pilot_correlation_lowering"],
                excess_pilot_energy_ha=excess,
                remaining_pt2_ha=rem_pt2,
                pilot_effective_rank=row["pilot_effective_rank"],
                pilot_condition_number=row["pilot_condition_number"],
                pilot_word_universe=row["pilot_word_universe"],
                pilot_max_element_support=row["pilot_max_element_support"],
                pilot_n_settings=row["pilot_n_settings"],
                pilot_variance_proxy=row["pilot_variance_proxy"],
                pilot_crawford_ratio=row["pilot_crawford_ratio"],
                predicted_pilot_shots=row["predicted_pilot_shots"],
                predicted_calibration_shots=row["predicted_calibration_shots"],
                predicted_total_shots=row["predicted_total_shots"],
                givens_rotations=row["givens_rotations"],
                preprocessing_seconds=row["preprocessing_seconds"],
                predicted_total_cost=float(total_cost),
                pilot_labels=row["pilot_labels"],
            )
        )

    best_idx = canonical_argmax(
        range(len(evaluations)),
        lambda idx: -evaluations[idx].predicted_total_cost,
        rtol=TIE_RTOL,
        atol=TIE_ATOL,
    )
    selected = evaluations[best_idx]
    return OrbitalSelectionResult(
        selected_name=selected.name,
        selected=selected,
        evaluations=tuple(evaluations),
        cost_model=model_cfg,
        total_preprocessing_seconds=float(time.perf_counter() - t_total),
    )


def run_adaptive_orbital_acase(
    data: FCIDump,
    *,
    candidates: Mapping[str, OrbitalBasis | np.ndarray] | None = None,
    dipole_integrals: np.ndarray | None = None,
    rdm1: np.ndarray | None = None,
    include_full_boys: bool = False,
    natural_source: str = "pilot_ci",
    cost_model: OrbitalCostModel | None = None,
    max_size: int = 8,
    acase_config: ACASEConfig | None = None,
    pool_builder: Callable[[Model], Sequence] | None = None,
    kernel: str = "auto",
) -> tuple[OrbitalSelectionResult, AdaptiveResult]:
    """Run Priority-1 orbital selection followed by A-CASE in the winning basis."""
    selection = select_orbital_basis(
        data,
        candidates=candidates,
        dipole_integrals=dipole_integrals,
        rdm1=rdm1,
        include_full_boys=include_full_boys,
        natural_source=natural_source,
        cost_model=cost_model,
        pool_builder=pool_builder,
        kernel=kernel,
    )
    model = selection.selected.model
    ref = DeterminantReference.from_program(model.reference)
    if pool_builder is None:
        pool = determinant_excitations(model.n, occupied_spin_orbitals(model), max_rank=2)
    else:
        pool = list(pool_builder(model))
    cfg = ACASEConfig(max_size=max_size) if acase_config is None else acase_config
    adaptive = run_acase(
        ref,
        model.hamiltonian,
        pool,
        config=cfg,
        kernel=kernel,
    )
    return selection, adaptive


__all__ = [
    "ORBITAL_SELECTION_SCHEMA",
    "OrbitalCandidateEvaluation",
    "OrbitalCostModel",
    "OrbitalSelectionResult",
    "canonical_orbital_basis",
    "default_orbital_candidates",
    "edmiston_ruedenberg_basis",
    "fast_model_from_fcidump",
    "foster_boys_basis",
    "molecular_orbital_candidates",
    "mp2_natural_orbital_basis",
    "natural_orbital_basis_from_rdm1",
    "pilot_ci_natural_orbital_basis",
    "rotate_fcidump",
    "run_adaptive_orbital_acase",
    "select_orbital_basis",
]
