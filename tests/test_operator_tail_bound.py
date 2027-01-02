"""Exact operator-space generalization of the determinant tail bound (Priority 2)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from clifford_qc import PauliWord
from clifford_qc.backends import ExactMVBackend, SectorStatevectorBackend
from clifford_qc.models import hubbard, tfim
from clifford_qc.reference_states import DeterminantReference
from clifford_qc.subspace import (
    OPERATOR_TAIL_BOUND_SCHEMA,
    SpectralReference,
    TAIL_BOUND_TRAJECTORY_SCHEMA,
    adaptive_tail_bound_trajectory,
    bank_tail_bound,
    commutator_response,
    determinant_excitations,
    occupied_spin_orbitals,
    operator_tail_bound,
    operator_tail_bound_from_gram,
    run_acase,
    tail_bound_trajectory,
)


def _random_hermitian(rng: np.random.Generator, dim: int) -> np.ndarray:
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    H = 0.5 * (A + A.conj().T)
    return H


def test_exact_two_sided_bracket_on_random_nonorthogonal_and_rank_deficient_subspaces():
    rng = np.random.default_rng(202701)
    for dim, m, duplicate in [(6, 3, False), (10, 5, True), (12, 4, False), (8, 6, True)]:
        H = _random_hermitian(rng, dim)
        spec = SpectralReference.from_matrix(H, source="random_hermitian")
        B = rng.normal(size=(dim, m)) + 1j * rng.normal(size=(dim, m))
        if duplicate:
            # Make last column an exact linear combination of the first two -> rank deficient S.
            B[:, -1] = 0.7 * B[:, 0] - 0.3j * B[:, 1]

        bound = operator_tail_bound(B, H, spectrum=spec)
        assert bound.bounds_satisfied
        assert bound.lower_bound - 1e-9 <= bound.energy_error <= bound.upper_bound + 1e-9
        assert bound.r_m == pytest.approx(bound.residual_weight)
        assert 0.0 <= bound.r_m <= 1.0
        assert bound.captured_weight == pytest.approx(1.0 - bound.r_m, abs=1e-12)
        if duplicate:
            assert bound.numerical_rank == m - 1
            assert bound.retained_rank == m - 1
        assert bound.ritz_ground_fidelity is not None
        assert bound.ritz_infidelity is not None
        # Cauchy-Schwarz: 1 - F_Ritz >= r_M always.
        assert bound.ritz_infidelity >= bound.r_m - 1e-10
        # Rayleigh-Ritz: E_Ritz <= <u|H|u> <= E_0 + Lambda * r_M.
        if bound.projected_ground_state_energy is not None:
            assert bound.ritz_energy <= bound.projected_ground_state_energy + 1e-10
            assert bound.projected_ground_state_energy - bound.ground_energy <= bound.upper_bound + 1e-9

        # Cross-check direct gram-matrix formula r_M = 1 - g^dagger S^+ g.
        S = B.conj().T @ B
        Hm = B.conj().T @ H @ B
        g = B.conj().T @ spec.ground_state
        from_gram = operator_tail_bound_from_gram(
            S,
            Hm,
            g,
            ground_energy=spec.ground_energy,
            first_excited_energy=spec.first_excited_energy,
            max_energy=spec.max_energy,
            source="gram_check",
        )
        assert from_gram.r_m == pytest.approx(bound.r_m, abs=1e-10)
        assert from_gram.ritz_energy == pytest.approx(bound.ritz_energy, abs=1e-10)
        assert from_gram.ritz_ground_fidelity == pytest.approx(bound.ritz_ground_fidelity, abs=1e-10)
        assert from_gram.bounds_satisfied
        payload = bound.as_dict()
        assert payload["schema"] == OPERATOR_TAIL_BOUND_SCHEMA
        assert payload["requires_ground_state_oracle"] is True
        json.dumps(payload, allow_nan=False)


def test_exact_invariance_under_invertible_column_transformations():
    rng = np.random.default_rng(77)
    H = _random_hermitian(rng, 10)
    spec = SpectralReference.from_matrix(H)
    B = rng.normal(size=(10, 4)) + 1j * rng.normal(size=(10, 4))
    T = np.array(
        [
            [2.0, -0.5, 0.3, 1.0],
            [0.1j, 1.5, -0.7, 0.2],
            [0.0, 0.4, 3.0, -0.5j],
            [-0.2, 0.1, 0.2, 0.8],
        ],
        dtype=complex,
    )
    b1 = operator_tail_bound(B, H, spectrum=spec)
    b2 = operator_tail_bound(B @ T, H, spectrum=spec)
    assert b1.full_span_residual_weight == pytest.approx(b2.full_span_residual_weight, abs=1e-12)
    assert b1.r_m == pytest.approx(b2.r_m, abs=1e-10)
    assert b1.ritz_energy == pytest.approx(b2.ritz_energy, abs=1e-10)
    assert b1.ritz_ground_fidelity == pytest.approx(b2.ritz_ground_fidelity, abs=1e-10)


def test_reduces_exactly_to_classical_determinant_tail_when_s_is_identity():
    rng = np.random.default_rng(99)
    H = _random_hermitian(rng, 8)
    spec = SpectralReference.from_matrix(H)
    chosen = [0, 2, 5]
    B = np.eye(8, dtype=complex)[:, chosen]
    bound = operator_tail_bound(B, H, spectrum=spec)
    expected_tail = float(1.0 - np.sum(np.abs(spec.ground_state[chosen]) ** 2))
    assert bound.condition_number == pytest.approx(1.0, abs=1e-12)
    assert bound.r_m == pytest.approx(expected_tail, abs=1e-12)
    assert bound.bounds_satisfied


def test_saturation_of_both_lower_and_upper_bounds():
    H = np.diag([0.0, 1.5, 4.0, 10.0]).astype(complex)
    spec = SpectralReference.from_matrix(H)
    theta = 0.35
    # Lower-bound saturation: state mixes only |psi_0> and |psi_1> -> E - E0 = Delta * r_M
    b_low = np.array([[math.cos(theta)], [math.sin(theta)], [0.0], [0.0]], dtype=complex)
    low = operator_tail_bound(b_low, H, spectrum=spec)
    assert low.r_m == pytest.approx(math.sin(theta) ** 2, abs=1e-12)
    assert low.energy_error == pytest.approx(low.lower_bound, abs=1e-12)
    assert low.lower_tightness_ratio == pytest.approx(1.0, abs=1e-11)
    assert low.effective_excitation_energy == pytest.approx(spec.spectral_gap, abs=1e-11)

    # Upper-bound saturation: state mixes only |psi_0> and |psi_max> -> E - E0 = Lambda * r_M
    b_hi = np.array([[math.cos(theta)], [0.0], [0.0], [math.sin(theta)]], dtype=complex)
    hi = operator_tail_bound(b_hi, H, spectrum=spec)
    assert hi.r_m == pytest.approx(math.sin(theta) ** 2, abs=1e-12)
    assert hi.energy_error == pytest.approx(hi.upper_bound, abs=1e-12)
    assert hi.upper_tightness_ratio == pytest.approx(1.0, abs=1e-11)
    assert hi.effective_excitation_energy == pytest.approx(spec.spectral_width, abs=1e-11)

    # Exact containment (r_M = 0) and full orthogonality (r_M = 1)
    b_exact = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=complex)
    ex = operator_tail_bound(b_exact, H, spectrum=spec)
    assert ex.r_m == pytest.approx(0.0, abs=1e-12)
    assert ex.energy_error == pytest.approx(0.0, abs=1e-12)
    assert ex.effective_excitation_energy is None
    assert ex.bounds_satisfied

    b_orth = np.array([[0.0], [1.0], [0.0], [0.0]], dtype=complex)
    orth = operator_tail_bound(b_orth, H, spectrum=spec)
    assert orth.r_m == pytest.approx(1.0, abs=1e-12)
    assert orth.projected_ground_state_energy is None
    assert orth.bounds_satisfied


def test_conditioning_truncation_isolates_truncation_weight_loss():
    H = np.diag([0.0, 1.0, 3.0, 6.0]).astype(complex)
    spec = SpectralReference.from_matrix(H)
    # Column 0 is pure excited |psi_1>; column 1 adds a tiny 1e-3 admixture of |psi_0>.
    # With tau_s = 1e-2 the near-null overlap mode carrying |psi_0> is dropped!
    eps = 1e-3
    B = np.array(
        [
            [0.0, eps],
            [1.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=complex,
    )
    truncated = operator_tail_bound(B, H, spectrum=spec, tau_s=1e-2)
    untruncated = operator_tail_bound(B, H, spectrum=spec, tau_s=1e-12)
    assert untruncated.retained_rank == 2
    assert untruncated.r_m == pytest.approx(0.0, abs=1e-10)
    assert truncated.retained_rank == 1
    assert truncated.full_span_residual_weight == pytest.approx(0.0, abs=1e-10)
    assert truncated.r_m > 0.99
    assert truncated.truncation_weight_loss == pytest.approx(
        truncated.r_m - truncated.full_span_residual_weight, abs=1e-12
    )
    assert truncated.bounds_satisfied


def test_refuses_degenerate_ground_state_and_nonzero_ridge():
    H_deg = np.diag([0.0, 0.0, 2.0, 3.0]).astype(complex)
    with pytest.raises(ValueError, match="degenerate"):
        SpectralReference.from_matrix(H_deg)

    H = np.diag([0.0, 1.0, 2.0]).astype(complex)
    B = np.eye(3, dtype=complex)[:, :2]
    S = B.conj().T @ B
    Hm = B.conj().T @ H @ B
    g = B.conj().T @ np.array([1.0, 0.0, 0.0], dtype=complex)
    from clifford_qc.subspace.linalg import solve_projected

    ridged = solve_projected(S, Hm, overlap_ridge=0.05)
    with pytest.raises(ValueError, match="overlap_ridge"):
        operator_tail_bound_from_gram(
            S,
            Hm,
            g,
            ground_energy=0.0,
            first_excited_energy=1.0,
            max_energy=2.0,
            ritz_result=ridged,
        )


def test_bank_and_adaptive_trajectory_dense_and_sector():
    # Dense full-space non-orthogonal A-CASE on 4-qubit TFIM
    model = tfim(4, J=1.0, h=1.0)
    rho = ExactMVBackend().state(model.reference, ())
    # Mix identity with non-orthogonal commutator response
    words = [PauliWord.from_label(lbl) for lbl in ("XIII", "IXII", "ZZII", "IZZI", "IIZZ")]
    comm_pool = commutator_response(model.hamiltonian, words)
    run = run_acase(rho, model.hamiltonian, comm_pool, max_size=4)
    tb = bank_tail_bound(run.bank, run.indices)
    assert tb.bounds_satisfied
    assert tb.ritz_energy == pytest.approx(run.energy, abs=1e-10)
    traj = adaptive_tail_bound_trajectory(run)
    assert traj.all_bounds_satisfied
    assert traj.as_dict()["schema"] == TAIL_BOUND_TRAJECTORY_SCHEMA
    # Residual weights along nested unregularized growth must be non-increasing.
    for prev, nxt in zip(traj.residual_weights, traj.residual_weights[1:]):
        assert nxt <= prev + 1e-10

    # Sector-space A-CASE on 2-site Hubbard cluster (4 qubits, N=2, Sz=0)
    pytest.importorskip("scipy")
    hub = hubbard(2, t=1.0, U=4.0)
    sec = SectorStatevectorBackend(hub.n, hub.metadata["n_electrons"], hub.metadata["sz"])
    ref = DeterminantReference.from_program(hub.reference)
    occ = occupied_spin_orbitals(hub)
    excs = determinant_excitations(hub.n, occ, max_rank=2)
    hub_run = run_acase(ref, hub.hamiltonian, excs, max_size=3)
    sec_tb = bank_tail_bound(hub_run.bank, hub_run.indices, sector=sec)
    assert sec_tb.bounds_satisfied
    assert sec_tb.ritz_energy == pytest.approx(hub_run.energy, abs=1e-10)
    sec_traj = adaptive_tail_bound_trajectory(hub_run, sector=sec)
    assert sec_traj.all_bounds_satisfied
    assert sec_traj.steps[-1].r_m == pytest.approx(0.0, abs=1e-10)
    assert sec_traj.steps[-1].ritz_ground_fidelity == pytest.approx(1.0, abs=1e-10)


def test_tail_bound_trajectory_matrix_api():
    H = np.diag([-2.0, -1.0, 0.5, 3.0, 5.0]).astype(complex)
    B = np.array(
        [
            [0.5, 0.4, 0.8],
            [0.7, -0.2, 0.1],
            [0.3, 0.8, -0.3],
            [0.4, 0.1, 0.2],
            [0.1, -0.3, 0.4],
        ],
        dtype=complex,
    )
    traj = tail_bound_trajectory(B, H, prefix_sizes=(1, 2, 3))
    assert len(traj.steps) == 3
    assert traj.all_bounds_satisfied
    assert traj.residual_weights[0] >= traj.residual_weights[1] - 1e-12
    assert traj.residual_weights[1] >= traj.residual_weights[2] - 1e-12
    assert traj.energy_errors[0] >= traj.energy_errors[1] - 1e-12
    assert traj.energy_errors[1] >= traj.energy_errors[2] - 1e-12


def test_ritz_result_retains_solved_subspace_and_rejects_incompatible_cutoffs():
    from clifford_qc.subspace.linalg import solve_projected

    # Exact counterexample from PR review: rank-1 solve at tau_s=0.001 drops the
    # small overlap mode carrying |psi_0>, leaving Ritz error ~0.999975 Ha.
    B = np.array([[0.0, 0.01], [1.0, 1.0]], dtype=complex)
    H = np.diag([0.0, 1.0]).astype(complex)
    S = B.conj().T @ B
    Hm = B.conj().T @ H @ B
    g = B.conj().T @ np.array([1.0, 0.0], dtype=complex)

    solved = solve_projected(S, Hm, tau_s=0.001)
    assert solved.effective_rank == 1

    # Passing ritz_result without repeating tau_s must derive the projector from solved.
    tb = operator_tail_bound_from_gram(
        S,
        Hm,
        g,
        ground_energy=0.0,
        first_excited_energy=1.0,
        max_energy=1.0,
        ritz_result=solved,
    )
    assert tb.retained_rank == 1
    assert tb.numerical_rank == 2
    assert tb.bounds_satisfied is True
    assert tb.energy_error == pytest.approx(solved.ground_energy, abs=1e-12)
    assert tb.energy_error == pytest.approx(0.999975, abs=1e-4)
    assert tb.lower_bound == pytest.approx(tb.energy_error, abs=1e-12)
    assert tb.upper_bound == pytest.approx(tb.energy_error, abs=1e-12)
    assert tb.truncation_weight_loss > 0.99

    # Repeating a compatible cutoff reproduces the exact same rank-1 bracket.
    tb_repeat = operator_tail_bound_from_gram(
        S,
        Hm,
        g,
        ground_energy=0.0,
        first_excited_energy=1.0,
        max_energy=1.0,
        tau_s=0.001,
        ritz_result=solved,
    )
    assert tb_repeat.retained_rank == 1
    assert tb_repeat.r_m == pytest.approx(tb.r_m, abs=1e-12)
    assert tb_repeat.bounds_satisfied is True

    # Explicit incompatible truncation settings must be rejected.
    with pytest.raises(ValueError, match="disagrees with supplied ritz_result"):
        operator_tail_bound_from_gram(
            S,
            Hm,
            g,
            ground_energy=0.0,
            first_excited_energy=1.0,
            max_energy=1.0,
            tau_s=1e-10,
            ritz_result=solved,
        )

    # Also works when solved used overlap_noise_floor without repeating cutoffs.
    solved_nf = solve_projected(S, Hm, overlap_noise_floor=0.001)
    tb_nf = operator_tail_bound_from_gram(
        S,
        Hm,
        g,
        ground_energy=0.0,
        first_excited_energy=1.0,
        max_energy=1.0,
        ritz_result=solved_nf,
    )
    assert tb_nf.retained_rank == 1
    assert tb_nf.r_m == pytest.approx(tb.r_m, abs=1e-12)
    assert tb_nf.bounds_satisfied is True

    # Passing a ritz_result solved for a different Hamiltonian must be rejected.
    with pytest.raises(ValueError, match="disagrees with projected_hamiltonian"):
        operator_tail_bound_from_gram(
            S,
            Hm + 0.5 * S,
            g,
            ground_energy=0.0,
            first_excited_energy=1.0,
            max_energy=1.0,
            ritz_result=solved,
        )

