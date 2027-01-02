"""Adaptive orbital selection preprocessing stage (Priority 1)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from clifford_qc.models import (
    FCIDump,
    ORBITAL_SELECTION_SCHEMA,
    OrbitalCostModel,
    default_orbital_candidates,
    fast_model_from_fcidump,
    foster_boys_basis,
    model_from_fcidump,
    molecular_orbital_candidates,
    mp2_natural_orbital_basis,
    natural_orbital_basis_from_rdm1,
    pilot_ci_natural_orbital_basis,
    rotate_fcidump,
    run_adaptive_orbital_acase,
    select_orbital_basis,
)


def _synthetic_fcidump(n_orb: int = 4, n_elec: int = 4, seed: int = 13) -> tuple[FCIDump, np.ndarray]:
    """Build a valid restricted chemist FCIDump + synthetic dipole matrices (NumPy-only)."""
    rng = np.random.default_rng(seed)
    # Tight-binding + moderate Coulomb repulsion mimicking a stretched 4-site chain.
    h1 = np.zeros((n_orb, n_orb), dtype=float)
    for i in range(n_orb):
        h1[i, i] = -0.5 + 0.15 * (i % 2)
    for i in range(n_orb - 1):
        t = -0.35 if i % 2 == 0 else -0.10
        h1[i, i + 1] = h1[i + 1, i] = t

    h2 = np.zeros((n_orb, n_orb, n_orb, n_orb), dtype=float)
    for i in range(n_orb):
        h2[i, i, i, i] = 0.75
        for j in range(n_orb):
            if i != j:
                h2[i, i, j, j] = 0.25 / (1.0 + abs(i - j))
    # Rotate into a delocalized canonical Fock basis so localization has work to do.
    Q, _ = np.linalg.qr(rng.normal(size=(n_orb, n_orb)))
    raw = FCIDump(
        n_orbitals=n_orb,
        n_electrons=n_elec,
        ms2=0,
        one_body=h1,
        two_body=h2,
        core_energy=0.42,
        orbsym=(1,) * n_orb,
        isym=1,
        source_path="synthetic_h4",
        source_sha256="0" * 64,
    )
    # Dipole matrices in the site basis (localized centroids at z = 0, 1.5, 4.0, 5.5)
    z_pos = np.array([0.0, 1.5, 4.0, 5.5])[:n_orb]
    dip_site = np.zeros((3, n_orb, n_orb), dtype=float)
    dip_site[2] = np.diag(z_pos)
    dip_site[0] = 0.05 * (rng.normal(size=(n_orb, n_orb)))
    dip_site[0] = 0.5 * (dip_site[0] + dip_site[0].T)

    # Rotate both integrals and dipoles by Q (simulating delocalized starting MOs).
    rot_data = rotate_fcidump(raw, Q)
    dip_rot = np.einsum("pi,xij,qj->xpq", Q, dip_site, Q)
    return rot_data, dip_rot


def test_fast_model_from_fcidump_matches_reference_model_from_fcidump():
    data, _ = _synthetic_fcidump(4, 4, seed=7)
    ref_model = model_from_fcidump(data)
    fast_model = fast_model_from_fcidump(data)
    assert ref_model.n == fast_model.n
    diff = ref_model.hamiltonian.to_mv() - fast_model.hamiltonian.to_mv()
    max_diff = max((abs(v) for v in diff.terms.values()), default=0.0)
    assert max_diff < 1e-11
    assert ref_model.metadata["n_electrons"] == fast_model.metadata["n_electrons"]


def test_numpy_only_orbital_candidates_are_orthogonal_and_preserve_spectrum():
    data, dip = _synthetic_fcidump(4, 4, seed=19)
    cands = default_orbital_candidates(data, dipole_integrals=dip, include_full_boys=True)
    assert {"canonical", "boys", "boys_full", "natural"} <= set(cands)

    # Also test geometry-free fallback (Edmiston-Ruedenberg) and MP2 natural orbitals.
    cands_no_dip = default_orbital_candidates(data, natural_source="mp2")
    assert {"canonical", "edmiston_ruedenberg", "natural"} == set(cands_no_dip)
    assert cands["boys"].metadata["boys_objective_final"] >= (
        cands["boys"].metadata["boys_objective_initial"] - 1e-10
    )
    assert cands_no_dip["edmiston_ruedenberg"].metadata["er_objective_final"] >= (
        cands_no_dip["edmiston_ruedenberg"].metadata["er_objective_initial"] - 1e-10
    )

    from clifford_qc.dense_reference import to_matrix

    e_base = np.linalg.eigvalsh(to_matrix(fast_model_from_fcidump(data).hamiltonian.to_mv()))
    for name, basis in {**cands, "er": cands_no_dip["edmiston_ruedenberg"], "mp2_no": cands_no_dip["natural"]}.items():
        W = basis.matrix
        assert np.allclose(W @ W.T, np.eye(data.n_orbitals), atol=1e-11), name
        rotated = rotate_fcidump(data, basis)
        e_rot = np.linalg.eigvalsh(to_matrix(fast_model_from_fcidump(rotated).hamiltonian.to_mv()))
        assert np.allclose(e_rot, e_base, atol=1e-10), f"spectrum drifted under {name}"


def test_jacobi_foster_boys_escapes_exact_symmetry_saddle():
    # Two symmetric delocalized orbitals: (phi_L +/- phi_R)/sqrt(2) with centroids +/- 2.0.
    # In this delocalized basis R_pp = R_qq = 0, R_pq = 2.0 -> exact saddle for gradient methods!
    dip = np.zeros((3, 2, 2), dtype=float)
    dip[2] = np.array([[0.0, 2.0], [2.0, 0.0]])
    boys = foster_boys_basis(dip, mode="full")
    assert boys.metadata["boys_objective_initial"] == pytest.approx(0.0, abs=1e-12)
    assert boys.metadata["boys_objective_final"] == pytest.approx(8.0, abs=1e-10)
    W = boys.matrix
    R_rot = W @ dip[2] @ W.T
    assert abs(R_rot[0, 1]) < 1e-10
    assert sorted(np.diag(R_rot)) == pytest.approx([-2.0, 2.0], abs=1e-10)


def test_natural_orbital_basis_orders_occupations_descending():
    rdm1 = np.array([[0.2, 0.1, 0.0], [0.1, 1.8, 0.0], [0.0, 0.0, 1.95]])
    no = natural_orbital_basis_from_rdm1(rdm1)
    occs = no.metadata["natural_occupations"]
    assert occs[0] >= occs[1] >= occs[2]
    assert np.allclose(no.matrix @ no.matrix.T, np.eye(3), atol=1e-12)


def test_select_orbital_basis_numpy_only_end_to_end():
    data, dip = _synthetic_fcidump(4, 4, seed=23)
    sel, adaptive = run_adaptive_orbital_acase(
        data,
        dipole_integrals=dip,
        cost_model=OrbitalCostModel(pilot_size=4, target_accuracy_ha=1.6e-3),
        max_size=4,
    )
    assert sel.selected_name in {"canonical", "boys", "natural"}
    assert sel.selected is sel.evaluation(sel.selected_name)
    # Selection must pick the minimum predicted_total_cost candidate.
    min_cost = min(ev.predicted_total_cost for ev in sel.evaluations)
    assert sel.selected.predicted_total_cost == pytest.approx(min_cost, rel=1e-12)
    assert sel.total_preprocessing_seconds > 0.0
    assert adaptive.energy <= sel.selected.reference_energy + 1e-10

    payload = sel.as_dict()
    assert payload["schema"] == ORBITAL_SELECTION_SCHEMA
    assert payload["oracle_free"] is True
    json.dumps(payload, allow_nan=False)


def test_mp2_and_pilot_ci_natural_orbitals_physical_occupations():
    data, _ = _synthetic_fcidump(4, 4, seed=31)
    no_ci = pilot_ci_natural_orbital_basis(data)
    occs_ci = no_ci.metadata["natural_occupations"]
    assert all(-1e-9 <= n <= 2.0 + 1e-9 for n in occs_ci)
    assert sum(occs_ci) == pytest.approx(float(data.n_electrons), abs=1e-8)

    no_mp2 = mp2_natural_orbital_basis(data, level_shift=0.05)
    assert np.allclose(no_mp2.matrix @ no_mp2.matrix.T, np.eye(4), atol=1e-11)
    assert sum(no_mp2.metadata["natural_occupations"]) == pytest.approx(
        float(data.n_electrons), abs=1e-8
    )


def test_pyscf_stretched_molecule_candidates_and_selection():
    pytest.importorskip("pyscf")
    pytest.importorskip("scipy")
    from clifford_qc.backends import SectorStatevectorBackend
    from clifford_qc.subspace import SpectralReference

    base, cands, dip = molecular_orbital_candidates(
        "Li 0 0 0; H 0 0 3.0",
        occupied_indices=[0],
        active_indices=[1, 2, 3, 4],
        name_prefix="lih_stretch_test",
    )
    assert set(cands) == {"canonical", "boys", "natural"}
    sel = select_orbital_basis(
        base,
        candidates=cands,
        cost_model=OrbitalCostModel(pilot_size=6, target_accuracy_ha=1.6e-3),
    )
    # Exact singlet ground energy must be invariant across all three orbital bases.
    energies = []
    for ev in sel.evaluations:
        sec = SectorStatevectorBackend(
            ev.model.n, ev.model.metadata["n_electrons"], ev.model.metadata["sz"]
        )
        spec = SpectralReference.from_sector(sec, ev.model.hamiltonian, target_spin=0.0)
        energies.append(spec.ground_energy)
        # Variational pilot energy must never drop below exact singlet ground energy.
        assert ev.pilot_energy >= spec.ground_energy - 1e-8
    assert max(energies) - min(energies) < 1e-9
    # On stretched LiH CAS(4e,4o), natural orbitals have lower pilot cost than canonical & boys.
    assert sel.selected_name == "natural"


def test_pilot_ci_natural_orbitals_refuses_unavailable_explicit_spin():
    # 2-electron, 2-orbital synthetic fixture (M_S = 0):
    # with max_determinants=1, only the closed-shell singlet reference is retained.
    data_2e2o, _ = _synthetic_fcidump(2, 2, seed=5)
    singlet_1 = pilot_ci_natural_orbital_basis(data_2e2o, max_determinants=1, target_spin=0.0)
    assert singlet_1.metadata["source"] == "pilot_ci_trivial"
    assert singlet_1.metadata["target_spin"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="target_spin=1"):
        pilot_ci_natural_orbital_basis(data_2e2o, max_determinants=1, target_spin=1.0)

    # With the full SD space, triplet (S=1) IS available and distinct from singlet,
    # while quintet (S=2) is impossible for 2 electrons and must raise.
    triplet = pilot_ci_natural_orbital_basis(data_2e2o, max_determinants=16, target_spin=1.0)
    assert triplet.metadata["target_spin"] == pytest.approx(1.0)
    assert triplet.metadata["natural_occupations"] == pytest.approx([1.0, 1.0], abs=1e-8)
    with pytest.raises(ValueError, match="target_spin=2"):
        pilot_ci_natural_orbital_basis(data_2e2o, max_determinants=16, target_spin=2.0)

    # Trivial 1-orbital, 2-electron closed shell (len(all_dets) == 1):
    trivial = FCIDump(
        n_orbitals=1,
        n_electrons=2,
        ms2=0,
        one_body=np.array([[-1.0]]),
        two_body=np.array([[[[0.6]]]]),
        core_energy=0.0,
        orbsym=(1,),
        isym=1,
        source_path="trivial_2e1o",
        source_sha256="0" * 64,
    )
    ok_trivial = pilot_ci_natural_orbital_basis(trivial, target_spin=0.0)
    assert ok_trivial.metadata["source"] == "pilot_ci_trivial"
    with pytest.raises(ValueError, match="target_spin=1"):
        pilot_ci_natural_orbital_basis(trivial, target_spin=1.0)

