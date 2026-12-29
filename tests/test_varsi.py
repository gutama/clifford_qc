"""Unit and mathematical property tests for symplectic VarSI, repacking, and ratio grouping."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clifford_qc.backends import FiniteShotBackend
from clifford_qc.ir import PauliWord
from clifford_qc.measurement import (
    DeterminantCovariance,
    EmpiricalCovariance,
    ExactMVCovariance,
    GroupedWordCache,
    HistogramCovariance,
    IdentityCovariance,
    NoiseGatePolicy,
    SparseDictionaryCovariance,
    StatevectorCovariance,
    SymplecticGroup,
    adhoc_repack,
    block_wise_commute,
    compile_block_measurement_plan,
    evaluate_grouping_objective,
    posthoc_repack,
    qwc_groups,
    ratio_influence_coefficients,
    select_grouping_candidate,
    varsi_partition,
)
from clifford_qc.dense_reference import density_from_statevector
from clifford_qc.measurement.compiled import CompiledMeasurementSampler
from clifford_qc.models.lattice import hubbard
from clifford_qc.multivector import label_to_code
from clifford_qc.states import bell_density


def _all_pairwise_block_commute(n: int, codes: list[int], group: tuple[int, ...], k: int) -> bool:
    for a_i in range(len(group)):
        wa = PauliWord(n, codes[group[a_i]])
        for b_i in range(a_i + 1, len(group)):
            wb = PauliWord(n, codes[group[b_i]])
            if not block_wise_commute(wa, wb, k):
                return False
    return True


@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_symplectic_group_matches_pairwise_commutativity_through_add_and_remove(block_size):
    n = 4
    rng = np.random.default_rng(1234 + block_size)
    all_codes = [c for c in range(1, 1 << (2 * n))]
    sg = SymplecticGroup(n, block_size)
    members: list[int] = []

    for step in range(40):
        # Randomly try to add 15 candidates or remove an existing member
        if members and step % 4 == 3:
            drop_idx = members.pop(int(rng.integers(len(members))))
            sg.remove(drop_idx)
        else:
            cand = int(rng.choice(all_codes))
            if cand in members:
                continue
            expected = all(
                block_wise_commute(PauliWord(n, cand), PauliWord(n, m), block_size)
                for m in members
            )
            assert sg.is_compatible(cand) is expected
            if expected:
                sg.add(cand, cand)
                members.append(cand)
        assert sg.generator_count <= n
        # Exhaustive probe against 32 random words
        for probe in rng.choice(all_codes, size=32, replace=False):
            expected = all(
                block_wise_commute(PauliWord(n, int(probe)), PauliWord(n, m), block_size)
                for m in members
            )
            assert sg.is_compatible(int(probe)) is expected


def test_two_term_negative_covariance_analytic_identity():
    """Verify exact Section 3.2 formula: Var(P1 + P2) = 2 + 2*rho vs 4.00 separately."""
    n = 2
    c1 = label_to_code("ZI")
    c2 = label_to_code("IZ")
    codes = [c1, c2]
    target = {c1: 1.0, c2: 1.0}
    cov = SparseDictionaryCovariance(
        means={c1: 0.0, c2: 0.0},
        pair_covariances={(c1, c1): 1.0, (c2, c2): 1.0, (c1, c2): -0.5},
    )
    j_sep, _, _ = evaluate_grouping_objective(codes, [[0], [1]], target, cov)
    j_tog, _, _ = evaluate_grouping_objective(codes, [[0, 1]], target, cov)
    assert math.isclose(j_sep, 4.0, rel_tol=1e-12)
    assert math.isclose(j_tog, 1.0, rel_tol=1e-12)  # 75% ideal reduction

    # Refinement starting from separated groups must merge them to achieve J = 1.0
    res = varsi_partition(n, codes, 2, target, cov, variant="varsi_r")
    assert math.isclose(res.objective, 1.0, rel_tol=1e-12)
    assert res.n_settings == 1


def test_varsi_relocation_separates_positive_from_negative_covariance():
    """Three mutually commuting words where moving P2 to negative-cov partner cuts J."""
    n = 3
    c1, c2, c3 = label_to_code("ZII"), label_to_code("IZI"), label_to_code("IIZ")
    # Also add an anticommuting word to force two groups in SI
    c4 = label_to_code("XII")
    codes = [c1, c2, c3, c4]
    # c1 anticommutes with c4; c2 and c3 commute with both c1 and c4
    # Give c4 large coeff so SI places {c4, c2, c3} and {c1}, whereas c2 has strong
    # negative covariance with c1 and positive covariance with c4!
    target = {c4: 2.0, c1: 1.9, c2: 1.8, c3: 0.5}
    cov = SparseDictionaryCovariance(
        means={c1: 0.0, c2: 0.0, c3: 0.0, c4: 0.0},
        pair_covariances={
            (c1, c1): 1.0,
            (c2, c2): 1.0,
            (c3, c3): 1.0,
            (c4, c4): 1.0,
            (c1, c2): -0.9,
            (c4, c2): +0.9,
            (c4, c3): -0.3,
        },
    )
    si = varsi_partition(n, codes, 3, target, cov, variant="si")
    vr = varsi_partition(n, codes, 3, target, cov, variant="varsi_r")
    assert vr.objective < si.objective - 1e-6
    assert vr.moves_accepted >= 1


def test_covariance_providers_exact_parity():
    """ExactMVCovariance, StatevectorCovariance, and DeterminantCovariance agree."""
    n = 4
    # Correlated 2-determinant superposition |1010> + 0.5 |0101>
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0b1010] = math.sqrt(0.8)
    psi[0b0101] = math.sqrt(0.2)
    rho = density_from_statevector(psi)
    mv_cov = ExactMVCovariance(rho)
    sv_cov = StatevectorCovariance(psi, n)

    test_codes = [
        label_to_code("ZIII"),
        label_to_code("IZII"),
        label_to_code("ZZII"),
        label_to_code("XXXX"),
        label_to_code("YYYY"),
        label_to_code("XXYY"),
    ]
    for c in test_codes:
        assert math.isclose(mv_cov.mean(c), sv_cov.mean(c), abs_tol=1e-12)
        assert math.isclose(mv_cov.variance(c), sv_cov.variance(c), abs_tol=1e-12)
    for i, ca in enumerate(test_codes):
        for cb in test_codes[i:]:
            if block_wise_commute(PauliWord(n, ca), PauliWord(n, cb), n):
                assert math.isclose(mv_cov.covariance(ca, cb), sv_cov.covariance(ca, cb), abs_tol=1e-12)

    # Computational basis state: DeterminantCovariance matches StatevectorCovariance exactly
    bitstring = 0b1100
    psi_det = np.zeros(1 << n, dtype=np.complex128)
    psi_det[bitstring] = 1.0
    det_cov = DeterminantCovariance(n, bitstring)
    sv_det = StatevectorCovariance(psi_det, n)
    for i, ca in enumerate(test_codes):
        assert math.isclose(det_cov.mean(ca), sv_det.mean(ca), abs_tol=1e-12)
        for cb in test_codes[i:]:
            if block_wise_commute(PauliWord(n, ca), PauliWord(n, cb), n):
                assert math.isclose(det_cov.covariance(ca, cb), sv_det.covariance(ca, cb), abs_tol=1e-12)


def test_empirical_and_histogram_covariance_match_population():
    """EmpiricalCovariance and HistogramCovariance recover exact means/covariances."""
    n = 3
    psi = np.zeros(1 << n, dtype=np.complex128)
    psi[0b101] = math.sqrt(0.7)
    psi[0b010] = math.sqrt(0.3)
    rho = density_from_statevector(psi)
    codes = [label_to_code("ZII"), label_to_code("IZI"), label_to_code("ZZI"), label_to_code("XXX")]
    plan = compile_block_measurement_plan(n, codes, 3, method="graph_state")

    # Population histogram covariance (exact probabilities * large N)
    exact_cov = ExactMVCovariance(rho)
    sampler = CompiledMeasurementSampler(seed=7)
    batch = sampler.sample_from_state(rho, plan.settings, 20000)
    cache = GroupedWordCache(n)
    cache.add_batch(batch)
    emp = EmpiricalCovariance(cache)

    for c in codes:
        assert abs(emp.mean(c) - exact_cov.mean(c)) < 0.03
    assert abs(emp.covariance(codes[0], codes[1]) - exact_cov.covariance(codes[0], codes[1])) < 0.04

    # Exact population histogram via HistogramCovariance (zero sampling noise)
    hist = np.zeros((1, 1 << n), dtype=float)
    hist[0, 0b101] = 7000.0
    hist[0, 0b010] = 3000.0
    hcov = HistogramCovariance(
        n,
        hist,
        setting_codes=[[codes[0], codes[1], codes[2]]],
        setting_masks=[[0b100, 0b010, 0b110]],
        setting_signs=[[1.0, 1.0, 1.0]],
    )
    assert math.isclose(hcov.mean(codes[0]), exact_cov.mean(codes[0]), abs_tol=1e-12)
    assert math.isclose(hcov.covariance(codes[0], codes[1]), exact_cov.covariance(codes[0], codes[1]), abs_tol=1e-3)


def test_ratio_influence_coefficients_exact_differential():
    """O_eff = O_R/D - (R/D^2) O_D matches exact finite difference of s + <O_R>/<O_D>."""
    c1, c2, c3 = label_to_code("ZI"), label_to_code("IZ"), label_to_code("XX")
    o_r = {c1: 1.2, c2: -0.5, c3: 0.4}
    o_d = {c1: 0.3, c2: 0.8}
    r_val, d_val = 0.25, 1.4
    o_eff = ratio_influence_coefficients(o_r, o_d, r_val, d_val, source="pilot")

    eps = 1e-7
    for c in (c1, c2, c3):
        dr = o_r.get(c, 0.0)
        dd = o_d.get(c, 0.0)
        fd = ((r_val + eps * dr) / (d_val + eps * dd) - (r_val - eps * dr) / (d_val - eps * dd)) / (2 * eps)
        assert math.isclose(o_eff.get(c, 0.0), fd, rel_tol=1e-7, abs_tol=1e-9)

    with pytest.raises(ValueError, match="denominator_floor"):
        ratio_influence_coefficients(o_r, o_d, r_val, 1e-9)
    with pytest.raises(ValueError, match="source"):
        ratio_influence_coefficients(o_r, o_d, r_val, d_val, source="unknown")


@pytest.mark.parametrize("block_size", [1, 2, 4])
def test_all_varsi_variants_and_repacking_on_hubbard_4q(block_size):
    """Run SI, VarSI-O, VarSI-R, VarSI-OR, VarSI-G, post-hoc & ad-hoc repacking on 4q Hubbard."""
    model = hubbard(2, t=1.0, U=4.0, periodic=False)
    h_terms = {int(c): float(v.real) for c, v in model.hamiltonian.terms.items() if c != 0 and abs(v) > 1e-12}
    codes = sorted(h_terms)
    n = 4
    # Correlated reference state
    rng = np.random.default_rng(42)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    cov = StatevectorCovariance(psi, n)

    results = {}
    for var in ("si", "varsi_o", "varsi_r", "varsi_or", "varsi_g"):
        res = varsi_partition(n, codes, block_size, h_terms, cov, variant=var, max_sweeps=15)
        results[var] = res
        # Valid disjoint partition covering every word once
        flat = [i for grp in res.groups for i in grp]
        assert sorted(flat) == list(range(len(codes)))
        for grp in res.groups:
            assert _all_pairwise_block_commute(n, codes, grp, block_size)
        assert math.isclose(sum(res.shot_shares), 1.0, abs_tol=1e-12)

    # Monotonic refinement guarantees
    assert results["varsi_r"].objective <= results["si"].objective + 1e-11
    assert results["varsi_or"].objective <= results["varsi_o"].objective + 1e-11

    # Repacking checks
    ph = posthoc_repack(n, codes, block_size, results["varsi_or"].groups, h_terms, cov)
    ah = adhoc_repack(n, codes, block_size, results["varsi_or"].groups, h_terms, cov, max_passes=3)
    assert ph.n_settings == results["varsi_or"].n_settings
    assert ah.n_settings == results["varsi_or"].n_settings
    assert ah.mean_multiplicity >= 1.0
    for grp in ph.groups:
        assert _all_pairwise_block_commute(n, codes, grp, block_size)
    for grp in ah.groups:
        assert _all_pairwise_block_commute(n, codes, grp, block_size)

    # Portfolio selector picks the true minimum across candidates
    sel = select_grouping_candidate(n, codes, block_size, h_terms, cov, cov)
    assert sel.validation_objectives[sel.winner_name] == min(sel.validation_objectives.values())


def test_varsi_respects_noise_gate_and_gate_cost_weight():
    model = hubbard(2, t=1.0, U=4.0, periodic=False)
    h_terms = {int(c): float(v.real) for c, v in model.hamiltonian.terms.items() if c != 0 and abs(v) > 1e-12}
    codes = sorted(h_terms)
    n = 4
    gate = NoiseGatePolicy(two_qubit_error=0.02, max_relative_bias=0.05)  # max 2 two-qubit gates
    cov = IdentityCovariance()
    res = varsi_partition(
        n,
        codes,
        4,
        h_terms,
        cov,
        variant="varsi_or",
        noise_gate=gate,
        gate_cost_weight=0.1,
    )
    plan = compile_block_measurement_plan(n, codes, 4, groups=res.groups, method="graph_state")
    for grp, resource in zip(plan.groups, plan.resources, strict=True):
        if len(grp) > 1:
            assert gate.admits(resource, n)


def test_selector_ranks_with_gate_cost_weight():
    n = 4
    rng = np.random.default_rng(0)
    for _ in range(8):
        codes = list(dict.fromkeys(int(c) for c in rng.integers(1, 4**n, 25)))
        cov = StatevectorCovariance(rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n), n)
        target = {c: float(rng.normal()) for c in codes}
        sel = select_grouping_candidate(n, codes, n, target, cov, gate_cost_weight=1.0)
        for name, cand in sel.candidates.items():
            assert math.isclose(sel.validation_objectives[name], cand.objective, rel_tol=1e-9)
        assert sel.winner.objective <= min(c.objective for c in sel.candidates.values()) + 1e-9


@pytest.mark.parametrize("targets", [[], [{}], {}])
def test_empty_targets_have_zero_objective(targets):
    codes = [label_to_code("ZI"), label_to_code("IZ"), label_to_code("XX")]
    res = varsi_partition(2, codes, 2, targets, IdentityCovariance())
    assert res.objective == 0.0
    assert sorted(i for grp in res.groups for i in grp) == [0, 1, 2]


def test_empirical_covariance_reads_words_the_partition_did_not_assign():
    words = [PauliWord.from_label("ZI"), PauliWord.from_label("IZ")]
    cache = GroupedWordCache(2)
    cache.add_batch(FiniteShotBackend(seed=1).sample_grouped_from_state(bell_density(), qwc_groups(words), 4000))
    emp = EmpiricalCovariance(cache)
    zz = label_to_code("ZZ")
    assert emp.mean(zz) == 1.0
    assert emp.variance(zz) < 1e-3
    assert abs(emp.covariance(zz, words[0].code)) < 1e-12
    assert emp.variance(label_to_code("XX")) == 1.0  # not readable in this basis
