"""Unit tests for scalable covariance-optimal overlapping coefficient splitting."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from clifford_qc.measurement import (
    ReadoutCalibration,
    SplitDiagnostics,
    evaluate_readout_plan,
    optimize_coefficient_split,
    plan_readout_measurement,
    readout_moments,
)
from clifford_qc.measurement.calibrated_readout import (
    MAX_SPLIT_WORDS,
    ReadoutGroupMoments,
)
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace.sampled import SampledProjectedProvider
from benchmarks.noisy_readout_product import ProductReadoutSimulator


def _random_groups(
    rng: np.random.Generator,
    n_groups: int,
    n_words: int,
    n_qubits: int = 4,
    *,
    with_fixed_words: bool = True,
    rank_deficient: bool = False,
    with_jacobian: bool = False,
):
    """Build synthetic ReadoutGroupMoments with known overlaps and owners."""
    word_codes = list(range(1, n_words + 1))
    readers: list[list[int]] = [[] for _ in range(n_groups)]
    owners: dict[int, int] = {}
    for w in word_codes:
        g0 = int(rng.integers(0, n_groups))
        owners[w] = g0
        readers[g0].append(w)
        if not with_fixed_words or rng.random() < 0.7:
            n_extra = int(rng.integers(1, min(4, n_groups)))
            for g in rng.choice(n_groups, size=n_extra, replace=False):
                if int(g) != g0:
                    readers[int(g)].append(w)
    groups = []
    for g in range(n_groups):
        codes = tuple(sorted(set(readers[g])))
        assigned = tuple(w for w in codes if owners[w] == g)
        m = len(codes)
        if m == 0:
            continue
        if rank_deficient:
            # Sample covariance from fewer draws than block dimension.
            n_draws = max(2, m // 2)
            samples = rng.choice([-1.0, 1.0], size=(n_draws, m))
            centered = samples - samples.mean(axis=0, keepdims=True)
            cov = (centered.T @ centered) / max(1, n_draws - 1)
        else:
            a = rng.normal(size=(m, m))
            cov = (a @ a.T) / max(1, m)
        jac = rng.normal(scale=0.15, size=(m, 2 * n_qubits)) if with_jacobian else np.zeros((m, 2 * n_qubits))
        setting = SimpleNamespace(n=n_qubits, key=("g", g), assigned_word_codes=assigned)
        groups.append(
            ReadoutGroupMoments(
                setting=setting,
                shots=186,
                codes=codes,
                means=np.zeros(m),
                covariance=cov,
                jacobian=jac,
                ranges=np.full(m, 2.0),
                calibration_bias=np.zeros(m),
            )
        )
    return tuple(groups), word_codes


@pytest.mark.parametrize("backend", ["scipy_csr", "numpy_block"])
@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("ridge", [1e-3, 0.10])
def test_iterative_matches_dense_word_dual_exactly(backend, calibrated, ridge):
    if backend == "scipy_csr":
        pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(20261213 + int(calibrated) * 10 + (0 if backend == "scipy_csr" else 1))
    groups, words = _random_groups(
        rng, n_groups=14, n_words=60, n_qubits=4,
        with_fixed_words=True, rank_deficient=True, with_jacobian=calibrated,
    )
    targets = tuple(
        WordFunctional({w: float(rng.normal()) for w in words if rng.random() < 0.85}, 0.25)
        for _ in range(3)
    )
    counts = tuple(int(c) for c in rng.integers(2, 20000, size=len(groups)))
    cal = (
        ReadoutCalibration("ref", 1, (100, 120, 90, 110), (150, 130, 160, 140), 10000, 10000)
        if calibrated
        else None
    )

    dense = optimize_coefficient_split(
        groups, targets, counts, calibration=cal, ridge=ridge, solver="dense"
    )
    iterative = optimize_coefficient_split(
        groups, targets, counts, calibration=cal, ridge=ridge,
        solver="iterative", cg_backend=backend, cg_tol=1e-11,
    )

    assert dense.diagnostics is not None and dense.diagnostics.solver == "dense"
    assert isinstance(iterative.diagnostics, SplitDiagnostics)
    assert iterative.diagnostics.solver == "iterative"
    assert iterative.diagnostics.backend == backend
    assert iterative.diagnostics.converged is True
    assert iterative.diagnostics.ridge == pytest.approx(ridge)
    assert iterative.diagnostics.max_conservation_error < 1e-12
    assert iterative.diagnostics.dual_lower_bound <= iterative.optimal_proxy + 1e-12
    assert iterative.diagnostics.relative_duality_gap < 1e-9

    assert iterative.assigned_proxy == pytest.approx(dense.assigned_proxy, rel=1e-12, abs=1e-12)
    assert iterative.optimal_proxy == pytest.approx(dense.optimal_proxy, rel=1e-10, abs=1e-10)
    assert iterative.optimal_proxy <= iterative.assigned_proxy + 1e-12
    for w_it, w_de in zip(iterative.weights, dense.weights, strict=True):
        np.testing.assert_allclose(w_it, w_de, rtol=1e-6, atol=1e-7)


def test_scales_past_dense_word_and_variable_caps():
    rng = np.random.default_rng(7711)
    n_words = MAX_SPLIT_WORDS + 352  # 2,400 active words > 2,048 cap
    n_groups = 120
    # Build banded overlapping groups so total alternate readers > 16,384.
    word_codes = list(range(1, n_words + 1))
    words_per_group = n_words // n_groups  # 20 assigned per group
    groups = []
    for g in range(n_groups):
        assigned = word_codes[g * words_per_group : (g + 1) * words_per_group]
        # Read 8 neighboring blocks too -> ~160 alternate readers/group -> ~19,200 L > 16,384.
        extra: list[int] = []
        for offset in range(1, 9):
            h = (g + offset) % n_groups
            extra.extend(word_codes[h * words_per_group : (h + 1) * words_per_group])
        codes = tuple(sorted(set(assigned) | set(extra)))
        m = len(codes)
        # Low-rank correlated sample covariance (strong off-diagonal cancellations).
        factors = rng.normal(size=(40, m))
        cov = (factors.T @ factors) / 39.0
        setting = SimpleNamespace(n=4, key=("big", g), assigned_word_codes=tuple(assigned))
        groups.append(
            ReadoutGroupMoments(
                setting=setting,
                shots=186,
                codes=codes,
                means=np.zeros(m),
                covariance=cov,
                jacobian=np.zeros((m, 8)),
                ranges=np.full(m, 2.0),
                calibration_bias=np.zeros(m),
            )
        )
    groups_t = tuple(groups)
    targets = (
        WordFunctional({w: float(rng.normal()) for w in word_codes}, 0.0),
        WordFunctional({w: float(rng.normal(scale=0.05)) for w in word_codes[:200]}, 1.0),
    )
    counts = tuple(int(c) for c in rng.integers(20, 5000, size=n_groups))

    with pytest.raises(ValueError, match="declared variable cap"):
        optimize_coefficient_split(groups_t, targets, counts, ridge=0.10)
    with pytest.raises(ValueError, match="dense word-dual split exceeds"):
        optimize_coefficient_split(
            groups_t, targets, counts, ridge=0.10, max_variables=None, solver="dense"
        )
    with pytest.raises(ValueError, match="bias-aware word-dual split exceeds"):
        optimize_coefficient_split(
            groups_t, targets, counts, ridge=0.10, max_variables=None,
            bias_weight=1.0, gate_bias={g.setting.key: 0.01 for g in groups_t},
        )

    split = optimize_coefficient_split(
        groups_t, targets, counts, ridge=0.10, max_variables=None, solver="auto"
    )
    assert split.variables > 16384
    assert split.diagnostics is not None
    assert split.diagnostics.solver == "iterative"
    assert split.diagnostics.active_words == n_words
    assert split.diagnostics.converged is True
    assert split.diagnostics.max_conservation_error < 1e-11
    assert split.diagnostics.relative_duality_gap < 1e-9
    assert split.optimal_proxy < split.assigned_proxy


def test_non_convergence_raises_explicitly():
    rng = np.random.default_rng(999)
    groups, words = _random_groups(rng, n_groups=10, n_words=40, rank_deficient=True)
    targets = (WordFunctional({w: float(rng.normal()) for w in words}),)
    counts = (100,) * len(groups)
    with pytest.raises(ArithmeticError, match="did not converge"):
        optimize_coefficient_split(
            groups, targets, counts, ridge=1e-3, solver="iterative",
            cg_max_iterations=1, cg_tol=1e-12,
        )


def test_plan_readout_measurement_plumbs_ridge_and_solver():
    state = np.array([0.8, 0.0, 0.0, 0.6], dtype=complex)
    sim = ProductReadoutSimulator(state, 2, [0.0, 0.0], [0.0, 0.0])
    ref = PreparedSampledReference(2, "ridge-plumb", sim.draw)
    eye = MV.scalar(2, 1)
    h = MV.from_terms(2, {"ZI": 0.5, "IZ": -0.3, "XX": 0.4, "YY": -0.2, "ZZ": 0.3})
    g1 = eye + 0.3 * MV.from_terms(2, {"XX": 1.0}) + 0.2 * MV.from_terms(2, {"ZI": 1.0})
    provider = SampledProjectedProvider(ref, h, [("I", eye), ("g1", g1)], block_size=2)
    pilot_obs = provider.reference.sample(provider.plan.settings, 500, seed=101)
    moments = readout_moments(provider.plan.settings, pilot_obs, None, include_overlaps=True)
    targets = provider.session.entry_functionals()

    plan_low = plan_readout_measurement(
        moments, targets, 4000, split=True, ridge=1e-3, solver="iterative", max_variables=None
    )
    plan_high = plan_readout_measurement(
        moments, targets, 4000, split=True, ridge=0.10, solver="iterative", max_variables=None
    )
    assert plan_low.split.diagnostics is not None and plan_low.split.diagnostics.ridge == pytest.approx(1e-3)
    assert plan_high.split.diagnostics is not None and plan_high.split.diagnostics.ridge == pytest.approx(0.10)
    assert plan_high.split.diagnostics.converged is True

    fresh = provider.reference.sample(plan_high.settings, plan_high.counts, seed=102)
    ev = evaluate_readout_plan(plan_high, fresh)
    assert np.all(np.isfinite(ev.means))
    assert np.all(np.isfinite(ev.intervals))


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e4])
def test_gap_tracks_objective_units_and_relative_error(scale):
    from clifford_qc.measurement._scalable_split import duality_gaps

    dual, absolute, relative = duality_gaps(scale, 0.75 * scale)
    assert dual == 0.75 * scale
    assert absolute == pytest.approx(0.25 * scale, rel=1e-12, abs=0)
    assert relative == pytest.approx(0.25)
    assert duality_gaps(0.0, 0.0) == (0.0, 0.0, 0.0)
    with pytest.raises(ArithmeticError, match="duality bound"):
        duality_gaps(scale, 1.01 * scale)
