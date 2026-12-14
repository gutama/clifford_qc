"""Small independent physical and optimization controls for the basis screen."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.linalg import block_diag

from benchmarks.h2o_basis_constraints import Product, planning
from benchmarks.h2o_sector_split import SectorSplit, projected_matrix, restrictions, sector_basis
from benchmarks.h2o_gate_scores import fit_decay, planning_moments
from benchmarks.h2o_pooled_design import ALPHA, BETA
from benchmarks.h2o_contrast_trials import Calibration
from benchmarks.noisy_readout_product import assignment_probabilities, gate_noisy_probabilities
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration


def test_full_sector_eq_is_stronger_than_reference_eq():
    # XX = YY and XY = -YX between fixed-number states when sites share spin.
    words = [17, 34, 33, 18, 5, 3, 48]
    a = restrictions(words)
    assert a.shape == (4, 7) and len(sector_basis()) == 100
    null = np.eye(len(words))-a.T.toarray() @ a.toarray()
    np.testing.assert_allclose(projected_matrix(words, null), 0., atol=1e-13)
    matrix = projected_matrix(words, np.eye(len(words)))
    assert np.max(np.abs(matrix[:, :, 0])) == 1
    np.testing.assert_array_equal(matrix[:, :, 0], matrix[:, :, 1])
    np.testing.assert_array_equal(matrix[:, :, 2], -matrix[:, :, 3])
    assert np.max(np.abs(matrix[:, :, 2].imag)) == 1
    assert not np.any(matrix[:, :, 4])
    # XX and YY have opposite action on |00> outside the fixed sector.
    assert abs((np.array([1., -1.]) @ null[:2, 0])) > .99


def test_sector_solve_matches_dense_constrained_quadratic():
    idx = [np.array([0, 2, 3]), np.array([1, 2])]
    a = restrictions([17, 34, 3, 48])
    rng = np.random.default_rng(657)
    target = rng.normal(size=(4, 2))
    counts = [17, 90]
    penalty = [.01, .03]
    jac = [rng.normal(size=(len(i), 3)) for i in idx]
    cov = [np.eye(3)+.2, np.eye(2)+.5]
    widths = [np.array([1., 2., 5.]), np.array([4., 2.])]
    var = np.array([.02, .003, .005])
    solver = SectorSplit(idx, (cov, jac, widths, var), penalty, a)
    weights, _ = solver.solve(target, counts)
    cost = block_diag(*[(c+r*np.diag(np.maximum(1., w**2/4)))/n
                        for c, r, w, n in zip(cov, penalty, widths, counts, strict=True)])
    cost += (np.vstack(jac)*var) @ np.vstack(jac).T
    design = a.toarray()[:, np.concatenate(idx)]
    m = np.linalg.solve(cost, design.T)
    expected = m @ np.linalg.solve(design @ m, a @ target)
    np.testing.assert_allclose(np.vstack(weights), expected, atol=1e-10)
    np.testing.assert_allclose(design @ np.vstack(weights), a @ target, atol=1e-11)


def test_product_channel_and_masks_on_asymmetric_input():
    # X0 Y2 Z9 and X0 Y2 share one physical basis.
    local = Product([1+2*16+3*4**9, 1+2*16, 3, 48])
    assert len(local.idx) == 2
    np.testing.assert_array_equal(local.masks[1], [641, 640])
    np.testing.assert_array_equal(local.locations[1][0], [1, 0, 2]+[0]*12)
    hf = 0b1000110101
    ideal = np.zeros(1024)
    ideal[[hf ^ k for k in (0, 512, 128, 640)]] = .25
    gates = [("H", (0,)), ("SDG", (2,)), ("H", (2,))]
    noisy = gate_noisy_probabilities(ideal, 10, gates, .01, .03)
    p = local.probabilities(hf)
    np.testing.assert_allclose(p[1], assignment_probabilities(noisy, ALPHA, BETA), atol=1e-15)
    np.testing.assert_allclose(p.sum(1), 1.)


def test_reader_jacobian_agrees_with_full_table(monkeypatch):
    local = Product([17, 34, 3, 48, 51])
    raw = ReadoutCalibration("ref", 3, (101,)*10, (200,)*10, 10000, 10000)
    cal = Calibration(raw)
    early = fit_decay(raw, [[1600, 1900], [2200, 2600]])
    h = np.random.default_rng(77).integers(0, 4, (len(local.idx), 1024))
    local.sign[0][0] = -1
    actual, hits = planning(local, h, cal, early, local.locations)
    monkeypatch.setattr("benchmarks.h2o_contrast_trials.G", len(h))
    reference = planning_moments(local, cal.moments(local, h), cal.means(h), hits, early)
    for lhs, rhs in zip(actual, reference, strict=True):
        for x, y in zip(lhs, rhs, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12)


def test_decisions_require_every_channel_and_separate_accuracy():
    from benchmarks.check_h2o_basis_constraints import decisions
    channels = {k: dict(graph_word=dict(bias=.3),
                        graph_sector=dict(control=dict(wins=6, ratio=.9), resolved=8,
                                          bias=.5, hits=6)) for k in range(3)}
    assert decisions(channels, "graph_sector") == dict(advance=True, accuracy=True)
    obs = channels[1]["graph_sector"]
    obs["hits"] = 5
    assert decisions(channels, "graph_sector") == dict(advance=True, accuracy=False)
    obs["bias"] = .501
    assert not decisions(channels, "graph_sector")["advance"]
    obs["bias"] = .4
    obs["resolved"] = 7
    assert not decisions(channels, "graph_sector")["advance"]


def test_leakage_uses_diagonal_paulis_only():
    from benchmarks.h2o_basis_diagnostics import diagonals
    # Z0, Z9 and X0. The two end sites react only to their own occupation changes.
    result = diagonals([3, 3 << 18, 1], np.array([[1, 0], [0, 1], [8, 8]]),
                       np.zeros(2), 512)
    np.testing.assert_array_equal(result[[0, 1, 5, 10]], [[-1, 1], [1, 1], [-1, 1], [-1, -1]])


def test_product_probes_are_charged_to_endpoint_budget():
    from benchmarks.check_h2o_basis_constraints import FILE, counts, old
    record = old.baseline.framework.load_record(FILE)["rows"][0]
    c = record["product"]["start"]
    counts(c, 4131)
    c[0] += 1
    with pytest.raises(AssertionError):
        counts(c, 4131)
