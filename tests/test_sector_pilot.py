"""Independent small-matrix checks for pilot projection and leakage accounting."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.sparse import csr_matrix

from benchmarks.check_sector_pilot import leakage
from benchmarks.h2o_sector_split import projected_matrix, restrictions, sector_basis
from benchmarks.sector_diagonal import guards
from benchmarks.sector_pilot import blocks, project


def test_projection_reuses_counts_and_is_invariant_to_row_rotation():
    a = np.array([[1., 1., 0.], [0., 0., 1.]])
    counts, totals = np.array([2., 8., 5.]), np.array([1., 2., -2.])
    for basis in (a, np.array([[1., 2.], [2., -1.]]) @ a):
        q = project(csr_matrix(basis), counts, totals)
        np.testing.assert_allclose(q, [.3, .3, -.4])
        np.testing.assert_allclose(project(csr_matrix(basis), counts, q*counts), q)
    with pytest.raises(ValueError):
        project(csr_matrix(a), np.array([2, 0, 5]), totals)


def test_adjacent_constraints_include_coherent_intrablock_terms():
    # The first and third sites are alpha.  XX+YY exchanges their occupations.
    words = [17, 34, 17+3*4, 34+3*4]
    a = sector_basis(4, 1, 0)
    b = sector_basis(4, 1, 1)
    coeff = np.array([1., 1., -1., -1.])[:, None]
    np.testing.assert_allclose(restrictions(words, 4, [a]) @ coeff, 0, atol=1e-12)
    assert np.max(np.abs(restrictions(words, 4, [a, b]) @ coeff)) > 1
    m = projected_matrix(words, coeff, 4, b)[:, :, 0]
    assert not m.diagonal().any() and np.max(np.abs(m)) == 4


def test_diagonal_guards_cover_every_single_toggle():
    words = [sum(3 << (2*q) for q in range(8) if mask & (128 >> q)) for mask in range(1, 256)]
    z, (near, all_z) = guards(words, 8, 240)
    assert len(z) == 255 and all_z.shape == (255, 255)
    assert near.shape == (44, 255)
    assert [len(b) for b in blocks(8)] == [36, 24, 24, 24, 24]
    rng = np.random.default_rng(197)
    c = rng.normal(size=len(words))
    null = c-near.T @ (near @ c)
    # Independent Z signs from occupation parity.
    for state in [*blocks(8)[0], *(240 ^ (1 << k) for k in range(8))]:
        signs = [(-1)**int(state & mask).bit_count() for mask in range(1, 256)]
        assert abs(signs @ null) < 1e-10


def test_leakage_combines_operators_before_division():
    pairs = [[[0., 1.], [2., 4.]], [[0., 1.], [2., 1.]]]
    np.testing.assert_allclose(leakage(pairs, .5), [600.])
