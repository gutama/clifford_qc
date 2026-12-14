"""Independent checks of the joint readout and propagated spectator error laws."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_water_crosstalk import BITS, calibration_law, paired
from benchmarks.h2o_endpoint_variance import seed
from benchmarks.h2o_gate_transfer import DRIFT
from benchmarks.h2o_pooled_design import ALPHA, BETA
from benchmarks.noisy_readout_product import assignment_probabilities
from benchmarks.run_water_crosstalk import (
    CASES, EXCESS, RATE, SPECTATOR, assignment_hist, assignment_marginals, pair_matrix,
    readout, spectator_masks, spectators,
)


def test_readout_preserves_conditional_marginals_and_changes_parity():
    a, b = ALPHA[:2], BETA[:2]
    mat = pair_matrix(a, b, EXCESS)
    np.testing.assert_allclose(mat.sum(0), 1.)
    for k, true in enumerate(product(range(2), repeat=2)):
        flips = mat[np.arange(4) ^ k, k]
        x, y = np.where(true, b, a)
        np.testing.assert_allclose([flips[2]+flips[3], flips[1]+flips[3]], [x, y])
        assert flips[3]-x*y == pytest.approx(EXCESS)
        assert flips @ [1, -1, -1, 1] == pytest.approx((1-2*x)*(1-2*y)+4*EXCESS)
    with pytest.raises(ValueError):
        pair_matrix(a, b, .2)


def test_batched_readout_reduces_to_previous_product_channel():
    p = np.random.default_rng(37).dirichlet(np.ones(1024), size=(3, 2))
    got = readout(p, 0.)
    for j, k in product(range(3), range(2)):
        np.testing.assert_allclose(got[j, k], assignment_probabilities(p[j, k], ALPHA, BETA), atol=1e-15)
    shifted = readout(p, EXCESS)
    np.testing.assert_allclose(shifted @ BITS, got @ BITS, atol=1e-14)
    assert np.max(np.abs(shifted-got)) > 1e-7


@pytest.mark.parametrize("excess", [0., EXCESS])
def test_assignment_calibration_law_and_preparation_loss(excess):
    law = calibration_law(excess)
    np.testing.assert_allclose(law[0] @ BITS, ALPHA)
    np.testing.assert_allclose(law[1] @ (1-BITS), BETA+RATE*(1-ALPHA-BETA))
    rng = np.random.default_rng(seed(998, 1))
    hist = assignment_hist(998, excess)
    np.testing.assert_array_equal(hist, [rng.multinomial(160000, p) for p in law])
    np.testing.assert_array_equal(assignment_marginals(hist),
                                  np.stack([hist[0] @ BITS, hist[1] @ (1-BITS)]))


def test_spectator_moves_through_suffix_and_wraps():
    # First spectator X(2) creates Z(3) under CZ(2,3), then H(3) creates X(3).
    gates = [("CZ", (0, 1)), ("CZ", (3, 2)), ("H", (3,))]
    assert spectator_masks(gates, 4) == [3, 8]
    assert spectator_masks([("CZ", (1, 0)), ("H", (2,))], 4) == [0]
    with pytest.raises(AssertionError):
        spectator_masks([("CZ", (1, 2))], 4)


def test_spectator_convolution_matches_explicit_event_enumeration():
    p = np.random.default_rng(5).dirichlet(np.ones(16), size=3)
    rates = SPECTATOR*np.array(DRIFT)
    masks = [3, 8, 3, 0]
    expected = np.zeros_like(p)
    for fired in product((False, True), repeat=len(masks)):
        flip = np.bitwise_xor.reduce(np.asarray(masks)[list(fired)])
        weight = np.prod(np.where(fired, rates[:, None], 1-rates[:, None]), axis=1)
        expected += weight[:, None]*p[:, np.arange(16) ^ flip]
    got = spectators(p, masks, rates)
    np.testing.assert_allclose(got, expected, atol=1e-15)
    np.testing.assert_allclose(got.sum(1), 1.)
    np.testing.assert_array_equal(spectators(p, masks, rates*0), p)


def test_four_way_pairing_rejects_changed_calibration_and_reused_laws():
    records = {case: dict(rows=[dict(assignment_hist=[k % 2], early=[1], refresh=[2],
                                     distributions=list(range(3*k, 3*k+3)))]) for k, case in enumerate(CASES)}
    paired(records)
    row = records["both"]["rows"][0]
    row["refresh"] = [4]
    with pytest.raises(AssertionError):
        paired(records)
    row["refresh"] = [2]
    row["distributions"][0] = 0
    with pytest.raises(AssertionError):
        paired(records)
