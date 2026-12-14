"""Small independent channel calculations for the mixed-input transfer study."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.h2o_pooled_design import walsh
from benchmarks.mixed_channel import (
    ANGLE, apply, bits, calibration, channel, device, register, twirl_zz, xor_law, zz_masks,
)


def test_triple_preserves_marginals_and_has_two_input_dependent_pairs():
    a, b = device(3)
    mat = channel(a, b, True)
    np.testing.assert_allclose(mat.sum(0), 1.)
    assert np.min(mat) >= 0
    x = bits(3)
    for j, truth in enumerate(x):
        error = x ^ truth
        p = np.where(truth, b, a)
        np.testing.assert_allclose(mat[:, j] @ error, p)
        for i, k in ((0, 1), (1, 2), (0, 2)):
            excess = mat[:, j] @ (error[:, i]*error[:, k])-p[i]*p[k]
            expected = 0 if k-i > 1 else [.0004, .0012, .0016, .002][2*truth[i]+truth[k]]
            assert excess == pytest.approx(expected, abs=1e-14)


def test_mixed_input_inversion_and_recovery_of_unknown_layout():
    a, b = device(5)
    groups = [[4, 0, 2], [3, 1]]
    model = [(g, channel(a[g], b[g], True)) for g in groups]
    p = apply(np.eye(32), model)
    full = np.zeros_like(p)
    for i, j in product(range(32), repeat=2):
        s, t = f"{i:05b}", f"{j:05b}"
        full[i, j] = np.prod([m[int("".join(t[q] for q in g), 2),
                                 int("".join(s[q] for q in g), 2)] for g, m in model])
    np.testing.assert_allclose(p, full)
    single, learned, edges, _, _ = calibration(p)
    assert {tuple(e) for e in edges} == {(0, 4), (0, 2), (1, 3)}
    scores = np.random.default_rng(17).normal(size=(11, 32))
    np.testing.assert_allclose(apply(scores, learned, inverse=True) @ full.T, scores, atol=1e-13)
    assert np.max(np.abs(apply(scores, single, inverse=True) @ full.T-scores)) > .001
    hist = register(model, 5, .0002, np.random.default_rng(3))
    np.testing.assert_array_equal(hist.sum(1), 10000)


def test_randomized_readout_matches_enumerating_masks():
    a, b = device(3)
    p = channel(a, b, True).T
    avg = sum(p[np.arange(8) ^ m][:, np.arange(8) ^ m] for m in range(8))/8
    flips = xor_law(p)
    np.testing.assert_allclose(flips, avg[0])
    eig = walsh(flips[None])
    corrected = walsh(np.eye(8)/eig)
    np.testing.assert_allclose(corrected @ avg.T, walsh(np.eye(8)), atol=1e-14)


def test_zz_random_sign_matches_coherent_unitaries():
    # CZ(0,1) couples to spectator 2. A subsequent H on both sites maps ZZ to XX.
    gates = [("CZ", (0, 1)), ("H", (2,)), ("H", (0,))]
    masks = zz_masks(gates, 4)
    assert masks == [10]
    assert zz_masks(gates[:1], 4) == [0]
    rng = np.random.default_rng(7)
    state = rng.normal(size=16)+1j*rng.normal(size=16)
    state /= np.linalg.norm(state)
    z = np.diag([1, -1])
    h = np.array([[1, 1], [1, -1]])/np.sqrt(2)
    zz = np.kron(np.kron(z, np.eye(2)), np.kron(z, np.eye(2)))
    suffix = np.kron(np.kron(h, np.eye(2)), np.kron(h, np.eye(2)))
    rotated = [suffix @ (np.cos(ANGLE/2)*state-1j*s*np.sin(ANGLE/2)*zz @ state) for s in (-1, 1)]
    got = twirl_zz(np.abs(suffix @ state)[None]**2, [masks])
    np.testing.assert_allclose(got[0], np.mean(np.abs(rotated)**2, axis=0), atol=1e-14)
    assert np.max(np.abs(got[0]-np.abs(rotated[0])**2)) > .0001


def test_interval_order_and_held_out_separation():
    from benchmarks.check_mixed_channel import metrics
    train = [[float(i), 1., 1.] for i in range(1, 40)]
    test = [[1., .25, 1.]]*20+[[39., 20., 1.]]*20
    a = metrics(train+test)
    assert a["conformal"]["width"] == 76 and a["conformal"]["count"] == 20
    assert a["plugin"]["count"] == 20 and a["hits"] == 20
    assert metrics(train+[[1000., 2., 1.]]*40)["conformal"]["width"] == 76


def test_register_reweights_unequal_counts_and_signed_errors():
    a, b = device(3)
    p = channel(a, b, True).T
    _, fitted, _, _, spectrum = calibration(p*np.arange(10, 18)[:, None])
    assert len(fitted) == 1
    np.testing.assert_allclose(fitted[0][1], p.T)
    np.testing.assert_allclose(spectrum, walsh(xor_law(p)[None])[0])


def test_nonseven_bank_solver():
    from benchmarks.h2o_gate_transfer import solve_words
    from benchmarks.run_mixed_channel import beryllium
    bank = beryllium()
    means = walsh(bank.probs)[bank.group, bank.mask]*bank.sgn
    _, v, shift = solve_words(bank, means)
    assert len(v) == 5
    assert shift == pytest.approx(bank.root, abs=1e-10)
    assert bank.exact(v) == pytest.approx(bank.root, abs=1e-10)
