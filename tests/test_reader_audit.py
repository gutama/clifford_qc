"""Independent checks of the fixed-setting audit and shared calibration factor."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import run_mixed_channel as t
from benchmarks.h2o_pooled_design import variance
from paper_calibrated_subspace.cancellation import features, moments, protected
from paper_calibrated_subspace.covariance import Analysis
from paper_calibrated_subspace.readers import audit, decode


def test_backward_parities_match_dense_conjugation():
    eye = np.eye(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    h = (x + z) / np.sqrt(2)
    s = np.diag([1, 1j])
    cz = np.diag([1, 1, 1, -1])
    gates = [("S", (0,)), ("SDG", (1,)), ("CZ", (0, 1)), ("H", (0,)), ("H", (1,))]
    unitary = np.kron(h, h) @ cz @ np.kron(s, s.conj())
    pauli = [eye, x, y, z]
    for code, (sign, mask) in decode(2, gates).items():
        diagonal = np.kron(z if mask & 2 else eye, z if mask & 1 else eye)
        observed = unitary.conj().T @ diagonal @ unitary
        np.testing.assert_allclose(
            observed, sign * np.kron(pauli[code % 4], pauli[code // 4]), atol=1e-14
        )
    assert decode(1, [("S", (0,)), ("H", (0,))]) == {2: (-1, 1)}


def test_audit_detects_missing_reader_and_wrong_sign():
    bank = t.beryllium()
    result = audit(bank, "beh2")
    assert result["stored"] == result["physical"] == 669
    assert result["sector_nullity"] == 563
    bank.sign[0][0] *= -1
    for values in (bank.sign, bank.idx, bank.masks):
        values[1] = values[1][1:]
    broken = audit(bank, "beh2")
    assert broken["wrong"] == broken["missing"] == 1


def test_local_covariance_matches_score_ratio_and_loss_equations(tmp_path):
    bank, a, _, loc, _, _, loss = t.setup("beh2", tmp_path)
    rng = np.random.default_rng(17)
    alpha, beta = t.device(8)
    groups = [[7, 0, 2], [5, 3, 1], [4, 6]]
    truth = [(g, t.channel(alpha[g], beta[g], True)) for g in groups]
    hist = t.register(truth, 8, loss, rng)
    refresh = t.probe(alpha, beta, t.pattern(53, 8), loss, rng)
    data = dict(
        hist=hist,
        refresh=refresh,
        w=rng.normal(size=(669, 2)) * 0.01,
        loc=np.vstack(loc),
        const=np.array([0.12, 1.0]),
        sizes=bank.sizes,
        masks=np.concatenate(bank.masks),
        sign=np.concatenate(bank.sign),
    )
    est = Analysis(data)
    est.arm("learned")
    counts = np.arange(500, 532)
    p = rng.dirichlet(np.ones(256), size=32)
    ratio, den, parts = est.interval(p * counts[:, None])
    cov, jac, _, _ = moments(est, p, features(est), counts)
    g = np.array([1.0, -ratio]) / den
    weights = np.split(data["w"], np.cumsum(bank.sizes)[:-1])
    np.testing.assert_allclose(1e6 * g @ variance(weights, counts, cov) @ g, parts[0], rtol=1e-10)
    np.testing.assert_allclose(
        1e6 * np.linalg.norm((data["w"] @ g) @ np.vstack(jac)) ** 2, parts[1:].sum(), rtol=1e-10
    )
    target = rng.normal(size=(295, 2))
    constraint, rhs = protected(bank, a, target, data["const"])
    np.testing.assert_allclose(a @ rhs, a @ target, atol=1e-10)
    np.testing.assert_allclose((constraint @ rhs)[-4:] + data["const"], 0, atol=1e-10)


def test_published_calibration_comparisons():
    import gzip

    from paper_calibrated_subspace.check_readers import HERE, check_readers, summarize, tables

    check_readers()
    result = summarize(gzip.decompress((HERE / "cancellation.csv.gz").read_bytes()).decode())
    assert result == (HERE / "cancellation_summary.csv").read_text()
    for key, text in tables(result).items():
        assert (HERE / (key + ".tex")).read_text() == text
