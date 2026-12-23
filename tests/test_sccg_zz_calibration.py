"""ZZ exposure, probe estimate and replay of the uncorrected arms."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks import sccg_zz_calibration as study  # noqa: E402
from benchmarks.h2o_pooled_design import walsh  # noqa: E402
from benchmarks.mixed_channel import ANGLE, channel, register, twirl_zz, zz_masks  # noqa: E402
from paper_calibrated_subspace.covariance import Analysis  # noqa: E402

RECORD = Path(study.__file__).with_name("sccg_zz_calibration.json")


@pytest.mark.parametrize("label", ["beh2_corr_q50", "hubbard4"])
def test_exposure_counts_reproduce_the_simulated_channel(label):
    bank = study.CASES[label]()[0]
    n = bank.n
    gates = [s.clifford.gates for s in bank.b["settings"]]
    p = np.random.default_rng(1).dirichlet(np.ones(1 << n), len(gates))
    flips = [study.zz_flips(g, n) for g in gates]
    np.testing.assert_allclose(study.twirl(p, flips, np.full(n // 2, ANGLE)),
                               twirl_zz(p, [zz_masks(g, n) for g in gates]), atol=1e-15)
    angles = np.linspace(0.05, 0.3, n // 2)
    hits = np.array([study.zz_hits(g, np.arange(1 << n), n) for g in gates])
    assert hits.sum(axis=(0, 1)).min() > 0
    np.testing.assert_allclose(walsh(study.twirl(p, flips, angles)),
                               walsh(p) * np.exp(hits @ np.log(np.cos(angles))), atol=1e-13)


def test_wrong_pair_exposure_matches_its_channel_and_only_the_oracle_corrects_it():
    bank = study.CASES["beh2_corr_q50"]()[0]
    n = bank.n
    gates = [s.clifford.gates for s in bank.b["settings"]]
    p = np.random.default_rng(1).dirichlet(np.ones(1 << n), len(gates))
    angles = np.linspace(0.05, 0.3, n // 2)
    out = study.twirl(p, [study.zz_flips(g, n, wrong_pair=True) for g in gates], angles)
    hits = np.array([study.zz_hits(g, np.arange(1 << n), n, wrong_pair=True) for g in gates])
    np.testing.assert_allclose(walsh(out), walsh(p) * np.exp(hits @ np.log(np.cos(angles))), atol=1e-13)
    rows = study.run_case("beh2_corr_q50", [4100, 4101], "wrong_pair", "guadalupe")["rows"]
    mse = {k: np.mean([r["mse"] for r in v]) for k, v in rows.items()}
    assert mse["hf1/oracle"] < 0.3 * mse["hf1/none"]
    assert mse["hf1/probe"] > 0.9 * mse["hf1/none"]


def analysis(hist, refresh):
    return Analysis(dict(hist=hist, refresh=refresh, w=np.zeros((1, 2)), loc=np.zeros((1, 12)),
                         const=np.zeros(2), sizes=[1], masks=np.array([1]), sign=np.ones(1)))


def test_probe_estimate_is_calibrated_and_its_gradient_is_correct():
    n, rng = 8, np.random.default_rng(3)
    a, b = t.device(n)
    truth = [([q], channel(a[[q]], b[[q]], False)) for q in range(n)]
    rates, angles = t.pattern(84100, n), np.array([0.05, 0.08, 0.1, 0.12])
    z = []
    for _ in range(40):
        est = analysis(register(truth, n, 0.0, rng), t.probe(a, b, rates, 0.0, rng))
        fit = study.with_probe(est, study.x_probe(a, b, rates, angles, 0.0, rng)).fit
        z.append((fit.log_inverse[-4:] + np.log(np.cos(angles))) / np.sqrt(fit.gradient[-4:] ** 2 @ fit.variances))
    assert abs(np.mean(z)) < 0.35 and 0.7 < np.std(z) < 1.3

    errors = study.x_probe(a, b, rates, angles, 0.0, rng)
    base = study.with_probe(est, errors).fit
    for row, col in ((0, 0), (3, 1)):
        up = errors.copy()
        up[row, col] += 20
        slope = (study.with_probe(est, up).fit.log_inverse - base.log_inverse) * study.SHOTS / 20
        np.testing.assert_allclose(slope, base.gradient[:, -8 + 2 * row + col], rtol=0.01, atol=1e-9)
    # A Z probe on edge 1 moves the ZZ estimate in the opposite direction.
    up = est.refresh.copy()
    up[n + 1, 0] += 20
    moved = study.with_probe(analysis(est.hist, up), errors).fit.log_inverse
    np.testing.assert_allclose((moved - base.log_inverse) * study.SHOTS / 20,
                               base.gradient[:, 2 * n + 2 * (n + 1)], rtol=0.01, atol=1e-9)


def test_uncorrected_arms_replay_the_committed_state_loss_rows():
    study.replay_gate("beh2_corr_q50")


def test_record_summaries_follow_from_family_rows():
    for case in json.loads(RECORD.read_bytes())["cases"].values():
        arms = study.summarize(case, resamples=10)["arms"]
        for name, old in case["summary"]["arms"].items():
            assert arms[name] == pytest.approx(old, rel=1e-5, abs=1e-5)
