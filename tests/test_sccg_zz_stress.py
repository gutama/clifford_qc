"""Joint ZZ probe: exposure, coherent simulation, estimator calibration and replay."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks import sccg_zz_stress as study  # noqa: E402
from benchmarks.h2o_pooled_design import walsh  # noqa: E402
from benchmarks.h2o_spatial_refresh import GateFit  # noqa: E402
from benchmarks.mixed_channel import apply, channel, register  # noqa: E402
from paper_calibrated_subspace.cancellation import features  # noqa: E402
from paper_calibrated_subspace.covariance import Analysis  # noqa: E402

RECORD = Path(study.__file__).with_name("sccg_zz_stress.json")
N = 8


def noise(seed=5, **change):
    rng = np.random.default_rng(seed)
    return dict(dict(angles=rng.uniform(0.02, 0.2, (4, 4)), z=rng.uniform(0, 0.01, (4, 2)),
                     x=np.zeros((4, 2)), frames=0, twirled=True), **change)


@pytest.fixture(scope="module")
def gates():
    return [s.clifford.gates for s in study.CASES["beh2_corr_q50"]()[0].b["settings"]]


def test_generator_counts_reproduce_z_type_channel(gates):
    p = np.random.default_rng(1).dirichlet(np.ones(1 << N), len(gates))
    q = noise()
    out = study.flip_channel(p, [study.pauli_events(g, N, q) for g in gates])
    hits = np.array([study.generator_hits(g, np.arange(1 << N), N) for g in gates])
    np.testing.assert_allclose(walsh(out), walsh(p) * np.exp(-hits @ study.true_logs(q).ravel()), atol=1e-13)


def test_many_random_frames_turn_coherent_zz_into_the_stochastic_channel(gates):
    rng = np.random.default_rng(2)
    psi = rng.normal(size=(1, 1 << N)) + 1j * rng.normal(size=(1, 1 << N))
    psi /= np.linalg.norm(psi)
    some = gates[:3]
    quiet = noise(angles=np.zeros((4, 4)), z=np.zeros((4, 2)), frames=1)
    ideal = study.coherent_probabilities(psi, some, N, quiet, rng)[0]
    loud = noise(z=np.zeros((4, 2)))
    want = study.flip_channel(ideal, [study.pauli_events(g, N, loud) for g in some])
    got = {k: study.coherent_probabilities(psi, some, N, dict(loud, frames=k), rng)[0] for k in (1, 3000)}
    assert np.abs(got[3000] - want).sum(1).max() < 0.02 < np.abs(got[1] - want).sum(1).max()


def analysis(hist, refresh):
    est = Analysis(dict(hist=hist, refresh=refresh, w=np.zeros((1, 2)), loc=np.zeros((1, 12)), const=np.zeros(2),
                        sizes=[1], masks=np.array([1]), sign=np.ones(1)))
    est.arm("learned")
    return est


def pairs(correlated, a, b):
    return [(g, channel(a[g], b[g], correlated)) for g in ([5, 0, 3], [7, 2, 4], [1, 6])]


def population(correlated, q, rates, symmetric=False):
    """Register and joint-probe expectations in place of samples, with exact depolarizing logs."""
    a, b = t.device(N)
    if symmetric:
        a = b = (a + b) / 2
    truth = pairs(correlated, a, b)
    hist = np.rint(apply(np.eye(1 << N), truth) * 1e9).astype(np.int64)
    est = analysis(hist, study.z_probe(a, b, rates, q, 0.0, np.random.default_rng(0)))
    est.fit = GateFit(np.r_[-np.log(1 - 4 * rates[:N] / 3), -2 * np.log(1 - 16 * rates[N:] / 15)],
                      est.fit.gradient, est.fit.variances)
    laws = np.repeat(study.joint_laws(truth, rates, q, N, 0.0, np.random.default_rng(0)), 100, axis=2)
    # The spread is irrelevant here; a negligible jitter keeps its covariance invertible.
    noisy = laws * study.FRAME_SHOTS * (1 + 1e-9 * np.random.default_rng(1).normal(size=laws.shape))
    return est, noisy


@pytest.mark.parametrize("correlated,symmetric", [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("quiet", [True, False])
def test_population_fit_recovers_every_generator(correlated, symmetric, quiet):
    q = noise(angles=np.zeros((4, 4)), z=np.zeros((4, 2))) if quiet else noise(
        angles=np.random.default_rng(4).uniform(0, 0.08, (4, 4)), z=np.full((4, 2), 0.001))
    est, laws = population(correlated, q, np.zeros(12) if quiet else t.pattern(84200, N), symmetric)
    if correlated:
        assert max(len(g) for g, _ in est.blocks) > 1
    fit = study.with_joint(est, laws, features(est)).fit
    # Products of single-site contrasts leave up to 1e-4 here.
    np.testing.assert_allclose(fit.log_inverse[-28:], study.true_logs(q).ravel(), atol=2e-6)


def test_block_gradient_matches_finite_differences():
    q = noise(angles=np.full((4, 4), 0.05), z=np.full((4, 2), 0.001))
    est, laws = population(True, q, t.pattern(84200, N))
    base = study.with_joint(est, laws, features(est))
    start, rng = 0, np.random.default_rng(6)
    for b, (sites, mat) in enumerate(est.blocks):
        d = rng.normal(size=mat.shape)
        d -= d.mean(0)
        values = []
        for h in (1e-6, -1e-6):
            moved = copy.copy(est)
            moved.blocks = [(g, m + h * d if k == b else m) for k, (g, m) in enumerate(est.blocks)]
            values.append(study.with_joint(moved, laws, features(est)).fit.log_inverse[-28:])
        want = base.log_block_gradient[-28:, start:start + mat.size] @ d.ravel()
        # Re-fitted weights also move, but only through residuals that vanish at the population fit.
        np.testing.assert_allclose((values[0] - values[1]) / 2e-6, want, atol=2e-4 * np.abs(want).max() + 1e-7)
        start += mat.size


@pytest.mark.parametrize("coherent", [False, True])
def test_joint_estimate_is_calibrated_per_generator(coherent):
    rng = np.random.default_rng(3)
    a, b = t.device(N)
    truth = pairs(True, a, b)
    q = noise(angles=rng.uniform(0, 0.08, (4, 4)), z=rng.uniform(0.0005, 0.002, (4, 2)), frames=int(coherent))
    rates, probes = t.pattern(84200, N), []
    for _ in range(60):
        est = analysis(register(truth, N, 0.0, rng), study.z_probe(a, b, rates, q, 0.0, rng))
        fit = study.with_joint(est, study.joint_probe(truth, rates, q, N, 0.0, rng), features(est))
        probes.append(dict(family=0, error=fit.fit.log_inverse[-28:] - study.true_logs(q).ravel(),
                           **fit.joint_variances))
    out = study.probe_summary(probes)
    # 240 correlated values per generator.
    assert 0.7 < min(out["mean_square_pull_by_generator"]) < max(out["mean_square_pull_by_generator"]) < 1.45
    assert 0.8 < out["mean_square_pull"] < 1.25
    assert (out["conditional_pull"] > 2) == coherent


def test_quiet_edges_stay_calibrated():
    """Weights built from the observed histogram missed by up to 20 standard errors here."""
    q = noise(angles=np.full((4, 4), 0.006), z=np.full((4, 2), 0.0018), frames=1)
    a, b = t.device(N)
    truth, rates = pairs(True, a, b), t.pattern(84229, N)
    est, _ = population(True, q, rates)
    z = []
    for i in range(60):
        hist = study.joint_probe(truth, rates, q, N, 0.0, np.random.default_rng([5, i]))
        fit = study.with_joint(est, hist, features(est))
        z.append((fit.fit.log_inverse[-28:] - study.true_logs(q).ravel())
                 / np.sqrt(fit.joint_variances["probe"]))
    z = np.reshape(z, (-1, 7))
    assert np.abs(z).max() < 6
    assert ((z**2).mean(0) < 1.5).all()


def test_four_cycle_sign_constraint_is_the_only_departure_from_independence():
    theta = 0.08
    exact = study.frame_factor(np.full(4, theta))
    independent = np.r_[1.0, np.exp(study.DESIGN[:, :4] @ np.full(4, np.log(np.cos(theta))))]
    cycle = [0b0110, 0b1001]  # X_a X_b and X_p X_c see all four pairs
    np.testing.assert_allclose(exact[cycle], np.cos(theta) ** 4 + np.sin(theta) ** 4, atol=1e-14)
    np.testing.assert_allclose(np.delete(exact, cycle), np.delete(independent, cycle), atol=1e-14)
    np.testing.assert_allclose([exact[6] ** 64, independent[6] ** 64], [0.441564, 0.440398], atol=1e-6)
    angles = np.array([0.02, 0.05, 0.07, 0.03])
    np.testing.assert_allclose(study.frame_factor(angles)[cycle], np.cos(angles).prod() + np.sin(angles).prod(),
                               atol=1e-14)


def test_native_arms_replay_the_committed_calibration_rows():
    study.replay_gate("beh2_corr_q50")


def test_record_summaries_follow_from_family_rows():
    for case in json.loads(RECORD.read_bytes())["cases"].values():
        arms = study.summarize(case, resamples=10)["arms"]
        for name, old in case["summary"]["arms"].items():
            assert arms[name] == pytest.approx(old, rel=1e-5, abs=1e-5)
