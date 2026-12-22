"""Joint ZZ probe: exposure, coherent simulation, estimator calibration and replay."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks import sccg_zz_stress as study  # noqa: E402
from benchmarks.h2o_pooled_design import walsh  # noqa: E402
from benchmarks.mixed_channel import channel, register  # noqa: E402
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


def test_joint_estimate_is_calibrated_for_every_generator():
    rng = np.random.default_rng(3)
    a, b = t.device(N)
    truth = [(list(range(k, k + 2)), channel(a[k:k + 2], b[k:k + 2], True)) for k in range(0, N, 2)]
    q = noise(angles=rng.uniform(0, 0.08, (4, 4)), z=rng.uniform(0.0005, 0.002, (4, 2)))
    rates, z = t.pattern(84200, N), []
    for _ in range(40):
        est = Analysis(dict(hist=register(truth, N, 0.0, rng), refresh=study.z_probe(a, b, rates, q, 0.0, rng),
                            w=np.zeros((1, 2)), loc=np.zeros((1, 12)), const=np.zeros(2), sizes=[1],
                            masks=np.array([1]), sign=np.ones(1)))
        fit = study.with_joint(est, study.joint_probe(truth, rates, q, N, 0.0, rng)).fit
        z.append((fit.log_inverse[-28:] - study.true_logs(q).ravel()) / np.sqrt(fit.gradient[-28:] ** 2 @ fit.variances))
    z = np.array(z)
    assert abs(z.mean()) < 0.3 and 0.8 < z.std() < 1.25


def test_native_arms_replay_the_committed_calibration_rows():
    study.replay_gate("beh2_corr_q50")


def test_record_summaries_follow_from_family_rows():
    for case in json.loads(RECORD.read_bytes())["cases"].values():
        arms = study.summarize(case, resamples=10)["arms"]
        for name, old in case["summary"]["arms"].items():
            assert arms[name] == pytest.approx(old, rel=1e-5, abs=1e-5)
