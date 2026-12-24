"""The drift penalty must equal the exact shift of each corrected word mean."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import drift_aware_planner as study  # noqa: E402
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks import planner_stress as stress  # noqa: E402
from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    return load_bank_state("beh2", tmp_path_factory.mktemp("bank"))[0]


def test_shift_matches_an_exact_changed_channel(state):
    bank = state[0]
    fam, model, *_ = groups.prepare(state, "beh2", 9001)
    library = [tuple(g) for g in json.loads(study.library_path("beh2").read_bytes())["groups"]]
    view = groups.Groups(bank, model, library, fam["loss"])
    n = bank.n
    alpha, beta = t.device(n)
    before = view.lossy
    gain = [np.ones((len(m), 1)) for m in view.masks]
    predicted = study.drift_jacobian(view, before, alpha, beta, gain)
    old = [([q], t.channel(alpha[[q]], beta[[q]], False)) for q in range(n)]
    step = 1e-4
    for column in (0, 3, n, 2 * n - 1, 2 * n):
        move = np.zeros(2 * n)
        move[slice(None) if column == 2 * n else column] = step
        a, b = alpha * (1 + move[:n]), beta * (1 + move[n:])
        new = [([q], t.channel(a[[q]], b[[q]], False)) for q in range(n)]
        after = study.walsh(t.apply(before, new) @ inverse(old, n))
        clean = study.walsh(before)
        for g, masks in enumerate(view.masks):
            exact = (after[g][masks] - clean[g][masks]) * view.sign[g] / step
            np.testing.assert_allclose(predicted[g][:, column], exact, atol=1e-6)


def inverse(blocks, n):
    """Row-acting inverse of a product channel."""
    return np.linalg.inv(t.apply(np.eye(1 << n), blocks))


def test_jump_doubles_one_qubit_after_calibration(state):
    fam = stress.simulate(state, "beh2", 9001, "base")
    later = study.finish(fam, 8, study.REGISTER, "drift_jump")
    np.testing.assert_array_equal(later["hist"], fam["hist"])
    changed = [not np.allclose(a[1], b[1]) for a, b in zip(fam["truth"], later["truth"], strict=True)]
    assert sum(changed) == 1


def test_zero_prior_reproduces_the_separate_arm_and_plans_shift_less(state):
    library = [tuple(g) for g in json.loads(study.library_path("beh2").read_bytes())["groups"]]
    arms = study.run_family(state, "beh2", 9001, library, [0., .1])["scenarios"]
    for scenario in arms.values():
        for key in ("error", "shot"):
            assert scenario["drift_0"][key] == pytest.approx(scenario["separate"][key], rel=1e-6)
    common = arms["drift_common_10"]
    assert abs(common["drift_0.1"]["error"]) < abs(common["separate"]["error"])


def test_record_matches_its_rows():
    record = json.loads(study.library_path("beh2").with_name("drift_aware_planner.json").read_bytes())
    assert record["prior"] == study.DRIFT
    assert {k: len(v["rows"]) for k, v in record["systems"].items()} == dict(water=8, h4=24, lih=24, beh2=24)
    for system in record["systems"].values():
        for scenario, arms in study.report(system["rows"]).items():
            for arm, values in arms.items():
                for key, value in values.items():
                    assert value == pytest.approx(system["summary"][scenario][arm][key])
