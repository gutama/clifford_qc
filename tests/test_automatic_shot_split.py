"""Corrected readout error model and split choice in the automatic shot-split screen."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import automatic_shot_split as study  # noqa: E402
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks import mixed_channel as mc  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


@pytest.fixture(scope="module")
def problem(tmp_path_factory):
    state = load_bank_state("beh2", tmp_path_factory.mktemp("bank"))[0]
    library = [tuple(g) for g in json.loads(study.library_path("beh2").read_bytes())["groups"]]
    fam, model, design, existing, target, const = groups.prepare(state, "beh2", 9001)
    view = groups.Groups(state[0], model, library, fam["loss"])
    pool = groups.endpoint_shots(8) + study.REGISTER
    return state, library, fam, view, study.Planner(view, design, state[1], fam, target, pool), const


def test_readout_jacobian_matches_finite_differences(problem):
    _, _, fam, view, _, _ = problem
    rng = np.random.default_rng(0)
    truth = fam["truth"]
    jacobian, _ = study.readout_jacobian(view, view.ideal, truth)
    weights = [rng.normal(size=(len(i), 1)) for i in view.idx]
    slope = np.vstack(weights)[:, 0] @ np.vstack(jacobian)
    law, scores = mc.apply(view.ideal, truth), view.score_tables(weights)[0]
    start = 0
    for block, (_, matrix) in enumerate(truth):
        z = rng.normal(size=matrix.shape)
        step = np.array([(np.diag(np.sqrt(c)) - np.outer(c, np.sqrt(c))) @ v for c, v in zip(matrix.T, z, strict=True)]).T

        def value(h):
            moved = [(s, m + (h * step if k == block else 0)) for k, (s, m) in enumerate(truth)]
            return float((mc.apply(scores, moved, inverse=True) * law).sum())

        numeric = (value(1e-6) - value(-1e-6)) / 2e-6
        assert slope[start:start + z.size] @ z.ravel() == pytest.approx(numeric, rel=1e-6)
        start += z.size


def test_predicted_readout_error_matches_repeated_calibrations(problem):
    state, _, fam, view, planner, const = problem
    weights, counts, shots, predicted = planner.plan(4 * study.REGISTER)
    errors = []
    for k in range(150):
        # A lossless register isolates sampling noise from preparation bias.
        final = study.recalibrate(fam | dict(loss=0., seed=70000 + k), 8, 10**9 + study.REGISTER)
        hist = np.random.default_rng([5, k]).multinomial(shots // 256, final["hist"] / final["hist"].sum(1, keepdims=True))
        errors.append(groups.evaluate(view, fam | dict(hist=hist), weights, counts, const, state[0].root)[0])
    assert np.var(errors, ddof=1) == pytest.approx(predicted["readout"], rel=.4)


def test_chosen_split_beats_fixed_splits_on_the_predicted_total(problem):
    *_, planner, _ = problem
    total = {}
    for k in (1, 4, 16, None):
        _, counts, shots, predicted = planner.plan(k and k * study.REGISTER)
        assert counts.sum() + shots == planner.pool and shots >= study.REGISTER
        total[k] = predicted["shot"] + predicted["readout"]
    assert total[None] <= 1.02 * min(total[k] for k in (1, 4, 16))


def test_run_accounts_for_every_shot(problem):
    state, library, *_ = problem
    arms = study.run_family(state, "beh2", 9001, library)["arms"]
    assert [arms[a]["calibration"] for a in ("current/1", "library/4", "joint/16")] == [320000, 1280000, 5120000]


def test_record_matches_its_rows():
    record = json.loads((study.library_path("beh2").with_name("automatic_shot_split.json")).read_bytes())["systems"]
    assert {k: len(v["rows"]) for k, v in record.items()} == dict(water=16, h4=32, lih=32, beh2=32)
    for system in record.values():
        for arm, values in study.report(system["rows"]).items():
            for key, value in values.items():
                assert value == pytest.approx(system["summary"][arm][key])
