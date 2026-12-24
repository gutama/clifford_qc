"""The least-squares pilot is exact without noise, spends its budget, and its shares lower the variance."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import efficient_pilot as study  # noqa: E402
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks.h2o_gate_transfer import solve_words  # noqa: E402
from benchmarks.noisy_readout_product import assignment_probabilities  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


@pytest.fixture(scope="module", params=["beh2", "lih"])
def case(request, tmp_path_factory):
    state = load_bank_state(request.param, tmp_path_factory.mktemp("bank"))[0]
    bank = state[0]
    fam = study.stress.simulate(state, request.param, 9001, "base")
    model = groups.Model(bank, groups.pair_circuits(), fam["cal"], fam["early"])
    library = [tuple(g) for g in json.loads(study.library_path(request.param).read_bytes())["groups"]]
    view = groups.Groups(bank, model, library, fam["endpoint_loss"])
    return bank, fam, view, study.Pilot(bank, view, groups.Design(model, state[1], bank.words), fam)


def test_noise_free_data_give_the_exact_direction(case):
    bank, fam, view, pilot = case
    cal = fam["cal"].cal
    p = np.array([assignment_probabilities(x, cal.alpha, cal.beta) for x in view.ideal])
    gain, pilot.gain = pilot.gain, [np.ones_like(g) for g in pilot.gain]
    v = solve_words(bank, pilot.estimate(p * np.linspace(1e3, 5e3, len(p))[:, None]))[1]
    pilot.gain = gain
    assert 1000 * (bank.exact(v) - bank.root) == pytest.approx(0, abs=1e-6)


def test_shares_lower_the_planned_direction_variance(case):
    bank, fam, view, pilot = case
    point = solve_words(bank, pilot.estimate(study.observed(view, fam) * 1e4))[0]
    targets = study.direction_targets(bank, point)

    def variance(share):
        return float((pilot.solve(pilot.normal(share), targets) * targets).sum())

    share = pilot.shares(targets)
    assert share.sum() == pytest.approx(1)
    assert variance(share) < variance(np.full(pilot.size, 1 / pilot.size))


def test_run_is_reproducible(case):
    bank, fam, view, pilot = case
    p = study.observed(view, fam)
    a, b = (pilot.run(p, 400000, 5) for _ in range(2))
    np.testing.assert_array_equal(a[0], b[0])
    assert bank.exact(a[0]) >= bank.root - 1e-12


def test_record_matches_its_rows():
    record = json.loads(study.library_path("beh2").with_name("efficient_pilot.json").read_bytes())["systems"]
    assert {k: len(v["rows"]) for k, v in record.items()} == dict(water=16, h4=24, lih=24, beh2=24)
    for system in record.values():
        for arm, values in study.report(system["rows"]).items():
            for key, value in values.items():
                assert value == pytest.approx(system["summary"][arm][key])
