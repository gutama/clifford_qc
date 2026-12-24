"""The stress runner reproduces the unstressed screen and applies each change at the right stage."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks import loss_aware_planner as aware  # noqa: E402
from benchmarks import planner_stress as study  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    return load_bank_state("beh2", tmp_path_factory.mktemp("bank"))[0]


def test_base_matches_the_loss_aware_screen(state):
    library = [tuple(g) for g in json.loads(study.library_path("beh2").read_bytes())["groups"]]
    stressed = study.run_family(state, "beh2", 9001, library)["scenarios"]
    assert set(stressed) == set(study.DRIFTS)
    plain = aware.run_family(state, "beh2", 9001, library)["arms"]
    for arm, values in plain.items():
        for key in ("error", "shot"):
            assert stressed["base"][arm][key] == pytest.approx(values[key], rel=1e-9)


def test_losses_reach_the_intended_stage(state):
    base, none, uneven = (study.simulate(state, "beh2", 9001, s) for s in ("base", "cal_none", "uneven"))
    assert np.all(none["calibration_loss"] == 0)
    np.testing.assert_allclose(none["endpoint_loss"], base["endpoint_loss"])
    np.testing.assert_allclose(uneven["calibration_loss"], uneven["endpoint_loss"])
    assert uneven["endpoint_loss"].mean() == pytest.approx(base["endpoint_loss"].mean())
    assert np.ptp(uneven["endpoint_loss"]) > 0


def test_drift_changes_only_the_endpoint_channel(state):
    fam = study.simulate(state, "beh2", 9001, "base")
    later = study.finish(fam, 8, study.REGISTER, 0., .1)
    np.testing.assert_array_equal(later["hist"], fam["hist"])
    for (sites, old), (same, new) in zip(fam["truth"], later["truth"], strict=True):
        assert sites == same and new[0, 0] < old[0, 0]


def test_uneven_loss_mixes_single_electron_losses(state):
    bank = state[0]
    fam, model, *_ = groups.prepare(state, "beh2", 9001)
    rates = np.linspace(1e-4, 8e-4, 8)
    view = groups.Groups(bank, model, [(0, 0, 0, 0)], rates)
    hf = bank.b["record"]["hf_index"]
    occupied = [q for q in range(8) if hf >> (7 - q) & 1]
    assert view.lossy[0][hf] == pytest.approx(1 - rates[occupied].sum())
    for q in occupied:
        assert view.lossy[0][hf ^ (1 << (7 - q))] == pytest.approx(rates[q])


def test_record_matches_its_rows():
    record = json.loads(study.library_path("beh2").with_name("planner_stress.json").read_bytes())["systems"]
    assert {k: len(v["rows"]) for k, v in record.items()} == dict(h4=24, lih=24, beh2=24)
    for system in record.values():
        for scenario, arms in study.report(system["rows"]).items():
            for arm, values in arms.items():
                for key, value in values.items():
                    assert value == pytest.approx(system["summary"][scenario][arm][key])
