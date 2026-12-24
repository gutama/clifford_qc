"""Shot accounting and paired calibration draws in the readout shot-split screen."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import h2o_adaptive_groups as groups  # noqa: E402
from benchmarks import readout_shot_split as study  # noqa: E402
from benchmarks.sccg_core import load_bank_state  # noqa: E402


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    return load_bank_state("beh2", tmp_path_factory.mktemp("bank"))[0]


def test_larger_calibration_contains_the_smaller_one(state):
    one, four = (groups.simulate_family(state, "beh2", 9001, k) for k in (1, 4))
    assert one["hist"].sum() == study.REGISTER and four["hist"].sum() == 4 * study.REGISTER
    assert np.all(four["hist"] >= one["hist"])
    np.testing.assert_allclose(four["rates"], one["rates"])
    ratio = four["cal"].cal.parameter_variance / one["cal"].cal.parameter_variance
    np.testing.assert_allclose(ratio, .25, rtol=.1)


def test_family_runs_every_split_and_first_arm_is_the_current_planner(state):
    library = [tuple(g) for g in json.loads(study.library_path("beh2").read_bytes())["groups"]]
    row = study.run_family(state, "beh2", 9001, library)
    assert set(row["arms"]) == {f"{a}/{k}" for a in study.ARMS for k in study.FACTORS}
    earlier, _ = groups.run_family(state, "beh2", 9001, library, 1, 1)
    for new, old in (("current/1", "deployed"), ("library/1", "library")):
        for key in ("error", "shot"):
            assert row["arms"][new][key] == pytest.approx(earlier["arms"][old][key], rel=1e-9)


def test_summary_uses_the_current_planner_as_reference():
    rows = [dict(arms={"current/1": dict(error=1., shot=1.), "library/4": dict(error=0., shot=e)}) for e in (.5, 1.5)]
    out = study.summarize(rows)
    assert out["current/1"]["ratio"] == 1. and out["current/1"]["better"] == 0
    assert out["library/4"]["ratio"] == pytest.approx(.5) and out["library/4"]["better"] == 2


def test_record_matches_its_rows():
    record = json.loads((study.HERE / "readout_shot_split.json").read_bytes())["systems"]
    assert {k: len(v["rows"]) for k, v in record.items()} == dict(water=16, h4=32, lih=32, beh2=32)
    for system in record.values():
        for arm, values in study.summarize(system["rows"]).items():
            for key, value in values.items():
                assert value == pytest.approx(system["summary"][arm][key])
