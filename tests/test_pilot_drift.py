"""The pilot-under-drift screen: no drift reproduces the recorded pilots, and drift reaches the pilot."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import drift_aware_planner as drift  # noqa: E402
from benchmarks import pilot_drift as study  # noqa: E402
from benchmarks import planner_stress as stress  # noqa: E402


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    return study.load("beh2", tmp_path_factory.mktemp("bank"))


def test_no_drift_reproduces_the_pilot_record(loaded):
    state, library = loaded
    record = json.loads(study.library_path("beh2").with_name("efficient_pilot.json").read_bytes())
    saved = record["systems"]["beh2"]["rows"][0]
    assert saved["family"] == 8001
    arms = study.run_family(state, "beh2", 8001, library, ())["scenarios"]["base"]
    for name, other in (("current", "current"), ("new", "library/0.5")):
        for key, value in saved["arms"][other].items():
            assert arms[name][key] == pytest.approx(value, abs=1e-8)


def test_archived_pilot_sees_the_drift(loaded):
    state, _ = loaded
    fam = stress.simulate(state, "beh2", 8001, "base")
    key = 8001 + 10000 * (1 + study.t.SYSTEMS.index("beh2"))
    v, shift = study.archived_pilot(state, fam, key)
    np.testing.assert_allclose(v, fam["v"])
    assert shift == pytest.approx(fam["shift"])
    for scenario in study.DRIFTS:
        moved = drift.finish(fam, state[0].n, study.REGISTER, scenario)
        assert moved["cal"] is fam["cal"]
        assert not np.allclose(study.archived_pilot(state, fam | dict(truth=moved["truth"]), key)[0], v)
