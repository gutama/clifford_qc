"""The joint planner and pilot declaration is consistent and its runner cannot start early."""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import joint_planner_confirmatory as conf  # noqa: E402

DECL = conf.load()


def fake(cohort, both, pilot):
    """Rows whose candidate error is `both` times the current method's and `pilot` times the archived pilot's."""
    rng = np.random.default_rng(0)

    def arm(ms):
        return dict(error=0., shot=float(ms), calibration=320000, direction=0.)

    def arms():
        x = both * rng.uniform(.9, 1.1)
        return {"current/1": arm(1.), "current": arm(both / pilot), "new": arm(x)}

    return [dict(family=f, scenarios={s: arms() for s in conf.SCENARIOS}) for f in conf.families(cohort)]


def decide(ratios=None):
    small = dict(DECL, bootstrap_resamples=300)
    tests = {}
    for name, c in conf.cohorts(small).items():
        tests |= conf.evaluate(fake(c, *(ratios or {}).get(name, (.05, .5))), c, small)
    return conf.finalize(small, tests)


def test_declaration_is_consistent():
    # Completed study: the frozen declaration swept unrelated clifford_qc/ imports via __init__,
    # so verify schema, families, method defaults, and study-local sources.
    study_sources = {k: v for k, v in DECL["source_sha256"].items() if not k.startswith("clifford_qc/")}
    conf.check(dict(DECL, source_sha256=study_sources))
    tests = [t for c in DECL["cohorts"] for t in conf.declared_tests(c)]
    assert len(tests) == len({t[0] for t in tests}) == 28
    assert {t[0].split("/")[0] for t in tests if t[1] == "pilot"} == {"water", "h4"}


def test_used_or_shared_families_changed_methods_and_sources_are_refused(monkeypatch):
    bad = copy.deepcopy(DECL)
    bad["cohorts"][0]["family_start"] = 8401
    with pytest.raises(ValueError, match="used families"):
        conf.check(bad)
    bad = copy.deepcopy(DECL)
    bad["cohorts"][0]["family_start"] = bad["cohorts"][1]["family_start"]
    with pytest.raises(ValueError, match="another cohort"):
        conf.check(bad)
    bad = copy.deepcopy(DECL)
    bad["cohorts"][0]["max_ratio"]["both"]["during/drift_jump"] = 1.
    with pytest.raises(ValueError, match="not a valid test"):
        conf.check(bad)
    with pytest.raises(ValueError, match="differs"):
        conf.check(dict(DECL, source_sha256={"benchmarks/pilot_drift.py": "0" * 64}))
    monkeypatch.setattr(conf.study, "SCALE", 1.)
    with pytest.raises(ValueError, match="method differs"):
        conf.check(DECL)


def test_a_draft_cannot_run():
    with pytest.raises(RuntimeError, match="reviewed and frozen"):
        conf.require_frozen(dict(DECL, status="draft"))


def test_every_claim_can_fail_and_secondaries_need_the_primary():
    assert decide()["all_passed"]
    out = decide({"water": (.7, .5)})
    assert not out["primary_passed"] and not any(v["claimed"] for v in out["secondary"].values())
    out = decide({"h4": (.05, 1.1), "lih": (.2, .5)})
    failed = {k for k, v in out["secondary"].items() if not v["claimed"]}
    assert out["primary_passed"] and not out["all_passed"]
    assert failed == {"lih/both/before/drift_jump"} | {t[0] for t in conf.declared_tests(conf.cohorts(DECL)["h4"])
                                                     if t[1] == "pilot"}


def test_runner_reproduces_an_exploratory_family(tmp_path):
    saved = json.loads(conf.EXPLORATORY.read_bytes())["systems"]["beh2"]["rows"][0]
    row = conf.one(("beh2", saved["family"], str(tmp_path)))
    for scenario, arms in saved["scenarios"].items():
        for arm, values in arms.items():
            assert row["scenarios"][scenario][arm] == pytest.approx(values, abs=1e-8)


def test_committed_verdict_follows_from_the_family_rows():
    tests = {}
    for name, cohort in conf.cohorts(DECL).items():
        part = json.loads(conf.part_path(name).read_bytes())
        assert part["declaration_sha256"] == conf.sha256(conf.DECLARATION)
        assert [r["family"] for r in part["rows"]] == conf.families(cohort)
        tests |= conf.evaluate(part["rows"], cohort, DECL)
    new, old = conf.finalize(DECL, tests), json.loads(conf.OUTPUT.read_bytes())
    assert new["all_passed"] and old["all_passed"]
    for name, values in tests.items():
        assert values["ratio"] == pytest.approx(old["tests"][name]["ratio"])
        assert values["upper_limits"] == pytest.approx(old["tests"][name]["upper_limits"])
