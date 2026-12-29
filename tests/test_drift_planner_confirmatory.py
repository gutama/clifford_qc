"""The drift-planner declaration is consistent and its runner cannot start early."""
import copy
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import drift_planner_confirmatory as conf  # noqa: E402

DECL = conf.load()


def fake(cohort, ratio):
    """Rows in which the candidate's error is `ratio` times the comparator's, with some scatter."""
    rng = np.random.default_rng(0)

    def arm(ms):
        return dict(error=0., shot=float(ms), calibration=320000)

    return [dict(family=f, scenarios={s: {DECL["comparator"]: arm(1.), DECL["candidate"]: arm(ratio * rng.uniform(.9, 1.1))}
                                      for s in cohort["max_ratio"]}) for f in conf.families(cohort)]


def decide(ratios=None, default=.05):
    small = dict(DECL, bootstrap_resamples=300)
    tests = {}
    for name, c in conf.cohorts(small).items():
        tests |= conf.evaluate(fake(c, (ratios or {}).get(name, default)), c, small)
    return conf.finalize(small, tests)


def test_declaration_is_consistent():
    # Completed study: the frozen declaration swept unrelated clifford_qc/ imports via __init__,
    # so verify schema, families, and study-local sources (matching test_sccg_zz_confirmatory).
    study_sources = {k: v for k, v in DECL["source_sha256"].items() if not k.startswith("clifford_qc/")}
    conf.check(dict(DECL, source_sha256=study_sources))
    assert sum(len(c["max_ratio"]) for c in DECL["cohorts"]) == 15
    assert DECL["drift_prior"] == conf.study.DRIFT


def test_used_or_shared_families_and_changed_sources_are_refused():
    bad = copy.deepcopy(DECL)
    bad["cohorts"][0]["family_start"] = 6501
    with pytest.raises(ValueError, match="used families"):
        conf.check(bad)
    bad = copy.deepcopy(DECL)
    bad["cohorts"][1]["family_start"] = 7100
    with pytest.raises(ValueError, match="another cohort"):
        conf.check(bad)
    with pytest.raises(ValueError, match="differs"):
        conf.check(dict(DECL, source_sha256={"benchmarks/planner_stress.py": "0" * 64}))


def test_a_draft_cannot_run():
    with pytest.raises(RuntimeError, match="reviewed and frozen"):
        conf.require_frozen(dict(DECL, status="draft"))


def test_every_claim_can_fail_and_secondaries_need_the_primary():
    assert decide()["all_passed"]
    out = decide({"beh2_combined": 1.1})
    assert not out["primary_passed"] and not any(v["claimed"] for v in out["secondary"].values())
    out = decide({"water": .5})
    assert out["primary_passed"] and not out["all_passed"]
    assert out["secondary"]["water/base"]["claimed"]
    assert not out["secondary"]["water/drift_jump"]["claimed"]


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
