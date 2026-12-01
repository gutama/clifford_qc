"""Frozen validation scope and all-attempt summary accounting."""
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import check_finite_shot_validation as checker
from benchmarks import reanalyze_finite_shot_stress as diagnostic
from benchmarks import run_finite_shot_validation as validation


def test_validation_declaration_and_natural_cases():
    d = validation.declaration()
    assert sum(c["replicas"]*len(c["arms"]) for c in d["cases"]) == 608
    assert sum(len(c["arms"]) for c in d["cases"] if c["kind"] == "calibration") == 4
    for case in d["cases"]:
        if case["kind"] == "stress":
            _, meta = validation.build(case, d)
            assert meta["exact_overlap_condition"] >= 1000
            assert len(meta["determinants"]) == 5
            assert meta["generators"][0] == "I"
            assert meta["rank"] == 3
            assert np.isclose(sum(meta["probabilities"]), 1)


def test_validation_summary_counts_failed_and_false_stops():
    d = validation.declaration()
    systems = [{"exact_span_root": -1., "rank": 2} for _ in d["cases"]]
    common = {"case": 0, "arm": "targeted_cv", "shots": 100, "measured_solves": 1,
              "bootstrap_solves": 64, "looks": [{"retained_rank": 2}]}
    rows = [
        {**common, "replica": 0, "status": "target_met", "estimate": -1.01,
         "interval": {"lower": -1.02, "upper": -.99}},
        {**common, "replica": 1, "status": "failed", "estimate": None, "interval": None},
        {**common, "replica": 2, "status": "schedule_exhausted", "estimate": -1.,
         "interval": None},
    ]
    s = validation.summarize(rows, systems, d)[0]
    assert s["attempts"] == 3 and s["intervals"] == 1 and s["covered"] == 1
    assert s["unconditional_coverage"] == pytest.approx(1/3)
    assert s["conditional_coverage"] == 1.
    assert s["true_stops"] == 0 and s["false_stops"] == 1
    assert s["failures"] == 1 and s["exhausted"] == 1
    assert not s["undercoverage_rejected"] and not s["completed"]


@pytest.mark.parametrize("field", ["energy", "ground_error_mHa", "span_error_mHa",
                                   "below_ground", "draws", "intervals", "span_coverage"])
def test_compact_prd_arm_rejects_inconsistent_evidence(field):
    record = checker.prd.load_record(checker.ROOT/"docs/restart/finite_shot_validation_index.json.gz")
    campaign = record["prd"]
    row = deepcopy(campaign["rows"][0])
    checker.check_prd_arms(row, campaign["policy"])
    arm = next(a for a in row["arms"] if a["status"] == "ok" and a["bootstrap"] is not None)
    if field == "below_ground":
        arm[field] = not arm[field]
    elif field == "draws":
        arm["bootstrap"][field].pop()
    elif field == "intervals":
        arm["bootstrap"][field]["0.95"][0] += 1.
    elif field == "span_coverage":
        arm["bootstrap"][field]["0.95"] = not arm["bootstrap"][field]["0.95"]
    else:
        arm[field] += 1.
    with pytest.raises(AssertionError):
        checker.check_prd_arms(row, campaign["policy"])


def test_posthoc_arm_rejects_inconsistent_energy():
    record = checker.prd.load_record(checker.ROOT/"docs/restart/finite_shot_validation_index.json.gz")
    posthoc = checker.prd.load_record(checker.ROOT/"docs/restart/finite_shot_stress_posthoc.json.gz")
    row = deepcopy(posthoc["rows"][0])
    system = record["acquisition"]["systems"][row["case"]]
    checker.check_posthoc_arms(row, system, diagnostic.POLICIES)
    arm = next(a for a in row["arms"] if a["failure"] is None)
    arm["energy"] += 1.
    with pytest.raises(AssertionError):
        checker.check_posthoc_arms(row, system, diagnostic.POLICIES)


def test_posthoc_source_requires_clean_matching_acquisition_inputs(monkeypatch):
    recorded = {"package_tree": "package", "environment": {"threads": 1},
                "sha256": {"producer": "original"}}
    monkeypatch.setattr(validation, "identity", lambda d: {**recorded, "commit": "later"})
    diagnostic.verify_replay_source({}, recorded)
    monkeypatch.setattr(validation, "identity", lambda d: {**recorded, "sha256": {}})
    with pytest.raises(ValueError, match="sha256"):
        diagnostic.verify_replay_source({}, recorded)

    def dirty(_):
        raise ValueError("execute only with clean committed scientific sources")

    monkeypatch.setattr(validation, "identity", dirty)
    with pytest.raises(ValueError, match="clean committed"):
        diagnostic.verify_replay_source({}, recorded)
