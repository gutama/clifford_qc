"""Frozen validation scope and all-attempt summary accounting."""
import numpy as np
import pytest

pytest.importorskip("scipy")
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
