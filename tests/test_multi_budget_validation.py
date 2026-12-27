"""Invariants and record-consistency tests for multi-budget validation (2M, 4M, 8M, 16M)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import multi_budget_validation as mb  # noqa: E402
from benchmarks import pilot_drift as pd  # noqa: E402
from benchmarks import run_mixed_channel as t  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "benchmarks" / "multi_budget_validation.json"


def test_stage_budgets_conserve_total_shots_at_every_budget() -> None:
    for n in (8, 10):
        for budget in mb.BUDGETS:
            cfg = mb.stage_budgets(budget, n)
            assert cfg["pilot_archived"] + cfg["gate_probes"] + cfg["reg_0"] + cfg["endpoint_current"] == budget
            assert cfg["pilot_new"] + cfg["gate_probes"] + cfg["pool_new"] == budget
            assert cfg["pilot_archived"] % 4 == 0
            assert cfg["pilot_new"] * 2 == cfg["pilot_archived"]
            assert cfg["reg_0"] >= mb.REG_FLOOR
        # Exact 16M parity with archived pilot_drift constants.
        c16 = mb.stage_budgets(16_000_000, n)
        assert c16["pilot_archived"] == t.PILOT
        assert c16["reg_0"] == mb.REGISTER
        assert c16["probe_shots"] == 20_000
        assert c16["endpoint_current"] == 16_000_000 - t.PILOT - 400_000 - 60_000 * n


def test_16m_matches_pilot_drift_record_exactly(tmp_path) -> None:
    saved = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "pilot_drift.json").read_bytes())
    row0 = saved["systems"]["beh2"]["rows"][0]
    state, library = pd.load("beh2", tmp_path)
    out = mb.run_family_budget(state, "beh2", row0["family"], library, 16_000_000)
    for sc in mb.SCENARIOS:
        for arm in ("current/1", "current", "new"):
            for key in ("error", "shot", "calibration", "direction"):
                assert out["scenarios"][sc][arm][key] == pytest.approx(row0["scenarios"][sc][arm][key], abs=1e-8)


def test_count_aware_helpers_match_archived_at_20k() -> None:
    alpha, beta = t.device(8)
    cal = mb.assignment_for_shots(alpha, beta, mb.REGISTER)
    ref_cal = t.assignment(alpha, beta)
    np.testing.assert_allclose(cal.cal.parameter_variance, ref_cal.cal.parameter_variance, atol=0, rtol=1e-14)
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    rates = t.pattern(12345, 8)
    loss = np.full(2, 0.00025)
    e1 = mb.probe_with_shots(alpha, beta, rates, loss, rng1, 20_000, early=True)
    e2 = t.probe(alpha, beta, rates, loss, rng2, early=True)
    np.testing.assert_array_equal(e1, e2)
    f1 = mb.fit_decay_with_shots(cal.cal, e1, 20_000)
    f2 = t.fit_decay(ref_cal.cal, e2)
    np.testing.assert_allclose(f1.log_inverse, f2.log_inverse, atol=1e-14)
    np.testing.assert_allclose(f1.gradient, f2.gradient, atol=1e-14)
    np.testing.assert_allclose(f1.variances, f2.variances, atol=1e-14)


def test_committed_record_matches_its_rows() -> None:
    if not RECORD.exists():
        pytest.skip("multi_budget_validation.json not yet generated")
    rec = json.loads(RECORD.read_bytes())
    assert rec["budgets"] == list(mb.BUDGETS)
    assert set(rec["systems"]) == set(mb.SYSTEMS)
    for sys_name, sys_data in rec["systems"].items():
        for b_tag, b_data in sys_data["budgets"].items():
            recomputed = mb.report(b_data["rows"])
            for sc, arms in recomputed.items():
                for arm, vals in arms.items():
                    for k, v in vals.items():
                        assert v == pytest.approx(b_data["summary"][sc][arm][k]), (sys_name, b_tag, sc, arm, k)
