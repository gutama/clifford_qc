"""Invariants of the continuous-drift benchmark and consistency of its committed record."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import continuous_drift_study as cd  # noqa: E402
from benchmarks import rank_coupling_study as rc  # noqa: E402
from benchmarks.summarize_rank_coupling import compact, load  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "benchmarks" / "continuous_drift_study.json.gz"


@pytest.mark.parametrize("sequential", [False, True])
def test_segments_conserve_shots_and_hold_equal_totals(sequential: bool) -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 5000, size=37)
    plan = cd.in_segments(counts, 16, rng, sequential)
    np.testing.assert_array_equal(plan.sum(0), counts)
    assert plan.min() >= 0 and np.ptp(plan.sum(1)) <= (1 if sequential else 37)
    if not sequential:
        assert np.ptp(plan, axis=0).max() <= 1


@pytest.mark.parametrize("scenario", cd.SCENARIOS)
def test_paths_start_at_one_and_reach_the_declared_size(scenario: str) -> None:
    path = cd.RatePath(scenario, 8, np.random.default_rng(3))
    np.testing.assert_allclose(path(0.0), 1.0)
    final = path(1.0) - 1.0
    if scenario == "ramp":
        np.testing.assert_allclose(final, rc.DRIFT)
    if scenario.startswith("double"):
        assert sorted(final.sum(0)) == [0.0] * 7 + [2.0]
    if scenario == "walk":
        draws = [cd.RatePath("walk", 8, np.random.default_rng(s))(1.0) - 1 for s in range(200)]
        assert np.std(draws) == pytest.approx(rc.DRIFT, rel=0.05)


def test_pooled_expectation_follows_each_settings_own_exposure() -> None:
    d = rc.Design("beh2_q20", Path("unused"))
    a, b = rc.t.device(d.n)
    groups = [[0, 1, 2], [3, 4, 5], [6, 7]]
    path = cd.RatePath("double_ramp", d.n, np.random.default_rng(1))
    channels = [cd.channel_at(a, b, groups, path, u) for u in (0.0, 1.0)]
    counts = np.full(d.groups, 1000)
    plan = np.zeros((2, d.groups), dtype=np.int64)
    plan[0, ::2], plan[1, 1::2] = 1000, 1000
    hist, mean = cd.measured(d.ideal, plan, channels, np.random.default_rng(2))
    np.testing.assert_array_equal(hist.sum(1), counts)
    for k in (0, 1):
        np.testing.assert_allclose(mean[k::2], rc.mc.apply(d.ideal, channels[k])[k::2], atol=1e-12)


def test_without_drift_order_changes_no_expected_error() -> None:
    row = cd.run_cell(rc.Design("beh2_q20", Path("unused")), 4_000_000, 0)["scenarios"]["none"]
    assert row["interleaved"]["mse"] == pytest.approx(row["interleaved_sequential"]["mse"], rel=1e-9)


@pytest.mark.skipif(not RECORD.exists(), reason="declared, not yet evaluated")
def test_committed_record_reproduces() -> None:
    record = load(RECORD)
    assert record["schema"] == cd.SCHEMA
    for cell in record["cells"].values():
        assert [r["family"] for r in cell["rows"]] == list(range(1000, 1000 + len(cell["rows"])))
        again = cd.summarize(cell["rows"])
        for name, c in cell["summary"]["declared"].items():
            assert again["declared"][name] == pytest.approx(c)
    cell = record["cells"]["beh2_q20@16M"]
    row = compact(cd.run_cell(rc.Design("beh2_q20", Path("unused")), 16_000_000, 1000))["scenarios"]
    for s, arms in cell["rows"][0]["scenarios"].items():
        for a, values in arms.items():
            assert row[s][a] == pytest.approx(values, rel=1e-4)
