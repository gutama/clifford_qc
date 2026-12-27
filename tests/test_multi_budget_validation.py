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


def test_16m_archived_arm_matches_pilot_drift_record_on_base(tmp_path) -> None:
    """At 16M without drift, current/1 matches pilot_drift.json exactly; under drift, final gate probe sees drifted readout."""
    saved = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "pilot_drift.json").read_bytes())
    row0 = saved["systems"]["beh2"]["rows"][0]
    state, library = pd.load("beh2", tmp_path)
    out = mb.run_family_budget(state, "beh2", row0["family"], library, 16_000_000)
    for key in ("error", "shot", "calibration", "direction"):
        assert out["scenarios"]["base"]["current/1"][key] == pytest.approx(
            row0["scenarios"]["base"]["current/1"][key], abs=1e-8
        )


def test_post_drift_gate_probe_sees_drifted_readout(tmp_path) -> None:
    """Epoch-2 gate refresh probe must sample with drifted (alpha, beta), not undrifted t.device(n)."""
    state, library = pd.load("beh2", tmp_path)
    bank, sector = state[:2]
    n = bank.n
    cfg = mb.stage_budgets(16_000_000, n)
    fam, _ = mb.simulate_base(state, "beh2", 9800, cfg["reg_0"], cfg["probe_shots"], cfg["pilot_archived"])
    drifted = mb.apply_post_drift_channel(fam, n, "drift_jump")
    a0, b0 = t.device(n)
    assert not np.allclose(drifted["alpha"], a0)
    assert not np.allclose(drifted["beta"], b0)
    # Check drifted (alpha, beta) matches the drifted truth channel matrices.
    for g, mat in drifted["truth"]:
        np.testing.assert_allclose(mat, t.channel(drifted["alpha"][g], drifted["beta"][g], True))
    # Verify evaluate_pre actually uses fam["alpha"], fam["beta"] rather than undrifted t.device(n).
    from benchmarks import h2o_adaptive_groups as study

    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    groups = study.Groups(bank, model, library, fam["endpoint_loss"])
    rates_end = dict(zip(t.locations(n), fam["rates"] * fam["drift"], strict=True))
    p_pre = t.twirl_zz(study.noisy(groups.gates, groups.lossy, rates_end), groups.zz)
    target, const = bank.target(fam["v"], fam["shift"])
    weights = [np.zeros((len(m), 2)) for m in groups.masks]
    for g_idx, idx_g in enumerate(groups.idx):
        weights[g_idx] = target[idx_g]
    counts = study.uniform(cfg["endpoint_current"], len(groups.groups))
    err_drifted, _ = mb.evaluate_pre(groups, p_pre, drifted, weights, counts, const, bank.root, cfg["probe_shots"])
    undrifted_probe_fam = dict(drifted, alpha=a0.copy(), beta=b0.copy())
    err_undrifted_probe, _ = mb.evaluate_pre(
        groups, p_pre, undrifted_probe_fam, weights, counts, const, bank.root, cfg["probe_shots"]
    )
    assert err_drifted != pytest.approx(err_undrifted_probe, abs=1e-6)


def test_pre_drift_calibration_invariant_to_post_drift_data(tmp_path) -> None:
    """Changing only post-drift scenarios or post-drift pilot/refresh draws must not alter pre-drift spending."""
    state, library = pd.load("beh2", tmp_path)
    out0 = mb.run_family_budget(state, "beh2", 9800, library, 4_000_000, post_drift_seed_offset=0)
    out1 = mb.run_family_budget(state, "beh2", 9800, library, 4_000_000, post_drift_seed_offset=7)
    # Pre-drift audit (shots + register histogram digest) is identical despite perturbed post-drift draws.
    assert out0["pre_drift_calibration"] == out1["pre_drift_calibration"]
    # Post-drift pilot/endpoint outputs actually changed (confirms perturbation took effect).
    assert out0["scenarios"]["before/drift_common_10"]["new"]["error"] != out1["scenarios"]["before/drift_common_10"]["new"]["error"]
    # Across all drift scenarios and post-drift perturbations, every arm's calibration spend equals its Epoch-1 lock.
    for out in (out0, out1):
        for sc in mb.SCENARIOS:
            for arm in ("current/1", "current", "new"):
                assert out["scenarios"][sc][arm]["calibration"] == out["pre_drift_calibration"][arm]["shots"]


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
    assert rec["schema_version"] == mb.SCHEMA_VERSION
    assert rec["calibration_timing"] == mb.CALIBRATION_TIMING
    assert rec["budgets"] == list(mb.BUDGETS)
    assert set(rec["systems"]) == set(mb.SYSTEMS)
    for sys_name, sys_data in rec["systems"].items():
        for b_tag, b_data in sys_data["budgets"].items():
            for row in b_data["rows"]:
                for sc in mb.SCENARIOS:
                    for arm in ("current/1", "current", "new"):
                        assert row["scenarios"][sc][arm]["calibration"] == row["pre_drift_calibration"][arm]["shots"]
            recomputed = mb.report(b_data["rows"])
            for sc, arms in recomputed.items():
                for arm, vals in arms.items():
                    for k, v in vals.items():
                        assert v == pytest.approx(b_data["summary"][sc][arm][k]), (sys_name, b_tag, sc, arm, k)


@pytest.mark.parametrize("study", ["multi_budget_validation", "drift_interval_coverage"])
def test_legacy_checkpoints_are_recomputed_and_valid_ones_reused(study, tmp_path, monkeypatch):
    """A matching family list alone cannot upgrade the old calibration schedule."""
    import sys

    from benchmarks import drift_interval_coverage as cov

    multi = study == "multi_budget_validation"
    runner = mb if multi else cov
    data = json.loads(RECORD.with_name(study + ".json").read_bytes())["systems"]["beh2"]
    rows = (data["budgets"]["16M"] if multi else data)["rows"][:2]
    row = rows[0]
    family = row["family"]
    tag = "_16M" if multi else ""
    single = tmp_path / f"fam_beh2{tag}_{family}.json"
    aggregate = tmp_path / f"beh2{tag}.json"
    output = tmp_path / "result.json"
    legacy = dict(row)
    del legacy["pre_drift_calibration"]
    single.write_text(json.dumps(legacy))
    aggregate.write_text(json.dumps(dict(rows=[legacy, rows[1]], families=[family, family + 1], budget=16_000_000)))
    # The second family already has a valid checkpoint and should survive a partial restart.
    mb.write_cached_rows(tmp_path / f"fam_beh2{tag}_{family + 1}.json", runner.SCHEMA_VERSION, rows[1:])
    calls = []

    def simulate(*args, **kwargs):
        calls.append(args[2])
        return row

    monkeypatch.setattr(runner, "_CACHE", {})
    monkeypatch.setattr(pd, "load", lambda *args: (None, None))
    monkeypatch.setattr(runner, "run_family_budget" if multi else "run_family", simulate)
    args = [study, "--systems", "beh2", "--start", str(family), "--n-mol", "2", "--jobs", "1",
            "--part-dir", str(tmp_path), "--cache", str(tmp_path), "--output", str(output)]
    if multi:
        args.extend(["--budgets", "16000000"])
    monkeypatch.setattr(sys, "argv", args)
    runner.main()
    assert calls == [family]
    result = json.loads(output.read_bytes())["systems"]["beh2"]
    assert (result["budgets"]["16M"] if multi else result)["rows"] == rows

    # A valid aggregate hit needs no family checkpoint. A broken aggregate
    # must fall back to the audited family without rerunning the simulation.
    original = single.read_bytes()
    single.unlink()
    runner.main()
    assert calls == [family]
    single.write_bytes(original)
    broken = json.loads(aggregate.read_bytes())
    broken["rows"][0]["scenarios"]["base"]["new"]["calibration"] += 1
    aggregate.write_text(json.dumps(broken))
    runner.main()
    assert calls == [family]
    assert json.loads(aggregate.read_bytes())["rows"] == rows

    # Precomputing families must not replace the final output.
    before = output.read_bytes()
    single.write_bytes(b'{"truncated":')
    monkeypatch.setattr(sys, "argv", args + ["--families", str(family)])
    runner.main()
    assert calls == [family, family]
    assert output.read_bytes() == before


def test_cache_rejects_wrong_identity_or_incomplete_audit(tmp_path):
    row = json.loads(RECORD.read_bytes())["systems"]["beh2"]["budgets"]["16M"]["rows"][0]
    path = tmp_path / "part.json"
    mb.write_cached_rows(path, mb.SCHEMA_VERSION, [row])
    key = (path, mb.SCHEMA_VERSION, "beh2", [row["family"]], row["budget"])
    assert mb.read_cached_rows(*key) == [row]
    for field, value in (("system", "lih"), ("family", -1), ("budget", 2_000_000)):
        mb.write_cached_rows(path, mb.SCHEMA_VERSION, [dict(row, **{field: value})])
        assert mb.read_cached_rows(*key) is None
    for field in ("schema_version", "calibration_timing"):
        mb.write_cached_rows(path, mb.SCHEMA_VERSION, [row])
        part = json.loads(path.read_bytes())
        part[field] = "legacy"
        path.write_text(json.dumps(part))
        assert mb.read_cached_rows(*key) is None
    row["pre_drift_calibration"]["new"]["hist_sha256"] = "bad"
    mb.write_cached_rows(path, mb.SCHEMA_VERSION, [row])
    assert mb.read_cached_rows(*key) is None
