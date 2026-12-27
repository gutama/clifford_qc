"""Invariants and record-consistency tests for confidence interval coverage under readout drift."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import drift_aware_planner as drift  # noqa: E402
from benchmarks import drift_interval_coverage as cov  # noqa: E402
from benchmarks import h2o_adaptive_groups as study  # noqa: E402
from benchmarks import pilot_drift as pd  # noqa: E402
from benchmarks import planner_stress as stress  # noqa: E402
from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks.h2o_pooled_design import draw, estimate  # noqa: E402
from benchmarks.readout_shot_split import REGISTER  # noqa: E402
from benchmarks.sccg_core import interval_general, score_tables_general  # noqa: E402
from benchmarks.sccg_readout_groups import scaled_calibration  # noqa: E402
from paper_calibrated_subspace.covariance import Analysis, spatial_fit  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "benchmarks" / "drift_interval_coverage.json"


@pytest.fixture(scope="module")
def beh2_loaded(tmp_path_factory):
    return pd.load("beh2", tmp_path_factory.mktemp("bank"))


def test_groups_interval_matches_sccg_interval_general(beh2_loaded) -> None:
    """Standard variance components (shot, reg, gate) must match sccg_core.interval_general."""
    state, library = beh2_loaded
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam = stress.simulate(state, "beh2", 9001, "base")
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    groups = study.Groups(bank, model, library, fam["endpoint_loss"])
    target, const = bank.target(fam["v"], fam["shift"])
    design = study.Design(model, sector, bank.words)
    pool = study.endpoint_shots(n) + REGISTER
    weights, counts, shots = drift.DriftPlanner(groups, design, sector, fam, target, pool, hf).plan(None)[:3]
    final = drift.finish(fam, n, int(shots), "base")

    rng_ref = np.random.default_rng([20261225, final["seed"]])
    alpha0, beta0 = t.device(n)
    rates = final["rates"] * final["drift"]
    refresh = t.probe(alpha0, beta0, rates, final["loss"], rng_ref)
    p_true = study.noisy(groups.gates, groups.lossy, dict(zip(t.locations(n), rates, strict=True)))
    p_true = t.apply(t.twirl_zz(p_true, groups.zz), final["truth"])
    h_obs = draw(p_true, counts, np.random.default_rng(77)).astype(np.int64)

    iv = cov.groups_interval(groups, final["hist"], refresh, weights, const, h_obs, hf)
    assert not iv["failed"]

    # Build matching Analysis with scaled_calibration and verify interval_general agrees identically.
    est = Analysis.__new__(Analysis)
    est.hist, est.refresh = final["hist"], refresh
    est.n = n
    est.sites, est.learned, est.edges, _, est.alpha = scaled_calibration(final["hist"])
    est.blocks = est.learned
    est.dual = [(g, np.linalg.inv(m)) for g, m in est.blocks]
    cal = t.assignment(*np.array([[b[1, 0], b[0, 1]] for _, b in est.sites]).T)
    est.refresh_shots = 20_000
    est.fit = spatial_fit(cal.cal, refresh, 20_000)
    tables, scaled_w = score_tables_general(est, weights, groups.masks, groups.sign, groups.loc)
    ratio_g, den_g, parts_g = interval_general(est, h_obs, tables, scaled_w, groups.masks, groups.loc, const)
    assert ratio_g == pytest.approx(iv["ratio"], abs=1e-12)
    assert den_g == pytest.approx(iv["denominator"], abs=1e-12)
    assert parts_g is not None
    np.testing.assert_allclose(parts_g, [iv["shot"], iv["reg"], iv["gate"]], rtol=1e-10, atol=1e-12)


def test_observed_drift_variance_matches_finite_difference(beh2_loaded) -> None:
    """Measurement-only drift variance must equal DRIFT^2 * ||d(r/d)/d(delta)||^2 under readout perturbations."""
    state, library = beh2_loaded
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam = stress.simulate(state, "beh2", 9001, "base")
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    groups = study.Groups(bank, model, library, fam["endpoint_loss"])
    target, const = bank.target(fam["v"], fam["shift"])
    design = study.Design(model, sector, bank.words)
    pool = study.endpoint_shots(n) + REGISTER
    weights, counts, _ = drift.DriftPlanner(groups, design, sector, fam, target, pool, hf).plan(REGISTER)[:3]

    alpha0, beta0 = t.device(n)
    # Use exact product readout channel so finite-difference matches product drift derivative cleanly.
    old_blocks = [([q], t.channel(alpha0[[q]], beta0[[q]], False)) for q in range(n)]
    dual = [(g, np.linalg.inv(m)) for g, m in old_blocks]
    before = groups.lossy
    p_obs = t.apply(before, old_blocks)
    gain = [np.ones(len(m)) for m in groups.masks]
    tables = [t.apply(x, old_blocks, inverse=True) for x in groups.score_tables(weights)]
    (r0, d0), _ = estimate(p_obs, tables, const, population=True)
    g_vec = np.array([1.0 / d0, -r0 / (d0**2)])
    w_lin = np.vstack(weights) @ g_vec
    pred_var = cov.observed_drift_variance(groups, p_obs, dual, alpha0, beta0, gain, w_lin, drift.DRIFT)

    eps = 1e-5
    fd_grad = []
    for col in range(2 * n + 1):
        move = np.zeros(2 * n)
        move[slice(None) if col == 2 * n else col] = eps
        a1, b1 = alpha0 * (1.0 + move[:n]), beta0 * (1.0 + move[n:])
        new_blocks = [([q], t.channel(a1[[q]], b1[[q]], False)) for q in range(n)]
        (r1, d1), _ = estimate(t.apply(before, new_blocks), tables, const, population=True)
        fd_grad.append((r1 / d1 - r0 / d0) / eps)
    fd_var = float(1e6 * (drift.DRIFT**2) * float(np.dot(fd_grad, fd_grad)))
    assert pred_var == pytest.approx(fd_var, rel=1e-4, abs=1e-8)


def test_pre_drift_calibration_invariant_to_post_drift_data(beh2_loaded) -> None:
    """Changing only post-drift scenarios or post-drift pilot/endpoint draws must not alter pre-drift spending."""
    state, library = beh2_loaded
    out0 = cov.run_family(state, "beh2", 9840, library, post_drift_seed_offset=0)
    out1 = cov.run_family(state, "beh2", 9840, library, post_drift_seed_offset=11)
    assert out0["pre_drift_calibration"] == out1["pre_drift_calibration"]
    assert out0["scenarios"]["before/drift_common_10"]["new"]["draw_root"] != out1["scenarios"]["before/drift_common_10"]["new"]["draw_root"]
    for out in (out0, out1):
        for sc in cov.SCENARIOS:
            for arm in cov.ARMS:
                assert out["scenarios"][sc][arm]["calibration"] == out["pre_drift_calibration"][arm]["shots"]


def test_post_drift_gate_probe_sees_drifted_readout(beh2_loaded) -> None:
    """End-of-run gate refresh probe in evaluate_with_coverage must use drifted final['alpha'], final['beta']."""
    from benchmarks import multi_budget_validation as mb

    state, library = beh2_loaded
    bank, sector = state[:2]
    n, hf = bank.n, bank.b["record"]["hf_index"]
    fam, _ = mb.simulate_base(state, "beh2", 9840, REGISTER, 20_000, t.PILOT)
    drifted = mb.apply_post_drift_channel(fam, n, "drift_jump")
    model = study.Model(bank, study.pair_circuits(), fam["cal"], fam["early"])
    groups = study.Groups(bank, model, library, fam["endpoint_loss"])
    rates_end = dict(zip(t.locations(n), fam["rates"] * fam["drift"], strict=True))
    p_pre = t.twirl_zz(study.noisy(groups.gates, groups.lossy, rates_end), groups.zz)
    target, const = bank.target(fam["v"], fam["shift"])
    design = study.Design(model, sector, bank.words)
    pool = study.endpoint_shots(n) + REGISTER
    weights, counts, _ = drift.DriftPlanner(groups, design, sector, fam, target, pool, hf).plan(REGISTER)[:3]
    res_drifted = cov.evaluate_with_coverage(
        groups, p_pre, drifted, weights, counts, const, bank.root, bank.exact(fam["v"]), hf, np.random.default_rng(7)
    )
    a0, b0 = t.device(n)
    undrifted_probe_final = dict(drifted, alpha=a0.copy(), beta=b0.copy())
    res_undrifted = cov.evaluate_with_coverage(
        groups, p_pre, undrifted_probe_final, weights, counts, const, bank.root, bank.exact(fam["v"]), hf, np.random.default_rng(7)
    )
    assert res_drifted["pop_error"] != pytest.approx(res_undrifted["pop_error"], abs=1e-6)
    assert res_drifted["draw_root"] != pytest.approx(res_undrifted["draw_root"], abs=1e-6)


def test_committed_record_matches_its_rows() -> None:
    if not RECORD.exists():
        pytest.skip("drift_interval_coverage.json not yet generated")
    rec = json.loads(RECORD.read_bytes())
    assert rec["schema_version"] == cov.SCHEMA_VERSION
    assert rec["calibration_timing"] == "pre_drift_locked"
    assert set(rec["systems"]) == set(cov.SYSTEMS)
    for sys_name, sys_data in rec["systems"].items():
        for row in sys_data["rows"]:
            for sc in cov.SCENARIOS:
                for arm in cov.ARMS:
                    assert row["scenarios"][sc][arm]["calibration"] == row["pre_drift_calibration"][arm]["shots"]
        recomputed = cov.summarize_rows(sys_data["rows"])
        for sc, arms in recomputed.items():
            for arm, vals in arms.items():
                saved = sys_data["summary"][sc][arm]
                assert vals["den_failures"] == saved["den_failures"]
                assert vals["sampled_rmse_root"] == pytest.approx(saved["sampled_rmse_root"])
                for kind in cov.INTERVALS:
                    assert vals["intervals"][kind]["hits_root"] == saved["intervals"][kind]["hits_root"]
                    assert vals["intervals"][kind]["mean_width"] == pytest.approx(saved["intervals"][kind]["mean_width"])
                    assert vals["intervals"][kind]["mc_cov_root"] == pytest.approx(saved["intervals"][kind]["mc_cov_root"])
