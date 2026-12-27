"""Invariants and record-consistency tests for correlated_combined.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks import correlated_combined as cc  # noqa: E402
from benchmarks import mixed_channel as mc  # noqa: E402
from benchmarks import run_mixed_channel as t  # noqa: E402
from benchmarks.h2o_pooled_design import walsh  # noqa: E402
from benchmarks.sccg_state_loss import jump_probabilities  # noqa: E402

RECORD = Path(__file__).resolve().parents[1] / "benchmarks" / "correlated_combined.json"


def test_correlated_pilot_recovers_exact_subspace_direction_without_noise() -> None:
    """Data-driven full-covariance pilot must recover the exact correlated-reference subspace root."""
    for case_name in ("beh2_corr_q20_subspace", "hubbard4_u2_subspace"):
        spec = cc.build_case_spec(case_name)
        n = spec["n"]
        # Identity readout and zero gate noise
        eye_hist = np.eye(1 << n, dtype=np.int64) * 1000
        est = cc.make_scaled_analysis(
            eye_hist, np.zeros((n + n // 2, 2), dtype=np.int64), spec["eb"], np.array([0.0, 1.0]), 0.0
        )
        # Force exact identity blocks and zero gate log_inverse
        est.blocks = [([q], np.eye(2)) for q in range(n)]
        est.dual = [([q], np.eye(2)) for q in range(n)]
        est.fit = type(est.fit)(np.zeros_like(est.fit.log_inverse), est.fit.gradient, est.fit.variances)
        pilot = cc.CorrelatedPilot(spec, est, spec["eb"].target_loc)
        mu, _ = pilot.estimate_words(spec["clean_raw"] * 1e5)
        _, v, shift = cc.solve_words(spec["bank"], mu)
        assert abs(shift - spec["exact_root"]) < 1e-7
        assert abs(cc.exact_quotient_on_psi(spec, v) - spec["exact_root"]) < 1e-7


def test_correlated_loss_jacobian_matches_exact_jump_probabilities() -> None:
    """Endpoint loss columns for correlated states must match exact dephased orbital-loss shifts."""
    spec = cc.build_case_spec("beh2_corr_q50")
    n = spec["n"]
    occ, deph_raw, _ = jump_probabilities(spec["bank"], spec["psi"])
    true_p = np.abs(spec["psi"][spec["eb"].basis]) ** 2
    dual = [([q], np.eye(2)) for q in range(n)]
    zero_log = np.zeros(n + n // 2)
    j_list = cc.correlated_loss_jacobian(
        spec, spec["clean_raw"], dual, true_p,
        spec["pz_idx"], spec["pz_m"], spec["pz_s"], spec["pz_l"], zero_log,
    )
    w_clean = walsh(spec["clean_raw"])
    for q in range(n):
        w_deph = walsh(deph_raw[q])
        for g, (masks, signs) in enumerate(zip(spec["pz_m"], spec["pz_s"], strict=True)):
            # Under rate eps_q on occupied site q, state shifts by eps_q * occ[q] * (deph_raw[q] - clean_raw).
            exact_deriv = occ[q] * (w_deph[g, masks] - w_clean[g, masks]) * signs
            np.testing.assert_allclose(j_list[g][:, q], exact_deriv, atol=1e-10)


def test_correlated_drift_jacobian_matches_finite_difference() -> None:
    """Measurement-only correlated drift Jacobian must match exact readout perturbation derivatives."""
    spec = cc.build_case_spec("beh2_corr_q50")
    n = spec["n"]
    alpha, beta = t.device(n)
    old_blocks = [([q], t.channel(alpha[[q]], beta[[q]], False)) for q in range(n)]
    dual = [(g, np.linalg.inv(m)) for g, m in old_blocks]
    before = spec["clean_raw"]
    p_obs = mc.apply(before, old_blocks)
    zero_log = np.zeros(n + n // 2)
    pred = cc.correlated_drift_jacobian(
        n, p_obs, dual, alpha, beta, spec["pz_m"], spec["pz_s"], spec["pz_l"], zero_log
    )
    step = 1e-5
    for col in (0, 3, n, 2 * n - 1, 2 * n):
        move = np.zeros(2 * n)
        move[slice(None) if col == 2 * n else col] = step
        a1, b1 = alpha * (1.0 + move[:n]), beta * (1.0 + move[n:])
        new_blocks = [([q], t.channel(a1[[q]], b1[[q]], False)) for q in range(n)]
        after = walsh(mc.apply(mc.apply(before, new_blocks), dual))
        clean = walsh(before)
        for g, (masks, signs) in enumerate(zip(spec["pz_m"], spec["pz_s"], strict=True)):
            exact = (after[g, masks] - clean[g, masks]) * signs / step
            np.testing.assert_allclose(pred[g][:, col], exact, atol=1e-6)


def test_committed_record_matches_its_rows() -> None:
    if not RECORD.exists():
        pytest.skip("correlated_combined.json not yet generated")
    rec = json.loads(RECORD.read_bytes())
    assert rec["total_shots"] == cc.TOTAL_SHOTS
    expected_keys = {f"{c}__{p}" for c, p in cc.ALL_CASES}
    assert set(rec["cases"]) == expected_keys
    for key_name, c_data in rec["cases"].items():
        recomputed = cc.summarize_case(c_data["rows"])
        for sc in cc.SCENARIOS:
            for arm in cc.ARMS:
                assert recomputed[sc]["arms"][arm]["sampled_rmse"] == pytest.approx(
                    c_data["summary"][sc]["arms"][arm]["sampled_rmse"]
                )
                assert recomputed[sc]["arms"][arm]["cov_root_drift"] == pytest.approx(
                    c_data["summary"][sc]["arms"][arm]["cov_root_drift"]
                )
            for pair, vals in recomputed[sc]["paired"].items():
                assert vals["sampled_ratio"] == pytest.approx(
                    c_data["summary"][sc]["paired"][pair]["sampled_ratio"]
                )
