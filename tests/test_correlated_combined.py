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


def test_pre_drift_calibration_invariant_to_post_drift_data() -> None:
    """Changing only post-drift channels, probes, or pilot draws must leave pre-drift spending fixed."""
    for case_name in ("beh2_corr_q20_subspace", "beh2_corr_q50"):
        out0 = cc.run_family(case_name, "guadalupe", 9920, post_drift_seed_offset=0)
        out1 = cc.run_family(case_name, "guadalupe", 9920, post_drift_seed_offset=13)
        assert out0["pre_drift_calibration"] == out1["pre_drift_calibration"]
        assert out0["pre_drift_calibration"]["joint"]["shots"] > cc.REGISTER
        assert (
            out0["scenarios"]["before/drift_common_10"]["arms"]["drift/joint"]["draw"]
            != out1["scenarios"]["before/drift_common_10"]["arms"]["drift/joint"]["draw"]
        )
        for out in (out0, out1):
            for sc in cc.SCENARIOS:
                assert out["scenarios"][sc]["arms"]["drift/none"]["calibration"] == out["pre_drift_calibration"]["none"]["shots"]
                assert out["scenarios"][sc]["arms"]["drift/joint"]["calibration"] == out["pre_drift_calibration"]["joint"]["shots"]
                assert out["scenarios"][sc]["arms"]["drift/oracle"]["calibration"] == out["pre_drift_calibration"]["none"]["shots"]


def test_case_metadata_matches_hamiltonians() -> None:
    """Verify exact reference energies and consistent open-chain boundary conditions on Hubbard."""
    sp_q50 = cc.build_case_spec("beh2_corr_q50")
    assert sp_q50["metadata"]["exact_root"] == pytest.approx(-15.204861, abs=1e-5)
    sp_h4 = cc.build_case_spec("hubbard4")
    assert sp_h4["metadata"]["exact_root"] == pytest.approx(-9.953145, abs=1e-5)
    assert sp_h4["metadata"]["boundary_conditions"] == "open"
    sp_hu2 = cc.build_case_spec("hubbard4_u2_subspace")
    assert sp_hu2["metadata"]["boundary_conditions"] == "open"
    assert sp_hu2["metadata"]["n_determinants"] == 36
    assert sp_hu2["metadata"]["exact_psi"] == pytest.approx(-9.659281, abs=1e-5)
    assert sp_hu2["metadata"]["exact_root"] == pytest.approx(-9.881509, abs=1e-5)


def test_committed_record_matches_its_rows() -> None:
    if not RECORD.exists():
        pytest.skip("correlated_combined.json not yet generated")
    rec = json.loads(RECORD.read_bytes())
    assert rec["schema_version"] == cc.SCHEMA_VERSION
    assert rec["calibration_timing"] == cc.CALIBRATION_TIMING
    assert rec["total_shots"] == cc.TOTAL_SHOTS
    expected_keys = {f"{c}__{p}" for c, p in cc.ALL_CASES}
    assert set(rec["cases"]) == expected_keys
    for key_name, c_data in rec["cases"].items():
        spec_meta = cc.build_case_spec(c_data["case"])["metadata"]
        for k, v in spec_meta.items():
            if isinstance(v, float):
                assert c_data["metadata"][k] == pytest.approx(v, abs=1e-9), (key_name, k)
            else:
                assert c_data["metadata"][k] == v, (key_name, k)
        for row in c_data["rows"]:
            for sc in cc.SCENARIOS:
                assert row["scenarios"][sc]["arms"]["drift/none"]["calibration"] == row["pre_drift_calibration"]["none"]["shots"]
                assert row["scenarios"][sc]["arms"]["drift/joint"]["calibration"] == row["pre_drift_calibration"]["joint"]["shots"]
                assert row["scenarios"][sc]["arms"]["drift/oracle"]["calibration"] == row["pre_drift_calibration"]["none"]["shots"]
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


def test_correlated_case_checkpoints_enforce_schema_timing_metadata_and_audit(tmp_path, monkeypatch) -> None:
    """Aggregate checkpoints must verify schema, calibration timing, metadata, identity, and audit invariants."""
    import copy
    import sys

    rec = json.loads(RECORD.read_bytes())
    c_data = rec["cases"]["beh2_corr_q50__guadalupe"]
    rows = c_data["rows"][:2]
    meta = c_data["metadata"]
    fams = [r["family"] for r in rows]
    pfile = tmp_path / "beh2_corr_q50__guadalupe.json"

    # Valid checkpoint round-trips cleanly.
    cc.write_cached_case(pfile, "beh2_corr_q50", "guadalupe", meta, rows)
    assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) == rows

    # Legacy checkpoint (no schema_version / calibration_timing) is rejected.
    legacy = json.loads(pfile.read_bytes())
    del legacy["schema_version"]
    pfile.write_text(json.dumps(legacy))
    assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) is None

    # Wrong schema_version, calibration_timing, case, profile, or metadata are rejected.
    for field, bad_val in (
        ("schema_version", "correlated_combined_v1"),
        ("calibration_timing", "post_drift"),
        ("case", "hubbard4"),
        ("profile", "boston"),
    ):
        cc.write_cached_case(pfile, "beh2_corr_q50", "guadalupe", meta, rows)
        bad = json.loads(pfile.read_bytes())
        bad[field] = bad_val
        pfile.write_text(json.dumps(bad))
        assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) is None

    bad_meta = dict(meta, boundary_conditions="periodic")
    cc.write_cached_case(pfile, "beh2_corr_q50", "guadalupe", bad_meta, rows)
    assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) is None

    # Bad pre-drift digest or scenario calibration mismatch is rejected.
    bad_rows = copy.deepcopy(rows)
    bad_rows[0]["pre_drift_calibration"]["joint"]["hist_sha256"] = "bad"
    cc.write_cached_case(pfile, "beh2_corr_q50", "guadalupe", meta, bad_rows)
    assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) is None

    bad_rows = copy.deepcopy(rows)
    bad_rows[0]["scenarios"]["base"]["arms"]["drift/joint"]["calibration"] += 1
    cc.write_cached_case(pfile, "beh2_corr_q50", "guadalupe", meta, bad_rows)
    assert cc.read_cached_case(pfile, "beh2_corr_q50", "guadalupe", fams, meta) is None

    # End-to-end main(): legacy checkpoint forces recomputation, then valid checkpoint is reused.
    legacy = dict(case="beh2_corr_q50", profile="guadalupe", metadata=meta, rows=rows)
    pfile.write_text(json.dumps(legacy))
    calls: list[int] = []

    def fake_one(task: tuple[str, str, int]) -> dict:
        calls.append(task[2])
        return rows[fams.index(task[2])]

    out_path = tmp_path / "out.json"
    monkeypatch.setattr(cc, "_one", fake_one)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "correlated_combined",
            "--cases",
            "beh2_corr_q50:guadalupe",
            "--start",
            str(fams[0]),
            "--count",
            "2",
            "--jobs",
            "1",
            "--part-dir",
            str(tmp_path),
            "--output",
            str(out_path),
        ],
    )
    cc.main()
    assert calls == fams
    # Second run reuses the freshly written valid checkpoint without calling _one again.
    cc.main()
    assert calls == fams
