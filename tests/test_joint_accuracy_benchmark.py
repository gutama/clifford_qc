"""Joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmark guards."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks.joint_accuracy.metrics import (
    ReadoutNoiseSpec,
    _calibrated_shot_breakdown,
    _calibration_variance_coeff,
)
from benchmarks.joint_accuracy.report import render
from clifford_qc.evidence import SCHEMA, validate_evidence
from clifford_qc.ir import PauliWord, Program
from clifford_qc.measurement import (
    AssignmentBlock,
    PropagatedCovariance,
    compile_block_measurement_plan,
    plan_propagated_measurement,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "benchmarks" / "joint_accuracy" / "results.json.gz"
REPORT = ROOT / "benchmarks" / "joint_accuracy" / "results.md"


def _load_archive() -> dict:
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def test_archive_satisfies_evidence_contract_and_matches_rendered_report():
    record = _load_archive()
    assert record["evidence_schema"] == SCHEMA
    validate_evidence(record)
    assert render(record) == REPORT.read_text(encoding="utf-8")


def test_archive_verifies_all_six_joint_metrics_and_tail_bounds():
    record = _load_archive()
    det = float(record["readout_model"]["determinant"])
    instances = record["instances"]
    assert len(instances) == 8
    selected_bases = {inst["orbital_selection"]["selected_name"] for inst in instances}
    # Adaptive orbital selection must not collapse to a single hardcoded basis.
    assert {"canonical", "boys", "natural"} <= selected_bases

    for inst in instances:
        assert inst["orbital_invariance_error_ha"] < 1e-8
        assert inst["spectral_gap_ha"] > 0.0
        assert inst["spectral_width_ha"] >= inst["spectral_gap_ha"]
        osel = inst["orbital_selection"]
        assert osel["oracle_free"] is True
        assert osel["total_preprocessing_seconds"] >= 0.0

        for arm_name, arm in inst["arms"].items():
            # 1. Operator-space tail bound (Priority 2) holds on every arm
            tb = arm["tail_bound"]
            assert tb["bounds_satisfied"] is True, f"{inst['name']} / {arm_name}"
            assert tb["requires_ground_state_oracle"] is True
            assert 0.0 <= tb["residual_weight"] <= 1.0
            assert tb["truncation_weight_loss"] >= -1e-12

            # 2. Ground-state fidelity consistency (1 - F_Ritz >= r_M)
            fid = arm["ground_state_fidelity"]
            assert 0.0 <= fid <= 1.0
            assert (1.0 - fid) >= tb["residual_weight"] - 1e-8

            # 3. Retained rank and conditioning
            assert 1 <= arm["retained_rank"] <= arm["numerical_rank"] <= arm["nominal_basis_size"]
            assert arm["condition_number"] >= 1.0 - 1e-9

            # 4. Shot accounting (selection + calibration + final == total) AND achieved RMSE <= target
            for key in ("shots_1_6_mha", "shots_0_16_mha"):
                sh = arm[key]
                if arm_name == "sci_canonical":
                    assert sh["total_shots"] == 0
                    assert sh["selection_shots"] == 0
                    assert sh["calibration_shots"] == 0
                    assert sh["final_estimation_shots"] == 0
                elif sh["reachable"]:
                    assert sh["calibration_shots"] > 0
                    assert sh["calibration_shots"] % 2 == 0
                    assert (
                        sh["selection_shots"]
                        + sh["calibration_shots"]
                        + sh["final_estimation_shots"]
                        == sh["total_shots"]
                    )
                    if arm_name == "adapt_gcim":
                        expected_v_gcim = (
                            float(arm["measurement"]["hadamard_matrix_entries"])
                            * ((arm["hamiltonian_l1_norm"] / det) ** 2)
                        )
                        assert sh["inflated_final_variance"] == pytest.approx(
                            expected_v_gcim, rel=1e-12
                        )
                    v_term = (
                        sh["inflated_final_variance"] / sh["final_estimation_shots"]
                        if sh["final_estimation_shots"] > 0
                        else 0.0
                    )
                    c_term = (
                        sh["calibration_variance_coeff"] / sh["calibration_shots"]
                        if sh["calibration_shots"] > 0
                        else 0.0
                    )
                    recomputed_rmse_mha = math.sqrt(
                        max(0.0, sh["noiseless_error_mha"]) ** 2 + 1e6 * (v_term + c_term)
                    )
                    assert recomputed_rmse_mha <= sh["target_mha"] + 1e-12, (
                        f"{inst['name']} / {arm_name} / {key}: "
                        f"RMSE {recomputed_rmse_mha:.6f} > {sh['target_mha']}"
                    )
                    assert sh["achieved_rmse_mha"] == pytest.approx(
                        recomputed_rmse_mha, rel=1e-12, abs=1e-12
                    )
                else:
                    assert sh["total_shots"] is None
                    assert sh["achieved_rmse_mha"] is None

            # 5. Empirical finite-shot accounting (explicitly conditional on fixed selection)
            emp = arm["empirical_finite_shot"]
            if arm_name == "sci_canonical":
                assert emp is None
            else:
                assert emp["selection_mode"] == "conditional_on_fixed_selection"
                assert emp["selection_resampled"] is False
                assert emp["selection_shots"] == 0
                assert emp["calibration_shots"] > 0
                assert (
                    emp["selection_shots"]
                    + emp["calibration_shots"]
                    + emp["final_estimation_shots"]
                    == emp["total_shots"]
                )
                assert 0.0 <= emp["median_fidelity"] <= 1.0

            # 6. End-to-end classical computational cost decomposition
            cls = arm["classical_cost"]
            parts = (
                cls["orbital_preprocessing_seconds"]
                + cls["selection_seconds"]
                + cls["bank_construction_seconds"]
                + cls["measurement_planning_seconds"]
                + cls["eigensolve_seconds"]
            )
            assert all(v >= 0.0 for v in (
                cls["orbital_preprocessing_seconds"],
                cls["selection_seconds"],
                cls["bank_construction_seconds"],
                cls["measurement_planning_seconds"],
                cls["eigensolve_seconds"],
                cls["total_classical_seconds"],
            ))
            assert cls["total_classical_seconds"] == pytest.approx(parts, rel=1e-9, abs=1e-12)


def test_asymmetric_calibration_jacobian_offset_and_signed_cancellation():
    readout = ReadoutNoiseSpec(alpha=0.012, beta=0.018)
    expected_single = 2.0 * (0.012 * 0.988 + 0.018 * 0.982) / (0.97**2)
    assert expected_single == pytest.approx(0.06277393984482942, rel=1e-12)

    c_x = PauliWord.from_label("X").code
    c_z = PauliWord.from_label("Z").code

    # 1. Zero-mean single-word Z observable has nonzero calibration variance from asymmetric offset.
    c_cal_z = _calibration_variance_coeff(1, {c_z: 1.0}, {c_z: 0.0}, readout)
    assert c_cal_z == pytest.approx(expected_single, rel=1e-12)

    # 2. On |+i> (<X> = <Z> = 0), X + Z reinforces shared calibration error while X - Z cancels it.
    u_plus_i = Program(1).clifford("H", 0).clifford("S", 0)
    prior_1 = PropagatedCovariance(u_plus_i)
    A = np.array([[1.0 - readout.alpha, readout.beta], [readout.alpha, 1.0 - readout.beta]])
    blocks_1 = [AssignmentBlock((0,), A)]
    settings_1 = compile_block_measurement_plan(1, [c_x, c_z], 1, method="graph_state").settings

    c_cal_plus = _calibration_variance_coeff(1, {c_x: 1.0, c_z: 1.0}, prior_1.mean, readout)
    c_cal_minus = _calibration_variance_coeff(1, {c_x: 1.0, c_z: -1.0}, prior_1.mean, readout)
    assert c_cal_plus == pytest.approx(4.0 * expected_single, rel=1e-12)
    assert c_cal_minus == pytest.approx(0.0, abs=1e-15)

    plan_plus = plan_propagated_measurement(
        prior_1, settings_1, {c_x: 1.0, c_z: 1.0}, blocks_1, 100_000, min_calibration=10_000, protect=False
    )
    plan_minus = plan_propagated_measurement(
        prior_1, settings_1, {c_x: 1.0, c_z: -1.0}, blocks_1, 100_000, min_calibration=10_000, protect=False
    )
    assert c_cal_plus == pytest.approx(
        plan_plus.calibration_variance * plan_plus.calibration_shots, rel=1e-12
    )
    assert c_cal_minus == pytest.approx(
        plan_minus.calibration_variance * plan_minus.calibration_shots, abs=1e-15
    )

    # 3. Multi-qubit signed observable cross-check against plan_propagated_measurement.
    u2 = Program(2).rotor("YI", 0.7).rotor("IX", -0.4).clifford("CX", 0, 1)
    prior_2 = PropagatedCovariance(u2)
    target_2 = {
        PauliWord.from_label(lbl).code: coeff
        for lbl, coeff in (
            ("ZZ", 0.7),
            ("ZI", -0.4),
            ("IZ", 0.3),
            ("XX", -0.5),
            ("XZ", 0.25),
            ("YZ", 0.6),
            ("YY", -0.35),
        )
    }
    blocks_2 = [AssignmentBlock((0,), A), AssignmentBlock((1,), A)]
    settings_2 = compile_block_measurement_plan(
        2, sorted(target_2.keys()), 1, method="graph_state"
    ).settings
    plan_2 = plan_propagated_measurement(
        prior_2, settings_2, target_2, blocks_2, 200_000, min_calibration=10_000, protect=False
    )
    # graph_state maps Y -> -Z (sign -1) while X, Z -> +Z (sign +1).
    c_cal_2 = _calibration_variance_coeff(
        2, target_2, prior_2.mean, readout, letter_signs={1: 1.0, 2: -1.0, 3: 1.0}
    )
    assert c_cal_2 == pytest.approx(
        plan_2.calibration_variance * plan_2.calibration_shots, rel=1e-12
    )


def test_joint_gcim_shot_allocation_meets_target_rmse_after_rounding():
    readout = ReadoutNoiseSpec(alpha=0.012, beta=0.018, calibration_min_shots=20_000)
    coeffs = {
        PauliWord.from_label("ZZ").code: -0.8,
        PauliWord.from_label("ZI").code: 0.6,
        PauliWord.from_label("IZ").code: -0.5,
        PauliWord.from_label("XX").code: 0.3,
    }
    v_gcim = 2000.0
    for target_mha, bias_mha in ((1.6, 0.0), (0.16, 0.0), (1.6, 0.764)):
        rec = _calibrated_shot_breakdown(
            2,
            coeffs,
            {c: 0.0 for c in coeffs},
            target_mha=target_mha,
            noiseless_error_mha=bias_mha,
            readout=readout,
            selection_entries=10,
            selection_scale=4.4,
            n_settings_qwc=100,
            qwc_grouped_var=v_gcim,
            final_variance_override=v_gcim,
        )
        assert rec["reachable"] is True
        assert rec["inflated_final_variance"] == pytest.approx(v_gcim, rel=1e-12)
        assert rec["calibration_shots"] % 2 == 0
        assert (
            rec["selection_shots"] + rec["calibration_shots"] + rec["final_estimation_shots"]
            == rec["total_shots"]
        )
        recomputed = math.sqrt(
            bias_mha**2
            + 1e6
            * (
                rec["inflated_final_variance"] / rec["final_estimation_shots"]
                + rec["calibration_variance_coeff"] / rec["calibration_shots"]
            )
        )
        assert recomputed <= target_mha + 1e-12
        assert rec["achieved_rmse_mha"] == pytest.approx(recomputed, rel=1e-12)


def test_nonorthogonal_arm_actually_exercises_nontrivial_conditioning():
    record = _load_archive()
    conds = [inst["arms"]["acase_nonorthogonal"]["condition_number"] for inst in record["instances"]]
    assert max(conds) > 10.0
    assert all(c >= 1.0 for c in conds)


def test_live_single_instance_evaluation_smoke():
    pytest.importorskip("pyscf")
    pytest.importorskip("scipy")
    from benchmarks.joint_accuracy import JointInstance, ReadoutNoiseSpec, evaluate_instance

    inst = JointInstance(
        name="H2-smoke",
        label="H₂ smoke (1.2 Å)",
        regime="stretched",
        atom="H 0 0 0; H 0 0 1.2",
        nominal_m=2,
        nonorthogonal_m=2,
        pilot_size=2,
    )
    row = evaluate_instance(
        inst,
        readout=ReadoutNoiseSpec(empirical_seeds=4, empirical_budget=50_000, calibration_min_shots=2000),
    )
    assert row["orbital_invariance_error_ha"] < 1e-10
    for arm in row["arms"].values():
        assert arm["tail_bound"]["bounds_satisfied"] is True

