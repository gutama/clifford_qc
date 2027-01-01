"""Joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmark guards."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from benchmarks.joint_accuracy.report import render
from clifford_qc.evidence import SCHEMA, validate_evidence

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

            # 4. Shot accounting (selection + calibration + final == total)
            for key in ("shots_1_6_mha", "shots_0_16_mha"):
                sh = arm[key]
                if arm_name == "sci_canonical":
                    assert sh["total_shots"] == 0
                    assert sh["selection_shots"] == 0
                    assert sh["calibration_shots"] == 0
                    assert sh["final_estimation_shots"] == 0
                elif sh["reachable"]:
                    assert sh["calibration_shots"] > 0
                    assert (
                        sh["selection_shots"]
                        + sh["calibration_shots"]
                        + sh["final_estimation_shots"]
                        == sh["total_shots"]
                    )
                else:
                    assert sh["total_shots"] is None

            # 5. Empirical finite-shot accounting on quantum arms
            emp = arm["empirical_finite_shot"]
            if arm_name == "sci_canonical":
                assert emp is None
            else:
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
