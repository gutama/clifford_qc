"""Integration and ledger-invariant tests for the unified VarSI + calibrated study."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from clifford_qc.measurement import (
    DeterminantCovariance,
    adhoc_repack,
    posthoc_repack,
    sector_restriction_matrix,
    varsi_partition,
)

ROOT = Path(__file__).resolve().parents[1]
STUDY_JSON = ROOT / "benchmarks" / "varsi_unified_study.json"


def test_study_cli_help() -> None:
    """Study script CLI must parse cleanly with --help."""
    pytest.importorskip("scipy")
    done = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks" / "varsi_unified_study.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "--output" in done.stdout
    assert "--exp" in done.stdout


def test_experiment1_beh2_repacking_and_sector_inequality(tmp_path: Path) -> None:
    """Ad-hoc repacking dominates post-hoc multiplicity and sector QP <= wordwise QP."""
    pytest.importorskip("scipy")
    from benchmarks import varsi_unified_study as study

    bank, _, sec, o_r_vec, _ = study._build_correlated_state_and_bank("beh2", tmp_path)
    codes = tuple(int(c) for c in bank.words)
    r_map = {codes[i]: float(o_r_vec[i]) for i in range(len(codes)) if abs(o_r_vec[i]) > 1e-15}
    cov = DeterminantCovariance(bank.n, int(bank.b["record"]["hf_index"]))
    res = varsi_partition(bank.n, codes, 2, r_map, cov, variant="varsi_or", max_sweeps=4)

    ph = posthoc_repack(bank.n, codes, 2, res.groups, r_map, cov)
    ah = adhoc_repack(bank.n, codes, 2, res.groups, r_map, cov, max_passes=2)
    assert ah.mean_multiplicity >= ph.mean_multiplicity - 1e-12

    sec_a = sector_restriction_matrix(codes, bank.n, [sec])
    j_pw, pw_sh = study._overlapping_split_variance(codes, ph.groups, o_r_vec, cov, None, iters=10)
    j_apw, _ = study._overlapping_split_variance(
        codes, ph.groups, o_r_vec, cov, sec_a, iters=10, init_shares=pw_sh
    )
    assert j_apw <= j_pw + 1e-6


def test_experiment2_beh2_calibrated_discovery_monotonic(tmp_path: Path) -> None:
    """Calibrated basis discovery preserves setting count and decreases objective monotonically."""
    pytest.importorskip("scipy")
    from benchmarks import varsi_unified_study as study
    from benchmarks.sccg_core import load_bank_state

    state, _ = load_bank_state("beh2", tmp_path)
    chosen, meta = study.discover_calibrated_library(
        state, "beh2", dev_family=10000, shortlist_size=60, rounds=1, add_per_round=6
    )
    assert len(chosen) == len(state[0].b["settings"])
    trace = meta["objective_trace_mha2"]
    assert len(trace) >= 1
    for prev, nxt in zip(trace, trace[1:], strict=False):
        assert nxt <= prev + 1e-5


def test_experiment3_decoupled_pilot_and_correlated_discovery(tmp_path: Path) -> None:
    """Decoupled pilot covers every bank word and correlated discovery preserves setting count."""
    pytest.importorskip("scipy")
    from benchmarks import varsi_unified_study as study

    bank, psi, sec, o_r_ref, _ = study._build_correlated_state_and_bank("beh2_corr_q20", tmp_path)
    existing = study._existing_pair_groups(bank)
    pops = np.abs(psi[sec]) ** 2
    pops /= pops.sum()

    pilot_grps = study._build_pilot_library_for_transitions(
        bank, psi, existing, n_select=len(existing)
    )
    assert len(pilot_grps) >= len(existing)
    # Every target word must be decoded by at least one pilot group
    _, idx_g, _, _, n_t_g = study._pair_group_all_pure_z_and_target_readers(
        bank.n, np.asarray(bank.words, dtype=np.int64), pilot_grps
    )
    covered = set()
    for arr, nt in zip(idx_g, n_t_g, strict=True):
        covered.update(int(x) for x in arr[:nt])
    assert covered == set(range(len(bank.words)))

    cal_grps = study._discover_correlated_calibrated_library(
        bank, psi, sec, pops, existing, o_r_ref, rounds=1, add_per_round=4
    )
    assert len(cal_grps) == len(existing)


def test_numpy_only_measurement_fallback() -> None:
    """Core measurement solvers must work in a NumPy-only environment without SciPy."""
    code = (
        "import sys\n"
        "for m in ('scipy', 'scipy.linalg', 'scipy.sparse', 'scipy.optimize'):\n"
        "    sys.modules[m] = None\n"
        "import numpy as np\n"
        "from clifford_qc.measurement import (\n"
        "    IdentityCovariance, varsi_partition, adhoc_repack, solve_sector_qp,\n"
        "    GroupPricingContext, price_candidate_group, plan_adaptive_endpoint,\n"
        "    SubspaceGLSPilot, design_decoupled_bases,\n"
        ")\n"
        "covs = [np.eye(2), np.eye(2)]\n"
        "wids = [np.full(2, 2.0), np.full(2, 2.0)]\n"
        "ridges = np.array([1e-3, 1e-3])\n"
        "counts = np.array([100.0, 100.0])\n"
        "b_amb = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])\n"
        "b_rhs = np.array([[1.0], [0.5]])\n"
        "st = solve_sector_qp(covs, wids, ridges, counts, [np.ones((2, 1)), np.ones((2, 1))], b_amb, b_rhs)\n"
        "ctx = GroupPricingContext(st)\n"
        "pr = price_candidate_group(ctx, np.eye(1) / 10.0, np.array([[1.0], [0.0]]), np.ones((1, 1)))\n"
        "assert np.isfinite(st.obj_quad[0]) and pr.delta_variance >= -1e-12\n"
        "p = plan_adaptive_endpoint(covs, wids, ridges, b_amb, b_rhs, 10000, 1000,\n"
        "    readout_jac_by_g=[np.ones((2, 1)), np.ones((2, 1))], readout_unit_scale=np.array([1.0]))\n"
        "assert p.calibration_shots >= 1000 and int(p.counts.sum()) + p.calibration_shots == 10000\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_committed_unified_study_ledger_invariants() -> None:
    """Verify schema and mathematical invariants of benchmarks/varsi_unified_study.json."""
    if not STUDY_JSON.exists():
        pytest.skip("benchmarks/varsi_unified_study.json not generated yet")
    data = json.loads(STUDY_JSON.read_text(encoding="utf-8"))
    assert data["schema"] == "varsi_unified_study.v1"
    assert data["evidence_role"] == "exploratory_unified_study"
    assert data["total_shots"] == 16_000_000

    # Experiment 1 invariants
    exp1 = data["experiment_1_phase1_varsi"]
    for sys_name in ("beh2", "lih", "h4", "beh2_corr_q20", "hubbard4_u2", "water"):
        assert sys_name in exp1
        rec = exp1[sys_name]
        k2 = rec["k2_disjoint"]
        assert k2["varsi_r"]["disjoint_var"] <= k2["si"]["disjoint_var"] + 1e-6
        assert k2["varsi_or"]["disjoint_var"] <= k2["varsi_o"]["disjoint_var"] + 1e-6
        for arm in rec["overlap_arms"].values():
            assert arm["sector_le_wordwise"] is True
            assert arm["adhoc_mean_mult"] >= arm["posthoc_mean_mult"] - 1e-6
    water = exp1["water"]
    assert water["n_words"] == 16811
    assert water["k2_disjoint"]["varsi_or"]["queries"] < 0.05 * water["dense_pair_count"]

    # Experiment 2 invariants
    exp2 = data["experiment_2_calibrated_discovery"]
    for sys_name in ("beh2", "lih", "h4"):
        assert sys_name in exp2
        rec = exp2[sys_name]
        trace = rec["discovery"]["objective_trace_mha2"]
        assert len(trace) >= 1
        for prev, nxt in zip(trace, trace[1:], strict=False):
            assert nxt <= prev + 1e-5
        for sc in ("base", "drift_random_10", "drift_common_10", "drift_jump"):
            srec = rec["scenarios"][sc]
            for key in ("existing_rmse_mha", "shot_only_rmse_mha", "calibrated_rmse_mha"):
                assert math.isfinite(srec[key]) and srec[key] > 0.0

    # Experiment 3 invariants
    exp3 = data["experiment_3_unified_composition"]
    for case_name in ("beh2", "beh2_corr_q20", "hubbard4_u2"):
        assert case_name in exp3
        rec = exp3[case_name]
        assert rec["pilot_decoupled_distinct_groups"] > 0
        assert rec["planning_inputs"] == "exact_state_oracle"
        assert rec["loss_model"] == "global_mixture"
        for sc in ("base", "drift_common_10"):
            for arm in ("baseline", "cal_groups", "sccg_only", "unified_shared", "unified_decoupled"):
                val = rec["scenarios"][sc][arm]["rmse"]
                assert math.isfinite(val) and val > 0.0
        # Under 10% drift, unified arms must dramatically outperform unmitigated baseline
        assert rec["scenarios"]["drift_common_10"]["unified_shared"]["mse_ratio_vs_baseline"] < 0.02
        assert rec["scenarios"]["drift_common_10"]["unified_decoupled"]["mse_ratio_vs_baseline"] < 0.02
