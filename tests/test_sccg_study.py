"""Integration and invariant tests for the SCCG study pipeline (RP-01 through RP-08)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import load_bank_state, simulate_family
from benchmarks.sccg_greedy import run_sccg_path
from benchmarks.sccg_rp01_rp02 import extended_rp01_summary
from benchmarks.sccg_rp08_confirmatory import (
    clopper_pearson_ci95,
    holm_bonferroni,
    paired_confirmatory_stats,
    verify_disjoint_families,
)

ROOT = Path(__file__).resolve().parents[1]


def test_five_class_and_hard_two_loss_feasibility_beh2() -> None:
    st, eb = load_bank_state("beh2")
    s = extended_rp01_summary(st, eb)
    assert sum(s["five_class_words"].values()) == s["offlist_words"]
    assert sum(s["five_class_slots"].values()) == s["offlist_slots"]
    assert s["coherent_cross_block_words"]["hits_fixed_pair"] == 106
    # Hard two-electron-loss is mathematically infeasible on BeH2 target words and exact on all-Z
    assert s["hard_two_loss_residual_ha"]["target_only_R"] > 1e-3
    assert s["hard_two_loss_residual_ha"]["all_z_R"] < 1e-12
    assert s["hard_two_loss_residual_ha"]["all_z_D"] < 1e-12


def test_minimal_hard_two_loss_seed_monotonicity_and_g_controls() -> None:
    st, eb = load_bank_state("beh2")
    fam = simulate_family(st, "beh2", 2000, profile="guadalupe")
    h_fit, h_val = fam["h_half1"], fam["h_half2"]
    sz_fit, sz_val = h_fit.sum(1), h_val.sum(1)
    prob_fit, prob_val = h_fit / sz_fit[:, None], h_val / sz_val[:, None]
    pen = ridge(st[0].sizes, sz_fit)
    omega = float(fam["exact_v"] - fam["shift"])

    res_sccg = run_sccg_path(
        eb, fam["est"], fam["factor"], prob_fit, sz_fit, fam["counts"], pen,
        fam["target"], fam["const"], omega=omega, pool="pure_z", method="sccg",
        max_added=120, batch_size=10, allow_blocks=True, hard_two_loss=True, seed=123,
        val_est=fam["est"], val_factor=fam["factor"], prob_val=prob_val, pilot_counts_val=sz_val,
    )
    assert res_sccg["seed_added"] == 1
    assert res_sccg["block_accepts"] >= 1
    assert res_sccg["prune_rate"] > 0.5
    objs = [p["obj_mha2"] for p in res_sccg["path"]]
    assert all(objs[i + 1] <= objs[i] + 1e-8 for i in range(len(objs) - 1))
    assert objs[-1] < 0.2 * objs[0]
    assert all(p["primal_defect"] < 1e-8 for p in res_sccg["path"])
    assert all(p["val_var_mha2"] is not None for p in res_sccg["path"])

    # Fair G-controls share out-of-span W_C blocks and maintain ambient feasibility + monotonicity
    for ctrl in ("grad_only", "random_feasible"):
        res_c = run_sccg_path(
            eb, fam["est"], fam["factor"], prob_fit, sz_fit, fam["counts"], pen,
            fam["target"], fam["const"], omega=omega, pool="pure_z", method=ctrl,
            max_added=120, batch_size=10, allow_blocks=True, hard_two_loss=True, seed=123,
        )
        assert res_c["seed_added"] == 1
        assert res_c["block_accepts"] >= 1
        c_objs = [p["obj_mha2"] for p in res_c["path"]]
        assert all(c_objs[i + 1] <= c_objs[i] + 1e-8 for i in range(len(c_objs) - 1))
        assert all(p["primal_defect"] < 1e-8 for p in res_c["path"])


def test_kingston_diagnostic_matches_published_summary_csv() -> None:
    k_path = ROOT / "benchmarks" / "sccg_kingston.json"
    if not k_path.exists():
        pytest.skip("sccg_kingston.json not generated")
    k_data = json.loads(k_path.read_text())

    csv_rows: dict[tuple[str, str], dict[str, str]] = {}
    with (ROOT / "paper_calibrated_subspace" / "kingston_summary.csv").open() as f:
        for row in csv.DictReader(f):
            if row["arm"] == "product":
                csv_rows[(row["epoch"], row["fit"])] = row

    mapping = [
        ("epoch1_adjacent__single", ("epoch1", "single_depth")),
        ("epoch2_disjoint__single", ("epoch2", "single_depth")),
        ("epoch2_disjoint__eff1", ("epoch2", "depth_one")),
    ]
    for case_key, csv_key in mapping:
        orig = k_data[case_key]["arms"]["original_hardware"]
        ref = csv_rows[csv_key]
        assert abs(orig["err_root_mha"] - float(ref["err_root_mha"])) < 1e-5
        assert abs(orig["shot_se_mha"] - float(ref["shot_se_mha"])) < 1e-5
        assert abs(orig["cal_se_mha"] - float(ref["cal_se_mha"])) < 1e-5
        assert abs(orig["total_se_mha"] - float(ref["total_se_mha"])) < 1e-5
        assert abs(orig["denominator"] - float(ref["denominator"])) < 1e-5


def test_rp08_declaration_disjointness_ucls_and_holm() -> None:
    decl = json.loads((ROOT / "benchmarks" / "sccg_confirmatory_declaration.json").read_text())
    prim = decl["primary"]
    verify_disjoint_families(list(range(prim["family_start"], prim["family_end"] + 1)))
    for s_cfg in decl["secondary_claims"]:
        if s_cfg["kind"] == "cohort":
            verify_disjoint_families(list(range(s_cfg["family_start"], s_cfg["family_end"] + 1)))

    # Forbidden ranges and RNG-collision boundary must raise ValueError
    for bad in (304, 520, 910, 1210, 1650, 2005, 2105, 10000, -1):
        with pytest.raises(ValueError):
            verify_disjoint_families([bad])

    # Clopper-Pearson bounds
    lo, hi = clopper_pearson_ci95(73, 80)
    assert 0.80 < lo < 0.9125 < hi < 0.98
    assert clopper_pearson_ci95(0, 20)[0] == 0.0
    assert clopper_pearson_ci95(20, 20)[1] == 1.0

    # Paired BCa / studentized / paired-t / percentile UCLs on skewed negative differences
    rng = np.random.default_rng(7)
    base_sq = rng.exponential(scale=0.05, size=80)
    cand_sq = rng.exponential(scale=0.005, size=80)
    st = paired_confirmatory_stats(cand_sq, base_sq, margin=0.015, n_boot=2000, seed=11)
    assert st["passes_all_ucls"] is True
    assert st["ucl975_bca"] < -0.015
    assert st["ucl975_studentized"] < -0.015
    assert st["ucl975_paired_t"] < -0.015

    # Holm-Bonferroni step-down monotonicity
    hb = holm_bonferroni({"a": 0.001, "b": 0.01, "c": 0.04})
    assert abs(hb["a"]["holm_p"] - 0.003) < 1e-12
    assert abs(hb["b"]["holm_p"] - 0.02) < 1e-12
    assert abs(hb["c"]["holm_p"] - 0.04) < 1e-12
    assert hb["a"]["significant_0025"] is True
    assert hb["b"]["significant_0025"] is True
    assert hb["c"]["significant_0025"] is False
