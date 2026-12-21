"""Integration and invariant tests for the SCCG study pipeline (RP-01 through RP-08)."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks.h2o_pooled_design import ridge
from benchmarks.sccg_core import (
    build_ambient_word_matrix,
    build_reader_aggregation,
    load_bank_state,
    simulate_family,
)
from benchmarks.sccg_greedy import run_sccg_path
from benchmarks.sccg_rp01_rp02 import extended_rp01_summary, select_pool_readers
from benchmarks.sccg_rp08_confirmatory import (
    build_stage_provenance,
    clopper_pearson_ci95,
    finalize_confirmatory_results,
    holm_bonferroni,
    paired_confirmatory_stats,
    run_confirmatory_family,
    summarize_confirmatory_arm,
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
    target_slots = int(sum(len(x) for x in eb.target_idx))

    res_sccg = run_sccg_path(
        eb, fam["est"], fam["factor"], prob_fit, sz_fit, fam["counts"], pen,
        fam["target"], fam["const"], omega=0.0, pool="pure_z", method="sccg",
        max_added=120, batch_size=10, allow_blocks=True, hard_two_loss=True, seed=123,
        val_est=fam["est"], val_factor=fam["factor"], prob_val=prob_val, pilot_counts_val=sz_val,
    )
    assert res_sccg["target_slots"] == target_slots
    assert res_sccg["seed_added"] == 1
    assert res_sccg["added"] == res_sccg["n_final"] - target_slots
    assert res_sccg["added"] <= 120
    assert res_sccg["post_seed_added"] == res_sccg["added"] - res_sccg["seed_added"]
    assert res_sccg["block_accepts"] >= 1
    assert res_sccg["prune_rate"] > 0.5
    for snap in res_sccg["path"]:
        assert snap["added"] == snap["n_active"] - target_slots
        assert snap["added"] <= 120
        assert snap["post_seed_added"] == snap["added"] - res_sccg["seed_added"]
    objs = [p["obj_mha2"] for p in res_sccg["path"]]
    assert all(objs[i + 1] <= objs[i] + 1e-8 for i in range(len(objs) - 1))
    assert objs[-1] < 0.2 * objs[0]
    assert all(p["primal_defect"] < 1e-8 for p in res_sccg["path"])
    assert all(p["val_var_mha2"] is not None for p in res_sccg["path"])

    # Tight budget test: seed counts toward max_added, so n_active - target_slots never exceeds max_added
    res_tight = run_sccg_path(
        eb, fam["est"], fam["factor"], prob_fit, sz_fit, fam["counts"], pen,
        fam["target"], fam["const"], omega=0.0, pool="pure_z", method="sccg",
        max_added=12, batch_size=10, allow_blocks=True, hard_two_loss=True, seed=123,
    )
    assert res_tight["seed_added"] == 1
    assert res_tight["added"] == res_tight["n_final"] - target_slots
    assert res_tight["added"] <= 12
    assert res_tight["post_seed_added"] <= 11
    assert all(p["added"] == p["n_active"] - target_slots <= 12 for p in res_tight["path"])

    # Fair G-controls share out-of-span W_C blocks and maintain ambient feasibility + monotonicity
    for ctrl in ("grad_only", "random_feasible"):
        res_c = run_sccg_path(
            eb, fam["est"], fam["factor"], prob_fit, sz_fit, fam["counts"], pen,
            fam["target"], fam["const"], omega=0.0, pool="pure_z", method=ctrl,
            max_added=120, batch_size=10, allow_blocks=True, hard_two_loss=True, seed=123,
        )
        assert res_c["seed_added"] == 1
        assert res_c["added"] == res_c["n_final"] - target_slots <= 120
        assert res_c["block_accepts"] >= 1
        c_objs = [p["obj_mha2"] for p in res_c["path"]]
        assert all(c_objs[i + 1] <= c_objs[i] + 1e-8 for i in range(len(c_objs) - 1))
        assert all(p["primal_defect"] < 1e-8 for p in res_c["path"])


def test_rp08_planning_independent_of_exact_v() -> None:
    """Perturbing exact_v with pilot and calibration fixed must yield identical masks and weights."""
    st, eb = load_bank_state("beh2")
    bank = st[0]
    fam = simulate_family(st, "beh2", 3000, profile="guadalupe", extra_cal_epoch=True)
    fam_perturbed = dict(fam)
    fam_perturbed["exact_v"] = float(fam["exact_v"]) + 0.5  # huge 500 mHa truth perturbation

    a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
    a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)
    t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
    pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
    b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
    b_f = (a2 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
    cand_cfg = dict(
        pool="pure_z",
        hard_two_loss=True,
        split_pilot=True,
        max_added=40,
        batch_size=10,
        allow_blocks=True,
        rel_gain_tol=1e-6,
    )

    for mode in ("zero", "pilot"):
        out_a = run_confirmatory_family(
            eb, bank, fam, 3000, cand_cfg,
            a1=a1, ns1=ns1, nl1=nl1, a2=a2, ns2=ns2, nl2=nl2,
            t_m=t_m, t_s=t_s, t_l=t_l, pz_m=pz_m, pz_s=pz_s, pz_l=pz_l,
            b_e=b_e, b_f=b_f, plan_omega_mode=mode,
        )
        out_b = run_confirmatory_family(
            eb, bank, fam_perturbed, 3000, cand_cfg,
            a1=a1, ns1=ns1, nl1=nl1, a2=a2, ns2=ns2, nl2=nl2,
            t_m=t_m, t_s=t_s, t_l=t_l, pz_m=pz_m, pz_s=pz_s, pz_l=pz_l,
            b_e=b_e, b_f=b_f, plan_omega_mode=mode,
        )
        assert out_a["plan_omega"] == out_b["plan_omega"]
        for ma, mb in zip(out_a["selected_masks"], out_b["selected_masks"], strict=True):
            assert np.array_equal(ma, mb)
        assert np.array_equal(out_a["selected_w_rd"], out_b["selected_w_rd"])
        # Sanity: evaluation metrics DO respond to the perturbed truth
        assert out_a["ev_g"]["selection_error"] != out_b["ev_g"]["selection_error"]


def _synth_row(fam_id: int, draw: float, *, width: float = 0.2, with_stresses: bool = True) -> dict:
    row: dict = dict(
        family=fam_id,
        added=10,
        n_active=100,
        shot=0.001,
        cal=0.001,
        cal_ep2=0.001,
        mse=draw * draw,
        draw=draw,
        draw_endpoint=draw,
        selection_error=0.0,
        loss=0.0,
        half_width=0.5 * width,
        covered_root=True,
        covered_sel=True,
        draw_failed=False,
        pop_failed=False,
    )
    if with_stresses:
        row["stresses"] = dict(
            double=dict(mse=draw * draw, shift=0.0),
            pair_coh_0=dict(mse=draw * draw, shift=0.0),
            pair_coh_pi=dict(mse=draw * draw, shift=0.0),
        )
    return row


def _build_synth_part(
    *,
    decl_sha: str,
    stage: str,
    bank: str,
    profile: str,
    expected_fams: list[int],
    shard_fams: list[int],
    shard_idx: int,
    n_shards: int,
    margin: float,
    run_stresses: bool,
    cand_cfg: dict,
    e_draws: dict[int, float],
    g_draws: dict[int, float],
) -> dict:
    rows_e = [_synth_row(f, e_draws[f], width=0.8, with_stresses=run_stresses) for f in shard_fams]
    rows_g = [_synth_row(f, g_draws[f], width=0.2, with_stresses=run_stresses) for f in shard_fams]
    rows_f = [_synth_row(f, g_draws[f], width=0.2, with_stresses=run_stresses) for f in shard_fams]
    tel_g = [
        dict(
            family=f,
            elapsed_s=1.0,
            seed_added=1,
            added_selected=10,
            post_seed_added_selected=9,
            block_accepts=1,
            prune_rate=0.8,
            plan_omega=0.0,
        )
        for f in shard_fams
    ]
    st_names = ["double", "pair_coh_0", "pair_coh_pi"] if run_stresses else None
    part: dict = dict(
        bank=bank,
        profile=profile,
        plan_omega_mode="zero",
        families=[shard_fams[0], shard_fams[-1]],
        n_families=len(shard_fams),
        elapsed_s=1.0,
        arms=dict(
            E_both_full=summarize_confirmatory_arm(rows_e, rows_e, margin=margin, stress_names=st_names),
            G_sccg_frozen=summarize_confirmatory_arm(rows_g, rows_e, margin=margin, stress_names=st_names),
            F_purez_hard2l=summarize_confirmatory_arm(rows_f, rows_e, margin=margin, stress_names=st_names),
        ),
        telemetry=dict(
            mean_elapsed_s=1.0,
            mean_added_selected=10.0,
            mean_post_seed_added_selected=9.0,
            mean_prune_rate=0.8,
            mean_block_accepts=1.0,
            mean_seed_added=1.0,
        ),
        per_family_compact=[
            dict(
                family=rows_e[i]["family"],
                E_draw=rows_e[i]["draw"],
                G_draw=rows_g[i]["draw"],
                F_draw=rows_f[i]["draw"],
                E_draw_end=rows_e[i]["draw_endpoint"],
                G_draw_end=rows_g[i]["draw_endpoint"],
                sel_err=0.0,
                E_width=0.8,
                G_width=0.2,
                E_cov=True,
                G_cov=True,
            )
            for i in range(len(shard_fams))
        ],
        _provenance=build_stage_provenance(
            declaration_sha256=decl_sha,
            stage=stage,
            bank=bank,
            profile=profile,
            expected_families=expected_fams,
            shard_families=shard_fams,
            shard_index=shard_idx,
            n_shards=n_shards,
            margin=margin,
            run_stresses=run_stresses,
            candidate_config=cand_cfg,
            plan_omega_mode="zero",
        ),
    )
    if n_shards > 1:
        part["_raw_rows"] = dict(E_both_full=rows_e, G_sccg_frozen=rows_g, F_purez_hard2l=rows_f)
        part["_raw_tel"] = tel_g
    return part


def test_rp08_finalization_rejects_stale_margin_ambiguous_mix_and_pairing_mismatch(tmp_path: Path) -> None:
    """Finalization must reject stale margins/declarations, full+shard mixes, and broken arm pairing."""
    fams = list(range(3000, 3012))  # 12 valid confirmatory families (>= 5 per shard for 2 shards)
    cand_cfg = dict(pool="pure_z", hard_two_loss=True, split_pilot=True, max_added=120, batch_size=10)
    decl = dict(
        candidate=cand_cfg,
        primary=dict(
            bank="beh2",
            profile="guadalupe",
            family_start=fams[0],
            family_end=fams[-1],
            n_families=len(fams),
            practical_mse_margin_mha2=0.015,
        ),
        secondary_claims=[
            dict(id="S1_beh2_guadalupe_two_loss", kind="primary_stress", stress="double"),
            dict(
                id="S2_beh2_boston_16M",
                kind="cohort",
                bank="beh2",
                profile="boston",
                family_start=fams[0],
                family_end=fams[-1],
                n_families=len(fams),
                practical_mse_margin_mha2=0.005,
                run_stresses=True,
                also_test_two_loss=True,
            ),
        ],
        safety_gates=dict(
            max_den_failures=0,
            min_primary_root_coverage=0.80,
            max_coherent_phase_diff_mha=0.05,
        ),
    )
    decl_path = tmp_path / "decl.json"
    decl_bytes = (json.dumps(decl, indent=2, sort_keys=True) + "\n").encode("utf-8")
    decl_path.write_bytes(decl_bytes)
    decl_sha = hashlib.sha256(decl_bytes).hexdigest()

    e_draws = {f: 0.22 + 0.003 * (f - fams[0]) for f in fams}
    g_draws = {f: 0.04 + 0.001 * (f - fams[0]) for f in fams}

    part_dir = tmp_path / "parts"
    part_dir.mkdir()
    prim_part = _build_synth_part(
        decl_sha=decl_sha, stage="primary", bank="beh2", profile="guadalupe",
        expected_fams=fams, shard_fams=fams, shard_idx=0, n_shards=1,
        margin=0.015, run_stresses=True, cand_cfg=cand_cfg, e_draws=e_draws, g_draws=g_draws,
    )
    (part_dir / "sccg_rp08_part_primary.json").write_text(json.dumps(prim_part))

    # Secondary staged as 2 valid shards
    for si in range(2):
        sh_part = _build_synth_part(
            decl_sha=decl_sha, stage="S2_beh2_boston_16M", bank="beh2", profile="boston",
            expected_fams=fams, shard_fams=fams[si::2], shard_idx=si, n_shards=2,
            margin=0.005, run_stresses=True, cand_cfg=cand_cfg, e_draws=e_draws, g_draws=g_draws,
        )
        (part_dir / f"sccg_rp08_part_S2_beh2_boston_16M_sh{si}of2.json").write_text(json.dumps(sh_part))

    # 1. Valid primary full part + valid sharded secondary finalizes cleanly (and does not create ambiguous full file)
    out = finalize_confirmatory_results(decl_path, part_dir)
    assert out["primary_gates"]["ALL_PRIMARY_GATES_PASSED"] is True
    assert not (part_dir / "sccg_rp08_part_S2_beh2_boston_16M.json").exists()

    # 2. Changing ONLY the declared margin must reject stale parts before gate evaluation
    decl_new_margin = copy.deepcopy(decl)
    decl_new_margin["primary"]["practical_mse_margin_mha2"] = 0.050
    decl_stale_path = tmp_path / "decl_new_margin.json"
    decl_stale_path.write_text(json.dumps(decl_new_margin, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="declaration_sha256 mismatch"):
        finalize_confirmatory_results(decl_stale_path, part_dir)

    # 3. Ambiguous mixture of a full part AND shards for the same stage must be rejected
    s2_full = _build_synth_part(
        decl_sha=decl_sha, stage="S2_beh2_boston_16M", bank="beh2", profile="boston",
        expected_fams=fams, shard_fams=fams, shard_idx=0, n_shards=1,
        margin=0.005, run_stresses=True, cand_cfg=cand_cfg, e_draws=e_draws, g_draws=g_draws,
    )
    s2_full_path = part_dir / "sccg_rp08_part_S2_beh2_boston_16M.json"
    s2_full_path.write_text(json.dumps(s2_full))
    with pytest.raises(ValueError, match="Ambiguous mixture"):
        finalize_confirmatory_results(decl_path, part_dir)
    s2_full_path.unlink()

    # 4. Broken arm family pairing inside a shard must be rejected
    sh0_path = part_dir / "sccg_rp08_part_S2_beh2_boston_16M_sh0of2.json"
    sh0 = json.loads(sh0_path.read_text())
    sh0["_raw_rows"]["G_sccg_frozen"] = list(reversed(sh0["_raw_rows"]["G_sccg_frozen"]))
    sh0_path.write_text(json.dumps(sh0))
    with pytest.raises(ValueError, match="family pairing mismatch"):
        finalize_confirmatory_results(decl_path, part_dir)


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
