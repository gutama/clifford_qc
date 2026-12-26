"""Fresh untouched confirmatory test of measurement-only SCCG (plan_omega=0, seed-inclusive cap).

Bound to benchmarks/sccg_fresh_confirmatory_declaration.json:
  --check        verify declaration, source hashes, and unused families (runs nothing)
  --cohort ID    run one declared cohort once; requires a clean tree and committed frozen declaration
  --finalize     validate all cohort files and compute primary gates and Holm-Bonferroni verdict

The archived RP-08 confirmatory run (benchmarks/sccg_rp08_confirmatory.json, families 3000-3079)
passed exact_v - shift into planning and counted max_added post-seed. A post-hoc sensitivity run
(benchmarks/sccg_rp08_sensitivity_omega0.json) re-evaluated the same 3000-3079 primary families.
This runner executes a completely fresh confirmatory test on unused families 9600-9799 across all
declared RP-08 cohorts (primary BeH2 Guadalupe, S2 BeH2 Boston, S3 LiH Guadalupe) with strict
measurement-only planning (plan_omega_mode="zero") and seed-inclusive max_added=120.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from benchmarks.sccg_core import (
    build_ambient_word_matrix,
    build_beh2_stresses,
    build_reader_aggregation,
    load_bank_state,
    simulate_family,
)
from benchmarks.sccg_rp01_rp02 import select_pool_readers
from benchmarks.sccg_rp08_confirmatory import (
    build_stage_provenance,
    holm_bonferroni,
    run_confirmatory_family,
    summarize_confirmatory_arm,
    validate_cohort_result,
    validate_stage_provenance,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "benchmarks" / "sccg_fresh_confirmatory_declaration.json"
OUTPUT = ROOT / "benchmarks" / "sccg_fresh_confirmatory.json"

# Per-worker cached bank and constraint state to avoid rebuilding on every family.
_WORKER_CACHE: dict[tuple[str, bool], dict[str, Any]] = {}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load() -> dict[str, Any]:
    return json.loads(DECLARATION.read_bytes())


def part_path(stage_id: str) -> Path:
    return OUTPUT.with_name(f"sccg_fresh_confirmatory_{stage_id}.json")


def cohort_specs(decl: dict[str, Any]) -> dict[str, dict[str, Any]]:
    prim = decl["primary"]
    specs: dict[str, dict[str, Any]] = {
        "primary": dict(
            stage_id="primary",
            id=prim["id"],
            bank=prim["bank"],
            profile=prim["profile"],
            family_start=int(prim["family_start"]),
            family_end=int(prim["family_end"]),
            n_families=int(prim["n_families"]),
            margin=float(prim["practical_mse_margin_mha2"]),
            run_stresses=True,
            required_stresses=("double", "pair_coh_0", "pair_coh_pi"),
        )
    }
    for s_cfg in decl["secondary_claims"]:
        if s_cfg["kind"] != "cohort":
            continue
        s_id = str(s_cfg["id"])
        specs[s_id] = dict(
            stage_id=s_id,
            id=s_id,
            bank=s_cfg["bank"],
            profile=s_cfg["profile"],
            family_start=int(s_cfg["family_start"]),
            family_end=int(s_cfg["family_end"]),
            n_families=int(s_cfg["n_families"]),
            margin=float(s_cfg["practical_mse_margin_mha2"]),
            run_stresses=bool(s_cfg.get("run_stresses", False)),
            required_stresses=("double",) if s_cfg.get("also_test_two_loss") else (),
        )
    return specs


def families(spec: dict[str, Any]) -> list[int]:
    return list(range(int(spec["family_start"]), int(spec["family_end"]) + 1))


def check(decl: dict[str, Any]) -> None:
    """Verify unused disjoint families, measurement-only config, and source SHA-256 digests."""
    if decl.get("plan_omega_mode") != "zero":
        raise ValueError(f"fresh measurement-only confirmation requires plan_omega_mode='zero', got {decl.get('plan_omega_mode')!r}")
    if not decl.get("seed_inclusive_max_added"):
        raise ValueError("declaration must enforce seed_inclusive_max_added=True")
    if int(decl["candidate"]["max_added"]) != 120:
        raise ValueError(f"expected candidate max_added=120, got {decl['candidate']['max_added']}")

    seen: set[int] = set()
    for stage_id, spec in cohort_specs(decl).items():
        fams = families(spec)
        if len(fams) != spec["n_families"]:
            raise ValueError(f"{stage_id}: len(families)={len(fams)} != n_families={spec['n_families']}")
        for fid in fams:
            if not (0 <= fid < 10000):
                raise ValueError(f"{stage_id}: family {fid} outside safe [0, 9999] RNG range")
        for lo, hi in decl["used_family_ranges"]:
            if fams[0] <= hi and lo <= fams[-1]:
                raise ValueError(f"{stage_id} overlaps used families [{lo}, {hi}]")
        if seen & set(fams):
            raise ValueError(f"{stage_id} shares families with another cohort")
        seen |= set(fams)

    for name, want in decl["source_sha256"].items():
        if sha256(ROOT / name) != want:
            raise ValueError(f"{name} differs from the declared source")


def require_frozen(decl: dict[str, Any]) -> str:
    """Return commit holding the frozen declaration; refuse draft, dirty tree, or uncommitted declaration."""
    if decl.get("status") != "frozen":
        raise RuntimeError(f"declaration status is {decl.get('status')!r}; it must be reviewed and frozen first")

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    done = {part_path(sid).name for sid in cohort_specs(decl)}
    dirty = [line for line in git("status", "--porcelain").splitlines() if Path(line[3:]).name not in done]
    if dirty:
        raise RuntimeError(f"tree is not clean: {dirty}")
    commit = git("log", "-1", "--format=%H", "--", str(DECLARATION.relative_to(ROOT)))
    if not commit:
        raise RuntimeError("declaration is not committed")
    return commit


def _worker_context(bank_name: str, run_stresses: bool) -> dict[str, Any]:
    key = (bank_name, run_stresses)
    if key not in _WORKER_CACHE:
        state, eb = load_bank_state(bank_name)
        bank = state[0]
        a1, ns1, nl1 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=False)
        a2, ns2, nl2 = build_ambient_word_matrix(eb.n, eb.basis, eb.hf, eb.all_words, single_loss=True, two_loss=True)
        t_idx, t_m, t_s, t_l, _ = select_pool_readers(eb, "target")
        pz_idx, pz_m, pz_s, pz_l, _ = select_pool_readers(eb, "pure_z")
        b_e = (a1 @ build_reader_aggregation(t_idx, len(eb.all_words))).tocsr()
        b_f = (a2 @ build_reader_aggregation(pz_idx, len(eb.all_words))).tocsr()
        beh2_stresses = build_beh2_stresses(state) if (run_stresses and bank_name == "beh2") else None
        _WORKER_CACHE[key] = dict(
            state=state, eb=eb, bank=bank,
            a1=a1, ns1=ns1, nl1=nl1, a2=a2, ns2=ns2, nl2=nl2,
            t_m=t_m, t_s=t_s, t_l=t_l, pz_m=pz_m, pz_s=pz_s, pz_l=pz_l,
            b_e=b_e, b_f=b_f, q_e=None, q_f=None, beh2_stresses=beh2_stresses,
        )
    return _WORKER_CACHE[key]


def _run_one(task: tuple[str, str, int, dict[str, Any], bool]) -> dict[str, Any]:
    bank_name, profile, fam_id, cand_cfg, run_stresses = task
    ctx = _worker_context(bank_name, run_stresses)
    fam = simulate_family(ctx["state"], bank_name, fam_id, profile=profile, extra_cal_epoch=True)
    out = run_confirmatory_family(
        ctx["eb"], ctx["bank"], fam, fam_id, cand_cfg,
        a1=ctx["a1"], ns1=ctx["ns1"], nl1=ctx["nl1"],
        a2=ctx["a2"], ns2=ctx["ns2"], nl2=ctx["nl2"],
        t_m=ctx["t_m"], t_s=ctx["t_s"], t_l=ctx["t_l"],
        pz_m=ctx["pz_m"], pz_s=ctx["pz_s"], pz_l=ctx["pz_l"],
        b_e=ctx["b_e"], b_f=ctx["b_f"],
        q_e=ctx["q_e"], q_f=ctx["q_f"],
        beh2_stresses=ctx["beh2_stresses"],
        plan_omega_mode="zero",
    )
    if ctx["q_e"] is None:
        ctx["q_e"] = out["q_e"]
    if ctx["q_f"] is None:
        ctx["q_f"] = out["q_f"]
    # Hard measurement-only and seed-inclusive cap invariants on every single family.
    if out["plan_omega"] != 0.0 or out["tel_g"]["plan_omega"] != 0.0:
        raise AssertionError(f"family {fam_id}: non-zero plan_omega={out['plan_omega']}")
    if out["tel_g"]["added_selected"] > int(cand_cfg["max_added"]):
        raise AssertionError(
            f"family {fam_id}: seed-inclusive added_selected={out['tel_g']['added_selected']} > {cand_cfg['max_added']}"
        )
    return dict(ev_e=out["ev_e"], ev_g=out["ev_g"], ev_f=out["ev_f"], tel_g=out["tel_g"])


def run_cohort(spec: dict[str, Any], decl: dict[str, Any], decl_sha256: str, commit: str, jobs: int) -> dict[str, Any]:
    t0 = time.monotonic()
    fams = families(spec)
    tasks = [(spec["bank"], spec["profile"], fid, decl["candidate"], spec["run_stresses"]) for fid in fams]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            outputs = list(pool.map(_run_one, tasks))
    else:
        outputs = [_run_one(task) for task in tasks]

    rows_e = [o["ev_e"] for o in outputs]
    rows_g = [o["ev_g"] for o in outputs]
    rows_f = [o["ev_f"] for o in outputs]
    tel_g = [o["tel_g"] for o in outputs]
    stress_names = sorted(rows_e[0]["stresses"].keys()) if "stresses" in rows_e[0] else None

    res: dict[str, Any] = dict(
        bank=spec["bank"],
        profile=spec["profile"],
        plan_omega_mode="zero",
        families=[fams[0], fams[-1]],
        n_families=len(fams),
        elapsed_s=round(time.monotonic() - t0, 2),
        declaration_commit=commit,
        arms=dict(
            E_both_full=summarize_confirmatory_arm(rows_e, rows_e, margin=spec["margin"], stress_names=stress_names),
            G_sccg_frozen=summarize_confirmatory_arm(rows_g, rows_e, margin=spec["margin"], stress_names=stress_names),
            F_purez_hard2l=summarize_confirmatory_arm(rows_f, rows_e, margin=spec["margin"], stress_names=stress_names),
        ),
        telemetry=dict(
            mean_elapsed_s=float(np.mean([v["elapsed_s"] for v in tel_g])),
            mean_added_selected=float(np.mean([v["added_selected"] for v in tel_g])),
            max_added_selected=int(max(v["added_selected"] for v in tel_g)),
            mean_post_seed_added_selected=float(np.mean([v["post_seed_added_selected"] for v in tel_g])),
            mean_prune_rate=float(np.mean([v["prune_rate"] for v in tel_g])),
            mean_block_accepts=float(np.mean([v["block_accepts"] for v in tel_g])),
            mean_seed_added=float(np.mean([v["seed_added"] for v in tel_g])),
            all_plan_omega_zero=all(v["plan_omega"] == 0.0 for v in tel_g),
        ),
        per_family_compact=[
            dict(
                family=rows_e[i]["family"],
                E_draw=rows_e[i]["draw"],
                G_draw=rows_g[i]["draw"],
                F_draw=rows_f[i]["draw"],
                E_draw_end=rows_e[i]["draw_endpoint"],
                G_draw_end=rows_g[i]["draw_endpoint"],
                sel_err=rows_e[i]["selection_error"],
                E_width=2.0 * rows_e[i]["half_width"],
                G_width=2.0 * rows_g[i]["half_width"],
                E_cov=rows_e[i]["covered_root"],
                G_cov=rows_g[i]["covered_root"],
                G_added=tel_g[i]["added_selected"],
                plan_omega=tel_g[i]["plan_omega"],
            )
            for i in range(len(fams))
        ],
    )
    res["_provenance"] = build_stage_provenance(
        declaration_sha256=decl_sha256,
        stage=spec["stage_id"],
        bank=spec["bank"],
        profile=spec["profile"],
        expected_families=fams,
        shard_families=fams,
        shard_index=0,
        n_shards=1,
        margin=spec["margin"],
        run_stresses=spec["run_stresses"],
        candidate_config=decl["candidate"],
        plan_omega_mode="zero",
    )
    return res


def finalize(decl: dict[str, Any], decl_sha256: str, parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    specs = cohort_specs(decl)
    for stage_id, spec in specs.items():
        res = parts[stage_id]
        fams = families(spec)
        validate_stage_provenance(
            res,
            expected_declaration_sha256=decl_sha256,
            expected_stage=stage_id,
            expected_bank=spec["bank"],
            expected_profile=spec["profile"],
            expected_families=fams,
            expected_shard_families=fams,
            expected_shard_index=0,
            expected_n_shards=1,
            expected_margin=spec["margin"],
            expected_run_stresses=spec["run_stresses"],
            expected_candidate_config=decl["candidate"],
            expected_plan_omega_mode="zero",
            source_label=stage_id,
        )
        validate_cohort_result(
            res,
            expected_bank=spec["bank"],
            expected_profile=spec["profile"],
            expected_families=fams,
            expected_margin=spec["margin"],
            required_stresses=spec["required_stresses"],
            source_label=stage_id,
        )
        if not res["telemetry"]["all_plan_omega_zero"]:
            raise ValueError(f"{stage_id}: non-zero plan_omega detected")
        if int(res["telemetry"]["max_added_selected"]) > int(decl["candidate"]["max_added"]):
            raise ValueError(f"{stage_id}: max_added_selected exceeds seed-inclusive cap")

    prim_res = parts["primary"]
    sec_results: dict[str, Any] = {}
    sec_pvals: dict[str, float] = {}
    sec_ucls: dict[str, bool] = {}

    for s_cfg in decl["secondary_claims"]:
        s_id = str(s_cfg["id"])
        if s_cfg["kind"] == "primary_stress":
            st_key = s_cfg["stress"]
            st_block = prim_res["arms"]["G_sccg_frozen"]["stresses"][st_key]
            sec_results[s_id] = st_block
            sec_pvals[s_id] = float(st_block["paired_pred_mse_vs_E"]["p_value_vs_zero_t"])
            sec_ucls[s_id] = bool(st_block["paired_pred_mse_vs_E"]["passes_all_ucls"])
        else:
            s_res = parts[s_id]
            sec_results[s_id] = s_res
            paired = s_res["arms"]["G_sccg_frozen"]["paired_bank_root_mse"]
            sec_pvals[s_id] = float(paired["p_value_vs_margin_t"])
            sec_ucls[s_id] = bool(paired["passes_all_ucls"])
            if s_cfg.get("also_test_two_loss"):
                st_block = s_res["arms"]["G_sccg_frozen"]["stresses"]["double"]
                sec_pvals[f"{s_id}__two_loss"] = float(st_block["paired_pred_mse_vs_E"]["p_value_vs_zero_t"])
                sec_ucls[f"{s_id}__two_loss"] = bool(st_block["paired_pred_mse_vs_E"]["passes_all_ucls"])

    g_arm = prim_res["arms"]["G_sccg_frozen"]
    e_arm = prim_res["arms"]["E_both_full"]
    gates_cfg = decl["safety_gates"]
    gates_eval = dict(
        primary_mse_all_ucls=bool(g_arm["paired_bank_root_mse"]["passes_all_ucls"]),
        den_failures_ok=bool(g_arm["den_failures"] <= int(gates_cfg["max_den_failures"])),
        width_narrower_ok=bool(g_arm["mean_width"] < e_arm["mean_width"]),
        coverage_floor_ok=bool(g_arm["root_coverage"] >= float(gates_cfg["min_primary_root_coverage"])),
        two_loss_better_ok=bool(g_arm["stresses"]["double"]["rmse"] < e_arm["stresses"]["double"]["rmse"]),
        coherent_phase_safe_ok=bool(
            abs(
                g_arm["stresses"]["pair_coh_0"]["mean_shift"]
                - g_arm["stresses"]["pair_coh_pi"]["mean_shift"]
            )
            < float(gates_cfg["max_coherent_phase_diff_mha"])
        ),
    )
    primary_passed = all(gates_eval.values())
    gates_eval["ALL_PRIMARY_GATES_PASSED"] = primary_passed

    holm = holm_bonferroni(sec_pvals)
    secondary_verdict = {
        k: dict(
            holm[k],
            all_ucls_pass=sec_ucls[k],
            claimed=bool(primary_passed and holm[k]["significant_0025"] and sec_ucls[k]),
        )
        for k in holm
    }
    return dict(
        declaration_path=str(DECLARATION.relative_to(ROOT)),
        declaration_sha256=decl_sha256,
        plan_omega_mode="zero",
        declaration=decl,
        primary_result=prim_res,
        primary_gates=gates_eval,
        secondary_results=sec_results,
        secondary_holm_bonferroni=secondary_verdict,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--cohort", metavar="ID")
    mode.add_argument("--finalize", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    decl = load()
    check(decl)
    decl_sha256 = sha256(DECLARATION)

    if args.check:
        print(f"declaration consistent, status {decl['status']}; no family was run")
        return

    if args.cohort:
        specs = cohort_specs(decl)
        if args.cohort not in specs:
            raise SystemExit(f"unknown cohort {args.cohort!r}; expected one of {sorted(specs)}")
        path = part_path(args.cohort)
        if path.exists():
            raise RuntimeError(f"{path.name} exists; a declared cohort runs once")
        commit = require_frozen(decl)
        res = run_cohort(specs[args.cohort], decl, decl_sha256, commit, args.jobs)
        path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
        g = res["arms"]["G_sccg_frozen"]
        e = res["arms"]["E_both_full"]
        p = g["paired_bank_root_mse"]
        print(
            f"wrote {path.name} ({res['elapsed_s']}s, N={res['n_families']}): "
            f"E={e['bank_root_rmse']:.4f} -> G={g['bank_root_rmse']:.4f} mHa, "
            f"W {e['mean_width']:.3f} -> {g['mean_width']:.3f}, "
            f"cov={g['root_hits']}/{g['n']}, dMSE={p['mean_delta_mse']:+.5f}, "
            f"all_ucls={p['passes_all_ucls']}, max_added={res['telemetry']['max_added_selected']}"
        )
        return

    if OUTPUT.exists():
        raise RuntimeError(f"{OUTPUT.name} exists")
    parts = {sid: json.loads(part_path(sid).read_bytes()) for sid in cohort_specs(decl)}
    out = finalize(decl, decl_sha256, parts)
    OUTPUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(primary_gates=out["primary_gates"], secondary=out["secondary_holm_bonferroni"]), indent=2))


if __name__ == "__main__":
    main()
