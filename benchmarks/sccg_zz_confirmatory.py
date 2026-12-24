"""Confirmatory test of the joint ZZ probe, bound to sccg_zz_confirmatory_declaration.json.

  --check       verify the declaration, source hashes and unused families (runs nothing)
  --rehearse    run the full analysis on already inspected families (never evidence)
  --cohort ID   run one declared cohort, once; needs a clean tree and a committed declaration
  --finalize    evaluate the declared gates from the cohort files

A cohort refuses to run unless the declaration is marked frozen and committed, the tree is clean and
every declared source file matches its hash. Output files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from benchmarks import sccg_zz_stress as study
from benchmarks.sccg_rp08_confirmatory import clopper_pearson_ci95, holm_bonferroni, paired_confirmatory_stats

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "benchmarks" / "sccg_zz_confirmatory_declaration.json"
OUTPUT = ROOT / "benchmarks" / "sccg_zz_confirmatory.json"
REHEARSAL_FAMILIES = (4200, 4239)


def load() -> dict[str, Any]:
    return json.loads(DECLARATION.read_bytes())


def part_path(cohort: str) -> Path:
    return OUTPUT.with_name(f"sccg_zz_confirmatory_{cohort}.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohorts(decl: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in [decl["primary"], *decl["secondary"], *decl["descriptive"]]}


def families(cohort: dict[str, Any]) -> list[int]:
    return list(range(cohort["family_start"], cohort["family_end"] + 1))


def check_families(decl: dict[str, Any]) -> None:
    """Families are unused and disjoint across cohorts."""
    seen: set[int] = set()
    for c in cohorts(decl).values():
        fams = families(c)
        assert len(fams) == c["n_families"]
        for lo, hi in decl["used_family_ranges"]:
            if fams[0] <= hi and lo <= fams[-1]:
                raise ValueError(f"{c['id']} overlaps used families [{lo}, {hi}]")
        if seen & set(fams):
            raise ValueError(f"{c['id']} shares families with another cohort")
        seen |= set(fams)


def check_sources(decl: dict[str, Any]) -> None:
    for name, want in decl["source_sha256"].items():
        if sha256(ROOT / name) != want:
            raise ValueError(f"{name} differs from the declared source")


def require_frozen(decl: dict[str, Any]) -> str:
    """Commit holding the declaration; refuses a draft, or a modified or untracked tree."""
    if decl["status"] != "frozen":
        raise RuntimeError(f"declaration status is {decl['status']!r}; it must be reviewed and frozen first")

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()

    # Finished cohort files may be uncommitted while later cohorts run.
    done = {part_path(name).name for name in cohorts(decl)}
    dirty = [line for line in git("status", "--porcelain").splitlines()
             if Path(line[3:]).name not in done]
    if dirty:
        raise RuntimeError(f"tree is not clean: {dirty}")
    commit = git("log", "-1", "--format=%H", "--", str(DECLARATION.relative_to(ROOT)))
    if not commit:
        raise RuntimeError("declaration is not committed")
    return commit


def evaluate(case: dict[str, Any], cohort: dict[str, Any], decl: dict[str, Any]) -> dict[str, Any]:
    """Paired tests against every declared comparator, plus the reported diagnostics."""
    rows = case["rows"]
    draws = {k: np.array([r["draw"] for r in v]) for k, v in rows.items()}
    cand = decl["candidate"]["arm"]
    tests = {c["arm"]: paired_confirmatory_stats(
        draws[cand] ** 2, draws[c["arm"]] ** 2, margin=c["margin"], n_boot=decl["bootstrap_resamples"])
        for c in cohort["comparators"]}
    summary = study.summarize(case, resamples=decl["bootstrap_resamples"])
    hits = {k: int(sum(r["covered"] for r in v)) for k, v in rows.items()}
    n = len(case["families"])
    worst = max(float(np.max(np.abs(p["error"]) / np.sqrt(np.sum(
        [p[k] for k in ("register", "z_probe", "probe")], axis=0)))) for p in case["joint_probe"])
    return dict(
        tests=tests,
        # Every comparator must be beaten, so the claim's p-value is the largest one.
        p_value=max((v["p_value_vs_margin_t"] for v in tests.values()), default=None),
        beats_all=bool(tests) and all(v["passes_all_ucls"] for v in tests.values()),
        coverage={k: dict(hits=h, n=n, rate=h / n, ci95=clopper_pearson_ci95(h, n)) for k, h in hits.items()},
        largest_probe_error_in_se=worst, summary=summary)


def gates(result: dict[str, Any], decl: dict[str, Any]) -> dict[str, bool]:
    g, cand = decl["primary_gates"], decl["candidate"]["arm"]
    pull = result["summary"]["joint_probe"]["mean_square_pull"]
    return dict(beats_every_comparator=result["beats_all"],
                coverage=result["coverage"][cand]["rate"] >= g["min_coverage"],
                probe_calibration=g["min_probe_pull"] <= pull <= g["max_probe_pull"])


def finalize(decl: dict[str, Any], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Primary gates first. Secondary claims are confirmatory only if the primary passes."""
    primary = gates(results[decl["primary"]["id"]], decl)
    passed = all(primary.values())
    holm = holm_bonferroni({c["id"]: results[c["id"]]["p_value"] for c in decl["secondary"]})
    secondary = {c["id"]: dict(holm[c["id"]], all_ucls_pass=results[c["id"]]["beats_all"],
                               claimed=bool(passed and holm[c["id"]]["significant_0025"]
                                            and results[c["id"]]["beats_all"]))
                 for c in decl["secondary"]}
    return dict(primary_gates=primary, primary_passed=passed, secondary=secondary, cohorts=results)


def run(cohort: dict[str, Any], fams: list[int]) -> dict[str, Any]:
    case = study.run_case(cohort["case"], fams, cohort["condition"], cohort["profile"])
    case.pop("elapsed_s")
    return case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--rehearse", metavar="ID")
    mode.add_argument("--cohort", metavar="ID")
    mode.add_argument("--finalize", action="store_true")
    ap.add_argument("--count", type=int, default=40, help="rehearsal families, from 4200")
    args = ap.parse_args()
    decl = load()
    check_families(decl)
    check_sources(decl)
    if args.check:
        print(f"declaration consistent, status {decl['status']}; no family was run")
    elif args.rehearse:
        cohort = cohorts(decl)[args.rehearse]
        lo, hi = REHEARSAL_FAMILIES
        out = evaluate(run(cohort, list(range(lo, min(hi, lo + args.count - 1) + 1))), cohort, decl)
        print("REHEARSAL on inspected families, not evidence")
        for arm, v in out["tests"].items():
            print(f"  vs {arm}: {v['mean_delta_mse']:+.4f}, paired-t upper {v['ucl975_paired_t']:+.4f}, "
                  f"margin {-v['margin']}, passes {v['passes_all_ucls']}")
        print("  gates", gates(out, decl), "worst probe error", round(out["largest_probe_error_in_se"], 2))
    elif args.cohort:
        cohort, path = cohorts(decl)[args.cohort], part_path(args.cohort)
        if path.exists():
            raise RuntimeError(f"{path.name} exists; a declared cohort runs once")
        commit = require_frozen(decl)
        case = run(cohort, families(cohort))
        path.write_text(json.dumps(dict(cohort=args.cohort, declaration_sha256=sha256(DECLARATION),
                                        declaration_commit=commit, case=case),
                                   sort_keys=True, separators=(",", ":")) + "\n")
        print(f"wrote {path.name}")
    else:
        if OUTPUT.exists():
            raise RuntimeError(f"{OUTPUT.name} exists")
        results = {}
        for name, cohort in cohorts(decl).items():
            part = json.loads(part_path(name).read_bytes())
            if part["declaration_sha256"] != sha256(DECLARATION) or part["case"]["families"] != families(cohort):
                raise ValueError(f"{name} does not match the declaration")
            results[name] = evaluate(part["case"], cohort, decl)
        out = finalize(decl, results)
        OUTPUT.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
        print(json.dumps({k: out[k] for k in ("primary_gates", "primary_passed", "secondary")}, indent=1))


if __name__ == "__main__":
    main()
