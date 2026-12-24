"""Confirmatory test of the drift-aware planner, bound to drift_planner_confirmatory_declaration.json.

  --check          verify the declaration, source hashes and unused families (runs nothing)
  --rehearse ID    run a cohort's analysis on already inspected families (never evidence)
  --cohort ID      run one declared cohort, once; needs a clean tree and a committed, frozen declaration
  --finalize       evaluate the declared tests from the cohort files

Output files are never overwritten.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from benchmarks import drift_aware_planner as study
from benchmarks.readout_shot_split import library_path, mean_square
from benchmarks.sccg_core import load_bank_state
from benchmarks.sccg_rp08_confirmatory import holm_bonferroni, paired_confirmatory_stats

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "benchmarks" / "drift_planner_confirmatory_declaration.json"
OUTPUT = ROOT / "benchmarks" / "drift_planner_confirmatory.json"
REHEARSAL = 6501
Task = tuple[str, int, list[str], str]


def load() -> dict[str, Any]:
    return json.loads(DECLARATION.read_bytes())


def part_path(cohort: str) -> Path:
    return OUTPUT.with_name(f"drift_planner_confirmatory_{cohort}.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohorts(decl: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["id"]: c for c in decl["cohorts"]}


def families(cohort: dict[str, Any]) -> list[int]:
    return list(range(cohort["family_start"], cohort["family_start"] + cohort["n_families"]))


def test_id(cohort: dict[str, Any], scenario: str) -> str:
    return f"{cohort['id']}/{scenario}"


def check(decl: dict[str, Any]) -> None:
    """Families are unused and disjoint, tests are well formed, sources match."""
    seen: set[int] = set()
    names = []
    for c in cohorts(decl).values():
        fams = families(c)
        for lo, hi in decl["used_family_ranges"]:
            if fams[0] <= hi and lo <= fams[-1]:
                raise ValueError(f"{c['id']} overlaps used families [{lo}, {hi}]")
        if seen & set(fams):
            raise ValueError(f"{c['id']} shares families with another cohort")
        seen |= set(fams)
        for scenario in c["max_ratio"]:
            if study.DRIFTS[scenario][0] != c["loss"]:
                raise ValueError(f"{scenario} does not belong to loss scenario {c['loss']}")
            names.append(test_id(c, scenario))
    if names.count(decl["primary"]) != 1:
        raise ValueError("the primary test is not declared")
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
    dirty = [line for line in git("status", "--porcelain").splitlines() if Path(line[3:]).name not in done]
    if dirty:
        raise RuntimeError(f"tree is not clean: {dirty}")
    commit = git("log", "-1", "--format=%H", "--", str(DECLARATION.relative_to(ROOT)))
    if not commit:
        raise RuntimeError("declaration is not committed")
    return commit


def one(task: Task) -> dict[str, Any]:
    system, family, losses, cache = task
    library = [tuple(g) for g in json.loads(library_path(system).read_bytes())["groups"]]
    state, _ = load_bank_state(system, Path(cache))
    return study.run_family(state, system, family, library, losses=losses)


def run(cohort: dict[str, Any], fams: list[int], cache: Path, jobs: int) -> list[dict[str, Any]]:
    path = cache / cohort["system"]
    load_bank_state(cohort["system"], path)
    tasks = [(cohort["system"], f, [cohort["loss"]], str(path)) for f in fams]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(one, tasks))


def evaluate(rows: list[dict[str, Any]], cohort: dict[str, Any], decl: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One paired test per scenario: candidate MSE - max_ratio * comparator MSE must be below 0."""
    out = {}
    summary = study.report(rows)
    for scenario, ratio in cohort["max_ratio"].items():
        arms = [dict(arms=r["scenarios"][scenario]) for r in rows]
        a, b = (mean_square(arms, decl[k]) for k in ("candidate", "comparator"))
        stats = paired_confirmatory_stats(a, ratio * b, margin=0., n_boot=decl["bootstrap_resamples"])
        out[test_id(cohort, scenario)] = dict(
            max_ratio=ratio, ratio=float(a.mean() / b.mean()), p_value=stats["p_value_vs_margin_t"],
            limits_pass=stats["passes_all_ucls"],
            upper_limits={k[7:]: v for k, v in stats.items() if k.startswith("ucl975_")}, arms=summary[scenario])
    return out


def finalize(decl: dict[str, Any], tests: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Secondary tests are confirmatory only if the primary passes."""
    primary = decl["primary"]
    passed = tests[primary]["limits_pass"]
    holm = holm_bonferroni({k: v["p_value"] for k, v in tests.items() if k != primary})
    secondary = {k: dict(holm[k], limits_pass=tests[k]["limits_pass"],
                         claimed=bool(passed and holm[k]["significant_0025"] and tests[k]["limits_pass"]))
                 for k in holm}
    return dict(primary=primary, primary_passed=passed, secondary=secondary,
                all_passed=bool(passed and all(v["claimed"] for v in secondary.values())), tests=tests)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--rehearse", metavar="ID")
    mode.add_argument("--cohort", metavar="ID")
    mode.add_argument("--finalize", action="store_true")
    ap.add_argument("--cache", type=Path, help="directory for the compiled banks")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--count", type=int, default=8, help=f"rehearsal families, from {REHEARSAL}")
    args = ap.parse_args()
    if (args.rehearse or args.cohort) and not args.cache:
        ap.error("--cache is required")
    decl = load()
    check(decl)
    if args.check:
        print(f"declaration consistent, status {decl['status']}; no family was run")
    elif args.rehearse:
        cohort = cohorts(decl)[args.rehearse]
        count = min(args.count, 24 if cohort["system"] != "water" else 8)
        rows = run(cohort, list(range(REHEARSAL, REHEARSAL + count)), args.cache, args.jobs)
        print("REHEARSAL on inspected families, not evidence")
        for name, v in evaluate(rows, cohort, decl).items():
            print(f"  {name}: ratio {v['ratio']:.3f}, must be below {v['max_ratio']}, limits pass {v['limits_pass']}")
    elif args.cohort:
        cohort, path = cohorts(decl)[args.cohort], part_path(args.cohort)
        if path.exists():
            raise RuntimeError(f"{path.name} exists; a declared cohort runs once")
        commit = require_frozen(decl)
        rows = run(cohort, families(cohort), args.cache, args.jobs)
        path.write_text(json.dumps(dict(cohort=args.cohort, declaration_sha256=sha256(DECLARATION),
                                        declaration_commit=commit, rows=rows),
                                   sort_keys=True, separators=(",", ":")) + "\n")
        print(f"wrote {path.name}")
    else:
        if OUTPUT.exists():
            raise RuntimeError(f"{OUTPUT.name} exists")
        tests: dict[str, dict[str, Any]] = {}
        for name, cohort in cohorts(decl).items():
            part = json.loads(part_path(name).read_bytes())
            if part["declaration_sha256"] != sha256(DECLARATION) or [r["family"] for r in part["rows"]] != families(cohort):
                raise ValueError(f"{name} does not match the declaration")
            tests |= evaluate(part["rows"], cohort, decl)
        out = finalize(decl, tests)
        OUTPUT.write_text(json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n")
        print(json.dumps({k: out[k] for k in ("primary_passed", "secondary", "all_passed")}, indent=1))


if __name__ == "__main__":
    main()
