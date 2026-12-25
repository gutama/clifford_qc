"""Confirmatory test of the drift-aware planner with the new pilot, bound to joint_planner_confirmatory_declaration.json.

  --check          verify the declaration, source hashes and unused families (runs nothing)
  --rehearse ID    evaluate a cohort's tests on the exploratory families in pilot_drift.json (never evidence)
  --cohort ID      run one declared cohort, once; needs a clean tree and a committed, frozen declaration
  --finalize       evaluate the declared tests from the cohort files

Output files are never overwritten.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
from typing import Any

from benchmarks import pilot_drift as study
from benchmarks.drift_planner_confirmatory import cohorts, families, finalize, sha256
from benchmarks.readout_shot_split import mean_square
from benchmarks.sccg_rp08_confirmatory import paired_confirmatory_stats

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "benchmarks" / "joint_planner_confirmatory_declaration.json"
OUTPUT = ROOT / "benchmarks" / "joint_planner_confirmatory.json"
EXPLORATORY = ROOT / "benchmarks" / "pilot_drift.json"
SCENARIOS = ("base", *(f"{when}/{d}" for when in ("before", "after") for d in study.DRIFTS))


def load() -> dict[str, Any]:
    return json.loads(DECLARATION.read_bytes())


def part_path(cohort: str) -> Path:
    return OUTPUT.with_name(f"joint_planner_confirmatory_{cohort}.json")


def declared_tests(cohort: dict[str, Any]) -> list[tuple[str, str, str, float]]:
    """(name, claim, scenario, largest allowed ratio) for every test of a cohort."""
    return [(f"{cohort['id']}/{claim}/{scenario}", claim, scenario, ratio)
            for claim, limits in cohort["max_ratio"].items() for scenario, ratio in limits.items()]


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
        for name, claim, scenario, ratio in declared_tests(c):
            if claim not in decl["claims"] or scenario not in SCENARIOS or not 0 < ratio <= 1:
                raise ValueError(f"{name} is not a valid test")
            names.append(name)
    if names.count(decl["primary"]) != 1:
        raise ValueError("the primary test is not declared")
    if (study.SCALE, study.pilot.DriftPlanner.__init__.__defaults__) != (decl["pilot_scale"], (decl["drift_prior"],)):
        raise ValueError("the method differs from the declaration")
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


def one(task: tuple[str, int, str]) -> dict[str, Any]:
    system, family, cache = task
    state, library = study.load(system, Path(cache))
    return study.run_family(state, system, family, library)


def run(cohort: dict[str, Any], cache: Path, jobs: int) -> list[dict[str, Any]]:
    path = cache / cohort["system"]
    study.load(cohort["system"], path)
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(one, [(cohort["system"], f, str(path)) for f in families(cohort)]))


def evaluate(rows: list[dict[str, Any]], cohort: dict[str, Any], decl: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """One paired test per claim and scenario: candidate MSE - max_ratio * comparator MSE must be below 0."""
    out = {}
    summary = study.report(rows)
    for name, claim, scenario, ratio in declared_tests(cohort):
        arms = [dict(arms=r["scenarios"][scenario]) for r in rows]
        a, b = (mean_square(arms, decl["claims"][claim][k]) for k in ("candidate", "comparator"))
        stats = paired_confirmatory_stats(a, ratio * b, margin=0., n_boot=decl["bootstrap_resamples"])
        out[name] = dict(
            max_ratio=ratio, ratio=float(a.mean() / b.mean()), p_value=stats["p_value_vs_margin_t"],
            limits_pass=stats["passes_all_ucls"],
            upper_limits={k[7:]: v for k, v in stats.items() if k.startswith("ucl975_")}, arms=summary[scenario])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--rehearse", metavar="ID")
    mode.add_argument("--cohort", metavar="ID")
    mode.add_argument("--finalize", action="store_true")
    ap.add_argument("--cache", type=Path, help="directory for the compiled banks")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.cohort and not args.cache:
        ap.error("--cache is required")
    decl = load()
    check(decl)
    if args.check:
        print(f"declaration consistent, status {decl['status']}; no family was run")
    elif args.rehearse:
        cohort = cohorts(decl)[args.rehearse]
        rows = json.loads(EXPLORATORY.read_bytes())["systems"][cohort["system"]]["rows"]
        print("REHEARSAL on inspected families, not evidence")
        for name, v in evaluate(rows, cohort, decl).items():
            print(f"  {name}: ratio {v['ratio']:.3f}, must be below {v['max_ratio']}, limits pass {v['limits_pass']}")
    elif args.cohort:
        cohort, path = cohorts(decl)[args.cohort], part_path(args.cohort)
        if path.exists():
            raise RuntimeError(f"{path.name} exists; a declared cohort runs once")
        commit = require_frozen(decl)
        rows = run(cohort, args.cache, args.jobs)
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
