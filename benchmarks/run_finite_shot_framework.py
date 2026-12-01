"""Fresh histogram-retaining, paired estimator comparison on the frozen PRD banks.

This is NOT archival replay of the old seed files. The old exact basis, static
QWC plans and 180-cell grid are reused with a new seed namespace. Every arm
uses the same new histograms, and original frozen records are never edited.
Default is a dry run. Subsetting is a development smoke, not confirmation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_prd_case_finite_shot as prd
from clifford_qc.subspace.pencil_comparators import partitioned_pencil, trimmed_gaussian_posterior
from clifford_qc.subspace.uncertainty import bootstrap_ritz_samples

SCHEMA = "clifford_qc.finite_shot_framework_comparison.v1"
MASTER_SEED = 20261129
BOOTSTRAP_DRAWS = 16  # exploratory resolution, not sufficient for a coverage claim
POSTERIOR_DRAWS = 64
ARMS = {
    "raw": {},
    "repair": {"overlap_repair": "nearest_correlation"},
    "rotation": {"pencil_angle": .1, "energy_scale": 100.},
    "repair_rotation": {"overlap_repair": "nearest_correlation", "pencil_angle": .1,
                        "energy_scale": 100.},
    "constrained_ratio": {"ratio_error_budget": .01},
}


CONFIG_FILES = ["benchmarks/configs/prd_case_paper_suite_v3.json",
                "benchmarks/configs/prd_case_finite_shot_bases.json"]


def scientific_files():
    """This runner's local import closure outside the package, plus its configs.

    The closure is the one CI uses to select gates, so every benchmark helper
    that builds banks, plans or tasks (run_preconditioned_expansion,
    run_prd_case_paper_suite, run_phase10_hybrid, ...) is covered without
    being listed by hand. ``clifford_qc`` is guarded as a whole tree.
    """
    from benchmarks.ci_gates import dependencies

    modules = dependencies(ROOT, [["benchmarks/run_finite_shot_framework.py"]])
    return sorted(path for path in modules if not path.startswith("clifford_qc/")) + CONFIG_FILES


def source_identity():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    files = scientific_files()
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *files):
        raise ValueError("execute only on committed, unchanged scientific sources")
    return {"commit": git("rev-parse", "HEAD"), "package_tree": git("rev-parse", "HEAD:clifford_qc"),
            "sha256": {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in files},
            "python": sys.version, "numpy": np.__version__}


def write_record(output: Path, record) -> None:
    """Publish one per-cell record whole or not at all; never overwrite one.

    The record is compressed and fsynced under a unique temporary name in the
    same directory, then hard-linked to its final name, which fails if that
    name already exists. An interruption therefore leaves at most a stray
    ``*.partial`` file, never a truncated ``.json.gz`` that resume would read.
    """
    payload = gzip.compress(json.dumps(record, sort_keys=True, allow_nan=False).encode(), mtime=0)
    descriptor, temporary = tempfile.mkstemp(dir=output.parent, prefix=output.name+".",
                                             suffix=".partial")
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError:
            raise
        except OSError:
            # A filesystem without hard links: keep the never-overwrite rule
            # with an explicit check (not atomic, but no partial file appears).
            if output.exists():
                raise FileExistsError(f"refusing to overwrite {output}") from None
            os.rename(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def load_record(output: Path):
    """Read a finished per-cell record, or explain why it cannot be resumed."""
    try:
        with gzip.open(output, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, EOFError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(
            f"cannot resume from unreadable record {output} ({type(exc).__name__}: {exc}); "
            "it may be the remnant of an interrupted run by an earlier version of this "
            "runner. Move it aside to recompute that cell.") from exc


def policy():
    return {"schema": SCHEMA, "master_seed": MASTER_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "posterior_draws": POSTERIOR_DRAWS, "arms": ARMS, "partition": [[0, 1, 2, 3], [0, 4, 5, 6]],
            "scope": "new ideal-shot fixed-bank observations; exploratory interval screens, not archival replay"}


def encode_groups(cache):
    return [{"support": list(g["support"]), "basis": list(g["basis"]),
             "word_codes": list(g["word_codes"]), "hist": dict(sorted(g["hist"].items())),
             "shots": int(g["shots"]), "setting_key": g.get("setting_key"),
             "readouts": {str(k): list(v) for k, v in g.get("readouts", {}).items()}}
            for g in cache.group_states()]


def compare(session, cache, task):
    """Same-cache point estimates and grouped intervals; no reference oracle."""
    rows = []
    for arm_index, (name, options) in enumerate(ARMS.items()):
        row = {"estimator": name, "energy": None, "retained_rank": None,
               "status": "failed", "bootstrap": None}
        try:
            result = session.solve(cache, **options)
            if not np.isfinite(result.ground_energy):
                raise ValueError("nonfinite point estimate")
            row.update(status="ok", energy=float(result.ground_energy), retained_rank=int(result.effective_rank),
                       condition=float(result.condition_number) if np.isfinite(result.condition_number) else None)
            seed = int(np.random.SeedSequence([MASTER_SEED, task["system_index"],
                       task["shot_budget"], task["seed"], arm_index, 0x4254])
                       .generate_state(1, np.uint64)[0])
            try:
                values = bootstrap_ritz_samples(session, cache, result=result,
                              replicates=BOOTSTRAP_DRAWS, seed=seed)
                if not np.all(np.isfinite(values)):
                    raise ValueError("nonfinite bootstrap")
                row["bootstrap"] = {"seed": seed, "draws": values.tolist(), "intervals": {
                    str(level): [float(v) for v in np.quantile(values, [(1-level)/2, (1+level)/2])]
                    for level in (.68, .95)}}
            except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                row["bootstrap_failure"] = f"{type(exc).__name__}: {exc}"
        except (ValueError, np.linalg.LinAlgError, ArithmeticError, ImportError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    try:
        posterior_seed = int(np.random.SeedSequence([MASTER_SEED, task["system_index"],
                        task["shot_budget"], task["seed"], 0x504F]).generate_state(1, np.uint64)[0])
        posterior = trimmed_gaussian_posterior(session, cache, draws=POSTERIOR_DRAWS,
                    seed=posterior_seed, minimum_accepted=16)
    except (ValueError, np.linalg.LinAlgError) as exc:
        posterior = {"status": "failed", "error": str(exc)}
    return rows, partitioned_pencil(session, cache, policy()["partition"]), posterior


def execute(task, context, source):
    session = context["session"]
    cache = session.new_cache()
    context["sampler"].reseed(np.random.SeedSequence([MASTER_SEED, task["system_index"],
                               task["shot_budget"], task["seed"], 0x4E4557]))
    session.measure_plan(context["sampler"], context["plans"][task["shot_budget"]], cache)
    if cache.total_shots != task["shot_budget"]:
        raise ValueError("actual physical shots differ from the declared budget")
    groups = encode_groups(cache)
    try:
        rows, partitioned, posterior = compare(session, cache, task)
    except Exception as exc:
        # An unexpected inference failure still retains the measured data and
        # counts against every arm, rather than losing a cell from the census.
        error = f"{type(exc).__name__}: {exc}"
        rows = [{"estimator": name, "status": "failed", "energy": None,
                 "bootstrap": None, "error": error} for name in ARMS]
        partitioned = posterior = {"status": "failed", "error": error}
    exact, span = context["exact_energy"], context["exact_packet_energy"]
    for row in rows:
        if row["status"] == "ok":
            row.update(ground_error_mHa=1000*abs(row["energy"]-exact),
                       span_error_mHa=1000*abs(row["energy"]-span),
                       below_ground=row["energy"] < exact-1e-9)
            if row["bootstrap"] is not None:
                row["bootstrap"]["span_coverage"] = {k: bool(a <= span <= b) for k, (a, b)
                                    in row["bootstrap"]["intervals"].items()}
    return {"schema": SCHEMA, "task": task, "source": source, "policy": policy(),
            "basis_sha256": context["basis_sha256"], "physical_shots": cache.total_shots,
            "circuits": cache.total_circuits, "exact_ground_energy": exact, "exact_span_energy": span,
            "groups": groups, "cache_n": cache.n, "pooling": cache.pooling,
            "exact_kappa_s": context["basis_record"]["exact_kappa_S"], "arms": rows,
            "partitioned": partitioned, "posterior": posterior}


def summarize(records):
    """Unconditional failures/coverage denominators; explicitly conditional errors."""
    grouped = defaultdict(list)
    for record in records:
        for row in record["arms"]:
            grouped[(record["task"]["system"], record["task"]["shot_budget"], row["estimator"])].append(row)
    summary = []
    for (system, budget, estimator), rows in sorted(grouped.items()):
        valid = [r for r in rows if r["status"] == "ok"]
        errors = [r["ground_error_mHa"] for r in valid]
        intervals = [r["bootstrap"] for r in valid if r["bootstrap"] is not None]
        summary.append({"system": system, "budget": budget, "estimator": estimator,
                        "cells": len(rows), "successful": len(valid), "failed": len(rows)-len(valid),
                        "bootstrap_completed": len(intervals),
                        "median_ground_error_mHa_successful": float(np.median(errors)) if errors else None,
                        "p90_ground_error_mHa_successful": float(np.quantile(errors, .9)) if errors else None,
                        "below_ground_count": sum(r["below_ground"] for r in valid),
                        "chemical_accuracy_all_cells": sum(e <= 1.6 for e in errors)/len(rows),
                        "span_coverage_all_cells": {str(level): sum(b["span_coverage"][str(level)] for b in intervals)/len(rows)
                                                     for level in (.68, .95)}})
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--systems", default="")
    parser.add_argument("--shot-budgets", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    manifest = prd.suite.load_manifest(prd.DEFAULT_CONFIG)
    frozen = prd.load_frozen_bases(prd.DEFAULT_CONFIG, manifest)
    tasks = prd.build_tasks(manifest, system_ids=prd._csv(args.systems),
                            shot_budgets=prd._csv(args.shot_budgets, int), seeds=prd._csv(args.seeds, int))
    if not tasks:
        parser.error("no declared cells match the requested subset")
    print(json.dumps({"cells": len(tasks), "full_grid": len(tasks) == 180,
                      "policy": policy(), "execute": args.execute}), flush=True)
    if not args.execute:
        return 0
    source = source_identity()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    context = None
    current = None
    summary = []
    for task in tasks:
        output = args.output_directory/(task["task_id"]+".json.gz")
        if output.exists():
            record = load_record(output)
            if (record.get("source") != source or record.get("task") != task
                    or record.get("policy") != policy()):
                raise ValueError(f"refusing to resume incompatible record {output}")
        else:
            if current != task["system"]:
                context = None
                current = task["system"]
                context = prd._prepare_system(current, manifest, frozen)
            record = execute(task, context, source)
            write_record(output, record)
        summary.append({k: record[k] for k in ("task", "basis_sha256", "physical_shots", "arms", "partitioned", "posterior")})
        print(json.dumps({"task": task["task_id"], "statuses": {r["estimator"]: r["status"]
                         for r in record["arms"]}}), flush=True)
    # Leave raw histograms in immutable per-task files; summary can be regenerated.
    print(json.dumps({"cells": len(summary), "summary": summarize(summary)}, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
