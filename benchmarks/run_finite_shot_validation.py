"""Frozen compact coverage and naturally weak molecular-bank validation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import scipy
from scipy.stats import beta, binom

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import run_finite_shot_framework as prd
from benchmarks import run_stretched_molecular_stop as previous
from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.models.fcidump import model_from_fcidump
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import FiniteShotPolicy, PrecisionAcquisitionConfig, SectorAssumption
from clifford_qc.subspace.sampled import SampledProjectedProvider

DECL = "docs/restart/finite_shot_validation_declaration.json"
SYSTEMS = {}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def declaration():
    return json.loads((ROOT / DECL).read_text())


def identity(d):
    from benchmarks.ci_gates import dependencies

    files = sorted(set(dependencies(ROOT, [["benchmarks/run_finite_shot_validation.py"]]))
                   | {DECL, previous.DECLARATION}
                   | {c["fcidump"] for c in previous.declaration()["cases"]})
    files = sorted(p for p in files if not p.startswith("clifford_qc/"))
    if git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *files):
        raise ValueError("execute only with clean committed scientific sources")
    if git("rev-parse", "HEAD:clifford_qc") != git("rev-parse", d["scientific_main"]+":clifford_qc"):
        raise ValueError("package differs from declared scientific main")
    environment = {"python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "threads": 1}
    if environment != d["environment"] or any(os.environ.get(name) != "1" for name in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError(f"execution environment mismatch: {environment}")
    return {"commit": git("rev-parse", "HEAD"),
            "package_tree": git("rev-parse", "HEAD:clifford_qc"), "environment": environment,
            "sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}


def seed(d, ci, ri, stream):
    return int(np.random.SeedSequence([d["seed_root"], ci, ri, stream])
               .generate_state(1, np.uint64)[0])


def build(case, d):
    parents = {c["name"]: c for c in previous.declaration()["cases"]}
    raw = parents[case["parent"]]
    model = model_from_fcidump(previous.active_integrals(
        {**raw, "frozen_doubly_occupied": case["core"], "active_orbitals": case["active"]}))
    n, ne, h = model.n, model.metadata["n_electrons"], model.hamiltonian
    sector = SectorStatevectorBackend(n, ne, 0)
    operator = sector.operator(h)
    occupied = ne//2
    virtuals = list(range(occupied, n//2))
    bits = ["11"*occupied + "00"*(n//2-occupied)]
    for t in virtuals:
        row = ["11" if i < occupied else "00" for i in range(n//2)]
        row[occupied-1], row[t] = "00", "11"
        bits.append("".join(row))
    ids = [sector.index_of(b) for b in bits]
    prep_energies, prep_vectors = np.linalg.eigh(operator.restrict(ids))
    amplitudes = prep_vectors[:, 0]
    amplitudes *= np.exp(-1j*np.angle(amplitudes[0]))
    psi = np.zeros(sector.dimension, complex)
    psi[ids] = amplitudes
    # Exact assessment only; measured inference is not given psi or truth.
    qs = [2*t for t in virtuals[:2]]
    vectors = np.column_stack([psi] + [
        psi*(1-2*((sector.basis >> (n-1-q)) & 1).astype(float)) for q in qs])
    overlap = vectors.conj().T @ vectors
    eigenvalues = np.linalg.eigvalsh(overlap)
    if eigenvalues[0] <= 1e-12:
        raise ValueError("declared reference does not give the full span")
    frame, _ = np.linalg.qr(vectors)
    hm = frame.conj().T @ np.column_stack([operator.matvec(frame[:, i])
                                           for i in range(frame.shape[1])])
    truth = float(np.linalg.eigvalsh(hm)[0])
    generators = [("I", MV.scalar(n, 1))] + [(f"Z{q}", MV(n, {3 << (2*q): 1})) for q in qs]
    simulator = JointShotSimulator(sector.to_dense(psi), n)
    ref = PreparedSampledReference(n, case["name"]+"-pair-ci-v1", simulator.draw,
                                   spin_ordering="interleaved")
    provider = SampledProjectedProvider(ref, h, generators, block_size=d["block_size"],
                                       grouping=d["grouping"])
    # Compile once before fork; building probabilities is not inference.
    for setting in provider.plan.settings:
        simulator.probabilities(setting)
    meta = {"name": case["name"], "n": n, "electrons": ne, "determinants": bits,
            "probabilities": (np.abs(amplitudes)**2).tolist(),
            "amplitudes": [[float(a.real), float(a.imag)] for a in amplitudes],
            "preparation_energy": float(prep_energies[0]), "exact_span_root": truth,
            "exact_overlap_eigenvalues": eigenvalues.tolist(),
            "exact_overlap_condition": float(eigenvalues[-1]/eigenvalues[0]),
            "generators": [label for label, _ in generators], "rank": len(generators),
            "settings": len(provider.plan.settings), "words": len(provider.session.words),
            "reference_identity": provider.reference_identity,
            "circuit_identity": provider.circuit_identity}
    return provider, meta


def evaluate(args):
    d, ci, ri, name, source = args
    case = d["cases"][ci]
    provider, meta = SYSTEMS[ci]
    arm = d["arm_policy"][name]
    w = meta["settings"]
    cumulative = case["cumulative_shots_per_setting"]
    policy = FiniteShotPolicy(arm["method"],
               sector=SectorAssumption(meta["electrons"], **d["sector"]) if arm["sector_control"] else None,
               confidence_delta=d["delta"], confidence_half_width=arm["confidence_width"])
    ms, bs = seed(d, ci, ri, 0), seed(d, ci, ri, 1)
    config = PrecisionAcquisitionConfig(cumulative[0],
        tuple((b-a)*w for a, b in zip(cumulative, cumulative[1:])),
        d["target_std_error_Ha"], allocation=arm["allocation"], bootstrap_seed=bs,
        bootstrap_replicates=case["bootstrap"], estimation=policy)
    run = provider.acquire_precision(config, seed=ms, solve_options=d["solver"], delta=d["delta"])
    a = run.acquisition
    # Complete per-look diagnostics, per-setting counts and deterministic
    # observation fingerprints enable replay without storing device states.
    row = {"source": source, "case": ci, "replica": ri, "arm": name,
           "measurement_seed": ms, "bootstrap_seed": bs, "status": run.status,
           "looks": list(run.looks), "error": run.error, "shots": run.confirmed_shots,
           "circuits": run.confirmed_circuits, "requests": list(run.requests),
           "observation_ids": [o.identity for o in run.observations],
           "measured_solves": run.measured_solve_attempts, "bootstrap_solves": run.bootstrap_solve_attempts,
           "estimate": None if a is None else a.energy,
           "interval": None if a is None or a.interval is None else asdict(a.interval)}
    assert row["shots"] == sum(o.batch.hardware_shots for o in run.observations)
    return row


def summarize(rows, systems, d):
    results = []
    for ci, case in enumerate(d["cases"]):
        truth = systems[ci]["exact_span_root"]
        for arm in case["arms"]:
            entries = [r for r in rows if r["case"] == ci and r["arm"] == arm]
            n = len(entries)
            if not n:
                continue
            covered = [r for r in entries if r["interval"] is not None and
                       r["interval"]["lower"] <= truth <= r["interval"]["upper"]]
            valid = [r for r in entries if r["interval"] is not None]
            stops = [r for r in entries if r["status"] == "target_met"]
            precise = [r for r in entries if r["estimate"] is not None and
                       abs(r["estimate"]-truth) <= d["target_std_error_Ha"]]
            good = sum(r in precise for r in stops)
            cs = [look["confidence_sequence"]["interval"] for r in entries for look in r["looks"]
                  if look.get("confidence_sequence", {}).get("interval") is not None]
            cs_misses = sum(not i["lower"] <= truth <= i["upper"] for i in cs)
            miss_runs = sum(any(i is not None and not i["lower"] <= truth <= i["upper"]
                               for i in (l.get("confidence_sequence", {}).get("interval") for l in r["looks"]))
                            for r in entries)
            ranks = [[l["retained_rank"] for l in r["looks"] if "retained_rank" in l] for r in entries]
            cov = len(covered)
            k = max((i for i in range(n+1) if binom.cdf(i, n, .95) <= .0125), default=-1)
            errors = [1000*(r["estimate"]-truth) for r in entries if r["estimate"] is not None]
            results.append({
                "case": case["name"], "arm": arm, "attempts": n,
                "declared": case["replicas"], "completed": n == case["replicas"],
                "intervals": len(valid), "covered": cov, "unconditional_coverage": cov/n,
                "conditional_coverage": cov/len(valid) if valid else None,
                "cp95": [float(beta.ppf(.025, cov, n-cov+1)) if cov else 0.,
                         float(beta.ppf(.975, cov+1, n-cov)) if cov < n else 1.],
                "p_undercoverage": float(binom.cdf(cov, n, .95)),
                "undercoverage_rejected": bool(case["kind"] == "calibration" and
                    n == case["replicas"] and cov <= k),
                "power_at_0_85": float(binom.cdf(k, n, .85)),
                "target_met": len(stops), "true_stops": good, "false_stops": len(stops)-good,
                "within_1_6_mHa": len(precise), "failures": sum(r["status"] == "failed" for r in entries),
                "exhausted": sum(r["status"] == "schedule_exhausted" for r in entries),
                "rank_change_runs": sum(len(set(rank)) > 1 for rank in ranks),
                "reduced_rank_terminal": sum(bool(rank) and rank[-1] < systems[ci]["rank"] for rank in ranks),
                "bounded_anytime_looks": len(cs), "anytime_missed_looks": cs_misses,
                "anytime_missed_runs": miss_runs,
                "median_shots": float(np.median([r["shots"] for r in entries])),
                "median_width_Ha": float(np.median([r["interval"]["upper"]-r["interval"]["lower"]
                               for r in valid])) if valid else None,
                "rmse_mHa": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                "bias_mHa": float(np.mean(errors)) if errors else None,
                "measured_solves": sum(r["measured_solves"] for r in entries),
                "bootstrap_solves": sum(r["bootstrap_solves"] for r in entries)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    d = declaration()
    count = sum(c["replicas"]*len(c["arms"]) for c in d["cases"])
    print(f"{count} declared attempts", flush=True)
    if not args.execute:
        return
    source = identity(d)
    args.output.mkdir(exist_ok=True, parents=True)
    for ci, case in enumerate(d["cases"]):
        SYSTEMS[ci] = build(case, d)
        print(json.dumps(SYSTEMS[ci][1]), flush=True)
    systems = [SYSTEMS[i][1] for i in range(len(d["cases"]))]
    header = args.output/"header.json.gz"
    record = {"source": source, "declaration": d, "systems": systems}
    if header.exists():
        if prd.load_record(header) != record:
            raise ValueError("incompatible checkpoint header")
    else:
        prd.write_record(header, record)
    tasks = [(d, ci, ri, arm, source)
             for ri in range(max(c["replicas"] for c in d["cases"]))
             for ci, c in enumerate(d["cases"]) if ri < c["replicas"]
             for arm in c["arms"]]
    def path(ci, ri, arm):
        return args.output/f"{ci}-{ri:03d}-{arm}.json.gz"
    rows, pending = [], []
    for task in tasks:
        _, ci, ri, arm, _ = task
        file = path(ci, ri, arm)
        if file.exists():
            row = prd.load_record(file)
            if row["source"] != source or (row["case"], row["replica"], row["arm"]) != (ci, ri, arm):
                raise ValueError("incompatible checkpoint row")
            rows.append(row)
        else:
            pending.append(task)
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate, pending, chunksize=1):
            prd.write_record(path(row["case"], row["replica"], row["arm"]), row)
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"{len(rows)}/{count} complete", flush=True)
    summary = summarize(rows, systems, d)
    print(json.dumps(summary, allow_nan=False), flush=True)
    print(f"Completed {len(rows)}/{count} attempts", flush=True)


if __name__ == "__main__":
    main()
