"""Fresh paired engineering screen of joint-risk admission and centered bounds."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks import run_finite_shot_framework as framework
from benchmarks import run_finite_shot_validation as fixed
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.subspace import (FiniteShotPolicy, JointRiskPolicy, PrecisionAcquisitionConfig,
                                  anytime_pencil_interval)

DECL = "docs/restart/joint_span_validation_declaration.json"
AMENDMENT = "docs/restart/joint_span_validation_amendment.json"
PREVIOUS_INDEX = "docs/restart/finite_shot_validation_index.json.gz"
SYSTEMS = {}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def amendment():
    value = json.loads((ROOT/AMENDMENT).read_text())
    for path, digest in value["frozen_sha256"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"review amendment frozen input changed: {path}")
    return value


def header_digest(header):
    """Canonical hash of the full source, protocol and system header."""
    return hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def prepare_checkpoint(directory, header):
    directory.mkdir(exist_ok=True, parents=True)
    stamp = directory/"header.json.gz"
    if stamp.exists():
        if framework.load_record(stamp) != header:
            raise ValueError("incompatible checkpoint header")
    else:
        if any(directory.iterdir()):
            raise ValueError("checkpoint rows or other files exist without their original header")
        framework.write_record(stamp, header)
    return header_digest(header)


def validate_checkpoint_row(row, ci, ri, arm, digest):
    if ((row["case"],row["replica"],row["arm"]) != (ci,ri,arm)
            or row.get("header_sha256") != digest):
        raise ValueError("incompatible checkpoint row or header identity")


def source_identity(d):
    from benchmarks.ci_gates import dependencies

    files = set(dependencies(ROOT, [["benchmarks/run_joint_span_validation.py"]]))
    files |= {DECL, fixed.DECL, fixed.previous.DECLARATION, AMENDMENT, PREVIOUS_INDEX}
    files |= set(amendment()["frozen_sha256"])
    files |= {c["fcidump"] for c in fixed.previous.declaration()["cases"]}
    files = sorted(p for p in files if not p.startswith("clifford_qc/"))
    if fixed.git("status", "--porcelain", "--untracked-files=all", "--", "clifford_qc", *files):
        raise ValueError("execute only committed clean scientific sources")
    env = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "threads": 1}
    if env != amendment()["environment"] or any(os.environ.get(name) != "1" for name in
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError(f"environment mismatch: {env}")
    return {"commit": fixed.git("rev-parse", "HEAD"), "package_tree": fixed.git("rev-parse", "HEAD:clifford_qc"),
            "environment": env, "sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}


def build(ci, previous):
    p, meta = fixed.build(previous["cases"][ci], previous)
    # Separate exact *assessment* object: inaccessible to the sampled controller.
    backend = SectorStatevectorBackend(meta["n"], meta["electrons"], 0)
    operator = backend.operator(p.bank.hamiltonian)
    psi = np.zeros(backend.dimension, complex)
    psi[[backend.index_of(b) for b in meta["determinants"]]] = [
        complex(*z) for z in meta["amplitudes"]]
    vectors = np.column_stack([psi] + [
        psi*(1-2*((backend.basis >> (meta["n"]-1-int(label[1:]))) & 1).astype(float))
        for label in meta["generators"][1:]])
    return p, meta, vectors, operator


def seed(d, ci, ri, stream):
    return int(np.random.SeedSequence([d["seed_root"],ci,ri,stream]).generate_state(1,np.uint64)[0])


def assess(coefficients, vectors, operator):
    physical = vectors@coefficients
    q,r = np.linalg.qr(physical)
    if np.linalg.matrix_rank(r) != coefficients.shape[1]:
        raise ValueError("selected exact span lost rank")
    h = q.conj().T@np.column_stack([operator.matvec(q[:,i]) for i in range(q.shape[1])])
    return float(np.linalg.eigvalsh((h+h.conj().T)/2)[0])


def evaluate(task):
    d, previous, ci, ri, arm, digest = task
    p, meta, vectors, operator = SYSTEMS[ci]
    w = meta["settings"]
    schedule = previous["cases"][ci]["cumulative_shots_per_setting"]
    risk = JointRiskPolicy(arm["max_error_Ha"], arm["sigma_multiplier"]) if arm["method"]=="joint" else None
    policy = FiniteShotPolicy(arm["method"], joint_risk=risk, confidence_delta=d["confidence"]["delta"],
                              confidence_centered=True)
    ms, bs = seed(d,ci,ri,0), seed(d,ci,ri,1)
    cfg = PrecisionAcquisitionConfig(schedule[0],tuple((b-a)*w for a,b in zip(schedule,schedule[1:])),
                    previous["target_std_error_Ha"], allocation=arm["allocation"],
                    bootstrap_seed=bs, bootstrap_replicates=d["bootstrap_replicas"], estimation=policy)
    run = p.acquire_precision(cfg, seed=ms, solve_options=previous["solver"], delta=previous["delta"])
    a = run.acquisition
    point = None if a is None else a.result
    rank = 0 if point is None else point.effective_rank
    exact_selected = None if point is None else assess(point.coefficients, vectors, operator)
    unshifted = None if a is None else anytime_pencil_interval(
        p.session,a.cache,delta=d["confidence"]["delta"])
    return {"case":ci,"replica":ri,"arm":arm["key"],"header_sha256":digest,
            "measurement_seed":ms,"bootstrap_seed":bs,
            "status":run.status,"error":run.error,"looks":list(run.looks),
            "requests":list(run.requests),"observation_ids":[o.identity for o in run.observations],
            "shots":run.confirmed_shots,"circuits":run.confirmed_circuits,
            "measured_solves":run.measured_solve_attempts,"bootstrap_solves":run.bootstrap_solve_attempts,
            "rank":rank,"target_scope":"none" if not rank else
                ("full_span" if rank==meta["rank"] else "selected_reduced_span"),
            "estimate":None if a is None else a.energy, "exact_selected_root":exact_selected,
            "coefficients":None if point is None else np.stack(
                (point.coefficients.real,point.coefficients.imag),axis=-1).tolist(),
            "unshifted_anytime":unshifted}


def summarize(rows, systems, d):
    out = []
    for ci in d["cases"]:
        truth=systems[str(ci)]["exact_span_root"]
        for arm in d["arms"]:
            rs=[r for r in rows if r["case"]==ci and r["arm"]==arm["key"]]
            if not rs:
                continue
            good=[r for r in rs if r["estimate"] is not None]
            errors=[1000*abs(r["estimate"]-truth) for r in good]
            selected=[1000*abs(r["estimate"]-r["exact_selected_root"]) for r in good]
            biases=[1000*(r["exact_selected_root"]-truth) for r in good]
            stops=[r for r in rs if r["status"]=="target_met"]
            true=sum(abs(r["estimate"]-truth)<=.0016 for r in stops)
            intervals=[(r["looks"][-1]["confidence_sequence"]["interval"],
                       r["unshifted_anytime"]["interval"]) for r in good
                       if r["unshifted_anytime"]["interval"] is not None]
            width=lambda x:x["upper"]-x["lower"]
            reduction=[width(a)/width(b) for a,b in intervals if a is not None and width(b)>0]
            med=lambda x:float(np.median(x)) if x else None
            out.append({"case":systems[str(ci)]["name"],"arm":arm["key"],"attempts":len(rs),
                        "full":sum(r["target_scope"]=="full_span" for r in rs),
                        "reduced":sum(r["target_scope"]=="selected_reduced_span" for r in rs),
                        "no_point":len(rs)-len(good),"true_stops":true,"false_stops":len(stops)-true,
                        "median_full_discrepancy_mHa":med(errors),
                        "p90_full_discrepancy_mHa":float(np.quantile(errors,.9)) if errors else None,
                        "median_selected_error_mHa":med(selected),"median_selection_bias_mHa":med(biases),
                        "median_physical_shots":med([r["shots"] for r in rs]),
                        "bounded_terminal":len(intervals),"centered_terminal_misses":sum(
                            a is not None and not a["lower"]<=truth<=a["upper"] for a,_ in intervals),
                        "median_centered_to_original_width":med(reduction)})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    d, previous=declaration(),fixed.declaration()
    tasks=[(d,previous,ci,ri,arm) for ri in range(d["replicas_per_case_arm"])
           for ci in d["cases"] for arm in d["arms"]]
    print(f"{len(tasks)} declared attempts",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    args.directory.mkdir(exist_ok=True,parents=True)
    for ci in d["cases"]:
        SYSTEMS[ci]=build(ci,previous)
    systems={str(ci):SYSTEMS[ci][1] for ci in d["cases"]}
    header={"source":source,"declaration":d,"amendment":amendment(),"systems":systems}
    digest=prepare_checkpoint(args.directory,header)
    tasks=[(*task,digest) for task in tasks]
    def name(ci,ri,arm):
        return args.directory/f"{ci}-{ri:03d}-{arm}.json.gz"
    rows,pending=[],[]
    for task in tasks:
        _,_,ci,ri,arm,_=task
        path=name(ci,ri,arm["key"])
        if path.exists():
            row=framework.load_record(path)
            validate_checkpoint_row(row,ci,ri,arm["key"],digest)
            rows.append(row)
        else:
            pending.append(task)
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,pending,chunksize=1):
            framework.write_record(name(row["case"],row["replica"],row["arm"]),row)
            rows.append(row)
            if len(rows)%8==0:
                print(f"{len(rows)}/{len(tasks)} complete",flush=True)
    rows.sort(key=lambda r:(r["case"],r["replica"],r["arm"]))
    result={"schema":"clifford_qc.joint_span_validation_results.v2",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,systems,d)}
    framework.write_record(args.output,result)
    print(json.dumps(result["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
