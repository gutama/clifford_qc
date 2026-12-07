"""Fresh matched-budget integration screen of the guarded workflow default."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_calibrated_readout_validation as prior
from clifford_qc.subspace import SampledAutoOptions
from clifford_qc.workflows import run_workflow

joint=prior.joint
DECL="docs/restart/auto_sampled_validation_declaration.json"
SYSTEMS={}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_auto_sampled_validation.py"]]))
    files|={DECL,prior.DECL,prior.prior.DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION}
    files|={c["fcidump"] for c in joint.fixed.previous.declaration()["cases"]}
    files=sorted(f for f in files if not f.startswith("clifford_qc/"))
    if joint.fixed.git("status","--porcelain","--untracked-files=all","--","clifford_qc",*files):
        raise ValueError("execute only committed clean scientific sources")
    env={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"threads":1}
    if env!=d["environment"] or any(os.environ.get(k)!="1" for k in
            ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError("numerical environment mismatch")
    return {"commit":joint.fixed.git("rev-parse","HEAD"),
            "package_tree":joint.fixed.git("rev-parse","HEAD:clifford_qc"),
            "environment":env,"sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}


def decode(a):
    return np.array([complex(x["real"],x["imag"]) for x in a],complex)


def evaluate(task):
    d,previous,i,r,header=task
    cfg=d["campaign"][i]
    p,meta,vectors,op,sim,gate=SYSTEMS[prior.key(cfg)]
    budget=meta["settings"]*cfg["shots_per_setting_equivalent"]
    seed=lambda s:prior.frozen.seed(d,i,r,s)
    cal=None
    if sim is not None:
        cal,_=sim.calibrate(p.reference_identity,max(2000,budget//20),seed(0),delta=.025)
    declared=SampledAutoOptions(ideal_readout=True,ideal_gates=True) if sim is None else (
                 SampledAutoOptions(calibration=cal,gate_bias=gate))
    arms={}
    for stream,name in enumerate(("declared_auto","unknown_auto","legacy"),1):
        kw={"auto_options":declared} if name=="declared_auto" else (
            {"sampled_policy":"legacy"} if name=="legacy" else {"sampled_policy":"auto"})
        # Omit path, exercising the high-level dispatch rather than its native
        # implementation. The recorded run (source 2629572) used auto as the
        # default; auto is now opt-in, so the unknown arm requests it
        # explicitly and a later replay keeps the declared arms.
        doc=run_workflow(p,problem=meta["name"],unit="Ha",seed=seed(stream),
                         total_budget=budget,solve_options=previous["solver"],**kw).as_dict()
        out=doc["outcome"]; detail=out["method_details"]; measurement=doc["cost_ledger"]["measurement"]
        if name=="legacy":
            value=out["energies"][0] if out["energies"] else None
            arms[name]={"status":out["status"],"scope":"legacy_measured_pencil_root",
                "value":value,"measurement":measurement,"seed":seed(stream),
                "observation_identity":measurement["observation_identity"],
                "counts":detail["counts"],"dispatch":None,"endpoint":None,"selected":None}
            continue
        end=out["fixed_direction_estimate"]; selected=None
        if detail.get("selected") is not None:
            row=next(c for c in detail["candidates"] if c["label"]==detail["selected"])
            coef=decode(row["coefficients"])
            frame=np.array([decode(c) for c in row["frame"]])
            selected={"label":row["label"],"identity":row["identity"],"pilot_shift":row["pilot_shift"],
                       "coefficients":prior.frozen.encode(coef),"frame":prior.frozen.encode(frame),
                       "exact_fixed_quotient":joint.assess(coef[:,None],vectors,op),
                       "exact_selected_root":joint.assess(frame,vectors,op)}
        assert out["energies"]==[] and out["uncertainty"]["energy_interval"] is None
        arms[name]={"status":out["status"],"scope":end["scope"] if end else None,
            "value":end["estimate"] if end else None,"measurement":measurement,"seed":seed(stream),
            "dispatch":doc["request"]["policy_dispatch"],"endpoint":end,"selected":selected,
            "requests":detail["requests"],"error":detail["error"],
            "validation_shots":detail["validation"]["shots"] if detail.get("validation") else 0,
            "endpoint_split":detail["endpoint_plan"]["split"]["variables"] if detail.get("endpoint_plan") else None}
    return {"cell":i,"replica":r,"case":prior.key(cfg),"header_sha256":header,
            "calibration":{**asdict(cal),"identity":cal.identity,"shots":cal.shots} if cal else None,
            "budget":budget,"arms":arms,"physical_shots":sum(a["measurement"]["shots"] for a in arms.values())}


def summarize(rows,systems,d):
    out=[]
    for i,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==i]
        truth=systems[prior.key(cfg)]["exact_span_root"]
        for name in ("declared_auto","unknown_auto","legacy"):
            aa=[r["arms"][name] for r in rs]
            errs=[1000*abs(a["value"]-truth) for a in aa if a["value"] is not None]
            bound=[a for a in aa if a["endpoint"] and a["endpoint"]["interval"] is not None]
            covered=sum(a["endpoint"]["interval"][0]<=a["selected"]["exact_fixed_quotient"]
                        <=a["endpoint"]["interval"][1] for a in bound) if name=="declared_auto" else None
            out.append({"cell":i,"case":prior.key(cfg),"arm":name,"attempts":len(rs),
                "points":len(errs),"bounded":len(bound),"covered_valid":covered,
                "median_bank_error_mHa":prior.median(errs),
                "within_1_6":sum(x<=1.6 for x in errs),
                "split_enabled":sum(bool(a["dispatch"] and a["dispatch"]["split"]) for a in aa),
                "bernstein":sum(bool(a["dispatch"] and a["dispatch"]["confidence_bound"]=="bernstein") for a in aa),
                "median_shots":prior.median([a["measurement"]["shots"] for a in aa])})
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=1)
    ap.add_argument("--execute",action="store_true")
    args=ap.parse_args()
    d=declaration(); previous=joint.fixed.declaration(); earlier=prior.declaration()
    pairs=[(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])]
    print(f"{len(pairs)} matched families / {3*len(pairs)} workflow arms",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for cfg in d["campaign"]:
        key=prior.key(cfg)
        if key not in SYSTEMS:
            SYSTEMS[key]=prior.build(cfg,previous,earlier)
    systems={k:v[1] for k,v in SYSTEMS.items()}
    header={"source":source,"declaration":d,"systems":systems}
    digest=joint.prepare_checkpoint(args.directory,header)
    rows=[]; pending=[]
    def path(i,r):
        return args.directory/f"{i}-{r:03d}.json.gz"
    for i,r in pairs:
        if path(i,r).exists():
            row=joint.framework.load_record(path(i,r))
            if (row["cell"],row["replica"],row["header_sha256"])!=(i,r,digest):
                raise ValueError("incompatible checkpoint")
            rows.append(row)
        else:
            pending.append((d,previous,i,r,digest))
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,pending,chunksize=1):
            joint.framework.write_record(path(row["cell"],row["replica"]),row)
            rows.append(row)
            if len(rows)%8==0:
                print(f"{len(rows)}/{len(pairs)} complete",flush=True)
    rows.sort(key=lambda r:(r["cell"],r["replica"]))
    record={"schema":"clifford_qc.auto_sampled_results.v1",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,systems,d)}
    joint.framework.write_record(args.output,record)
    print(json.dumps(record["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
