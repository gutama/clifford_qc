"""Independent matched-histogram screen of mitigated covariance-aware bounds."""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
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
from clifford_qc.subspace import JointRiskPolicy,acquire_readout_ritz,evaluate_readout_endpoint

joint=prior.joint
DECL="docs/restart/calibrated_readout_bernstein_declaration.json"
SYSTEMS={}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_calibrated_readout_bernstein_validation.py"]]))
    files|={DECL,prior.DECL,prior.prior.DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION}
    files|={c["fcidump"] for c in joint.fixed.previous.declaration()["cases"]}
    files=sorted(f for f in files if not f.startswith("clifford_qc/"))
    if joint.fixed.git("status","--porcelain","--untracked-files=all","--","clifford_qc",*files):
        raise ValueError("execute only committed scientific sources")
    env={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"threads":1}
    if env!=d["environment"] or any(os.environ.get(k)!="1" for k in
            ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError("numerical environment mismatch")
    return {"commit":joint.fixed.git("rev-parse","HEAD"),"package_tree":joint.fixed.git("rev-parse","HEAD:clifford_qc"),
            "environment":env,"sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}


def evaluate(task):
    d,previous,cell,replica,header=task
    cfg=d["campaign"][cell]; p,meta,vectors,op,sim,gate=SYSTEMS[prior.key(cfg)]
    total=meta["settings"]*cfg["shots_per_setting_equivalent"]
    seed=lambda s:prior.frozen.seed(d,cell,replica,s)
    cal,hist=sim.calibrate(p.reference_identity,max(2000,total//20),seed(0),delta=.025)
    run=acquire_readout_ritz(p,cal,total,pilot_seed=seed(1),validation_seed=seed(2),
            endpoint_seed=seed(3),joint_risk=JointRiskPolicy(.1,3.),
            solver_options=previous["solver"],validation_fraction=.1,split=True,gate_bias=gate)
    both={}
    if run.selected is not None:
        # The same one independent endpoint is evaluated by both bounds;
        # the simulator's immutable seed/counts reconstruct its joint receipt.
        plan=run.endpoint_plan
        obs=p.reference.sample(plan.settings,plan.counts,seed=seed(3))
        for mode in ("hoeffding","bernstein"):
            other=replace(plan,confidence_bound=mode)
            end,ev=evaluate_readout_endpoint(other,obs,run.selected,shift=run.endpoint.shift)
            both[mode]={"plan_identity":other.identity,"endpoint":asdict(end),
                        "evaluation":prior.eval_record(ev)}
        assert both["hoeffding"]["evaluation"]["observation_identity"]==run.evaluation.observation_identity
    return {"cell":cell,"replica":replica,"case":prior.key(cfg),"header_sha256":header,
        "calibration":{**asdict(cal),"identity":cal.identity,"shots":cal.shots,
                       "histogram_identity":joint.header_digest(hist)},
        "pilot":{"seed":run.pilot_pencil.evaluation.seed,"shots":run.pilot_pencil.evaluation.shots,
                 "identity":run.pilot_pencil.evaluation.observation_identity},
        "validation":{"seed":run.validation.seed,"shots":run.validation.shots,
                      "identity":run.validation.observation_identity} if run.validation else None,
        "plan":prior.plan_record(run.endpoint_plan),
        "selected":prior.frozen.assess(run.selected,vectors,op) if run.selected is not None else None,
        "comparisons":both,"total_shots":run.total_shots}


def summarize(rows,d):
    out=[]
    for cell,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==cell]
        paired=[]; count={k:0 for k in ("hoeffding","bernstein")}; covered=count.copy()
        for row in rs:
            if not row["comparisons"]:
                continue
            target=row["selected"]["exact_fixed_quotient"]
            bounds={}
            for mode in count:
                end=row["comparisons"][mode]["endpoint"]
                if end["interval"] is not None:
                    lo,hi=end["interval"]
                    count[mode]+=1; covered[mode]+=int(lo<=target<=hi); bounds[mode]=hi-lo
            if len(bounds)==2 and bounds["hoeffding"]>0:
                paired.append(bounds["bernstein"]/bounds["hoeffding"])
        out.append({"cell":cell,"case":prior.key(cfg),"attempts":len(rs),"bounded":count,
             "covered":covered,"jointly_bounded":len(paired),
             "median_bernstein_to_hoeffding_width":prior.median(paired),
             "narrower":sum(x<1 for x in paired)})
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
    print(f"{len(pairs)} fresh paired endpoint families",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for cfg in d["campaign"]:
        k=prior.key(cfg)
        if k not in SYSTEMS:
            SYSTEMS[k]=prior.build(cfg,previous,earlier)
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
    record={"schema":"clifford_qc.calibrated_readout_bernstein_results.v1",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,d)}
    joint.framework.write_record(args.output,record)
    print(json.dumps(record["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
