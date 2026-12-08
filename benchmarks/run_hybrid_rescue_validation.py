"""Hybrid splitting with direction rescue on the natural banks.

Every arm runs the complete acquire_readout_ritz pipeline: one common product
calibration and one common complete-bank pilot per family, then an
independent validation stage that may switch to a rescue direction, then an
independent endpoint. The hybrid arm splits validation variance-optimally and
the endpoint bias-aware. Exact quotients and bank roots are assessment only;
nothing exact enters planning or selection.
"""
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
from clifford_qc.measurement import diagnose_product_calibration
from clifford_qc.measurement._bias_split import MAX_ITERATIONS, TOLERANCE
from clifford_qc.subspace import JointRiskPolicy, acquire_readout_ritz

DECL="docs/restart/hybrid_rescue_declaration.json"
SYSTEMS={}
joint=prior.joint
frozen=prior.frozen


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_hybrid_rescue_validation.py"]]))
    files|={DECL,prior.DECL,prior.prior.DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION}
    files|={c["fcidump"] for c in joint.fixed.previous.declaration()["cases"]}
    files=sorted(f for f in files if not f.startswith("clifford_qc/"))
    if joint.fixed.git("status","--porcelain","--untracked-files=all","--","clifford_qc",*files):
        raise ValueError("execute only committed scientific sources")
    env={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"threads":1}
    if env!=d["environment"] or any(os.environ.get(k)!="1" for k in
            ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError("numerical environment mismatch")
    return {"commit":joint.fixed.git("rev-parse","HEAD"),
            "package_tree":joint.fixed.git("rev-parse","HEAD:clifford_qc"),
            "environment":env,"sha256":{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}


def risk_record(plan):
    if plan is None or plan.split.bias_risk is None:
        return None
    return asdict(plan.split.bias_risk)


def evaluate(task):
    d,previous,ci,ri=task
    cfg=d["campaign"][ci]
    p,meta,vectors,op,sim,gate=SYSTEMS[prior.key(cfg)]
    total=meta["settings"]*cfg["shots_per_setting_equivalent"]
    seed=lambda stream:frozen.seed(d,ci,ri,stream)
    cal,hist=sim.calibrate(p.reference_identity,max(2000,total//20),seed(0),delta=d["calibration_delta"])
    row={"cell":ci,"replica":ri,"system":prior.key(cfg),"budget_per_arm":total,
         "calibration":{**asdict(cal),"identity":cal.identity,"shots":cal.shots,
                        "histogram_identity":joint.header_digest(hist),
                        "product_diagnostic":diagnose_product_calibration(*hist)},"arms":{}}
    for i,arm in enumerate(d["arms"]):
        run=acquire_readout_ritz(p,cal,total,pilot_seed=seed(1),validation_seed=seed(10+2*i),
              endpoint_seed=seed(11+2*i),joint_risk=JointRiskPolicy(.1,3.),solver_options=previous["solver"],
              validation_fraction=arm["validation_fraction"],endpoint_allocation="protected",
              validation_allocation="protected",split=arm["split"],direct=arm.get("direct"),gate_bias=gate,
              delta=d["delta"],denominator_floor=d["denominator_floor"],recenter=True,
              bias_weight=arm["bias_weight"],validation_bias_weight=arm["validation_bias_weight"])
        pp=run.pilot_pencil
        row["arms"][arm["name"]]={"status":run.status,"total_shots":run.total_shots,
            "pilot":{"seed":pp.evaluation.seed,"observation_identity":pp.evaluation.observation_identity,
                     "shots":pp.evaluation.shots,"rank":pp.point.effective_rank if pp.point else 0,
                     "energy":pp.point.ground_energy if pp.point else None,"variance":pp.delta_variance,
                     "full_interval":pp.root_interval,"overlap_lower":pp.overlap_lower,"scope":pp.scope},
            "family_identity":run.family.identity,
            "candidates":[frozen.assess(c,vectors,op) for c in run.family.candidates],
            "unavailable":list(run.family.unavailable),
            "selected":run.selected.label if run.selected else None,
            "selection":asdict(run.selection) if run.selection else None,
            "validation_plan":prior.plan_record(run.validation_plan),"validation":prior.eval_record(run.validation),
            "validation_risk":risk_record(run.validation_plan),
            "endpoint_plan":prior.plan_record(run.endpoint_plan),
            "endpoint":asdict(run.endpoint) if run.endpoint else None,
            "evaluation":prior.eval_record(run.evaluation),"endpoint_risk":risk_record(run.endpoint_plan)}
    # Distinct physical draws: the common calibration and pilot count once.
    observed={a["pilot"]["observation_identity"]:a["pilot"]["shots"] for a in row["arms"].values()}
    observed.update({e["observation_identity"]:e["shots"] for a in row["arms"].values()
                     for e in (a["validation"],a["evaluation"]) if e})
    row["actual_shots"]=sum(observed.values())+cal.shots
    return row


def _arm_values(row,name,root):
    a=row["arms"][name]
    chosen=next((c for c in a["candidates"] if c["label"]==a["selected"]),None)
    e=a["endpoint"]
    out={"selected":a["selected"],"switched":a["selected"] not in (None,"joint"),
         "selection_bias":None if chosen is None else 1000*abs(chosen["exact_fixed_quotient"]-root),
         "best_candidate_bias":min((1000*abs(c["exact_fixed_quotient"]-root) for c in a["candidates"]),default=None),
         "estimate":None if not e or e["estimate"] is None else e["estimate"],"interval":None if not e else e["interval"],
         "target":None if chosen is None else chosen["exact_fixed_quotient"]}
    out["bank_error"]=None if out["estimate"] is None else 1000*(out["estimate"]-root)
    out["measurement_error"]=None if out["estimate"] is None else 1000*(out["estimate"]-out["target"])
    return out


def summarize(rows,systems,d):
    med=prior.median
    out=[]
    for i,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==i]
        root=systems[prior.key(cfg)]["exact_span_root"]
        for arm in d["arms"]:
            v=[_arm_values(r,arm["name"],root) for r in rs]
            pts=[x for x in v if x["estimate"] is not None]
            bounded=[x for x in pts if x["interval"] is not None]
            risks=[r["arms"][arm["name"]]["endpoint_risk"] for r in rs if r["arms"][arm["name"]]["endpoint_risk"]]
            solves=risks+[r["arms"][arm["name"]]["validation_risk"] for r in rs
                          if r["arms"][arm["name"]]["validation_risk"]]
            gaps=[max(g/max(o,1e-300) for g,o in zip(q["dual_gap"],q["optimized_risk"],strict=True))
                  for q in solves]
            val=[r["arms"][arm["name"]]["validation"]["shots"] for r in rs if r["arms"][arm["name"]]["validation"]]
            out.append({"system":prior.key(cfg),"arm":arm["name"],"attempts":len(rs),"points":len(pts),
                "bounded":len(bounded),
                "covered":sum(x["interval"][0]<=x["target"]<=x["interval"][1] for x in bounded),
                "median_bank_abs_mHa":med([abs(x["bank_error"]) for x in pts]),
                "within_1_6_bank":sum(abs(x["bank_error"])<=1.6 for x in pts),
                "median_selection_bias_mHa":med([x["selection_bias"] for x in v if x["selection_bias"] is not None]),
                "selection_failures":sum(x["selection_bias"] is not None and x["selection_bias"]>d["failure_bias_mHa"]
                                         for x in v),
                "p90_bank_abs_mHa":float(np.quantile([abs(x["bank_error"]) for x in pts],.9)) if pts else None,
                "median_measurement_abs_mHa":med([abs(x["measurement_error"]) for x in pts]),
                "median_best_candidate_bias_mHa":med([x["best_candidate_bias"] for x in v if x["best_candidate_bias"] is not None]),
                "switched":sum(x["switched"] for x in v),
                "selected_labels":sorted({x["selected"] for x in v if x["selected"]}),
                "median_validation_shots":med(val) if val else 0,
                "bias_aware_solves":len(solves),
                "capped_solves":sum(q["iterations"]>=MAX_ITERATIONS for q in solves),
                "certified_solves":sum(g<=TOLERANCE for g in gaps),
                "max_relative_gap":max(gaps) if gaps else None,
                "max_iterations_used":max((q["iterations"] for q in solves),default=None),
                "median_endpoint_relative_gap":med([max(g/max(o,1e-12) for g,o in zip(q["dual_gap"],q["optimized_risk"],strict=True))
                                                    for q in risks])})
    return out


def main():
    global DECL
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=1)
    ap.add_argument("--declaration",default=DECL)
    ap.add_argument("--execute",action="store_true")
    args=ap.parse_args(); DECL=args.declaration; d=declaration(); previous=joint.fixed.declaration()
    tasks=[(d,previous,i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])]
    print(f"{len(tasks)} families, {len(tasks)*len(d['arms'])} arm attempts",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for cfg in d["campaign"]:
        print("building",prior.key(cfg),flush=True)
        SYSTEMS[prior.key(cfg)]=prior.build(cfg,previous,d)
    rows=[]
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,tasks,chunksize=1):
            rows.append(row)
            print(f"{len(rows)}/{len(tasks)}",flush=True)
    rows.sort(key=lambda row:(row["cell"],row["replica"]))
    systems={k:v[1] for k,v in SYSTEMS.items()}
    record={"schema":"clifford_qc.hybrid_rescue_results.v1","source":source,"declaration":d,
            "systems":systems,"rows":rows,"summary":summarize(rows,systems,d),
            "actual_shots":sum(r["actual_shots"] for r in rows)}
    joint.framework.write_record(args.output,record)
    print(json.dumps(record["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
