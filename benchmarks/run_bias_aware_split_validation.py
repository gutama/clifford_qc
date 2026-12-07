"""Fresh paired frozen-direction endpoint comparison; population noise diagnostic."""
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
from benchmarks.noisy_readout_product import gate_noisy_probabilities
from clifford_qc.measurement import plan_readout_measurement, diagnose_product_calibration
from clifford_qc.subspace import JointRiskPolicy
from clifford_qc.subspace.readout_ritz import freeze_calibrated_directions, evaluate_readout_endpoint

DECL="docs/restart/bias_aware_split_declaration.json"
SYSTEMS={}
joint=prior.joint
frozen=prior.frozen


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_bias_aware_split_validation.py"]]))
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


def build(cfg,previous,d):
    p,meta,vectors,op,sim,gate=prior.build(cfg,previous,d)
    population={}
    for setting in p.plan.settings:
        ideal=sim.tables[setting.clifford.identity]
        noisy=gate_noisy_probabilities(ideal,sim.n,tuple(setting.clifford.gates),sim.p1,sim.p2,sim.routing)
        bits=np.arange(1<<sim.n)
        means={}
        for word,(sign,positions) in setting.readouts.items():
            parity=np.zeros(len(bits),int)
            for pos in positions:
                parity^=(bits>>(sim.n-1-pos))&1
            score=sign*(1-2*parity)
            means[word]=(float(score@ideal),float(score@noisy))
        population[setting.key]=means
    return p,meta,vectors,op,sim,gate,population


def population_values(plan,population):
    values=np.array([[f.constant for f in plan.targets]]*2)
    for setting,codes,x in zip(plan.settings,plan.split.codes,plan.split.weights,strict=True):
        a=np.array([population[setting.key][w] for w in codes]).reshape(-1,2)
        values+=a.T@x
    return values


def evaluate(task):
    d,previous,ci,ri=task
    cfg=d["campaign"][ci]
    p,meta,vectors,op,sim,gate,pop=SYSTEMS[prior.key(cfg)]
    total=meta["settings"]*cfg["shots_per_setting_equivalent"]
    seed=lambda stream:frozen.seed(d,ci,ri,stream)
    cal,hist=sim.calibrate(p.reference_identity,max(2000,total//20),seed(0),delta=d["calibration_delta"])
    pilot=p.reference.sample(p.plan.settings,(total-cal.shots)//(2*len(p.plan.settings)),seed=seed(1))
    family,_,moments=freeze_calibrated_directions(p,pilot,cal,joint_risk=JointRiskPolicy(.1,3.),
                  solver_options=previous["solver"],gate_bias=gate,delta=d["delta"])
    direction=next((c for label in ("joint","raw") for c in family.candidates if c.label==label),None)
    r={"cell":ci,"replica":ri,"system":prior.key(cfg),"budget_per_arm":total,
       "calibration_shots":cal.shots,"calibration_identity":cal.identity,"calibration_seed":cal.seed,
       "product_diagnostic":diagnose_product_calibration(*hist),"pilot_shots":moments.shots,
       "pilot_seed":moments.seed,"pilot_identity":moments.observation_identity,
       "direction":None,"arms":{},"actual_shots":cal.shots+moments.shots}
    if direction is None:
        r["arms"]={a["name"]:{"status":"direction_unavailable"} for a in d["arms"]}
        return r
    r["direction"]=frozen.assess(direction,vectors,op)
    targets=(direction.residual,direction.denominator)
    budget=total-cal.shots-moments.shots
    for i,a in enumerate(d["arms"]):
        plan=plan_readout_measurement(moments,targets,0 if all(f.is_deterministic for f in targets) else budget,
                 split=a["split"],bias_weight=a["bias_weight"],gate_bias=gate,delta=d["delta"],
                 target_weights=(1.,.1),allocation="protected")
        obs=p.reference.sample(plan.settings,plan.counts,seed=seed(10+i))
        end,ev=evaluate_readout_endpoint(plan,obs,direction,denominator_floor=d["denominator_floor"])
        pop_values=population_values(plan,pop)  # assessment only, never used to plan or select
        err=pop_values[1]-pop_values[0]
        if np.any(abs(err)>ev.gate_radii+1e-9):
            raise AssertionError("simulated gate population discrepancy exceeds declared envelope")
        exact=direction.shift+pop_values[0,0]/pop_values[0,1]
        if not np.isclose(exact,r["direction"]["exact_fixed_quotient"],rtol=1e-8,atol=1e-8):
            raise AssertionError("exact frozen target mismatch")
        noisy=direction.shift+pop_values[1,0]/pop_values[1,1] if pop_values[1,1]>0 else None
        r["arms"][a["name"]]={"status":end.status,"plan":prior.plan_record(plan),
            "risk":None if plan.split.bias_risk is None else asdict(plan.split.bias_risk),
            "evaluation":prior.eval_record(ev),"endpoint":asdict(end),
            "population_values":pop_values.tolist(),"gate_only_quotient":noisy,
            "gate_only_bias":None if noisy is None else float(noisy-exact)}
        r["actual_shots"]+=ev.shots
    return r


def summarize(rows,d):
    result=[]
    med=prior.median
    for i,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==i]
        for a in d["arms"]:
            es=[(r,r["arms"][a["name"]]) for r in rs if r["direction"] is not None]
            errors=[1000*(e["endpoint"]["estimate"]-r["direction"]["exact_fixed_quotient"])
                    for r,e in es if e["endpoint"]["estimate"] is not None]
            bank=[1000*(e["endpoint"]["estimate"]-SYSTEMS[prior.key(cfg)][1]["exact_span_root"])
                  for r,e in es if e["endpoint"]["estimate"] is not None]
            bounded=[(r,e) for r,e in es if e["endpoint"]["interval"] is not None]
            risks=[e["risk"] for _,e in es if e["risk"] is not None]
            result.append({"system":prior.key(cfg),"arm":a["name"],"attempts":len(rs),"points":len(errors),
                "bounded":len(bounded),"covered":sum(e["endpoint"]["interval"][0]<=r["direction"]["exact_fixed_quotient"]<=e["endpoint"]["interval"][1] for r,e in bounded),
                "median_fixed_abs_mHa":med(abs(np.array(errors))),"median_fixed_signed_mHa":med(errors),
                "p90_fixed_abs_mHa":float(np.quantile(abs(np.array(errors)),.9)) if errors else None,
                "median_bank_abs_mHa":med(abs(np.array(bank))),"within_1_6_fixed":sum(abs(x)<=1.6 for x in errors),
                "median_gate_only_abs_mHa":med([1000*abs(e["gate_only_bias"]) for _,e in es if e["gate_only_bias"] is not None]),
                "median_residual_gate_radius_mHa":med([1000*e["evaluation"]["gate_radii"][0] for _,e in es]),
                "median_risk_ratio_vs_variance":med([v["optimized_risk"][0]/v["variance_only_risk"][0] for v in risks if v["variance_only_risk"][0]>0]),
                "median_relative_dual_gap":med([max(g/max(o,1e-12) for g,o in zip(v["dual_gap"],v["optimized_risk"],strict=True)) for v in risks]),
                "capped_solves":sum(v["iterations"]==400 for v in risks)})
    return result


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
        SYSTEMS[prior.key(cfg)]=build(cfg,previous,d)
    rows=[]
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,tasks,chunksize=1):
            rows.append(row)
            if len(rows)%4==0:
                print(f"{len(rows)}/{len(tasks)}",flush=True)
    rows.sort(key=lambda row:(row["cell"],row["replica"]))
    record={"schema":"clifford_qc.bias_aware_split_results.v1","source":source,"declaration":d,
            "systems":{k:v[1] for k,v in SYSTEMS.items()},"rows":rows,"summary":summarize(rows,d),
            "actual_shots":sum(r["actual_shots"] for r in rows)}
    joint.framework.write_record(args.output,record)
    print(json.dumps(record["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
