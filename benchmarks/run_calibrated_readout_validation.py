"""Fresh matched-budget test of the complete calibrated Ritz endpoint path."""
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
from benchmarks import run_direction_contrast_validation as prior
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.measurement import depolarizing_gate_bias, diagnose_product_calibration
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import acquire_readout_ritz,JointRiskPolicy
from clifford_qc.subspace.sampled import SampledProjectedProvider

joint=prior.joint; frozen=prior.frozen
DECL="docs/restart/calibrated_readout_validation_declaration.json"
SYSTEMS={}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_calibrated_readout_validation.py"]]))
    files|={DECL,prior.DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION}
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


def key(cfg):
    return f"{cfg['case']}-{cfg['preparation']}-{cfg['noise']}"


def build(cfg,previous,d):
    p,meta,vectors,op=prior.build(cfg,previous,{"virtual_amplitude_scale":d["virtual_amplitude_scale"]})
    n=meta["n"]; noise=d["noise"][cfg["noise"]]
    if cfg["noise"]=="ideal":
        return p,meta,vectors,op,None,{s.key:0. for s in p.plan.settings}
    backend=SectorStatevectorBackend(n,meta["electrons"],0)
    psi=np.zeros(backend.dimension,complex)
    psi[[backend.index_of(b) for b in meta["determinants"]]]=frozen.decode(meta["amplitudes"])
    a=[noise["alpha"][q%len(noise["alpha"])] for q in range(n)]
    b=[noise["beta"][q%len(noise["beta"])] for q in range(n)]
    sim=ProductReadoutSimulator(backend.to_dense(psi),n,a,b,p1=noise["p1"],
                p2=noise["p2"],routing=noise["routing"],correlated=noise["correlated"])
    ref=PreparedSampledReference(n,key(cfg)+"-calibrated-readout-v1",sim.draw,spin_ordering="interleaved")
    p=SampledProjectedProvider(ref,p.bank.hamiltonian,[p.bank.generator(i) for i in range(len(p.bank))],
                  block_size=previous["block_size"],grouping=previous["grouping"])
    for setting in p.plan.settings:
        sim.probabilities(setting)
    meta={**meta,"reference_identity":p.reference_identity,"circuit_identity":p.circuit_identity,
          "settings":len(p.plan.settings),"noise":noise}
    return p,meta,vectors,op,sim,depolarizing_gate_bias(p.plan.settings,noise["p1"],
                                        noise["p2"],routing_multiplier=noise["routing"])


def plan_record(plan):
    if plan is None:
        return None
    return {"identity":plan.identity,"calibration_identity":plan.calibration.identity if plan.calibration else None,
            "circuit_identity":plan.circuit_identity,"counts":list(plan.counts),"prior_seeds":list(plan.prior_seeds),
            "prior_observations":list(plan.prior_observations),"prior_shots":plan.prior_shots,
            "calibration_shots":plan.calibration_shots,"allocation":plan.allocation,
            "split_identity":plan.split.identity,"split_variables":plan.split.variables,
            "split_proxy":plan.split.optimal_proxy,"assigned_proxy":plan.split.assigned_proxy,
            "gate_bias":plan.gate_bias,"confidence_mode":plan.confidence_mode}


def eval_record(ev):
    if ev is None:
        return None
    return {"plan_identity":ev.plan_identity,"observation_identity":ev.observation_identity,"seed":ev.seed,
            "shots":ev.shots,"prior_shots":ev.prior_shots,"calibration_shots":ev.calibration_shots,
            "means":ev.means.tolist(),"shot_covariance":ev.shot_covariance.tolist(),
            "calibration_covariance":ev.calibration_covariance.tolist(),"covariance":ev.covariance.tolist(),
            "intervals":ev.intervals.tolist(),"shot_radii":ev.shot_radii.tolist(),
            "calibration_radii":ev.calibration_radii.tolist(),"gate_radii":ev.gate_radii.tolist(),
            "scope":ev.scope,"confidence_mode":ev.confidence_mode}


def evaluate(task):
    d,previous,cell,ri,header=task
    cfg=d["campaign"][cell]
    p,meta,vectors,op,sim,gate=SYSTEMS[key(cfg)]
    total=meta["settings"]*cfg["shots_per_setting_equivalent"]
    seed=lambda s:frozen.seed(d,cell,ri,s)
    if sim is not None:
        cal,hist=sim.calibrate(p.reference_identity,max(2000,total//20),seed(0),delta=d["calibration_delta"])
        cal_record={**asdict(cal),"identity":cal.identity,"shots":cal.shots,
                    "histogram_identity":joint.header_digest(hist),
                    "product_diagnostic":diagnose_product_calibration(*hist)}
    else:
        cal=None; cal_record=None
    arms={}
    policies=d["arms"]["ideal" if sim is None else "noisy"]
    for i,arm in enumerate(policies):
        use_cal=cal if arm["calibration"] else None
        gate_arg=gate if use_cal or sim is None else None
        stream=1 if use_cal or sim is None else 2
        run=acquire_readout_ritz(p,use_cal,total,pilot_seed=seed(stream),
              validation_seed=seed(10+2*i),endpoint_seed=seed(11+2*i),
              joint_risk=JointRiskPolicy(.1,3.),solver_options=previous["solver"],
              validation_fraction=arm["validation_fraction"],endpoint_allocation=arm["endpoint_allocation"],
              split=arm["split"],direct=arm.get("direct"),gate_bias=gate_arg,
              delta=d["delta"],denominator_floor=d["denominator_floor"],recenter=arm["recenter"])
        pp=run.pilot_pencil
        arms[arm["name"]]={"status":run.status,"total_shots":run.total_shots,
            "pilot":{"seed":pp.evaluation.seed,"observation_identity":pp.evaluation.observation_identity,
                     "shots":pp.evaluation.shots,"rank":pp.point.effective_rank if pp.point else 0,
                     "energy":pp.point.ground_energy if pp.point else None,"variance":pp.delta_variance,
                     "full_interval":pp.root_interval,"overlap_lower":pp.overlap_lower,"scope":pp.scope},
            "family_identity":run.family.identity,
            "candidates":[frozen.assess(c,vectors,op) for c in run.family.candidates],
            "unavailable":list(run.family.unavailable),"selected":run.selected.label if run.selected else None,
            "selection":asdict(run.selection) if run.selection else None,
            "validation_plan":plan_record(run.validation_plan),"validation":eval_record(run.validation),
            "endpoint_plan":plan_record(run.endpoint_plan),"endpoint":asdict(run.endpoint) if run.endpoint else None,
            "evaluation":eval_record(run.evaluation)}
    # Distinct physical draws; matched pilot and common calibration count once.
    observed={a["pilot"]["observation_identity"]:a["pilot"]["shots"] for a in arms.values()}
    observed.update({e["observation_identity"]:e["shots"] for a in arms.values()
                    for e in (a["validation"],a["evaluation"]) if e})
    return {"cell":cell,"replica":ri,"case":key(cfg),"header_sha256":header,"calibration":cal_record,
            "arms":arms,"actual_shots":sum(observed.values())+(cal.shots if cal else 0)}


def median(xs):
    return float(np.median(xs)) if len(xs) else None


def summarize(rows,systems,d):
    out=[]
    for i,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==i]
        ref=systems[key(cfg)]["exact_span_root"]
        policies=d["arms"]["ideal" if cfg["noise"]=="ideal" else "noisy"]
        for arm in policies:
            name=arm["name"]; pts=[]; chosen=[]; covs=[]; vs=[]; split=[]; val=[]; covers=0; bounded=0
            scope_valid=cfg["noise"]=="ideal" or (arm["calibration"] and cfg["noise"]!="correlated")
            for row in rs:
                a=row["arms"][name]
                if a["selected"] is not None:
                    c=next(c for c in a["candidates"] if c["label"]==a["selected"])
                    chosen.append(c)
                else:
                    c=None
                e=a["endpoint"]
                if e and e["estimate"] is not None:
                    pts.append((float(e["estimate"]),c["exact_fixed_quotient"]))
                    if e["interval"] is not None:
                        bounded+=1
                        covers+=int(e["interval"][0]<=c["exact_fixed_quotient"]<=e["interval"][1])
                    variance=e["calibration_variance"]+e["shot_variance"]
                    if variance>0:
                        covs.append(e["calibration_variance"]/variance)
                    vs.append(variance)
                plan=a["endpoint_plan"]
                if plan and plan["assigned_proxy"]>0:
                    split.append(plan["split_proxy"]/plan["assigned_proxy"])
                val.append(a["validation"]["shots"] if a["validation"] else 0)
            err=[1000*abs(x-ref) for x,_ in pts]
            qerr=[1000*abs(x-q) for x,q in pts]
            out.append({"cell":i,"system":key(cfg),"arm":name,"attempts":len(rs),"points":len(pts),
                "bounded":bounded,"ideal_scope_valid":bool(scope_valid),
                "ideal_fixed_quotient_covered":covers if scope_valid else None,
                "median_bank_error_mHa":median(err),"p90_bank_error_mHa":float(np.quantile(err,.9)) if err else None,
                "median_signed_bank_error_mHa":median([1000*(x-ref) for x,_ in pts]),
                "median_fixed_direction_gap_mHa":median([1000*(c["exact_fixed_quotient"]-ref) for c in chosen]),
                "median_fixed_quotient_error_mHa":median(qerr),"within_1_6":sum(x<=1.6 for x in err),
                "median_calibration_variance_fraction":median(covs),"median_delta_variance":median(vs),
                "median_split_proxy_ratio":median(split),"median_validation_shots":median(val),
                "median_total_shots":median([r["arms"][name]["total_shots"] for r in rs]),
                "product_diagnostic_flags":sum(bool(r["calibration"] and not r["calibration"]["product_diagnostic"]["compatible"]) for r in rs)})
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--jobs",type=int,default=1)
    ap.add_argument("--execute",action="store_true")
    args=ap.parse_args()
    d=declaration(); previous=joint.fixed.declaration()
    pairs=[(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])]
    print(f"{len(pairs)} declared families; {5*len(pairs)} arm attempts",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for cfg in d["campaign"]:
        if key(cfg) not in SYSTEMS:
            SYSTEMS[key(cfg)]=build(cfg,previous,d)
    systems={k:x[1] for k,x in SYSTEMS.items()}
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
    record={"schema":"clifford_qc.calibrated_readout_results.v1",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,systems,d)}
    joint.framework.write_record(args.output,record)
    print(json.dumps(record["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
