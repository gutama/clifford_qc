"""Matched pilot / independent endpoint / validated portfolio experiment."""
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
from benchmarks import run_joint_span_validation as joint
from clifford_qc.subspace import (JointRiskPolicy, freeze_ritz_directions, plan_direction_evaluation,
                                  plan_direction_validation, plan_validated_direction, evaluate_directions)

DECL="docs/restart/frozen_direction_validation_declaration.json"
SYSTEMS={}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    files=set(dependencies(ROOT,[["benchmarks/run_frozen_direction_validation.py"]]))
    files|={DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION,joint.PREVIOUS_INDEX}
    files|={c["fcidump"] for c in joint.fixed.previous.declaration()["cases"]}
    files=sorted(p for p in files if not p.startswith("clifford_qc/"))
    if joint.fixed.git("status","--porcelain","--untracked-files=all","--","clifford_qc",*files):
        raise ValueError("execute only committed clean scientific sources")
    env={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"threads":1}
    if env!=d["environment"] or any(os.environ.get(name)!="1" for name in
           ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError(f"environment mismatch: {env}")
    return {"commit":joint.fixed.git("rev-parse","HEAD"),"package_tree":joint.fixed.git("rev-parse","HEAD:clifford_qc"),
            "environment":env,"sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}}


def seed(d,cell,replica,stream):
    return int(np.random.SeedSequence([d["seed_root"],cell,replica,stream]).generate_state(1,np.uint64)[0])


def encode(a):
    return np.stack((a.real,a.imag),axis=-1).tolist()


def decode(a):
    a=np.asarray(a)
    return a[...,0]+1j*a[...,1]


def receipt(plan,evaluation):
    return {"plan_identity":plan.identity,"stage":plan.stage,
            "labels":[c.label for c in plan.candidates],"direction_ids":[c.identity for c in plan.candidates],
            "counts":list(plan.counts),"circuit_identity":plan.circuit_identity,
            "setting_keys":[s.key for s in plan.settings],"excluded_seeds":list(plan.excluded_seeds),
            "prior_observations":list(plan.prior_observations),"selection_identity":plan.selection_identity,
            "delta":plan.delta,"denominator_floor":plan.denominator_floor,
            "seed":evaluation.seed,"observation_identity":evaluation.observation_identity,
            "shots":evaluation.shots,"prior_shots":evaluation.prior_shots,
            "estimates":[asdict(e) for e in evaluation.estimates]}


def assess(candidate,vectors,operator):
    span=joint.assess(candidate.frame,vectors,operator)
    fixed=joint.assess(candidate.coefficients[:,None],vectors,operator)
    return {"label":candidate.label,"identity":candidate.identity,
            "coefficients":encode(candidate.coefficients),"frame":encode(candidate.frame),
            "rank":candidate.frame.shape[1],"pilot_estimate":candidate.shift,
            "exact_selected_root":span,"exact_fixed_quotient":fixed}


def evaluate(task):
    d,previous,cell,ri,digest=task
    cfg=d["campaign"][cell]; ci=cfg["case"]
    p,meta,vectors,operator=SYSTEMS[ci]
    w=meta["settings"]; scale=cfg["shots_per_setting_equivalent"]
    total=w*scale; pilot_per_setting=scale//2
    pilot=p.reference.sample(p.plan.settings,pilot_per_setting,seed=seed(d,cell,ri,0))
    family=freeze_ritz_directions(p,pilot,joint_risk=JointRiskPolicy(.1,3.),
                                anchor_index=0,solver_options=previous["solver"])
    kwargs={"delta":d["delta"],"denominator_floor":d["denominator_floor"],"minimum":d["minimum_shots"]}
    # Pin the declared protocol: pilot-variance ("ratio") endpoints and a
    # uniform validation over every available label. Later library defaults
    # (range allocation, merged identical directions) must not change it.
    endpoint={**kwargs,"allocation":"ratio"}
    screen={**kwargs,"allocation":"uniform","merge_identical":False}
    labels={c.label for c in family.candidates}
    arms={}
    # All measured choices and endpoints are completed before exact
    # assessment, which never enters direction selection.
    def finish(plan,stream):
        obs=p.reference.sample(plan.settings,plan.counts,seed=seed(d,cell,ri,stream))
        return receipt(plan,evaluate_directions(plan,obs))
    for stream,label in enumerate(("raw","joint","anchor"),1):
        if label not in labels:
            arms[label]={"status":"direction_unavailable","selected":None,"validation":None,
                         "endpoint":None,"total_shots":family.pilot_shots}
            continue
        plan=plan_direction_evaluation(p,family,pilot,(label,),total-family.pilot_shots,**endpoint)
        end=finish(plan,stream)
        arms[label]={"status":end["estimates"][0]["status"],"selected":label,"validation":None,
                     "endpoint":end,"total_shots":end["prior_shots"]+end["shots"]}
    if not labels:
        arms["portfolio"]={"status":"direction_unavailable","selected":None,"validation":None,
                            "endpoint":None,"total_shots":family.pilot_shots}
    else:
        valplan=plan_direction_validation(p,family,pilot,total//5,**screen)
        valobs=p.reference.sample(valplan.settings,valplan.counts,seed=seed(d,cell,ri,4))
        val,final=plan_validated_direction(p,family,pilot,valplan,valobs,
                     total-family.pilot_shots-valobs.batch.hardware_shots,**endpoint)
        vr=receipt(valplan,val)
        if final is None:
            arms["portfolio"]={"status":"validation_unresolved","selected":None,"validation":vr,
                               "endpoint":None,"total_shots":val.total_shots}
        else:
            end=finish(final,5)
            arms["portfolio"]={"status":end["estimates"][0]["status"],"selected":end["labels"][0],
                               "validation":vr,"endpoint":end,"total_shots":end["prior_shots"]+end["shots"]}
    candidates=[assess(c,vectors,operator) for c in family.candidates]
    actual=family.pilot_shots+sum(r["shots"] for arm in arms.values()
                                 for r in (arm["validation"],arm["endpoint"]) if r is not None)
    return {"cell":cell,"replica":ri,"header_sha256":digest,"case":ci,"family_identity":family.identity,
            "pilot":{"seed":pilot.seed,"identity":pilot.identity,"counts":list(pilot.counts),
                     "shots":family.pilot_shots},"candidates":candidates,
            "unavailable":list(family.unavailable),"arms":arms,"actual_shared_pilot_shots":actual}


def med(values):
    return float(np.median(values)) if values else None


def summarize(rows,systems,d):
    results=[]
    for ci,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==ci]
        if not rs:
            continue
        truth=systems[str(cfg["case"])]["exact_span_root"]
        for name in d["arms"]:
            selected=[]; resolved=[]; winners={}; coverage=0; accurate=0; widths=[]
            for row in rs:
                arm=row["arms"][name]; label=arm["selected"]
                if label is None:
                    continue
                c=next(c for c in row["candidates"] if c["label"]==label)
                selected.append(c)
                winners[label]=winners.get(label,0)+1
                if arm["status"]!="resolved":
                    continue
                e=arm["endpoint"]["estimates"][0]; x=e["estimate"]; lo,hi=e["interval"]
                resolved.append((c,x))
                coverage+=int(lo<=c["exact_fixed_quotient"]<=hi)
                accurate+=int(abs(x-truth)<=.0016)
                widths.append(1000*(hi-lo))
            signed=[1000*(x-c["exact_fixed_quotient"]) for c,x in resolved]
            pilot_signed=[1000*(c["pilot_estimate"]-c["exact_fixed_quotient"]) for c,_ in resolved]
            full_errors=[1000*abs(x-truth) for _,x in resolved]
            results.append({"cell":ci,"case":systems[str(cfg["case"])]["name"],"arm":name,
                "shots_per_setting_equivalent":cfg["shots_per_setting_equivalent"],"attempts":len(rs),
                "chosen":len(selected),"resolved":len(resolved),"winners":winners,
                "mean_paired_pilot_signed_error_mHa":float(np.mean(pilot_signed)) if resolved else None,
                "mean_endpoint_signed_error_mHa":float(np.mean(signed)) if resolved else None,
                "median_paired_pilot_abs_error_mHa":med([abs(x) for x in pilot_signed]),
                "median_endpoint_abs_error_mHa":med([abs(x) for x in signed]),
                "median_excluded_span_gap_mHa":med([1000*(c["exact_selected_root"]-truth) for c in selected]),
                "median_within_span_gap_mHa":med([1000*(c["exact_fixed_quotient"]-c["exact_selected_root"]) for c in selected]),
                "median_fixed_gap_mHa":med([1000*(c["exact_fixed_quotient"]-truth) for c in selected]),
                "median_full_discrepancy_mHa":med(full_errors),
                "p90_full_discrepancy_mHa":float(np.quantile(full_errors,.9)) if full_errors else None,
                "covered_resolved":coverage,"within_1_6_all_attempts":accurate,
                "median_interval_width_mHa":med(widths),
                "median_total_shots":med([r["arms"][name]["total_shots"] for r in rs])})
    return results


def paired_summary(rows,systems,d):
    """The declared paired comparison: only families where every arm resolved.

    ``summarize`` reports each arm over its own resolved endpoints, so arms
    are compared on different subsets. Here every arm is measured on the same
    jointly resolved pilot families. Attempts outside that set are counted,
    not hidden; the all-attempt 1.6 mHa fractions stay in ``summarize``.
    """
    results=[]
    for ci,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==ci]
        if not rs:
            continue
        truth=systems[str(cfg["case"])]["exact_span_root"]
        common=[r for r in rs if all(r["arms"][name]["status"]=="resolved" for name in d["arms"])]
        arms={}
        for name in d["arms"]:
            quotient=[]; bank=[]; accurate=0
            for row in common:
                arm=row["arms"][name]
                c=next(c for c in row["candidates"] if c["label"]==arm["selected"])
                x=arm["endpoint"]["estimates"][0]["estimate"]
                quotient.append(1000*abs(x-c["exact_fixed_quotient"]))
                bank.append(1000*abs(x-truth))
                accurate+=int(abs(x-truth)<=.0016)
            arms[name]={"median_endpoint_abs_error_mHa":med(quotient),
                        "median_full_discrepancy_mHa":med(bank),"within_1_6":accurate}
        results.append({"cell":ci,"case":systems[str(cfg["case"])]["name"],
                        "shots_per_setting_equivalent":cfg["shots_per_setting_equivalent"],
                        "attempts":len(rs),"jointly_resolved":len(common),"arms":arms})
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    d=declaration(); previous=joint.fixed.declaration()
    pairs=[(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])]
    print(f"{len(pairs)} declared pilot families; {len(pairs)*len(d['arms'])} arm attempts",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for ci in sorted({c["case"] for c in d["campaign"]}):
        SYSTEMS[ci]=joint.build(ci,previous)
    systems={str(ci):v[1] for ci,v in SYSTEMS.items()}
    header={"source":source,"declaration":d,"systems":systems}
    digest=joint.prepare_checkpoint(args.directory,header)
    rows=[]; pending=[]
    def name(cell,ri):
        return args.directory/f"{cell}-{ri:03d}.json.gz"
    for cell,ri in pairs:
        path=name(cell,ri)
        if path.exists():
            row=joint.framework.load_record(path)
            if (row["cell"],row["replica"],row["header_sha256"])!=(cell,ri,digest):
                raise ValueError("incompatible checkpoint row")
            rows.append(row)
        else:
            pending.append((d,previous,cell,ri,digest))
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,pending,chunksize=1):
            joint.framework.write_record(name(row["cell"],row["replica"]),row)
            rows.append(row)
            if len(rows)%8==0:
                print(f"{len(rows)}/{len(pairs)} complete",flush=True)
    rows.sort(key=lambda r:(r["cell"],r["replica"]))
    result={"schema":"clifford_qc.frozen_direction_validation_results.v1",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,systems,d),
            "paired_summary":paired_summary(rows,systems,d)}
    joint.framework.write_record(args.output,result)
    print(json.dumps(result["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
