"""Preregistered anchor-free covariance-aware discarded-direction screen."""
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
from benchmarks import run_frozen_direction_validation as frozen
from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (JointRiskPolicy, freeze_discarded_directions,
    plan_direction_evaluation, plan_direction_validation, plan_validated_direction,
    plan_direction_contrasts, plan_contrast_endpoint, evaluate_directions)
from clifford_qc.subspace.sampled import SampledProjectedProvider
from clifford_qc.subspace.frozen_direction import _distinct_directions, _required_settings

joint=frozen.joint
DECL="docs/restart/direction_contrast_validation_declaration.json"
SYSTEMS={}


def declaration():
    return json.loads((ROOT/DECL).read_text())


def source_identity(d):
    from benchmarks.ci_gates import dependencies
    paths=set(dependencies(ROOT,[["benchmarks/run_direction_contrast_validation.py"]]))
    paths|={DECL,joint.fixed.DECL,joint.fixed.previous.DECLARATION}
    paths|={c["fcidump"] for c in joint.fixed.previous.declaration()["cases"]}
    paths=sorted(p for p in paths if not p.startswith("clifford_qc/"))
    if joint.fixed.git("status","--porcelain","--untracked-files=all","--","clifford_qc",*paths):
        raise ValueError("execute only committed clean scientific sources")
    env={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"threads":1}
    if env!=d["environment"] or any(os.environ.get(k)!="1" for k in
            ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")):
        raise ValueError("declared environment mismatch")
    return {"commit":joint.fixed.git("rev-parse","HEAD"),
            "package_tree":joint.fixed.git("rev-parse","HEAD:clifford_qc"),
            "environment":env,"sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}


def system_key(cfg):
    return f"{cfg['case']}-{cfg['preparation']}"


def build(cfg,previous,d):
    p,meta,vectors,op=joint.build(cfg["case"],previous)
    if cfg["preparation"]=="original":
        return p,meta,vectors,op
    # Deterministic, predeclared under-correlation applied to all virtual pair
    # amplitudes, not optimized against any exact energy or sampled outcome.
    amp=frozen.decode(meta["amplitudes"])
    amp[1:]*=d["virtual_amplitude_scale"]
    amp/=np.linalg.norm(amp)
    sector=SectorStatevectorBackend(meta["n"],meta["electrons"],0)
    psi=np.zeros(sector.dimension,complex)
    psi[[sector.index_of(b) for b in meta["determinants"]]]=amp
    vectors=np.column_stack([psi]+[
        psi*(1-2*((sector.basis >> (meta["n"]-1-int(label[1:]))) & 1).astype(float))
        for label in meta["generators"][1:]])
    simulator=JointShotSimulator(sector.to_dense(psi),meta["n"])
    ref=PreparedSampledReference(meta["n"],meta["name"]+"-under-correlated-v1",
          simulator.draw,spin_ordering="interleaved")
    provider=SampledProjectedProvider(ref,p.bank.hamiltonian,[p.bank.generator(i) for i in range(len(p.bank))],
              block_size=previous["block_size"],grouping=previous["grouping"])
    for setting in provider.plan.settings:
        simulator.probabilities(setting)
    vals=np.linalg.eigvalsh(vectors.conj().T@vectors)
    meta={**meta,"name":meta["name"]+"_under_correlated","amplitudes":frozen.encode(amp),
          "probabilities":(abs(amp)**2).tolist(),"preparation_energy":float(np.vdot(psi,op.matvec(psi)).real),
          "exact_span_root":joint.assess(np.eye(vectors.shape[1]),vectors,op),
          "exact_overlap_eigenvalues":vals.tolist(),"exact_overlap_condition":float(vals[-1]/vals[0]),
          "settings":len(provider.plan.settings),"words":len(provider.session.words),
          "reference_identity":provider.reference_identity,"circuit_identity":provider.circuit_identity}
    return provider,meta,vectors,op


def compact_receipt(plan,evaluation):
    # Preserve counts and identities, omit repeated circuit-key strings; the
    # independent checker reconstructs settings and all physical counts.
    r=frozen.receipt(plan,evaluation)
    del r["setting_keys"]
    r["merged"]=[list(x) for x in plan.merged]
    return r


def direct_shots(provider,family,label,budget):
    """An exact (measurement-free) direction is reported with zero shots.

    plan_direction_evaluation refuses a positive budget for such a direction;
    the validated arms already plan it at zero shots, so the direct arms do too.
    """
    c=next(c for c in family.candidates if c.label==label)
    return budget if _required_settings(provider,(c,)) else 0


def evaluate(task):
    d,previous,cell,ri,digest=task
    cfg=d["campaign"][cell]
    p,meta,vectors,op=SYSTEMS[system_key(cfg)]
    scale=cfg["shots_per_setting_equivalent"]; w=meta["settings"]; total=w*scale
    seed=lambda s:frozen.seed(d,cell,ri,s)
    pilot=p.reference.sample(p.plan.settings,scale//2,seed=seed(0))
    ps=pilot.batch.hardware_shots
    family=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.1,3.),
                   solver_options=previous["solver"],max_discarded=d["max_discarded"])
    kw={"delta":d["delta"],"denominator_floor":d["denominator_floor"],"minimum":d["minimum_shots"]}
    # Pin the declared protocol rather than inheriting library defaults:
    # range allocation everywhere, identical quotients merged for validation,
    # and the heuristic delta score for contrast selection.
    endpoint_kw={**kw,"allocation":"range"}
    screen_kw={**kw,"allocation":"range","merge_identical":True}
    labels={c.label for c in family.candidates}; arms={}
    def finish(plan,stream):
        obs=p.reference.sample(plan.settings,plan.counts,seed=seed(stream))
        return compact_receipt(plan,evaluate_directions(plan,obs))
    def arm(label,end,validation=None,contrast=None):
        status=end["estimates"][0]["status"] if end else (
            "validation_unresolved" if validation else "direction_unavailable")
        return {"status":status,"selected":label,"validation":validation,"endpoint":end,
                "contrast":contrast,"total_shots":ps+sum(x["shots"] for x in (validation,end) if x)}
    for stream,label in enumerate(("raw","joint"),1):
        end=finish(plan_direction_evaluation(p,family,pilot,label,direct_shots(p,family,label,total-ps),
                                             **endpoint_kw),stream) if label in labels else None
        arms[label]=arm(label if end else None,end)
    distinct,_=_distinct_directions(family.candidates)
    for stream,name in ((3,"absolute_ucb"),(5,"contrast_range"),(7,"contrast_paired")):
        if not labels:
            arms[name]=arm(None,None)
            continue
        if len(distinct)==1:
            # Nothing to compare: spend the entire remaining budget on the
            # unique fixed quotient without an unnecessary validation batch.
            label=distinct[0].label
            endpoint=finish(plan_direction_evaluation(p,family,pilot,label,
                                direct_shots(p,family,label,total-ps),**endpoint_kw),stream+1)
            arms[name]=arm(label,endpoint)
            continue
        if name=="absolute_ucb":
            v=plan_direction_validation(p,family,pilot,total//5,**screen_kw)
            obs=p.reference.sample(v.settings,v.counts,seed=seed(stream))
            val,end=plan_validated_direction(p,family,pilot,v,obs,total-ps-obs.batch.hardware_shots,
                                             **endpoint_kw)
            evidence=None
        else:
            c=plan_direction_contrasts(p,family,pilot,total//5,**kw,z=d["z"],selection="delta",
                        allocation="paired" if name=="contrast_paired" else "range")
            v=c.evaluation
            obs=p.reference.sample(v.settings,v.counts,seed=seed(stream))
            evaluated,end=plan_contrast_endpoint(p,family,pilot,c,obs,total-ps-obs.batch.hardware_shots,
                                                 **endpoint_kw)
            val=evaluated.individual
            evidence={"identity":c.identity,"incumbent":c.incumbent,"allocation":c.allocation,
                "reason":evaluated.reason,"comparisons":[asdict(x) for x in evaluated.contrasts]}
        vr=compact_receipt(v,val)
        endpoint=finish(end,stream+1) if end is not None else None
        arms[name]=arm(endpoint["labels"][0] if endpoint else None,endpoint,vr,evidence)
    # Exact assessment enters only after every measured selection and endpoint.
    candidates=[frozen.assess(c,vectors,op) for c in family.candidates]
    actual=ps+sum(x["shots"] for a in arms.values() for x in (a["validation"],a["endpoint"]) if x)
    return {"cell":cell,"replica":ri,"case":system_key(cfg),"header_sha256":digest,
            "family_identity":family.identity,"pilot":{"seed":pilot.seed,"identity":pilot.identity,
            "counts":list(pilot.counts),"shots":ps},"candidates":candidates,
            "unavailable":list(family.unavailable),"arms":arms,"actual_shared_pilot_shots":actual}


def summarize(rows,systems,d):
    out=[]
    for ci,cfg in enumerate(d["campaign"]):
        rs=[r for r in rows if r["cell"]==ci]
        truth=systems[system_key(cfg)]["exact_span_root"]
        for name in d["arms"]:
            chosen=[]; endpoints=[]; comparisons=[]; winners={}; switches=[]
            for r in rs:
                a=r["arms"][name]
                cs={c["label"]:c for c in r["candidates"]}
                if a["contrast"]:
                    b=a["contrast"]["incumbent"]
                    for c in a["contrast"]["comparisons"]:
                        if c["estimate"] is None:
                            continue
                        exact=cs[c["challenger"]]["exact_fixed_quotient"]-cs[b]["exact_fixed_quotient"]
                        comparisons.append((c,exact))
                    # A switch is a contrast decision. An incumbent-unresolved
                    # fallback (smallest individual UCB) is not counted as one.
                    if (a["contrast"]["reason"]=="challenger_selected"
                            and a["selected"] and a["selected"]!=b):
                        switches.append(cs[a["selected"]]["exact_fixed_quotient"]-cs[b]["exact_fixed_quotient"])
                if not a["selected"]:
                    continue
                c=cs[a["selected"]]; chosen.append(c)
                winners[c["label"]]=winners.get(c["label"],0)+1
                if a["status"]=="resolved":
                    e=a["endpoint"]["estimates"][0]; endpoints.append((c,e))
            gaps=[1000*(c["exact_fixed_quotient"]-truth) for c in chosen]
            excluded=[1000*(c["exact_selected_root"]-truth) for c in chosen]
            err=[1000*abs(e["estimate"]-truth) for c,e in endpoints]
            qerr=[1000*abs(e["estimate"]-c["exact_fixed_quotient"]) for c,e in endpoints]
            ratios=[c["paired_variance"]/c["unpaired_variance"] for c,_ in comparisons if c["unpaired_variance"]>0]
            out.append({"cell":ci,"case":systems[system_key(cfg)]["name"],"shots":cfg["shots_per_setting_equivalent"]*systems[system_key(cfg)]["settings"],"arm":name,
                "attempts":len(rs),"resolved":len(endpoints),"chosen":len(chosen),"winners":winners,
                "median_fixed_gap_mHa":frozen.med(gaps),"median_span_gap_mHa":frozen.med(excluded),
                "median_bank_error_mHa":frozen.med(err),"p90_bank_error_mHa":float(np.quantile(err,.9)) if err else None,
                "median_quotient_error_mHa":frozen.med(qerr),"within_1_6":sum(x<=1.6 for x in err),
                "covered":sum(e["interval"][0]<=c["exact_fixed_quotient"]<=e["interval"][1] for c,e in endpoints),
                "median_interval_width_mHa":frozen.med([1000*(e["interval"][1]-e["interval"][0]) for c,e in endpoints]),
                "comparisons_resolved":len(comparisons),"median_paired_to_unpaired_variance":frozen.med(ratios),
                "contrast_covered":sum(c["interval"][0]<=x<=c["interval"][1] for c,x in comparisons),
                "bounded_improvement":sum(c["interval"][1]<0 for c,_ in comparisons),
                "switches":len(switches),"beneficial_switches":sum(x<-1e-9 for x in switches),
                "median_switch_gain_mHa":frozen.med([-1000*x for x in switches]),
                "median_total_shots":frozen.med([r["arms"][name]["total_shots"] for r in rs])})
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    d=declaration(); previous=joint.fixed.declaration()
    pairs=[(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])]
    print(f"{len(pairs)} families / {len(pairs)*len(d['arms'])} arm attempts",flush=True)
    if not args.execute:
        return
    source=source_identity(d)
    for cfg in d["campaign"]:
        key=system_key(cfg)
        if key not in SYSTEMS:
            SYSTEMS[key]=build(cfg,previous,d)
    systems={k:x[1] for k,x in SYSTEMS.items()}
    header={"source":source,"declaration":d,"systems":systems}
    digest=joint.prepare_checkpoint(args.directory,header)
    rows=[]; pending=[]
    def path(ci,ri):
        return args.directory/f"{ci}-{ri:03d}.json.gz"
    for cell,ri in pairs:
        if path(cell,ri).exists():
            row=joint.framework.load_record(path(cell,ri))
            if (row["cell"],row["replica"],row["header_sha256"])!=(cell,ri,digest):
                raise ValueError("incompatible checkpoint")
            rows.append(row)
        else:
            pending.append((d,previous,cell,ri,digest))
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for row in pool.imap_unordered(evaluate,pending,chunksize=1):
            joint.framework.write_record(path(row["cell"],row["replica"]),row)
            rows.append(row)
            if len(rows)%8==0:
                print(f"{len(rows)}/{len(pairs)} complete",flush=True)
    rows.sort(key=lambda r:(r["cell"],r["replica"]))
    result={"schema":"clifford_qc.direction_contrast_validation_results.v1",**header,
            "header_sha256":digest,"rows":rows,"summary":summarize(rows,systems,d)}
    joint.framework.write_record(args.output,result)
    print(json.dumps(result["summary"],indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
