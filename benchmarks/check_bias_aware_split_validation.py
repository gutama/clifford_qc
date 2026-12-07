"""Structural audit of the fresh fixed-direction bias-aware split screen."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_bias_aware_split_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal,verify_source
from benchmarks.check_calibrated_readout_validation import candidate_bank
from clifford_qc.measurement.calibrated_readout import functional_identity
from clifford_qc.reference_states import _digest
from clifford_qc.sampled_reference import settings_identity

SOURCES={"docs/restart/bias_aware_split_declaration.json":"a5fdad278547d4644e9692ef32d22e65c1c6d8c5",
         "docs/restart/bias_aware_split_refined_declaration.json":"ead923001e104022d78525fad5ca5559876ee8b5"}
RESULT=ROOT/"docs/restart/bias_aware_split_results.json.gz"
REFINED=ROOT/"docs/restart/bias_aware_split_refined_results.json.gz"


def check(path=RESULT, declaration_path=None):
    data=path.read_bytes()
    result=json.loads(gzip.decompress(data))
    campaign.DECL=declaration_path or (list(SOURCES)[1] if "refined" in path.name else list(SOURCES)[0])
    d=campaign.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["schema"]=="clifford_qc.bias_aware_split_results.v1"
    assert result["declaration"]==d and result["source"]["commit"]==SOURCES[campaign.DECL]
    assert result["source"]["environment"]==d["environment"]
    verify_source(result["source"])
    assert result["source"]["sha256"][campaign.DECL]==hashlib.sha256((ROOT/campaign.DECL).read_bytes()).hexdigest()
    campaign.SYSTEMS.clear()
    for cfg in d["campaign"]:
        k=campaign.prior.key(cfg)
        p,meta,vectors,op,sim,gate=campaign.prior.build(cfg,previous,d)
        assert numeric_equal(meta,result["systems"][k])
        campaign.SYSTEMS[k]=(p,meta,vectors,op,sim,gate)
    assert set(campaign.SYSTEMS)==set(result["systems"])
    expected={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])}
    seen=set(); actual=0; covered=0; bounded=0
    for row in result["rows"]:
        i,j=row["cell"],row["replica"]
        assert (i,j) in expected and (i,j) not in seen
        seen.add((i,j)); cfg=d["campaign"][i]; k=campaign.prior.key(cfg)
        p,meta,vectors,op,_,gate=campaign.SYSTEMS[k]
        budget=meta["settings"]*cfg["shots_per_setting_equivalent"]
        seed=lambda s:campaign.frozen.seed(d,i,j,s)
        assert row["system"]==k and row["budget_per_arm"]==budget
        assert row["calibration_shots"]==2*max(2000,budget//20)
        assert row["pilot_shots"]==len(p.plan.settings)*((budget-row["calibration_shots"])//(2*len(p.plan.settings)))
        assert row["calibration_seed"]==seed(0) and row["pilot_seed"]==seed(1)
        spent=row["calibration_shots"]+row["pilot_shots"]
        assert set(row["arms"])=={a["name"] for a in d["arms"]}
        if row["direction"] is None:
            assert all(a=={"status":"direction_unavailable"} for a in row["arms"].values())
            assert row["actual_shots"]==spent
            actual+=spent
            continue
        direction=next(iter(candidate_bank([row["direction"]],p,meta,vectors,op).values()))
        target=row["direction"]["exact_fixed_quotient"]
        targets=(direction.residual,direction.denominator)
        needed=set().union(*(set(f.coefficients) for f in targets))
        ids={row["pilot_identity"]}
        for n,a in enumerate(d["arms"]):
            arm=row["arms"][a["name"]]; plan=arm["plan"]; ev=arm["evaluation"]; e=arm["endpoint"]
            settings=tuple(s for s in p.plan.settings if needed.intersection(s.readouts if a["split"] else s.assigned_word_codes))
            counts=plan["counts"]
            assert all(type(x) is int and x>=2 for x in counts) and len(counts)==len(settings)
            assert sum(counts)==ev["shots"]==(budget-spent if settings else 0)
            assert plan["circuit_identity"]==settings_identity(settings)
            assert plan["gate_bias"]==[gate[s.key] for s in settings]
            assert plan["prior_seeds"]==[seed(1)] and plan["prior_observations"]==[row["pilot_identity"]]
            assert plan["prior_shots"]==ev["prior_shots"]==row["pilot_shots"]
            assert plan["calibration_shots"]==ev["calibration_shots"]==row["calibration_shots"]
            assert plan["calibration_identity"]==row["calibration_identity"]
            assert ev["seed"]==seed(10+n) and ev["observation_identity"] not in ids
            ids.add(ev["observation_identity"])
            assert plan["identity"]==ev["plan_identity"]==_digest(["readout_plan.v1",p.reference_identity,
                plan["calibration_identity"],functional_identity(targets),plan["circuit_identity"],counts,
                plan["split_identity"],plan["prior_seeds"],plan["prior_observations"],plan["prior_shots"],
                d["delta"],plan["gate_bias"],"protected","fixed"])
            assert plan["allocation"]=="protected" and ev["confidence_mode"]=="fixed"
            assert ev["scope"]=="ideal_word_targets_given_declared_gate_bounds"
            assert plan["split_variables"]==(sum(len(needed.intersection(s.readouts)) for s in settings)-len(needed) if a["split"] else 0)
            assert plan["split_proxy"]>=0 and plan["assigned_proxy"]>=0
            if not a["bias_weight"]:
                assert arm["risk"] is None and plan["split_proxy"]<=plan["assigned_proxy"]+1e-9
            else:
                r=arm["risk"]; opt=np.asarray(r["optimized_risk"])
                assert r["weight"]==a["bias_weight"] and 0<=r["iterations"]<=400
                assert np.all(opt<=np.asarray(r["assigned_risk"])+1e-9)
                assert np.all(opt<=np.asarray(r["variance_only_risk"])+1e-9)
                assert np.all(np.asarray(r["dual_gap"])>=0) and np.all(np.asarray(r["dual_gap"])<=opt+1e-9)
                assert np.allclose(r["optimized_gate_radius"],ev["gate_radii"])
                assert np.isclose(sum(opt),plan["split_proxy"]+r["weight"]*sum(x*x for x in r["optimized_gate_radius"]))
                assert np.isclose(sum(r["assigned_risk"]),plan["assigned_proxy"]+r["weight"]*sum(x*x for x in r["assigned_gate_radius"]))
            cov=np.array(ev["covariance"]); sc=np.array(ev["shot_covariance"]); cc=np.array(ev["calibration_covariance"])
            assert np.allclose(cov,sc+cc) and all(np.linalg.eigvalsh(m).min()>=-1e-9 for m in (cov,sc,cc))
            means=np.array(ev["means"]); rad=sum(np.array(ev[k]) for k in ("gate_radii","calibration_radii","shot_radii"))
            assert np.allclose(ev["intervals"],np.column_stack((means-rad,means+rad)))
            pop=np.asarray(arm["population_values"]); assert np.all(abs(pop[1]-pop[0])<=np.asarray(ev["gate_radii"])+1e-9)
            assert abs(direction.shift+pop[0,0]/pop[0,1]-target)<1e-8
            if pop[1,1]>0:
                assert abs(arm["gate_only_quotient"]-(direction.shift+pop[1,0]/pop[1,1]))<1e-8
                assert np.isclose(arm["gate_only_bias"],arm["gate_only_quotient"]-target,atol=1e-8)
            assert arm["status"]==e["status"] and e["direction_identity"]==direction.identity
            if e["estimate"] is not None:
                assert np.isclose(e["estimate"],direction.shift+means[0]/means[1])
            if e["interval"] is not None:
                ri,si=ev["intervals"]; assert si[0]>d["denominator_floor"]
                corners=[direction.shift+x/y for x in ri for y in si]
                assert np.allclose(e["interval"],[min(corners),max(corners)])
                bounded+=1; covered+=int(e["interval"][0]<=target<=e["interval"][1])
        actual_row=spent+sum(a["evaluation"]["shots"] for a in row["arms"].values())
        if cfg["noise"]=="assignment" and campaign.DECL==list(SOURCES)[1]:
            v=row["arms"]["variance"]["plan"]; r=row["arms"]["robust"]["plan"]
            assert v["counts"]==r["counts"] and np.isclose(v["split_proxy"],r["split_proxy"])
        assert row["actual_shots"]==actual_row
        actual+=actual_row
    assert seen==expected and actual==result["actual_shots"]
    assert numeric_equal(result["summary"],campaign.summarize(result["rows"],d))
    return {"families":len(seen),"arms":len(seen)*len(d["arms"]),"actual_shots":actual,"bounded":bounded,"covered":covered}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path)
    parser.add_argument("--declaration",choices=list(SOURCES))
    args=parser.parse_args()
    if args.record:
        print(json.dumps(check(args.record,args.declaration),sort_keys=True))
    else:
        print(json.dumps({"initial":check(RESULT),"refined":check(REFINED)},sort_keys=True))
