"""Audit of the hybrid splitting screen with direction rescue.

Rebuilds both natural banks, re-derives every frozen candidate's exact
quotient, replays each arm's selection rule from the recorded validation
estimates, checks plan identities, seeds, shot ledgers, covariance and
interval algebra, matched directions, robust-risk algebra, dominance and
the certified solver diagnostics per stage weight, endpoint statuses and
coverage,
and recomputes every summary. It does not resample histograms; replay the
source commit for that.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_hybrid_rescue_validation as campaign
from benchmarks.check_calibrated_readout_validation import candidate_bank,scale,verify_eval
from benchmarks.check_finite_shot_validation import numeric_equal,verify_source
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration
from clifford_qc.reference_states import _digest
from clifford_qc.subspace.frozen_direction import _distinct_directions
from clifford_qc.subspace.readout_ritz import _select

SOURCE="394757641cfe93f4b5299f01d3153538032bf81d"
RESULT=ROOT/"docs/restart/hybrid_rescue_results.json.gz"
CAP=4000


def check_risk(plan,risk,ev,policy):
    if not policy["bias_weight"]:
        assert risk is None
        return
    assert policy["split"] and risk is not None and risk["weight"]==policy["bias_weight"]
    assert type(risk["iterations"]) is int and 0<=risk["iterations"]<=CAP
    weight=risk["weight"]
    radii=np.asarray(ev["gate_radii"],float)
    assert radii.ndim==1 and len(radii)>0 and np.all(np.isfinite(radii)) and np.all(radii>=0)
    def vector(key):
        x=np.asarray(risk[key],float)
        assert x.shape==radii.shape and np.all(np.isfinite(x)) and np.all(x>=0), key
        return x
    objectives={name:vector(name+"_risk") for name in ("optimized","assigned","variance_only")}
    bounds={name:vector(name+"_gate_radius") for name in objectives}
    opt=objectives["optimized"]; gap=vector("dual_gap")
    assert np.all(opt<=objectives["assigned"]+1e-9)
    assert np.all(opt<=objectives["variance_only"]+1e-9)
    assert np.all(gap<=opt+1e-9)
    assert np.allclose(bounds["optimized"],radii,rtol=1e-9,atol=1e-10)
    # Every target's covariance contribution is nonnegative. Check the
    # complete objective against the *unmodified* plan proxy for both the
    # selected and assigned splits, including the squared gate penalty.
    for name,value in objectives.items():
        penalty=weight*bounds[name]**2
        assert np.all(value>=penalty-1e-9*np.maximum(1.,penalty)), name
    for name,proxy in (("optimized","split_proxy"),("assigned","assigned_proxy")):
        assert math.isfinite(plan[proxy]) and plan[proxy]>=0
        expected=plan[proxy]+weight*float(bounds[name]@bounds[name])
        assert math.isclose(float(objectives[name].sum()),expected,rel_tol=1e-9,abs_tol=1e-10), proxy


def stage(plan,ev,policy,risk,weight,**kw):
    # Robust splits may raise the covariance proxy above assigned while
    # lowering the robust risk. Skip only covariance dominance, retaining
    # all other checks and reconciling the original proxies with the risk.
    policy={**policy,"bias_weight":weight}
    evaluated=verify_eval(plan,ev,policy=policy,
                          check_covariance_dominance=not bool(weight),**kw)
    check_risk(plan,risk,ev,policy)
    if weight:
        # Assigned readers have a known gate envelope even without replaying
        # the pilot histogram. It is an independent check of the baseline.
        targets=kw["targets"]; gate=kw["gate"]
        assigned=np.zeros(len(targets))
        for s in kw["provider"].plan.settings:
            for w in s.assigned_word_codes:
                assigned+=gate[s.key]*np.abs([f.coefficients.get(w,0.) for f in targets])
        assert np.allclose(assigned,risk["assigned_gate_radius"],rtol=1e-9,atol=1e-10)
    return evaluated


def check_matched_candidates(reference,current,reference_unavailable,current_unavailable):
    """Same pilot-frozen candidates up to phase and frame basis rotation.

    Coefficients must agree *in norm* as well as direction: a rescaling of
    the pilot-normalized functionals can change the validation allocation.
    Individual family byte identities need not agree across readout modes.
    """
    assert tuple(reference)==tuple(current) and reference_unavailable==current_unavailable
    for label,a in reference.items():
        b=current[label]
        assert a.coefficients.shape==b.coefficients.shape and a.frame.shape==b.frame.shape, label
        overlap=np.vdot(a.coefficients,b.coefficients)
        assert abs(overlap)>0, label
        phase=overlap/abs(overlap)
        assert np.linalg.norm(b.coefficients-phase*a.coefficients)<=1e-8*np.linalg.norm(a.coefficients), label
        assert math.isclose(a.shift,b.shift,rel_tol=0.,abs_tol=1e-8), label
        k=a.frame.shape[1]
        assert np.linalg.matrix_rank(a.frame)==np.linalg.matrix_rank(b.frame)==k, label
        qa=np.linalg.qr(a.frame)[0]; qb=np.linalg.qr(b.frame)[0]
        assert np.linalg.norm(qa@qa.conj().T-qb@qb.conj().T)<=1e-8, label


def check(path=RESULT):
    result=campaign.joint.framework.load_record(path)
    d=campaign.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["schema"]=="clifford_qc.hybrid_rescue_results.v1"
    assert result["source"]["commit"]==SOURCE
    assert result["source"]["environment"]==d["environment"] and result["declaration"]==d
    verify_source(result["source"])
    for name in (campaign.DECL,campaign.prior.DECL,campaign.joint.fixed.DECL):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==result["source"]["sha256"][name]
    systems={}
    for cfg in d["campaign"]:
        key=campaign.prior.key(cfg)
        systems[key]=campaign.prior.build(cfg,previous,d)
        assert numeric_equal(systems[key][1],result["systems"][key])
    assert set(systems)==set(result["systems"])
    expected={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])}
    seen=set(); bounded=covered=0
    for row in result["rows"]:
        cell,ri=row["cell"],row["replica"]
        assert (cell,ri) in expected and (cell,ri) not in seen
        seen.add((cell,ri))
        cfg=d["campaign"][cell]; key=campaign.prior.key(cfg)
        assert row["system"]==key
        p,meta,vectors,op,sim,gate=systems[key]; w=meta["settings"]
        total=w*cfg["shots_per_setting_equivalent"]; assert row["budget_per_arm"]==total
        seed=lambda s:campaign.frozen.seed(d,cell,ri,s)
        streams=(0,1,*range(10,10+2*len(d["arms"])))
        assert len({seed(s) for s in streams})==len(streams)
        c=row["calibration"]
        cal=ReadoutCalibration(c["reference_identity"],c["seed"],tuple(c["zero_errors"]),tuple(c["one_errors"]),
                               c["zero_shots"],c["one_shots"],c["delta"],c["minimum_determinant"])
        assert cal.reference_identity==p.reference_identity and cal.seed==seed(0) and cal.identity==c["identity"]
        assert cal.zero_shots==cal.one_shots==max(2000,total//20) and c["shots"]==cal.shots
        assert cal.delta==d["calibration_delta"]
        diag=c["product_diagnostic"]; assert diag["compatible"]==(not bool(diag["flagged_pairs"]))
        assert set(row["arms"])=={a["name"] for a in d["arms"]}
        physical={}; families={}; avail=total-cal.shots; ps=int(avail*.5)//w*w
        pilots=set(); matched=None
        for i,policy in enumerate(d["arms"]):
            policy={**policy,"calibration":True,"endpoint_allocation":"protected","recenter":True}
            a=row["arms"][policy["name"]]
            pilot=a["pilot"]
            assert pilot["shots"]==ps and pilot["seed"]==seed(1)
            pilots.add(pilot["observation_identity"]); physical[pilot["observation_identity"]]=ps
            if a["family_identity"] in families:
                cs,old=families[a["family_identity"]]
                assert a["candidates"]==old
            else:
                cs=candidate_bank(a["candidates"],p,meta,vectors,op)
                families[a["family_identity"]]=(cs,a["candidates"])
            cpid=_digest(["calibrated_pilot.v1",p.cache_identity,cal.identity])
            fid=_digest(["frozen_directions.v1",cpid,p.reference_identity,pilot["observation_identity"],
                        pilot["seed"],ps,[x.identity for x in cs.values()],a["unavailable"]])
            assert fid==a["family_identity"]
            distinct,_=_distinct_directions(tuple(cs.values())); labels=[x.label for x in distinct]
            if matched is None:
                matched=(cs,a["unavailable"],labels,a["candidates"])
            else:
                check_matched_candidates(matched[0],cs,matched[1],a["unavailable"])
                assert matched[2]==labels
                for base,other in zip(matched[3],a["candidates"],strict=True):
                    for key in ("exact_fixed_quotient","exact_selected_root"):
                        assert math.isclose(base[key],other[key],rel_tol=0.,abs_tol=1e-8), key
            prior=ps; prior_seeds=[pilot["seed"]]; prior_ids=[pilot["observation_identity"]]
            vp,ve,sel=a["validation_plan"],a["validation"],a["selection"]
            correction=None
            common=dict(provider=p,cal=cal,gate=gate,d=d,allocation="protected")
            if policy.get("direct"):
                winner=policy["direct"] if policy["direct"] in cs else None
                assert vp is None and ve is None and sel is None and a["validation_risk"] is None
            elif len(labels)<=1:
                winner=labels[0] if labels else None
                assert vp is None and ve is None and sel is None and a["validation_risk"] is None
            else:
                incumbent="joint" if "joint" in labels else "raw" if "raw" in labels else min(labels)
                ordered=(cs[incumbent],)+tuple(x for x in distinct if x.label!=incumbent)
                vb=int(avail*policy["validation_fraction"])
                if vb>=2*w and total-cal.shots-ps-vb>=2*w:
                    targets=[ordered[0].residual,ordered[0].denominator]
                    for x in ordered[1:]:
                        targets.extend((x.residual-ordered[0].residual,x.denominator))
                    evaluated=stage(vp,ve,policy,a["validation_risk"],policy["validation_bias_weight"],
                                    targets=targets,seed=seed(10+2*i),prior_seeds=prior_seeds,
                                    prior_ids=prior_ids,prior_shots=prior,budget=vb,**common)
                    chosen=_select(ordered,evaluated,denominator_floor=d["denominator_floor"],z=1.645)
                    assert numeric_equal(json.loads(json.dumps(asdict(chosen))),sel)
                    winner=chosen.selected; correction=chosen.selected_correction
                    prior+=vb; prior_seeds.append(ve["seed"]); prior_ids.append(ve["observation_identity"])
                    assert ve["observation_identity"] not in physical
                    physical[ve["observation_identity"]]=vb
                else:
                    winner=incumbent
                    assert vp is None and ve is None and sel is None and a["validation_risk"] is None
            assert a["selected"]==winner
            ep,ev,end=a["endpoint_plan"],a["evaluation"],a["endpoint"]
            if winner is None:
                assert ep is None and ev is None and end is None and a["endpoint_risk"] is None
                assert a["total_shots"]==prior+cal.shots
                continue
            c=cs[winner]; shift=c.shift+(correction if correction is not None else 0.)
            targets=(c.residual-scale(c.denominator,shift-c.shift),c.denominator)
            budget=0 if all(x.is_deterministic for x in targets) else total-cal.shots-prior
            evaluated=stage(ep,ev,policy,a["endpoint_risk"],policy["bias_weight"],
                            targets=targets,seed=seed(11+2*i),prior_seeds=prior_seeds,
                            prior_ids=prior_ids,prior_shots=prior,budget=budget,**common)
            r,s=evaluated.means; residual_interval,si=evaluated.intervals; floor=d["denominator_floor"]
            raw=float(shift+r/s) if s else None
            assert numeric_equal(raw,end["raw_ratio"]) and numeric_equal(s,end["denominator"])
            assert numeric_equal(si.tolist(),end["denominator_interval"])
            assert end["direction_identity"]==c.identity and numeric_equal(shift,end["shift"])
            is_bounded=si[0]>floor
            point=is_bounded or s-1.645*math.sqrt(max(0.,evaluated.covariance[1,1]))>floor
            status="resolved" if is_bounded else "point_only" if point else "denominator_unresolved"
            assert end["status"]==a["status"]==status
            assert numeric_equal(raw if point else None,end["estimate"])
            assert end["scope"]==ev["scope"]
            gradient=np.array([1/s,-r/s**2]) if point else None
            for key in ("shot_variance","calibration_variance"):
                covariance=getattr(evaluated,key.replace("variance","covariance"))
                variance=max(0.,float(gradient@covariance@gradient)) if point else None
                assert numeric_equal(variance,end[key]), key
            if is_bounded:
                corners=[shift+x/y for x in residual_interval for y in si]
                assert numeric_equal([min(corners),max(corners)],end["interval"])
                target=next(x for x in a["candidates"] if x["label"]==winner)["exact_fixed_quotient"]
                bounded+=1; covered+=int(end["interval"][0]<=target<=end["interval"][1])
            else:
                assert end["interval"] is None
            assert a["total_shots"]==cal.shots+prior+budget==total
            assert ev["observation_identity"] not in physical
            physical[ev["observation_identity"]]=budget
        assert len(pilots)==1
        assert row["actual_shots"]==sum(physical.values())+cal.shots
    assert seen==expected
    assert result["actual_shots"]==sum(r["actual_shots"] for r in result["rows"])
    assert numeric_equal(campaign.summarize(result["rows"],result["systems"],d),result["summary"])
    return {"families":len(seen),"arms":len(seen)*len(d["arms"]),"actual_shots":result["actual_shots"],
            "bounded":bounded,"covered":covered}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    print(json.dumps(check(parser.parse_args().record),sort_keys=True))
