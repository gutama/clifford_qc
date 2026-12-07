"""Audit complete calibrated-readout campaign receipts and numerical targets.

The compact result stores sufficient endpoint moments and plan commitments,
not every histogram or split coefficient. Numeric/source/accounting checks
are structural; complete simulator replay reconstructs the omitted splits,
calibration diagnostics and score moments.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_calibrated_readout_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal,verify_source
from benchmarks.check_frozen_direction_validation import decode_exact,direction_identity
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration,functional_identity
from clifford_qc.measurement.functionals import quadratic_functional,WordFunctional
from clifford_qc.reference_states import _digest
from clifford_qc.sampled_reference import settings_identity
from clifford_qc.subspace.frozen_direction import FrozenDirection,_distinct_directions
from clifford_qc.subspace.readout_ritz import _select

SOURCE="cdf8d13e05c42146bed6ff640b88cdccde5eb3fb"
RESULT=ROOT/"docs/restart/calibrated_readout_validation_results.json.gz"


def scale(f,a):
    return WordFunctional({w:a*c for w,c in f.coefficients.items()},a*f.constant)


def verify_eval(plan,ev,*,provider,targets,policy,cal,gate,seed,prior_seeds,prior_ids,
                prior_shots,budget,d,allocation,check_covariance_dominance=True):
    assert plan is not None and ev is not None
    assert plan["prior_seeds"]==prior_seeds and plan["prior_observations"]==prior_ids
    assert ev["seed"]==seed and seed not in prior_seeds and ev["observation_identity"] not in prior_ids
    assert plan["identity"]==ev["plan_identity"] and plan["prior_shots"]==ev["prior_shots"]==prior_shots
    assert plan["calibration_identity"]==(cal.identity if cal else None)
    assert plan["calibration_shots"]==ev["calibration_shots"]==(cal.shots if cal else 0)
    assert plan["allocation"]==allocation and plan["confidence_mode"]==ev["confidence_mode"]=="fixed"
    needed=set().union(*(set(f.coefficients) for f in targets))
    settings=tuple(s for s in provider.plan.settings if needed.intersection(
        s.readouts if policy["split"] else s.assigned_word_codes))
    assert plan["circuit_identity"]==settings_identity(settings)
    counts=plan["counts"]
    assert len(counts)==len(settings) and all(type(n) is int and n>=2 for n in counts)
    assert sum(counts)==ev["shots"]==budget
    assert all(math.isfinite(plan[k]) and plan[k]>=0 for k in ("split_proxy","assigned_proxy"))
    if check_covariance_dominance:
        assert plan["split_proxy"]<=plan["assigned_proxy"]+1e-9*max(1.,plan["assigned_proxy"])
    variables=sum(len(needed.intersection(s.readouts)) for s in settings)-len(needed) if policy["split"] else 0
    assert plan["split_variables"]==variables
    assert numeric_equal(plan["gate_bias"],None if gate is None else [gate[s.key] for s in settings])
    assert plan["identity"]==_digest(["readout_plan.v1",provider.reference_identity,
        cal.identity if cal else None,functional_identity(targets),plan["circuit_identity"],counts,
        plan["split_identity"],prior_seeds,prior_ids,prior_shots,d["delta"],plan["gate_bias"],
        allocation,plan["confidence_mode"]])
    assert ev["scope"]==("ideal_word_targets_given_declared_gate_bounds" if gate is not None else
                         "pre_readout_setting_targets" if cal else "observed_setting_targets")
    k=len(targets); arrays={name:np.asarray(ev[name],float) for name in
         ("means","covariance","shot_covariance","calibration_covariance","intervals",
          "shot_radii","calibration_radii","gate_radii")}
    assert all(np.all(np.isfinite(x)) for x in arrays.values())
    for name in ("covariance","shot_covariance","calibration_covariance"):
        x=arrays[name]; assert x.shape==(k,k)
        assert np.allclose(x,x.T,rtol=1e-9,atol=1e-10)
        assert np.linalg.eigvalsh(x)[0]>=-1e-9*max(1.,float(np.max(abs(x))))
    assert np.allclose(arrays["covariance"],arrays["shot_covariance"]+arrays["calibration_covariance"])
    if cal is None:
        assert np.all(arrays["calibration_covariance"]==0) and np.all(arrays["calibration_radii"]==0)
    if gate is None:
        assert np.all(arrays["gate_radii"]==0)
    for name in ("shot_radii","calibration_radii","gate_radii"):
        assert arrays[name].shape==(k,) and np.min(arrays[name])>=0
    radius=arrays["shot_radii"]+arrays["calibration_radii"]+arrays["gate_radii"]
    assert np.allclose(arrays["intervals"],np.column_stack((arrays["means"]-radius,arrays["means"]+radius)),
                       rtol=1e-9,atol=1e-10)
    if not policy["split"]:
        # Assigned coefficient rows and a priori score widths are exactly
        # reconstructible without any histogram. Recompute all radii.
        squares=np.zeros(k); cb=np.zeros(k); gb=np.zeros(k)
        if cal:
            maxabs=(1+np.abs(cal.beta-cal.alpha))/cal.determinants
            eps=2*np.maximum(*cal.radii)/cal.determinants
        for s,N in zip(settings,counts,strict=True):
            width=np.zeros(k)
            for code in s.assigned_word_codes:
                if code not in needed:
                    continue
                _,places=s.readouts[code]; pos=list(places)
                coeff=np.abs([f.coefficients.get(code,0.) for f in targets])
                if cal:
                    width+=coeff*(2*np.prod(maxabs[pos]) if pos else 0.)
                    cb+=coeff*(np.prod(1+eps[pos])-1)
                else:
                    width+=coeff*(2. if pos else 0.)
                if gate is not None:
                    gb+=coeff*gate[s.key]
            squares+=width**2/N
        delta=d["delta"]-(cal.delta if cal else 0.)
        assert np.allclose(arrays["shot_radii"],np.sqrt(.5*math.log(2*k/delta)*squares),rtol=1e-8,atol=1e-8)
        assert np.allclose(arrays["calibration_radii"],cb,rtol=1e-8,atol=1e-8)
        assert np.allclose(arrays["gate_radii"],gb,rtol=1e-8,atol=1e-8)
    return SimpleNamespace(**arrays)


def candidate_bank(record,p,meta,vectors,op):
    cs={}
    for c in record:
        label=c["label"]; assert label not in cs and (label in ("raw","joint") or label.startswith("rescue_"))
        coef=decode_exact(c["coefficients"]); frame=decode_exact(c["frame"])
        assert coef.shape==(meta["rank"],) and frame.shape==(meta["rank"],c["rank"])
        assert np.all(np.isfinite(coef)) and np.all(np.isfinite(frame))
        assert np.linalg.norm(frame@np.linalg.lstsq(frame,coef,rcond=None)[0]-coef)<1e-8
        span=campaign.joint.assess(frame,vectors,op)
        fixed=campaign.joint.assess(coef[:,None],vectors,op)
        assert abs(span-c["exact_selected_root"])<1e-8 and abs(fixed-c["exact_fixed_quotient"])<1e-8
        assert meta["exact_span_root"]-1e-8<=span<=fixed+1e-8
        s=quadratic_functional(p.bank,p.session.indices,coef,"overlap")
        shift=c["pilot_estimate"]; assert math.isfinite(shift)
        h=quadratic_functional(p.bank,p.session.indices,coef,"element")-scale(s,shift)
        assert c["identity"]==direction_identity(label,coef,frame,shift,h,s)
        cs[label]=FrozenDirection(label,coef,frame,shift,h,s)
    return cs


def check(path=RESULT):
    result=campaign.joint.framework.load_record(path)
    d=campaign.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["schema"]=="clifford_qc.calibrated_readout_results.v1"
    assert result["source"]["commit"]==SOURCE and result["source"]["environment"]==d["environment"]
    assert result["declaration"]==d
    verify_source(result["source"])
    for name in (campaign.DECL,campaign.prior.DECL,campaign.joint.fixed.DECL):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==result["source"]["sha256"][name]
    header=campaign.joint.header_digest({k:result[k] for k in ("source","declaration","systems")})
    assert result["header_sha256"]==header
    systems={}
    for cfg in d["campaign"]:
        key=campaign.key(cfg)
        if key not in systems:
            systems[key]=campaign.build(cfg,previous,d)
            assert numeric_equal(systems[key][1],result["systems"][key])
    assert set(systems)==set(result["systems"])
    expected={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])}
    seen=set()
    for row in result["rows"]:
        cell,ri=row["cell"],row["replica"]
        assert (cell,ri) in expected and (cell,ri) not in seen
        seen.add((cell,ri))
        cfg=d["campaign"][cell]; key=campaign.key(cfg)
        assert row["case"]==key and row["header_sha256"]==header
        p,meta,vectors,op,sim,gate=systems[key]; w=meta["settings"]
        total=w*cfg["shots_per_setting_equivalent"]
        seed=lambda s:campaign.frozen.seed(d,cell,ri,s)
        assert len(set(seed(s) for s in (0,1,2,*range(10,20))))==13
        c=row["calibration"]; cal=None
        if sim is not None:
            cal=ReadoutCalibration(c["reference_identity"],c["seed"],tuple(c["zero_errors"]),tuple(c["one_errors"]),
                       c["zero_shots"],c["one_shots"],c["delta"],c["minimum_determinant"])
            assert cal.reference_identity==p.reference_identity and cal.seed==seed(0) and cal.identity==c["identity"]
            assert cal.zero_shots==cal.one_shots==max(2000,total//20) and c["shots"]==cal.shots
            assert cal.delta==d["calibration_delta"]
            diag=c["product_diagnostic"]
            assert diag["compatible"]==(not bool(diag["flagged_pairs"]))
        else:
            assert c is None
        policies=d["arms"]["ideal" if sim is None else "noisy"]
        assert set(row["arms"])=={a["name"] for a in policies}
        physical={}; families={}
        for i,policy in enumerate(policies):
            a=row["arms"][policy["name"]]
            cc=cal if policy["calibration"] else None
            gate_arg=gate if cc or sim is None else None
            ccost=cc.shots if cc else 0; avail=total-ccost
            pilot=a["pilot"]; ps=int(avail*.5)//w*w
            assert pilot["shots"]==ps and pilot["seed"]==seed(1 if cc or sim is None else 2)
            physical[pilot["observation_identity"]]=ps
            if a["family_identity"] in families:
                cs,old=families[a["family_identity"]]
                assert a["candidates"]==old
            else:
                cs=candidate_bank(a["candidates"],p,meta,vectors,op)
                families[a["family_identity"]]=(cs,a["candidates"])
            cpid=_digest(["calibrated_pilot.v1",p.cache_identity,cc.identity if cc else None])
            fid=_digest(["frozen_directions.v1",cpid,p.reference_identity,pilot["observation_identity"],
                        pilot["seed"],ps,[x.identity for x in cs.values()],a["unavailable"]])
            assert fid==a["family_identity"]
            distinct,_=_distinct_directions(tuple(cs.values())); labels=[x.label for x in distinct]
            prior=ps; prior_seeds=[pilot["seed"]]; prior_ids=[pilot["observation_identity"]]
            vp,ve,sel=a["validation_plan"],a["validation"],a["selection"]
            correction=None
            if policy.get("direct"):
                winner=policy["direct"] if policy["direct"] in cs else None
                assert vp is None and ve is None and sel is None
            elif len(labels)<=1:
                winner=labels[0] if labels else None
                assert vp is None and ve is None and sel is None
            else:
                incumbent="joint" if "joint" in labels else "raw" if "raw" in labels else min(labels)
                ordered=(cs[incumbent],)+tuple(x for x in distinct if x.label!=incumbent)
                vb=int(avail*policy["validation_fraction"])
                if vb>=2*w and total-ccost-ps-vb>=2*w:
                    targets=[ordered[0].residual,ordered[0].denominator]
                    for x in ordered[1:]:
                        targets.extend((x.residual-ordered[0].residual,x.denominator))
                    evaluated=verify_eval(vp,ve,provider=p,targets=targets,policy=policy,cal=cc,
                        gate=gate_arg,seed=seed(10+2*i),prior_seeds=prior_seeds,prior_ids=prior_ids,
                        prior_shots=prior,budget=vb,d=d,allocation="protected")
                    chosen=_select(ordered,evaluated,denominator_floor=d["denominator_floor"],z=1.645)
                    # JSON converts tuples to lists; compare after canonical conversion.
                    assert numeric_equal(json.loads(json.dumps(asdict(chosen))),sel)
                    winner=chosen.selected; correction=chosen.selected_correction
                    prior+=vb; prior_seeds.append(ve["seed"]); prior_ids.append(ve["observation_identity"])
                    assert ve["observation_identity"] not in physical
                    physical[ve["observation_identity"]]=vb
                else:
                    winner=incumbent
                    assert vp is None and ve is None and sel is None
            assert a["selected"]==winner
            ep,ev,end=a["endpoint_plan"],a["evaluation"],a["endpoint"]
            if winner is None:
                assert ep is None and ev is None and end is None and a["total_shots"]==prior+ccost
                assert a["status"]==("validation_unresolved" if ve else "direction_unavailable")
                continue
            c=cs[winner]; shift=c.shift+(correction if policy["recenter"] and correction is not None else 0.)
            targets=(c.residual-scale(c.denominator,shift-c.shift),c.denominator)
            budget=0 if all(x.is_deterministic for x in targets) else total-ccost-prior
            evaluated=verify_eval(ep,ev,provider=p,targets=targets,policy=policy,cal=cc,
                    gate=gate_arg,seed=seed(11+2*i),prior_seeds=prior_seeds,prior_ids=prior_ids,
                    prior_shots=prior,budget=budget,d=d,allocation=policy["endpoint_allocation"])
            r,s=evaluated.means; residual_interval,si=evaluated.intervals; floor=d["denominator_floor"]
            raw=float(shift+r/s) if s else None
            assert numeric_equal(raw,end["raw_ratio"]) and numeric_equal(s,end["denominator"])
            assert numeric_equal(si.tolist(),end["denominator_interval"])
            assert end["direction_identity"]==c.identity and numeric_equal(shift,end["shift"])
            assert end["scope"]==ev["scope"]
            bounded=si[0]>floor
            point=bounded or s-1.645*math.sqrt(max(0.,evaluated.covariance[1,1]))>floor
            status="resolved" if bounded else "point_only" if point else "denominator_unresolved"
            assert end["status"]==a["status"]==status
            if point:
                g=np.array([1/s,-r/s**2])
                assert numeric_equal(raw,end["estimate"])
                assert numeric_equal(max(0.,float(g@evaluated.shot_covariance@g)),end["shot_variance"])
                assert numeric_equal(max(0.,float(g@evaluated.calibration_covariance@g)),end["calibration_variance"])
            else:
                assert end["estimate"] is None and end["shot_variance"] is None and end["calibration_variance"] is None
            if bounded:
                corners=[shift+x/y for x in residual_interval for y in si]
                assert numeric_equal([min(corners),max(corners)],end["interval"])
            else:
                assert end["interval"] is None
            assert a["total_shots"]==ccost+prior+budget
            assert ev["observation_identity"] not in physical
            physical[ev["observation_identity"]]=budget
        assert row["actual_shots"]==sum(physical.values())+(cal.shots if cal else 0)
    assert seen==expected and len(seen)==300
    assert numeric_equal(campaign.summarize(result["rows"],result["systems"],d),result["summary"])
    print("calibrated readout audit: all 300 families / 1500 arms; exact targets, calibration/shot costs, "
          "contrasts, covariance, bounds, provenance and summaries verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    check(parser.parse_args().record)
