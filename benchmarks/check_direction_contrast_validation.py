"""Audit discarded-direction selection, exact quotient targets and shot budgets.

This compact structural gate rebuilds coefficient functionals, the contrast
interval algebra and selection policy. It does not replay the histograms;
use the pinned producer for a complete deterministic simulator replay.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_direction_contrast_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from benchmarks.check_frozen_direction_validation import decode_exact,direction_identity
from clifford_qc.measurement.functionals import quadratic_functional, WordFunctional
from clifford_qc.reference_states import _digest
from clifford_qc.sampled_reference import settings_identity
from clifford_qc.subspace.frozen_direction import FrozenDirection

RESULT=ROOT/"docs/restart/direction_contrast_validation_results.json.gz"
SOURCE="0f864c3976fd8de538033a3d96a068f57a23b797"


def scale(f,x):
    return WordFunctional({w:x*v for w,v in f.coefficients.items()},x*f.constant)


def declared_range_plan(settings,functionals,budget,minimum):
    """The declared range split, restated here.

    The audit of the frozen record must not change when the library's
    allocation does, so this repeats the declared arithmetic exactly: the
    minimum per setting, then the rest in proportion to
    sqrt(sum_f (2 sum|c_w|)**2), ties by setting order.
    """
    size=len(settings)
    if not size:
        return []
    assert budget>=minimum*size
    quotient,remainder=divmod(budget,size)
    baseline=[quotient+(i<remainder) for i in range(size)]
    weights=[]
    for setting in settings:
        square=0.0
        for f in functionals:
            width=2*sum(abs(f.coefficients.get(code,0.0)) for code in setting.assigned_word_codes)
            square+=width*width
        weights.append(math.sqrt(square))
    if sum(weights)==0:
        return baseline
    remaining=budget-minimum*size
    raw=[remaining*weight/sum(weights) for weight in weights]
    extra=[math.floor(value) for value in raw]
    order=sorted(range(size),key=lambda i:(-(raw[i]-extra[i]),i))
    for i in order[:remaining-sum(extra)]:
        extra[i]+=1
    return [minimum+value for value in extra]


def declared_distinct(candidates,rtol=1e-9):
    """The declared merge of identical quotients, restated for the same reason.

    Candidates whose shift, residual and denominator agree to rtol of their
    scale are validated once, under the lexicographically first label.
    """
    def same(a,b):
        words=set(a.coefficients)|set(b.coefficients)
        size=max([1.0,abs(a.constant),*(abs(a.coefficients.get(w,0.)) for w in words)])
        return (abs(a.constant-b.constant)<=rtol*size
                and all(abs(a.coefficients.get(w,0.)-b.coefficients.get(w,0.))<=rtol*size for w in words))
    kept=[]; merged=[]
    for c in sorted(candidates,key=lambda c:c.label):
        match=next((k for k in kept if abs(k.shift-c.shift)<=rtol*max(1.0,abs(k.shift))
                    and same(k.residual,c.residual) and same(k.denominator,c.denominator)),None)
        if match is None:
            kept.append(c)
        else:
            merged.append((c.label,match.label))
    order={c.label:i for i,c in enumerate(candidates)}
    return tuple(sorted(kept,key=lambda c:order[c.label])),tuple(merged)


def required(provider,candidate):
    """Whether a direction needs any measurement at all."""
    needed=set(candidate.residual.coefficients)|set(candidate.denominator.coefficients)
    return any(needed.intersection(s.assigned_word_codes) for s in provider.plan.settings)


def radius(f,settings,counts,share):
    return math.sqrt(.5*math.log(2/share)*sum(
        (2*sum(abs(f.coefficients.get(w,0.)) for w in s.assigned_word_codes))**2/n
        for s,n in zip(settings,counts,strict=True)))


def audit_receipt(r,*,provider,family,cs,labels,merged,stage,seed,shots,prior,excluded,
                  obs,selection,d,range_allocation):
    assert r["labels"]==labels and r["direction_ids"]==[cs[a].identity for a in labels]
    assert r["merged"]==merged and r["stage"]==stage and r["selection_identity"]==selection
    assert r["seed"]==seed and seed not in excluded and r["excluded_seeds"]==excluded
    assert r["prior_observations"]==obs and r["observation_identity"] not in obs
    assert r["prior_shots"]==prior and r["shots"]==shots==sum(r["counts"])
    assert all(type(n) is int and n>=d["minimum_shots"] for n in r["counts"])
    assert r["delta"]==d["delta"] and r["denominator_floor"]==d["denominator_floor"]
    needed=set().union(*(set(cs[a].residual.coefficients)|set(cs[a].denominator.coefficients) for a in labels))
    settings=tuple(s for s in provider.plan.settings if needed.intersection(s.assigned_word_codes))
    assert len(settings)==len(r["counts"]) and settings_identity(settings)==r["circuit_identity"]
    parts=["direction_evaluation.v1",family,r["direction_ids"],r["circuit_identity"],r["counts"],stage,
           excluded,obs,prior,r["delta"],r["denominator_floor"],provider.bank.n,selection]
    if merged:
        parts.append(["merged",merged])
    assert r["plan_identity"]==_digest(parts)
    if range_allocation:
        targets=[f for a in labels for f in (cs[a].residual,scale(cs[a].denominator,.1))]
        assert declared_range_plan(settings,targets,shots,d["minimum_shots"])==r["counts"]
    assert [e["label"] for e in r["estimates"]]==labels
    share=d["delta"]/(2*len(labels))
    for e in r["estimates"]:
        c=cs[e["label"]]
        assert e["direction_identity"]==c.identity and e["scope"]=="fixed_direction_rayleigh_quotient"
        rm,sm=e["residual_mean"],e["denominator_mean"]
        rr=radius(c.residual,settings,r["counts"],share)
        rs=radius(c.denominator,settings,r["counts"],share)
        assert numeric_equal([rm-rr,rm+rr],e["residual_interval"])
        assert numeric_equal([sm-rs,sm+rs],e["denominator_interval"])
        raw=c.shift+rm/sm if sm else None
        assert numeric_equal(raw,e["raw_ratio"])
        if e["denominator_interval"][0]>d["denominator_floor"]:
            corners=[c.shift+a/b for a in e["residual_interval"] for b in e["denominator_interval"]]
            assert e["status"]=="resolved" and numeric_equal(raw,e["estimate"])
            assert numeric_equal([min(corners),max(corners)],e["interval"])
        else:
            assert e["status"]=="denominator_unresolved" and e["estimate"] is None and e["interval"] is None
    return settings


def audit_contrasts(ev,val,cs,settings,d,allocation):
    labels=val["labels"]
    incumbent="joint" if "joint" in labels else "raw" if "raw" in labels else min(labels)
    assert ev["incumbent"]==incumbent and ev["allocation"]==allocation
    assert ev["identity"]==_digest(["paired_direction_contrast.v1",val["plan_identity"],
                                    incumbent,d["z"],allocation,"delta"])
    assert [c["challenger"] for c in ev["comparisons"]]==[x for x in labels if x!=incumbent]
    estimates={e["label"]:e for e in val["estimates"]}
    share=d["delta"]/(3*len(labels)-1)
    def bounds(label):
        c,e=cs[label],estimates[label]
        r,s=e["residual_mean"],e["denominator_mean"]
        rr=radius(c.residual,settings,val["counts"],share)
        rs=radius(c.denominator,settings,val["counts"],share)
        if s-rs<=d["denominator_floor"]:
            return None
        rem=[x*(1/y-1) for x in (r-rr,r+rr) for y in (s-rs,s+rs)]
        return min(rem),max(rem)
    b=bounds(incumbent); eb=estimates[incumbent]
    eligible=[]
    for c in ev["comparisons"]:
        lab=c["challenger"]; a=bounds(lab); ea=estimates[lab]
        assert c["incumbent"]==incumbent
        if a is None or b is None:
            assert all(c[k] is None for k in ("estimate","paired_variance","unpaired_variance","interval","heuristic_upper"))
            continue
        diff=ea["raw_ratio"]-eb["raw_ratio"]
        assert numeric_equal(diff,c["estimate"])
        v=c["paired_variance"]; va=ea["delta_variance"]; vb=eb["delta_variance"]
        assert math.isfinite(v) and v>=0
        assert numeric_equal(va+vb,c["unpaired_variance"])
        # Cauchy-Schwarz checks the admissible plug-in covariance range.
        assert v<=(math.sqrt(va)+math.sqrt(vb))**2+1e-10
        assert v>=((math.sqrt(va)-math.sqrt(vb))**2)-1e-10
        r=radius(cs[lab].residual-cs[incumbent].residual,settings,val["counts"],share)
        center=cs[lab].shift-cs[incumbent].shift+ea["residual_mean"]-eb["residual_mean"]
        expected=[center-r+a[0]-b[1],center+r+a[1]-b[0]]
        assert numeric_equal(expected,c["interval"])
        upper=diff+d["z"]*math.sqrt(v)
        assert numeric_equal(upper,c["heuristic_upper"])
        if upper<0:
            eligible.append((upper,lab))
    if b is None:
        valid=[estimates[x] for x in labels if bounds(x) is not None]
        winner=min(valid,key=lambda e:(e["interval"][1],e["label"]))["label"] if valid else None
        reason="incumbent_unresolved_fallback" if valid else "all_unresolved"
    else:
        winner=min(eligible)[1] if eligible else incumbent
        reason="challenger_selected" if eligible else "incumbent_retained"
    assert ev["reason"]==reason
    return winner


def matched_contrast_diagnostics(result):
    """Descriptive equal-validation-budget comparison on resolved pairs."""
    for cell,_ in enumerate(result["declaration"]["campaign"]):
        pairs=[]
        for row in result["rows"]:
            if row["cell"]!=cell:
                continue
            a=row["arms"]["contrast_range"]["contrast"]
            b=row["arms"]["contrast_paired"]["contrast"]
            if a is None or b is None:
                continue
            cs={c["label"]:c for c in row["candidates"]}
            for u,v in zip(a["comparisons"],b["comparisons"],strict=True):
                assert (u["challenger"],u["incumbent"])==(v["challenger"],v["incumbent"])
                if not u["paired_variance"] or v["paired_variance"] is None:
                    continue
                truth=cs[u["challenger"]]["exact_fixed_quotient"]-cs[u["incumbent"]]["exact_fixed_quotient"]
                pairs.append((v["paired_variance"]/u["paired_variance"],
                              1000*abs(u["estimate"]-truth),1000*abs(v["estimate"]-truth)))
        if pairs:
            ratio,range_error,paired_error=np.median(pairs,axis=0)
            print(f"  cell {cell}: {len(pairs)} matched comparisons, paired/range variance "
                  f"{ratio:.3f}, median |contrast error| {range_error:.3f} -> {paired_error:.3f} mHa")


def check(path=RESULT):
    result=campaign.joint.framework.load_record(path)
    d=campaign.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["schema"]=="clifford_qc.direction_contrast_validation_results.v1"
    assert result["source"]["commit"]==SOURCE and result["source"]["environment"]==d["environment"]
    assert result["declaration"]==d
    verify_source(result["source"])
    for name in (campaign.DECL,campaign.joint.fixed.DECL,campaign.joint.fixed.previous.DECLARATION):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==result["source"]["sha256"][name]
    header=campaign.joint.header_digest({k:result[k] for k in ("source","declaration","systems")})
    assert result["header_sha256"]==header
    systems={}; expected={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])}
    for cfg in d["campaign"]:
        key=campaign.system_key(cfg)
        if key not in systems:
            systems[key]=campaign.build(cfg,previous,d)
            assert numeric_equal(systems[key][1],result["systems"][key])
    assert set(systems)==set(result["systems"])
    seen=set()
    for row in result["rows"]:
        cell,ri=row["cell"],row["replica"]
        assert (cell,ri) in expected and (cell,ri) not in seen
        seen.add((cell,ri))
        cfg=d["campaign"][cell]; key=campaign.system_key(cfg)
        assert row["case"]==key and row["header_sha256"]==header
        p,meta,vectors,op=systems[key]
        w=meta["settings"]; size=cfg["shots_per_setting_equivalent"]; total=w*size
        pilot=row["pilot"]; ps=pilot["shots"]; seeds=[campaign.frozen.seed(d,cell,ri,s) for s in range(9)]
        assert len(set(seeds))==9 and pilot["seed"]==seeds[0]
        assert pilot["counts"]==[size//2]*w and ps==sum(pilot["counts"])
        cs={}
        for c in row["candidates"]:
            lab=c["label"]; assert lab not in cs and (lab in ("raw","joint") or lab.startswith("rescue_"))
            coeff=decode_exact(c["coefficients"]); frame=decode_exact(c["frame"])
            assert coeff.shape==(meta["rank"],) and frame.shape==(meta["rank"],c["rank"])
            assert 1<=c["rank"]<=meta["rank"] and np.all(np.isfinite(coeff)) and np.all(np.isfinite(frame))
            assert np.linalg.norm(frame@np.linalg.lstsq(frame,coeff,rcond=None)[0]-coeff)<1e-8
            span=campaign.joint.assess(frame,vectors,op); fixed=campaign.joint.assess(coeff[:,None],vectors,op)
            assert abs(span-c["exact_selected_root"])<1e-8 and abs(fixed-c["exact_fixed_quotient"])<1e-8
            assert meta["exact_span_root"]-1e-8<=span<=fixed+1e-8
            s=quadratic_functional(p.bank,p.session.indices,coeff,"overlap")
            shift=c["pilot_estimate"]
            h=quadratic_functional(p.bank,p.session.indices,coeff,"element")-scale(s,shift)
            assert c["identity"]==direction_identity(lab,coeff,frame,shift,h,s)
            cs[lab]=FrozenDirection(lab,coeff,frame,shift,h,s)
        unavailable=[x[0] for x in row["unavailable"]]
        assert {"joint","raw"}<=set(cs)|set(unavailable)
        assert len(set(cs)|set(unavailable))==len(cs)+len(unavailable)
        if "joint" in cs and "raw" in cs:
            r,n=cs["joint"].frame.shape[1],cs["raw"].frame.shape[1]
            expected_labels={f"rescue_{k:04d}" for k in range(r,min(n,r+d["max_discarded"]))}
            assert (set(cs)|set(unavailable))-{"raw","joint"}==expected_labels
            for lab in expected_labels&set(cs):
                F=cs[lab].frame; base=cs["joint"].frame
                assert F.shape[1]==r+1
                assert np.linalg.norm(F@np.linalg.lstsq(F,base,rcond=None)[0]-base)<1e-8
        family=_digest(["frozen_directions.v1",p.cache_identity,p.reference_identity,pilot["identity"],
                        seeds[0],ps,[c.identity for c in cs.values()],row["unavailable"]])
        assert family==row["family_identity"]
        distinct,merged=declared_distinct(tuple(cs.values()))
        labels=[x.label for x in distinct]; merged=[list(x) for x in merged]
        assert set(row["arms"])==set(d["arms"])
        used=[pilot["identity"]]; physical=ps
        for i,name in enumerate(d["arms"]):
            a=row["arms"][name]; val=a["validation"]; end=a["endpoint"]; ev=a["contrast"]
            if i<2 or len(labels)<=1:
                winner=name if i<2 and name in cs else (labels[0] if i>=2 and labels else None)
                assert val is None and ev is None
                stream=i+1 if i<2 else 2*i
                selection=None; prior=ps; exclusions=[seeds[0]]; obs=[pilot["identity"]]
            else:
                stream=2*i-1
                settings=audit_receipt(val,provider=p,family=family,cs=cs,labels=labels,merged=merged,
                    stage="validation",seed=seeds[stream],shots=total//5,prior=ps,excluded=[seeds[0]],
                    obs=[pilot["identity"]],selection=None,d=d,range_allocation=name!="contrast_paired")
                used.append(val["observation_identity"]); physical+=val["shots"]
                if name=="absolute_ucb":
                    assert ev is None
                    valid=[x for x in val["estimates"] if x["interval"] is not None]
                    winner=min(valid,key=lambda e:(e["interval"][1],e["label"]))["label"] if valid else None
                    selection=val["plan_identity"]
                else:
                    winner=audit_contrasts(ev,val,cs,settings,d,"paired" if name=="contrast_paired" else "range")
                    selection=ev["identity"]
                prior=ps+val["shots"]; exclusions=[seeds[0],seeds[stream]]
                obs=[pilot["identity"],val["observation_identity"]]; stream+=1
            assert a["selected"]==winner
            if winner is None:
                assert end is None and a["total_shots"]==prior
                assert a["status"]==("validation_unresolved" if val else "direction_unavailable")
            else:
                # An exact (measurement-free) winner is evaluated with zero shots.
                shots=total-prior if required(p,cs[winner]) else 0
                audit_receipt(end,provider=p,family=family,cs=cs,labels=[winner],merged=[],stage="final",
                    seed=seeds[stream],shots=shots,prior=prior,excluded=exclusions,obs=obs,
                    selection=selection,d=d,range_allocation=True)
                assert a["status"]==end["estimates"][0]["status"] and a["total_shots"]==prior+shots
                used.append(end["observation_identity"]); physical+=end["shots"]
        assert physical==row["actual_shared_pilot_shots"] and len(set(used))==len(used)
    assert seen==expected and len(seen)==224
    assert numeric_equal(campaign.summarize(result["rows"],result["systems"],d),result["summary"])
    print("direction contrast audit: all 224 families / 1120 arm attempts, exact targets, "
          "contrasts, selection, intervals, seeds and physical costs verified")
    matched_contrast_diagnostics(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    check(parser.parse_args().record)
