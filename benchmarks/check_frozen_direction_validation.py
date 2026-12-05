"""Audit frozen direction target decomposition, selection and physical costs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_frozen_direction_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from clifford_qc.measurement.functionals import quadratic_functional, WordFunctional
from clifford_qc.reference_states import _digest
from clifford_qc.sampled_reference import settings_identity

RESULT=ROOT/"docs/restart/frozen_direction_validation_results.json.gz"
DECLARED_SOURCE="2771c84f0ec131b7d89d827133ca2ed90080611c"


def decode_exact(a):
    """Recorded [real, imag] pairs to complex, bit for bit (signed zeros too).

    ``real + 1j*imag`` can turn a recorded -0.0 into +0.0, and identities
    digest the raw array bytes.
    """
    pairs=np.ascontiguousarray(np.asarray(a,dtype=np.float64))
    return pairs.view(np.complex128)[...,0]


def direction_identity(label,coefficients,frame,shift,residual,denominator):
    """FrozenDirection identity recomputed from its contents, independently."""
    def fid(f):
        return [float(f.constant),sorted(f.coefficients.items())]
    return _digest([label,coefficients.tobytes().hex(),frame.tobytes().hex(),shift,
                    fid(residual),fid(denominator)])


def check_receipt(r, *, labels, seed, shots, prior, excluded, observations, family_identity,
                  ids, quantities, provider, d, stage, selection=None):
    assert r["stage"]==stage and r["selection_identity"]==selection
    assert r["labels"]==labels and r["direction_ids"]==[ids[x] for x in labels]
    assert r["seed"]==seed and seed not in excluded and r["excluded_seeds"]==excluded
    assert r["prior_observations"]==observations and r["observation_identity"] not in observations
    assert r["prior_shots"]==prior and r["shots"]==shots
    assert sum(r["counts"])==shots and all(type(n) is int and n>=d["minimum_shots"] for n in r["counts"])
    assert r["delta"]==d["delta"] and r["denominator_floor"]==d["denominator_floor"]
    nf=[f for lab in labels for f in quantities[lab][:2]]
    needed=set().union(*(set(f.coefficients) for f in nf))
    settings=tuple(s for s in provider.plan.settings if needed.intersection(s.assigned_word_codes))
    assert len(settings)==len(r["counts"])
    assert json.dumps([s.key for s in settings])==json.dumps(r["setting_keys"])
    assert settings_identity(settings)==r["circuit_identity"]
    assert r["plan_identity"]==_digest(["direction_evaluation.v1",family_identity,
         r["direction_ids"],r["circuit_identity"],r["counts"],stage,excluded,
         observations,prior,r["delta"],r["denominator_floor"],provider.bank.n,selection])
    if stage=="validation" and settings:
        q,rem=divmod(shots,len(settings))
        assert r["counts"]==[q+int(i<rem) for i in range(len(settings))]
    assert [e["label"] for e in r["estimates"]]==labels
    share=d["delta"]/(2*len(labels))
    for e in r["estimates"]:
        label=e["label"]
        assert e["scope"]=="fixed_direction_rayleigh_quotient"
        assert e["direction_identity"]==ids[label]
        rf,sf,shift=quantities[label]
        def radius(f):
            # Same deterministic bounded-shot widths as the assigned-cache
            # implementation, independent of any measured histogram moments.
            square=sum((2*sum(abs(f.coefficients.get(w,0.)) for w in setting.assigned_word_codes))**2/n
                       for setting,n in zip(settings,r["counts"],strict=True))
            return math.sqrt(.5*math.log(2/share)*square)
        rm,sm=e["residual_mean"],e["denominator_mean"]
        assert math.isfinite(rm) and math.isfinite(sm)
        rr,rs=radius(rf),radius(sf)
        assert np.allclose(e["residual_interval"],[rm-rr,rm+rr],atol=1e-7,rtol=1e-8)
        assert np.allclose(e["denominator_interval"],[sm-rs,sm+rs],atol=1e-7,rtol=1e-8)
        raw=shift+rm/sm if sm!=0 else None
        assert numeric_equal(raw,e["raw_ratio"])
        valid=e["denominator_interval"][0]>d["denominator_floor"]
        assert e["status"]==("resolved" if valid else "denominator_unresolved")
        if valid:
            corners=[shift+a/b for a in e["residual_interval"] for b in e["denominator_interval"]]
            assert numeric_equal(raw,e["estimate"])
            assert numeric_equal([min(corners),max(corners)],e["interval"])
        else:
            assert e["estimate"] is None and e["interval"] is None


def check(path=RESULT):
    result=campaign.joint.framework.load_record(path)
    assert result["schema"]=="clifford_qc.frozen_direction_validation_results.v1"
    assert result["source"]["commit"]==DECLARED_SOURCE
    verify_source(result["source"])
    for name in (campaign.DECL,campaign.joint.fixed.DECL,campaign.joint.fixed.previous.DECLARATION,
                 campaign.joint.PREVIOUS_INDEX):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==result["source"]["sha256"][name]
    d=campaign.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["declaration"]==d and result["source"]["environment"]==d["environment"]
    digest=campaign.joint.header_digest({k:result[k] for k in ("source","declaration","systems")})
    assert result["header_sha256"]==digest
    systems=result["systems"]
    old=campaign.joint.framework.load_record(ROOT/campaign.joint.PREVIOUS_INDEX)
    assert set(systems)=={str(c["case"]) for c in d["campaign"]}
    built={}
    for ci in sorted(map(int,systems)):
        assert systems[str(ci)]==old["acquisition"]["systems"][ci]
        built[ci]=campaign.joint.build(ci,previous)
    expected={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])}
    seen=set()
    for row in result["rows"]:
        cell,ri=row["cell"],row["replica"]
        assert (cell,ri) in expected and (cell,ri) not in seen
        seen.add((cell,ri))
        cfg=d["campaign"][cell]; ci=cfg["case"]
        assert row["case"]==ci and row["header_sha256"]==digest
        p,meta,vectors,op=built[ci]
        truth=meta["exact_span_root"]; w=meta["settings"]; scale=cfg["shots_per_setting_equivalent"]
        total=w*scale; pilot=row["pilot"]; ps=pilot["shots"]
        seeds=[campaign.seed(d,cell,ri,s) for s in range(6)]
        assert len(set(seeds))==6 and pilot["seed"]==seeds[0]
        assert pilot["counts"]==[scale//2]*w and ps==sum(pilot["counts"])
        candidates=row["candidates"]; labels=[c["label"] for c in candidates]
        unavailable=[x[0] for x in row["unavailable"]]
        assert sorted(labels+unavailable)==["anchor","joint","raw"]
        ids={}; quantities={}
        for c in candidates:
            label=c["label"]; coeff=decode_exact(c["coefficients"]); frame=decode_exact(c["frame"])
            assert coeff.shape==(meta["rank"],) and frame.shape==(meta["rank"],c["rank"])
            assert 1<=c["rank"]<=meta["rank"] and np.all(np.isfinite(coeff)) and np.all(np.isfinite(frame))
            assert np.linalg.norm(frame@np.linalg.lstsq(frame,coeff,rcond=None)[0]-coeff)<1e-8
            if label=="anchor":
                assert c["rank"]==1 and np.allclose(coeff[1:],0)
            span=campaign.joint.assess(frame,vectors,op)
            fixed=campaign.joint.assess(coeff[:,None],vectors,op)
            assert abs(span-c["exact_selected_root"])<1e-8 and abs(fixed-c["exact_fixed_quotient"])<1e-8
            assert truth-1e-8<=span<=fixed+1e-8
            h=quadratic_functional(p.bank,p.session.indices,coeff,"element")
            s=quadratic_functional(p.bank,p.session.indices,coeff,"overlap")
            shift=c["pilot_estimate"]; assert math.isfinite(shift)
            residual=h-WordFunctional({key:shift*v for key,v in s.coefficients.items()},shift*s.constant)
            # Bind the recorded identity to the recorded contents, not only
            # the family and plan digests built from it.
            assert direction_identity(label,coeff,frame,shift,residual,s)==c["identity"]
            ids[label]=c["identity"]
            quantities[label]=(residual,s,shift)
        family=_digest(["frozen_directions.v1",p.cache_identity,p.reference_identity,pilot["identity"],
                           seeds[0],ps,[ids[x] for x in labels],row["unavailable"]])
        assert family==row["family_identity"]
        assert set(row["arms"])==set(d["arms"])
        def audit(r,labs,stream,shots,prior,excluded,obs,stage,selection=None):
            check_receipt(r,labels=labs,seed=seeds[stream],shots=shots,prior=prior,excluded=excluded,
                          observations=obs,family_identity=family,ids=ids,quantities=quantities,
                          provider=p,d=d,stage=stage,selection=selection)
        used=[pilot["identity"]]
        for i,label in enumerate(("raw","joint","anchor"),1):
            arm=row["arms"][label]
            assert arm["validation"] is None
            if label not in labels:
                assert arm=={"status":"direction_unavailable","selected":None,"validation":None,
                             "endpoint":None,"total_shots":ps}
                continue
            end=arm["endpoint"]
            audit(end,[label],i,total-ps,ps,[seeds[0]],[pilot["identity"]],"final")
            assert arm["selected"]==label and arm["status"]==end["estimates"][0]["status"]
            assert arm["total_shots"]==total
            used.append(end["observation_identity"])
        arm=row["arms"]["portfolio"]; val,end=arm["validation"],arm["endpoint"]
        if not labels:
            assert val is None and end is None and arm["selected"] is None and arm["total_shots"]==ps
        else:
            audit(val,labels,4,total//5,ps,[seeds[0]],[pilot["identity"]],"validation")
            used.append(val["observation_identity"])
            resolved=[x for x in val["estimates"] if x["interval"] is not None]
            if not resolved:
                assert arm["status"]=="validation_unresolved" and arm["selected"] is None and end is None
                assert arm["total_shots"]==ps+val["shots"]
            else:
                winner=min(resolved,key=lambda x:(x["interval"][1],x["label"]))["label"]
                assert arm["selected"]==winner
                audit(end,[winner],5,total-ps-val["shots"],ps+val["shots"],
                      [seeds[0],seeds[4]],[pilot["identity"],val["observation_identity"]],
                      "final",val["plan_identity"])
                assert arm["status"]==end["estimates"][0]["status"] and arm["total_shots"]==total
                used.append(end["observation_identity"])
        assert len(used)==len(set(used))
        assert row["actual_shared_pilot_shots"]==ps+sum(
            x["shots"] for a in row["arms"].values() for x in (a["validation"],a["endpoint"]) if x is not None)
    assert seen==expected and len(seen)==160
    assert numeric_equal(campaign.summarize(result["rows"],systems,d),result["summary"])
    # The declared paired comparison on jointly resolved families. The frozen
    # record predates its summary field, so it is derived from the audited
    # rows; a record that carries it must agree.
    paired=campaign.paired_summary(result["rows"],systems,d)
    if "paired_summary" in result:
        assert numeric_equal(paired,result["paired_summary"])
    print("frozen-direction audit: all 160 families / 640 arms, exact targets, direction identities, "
          "seeds, intervals and costs verified")
    print("paired comparison on jointly resolved families (median |endpoint - exact quotient| / "
          "|endpoint - bank root|, mHa):")
    for cell in paired:
        arms="; ".join(f"{name} {fmt(a['median_endpoint_abs_error_mHa'])}/{fmt(a['median_full_discrepancy_mHa'])}"
                       for name,a in cell["arms"].items())
        print(f"  {cell['case']} x{cell['shots_per_setting_equivalent']}: "
              f"{cell['jointly_resolved']}/{cell['attempts']} jointly resolved; {arms}")
    return paired


def fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    check(parser.parse_args().record)
