"""Verify pre-shot policy choices, exact frozen targets and physical budgets."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_auto_sampled_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal,verify_source
from benchmarks.check_frozen_direction_validation import decode_exact,direction_identity
from clifford_qc.measurement import ReadoutCalibration
from clifford_qc.measurement.functionals import quadratic_functional,WordFunctional
from clifford_qc.subspace import SampledAutoOptions,resolve_auto_sampled

SOURCE="2629572bed993fd894ac74e9279e2634720ab11a"
RESULT=ROOT/"docs/restart/auto_sampled_validation_results.json.gz"


def rule_table(p,budget,*,calibration,ideal_readout,gate,bias_weight=0.):
    """AUTO_SAMPLED.md's decision table, restated without the implementation.

    Literal guards from the documented table (16 generators, 64 MiB score
    covariance, 2,048 words, 16,384 alternate readers, four shots per
    setting, Bernstein at <=4 qubits, <=16 settings and <=2 generators).
    """
    settings=p.plan.settings; w=len(settings); m=len(p.bank)
    assigned=[len(s.assigned_word_codes) for s in settings]
    readable=[len(s.readouts) for s in settings]
    words=sum(assigned); overlap=sum(readable)-words
    cost=calibration.shots if calibration else 0
    for guard,reason in ((not w,"deterministic_bank"),
                         (budget-cost<4*w,"insufficient_independent_stage_budget"),
                         (m>16 or 8*sum(a*a for a in assigned)>64*2**20,
                          "auto_dense_covariance_resource_guard")):
        if guard:
            return {"effective_policy":"legacy","reasons":[reason]}
    target=gate if (ideal_readout or calibration is not None) else None
    reasons=["reference_bound_product_calibration" if calibration is not None else
             "declared_ideal_assignment" if ideal_readout else "uncalibrated_observed_targets"]
    if target is None:
        reasons.append("ideal_target_not_established")
    zero=target is not None and all(v==0 for v in target.values())
    robust=bool(bias_weight) and target is not None and not zero
    fits=words<=2048 and overlap<=16384 and 8*sum(r*r for r in readable)<=64*2**20
    split=(zero or robust) and overlap>0 and fits
    reasons.append("declared_gate_envelope_bias_aware_split" if split and robust else
                   "declared_zero_gate_bias_overlapping_readers" if split else
                   "unknown_or_nonzero_bias_assigned_only" if not (zero or robust) else
                   "no_overlapping_readers" if overlap<=0 else "split_resource_guard_assigned_only")
    bound="bernstein" if p.bank.n<=4 and w<=16 and m<=2 else "hoeffding"
    reasons.append("compact_covariance_bound" if bound=="bernstein" else "general_hoeffding_bound")
    return {"effective_policy":"auto","reasons":reasons,"split":split,"confidence_bound":bound,
            "calibration_used":calibration is not None,"ideal_target_declared":target is not None,
            "total_budget":budget,"pilot_fraction":.5,"validation_fraction":.1,
            "endpoint_allocation":"protected"}


def check(path=RESULT):
    record=campaign.joint.framework.load_record(path)
    d=campaign.declaration(); earlier=campaign.prior.declaration(); previous=campaign.joint.fixed.declaration()
    assert record["schema"]=="clifford_qc.auto_sampled_results.v1"
    assert record["source"]["commit"]==SOURCE and record["source"]["environment"]==d["environment"]
    assert record["declaration"]==d
    verify_source(record["source"])
    digest=campaign.joint.header_digest({k:record[k] for k in ("source","declaration","systems")})
    assert digest==record["header_sha256"]
    built={}
    for cfg in d["campaign"]:
        key=campaign.prior.key(cfg)
        if key not in built:
            built[key]=campaign.prior.build(cfg,previous,earlier)
            assert numeric_equal(built[key][1],record["systems"][key])
    seen=set()
    for row in record["rows"]:
        i,r=row["cell"],row["replica"]; cfg=d["campaign"][i]
        assert (i,r) not in seen and 0<=r<cfg["replicas"]
        seen.add((i,r))
        key=campaign.prior.key(cfg); p,meta,vectors,op,sim,gate=built[key]
        assert row["case"]==key and row["header_sha256"]==digest
        budget=meta["settings"]*cfg["shots_per_setting_equivalent"]
        assert row["budget"]==budget
        seed=lambda s:campaign.prior.frozen.seed(d,i,r,s)
        cal=None
        c=row["calibration"]
        if sim is not None:
            cal=ReadoutCalibration(c["reference_identity"],c["seed"],tuple(c["zero_errors"]),tuple(c["one_errors"]),
                       c["zero_shots"],c["one_shots"],c["delta"],c["minimum_determinant"])
            assert cal.identity==c["identity"] and cal.reference_identity==p.reference_identity and cal.seed==seed(0)
            assert cal.zero_shots==cal.one_shots==max(2000,budget//20)
        else:
            assert c is None
        assert set(row["arms"])=={"declared_auto","unknown_auto","legacy"}
        ids=[]
        for stream,name in enumerate(("declared_auto","unknown_auto","legacy"),1):
            a=row["arms"][name]; m=a["measurement"]
            assert a["seed"]==m["seed"]==seed(stream)
            if name=="legacy":
                assert a["dispatch"] is None and a["endpoint"] is None and a["selected"] is None
                assert a["counts"]==[cfg["shots_per_setting_equivalent"]]*meta["settings"]
                assert m["shots"]==sum(a["counts"])==budget and m["circuits"]==meta["settings"]
                ids.append(a["observation_identity"])
                assert a["scope"]=="legacy_measured_pencil_root"
                continue
            declared=name=="declared_auto"
            cc=cal if declared else None
            opts=(SampledAutoOptions(ideal_readout=True,ideal_gates=True) if sim is None else
                  SampledAutoOptions(calibration=cal,gate_bias=gate)) if declared else None
            expected=asdict(resolve_auto_sampled(p,budget,auto_options=opts))
            expected["reasons"]=list(expected["reasons"])
            declared_gate=None
            if declared:
                declared_gate={s.key:0. for s in p.plan.settings} if sim is None else gate
            rule=rule_table(p,budget,calibration=cc,ideal_readout=declared and sim is None,
                            gate=declared_gate)
            # The record, the documented table and the implementation agree.
            assert a["dispatch"]==rule==expected and expected["effective_policy"]=="auto"
            assert expected["ideal_target_declared"]==declared and expected["calibration_used"]==bool(cc)
            assert not expected["split"] or (declared and cfg["noise"]!="combined")
            if name=="unknown_auto" or cfg["noise"]=="combined":
                assert not expected["split"]
            assert expected["confidence_bound"]==("bernstein" if meta["n"]<=4 and meta["settings"]<=16
                                                  and len(p.bank)<=2 else "hoeffding")
            ccost=cc.shots if cc else 0
            assert m["charged_calibration_shots"]==ccost and m["total_budget"]==budget
            assert m["shots"]==m["in_run_shots"]+ccost<=budget
            assert m["charged_calibration_circuits"]==(2 if cc else 0)
            assert m["circuits"]==m["in_run_circuits"]+m["charged_calibration_circuits"]
            requests=a["requests"]
            seeds=[int(np.random.SeedSequence([seed(stream),0x4155544f,j]).generate_state(1,np.uint64)[0])
                   for j in range(3)]
            assert requests and requests[0]["seed"]==seeds[0]
            ps=int((budget-ccost)*.5)//meta["settings"]
            assert requests[0]["counts"]==[ps]*meta["settings"]
            assert requests[0]["settings_identity"]==p.circuit_identity
            assert len({x["seed"] for x in requests})==len(requests)
            assert all(x["seed"] in seeds and x["requested_shots"]==sum(x["counts"])
                       for x in requests)
            valid=[x for x in requests if x["status"]=="confirmed"]
            failed=[x for x in requests if x["status"]!="confirmed"]
            assert sum(x["requested_shots"] for x in valid)==m["in_run_shots"]
            assert sum(len([n for n in x["counts"] if n]) for x in valid)==m["in_run_circuits"]
            assert m["physical_cost_complete"]==(not failed)
            assert m["unconfirmed_requested_shots"]==sum(x["requested_shots"] for x in failed)
            assert m["unused_budget"]==(None if failed else budget-m["shots"])
            ids.extend(x["observation_identity"] for x in valid)
            validation=[x for x in valid if x["seed"]==seeds[1]]
            assert (a["validation_shots"]==sum(x["requested_shots"] for x in validation)
                    or a["status"]=="sampled_auto_failed")
            assert a["validation_shots"]<=int((budget-ccost)*.1)
            c=a["selected"]; e=a["endpoint"]
            if e is None:
                assert a["value"] is None
                continue
            assert c is not None and requests[-1]["seed"]==seeds[2]
            assert a["scope"]==("ideal_word_targets_given_declared_gate_bounds" if declared else "observed_setting_targets")
            assert a["value"]==e["estimate"] and e["scope"]==a["scope"] and e["direction_identity"]==c["identity"]
            coef=decode_exact(c["coefficients"]); frame=decode_exact(c["frame"])
            assert abs(c["exact_fixed_quotient"]-campaign.joint.assess(coef[:,None],vectors,op))<1e-8
            assert abs(c["exact_selected_root"]-campaign.joint.assess(frame,vectors,op))<1e-8
            s=quadratic_functional(p.bank,p.session.indices,coef,"overlap")
            shift=c["pilot_shift"]
            h=quadratic_functional(p.bank,p.session.indices,coef,"element")-WordFunctional(
                    {w:shift*v for w,v in s.coefficients.items()},shift*s.constant)
            assert c["identity"]==direction_identity(c["label"],coef,frame,shift,h,s)
            assert a["status"]=="sampled_auto_"+e["status"]
            assert (e["status"]=="resolved")==(e["interval"] is not None)
            if e["status"]=="denominator_unresolved":
                assert e["estimate"] is None
            if e["interval"] is not None:
                assert e["denominator_interval"][0]>.05
            if expected["split"] is False:
                assert a["endpoint_split"]==0
        assert len(ids)==len(set(ids))
        assert row["physical_shots"]==sum(a["measurement"]["shots"] for a in row["arms"].values())
    assert seen=={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])} and len(seen)==96
    assert numeric_equal(campaign.summarize(record["rows"],record["systems"],d),record["summary"])
    print("auto dispatch audit: 96 families / 288 arms, scope, exact targets, seeds, guards and costs verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    check(parser.parse_args().record)
