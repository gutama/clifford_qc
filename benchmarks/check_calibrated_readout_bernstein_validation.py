"""Audit the fresh same-histogram covariance-bound comparison."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from benchmarks import run_calibrated_readout_bernstein_validation as campaign
from benchmarks.check_calibrated_readout_validation import candidate_bank,verify_eval,scale
from benchmarks.check_finite_shot_validation import numeric_equal,verify_source
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration,functional_identity
from clifford_qc.reference_states import _digest

SOURCE="a538df65c1bba96dde7f729f0983d8e95a884ff4"
RESULT=ROOT/"docs/restart/calibrated_readout_bernstein_results.json.gz"


def check(path=RESULT):
    result=campaign.joint.framework.load_record(path)
    d=campaign.declaration(); earlier=campaign.prior.declaration(); previous=campaign.joint.fixed.declaration()
    assert result["schema"]=="clifford_qc.calibrated_readout_bernstein_results.v1"
    assert result["source"]["commit"]==SOURCE and result["source"]["environment"]==d["environment"]
    assert result["declaration"]==d
    verify_source(result["source"])
    header=campaign.joint.header_digest({k:result[k] for k in ("source","declaration","systems")})
    assert result["header_sha256"]==header
    systems={}
    for cfg in d["campaign"]:
        key=campaign.prior.key(cfg)
        if key not in systems:
            systems[key]=campaign.prior.build(cfg,previous,earlier)
            assert numeric_equal(systems[key][1],result["systems"][key])
    seen=set()
    for row in result["rows"]:
        cell,replica=row["cell"],row["replica"]
        assert (cell,replica) not in seen and 0<=replica<d["campaign"][cell]["replicas"]
        seen.add((cell,replica))
        cfg=d["campaign"][cell]; key=campaign.prior.key(cfg)
        p,meta,vectors,op,_,gate=systems[key]
        assert row["case"]==key and row["header_sha256"]==header
        seed=lambda s:campaign.prior.frozen.seed(d,cell,replica,s)
        total=meta["settings"]*cfg["shots_per_setting_equivalent"]
        c=row["calibration"]
        cal=ReadoutCalibration(c["reference_identity"],c["seed"],tuple(c["zero_errors"]),tuple(c["one_errors"]),
                c["zero_shots"],c["one_shots"],c["delta"],c["minimum_determinant"])
        assert cal.identity==c["identity"] and cal.reference_identity==p.reference_identity and cal.seed==seed(0)
        assert cal.zero_shots==cal.one_shots==max(2000,total//20) and c["shots"]==cal.shots
        pilot=row["pilot"]; ps=int((total-cal.shots)*.5)//meta["settings"]*meta["settings"]
        assert pilot["seed"]==seed(1) and pilot["shots"]==ps
        prior=ps; seeds=[seed(1)]; ids=[pilot["identity"]]
        v=row["validation"]
        if v:
            assert v["seed"]==seed(2) and v["shots"]==int((total-cal.shots)*.1)
            prior+=v["shots"]; seeds.append(seed(2));ids.append(v["identity"])
        if row["selected"] is None:
            assert row["comparisons"]=={} and row["plan"] is None and row["total_shots"]==prior+cal.shots
            continue
        c=candidate_bank([row["selected"]],p,meta,vectors,op)[row["selected"]["label"]]
        both=row["comparisons"]; assert set(both)=={"hoeffding","bernstein"}
        h,b=both["hoeffding"],both["bernstein"]; plan=row["plan"]
        shift=h["endpoint"]["shift"]
        targets=(c.residual-scale(c.denominator,shift-c.shift),c.denominator)
        budget=0 if all(x.is_deterministic for x in targets) else total-prior-cal.shots
        verify_eval(plan,h["evaluation"],provider=p,targets=targets,policy={"split":True},cal=cal,
            gate=gate,seed=seed(3),prior_seeds=seeds,prior_ids=ids,
            prior_shots=prior,budget=budget,d=earlier,allocation="protected")
        assert row["total_shots"]==prior+cal.shots+budget
        eb=b["evaluation"]; eh=h["evaluation"]
        assert h["plan_identity"]==plan["identity"]==eh["plan_identity"]
        assert b["plan_identity"]==eb["plan_identity"]==_digest(["readout_plan.v1",p.reference_identity,
                    cal.identity,functional_identity(targets),plan["circuit_identity"],plan["counts"],
                    plan["split_identity"],seeds,ids,prior,earlier["delta"],plan["gate_bias"],
                    "protected","fixed","bernstein"])
        assert all(eb[k]==eh[k] for k in ("observation_identity","seed","shots","prior_shots",
             "calibration_shots","means","covariance","shot_covariance","calibration_covariance",
             "calibration_radii","gate_radii","scope"))
        remaining=earlier["delta"]-cal.delta
        factor=math.sqrt(math.log(4*2/remaining)/math.log(2*2/remaining))
        assert np.all(np.array(eb["shot_radii"])<=factor*np.array(eh["shot_radii"])+1e-10)
        for record in both.values():
            e=record["evaluation"]; end=record["endpoint"]
            means=np.asarray(e["means"]); cov=np.asarray(e["covariance"])
            radii=sum(np.asarray(e[k]) for k in ("shot_radii","calibration_radii","gate_radii"))
            interval=np.column_stack((means-radii,means+radii))
            assert np.all(radii>=0) and np.allclose(interval,e["intervals"])
            r,s=means; ri,si=interval
            raw=shift+r/s if s else None
            assert numeric_equal(raw,end["raw_ratio"]) and end["direction_identity"]==c.identity
            assert numeric_equal(shift,end["shift"]) and numeric_equal(si.tolist(),end["denominator_interval"])
            bounded=si[0]>.05
            point=bounded or s-1.645*math.sqrt(max(0.,cov[1,1]))>.05
            assert end["status"]==("resolved" if bounded else "point_only" if point else "denominator_unresolved")
            assert numeric_equal(raw if point else None,end["estimate"])
            if bounded:
                corners=[shift+a/b for a in ri for b in si]
                assert numeric_equal([min(corners),max(corners)],end["interval"])
            else:
                assert end["interval"] is None
    assert seen=={(i,r) for i,c in enumerate(d["campaign"]) for r in range(c["replicas"])} and len(seen)==152
    assert numeric_equal(campaign.summarize(result["rows"],d),result["summary"])
    print("covariance-bound audit: 152 fresh matched endpoints, exact targets, same histograms, costs and bounds verified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",type=Path,default=RESULT)
    check(parser.parse_args().record)
