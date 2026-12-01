"""Validate the paired joint-span screen's compact record and exact assessments.

This is a census/cost/target-scope and independent exact selected-root audit;
it does not replay every measured histogram or claim calibrated coverage.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from benchmarks import run_joint_span_validation as campaign
from benchmarks.check_finite_shot_validation import numeric_equal, verify_source
from clifford_qc.backends import SectorStatevectorBackend
from clifford_qc.models.fcidump import model_from_fcidump

RESULT = ROOT/"docs/restart/joint_span_validation_results.json.gz"
DECLARATION_COMMIT = "123fbf4a61e428504859cb4def25cee0e4c5af78"


def assessment(ci, meta, previous):
    case = previous["cases"][ci]
    parents = {c["name"]:c for c in campaign.fixed.previous.declaration()["cases"]}
    parent = parents[case["parent"]]
    model = model_from_fcidump(campaign.fixed.previous.active_integrals(
        {**parent, "frozen_doubly_occupied":case["core"], "active_orbitals":case["active"]}))
    sector = SectorStatevectorBackend(meta["n"],meta["electrons"],0)
    operator = sector.operator(model.hamiltonian)
    psi=np.zeros(sector.dimension,complex)
    psi[[sector.index_of(b) for b in meta["determinants"]]]=[complex(*z) for z in meta["amplitudes"]]
    assert np.isclose(np.linalg.norm(psi),1.)
    vectors = np.column_stack([psi] + [
        psi*(1-2*((sector.basis >> (meta["n"]-1-int(label[1:]))) & 1).astype(float))
        for label in meta["generators"][1:]])
    truth = campaign.assess(np.eye(meta["rank"]),vectors,operator)
    assert abs(truth-meta["exact_span_root"])<1e-8
    return vectors,operator


def check(path=RESULT):
    result=campaign.framework.load_record(path)
    d=campaign.declaration()
    previous=campaign.fixed.declaration()
    assert result["schema"]=="clifford_qc.joint_span_validation_results.v1"
    assert result["declaration"]==d and result["source"]["environment"]==d["environment"]
    assert result["source"]["commit"]==DECLARATION_COMMIT
    verify_source(result["source"])
    old=campaign.framework.load_record(ROOT/"docs/restart/finite_shot_validation_index.json.gz")
    systems=result["systems"]
    assert set(systems)=={str(ci) for ci in d["cases"]}
    assessments={}
    for ci in d["cases"]:
        # These are exactly the same declared preparations, operators, plans
        # and exact targets as the preceding source-bound campaign.
        assert systems[str(ci)]==old["acquisition"]["systems"][ci]
        assessments[ci]=assessment(ci,systems[str(ci)],previous)
    arms={arm["key"]:arm for arm in d["arms"]}
    expected={(ci,ri,arm) for ci in d["cases"] for ri in range(d["replicas_per_case_arm"]) for arm in arms}
    seen,pilots=set(),{}
    for row in result["rows"]:
        ci,ri,arm=row["case"],row["replica"],row["arm"]
        key=(ci,ri,arm)
        assert key in expected and key not in seen
        seen.add(key)
        meta=systems[str(ci)]
        assert row["measurement_seed"]==campaign.seed(d,ci,ri,0)
        assert row["bootstrap_seed"]==campaign.seed(d,ci,ri,1)
        confirmed=[r for r in row["requests"] if r["status"]=="confirmed"]
        assert sum(r["requested_shots"] for r in confirmed)==row["shots"]
        assert [r["observation_identity"] for r in confirmed]==row["observation_ids"]
        assert all(len(r["counts"])==meta["settings"] and sum(r["counts"])==r["requested_shots"]
                   for r in row["requests"])
        assert row["circuits"]==sum(sum(x>0 for x in r["counts"]) for r in confirmed)
        if confirmed:
            assert pilots.setdefault((ci,ri),confirmed[0]["observation_identity"])==confirmed[0]["observation_identity"]
            assert confirmed[0]["counts"]==[previous["cases"][ci]["cumulative_shots_per_setting"][0]]*meta["settings"]
        assert row["shots"]<=meta["settings"]*previous["cases"][ci]["cumulative_shots_per_setting"][-1]
        rank=row["rank"]
        assert type(rank) is int and 0<=rank<=meta["rank"]
        assert row["status"] in {"failed","schedule_exhausted","target_met"}
        if not rank:
            assert row["target_scope"]=="none" and row["status"]=="failed"
            assert row["estimate"] is None and row["exact_selected_root"] is None and row["coefficients"] is None
        else:
            assert row["status"]!="failed"
            assert row["target_scope"]==("full_span" if rank==meta["rank"] else "selected_reduced_span")
            coeff=np.asarray(row["coefficients"])
            assert coeff.shape==(meta["rank"],rank,2) and np.all(np.isfinite(coeff))
            exact=campaign.assess(coeff[...,0]+1j*coeff[...,1],*assessments[ci])
            assert abs(exact-row["exact_selected_root"])<1e-8
            assert exact>=meta["exact_span_root"]-1e-8
            if rank==meta["rank"]:
                assert abs(exact-meta["exact_span_root"])<1e-8
            terminal=row["looks"][-1]
            assert np.isfinite(row["estimate"]) and row["estimate"]==terminal["energy"]
            assert terminal["retained_rank"]==rank
            cs=terminal["confidence_sequence"]
            original=row["unshifted_anytime"]
            assert cs["status"]==original["status"]
            if original["interval"] is not None:
                a,b=cs["interval"],original["interval"]
                assert np.isclose(a["estimate"],b["estimate"]) and a["delta"]==b["delta"]
                assert a["upper"]-a["lower"]<=b["upper"]-b["lower"]+1e-9
        if row["status"]=="target_met":
            terminal=row["looks"][-1]
            assert rank==meta["rank"] and terminal["rank_guard"]["passed"]
            assert terminal["std_error"]<=previous["target_std_error_Ha"]
            assert terminal["bootstrap_completed"]==d["bootstrap_replicas"]
        if arm=="joint_targeted":
            for look in row["looks"]:
                if "joint_span" not in look:
                    assert "solve_failure" in look
                    continue
                diag=look["joint_span"]
                assert diag["required_rank"]==meta["rank"]
                assert diag["max_error"]==arms[arm]["max_error_Ha"]
                assert diag["unresolved_modes"]==meta["rank"]-diag["retained_rank"]
                admitted=[c for c in diag["candidates"] if c["accepted"]]
                assert len(admitted)==int(diag["retained_rank"]>0)
                if admitted:
                    assert admitted[0]["rank"]==diag["retained_rank"]
                    assert admitted[0]["risk_score"]<=diag["max_error"]
                    assert admitted[0]["overlap_lower_margin"]>0
                if diag["status"]!="full_span":
                    assert look.get("bootstrap_completed",0)==0
                    assert not look.get("rank_guard",{}).get("passed",False)
    assert seen==expected and len(seen)==192
    assert numeric_equal(campaign.summarize(result["rows"],systems,d),result["summary"])
    print("joint-span validation: all 192 attempts, costs, exact selected roots and scope guards verified")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",type=Path,default=RESULT)
    a=p.parse_args()
    check(a.record)


if __name__=="__main__":
    main()
