"""Validate the paired joint-span screen's compact record and exact assessments.

This is a census/cost/target-scope and independent exact selected-root audit;
it does not replay every measured histogram or claim calibrated coverage.
"""
from __future__ import annotations

import argparse
import hashlib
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

RESULT = ROOT/"docs/restart/joint_span_validation_reviewed_results.json.gz"
REVIEWED_SOURCE_COMMIT = "f124e1681cd57716b993b3289c0daf0d260ac1d1"


def check_bound_inputs(source, paths, *, root=ROOT):
    """Do not substitute edited live declarations for verified historic blobs."""
    for path in paths:
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==source["sha256"][path], path


def check_streams_and_schedule(row, meta, d, cumulative, method):
    """Bind every actual request/look to its child stream and scheduled budget."""
    requests=row["requests"]
    confirmed=[r for r in requests if r["status"]=="confirmed"]
    looks=row["looks"]
    w=meta["settings"]
    budgets=[w*cumulative[0]]+[w*(b-a) for a,b in zip(cumulative,cumulative[1:])]
    assert len(requests)<=len(budgets)
    assert requests[:len(confirmed)]==confirmed
    assert len(requests)-len(confirmed)<=1
    if row["status"]!="failed":
        assert len(confirmed)==len(requests)==len(looks) and looks
        assert all(l["stopped"]==(i==len(looks)-1) for i,l in enumerate(looks))
    if row["status"]=="schedule_exhausted":
        assert len(requests)==len(confirmed)==len(budgets), "missing scheduled round"
    for i,request in enumerate(requests):
        child=int(np.random.SeedSequence([row["measurement_seed"],0x53414D50,i])
                  .generate_state(1,np.uint64)[0])
        assert request["look"]==i and request["seed"]==child, "request child seed"
        assert request["status"] in {"confirmed","unconfirmed"}
        assert len(request["counts"])==w and all(type(n) is int and n>=0 for n in request["counts"])
        assert request["requested_shots"]==sum(request["counts"])==budgets[i], "incremental round budget"
        if i==0:
            assert request["counts"]==[cumulative[0]]*w
    assert len({r["seed"] for r in requests})==len(requests)
    assert sum(r["requested_shots"] for r in confirmed)==row["shots"]
    assert [r["observation_identity"] for r in confirmed]==row["observation_ids"]
    assert row["circuits"]==sum(sum(x>0 for x in r["counts"]) for r in confirmed)
    assert len(looks)<=row["measured_solves"]<=len(confirmed)
    minimum=maximum=0
    for i,look in enumerate(looks):
        assert look["look"]==i and look["shots"]==sum(r["requested_shots"] for r in confirmed[:i+1])
        should_bootstrap=look["energy"] is not None and (
            method!="joint" or look.get("joint_span",{}).get("status")=="full_span")
        assert ("bootstrap_seed" in look)==should_bootstrap
        if should_bootstrap:
            child=int(np.random.SeedSequence([row["bootstrap_seed"],i,0x4653])
                      .generate_state(1,np.uint64)[0])
            assert look["bootstrap_seed"]==child, "bootstrap child seed"
            assert look["bootstrap_requested"]==d["bootstrap_replicas"]
            done=look["bootstrap_completed"]
            assert type(done) is int and 0<=done<=d["bootstrap_replicas"]
            if "bootstrap_failure" not in look:
                assert done==d["bootstrap_replicas"]
            minimum+=done
            maximum+=min(d["bootstrap_replicas"],done+int("bootstrap_failure" in look))
        else:
            assert "bootstrap_requested" not in look and look.get("bootstrap_completed",0)==0
    assert minimum<=row["bootstrap_solves"]<=maximum
    return confirmed


def check_joint_look(look, meta, arm):
    if "joint_span" not in look:
        assert "solve_failure" in look
        return
    diag=look["joint_span"]
    assert diag["required_rank"]==meta["rank"]
    assert diag["max_error"]==arm["max_error_Ha"]
    assert diag["sigma_multiplier"]==arm["sigma_multiplier"], "sigma multiplier differs from declaration"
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
    assert result["schema"]=="clifford_qc.joint_span_validation_results.v2"
    assert result["source"]["commit"]==REVIEWED_SOURCE_COMMIT
    verify_source(result["source"])
    amend=campaign.amendment()
    paths=set(amend["frozen_sha256"]) | {campaign.DECL,campaign.fixed.DECL,
                campaign.fixed.previous.DECLARATION,campaign.AMENDMENT,campaign.PREVIOUS_INDEX}
    check_bound_inputs(result["source"],paths)
    d=campaign.declaration()
    previous=campaign.fixed.declaration()
    assert result["declaration"]==d and result["source"]["environment"]==amend["environment"]
    assert result["amendment"]==amend
    digest=campaign.header_digest({k:result[k] for k in ("source","declaration","amendment","systems")})
    assert result["header_sha256"]==digest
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
        assert row["header_sha256"]==digest
        meta=systems[str(ci)]
        assert row["measurement_seed"]==campaign.seed(d,ci,ri,0)
        assert row["bootstrap_seed"]==campaign.seed(d,ci,ri,1)
        assert row["status"] in {"failed","schedule_exhausted","target_met"}
        confirmed=check_streams_and_schedule(row,meta,d,
                   previous["cases"][ci]["cumulative_shots_per_setting"],arms[arm]["method"])
        if confirmed:
            assert pilots.setdefault((ci,ri),confirmed[0]["observation_identity"])==confirmed[0]["observation_identity"]
            assert confirmed[0]["counts"]==[previous["cases"][ci]["cumulative_shots_per_setting"][0]]*meta["settings"]
        assert row["shots"]<=meta["settings"]*previous["cases"][ci]["cumulative_shots_per_setting"][-1]
        rank=row["rank"]
        assert type(rank) is int and 0<=rank<=meta["rank"]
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
                check_joint_look(look,meta,arms[arm])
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
