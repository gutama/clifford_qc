"""Evidence integrity of the review-amended joint-span campaign."""
from copy import deepcopy
import hashlib

import pytest

pytest.importorskip("scipy")
from benchmarks import check_joint_span_validation as checker
from benchmarks import run_joint_span_validation as campaign


def test_checkpoint_requires_original_header_and_matching_row(tmp_path):
    header={"source":{"commit":"a"},"declaration":{"seed":1},"systems":{"0":{"rank":2}}}
    folder=tmp_path/"orphan"
    folder.mkdir()
    row={"case":0,"replica":0,"arm":"joint_targeted"}
    campaign.framework.write_record(folder/"0-000-joint_targeted.json.gz",row)
    with pytest.raises(ValueError,match="without their original header"):
        campaign.prepare_checkpoint(folder,header)
    assert not (folder/"header.json.gz").exists()
    clean=tmp_path/"clean"
    digest=campaign.prepare_checkpoint(clean,header)
    assert campaign.prepare_checkpoint(clean,header)==digest
    with pytest.raises(ValueError,match="incompatible checkpoint header"):
        campaign.prepare_checkpoint(clean,{**header,"source":{"commit":"b"}})
    with pytest.raises(ValueError,match="header identity"):
        campaign.validate_checkpoint_row(row,0,0,"joint_targeted",digest)
    bound={**row,"header_sha256":digest}
    campaign.validate_checkpoint_row(bound,0,0,"joint_targeted",digest)
    with pytest.raises(ValueError,match="header identity"):
        campaign.validate_checkpoint_row(bound,0,0,"joint_targeted","other")


def test_live_declaration_must_match_verified_hash(tmp_path):
    path=tmp_path/"declaration.json"
    path.write_text('{"seed":1}')
    source={"sha256":{"declaration.json":hashlib.sha256(path.read_bytes()).hexdigest()}}
    checker.check_bound_inputs(source,["declaration.json"],root=tmp_path)
    path.write_text('{"seed":2}')
    with pytest.raises(AssertionError,match="declaration.json"):
        checker.check_bound_inputs(source,["declaration.json"],root=tmp_path)


@pytest.fixture
def original():
    record=campaign.framework.load_record(campaign.ROOT/"docs/restart/joint_span_validation_results.json.gz")
    return record,campaign.fixed.declaration()


@pytest.mark.parametrize("field",["request_seed","bootstrap_seed"])
def test_child_seed_streams_are_checked(original,field):
    record,previous=original
    row=deepcopy(next(r for r in record["rows"] if r["arm"]=="targeted_raw" and r["case"]==0))
    meta=record["systems"][str(row["case"])]
    inputs=(meta,record["declaration"],previous["cases"][row["case"]]["cumulative_shots_per_setting"],"raw")
    checker.check_streams_and_schedule(row,*inputs)
    if field=="request_seed":
        row["requests"][0]["seed"]+=1
    else:
        next(l for l in row["looks"] if "bootstrap_seed" in l)["bootstrap_seed"]+=1
    with pytest.raises(AssertionError,match="child seed"):
        checker.check_streams_and_schedule(row,*inputs)


@pytest.mark.parametrize("mutation",["omit_round","undersize_round"])
def test_schedule_exhausted_requires_exact_rounds(original,mutation):
    record,previous=original
    row=deepcopy(next(r for r in record["rows"] if r["arm"]=="joint_targeted" and
                      r["status"]=="schedule_exhausted" and r["case"]==2))
    meta=record["systems"][str(row["case"])]
    inputs=(meta,record["declaration"],previous["cases"][row["case"]]["cumulative_shots_per_setting"],"joint")
    checker.check_streams_and_schedule(row,*inputs)
    if mutation=="omit_round":
        dropped=row["requests"].pop()
        row["shots"]-=dropped["requested_shots"]
        row["circuits"]-=sum(n>0 for n in dropped["counts"])
        row["observation_ids"].pop()
        row["looks"].pop()
        row["looks"][-1]["stopped"]=True
        row["measured_solves"]-=1
        match="missing scheduled round"
    else:
        request=row["requests"][-1]
        index=next(i for i,c in enumerate(request["counts"]) if c>1)
        request["counts"][index]-=1
        request["requested_shots"]-=1
        row["shots"]-=1
        row["looks"][-1]["shots"]-=1
        match="incremental round budget"
    with pytest.raises(AssertionError,match=match):
        checker.check_streams_and_schedule(row,*inputs)


def test_joint_sigma_multiplier_is_bound(original):
    record,_=original
    row=next(r for r in record["rows"] if r["arm"]=="joint_targeted")
    look=deepcopy(next(l for l in row["looks"] if "joint_span" in l))
    meta=record["systems"][str(row["case"])]
    arm=next(a for a in record["declaration"]["arms"] if a["key"]=="joint_targeted")
    checker.check_joint_look(look,meta,arm)
    look["joint_span"]["sigma_multiplier"]+=1
    with pytest.raises(AssertionError,match="sigma multiplier"):
        checker.check_joint_look(look,meta,arm)
