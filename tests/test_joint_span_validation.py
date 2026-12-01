"""Evidence integrity of the review-amended joint-span campaign."""
import pytest

pytest.importorskip("scipy")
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
