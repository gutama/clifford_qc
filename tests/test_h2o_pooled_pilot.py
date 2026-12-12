"""Corruptions that must fail the pooled H2O audit even with plausible summaries."""
import json

import pytest

pytest.importorskip("scipy")
from benchmarks import check_h2o_pooled_pilot as audit


@pytest.fixture(scope="module")
def saved(full_git_history):
    return audit.campaign.baseline.framework.load_record(audit.RESULT)


@pytest.fixture
def record(saved, monkeypatch):
    # Each test replaces fields through monkeypatch so the full record is read once.
    monkeypatch.setattr(audit.campaign.baseline.framework, "load_record", lambda path: saved)
    return saved


def test_registered_decision_is_reproduced(record):
    result = audit.check(verbose=False)
    assert result["decision"]["outcome"] == "adopt"
    assert result["physical_shots"] == 96_002_048


def test_rewritten_declaration_and_matching_record_rejected(record, tmp_path, monkeypatch):
    d = audit.campaign.declaration()
    d["decision"]["alpha"] = 1e-12
    path = tmp_path / audit.campaign.DECL
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(d))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit.campaign, "ROOT", tmp_path)
    monkeypatch.setitem(record, "declaration", d)
    summary = audit.campaign.summarize(record["rows"], record["system"], d)
    assert summary["decision"]["outcome"] == "not_improved"
    monkeypatch.setitem(record, "summary", summary)
    with pytest.raises(AssertionError, match="declaration differs"):
        audit.check(verbose=False)


def test_duplicate_first_stage_with_matching_endpoint_priors(record, monkeypatch):
    first, second = record["rows"][:2]
    reused = first["stage1"]["observation"]
    monkeypatch.setitem(second["stage1"], "observation", reused)
    for arm in second["arms"].values():
        monkeypatch.setitem(arm["plan"], "prior_observations", [reused])
    with pytest.raises(AssertionError, match="reused observation"):
        audit.check(verbose=False)


def test_reused_seed_across_families(record, monkeypatch):
    first, second = record["rows"][:2]
    monkeypatch.setitem(second, "seeds", first["seeds"])
    seed = audit.campaign.baseline.seed
    monkeypatch.setattr(audit.campaign.baseline, "seed", lambda d, r, s: seed(d, 0, s))
    with pytest.raises(AssertionError, match="reused seed"):
        audit.check(verbose=False)


@pytest.mark.parametrize("field", ["stage1", "stage2", "endpoint"])
def test_noninteger_counts_rejected(record, field, monkeypatch):
    row = record["rows"][0]
    data, key = {
        "stage1": (row["stage1"], "plus"),
        "stage2": (row["stage2"]["direction"], "counts"),
        "endpoint": (row["arms"]["uniform"]["plan"], "counts"),
    }[field]
    # Preserve numerical equality, including every budget and summary.
    values = data[key].copy()
    values[0] = float(values[0])
    monkeypatch.setitem(data, key, values)
    with pytest.raises(AssertionError, match="non-integer"):
        audit.check(verbose=False)
