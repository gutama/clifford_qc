"""Corruptions that must fail the stretched-H2O split-endpoint audit."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("scipy")
from benchmarks import check_h2o_split_endpoint as audit


@pytest.fixture(scope="module")
def saved(full_git_history):
    if not audit.RESULT.exists():
        pytest.skip("h2o split-endpoint result record not yet generated")
    real_load = audit.campaign.baseline.framework.load_record
    rec = real_load(audit.RESULT)
    hist_path = audit.RESULT.parent / rec["pilot_histograms"]["path"]
    hist = real_load(hist_path)
    return rec, hist, hist_path


@pytest.fixture
def record(saved, monkeypatch):
    rec, hist, hist_path = saved
    real_load = audit.campaign.baseline.framework.load_record

    def _load(path):
        p = audit.Path(path)
        if p == audit.RESULT:
            return rec
        if p == hist_path:
            return hist
        return real_load(path)

    monkeypatch.setattr(audit.campaign.baseline.framework, "load_record", _load)
    return rec


def test_registered_record_passes_audit(record):
    result = audit.check(verbose=False)
    assert result["families"] == 32
    assert result["physical_shots"] <= 64_002_048


def test_rewritten_declaration_rejected(record, tmp_path, monkeypatch):
    d = audit.campaign.declaration()
    d["decision"]["practical_reduction_fraction"] = 0.99
    path = tmp_path / audit.campaign.DECL
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(d))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit.campaign, "ROOT", tmp_path)
    monkeypatch.setitem(record, "declaration", d)
    summary = audit.campaign.summarize(record["rows"], record["system"], d)
    monkeypatch.setitem(record, "summary", summary)
    with pytest.raises(AssertionError, match="declaration differs"):
        audit.check(verbose=False)


def test_corrupted_histogram_digest_rejected(record, monkeypatch):
    bad = {**record["pilot_histograms"], "sha256": "0" * 64}
    monkeypatch.setitem(record, "pilot_histograms", bad)
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        audit.check(verbose=False)


def test_reused_seed_across_families_rejected(record, monkeypatch):
    first, second = record["rows"][:2]
    monkeypatch.setitem(second, "seeds", first["seeds"])
    seed = audit.campaign.baseline.seed
    monkeypatch.setattr(audit.campaign.baseline, "seed", lambda d, r, s: seed(d, 0, s))
    with pytest.raises(AssertionError, match="reused seed"):
        audit.check(verbose=False)


def test_noninteger_counts_rejected(record, monkeypatch):
    row = record["rows"][0]
    counts = row["stage2_direction"]["counts"].copy()
    counts[0] = float(counts[0])
    monkeypatch.setitem(row["stage2_direction"], "counts", counts)
    with pytest.raises(AssertionError, match="non-integer"):
        audit.check(verbose=False)


def test_solver_failure_counts_as_loss_in_paired_compare():
    base = [
        {"endpoint_error": 15.0, "bank_error": 20.0},
        {"endpoint_error": 12.0, "bank_error": 18.0},
    ]
    cand = [
        {"endpoint_error": None, "bank_error": None},
        {"endpoint_error": 8.0, "bank_error": 14.0},
    ]
    comp = audit.campaign.compare(base, cand, "endpoint_error")
    assert comp["wins"] == 1 and comp["losses"] == 1 and comp["paired_available"] == 1
