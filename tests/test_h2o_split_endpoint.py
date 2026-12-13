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


@pytest.mark.parametrize("stage", ["stage1", "stage2_direction"])
def test_valid_shot_totals_cannot_hide_changed_histograms(record, saved, monkeypatch, stage):
    # The loader fixture supplies the changed contents behind a matching file digest.
    hist = saved[1]["rows"][0][stage]
    monkeypatch.setitem(hist, "histograms", [[0, n] for n in hist["counts"]])
    with pytest.raises(AssertionError, match="histogram/tally mismatch"):
        audit.check(verbose=False)


def test_joint_observation_digest_is_recomputed(record, saved, monkeypatch):
    for rows in (record["rows"], saved[1]["rows"]):
        monkeypatch.setitem(rows[0]["stage1"], "observation", "changed")
    for arm in record["rows"][0]["arms"].values():
        monkeypatch.setitem(arm["plan"], "prior_observations", ["changed"])
    with pytest.raises(AssertionError, match="histogram observation mismatch"):
        audit.check(verbose=False)


@pytest.mark.parametrize(("key", "bad"), [
    ("relative_residual", [1.0, 1.0]), ("relative_residual", [float("nan"), 0.0]),
    ("iterations", [1, 8001]), ("iterations", [1.5, 1]), ("iterations", [0]),
    ("dual_lower_bound", 1e12), ("dual_lower_bound", float("-inf")),
    ("relative_duality_gap", 1e-15), ("max_conservation_error", -1.0),
    ("max_conservation_error_before_repair", 1.0), ("alternate_readers", 20000),
])
def test_converged_flag_cannot_override_bad_solver_receipts(record, monkeypatch, key, bad):
    plan = record["rows"][0]["arms"]["split_regularized"]["plan"]
    monkeypatch.setitem(plan["split_diagnostics"], key, bad)
    with pytest.raises(AssertionError):
        audit.check(verbose=False)
