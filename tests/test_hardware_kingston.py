"""Independent offline verification of the archived IBM Kingston BeH2 hardware epochs."""

from __future__ import annotations

import csv
import gzip
import json
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("scipy")

from examples import beh2_ibm_hardware as runner
from paper_calibrated_subspace.check_hardware import ARCHIVE, SUMMARY, check


def test_kingston_hardware_archive_and_tables():
    ep1, ep2 = check(write=False)
    assert ep1["total_shots"] == 1_081_344
    assert ep2["total_shots"] == 909_312
    assert ep1["arms"]["raw"]["err_root_mha"] > ep1["arms"]["product"]["err_root_mha"]
    assert ep1["arms"]["product"]["err_root_mha"] > ep1["arms"]["trex"]["err_root_mha"]
    assert ep2["arms"]["product"]["covers_root_95"] is True
    assert ep2["arms"]["trex"]["covers_root_95"] is True
    assert abs(ep2["arms"]["product"]["err_root_mha"]) < 1.6
    assert abs(ep2["arms"]["trex"]["err_root_mha"]) < 1.6
    assert abs(ep2["ablation"]["q1_median:eff1"]["product"]["err_root_mha"]) < 0.2
    assert abs(ep2["ablation"]["q1_median:eff1"]["trex"]["err_root_mha"]) < 0.3
    assert ep2["usage"]["attributed_ru"] == 9.392467
    assert ep2["usage"]["unattributed_ru"] == 0.096309
    assert ep1["mask_sd_mha"] == pytest.approx(0.466940, abs=1e-6)
    assert ep2["mask_sd_mha"] == pytest.approx(0.283331, abs=1e-6)
    corrected = ep2["ablation"]["q1_median:eff1"]
    assert corrected["product"]["total_se_mha"] == pytest.approx(0.304714, abs=1e-6)
    assert corrected["trex"]["total_se_mha"] == pytest.approx(0.326170, abs=1e-6)


def test_kingston_summary_distinguishes_fixed_plan_gate_fits():
    with SUMMARY.open() as f:
        rows = list(csv.DictReader(f))
    scores = {(r["epoch"], r["fit"], r["arm"]): r for r in rows}
    assert len(scores) == len(rows) == 13
    for epoch in ("epoch1", "epoch2"):
        for arm in ("raw", "no_gate"):
            assert (epoch, "none", arm) in scores
    for epoch, fit, product, trex, mask_sd in (
        ("epoch1", "single_depth", 5.969067, 3.324935, 0.466940),
        ("epoch2", "single_depth", 0.962070, 1.207942, 0.283200),
        ("epoch2", "depth_one", -0.405349, -0.165366, 0.283331),
    ):
        for arm in ("product", "learned", "trex"):
            row = scores[epoch, fit, arm]
            expected = trex if arm == "trex" else product
            assert float(row["err_root_mha"]) == pytest.approx(expected, abs=1.1e-6)
        assert float(scores[epoch, fit, "trex"]["model_mask_sd_mha"]) == pytest.approx(
            mask_sd, abs=1.1e-6
        )


def test_mask_draw_is_the_sampling_unit():
    # Two independent mask draws with identical masks are still two PUBs.
    tables = np.array([[[0.0, 2.0]], [[0.0, 1.0]]])
    gradient = np.array([1.0, -0.5])
    for n in (10, 1000):
        pubs = [dict(setting=0, mask_msb=0, unmasked_counts=row) for row in ([n, 0], [0, n])]
        hist = np.array([[n, n]])
        np.testing.assert_allclose(
            runner.trex_cluster_variance(hist, pubs, tables, gradient),
            [1.5**2 / 4, 1 / 4],
        )
        with pytest.raises(ValueError, match="two mask"):
            runner.trex_cluster_variance(hist, pubs[:1], tables, gradient)
        with pytest.raises(ValueError, match="totals"):
            runner.trex_cluster_variance(hist + 1, pubs, tables, gradient)


def test_resume_binds_both_stages_to_one_live_layout(tmp_path):
    args = runner.parse_args([])
    snapshot = dict(backend_name="test", layout=list(range(8)), last_update_date="2026-12-17")
    ctx = runner.checkpoint_context(snapshot, "manifest", args, True)
    paths = (tmp_path / "oa.json", tmp_path / "pilot.json")
    for stage, key, path in zip(("oa32_calibration", "pilot"), ("oa_hist", "pilot_hist"), paths):
        meta = runner.StageExecution(
            stage, "batch", "test", (stage,), 32, 4096, 32 * 4096, 1, 1, 0.1, 1, "a", "b"
        )
        hist = np.zeros((32, 256), dtype=np.int64)
        hist[:, 240] = 4096
        runner._save_json(path, runner.checkpoint(ctx, meta, key, hist, ["oa32_calibration"]))
    assert runner.load_checkpoints(*paths, ctx)[1][0][1, 240] == 4096
    for field, bad in (
        ("layout", list(reversed(range(8)))),
        ("backend", "other"),
        ("snapshot_sha256", "other"),
        ("calibration_time", None),
        ("manifest_sha256", "other"),
        ("live", False),
        ("pilot_shots", 7),
    ):
        with pytest.raises(ValueError):
            runner.load_checkpoints(*paths, {**ctx, field: bad})
    original = json.loads(paths[1].read_text())
    for change in (dict(context=None), dict(oa_job_ids=["other"]), dict(hist_sha256="bad")):
        runner._save_json(paths[1], {**original, **change})
        with pytest.raises(ValueError):
            runner.load_checkpoints(*paths, ctx)


def test_partial_receipts_never_become_totals(monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    job = Mock()
    job.metrics.return_value = {"usage": {"status": "pending", "value": 0}}
    assert runner.finalized_usage(job) == (None, None)
    job.metrics.side_effect = [
        RuntimeError("unavailable"),
        {"usage": {"status": "complete", "qpu_charge_time_seconds": 6, "value": 0.0886}},
    ]
    assert runner.finalized_usage(job) == (6, 0.0886)
    assert runner.complete_usage([]) is None
    assert runner.complete_usage([None, 0.3]) is None
    assert runner.complete_usage([0.2, float("nan")]) is None
    assert runner.complete_usage([0.2, 0.3]) == 0.5


def test_replay_probe_override_preserves_planning_weights(tmp_path, monkeypatch):
    record = json.loads(gzip.decompress(ARCHIVE.read_bytes()))["epoch2_disjoint"]
    path = tmp_path / "epoch2.json"
    path.write_text(json.dumps(record))
    output = []
    monkeypatch.setattr(runner, "print_epoch_summary", output.append)
    args = ["--mode", "rescore", "--input", str(path)]
    for flags in ([], ["--probe-model", "single"], ["--probe-model", "single", "--replan"]):
        assert runner.main(args + flags) == 0
    original, fixed, replanned = [row["scoring"] for row in output]
    assert fixed["pilot_plan"] == original["pilot_plan"]
    assert fixed["spatial_probes"]["probe_model"] == "single"
    assert fixed["pilot_plan"]["probe_model"] == "eff1"
    for arm, value in (("product", 0.962), ("trex", 1.208)):
        measured = fixed["arms"][arm]["error_vs_bank_root_mha"]
        comparison = original["probe_model_comparison"]["single"]["arms"][arm]
        assert measured == pytest.approx(comparison["error_vs_bank_root_mha"], abs=1e-7)
        assert measured == pytest.approx(value, abs=0.0005)
    plan = replanned["pilot_plan"]
    assert plan["probe_model"] == "single"
    assert plan["weights_sha256"] != fixed["pilot_plan"]["weights_sha256"]
    assert plan["actual_endpoint_counts"] == fixed["pilot_plan"]["actual_endpoint_counts"]


def test_split_job_overhead_and_invalid_probe_options():
    # OA, two-depth probes and pilot each have their own queue of PUBs.
    n = (32, 96, 32)
    assert sum(runner.job_overhead_seconds(k, 16) for k in n) == 10 * runner.SUB_JOB_OVERHEAD_S
    assert runner.job_overhead_seconds(33, 16) == 3 * runner.SUB_JOB_OVERHEAD_S
    assert runner.job_overhead_seconds(0, 16) == 0
    with pytest.raises(SystemExit):
        runner.parse_args(["--max-pubs-per-job", "0"])
    with pytest.raises(SystemExit):
        runner.parse_args(["--mode", "hardware", "--replan"])
