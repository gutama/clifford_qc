"""Offline benchmark guards, with no need to download external Hamiltonians."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from benchmarks.community.compare import (
    Draws,
    acase,
    acase_count,
    costs,
    prepare,
    spin_space,
    trial,
)
from benchmarks.community.instances import Instance, diatomics
from benchmarks.community.run import BUDGETS, SEEDS, thresholds
from clifford_qc.ir import PauliSum
from clifford_qc.subspace.spin_packets import spin_squared_operator


def test_digest_precedes_deserialization(tmp_path, monkeypatch):
    (tmp_path / "N2").mkdir()
    (tmp_path / "N2/N2_PES_H1.npz").write_bytes(b"not a trusted npz")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("unverified input"))
    with pytest.raises(ValueError, match="SHA-256"):
        next(diatomics(tmp_path))


def test_target_spin_not_just_magnetization():
    # -S² has a triplet at -2 below the singlet at zero in the same M_S sector.
    model = Instance("spin", -1 * spin_squared_operator(4), 2, 0, 0.0, {})
    space, h, ref, norm, audit = prepare(model)
    assert h.shape == (3, 3)
    assert audit["target_ha"] == pytest.approx(0.0)
    assert audit["ms_min_ha"] == pytest.approx(-2.0)
    assert audit["ms_ground_s2"] == pytest.approx(2.0)
    assert np.allclose(space.csfs.T @ space.csfs, np.eye(3))
    with pytest.raises(ValueError, match="CASCI"):
        prepare(Instance("bad", PauliSum.from_labels({"IIII": 1}), 2, 0, 0.0, {}))


def test_orthogonal_score_cache_and_budget():
    h = np.array([[0.0, 0.4, 0.1], [0.4, 8, 0], [0.1, 0, 0.01]])
    draw = Draws(acase_count(3, 2), 0, None)
    assert acase(h, 2, 9, draw) == [0, 2]
    assert draw.left == 0 and acase_count(3, 2) == 5
    space = spin_space(4, 2, 0)
    assert costs(space, 2, "gcim") == (len(space.rotations), 4)
    for arm in ("acase", "gcim"):
        a = trial(space, h, 2, 9, arm, 10000001, 174)
        assert a == trial(space, h, 2, 9, arm, 10000001, 174)
        with pytest.raises(ValueError, match="enough shots"):
            trial(space, h, 2, 9, arm, 2, 174)


def test_signed_sampling_moments_and_accounting():
    rng = np.random.default_rng(732)
    draw = Draws(10000, 1000000, rng)
    samples = draw(np.full(10000, 0.3), 2)
    assert samples.mean() == pytest.approx(0.3, abs=0.006)
    assert samples.var() == pytest.approx((4 - 0.3**2) / 100, rel=0.05)
    with pytest.raises(ValueError, match="overspent"):
        draw(np.zeros(1), 1.0)


def test_archived_targets_and_ledger():
    path = Path(__file__).parents[1] / "benchmarks/community/screen.json.gz"
    with gzip.open(path, "rt") as f:
        screen = json.load(f)
    assert len(screen["hamlib"]) == 9
    assert len(screen["instances"]) == 37
    assert len({x["name"] for x in screen["instances"]}) == 37
    for x in screen["instances"]:
        assert x["sci"]["shots"] == 0
        assert abs(list(x["sci"]["determinant_curve"].values())[-1][1]) < 1e-6
        if x["name"].startswith("FeS-") and x["source"]["bond_angstrom"] >= 2.6:
            assert x["target_minus_source_mha"] > 0.16
            assert x["ms_ground_s2"] == pytest.approx(12)
        else:
            assert abs(x["target_minus_source_mha"]) < 1e-5
        for arm in ("acase", "gcim"):
            record = x[arm]
            assert record["shots_to_target"] == thresholds(record["grid"])
            assert [row["shots"] for row in record["grid"]] == list(BUDGETS)
            for row in record["grid"]:
                assert row["shots"] == row["selection_shots"] + row["final_shots"]
                assert 0 < row["selection_shots"] < row["shots"]
                assert len(row["signed_errors_mha"]) == len(row["determinants"]) == SEEDS
                errors = sorted(map(abs, row["signed_errors_mha"]))
                for q, key in [(0.5, "median_mha"), (0.9, "p90_mha")]:
                    assert errors[int(np.ceil(q * SEEDS)) - 1] == pytest.approx(row[key], abs=1e-8)


def test_rendered_report_matches_record():
    from benchmarks.community.report import render

    root = Path(__file__).parents[1] / "benchmarks/community"
    with gzip.open(root / "screen.json.gz", "rt") as stream:
        assert render(json.load(stream)) == (root / "results.md").read_text(encoding="utf-8")
