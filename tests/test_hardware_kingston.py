"""Independent offline verification of the archived IBM Kingston BeH2 hardware epochs."""

from __future__ import annotations

import pytest

pytest.importorskip("scipy")

from paper_calibrated_subspace.check_hardware import check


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
