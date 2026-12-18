"""Capped planted correlations for the recent-device transfer."""
from itertools import permutations, product

import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.mixed_channel import bits, channel, device
from benchmarks.run_recent_device import STRENGTH, capped_channel, marginals


def test_cap_never_binds_on_the_registered_guadalupe_extract():
    a, b = device(10)
    for size in (2, 3):
        for g in permutations(range(10), size):
            g = list(g)
            np.testing.assert_array_equal(capped_channel(a[g], b[g], True), channel(a[g], b[g], True))


def test_capped_channel_is_valid_and_keeps_marginals_for_low_and_zero_rates():
    rng = np.random.default_rng(20261217)
    x = bits(3)
    for _ in range(300):
        a = rng.uniform(0, .004, 3)*(rng.random(3) > .2)
        b = rng.uniform(0, .01, 3)*(rng.random(3) > .2)
        mat = capped_channel(a, b, True)
        assert mat.min() >= 0
        np.testing.assert_allclose(mat.sum(0), 1.)
        for j, truth in enumerate(x):
            np.testing.assert_allclose(mat[:, j] @ (x ^ truth), np.where(truth, b, a), atol=1e-15)


def test_pair_excess_is_the_capped_strength():
    a, b = marginals("boston")[0](10)
    x = bits(2)
    for i, k in permutations(range(10), 2):
        mat = capped_channel(a[[i, k]], b[[i, k]], True)
        for j, truth in enumerate(x):
            p = np.where(truth, b[[i, k]], a[[i, k]])
            error = x ^ truth
            room = min(p[0]*(1-p[1]), (1-p[0])*p[1])
            expected = min(STRENGTH[2*truth[0]+truth[1]], room/2)
            assert mat[:, j] @ (error[:, 0]*error[:, 1])-p[0]*p[1] == pytest.approx(expected, abs=1e-14)


def test_registered_channel_fails_on_boston_where_the_capped_one_holds():
    a, b = marginals("boston")[0](10)
    failed = 0
    for g in product(range(10), repeat=3):
        if len(set(g)) < 3:
            continue
        g = list(g)
        try:
            channel(a[g], b[g], True)
        except AssertionError:
            failed += 1
        assert capped_channel(a[g], b[g], True).min() >= 0
    assert failed > 0


def test_boston_beh2_four_fit_archive_and_tables():
    from paper_calibrated_subspace.boston_beh2 import check

    summaries = check(write=False)
    for cname, expected_orig, expected_both in (
        ("heldout", 15, 36),
        ("fresh", 12, 35),
    ):
        s = summaries[cname]
        assert s["arms"]["original"]["root_hits"] == expected_orig
        assert s["arms"]["original"]["root_lo"] == 0
        assert s["arms"]["on"]["root_hits"] <= 5
        assert abs(s["arms"]["both"]["loss_shift_mha"]) < 1e-3
        assert s["arms"]["both"]["root_hits"] == expected_both
        assert s["interaction_ci"][1] < 0
        assert s["both_vs_orig_sampled_ci"][1] < 0


def test_boston_rejects_changed_parent(monkeypatch):
    from paper_calibrated_subspace import boston_beh2 as boston

    altered = boston.parent_sha256()
    assert len(altered) == 3
    altered["paper_calibrated_subspace/transfer_records.json.gz"] = "0" * 64
    monkeypatch.setattr(boston, "parent_sha256", lambda: altered)
    with pytest.raises(AssertionError, match="parent SHA-256 mismatch"):
        boston.check()
