"""Independent checks for ratio variance allocation and the paired screen."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_h2o_endpoint_variance import (
    FILE, decisions, old, plans, refresh_variance,
)
from benchmarks.h2o_contrast_trials import corrected_table
from benchmarks.h2o_endpoint_variance import allocate, delta, pattern, prefixes, seed
from benchmarks.h2o_gate_transfer import spatial
from benchmarks.h2o_pooled_design import draw
from benchmarks.h2o_spatial_refresh import LOCATIONS, location_hits


def test_gradient_contrast_includes_cross_term_and_sample_scaling():
    from benchmarks.h2o_pooled_design import estimate, G
    h = np.tile([40, 60], (G, 1))
    tables = [np.tile(x, (G, 1)) for x in ([.4, .9], [.7, 1.2])]
    const = np.array([1.-G*.7, 2.-G*1.])
    mean, cov = estimate(h, tables, const)
    np.testing.assert_allclose(mean, [1., 2.])
    contrast = np.repeat([.4/2-.7/4, .9/2-1.2/4], h[0])
    np.testing.assert_allclose(delta(mean, cov)*100, contrast.var(ddof=1))
    with pytest.raises(ArithmeticError):
        delta([0., .05], cov)


def test_two_tranches_preserve_minimum_and_stable_ties():
    # 41 discretionary shots give 39 proportional to SD and two to counts.
    np.testing.assert_array_equal(allocate(np.array([1., 1., 0.]), [10, 10, 27]), [23, 21, 3])
    np.testing.assert_array_equal(allocate(np.zeros(3), [10, 10, 27]), [10, 10, 27])
    with pytest.raises(ValueError):
        allocate(np.array([1., -1., 2.]), [10, 10, 27])


def test_prefixes_handle_tied_and_crossing_counts():
    p = np.array([[.4, .6], [.25, .75], [.3, .7]])
    counts = np.array([[12, 5, 4], [8, 5, 9], [2, 8, 7]])
    a, b, c = prefixes(p, counts, 2, 3)
    lo = draw(p, [2, 5, 4], seed(2, 340))
    mid = lo + draw(p, [6, 0, 3], seed(2, 341))
    hi = mid + draw(p, [4, 3, 2], seed(2, 342))
    np.testing.assert_array_equal(a, [hi[0], lo[1], lo[2]])
    np.testing.assert_array_equal(b, [mid[0], lo[1], hi[2]])
    np.testing.assert_array_equal(c, [lo[0], hi[1], mid[2]])


def test_random_pattern_forward_noise_agrees_with_backward_masks():
    p = np.random.default_rng(1234).dirichlet(np.ones(1024))
    gates = [("H", (q,)) for q in range(10)]
    for q in range(0, 10, 2):
        gates.extend([("CZ", (q+1, q)), ("S", (q,)), ("H", (q+1,))])
    parity = corrected_table(np.zeros(10), np.zeros(10))
    hits = location_hits(gates, np.arange(1024))
    rates = pattern(9)
    assert rates[0] == .001 and rates[10] == .003
    lookup = dict(zip(LOCATIONS, rates, strict=True))
    probs = spatial(p, gates, 10, rate_fn=lambda qs: lookup[tuple(sorted(qs))])
    for d, dist in zip((1., .8, 1.2), probs, strict=True):
        decay = np.r_[1-4*rates[:10]*d/3, (1-16*rates[10:]*d/15)**2]
        np.testing.assert_allclose(dist @ parity, (p @ parity)*np.prod(decay**hits, axis=1),
                                   atol=1e-14)


def test_audit_rejects_changed_counts_fit_and_refresh():
    row = old.baseline.framework.load_record(FILE)["rows"][0]
    plans(row)
    errors = row["channels"][1]["errors"]
    rates = np.array(row["rates"])*.8
    refresh_variance(errors, 0, 2, rates)
    errors[11][1] += 1
    with pytest.raises(AssertionError):
        refresh_variance(errors, 0, 2, rates)
    row["trace"][1]["solver"]["fit_counts"] = "0"*64
    with pytest.raises(AssertionError):
        plans(row)
    row["trace"][0]["counts"][0] += 1
    with pytest.raises(AssertionError):
        plans(row)


def test_variance_decision_is_separate_from_bank_hits():
    data = {key: dict(control=dict(resolved=8, bias=.6), counts=dict(resolved=8),
                      refit=dict(resolved=8, wins=6, ratio=.90, bias=.8, hits=6))
            for key in ("stable", "lower", "higher")}
    assert decisions(data) == dict(advance=True, accuracy=True)
    d = data["lower"]["refit"]
    d["hits"] = 5
    assert decisions(data) == dict(advance=True, accuracy=False)
    for key, bad in (("ratio", .901), ("bias", .801), ("wins", 5), ("resolved", 7)):
        previous = d[key]
        d[key] = bad
        assert not decisions(data)["advance"]
        d[key] = previous
    data["stable"]["counts"]["resolved"] = 7
    assert not decisions(data)["advance"]
