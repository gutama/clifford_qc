"""Independent checks on location indexing, derivatives, pairing and decisions."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from benchmarks.check_h2o_spatial_refresh import FILE, PARENT, map_variance, old, summarize
from benchmarks.h2o_gate_scores import exposures
from benchmarks.h2o_pooled_design import draw
from benchmarks.h2o_spatial_refresh import (
    LOCATIONS, allocations, location_hits, nested, omit, seed, spatial_fit, true_logs,
)
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration


def test_each_location_matches_a_suffix_difference():
    gates = [("H", (q,)) for q in range(10)]
    for q in range(0, 10, 2):
        gates.extend([("CZ", (q+1, q)), ("SDG", (q,)), ("H", (q+1,)), ("S", (q,))])
    masks = np.arange(1024)
    expected = np.zeros((1024, 15), dtype=int)
    for j, (_, qs) in enumerate(gates):
        delta = exposures(10, gates[j:], masks) - exposures(10, gates[j+1:], masks)
        expected[:, LOCATIONS.index(tuple(sorted(qs)))] += delta.sum(1)
    np.testing.assert_array_equal(location_hits(gates, masks), expected)
    for drift in (.8, 1., 1.2):
        rates = np.array([.001, .0013] + [.0007, .0013]*4)
        edges = np.array([.003] + [.0039]*4)
        np.testing.assert_allclose(np.exp(-true_logs(drift)),
                                   np.r_[1-4*drift*rates/3, (1-16*drift*edges/15)**2])


def test_decay_jacobian_includes_shared_assignment_for_each_edge():
    cal = ReadoutCalibration("ref", 3, tuple(range(100, 110)), tuple(range(200, 210)), 10000, 10000)
    errors = np.arange(2000, 2030).reshape(15, 2)
    fit = spatial_fit(cal, errors)
    params = np.r_[cal.alpha, cal.beta, errors.ravel()/20000]

    def evaluate(v):
        det = 1-v[:10]-v[10:20]
        contrast = 1-v[20:].reshape(15, 2).sum(1)
        return np.log(np.r_[det, det[::2]]/contrast)/np.array([128]*10+[64]*5)

    eps = 1e-6
    expected = np.column_stack([(evaluate(params+x)-evaluate(params-x))/(2*eps)
                                for x in eps*np.eye(50)])
    np.testing.assert_allclose(fit.log_inverse, evaluate(params))
    np.testing.assert_allclose(fit.gradient, expected, atol=1e-10)
    errors[14] = 10000
    with pytest.raises(ArithmeticError):
        spatial_fit(cal, errors)


def test_omission_preserves_other_sites_and_excludes_both_members():
    values = np.arange(15, dtype=float)**2
    for j in range(5):
        result = omit(values, j)
        sites = [i for i in range(10) if i//2 != j]
        edges = [i for i in range(10, 15) if i != j+10]
        np.testing.assert_array_equal(result[sites+edges], values[sites+edges])
        np.testing.assert_allclose(result[2*j:2*j+2], values[sites].mean())
        assert result[10+j] == values[edges].mean()


def test_nested_endpoints_use_incremental_draws_and_protected_shots():
    plans = allocations([2, 5000000, 2759998])
    assert [int(x.sum()) for x in plans] == [7760000, 7680000, 7240000, 7160000]
    p = np.array([[.5, .5], [.2, .8], [.9, .1]])
    prev = np.zeros_like(p, dtype=int)
    for k, (h, c) in enumerate(zip(nested(p, plans, 6, 2), reversed(plans), strict=True)):
        np.testing.assert_array_equal(h.sum(1), c)
        assert c[0] == 2
        np.testing.assert_array_equal(h-prev, draw(p, c-prev.sum(1), seed(6, 240+k)))
        prev = h


def test_probe_audit_rejects_altered_edge():
    row = old.baseline.framework.load_record(FILE)["rows"][0]
    parent = old.baseline.framework.load_record(PARENT)["rows"][8]
    errors = row["channels"][2]["late"]
    map_variance(errors, parent, 3, 1.2, set())
    errors[14][0] += 1
    with pytest.raises(AssertionError):
        map_variance(errors, parent, 3, 1.2, set())


def test_decisions_require_every_channel_and_all_arms_resolved():
    rows = old.baseline.framework.load_record(FILE)["rows"]
    for r in rows:
        for b in r["channels"]:
            b["single_early"]["population"].update(estimate=.002, delta_var=1.)
            b["spatial_refresh"]["population"].update(estimate=.001, delta_var=1.25)
            b["spatial_refresh"]["estimate"] = .001

    def result():
        return summarize(rows, [0.]*8, 0.)

    assert result()["advance"] and result()["accuracy"]
    for r in rows[:3]:
        r["channels"][1]["single_early"]["population"]["estimate"] = .001
        r["channels"][1]["spatial_refresh"]["estimate"] = None
    assert result()["channels"]["lower"]["spatial_refresh"]["wins"] == 5
    assert not result()["advance"] and not result()["accuracy"]
    for r in rows[:3]:
        r["channels"][1]["spatial_refresh"]["estimate"] = .001
    assert not result()["advance"] and result()["accuracy"]
    rows[0]["channels"][1]["single_early"]["population"]["estimate"] = .002
    assert result()["advance"]
    rows[0]["channels"][0]["spatial_early"]["estimate"] = None
    assert not result()["advance"]
