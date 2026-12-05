"""Independent pilot, validation and final fixed-direction targets."""
from dataclasses import asdict, replace
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.measurement.ratio import pilot_setting_plan, range_setting_plan
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (JointRiskPolicy, freeze_ritz_directions, plan_direction_evaluation,
                                  plan_direction_validation, plan_validated_direction, evaluate_directions)
from clifford_qc.subspace.sampled import SampledProjectedProvider


def fixture(h=None):
    state=np.array([np.sqrt(.6),np.sqrt(.4)],complex)
    ref=PreparedSampledReference(1,"direction-test",JointShotSimulator(state,1).draw)
    h=MV.from_terms(1,{"X":1.,"Z":.2}) if h is None else h
    return SampledProjectedProvider(ref,h,[("I",MV.scalar(1,1)),("Z",MV.from_terms(1,{"Z":1.}))])


def test_independent_selection_and_final_scope(monkeypatch):
    p=fixture()
    def forbidden(*args,**kwargs):
        pytest.fail("exact state queried")
    monkeypatch.setattr(p.bank,"matrices",forbidden)
    monkeypatch.setattr(p.session,"exact_matrices",forbidden)
    pilot=p.reference.sample(p.plan.settings,1000,seed=11)
    f=freeze_ritz_directions(p,pilot,joint_risk=JointRiskPolicy(10.),anchor_index=0)
    assert {c.label for c in f.candidates}=={"raw","joint","anchor"}
    assert all(not c.coefficients.flags.writeable and not c.frame.flags.writeable for c in f.candidates)
    valplan=plan_direction_validation(p,f,pilot,10000)
    validation=p.reference.sample(valplan.settings,valplan.counts,seed=12)
    val,final=plan_validated_direction(p,f,pilot,valplan,validation,30000)
    assert final is not None
    assert final.candidates[0].label==min((e for e in val.estimates if e.interval),
                                               key=lambda e:(e.interval[1],e.label)).label
    assert final.excluded_seeds==(11,12)
    fresh=p.reference.sample(final.settings,final.counts,seed=13)
    out=evaluate_directions(final,fresh)
    assert out.total_shots==pilot.batch.hardware_shots+40000
    estimate=out.estimates[0]
    assert estimate.status=="resolved" and estimate.scope=="fixed_direction_rayleigh_quotient"
    with pytest.raises(ValueError,match="fresh independent"):
        evaluate_directions(final,replace(fresh,seed=12))
    with pytest.raises(ValueError,match="fresh independent"):
        evaluate_directions(final,replace(fresh,seed=11))
    with pytest.raises(ValueError,match="frozen direction plan"):
        evaluate_directions(final,replace(fresh,counts=(1,)*len(fresh.counts)))
    with pytest.raises(ValueError,match="provider and pilot"):
        plan_direction_evaluation(p,f,replace(pilot,seed=42),["raw"],1000)


def test_centered_proportional_anchor_deterministic():
    p=fixture(MV.scalar(1,8.))
    pilot=p.reference.sample(p.plan.settings,1000,seed=7)
    f=freeze_ritz_directions(p,pilot,joint_risk=JointRiskPolicy(10.),anchor_index=0)
    endpoint=plan_direction_evaluation(p,f,pilot,["anchor"],0)
    obs=p.reference.sample(endpoint.settings,endpoint.counts,seed=8)
    result=evaluate_directions(endpoint,obs)
    assert result.shots==0
    assert result.estimates[0].estimate==pytest.approx(8.)
    assert result.estimates[0].interval==pytest.approx((8.,8.))


def test_unresolved_denominator_abstains_and_no_validation_winner():
    p=fixture()
    pilot=p.reference.sample(p.plan.settings,1000,seed=21)
    f=freeze_ritz_directions(p,pilot,joint_risk=JointRiskPolicy(10.),anchor_index=0)
    valplan=plan_direction_validation(p,f,pilot,1000,denominator_floor=100.)
    obs=p.reference.sample(valplan.settings,valplan.counts,seed=22)
    val,final=plan_validated_direction(p,f,pilot,valplan,obs,1000)
    assert final is None
    assert all(e.estimate is None and e.interval is None for e in val.estimates)


def test_range_allocation_minimizes_the_reported_hoeffding_radius():
    settings = [SimpleNamespace(key=k, assigned_word_codes=(code,)) for k, code in ((0, 1), (1, 2), (2, 3))]
    functional = WordFunctional({1: 3.0, 2: 1.0, 3: 0.0})
    counts = range_setting_plan(settings, [functional], 1006, minimum=2)
    # Ranges 6:2:0, so the 1000 shots above the minimum split 3:1:0.
    assert counts == (752, 252, 2)

    def squared_radius(plan):
        return sum((2*abs(functional.coefficients.get(s.assigned_word_codes[0], 0.)))**2/n
                   for s, n in zip(settings, plan))
    uniform = (336, 335, 335)
    assert squared_radius(counts) < squared_radius(uniform)


def test_endpoint_allocations_default_to_range_and_keep_the_declared_ratio():
    p = fixture()
    pilot = p.reference.sample(p.plan.settings, 1000, seed=11)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    c = next(c for c in f.candidates if c.label == "raw")
    targets = [c.residual, WordFunctional({w: .1*v for w, v in c.denominator.coefficients.items()},
                                          .1*c.denominator.constant)]
    default = plan_direction_evaluation(p, f, pilot, ["raw"], 5000)
    assert default.counts == range_setting_plan(default.settings, targets, 5000)
    declared = plan_direction_evaluation(p, f, pilot, ["raw"], 5000, allocation="ratio")
    cache = p.reconstruct(pilot).cache
    assert declared.counts == pilot_setting_plan(declared.settings, cache, targets, 5000)


def test_deterministic_validation_winner_gets_a_zero_shot_final_plan():
    p = fixture(MV.scalar(1, 8.))
    pilot = p.reference.sample(p.plan.settings, 1000, seed=7)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    valplan = plan_direction_validation(p, f, pilot, 1000)
    obs = p.reference.sample(valplan.settings, valplan.counts, seed=8)
    val, final = plan_validated_direction(p, f, pilot, valplan, obs, 1000)
    assert final.candidates[0].label == "anchor" and final.counts == () and not final.settings
    fresh = p.reference.sample(final.settings, final.counts, seed=9)
    out = evaluate_directions(final, fresh)
    assert out.shots == 0 and out.estimates[0].interval == pytest.approx((8., 8.))
    # An explicit endpoint for a deterministic direction still refuses a budget.
    with pytest.raises(ValueError, match="zero evaluation shots"):
        plan_direction_evaluation(p, f, pilot, "anchor", 1000)


def test_identical_directions_are_validated_once_under_the_first_label():
    p = fixture()
    pilot = p.reference.sample(p.plan.settings, 1000, seed=11)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    merged = plan_direction_validation(p, f, pilot, 10000)
    assert [c.label for c in merged.candidates] == ["joint", "anchor"]
    assert merged.merged == (("raw", "joint"),)
    every = plan_direction_validation(p, f, pilot, 10000, allocation="uniform", merge_identical=False)
    assert [c.label for c in every.candidates] == ["raw", "joint", "anchor"] and every.merged == ()
    assert merged.identity != every.identity
    obs = p.reference.sample(merged.settings, merged.counts, seed=12)
    val, final = plan_validated_direction(p, f, pilot, merged, obs, 30000)
    assert [e.label for e in val.estimates] == ["joint", "anchor"]
    assert final.candidates[0].label in {"joint", "anchor"}


def test_bare_string_label_is_one_direction():
    p = fixture()
    pilot = p.reference.sample(p.plan.settings, 1000, seed=11)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    assert (plan_direction_evaluation(p, f, pilot, "raw", 1000).identity
            == plan_direction_evaluation(p, f, pilot, ["raw"], 1000).identity)


def test_frozen_families_and_plans_pickle_and_hash_by_identity():
    p = fixture()
    pilot = p.reference.sample(p.plan.settings, 1000, seed=11)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    plan = plan_direction_evaluation(p, f, pilot, "raw", 1000)
    for value in (f, f.candidates[0], plan):
        copy = pickle.loads(pickle.dumps(value))
        assert copy == value and hash(copy) == hash(value) and copy.identity == value.identity
    restored = pickle.loads(pickle.dumps(f.candidates[0]))
    assert not restored.coefficients.flags.writeable and not restored.frame.flags.writeable
    settings = pickle.loads(pickle.dumps(plan)).settings
    assert settings == plan.settings and all(type(s.readouts) is type(t.readouts)
                                             for s, t in zip(settings, plan.settings))
    assert len({f, pickle.loads(pickle.dumps(f))}) == 1
    asdict(f)


def test_checker_recomputes_direction_identities_bit_for_bit():
    pytest.importorskip("scipy")
    from benchmarks.check_frozen_direction_validation import decode_exact, direction_identity
    from benchmarks.run_frozen_direction_validation import encode

    p = fixture()
    pilot = p.reference.sample(p.plan.settings, 1000, seed=11)
    f = freeze_ritz_directions(p, pilot, joint_risk=JointRiskPolicy(10.), anchor_index=0)
    for c in f.candidates:
        coefficients, frame = decode_exact(encode(c.coefficients)), decode_exact(encode(c.frame))
        assert direction_identity(c.label, coefficients, frame, c.shift, c.residual,
                                  c.denominator) == c.identity
        tampered = coefficients.copy()
        tampered[0] += 1e-12
        assert direction_identity(c.label, tampered, frame, c.shift, c.residual,
                                  c.denominator) != c.identity
    signed = np.array([complex(1., -0.), complex(-0., 0.)])
    assert np.signbit(decode_exact(encode(signed)).imag[0]) and np.signbit(decode_exact(encode(signed)).real[1])


def test_paired_summary_uses_only_jointly_resolved_families():
    pytest.importorskip("scipy")
    from benchmarks.run_frozen_direction_validation import paired_summary

    def arm(label, x, status="resolved"):
        return {"status": status, "selected": label, "endpoint": {"estimates": [{"estimate": x}]}}
    candidates = [{"label": "a", "exact_fixed_quotient": 1.0}, {"label": "b", "exact_fixed_quotient": 1.0}]
    rows = [{"cell": 0, "candidates": candidates, "arms": {"x": arm("a", 1.001), "y": arm("b", 1.002)}},
            {"cell": 0, "candidates": candidates,
             "arms": {"x": arm("a", 1.100), "y": arm("b", None, "denominator_unresolved")}}]
    d = {"campaign": [{"case": 0, "shots_per_setting_equivalent": 1}], "arms": ["x", "y"]}
    systems = {"0": {"exact_span_root": 1.0, "name": "toy"}}
    (cell,) = paired_summary(rows, systems, d)
    assert cell["attempts"] == 2 and cell["jointly_resolved"] == 1
    assert math.isclose(cell["arms"]["x"]["median_endpoint_abs_error_mHa"], 1.0)
    assert math.isclose(cell["arms"]["y"]["median_endpoint_abs_error_mHa"], 2.0)
    assert cell["arms"]["x"]["within_1_6"] == 1 and cell["arms"]["y"]["within_1_6"] == 0
