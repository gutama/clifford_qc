"""Independent pilot, validation and final fixed-direction targets."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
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
