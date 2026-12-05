"""Paired contrasts use frozen candidates, shared covariance and fresh batches."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (JointRiskPolicy, freeze_discarded_directions,
    plan_direction_contrasts, evaluate_contrasts, plan_contrast_endpoint, evaluate_directions)
from clifford_qc.subspace.sampled import SampledProjectedProvider


def fixture():
    state=np.array([np.sqrt(.98),np.sqrt(.02)],complex)
    h=MV.from_terms(1,{"X":1.,"Z":.2})
    ref=PreparedSampledReference(1,"contrast-test",JointShotSimulator(state,1).draw)
    p=SampledProjectedProvider(ref,h,[("I",MV.scalar(1,1)),("Z",MV.from_terms(1,{"Z":1.}))])
    return p,state


def test_frozen_rescue_independent_endpoint(monkeypatch):
    p,state=fixture()
    monkeypatch.setattr(p.bank,"matrices",lambda *a: pytest.fail("exact oracle"))
    monkeypatch.setattr(p.session,"exact_matrices",lambda *a: pytest.fail("exact oracle"))
    pilot=p.reference.sample(p.plan.settings,2000,seed=81)
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.2))
    assert {"raw","joint","rescue_0001"}=={c.label for c in f.candidates}
    assert f.candidates[-1].frame.shape==(2,2)
    val=plan_direction_contrasts(p,f,pilot,20000)
    assert sum(val.evaluation.counts)==20000 and min(val.evaluation.counts)>=2
    assert val.incumbent=="joint"
    obs=p.reference.sample(val.evaluation.settings,val.evaluation.counts,seed=82)
    e,end=plan_contrast_endpoint(p,f,pilot,val,obs,40000)
    assert e.selected!=val.incumbent and e.reason=="challenger_selected"
    assert end.selection_identity==val.identity and end.excluded_seeds==(81,82)
    assert end.prior_shots==pilot.batch.hardware_shots+20000
    for contrast in e.contrasts:
        if contrast.interval is None:
            continue
        def energy(label):
            c=next(x.coefficients for x in f.candidates if x.label==label)
            v=state*(c[0]+c[1]*np.array([1,-1]))
            h=np.array([[.2,1],[1,-.2]])
            return (np.vdot(v,h@v)/np.vdot(v,v)).real
        truth=energy(contrast.challenger)-energy(contrast.incumbent)
        assert contrast.interval[0]<=truth<=contrast.interval[1]
        assert contrast.paired_variance>=0 and contrast.unpaired_variance>=0
    fresh=p.reference.sample(end.settings,end.counts,seed=83)
    assert evaluate_directions(end,fresh).estimates[0].label==e.selected
    with pytest.raises(ValueError,match="fresh independent"):
        evaluate_directions(end,replace(fresh,seed=82))
    with pytest.raises(ValueError,match="fresh independent"):
        evaluate_contrasts(val,replace(obs,seed=81))


def test_no_challenger_and_denominator_abstention():
    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=84)
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(100.))
    plan=plan_direction_contrasts(p,f,pilot,10000,denominator_floor=100.)
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=85)
    e,end=plan_contrast_endpoint(p,f,pilot,plan,obs,10000)
    assert not e.contrasts and e.selected is None and end is None


def test_shared_fluctuations_cancel_in_gradient_contrast():
    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=90)
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.2))
    c=next(x for x in f.candidates if x.label=="joint")
    # Controlled algebraic fixture: two quotients share their entire random
    # component, but have different constants. No independent-variance sum
    # can represent this exact cancellation.
    word=p.plan.settings[0].assigned_word_codes[0]
    g=WordFunctional({word:1.})
    base=replace(c,residual=g,denominator=WordFunctional({},1.))
    f=replace(f,candidates=(base,replace(base,label="raw",shift=base.shift-.1)))
    plan=plan_direction_contrasts(p,f,pilot,5000)
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=91)
    e=evaluate_contrasts(plan,obs)
    r=e.contrasts[0]
    assert r.estimate==pytest.approx(-.1)
    assert r.paired_variance==pytest.approx(0.)
    assert r.unpaired_variance>0
    assert r.interval==pytest.approx((-.1,-.1))
