"""Paired contrasts use frozen candidates, shared covariance and fresh batches."""
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.dense_reference import to_matrix
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.measurement.ratio import pilot_setting_plan, range_setting_plan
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


def rescue_fixture():
    """Two qubits, four generators: joint keeps one mode, so restorations differ from raw."""
    state=np.array([.9,.3,.25,.15],complex)
    state/=np.linalg.norm(state)
    h=MV.from_terms(2,{"XI":1.,"IX":.7,"ZZ":.4})
    ref=PreparedSampledReference(2,"contrast-rescue",JointShotSimulator(state,2).draw)
    gens=[("I",MV.scalar(2,1)),("Z0",MV.from_terms(2,{"ZI":1.})),("Z1",MV.from_terms(2,{"IZ":1.})),
          ("Z0Z1",MV.from_terms(2,{"ZZ":1.}))]
    return SampledProjectedProvider(ref,h,gens),state


def exact_quotient(p,state,coefficients):
    v=sum(c*(to_matrix(p.bank.generator(i).mv)@state) for i,c in enumerate(coefficients))
    return (np.vdot(v,to_matrix(p.bank.hamiltonian)@v)/np.vdot(v,v)).real


def scaled(f,a):
    return WordFunctional({w:a*v for w,v in f.coefficients.items()},a*f.constant)


def test_surviving_rescue_challengers_are_validated_with_covering_contrasts():
    p,state=rescue_fixture()
    pilot=p.reference.sample(p.plan.settings,4000,seed=101)
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.02))
    assert [c.label for c in f.candidates]==["raw","joint","rescue_0001","rescue_0002","rescue_0003"]
    joint=next(c for c in f.candidates if c.label=="joint")
    for c in f.candidates[2:]:
        # Each restoration extends the whole admitted joint span by one mode.
        assert c.frame.shape==(4,joint.frame.shape[1]+1)
        assert np.linalg.norm(c.frame@np.linalg.lstsq(c.frame,joint.frame,rcond=None)[0]-joint.frame)<1e-8
    plan=plan_direction_contrasts(p,f,pilot,40000)
    assert plan.incumbent=="joint" and plan.evaluation.merged==()
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=102)
    e=evaluate_contrasts(plan,obs)
    assert [x.challenger for x in e.contrasts]==["raw","rescue_0001","rescue_0002","rescue_0003"]
    exact={c.label:exact_quotient(p,state,c.coefficients) for c in f.candidates}
    resolved=[x for x in e.contrasts if x.interval is not None]
    assert any(x.challenger.startswith("rescue_") for x in resolved)
    for x in resolved:
        truth=exact[x.challenger]-exact[x.incumbent]
        assert x.interval[0]<=truth<=x.interval[1]
    eligible=[x for x in resolved if x.heuristic_upper<0]
    assert e.selected==(min(eligible,key=lambda x:(x.heuristic_upper,x.challenger)).challenger
                        if eligible else "joint")


def test_paired_split_reserves_a_quarter_of_the_extra_shots_for_range():
    p,_=rescue_fixture()
    pilot=p.reference.sample(p.plan.settings,4000,seed=101)
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.02))
    plan=plan_direction_contrasts(p,f,pilot,40000).evaluation
    candidates=plan.candidates
    base=next(c for c in candidates if c.label=="joint")
    targets=[c.residual-base.residual for c in candidates if c.label!="joint"]
    targets+=[scaled(c.denominator,.1) for c in candidates]
    extra=40000-2*len(plan.settings); spread=extra//4
    neyman=pilot_setting_plan(plan.settings,p.reconstruct(pilot).cache,targets,extra-spread,minimum=0)
    protection=range_setting_plan(plan.settings,targets,spread,minimum=0)
    assert plan.counts==tuple(2+a+b for a,b in zip(neyman,protection,strict=True))
    assert sum(plan.counts)==40000


def constructed_family(p,pilot,**raw):
    """joint reads one measured word; raw is a replaced copy (see the cancellation test)."""
    f=freeze_discarded_directions(p,pilot,joint_risk=JointRiskPolicy(.2))
    c=next(x for x in f.candidates if x.label=="joint")
    g=WordFunctional({p.plan.settings[0].assigned_word_codes[0]:1.})
    base=replace(c,residual=g,denominator=WordFunctional({},1.))
    challenger=replace(base,label="raw",**{k:v(base) if callable(v) else v for k,v in raw.items()})
    return replace(f,candidates=(base,challenger))


@pytest.mark.parametrize("offset, selected", [(-.1, "raw"), (.1, "joint")])
def test_bounded_selection_switches_only_on_a_negative_rigorous_upper_endpoint(offset, selected):
    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=90)
    f=constructed_family(p,pilot,shift=lambda b:b.shift+offset)
    plan=plan_direction_contrasts(p,f,pilot,5000,selection="bounded")
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=91)
    e=evaluate_contrasts(plan,obs)
    assert e.contrasts[0].interval==pytest.approx((offset,offset))
    assert e.selected==selected
    assert e.reason==("challenger_selected" if selected=="raw" else "incumbent_retained")


def test_unresolved_incumbent_falls_back_to_the_smallest_individual_upper_endpoint():
    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=90)
    f=constructed_family(p,pilot)
    base=f.candidates[0]
    # The incumbent's exact denominator 0.01 lies below the 0.05 floor.
    f=replace(f,candidates=(replace(base,denominator=WordFunctional({},.01)),f.candidates[1]))
    plan=plan_direction_contrasts(p,f,pilot,5000)
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=92)
    e=evaluate_contrasts(plan,obs)
    assert e.reason=="incumbent_unresolved_fallback" and e.selected=="raw"
    assert all(x.estimate is None and x.interval is None for x in e.contrasts)


def test_exact_contrast_winner_gets_a_zero_shot_endpoint():
    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=90)
    f=constructed_family(p,pilot,residual=WordFunctional({},0.),denominator=WordFunctional({},1.),
                         shift=lambda b:b.shift-5.)
    plan=plan_direction_contrasts(p,f,pilot,5000)
    obs=p.reference.sample(plan.evaluation.settings,plan.evaluation.counts,seed=93)
    e,end=plan_contrast_endpoint(p,f,pilot,plan,obs,10000)
    assert e.selected=="raw" and end.counts==() and not end.settings
    fresh=p.reference.sample(end.settings,end.counts,seed=94)
    out=evaluate_directions(end,fresh)
    assert out.shots==0 and out.estimates[0].estimate==pytest.approx(f.candidates[1].shift)


def test_producer_spends_no_shots_on_an_exact_direct_endpoint():
    pytest.importorskip("scipy")
    from benchmarks.run_direction_contrast_validation import direct_shots
    from benchmarks.check_direction_contrast_validation import required

    p,_=fixture()
    pilot=p.reference.sample(p.plan.settings,2000,seed=90)
    f=constructed_family(p,pilot,residual=WordFunctional({},0.),denominator=WordFunctional({},1.))
    assert direct_shots(p,f,"raw",1000)==0 and direct_shots(p,f,"joint",1000)==1000
    assert not required(p,f.candidates[1]) and required(p,f.candidates[0])


def test_checker_restates_the_declared_range_split_and_merge():
    pytest.importorskip("scipy")
    from types import SimpleNamespace
    from benchmarks.check_direction_contrast_validation import declared_distinct, declared_range_plan

    settings=[SimpleNamespace(assigned_word_codes=(code,)) for code in (1,2,3)]
    assert declared_range_plan(settings,[WordFunctional({1:3.,2:1.,3:0.})],1006,2)==[752,252,2]
    a=SimpleNamespace(label="raw",shift=1.,residual=WordFunctional({1:.5}),denominator=WordFunctional({},1.))
    b=SimpleNamespace(label="joint",shift=1.+1e-13,residual=WordFunctional({1:.5+1e-13}),
                      denominator=WordFunctional({},1.))
    c=SimpleNamespace(label="rescue_0001",shift=.9,residual=WordFunctional({1:.5}),
                      denominator=WordFunctional({},1.))
    kept,merged=declared_distinct((a,b,c))
    assert [x.label for x in kept]==["joint","rescue_0001"] and merged==(("raw","joint"),)


def test_summary_counts_only_contrast_switches():
    pytest.importorskip("scipy")
    from benchmarks.run_direction_contrast_validation import summarize

    candidates=[{"label":"joint","exact_fixed_quotient":0.,"exact_selected_root":0.},
                {"label":"raw","exact_fixed_quotient":-1e-3,"exact_selected_root":-1e-3}]
    def row(reason):
        return {"cell":0,"candidates":candidates,"arms":{"contrast_paired":{
            "contrast":{"incumbent":"joint","reason":reason,"comparisons":[]},"selected":"raw",
            "status":"resolved","total_shots":10,
            "endpoint":{"estimates":[{"estimate":-1e-3,"interval":[-2e-3,0.]}]}}}}
    d={"campaign":[{"case":0,"preparation":"original","shots_per_setting_equivalent":1}],
       "arms":["contrast_paired"]}
    systems={"0-original":{"exact_span_root":-1e-3,"name":"toy","settings":10}}
    (cell,)=summarize([row("challenger_selected"),row("incumbent_unresolved_fallback")],systems,d)
    assert cell["switches"]==1 and cell["beneficial_switches"]==1 and cell["chosen"]==2
