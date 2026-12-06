"""Independent calibration, shared covariance and optimal overlapping scores."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.noisy_readout_product import ProductReadoutSimulator
from benchmarks.noisy_readout_sim import NoisyReadoutSimulator, ReadoutNoiseModel
from clifford_qc.measurement import (ReadoutCalibration, readout_moments, plan_readout_measurement,
    evaluate_readout_plan, optimize_coefficient_split, recount_readout_plan, depolarizing_gate_bias,
    plan_measurement, diagnose_product_calibration)
from clifford_qc.measurement.calibrated_readout import ReadoutGroupMoments, _scores
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (JointRiskPolicy, acquire_readout_ritz,
                                  evaluate_calibrated_pencil)
from clifford_qc.subspace.sampled import SampledProjectedProvider


def test_asymmetric_inverse_scores_and_unclipped_values():
    cal=ReadoutCalibration("r",1,(1000,),(2000,),10000,10000)
    setting=SimpleNamespace(n=1,readouts={3:(1,(0,))})
    g=SimpleNamespace(hist={"0":900,"1":100},shots=1000)
    m=_scores(g,setting,cal)
    assert m.means[0]==pytest.approx(1.)
    assert m.covariance[0,0]>0 and m.ranges[0]>2
    assert m.jacobian[0,0]==pytest.approx(2/.7)
    assert m.jacobian[0,1]==pytest.approx(0.)
    g=SimpleNamespace(hist={"1":1000},shots=1000)
    assert _scores(g,setting,cal).means[0]<-1
    with pytest.raises(ValueError,match="determinant"):
        ReadoutCalibration("r",1,(500,),(500,),1000,1000)


def test_word_dual_split_optimum_and_conservation():
    # Word 1 is shared; its covariance with 2 in the first setting makes
    # the optimizer prefer an unequal (potentially signed) coefficient.
    g0=ReadoutGroupMoments(SimpleNamespace(n=1,assigned_word_codes=(1,2)),100,(1,2),
        np.zeros(2),np.array([[1.,.8],[.8,1.]]),np.zeros((2,2)),np.ones(2)*2,np.zeros(2))
    g1=ReadoutGroupMoments(SimpleNamespace(n=1,assigned_word_codes=(3,)),100,(1,3),
        np.zeros(2),np.eye(2),np.zeros((2,2)),np.ones(2)*2,np.zeros(2))
    f=WordFunctional({1:1.,2:2.,3:1.})
    split=optimize_coefficient_split((g0,g1),(f,),(100,100),ridge=.001)
    x,y=(w[:,0] for w in split.weights)
    assert x[0]+y[0]==pytest.approx(1.)
    assert x[1]==pytest.approx(2.) and y[1]==pytest.approx(1.)
    assert x[0]==pytest.approx((1.001-1.6)/(2*1.001))
    assert split.variables==1 and split.optimal_proxy<split.assigned_proxy


def test_product_calibration_detects_pair_correlation():
    d=diagnose_product_calibration({"00":9700,"11":300},{"11":9700,"00":300})
    assert not d["compatible"] and len(d["flagged_pairs"])==2
    with pytest.raises(ValueError,match="pair correlation"):
        ReadoutCalibration.from_histograms("r",1,{"00":9700,"11":300},
                           {"11":9700,"00":300},require_product=True)


def fixture():
    state=np.sqrt([.75,.25]).astype(complex)
    sim=ProductReadoutSimulator(state,1,[.02],[.04])
    ref=PreparedSampledReference(1,"calibration-test",sim.draw)
    p=SampledProjectedProvider(ref,MV.from_terms(1,{"X":1.,"Z":.2}),
                             [("I",MV.scalar(1,1)),("Z",MV.from_terms(1,{"Z":1.}))])
    return p,sim


def test_calibration_covariance_intervals_and_independent_ritz():
    p,sim=fixture()
    cal,_=sim.calibrate(p.reference_identity,10000,111)
    pilot=p.reference.sample(p.plan.settings,2000,seed=112)
    m=readout_moments(p.plan.settings,pilot,cal)
    plan=plan_readout_measurement(m,p.session.entry_functionals(),30000,split=True,
            gate_bias=depolarizing_gate_bias(p.plan.settings,0,0),confidence_mode="anytime")
    assert sum(plan.counts)==30000 and min(plan.counts)>=2
    later=recount_readout_plan(plan,tuple(n+1 for n in plan.counts))
    assert later.split.identity==plan.split.identity
    fresh=p.reference.sample(plan.settings,plan.counts,seed=113)
    result=evaluate_calibrated_pencil(p.session,plan,fresh)
    ev=result.evaluation
    assert ev.total_shots==pilot.batch.hardware_shots+30000+20000
    assert np.allclose(ev.covariance,ev.shot_covariance+ev.calibration_covariance)
    assert np.linalg.eigvalsh(ev.covariance).min()>-1e-10
    assert np.max(np.abs(ev.calibration_covariance-np.diag(ev.calibration_covariance.diagonal())))>0
    assert result.root_interval is not None
    assert result.root_interval[0]<=-np.sqrt(1.04)<=result.root_interval[1]
    assert result.delta_variance is not None and result.delta_variance>0
    with pytest.raises(ValueError,match="fresh independent"):
        evaluate_readout_plan(plan,replace(fresh,seed=112))
    with pytest.raises(ValueError,match="separate"):
        evaluate_readout_plan(plan,replace(fresh,seed=111))
    # Same frozen counts, split, and histogram; distinct bound commitment.
    eb=replace(plan,confidence_bound="bernstein")
    evb=evaluate_readout_plan(eb,fresh)
    assert eb.identity!=plan.identity
    assert np.array_equal(evb.means,ev.means)
    assert np.array_equal(evb.covariance,ev.covariance)
    assert evb.confidence_bound=="bernstein"
    assert np.array_equal(evb.calibration_radii,ev.calibration_radii)
    result_b=evaluate_calibrated_pencil(p.session,eb,fresh)
    assert result_b.root_interval is not None
    assert result_b.root_interval[0]<=-np.sqrt(1.04)<=result_b.root_interval[1]


def test_budgeted_rescue_charges_calibration_and_validation():
    p,sim=fixture()
    cal,_=sim.calibrate(p.reference_identity,10000,121)
    run=acquire_readout_ritz(p,cal,200000,pilot_seed=122,validation_seed=123,
             endpoint_seed=124,joint_risk=JointRiskPolicy(.1),validation_fraction=.1,
             gate_bias=depolarizing_gate_bias(p.plan.settings,0,0))
    assert run.endpoint is not None and run.total_shots==200000
    assert run.evaluation.total_shots==200000
    assert run.evaluation.calibration_shots==20000
    assert run.validation is None or run.validation.shots<=18000
    assert run.endpoint.direction_identity==run.selected.identity
    assert run.endpoint.status in ("resolved","point_only")


def test_clifford_pauli_noise_simulation_matches_density_oracle():
    state=np.arange(1,9,dtype=complex); state/=np.linalg.norm(state)
    h=MV.from_terms(3,{"XXX":1.,"ZZI":.3,"IZZ":.5})
    plan=plan_measurement(3,tuple(h.terms),3)
    product=ProductReadoutSimulator(state,3,[.02]*3,[.02]*3,p1=.003,p2=.01,routing=2)
    density=NoisyReadoutSimulator(state,3,ReadoutNoiseModel(.003,.01,2,.02))
    for s in plan.settings:
        assert np.allclose(product.probabilities(s),density.probabilities(s),atol=1e-12)
