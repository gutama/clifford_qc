"""Joint-risk admission and target-scope contract on sampled-only pencils."""
import numpy as np
import pytest

from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (FiniteShotPolicy, JointRiskPolicy, PrecisionAcquisitionConfig,
                                  JointSpanEstimate, anytime_pencil_interval, joint_span_diagnostic)
from clifford_qc.subspace.sampled_acquisition import _CompiledSession
from clifford_qc.subspace.sampled import SampledProjectedProvider
from clifford_qc.subspace.uncertainty import bootstrap_ritz, bootstrap_ritz_samples, ritz_uncertainty
from clifford_qc.workflows import run_workflow


def provider(probability=.001, h=None):
    state = np.array([np.sqrt(1-probability), np.sqrt(probability)], complex)
    ref = PreparedSampledReference(1, "joint-test", JointShotSimulator(state, 1).draw)
    gens = [("I", MV.scalar(1,1)), ("Z", MV.from_terms(1, {"Z": 1.}))]
    return SampledProjectedProvider(ref, h if h is not None else
                MV.from_terms(1, {"X": 1., "Z": .2}), gens, block_size=1)


def cache(p, shots=4000):
    c = p.session.new_cache()
    c.add_batch(p.reference.sample(p.plan.settings, shots, seed=35).batch)
    return c


def test_reduced_span_is_not_a_full_bank_energy_or_precision_stop(monkeypatch):
    p = provider()
    def forbidden(*args, **kwargs):
        pytest.fail("exact state queried")
    monkeypatch.setattr(p.bank, "matrices", forbidden)
    monkeypatch.setattr(p.session, "exact_matrices", forbidden)
    w = len(p.plan.settings)
    config = PrecisionAcquisitionConfig(1000,(1000*w,2000*w),10.,
               bootstrap_replicates=6, estimation=FiniteShotPolicy("joint",
               joint_risk=JointRiskPolicy(.2), confidence_delta=.05, confidence_centered=True))
    out = run_workflow(p, path="sampled_precision", problem="weak mode", unit="Ha",
                       precision_config=config, seed=12).as_dict()["outcome"]
    assert out["status"] == "schedule_exhausted"
    assert out["energies"] == []
    assert out["retained_rank"] == 1
    d = out["method_details"]
    assert d["reported_root_estimate"] is None
    assert d["reduced_span_energies"][0] == d["diagnostic_root_estimate"]
    assert d["joint_span"]["unresolved_modes"] == 1
    assert len(d["joint_span"]["excluded_overlap_modes"]) == 1
    assert out["uncertainty"]["energy_interval"] is None
    assert out["uncertainty"]["status"] == "reduced_span_diagnostic"
    assert all(l["rank_guard"]["passed"] is False for l in d["looks"])
    assert all(l.get("bootstrap_completed",0) == 0 for l in d["looks"])


def test_full_joint_solver_matches_measured_ritz_and_whitening():
    p = provider(.4)
    c = cache(p)
    diagnostic = joint_span_diagnostic(p.session,c,JointRiskPolicy(10.))
    assert diagnostic.diagnostics["status"] == "full_span"
    point = diagnostic.point
    raw = p.session.solve(c)
    S,_ = p.session.matrices(c)
    assert np.allclose(point.energies, raw.energies, atol=1e-9, rtol=0.)
    assert np.allclose(point.coefficients.conj().T@S@point.coefficients, np.eye(2))
    assert not point.resources["spectral_certificate"]
    config = PrecisionAcquisitionConfig(1000,(2000,4000),10.,
               bootstrap_replicates=6, estimation=FiniteShotPolicy("joint",joint_risk=JointRiskPolicy(10.)))
    run = p.acquire_precision(config,seed=1729)
    assert run.status == "target_met"
    assert run.bootstrap_solve_attempts == 6*len(run.looks)
    assert run.acquisition.interval.evidence == "heuristic"


def test_zero_risk_admission_abstains_with_diagnostics():
    p = provider(.4)
    result = joint_span_diagnostic(p.session,cache(p,100),JointRiskPolicy(1e-12))
    assert result.point is None
    assert result.diagnostics["status"] == "abstained"
    assert result.diagnostics["unresolved_modes"] == 2
    assert len(result.diagnostics["excluded_overlap_modes"]) == 2


def test_bootstrap_reselection_cannot_mix_reduced_and_full_span(monkeypatch):
    p = provider(.4)
    original = _CompiledSession.solve_joint
    def reduce_replica(self, c, policy, **kwargs):
        estimate = original(self,c,policy,**kwargs)
        if c is not self.cache:
            return JointSpanEstimate(None,{"status":"abstained"})
        return estimate
    monkeypatch.setattr(_CompiledSession,"solve_joint",reduce_replica)
    config = PrecisionAcquisitionConfig(1000,(2000,4000),10.,
               bootstrap_replicates=6, estimation=FiniteShotPolicy("joint",joint_risk=JointRiskPolicy(10.)))
    run = p.acquire_precision(config,seed=1729)
    assert run.status == "schedule_exhausted"
    assert run.acquisition.interval is None
    assert run.bootstrap_solve_attempts == len(run.looks)
    assert all(l["joint_span"]["status"]=="full_span" and
               "bootstrap joint risk excludes" in l["bootstrap_failure"] for l in run.looks)


def test_centered_anytime_cancels_proportional_pencil_and_never_widens():
    p = provider(.4, MV.scalar(1,8.))
    c = cache(p,100000)
    original = anytime_pencil_interval(p.session,c)
    shifted = anytime_pencil_interval(p.session,c,centered=True)
    assert original["status"] == shifted["status"] == "bounded"
    assert shifted["energy_shift"] == pytest.approx(8.)
    assert shifted["shifted_hamiltonian_error_bound"] == pytest.approx(0.,abs=1e-9)
    assert shifted["interval"]["lower"] <= 8. <= shifted["interval"]["upper"]
    assert shifted["interval"]["upper"]-shifted["interval"]["lower"] < 1e-8
    assert original["interval"]["upper"]-original["interval"]["lower"] > .01
    d = joint_span_diagnostic(p.session,c,JointRiskPolicy(.01))
    assert d.diagnostics["status"] == "full_span"
    assert d.point.ground_energy == pytest.approx(8.)


def test_joint_policy_validation_and_legacy_receipt_contract():
    with pytest.raises(ValueError,match="requires a JointRiskPolicy"):
        FiniteShotPolicy("joint")
    with pytest.raises(ValueError,match="requires the joint estimator"):
        FiniteShotPolicy("raw",joint_risk=JointRiskPolicy(.1))
    with pytest.raises(ValueError,match="positive and finite"):
        JointRiskPolicy(0.)
    with pytest.raises(ValueError,match="requires confidence_delta"):
        FiniteShotPolicy(confidence_centered=True)
    assert "joint_risk" not in FiniteShotPolicy().as_dict()
    assert "confidence_centered" not in FiniteShotPolicy().as_dict()


@pytest.mark.parametrize("probability,risk,scope",[(.001,.2,"reduced_span"),(.4,10.,"full_span")])
def test_public_uncertainty_helpers_reject_joint_selected_points(probability,risk,scope):
    p=provider(probability)
    c=cache(p)
    selected=joint_span_diagnostic(p.session,c,JointRiskPolicy(risk))
    assert selected.diagnostics["status"]==scope and selected.point is not None
    with pytest.raises(ValueError,match="joint-selected"):
        ritz_uncertainty(p.session,c,selected.point)
    for helper in (bootstrap_ritz,bootstrap_ritz_samples):
        with pytest.raises(ValueError,match="joint-selected"):
            helper(p.session,c,result=selected.point,replicates=2)
        with pytest.raises(ValueError,match="joint-selected"):
            helper(p.session,c,solver_kwargs={"joint_risk":{"max_error":risk}},replicates=2)


def test_joint_small_uniform_tranches_rotate_across_calls_and_looks():
    p=provider(.4)
    w=len(p.plan.settings)
    assert w>=3
    # The tiny threshold makes every measured joint look abstain; two
    # one-shot uniform tranches in each two-shot round must share the cursor.
    cfg=PrecisionAcquisitionConfig(100,(2,)*w,1e-3,bootstrap_replicates=2,
             estimation=FiniteShotPolicy("joint",joint_risk=JointRiskPolicy(1e-12)))
    run=p.acquire_precision(cfg,seed=19)
    assert run.status=="failed"
    assert len(run.requests)==w+1
    assert all(l["joint_span"]["status"]=="abstained" for l in run.looks)
    counts=np.array([r["counts"] for r in run.requests[1:]])
    assert np.all(counts.sum(axis=1)==2)
    assert np.all(counts.sum(axis=0)==2)
