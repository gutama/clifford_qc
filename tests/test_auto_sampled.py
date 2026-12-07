"""Default dispatch, calibrated gates, budget contracts and legacy behavior."""
from dataclasses import replace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.run_sampled_ratio import JointShotSimulator
from benchmarks.noisy_readout_product import ProductReadoutSimulator
from clifford_qc.measurement import depolarizing_gate_bias
from clifford_qc.multivector import MV
from clifford_qc.sampled_reference import PreparedSampledReference
from clifford_qc.subspace import (SampledAutoOptions,resolve_auto_sampled,
                                  PrecisionAcquisitionConfig)
from clifford_qc.subspace.sampled import SampledProjectedProvider
from clifford_qc.workflows import run_workflow,export_workflow_evidence,verify_workflow_evidence


def fixture(draw=None,*,noisy=False):
    state=np.array([1.,0.,0.,0.],complex)
    sim=ProductReadoutSimulator(state,2,[.02]*2,[.035]*2) if noisy else JointShotSimulator(state,2)
    ref=PreparedSampledReference(2,"auto-fixture-"+str(noisy),draw or sim.draw)
    h=MV.from_terms(2,{"ZI":.5,"XI":.3,"IZ":.1,"XX":.2,"YY":-.1})
    eye=MV.scalar(2,1)
    gens=[("I",eye),("mixed",eye+.3*MV.from_terms(2,{"XI":1.})+.2*MV.from_terms(2,{"IZ":1.}))]
    return SampledProjectedProvider(ref,h,gens,block_size=2),sim


def workflow(p,**kwargs):
    return run_workflow(p,problem="auto fixture",unit="Ha",seed=17,**kwargs).as_dict()


class AutoSampledTests(unittest.TestCase):
    def test_default_keeps_the_legacy_full_pencil_contract(self):
        p,_=fixture()
        default=workflow(p,shots=1000)
        legacy=workflow(p,shots=1000,sampled_policy="legacy")
        self.assertEqual(default["outcome"]["energies"],legacy["outcome"]["energies"])
        self.assertTrue(default["outcome"]["energies"])
        self.assertEqual(default["outcome"]["status"],"sampled_projected_solve_completed")
        self.assertNotIn("sampled_policy",default["request"])
        self.assertNotIn("policy_dispatch",default["outcome"]["method_details"])
        self.assertNotIn("fixed_direction_estimate",default["outcome"])

    def test_unknown_noise_auto_is_not_an_ideal_certificate(self):
        p,_=fixture()
        doc=workflow(p,shots=10000,sampled_policy="auto")
        d=doc["request"]["policy_dispatch"]
        self.assertEqual(d["effective_policy"],"auto")
        self.assertFalse(d["split"])
        self.assertFalse(d["ideal_target_declared"])
        self.assertEqual(d["confidence_bound"],"bernstein")
        self.assertEqual(doc["outcome"]["energies"],[])
        self.assertEqual(doc["outcome"]["fixed_direction_estimate"]["scope"],"observed_setting_targets")
        self.assertIsNone(doc["outcome"]["uncertainty"]["energy_interval"])
        ledger=doc["cost_ledger"]["measurement"]
        self.assertEqual(ledger["shots"],10000*len(p.plan.settings))
        details=doc["outcome"]["method_details"]
        self.assertEqual(len({r["seed"] for r in details["requests"]}),len(details["requests"]))
        self.assertEqual(sum(sum(o["counts"]) for o in details["observations"]),ledger["in_run_shots"])
        self.assertTrue(all(r["status"]=="confirmed" for r in details["requests"]))

    def test_explicit_ideal_and_declared_bias_calibration(self):
        p,sim=fixture(noisy=True)
        cal,_=sim.calibrate(p.reference_identity,5000,101)
        budget=100000
        gate0=SampledAutoOptions(calibration=cal,ideal_gates=True)
        ideal=resolve_auto_sampled(p,budget,auto_options=gate0)
        self.assertTrue(ideal.split)
        self.assertTrue(ideal.calibration_used)
        gate=depolarizing_gate_bias(p.plan.settings,.001,.003)
        noisy=SampledAutoOptions(calibration=cal,gate_bias=gate)
        self.assertFalse(resolve_auto_sampled(p,budget,auto_options=noisy).split)
        unknown=resolve_auto_sampled(p,budget,auto_options=SampledAutoOptions(calibration=cal))
        self.assertFalse(unknown.ideal_target_declared)
        self.assertFalse(unknown.split)
        doc=workflow(p,total_budget=budget,auto_options=gate0)
        ledger=doc["cost_ledger"]["measurement"]
        self.assertEqual(ledger["charged_calibration_shots"],10000)
        self.assertEqual(ledger["in_run_shots"]+10000,ledger["shots"])
        self.assertEqual(ledger["shots"],budget)
        self.assertEqual(doc["outcome"]["fixed_direction_estimate"]["scope"],
                         "ideal_word_targets_given_declared_gate_bounds")
        ev=doc["outcome"]["method_details"]["evaluation"]
        self.assertGreater(np.max(np.array(ev["calibration_covariance"])),0.)
        self.assertEqual(doc["request"]["auto_options"]["calibration"]["identity"],cal.identity)

    def test_legacy_and_preflight_dispatch(self):
        p,_=fixture()
        settings=p.plan.settings
        legacy=workflow(p,shots=1000,sampled_policy="legacy")
        measured=p.reconstruct(p.reference.sample(settings,1000,seed=17)).problem.solve()
        np.testing.assert_allclose(legacy["outcome"]["energies"],measured.energies)
        self.assertNotIn("sampled_policy",legacy["request"])
        explicit=workflow(p,shots=[1000]*len(settings),sampled_policy="auto")
        self.assertEqual(explicit["outcome"]["energies"],legacy["outcome"]["energies"])
        self.assertEqual(explicit["request"]["policy_dispatch"]["reasons"],["explicit_fixed_count_vector"])
        small=workflow(p,shots=2,sampled_policy="auto")
        self.assertEqual(small["request"]["policy_dispatch"]["effective_policy"],"legacy")
        self.assertEqual(small["cost_ledger"]["measurement"]["shots"],2*len(settings))
        with patch("clifford_qc.subspace.auto_sampled.MAX_AUTO_GENERATORS",1):
            self.assertEqual(resolve_auto_sampled(p,100000).reasons,
                             ("auto_dense_covariance_resource_guard",))
        with patch("clifford_qc.subspace.auto_sampled.MAX_SPLIT_WORDS",1):
            d=resolve_auto_sampled(p,100000,auto_options=SampledAutoOptions(ideal_readout=True,ideal_gates=True))
            self.assertEqual(d.effective_policy,"auto")
            self.assertFalse(d.split)
            self.assertIn("split_resource_guard_assigned_only",d.reasons)

    def test_invalid_noise_metadata_never_draws(self):
        calls=[]
        def draw(*args):
            calls.append(args)
            raise AssertionError("invalid request sampled")
        p,sim=fixture(draw,noisy=True)
        cal,_=sim.calibrate(p.reference_identity,5000,29)
        with self.assertRaisesRegex(ValueError,"reference/register"):
            workflow(p,total_budget=100000,auto_options=SampledAutoOptions(calibration=replace(cal,reference_identity="other")))
        with self.assertRaisesRegex(ValueError,"confidence budget"):
            workflow(p,total_budget=100000,delta=.01,auto_options=SampledAutoOptions(calibration=cal))
        with self.assertRaisesRegex(ValueError,"exactly"):
            workflow(p,total_budget=100000,auto_options=SampledAutoOptions(calibration=cal,gate_bias={}))
        with self.assertRaisesRegex(ValueError,"budget"):
            workflow(p,total_budget=10000,auto_options=SampledAutoOptions(calibration=cal))
        self.assertEqual(calls,[])

    def test_failed_stage_retains_confirmed_cost_and_does_not_retry(self):
        p0,sim=fixture()
        calls=[]
        def draw(settings,counts,seed,identity):
            calls.append(seed)
            if len(calls)>1:
                raise RuntimeError("device disconnected")
            return sim.draw(settings,counts,seed,identity)
        p,_=fixture(draw)
        doc=workflow(p,total_budget=100000,sampled_policy="auto")
        self.assertEqual(doc["outcome"]["status"],"sampled_auto_failed")
        self.assertEqual(doc["outcome"]["energies"],[])
        self.assertIsNone(doc["outcome"]["fixed_direction_estimate"])
        ledger=doc["cost_ledger"]["measurement"]
        self.assertGreater(ledger["in_run_shots"],0)
        self.assertGreater(ledger["unconfirmed_requested_shots"],0)
        self.assertFalse(ledger["physical_cost_complete"])
        self.assertIsNone(ledger["unused_budget"])
        self.assertEqual(len(calls),2)
        self.assertEqual(len(doc["outcome"]["method_details"]["observations"]),1)
        self.assertEqual(p.reference_identity,p0.reference_identity)

    def test_unexpected_defect_propagates_after_sampling(self):
        p,_=fixture()
        def defect(*args,**kwargs):
            raise TypeError("simulated defect")
        with patch("clifford_qc.subspace.readout_ritz.assigned_readout_estimates",defect):
            with self.assertRaisesRegex(TypeError,"simulated defect") as caught:
                workflow(p,total_budget=100000,sampled_policy="auto")
        if hasattr(caught.exception,"add_note"):
            self.assertIn("automatic sampling request",
                          "\n".join(getattr(caught.exception,"__notes__",[])))

    def test_adaptive_contract_and_export(self):
        p,_=fixture()
        cfg=PrecisionAcquisitionConfig(300,(2000,),10.)
        a=run_workflow(p,problem="auto fixture",unit="Ha",seed=17,precision_config=cfg,
                       sampled_policy="auto").as_dict()
        b=run_workflow(p,path="sampled_precision",problem="auto fixture",unit="Ha",seed=17,
                       precision_config=cfg,sampled_policy="legacy").as_dict()
        default=run_workflow(p,problem="auto fixture",unit="Ha",seed=17,precision_config=cfg).as_dict()
        self.assertEqual(a["outcome"]["energies"],b["outcome"]["energies"])
        self.assertEqual(default["outcome"]["energies"],b["outcome"]["energies"])
        self.assertEqual(a["request"]["policy_dispatch"]["reasons"],["explicit_adaptive_precision_contract"])
        self.assertNotIn("sampled_policy",default["request"])
        result=run_workflow(p,problem="auto fixture",unit="Ha",seed=17,total_budget=100000,
                            auto_options=SampledAutoOptions(ideal_readout=True,ideal_gates=True))
        with TemporaryDirectory() as directory:
            receipt=export_workflow_evidence(result,Path(directory)/"auto.zip")
            self.assertTrue(verify_workflow_evidence(receipt["path"])["files"]["result.json"])


if __name__=="__main__":
    unittest.main()
