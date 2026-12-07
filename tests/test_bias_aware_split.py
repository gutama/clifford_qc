"""Robust coefficient conservation, certificates and independent workflow."""
from types import SimpleNamespace
import unittest

import numpy as np

from clifford_qc.measurement.calibrated_readout import (ReadoutGroupMoments,
    optimize_coefficient_split, depolarizing_gate_bias)
from clifford_qc.measurement.functionals import WordFunctional
from clifford_qc.subspace import SampledAutoOptions, resolve_auto_sampled, acquire_readout_ritz
from tests.test_auto_sampled import fixture, workflow


class BiasAwareSplitTests(unittest.TestCase):
    def groups(self):
        def group(key, codes, assigned, covariance):
            return ReadoutGroupMoments(SimpleNamespace(n=1,key=key,assigned_word_codes=assigned),
                100,codes,np.zeros(2),np.array(covariance),np.zeros((2,2)),
                np.ones(2)*2,np.zeros(2))
        return (group(('a',),(1,2),(1,2),[[1.,.8],[.8,1.]]),
                group(('b',),(1,3),(3,),np.eye(2)))

    def test_kink_optimum_and_certificate_against_dense_grid(self):
        groups=self.groups(); f=WordFunctional({1:1.,2:2.,3:1.})
        gate={('a',):.1,('b',):.01}
        v=optimize_coefficient_split(groups,(f,),(100,100))
        self.assertLess(v.weights[0][0,0],0.)
        s=optimize_coefficient_split(groups,(f,),(100,100),bias_weight=1.,gate_bias=gate)
        x,y=(w[:,0] for w in s.weights)
        self.assertAlmostEqual(x[0]+y[0],1.)
        self.assertAlmostEqual(x[1],2.)
        self.assertAlmostEqual(y[1],1.)
        # Independently evaluate all feasible coefficients on a fine grid.
        t=np.linspace(-2,2,40001)
        q=(1.001*(t*t+4+(1-t)**2+1)+3.2*t)/100
        b=.1*(abs(t)+2)+.01*(abs(1-t)+1)
        r=s.bias_risk
        self.assertIsNotNone(r)
        self.assertLessEqual(abs(x[0]),1e-4)
        self.assertLessEqual(r.optimized_risk[0],float(np.min(q+b*b))+1e-6)
        self.assertLess(r.optimized_risk[0],r.variance_only_risk[0])
        self.assertLess(r.optimized_gate_radius[0],r.variance_only_gate_radius[0])
        self.assertGreaterEqual(r.dual_gap[0],0.)
        self.assertLess(r.dual_gap[0],1e-6)
        self.assertGreaterEqual(s.optimal_proxy,v.optimal_proxy)

    def test_zero_known_bias_preserves_covariance_solution_and_multi_targets(self):
        g=self.groups(); f=(WordFunctional({1:1.,2:2.,3:1.}),WordFunctional({1:-2.,3:.5}))
        base=optimize_coefficient_split(g,f,(100,100))
        for gate in ({('a',):0.,('b',):0.},{('a',):.1,('b',):0.}):
            robust=optimize_coefficient_split(g,f,(100,100),bias_weight=1.,gate_bias=gate)
            r=robust.bias_risk
            np.testing.assert_array_less(np.array(r.optimized_risk),np.array(r.assigned_risk)+1e-12)
            np.testing.assert_array_less(np.array(r.optimized_risk),np.array(r.variance_only_risk)+1e-12)
            np.testing.assert_allclose(robust.weights[0][0]+robust.weights[1][0],[1.,-2.])
            if not any(gate.values()):
                for a,b in zip(robust.weights,base.weights,strict=True):
                    np.testing.assert_array_equal(a,b)
                self.assertEqual(r.iterations,0)

    def test_preflight_and_workflow_receipt(self):
        p,sim=fixture(noisy=True)
        cal,_=sim.calibrate(p.reference_identity,5000,101)
        gate=depolarizing_gate_bias(p.plan.settings,.001,.003)
        opts=SampledAutoOptions(calibration=cal,gate_bias=gate,bias_weight=1.)
        d=resolve_auto_sampled(p,100000,auto_options=opts)
        self.assertTrue(d.split)
        self.assertIn("declared_gate_envelope_bias_aware_split",d.reasons)
        # Zero declared bounds make the robust objective variance-only.
        zero=resolve_auto_sampled(p,100000,auto_options=SampledAutoOptions(
            calibration=cal,ideal_gates=True,bias_weight=1.))
        self.assertTrue(zero.split)
        self.assertIn("declared_zero_gate_bias_overlapping_readers",zero.reasons)
        self.assertNotIn("declared_gate_envelope_bias_aware_split",zero.reasons)
        with self.assertRaisesRegex(ValueError,"declared gate bounds"):
            resolve_auto_sampled(p,100000,auto_options=SampledAutoOptions(calibration=cal,bias_weight=1.))
        with self.assertRaisesRegex(ValueError,"declared gate bounds"):
            acquire_readout_ritz(p,cal,100000,pilot_seed=1,validation_seed=2,endpoint_seed=3,bias_weight=1.)
        doc=workflow(p,total_budget=100000,auto_options=opts)
        self.assertEqual(doc["cost_ledger"]["measurement"]["shots"],100000)
        details=doc["outcome"]["method_details"]
        self.assertEqual(doc["request"]["auto_options"]["bias_weight"],1.)
        plan=details["endpoint_plan"]
        r=plan["split"]["bias_risk"]
        self.assertEqual(r["weight"],1.)
        np.testing.assert_allclose(r["optimized_gate_radius"],details["evaluation"]["gate_radii"])
        self.assertEqual(len(set(plan["prior_seeds"]+[details["evaluation"]["seed"]])),len(plan["prior_seeds"])+1)


if __name__ == '__main__':
    unittest.main()
