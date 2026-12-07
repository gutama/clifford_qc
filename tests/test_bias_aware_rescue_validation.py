"""Regression tests for the paired rescue evidence audit, not new shots."""
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

if find_spec("scipy") is None:
    raise unittest.SkipTest("scientific record audit requires the research extra")

from benchmarks.check_bias_aware_rescue_validation import check_matched_candidates,check_risk


class RescueAuditTests(unittest.TestCase):
    def setUp(self):
        self.policy={"split":True,"bias_weight":1.}
        # Robust covariance can exceed assigned covariance, yet its
        # covariance-plus-bias risk is lower for every target.
        self.plan={"split_proxy":4.,"assigned_proxy":2.}
        self.ev={"gate_radii":[2.,1.]}
        self.risk={"weight":1.,"iterations":400,"optimized_risk":[5.,4.],
                   "assigned_risk":[10.,5.],"variance_only_risk":[9.,4.1],
                   "optimized_gate_radius":[2.,1.],"assigned_gate_radius":[3.,2.],
                   "variance_only_gate_radius":[2.,2.],"dual_gap":[.5,.2]}

    def test_risk_reconciles_original_covariance_proxies(self):
        check_risk(self.plan,self.risk,self.ev,self.policy)
        for key in ("split_proxy","assigned_proxy"):
            with self.subTest(proxy=key), self.assertRaises(AssertionError):
                check_risk({**self.plan,key:1e12},self.risk,self.ev,self.policy)

    def test_risk_rejects_invalid_target_vectors(self):
        cases={"optimized_risk":[0.,0.],"assigned_risk":[float('inf'),5.],
               "variance_only_risk":[9.],"dual_gap":[-1.,.2],
               "assigned_gate_radius":[-3.,2.],"variance_only_gate_radius":[20.,2.],
               "optimized_gate_radius":[2.,1.01]}
        for key,value in cases.items():
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_risk(self.plan,{**self.risk,key:value},self.ev,self.policy)
        # Even the gate envelope alone exceeds this forged risk.
        risk={**self.risk,"optimized_risk":[0.,0.],"dual_gap":[0.,0.]}
        with self.assertRaises(AssertionError):
            check_risk(self.plan,risk,self.ev,self.policy)

    def test_assigned_policy_rejects_robust_receipts(self):
        policy={"split":False,"bias_weight":0.}
        check_risk(self.plan,None,self.ev,policy)
        with self.assertRaises(AssertionError):
            check_risk(self.plan,self.risk,self.ev,policy)

    def candidates(self):
        coef=np.array([1.,2j,0.])
        frame=np.eye(3,dtype=complex)[:,:2]
        reference={"joint":SimpleNamespace(coefficients=coef,frame=frame,shift=-7.)}
        # Global phase and a different orthonormal basis for the same frame.
        equivalent={"joint":SimpleNamespace(coefficients=1j*coef,
                                   frame=frame[:,::-1]*np.array([1j,-1.]),shift=-7.+1e-12)}
        return reference,equivalent

    def test_family_invariance_accepts_phase_and_frame_gauge(self):
        reference,equivalent=self.candidates()
        check_matched_candidates(reference,equivalent,[],[])

    def test_family_invariance_rejects_changed_arms(self):
        reference,equivalent=self.candidates()
        mutations={"coefficients":np.array([2.,1j,0.]),"frame":np.eye(3)[:,1:],"shift":-7.01}
        for attr,new_value in mutations.items():
            with self.subTest(attr=attr), self.assertRaises(AssertionError):
                other=deepcopy(equivalent); setattr(other["joint"],attr,new_value)
                check_matched_candidates(reference,other,[],[])
        equivalent["joint"].coefficients*=2
        with self.assertRaises(AssertionError):
            check_matched_candidates(reference,equivalent,[],[])
        reference,equivalent=self.candidates()
        with self.assertRaises(AssertionError):
            check_matched_candidates(reference,{"raw":equivalent["joint"]},[],[])
        with self.assertRaises(AssertionError):
            check_matched_candidates(reference,equivalent,[],[["raw","unavailable"]])


if __name__ == "__main__":
    unittest.main()
