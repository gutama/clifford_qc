"""Joint-bitstring simulator for asymmetric readout and Clifford Pauli noise.

Propagate local Pauli errors through the remaining Clifford gates. Their
final X masks act by XOR on the ideal joint distribution, so the gate-noise
simulation uses O(2**n) storage instead of a density matrix. Native gates and
depolarization conventions match noisy_readout_sim.py.
"""
from __future__ import annotations

import itertools

import numpy as np

from benchmarks.run_sampled_ratio import JointShotSimulator
from clifford_qc.measurement.calibrated_readout import ReadoutCalibration


def _propagate(x,z,suffix):
    x=set(x); z=set(z)
    def toggle(s,q):
        if q in s:
            s.remove(q)
        else:
            s.add(q)
    for name,qs in suffix:
        a=qs[0]
        if name=="H":
            if (a in x)!=(a in z):
                toggle(x,a); toggle(z,a)
        elif name in ("S","SDG"):
            if a in x:
                toggle(z,a)
        elif name=="CZ":
            b=qs[1]
            if a in x:
                toggle(z,b)
            if b in x:
                toggle(z,a)
        else:
            raise ValueError("unsupported native noise gate")
    return x


def gate_noisy_probabilities(ideal,n,gates,p1,p2,routing=1.):
    """Exact final joint distribution under independent native Pauli errors."""
    index=np.arange(1<<n)
    probs=ideal.copy()
    p2eff=(15/16)*(1-(1-16*p2/15)**routing)
    for i,(_,qs) in enumerate(gates):
        p=p1 if len(qs)==1 else p2eff
        if not p:
            continue
        updated=(1-p)*probs
        scale=p/(4**len(qs)-1)
        for paulis in itertools.product(range(4),repeat=len(qs)):
            if not any(paulis):
                continue
            x=[q for q,w in zip(qs,paulis) if w in (1,2)]
            z=[q for q,w in zip(qs,paulis) if w in (2,3)]
            mask=sum(1<<(n-1-q) for q in _propagate(x,z,gates[i+1:]))
            updated+=scale*probs[index^mask]
        probs=updated
    return probs


def assignment_probabilities(probs,alpha,beta,correlated=0.):
    n=len(alpha); tensor=np.asarray(probs,float).reshape((2,)*n)
    for q,(a,b) in enumerate(zip(alpha,beta,strict=True)):
        mat=np.array([[1-a,b],[a,1-b]])
        tensor=np.tensordot(mat,tensor,axes=([1],[q]))
        tensor=np.moveaxis(tensor,0,q)
    probs=tensor.reshape(-1)
    if correlated:
        # Deliberate model-mismatch stress only: one correlated two-bit flip.
        mask=(1<<(n-1))|(1<<(n-2))
        probs=(1-correlated)*probs+correlated*probs[np.arange(1<<n)^mask]
    return probs/probs.sum()


class ProductReadoutSimulator(JointShotSimulator):
    def __init__(self,state,n,alpha,beta,*,p1=0.,p2=0.,routing=1.,correlated=0.):
        super().__init__(state,n)
        self.alpha=np.asarray(alpha,float); self.beta=np.asarray(beta,float)
        self.p1=p1; self.p2=p2; self.routing=routing; self.correlated=correlated
        self.noisy_tables={}

    def probabilities(self,setting):
        key=setting.clifford.identity
        if key not in self.noisy_tables:
            ideal=super().probabilities(setting)
            probs=gate_noisy_probabilities(ideal,self.n,tuple(setting.clifford.gates),
                                           self.p1,self.p2,self.routing)
            self.noisy_tables[key]=assignment_probabilities(probs,self.alpha,self.beta,self.correlated)
        return self.noisy_tables[key]

    def calibrate(self,reference_identity,shots,seed,*,delta=.025):
        rng=np.random.default_rng(seed)
        hist=[]
        for bit in (0,1):
            p=np.zeros(1<<self.n); p[-1 if bit else 0]=1.
            prob=assignment_probabilities(p,self.alpha,self.beta,self.correlated)
            values=rng.multinomial(shots,prob)
            hist.append({format(i,f"0{self.n}b"):int(x) for i,x in enumerate(values) if x})
        return ReadoutCalibration.from_histograms(reference_identity,seed,*hist,delta=delta),hist
