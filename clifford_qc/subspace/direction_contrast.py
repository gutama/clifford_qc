"""Independent paired contrasts for pilot-discarded overlap directions.

Selection uses a plug-in delta-method score (heuristic), while simultaneous
bounded-shot contrast intervals and the untouched final quotient are separate
evidence. No exact reference amplitudes enter the sampled path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real

import numpy as np

from ..measurement.cache import GroupedWordCache
from ..measurement.functionals import quadratic_functional
from ..measurement.ratio import hoeffding_radius, pilot_setting_plan, range_setting_plan
from ..reference_states import _digest, immutable_array
from ..sampled_reference import nonnegative_integer
from .frozen_direction import (FrozenDirection, DirectionEvaluationPlan, DirectionEvaluation,
                               _freeze, _scale, _plan,
                               _required_settings, evaluate_directions,
                               freeze_ritz_directions, plan_direction_validation)
from .linalg import canonical_eigh, normalize_overlap
from .sampled import cache_fixed_endpoint_observations


def _pilot_cache(provider, pilot):
    return cache_fixed_endpoint_observations(provider.session.new_cache(),pilot,
        reference_identity=provider.reference_identity,circuit_identity=provider.circuit_identity,
        n=provider.bank.n,settings=provider.plan.settings)


def freeze_discarded_directions(provider, pilot, *, joint_risk, solver_options=None,
                                max_discarded=8):
    """Freeze raw/joint plus one-mode restorations of a joint admitted span.

    Only modes above the existing numerical cutoff are eligible. Do not invert
    negative or numerically dead overlap modes. First modes in descending
    normalized-pilot-overlap order are restored up to the declared cap.
    No reference generator is a candidate. If joint is absent, raw is the
    incumbent and there are no one-mode restorations.
    """
    cap=nonnegative_integer(max_discarded,"max_discarded")
    family=freeze_ritz_directions(provider,pilot,joint_risk=joint_risk,
                                  solver_options=solver_options)
    by_label={c.label:c for c in family.candidates}
    if "joint" not in by_label or "raw" not in by_label:
        return family
    base,raw=by_label["joint"],by_label["raw"]
    rank,numeric=base.frame.shape[1],raw.frame.shape[1]
    if rank>=numeric or not cap:
        return family
    cache=_pilot_cache(provider,pilot)
    S,H=provider.session.matrices(cache)
    options=dict(solver_options or {})
    overlap=normalize_overlap(S,**{k:v for k,v in options.items() if k=="norm_floor"})
    vals,vecs=canonical_eigh(overlap.matrix)
    vals,vecs=vals[::-1],vecs[:,::-1]
    candidates=list(family.candidates); unavailable=list(family.unavailable)
    for k in range(rank,min(numeric,rank+cap)):
        label=f"rescue_{k:04d}"
        try:
            mode=np.zeros(S.shape[0],complex)
            mode[overlap.indices]=vecs[:,k]/overlap.scaling[overlap.indices]/np.sqrt(vals[k])
            frame=np.column_stack((base.frame,mode))
            metric=frame.conj().T@S@frame
            ev,q=np.linalg.eigh((metric+metric.conj().T)/2)
            if ev[0]<=0 or not np.all(np.isfinite(ev)):
                raise ValueError("nonpositive rescue metric")
            frame=frame@(q/np.sqrt(ev))
            hp=frame.conj().T@H@frame
            _,v=canonical_eigh((hp+hp.conj().T)/2)
            c=frame@v[:,0]
            norm=float(np.vdot(c,S@c).real)
            if norm<=0 or not math.isfinite(norm):
                raise ValueError("nonpositive rescue direction overlap")
            c=immutable_array(c/math.sqrt(norm),complex)
            shift=float(np.vdot(c,H@c).real)
            if not math.isfinite(shift):
                raise ValueError("nonfinite rescue shift")
            h=quadratic_functional(provider.bank,provider.session.indices,c,"element")
            s=quadratic_functional(provider.bank,provider.session.indices,c,"overlap")
            candidates.append(FrozenDirection(label,c,immutable_array(frame,complex),shift,
                                               _freeze(h-_scale(s,shift)),_freeze(s)))
        except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
            unavailable.append((label,str(exc)))
    return replace(family,candidates=tuple(candidates),unavailable=tuple(unavailable))


@dataclass(frozen=True)
class ContrastPlan:
    evaluation: DirectionEvaluationPlan
    incumbent: str
    z: float
    allocation: str
    selection: str

    @property
    def identity(self):
        return _digest(["paired_direction_contrast.v1",self.evaluation.identity,
                        self.incumbent,self.z,self.allocation,self.selection])


@dataclass(frozen=True)
class EnergyContrast:
    challenger: str
    incumbent: str
    estimate: float | None
    paired_variance: float | None
    unpaired_variance: float | None
    interval: tuple[float,float] | None
    heuristic_upper: float | None


@dataclass(frozen=True)
class ContrastEvaluation:
    plan_identity: str
    individual: DirectionEvaluation
    contrasts: tuple[EnergyContrast,...]
    selected: str | None
    reason: str


def plan_direction_contrasts(provider,family,pilot,shots,*,delta=.05,
                             denominator_floor=.05,minimum=2,z=1.645,
                             allocation="paired",selection="delta"):
    """Allocate a fresh common histogram batch for challenger-incumbent contrasts.

    With pilot normalization D=1 and centered residual R=0, the first-order
    contrast functional is R_challenger - R_incumbent. Sum its per-setting
    variances across challengers; include 0.1*D and reserve one quarter of the
    *extra* budget for coefficient-range protection. "range" is a comparator.
    """
    if not isinstance(z,Real) or isinstance(z,bool) or not math.isfinite(z) or z<0:
        raise ValueError("z must be nonnegative finite")
    if allocation not in ("paired","range") or selection not in ("delta","bounded"):
        raise ValueError("invalid contrast allocation or selection")
    # Contrasts compare distinct quotients: merge identical ones explicitly
    # rather than inherit the validation default.
    plan=plan_direction_validation(provider,family,pilot,shots,delta=delta,
        denominator_floor=denominator_floor,minimum=minimum,allocation="range",
        merge_identical=True)
    labels={c.label for c in plan.candidates}
    incumbent="joint" if "joint" in labels else "raw" if "raw" in labels else min(labels)
    base=next(c for c in plan.candidates if c.label==incumbent)
    if allocation=="paired" and plan.settings:
        targets=[c.residual-base.residual for c in plan.candidates if c.label!=incumbent]
        targets.extend(_scale(c.denominator,.1) for c in plan.candidates)
        if len(plan.candidates)==1:
            targets.append(base.residual)
        extra=shots-minimum*len(plan.settings)
        spread=extra//4
        # Assign the declared per-setting minimum once. The two extra splits
        # are deterministic functions of pilot data and frozen coefficients.
        n=pilot_setting_plan(plan.settings,_pilot_cache(provider,pilot),targets,
                             extra-spread,minimum=0)
        r=range_setting_plan(plan.settings,targets,spread,minimum=0)
        plan=replace(plan,counts=tuple(minimum+a+b for a,b in zip(n,r,strict=True)))
    return ContrastPlan(plan,incumbent,float(z),allocation,selection)


def evaluate_contrasts(plan,observations):
    """Evaluate paired ratio differences with actual within-shot covariance.

    The point difference uses both measured denominators. The gradient of
    R/D at the validation means gives an influence functional; variance of
    their difference includes every same-histogram cross-covariance. This
    plug-in diagnostic is not a finite-sample confidence bound.

    Separately, bound F=R_c-R_b, each R and D, then the exact remainder
    R*(1/D-1) at rectangle corners. A Bonferroni share over 3K-1 linear
    functionals yields simultaneous conditional contrast intervals.
    """
    p=plan.evaluation
    individual=evaluate_directions(p,observations)  # verifies identity, counts, fresh seed
    cache=GroupedWordCache(p.n)
    if observations.batch.groups:
        cache.add_batch(observations.batch)
    estimates={e.label:e for e in individual.estimates}
    base=next(c for c in p.candidates if c.label==plan.incumbent)
    share=p.delta/(3*len(p.candidates)-1)
    def bound(f,mean):
        r=hoeffding_radius(f,cache,share)
        return mean-r,mean+r
    def components(c):
        e=estimates[c.label]
        r,s=e.residual_mean,e.denominator_mean
        ri,si=bound(c.residual,r),bound(c.denominator,s)
        if si[0]<=p.denominator_floor:
            return None
        g=_scale(c.residual,1/s)-_scale(c.denominator,r/s**2)
        rem=[a*(1/b-1) for a in ri for b in si]
        return e.raw_ratio,g,(min(rem),max(rem))
    values={c.label:components(c) for c in p.candidates}
    b=values[base.label]
    results=[]
    for c in p.candidates:
        if c.label==base.label:
            continue
        a=values[c.label]
        if a is None or b is None:
            results.append(EnergyContrast(c.label,base.label,None,None,None,None,None))
            continue
        diff=a[0]-b[0]
        variance=max(0.,(a[1]-b[1]).variance(cache))
        unpaired=max(0.,a[1].variance(cache)+b[1].variance(cache))
        f=c.residual-base.residual
        lo,hi=bound(f,f.estimate(cache))
        shift=c.shift-base.shift
        interval=(shift+lo+a[2][0]-b[2][1],shift+hi+a[2][1]-b[2][0])
        results.append(EnergyContrast(c.label,base.label,diff,variance,unpaired,
                                      interval,diff+plan.z*math.sqrt(variance)))
    if b is None:
        # Incumbent cannot be compared. Do not label fallback a verified
        # improvement; defer to the resolved absolute quotient upper bound.
        valid=[e for e in individual.estimates if values[e.label] is not None]
        winner=min(valid,key=lambda e:(e.interval[1],e.label)).label if valid else None
        reason="incumbent_unresolved_fallback" if valid else "all_unresolved"
    else:
        def score(x):
            return x.heuristic_upper if plan.selection=="delta" else (
                None if x.interval is None else x.interval[1])
        eligible=[x for x in results if score(x) is not None and score(x)<0]
        winner=min(eligible,key=lambda x:(score(x),x.challenger)).challenger if eligible else base.label
        reason="challenger_selected" if eligible else "incumbent_retained"
    return ContrastEvaluation(plan.identity,individual,tuple(results),winner,reason)


def plan_contrast_endpoint(provider,family,pilot,validation_plan,observations,shots,
                           *,delta=.05,denominator_floor=.05,minimum=2,allocation="range"):
    """Choose once via independent contrasts, then freeze an untouched endpoint."""
    p=validation_plan.evaluation
    if p.stage!="validation" or p.family.identity!=family.identity:
        raise ValueError("contrast plan does not belong to frozen family")
    validation=evaluate_contrasts(validation_plan,observations)
    if validation.selected is None:
        return validation,None
    chosen=next(c for c in family.candidates if c.label==validation.selected)
    if not _required_settings(provider,(chosen,)):
        shots=0
    # Bind final plan to the full contrast policy, not merely the shared
    # measurement plan. Preserve both excluded observations and physical cost.
    prior=replace(validation.individual,plan_identity=validation.plan_identity)
    final=_plan(provider,family,pilot,(chosen.label,),shots,stage="final",delta=delta,
        denominator_floor=denominator_floor,minimum=minimum,allocation=allocation,validation=prior)
    return validation,final


__all__=["ContrastPlan","EnergyContrast","ContrastEvaluation","freeze_discarded_directions",
         "plan_direction_contrasts","evaluate_contrasts","plan_contrast_endpoint"]
