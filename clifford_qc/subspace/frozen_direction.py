"""Pilot-frozen Ritz directions and independent centered quotient evaluation.

An optional validation batch selects one direction by the smallest
simultaneous upper confidence endpoint. A fresh final batch estimates
only that direction. The estimand is its exact Rayleigh quotient, not
the full-bank eigenvalue (nor the exact selected-span minimum).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType

import numpy as np

from ..measurement.cache import GroupedWordCache
from ..measurement.functionals import WordFunctional, quadratic_functional
from ..measurement.ratio import hoeffding_radius, pilot_setting_plan, uniform_setting_plan
from ..reference_states import _digest, immutable_array
from ..sampled_reference import SampledObservations, nonnegative_integer, settings_identity, validate_batch
from .joint_span import JointRiskPolicy, joint_span_diagnostic
from .sampled import cache_fixed_endpoint_observations


def _freeze(f):
    return WordFunctional(MappingProxyType(dict(f.coefficients)), float(f.constant))


def _scale(f, a):
    return WordFunctional({w:a*c for w,c in f.coefficients.items()}, a*f.constant)


def _f_id(f):
    return [f.constant, sorted(f.coefficients.items())]


@dataclass(frozen=True)
class FrozenDirection:
    label: str
    coefficients: np.ndarray
    frame: np.ndarray
    shift: float
    residual: WordFunctional
    denominator: WordFunctional

    @property
    def identity(self):
        return _digest([self.label,self.coefficients.tobytes().hex(),self.frame.tobytes().hex(),
                        self.shift,_f_id(self.residual),_f_id(self.denominator)])


@dataclass(frozen=True)
class FrozenDirections:
    provider_identity: str
    reference_identity: str
    pilot_identity: str
    pilot_seed: int
    pilot_shots: int
    candidates: tuple[FrozenDirection,...]
    unavailable: tuple[tuple[str,str],...]

    @property
    def identity(self):
        return _digest(["frozen_directions.v1",self.provider_identity,self.reference_identity,
                        self.pilot_identity,self.pilot_seed,self.pilot_shots,
                        [c.identity for c in self.candidates],self.unavailable])


def freeze_ritz_directions(provider, pilot, *, joint_risk: JointRiskPolicy,
                           anchor_index: int | None = None, solver_options=None):
    """Freeze raw and joint Ritz directions and an optional predeclared anchor.

    Only the pilot histograms enter direction construction. The anchor is a
    generator index, not an oracle-selected vector. Invalid numerical solves
    are recorded as unavailable. Normalize each direction by its pilot
    overlap so the denominator guard has a shared scale.
    """
    if not isinstance(joint_risk,JointRiskPolicy):
        raise TypeError("joint_risk must be a JointRiskPolicy")
    provider._check_identity()
    cache=cache_fixed_endpoint_observations(provider.session.new_cache(),pilot,
        reference_identity=provider.reference_identity,circuit_identity=provider.circuit_identity,
        n=provider.bank.n,settings=provider.plan.settings)
    options=dict(solver_options or {})
    if set(options)-{"tau_s","rel_tau","max_condition","norm_floor"}:
        raise ValueError("frozen directions require fixed overlap cutoffs")
    S,H=provider.session.matrices(cache)
    candidates=[]; unavailable=[]

    def add(label,c,frame):
        norm=float(np.vdot(c,S@c).real)
        if norm<=0 or not math.isfinite(norm):
            raise ValueError("nonpositive pilot direction overlap")
        c=immutable_array(c/math.sqrt(norm),complex)
        shift=float(np.vdot(c,H@c).real)
        if not math.isfinite(shift):
            raise ValueError("nonfinite pilot quotient")
        h=quadratic_functional(provider.bank,provider.session.indices,c,"element")
        s=quadratic_functional(provider.bank,provider.session.indices,c,"overlap")
        candidates.append(FrozenDirection(label,c,immutable_array(frame,complex),shift,
                                          _freeze(h-_scale(s,shift)),_freeze(s)))

    for label in ("raw","joint"):
        try:
            point=(provider.session.solve(cache,**options) if label=="raw" else
                   joint_span_diagnostic(provider.session,cache,joint_risk,**options).point)
            if point is None:
                raise ValueError("joint screen abstained")
            add(label,point.ritz_vector(),point.coefficients)
        except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
            unavailable.append((label,str(exc)))
    if anchor_index is not None:
        index=nonnegative_integer(anchor_index,"anchor_index")
        if index>=len(provider.session.indices):
            raise ValueError("anchor outside declared bank")
        c=np.eye(len(provider.session.indices),dtype=complex)[:,index]
        try:
            add("anchor",c,c[:,None])
        except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
            unavailable.append(("anchor",str(exc)))
    return FrozenDirections(provider.cache_identity,provider.reference_identity,pilot.identity,
                            pilot.seed,pilot.batch.hardware_shots,tuple(candidates),tuple(unavailable))


@dataclass(frozen=True)
class DirectionEvaluationPlan:
    family: FrozenDirections
    candidates: tuple[FrozenDirection,...]
    settings: tuple
    counts: tuple[int,...]
    stage: str
    excluded_seeds: tuple[int,...]
    prior_observations: tuple[str,...]
    prior_shots: int
    delta: float
    denominator_floor: float
    circuit_identity: str
    n: int
    selection_identity: str | None = None

    @property
    def identity(self):
        return _digest(["direction_evaluation.v1",self.family.identity,
                        [c.identity for c in self.candidates],self.circuit_identity,
                        self.counts,self.stage,self.excluded_seeds,self.prior_observations,
                        self.prior_shots,self.delta,self.denominator_floor,self.n,self.selection_identity])


@dataclass(frozen=True)
class DirectionEstimate:
    label: str
    status: str
    estimate: float | None
    raw_ratio: float | None
    interval: tuple[float,float] | None
    residual_mean: float
    denominator_mean: float
    residual_interval: tuple[float,float]
    denominator_interval: tuple[float,float]
    delta_variance: float | None
    direction_identity: str
    scope: str = "fixed_direction_rayleigh_quotient"


@dataclass(frozen=True)
class DirectionEvaluation:
    plan_identity: str
    observation_identity: str
    seed: int
    prior_shots: int
    shots: int
    estimates: tuple[DirectionEstimate,...]

    @property
    def total_shots(self):
        return self.prior_shots+self.shots


def _plan(provider,family,pilot,labels,shots,*,stage,delta,denominator_floor,
          minimum,allocation,validation=None):
    provider._check_identity()
    if (family.provider_identity!=provider.cache_identity or family.reference_identity!=provider.reference_identity
            or family.pilot_identity!=pilot.identity or family.pilot_seed!=pilot.seed
            or family.pilot_shots!=pilot.batch.hardware_shots):
        raise ValueError("frozen directions do not match provider and pilot")
    if (not isinstance(delta,Real) or isinstance(delta,bool) or not 0<delta<1
            or not isinstance(denominator_floor,Real) or isinstance(denominator_floor,bool)
            or not math.isfinite(denominator_floor) or denominator_floor<=0):
        raise ValueError("invalid direction confidence parameters")
    labels=tuple(labels)
    minimum=nonnegative_integer(minimum,"minimum")
    if minimum<1:
        raise ValueError("each evaluation setting requires at least one shot")
    shots=nonnegative_integer(shots,"shots")
    if not labels or len(set(labels))!=len(labels):
        raise ValueError("nonempty distinct candidate labels required")
    by_label={c.label:c for c in family.candidates}
    if any(label not in by_label for label in labels):
        raise ValueError("candidate unavailable")
    candidates=tuple(by_label[label] for label in labels)
    needed=set().union(*(set(c.residual.coefficients)|set(c.denominator.coefficients) for c in candidates))
    settings=tuple(s for s in provider.plan.settings if needed.intersection(s.assigned_word_codes))
    cache=cache_fixed_endpoint_observations(provider.session.new_cache(),pilot,
        reference_identity=provider.reference_identity,circuit_identity=provider.circuit_identity,
        n=provider.bank.n,settings=provider.plan.settings)
    # Deterministic candidates need no evaluations; do not miscount a budget
    # that cannot be spent. Otherwise all required settings get a shot floor.
    if not settings and shots:
        raise ValueError("deterministic direction requires zero evaluation shots")
    if allocation=="uniform":
        counts=uniform_setting_plan(settings,shots,minimum=minimum)
    elif allocation=="ratio":
        # Allocate for the centered numerator plus a small denominator
        # protection term. All weights are fitted only to the original pilot.
        targets=[f for c in candidates for f in (c.residual,_scale(c.denominator,.1))]
        counts=pilot_setting_plan(settings,cache,targets,shots,minimum=minimum)
    else:
        raise ValueError("allocation must be uniform or ratio")
    seeds=(family.pilot_seed,); identities=(family.pilot_identity,); prior=family.pilot_shots
    if validation is not None:
        seeds+=(validation.seed,); identities+=(validation.observation_identity,)
        prior+=validation.shots
    return DirectionEvaluationPlan(family,candidates,settings,counts,stage,seeds,identities,prior,
        float(delta),float(denominator_floor),settings_identity(settings),provider.bank.n,
        None if validation is None else validation.plan_identity)


def plan_direction_evaluation(provider,family,pilot,labels,shots,*,delta=.05,
                              denominator_floor=.05,minimum=2,allocation="ratio"):
    """Plan an untouched endpoint for one preselected candidate."""
    labels=tuple(labels)
    if len(labels)!=1:
        raise ValueError("a final endpoint evaluates exactly one direction")
    return _plan(provider,family,pilot,labels,shots,stage="final",delta=delta,
                 denominator_floor=denominator_floor,minimum=minimum,allocation=allocation)


def plan_direction_validation(provider,family,pilot,shots,*,delta=.05,
                              denominator_floor=.05,minimum=2,allocation="uniform"):
    """Plan a fresh simultaneous validation batch over the frozen family."""
    return _plan(provider,family,pilot,[c.label for c in family.candidates],shots,stage="validation",
                 delta=delta,denominator_floor=denominator_floor,minimum=minimum,allocation=allocation)


def evaluate_directions(plan: DirectionEvaluationPlan, observations):
    """Evaluate centered quotient(s); refuse reused pilot/validation seeds.

    A simultaneous Bonferroni rectangle for residual and denominator per
    candidate gives conditional coverage for the exact frozen quotients
    under independent IID bounded shots, not an eigensolver certificate.
    """
    if not isinstance(observations,SampledObservations):
        raise TypeError("expected sampled observations")
    if (observations.seed in plan.excluded_seeds or observations.identity in plan.prior_observations):
        raise ValueError("evaluation must use fresh independent observations")
    if (observations.reference_identity!=plan.family.reference_identity
            or observations.settings_identity!=plan.circuit_identity
            or settings_identity(plan.settings)!=plan.circuit_identity
            or observations.counts!=plan.counts):
        raise ValueError("observations do not match frozen direction plan")
    validate_batch(observations.batch,plan.family.reference_identity,plan.n,plan.settings,plan.counts)
    cache=GroupedWordCache(plan.n)
    if observations.batch.groups:
        cache.add_batch(observations.batch)
    estimates=[]
    for c in plan.candidates:
        r,s=c.residual.estimate(cache),c.denominator.estimate(cache)
        share=plan.delta/(2*len(plan.candidates))
        rr=hoeffding_radius(c.residual,cache,share)
        rs=hoeffding_radius(c.denominator,cache,share)
        ri,si=(r-rr,r+rr),(s-rs,s+rs)
        raw=c.shift+r/s if s!=0 else None
        valid=si[0]>plan.denominator_floor
        corners=[c.shift+a/b for a in ri for b in si] if valid else []
        variance=None if raw is None else max(0.,(
            c.residual.variance(cache)+(r/s)**2*c.denominator.variance(cache)
            -2*(r/s)*c.residual.covariance(c.denominator,cache))/s**2)
        estimates.append(DirectionEstimate(c.label,"resolved" if valid else "denominator_unresolved",
            raw if valid else None,raw,(min(corners),max(corners)) if valid else None,
            r,s,ri,si,variance,c.identity))
    return DirectionEvaluation(plan.identity,observations.identity,observations.seed,plan.prior_shots,
                               cache.total_shots,tuple(estimates))


def plan_validated_direction(provider,family,pilot,validation_plan,validation_observations,shots,
                             *,delta=.05,denominator_floor=.05,minimum=2,allocation="ratio"):
    """Choose once by validation UCB; freeze a separate final endpoint.

    Returns (validation, final_plan). If no denominator resolves, final_plan
    is None. The final interval is conditional on both completed stages.
    """
    if validation_plan.stage!="validation" or validation_plan.family.identity!=family.identity:
        raise ValueError("validation plan does not belong to frozen family")
    validation=evaluate_directions(validation_plan,validation_observations)
    resolved=[e for e in validation.estimates if e.interval is not None]
    if not resolved:
        return validation,None
    winner=min(resolved,key=lambda e:(e.interval[1],e.label))
    return validation,_plan(provider,family,pilot,(winner.label,),shots,stage="final",delta=delta,
        denominator_floor=denominator_floor,minimum=minimum,allocation=allocation,validation=validation)


__all__=["FrozenDirection","FrozenDirections","DirectionEvaluationPlan","DirectionEstimate",
         "DirectionEvaluation","freeze_ritz_directions","plan_direction_evaluation",
         "plan_direction_validation","evaluate_directions","plan_validated_direction"]
