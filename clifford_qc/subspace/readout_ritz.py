"""Calibrated Ritz reconstruction and budgeted independent direction rescue."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..measurement.calibrated_readout import (MAX_SPLIT_WORDS, ReadoutEvaluation, ReadoutPlan,
    ReadoutPrior, ReadoutCalibration, assigned_readout_estimates, evaluate_readout_plan,
    functional_identity, plan_readout_measurement, readout_moments, split_capacity, _bias_parameters)
from ..measurement._scalable_split import validate_split_controls
from ..measurement.cache import GroupedWordCache
from ..reference_states import _digest, immutable_array
from ..sampled_reference import nonnegative_integer
from .direction_contrast import freeze_discarded_directions
from .frozen_direction import FrozenDirection, FrozenDirections, _distinct_directions, _scale
from .joint_span import JointRiskPolicy
from .linalg import SubspaceResult, solve_projected
from .pencil import _HermitianLayout, hermitian_parameter_layout, ratio_statistics


@dataclass(frozen=True,eq=False)
class CalibratedPencil:
    overlap: np.ndarray
    hamiltonian: np.ndarray
    covariance: np.ndarray
    shot_covariance: np.ndarray
    calibration_covariance: np.ndarray
    point: SubspaceResult | None
    delta_variance: float | None
    root_interval: tuple[float,float] | None
    overlap_lower: float | None
    scope: str
    evaluation: ReadoutEvaluation


def _pencil(session,evaluation,*,solver_options=None,root=0):
    """Full Hermitian entry propagation, including calibration cross-blocks."""
    m=len(session.indices); k=m*m
    root=nonnegative_integer(root,"root")
    if root>=m or evaluation.means.shape!=(2*k,):
        raise ValueError("pencil root or coordinate layout mismatch")
    layout=_HermitianLayout(m)
    S=layout.matrix(evaluation.means[:k]); H=layout.matrix(evaluation.means[k:])
    point=None; variance=None
    options=dict(solver_options or {})
    try:
        point=solve_projected(S,H,[session.bank.generator(i).label for i in session.indices],**options)
        if root<point.effective_rank:
            variance=ratio_statistics(S,H,evaluation.covariance,point.ritz_vector(root))["standard_error"]**2
    except (ValueError,np.linalg.LinAlgError,ArithmeticError):
        pass
    # A simultaneous coordinate rectangle -> Frobenius perturbation -> min-max
    # for a full positive pencil. No data-driven rank truncation masquerades
    # as a bound on the declared full-span root.
    radii=np.max(np.abs(evaluation.intervals-evaluation.means[:,None]),axis=1)
    norms=np.sqrt(np.maximum(S.diagonal().real,0))
    interval=None; lower=None
    if np.all(norms>1e-14):
        sn=S/norms[:,None]/norms[None,:]; hn=H/norms[:,None]/norms[None,:]
        factors=np.array([math.sqrt(1 if a==b else 2)/norms[a]/norms[b]
                          for a,b,_ in hermitian_parameter_layout(m)])
        es=float(np.linalg.norm(factors*radii[:k])); eh=float(np.linalg.norm(factors*radii[k:]))
        v,q=np.linalg.eigh(sn)
        guard=64*np.finfo(float).eps*m*max(1.,float(np.linalg.norm(sn)))
        lower=float(v[0])-es-guard
        if lower>0:
            F=q/np.sqrt(v)
            pencil=F.conj().T@hn@F
            roots=np.linalg.eigvalsh((pencil+pencil.conj().T)/2)
            radius=(eh+float(np.max(np.abs(roots)))*es+
                    64*np.finfo(float).eps*m*max(1.,float(np.max(np.abs(roots)))))/lower
            interval=(float(roots[root]-radius),float(roots[root]+radius))
    return CalibratedPencil(immutable_array(S),immutable_array(H),evaluation.covariance,
            evaluation.shot_covariance,evaluation.calibration_covariance,point,variance,
            interval,lower,evaluation.scope,evaluation)


def evaluate_calibrated_pencil(session,plan,observations,*,solver_options=None,root=0):
    """Reconstruct/solve a fixed measured pencil from an independent plan.

    Use `session.entry_functionals()` as the planning targets. Covariance is
    propagated to the selected Ritz point as a delta diagnostic, separately
    from the simultaneous full-span min-max bound (or explicit abstention).
    """
    if functional_identity(plan.targets)!=functional_identity(session.entry_functionals()):
        raise ValueError("readout plan does not target this pencil's entries")
    if plan.reference_identity!=session.bank.reference.metadata.identity:
        raise ValueError("readout plan does not belong to this pencil's reference")
    return _pencil(session,evaluate_readout_plan(plan,observations),
                   solver_options=solver_options,root=root)


class _PilotSession:
    """Adapt the existing risk-screen/rescue solver to calibrated coordinates.

    The raw cache is solely a receipt and physical-count carrier here. No
    ordinary +/-1 word estimator or old confidence routine is applied to
    corrected data. The full joint covariance includes calibration uncertainty.
    """
    def __init__(self,original,pencil):
        self.original=original; self.pencil=pencil
        self.bank=original.bank; self.indices=original.indices; self.words=original.words

    def new_cache(self):
        return GroupedWordCache(self.bank.n)

    def matrices(self,cache):
        return self.pencil.overlap,self.pencil.hamiltonian

    def entry_covariance(self,cache):
        return self.pencil.covariance

    def entry_functionals(self):
        return self.original.entry_functionals()

    def solve(self,cache,**options):
        return solve_projected(self.pencil.overlap,self.pencil.hamiltonian,
                [self.bank.generator(i).label for i in self.indices],**options)


class _PilotProvider:
    def __init__(self,provider,pencil,calibration):
        self.original=provider; self.bank=provider.bank; self.plan=provider.plan
        self.reference_identity=provider.reference_identity
        self.circuit_identity=provider.circuit_identity
        self.cache_identity=_digest(["calibrated_pilot.v1",provider.cache_identity,
                                      calibration.identity if calibration else None])
        self.session=_PilotSession(provider.session,pencil)

    def _check_identity(self):
        self.original._check_identity()


def freeze_calibrated_directions(provider,pilot,calibration=None,*,joint_risk=None,
                                 solver_options=None,max_discarded=8,gate_bias=None,delta=.05,
                                 include_overlaps=True,confidence_bound="hoeffding"):
    """Calibrated complete-bank pilot, then the existing joint risk/rescue rule.

    Only histogram moments enter inference. The pilot's point and delta
    uncertainty are diagnostic; it is never reused as a final quotient batch.
    """
    if (pilot.reference_identity!=provider.reference_identity
            or pilot.settings_identity!=provider.circuit_identity or any(n<2 for n in pilot.counts)):
        raise ValueError("complete pilot required")
    moments=readout_moments(provider.plan.settings,pilot,calibration,include_overlaps=include_overlaps)
    ev=assigned_readout_estimates(moments,provider.session.entry_functionals(),
                                 delta=delta,gate_bias=gate_bias,confidence_bound=confidence_bound)
    pencil=_pencil(provider.session,ev,solver_options=solver_options)
    family=freeze_discarded_directions(_PilotProvider(provider,pencil,calibration),pilot,
                 joint_risk=joint_risk if joint_risk is not None else JointRiskPolicy(.1),
                 solver_options=solver_options,max_discarded=max_discarded)
    return family,pencil,moments


@dataclass(frozen=True)
class ReadoutContrast:
    label: str
    difference: float | None
    standard_error: float | None
    interval: tuple[float,float] | None
    score: float | None


@dataclass(frozen=True)
class ReadoutSelection:
    incumbent: str
    selected: str | None
    reason: str
    changes: tuple[ReadoutContrast,...]
    selected_correction: float | None


def _contrast_targets(candidates,incumbent):
    base=next(c for c in candidates if c.label==incumbent)
    ordered=(base,)+tuple(c for c in candidates if c.label!=incumbent)
    functions=[base.residual,base.denominator]
    for c in ordered[1:]:
        functions.extend((c.residual-base.residual,c.denominator))
    # First-order contrast targeting (pilot normalization D=1, R=0).
    return ordered,tuple(functions),(.1,.1)+tuple(x for _ in ordered[1:] for x in (1.,.1))


def _select(ordered,evaluation,*,denominator_floor,z):
    k=len(ordered); L=len(evaluation.means)
    if L!=2*k:
        raise ValueError("contrast evaluation shape mismatch")
    A=np.eye(L)
    for i in range(1,k):
        A[2*i,0]=1.
    means=A@evaluation.means
    radii=np.abs(A)@np.max(np.abs(evaluation.intervals-evaluation.means[:,None]),axis=1)
    covariance=A@evaluation.covariance@A.T
    data=[]
    for i,c in enumerate(ordered):
        r,s=means[2*i:2*i+2]
        rr,rs=radii[2*i:2*i+2]
        ri=(r-rr,r+rr); si=(s-rs,s+rs)
        # The comparison is a heuristic, not a certification rule. Admit
        # statistically resolved positive denominators using the propagated
        # SE, but retain separate rigorous rectangles (which may abstain).
        if s-z*math.sqrt(max(0.,float(covariance[2*i+1,2*i+1])))<=denominator_floor:
            data.append(None)
            continue
        grad=np.zeros(L); grad[2*i]=1/s; grad[2*i+1]=-r/s**2
        variance=max(0.,float(grad@covariance@grad))
        upper=c.shift+r/s+z*math.sqrt(variance)
        remainder=[a*(1/b-1) for a in ri for b in si] if si[0]>denominator_floor else []
        data.append((float(c.shift+r/s),grad,
                     (min(remainder),max(remainder)) if remainder else None,upper,float(r/s)))
    incumbent=ordered[0].label; base=data[0]
    comparisons=[]
    for i,c in enumerate(ordered[1:],1):
        a=data[i]
        if base is None or a is None:
            comparisons.append(ReadoutContrast(c.label,None,None,None,None))
            continue
        diff=a[0]-base[0]; g=a[1]-base[1]
        se=math.sqrt(max(0.,float(g@covariance@g)))
        lo,hi=evaluation.intervals[2*i]
        shift=c.shift-ordered[0].shift
        bounds=(float(shift+lo+a[2][0]-base[2][1]),float(shift+hi+a[2][1]-base[2][0])) if (
                   a[2] is not None and base[2] is not None) else None
        comparisons.append(ReadoutContrast(c.label,diff,se,bounds,diff+z*se))
    if base is None:
        valid=[(d[3],c.label,i) for i,(c,d) in enumerate(zip(ordered,data,strict=True)) if d is not None]
        winner=min(valid)[2] if valid else None
        reason="incumbent_unresolved_fallback" if valid else "all_unresolved"
    else:
        valid=[(c.score,c.label,i) for i,c in enumerate(comparisons,1) if c.score is not None and c.score<0]
        winner=min(valid)[2] if valid else 0
        reason="challenger_selected" if valid else "incumbent_retained"
    return ReadoutSelection(incumbent,ordered[winner].label if winner is not None else None,
                            reason,tuple(comparisons),data[winner][4] if winner is not None else None)


@dataclass(frozen=True)
class ReadoutEndpoint:
    status: str
    estimate: float | None
    raw_ratio: float | None
    interval: tuple[float,float] | None
    shot_variance: float | None
    calibration_variance: float | None
    denominator: float
    denominator_interval: tuple[float,float]
    shift: float
    direction_identity: str
    scope: str


def evaluate_readout_endpoint(plan,observations,direction,*,shift=None,denominator_floor=.05,z=1.645):
    """Evaluate one frozen quotient using the actual propagated covariance."""
    a=direction.shift if shift is None else float(shift)
    residual=direction.residual-_scale(direction.denominator,a-direction.shift)
    if functional_identity(plan.targets)!=functional_identity((residual,direction.denominator)):
        raise ValueError("endpoint targets do not match the frozen direction/shift")
    ev=evaluate_readout_plan(plan,observations)
    r,s=ev.means
    ri,si=tuple(ev.intervals[0]),tuple(ev.intervals[1])
    raw=float(a+r/s) if s!=0 else None
    if s-z*math.sqrt(max(0.,float(ev.covariance[1,1])))>denominator_floor or si[0]>denominator_floor:
        bounded=si[0]>denominator_floor
        corners=[a+x/y for x in ri for y in si] if bounded else []
        g=np.array([1/s,-r/s**2])
        shot=max(0.,float(g@ev.shot_covariance@g))
        cal=max(0.,float(g@ev.calibration_covariance@g))
        end=ReadoutEndpoint("resolved" if bounded else "point_only",raw,raw,
            (float(min(corners)),float(max(corners))) if bounded else None,
            shot,cal,float(s),si,a,direction.identity,ev.scope)
    else:
        end=ReadoutEndpoint("denominator_unresolved",None,raw,None,None,None,
                            float(s),si,a,direction.identity,ev.scope)
    return end,ev


@dataclass(frozen=True,eq=False)
class ReadoutRitzRun:
    status: str
    family: FrozenDirections
    pilot_pencil: CalibratedPencil
    selected: FrozenDirection | None
    selection: ReadoutSelection | None
    validation_plan: ReadoutPlan | None
    validation: ReadoutEvaluation | None
    endpoint_plan: ReadoutPlan | None
    endpoint: ReadoutEndpoint | None
    evaluation: ReadoutEvaluation | None
    total_shots: int
    budget: int


def acquire_readout_ritz(provider,calibration: ReadoutCalibration | None,total_budget,*,
                         pilot_seed,validation_seed,endpoint_seed,joint_risk=None,solver_options=None,
                         pilot_fraction=.5,validation_fraction=.1,minimum=2,max_discarded=8,
                         endpoint_allocation="protected",validation_allocation="protected",
                         split=True,gate_bias=None,delta=.05,denominator_floor=.05,z=1.645,
                         direct=None,recenter=True,range_fraction=.25,max_variables=16384,
                         confidence_bound="hoeffding",bias_weight=0.,validation_bias_weight=None,
                         ridge=1e-3,split_solver="auto",cg_tol=1e-10,cg_max_iterations=4000):
    """Budgeted calibrated rescue and fresh final inference on one reference.

    Calibration is charged once. Use half the remaining budget for the
    complete pilot, at most the declared validation fraction for distinct
    directions, and transfer the rest to the endpoint. No direction switch
    uses the endpoint. Validation may recenter the same frozen quotient,
    never refit its coefficients. `direct="raw"/"joint"` skips validation.
    Positive bias_weight optimizes both validation and endpoint splits using
    declared gate bounds; the legacy variance-only path uses zero.
    `validation_bias_weight` overrides the weight for the validation split
    only (None keeps bias_weight). The hybrid policy uses 0 there, so
    direction selection sees variance-optimal contrasts, and a positive
    bias_weight at the endpoint.
    """
    provider._check_identity()
    total_budget=nonnegative_integer(total_budget,"total budget")
    minimum=nonnegative_integer(minimum,"minimum")
    seeds=tuple(nonnegative_integer(s,"stage seed") for s in (pilot_seed,validation_seed,endpoint_seed))
    if len(set(seeds))!=3 or (calibration and calibration.seed in seeds):
        raise ValueError("stage seeds must be distinct from calibration and each other")
    if calibration and calibration.reference_identity!=provider.reference_identity:
        raise ValueError("calibration reference mismatch")
    if (minimum<2 or not 0<pilot_fraction<1 or not 0<=validation_fraction<1-pilot_fraction
            or not math.isfinite(z) or z<0 or not math.isfinite(denominator_floor)
            or denominator_floor<=0 or direct not in (None,"raw","joint")
            or split_solver not in ("auto","dense","iterative")):
        raise ValueError("invalid acquisition parameters")
    validate_split_controls(ridge,cg_tol,cg_max_iterations)
    cost=calibration.shots if calibration else 0
    available=total_budget-cost; settings=provider.plan.settings
    _bias_parameters(bias_weight,gate_bias,settings,split)
    if validation_bias_weight is None:
        validation_bias_weight=bias_weight
    _bias_parameters(validation_bias_weight,gate_bias,settings,split)
    if not settings or available<0:
        raise ValueError("nonempty measured bank and sufficient budget required")
    ps=int(available*pilot_fraction)//len(settings)
    if ps<minimum or available-ps*len(settings)<minimum*len(settings):
        raise ValueError("budget too small for independent pilot and endpoint")
    if max_variables is not None:
        max_variables=nonnegative_integer(max_variables,"max_variables")
    if split:
        # Every validation/endpoint target is a combination of pencil entries,
        # so these structural bounds hold for all later plans. Fail before
        # the pilot rather than after spending half the budget.
        words,readers=split_capacity(settings,provider.session.entry_functionals())
        needs_dense=split_solver=="dense" or bool(bias_weight) or bool(validation_bias_weight)
        if (needs_dense and words>MAX_SPLIT_WORDS) or (max_variables is not None and readers>max_variables):
            raise ValueError(f"overlap split could exceed its caps ({words} active words, "
                             f"{readers} alternate readers); use split=False or raise "
                             "max_variables before sampling")
    pilot=provider.reference.sample(settings,ps,seed=seeds[0])
    family,pencil,pm=freeze_calibrated_directions(provider,pilot,calibration,joint_risk=joint_risk,
              solver_options=solver_options,max_discarded=max_discarded,gate_bias=gate_bias,delta=delta,
              include_overlaps=split,confidence_bound=confidence_bound)
    selected=None; selection=None; vp=None; val=None; ep=None; end=None; ev=None
    spent=cost+pm.shots; vm=None
    distinct,_=_distinct_directions(family.candidates)
    if direct:
        selected=next((c for c in family.candidates if c.label==direct),None)
    elif len(distinct)==1:
        selected=distinct[0]
    elif distinct:
        labels={c.label for c in distinct}
        incumbent="joint" if "joint" in labels else "raw" if "raw" in labels else min(labels)
        ordered,targets,weights=_contrast_targets(distinct,incumbent)
        vb=int(available*validation_fraction)
        # Reserve enough to evaluate any direction and cover every setting,
        # or retain the incumbent without spending a token validation batch.
        if vb>=minimum*len(settings) and total_budget-spent-vb>=minimum*len(settings):
            vp=plan_readout_measurement(pm,targets,vb,split=split,allocation=validation_allocation,
                  minimum=minimum,range_fraction=range_fraction,delta=delta,gate_bias=gate_bias,
                  target_weights=weights,max_variables=max_variables,confidence_bound=confidence_bound,
                  bias_weight=validation_bias_weight,ridge=ridge,solver=split_solver,
                  cg_tol=cg_tol,cg_max_iterations=cg_max_iterations)
            obs=provider.reference.sample(vp.settings,vp.counts,seed=seeds[1])
            val=evaluate_readout_plan(vp,obs)
            vm=ReadoutPrior(provider.reference_identity,val.observation_identity,val.seed,
                            provider.bank.n,calibration,val.shots)
            spent+=val.shots
            selection=_select(ordered,val,denominator_floor=denominator_floor,z=z)
            selected=next((c for c in family.candidates if c.label==selection.selected),None)
        else:
            selected=next(c for c in distinct if c.label==incumbent)
    if selected is not None:
        shift=selected.shift
        if recenter and selection is not None and selection.selected_correction is not None:
            shift+=selection.selected_correction
        residual=selected.residual-_scale(selected.denominator,shift-selected.shift)
        targets=(residual,selected.denominator)
        deterministic=all(f.is_deterministic for f in targets)
        ep=plan_readout_measurement(pm,targets,0 if deterministic else total_budget-spent,split=split,
            allocation=endpoint_allocation,minimum=minimum,range_fraction=range_fraction,delta=delta,
            gate_bias=gate_bias,extra_prior=() if vm is None else (vm,),
            target_weights=(1.,.1),max_variables=max_variables,confidence_bound=confidence_bound,
            bias_weight=bias_weight,ridge=ridge,solver=split_solver,
            cg_tol=cg_tol,cg_max_iterations=cg_max_iterations)
        obs=provider.reference.sample(ep.settings,ep.counts,seed=seeds[2])
        end,ev=evaluate_readout_endpoint(ep,obs,selected,shift=shift,denominator_floor=denominator_floor,z=z)
        spent+=ev.shots
    status=end.status if end else "validation_unresolved" if val else "direction_unavailable"
    return ReadoutRitzRun(status,family,pencil,selected,selection,vp,val,ep,end,ev,spent,total_budget)


__all__=["CalibratedPencil","ReadoutContrast","ReadoutSelection","ReadoutEndpoint","ReadoutRitzRun",
         "evaluate_calibrated_pencil","freeze_calibrated_directions","evaluate_readout_endpoint",
         "acquire_readout_ritz"]
