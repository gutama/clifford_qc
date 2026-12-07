"""Guarded opt-in policy for fixed-budget sampled execution.

The policy estimates a frozen direction, not a full-bank eigenvalue. Noise
assumptions are caller declarations: no device capability implies ideal
assignment, valid calibration, or zero gate bias.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import math
from numbers import Real
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..measurement.calibrated_readout import MAX_SPLIT_WORDS as _DUAL_WORD_CAP, ReadoutCalibration
from ..sampled_reference import (SampledObservations,nonnegative_integer,
                                 settings_identity,shot_vector,validate_batch)
from .joint_span import JointRiskPolicy
from .readout_ritz import ReadoutRitzRun,acquire_readout_ritz


# Preflight resource guards, not statistical thresholds. The split limits
# match the current word-dual implementation. The joint pencil has 2*m*m
# coordinates, and score covariance is dense within each readout setting.
MAX_AUTO_GENERATORS=16
MAX_SCORE_COVARIANCE_BYTES=64*2**20
MAX_SPLIT_WORDS=_DUAL_WORD_CAP
MAX_SPLIT_VARIABLES=16384


@dataclass(frozen=True)
class SampledAutoOptions:
    """Noise declarations for the automatic policy.

    Omit calibration and ideal_readout to obtain an unmitigated, observed
    target diagnostic. Supply a reference-bound finite calibration (its
    model/stationarity remains a caller assumption), or declare ideal
    assignment explicitly. Set ideal_gates=True only for known ideal gates;
    otherwise provide valid per-setting gate expectation-bias envelopes.
    Unknown gate bounds disable overlapping splitting. Nonzero known bounds
    permit robust splitting only with an explicit positive bias_weight.
    """
    calibration: ReadoutCalibration | None = None
    ideal_readout: bool = False
    ideal_gates: bool = False
    gate_bias: Mapping[tuple,float] | None = None
    joint_risk: JointRiskPolicy = JointRiskPolicy(.1)
    bias_weight: float = 0.

    def __post_init__(self):
        if type(self.ideal_readout) is not bool or type(self.ideal_gates) is not bool:
            raise ValueError("ideal declarations must be bool")
        if self.calibration is not None and not isinstance(self.calibration,ReadoutCalibration):
            raise TypeError("calibration must be a ReadoutCalibration")
        if self.calibration is not None and self.ideal_readout:
            raise ValueError("declare either ideal assignment or calibrated assignment, not both")
        if not isinstance(self.joint_risk,JointRiskPolicy):
            raise TypeError("joint_risk must be a JointRiskPolicy")
        if (isinstance(self.bias_weight,(bool,np.bool_)) or not isinstance(self.bias_weight,Real)
                or not math.isfinite(self.bias_weight) or self.bias_weight<0):
            raise ValueError("bias_weight must be finite and nonnegative")
        if self.gate_bias is not None:
            values={}
            for key,value in self.gate_bias.items():
                if (not isinstance(key,tuple) or isinstance(value,(bool,np.bool_))
                        or not isinstance(value,Real) or not math.isfinite(value) or not 0<=value<=2):
                    raise ValueError("gate bias requires finite per-setting bounds in [0,2]")
                values[key]=float(value)
            if self.ideal_gates and any(values.values()):
                raise ValueError("nonzero gate bias conflicts with ideal_gates")
            object.__setattr__(self,"gate_bias",MappingProxyType(values))

    def as_dict(self):
        result: dict={"calibration":None if self.calibration is None else {
            **asdict(self.calibration),"identity":self.calibration.identity,
            "shots":self.calibration.shots},
            "ideal_readout":self.ideal_readout,"ideal_gates":self.ideal_gates,
            "gate_bias":None if self.gate_bias is None else [[k,v] for k,v in self.gate_bias.items()],
            "joint_risk":asdict(self.joint_risk)}
        if self.bias_weight:
            result["bias_weight"]=float(self.bias_weight)
        return result


@dataclass(frozen=True)
class AutoSampledDecision:
    effective_policy: str
    reasons: tuple[str,...]
    split: bool
    confidence_bound: str
    calibration_used: bool
    ideal_target_declared: bool
    total_budget: int
    pilot_fraction: float = .5
    validation_fraction: float = .1
    endpoint_allocation: str = "protected"


def _options(provider,options,delta):
    opts=SampledAutoOptions() if options is None else options
    if not isinstance(opts,SampledAutoOptions):
        raise TypeError("auto_options must be SampledAutoOptions")
    if isinstance(delta,(bool,np.bool_)) or not isinstance(delta,Real) or not 0<delta<1:
        raise ValueError("delta must lie in (0,1)")
    cal=opts.calibration
    if cal is not None:
        if cal.reference_identity!=provider.reference_identity or cal.n!=provider.bank.n:
            raise ValueError("calibration reference/register mismatch")
        if cal.delta>=delta:
            raise ValueError("sampling confidence budget must exceed calibration delta")
    keys={s.key for s in provider.plan.settings}
    if opts.gate_bias is not None and set(opts.gate_bias)!=keys:
        raise ValueError("gate bias envelope must cover exactly the compiled settings")
    bounds={key:0. for key in keys} if opts.ideal_gates else (
        dict(opts.gate_bias) if opts.gate_bias is not None else None)
    # A gate-only envelope is not an ideal-word certificate for unknown
    # assignment. Do not pass it to the lower-level ideal-target API.
    gate=bounds if opts.ideal_readout or cal is not None else None
    if opts.bias_weight and gate is None:
        raise ValueError("bias-aware splitting requires declared gate bounds and ideal/calibrated assignment")
    return opts,gate


def resolve_auto_sampled(provider,total_budget,*,auto_options=None,delta=.05):
    """Deterministic, pre-shot dispatch; explicit legacy fallback reasons.

    Only known zero gate-bias envelopes enable variance-only signed
    overlap splits. Positive bounds require explicit robust splitting.
    Unknown noise retains assigned coefficients. Bernstein's compact rule is intentionally scoped
    to the four-qubit/rank-two setting sizes actually studied in PR #202.
    """
    provider._check_identity()
    budget=nonnegative_integer(total_budget,"total budget")
    opts,gate=_options(provider,auto_options,delta)
    settings=provider.plan.settings; w=len(settings); m=len(provider.bank)
    cost=opts.calibration.shots if opts.calibration else 0
    assigned=[len(s.assigned_word_codes) for s in settings]
    readable=[len(s.readouts) for s in settings]
    nwords=sum(assigned); overlap=sum(readable)-nwords
    fallback=None
    if not w:
        fallback="deterministic_bank"
    elif budget-cost<4*w:
        fallback="insufficient_independent_stage_budget"
    elif m>MAX_AUTO_GENERATORS or 8*sum(x*x for x in assigned)>MAX_SCORE_COVARIANCE_BYTES:
        fallback="auto_dense_covariance_resource_guard"
    if fallback:
        # Discarding a supplied noise model would silently change its
        # estimand or fail to charge calibration. Require an explicit caller
        # choice for such a request.
        if auto_options is not None:
            raise ValueError(f"auto policy cannot honor declared options: {fallback}")
        return AutoSampledDecision("legacy",(fallback,),False,"legacy",False,False,budget)
    reasons=[]
    if opts.calibration is not None:
        reasons.append("reference_bound_product_calibration")
    elif opts.ideal_readout:
        reasons.append("declared_ideal_assignment")
    else:
        reasons.append("uncalibrated_observed_targets")
    if gate is None:
        reasons.append("ideal_target_not_established")
    zero_gate=gate is not None and all(v==0. for v in gate.values())
    # With all-zero declared bounds the robust objective is the variance-only
    # split, so record that path rather than a bias-aware one.
    robust=bool(opts.bias_weight and gate is not None and not zero_gate)
    split=(zero_gate or robust) and overlap>0 and nwords<=MAX_SPLIT_WORDS and overlap<=MAX_SPLIT_VARIABLES and (
        8*sum(x*x for x in readable)<=MAX_SCORE_COVARIANCE_BYTES)
    if split and robust:
        reasons.append("declared_gate_envelope_bias_aware_split")
    elif split:
        reasons.append("declared_zero_gate_bias_overlapping_readers")
    elif not (zero_gate or robust):
        reasons.append("unknown_or_nonzero_bias_assigned_only")
    elif overlap<=0:
        reasons.append("no_overlapping_readers")
    else:
        reasons.append("split_resource_guard_assigned_only")
    bound="bernstein" if provider.bank.n<=4 and w<=16 and m<=2 else "hoeffding"
    reasons.append("compact_covariance_bound" if bound=="bernstein" else "general_hoeffding_bound")
    return AutoSampledDecision("auto",tuple(reasons),split,bound,opts.calibration is not None,
                               gate is not None,budget)


class _TrackingReference:
    """Receipt-preserving, validated transport for the three independent stages."""
    def __init__(self,provider):
        self.provider=provider
        self.original=provider.reference
        self.metadata=self.original.metadata
        self.observations: list[SampledObservations]=[]
        self.requests: list[dict]=[]
        self.sampling_seconds=0.

    def sample(self,settings,shots,*,seed):
        settings=tuple(settings); counts=shot_vector(settings,shots)
        seed=nonnegative_integer(seed,"stage seed")
        self.provider._check_identity()
        if any(r["seed"]==seed for r in self.requests):
            raise ValueError("automatic stage reused a seed")
        compiled={s.key:s for s in self.provider.plan.settings}
        if any(s.key not in compiled for s in settings):
            raise ValueError("stage setting not in compiled bank")
        circuit=settings_identity(settings)
        if circuit!=settings_identity(tuple(compiled[s.key] for s in settings)):
            raise ValueError("stage setting action differs from compiled bank")
        request={"stage":len(self.requests),"seed":seed,"counts":counts,
                 "settings_identity":circuit,"requested_shots":sum(counts),"status":"unconfirmed"}
        self.requests.append(request)
        start=perf_counter()
        try:
            obs=self.original.sample(settings,counts,seed=seed)
            self.provider._check_identity()
            if (not isinstance(obs,SampledObservations) or obs.seed!=seed
                    or obs.reference_identity!=self.provider.reference_identity
                    or obs.settings_identity!=circuit or obs.counts!=counts):
                raise ValueError("observation does not match independent stage")
            validate_batch(obs.batch,self.provider.reference_identity,self.provider.bank.n,settings,counts)
            # Distinct seeds and identities are metadata checks, not proof of
            # physical independence. Preserve original histogram order for replay.
            if any(o.identity==obs.identity for o in self.observations):
                raise ValueError("automatic stage reused observations")
        except Exception as exc:
            request["error"]={"type":type(exc).__name__,"message":str(exc)}
            raise ValueError(f"unconfirmed automatic sampling request: {exc}") from exc
        finally:
            self.sampling_seconds+=perf_counter()-start
        self.observations.append(obs)
        request.update(status="confirmed",observation_identity=obs.identity)
        return obs


class _TrackingProvider:
    def __init__(self,provider,reference):
        self.original=provider
        self.reference=reference

    def __getattr__(self,name):
        return getattr(self.original,name)


@dataclass(frozen=True)
class AutoSampledRun:
    decision: AutoSampledDecision
    result: ReadoutRitzRun | None
    observations: tuple[SampledObservations,...]
    requests: tuple[dict,...]
    calibration: ReadoutCalibration | None
    error: dict | None
    sampling_seconds: float
    inference_seconds: float

    @property
    def confirmed_shots(self):
        return sum(o.batch.hardware_shots for o in self.observations)

    @property
    def calibration_shots(self):
        return self.calibration.shots if self.calibration is not None else 0

    @property
    def total_shots(self):
        return self.confirmed_shots+self.calibration_shots

    @property
    def status(self):
        return self.result.status if self.result is not None else "failed"


def acquire_auto_sampled(provider,total_budget,*,seed,auto_options=None,solve_options=None,delta=.05):
    """Opt-in independent fixed-budget acquisition, retaining failure receipts.

    No fallbacks occur after a physical request. The high-level workflow
    handles preflight legacy compatibility dispatch; this native entry
    requires an admitted automatic policy. Sampling, inference and budget
    failures (ValueError, including LinAlgError, and ArithmeticError) after
    a request return a failed run with its receipts. Any other exception is
    a defect and propagates, noting how many requests were already issued.
    """
    seed=nonnegative_integer(seed,"seed")
    decision=resolve_auto_sampled(provider,total_budget,auto_options=auto_options,delta=delta)
    if decision.effective_policy!="auto":
        raise ValueError(f"automatic acquisition unavailable: {decision.reasons[0]}")
    options=dict(solve_options or {})
    if set(options)-{"tau_s","rel_tau","max_condition","norm_floor"}:
        raise ValueError("auto acquisition requires fixed scalar overlap cutoffs")
    for name,value in options.items():
        if (isinstance(value,(bool,np.bool_)) or not isinstance(value,Real)
                or (name=="max_condition" and (math.isnan(value) or value<=0))
                or (name!="max_condition" and (not math.isfinite(value) or value<0))):
            raise ValueError(f"invalid fixed cutoff: {name}")
    opts,gate=_options(provider,auto_options,delta)
    seeds=tuple(int(np.random.SeedSequence([seed,0x4155544f,i]).generate_state(1,np.uint64)[0])
                for i in range(3))
    if len(set(seeds))!=3 or (opts.calibration is not None and opts.calibration.seed in seeds):
        raise ValueError("automatic sampling streams collide with each other or calibration")
    transport=_TrackingReference(provider)
    proxy=_TrackingProvider(provider,transport)
    start=perf_counter(); result=None; error=None
    try:
        result=acquire_readout_ritz(proxy,opts.calibration,decision.total_budget,
            pilot_seed=seeds[0],validation_seed=seeds[1],endpoint_seed=seeds[2],
            joint_risk=opts.joint_risk,solver_options=options,split=decision.split,
            gate_bias=gate,delta=delta,pilot_fraction=decision.pilot_fraction,
            validation_fraction=decision.validation_fraction,endpoint_allocation=decision.endpoint_allocation,
            confidence_bound=decision.confidence_bound,
            bias_weight=opts.bias_weight if decision.split else 0.)
        spent=sum(o.batch.hardware_shots for o in transport.observations)+(opts.calibration.shots if opts.calibration else 0)
        if result.total_shots!=spent or spent>decision.total_budget:
            raise ArithmeticError("automatic acquisition physical-budget inconsistency")
    except (ValueError,ArithmeticError) as exc:
        if not transport.requests:
            raise
        result=None
        error={"type":type(exc).__name__,"message":str(exc)}
    except Exception as exc:
        # Unexpected defects are not reported as a scientific failure.
        if transport.requests and hasattr(exc,"add_note"):
            exc.add_note(f"{len(transport.requests)} automatic sampling request(s) "
                         f"were issued ({sum(r['requested_shots'] for r in transport.requests)} shots)")
        raise
    return AutoSampledRun(decision,result,tuple(transport.observations),tuple(transport.requests),
        opts.calibration,error,transport.sampling_seconds,max(0.,perf_counter()-start-transport.sampling_seconds))


__all__=["SampledAutoOptions","AutoSampledDecision","AutoSampledRun",
         "resolve_auto_sampled","acquire_auto_sampled"]
