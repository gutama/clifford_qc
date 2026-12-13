"""Product assignment calibration and frozen linear measurement designs.

Every estimator acts on real observed bitstrings (signed inverse-channel
scores), never on synthetic histogram counts. Calibration is an independent
two-circuit experiment; its uncertainty is shared across all settings.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from .functionals import PackedCoefficients, WordFunctional
from .ratio import _proportional_plan, uniform_setting_plan
from ._bias_split import robust_split
from ._scalable_split import (
    CG_MAX_ITERATIONS, CG_TOLERANCE, SplitDiagnostics, solve_scalable_covariance_split,
    duality_gaps, validate_split_controls,
)
from ..reference_states import _digest, immutable_array
from ..sampled_reference import (SampledObservations, nonnegative_integer,
                                 settings_identity, validate_batch)

# Threshold for the dense word-indexed dual (one W x W matrix); larger
# variance-only splits dispatch to the sparse/matrix-free iterative solver.
MAX_SPLIT_WORDS=2048


@dataclass(frozen=True)
class ReadoutCalibration:
    """Asymmetric independent assignment channel, estimated from two batches.

    `zero_errors[q]` counts reported 1 on prepared 0; `one_errors[q]`
    counts reported 0 on prepared 1. Each batch measures all qubits together.
    The model assumes exact calibration preparations, stationary independent
    bit assignment errors and fresh calibration/measurement preparations.
    The data do not certify these assumptions or correct gate noise.
    """

    reference_identity: str
    seed: int
    zero_errors: tuple[int, ...]
    one_errors: tuple[int, ...]
    zero_shots: int
    one_shots: int
    delta: float = .025
    minimum_determinant: float = .1

    def __post_init__(self):
        if not isinstance(self.reference_identity,str) or not self.reference_identity:
            raise ValueError("calibration needs a reference identity")
        object.__setattr__(self,"seed",nonnegative_integer(self.seed,"calibration seed"))
        for errors,shots in (("zero_errors","zero_shots"),("one_errors","one_shots")):
            n=nonnegative_integer(getattr(self,shots),shots)
            counts=tuple(nonnegative_integer(x,errors) for x in getattr(self,errors))
            if n<2 or not counts or max(counts)>n:
                raise ValueError("invalid calibration counts")
            object.__setattr__(self,shots,n)
            object.__setattr__(self,errors,counts)
        if len(self.zero_errors)!=len(self.one_errors):
            raise ValueError("calibration register mismatch")
        if isinstance(self.delta,bool) or not 0<self.delta<1:
            raise ValueError("invalid calibration confidence budget")
        if isinstance(self.minimum_determinant,bool) or not 0<self.minimum_determinant<=1:
            raise ValueError("invalid determinant floor")
        if np.min(self.determinants-self.radii[0]-self.radii[1])<self.minimum_determinant:
            raise ValueError("assignment calibration unresolved at determinant floor")

    @classmethod
    def from_histograms(cls,reference_identity,seed,zero_hist,one_hist,*,
                        require_product=False,diagnostic_delta=.05,**kwargs):
        """Fit actual calibration histograms; optionally reject pair correlations.

        The guard only rejects detected violations, not certifies independence.
        Set it for production product-channel estimates; leave off for a
        deliberately mismatched-model diagnostic.
        """
        if type(require_product) is not bool:
            raise ValueError("require_product must be bool")
        if require_product and not diagnose_product_calibration(
                zero_hist,one_hist,delta=diagnostic_delta)["compatible"]:
            raise ValueError("product calibration rejected: detected pair correlation")
        histograms=(zero_hist,one_hist)
        n=len(next(iter(zero_hist),""))
        if not n:
            raise ValueError("empty calibration histogram")
        counts=[]; shots=[]
        for prepared,hist in enumerate(histograms):
            if not hist or any(len(b)!=n or set(b)-{"0","1"} for b in hist):
                raise ValueError("invalid calibration bitstring")
            values={b:nonnegative_integer(v,"calibration count") for b,v in hist.items()}
            shots.append(sum(values.values()))
            counts.append(tuple(sum(v for b,v in values.items() if int(b[q])!=prepared)
                                for q in range(n)))
        return cls(reference_identity,seed,counts[0],counts[1],*shots,**kwargs)

    @property
    def n(self):
        return len(self.zero_errors)

    @property
    def shots(self):
        return self.zero_shots+self.one_shots

    @property
    def alpha(self):
        return np.asarray(self.zero_errors,float)/self.zero_shots

    @property
    def beta(self):
        return np.asarray(self.one_errors,float)/self.one_shots

    @property
    def determinants(self):
        return 1-self.alpha-self.beta

    @property
    def radii(self):
        # One simultaneous event for all 2n parameters, independent of how
        # later readout plans are selected. Two-sided empirical-Bernstein
        # (Maurer-Pontil), with the sample Bernoulli variance; take the
        # tighter of it and Hoeffding after splitting the confidence budget.
        log=math.log(16*self.n/self.delta)
        out=[]
        for p,n in ((self.alpha,self.zero_shots),(self.beta,self.one_shots)):
            var=p*(1-p)*n/(n-1)
            eb=np.sqrt(2*var*log/n)+7*log/(3*(n-1))
            out.append(np.minimum(eb,math.sqrt(log/(2*n))))
        return tuple(out)

    @property
    def parameter_variance(self):
        # Diagonal plug-in delta covariance, conditional independent product
        # calibration shots. Floor avoids false certainty at all-zero errors.
        a,b=self.alpha,self.beta
        return np.r_[np.maximum(a*(1-a),.25/(self.zero_shots+1))/self.zero_shots,
                     np.maximum(b*(1-b),.25/(self.one_shots+1))/self.one_shots]

    @property
    def identity(self):
        return _digest(["product_readout.v1",self.reference_identity,self.seed,
                        self.zero_errors,self.one_errors,self.zero_shots,self.one_shots,
                        self.delta,self.minimum_determinant])


def diagnose_product_calibration(zero_hist,one_hist,*,delta=.05):
    """Flag detectable pairwise assignment correlations in calibration data.

    Simultaneous Bernoulli EB/Hoeffding rectangles for the marginal and
    joint error rates test compatibility with a product channel on the
    two uniform calibration patterns. Passing cannot establish independence
    on untested patterns, absence of higher-order correlations or drift.
    """
    if not 0<delta<1:
        raise ValueError("invalid diagnostic delta")
    n=len(next(iter(zero_hist),""))
    if n<1:
        raise ValueError("empty calibration pattern")
    log=math.log(16*(n*(n-1)//2+n)/delta)
    flagged=[]; maximum=0.
    for bit,hist in enumerate((zero_hist,one_hist)):
        if not hist or any(len(b)!=n or set(b)-{"0","1"} for b in hist):
            raise ValueError("invalid calibration pattern")
        counts=np.array([nonnegative_integer(v,"count") for v in hist.values()],float)
        N=float(counts.sum())
        if N<2:
            raise ValueError("insufficient calibration shots")
        errors=np.array([[int(b[q])!=bit for q in range(n)] for b in hist],float)
        p=counts@errors/N
        joint=(errors*counts[:,None]).T@errors/N
        def radius(x):
            return np.minimum(np.sqrt(2*x*(1-x)*log/(N-1))+7*log/(3*(N-1)),
                              math.sqrt(log/(2*N)))
        r=radius(p)
        for i in range(n):
            for j in range(i+1,n):
                x=joint[i,j]; residual=abs(float(x-p[i]*p[j]))
                maximum=max(maximum,residual)
                margin=residual-float(radius(x)+p[i]*r[j]+p[j]*r[i]+r[i]*r[j])
                if margin>0:
                    flagged.append((bit,i,j,margin))
    return {"compatible":not flagged,"flagged_pairs":tuple(flagged),
            "max_absolute_pair_covariance":maximum,"delta":float(delta)}


@dataclass(frozen=True,eq=False)
class ReadoutGroupMoments:
    setting: object
    shots: int
    codes: tuple[int,...]
    means: np.ndarray
    covariance: np.ndarray  # per-shot covariance, not covariance of mean
    jacobian: np.ndarray    # derivative of each mean w.r.t. alpha,beta
    ranges: np.ndarray      # a priori score width (never observed extrema)
    calibration_bias: np.ndarray


def _scores(group,setting,cal,codes=None):
    codes=tuple(sorted(setting.readouts if codes is None else codes))
    if not set(codes)<=set(setting.readouts):
        raise ValueError("score word absent from compiled setting")
    n=setting.n
    outcomes=list(group.hist.items())
    counts=np.array([v for _,v in outcomes],float)
    z=1.-2*np.array([[b=="1" for b in bits] for bits,_ in outcomes],float)
    N=group.shots
    if cal is None:
        phi=z
        determinant=np.ones(n)
        maxabs=np.ones(n)
        eps=np.zeros(n)
    else:
        determinant=cal.determinants
        phi=(z-(cal.beta-cal.alpha))/determinant
        maxabs=(1+np.abs(cal.beta-cal.alpha))/determinant
        eps=2*np.maximum(*cal.radii)/determinant
    values=np.empty((len(outcomes),len(codes)))
    jac=np.zeros((len(codes),2*n))
    widths=np.zeros(len(codes)); bias=np.zeros(len(codes))
    if cal is None and n<=64 and hasattr(np,"bitwise_count") and len(codes) and len(outcomes):
        out_bits=np.fromiter((int(bits,2) for bits,_ in outcomes),dtype=np.uint64,count=len(outcomes))
        masks=np.empty(len(codes),dtype=np.uint64)
        signs=np.empty(len(codes),dtype=float)
        for j,code in enumerate(codes):
            sign,positions=setting.readouts[code]
            signs[j]=float(sign)
            mask=0
            for q in positions:
                mask|=1<<(n-1-q)
            masks[j]=mask
            widths[j]=2. if positions else 0.
        parity=np.bitwise_count(out_bits[:,None]&masks[None,:])&np.uint8(1)
        values=signs[None,:]*(1.-2.*parity.astype(float))
    else:
        for j,code in enumerate(codes):
            sign,positions=setting.readouts[code]
            places=list(positions)
            values[:,j]=sign*np.prod(phi[:,places],axis=1)
            # Width of a nonempty parity score is at most 2*max absolute.
            widths[j]=2*np.prod(maxabs[places]) if places else 0.
            if cal is not None:
                bias[j]=np.prod(1+eps[places])-1
                for q in places:
                    other=sign*np.prod(phi[:,[p for p in places if p!=q]],axis=1)
                    jac[j,q]=counts@(other*(phi[:,q]+1)/determinant[q])/N
                    jac[j,n+q]=counts@(other*(phi[:,q]-1)/determinant[q])/N
    mean=counts@values/N
    centered=values-mean
    # Unbiased sample covariance of a joint shot. A separate allocation ridge
    # protects against plug-in zeros; neither is a confidence bound.
    covariance=(centered*counts[:,None]).T@centered/max(1,N-1)
    return ReadoutGroupMoments(setting,N,codes,*[immutable_array(x,float) for x in
           (mean,covariance,jac,widths,bias)])


@dataclass(frozen=True)
class ReadoutMoments:
    reference_identity: str
    observation_identity: str
    seed: int
    n: int
    calibration: ReadoutCalibration | None
    groups: tuple[ReadoutGroupMoments,...]

    @property
    def shots(self):
        return sum(g.shots for g in self.groups)


def readout_moments(settings,observations,calibration=None,*,include_overlaps=True,codes_by_setting=None):
    """Compute inverse-channel scores and joint moments from actual histograms."""
    settings=tuple(settings)
    if not isinstance(observations,SampledObservations):
        raise TypeError("expected sampled observations")
    n=observations.batch.n
    if observations.settings_identity!=settings_identity(settings):
        raise ValueError("readout settings mismatch")
    if calibration is not None and (calibration.reference_identity!=observations.reference_identity
          or calibration.n!=n or calibration.seed==observations.seed):
        raise ValueError("calibration must be separate and bound to this reference")
    validate_batch(observations.batch,observations.reference_identity,n,settings,observations.counts)
    groups={g.setting_key:g for g in observations.batch.groups}
    return ReadoutMoments(observations.reference_identity,observations.identity,observations.seed,n,
        calibration,tuple(_scores(groups[s.key],s,calibration,
            codes_by_setting[s.key] if codes_by_setting is not None else
            (None if include_overlaps else s.assigned_word_codes)) for s in settings if s.key in groups))


@dataclass(frozen=True)
class ReadoutPrior:
    """Provenance of a previously validated stage; no measurements are reused."""
    reference_identity: str
    observation_identity: str
    seed: int
    n: int
    calibration: ReadoutCalibration | None
    shots: int


def _frozen_targets(targets):
    targets=tuple(WordFunctional(PackedCoefficients(f.coefficients),float(f.constant)) for f in targets)
    if not targets or any(not math.isfinite(f.constant) or
           any(w==0 or not math.isfinite(c) for w,c in f.coefficients.items()) for f in targets):
        raise ValueError("nonempty finite nonidentity target functionals required")
    return targets


def functional_identity(targets):
    return _digest([[f.constant,sorted(f.coefficients.items())] for f in targets])


@dataclass(frozen=True,eq=False)
class BiasSplitRisk:
    """Fixed-count pilot robust risk and per-target gate envelopes (not CIs)."""
    weight: float
    assigned_risk: tuple[float,...]
    variance_only_risk: tuple[float,...]
    optimized_risk: tuple[float,...]
    assigned_gate_radius: tuple[float,...]
    variance_only_gate_radius: tuple[float,...]
    optimized_gate_radius: tuple[float,...]
    dual_gap: tuple[float,...]
    iterations: int


@dataclass(frozen=True,eq=False)
class CoefficientSplit:
    """For each group, a matrix [readable word, target]; columns sum by word."""
    codes: tuple[tuple[int,...],...]
    weights: tuple[np.ndarray,...]
    optimal_proxy: float
    assigned_proxy: float
    variables: int
    bias_risk: BiasSplitRisk | None = None
    # Robust weights have their own certificate in bias_risk.dual_gap.
    diagnostics: SplitDiagnostics | None = None
    variance_only_diagnostics: SplitDiagnostics | None = None

    @property
    def identity(self):
        parts=["coefficient_split.v1",self.codes,[x.tolist() for x in self.weights]]
        if self.bias_risk is not None:
            parts.extend(["bias_aware",self.bias_risk.weight])
        return _digest(parts)


def _active(groups,targets):
    needed=set().union(*(set(f.coefficients) for f in targets))
    indices=[tuple(i for i,w in enumerate(g.codes) if w in needed) for g in groups]
    codes=tuple(tuple(g.codes[i] for i in ii) for g,ii in zip(groups,indices,strict=True))
    assigned={}
    for k,(g,words) in enumerate(zip(groups,codes,strict=True)):
        for j,w in enumerate(words):
            if w in g.setting.assigned_word_codes:
                assigned[w]=(k,j)
    if set(assigned)!=needed:
        raise ValueError("target words not covered by assigned settings")
    return indices,codes,assigned


def _bias_parameters(bias_weight,gate_bias,settings,split):
    if (isinstance(bias_weight,(bool,np.bool_)) or not math.isfinite(bias_weight)
            or bias_weight<0):
        raise ValueError("bias_weight must be finite and nonnegative")
    if bias_weight and (not split or gate_bias is None):
        raise ValueError("bias-aware splitting requires split=True and declared gate bounds")
    if gate_bias is None:
        return None
    try:
        gb=tuple(float(gate_bias[s.key]) for s in settings)
    except KeyError as exc:
        raise ValueError("missing per-setting expectation bias bound") from exc
    if any(not math.isfinite(x) or not 0<=x<=2 for x in gb):
        raise ValueError("invalid per-setting expectation bias bound")
    return gb


def optimize_coefficient_split(groups,targets,counts,*,calibration=None,
                               enabled=True,ridge=1e-3,max_variables=16384,
                               bias_weight=0.,gate_bias=None,
                               solver="auto",cg_tol=CG_TOLERANCE,
                               cg_max_iterations=CG_MAX_ITERATIONS,
                               cg_backend="auto"):
    """Globally minimize a ridge-stabilized quadratic proxy at fixed counts.

    Solve the equality-constrained quadratic problem in the word-indexed
    dual, rather than materializing a matrix over every alternate reader.
    Every target coefficient is conserved, including signed cancellations.
    The objective contains the
    full within-setting covariance / shots AND cross-setting shared
    calibration delta covariance. It is fitted on prior data only.
    When ``solver="auto"`` (default), variance-only problems up to
    ``MAX_SPLIT_WORDS`` use the dense word-dual solve, and larger problems
    dispatch to the exact degree-1-reduced sparse/matrix-free Jacobi-PCG
    solver. Set ``solver="iterative"`` to force the scalable solver or
    ``solver="dense"`` to require the dense dual. Pass ``max_variables=None``
    to disable the alternate-reader cap.
    With positive bias_weight, also penalize the square of each target's
    declared worst-case gate envelope, sum_g epsilon_g*||x_g||_1.
    The robust solver returns a feasible incumbent no worse in this risk
    than either fixed-count baseline. Its certificate is in bias_risk.dual_gap.
    Only variance_only_diagnostics describes the intermediate covariance solve.
    """
    validate_split_controls(ridge,cg_tol,cg_max_iterations)
    if solver not in ("auto","dense","iterative"):
        raise ValueError(f"unknown split solver: {solver!r}")
    if max_variables is not None:
        max_variables=nonnegative_integer(max_variables,"max_variables")
    groups=tuple(groups); targets=_frozen_targets(targets)
    gb=_bias_parameters(bias_weight,gate_bias,(g.setting for g in groups),enabled)
    counts=tuple(nonnegative_integer(n,"count") for n in counts)
    if len(groups)!=len(counts) or any(n<1 for n in counts):
        raise ValueError("each selected setting must have positive counts")
    indices,codes,assigned=_active(groups,targets)
    rows=[np.zeros((len(w),len(targets))) for w in codes]
    for w,(k,j) in assigned.items():
        rows[k][j,:]=[f.coefficients.get(w,0.) for f in targets]
    variables=[(k,j,*assigned[w]) for k,words in enumerate(codes)
               for j,w in enumerate(words) if (k,j)!=assigned[w]] if enabled else []
    if max_variables is not None and len(variables)>max_variables:
        raise ValueError("overlap split exceeds declared variable cap")
    Q=[]; J=[]
    pvar=np.zeros(2*groups[0].setting.n) if groups else np.zeros(0)
    if calibration is not None:
        pvar=calibration.parameter_variance
    for g,ii,n in zip(groups,indices,counts,strict=True):
        cov=g.covariance[np.ix_(ii,ii)]
        # Ridge in score units, scaled by the planned count.
        diagonal=np.maximum(1.,g.ranges[list(ii)]**2/4)
        Q.append((cov+ridge*np.diag(diagonal))/n)
        J.append(g.jacobian[list(ii),:])
    def proxy(xs):
        local=sum(float(np.sum(x*(q@x))) for x,q in zip(xs,Q,strict=True))
        shared=sum((j.T@x for j,x in zip(J,xs,strict=True)),np.zeros((len(pvar),len(targets))))
        return local+float(np.sum(pvar[:,None]*shared**2))
    baseline=proxy(rows)
    assigned_rows=[x.copy() for x in rows] if bias_weight else None
    L=len(variables)
    diag: SplitDiagnostics | None = None
    if L:
        words=tuple(sorted(assigned)); W=len(words)
        if bias_weight and W>MAX_SPLIT_WORDS:
            raise ValueError(f"bias-aware word-dual split exceeds {MAX_SPLIT_WORDS} active words")
        use_iterative=(solver=="iterative") or (solver=="auto" and W>MAX_SPLIT_WORDS)
        position={w:i for i,w in enumerate(words)}
        idx=[[position[w] for w in ws] for ws in codes]
        rhs=np.array([[f.coefficients.get(w,0.) for f in targets] for w in words])
        if use_iterative:
            rows,diag=solve_scalable_covariance_split(
                Q,J,pvar,idx,rhs,[assigned[w] for w in words],
                ridge=float(ridge),tol=cg_tol,max_iterations=cg_max_iterations,
                backend=cg_backend,require_convergence=True)
        else:
            if W>MAX_SPLIT_WORDS:
                raise ValueError(f"dense word-dual split exceeds {MAX_SPLIT_WORDS} active words")
            # P = blockdiag(Q_g) + U U^T, U_g = J_g sqrt(C_cal).
            # Woodbury reduction constructs A P^-1 A^T in word coordinates,
            # where A sums duplicate readers. This is the exact convex optimum
            # of the regularized proxy, not an iterative splitting approximation.
            M=np.zeros((W,W)); T=np.zeros((W,len(pvar))); K=np.eye(len(pvar))
            inverse=[]; cross=[]
            root=np.sqrt(pvar)
            for q,j,ii in zip(Q,J,idx,strict=True):
                qi=np.linalg.solve(q,np.eye(len(ii)))
                u=j*root
                qu=qi@u
                inverse.append(qi); cross.append(qu)
                M[np.ix_(ii,ii)]+=qi
                T[ii,:]+=qu
                K+=u.T@qu
            M-=T@np.linalg.solve(K,T.T)
            lam=np.linalg.solve((M+M.T)/2,rhs)
            z=np.linalg.solve(K,T.T@lam)
            rows=[qi@lam[ii,:]-qu@z for qi,qu,ii in zip(inverse,cross,idx,strict=True)]
            # Evaluate the dual before repairing the raw Lagrangian minimizer.
            # Enforce the equality constraints to floating-point precision.
            totals=np.zeros_like(rhs)
            for x,ii in zip(rows,idx,strict=True):
                totals[ii,:]+=x
            dense_lower=proxy(rows)+2.*float(np.sum(lam*(rhs-totals)))
            max_before=float(np.max(np.abs(rhs-totals))) if W else 0.
            for w,(k,j) in assigned.items():
                rows[k][j,:]+=rhs[position[w],:]-totals[position[w],:]
            totals_after=np.zeros_like(rhs)
            for x,ii in zip(rows,idx,strict=True):
                totals_after[ii,:]+=x
            max_after=float(np.max(np.abs(rhs-totals_after))) if W else 0.
            deg=np.zeros(W,dtype=int)
            for ii in idx:
                deg[ii]+=1
            dense_lower,abs_gap,rel_gap=duality_gaps(proxy(rows),dense_lower)
            diag=SplitDiagnostics(
                solver="dense",backend="dense_dual",active_words=W,
                overlapping_words=int(np.sum(deg>1)),alternate_readers=L,
                ridge=float(ridge),iterations=(0,)*len(targets),converged=True,
                relative_residual=tuple(map(float,np.linalg.norm(rhs-totals,axis=0)/
                    np.maximum(np.linalg.norm(rhs,axis=0),np.finfo(float).tiny))),
                max_conservation_error_before_repair=max_before,
                max_conservation_error=max_after,
                dual_lower_bound=dense_lower,relative_duality_gap=rel_gap,absolute_duality_gap=abs_gap)
    optimum=proxy(rows)
    if not math.isfinite(optimum) or optimum>baseline+1e-9*max(1.,baseline):
        raise ArithmeticError("split covariance proxy did not decrease")
    risk=None
    if assigned_rows is not None and gb is not None:
        if groups and any(len(x) for x in rows):
            words=tuple(sorted(assigned)); position={w:i for i,w in enumerate(words)}
            idx=[np.array([position[w] for w in ws],dtype=int) for ws in codes]
            rhs=np.array([[f.coefficients.get(w,0.) for f in targets] for w in words])
            rows,*metrics,steps=robust_split(Q,J,pvar,idx,rhs,[assigned[w] for w in words],
                                             assigned_rows,rows,gb,float(bias_weight))
            risk=BiasSplitRisk(float(bias_weight),*(tuple(map(float,x)) for x in metrics),steps)
            optimum=proxy(rows)
            if not math.isfinite(optimum) or not all(np.all(np.isfinite(x)) for x in metrics):
                raise ArithmeticError("nonfinite robust split risk")
        else:
            zeros=(0.,)*len(targets)
            risk=BiasSplitRisk(float(bias_weight),zeros,zeros,zeros,zeros,zeros,zeros,zeros,0)
    result=CoefficientSplit(codes,tuple(immutable_array(x,float) for x in rows),optimum,baseline,L,risk,
                            diagnostics=diag if risk is None else None,
                            variance_only_diagnostics=diag if risk is not None else None)
    if bias_weight or (diag is not None and diag.solver=="iterative"):
        _check_split(groups,targets,result)
    return result


def split_capacity(settings,targets):
    """Upper bounds on the split size for any targets within `targets`' words.

    Returns (active words, alternate readers) as `optimize_coefficient_split`
    would count them on a pilot that reads every overlap. Any functional
    whose words are a subset of these targets' words is no larger, so a
    workflow can check the caps before it draws shots.
    """
    needed=set().union(*(set(f.coefficients) for f in targets))
    readers=sum(len(needed.intersection(s.readouts)) for s in settings)
    return len(needed),readers-len(needed)


def _check_split(groups,targets,split):
    if len(groups)!=len(split.codes) or len(groups)!=len(split.weights):
        raise ValueError("split group count mismatch")
    totals: dict[int,np.ndarray]={}
    needed=set().union(*(set(f.coefficients) for f in targets))
    for g,words,x in zip(groups,split.codes,split.weights,strict=True):
        if (len(set(words))!=len(words) or not set(words)<=set(g.codes)&needed
                or x.shape!=(len(words),len(targets)) or not np.all(np.isfinite(x))):
            raise ValueError("invalid split row")
        for w,row in zip(words,x,strict=True):
            totals[w]=totals.get(w,np.zeros(len(targets)))+row
    if set(totals)!=needed:
        raise ValueError("split omits target words")
    for w,row in totals.items():
        if not np.allclose(row,[f.coefficients.get(w,0.) for f in targets],rtol=1e-9,atol=1e-10):
            raise ValueError("split does not conserve target coefficients")


def _split_arrays(groups,split):
    for g,words,x in zip(groups,split.codes,split.weights,strict=True):
        pos={w:i for i,w in enumerate(g.codes)}
        ii=[pos[w] for w in words]
        yield g,ii,x


@dataclass(frozen=True,eq=False)
class ReadoutPlan:
    reference_identity: str
    n: int
    calibration: ReadoutCalibration | None
    targets: tuple[WordFunctional,...]
    settings: tuple
    counts: tuple[int,...]
    split: CoefficientSplit
    prior_seeds: tuple[int,...]
    prior_observations: tuple[str,...]
    prior_shots: int  # excludes calibration; calibration is charged separately
    delta: float
    gate_bias: tuple[float,...] | None
    allocation: str
    circuit_identity: str
    confidence_mode: str = "fixed"
    confidence_bound: str = "hoeffding"

    @property
    def identity(self):
        parts=["readout_plan.v1",self.reference_identity,
                        self.calibration.identity if self.calibration else None,
                        functional_identity(self.targets),self.circuit_identity,self.counts,
                        self.split.identity,self.prior_seeds,self.prior_observations,self.prior_shots,
                        self.delta,self.gate_bias,self.allocation,self.confidence_mode]
        if self.confidence_bound!="hoeffding":
            parts.append(self.confidence_bound)
        return _digest(parts)

    @property
    def calibration_shots(self):
        return self.calibration.shots if self.calibration else 0


def plan_readout_measurement(pilot,targets,budget,*,split=False,allocation="protected",
                             minimum=2,range_fraction=.25,iterations=2,delta=.05,
                             gate_bias=None,extra_prior=(),max_variables=16384,
                             target_weights=None,confidence_mode="fixed",confidence_bound="hoeffding",
                             bias_weight=0.,ridge=1e-3,solver="auto",cg_tol=CG_TOLERANCE,
                             cg_max_iterations=CG_MAX_ITERATIONS,cg_backend="auto"):
    """Freeze a calibrated, readout-aware linear design on independent pilot data.

    Alternating fixed-count convex splitting and variance/range-protected
    Neyman counts is a heuristic joint optimizer; fixed-count splitting
    minimizes the declared ridge-stabilized covariance proxy. Every setting
    retains a minimum; no future histogram enters the design.
    """
    targets=_frozen_targets(targets)
    budget=nonnegative_integer(budget,"budget")
    minimum=nonnegative_integer(minimum,"minimum")
    iterations=nonnegative_integer(iterations,"iterations")
    if minimum<2 or iterations<1 or not 0<=range_fraction<=1 or not 0<delta<1:
        raise ValueError("invalid allocation/confidence parameters")
    if allocation not in ("range","protected","uniform"):
        raise ValueError("unknown readout allocation")
    if confidence_mode not in ("fixed","anytime"):
        raise ValueError("unknown confidence mode")
    if confidence_bound not in ("hoeffding","bernstein"):
        raise ValueError("unknown confidence bound")
    if pilot.calibration and delta<=pilot.calibration.delta:
        raise ValueError("confidence budget must exceed calibration budget")
    needed=set().union(*(set(f.coefficients) for f in targets))
    groups=tuple(g for g in pilot.groups if needed.intersection(
        g.codes if split else g.setting.assigned_word_codes))
    settings=tuple(g.setting for g in groups)
    gb=_bias_parameters(bias_weight,gate_bias,settings,split)
    if not settings and budget:
        raise ValueError("deterministic targets need zero shots")
    counts=uniform_setting_plan(settings,budget,minimum=minimum)
    scales=np.ones(len(targets)) if target_weights is None else np.asarray(target_weights,float)
    if scales.shape!=(len(targets),) or np.any(scales<=0) or not np.all(np.isfinite(scales)):
        raise ValueError("target weights must be positive finite")
    def fit(ns):
        return optimize_coefficient_split(groups,targets,ns,calibration=pilot.calibration,
                        enabled=split,ridge=ridge,max_variables=max_variables,
                        bias_weight=bias_weight,gate_bias=gate_bias if bias_weight else None,
                        solver=solver,cg_tol=cg_tol,cg_max_iterations=cg_max_iterations,
                        cg_backend=cg_backend)
    best_risk=math.inf
    best_design=None
    def consider(ns,coeff):
        nonlocal best_risk,best_design
        if coeff.bias_risk is not None and gb is not None and any(gb):
            risk=float(np.dot(scales**2,coeff.bias_risk.optimized_risk))
            if risk<best_risk:
                best_risk=risk
                best_design=(ns,coeff)
    for _ in range(iterations):
        coeff=fit(counts)
        consider(counts,coeff)
        if not settings or allocation=="uniform":
            break
        variance=[]; ranges=[]
        for g,ii,x in _split_arrays(groups,coeff):
            row=x*scales
            var=np.sum(row*(g.covariance[np.ix_(ii,ii)]@row))
            width=g.ranges[ii]@np.abs(row)
            variance.append(math.sqrt(max(0.,float(var))))
            ranges.append(float(np.linalg.norm(width)))
        baseline=uniform_setting_plan(settings,budget,minimum=minimum)
        if allocation=="range":
            counts=_proportional_plan(ranges,budget,minimum,baseline)
        else:
            extra=budget-minimum*len(settings); protected=int(extra*range_fraction)
            a=_proportional_plan(variance,extra-protected,0,uniform_setting_plan(settings,extra-protected,minimum=0))
            b=_proportional_plan(ranges,protected,0,uniform_setting_plan(settings,protected,minimum=0))
            counts=tuple(minimum+x+y for x,y in zip(a,b,strict=True))
    coeff=fit(counts)
    consider(counts,coeff)
    if best_design is not None:
        counts,coeff=best_design
    seeds=[pilot.seed]; ids=[pilot.observation_identity]; prior=pilot.shots
    for other in extra_prior:
        if (other.reference_identity!=pilot.reference_identity or other.n!=pilot.n
                or other.calibration!=pilot.calibration or other.seed in seeds
                or other.observation_identity in ids):
            raise ValueError("invalid or reused prior observation")
        seeds.append(other.seed); ids.append(other.observation_identity); prior+=other.shots
    if pilot.calibration and pilot.calibration.seed in seeds:
        raise ValueError("calibration stream reused")
    return ReadoutPlan(pilot.reference_identity,pilot.n,pilot.calibration,targets,settings,counts,coeff,
                       tuple(seeds),tuple(ids),prior,float(delta),gb,allocation,settings_identity(settings),
                       confidence_mode,confidence_bound)


def recount_readout_plan(plan,counts):
    """Advance an anytime plan's cumulative counts without refitting any split.

    The caller must maintain one IID stream per setting and submit cumulative
    histograms from those streams; allocation may be predictable from past
    outcomes. The bound does not justify learning new coefficients on those
    same streams. Fixed-endpoint plans cannot use this operation.
    """
    counts=tuple(nonnegative_integer(x,"cumulative count") for x in counts)
    if (plan.confidence_mode!="anytime" or len(counts)!=len(plan.counts)
            or any(a<b for a,b in zip(counts,plan.counts,strict=True))):
        raise ValueError("require nondecreasing counts on an anytime plan")
    return replace(plan,counts=counts)


@dataclass(frozen=True,eq=False)
class ReadoutEvaluation:
    means: np.ndarray
    shot_covariance: np.ndarray
    calibration_covariance: np.ndarray
    covariance: np.ndarray
    intervals: np.ndarray
    shot_radii: np.ndarray
    calibration_radii: np.ndarray
    gate_radii: np.ndarray
    scope: str
    plan_identity: str
    observation_identity: str
    seed: int
    shots: int
    prior_shots: int
    calibration_shots: int
    confidence_mode: str = "fixed"
    confidence_bound: str = "hoeffding"

    @property
    def total_shots(self):
        return self.shots+self.prior_shots+self.calibration_shots


def _evaluate(groups,targets,split,calibration,delta,gate_bias,confidence_mode="fixed",
              confidence_bound="hoeffding"):
    _check_split(groups,targets,split)
    k=len(targets)
    means=np.array([f.constant for f in targets],float)
    cov=np.zeros((k,k)); jac=np.zeros((2*calibration.n if calibration else 0,k))
    squares=np.zeros(k); bias=np.zeros(k); gate=np.zeros(k); sequential=np.zeros(k); eb=np.zeros(k)
    remaining=delta-(calibration.delta if calibration else 0.)
    if not 0<remaining<1:
        raise ValueError("invalid remaining confidence budget")
    # Spend half on the original Hoeffding construction and half on
    # groupwise empirical Bernstein when requested. A minimum is valid
    # only after this union-bound split.
    hdelta=remaining/2 if confidence_bound=="bernstein" else remaining
    for g,ii,x in _split_arrays(groups,split):
        means+=g.means[ii]@x
        group_cov=x.T@g.covariance[np.ix_(ii,ii)]@x
        cov+=group_cov/g.shots
        if calibration is not None:
            jac+=g.jacobian[ii,:].T@x
        ranges=g.ranges[ii]@np.abs(x)
        squares+=ranges**2/g.shots
        if confidence_mode=="anytime":
            t=g.shots
            log=math.log(2*k*len(groups)/hdelta)+math.log(t)+math.log(t+1)
            sequential+=ranges*math.sqrt(.5*log/t)
        if confidence_bound=="bernstein":
            t=g.shots
            if t<2:
                raise ValueError("empirical Bernstein requires at least two shots")
            # Maurer-Pontil sample variance bound, two tails and k*G
            # simultaneous terms. The entire signed corrected score is one
            # bounded random variable; within-group covariance is exact.
            log=math.log(8*k*len(groups)/remaining)
            if confidence_mode=="anytime":
                log+=math.log(t)+math.log(t+1)
            eb+=np.sqrt(2*np.maximum(0.,np.diag(group_cov))*log/t)+7*ranges*log/(3*(t-1))
        bias+=g.calibration_bias[ii]@np.abs(x)
    if gate_bias is not None:
        for bound,x in zip(gate_bias,split.weights,strict=True):
            gate+=bound*np.sum(np.abs(x),axis=0)
    cal_cov=jac.T@(calibration.parameter_variance[:,None]*jac) if calibration else np.zeros((k,k))
    radius=sequential if confidence_mode=="anytime" else np.sqrt(.5*math.log(2*k/hdelta)*squares)
    if confidence_bound=="bernstein":
        radius=np.minimum(radius,eb)
    total=radius+bias+gate
    return tuple(immutable_array(x,float) for x in (means,cov,cal_cov,cov+cal_cov,
                      np.column_stack((means-total,means+total)),radius,bias,gate))


def assigned_readout_estimates(moments,targets,*,delta=.05,gate_bias=None,
                               confidence_bound="hoeffding"):
    """Reconstruct an assigned complete bank for a *pilot diagnostic*.

    The target functionals must be fixed to interpret the intervals; using
    the same measurements to choose a Ritz vector does not certify that
    vector's quotient. The separate frozen endpoint is the inference path.
    """
    targets=_frozen_targets(targets)
    counts=tuple(g.shots for g in moments.groups)
    split=optimize_coefficient_split(moments.groups,targets,counts,calibration=moments.calibration,enabled=False)
    gb=None if gate_bias is None else tuple(float(gate_bias[g.setting.key]) for g in moments.groups)
    if gb is not None and any(not math.isfinite(x) or not 0<=x<=2 for x in gb):
        raise ValueError("invalid per-setting expectation bias bound")
    if confidence_bound not in ("hoeffding","bernstein"):
        raise ValueError("unknown confidence bound")
    values=_evaluate(moments.groups,targets,split,moments.calibration,delta,gb,
                     confidence_bound=confidence_bound)
    scope="ideal_word_targets_given_declared_gate_bounds" if gb is not None else (
           "pre_readout_setting_targets" if moments.calibration else "observed_setting_targets")
    return ReadoutEvaluation(*values,scope,split.identity,moments.observation_identity,moments.seed,
                             moments.shots,0,moments.calibration.shots if moments.calibration else 0,
                             "fixed",confidence_bound)


def evaluate_readout_plan(plan,observations):
    """Independent fixed-endpoint evaluation, with calibration uncertainty.

    The interval is simultaneous over the frozen target family. Its coverage
    is over calibration AND evaluation draws, not conditional on the fitted
    calibration succeeding. A declared per-setting bias envelope can
    extend it to ideal Pauli expectations; without one there is no gate-noise
    correction or ideal-root certificate. No clipping of signed scores.
    """
    if not isinstance(observations,SampledObservations):
        raise TypeError("expected sampled observations")
    if (len(plan.counts)!=len(plan.settings) or any(type(n) is not int or n<2 for n in plan.counts)
            or plan.confidence_mode not in ("fixed","anytime")
            or plan.confidence_bound not in ("hoeffding","bernstein")):
        raise ValueError("invalid frozen readout plan counts/confidence mode")
    if (observations.reference_identity!=plan.reference_identity or observations.batch.n!=plan.n
            or observations.settings_identity!=plan.circuit_identity
            or settings_identity(plan.settings)!=plan.circuit_identity or observations.counts!=plan.counts):
        raise ValueError("observations do not match frozen readout plan")
    if observations.seed in plan.prior_seeds or observations.identity in plan.prior_observations:
        raise ValueError("evaluation requires fresh independent observations")
    moments=readout_moments(plan.settings,observations,plan.calibration,
                     codes_by_setting={s.key:w for s,w in zip(plan.settings,plan.split.codes,strict=True)})
    values=_evaluate(moments.groups,plan.targets,plan.split,plan.calibration,plan.delta,plan.gate_bias,
                     plan.confidence_mode,plan.confidence_bound)
    scope="ideal_word_targets_given_declared_gate_bounds" if plan.gate_bias is not None else (
          "pre_readout_setting_targets" if plan.calibration else "observed_setting_targets")
    return ReadoutEvaluation(*values,scope,plan.identity,observations.identity,observations.seed,
                             moments.shots,plan.prior_shots,plan.calibration_shots,plan.confidence_mode,
                             plan.confidence_bound)


def depolarizing_gate_bias(settings,p1,p2,*,routing_multiplier=1.):
    """Declared union/no-error bound for native gate Pauli error probabilities.

    Calibration only addresses final assignment. Under independent Pauli
    gate errors, any setting has expectation bias <= 2*(1-P(no error)).
    This envelope is conservative; it is not a gate mitigation method.
    """
    if not 0<=p1<=.75 or not 0<=p2<=15/16 or not math.isfinite(routing_multiplier) or routing_multiplier<1:
        raise ValueError("invalid declared gate noise")
    effective=(15/16)*(1-(1-16*p2/15)**routing_multiplier)
    out={}
    for s in settings:
        local=sum(len(q)==1 for _,q in s.clifford.gates)
        two=sum(len(q)==2 for _,q in s.clifford.gates)
        out[s.key]=2*(1-(1-p1)**local*(1-effective)**two)
    return out


__all__=["ReadoutCalibration","ReadoutMoments","ReadoutPrior","CoefficientSplit","BiasSplitRisk","SplitDiagnostics",
         "ReadoutPlan","ReadoutEvaluation",
         "readout_moments","optimize_coefficient_split","plan_readout_measurement",
         "assigned_readout_estimates","evaluate_readout_plan","depolarizing_gate_bias","recount_readout_plan",
         "diagnose_product_calibration","split_capacity","MAX_SPLIT_WORDS"]
