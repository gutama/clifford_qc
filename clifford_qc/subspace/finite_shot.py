"""Opt-in measured pencil policies and an anytime full-span perturbation bound.

Nonlinear policies are resampled as a whole. The fixed-vector Ritz functional
is used only as an allocation proxy, never as a delta-method uncertainty for
repair, rotation, or constrained optimization. No exact state is accessed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real

import numpy as np

from ..backends.protocol import GroupSample, MeasurementBatch
from ..measurement.cache import GroupedWordCache
from ..measurement.confidence import simultaneous_z_radius
from ..measurement.functionals import ritz_functional
from ..reference_states import operator_identity
from .acquisition import AcquisitionError, neyman_group_plan, uniform_group_plan
from .joint_span import JointRiskPolicy
from .linalg import DEFAULT_MAX_CONDITION, DEFAULT_NORM_FLOOR, DEFAULT_TAU_S, SubspaceResult
from .pencil import hermitian_parameter_layout, rotation_parameters
from .rank_stopping import rank_margin
from .symmetry_shifts import ControlVariateEstimate, corrected_ritz_functional, sector_shift_family
from .uncertainty import HEURISTIC, Interval


def _real(value, name, *, positive=False):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or (positive and value <= 0)):
        raise ValueError(f"{name} must be a {'positive ' if positive else ''}finite real")
    return float(value)


@dataclass(frozen=True)
class SectorAssumption:
    """Explicit preparation-sector assumption, NOT a measured certification.

    The operator commutators are checked without the reference state. The
    caller asserts that every preparation has the stated N and optional Sz.
    Device leakage or biased readouts can invalidate the zero-mean identity.
    """

    n_electrons: int
    sz: float | None = None
    spin_ordering: str = "interleaved"
    one_body: bool = True

    def __post_init__(self):
        if (isinstance(self.n_electrons, bool) or not isinstance(self.n_electrons, Integral)
                or self.n_electrons < 0):
            raise ValueError("n_electrons must be a nonnegative integer")
        if self.sz is not None:
            _real(self.sz, "sz")
        if self.spin_ordering not in {"interleaved", "blocked"} or type(self.one_body) is not bool:
            raise ValueError("invalid sector ordering or one_body policy")


@dataclass(frozen=True)
class FiniteShotPolicy:
    """Predeclared estimator and optional full-span confidence-sequence guard.

    A non-None confidence_delta requests a simultaneous bound valid under
    stationary IID bounded measurements, including adaptive numbers of shots.
    A confidence_half_width also requires the full interval to lie within
    that distance of the reported estimate before stopping.
    """

    method: str = "raw"
    angle: float | None = None
    energy_shift: float = 0.0
    energy_scale: float = 1.0
    ratio_error_budget: float | None = None
    ratio_max_denominator_cv: float = 0.1
    sector: SectorAssumption | None = None
    confidence_delta: float | None = None
    confidence_half_width: float | None = None
    joint_risk: JointRiskPolicy | None = None
    confidence_centered: bool = False

    def __post_init__(self):
        if self.method not in {"raw", "repair", "rotation", "repair_rotation", "ratio", "joint"}:
            raise ValueError("unknown finite-shot estimator")
        if self.method == "joint":
            if not isinstance(self.joint_risk, JointRiskPolicy):
                raise ValueError("joint estimator requires a JointRiskPolicy")
        elif self.joint_risk is not None:
            raise ValueError("joint_risk requires the joint estimator")
        if type(self.confidence_centered) is not bool:
            raise ValueError("confidence_centered must be bool")
        if self.confidence_centered and self.confidence_delta is None:
            raise ValueError("centered confidence requires confidence_delta")
        rotated = self.method in {"rotation", "repair_rotation"}
        if rotated:
            rotation_parameters(angle=self.angle, energy_shift=self.energy_shift,
                                energy_scale=self.energy_scale)
        elif self.angle is not None or self.energy_shift != 0 or self.energy_scale != 1:
            raise ValueError("angle/shift/scale require a rotation estimator")
        if self.method == "ratio":
            _real(self.ratio_error_budget, "ratio_error_budget", positive=True)
            _real(self.ratio_max_denominator_cv, "ratio_max_denominator_cv", positive=True)
        elif self.ratio_error_budget is not None or self.ratio_max_denominator_cv != 0.1:
            raise ValueError("ratio controls require the ratio estimator")
        if self.sector is not None:
            if not isinstance(self.sector, SectorAssumption):
                raise TypeError("sector must be a SectorAssumption")
            # The correction is fitted to the raw Ritz linearization
            # c^H(H - E S)c, which is not the fluctuation of a repaired,
            # rotated or ratio energy; bootstrap_ritz_samples refuses control
            # variates on a non-ordinary solve for the same reason.
            if self.method != "raw":
                raise ValueError("sector control variates require the raw estimator")
        if self.confidence_delta is not None:
            if not 0 < _real(self.confidence_delta, "confidence_delta") < 1:
                raise ValueError("confidence_delta must lie in (0,1)")
        if self.confidence_half_width is not None:
            _real(self.confidence_half_width, "confidence_half_width", positive=True)
            if self.confidence_delta is None:
                raise ValueError("a confidence width guard requires confidence_delta")

    def as_dict(self):
        values = asdict(self)
        # Preserve the established receipts for unchanged policies.
        if self.joint_risk is None:
            values.pop("joint_risk")
        if not self.confidence_centered:
            values.pop("confidence_centered")
        return values

    def solver_options(self, options):
        result = dict(options)
        if self.method in {"repair", "repair_rotation"}:
            result["overlap_repair"] = "nearest_correlation"
        if self.method in {"rotation", "repair_rotation"}:
            result.update(pencil_angle=self.angle, energy_shift=self.energy_shift,
                          energy_scale=self.energy_scale)
        if self.method == "ratio":
            for key, default in (("tau_s", DEFAULT_TAU_S), ("rel_tau", 0.0),
                                 ("max_condition", DEFAULT_MAX_CONDITION)):
                if result.get(key, default) != default:
                    raise ValueError("ratio uses no nondefault overlap thresholds")
            result.update(ratio_error_budget=self.ratio_error_budget,
                          ratio_max_denominator_cv=self.ratio_max_denominator_cv)
        return result


def sector_terms(bank, assumption):
    """Check all algebraic conditions; bind the *assumed* sector to the input."""
    if assumption is None:
        return None, None
    n = bank.n
    if n % 2 or assumption.n_electrons > n:
        raise ValueError("sector assumption requires a valid spin-orbital register")
    ordering = bank.reference.metadata.spin_ordering
    if ordering not in ("qubits", assumption.spin_ordering):
        raise ValueError("sector assumption and reference spin ordering disagree")
    if assumption.sz is not None:
        up = assumption.n_electrons / 2 + assumption.sz
        down = assumption.n_electrons / 2 - assumption.sz
        if not (up.is_integer() and down.is_integer() and 0 <= up <= n//2
                and 0 <= down <= n//2):
            raise ValueError("inconsistent particle number and Sz sector")
    family = tuple(sector_shift_family(n//2, assumption.n_electrons,
                   one_body=assumption.one_body, sz=assumption.sz,
                   spin_ordering=assumption.spin_ordering))
    residual = 0.0
    generators = [bank.generator(i).mv for i in range(len(bank))]
    for term in family:
        d, o = term.sector, term.multiplier
        for a in [o, bank.hamiltonian, *generators]:
            residual = max(residual, max((abs(v) for v in (d*a-a*d).terms.values()),
                                         default=0.0))
        if not (d.is_hermitian() and o.is_hermitian()):
            raise ValueError("sector shifts must be Hermitian")
    if residual > 1e-9:
        raise ValueError("declared sector is not preserved by the bank operators")
    return family, {"status": "conditional_on_preparation_sector", "assumption": asdict(assumption),
                    "reference_identity": bank.reference.metadata.identity,
                    "commutator_residual": residual,
                    "terms": [{"label": t.label, "operator_identity": operator_identity(t.operator)}
                              for t in family]}


def anytime_pencil_interval(session, cache: GroupedWordCache, *, root=0, delta=0.05,
                            centered=False):
    """Conditional time-uniform interval for a root of the full exact pencil.

    For each assigned Pauli word, use a Hoeffding radius at its own cumulative
    count t and spend delta/(W*t*(t+1)). A union bound over all words and all
    positive counts covers arbitrary predictable adaptive allocation/stopping.
    Propagate the simultaneous coordinate radii through the Hermitian entries
    and Frobenius norm, then apply the min-max principle to the full pencil.
    Abstain if its positive-definite overlap cannot be separated from zero.
    Applies to stationary IID ideal (or unbiased bounded) shot readouts; not
    device bias, subspace truncation error, or formal floating-point intervals.
    """
    if not 0 < _real(delta, "delta") < 1 or cache.pooling != "assigned":
        raise ValueError("anytime bound requires delta in (0,1) and assigned pooling")
    if type(centered) is not bool:
        raise ValueError("centered must be bool")
    m = len(session.indices)
    if isinstance(root, bool) or not isinstance(root, Integral) or not 0 <= int(root) < m:
        raise ValueError("root outside the full span")
    root = int(root)
    words = [w.code for w in session.words]
    radii = {}
    for code in words:
        t = cache.shots(code)
        if t < 1:
            raise ValueError("anytime bound needs every assigned word measured")
        radii[code] = min(2.0, math.sqrt(2/t*(math.log(2*len(words)/delta)
                                           + math.log(t)+math.log(t+1))))
    layout = hermitian_parameter_layout(m)
    functions = session.entry_functionals()
    S, H = session.matrices(cache)
    norms = np.sqrt(np.maximum(S.diagonal().real, 0))
    result = {"status": "overlap_unresolved", "delta": float(delta), "root": int(root),
              "scope": "full declared subspace; conditional IID unbiased bounded assigned readouts",
              "interval": None}
    if np.any(norms <= DEFAULT_NORM_FLOOR):
        return result
    # Congruence by any measured diagonal is valid on the simultaneous event.
    S, H = (a / norms[:, None] / norms[None, :] for a in (S, H))
    errors = []
    for offset in (0, len(layout)):
        squared = 0.0
        for (i, j, _), functional in zip(layout, functions[offset:offset+len(layout)]):
            radius = sum(abs(c)*radii[w] for w, c in functional.coefficients.items())
            squared += (1 if i == j else 2)*(radius/norms[i]/norms[j])**2
        errors.append(math.sqrt(squared))
    es, eh = errors
    values, vectors = np.linalg.eigh(S)
    # Guard ordinary numerical roundoff (not interval arithmetic).
    guard = 64*np.finfo(float).eps*m*max(1., float(np.linalg.norm(S, 'fro')))
    lower = float(values[0])-es-guard
    result.update(overlap_error_bound=es, hamiltonian_error_bound=eh,
                  overlap_lower_bound=lower)
    if lower <= 0:
        return result
    frame = vectors/np.sqrt(values)
    pencil = frame.conj().T@H@frame
    roots = np.linalg.eigvalsh((pencil+pencil.conj().T)/2)
    radius = (eh + float(np.max(np.abs(roots)))*es)/lower
    if centered:
        # The same simultaneous word event covers any measured-data shift.
        # Form H - a*S *before* taking absolute coefficient magnitudes, so
        # correlated operator contributions cancel. Minimize over the legacy
        # zero shift and the measured spectral midpoint, without new spending.
        shift = float(roots[0]/2 + roots[-1]/2)
        squared = 0.
        for (i,j,_), s, h in zip(layout, functions[:len(layout)], functions[len(layout):],
                                strict=True):
            coefficients = h.coefficients.keys() | s.coefficients.keys()
            entry = sum(abs(h.coefficients.get(w,0.)-shift*s.coefficients.get(w,0.))*radii[w]
                        for w in coefficients)
            squared += (1 if i == j else 2)*(entry/norms[i]/norms[j])**2
        shifted_eh = math.sqrt(squared)
        centered_radius = (shifted_eh+float(np.max(np.abs(roots-shift)))*es)/lower
        chosen = math.isfinite(centered_radius) and centered_radius < radius
        result.update(energy_shift=shift if chosen else 0.,
                      shifted_hamiltonian_error_bound=shifted_eh if chosen else eh,
                      unshifted_radius=float(radius))
        if chosen:
            radius = centered_radius
    radius += 64*np.finfo(float).eps*m*max(1., float(np.max(np.abs(roots))))/lower
    center = float(roots[root])
    result.update(status="bounded", interval={"estimate": center, "lower": center-radius,
                  "upper": center+radius, "delta": float(delta),
                  "evidence": "conditional_time_uniform_hoeffding"})
    return result


def _resample(cache, rng):
    groups = []
    for group in cache.group_states():
        keys = list(group["hist"])
        counts = np.asarray([group["hist"][k] for k in keys], dtype=float)
        drawn = rng.multinomial(group["shots"], counts/counts.sum())
        groups.append(GroupSample(support=group["support"], basis=group["basis"],
                      hist={k: int(c) for k, c in zip(keys, drawn) if c},
                      shots=group["shots"], word_codes=group["word_codes"],
                      setting_key=group.get("setting_key"), readouts=group.get("readouts", {})))
    replica = GroupedWordCache(cache.n, pooling=cache.pooling)
    replica.add_batch(MeasurementBatch(n=cache.n, shots={}, plus_counts={},
                      circuits=len(groups), groups=tuple(groups), state_key=cache.state_key))
    return replica


@dataclass(frozen=True)
class FiniteShotAcquisition:
    result: SubspaceResult
    cache: GroupedWordCache
    interval: Interval | None
    naive_interval: Interval | None
    bootstrap_interval: Interval | None
    looks: tuple[dict, ...]
    stopped: str
    allocation: str
    schedule: dict
    confidence_sequence: dict | None
    control_variate: ControlVariateEstimate | None = None

    @property
    def shots(self):
        return self.looks[-1]["shots"]

    @property
    def std_error(self):
        return self.looks[-1]["std_error"]

    @property
    def energy(self):
        return self.looks[-1]["energy"]


def acquire_finite_shot(shared, reference, config, options, delta):
    """Bootstrap-gated acquisition on compiled histograms; explicit opt-in."""
    policy = config.estimation
    if not isinstance(policy, FiniteShotPolicy):
        raise TypeError("estimation must be a FiniteShotPolicy")
    from .acquisition import _positive_int
    from .rank_stopping import RankStopPolicy

    pilot = _positive_int(config.pilot_shots_per_group, "pilot_shots_per_group")
    budgets = tuple(_positive_int(b, "round budget") for b in config.round_budgets)
    replicas = _positive_int(config.bootstrap_replicates, "bootstrap_replicates")
    target = _real(config.target_std_error, "target_std_error", positive=True)
    if (replicas < 2 or not budgets or not isinstance(config.rank_stop, RankStopPolicy)
            or config.rank_stop.consecutive_looks > len(budgets)+1
            or config.allocation not in {"uniform", "ritz_targeted"}):
        raise ValueError("finite-shot estimation needs >=2 bootstrap replicas, a rank policy and valid schedule")
    if config.max_bootstrap_half_width is not None:
        _real(config.max_bootstrap_half_width, "max_bootstrap_half_width", positive=True)
    from ..sampled_reference import nonnegative_integer
    seed = nonnegative_integer(config.bootstrap_seed, "bootstrap_seed")
    if policy.method == "ratio" and config.root != 0:
        raise ValueError("constrained ratio returns only the ground root")
    if policy.method == "joint" and config.root != 0:
        raise ValueError("joint acquisition supports only the ground root")
    # Reject an invalid request the same way whether or not SciPy is present;
    # only a valid ratio request is then refused for the missing extra.
    solver_options = policy.solver_options(options)
    if policy.method == "ratio":
        import importlib.util
        if importlib.util.find_spec("scipy") is None:
            raise ValueError("constrained ratio requires the research extra (SciPy)")
    terms, certification = sector_terms(shared.bank, policy.sector)
    family = len(budgets)+1
    cache = shared.measure(reference, pilot)
    looks: list[dict] = []
    consecutive = 0
    point = None
    interval = naive = correction = confidence = None
    stopped = "schedule_exhausted"
    # Joint-only cursor preserves the historical raw/repair allocation policy.
    # It advances on every uniform tranche, including fallbacks within a look,
    # so two sub-setting-sized tranches do not both start at setting zero.
    uniform_offset = 0

    def uniform_plan(count):
        nonlocal uniform_offset
        groups = shared.groups
        if policy.joint_risk is None:
            return uniform_group_plan(groups, count)
        groups = groups[uniform_offset:]+groups[:uniform_offset]
        plan = uniform_group_plan(groups, count)
        uniform_offset = (uniform_offset + count % len(groups)) % len(groups)
        return plan

    for index in range(family):
        look = {"look": index, "shots": cache.total_shots, "stopped": False,
                "energy": None, "std_error": None}
        point = interval = naive = correction = confidence = proxy = rank_proxy = None
        joint_full = True
        try:
            if policy.joint_risk is not None:
                solution = shared.solve_joint(cache, policy.joint_risk, **solver_options)
                look["joint_span"] = solution.diagnostics
                joint_full = solution.diagnostics["status"] == "full_span"
                look["energy_scope"] = solution.diagnostics["scope"]
                point = solution.point
                if point is None:
                    raise ValueError("joint risk admits no stable measured span")
            else:
                point = shared.solve(cache, **solver_options)
            if config.root >= len(point.energies):
                raise ValueError("requested root not retained")
            energy = float(point.energies[config.root])
            proxy = ritz_functional(shared.bank, point.indices, point.ritz_vector(config.root), energy)
            if terms is not None:
                correction, proxy = corrected_ritz_functional(shared, cache, point, terms, root=config.root)
                energy = correction.energy
                look.update(raw_energy=correction.raw_energy, control_variates_used=len(correction.used),
                            control_variates_unreadable=list(correction.unreadable))
            if not math.isfinite(energy):
                raise ValueError("nonfinite estimate")
            diag, rank_proxy = rank_margin(shared, cache, point, config.rank_stop, family)
            consecutive = consecutive+1 if diag["resolved"] else 0
            rank_ok = consecutive >= config.rank_stop.consecutive_looks
            look.update(energy=energy, retained_rank=point.effective_rank,
                        rank_guard={**diag, "consecutive_resolved": consecutive, "passed": rank_ok})
        except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
            point = None
            proxy = rank_proxy = correction = None
            consecutive = 0
            rank_ok = False
            look["solve_failure"] = f"{type(exc).__name__}: {exc}"
        if point is not None and joint_full:
            # The whole chosen estimator, including the correction fit, is
            # re-evaluated for every joint resample at every measured look.
            look_seed = int(np.random.SeedSequence([seed, index, 0x4653]).generate_state(1, np.uint64)[0])
            rng = np.random.default_rng(look_seed)
            draws = []
            look.update(bootstrap_seed=look_seed, bootstrap_requested=replicas)
            try:
                for _ in range(replicas):
                    replica = _resample(cache, rng)
                    if policy.joint_risk is not None:
                        replay = shared.solve_joint(replica, policy.joint_risk, **solver_options)
                        if replay.point is None or replay.diagnostics["status"] != "full_span":
                            raise ValueError("bootstrap joint risk excludes part of the full span")
                        sample = replay.point
                    else:
                        sample = shared.solve(replica, **solver_options)
                    if config.root >= len(sample.energies):
                        raise ValueError("bootstrap root not retained")
                    value = float(sample.energies[config.root])
                    if terms is not None:
                        value = corrected_ritz_functional(shared, replica, sample, terms,
                                                          root=config.root)[0].energy
                    if not math.isfinite(value):
                        raise ValueError("nonfinite bootstrap energy")
                    draws.append(value)
                sigma = float(np.std(draws, ddof=1))
                if not math.isfinite(sigma):
                    raise ValueError("nonfinite bootstrap spread")
                # Preserve tails instead of trimming away failed or extreme
                # replicas. This is a heuristic resampling interval, not CS.
                # Scale the unit radius rather than squaring sigma, which
                # would overflow for an extreme spread.
                radius = simultaneous_z_radius(1.0, delta, family)*sigma
                single = simultaneous_z_radius(1.0, delta, 1)*sigma
                interval = Interval(energy, energy-radius, energy+radius, delta, HEURISTIC, sigma)
                naive = Interval(energy, energy-single, energy+single, delta, HEURISTIC, sigma)
                look.update(std_error=sigma, bootstrap_half_width=radius)
            except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                look["bootstrap_failure"] = f"{type(exc).__name__}: {exc}"
            look["bootstrap_completed"] = len(draws)
        elif policy.joint_risk is not None:
            look["bootstrap_skipped"] = "no full-span point; reduced span is diagnostic only"
        confidence_ok = policy.confidence_half_width is None
        if policy.confidence_delta is not None:
            try:
                confidence = anytime_pencil_interval(shared.provider.session, cache,
                                                     root=config.root, delta=policy.confidence_delta,
                                                     centered=policy.confidence_centered)
            except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                confidence = {"status": "bound_failed", "interval": None,
                              "error": f"{type(exc).__name__}: {exc}"}
            look["confidence_sequence"] = confidence
            if policy.confidence_half_width is not None and point is not None:
                ci = confidence["interval"]
                confidence_ok = ci is not None and max(abs(energy-ci["lower"]),
                    abs(energy-ci["upper"])) <= policy.confidence_half_width
            look["confidence_width_passed"] = confidence_ok
        width_ok = (config.max_bootstrap_half_width is None or
                    (interval is not None and (interval.upper-interval.lower)/2
                     <= config.max_bootstrap_half_width))
        looks.append(look)
        if (interval is not None and interval.std_error <= target and joint_full
                and rank_ok and width_ok and confidence_ok):
            stopped = "target_met"
            break
        if index == len(budgets):
            break
        budget = budgets[index]
        # Nonlinear estimators lack the raw Ritz derivative. Treat this as a
        # prioritization proxy. As in acquire_ritz, an unresolved rank gets
        # half the round, or all of it once the energy guards already pass,
        # and a missing margin functional is spent uniformly, never dropped.
        def plan_for(functional, count):
            if not count:
                return {}
            if functional is None or config.allocation == "uniform":
                return uniform_plan(count)
            return neyman_group_plan(shared.groups, cache, functional, count,
                       setting_keys=shared.acquisition_setting_keys) or uniform_plan(count)
        try:
            # A time-uniform interval depends on every bank word, not just the
            # current Ritz direction. Continue measuring every setting if the
            # confidence guard is the only obstacle; otherwise reserve half
            # for that guard and use the rest for the rank/energy proxies.
            confidence_budget = 0
            if policy.confidence_half_width is not None and not confidence_ok:
                other_pass = (interval is not None and interval.std_error <= target
                              and rank_ok and width_ok)
                confidence_budget = budget if other_pass else (budget+1)//2
                look["next_confidence_budget"] = confidence_budget
            remaining = budget-confidence_budget
            rank_budget = 0
            joint_budget = 0
            if policy.joint_risk is not None and look.get("joint_span", {}).get("status") != "full_span":
                # Resolving S alone can increase noise in the quotient. Reserve
                # a balanced all-setting tranche and spend the remainder on
                # the stable Ritz proxy (uniform if the solve abstained).
                joint_budget = (remaining+1)//2
                look["next_joint_uniform_budget"] = joint_budget
            elif not look.get("rank_guard", {}).get("resolved"):
                energy_ok = interval is not None and interval.std_error <= target and width_ok
                rank_budget = remaining if energy_ok else (remaining+1)//2
            look["next_rank_budget"] = rank_budget
            plan = plan_for(None, confidence_budget+joint_budget)
            for addition in (plan_for(rank_proxy, rank_budget),
                             plan_for(proxy, remaining-rank_budget-joint_budget)):
                for code, count in addition.items():
                    plan[code] = plan.get(code, 0)+count
            shared.measure_plan(reference, plan, cache)
        except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
            raise AcquisitionError(f"look {index+1} acquisition failed: {exc}", cache=cache,
                                   looks=tuple(looks)) from exc
    looks[-1]["stopped"] = True
    if point is None:
        raise AcquisitionError("final measured pencil could not be solved", cache=cache, looks=tuple(looks))
    schedule = {"pilot_shots_per_group": pilot, "round_budgets": list(budgets),
                "target_std_error": target, "allocation": config.allocation,
                "delta": delta, "interval_family": family, "solver_kwargs": solver_options,
                "estimation": policy.as_dict(), "sector_control_variates": certification,
                "rank_stop": asdict(config.rank_stop), "bootstrap_replicates": replicas,
                "bootstrap_seed": seed, "max_bootstrap_half_width": config.max_bootstrap_half_width,
                "uncertainty_policy": "whole_pipeline_grouped_bootstrap_std_heuristic",
                "allocation_policy": "fixed_vector_ritz_proxy_not_nonlinear_derivative"}
    return FiniteShotAcquisition(point, cache, interval, naive, interval, tuple(looks), stopped,
                                 config.allocation, schedule, confidence, correction)
