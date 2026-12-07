"""Cross-layer orchestration workflows.

This module owns bridges between algorithms and projected-subspace kernels so
neither numerical layer depends on the other's workflow implementation.
"""

from __future__ import annotations

from .backends.exact_mv import ExactMVBackend

__all__ = ["WorkflowResult", "adapt_warm_start", "export_workflow_evidence",
           "run_workflow", "verify_workflow_evidence"]


def adapt_warm_start(model, pool, *, max_operators: int = 4, **kwargs):
    """Run exact ADAPT-VQE and return ``(rho, AdaptResult)`` for A-CASE.

    A-CASE treats the optimized ADAPT state as its single reference, so the
    subspace grows around a correlated state rather than a bare determinant.
    """
    # Imported at call time so importing either numerical package does not
    # eagerly initialize the other through this orchestration bridge.
    from .algorithms.adapt import ansatz_program, run_adapt

    result = run_adapt(model, pool, max_operators=max_operators, **kwargs)
    by_label = {op.label: op for op in pool}
    # Preserve the selected ansatz order; filtering the pool by membership
    # would silently reorder noncommuting rotors.
    chosen = [by_label[label] for label in result.labels]
    program = ansatz_program(model, chosen)
    return ExactMVBackend().state(program, result.parameters), result


# The unified interface below orchestrates the existing providers; it does not
# alter their numerical methods or provide an additional certification theorem.


def _workflow_json(value):
    """Convert numerical resource metadata to strict, portable JSON values."""
    import math
    import numpy as np

    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        # Preserve the fact that a diagnostic is nonfinite, without emitting
        # invalid JSON or silently converting it to a measured zero.
        if not math.isfinite(number):
            return {"nonfinite": str(number)}
        return number
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": _workflow_json(value.real), "imag": _workflow_json(value.imag)}
    if isinstance(value, np.ndarray):
        return _workflow_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_workflow_json(v) for v in value]
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError("workflow metadata keys must be strings")
        return {k: _workflow_json(v) for k, v in value.items()}
    raise TypeError(f"unsupported workflow metadata: {type(value).__name__}")


def _workflow_bytes(value):
    import json
    return (json.dumps(_workflow_json(value), sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


class WorkflowResult:
    """Immutable serialized result; ``as_dict`` returns a fresh copy."""
    __slots__ = ("_payload",)

    def __init__(self, record):
        self._payload = _workflow_bytes(record)

    def as_dict(self):
        import json
        return json.loads(self._payload)


def _workflow_stage(status="not_measured", *, seconds=None, scope):
    return {"status": status, "wall_seconds": seconds, "scope": scope}


def _caller_stage(report, label):
    import math
    if report is None:
        return _workflow_stage(scope=f"{label} outside wrapper; not independently measured")
    if not isinstance(report, dict) or set(report) != {"wall_seconds", "scope"}:
        raise ValueError(f"{label} cost must contain wall_seconds and scope")
    seconds, scope = report["wall_seconds"], report["scope"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"{label} wall_seconds must be finite and nonnegative")
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError(f"{label} cost scope must be nonempty")
    return _workflow_stage("caller_reported", seconds=float(seconds), scope=scope)


def _workflow_source_digest():
    """Fingerprint installed package source bytes, not the full experiment."""
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _validate_projected_solve_options(options, *, max_modes):
    """Reject invalid, data-independent options before any sampling occurs.

    Per-mode lengths are bounded by the generator count; their exact required
    length depends on the reconstructed overlap and is checked after sampling.
    """
    import numpy as np

    for name, value in options.items():
        vector_allowed = name in {"overlap_noise_floor", "overlap_ridge"}
        array = np.asarray(value)
        if (array.dtype.kind not in "iuf" or array.ndim > int(vector_allowed)):
            shape = "a real scalar or 1-D sequence" if vector_allowed else "a real scalar"
            raise ValueError(f"{name} must be {shape}")
        if array.ndim == 1 and not 0 < array.size <= max_modes:
            raise ValueError(f"{name} must have between 1 and {max_modes} entries")
        if name == "max_condition":
            # +inf disables the condition-number cutoff, as in solve_projected.
            if np.isnan(array).any() or np.any(array <= 0):
                raise ValueError("max_condition must be positive and not NaN")
        elif not np.all(np.isfinite(array)) or np.any(array < 0):
            raise ValueError(f"{name} must be nonnegative and finite")


def _sampled_observation_details(observations):
    return {"settings_identity": observations.settings_identity,
            "counts": observations.counts,
            "groups": [{"setting_key": g.setting_key, "support": g.support,
                        "shots": g.shots, "histogram": dict(g.hist),
                        "word_codes": g.word_codes,
                        "readouts": [[code, sign, positions] for code, (sign, positions)
                                     in sorted(g.readouts.items())]}
                       for g in observations.batch.groups],
            "scope": "observed histograms and signed readouts; circuits and preparation must be supplied separately for replay"}


def _auto_plan_details(plan):
    from dataclasses import asdict
    if plan is None:
        return None
    result: dict={"identity":plan.identity,"circuit_identity":plan.circuit_identity,
            "counts":plan.counts,"allocation":plan.allocation,
            "confidence_bound":plan.confidence_bound,"confidence_mode":plan.confidence_mode,
            "delta":plan.delta,"gate_bias":plan.gate_bias,
            "prior_seeds":plan.prior_seeds,"prior_observations":plan.prior_observations,
            "prior_shots":plan.prior_shots,"calibration_shots":plan.calibration_shots,
            "targets":[{"constant":f.constant,"coefficients":sorted(f.coefficients.items())}
                       for f in plan.targets],
            "split":{"identity":plan.split.identity,"codes":plan.split.codes,
                     "weights":plan.split.weights,"variables":plan.split.variables,
                     "optimal_proxy":plan.split.optimal_proxy,"assigned_proxy":plan.split.assigned_proxy}}
    if plan.split.bias_risk is not None:
        result["split"]["bias_risk"]=asdict(plan.split.bias_risk)
    return result


def _auto_evaluation_details(ev):
    from dataclasses import asdict
    return None if ev is None else asdict(ev)


def _auto_result_details(run):
    from dataclasses import asdict
    details={"controller":"independent_readout_ritz","policy_dispatch":asdict(run.decision),
             "requests":run.requests,
             "observations":[{**_sampled_observation_details(o),"seed":o.seed,
                               "observation_identity":o.identity} for o in run.observations],
             "error":run.error}
    result=run.result
    if result is not None:
        p=result.pilot_pencil
        details.update(family_identity=result.family.identity,
            candidates=[{"label":c.label,"identity":c.identity,"coefficients":c.coefficients,
                         "frame":c.frame,"pilot_shift":c.shift} for c in result.family.candidates],
            unavailable=result.family.unavailable,
            selected=None if result.selected is None else result.selected.label,
            pilot={"scope":p.scope,"rank":p.point.effective_rank if p.point else None,
                   "condition_number":p.point.condition_number if p.point else None,
                   "diagnostic_spectrum":p.point.energies if p.point else (),
                   "full_span_interval":p.root_interval,"overlap_lower":p.overlap_lower,
                   "overlap":p.overlap,"hamiltonian":p.hamiltonian,
                   "evaluation":_auto_evaluation_details(p.evaluation)},
            selection=None if result.selection is None else asdict(result.selection),
            validation_plan=_auto_plan_details(result.validation_plan),
            validation=_auto_evaluation_details(result.validation),
            endpoint_plan=_auto_plan_details(result.endpoint_plan),
            evaluation=_auto_evaluation_details(result.evaluation),
            endpoint=None if result.endpoint is None else asdict(result.endpoint))
    return details


def run_workflow(provider, *, path=None, problem, unit, solve_options=None,
                 shots=None, seed=None, delta=0.05, sector_config=None,
                 precision_config=None,
                 preparation_cost=None, validation_cost=None, provenance=None,
                 sampled_policy=None, auto_options=None, total_budget=None):
    """Run one existing provider under a common result and cost contract.

    ``provider`` is already constructed: upstream model/reference/provider
    preparation is outside the measured timings. ``problem`` and ``unit`` are
    caller-supplied labels, not inferred physical metadata. Sampled projection
    keeps the full-pencil reconstruction contract by default: ``shots`` per
    setting (or a count vector), entry radii and no energy interval. The
    guarded independent-direction policy is opt-in: pass
    ``sampled_policy="auto"`` or ``auto_options``. Under auto a scalar
    ``shots`` is a per-setting-equivalent total budget, an explicit
    ``total_budget`` includes charged calibration, and the result is a
    separately scoped fixed-direction quotient, not a Ritz spectrum.
    ``sampled_precision`` instead takes a predeclared PrecisionAcquisitionConfig
    and seed, and returns the rank-aware controller's explicitly noncertified
    Ritz intervals, stop diagnostics and cumulative joint-shot ledger.
    Sector action solving needs SciPy. Unsupported path/provider combinations are
    rejected before any sampling or solve.
    """
    import platform
    import sys
    import time
    from dataclasses import asdict
    from numbers import Integral
    import numpy as np
    from .backends.sector_reference import SectorActionProvider
    from .subspace.providers import ExactProjectedProvider
    from .subspace.sampled import SampledProjectedProvider
    from .subspace.sampled_acquisition import PrecisionAcquisitionConfig
    from .subspace.sector_solver import SectorSolveConfig, solve_sector
    from .sampled_reference import shot_vector, nonnegative_integer
    from .subspace.auto_sampled import resolve_auto_sampled,acquire_auto_sampled
    from .measurement.ratio import uniform_setting_plan

    if path is None and isinstance(provider,SampledProjectedProvider):
        path="sampled_precision" if precision_config is not None else "sampled_projection"
    if path=="sampled":
        path="sampled_projection"
    providers = {"exact_projection": ExactProjectedProvider,
                 "sampled_projection": SampledProjectedProvider,
                 "sampled_precision": SampledProjectedProvider,
                 "sector_action": SectorActionProvider}
    if path not in providers:
        raise ValueError(f"unsupported workflow path: {path!r}")
    if not isinstance(provider, providers[path]):
        raise TypeError(f"{path} requires {providers[path].__name__}")
    if not isinstance(problem, str) or not problem.strip() or not isinstance(unit, str) or not unit.strip():
        raise ValueError("problem and energy unit must be nonempty strings")
    sampled=path in {"sampled_projection","sampled_precision"}
    if not sampled and (sampled_policy is not None or auto_options is not None or total_budget is not None):
        raise ValueError("sampled policy options apply only to sampled workflows")
    # Existing call shapes keep the legacy full-pencil contract. Auto changes
    # the estimand and result shape, so it is selected only explicitly.
    if sampled_policy is None:
        policy="auto" if auto_options is not None else "legacy"
    else:
        policy=sampled_policy
    if sampled and policy not in ("auto","legacy"):
        raise ValueError("sampled_policy must be auto or legacy")
    if auto_options is not None and (policy!="auto" or path!="sampled_projection"):
        raise ValueError("auto_options require the automatic fixed-budget sampled workflow")
    if total_budget is not None and path!="sampled_projection":
        raise ValueError("total_budget applies only to fixed-budget sampled projection")
    options = {} if solve_options is None else dict(solve_options)
    allowed_options = {"tau_s", "rel_tau", "max_condition", "overlap_noise_floor",
                       "overlap_ridge", "norm_floor"}
    if set(options) - allowed_options:
        raise ValueError("unsupported projected solve options: " + ", ".join(sorted(set(options) - allowed_options)))
    if path not in {"sampled_projection", "sampled_precision"} and (shots is not None or seed is not None):
        raise ValueError("shots and seed apply only to sampled workflows")
    if path != "sampled_precision" and precision_config is not None:
        raise ValueError("precision_config applies only to sampled precision")
    if path == "sampled_precision":
        if not isinstance(precision_config, PrecisionAcquisitionConfig):
            raise TypeError("sampled precision requires a PrecisionAcquisitionConfig")
        if shots is not None or seed is None:
            raise ValueError("sampled precision requires seed and a predeclared schedule, not shots")
    if path != "sector_action" and sector_config is not None:
        raise ValueError("sector_config applies only to sector actions")
    if path == "sector_action" and options:
        raise ValueError("sector actions use sector_config, not solve_options")
    if path != "sector_action":
        _validate_projected_solve_options(options, max_modes=len(provider.bank))
    if sector_config is not None and not isinstance(sector_config, SectorSolveConfig):
        raise TypeError("sector_config must be a SectorSolveConfig")
    auto_used=False; dispatch=None
    if path == "sampled_projection":
        if seed is None or (shots is None)==(total_budget is None):
            raise ValueError("sampled projection requires seed and exactly one of shots or total_budget")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not 0 < delta < 1:
            raise ValueError("delta must lie in (0,1)")
        nonnegative_integer(seed, "seed")
        if total_budget is not None:
            budget=nonnegative_integer(total_budget,"total budget")
            counts=uniform_setting_plan(provider.plan.settings,budget,minimum=1)
        else:
            counts = shot_vector(provider.plan.settings, shots)
            budget=sum(counts)
        if any(count < 1 for count in counts):
            raise ValueError("sampled projection requires shots for every setting")
        if policy=="auto":
            reason=None
            if shots is not None and not isinstance(shots,Integral):
                reason="explicit_fixed_count_vector"
            elif set(options)&{"overlap_noise_floor","overlap_ridge"}:
                reason="explicit_legacy_regularizer"
            if reason is not None:
                if auto_options is not None:
                    raise ValueError(f"automatic options incompatible with {reason}")
                dispatch={"effective_policy":"legacy","reasons":[reason],"total_budget":budget}
            else:
                decision=resolve_auto_sampled(provider,budget,auto_options=auto_options,delta=delta)
                dispatch=asdict(decision)
                auto_used=decision.effective_policy=="auto"
    elif path=="sampled_precision" and policy=="auto":
        # The explicit schedule and requested root target cannot be replaced
        # by an independent fixed quotient without changing its estimand.
        dispatch={"effective_policy":"legacy","reasons":["explicit_adaptive_precision_contract"]}
    # Validate caller metadata before running costly operations.
    caller = _workflow_json({"preparation_cost": preparation_cost,
                             "validation_cost": validation_cost, "provenance": provenance})
    stages = {
        "preparation": _caller_stage(preparation_cost, "preparation"),
        "sampling": _workflow_stage("not_applicable" if path not in {"sampled_projection", "sampled_precision"} else "not_measured",
                                    scope="reference sampling inside wrapper"),
        "solve": _workflow_stage(scope="provider solve and reconstruction inside wrapper"),
        "validation": _caller_stage(validation_cost, "validation"),
        "export": _workflow_stage(scope="outside run; archive publication is not included"),
    }
    start = time.perf_counter()
    uncertainty = {"status": "not_available", "energy_interval": None}
    details = {}
    failed = False
    if path == "exact_projection":
        solved = provider.solve(**options)
        status = "projected_solve_completed"
        residual = {"status": "not_computed", "value": None}
        rank, condition = solved.effective_rank, solved.condition_number
        resources, energies = solved.resources, solved.energies
        assumptions = ["Exact reference expectations within the declared projected span.",
                       "A projected solve does not establish the full-space ground state."]
        tier = "exact_numerical_simulation"
    elif path == "sampled_projection" and auto_used:
        auto_run=acquire_auto_sampled(provider,budget,seed=seed,auto_options=auto_options,
                                       solve_options=options,delta=delta)
        failed=auto_run.error is not None
        unconfirmed=[r for r in auto_run.requests if r["status"]!="confirmed"]
        stages["sampling"]=_workflow_stage("failed" if unconfirmed else "measured",
            seconds=auto_run.sampling_seconds,scope="validated independent stage requests; calibration external")
        stages["solve"]=_workflow_stage("failed" if failed else "measured",
            seconds=auto_run.inference_seconds,scope="joint risk screen, contrasts, split planning and independent endpoint")
        status="sampled_auto_"+auto_run.status
        residual={"status":"not_computed","value":None}
        details=_auto_result_details(auto_run)
        end=auto_run.result.endpoint if auto_run.result is not None else None
        selected=auto_run.result.selected if auto_run.result is not None else None
        # A frozen quotient is not a root of the full bank. Leave the
        # spectrum empty rather than change its index/scope contract.
        rank=selected.frame.shape[1] if selected is not None else None
        condition=None; energies=()
        estimate=None if end is None else asdict(end)
        uncertainty={"status":("fixed_direction_bounded" if end is not None and end.interval is not None else
                               "point_only" if end is not None and end.estimate is not None else "unavailable"),
                     "energy_interval":None,"fixed_direction_interval":None if end is None else end.interval,
                     "confidence_delta":delta,"certified":False,
                     "scope":"frozen direction quotient; conditional on declared assignment/gate model and independent IID shots"}
        if end is not None:
            uncertainty["target_scope"]=end.scope
        resources=provider.bank.resources()
        measurement={"shots":auto_run.total_shots,"seed":int(seed),
                     "circuits":sum(o.batch.circuits for o in auto_run.observations)+(2 if auto_run.calibration else 0),
                     "in_run_shots":auto_run.confirmed_shots,
                     "in_run_circuits":sum(o.batch.circuits for o in auto_run.observations),
                     "charged_calibration_shots":auto_run.calibration_shots,
                     "charged_calibration_circuits":2 if auto_run.calibration else 0,
                     "total_budget":budget,"physical_cost_complete":not unconfirmed,
                     "unconfirmed_requested_shots":sum(r["requested_shots"] for r in unconfirmed),
                     "unused_budget":None if unconfirmed else budget-auto_run.total_shots,
                     "shots_scope":"confirmed run shots plus externally acquired calibration charged once to this budget"}
        assumptions=["Conditional on caller-declared noise model, actual calibration and independent IID preparations.",
                     "Only the independent frozen-direction quotient is reported, not a full-bank eigenvalue.",
                     "Point-only diagnostics and denominator abstentions are not full-space certificates."]
        tier="finite_sample_empirical"
    elif path == "sampled_projection":
        sampling_start = time.perf_counter()
        observations = provider.reference.sample(provider.plan.settings, counts, seed=seed)
        stages["sampling"] = _workflow_stage("measured", seconds=time.perf_counter()-sampling_start,
                                             scope="sampling call only; excludes prior provider compilation")
        solve_start = time.perf_counter()
        residual = {"status": "not_computed", "value": None}
        try:
            measured = provider.reconstruct(observations, delta=delta)
            uncertainty = {"status": "entrywise_only", "energy_interval": None,
                           "entry_radii": measured.entry_radii, "confidence_delta": delta,
                           "evidence": measured.evidence,
                           "scope": "simultaneous entrywise S/H radii under the provider's iid bounded-shot assumptions; not a Ritz-energy interval"}
            solved = measured.problem.solve(**options)
        except (ValueError, np.linalg.LinAlgError) as exc:
            # Preserve already-spent shots and histograms if numerical assembly
            # or the projected solve fails; no energy is promoted.
            failed = True
            status = "sampled_projection_failed"
            rank, condition, energies = None, None, ()
            resources = provider.bank.resources()
            error = {"type": type(exc).__name__, "message": str(exc)}
        else:
            status = "sampled_projected_solve_completed"
            rank, condition = solved.effective_rank, solved.condition_number
            resources, energies = solved.resources, solved.energies
        details = _sampled_observation_details(observations)
        if failed:
            details["error"] = error
        assumptions = ["Sampling assumptions are required and are not verified by metadata.",
                       "The sampled Ritz energy is not a ground-state certificate or confidence interval."]
        tier = "finite_sample_empirical"
    elif path == "sampled_precision":
        finite_shot = precision_config.estimation is not None
        run = provider.acquire_precision(precision_config, seed=seed, solve_options=options,
                                         delta=delta)
        failed = run.error is not None
        unconfirmed = [r for r in run.requests if r["status"] != "confirmed"]
        stages["sampling"] = _workflow_stage("failed" if unconfirmed else "measured",
            seconds=run.sampling_seconds, scope="sampling and validation of requested batches; excludes provider compilation")
        stages["solve"] = _workflow_stage("failed" if failed else "measured",
            seconds=run.inference_seconds, scope="reconstruction, rank margins, allocation, projected solves and any bootstrap")
        status = run.status
        residual = {"status": "not_computed", "value": None}
        details = {"controller": "acquire_finite_shot" if finite_shot else "acquire_ritz_precision",
                   "estimator": precision_config.estimation.method if finite_shot else "raw_ritz",
                   "settings_identity": provider.circuit_identity,
                   "requests": run.requests, "looks": run.looks,
                   "observations": [{**_sampled_observation_details(o),
                       "seed": o.seed, "observation_identity": o.identity}
                                    for o in run.observations],
                   "error": run.error}
        if failed:
            rank, condition, energies = None, None, ()
            resources = provider.bank.resources()
        else:
            acquired = run.acquisition
            solved = acquired.result
            rank, condition, energies = solved.effective_rank, solved.condition_number, solved.energies
            resources = solved.resources
            details["schedule"] = acquired.schedule
            uncertainty = {"status": ("heuristic_whole_pipeline_bootstrap" if finite_shot
                                      else "asymptotic_schedule_adjusted"),
                           "energy_interval": (None if acquired.interval is None else asdict(acquired.interval)),
                           "naive_energy_interval": (None if acquired.naive_interval is None else asdict(acquired.naive_interval)),
                           "bootstrap_interval": (None if acquired.bootstrap_interval is None
                                                  else asdict(acquired.bootstrap_interval)),
                           "root": precision_config.root, "certified": False,
                           "scope": "predeclared-look Gaussian delta method; bootstrap and rank guard are heuristic, not confidence sequences"}
            if finite_shot:
                if acquired.interval is None:
                    uncertainty["status"] = "bootstrap_unavailable"
                uncertainty["scope"] = ("whole-pipeline grouped bootstrap conditional on observed budgets; "
                                        "rank gate and bootstrap remain heuristic")
                uncertainty["confidence_sequence"] = acquired.confidence_sequence
                details["reported_root_estimate"] = acquired.energy
                details["uncorrected_energies"] = solved.energies
                if acquired.control_variate is not None:
                    details["control_variate"] = asdict(acquired.control_variate)
                # Keep the index contract of every other path: energies[root]
                # is the reported root. Without a correction the spectrum
                # comes from one estimator and is reported whole. A corrected
                # root is never mixed with uncorrected roots into a
                # pseudo-spectrum: the others are null, and the uncorrected
                # spectrum stays in method_details.
                if acquired.control_variate is not None:
                    energies = tuple(acquired.energy if i == precision_config.root else None
                                     for i in range(len(solved.energies)))
                if precision_config.estimation.method == "joint":
                    joint = acquired.looks[-1]["joint_span"]
                    details["joint_span"] = joint
                    if joint["status"] != "full_span":
                        # A selected reduced span changes the estimand. Never
                        # expose its root as an estimate of the full bank.
                        details["diagnostic_root_estimate"] = acquired.energy
                        details["reduced_span_energies"] = solved.energies
                        details["reported_root_estimate"] = None
                        details.pop("uncorrected_energies", None)
                        energies = ()
                        uncertainty["status"] = "reduced_span_diagnostic"
                        uncertainty["scope"] = "selected reduced span only; no full-span bootstrap interval"
        measurement = {"shots": run.confirmed_shots, "circuits": run.confirmed_circuits,
                       "seed": int(seed), "shots_scope": "confirmed observations across this acquisition only",
                       "physical_cost_complete": not unconfirmed,
                       "unconfirmed_requested_shots": sum(r["requested_shots"] for r in unconfirmed),
                       "measured_solve_attempts": run.measured_solve_attempts,
                       "bootstrap_solve_attempts": run.bootstrap_solve_attempts}
        assumptions = ["Sampling assumptions are required and are not verified by metadata.",
                       "Independent declared bank; full rank and statistical separation are required for a precision stop.",
                       "Adaptive pooled estimation, delta-method intervals and bootstrap diagnostics are not finite-sample certificates.",
                       "Schedule exhaustion does not meet the declared precision target; no full-space ground-state claim."]
        if finite_shot:
            assumptions.append("Nonlinear estimators use whole-pipeline resampling; fixed-vector allocation is a proxy. "
                               "Sector correction is conditional on the explicitly declared preparation sector.")
        tier = "finite_sample_empirical"
    else:
        solved = solve_sector(provider, config=sector_config)
        status = solved.status
        energies, resources = solved.energies, solved.resources
        rank, condition = None, None
        residual = {"status": "reported" if solved.residuals else "unavailable",
                    "roots": [v.as_dict() for v in solved.residuals]}
        details = {"attempts": solved.attempts, "spin": solved.spin}
        assumptions = ["Explicit classical sector actions and declared spin sector.",
                       "Numerical convergence does not identify a ground root."]
        tier = "exact_numerical_simulation"
    if dispatch is not None and not auto_used:
        details["policy_dispatch"]=dispatch
    if path != "sampled_precision" and not auto_used:
        elapsed = time.perf_counter() - (solve_start if path == "sampled_projection" else start)
        stages["solve"] = _workflow_stage("failed" if failed else "measured", seconds=elapsed,
                                      scope="reconstruction and projected solve" if path == "sampled_projection"
                                      else "provider solve; excludes prior provider construction")
        measurement = ({"shots": observations.batch.hardware_shots,
                    "circuits": observations.batch.circuits,
                    "observation_identity": observations.identity,
                    "seed": int(seed), "shots_scope": "this fixed-endpoint batch only"}
                   if path == "sampled_projection" else
                   {"shots": None, "circuits": None, "shots_scope": "not applicable to this exact classical path"})
    record = {
        "schema": "clifford_qc.workflow_result.v1", "path": path,
        "problem": {"label": problem, "energy_unit": unit,
                    "reference_identity": provider.reference_identity,
                    "hamiltonian_identity": provider.hamiltonian_identity,
                    "sector_identity": getattr(provider, "sector_identity", None)},
        "outcome": {"status": status, "energies": energies,
                    "retained_rank": rank, "condition_number": condition,
                    "residual": residual, "uncertainty": uncertainty,
                    "ground_state_status": "not_established", "method_details": details},
        "request": {"solve_options": options,
                    "sampling_delta": delta if path in {"sampled_projection", "sampled_precision"} else None},
        "evidence_schema": "clifford_qc.evidence.v1",
        "evidence": {"energies": {"tier": tier, "scope": "declared workflow and inputs; " + assumptions[0]}},
        "assumptions": assumptions,
        "cost_ledger": {"schema": "clifford_qc.workflow_cost.v1", "stages": stages,
                        "measurement": measurement, "provider_resources": resources,
                        "provider_resources_scope": "provider-defined resource snapshot; counters can include prior use unless the provider explicitly reports per-solve deltas",
                        "process_peak_rss_bytes": None,
                        "logical_gate_counts": None, "logical_depth": None,
                        "device_runtime_seconds": None,
                        "preparation_caller_report": caller["preparation_cost"],
                        "validation_caller_report": caller["validation_cost"],
                        "end_to_end_total": None,
                        "total_scope": "unavailable: preparation, external validation, export and process RSS are not measured by this wrapper"},
        "provenance": {"caller_supplied": caller["provenance"], "python": sys.version,
                       "numpy": np.__version__, "platform": platform.platform(),
                       "package_source_sha256": _workflow_source_digest(),
                       "scope": "installed package Python bytes at result creation plus runtime and caller metadata; not a full dependency/input closure or independent source verification"},
    }
    if sampled and policy=="auto":
        record["request"]["sampled_policy"]="auto"
        record["request"]["policy_dispatch"]=dispatch
    if auto_used:
        record["request"]["total_budget"]=budget
        record["request"]["auto_options"]=auto_options.as_dict() if auto_options is not None else None
        record["outcome"]["fixed_direction_estimate"]=estimate
        record["evidence"]["energies"]["scope"]="not reported: auto estimates one frozen quotient, not a spectrum"
        record["evidence"]["fixed_direction_estimate"]={"tier":"finite_sample_empirical",
            "scope":"independent fixed quotient estimate under the declared noise and sampling assumptions"}
        if estimate is not None and estimate["interval"] is not None:
            record["evidence"]["fixed_direction_interval"]={"tier":"finite_sample_empirical",
                "scope":"bounded-shot conditional-model interval for the selected fixed quotient; not a root bound"}
    if path == "sampled_precision":
        record["request"]["precision_config"] = precision_config.as_dict()
        record["evidence"]["rank_stop"] = {"tier": "illustrative_model",
            "scope": "heuristic statistical cutoff margins on a declared independent bank; not a spectral certificate"}
        if not failed:
            if run.acquisition.interval is not None:
                record["evidence"]["energy_interval"] = ({"tier": "finite_sample_empirical",
                    "scope": "heuristic whole-pipeline bootstrap; conditional on observed budgets"} if finite_shot else
                    {"tier": "asymptotic_bound", "scope": "Gaussian delta method with predeclared-look multiplicity adjustment; not finite-sample"})
            if run.acquisition.bootstrap_interval is not None:
                record["evidence"]["bootstrap_interval"] = {"tier": "finite_sample_empirical",
                    "scope": "heuristic spread of grouped resamples conditional on the observed setting budgets"}
            if finite_shot and run.acquisition.confidence_sequence is not None:
                record["evidence"]["confidence_sequence"] = {"tier": "finite_sample_empirical",
                    "scope": "conditional time-uniform Hoeffding/min-max bound on the full declared pencil; "
                             "abstains without resolved overlap; assumes stationary IID unbiased bounded readouts"}
    from .evidence import validate_evidence
    validate_evidence(record)
    return WorkflowResult(record)


def export_workflow_evidence(result, destination, *, attachments=None, max_bytes=64 * 2**20):
    """Publish a portable, checksummed ZIP at a caller-controlled durable path.

    The caller must select storage with the desired retention and access policy.
    Existing files are never overwritten. Attachments are explicit name/path pairs;
    no source completeness, independent checking, or authenticity is implied.
    """
    import hashlib
    import os
    from pathlib import Path
    import re
    import tempfile
    import zipfile

    if not isinstance(result, WorkflowResult):
        raise TypeError("result must be a WorkflowResult")
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    destination = Path(destination)
    payloads = {"result.json": result._payload}
    remaining = max_bytes - len(result._payload)
    if remaining < 0:
        raise ValueError("export exceeds byte budget")
    for name, source in (attachments or {}).items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("attachment names must be simple safe filenames")
        path = Path(source)
        if not path.is_file() or path.is_symlink():
            raise ValueError("attachments must be regular non-symlink files")
        if path.stat().st_size > remaining:
            raise ValueError("attachment exceeds remaining export byte budget")
        # A file may grow after stat; never read more than one byte beyond
        # the remaining budget, and reject that byte before retaining it.
        with path.open("rb") as stream:
            data = stream.read(remaining + 1)
        if len(data) > remaining:
            raise ValueError("attachment exceeds remaining export byte budget")
        payloads["attachments/" + name] = data
        remaining -= len(data)
    manifest = {"schema": "clifford_qc.workflow_archive.v1",
                "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
                          for name, data in sorted(payloads.items())},
                "scope": "byte integrity only; caller controls retention, provenance and authenticity"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".workflow-", suffix=".zip", dir=destination.parent)
    try:
        with os.fdopen(fd, "w+b") as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in sorted({**payloads, "manifest.json": _workflow_bytes(manifest)}.items()):
                    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, data)
            stream.flush()
            os.fsync(stream.fileno())
        verify_workflow_evidence(temp, max_bytes=max_bytes)
        os.link(temp, destination)  # atomic no-overwrite publication on same filesystem
    finally:
        os.unlink(temp)
    return {"path": str(destination), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "size_bytes": destination.stat().st_size}


def verify_workflow_evidence(path, *, max_bytes=64 * 2**20):
    """Verify archive membership and digests without extracting its contents."""
    import hashlib
    import json
    import math
    import zipfile

    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out
    def finite(value):
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif isinstance(value, list):
            for child in value:
                finite(child)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite JSON")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or "manifest.json" not in names or "result.json" not in names:
            raise ValueError("invalid archive membership")
        if sum(entry.file_size for entry in entries if entry.filename != "manifest.json") > max_bytes or archive.getinfo("manifest.json").file_size > 1024 * 1024:
            raise ValueError("archive exceeds byte budget")
        manifest = json.loads(archive.read("manifest.json"), object_pairs_hook=unique,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        finite(manifest)
        if manifest.get("schema") != "clifford_qc.workflow_archive.v1" or not isinstance(manifest.get("files"), dict):
            raise ValueError("invalid archive manifest")
        if set(names) != {"manifest.json", *manifest["files"]}:
            raise ValueError("archive membership differs from manifest")
        if "result.json" not in manifest["files"]:
            raise ValueError("result missing from manifest")
        for name, ref in manifest["files"].items():
            if name != "result.json" and (not name.startswith("attachments/") or "/" in name[12:] or "\\" in name or name[12:] in ("", ".", "..")):
                raise ValueError("invalid archive member name")
            data = archive.read(name)
            if ref != {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}:
                raise ValueError(f"archive digest or size mismatch: {name}")
        result = json.loads(archive.read("result.json"), object_pairs_hook=unique,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        finite(result)
        if result.get("schema") != "clifford_qc.workflow_result.v1":
            raise ValueError("invalid workflow result schema")
    return manifest
