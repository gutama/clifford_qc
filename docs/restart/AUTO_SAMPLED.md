# Guarded automatic sampled execution

The high-level `run_workflow` now defaults to the fixed-budget independent
Ritz endpoint for an ordinary `SampledProjectedProvider`. Omit `path` or
use `path="sampled_projection"` (alias `"sampled"`). This is a change of
estimand, not just a faster implementation of the old full-pencil solver.
All exact providers and their numerical methods are unchanged.

```python
from clifford_qc.subspace import SampledAutoOptions
from clifford_qc.workflows import run_workflow

# Explicitly declare ideal measurement only for a known ideal simulator.
result = run_workflow(provider, problem="LiH", unit="Ha", seed=17,
                      total_budget=103_000,
                      auto_options=SampledAutoOptions(
                          ideal_readout=True, ideal_gates=True))
doc = result.as_dict()
print(doc["outcome"]["fixed_direction_estimate"])
print(doc["request"]["policy_dispatch"])
```

The scalar `shots` remains accepted as a **per-setting equivalent** total
(`shots * len(provider.plan.settings)`); auto reallocates those physical
shots, rather than guaranteeing identical counts per setting. Prefer
`total_budget` for an explicit total including calibration. Never pass both.

## Decision contract before any sampling

| Input or declared condition | Automatic decision |
| --- | --- |
| Ordinary eligible sampled fixed budget | Joint-risk screen, raw/discarded direction challengers, independent validation cap 10%, protected independent endpoint |
| No noise declarations or calibration | Unmitigated observed-setting target, assigned coefficients only |
| Reference-bound product calibration | Calibrated scores and shared finite calibration covariance |
| Ideal assignment or valid calibration, with zero declared gate bounds | Overlapping coefficient split if useful and within caps |
| Unknown or nonzero gate bounds | Assigned coefficients, protected allocation |
| At most four qubits, 16 settings and two generators | Covariance-sensitive empirical Bernstein; otherwise Hoeffding |
| Fixed per-setting count vector, explicit ridge/noise-floor option | Legacy full-pencil compatibility path |
| Deterministic bank or budget below four shots per compiled setting | Legacy compatibility path before any draw |
| More than 16 generators or assigned score covariance estimate above 64 MiB | Legacy resource guard before any draw |
| Split over 2,048 active words, 16,384 alternate readers or 64 MiB score-covariance estimate | Disable splitting, stay automatic |
| Explicit adaptive precision schedule / requested spectrum or root | Preserve `sampled_precision` contract; no silent conversion to a fixed quotient |

These size rules are predeclared engineering guards, not inferred quantum
resource guarantees or calibrated selection thresholds. The 16-generator
guard protects the dense 2m²-dimensional pencil covariance and its eigensolve.
The score covariance estimate is for one covariance array per measurement
setting, not a bound on process peak memory. Splitting is not enabled
merely because the provider uses a noise gate; such a gate is a planning
constraint, not evidence of zero actual gate bias.

The joint-risk budget defaults to 0.1 in the Hamiltonian's energy units
(the molecular declaration used Ha); override with
`SampledAutoOptions(joint_risk=JointRiskPolicy(...))` if appropriate.
The validation cap is 10% of the budget **after charged calibration**,
skipped when no distinct challenger or insufficient independent block
budget exists. The pilot uses about half that remaining budget and the
endpoint receives the rest. No endpoint observations select or refit
its direction. No automatic fallback can occur after issuing a shot
request. Invalid or incompatible explicit noise options fail before
sampling instead of discarding those assumptions.

## Calibration and gate declarations

```python
from clifford_qc.measurement import ReadoutCalibration, depolarizing_gate_bias

cal = ReadoutCalibration.from_histograms(
    provider.reference_identity, 10, zero_hist, one_hist, require_product=True)
gate = depolarizing_gate_bias(provider.plan.settings, p1=.001, p2=.003,
                              routing_multiplier=2)
options = SampledAutoOptions(calibration=cal, gate_bias=gate)
result = run_workflow(provider, problem="LiH", unit="Ha",
                      seed=17, total_budget=200_000, auto_options=options)
```

Only actual, caller-provided calibration counts are used. The reference
identity/register, determinant guard and confidence budget are checked.
Calibration validity, stationarity, accurate calibration preparation and
product assignment independence remain physical assumptions; neither the
reference type nor the empirical product diagnostic proves them. Do not
declare ideal assignment or zero gate bias on unknown hardware. A
gate-only envelope with unknown assignment is not an ideal-word
certificate, and is not passed into ideal-target inference.

Calibration is acquired externally and its shot allocation charged once to
each run's total budget; report in-run physical counts separately from that
charge. A failed response may have consumed shots, so its physical cost
is unknown and the receipt reports the unconfirmed request rather than
assuming it was free.

## Result contract and compatibility

The automatic result has `outcome.fixed_direction_estimate` (the
endpoint object, with `estimate`, status, denominator, direction identity,
interval and separate shot/calibration variance). `outcome.energies` is
empty, and `outcome.uncertainty.energy_interval` is null: the endpoint
interval is for an exact **frozen quotient**, not a complete-bank eigenvalue.
`fixed_direction_interval` reports that separate interval; `point_only`
is a diagnostic without a bound, and `denominator_unresolved` does not
promote a point. The pilot spectrum and possible full-span bound are in
method details with their own target scope. `ground_state_status` remains
`not_established`. The receipt includes all validated joint histograms,
setting/count/seed identities, signed split coefficients, candidate frames,
calibrated covariance and the physical budget.

To reproduce the former result contract explicitly:

```python
legacy = run_workflow(provider, path="sampled_projection", problem="LiH",
                      unit="Ha", shots=10_000, seed=17, sampled_policy="legacy")
print(legacy.as_dict()["outcome"]["energies"])
```

This preserves the previous single-batch full-pencil computation, including
its spectra, entrywise bounds, counts and seed (source hash/timings naturally
change with the installed package). Low-level `reconstruct`, `freeze_ratio`,
`acquire_precision` and `acquire_readout_ritz` remain explicitly selectable;
the existing `PrecisionAcquisitionConfig` continues to mean an adaptive
schedule with requested root, stopping and optional finite-shot estimator,
not a budgeted frozen quotient. Its default high-level dispatch records
the legacy adaptive contract; pass `sampled_policy="legacy"` for the former
receipt shape. Do not pass calibration to an incompatible legacy route.

See [calibrated readout validation](CALIBRATED_READOUT.md) for the motivating
equal-budget experiments. The [automatic dispatch declaration](auto_sampled_validation_declaration.json)
fixes a new integration screen against explicit legacy, with no post-result
retuning of the dispatch.
