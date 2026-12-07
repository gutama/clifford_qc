# Guarded automatic sampled execution

The high-level `run_workflow` offers an **opt-in** fixed-budget independent
Ritz endpoint for an ordinary `SampledProjectedProvider`. Request it with
`sampled_policy="auto"` or by passing `auto_options`; `path` may be omitted
or given as `"sampled_projection"` (alias `"sampled"`). Without either, the
sampled workflow keeps its legacy full-pencil contract unchanged. Auto is a
change of estimand, not just a faster implementation of the old solver, and
it is not the default (see [why](#why-auto-is-opt-in)). All exact providers
and their numerical methods are unchanged.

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

Under auto, a scalar `shots` is a **per-setting equivalent** total
(`shots * len(provider.plan.settings)`); auto reallocates those physical
shots, rather than guaranteeing identical counts per setting. Prefer
`total_budget` for an explicit total including calibration. Never pass both.
Under the default legacy policy `shots` keeps its per-setting meaning.

## Decision contract before any sampling

Once auto is requested:

| Input or declared condition | Automatic decision |
| --- | --- |
| Ordinary eligible sampled fixed budget | Joint-risk screen, raw/discarded direction challengers, independent validation cap 10%, protected independent endpoint |
| No noise declarations or calibration | Unmitigated observed-setting target, assigned coefficients only |
| Reference-bound product calibration | Calibrated scores and shared finite calibration covariance |
| Ideal assignment or valid calibration, with zero declared gate bounds | Overlapping coefficient split if useful and within caps |
| Known nonzero gate bounds and explicitly positive `bias_weight`, ideal/calibrated assignment | [Bias-aware splitting](BIAS_AWARE_SPLITTING.md) when overlaps and resource caps allow |
| Unknown gate bounds, or nonzero bounds without explicit `bias_weight` | Assigned coefficients, protected allocation |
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

The joint-risk budget defaults to 0.1 in the Hamiltonian's energy units,
whatever the workflow's `unit` label says (the molecular declaration used
Ha); override with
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

The legacy result contract is the default; `sampled_policy="legacy"`
states it explicitly:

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
not a budgeted frozen quotient. Without `sampled_policy` its receipts are
unchanged; with an explicit `sampled_policy="auto"` the request records a
legacy dispatch for the adaptive contract. Do not pass calibration to an
incompatible legacy route.

See [calibrated readout validation](CALIBRATED_READOUT.md) for the motivating
equal-budget experiments. The [automatic dispatch declaration](auto_sampled_validation_declaration.json)
fixes a new integration screen against explicit legacy, with no post-result
retuning of the dispatch.

## Completed integration screen (2026-12-06)

The [result](auto_sampled_validation_results.json.gz) is bound to result-free
source `2629572bed993fd894ac74e9279e2634720ab11a`. All 96 fresh families
and 288 high-level workflow arms completed, accounting for 134,448,000
simulated physical shots including calibration. The three approaches are
auto with valid noise declarations, auto without declarations (the default
at that source), and explicit legacy full-pencil sampling. Auto correctly avoided
splitting in all 32 combined gate-noise declared arms, and enabled it in
all 64 declared ideal/assignment-only arms. The 64 compact cases chose
Bernstein; the 32 natural-bank cases chose Hoeffding. All 96 undeclared
arms remained unmitigated assigned evaluations with observed-setting
scope, never an ideal-target label.

Median absolute discrepancy to the exact declared bank root (mHa):

| Preparation and noise | Shots | Legacy | Auto, unknown noise | Auto, declared noise |
| --- | ---: | ---: | ---: | ---: |
| Compact LiH, ideal | 208,000 | 0.367 | 0.457 | 0.207 |
| Natural BeH2, ideal | 140,000 | 1.769 | 7.684 | 2.268 |
| Under-correlated BeH2, ideal | 1,400,000 | 3.485 | 2.815 | 1.563 |
| Compact LiH, assignment | 208,000 | 27.854 | 27.423 | 1.118 |
| Compact BeH2, assignment | 200,000 | 25.815 | 25.906 | 0.349 |
| Compact BeH2, combined | 200,000 | 28.500 | 28.239 | 2.884 |
| Under-correlated BeH2, combined | 1,400,000 | 69.789 | 69.455 | 5.059 |
| Under-correlated LiH, combined | 1,030,000 | 53.392 | 52.200 | 3.280 |

There are 16 compact and 8 natural attempts per cell. The declared auto
arm obtains 56/96 points within 1.6 mHa compared with 21/96 legacy and
18/96 unknown-noise auto. All 95 correctly modelled bounded frozen-quotient
intervals in declared auto cover their exact quotient; one endpoint is
point-only. The unknown arm's intervals are not used for ideal coverage.
These methods have distinct point targets (a measured pencil root versus
a frozen direction), and the comparison is descriptive against the
declared bank, not an unrestricted physical ground-state certificate.

The declared policy improves seven of eight median bank errors, not all
eight. Under the ideal low-budget natural BeH2 case direct legacy remains
slightly better; lack of noise declarations also forfeits the splitting
and calibration gains. These fresh integration results do not justify
removing the legacy choice, loosening model guards or claiming general
chemical accuracy. The earlier [PR #202 campaign](CALIBRATED_READOUT.md)
motivates the fixed policy; this screen does not tune it.

The [checker](../../benchmarks/check_auto_sampled_validation.py) audits
the dispatch rules, stage seeds and accounting, exact frozen directions,
target scopes and summary. The source-bound producer supports complete
joint-histogram simulator replay at fixed seed. The second clean-worktree
execution reproduced the decompressed record byte for byte (SHA-256
`4d2a83ef78888d37f3ce88574c2f19f181825451b11c339f1085a46bc034604a`).

## Why auto is opt-in

The screen above ran at source `2629572`, when auto was briefly the
default; its `unknown_auto` arm is what a caller without noise declarations
would have received. That arm reached 1.6 mHa in 18/96 attempts against
21/96 for legacy, and on ideal natural BeH2 its median discrepancy was
7.684 mHa against 1.769 mHa (0/8 versus 4/8 within tolerance). The
[PR #202 declaration](calibrated_readout_validation_declaration.json)
fixed the rule "no default shift absent matched-cost benefits with no new
failures", and this is a new failure. The gains above (56/96) come from
explicit noise declarations, which already require `auto_options`. Auto
also changes the estimand and result shape (`outcome.energies` is empty),
so existing calls keep the legacy contract. Revisit the default only with
a fresh preregistered comparison that meets that rule.
