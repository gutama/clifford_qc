# Calibrated readout, shared covariance, and independent Ritz endpoints

This opt-in path combines the [discarded direction contrasts](DIRECTION_CONTRASTS.md)
with readout-error mitigation. Existing ideal-shot acquisition defaults and
historical receipt identities are unchanged.

## Calibration and score model

Prepare all-zero and all-one patterns separately; measure each register
jointly. `ReadoutCalibration.from_histograms` estimates alpha_q = P(1|0)
and beta_q = P(0|1). It binds the counts to the reference and an independent
calibration seed, charges two circuits' physical shots (not n times that
cost), and rejects a poorly resolved assignment determinant.

For reported z in {-1,+1}, the inverse-channel score is
`phi_q(z) = (z - beta_q + alpha_q)/(1-alpha_q-beta_q)`.
The signed product over a compiled Pauli readout's positions is unbiased for
the pre-assignment parity when the stationary independent product channel is
known. Scores may exceed [-1,1]; do not clip them or synthesize integer
histogram counts. Fitted finite calibration may introduce bias.
The diagnostic `diagnose_product_calibration` flags detectable pairwise
correlation on the two calibration patterns but cannot establish independence
on untested inputs, absence of higher-order correlations, or no drift.
Calibration preparation is assumed accurate. Correlated assignment and
state-preparation errors require a richer model and new validation.

From each real joint histogram compute all corrected-score means, covariance,
and gradients with respect to fitted alpha/beta. If X_g is a target's vector
of per-group coefficients, then shot covariance for the entire target family
is sum_g X_g^T C_g X_g / N_g. Calibration covariance is
`J^T Sigma_cal J`, where J is the sum of the per-group derivatives and
Sigma_cal is the diagonal binomial plug-in covariance. Summing derivatives
**before** taking the covariance retains correlations between settings and
the H/S blocks. Delta-method covariance is a diagnostic, not a confidence
bound or a selection-adjusted variance for the measured Ritz minimum.

## Overlapping readout coefficient splitting and resource allocation

The existing weighted Clifford grouping supplies its assigned and additional
readable words. For each target, optimize signed coefficients across all
compatible settings subject to their per-word sum equaling the exact operator
coefficient. At fixed counts, minimize the ridge-stabilized quadratic sum of
within-setting score covariance over counts plus shared calibration
covariance; the word-indexed dual with a Woodbury low-rank update solves this
convex problem without a dense matrix over all alternate readers. Report the
assigned and optimized values of that same proxy. There is an explicit
2,048 active-word and declared alternate-reader cap on this dense dual
prototype. This is optimal for the **fitted regularized proxy and fixed
counts**, not an oracle optimum or a global grouping optimum.

Alternate splitting with covariance-aware Neyman allocation: reserve each
setting a minimum and one quarter of extra shots for coefficient-range
protection, using the inflated inverse-score widths. All fitted coefficients,
counts, calibration and prior provenance are frozen before the independent
measurement. The joint allocation/overlap design is heuristic, not globally
optimal. Split optimization can increase finite-sample ranges, and bias
envelopes include absolute values of the signed coefficients.

## Confidence and Ritz inference

Bound the true alpha/beta simultaneously using independent two-sided
empirical-Bernstein and Hoeffding bounds with split confidence budgets. If
these hold, the expected fitted score at a true bit differs from its ideal
value by at most 2 times the appropriate calibration radius divided by the
fitted determinant. Bound a parity's calibration bias by the product of
one plus those errors minus one. Sum absolute signed coefficients times these
bounds. This protects against finite calibration error without treating a
delta approximation as coverage.

The independent measurement contribution is a simultaneous Hoeffding
rectangle using the actual a priori inverse-score widths and physical
group counts. Optional anytime mode uses groupwise spending over
`t(t+1)` for fixed splits along cumulative IID streams; counts may change,
but splits may not be refit on those streams. Allocate the total failure
budget between calibration and measurement once. The bound is unconditional
over calibration and independent measurement draws under the declared
model; it does not imply 95% coverage conditional on accepting a calibration
or denominator. Whole-matrix entry rectangles transfer to full-span root
intervals through a positive-overlap guard and min-max. Abstain on unresolved
overlap. No physical full-sector ground-state claim follows.

Readout correction cannot remove gate, preparation or model-mismatch bias.
Without an externally justified bias envelope, the estimands are
setting-weighted pre-readout values, which may not form a consistent
physical pencil when gates are noisy. `depolarizing_gate_bias` constructs
a conservative no-Pauli-error envelope from declared independent native
gate error rates. Only when the envelope and assignment model are both
valid may the bounds target the ideal operator pencil. For uncalibrated
data the envelope is meaningful only if assignment is ideal. Confidence
intervals are often much wider than chemical accuracy.

## Use

```python
from clifford_qc.measurement import ReadoutCalibration, depolarizing_gate_bias
from clifford_qc.subspace import acquire_readout_ritz, JointRiskPolicy

# Provider uses genuine joint observations; calibration histograms must
# come from the same output-qubit mapping and stationary device.
cal = ReadoutCalibration.from_histograms(
    provider.reference_identity, seed=10, zero_hist=zero_hist, one_hist=one_hist)
result = acquire_readout_ritz(
    provider, cal, total_budget=200_000,
    pilot_seed=11, validation_seed=12, endpoint_seed=13,
    joint_risk=JointRiskPolicy(.1),
    validation_fraction=.10, endpoint_allocation="protected", split=True,
)
```

The full-budget workflow charges calibration, a complete pilot, at most
10% validation, and an untouched endpoint. Halve the former 20% validation
cap; skip validation for identical candidates or insufficient shot floor.
Compare corrected residual contrasts against the joint-risk incumbent, not
an external accurate anchor. Use total propagated delta covariance and a
denominator SE guard for the **heuristic** selection. A separate rigorous
contrast interval is supplied only if its denominator rectangles resolve.
Recenter the selected fixed direction using validation data, without
refitting the vector. Spend saved shots on the covariance-aware protected
endpoint. An endpoint with only a positive SE guard reports `point_only`,
not a confidence-certified result; `denominator_unresolved` abstains.
The frozen quotient's interval requires its lower denominator bound to
exceed the floor. The three seeds must be distinct from calibration.

For full-pencil inference independently plan `session.entry_functionals()`
using `readout_moments` and `plan_readout_measurement`, and call
`evaluate_calibrated_pencil` with a fresh observation. Use
`confidence_mode="anytime"` when maintaining cumulative fixed-split streams,
and `recount_readout_plan` to update cumulative counts.

The [declaration](calibrated_readout_validation_declaration.json) fixes
fresh low/high budget ideal endpoint tests and noisy molecular comparisons:
asymmetric heterogeneous assignment, combined native gate depolarization,
and an explicit correlated-assignment model violation. All calibration
costs count. The native Clifford Pauli-error simulator propagates independent
errors as XOR masks through the remaining gates and reproduces the
small-system density-matrix simulator without storing a dense density.
