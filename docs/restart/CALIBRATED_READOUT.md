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
Set `require_product=True` in the histogram constructor to abstain if the
pairwise diagnostic detects a violation (the mismatch screen intentionally
fits marginals for diagnostic comparison).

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
prototype. `acquire_readout_ritz` checks both caps against the pencil's
entry words before drawing the pilot (`split_capacity`), so an oversized
split fails without spending shots. This is optimal for the **fitted regularized proxy and fixed
counts**, not an oracle optimum or a global grouping optimum.

Alternate splitting with covariance-aware Neyman allocation: reserve each
setting a minimum and one quarter of extra shots for coefficient-range
protection, using the inflated inverse-score widths. All fitted coefficients,
counts, calibration and prior provenance are frozen before the independent
measurement. The joint allocation/overlap design is heuristic, not globally
optimal. Split optimization can increase finite-sample ranges, and bias
envelopes include absolute values of the signed coefficients.

## Confidence and Ritz inference

Bound the true alpha/beta simultaneously using two-sided
empirical-Bernstein and Hoeffding bounds with split confidence budgets. If
these hold, the expected fitted score at a true bit differs from its ideal
value by at most 2 times the appropriate calibration radius divided by the
fitted determinant. Bound a parity's calibration bias by the product of
one plus those errors minus one. Sum absolute signed coefficients times these
bounds. This protects against finite calibration error without treating a
delta approximation as coverage.

The independent measurement contribution is a simultaneous Hoeffding
rectangle using the actual a priori inverse-score widths and physical
group counts. The opt-in `confidence_bound="bernstein"` uses the covariance
of the entire corrected signed score in each group in a two-sided
empirical-Bernstein radius. It takes the smaller of a half-budget Hoeffding
rectangle and the sum of groupwise half-budget Bernstein radii (the
confidence spending makes this minimum valid); neither is assumed
independent. Calibration and gate envelopes are unchanged. Optional anytime mode uses groupwise spending over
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
    provider.reference_identity, seed=10, zero_hist=zero_hist, one_hist=one_hist,
    require_product=True)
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

## Completed preregistered screen (2026-12-06)

The [result record](calibrated_readout_validation_results.json.gz) is bound
to result-free source `cdf8d13e05c42146bed6ff640b88cdccde5eb3fb`.
All 300 pilot families and 1,500 arms completed, with 465,641,200 simulated
physical shots counting each common pilot/calibration once. All calibrated
arms charged two calibration experiments (10% of each total budget in this
campaign), including their uncertainty. There were 1,453 bounded endpoints,
34 point-only diagnostics and 13 denominator abstentions. Of the bounded
endpoints, 1,185 had a declared **ideal target** under the valid simulated
product model and gate envelope: all 1,185 covered their exact frozen
quotient. No ideal-coverage claim is made for unmitigated noisy arms or
the deliberately correlated assignment cell. All 128 distinct pilot
observations with a valid ideal-target full-span interval covered their
exact bank root (the record lists 512 arm entries because arms share
pilots; these are not independent coverage trials). The other
pilot intervals either abstain or have a different scope.

### P0: less validation, more effective independent endpoints

Median absolute error relative to the exact declared bank root, in mHa
(16 fresh families per ideal cell; point error follows the selected
direction, not the full-space ground state):

| Molecular preparation | Shots/arm | 20% + range | 10% + range | 10% + protected | 10% + split/protected | Direct raw/protected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BeH2 original | 140,000 | 9.566 | 10.652 | 4.707 | 3.813 | 4.982 |
| BeH2 original | 1,400,000 | 2.427 | 2.851 | 1.472 | 1.362 | 4.745 |
| BeH2 under-correlated | 140,000 | 25.512 | 22.238 | 8.268 | 3.079 | 4.970 |
| BeH2 under-correlated | 1,400,000 | 8.254 | 4.147 | 2.382 | 1.893 | 3.641 |
| LiH under-correlated | 103,000 | 5.816 | 6.069 | 3.712 | 1.548 | 4.875 |
| LiH under-correlated | 1,030,000 | 2.161 | 2.307 | 0.648 | 0.539 | 0.690 |

Protected recentered endpoints with a 10% cap beat the 20%-range baseline
in all six cells, with or without splitting. Reducing validation alone
does not always help. Validation spend halves in the five cells with
distinct challengers (e.g. 28k to 14k at low-budget BeH2); the high-budget
LiH median is zero for both. The split arm's median fitted covariance
proxy is 5.7%--27.3% of the assigned proxy at the same endpoint counts.
It resolves all 96 endpoints and reaches 1.6 mHa in 49/96, compared with
15/96 for the 20%-range baseline and 34/96 for direct raw/protected.
The sample size is descriptive; interval widths are still 122--787 mHa
at the medians. The improvement includes changed contrast/selection and
recenter rules shared by the new design; it is not a replay or isolated
causal comparison with PR #201's different protocol.

### P1: calibrated asymmetric assignment and combined gate noise

Noisy cells compare the same total physical budgets, including calibration.
The independent assignment probabilities vary across qubits (1--2% 0→1;
2.5--3.5% 1→0). Combined noise adds 0.1% local and 0.3% two-qubit native
Pauli error probability with routing multiplier 2. Preparation is ideal.
Natural banks use the intentionally under-correlated reference.

| System / noise | Shots/arm | No mitigation | Calibrated range | Calibrated protected | Calibrated split/protected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact LiH / assignment | 208,000 | 27.513 | 1.158 | 1.050 | 0.807 |
| Compact BeH2 / assignment | 200,000 | 26.014 | 0.495 | 0.621 | 0.588 |
| Compact LiH / combined | 208,000 | 31.196 | 3.960 | 4.428 | 5.211 |
| Compact BeH2 / combined | 200,000 | 28.575 | 2.833 | 2.861 | 4.275 |
| Natural BeH2 / assignment | 140,000 | 94.097 | 27.643 | 14.386 | 16.477 |
| Natural BeH2 / assignment | 1,400,000 | 68.609 | 8.827 | 4.527 | 2.381 |
| Natural BeH2 / combined | 140,000 | 85.974 | 8.871 | 9.832 | 9.667 |
| Natural BeH2 / combined | 1,400,000 | 68.665 | 7.462 | 4.407 | 5.120 |
| Natural LiH / combined | 1,030,000 | 51.534 | 2.227 | 4.083 | 5.129 |

Each compact row has 32 families; each natural row 12. Errors are
conditional on available diagnostic or bounded points; missing points
remain failures in the all-attempt 1.6 mHa count. The calibrated split
assignment-only compact arms reach 30/32 (LiH) and 31/32 (BeH2) within
1.6 mHa, versus 0/32 without mitigation. The natural assignment-only
high-budget BeH2 split achieves 4/12 within tolerance versus 0/12
unmitigated. At the low natural budget the split arm returns 11/12
assignment and 12/12 combined diagnostic points, **none with a
resolved denominator rectangle**; the corresponding point-only errors
are not certified. For the high natural BeH2 split arms, median quotient
interval widths are 2.46 Ha (assignment) and 5.70 Ha (combined).

Calibration uncertainty is material: it accounts for median 31.6% of
the propagated fixed-direction variance in calibrated protected compact
LiH under assignment noise, and 52.5% in compact BeH2. Reducing shot
variance alone leaves this shared calibration component. Under the
combined model covariance-optimal signed coefficients can amplify
systematic setting-dependent gate bias: despite a smaller fitted variance
proxy, splitting is worse than assigned calibrated range or protected
evaluation in several cells. The declared matched-cost default criterion
is therefore not met uniformly.

The deliberate 2% correlated flip of the first two output bits was
flagged in all 16 calibration families, versus no flags in the 188
product-channel noisy families. This is a useful mismatch diagnostic, not
proof that the product model holds on general devices. The correlated
cell's split median error (11.753 mHa) is worse than its assigned
calibrated protected arm (4.804 mHa); no ideal-target coverage is claimed.

**Research decision.** The P0/P1 algorithms and matched-shot simulated
validation are implemented. Keep the new workflow opt-in; use calibrated
protected/split as a promising ideal/assignment-only candidate and
assigned calibration as a robust comparator under gate noise. Bias-aware
grouping/splitting, tighter calibration/denominator bounds, and hardware
calibration with drift/correlation checks remain scientific follow-ups.
The subsequently implemented [bias-aware split](BIAS_AWARE_SPLITTING.md)
penalizes a declared setting-specific gate envelope and remains opt-in;
grouping and real-device calibration remain separate research questions.
No uniform quantum advantage, hardware validation or default replacement
is inferred from these small tests.

The [checker](../../benchmarks/check_calibrated_readout_validation.py)
validates the source and stage census, exact frozen targets, plan
commitments, covariance decomposition, interval/selection algebra, and
physical calibration/measurement costs. The compact record omits raw
histograms and individual split coefficients; the pinned producer supports
full simulator replay.
The full 300-family independent clean-worktree replay produced identical
decompressed result bytes, SHA-256
`98b2dfa1f6675cc8e1dc1a3a260ed352fc920e268098dc228c0a491fba3160f0`.

The covariance-sensitive Bernstein bound and product-rejection guard were
added after freezing this first record. The
[fresh supplemental bound declaration](calibrated_readout_bernstein_declaration.json)
compares both bounds at identical frozen endpoint shots, not by reusing or
retuning the primary campaign. The guard has a separate toy regression.

### Supplemental covariance-sensitive confidence comparison

The result-free source `a538df65c1bba96dde7f729f0983d8e95a884ff4` fixes a
fresh 152-family comparison ([record](calibrated_readout_bernstein_results.json.gz)).
Both bounds consume the **same** independently measured endpoint, for
59,712,000 physical simulated shots including calibration; the alternate
bound incurs no additional shots. All 151 jointly bounded pairs cover
their exact frozen quotients under both constructions. One family has
neither bound. This is descriptive coverage, not a calibrated power test.

| Cell | Jointly bounded | Median Bernstein / original Hoeffding width | Narrower pairs |
| --- | ---: | ---: | ---: |
| Compact LiH / assignment | 32 | 0.943 | 32 |
| Compact BeH2 / assignment | 32 | 0.869 | 32 |
| Compact LiH / combined | 32 | 0.957 | 32 |
| Compact BeH2 / combined | 32 | 0.896 | 32 |
| Natural BeH2 / assignment, 1.4M shots | 11 | 1.028 | 0 |
| Natural BeH2 / combined, 1.4M shots | 12 | 1.024 | 0 |

The covariance-aware correction reduces compact median widths by 4.3--13.1%
without changing the point, covariance or shots. In natural banks the
sum of per-group Bernstein radii and the half-budget Hoeffding comparator
cannot beat the simpler original total-budget Hoeffding bound. Calibration
and gate envelopes still dominate wide intervals. Keep both bounds opt-in;
choose the confidence construction before the independent endpoint rather
than take an unbudgeted minimum after observing it. The opt-in
[automatic policy](AUTO_SAMPLED.md) makes that choice before sampling,
using Bernstein only at the compact sizes studied here.

The [supplement checker](../../benchmarks/check_calibrated_readout_bernstein_validation.py)
verifies exact target, shared histogram identity, covariance equality, budget,
interval arithmetic and the source-bound comparison. It does not recover
the group variance terms without replay.
The complete second clean-worktree execution reproduced the decompressed
record byte for byte, SHA-256
`a1d0b5aebb0256bc06fdf067233eb82e6ac076a878b4fb63b498a37625b22e5d`.
