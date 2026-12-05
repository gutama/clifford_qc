# Joint Hamiltonian–overlap risk and reduced-span diagnostics

For the subsequent independent fixed-direction evaluation and selection-gap
decomposition, see [Frozen Ritz directions](FROZEN_DIRECTIONS.md).

The natural-rank validation in [PR #198](FINITE_SHOT_VALIDATION.md) showed
that resolving a weak overlap eigenvalue does not by itself resolve the
Hamiltonian divided by that eigenvalue. A noisy full-rank Ritz solve can
be much worse than an explicitly unresolved, reduced-span diagnostic.
The following opt-in method does not replace the established raw default.

```python
from clifford_qc.subspace import (
    FiniteShotPolicy, JointRiskPolicy, PrecisionAcquisitionConfig,
    joint_span_diagnostic,
)

policy = FiniteShotPolicy(
    "joint",
    joint_risk=JointRiskPolicy(max_error=0.1, sigma_multiplier=3.0),
    confidence_delta=0.05,
    confidence_centered=True,
)
config = PrecisionAcquisitionConfig(
    100, (20_000, 70_000), 0.0016,
    bootstrap_replicates=16,
    estimation=policy,
)
# provider is an existing SampledProjectedProvider
run = provider.acquire_precision(config, seed=2026120102)
```

## Joint admission score

Use the measured normalized overlap eigensystem and its largest-to-smallest
prefixes. In each numerically live candidate span, let F be its
measured-whitened coefficient frame. The measured metric is approximately
identity; the measured Ritz spectrum gives the energy center a (midpoint
of its lowest and highest roots). Transform the full joint grouped
covariance of real Hermitian coordinates of S and H to the candidate
coordinates. The two RMS Frobenius spreads are

- `sigma_S = sqrt(E ||F† deltaS F||_F²)`;
- `sigma_Ha = sqrt(E ||F† (deltaH - a deltaS) F||_F²)`.

The second spread explicitly contains the cross-block covariance of H
and S, not the independent numerator/denominator approximation. Add
one-count floors to both spreads (the coefficient magnitude times
`min(2, 2/t)` for an assigned word with t shots, conservatively propagated
through the congruence). These floors discourage admitting rare
unobserved directions merely because sample variance happens to be zero.
Combine each floor with the declared multiplier of its RMS spread to
form eS and eHa; write b for the measured smallest metric eigenvalue
minus eS. The candidate is accepted only when b>0 and

```text
risk = (eHa + max_i |measured_root_i - a| * eS) / b
risk <= max_error
```

Choose the largest admitted prefix; report every attempted rank, risk,
reason, dead generator indices, and excluded normalized overlap-mode
coefficients. These coefficients are in the reported live-generator
coordinates, not normalized physical wavefunctions. If no candidate
passes, abstain. This diagnostic uses dense covariance over 2 M² real
coordinates (quadratic in the number of matrix entries); it is designed
for compact banks, not a scalable large-bank covariance algorithm.

**The score is a heuristic admission budget, not a confidence bound.**
The plug-in covariance is conditional on the observed budgets; data-driven
span selection and the one-count floor have no calibrated coverage claim.
The exact selected reduced-span Ritz root generally differs from the
full-bank root even with noiseless observations.

## Acquisition and reporting

For a joint-risk acquisition, a reduced-span point is diagnostic only:
the full-bank energy list is empty in the unified workflow, and the
diagnostic spectrum and root are in method details. The measured
`FiniteShotAcquisition` retains the diagnostic point, with its span
scope, for advanced inspection. No bootstrap interval or precision
stop is issued for a reduced span. At full span, replay the whole
screen on every bootstrap draw; one rejected or reduced draw invalidates
the interval. The usual consecutive full-rank margin and estimated
standard-error guards remain in force.

When the joint screen excludes directions, reserve half the next
non-confidence budget for all settings, with the remainder allocated by
the stable Ritz proxy (or uniformly if no point). Do not direct all
additional shots at overlap recovery alone. This is an allocation
heuristic, not an optimal allocation or an accuracy guarantee.

## Optional energy-centered anytime bound

`anytime_pencil_interval(..., centered=True)` propagates the original
simultaneous time-uniform assigned-word Hoeffding event through H-aS,
merging the shared Pauli coefficients before taking their absolute values.
The full-span perturbation radius is
`(eHa + max|measured_root_i-a|*eS)/b` with the original simultaneous
word radii. Because the word event holds simultaneously, the measured
midpoint and the zero shift can be compared without additional error
spending. Use the tighter radius; it never widens the old bound.
The overlap margin and abstention rule are unchanged. Assumes stationary
IID unbiased bounded assigned readouts; not a device or floating-point
certificate. A full-span confidence guard remains optional and separate
from the heuristic joint-risk screen.

The preregistered [paired engineering screen](joint_span_validation_declaration.json)
uses new random seeds on the original compact and natural molecular
preparations; no result from it constitutes held-out molecular validation.

## Results of the fresh paired screen

The result-free implementation/declaration commit
`123fbf4a61e428504859cb4def25cee0e4c5af78` preceded all 192 declared
attempts. All attempts completed and the exact selected-root audit passed.
The [source-bound result](joint_span_validation_results.json.gz) retains
counts, observation identities, all measured looks, selected coefficient
frames, and independent exact assessment. The total confirmed count is
15,534,720 simulated physical shots over 534 measured and 6,739 bootstrap
solve attempts. No new hardware observations were taken.

Natural banks, 16 attempts per case and arm, same maximum shot budgets
(103,000 LiH and 140,000 BeH2):

| Bank and estimator | Full / reduced | Median abs. full-span discrepancy (mHa) | P90 full-span discrepancy (mHa) | Median abs. selected-root error (mHa) | Median selection bias (mHa) |
|---|---:|---:|---:|---:|---:|
| LiH targeted raw | 11 / 5 | 5.64 | 76,357.18 | 5.64 | 0.00 |
| LiH uniform raw | 1 / 15 | 2.29 | 4.82 | 2.30 | 0.01 |
| LiH joint targeted | 0 / 16 | 2.70 | 5.22 | 2.69 | 0.01 |
| BeH2 targeted raw | 16 / 0 | 18.25 | 13,450.53 | 18.25 | 0.00 |
| BeH2 uniform raw | 5 / 11 | 5.16 | 10.95 | 5.09 | 0.15 |
| BeH2 joint targeted | 0 / 16 | 23.73 | 31.42 | 2.96 | 23.94 |

Joint admission suppresses the extreme full-rank noise tails of targeted
raw. It does not beat uniform raw in full-span discrepancy, and in BeH2
the selected-span bias dominates. The selected roots were assessed by
forming the exact physical span of the returned coefficient directions
using the fixed pair-CI preparation, independently of measured inference.
All 32 natural joint attempts exhaust their schedule with reduced-span
diagnostics rather than full-span estimates or precision claims. All
natural full-span anytime bounds remain unresolved, including raw arms.

The compact banks retain full rank at all terminal joint points. At equal
median shot budgets, compact LiH joint and targeted raw have the same
median full-span error (1.083 mHa) and precision stops (12 true, 4 false).
Compact BeH2 joint gives 0.594 mHa (15 true, 1 false) versus targeted raw
0.343 mHa (16 true, 0 false). These small matched screens do not establish
an accuracy improvement or a reduction in the cost of a successful
full-span estimate. The optional centered confidence diagnostics substantially
reduce terminal interval widths on the compact joint arms:

| Compact joint arm | Original median width (Ha) | Centered median width (Ha) | Bounded terminal intervals | Misses |
|---|---:|---:|---:|---:|
| LiH | 8.336 | 0.790 | 16 | 0 |
| BeH2 | 11.116 | 0.479 | 16 | 0 |

The center is chosen using the same simultaneous word event; zero misses
in this small screen are not validation of a general coverage rate.
The centered widths are still orders of magnitude above chemical
precision. No default promotion or hardware claim follows. A useful
next step is independent evaluation of a frozen joint-selected direction,
with the resulting quotient target separately identified from the full-bank
root, and a prospectively tested strategy for reducing selection bias.

## Review-amended same-seed verification

The [review amendment](joint_span_validation_amendment.json) preserves the
original declaration and result by SHA-256. It rotates the remainder of
each uniform allocation tranche in the opt-in joint controller, including
multiple fallback tranches within the same look. This prevents starvation
when a round contains fewer shots than settings. Public non-joint
uncertainty helpers explicitly reject joint-selected points; only joint
acquisition performs joint-aware bootstrap reselection and scope guards.

The [reviewed result](joint_span_validation_reviewed_results.json.gz) was
produced at `f124e1681cd57716b993b3289c0daf0d260ac1d1` under the
amended Python 3.12.16 environment. All 192 attempts replayed the same
seeds, with identical scientific rows and summaries after removal of
the newly added header digest. No requests, shot budgets, observation
identities, energies, ranks, or bootstrap and confidence diagnostics
changed. The allocation schedules in this campaign did not exercise the
small-tranche starvation case; a separate regression does.

The audit binds every checkpoint row to its original header, verifies the
live frozen declarations against their historical source hashes, derives
every request and bootstrap child seed, checks each incremental budget and
requires all rounds on exhaustion, and checks both joint-risk parameters.
This rerun is not another 192 independent trials or a new preregistration.
