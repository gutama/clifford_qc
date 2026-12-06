# Independent evaluation of frozen Ritz directions

See the subsequent [covariance-aware discarded-direction contrasts](DIRECTION_CONTRASTS.md)
for anchor-free challengers and a separately declared matched-shot screen.

The joint-risk screen reduced the tails of measured Ritz errors but could
exclude directions with genuine energy improvement. Independently measuring a
fixed direction avoids using the same data to optimize and estimate its
Rayleigh quotient. This does **not**, on its own, repair restriction bias.

The opt-in API uses only sampled pilot histograms and the coefficient-only
bank. It freezes raw and joint-screened Ritz ground directions, and optionally
a predeclared anchor generator. Invalid selections are reported unavailable.
For each vector c, normalize using its measured pilot overlap and set the
shift a to its pilot quotient. Compile the real word functionals
`R = c†(H-aS)c` and `D = c†Sc`; evaluate on independent histograms:

`E(c) = a + R/D`.

Merging Pauli coefficients before measuring the residual removes cancellation
between the numerator and denominator due to a large energy offset. Apply
Hoeffding rectangles to R and D (Bonferroni across both and across the family
if evaluating multiple directions). Refuse a ratio unless the lower
denominator endpoint exceeds the fixed floor. The four rectangle corners
bound the quotient. Covariance-aware delta variance is diagnostic only.
These are fixed-direction conditional intervals under fresh IID unbiased
bounded shots; neither the independence of hardware shots nor a ground-state
claim follows from metadata.

```python
from clifford_qc.subspace import (
    JointRiskPolicy, freeze_ritz_directions, plan_direction_validation,
    plan_validated_direction, evaluate_directions,
)

# provider is an existing SampledProjectedProvider
pilot = provider.reference.sample(provider.plan.settings, 500, seed=11)
family = freeze_ritz_directions(provider, pilot, joint_risk=JointRiskPolicy(.1),
                               anchor_index=0)
validation = plan_direction_validation(provider, family, pilot, 200 * len(provider.plan.settings))
obs = provider.reference.sample(validation.settings, validation.counts, seed=12)
checked, final = plan_validated_direction(
    provider, family, pilot, validation, obs, 300 * len(provider.plan.settings))
if final is not None:
    fresh = provider.reference.sample(final.settings, final.counts, seed=13)
    result = evaluate_directions(final, fresh)
```

Validation uses a simultaneous family of intervals and selects the resolved
candidate with the smallest upper endpoint, breaking ties by label. This
selection is frozen before the last batch. The final endpoint refuses the
pilot and validation seeds and observation identities and evaluates one
direction only. It does not reselect the direction. Direct single-candidate
endpoints are also available through `plan_direction_evaluation` (one label,
as a string or a one-element sequence). All plans bind provider, pilot,
coefficients, settings, counts, and prior observations. No default
estimator is changed.

New plans split shots with `allocation="range"`: each setting gets shots in
proportion to its coefficient range, the split that minimizes the reported
Hoeffding radii. `"ratio"` (pilot variances) and `"uniform"` reproduce the
screen below. Validation merges candidates whose shift, residual and
denominator agree to `1e-9` of their scale. A joint screen that kept the raw
direction is then validated once, under the first label (`plan.merged` lists
the aliases), so rounding cannot pick the winner and no Bonferroni share is
spent on a duplicate; `merge_identical=False` keeps every label. A validation
winner whose quotient is exact gets a zero-shot final plan. Families, plans
and their compiled settings pickle, and compare and hash by identity.

The [declared experiment](frozen_direction_validation_declaration.json) compares
four matched-budget arms on the previous four molecular preparations.
The anchor is the predeclared I generator, not chosen using exact energy.
For these particular pair-CI preparations the anchor's exact quotient
already agrees with the exact full declared span root; this is an important
case-specific limitation, not a claim that an arbitrary reference is good.

Evaluate error as three signed terms: measured minus exact frozen quotient,
exact frozen quotient minus exact selected-span minimum, and exact selected
span minimum minus exact full-bank root. Independent measurement of a fixed
vector removes the data-reuse effect from the first term; finite-shot ratio
error itself remains. A portfolio also changes
the selected direction, potentially reducing the last two terms at the
expense of a validation batch.

## Completed matched-budget screen (2026-12-05)

The [result record](frozen_direction_validation_results.json.gz) is bound to
the result-free scientific commit `2771c84f0ec131b7d89d827133ca2ed90080611c`.
All 160 independent pilot families (640 arm attempts) completed. Every arm
used its declared budget, for 219,738,240 physical simulated shots after
counting the common pilot once per family. The independent fixed-direction
interval covered the exact quotient in 631/631 resolved arms (631/640 of
all attempts); the nine unresolved denominators were raw natural BeH2.
Intervals are conservative, not tight calibration results or full-bank
coverage guarantees. Errors below use the exact declared bank root, not
an unrestricted molecular ground energy.

Natural BeH2, 32 pilot families per budget, all errors in mHa:

| Shots/arm | Arm | Median span exclusion | Median fixed-direction gap | Median independent absolute quotient error | Median absolute bank error | p90 bank error | Within 1.6 (all 32) | Resolved |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 140,000 | Raw | 0.149 | 0.977 | 5.340 | 4.894 | 9.729 | 5 | 30 |
| 140,000 | Joint | 23.866 | 23.866 | 3.533 | 22.624 | 29.901 | 0 | 32 |
| 140,000 | Anchor | 0 | 0 | 5.060 | 5.060 | 13.074 | 3 | 32 |
| 140,000 | Portfolio | 0.149 | 0.740 | 4.690 | 9.048 | 29.558 | 3 | 32 |
| 1,400,000 | Raw | 0 | 0.320 | 1.705 | 1.514 | 6.449 | 13 | 25 |
| 1,400,000 | Joint | 0.149 | 0.217 | 1.097 | 1.007 | 3.130 | 24 | 32 |
| 1,400,000 | Anchor | 0 | 0 | 1.633 | 1.633 | 3.182 | 16 | 32 |
| 1,400,000 | Portfolio | 0.149 | 0.201 | 1.807 | 1.638 | 4.761 | 16 | 32 |

Point-error summaries are conditional on resolved endpoints, gap summaries
on selected directions, and chemical-precision counts use all attempts.
The medians of different error components need not add. At the lower budget
the joint-screen exclusion dominates its independent quotient error. The
portfolio lowers the fixed-direction median gap by about 32 times relative
to joint, but chooses joint in 12/32, raw in 13/32 and anchor in 7/32; its
bank-error tail is therefore still large. Raw and anchor are useful direct
comparators, not universally safer: raw abstains on weak denominators, and
the anchor's zero selection gap is specific to these reference states.
At the higher budget joint is the strongest direct arm in this screen,
with 24/32 within 1.6 mHa, compared with 16/32 for the portfolio.

On the same resolved raw BeH2 low-budget directions, the mean signed
pilot quotient error is -2.755 mHa versus -0.443 mHa independently;
for joint it changes from +1.775 to -0.801 mHa. At the higher budget
joint changes from -0.341 to -0.102 mHa. These are descriptive paired
diagnostics, not a proof that a ratio estimator is unbiased. The median
BeH2 independent interval widths are 371--505 mHa at the lower budget
and 203--262 mHa at the higher budget, well above chemical precision.
Natural LiH shows a similar budget-dependent pattern (joint low-budget
median bank error 4.490 mHa; anchor 1.323 mHa; high-budget joint 0.508 mHa
and 31/32 near the exact bank root).

The declaration also asks for a paired comparison on jointly resolved
arms. The original summary reports each arm over its own resolved
endpoints, so the checker derives this comparison from the audited rows of
the frozen record. Median absolute error in mHa, as endpoint minus exact
frozen quotient / endpoint minus exact bank root, over the families where
all four arms resolved:

| Case | Shots per setting | Jointly resolved | Raw | Joint | Anchor | Portfolio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiH compact | 8,192 | 16/16 | 0.748 / 0.763 | 0.432 / 0.384 | 0.665 / 0.665 | 0.952 / 0.952 |
| BeH2 compact | 8,192 | 16/16 | 0.929 / 0.986 | 0.777 / 0.769 | 0.466 / 0.466 | 1.013 / 1.003 |
| LiH natural | 1,000 | 32/32 | 2.176 / 2.443 | 1.777 / 4.490 | 1.323 / 1.323 | 2.184 / 2.922 |
| BeH2 natural | 1,000 | 30/32 | 5.340 / 4.894 | 4.167 / 22.202 | 5.060 / 5.060 | 4.766 / 8.706 |
| LiH natural | 10,000 | 32/32 | 0.788 / 0.758 | 0.492 / 0.508 | 0.647 / 0.647 | 1.037 / 1.033 |
| BeH2 natural | 10,000 | 25/32 | 1.705 / 1.514 | 1.096 / 0.908 | 1.562 / 1.562 | 1.830 / 1.677 |

On natural BeH2 the jointly resolved set drops the raw arm's unresolved
denominators, so joint's lower-budget median quotient error is 4.167 mHa
here versus 3.533 mHa over its own 32 endpoints. The ranking of the four
arms on either metric matches the per-arm table above at both budgets; every
other cell resolved in all arms, so its paired and per-arm medians coincide.

The declared endpoints split shots by pilot variance, while the interval is
a range-based Hoeffding bound. Because that radius depends only on counts
and coefficient ranges, the widths a range-proportional split of the same
recorded settings and budgets would have given can be computed exactly
(holding the recorded means): median single-arm widths fall from 371--462
to 233--288 mHa at the lower natural BeH2 budget and from 203--234 to
76--91 mHa at the higher one (LiH natural: 133--147 to 61--71 mHa). The
residual radius is 1.15--2.65 times wider than necessary, growing with
budget. Denominator resolution is unchanged in every cell. All widths stay
far above chemical precision. This is a post-hoc calculation on the frozen
settings, not a rerun; the frozen producer keeps the declared allocation.

**Decision:** retain the independent endpoint as an opt-in reporting
path. Do not make the three-way portfolio the default: this fixed
20%-of-budget validation does not beat the best two-stage arm at either
BeH2 budget. A next experiment should target discarded directions without
assuming a near-exact anchor, use independent contrast-based selection
with covariance-aware spending, and assess whether the selection and
endpoint costs improve a fresh, equal-budget comparison. Do not retune
this declared comparison after observing these results.

The [checker](../../benchmarks/check_frozen_direction_validation.py) audits
the source binding, every attempt, exact span and fixed quotient, each
direction identity recomputed from its recorded coefficients, frame, shift
and functionals, stage seeds, observation exclusion, counts, interval
construction, winner and summary, and prints the paired comparison above. It does not reconstruct every measured histogram from the compact
record; the separate pinned-environment producer supports full simulator replay.
A second clean-directory execution of all 160 families under the declared
environment produced identical decompressed result bytes.
