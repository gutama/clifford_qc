# Independent evaluation of frozen Ritz directions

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
endpoints are also available through `plan_direction_evaluation`. All plans
bind provider, pilot, coefficients, settings, counts, and prior observations.
No default estimator is changed.

The [declared experiment](frozen_direction_validation_declaration.json) compares
four matched-budget arms on the previous four molecular preparations.
The anchor is the predeclared I generator, not chosen using exact energy.
For these particular pair-CI preparations the anchor's exact quotient
already agrees with the exact full declared span root; this is an important
case-specific limitation, not a claim that an arbitrary reference is good.

Evaluate error as three signed terms: measured minus exact frozen quotient,
exact frozen quotient minus exact selected-span minimum, and exact selected
span minimum minus exact full-bank root. Only the first term can be removed
by an independent measurement of a fixed vector. A portfolio also changes
the selected direction, potentially reducing the last two terms at the
expense of a validation batch.
