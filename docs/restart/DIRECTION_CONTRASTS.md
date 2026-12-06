# Independent covariance-aware contrasts for discarded Ritz directions

The subsequent [calibrated endpoint workflow](CALIBRATED_READOUT.md)
reduces validation costs, adds covariance-optimal overlapping splitting,
and evaluates finite calibration and gate/readout noise.

The [frozen direction workflow](FROZEN_DIRECTIONS.md) separates measurement
error from selection and span restriction. Its three-way portfolio used
an unusually accurate reference generator as one candidate. This follow-up
needs no anchor: it uses the joint-screened Ritz direction as incumbent,
the raw numerical Ritz direction, and one-mode restorations of rejected
positive overlap modes. A restoration extends the entire admitted span by
one mode, solves that small measured pencil, and freezes its lowest Ritz
direction. Negative or numerically dead modes are never inverted.

## Contrast, allocation and inference

For each candidate, use its pilot-normalized coefficient vector and its
pilot energy shift `a_i`. Compile `R_i = c_i†(H-a_i S)c_i` and
`D_i = c_i†S c_i`. In a fresh common validation batch, estimate
`Q_i = a_i + R_i/D_i`. The paired contrast against incumbent b is
`Q_i-Q_b`, not a difference of independent energy estimates.

The delta-method variance uses the merged gradient functional

```text
G_i = R_i / Dhat_i - Rhat_i D_i / Dhat_i²
Var(Qhat_i - Qhat_b) ≈ Var(G_i - G_b).
```

Here each R and D in the functional is a linear combination of Pauli-word
means, and hats are independent validation point estimates. Grouped
histograms evaluate the variance of the merged coefficients, including
same-shot cross-covariance. Record the comparator
`Var(G_i)+Var(G_b)` (no cross-covariance) separately.

At pilot normalization `D=1, R=0`, the first-order allocation target is
`R_i-R_b`. Optimize the sum of contrast variances with a deterministic
Neyman split based on pilot histograms; protect denominator resolution by
including 0.1 times each denominator functional and allocating one quarter
of the extra shots by coefficient range. Every setting gets its minimum.
The comparison arm uses absolute-quotient range allocation.

Select the most negative `contrast + 1.645*paired_SE`, or retain the
incumbent if none is negative. This is explicitly a **heuristic** selection
score (not a multiplicity-corrected confidence bound); denominator guards
must resolve. When the incumbent is unresolved, choose the smallest
individual upper endpoint among resolved candidates, or abstain. When no
distinct challenger exists, the campaign skips validation.

A separate finite-sample simultaneous interval follows from

```text
Q_i-Q_b = a_i-a_b + (R_i-R_b)
          + R_i(1/D_i-1) - R_b(1/D_b-1).
```

Bound the linear contrast and each residual and denominator with
Bonferroni Hoeffding rectangles (3K-1 functionals for K candidates).
Bound the two remainders at rectangle corners. These intervals are
conditional on the pilot and independent IID bounded validation shots;
they do not certify the heuristic score. Opt in to `selection="bounded"`
to switch only for a negative rigorous upper endpoint. All final reported
quotients use a different fresh batch, with pilot and validation provenance
excluded. No exact state is supplied to the selection procedure and no
measurement default is changed.

```python
from clifford_qc.subspace import (
    JointRiskPolicy, freeze_discarded_directions, plan_direction_contrasts,
    plan_contrast_endpoint, evaluate_directions,
)

pilot = provider.reference.sample(provider.plan.settings, 500, seed=11)
family = freeze_discarded_directions(provider, pilot, joint_risk=JointRiskPolicy(.1))
validation = plan_direction_contrasts(provider, family, pilot, 20000)
obs = provider.reference.sample(validation.evaluation.settings,
                                validation.evaluation.counts, seed=12)
checked, final = plan_contrast_endpoint(provider, family, pilot, validation, obs, 30000)
if final is not None:
    fresh = provider.reference.sample(final.settings, final.counts, seed=13)
    result = evaluate_directions(final, fresh)
```

## Matched-shot experiment

The [declaration](direction_contrast_validation_declaration.json) fixes
224 pilot families across natural-rank LiH/BeH2, two budgets, and two
preparations. The under-correlated preparation multiplies all excited-pair
amplitudes by 0.60 and renormalizes, independently of observed energy or
measurements. No anchor is in any candidate family, including original
preparations. The exact declared bank root and exact reference energy are
assessment metadata only. These are small coefficient-only projected
problems using ideal simulated joint histograms, not hardware experiments
or full molecular ground-state certification.

## Completed results (2026-12-05)

The [source-bound result](direction_contrast_validation_results.json.gz)
comes from the result-free commit
`0f864c3976fd8de538033a3d96a068f57a23b797`. All 224 families / 1,120
attempts completed, costing 449,064,000 physical simulated shots (the pilot
counted once per family). All 1,107 resolved final quotient intervals
covered their corresponding fixed quotient. All 13 abstentions were
direct raw endpoints; none of the other arms abstained. All 338 resolved
pairwise contrast intervals covered their exact frozen-quotient differences,
but **zero** had a strictly negative upper endpoint. The heuristic switches
must not be reported as finite-sample certified improvements.

The deliberately under-correlated preparations have exact reference
energy gaps of 12.509 mHa (BeH2) and 21.545 mHa (LiH) above their respective
exact bank roots. These gaps are measured for assessment, not used for
candidate generation or selection. Their exact overlap conditions grow
from 5,921 to 15,947 and from 59,479 to 142,044, respectively.

### BeH2 (median mHa)

| Preparation | Shots/arm | Arm | Fixed-direction gap | Absolute bank error | p90 bank error | Resolved |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original | 140,000 | Raw | 0.565 | 6.425 | 20.295 | 29/32 |
| | | Joint | 23.656 | 24.992 | 34.868 | 32/32 |
| | | Absolute UCB | 0.559 | 13.660 | 30.226 | 32/32 |
| | | Range contrast | 1.080 | 13.353 | 25.736 | 32/32 |
| | | Paired contrast | 0.561 | 12.162 | 25.987 | 32/32 |
| Original | 1,400,000 | Raw | 0.281 | 2.402 | 5.091 | 28/32 |
| | | Joint | 0.220 | 2.262 | 7.372 | 32/32 |
| | | Absolute UCB | 0.234 | 2.657 | 7.117 | 32/32 |
| | | Range contrast | 0.231 | 3.027 | 5.732 | 32/32 |
| | | Paired contrast | 0.231 | 3.341 | 8.508 | 32/32 |
| Under-correlated | 140,000 | Raw | 1.608 | 13.773 | 31.934 | 23/24 |
| | | Joint | 49.879 | 49.615 | 61.171 | 24/24 |
| | | Absolute UCB | 49.879 | 47.994 | 61.603 | 24/24 |
| | | Range contrast | 4.170 | 30.105 | 58.056 | 24/24 |
| | | Paired contrast | 1.834 | 26.147 | 44.180 | 24/24 |
| Under-correlated | 1,400,000 | Raw | 0.388 | 4.091 | 11.914 | 21/24 |
| | | Joint | 49.932 | 51.155 | 54.175 | 24/24 |
| | | Absolute UCB | 49.932 | 49.208 | 53.836 | 24/24 |
| | | Range contrast | 0.342 | 7.679 | 15.854 | 24/24 |
| | | Paired contrast | 0.356 | 6.933 | 15.731 | 24/24 |

Gap summaries include every selected direction; point errors are conditional
on resolved endpoints. The 1.6 mHa counts use all attempts. The paired
contrast switches from the incumbent in 29/32 original low-budget, 22/24
under-correlated low-budget and 23/24 under-correlated high-budget attempts;
**every one of these switches lowers the exact frozen quotient**. The
range-allocation contrast switches 21/32, 14/24 and 22/24, respectively, also
all beneficial. On original high-budget BeH2, where the joint span is often
adequate, the paired arm switches twice (one beneficial) and the range arm
once, from joint to raw with a 0.040 mHa *higher* exact frozen quotient
(1/20 contrast attempts; the other 12 families had a single distinct
direction). A switch
here is a contrast decision (`challenger_selected`); an incumbent-unresolved
fallback would not count as one, and none occurred.

The median ratio of plug-in paired contrast variance to the sum of the
two marginal variances is 0.140, 0.493 and 0.488 in the three bias-dominated
BeH2 cells above. This is a same-histogram variance diagnostic (about
7.1x, 2.0x and 2.0x less variance), not an experimentally measured
unbiased MSE reduction or a shot-saving guarantee. The direct raw endpoint
still has less conditional median error in these cells, even on the
families where every arm resolves. The paired arm resolves every endpoint;
it spends one fifth of the budget on validation when directions differ.
Its median final interval widths in those cells are 312, 755 and 230 mHa,
not useful chemical-precision certificates.

On the same frozen candidate/incumbent pairs with resolved validation
estimates in both contrast arms, the allocation improvement itself is
visible (descriptive; not a separate confirmatory test):

| BeH2 preparation | Shots/arm | Matched comparisons | Median paired/range plug-in variance | Median contrast error, range → paired (mHa) |
| --- | ---: | ---: | ---: | ---: |
| Original | 140,000 | 34 | 0.316 | 8.373 → 5.301 |
| Original | 1,400,000 | 16 | 0.042 | 2.075 → 0.321 |
| Under-correlated | 140,000 | 24 | 0.287 | 10.794 → 7.744 |
| Under-correlated | 1,400,000 | 34 | 0.210 | 7.316 → 3.911 |

Unlike the paired/unpaired diagnostic, this compares two separate
validation batches with identical physical budgets and identical frozen
targets. Covariance-aware allocation improves the observed contrast error
in all four BeH2 cells, but does not guarantee the best final endpoint.

### LiH transfer check

| Preparation | Shots/arm | Joint gap (mHa) | Paired gap (mHa) | Joint bank error (mHa) | Paired bank error (mHa) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 103,000 | 4.453 | 0.202 | 6.766 | 6.167 |
| Original | 1,030,000 | 0.025 | 0.025 | 2.095 | 1.532 |
| Under-correlated | 103,000 | 88.888 | 0.235 | 90.879 | 7.258 |
| Under-correlated | 1,030,000 | 0.053 | 0.053 | 2.168 | 1.930 |

On under-correlated low-budget LiH all 24 paired switches are beneficial.
The exact fixed-direction gap drops 378-fold in median, independent of
an accurate anchor. The one-mode restoration is not always the
winner: e.g. 5 of 24 high-budget under-correlated BeH2 winners and 2 of 32
original low-budget BeH2 winners use a one-mode restoration rather than
the full raw direction.

### Decision and remaining limitation

Keep covariance-aware contrast rescue opt-in. It strongly reduces span
and direction-selection gap relative to joint and absolute-UCB selection
when joint admission is too conservative. It does not meet the declared
default-change criterion against direct raw endpoints in both lower-budget
BeH2 preparations. The evidence motivates a **separate** fresh-seed
comparison of reduced contrast-validation costs and variance-aware final
shot allocation with range protection. Do not reinterpret these results
as a confirmed matched-budget accuracy advantage over all estimators.

The [structural checker](../../benchmarks/check_direction_contrast_validation.py)
recomputes the exact selected spans/quotients, functionals, hashes, seeds,
range allocations, bounded interval construction, heuristic winner,
cost accounting and summaries. It restates the declared range split and
identical-quotient merge itself, so a later library change cannot redefine
the audit, and the producer passes the declared allocation, merge and
selection explicitly rather than inheriting library defaults. A direction
that needs no measurement is reported with a zero-shot endpoint in every
arm. The reported plug-in covariance and
pilot-variance allocations are not recoverable from the compact record
alone; they can be checked by fully replaying the pinned producer. A second
clean-worktree execution of all 224 families under the declared numerical
environment produced identical decompressed result bytes (SHA-256
`9659fac7dbfe03708241b205f93f62b9f014daad07465f204ca3575399122bab`).
