# Finite-shot scientific validation

**Date:** 2026-12-01. Scientific main: `bef71a4975acf26926d3278cd847dfc4648874f3`
(merged PR #196). The independent acquisition declaration and producer were
published before evaluation at `81c25ef3da6a0f340b9d476175774c617e0175b7`
in PR #198. All experiments use ideal, unbiased joint measurements;
the exact target is assessed outside sampled inference. No hardware or
quantum-advantage claim follows.

## Complete paired PRD grid

The new frozen-grid campaign completed **180/180** cells: three physical
systems, three predeclared shot budgets, twenty seeds each. This is fresh
ideal-shot regeneration using the same frozen bases and static QWC design,
not replay of missing historical seed files. Total physical shots:
66,600,000 across 193,860 setting invocations; all five arms share each
cell's histogram, so their costs are not multiplied by five. The audit
checked every histogram count, provenance, basis digest, arm status,
error and recorded bootstrap quantiles against the exact assessment.

Median absolute error relative to the exact physical ground energy:

| Frozen bank | 10k shots (mHa) | 100k shots (mHa) | 1M shots (mHa) | At 1M: raw nominal 95% span inclusion / 20 | At 1M: below exact ground / 20 |
|---|---:|---:|---:|---:|---:|
| Stretched H4 | 289.00 | 58.38 | 8.33 | 16 | 10 |
| 2x2 Hubbard | 704.31 | 70.00 | 34.38 | 17 | 11 |
| Stretched H2O | 3,127.15 | 1,057.94 | 222.19 | 0 | 20 |

Raw, nearest-correlation repaired, fixed-rotation and combined point
estimates agree to within 2e-13 Ha in every cell. Each solved 180/180 and
only one cell reached 1.6 mHa ground accuracy (H4, 1M shots). Raw and repair
produced all 180 bootstrap intervals; rotation and the combination each
produced only 161/180. The raw point fell below the exact ground energy
in 150/180 cells. These are finite-shot generalized eigensolver estimates,
not variational upper bounds. H2O raw intervals missed the exact span root
in all 60 cells; this 16-draw comparison is exploratory, not the
confirmatory compact-model coverage study below.

The 10 mHa constrained ratio returned a point in only 21/180 cells
(all twenty H4 1M cells, one Hubbard 1M cell). The remaining 159 did not
return an accepted solution; failure is not a proof of infeasibility.
H4 1M ratio median ground error was 21.92 mHa versus 8.33 mHa raw; none
of the 21 successful ratio points reached chemical accuracy. The one
Hubbard accepted point had 5,094.95 mHa absolute error and no completed
bootstrap. The fixed error-budget ratio is not ready as a default.

For the 1M-shot H2O stratum, principal-block median ground error was
56.14 mHa (a distinct, restricted-span target); the approximate Gaussian
posterior median point error was 409.45 mHa and all twenty posterior
intervals missed the full exact span root. Neither is certified.
The compact index retains all failed and successful arms and the
comparators, exact span/ground assessments and per-receipt SHA-256 digests.
The separately delivered raw archive retains the joint histogram receipts.

## Independent coverage and adaptive acquisition

All **608/608** declared attempts completed: 512 compact calibration and 96
larger natural-rank stress attempts. Total confirmed physical-shot count was
37,757,568 (one count per arm's acquisition, not per Pauli word); 1,659 measured
solves and 92,352 bootstrap solves. The receipt audit verified the declared
seed census, source hashes, costs, paired pilot identities and stop guards.
No attempts were excluded. The exact projected target is not the full-space
ground energy. Configuration and limitations are frozen in the
[declaration](finite_shot_validation_declaration.json).

The compact cells use a pair-CI preparation in a 4-qubit active space, with
128 outer acquisitions and 64 bootstrap draws per measured look. The
primary, one-sided exact binomial undercoverage test uses the terminal
schedule-adjusted nominal 95% interval; all attempts are the denominator
(including any missing interval). Under Bonferroni alpha=0.0125 per cell,
115 or fewer inclusions out of 128 would reject, with 95.74% power at true
coverage 0.85.

| Compact bank | Policy | Covered / 128 | Exact 95% binomial CI | Lower-tail p | Median shots | True / false precision stops |
|---|---|---:|---|---:|---:|---:|
| LiH | Targeted raw + sector CV | 125 | [0.933, 0.995] | 0.9574 | 106,496 | 39 / 9 |
| LiH | Targeted PSD repair | 127 | [0.957, 1.000] | 0.9986 | 26,624 | 100 / 28 |
| BeH2 | Targeted raw + sector CV | 124 | [0.922, 0.991] | 0.8873 | 40,960 | 18 / 9 |
| BeH2 | Targeted PSD repair | 126 | [0.945, 0.998] | 0.9891 | 40,960 | 120 / 8 |

**No compact cell rejected nominal coverage.** This does not certify
calibration beyond these cases or establish nominal coverage exactly;
the schedule-adjusted bootstrap intervals are heuristic and often wide.
Across compact cells, 331 attempts declared target met, but only 277 were
within 1.6 mHa of the exact projected root. Thus 54/331 (16.3%) of declared
precision stops did not achieve that actual error tolerance. The target is
estimated standard error, not an error certificate. Repair and raw+CV arms
differ in both estimator and CV allocation; this comparison does not
isolate the causal effect of PSD repair.

The time-uniform bound was available at 1,369 compact measured looks, with
zero observed misses; its median total width was 19.18 Ha and minimum width
1.529 Ha. Those widths are far from chemical accuracy. The conditional
analytic validity claim is not a hardware guarantee, and the measured looks
are correlated, not independent coverage trials.

## Natural weak overlap directions

The larger references are prepared by diagonalizing only a five-determinant
closed-shell pair-transfer subspace, not the full sector. The bank is I
plus the unscaled Z operators on the first two virtual alpha spin orbitals;
the weak direction arises from small variational pair-transfer amplitudes.
Exact normalized overlap condition numbers are 59,478.91 (10-qubit
stretched LiH) and 5,921.24 (12-qubit stretched BeH2). There is no engineered
mixing or cutoff close to a selected eigenvalue. Both satisfy the frozen
natural-stress eligibility criterion (condition >=1000).

Each row below has 16 matched-seed attempts and three looks. All exhausted
the schedule, so none reported target met and zero false stops is not
evidence of successful precision acquisition.

| Bank | Allocation | Median abs. error (mHa) | P90 abs. error (mHa) | Rank changed / 16 | Reduced terminal rank / 16 | Shots per attempt |
|---|---|---:|---:|---:|---:|---:|
| LiH | Targeted CV | 300.67 | 169,173.57 | 13 | 3 | 103,000 |
| LiH | Uniform CV | 0.79 | 3.82 | 0 | 16 | 103,000 |
| LiH | Anytime-width guarded CV | 2.22 | 18,051.43 | 6 | 10 | 103,000 |
| BeH2 | Targeted CV | 3,224.07 | 16,192.39 | 16 | 0 | 140,000 |
| BeH2 | Uniform CV | 6.86 | 11.24 | 1 | 15 | 140,000 |
| BeH2 | Anytime-width guarded CV | 1,282.71 | 13,831.51 | 16 | 0 | 140,000 |

No anytime interval was resolved at any of the 288 natural-bank looks.
Targeting the weakest overlap direction often recovers rank, yet creates
catastrophic energy outliers as noisy Hamiltonian matrix entries are
amplified in the weak mode. Uniform allocation often stays in a numerically
stable reduced span; its apparently small error is **not** certification
of the full target. The guarded policy abstains as intended. No shot-cost
advantage is demonstrated at matched accuracy.

## Post-hoc regularization diagnostic

All 96 larger-bank trajectories were replayed from their recorded settings,
counts and simulator seeds. All 288 regenerated observation identities
matched; terminal raw Ritz points reproduced. This same-data diagnostic
used no additional physical simulated shots (the experiment is not a new
independent evaluation). The producer and original receipt hashes are
bound in [the diagnostic record](finite_shot_stress_posthoc.json.gz).
The outcome metric is error against the full exact declared-span root,
without treating a reduced solve as certification.

| Targeted data | Raw | Modewise noise truncate | Modewise ridge | Fixed tau=0.01 truncate |
|---|---:|---:|---:|---:|
| LiH median abs. error, mHa | 300.67 | 3.10 | 18.56 | 3.10 |
| BeH2 median abs. error, mHa | 3,224.07 | 3,224.07 | 61.68 | 6.05 |

The modewise noise floor did not generalize from LiH to BeH2, and ridge
retained all three directions while leaving substantial failure tails.
The fixed 0.01 cutoff stabilizes both cases only by discarding a direction
(zero full-rank solves in these cells). It is not a prospectively validated
policy, cannot certify the full-span root, and is deliberately **not** made
the default. The current full-rank guard and explicit abstention remain.

## Research decision

The finite-shot framework is operational, but scientific validation exposes
two limitations: estimated SE cannot certify absolute error, and resolving
an overlap mode alone can be counterproductive when the Hamiltonian in that
direction is still poorly measured. The next implementation should consider
joint numerator/denominator risk for weak directions, separate
rank-truncated diagnostic estimates from full-span certification, and
prospectively compare an energy-shifted confidence bound and independently
evaluated Ritz direction. Any new policy needs a new declaration and fresh
seeds; do not retune the completed campaign.
