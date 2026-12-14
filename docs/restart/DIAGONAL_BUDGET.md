# How much pilot budget can move to the endpoint?

**A 3.92M pilot is the most promising split for water and H₄ at low
leakage.** At 16M total shots it gives water 11.08M endpoint shots and
H₄ 11.20M. Against the 7.84M pilot, mean squared loss fell 21.5% and
26.5% respectively on clean preparations, and 15.0% and 16.2% at
0.1% leakage. At 1% leakage mean loss rose about 1% on both systems.
Neither smaller pilot met the registered all-level criterion on any
molecule. Keep 7.84M as the unconditional research baseline.

On clean water the 3.92M pilot reached **7/8 bank hits in each channel**.
Halving again to 1.96M reduced stable shot SE only from 1.068 to
1.048 mHa while raising median selection error from 0.348 to 0.619 mHa.
For LiH, calibration SE already exceeds shot SE and the diagonal
constraint more than doubles the shot variance.

**Diagonal protection recovered the correct observable on the prepared
mixture.** On water at 1% leakage with a 3.92M pilot, the ordinary fit
hit the mixed target in 8/24 estimates and the protected fit in 23/24.
These counts span three channels on the same eight families. All 24
protected estimates missed the ideal bank target. An estimator can
faithfully measure a state that was prepared incorrectly.

The next experiment should directly measure and mitigate preparation
error, charging those diagnostics against the same budget. Test the
3.92M pilot as a prespecified low-leakage policy on independent families.
H₄ still missed the bank criterion at 0.1% despite lower mean loss.

## What the guard protects

At fixed direction, let E₀ denote the exact quotient on Hartree–Fock (HF), Eₚ the
original quotient on the prepared mixture and Eₓ the quotient after
redistributing coefficients. At leakage fraction p we first mix the
residual and denominator separately, then divide. The physical change
is Eₚ − E₀. The guard controls Eₓ − Eₚ. It conserves all Z-only terms
and the full within-sector matrices of both operators. Off-diagonal
terms vanish on the simulated mixtures.

The first two numeric columns are medians at 1% leakage with the 3.92M
pilot, in mHa. The maximum protected mismatch covers all 72 directions
per molecule. The variance range spans 27 medians of paired conditional
shot variance ratios, one per budget, level and gate channel. The
registered practical ceiling was 1.5× in every cell.

| System | Physical shift, absolute | Ordinary mismatch | Max protected mismatch | Protected / ordinary variance | Pass |
|---|---:|---:|---:|---:|---|
| H₂O | 4.457 | 2.944 | 1.55e-07 | 1.043–1.088 | Yes |
| H₄ | 5.616 | 4.010 | 7.70e-08 | 1.053–1.067 | Yes |
| LiH | 2.262 | 2.083 | 1.76e-07 | 2.459–2.875 | No |

## Where the shots went

All policies cost 16M per channel. The two smaller pilots move 3.92M
and 5.88M shots to independent endpoints. Readout calibration costs
320k and early gate calibration costs 80k. Each channel refreshes the
spatial fit with 600k on water and 480k on the other two systems.

| Pilot | H₂O endpoint | H₄ or LiH endpoint |
|---:|---:|---:|
| 7.84M | 7.16M | 7.28M |
| 3.92M | 11.08M | 11.20M |
| 1.96M | 13.04M | 13.16M |

For each frozen protected plan, the registered loss is conditional
population shot variance plus squared error of the fitted population
estimate against the **ideal seven-vector bank root**. We average across
gate channels within each family. This delta-method proxy includes the
realized calibration offset. We report calibration SE separately to avoid
counting calibration error twice.

The three RMS columns are square roots of mean loss (mHa). Wins count
strict paired family improvements over 7.84M. A smaller pilot needs
lower mean loss and at least six wins at **each** leakage level for the
same molecule.

| System | Leakage | 7.84M | 3.92M | 1.96M | Wins at 3.92M | Wins at 1.96M |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 0% | 1.317 | 1.167 | 1.265 | 8/8 | 5/8 |
| H₂O | 0.1% | 1.438 | 1.325 | 1.358 | 7/8 | 7/8 |
| H₂O | 1% | 5.333 | 5.359 | 5.886 | 4/8 | 0/8 |
| H₄ | 0% | 0.982 | 0.842 | 0.868 | 8/8 | 6/8 |
| H₄ | 0.1% | 1.295 | 1.186 | 1.325 | 8/8 | 3/8 |
| H₄ | 1% | 6.195 | 6.223 | 6.448 | 2/8 | 1/8 |
| LiH | 0% | 0.631 | 0.627 | 0.725 | 3/8 | 1/8 |
| LiH | 0.1% | 1.581 | 1.605 | 1.680 | 1/8 | 3/8 |
| LiH | 1% | 12.171 | 12.173 | 12.197 | 2/8 | 1/8 |

### Precision and direction quality

Each triple follows pilot size **7.84M / 3.92M / 1.96M**. Medians in
mHa use the eight families per molecule. Selection measures the exact
HF direction gap to the ideal bank. SE columns use stable gate rates.
Conditional shot SE comes from the simulator distribution. Calibration
SE uses the observed joint gradient, including shared readout parameters.

| System | Leakage | Selection | Shot SE | Calibration SE |
|---|---:|---:|---:|---:|
| H₂O | 0% | 0.228 / 0.348 / 0.619 | 1.256 / 1.068 / 1.048 | 0.381 / 0.375 / 0.379 |
| H₂O | 0.1% | 0.153 / 0.232 / 0.376 | 1.267 / 1.074 / 1.060 | 0.381 / 0.377 / 0.378 |
| H₂O | 1% | 0.167 / 0.201 / 0.745 | 1.261 / 1.062 / 1.045 | 0.380 / 0.375 / 0.376 |
| H₄ | 0% | 0.043 / 0.097 / 0.265 | 0.936 / 0.759 / 0.698 | 0.406 / 0.401 / 0.399 |
| H₄ | 0.1% | 0.100 / 0.130 / 0.408 | 0.940 / 0.758 / 0.707 | 0.404 / 0.399 / 0.397 |
| H₄ | 1% | 0.067 / 0.123 / 0.437 | 0.940 / 0.756 / 0.698 | 0.403 / 0.398 / 0.397 |
| LiH | 0% | 0.034 / 0.058 / 0.149 | 0.247 / 0.204 / 0.199 | 0.665 / 0.665 / 0.665 |
| LiH | 0.1% | 0.034 / 0.071 / 0.114 | 0.246 / 0.203 / 0.197 | 0.665 / 0.665 / 0.664 |
| LiH | 1% | 0.027 / 0.047 / 0.131 | 0.247 / 0.204 / 0.199 | 0.664 / 0.664 / 0.664 |

### Did the finite-shot endpoint land within 1.6 mHa?

Each entry counts hits out of eight at **stable / −20% / +20%**
measurement gate rates. Each policy requires at least six ideal-bank
hits per channel for the bank criterion. The final two columns compare
both estimators against the original mixed-direction target at 3.92M.
A noisy estimate can cancel an error by chance. The registered allocation
decision uses the loss above.

| System | Leakage | Bank 7.84M | Bank 3.92M | Bank 1.96M | Mixed ordinary | Mixed protected |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 0% | 6 / 7 / 6 | 7 / 7 / 7 | 7 / 6 / 6 | 7 / 7 / 7 | 6 / 7 / 6 |
| H₂O | 0.1% | 5 / 7 / 7 | 6 / 7 / 6 | 7 / 7 / 5 | 5 / 8 / 6 | 6 / 8 / 6 |
| H₂O | 1% | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 3 / 2 | 7 / 8 / 8 |
| H₄ | 0% | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 |
| H₄ | 0.1% | 5 / 6 / 6 | 5 / 5 / 5 | 4 / 6 / 5 | 7 / 8 / 7 | 8 / 7 / 7 |
| H₄ | 1% | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 | 8 / 8 / 6 |
| LiH | 0% | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 | 8 / 8 / 8 |
| LiH | 0.1% | 6 / 6 / 6 | 6 / 6 / 6 | 6 / 6 / 5 | 6 / 6 / 6 | 8 / 8 / 8 |
| LiH | 1% | 2 / 2 / 0 | 2 / 2 / 1 | 2 / 2 / 0 | 3 / 3 / 3 | 8 / 8 / 8 |

## Checks and scope

All 1,296 estimates resolved. The maximum absolute error in an
independently reconstructed sector matrix was 5.83e-10.
With true channel parameters the largest error against the effective
quotient was 1.42e-14 Ha.
The primary simulations used 3,997,153,736 distinct shots after sharing
the per-setting prefixes, calibrations and pilots. Replays add no
independent observations.

### What was simulated

We used the [previous banks and projected selection](SECTOR_PILOT.md).
Each family has a new measurement noise pattern, calibration and a
designated occupation site. On every pilot and endpoint circuit a fresh
Bernoulli draw can flip that site. Four sites remove an electron and
four add one per molecule. The implementation propagates the input X
through the measurement Clifford and mixes the two output distributions
before gate noise and asymmetric readout. This gives the marginal law
of independent, per-shot preparation errors. Calibration uses its own
reference circuits as before.

Both estimators keep the same intended-sector pilot projection even
on contaminated measurements. They see neither the site nor the rate.
For each budget, the ordinary and protected endpoints share the direction
and pilot histograms. They fit their own coefficients and allocations.
Pilot stages use common per-setting prefixes across budgets and the six
frozen plans share fresh endpoint prefixes. Leakage levels have separate
sampling streams. The three gate channels reuse one pilot per level.
Eight families per molecule limit the precision of the hit fractions.

The [registration](DIAGONAL_BUDGET_PROTOCOL.md) at `891d57b7` preceded
the [producer](../../benchmarks/run_diagonal_budget.py) at `510b859e`.
The [checker](../../benchmarks/check_diagonal_budget.py) recalculates
budgets, mixed quotients, calibration, loss and decisions. Its optional
statevector check applies the circuit gates to each flipped determinant
independently of Pauli propagation. Across the three systems the largest
probability difference was below 1.1 × 10⁻¹⁹ and the largest residual
or denominator difference was below 3.1 × 10⁻¹⁴. [Replay instructions](../../REPRODUCING.md#diagonal-protection-and-shot-allocation)
cover the [water](diagonal_budget_water.json.gz), [H₄](diagonal_budget_h4.json.gz)
and [LiH](diagonal_budget_lih.json.gz) archives. They include histogram
and coefficient hashes, count schedules and endpoint moments.

These tests cover incoherent occupation errors at one geometry per molecule.
They leave coherent errors outside the selected sector, population outside
the computational qubit space and errors in calibration-state preparation
untested. Results are simulated. Package defaults remain unchanged.
