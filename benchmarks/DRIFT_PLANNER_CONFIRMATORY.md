# Confirmatory test: drift-aware planner

**Status: complete. The primary and all 14 secondary tests passed.**
Simulation only. The declaration was reviewed and frozen in commit `41b9ca3`
before any declared family ran. Each cohort ran once. The binding version is
[`drift_planner_confirmatory_declaration.json`](drift_planner_confirmatory_declaration.json).
The runner is [`drift_planner_confirmatory.py`](drift_planner_confirmatory.py).
It follows the [exploratory test](DRIFT_AWARE_PLANNER.md), which missed its
bar in one of 35 scenarios.

## Results

Verdict: [`drift_planner_confirmatory.json`](drift_planner_confirmatory.json).
Family rows are in one `drift_planner_confirmatory_<ID>.json` file per cohort.
RMSE is in mHa. The error ratio compares mean squared errors. The upper limit
is the largest of the four, expressed as a ratio to the current planner's mean
squared error.

| Test | Change | Families | Current RMSE | New RMSE | Error ratio | Upper limit | Required |
|---|---|---:|---:|---:|---:|---:|---:|
| **BeH2 (primary)** | Combined | 160 | 0.40 | 0.22 | 0.303 | 0.49 | 1.00 |
| BeH2 | None | 96 | 0.36 | 0.22 | 0.366 | 0.58 | 0.80 |
| BeH2 | Common drift 10% | 96 | 2.01 | 0.23 | 0.013 | 0.02 | 0.10 |
| BeH2 | One qubit doubles | 96 | 2.61 | 0.28 | 0.012 | 0.03 | 0.10 |
| LiH | None | 48 | 0.66 | 0.17 | 0.064 | 0.26 | 0.50 |
| LiH | Common drift 10% | 48 | 1.13 | 0.31 | 0.074 | 0.15 | 0.25 |
| LiH | One qubit doubles | 48 | 1.32 | 0.21 | 0.026 | 0.10 | 0.25 |
| LiH | Combined | 48 | 0.66 | 0.18 | 0.077 | 0.27 | 0.50 |
| H4 | None | 32 | 0.84 | 0.59 | 0.503 | 0.54 | 0.70 |
| H4 | Common drift 10% | 32 | 1.96 | 0.62 | 0.099 | 0.11 | 0.25 |
| H4 | One qubit doubles | 32 | 2.45 | 0.61 | 0.062 | 0.15 | 0.25 |
| H4 | Combined | 32 | 0.89 | 0.62 | 0.487 | 0.57 | 0.70 |
| Water | None | 16 | 1.15 | 0.86 | 0.551 | 0.62 | 0.80 |
| Water | Common drift 10% | 16 | 2.68 | 0.92 | 0.117 | 0.14 | 0.25 |
| Water | One qubit doubles | 16 | 2.58 | 0.88 | 0.116 | 0.24 | 0.25 |

**What to keep in mind**

- **The narrowest pass is water with one qubit doubled.** Its Holm-adjusted
  p-value is 0.021 against 0.025, and its limit is 0.24 against 0.25. All 16
  families improved, but the current planner's error varies a lot.
- **The drift penalty costs accuracy on BeH2 when nothing drifts.** RMSE is
  0.22 mHa, against 0.10 without the penalty. With 10% common drift the order
  reverses: 0.23 against 2.25.
- **Averages improve more reliably than single runs.** On BeH2 without change
  the new planner was better in 55 of 96 families. Its gain comes from
  avoiding large errors.
- The result covers simulated noise only. The drift sizes are assumptions.

The rest of this page is the declaration as frozen.

## Claim

At 16M total shots, the drift-aware planner gives a lower mean squared energy
error than the current planner, `current/1`. This should hold when nothing
changes and when loss or readout rates change without the planner knowing.

The error of a family is its squared error before endpoint shot noise plus
the endpoint shot variance. The planner is used as published, with its 10%
drift prior.

## Primary test

BeH2 with the combined change: no calibration loss, uneven orbitals and 3%
random readout drift. This is the case the exploratory test missed. It uses
160 new families, 7000–7159. The new error must be below the current one.

## Secondary tests

These count only if the primary passes. Holm–Bonferroni at one-sided 0.025
over all 14. "Required" is the largest allowed ratio of the new mean squared
error to the current one.

| Cohort | Families | Change | Required | Exploratory ratio |
|---|---|---|---:|---:|
| BeH2 | 7200–7295 | None | 0.80 | 0.34 |
| | | Common drift 10% | 0.10 | 0.01 |
| | | One qubit doubles | 0.10 | 0.01 |
| LiH | 7300–7347 | None | 0.50 | 0.09 |
| | | Common drift 10% | 0.25 | 0.06 |
| | | One qubit doubles | 0.25 | 0.02 |
| LiH combined | 7400–7447 | Combined | 0.50 | 0.19 |
| H4 | 7500–7531 | None | 0.70 | 0.47 |
| | | Common drift 10% | 0.25 | 0.09 |
| | | One qubit doubles | 0.25 | 0.05 |
| H4 combined | 7600–7631 | Combined | 0.70 | 0.47 |
| Water | 7700–7715 | None | 0.80 | 0.52 |
| | | Common drift 10% | 0.25 | 0.11 |
| | | One qubit doubles | 0.25 | 0.06 |

## Decision rule

Each test uses the paired difference between the new error and the required
ratio times the current error. Four one-sided 97.5% upper limits must all lie
below zero: BCa, studentized, percentile and paired t. These are the rules of
the [previous confirmatory test](SCCG_ZZ_CONFIRMATORY.md).

The overall claim holds only if all 15 tests pass. Otherwise, only the tests
that pass are claimed.

## How the numbers were chosen

Sample sizes come from resampling the exploratory families, 24 per molecule
and 8 for water. If their effects hold, each test passes with at least 90%
probability. With 24 families the primary would have passed only about 46% of
the time.

The exploratory effects may be too large, and eight water families are few.
The primary asks only for an improvement and has no margin for that reason.

## Known limits

- The 10% drift prior and all drift sizes are assumptions, not device data.
- Except for the doubling case, the simulated changes have the form the
  planner assumes. Drift during a stage is not simulated.
- One geometry per molecule. Coherent ZZ has no effect on these references.
- The test compares errors. It does not test confidence intervals.
- The arm without the drift penalty is reported but not tested. It is more
  accurate on BeH2 when nothing drifts.

## Rules

1. The declaration is reviewed, then marked `frozen` and committed, before
   any declared family runs.
2. Each cohort runs once. The runner refuses a draft, a dirty tree, a changed
   source file or an existing output.
3. All results are published, including failures. A failed test is not rerun
   on new families under this declaration.
4. If a bug makes a run invalid, keep its output, state the reason, and write
   a new declaration with new families.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.drift_planner_confirmatory --check                    # runs nothing
python -m benchmarks.drift_planner_confirmatory --rehearse beh2 --cache CACHE
python -m benchmarks.drift_planner_confirmatory --cohort beh2_combined --cache CACHE
python -m benchmarks.drift_planner_confirmatory --finalize
```
