# Confirmatory test: drift-aware planner (draft)

**Status: draft, awaiting review. No declared family has run.** Simulation
only. The binding version is
[`drift_planner_confirmatory_declaration.json`](drift_planner_confirmatory_declaration.json).
The runner is [`drift_planner_confirmatory.py`](drift_planner_confirmatory.py).
It follows the [exploratory test](DRIFT_AWARE_PLANNER.md), which missed its
bar in one of 35 scenarios.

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
