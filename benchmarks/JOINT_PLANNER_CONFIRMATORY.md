# Confirmatory test: drift-aware planner with the new pilot

**Status: frozen. No declared family had run when this was committed.** Simulation only.

Runner: [`joint_planner_confirmatory.py`](joint_planner_confirmatory.py).
Declaration: [`joint_planner_confirmatory_declaration.json`](joint_planner_confirmatory_declaration.json).
Exploratory evidence: [`PILOT_DRIFT.md`](PILOT_DRIFT.md).

## Claims

At 16M total shots:

1. **Both changes together** give a lower mean squared energy error than the
   current method on all five systems. This covers no drift and three kinds of
   readout drift that start before the pilot.
2. **The new pilot alone** lowers the error on H4 and stretched water, when
   both arms use the drift-aware planner.

The new pilot uses half the archived pilot's shots. The planner keeps its 10%
drift prior. All calibration comes before the drift. The error of a family is
its squared error before endpoint shot noise plus the endpoint shot variance.

## Tests of both changes together

"Required" is the largest allowed ratio of the new mean squared error to the
current one. The primary test is stretched water with random drift. Among the
drift cases it had the smallest exploratory gain.

| System | Families | Drift | Required | Exploratory ratio |
|---|---|---|---:|---:|
| Stretched water | 9500–9519 | None | 0.60 | 0.35 |
|  |  | Random 10% (primary) | 0.60 | 0.29 |
|  |  | Common 10% | 0.20 | 0.07 |
|  |  | One qubit doubles | 0.20 | 0.06 |
| Equilibrium water | 9400–9419 | None | 0.50 | 0.13 |
|  |  | Random 10% | 0.50 | 0.19 |
|  |  | Common 10% | 0.10 | 0.03 |
|  |  | One qubit doubles | 0.10 | 0.02 |
| BeH2 | 9100–9195 | None | 0.80 | 0.30 |
|  |  | Random 10% | 0.40 | 0.10 |
|  |  | Common 10% | 0.10 | 0.01 |
|  |  | One qubit doubles | 0.10 | 0.01 |
| LiH | 9200–9263 | None | 0.25 | 0.03 |
|  |  | Random 10% | 0.25 | 0.02 |
|  |  | Common 10% | 0.25 | 0.04 |
|  |  | One qubit doubles | 0.10 | 0.01 |
| H4 | 9300–9347 | None | 0.50 | 0.30 |
|  |  | Random 10% | 0.50 | 0.25 |
|  |  | Common 10% | 0.20 | 0.06 |
|  |  | One qubit doubles | 0.20 | 0.06 |

## Tests of the new pilot alone

These use the same families and ask only for an improvement.

| System | Drift | Required | Exploratory ratio |
|---|---|---:|---:|
| Stretched water | None | 1.00 | 0.73 |
| Stretched water | Random 10% | 1.00 | 0.69 |
| Stretched water | Common 10% | 1.00 | 0.65 |
| Stretched water | One qubit doubles | 1.00 | 0.56 |
| H4 | None | 1.00 | 0.58 |
| H4 | Random 10% | 1.00 | 0.62 |
| H4 | Common 10% | 1.00 | 0.66 |
| H4 | One qubit doubles | 1.00 | 0.67 |

No claim is made for the pilot alone on BeH2, LiH or equilibrium water. The
exploratory gain was uncertain there. The runner reports those results, and
the cases where drift starts after the pilot, without testing them.

## Decision rule

There are 28 tests. The other 27 count only if the primary passes, with
Holm–Bonferroni at one-sided 0.025. Each test uses the paired difference
between the new error and the required ratio times the comparator's error. Four
one-sided 97.5% upper limits must all lie below zero: BCa, studentized,
percentile and paired t. These are the rules of the
[previous test](DRIFT_PLANNER_CONFIRMATORY.md).

The overall claim holds only if all 28 tests pass. Otherwise, only the tests
that pass are claimed.

## How the numbers were chosen

Sample sizes come from resampling the exploratory families, 24 per molecule
and 8 per water. If their effects hold, all 28 tests pass together with about
99% probability. This stays near 99% if the gain of the new pilot is a quarter
smaller. Resampling eight families misses rare outliers, so the true chance is
probably lower.

On the exploratory families themselves, one test fails: equilibrium water
without drift. It has one large outlier among 8 families. An
[earlier screen](EQUILIBRIUM_WATER.md) of 16 families gave a ratio of 0.18 for
the same comparison.

## Known limits

- Drift sizes and the drift prior are assumptions, not device data. Drift is a
  single change. Drift during a stage is not simulated.
- The pilot uses the known noise of the Hartree–Fock reference.
- The two waters share an active space but use separate group libraries.
- Tests on one system reuse its families. Holm's method allows for this.
- Coherent ZZ has no effect on these references.
- The test compares errors. It does not test confidence intervals.

## Rules

1. The declaration is reviewed, then marked `frozen` and committed, before
   any declared family runs.
2. Each cohort runs once. The runner refuses a draft, a dirty tree, a changed
   source file or an existing output.
3. All results are published, including failures. A failed test is not rerun
   on new families under this declaration.
4. If a bug makes a run invalid, keep its output, state the reason, and write
   a new declaration with new families.
