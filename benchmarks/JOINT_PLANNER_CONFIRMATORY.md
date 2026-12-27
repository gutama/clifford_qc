# Confirmatory test: drift-aware planner with the new pilot

**Status: the run passed all 28 tests, but its drift simulation had two timing
errors. Treat the claims as unconfirmed until a corrected test runs on new
families.** See the [correction](#correction-2026-12-27).
Simulation only. The declaration was frozen in commit `0c6f846` before any
declared family ran. Each system ran once.

Runner: [`joint_planner_confirmatory.py`](joint_planner_confirmatory.py).
Declaration: [`joint_planner_confirmatory_declaration.json`](joint_planner_confirmatory_declaration.json).
Exploratory evidence: [`PILOT_DRIFT.md`](PILOT_DRIFT.md).

## Correction, 2026-12-27

Both errors were found while reviewing PR #240. They affect the 21 tests with
drift, including the primary. The declaration, code and records of the run are
unchanged, and the tables under Results are as first published.

1. **Calibration was sized with later data.** In these tests, drift starts
   before the pilot and all calibration comes before the drift. But the planner
   chose the number of extra calibration shots after seeing the pilot. A real
   device cannot do this.
2. **The final gate probe ignored the drift.** It runs at the end, after the
   drift, but was simulated with undrifted readout rates.

**Recheck.** All declared families were run again with both errors corrected.
Calibration is now sized before the drift, from the first calibration data and
the Hartree-Fock reference. The final probe sees the drifted rates. **All 28
tests still meet their limits**, including Holm's correction. The largest
changes are on BeH2 with drift.

This is not a new confirmatory test: the families had already been seen, and
the corrections were chosen after the run. Under rule 4 below, a confirmatory
claim needs a new declaration and new families. The seven tests without drift
do not have these errors, but they count only if the primary is valid.

Each cell is the error ratio, with the largest upper limit in parentheses. The
rows without drift change slightly because the corrected planner sizes its
calibration differently there too.

| Test | System | Drift | Published | Corrected | Required |
|---|---|---|---:|---:|---:|
| Both changes | Stretched water | None | 0.378 (0.428) | 0.382 (0.429) | 0.60 |
| Both changes | Stretched water | Random 10% (primary) | 0.271 (0.415) | 0.275 (0.415) | 0.60 |
| Both changes | Stretched water | Common 10% | 0.075 (0.090) | 0.078 (0.092) | 0.20 |
| Both changes | Stretched water | One qubit doubles | 0.064 (0.152) | 0.066 (0.152) | 0.20 |
| Both changes | Equilibrium water | None | 0.260 (0.364) | 0.243 (0.347) | 0.50 |
| Both changes | Equilibrium water | Random 10% | 0.096 (0.262) | 0.094 (0.260) | 0.50 |
| Both changes | Equilibrium water | Common 10% | 0.031 (0.041) | 0.028 (0.038) | 0.10 |
| Both changes | Equilibrium water | One qubit doubles | 0.023 (0.054) | 0.023 (0.055) | 0.10 |
| Both changes | BeH2 | None | 0.446 (0.674) | 0.459 (0.677) | 0.80 |
| Both changes | BeH2 | Random 10% | 0.118 (0.230) | 0.169 (0.288) | 0.40 |
| Both changes | BeH2 | Common 10% | 0.012 (0.016) | 0.019 (0.025) | 0.10 |
| Both changes | BeH2 | One qubit doubles | 0.012 (0.032) | 0.029 (0.053) | 0.10 |
| Both changes | LiH | None | 0.059 (0.145) | 0.065 (0.153) | 0.25 |
| Both changes | LiH | Random 10% | 0.058 (0.151) | 0.072 (0.166) | 0.25 |
| Both changes | LiH | Common 10% | 0.042 (0.093) | 0.045 (0.098) | 0.25 |
| Both changes | LiH | One qubit doubles | 0.015 (0.042) | 0.015 (0.043) | 0.10 |
| Both changes | H4 | None | 0.353 (0.396) | 0.346 (0.386) | 0.50 |
| Both changes | H4 | Random 10% | 0.237 (0.327) | 0.233 (0.323) | 0.50 |
| Both changes | H4 | Common 10% | 0.067 (0.082) | 0.067 (0.082) | 0.20 |
| Both changes | H4 | One qubit doubles | 0.034 (0.097) | 0.035 (0.097) | 0.20 |
| Pilot alone | Stretched water | None | 0.687 (0.762) | 0.687 (0.771) | 1.00 |
| Pilot alone | Stretched water | Random 10% | 0.711 (0.801) | 0.720 (0.802) | 1.00 |
| Pilot alone | Stretched water | Common 10% | 0.689 (0.788) | 0.709 (0.806) | 1.00 |
| Pilot alone | Stretched water | One qubit doubles | 0.604 (0.710) | 0.616 (0.713) | 1.00 |
| Pilot alone | H4 | None | 0.709 (0.805) | 0.685 (0.783) | 1.00 |
| Pilot alone | H4 | Random 10% | 0.591 (0.841) | 0.583 (0.830) | 1.00 |
| Pilot alone | H4 | Common 10% | 0.654 (0.801) | 0.654 (0.804) | 1.00 |
| Pilot alone | H4 | One qubit doubles | 0.632 (0.827) | 0.629 (0.821) | 1.00 |

The recheck used the planner code of PR #240 at commit `c33fff2`, with the
final probe changed to use the drifted rates. That PR's own probe has the
second error at this commit. The recheck's family rows are not stored here.

The [previous confirmatory test](DRIFT_PLANNER_CONFIRMATORY.md) uses the same
final probe, so its drift tests have the second error. It has not been
rechecked. Its drift starts after the pilot, so the first error does not apply.

## Results

Verdict: [`joint_planner_confirmatory.json`](joint_planner_confirmatory.json).
Family rows are in one `joint_planner_confirmatory_<ID>.json` file per system.
RMSE is in mHa. The error ratio compares mean squared errors. The upper limit
is the largest of the four, expressed as a ratio to the comparator's mean
squared error.

**Both changes together, against the current method**

| System | Drift | Current RMSE | New RMSE | Error ratio | Upper limit | Required | Families better |
|---|---|---:|---:|---:|---:|---:|---:|
| Stretched water | None | 1.08 | 0.66 | 0.378 | 0.428 | 0.60 | 20/20 |
| Stretched water | Random 10% (primary) | 1.30 | 0.68 | 0.271 | 0.415 | 0.60 | 20/20 |
| Stretched water | Common 10% | 2.53 | 0.69 | 0.075 | 0.090 | 0.20 | 20/20 |
| Stretched water | One qubit doubles | 2.64 | 0.67 | 0.064 | 0.152 | 0.20 | 20/20 |
| Equilibrium water | None | 0.35 | 0.18 | 0.260 | 0.364 | 0.50 | 20/20 |
| Equilibrium water | Random 10% | 0.59 | 0.18 | 0.096 | 0.262 | 0.50 | 20/20 |
| Equilibrium water | Common 10% | 1.49 | 0.26 | 0.031 | 0.041 | 0.10 | 20/20 |
| Equilibrium water | One qubit doubles | 1.24 | 0.19 | 0.023 | 0.054 | 0.10 | 20/20 |
| BeH2 | None | 0.31 | 0.21 | 0.446 | 0.674 | 0.80 | 62/96 |
| BeH2 | Random 10% | 0.61 | 0.21 | 0.118 | 0.230 | 0.40 | 73/96 |
| BeH2 | Common 10% | 1.98 | 0.22 | 0.012 | 0.016 | 0.10 | 96/96 |
| BeH2 | One qubit doubles | 2.44 | 0.27 | 0.012 | 0.032 | 0.10 | 96/96 |
| LiH | None | 0.60 | 0.15 | 0.059 | 0.145 | 0.25 | 60/64 |
| LiH | Random 10% | 0.64 | 0.15 | 0.058 | 0.151 | 0.25 | 57/64 |
| LiH | Common 10% | 1.29 | 0.26 | 0.042 | 0.093 | 0.25 | 62/64 |
| LiH | One qubit doubles | 1.54 | 0.19 | 0.015 | 0.042 | 0.10 | 62/64 |
| H4 | None | 0.84 | 0.50 | 0.353 | 0.396 | 0.50 | 48/48 |
| H4 | Random 10% | 1.03 | 0.50 | 0.237 | 0.327 | 0.50 | 48/48 |
| H4 | Common 10% | 1.98 | 0.51 | 0.067 | 0.082 | 0.20 | 48/48 |
| H4 | One qubit doubles | 2.71 | 0.50 | 0.034 | 0.097 | 0.20 | 48/48 |

**The new pilot alone, against the archived pilot with the same planner**

| System | Drift | Archived RMSE | New RMSE | Error ratio | Upper limit | Required | Families better |
|---|---|---:|---:|---:|---:|---:|---:|
| Stretched water | None | 0.80 | 0.66 | 0.687 | 0.762 | 1.00 | 20/20 |
| Stretched water | Random 10% | 0.80 | 0.68 | 0.711 | 0.801 | 1.00 | 20/20 |
| Stretched water | Common 10% | 0.84 | 0.69 | 0.689 | 0.788 | 1.00 | 20/20 |
| Stretched water | One qubit doubles | 0.86 | 0.67 | 0.604 | 0.710 | 1.00 | 20/20 |
| H4 | None | 0.59 | 0.50 | 0.709 | 0.805 | 1.00 | 47/48 |
| H4 | Random 10% | 0.65 | 0.50 | 0.591 | 0.841 | 1.00 | 45/48 |
| H4 | Common 10% | 0.63 | 0.51 | 0.654 | 0.801 | 1.00 | 47/48 |
| H4 | One qubit doubles | 0.63 | 0.50 | 0.632 | 0.827 | 1.00 | 48/48 |

**What to keep in mind**

- **The least certain passes** have Holm-adjusted p-values of 0.0028 against
  0.025. They are BeH2 without drift and stretched water with one qubit
  doubled (both changes), and H4 with random drift (pilot alone).
- **Some gains were smaller than in the exploratory runs.** Equilibrium water
  without drift gave a ratio of 0.26, against 0.13 before. H4 without drift
  gave 0.71 for the pilot alone, against 0.58.
- **BeH2 improves on average, not in every run.** Without drift the new method
  was better in 62 of 96 families.
- **Stretched water still has the largest error**, about 0.67 mHa.
- **Not tested:** the pilot alone also had lower average error on equilibrium
  water, LiH and BeH2. For BeH2 the descriptive 95% interval includes no gain
  in five of seven cases. These are not claims.
- The result covers simulated noise only. The drift sizes are assumptions.

The rest of this page is the declaration as frozen.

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
