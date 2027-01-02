# Recalibration when readout never stops drifting

**Status: BeH2 cells evaluated and in `continuous_drift_study.json.gz`; H2O cells still running, write-up pending.
Simulation only. The declaration below was committed in `68629d7` before evaluation.**

## Declaration

[`RANK_COUPLING_STUDY.md`](RANK_COUPLING_STUDY.md) found that one recalibration after the drift did most
of the work. Its drift was a single step, so the second calibration saw the endpoint's exact rates and
its arm assumed no further drift. Here rates move through the whole run.

**Timeline.** Time is the fraction of the shot budget spent: 2.5% calibration, 12.5% pilot, 82.5%
endpoint. Each arm places a further 2.5% of calibration. Budgets are equal. The pilot, its direction
(coupling rank rule) and the endpoint shots per setting are shared by all arms and planned from the
first calibration, so arms differ only in the readout correction and measurement order.

| Arm | Second calibration | 10% drift prior | Shots of a setting |
|---|---|---|---|
| `before` | at the start, pooled with the first | yes | spread over the endpoint |
| `fresh` | once, just before the endpoint | no | spread |
| `fresh_prior` | same data as `fresh` | yes | spread |
| `bracket` | half before, half after the endpoint | no | spread |
| `interleaved` | 16 parts, one before each endpoint segment | no | spread |
| `interleaved_prior` | same data as `interleaved` | yes | spread |
| `interleaved_sequential` | same data as `interleaved` | no | consecutive, settings in random order |

**Scenarios.** Multipliers on every readout rate, 1 at the start: `none`; `walk`, independent random
walks per qubit and rate reaching 10% standard deviation; `ramp`, a common rise of 10%; `oscillation`, a common
sine of 10% amplitude and three periods with random phase; `double_ramp`, one qubit's rates rising
steadily to double; `double_jump`, one qubit's rates doubling at a uniformly random time. Rates are
constant within each of the 16 endpoint segments, at their mid-segment value.

**Declared contrasts.** Ratios of mean squared error, averaged over the five drifting scenarios and over
endpoint shot noise, with paired family bootstrap intervals at 98.75%:

1. `trust`: `fresh` against `before`.
2. `recalibrate`: `fresh_prior` against `before`.
3. `interleave`: `interleaved` against `before`.
4. `order`: `interleaved` against `interleaved_sequential`.

**Cells.** Primary: BeH2 80/20 at 16M, 200 families. Secondary: BeH2 80/20 at 4M and BeH2 55/45 at 16M,
200 families each; H2O at 16M, 24 families; two-determinant H2O at 16M, 12 families. Families start at
1000. Results are reported whatever they show. Coverage and per-scenario ratios are descriptive.

**Expected from development families 0-47** (excluded from the evaluation): `trust` far above 1,
`interleave` below 1 mainly through the one-qubit scenarios, `order` far below 1 on BeH2 and near 1 on
H2O, whose 1,344 settings average a random order. Development changed the arms: `fresh` against `before`
confounded timing with the prior, so `fresh_prior` was added; interleaved calibration was moved from the
middle of each segment to its start; the direction rule changed from full rank to the coupling rule.
