# Recalibration when readout never stops drifting

**Status: complete, simulation only. Recalibrating once and then trusting the rates was the worst arm on
the primary benchmark and raised squared error in every cell. Spreading the second calibration through the
endpoint was the best strategy on BeH2 80/20 at 16M and on H2O, provided the shots of each setting are
spread over time as well. It did not help at 4M and hurt slightly on nearly dependent BeH2 55/45.**

The declaration below was committed in `68629d7` before any evaluation family ran.

## Results

Ratios of squared error over the five drifting scenarios; below 1 favours the first arm. Intervals are
98.75%. Bold marks an interval entirely below 1, italics one entirely above 1.

| Cell (families) | `trust`: recalibrate once, no drift prior, vs never | `recalibrate`: once, with prior, vs never | `interleave`: spread calibration vs never | `order`: spread settings vs one after another |
|---|---:|---:|---:|---:|
| **BeH2 80/20, 16M (200, primary)** | *15.7 [12.1, 20.6]* | 0.86 [0.73, 1.01] | **0.55 [0.45, 0.69]** | **0.11 [0.09, 0.14]** |
| BeH2 80/20, 4M (200) | *6.19 [5.10, 7.44]* | 1.10 [0.96, 1.26] | 0.91 [0.78, 1.06] | **0.40 [0.34, 0.47]** |
| BeH2 55/45, 16M (200) | *6.31 [4.69, 9.02]* | *1.21 [1.12, 1.34]* | *1.25 [1.13, 1.40]* | **0.09 [0.04, 0.25]** |
| H2O, 16M (24) | *2.03 [1.65, 2.46]* | 0.97 [0.92, 1.01] | **0.85 [0.82, 0.89]** | **0.98 [0.96, 0.998]** |
| H2O two-determinant, 16M (12) | *2.43 [1.84, 3.12]* | **0.84 [0.65, 0.999]** | **0.66 [0.48, 0.81]** | 0.98 [0.95, 1.02] |

Three BeH2 55/45 arm results had no usable denominator; their families are dropped from the affected
ratios. "Never" is `before`: all calibration at the start, with a 10% drift prior.

RMSE in mHa over the drifting scenarios, with coverage of the 95% interval:

| Arm | BeH2 80/20, 16M | BeH2 80/20, 4M | H2O, 16M | H2O two-determinant, 16M |
|---|---:|---:|---:|---:|
| `before` | 0.82 (94%) | 1.31 (93%) | 0.95 (88%) | 0.80 (93%) |
| `fresh` | 3.26 (29%) | 3.27 (50%) | 1.36 (77%) | 1.25 (62%) |
| `fresh_prior` | 0.76 (97%) | 1.38 (95%) | 0.94 (87%) | 0.74 (92%) |
| `bracket` | 1.15 (79%) | 1.45 (89%) | 0.92 (89%) | 0.69 (92%) |
| `interleaved` | **0.61 (93%)** | **1.26 (93%)** | 0.88 (89%) | **0.65 (95%)** |
| `interleaved_prior` | 0.68 (98%) | 1.34 (95%) | **0.87 (91%)** | **0.65 (95%)** |
| `interleaved_sequential` | 1.85 (60%) | 1.99 (77%) | 0.89 (94%) | 0.66 (93%) |

Without drift every arm is within 0.56 to 0.68 mHa on the primary cell; `before` gives 0.59.

### What this shows

- **The step-drift gain came from calibrating at the endpoint's exact rates.** Once rates keep moving, the
  same arm gives 3.26 mHa with 29% coverage on the primary cell. Keeping the 10% prior on the same data
  gives 0.76, so the missing prior, not the timing, does the damage.
- **The prior alone is a strong baseline.** Weights that discount readout-sensitive words hold `before`
  at 0.61 to 0.65 mHa under walk, ramp and oscillation. It degrades mainly when one qubit's rates double
  (1.02 and 1.09), which the prior does not describe.
- **Interleaving gains mostly in those one-qubit cases** on the primary cell: 0.34 and 0.36 in squared
  error, 0.74 for the walk, and no resolved change for the ramp or oscillation. Its RMSE stays between
  0.56 and 0.65 mHa in all five drifting scenarios.
- **Calibration and data must see the same average rates.** With settings measured one after another,
  each setting sees different rates from the pooled calibration, and RMSE triples on BeH2 (32 settings).
  H2O's 1,344 settings in random order average this out.
- **Bracketing is less reliable.** Two endpoints capture a ramp (0.58 mHa) but not an oscillation (1.21)
  or a jump (1.97).
- **Use interleaving with a prior when coverage matters.** On the primary cell it costs 0.07 mHa and
  lifts coverage from 93% to 98%.

### Limits

- Interleaving assumes settings and calibration can be switched 16 times at no cost. Shots are the only
  budget counted; circuit-loading and latency overheads are not.
- Rates are constant inside each segment, and the drift shapes and sizes are invented, not fitted to a
  device. Drift faster than a segment was not tested.
- The direction is shared, so this measures the endpoint correction only. Most of the error on BeH2
  55/45 is the direction itself (44 of about 50 mHa), which no calibration schedule fixes.
- H2O cells are small. Observed coverage there is noisy: 75% for `interleaved` under `double_jump`,
  where each family's computed offset and shot variance predict 95%.
- After H2O first ran out of memory, the runner was changed to hold one fit at a time and restarted on
  the same families. No partial results were seen, and recomputed BeH2 rows were identical.

### Reproducing

```bash
OPENBLAS_NUM_THREADS=1 python -m benchmarks.continuous_drift_study --jobs 4 --cache h2o_cache.json \
  --checkpoint drift_rows --output continuous_drift_study.json.gz \
  --cells beh2_q20:16:1000:200 beh2_q20:4:1000:200 beh2_q45:16:1000:200 h2o_hf:16:1000:24 h2o_corr:16:1000:12
```

About 5 minutes for BeH2 and 35 for H2O on four cores, with 2.1 GB per H2O worker.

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
