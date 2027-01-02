# Adaptive rank, coupling-targeted pilots and independent validation

**Status: complete, simulation only. On the primary benchmark, recalibrating after the drift did most of
the work. Aiming the pilot at couplings cut the direction error by 36%, but that error was already a
small part of the total. Adaptive rank selection did not help there; it helped only at small budgets or
with nearly dependent generators.**

The declaration below was committed in `f66307f` before any evaluation family ran.

**Follow-up:** the recalibration gain below holds for a single drift step only. When rates keep moving,
recalibrating once without a drift prior is much worse than not recalibrating; see
[`CONTINUOUS_DRIFT_STUDY.md`](CONTINUOUS_DRIFT_STUDY.md).

## Results

Ratios below 1 favour the ingredient. Intervals are 98.75%. Bold marks an interval entirely below 1,
italics one entirely above 1. Drift scenarios only.

| Cell | Coupling-aimed pilot (direction error) | Coupling rank rule (squared error) | Fresh calibration (squared error) | Fresh endpoint and calibration vs plug-in (squared error) |
|---|---:|---:|---:|---:|
| **BeH2 80/20, 16M (primary)** | **0.64 [0.57, 0.72]** | *1.003 [1.000, 1.007]* | **0.34 [0.26, 0.47]** | **0.28 [0.22, 0.37]** |
| BeH2 80/20, 4M | **0.54 [0.48, 0.61]** | 1.003 [0.997, 1.009] | **0.64 [0.55, 0.74]** | **0.44 [0.34, 0.56]** |
| BeH2 80/20, 1M | **0.59 [0.53, 0.67]** | **0.98 [0.97, 0.99]** | *2.06 [1.67, 2.53]* | *1.77 [1.35, 2.31]* |
| BeH2 55/45, 16M | **0.73 [0.61, 0.87]** | 0.98 [0.95, 1.00] | 1.08 [0.82, 1.45] | 1.08 [0.77, 1.57] |
| BeH2 55/45, 4M | **0.83 [0.70, 0.98]** | **0.82 [0.76, 0.87]** | 1.22 [0.93, 1.62] | *1.50 [1.03, 2.19]* |
| BeH2 55/45, 1M | **0.83 [0.75, 0.92]** | **0.80 [0.74, 0.86]** | *1.77 [1.30, 2.40]* | 0.77 [0.36, 2.07] |
| H2O, 16M | **0.62 [0.45, 0.88]** | 1 (same directions) | **0.69 [0.55, 0.82]** | 0.61 [0.31, 1.31] |
| H2O, 4M | **0.52 [0.33, 0.85]** | *1.04 [1.00, 1.14]* | **0.48 [0.36, 0.60]** | 0.64 [0.35, 1.20] |
| H2O, 1M | **0.65 [0.45, 0.98]** | 0.95 [0.89, 1.03] | **0.47 [0.37, 0.66]** | 1.33 [0.67, 2.25] |
| H2O two-determinant, 16M | **0.59 [0.32, 0.94]** | 1 (same directions) | **0.65 [0.60, 0.71]** | **0.25 [0.12, 0.64]** |

BeH2 has 200 families per cell, H2O 12 and the two-determinant H2O cell 8. In BeH2 55/45 at 1M, one to
six families per ratio were dropped for an unusable denominator.

RMSE in mHa over the three drift scenarios, with coverage of the 95% interval:

| Cell | `uniform/full` | `targeted/full` | `targeted/coupling` | `fresh/coupling` | `plugin/coupling` |
|---|---:|---:|---:|---:|---:|
| BeH2 80/20, 16M | 0.99 (94%) | 0.99 (94%) | 0.99 (94%) | **0.57 (96%)** | 1.06 (89%) |
| BeH2 80/20, 4M | 1.57 (89%) | 1.55 (90%) | 1.58 (90%) | **1.19 (96%)** | 1.81 (89%) |
| H2O, 16M | 1.47 (78%) | 1.20 (78%) | 1.20 (78%) | **0.79 (100%)** | 1.02 (92%) |
| H2O, 4M | 3.68 (69%) | 2.72 (83%) | 2.88 (78%) | **1.95 (94%)** | 2.44 (89%) |

### What this shows

- **Fresh calibration matters more than fresh shots.** An endpoint corrected with the pre-drift
  calibration inherits the pilot's readout bias. Against the plug-in estimate it gave 0.87
  [0.75, 1.00] on the primary cell and was unresolved or worse on H2O. About 86% of the
  recalibration gain on the primary cell comes from one doubled readout rate, where coverage without recalibration fell to 87%.
  Without drift, recalibrating changed nothing (1.02 [0.91, 1.14]).
- **Recalibration needs enough shots.** At 1M, each half of the calibration has 25,000 shots. In a
  separate check, the learned readout blocks were wrong in 40 of 40 trials at that size and in none from
  100,000 up. Coverage on BeH2 80/20 fell to 56%.
- **The coupling-aimed pilot works, but direction error rarely limits the total.** It cut that error by
  17% to 48% in every cell. On the primary cell the remaining error was 0.03 mHa of a
  0.99 mHa RMSE. It matters more on H2O at small budgets.
- **Rank selection follows coupling, not overlap.** The weakest overlap mode of BeH2 carries about
  350 mHa. Cutting modes below three standard errors gave 218 mHa mean direction error on BeH2 55/45 at
  4M, against 40 at full rank and 35 with the coupling rule. H2O keeps all seven directions at 16M
  although its smallest overlap eigenvalue is 2e-5.
- **Where everything is resolved, the rule costs a little.** It drops directions worth about 0.01 mHa on
  BeH2 80/20, raising squared error by 0.3% at 16M.
- **No arm handles near-dependence.** BeH2 55/45 stays near 27 mHa RMSE at best, even at 16M.

### Post hoc: fresh shots or fresh calibration?

The last declared contrast changes both. [`rank_coupling_recalibration.py`](rank_coupling_recalibration.py)
adds a plug-in estimate with the post-drift calibration on the same families. Intervals are 95%.

| Cell | Fresh calibration, no endpoint | Endpoint added to fresh calibration |
|---|---:|---:|
| BeH2 80/20, 16M | 0.42 [0.35, 0.52] | 0.68 [0.59, 0.79] |
| BeH2 80/20, 4M | 0.61 [0.51, 0.73] | 0.69 [0.59, 0.80] |
| H2O, 16M | 0.82 [0.49, 1.25] | 0.74 [0.45, 1.32] |

The endpoint still helps on BeH2. That is not evidence of selection bias: with fresh calibration the
plug-in bias there is under 0.2 mHa. The endpoint also aims its shots at the energy, while the plug-in pilot aims them at couplings.

### Limits

- Readout is the only error. Gate noise, loss and coherent ZZ would add biases that fresh readout
  calibration cannot remove.
- Drift is one step before the pilot, so the second calibration sees the endpoint's exact rates.
  Continued drift would shrink the gain.
- Energies are compared with the root of each generator bank. For two-determinant H2O that root lies
  44 mHa above the exact ground state.
- The H2O cells have few families. The 5% and 12.5% budget fractions were not optimised.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python -m benchmarks.rank_coupling_study --case beh2_q20 --budget 16000000 --start 1000 --count 200 \
  --jobs 4 --cache H2O_CACHE.json --output PART.json
python -m benchmarks.summarize_rank_coupling PART.json --output RECORD.json.gz
```

The record is [`rank_coupling_study.json.gz`](rank_coupling_study.json.gz). One BeH2 family takes about
2 CPU-seconds and one H2O family about 4 CPU-minutes.

The rest of this page is the declaration as committed.

## Question

At the same total number of shots, what does each of three ingredients buy when readout drifts after
calibration?

1. a subspace rank chosen from the data,
2. a pilot aimed at the off-diagonal couplings that set the direction error,
3. an energy estimated from shots, and a calibration, that had no part in choosing the direction.

## Design

| Cell | Reference | Generators | Words / settings | Overlap eigenvalues |
|---|---|---:|---:|---|
| `beh2_q20` (primary) | BeH2, 80/20 Hartree-Fock and leading double | 5 | 295 / 32 | 0.2 to 1.8 |
| `beh2_q45` | same, 55/45: nearly dependent generators | 5 | 295 / 32 | 0.005 to 1.995 |
| `h2o_hf` (secondary) | stretched H2O, registered packet bank | 7 | 16,811 / 1,344 | 3e-5 to 1 |
| `h2o_corr` | same, two-determinant CI reference | 7 | 16,811 / 1,344 | similar |

Budgets are 1M, 4M and 16M shots (`h2o_corr`: 16M only). Every arm spends exactly the budget: 5% readout calibration, 12.5%
pilot, the rest endpoint. Plug-in arms have no endpoint and put everything after calibration into the
pilot. Fresh arms split the same 5% calibration in two, half before the drift and half after it.

Readout follows the archived Guadalupe rates with correlated blocks. Drift is one step after the
first calibration: none, 10% random, 10% common, or one qubit doubled. Gate noise, preparation loss
and coherent ZZ are off, unlike in [CORRELATED_COMBINED.md](CORRELATED_COMBINED.md).

Arms are `uniform/full`, `targeted/full`, `targeted/overlap`, `targeted/coupling`, `fresh/full`,
`fresh/coupling`, `plugin/full` and `plugin/coupling`. The rules are defined in the docstring of
[`rank_coupling_study.py`](rank_coupling_study.py). Arms that pick the same direction share one
endpoint draw.

## Contrasts

Errors are against the exact root of the full bank. Each contrast is a ratio of family means, averaged
over the three drift scenarios, with a paired family bootstrap at 98.75% (Bonferroni over four).
An ingredient helps if the whole interval is below 1 and hurts if it is above 1.

| Contrast | Arms | Quantity |
|---|---|---|
| pilot | `targeted/full` / `uniform/full` | direction (selection) error |
| rank | `targeted/coupling` / `targeted/full` | squared error, averaged over endpoint shot noise |
| fresh | `fresh/coupling` / `targeted/coupling` | squared error, averaged over endpoint shot noise |
| validation | `fresh/coupling` / `plugin/coupling` | sampled squared error |

The primary cell is `beh2_q20` at 16M. The others are secondary and carry no further correction.

A family whose endpoint denominator is unusable in either arm is left out of that ratio and counted.
It counts as a miss for coverage.

Families are 1000-1199 for BeH2, 1000-1011 for `h2o_hf` and 1000-1007 for `h2o_corr`.

## What development runs showed

These used other seeds and changed the method before this page was written.

- A first version also required a direction's norm to stand 3 standard errors above zero. On
  `beh2_q45` that dropped a direction worth 316 mHa. The separate cutoff was removed.
- The pilot first fitted word means with weights from the same shots. Because calibration and drift
  errors scale the measured moments, this biased stretched-H2O pilot energies by +16 mHa on average at
  2M shots. The pilot now splits its shots and weights each half by the other.
- On `beh2_q20` and both H2O cells the rank rule changed nothing or almost nothing at 16M. We expect it
  to matter only at small budgets or for nearly dependent generators.
