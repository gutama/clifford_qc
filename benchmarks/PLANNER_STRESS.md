# Stress test of the loss-aware planner

**Exploratory, simulation only. The planner missed its bar.** It should have
beaten the current planner in every scenario. It did so for every change in
electron loss. It failed when readout rates drifted after calibration on LiH
and BeH2.

Runner: [`planner_stress.py`](planner_stress.py).
Results: [`planner_stress.json`](planner_stress.json).
Background: [loss-aware planner](LOSS_AWARE_PLANNER.md).

## Results

Values are mean squared error relative to the current planner under the same
change, with 95% paired bootstrap intervals. Below 1 is better. Each molecule
uses 24 new families (6401–6424). The planner is told about none of the
changes. The scenarios were coded before
any stressed run. The bar was not: it was first stated after one trial family
per molecule (6301) had been seen and the main run had started, before its
results were read. Those trials already showed the drift problem.

### H4

| Change | Loss-aware | Loss-aware, 0.32M calibration | Separate loss rates |
|---|---:|---:|---:|
| No change | 0.52 [0.48, 0.57] | 0.52 [0.47, 0.57] | 0.51 [0.47, 0.56] |
| No calibration loss | 0.49 [0.43, 0.57] | 0.49 [0.44, 0.55] | 0.46 [0.41, 0.51] |
| Double calibration loss | 0.47 [0.43, 0.52] | 0.48 [0.43, 0.53] | 0.49 [0.44, 0.54] |
| Uneven orbitals | 0.50 [0.46, 0.56] | 0.50 [0.46, 0.56] | 0.51 [0.46, 0.57] |
| Five times the loss | 0.25 [0.22, 0.30] | 0.26 [0.22, 0.30] | 0.26 [0.22, 0.31] |
| Combined | 0.45 [0.42, 0.49] | 0.45 [0.42, 0.50] | 0.42 [0.38, 0.47] |
| Random drift 3% | 0.52 [0.46, 0.56] | 0.51 [0.46, 0.56] | 0.49 [0.45, 0.54] |
| Random drift 10% | 0.52 [0.44, 0.60] | 0.50 [0.42, 0.57] | 0.45 [0.38, 0.54] |
| Common drift 10% | 0.47 [0.39, 0.55] | 0.38 [0.33, 0.43] | 0.26 [0.22, 0.30] |

### LiH

| Change | Loss-aware | Loss-aware, 0.32M calibration | Separate loss rates |
|---|---:|---:|---:|
| No change | 0.08 [0.05, 0.12] | 0.10 [0.05, 0.20] | 0.07 [0.05, 0.12] |
| No calibration loss | 0.11 [0.06, 0.26] | 0.04 [0.02, 0.08] | 0.04 [0.02, 0.08] |
| Double calibration loss | 0.05 [0.02, 0.11] | 0.05 [0.02, 0.12] | 0.05 [0.02, 0.11] |
| Uneven orbitals | 0.07 [0.04, 0.19] | 0.09 [0.05, 0.23] | 0.06 [0.03, 0.16] |
| Five times the loss | 0.05 [0.03, 0.09] | 0.07 [0.04, 0.12] | 0.05 [0.03, 0.08] |
| Combined | 0.31 [0.12, 0.79] | 0.04 [0.02, 0.09] | 0.05 [0.02, 0.12] |
| Random drift 3% | 0.42 [0.26, 0.68] | 0.11 [0.06, 0.23] | 0.09 [0.06, 0.15] |
| Random drift 10% | 2.81 [1.70, 4.65] | 0.20 [0.09, 0.45] | 0.39 [0.14, 0.90] |
| Common drift 10% | 6.69 [4.58, 10.51] | 0.39 [0.26, 0.62] | 2.19 [1.47, 3.46] |

### BeH2

| Change | Loss-aware | Loss-aware, 0.32M calibration | Separate loss rates |
|---|---:|---:|---:|
| No change | 0.09 [0.05, 0.20] | 0.47 [0.28, 0.84] | 0.12 [0.06, 0.28] |
| No calibration loss | 0.12 [0.08, 0.20] | 0.37 [0.25, 0.52] | 0.08 [0.05, 0.14] |
| Double calibration loss | 0.19 [0.11, 0.33] | 0.30 [0.17, 0.58] | 0.10 [0.05, 0.20] |
| Uneven orbitals | 0.07 [0.05, 0.12] | 0.42 [0.22, 0.70] | 0.08 [0.05, 0.14] |
| Five times the loss | 0.01 [0.00, 0.01] | 0.03 [0.01, 0.04] | 0.01 [0.00, 0.01] |
| Combined | 0.48 [0.23, 0.91] | 0.38 [0.20, 0.67] | 0.64 [0.29, 1.28] |
| Random drift 3% | 1.11 [0.53, 2.51] | 0.76 [0.45, 1.36] | 1.24 [0.52, 3.00] |
| Random drift 10% | 3.19 [1.73, 5.63] | 1.24 [0.76, 1.97] | 3.83 [1.86, 7.44] |
| Common drift 10% | 2.52 [2.28, 2.78] | 0.93 [0.80, 1.08] | 1.35 [1.23, 1.48] |

"Combined" has no calibration loss, uneven orbitals and 3% random drift.

## What this shows

- **Loss assumptions are safe.** The loss-aware planner won in every loss
  scenario on every molecule, even at five times the loss.
- **Drift is not.** On LiH and BeH2 the planner moves millions of shots to
  calibration and then trusts it. It allows weights that amplify readout
  errors, which drift turns into energy error. With 10% common drift its RMSE
  reached 3.1 mHa on both, against 1.2 and 1.9 for the current planner.
- **Keeping calibration at 0.32M is more robust.** That version beat the
  current planner in every scenario on H4 and LiH. On BeH2 its result under
  each drift alone was not distinguishable from the current planner.
- **Separate loss rates** cost little without stress and helped most when
  calibration and endpoint loss differed. They did not fix drift.

The current planner also suffers under 10% common drift, with an RMSE of 1.2
to 2.0 mHa. No planner here is adequate for that case.

A [drift penalty](DRIFT_AWARE_PLANNER.md), handled like the loss penalty, was
tested next. It removed these failures.

## Limits

- Drift is a single step between calibration and endpoint. Its sizes are
  assumptions and do not come from device data.
- Water was left out for cost. One geometry per molecule.
- Coherent ZZ has no effect on these references.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.planner_stress --system beh2 --family 6401 \
  --cache CACHE --output OUT
```
