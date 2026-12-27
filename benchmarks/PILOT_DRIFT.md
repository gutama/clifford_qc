# The new pilot under readout drift

**Exploratory screen, simulation only.** The half-size new pilot keeps working
when readout drifts, including when the drift starts before the pilot. With the
drift-aware planner it beats the current method on all five systems, with and
without drift, at 16M total shots.

**Correction, 2026-12-27.** The drift rows below have timing errors. In every
drift row, the final gate probe was simulated with undrifted readout. In the
"before" rows, the planner also sized its pre-drift calibration with pilot data
taken after the drift, which a real device cannot do. This screen has not been
rerun. The later [confirmatory test](JOINT_PLANNER_CONFIRMATORY.md) had the
same errors. Its tests still met their limits when its families were rerun with
both corrected, but a claim needs a new test on new families. See its
[correction](JOINT_PLANNER_CONFIRMATORY.md#correction-2026-12-27).

Runner: [`pilot_drift.py`](pilot_drift.py).
Results: [`pilot_drift.json`](pilot_drift.json).

## Question

In [the drift screen](DRIFT_AWARE_PLANNER.md), readout drifts only after the
pilot. The [new pilot](EFFICIENT_PILOT.md) relies on the planned covariance, so
outdated readout rates could hurt it. Here drift starts either before or after
the pilot. All calibration, including the extra shots, comes before the drift.

## Results

Total RMSE in mHa, then mean squared error ratios with 95% paired bootstrap
intervals. "Both" compares the drift-aware planner and new pilot with the
current method. "Pilot alone" compares the new pilot with the current one when
both use the drift-aware planner.

| System | Drift | Current | Planner | Planner + pilot | Both, MSE ratio | Pilot alone, MSE ratio |
|---|---|---:|---:|---:|---:|---:|
| BeH2 | None | 0.35 | 0.23 | 0.19 | 0.304 [0.195, 0.530] | 0.72 [0.56, 0.99] |
| BeH2 | Random 10%, after | 0.68 | 0.22 | 0.20 | 0.090 [0.054, 0.173] | 0.83 [0.61, 1.16] |
| BeH2 | Random 10%, before | 0.68 | 0.20 | 0.21 | 0.095 [0.058, 0.187] | 1.08 [0.86, 1.31] |
| BeH2 | Common 10%, after | 1.98 | 0.24 | 0.20 | 0.011 [0.008, 0.014] | 0.73 [0.54, 1.05] |
| BeH2 | Common 10%, before | 1.98 | 0.23 | 0.21 | 0.011 [0.008, 0.015] | 0.85 [0.63, 1.18] |
| BeH2 | One qubit doubles, after | 2.61 | 0.29 | 0.25 | 0.009 [0.005, 0.017] | 0.74 [0.49, 1.24] |
| BeH2 | One qubit doubles, before | 2.61 | 0.31 | 0.23 | 0.008 [0.005, 0.012] | 0.56 [0.45, 0.71] |
| LiH | None | 0.80 | 0.17 | 0.14 | 0.031 [0.017, 0.064] | 0.65 [0.41, 1.02] |
| LiH | Random 10%, after | 0.91 | 0.18 | 0.15 | 0.029 [0.016, 0.055] | 0.76 [0.45, 1.22] |
| LiH | Random 10%, before | 0.92 | 0.16 | 0.14 | 0.024 [0.015, 0.046] | 0.77 [0.60, 1.02] |
| LiH | Common 10%, after | 1.42 | 0.31 | 0.26 | 0.033 [0.020, 0.056] | 0.69 [0.48, 0.98] |
| LiH | Common 10%, before | 1.43 | 0.31 | 0.28 | 0.038 [0.024, 0.064] | 0.80 [0.53, 1.19] |
| LiH | One qubit doubles, after | 1.62 | 0.22 | 0.18 | 0.013 [0.008, 0.021] | 0.69 [0.42, 1.10] |
| LiH | One qubit doubles, before | 1.61 | 0.22 | 0.18 | 0.013 [0.007, 0.025] | 0.67 [0.53, 0.89] |
| H4 | None | 0.90 | 0.65 | 0.50 | 0.302 [0.252, 0.356] | 0.58 [0.44, 0.75] |
| H4 | Random 10%, after | 1.08 | 0.66 | 0.50 | 0.212 [0.145, 0.319] | 0.57 [0.44, 0.75] |
| H4 | Random 10%, before | 0.99 | 0.62 | 0.49 | 0.247 [0.184, 0.333] | 0.62 [0.54, 0.71] |
| H4 | Common 10%, after | 2.07 | 0.68 | 0.51 | 0.061 [0.054, 0.068] | 0.56 [0.43, 0.74] |
| H4 | Common 10%, before | 2.01 | 0.62 | 0.50 | 0.063 [0.058, 0.068] | 0.66 [0.56, 0.76] |
| H4 | One qubit doubles, after | 2.17 | 0.66 | 0.50 | 0.054 [0.045, 0.067] | 0.58 [0.44, 0.75] |
| H4 | One qubit doubles, before | 2.11 | 0.62 | 0.50 | 0.057 [0.048, 0.068] | 0.67 [0.58, 0.76] |
| Equilibrium water | None | 0.49 | 0.22 | 0.17 | 0.125 [0.070, 0.263] | 0.65 [0.51, 0.82] |
| Equilibrium water | Random 10%, after | 0.45 | 0.22 | 0.18 | 0.156 [0.098, 0.270] | 0.68 [0.55, 0.84] |
| Equilibrium water | Random 10%, before | 0.42 | 0.21 | 0.19 | 0.193 [0.127, 0.329] | 0.80 [0.56, 1.06] |
| Equilibrium water | Common 10%, after | 1.62 | 0.32 | 0.26 | 0.025 [0.018, 0.035] | 0.64 [0.52, 0.79] |
| Equilibrium water | Common 10%, before | 1.61 | 0.28 | 0.27 | 0.027 [0.022, 0.034] | 0.91 [0.67, 1.24] |
| Equilibrium water | One qubit doubles, after | 1.48 | 0.24 | 0.19 | 0.017 [0.012, 0.027] | 0.63 [0.53, 0.78] |
| Equilibrium water | One qubit doubles, before | 1.51 | 0.23 | 0.20 | 0.017 [0.012, 0.025] | 0.73 [0.57, 0.94] |
| Stretched water | None | 1.14 | 0.79 | 0.68 | 0.355 [0.295, 0.437] | 0.73 [0.66, 0.81] |
| Stretched water | Random 10%, after | 1.16 | 0.79 | 0.67 | 0.339 [0.262, 0.452] | 0.74 [0.67, 0.82] |
| Stretched water | Random 10%, before | 1.23 | 0.80 | 0.67 | 0.293 [0.215, 0.416] | 0.69 [0.58, 0.83] |
| Stretched water | Common 10%, after | 2.65 | 0.85 | 0.72 | 0.074 [0.061, 0.091] | 0.71 [0.64, 0.80] |
| Stretched water | Common 10%, before | 2.71 | 0.90 | 0.73 | 0.072 [0.062, 0.087] | 0.65 [0.58, 0.73] |
| Stretched water | One qubit doubles, after | 2.65 | 0.81 | 0.69 | 0.068 [0.050, 0.093] | 0.73 [0.66, 0.81] |
| Stretched water | One qubit doubles, before | 2.76 | 0.92 | 0.69 | 0.062 [0.047, 0.084] | 0.56 [0.43, 0.73] |

- **Both together:** the interval lies below 1 in all 35 cells. The highest
  upper limit is 0.53, for BeH2 without drift.
- **Pilot alone:** the interval lies below 1 in 23 of 35 cells, including every
  one on H4 and stretched water. The other 12 are five of seven on BeH2, five
  of seven on LiH and two of seven on equilibrium water. Only BeH2 with random
  drift before the pilot has a ratio above 1 (1.08).

## Limits

- Families 8401–8424 for H4, LiH and BeH2, but only 8401–8408 for each water.
- Methods and families were committed before the run. No thresholds were
  declared, and the intervals are not corrected for 35 comparisons.
- Cells for one system reuse its families, so they are not independent.
- Drift is a single change with an assumed size, not device data. Drift during
  the pilot or the endpoint was not simulated.
- Coherent ZZ has no effect on these references.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.pilot_drift --system h4 --family 8401 \
  --cache CACHE --output OUT
```
