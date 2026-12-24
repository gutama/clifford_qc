# Planning for lost electrons

**Exploratory screen, simulation only.** Adding state-preparation loss to the
[automatic planner](AUTOMATIC_SHOT_SPLIT.md) lowered mean squared error on H4,
LiH and BeH2. The average also fell on water, where the test is small.
Against the current planner, the full method cut it by 46–94%.

Runner: [`loss_aware_planner.py`](loss_aware_planner.py).
Results: [`loss_aware_planner.json`](loss_aware_planner.json).

## Method

A lost electron changes the endpoint state. Calibration states lose electrons
too, so the readout correction already absorbs part of the effect. Both
shifts are linear in the loss rate of each orbital.

The planner treats those rates as unknown, with a standard deviation of
0.001, and penalizes weights that respond to them. It never sees the
simulated rate, 0.001 divided by the number of electrons. On families used
earlier, any assumed scale from 0.0003 to 0.003 gave similar results.

## Results

Total error combines the error before endpoint shot noise with the shot
variance. Every run uses 16M shots.

| Molecule | Families | Current RMSE | Automatic RMSE | With loss RMSE | Bias, automatic | Bias, with loss |
|---|---:|---:|---:|---:|---:|---:|
| Water | 8 | 1.08 | 0.83 | 0.79 | +0.41 | +0.30 |
| H4 | 32 | 0.86 | 0.66 | 0.62 | +0.35 | +0.24 |
| LiH | 32 | 0.57 | 0.28 | 0.18 | +0.24 | +0.08 |
| BeH2 | 32 | 0.36 | 0.21 | 0.09 | +0.20 | +0.01 |

Units are mHa. Mean squared error ratios, with 95% paired bootstrap
intervals:

| Molecule | With loss / automatic | With loss / current |
|---|---:|---:|
| Water | 0.92 [0.83, 1.00] | 0.54 [0.48, 0.60] |
| H4 | 0.87 [0.84, 0.90] | 0.52 [0.48, 0.56] |
| LiH | 0.42 [0.31, 0.57] | 0.10 [0.06, 0.19] |
| BeH2 | 0.18 [0.14, 0.23] | 0.06 [0.04, 0.11] |

Families are new: 6301–6308 for water and 6301–6332 for the others. The
method was frozen before they ran.

With loss planned for, 0.32M calibration shots gave the same error as the
automatic split on water and H4, and nearly the same on LiH (0.21 mHa). BeH2
still needs the extra calibration (0.22 against 0.09 mHa).

## What remains

The remaining bias on H4 and LiH is mostly the pilot's choice of direction,
which averages 0.20 and 0.08 mHa. After subtracting it, the bias is 0.04 mHa
on H4 and below 0.01 on LiH and BeH2. This check was not run for water.

## Limits

- **Readout drift after calibration breaks this planner on LiH and BeH2.** See
  the [stress test](PLANNER_STRESS.md) and the
  [drift penalty](DRIFT_AWARE_PLANNER.md) that followed.
- The model assumes each orbital loses electrons at the same rate in
  calibration and at the endpoint. The stress test found this matters little.
- The simulation loses at most one electron, with equal rates.
- One geometry per molecule. No thresholds were declared.
- Coherent ZZ has no effect on these Hartree–Fock references.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.loss_aware_planner --system beh2 --family 6301 \
  --cache CACHE --output OUT
```
