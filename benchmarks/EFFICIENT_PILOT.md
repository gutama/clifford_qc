# A more efficient pilot

**Exploratory screen, simulation only.** A pilot that weights its data by their
expected noise needs half the shots and still chooses a better direction. With
the saved shots moved to the endpoint, total mean squared error fell by 21% to
40% on four molecules at 16M total shots.

Runner: [`efficient_pilot.py`](efficient_pilot.py).
Results: [`efficient_pilot.json`](efficient_pilot.json).

## Why

The pilot chooses the trial direction. An imperfect direction always gives an
energy that is too high. On the 16 water families of the
[confirmatory test](DRIFT_PLANNER_CONFIRMATORY.md), this explains 0.37 of the
0.41 mHa bias. The error falls quickly with more pilot shots, so it comes from
pilot shot noise.

## Method

The current pilot averages repeated readings of a word by shot count. The new
one estimates all words together by constrained least squares, using the
planned covariance of each measurement group. Half of its shots are uniform.
The rest go where they lower the direction error most.

On development families (6501–6508), the averaging alone, with old groups and
uniform shots, cut water's direction error from 0.29 to 0.05 mHa. The new
groups matter little.

## Results

Mean squared error relative to the current pilot, with 95% paired bootstrap
intervals. Every arm uses the drift-aware planner for the endpoint.

| Molecule | Families | Old groups | New groups | New groups, half the pilot |
|---|---:|---:|---:|---:|
| Stretched water | 16 | 0.88 [0.83, 0.93] | 0.87 [0.82, 0.92] | 0.79 [0.74, 0.85] |
| H4 | 24 | 0.70 [0.56, 0.87] | 0.68 [0.55, 0.82] | 0.60 [0.48, 0.73] |
| LiH | 24 | 0.77 [0.47, 1.17] | 0.90 [0.60, 1.33] | 0.60 [0.49, 0.78] |
| BeH2 | 24 | 0.79 [0.66, 0.94] | 0.89 [0.74, 1.07] | 0.75 [0.60, 0.91] |

With the current pilot and with the new half-size pilot (mHa):

| Molecule | Direction error | Bias | Total RMSE |
|---|---:|---:|---:|
| Stretched water | 0.255 → 0.124 | +0.26 → +0.13 | 0.76 → 0.68 |
| H4 | 0.248 → 0.055 | +0.27 → +0.09 | 0.64 → 0.50 |
| LiH | 0.080 → 0.020 | +0.10 → +0.04 | 0.18 → 0.14 |
| BeH2 | 0.004 → 0.004 | -0.04 → -0.03 | 0.23 → 0.20 |

Families are 8001–8016 for water and 8001–8024 for the others. The method was
committed before they ran.

## Limits

- The planned covariance comes from the known Hartree–Fock state. A state with
  unknown noise would need its covariance estimated first.
- No readout drift was simulated here.
- One geometry per molecule. Coherent ZZ has no effect on these references.
- No thresholds were declared. The half-size pilot was not tuned further.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.efficient_pilot --system h4 --family 8001 \
  --cache CACHE --output OUT
```
