# Equilibrium water

**Exploratory screen, simulation only.** The drift-aware planner and the new
pilot both carry over from stretched water to the equilibrium geometry. Without
drift, using both cuts the total RMSE from 0.40 to 0.17 mHa at 16M total shots.

Runner: [`equilibrium_water.py`](equilibrium_water.py).
Results: [`equilibrium_water.json`](equilibrium_water.json).
Basis: [`build_h2o_equilibrium_basis.py`](build_h2o_equilibrium_basis.py).

## Setup

Earlier water results use O–H bonds at twice their equilibrium length. This
screen uses the equilibrium length with the same orbitals, basis recipe,
compiler and noise. As a check, the recipe rebuilds stretched water and gives
its stored energy to 1.4e-10 Ha. Three of the six directions then differ in
some of their determinants.

The bank has 1,299 groups. The group library was chosen on family 8200 and
committed, with the methods, before families 8201–8216 ran.

## Drift-aware planner

Current planner → drift-aware planner, in mHa. Both use the current pilot.
Ratios are of mean squared error, with 95% paired bootstrap intervals.

| Readout drift | Bias | RMSE | MSE ratio | Better |
|---|---:|---:|---:|---:|
| None | +0.19 → +0.07 | 0.40 → 0.20 | 0.246 [0.162, 0.377] | 16/16 |
| Random 3% | +0.21 → +0.07 | 0.40 → 0.20 | 0.256 [0.186, 0.365] | 16/16 |
| Random 10% | +0.26 → +0.07 | 0.46 → 0.20 | 0.189 [0.134, 0.307] | 16/16 |
| Common 10% | +1.48 → +0.22 | 1.52 → 0.29 | 0.036 [0.030, 0.043] | 16/16 |
| One qubit doubles | +1.24 → +0.11 | 1.35 → 0.22 | 0.028 [0.019, 0.043] | 16/16 |

The drift allowance matters most for the two large drifts. The same planner
without it has RMSE 0.71 for the common drift and 1.05 for the jump.

## New pilot

All arms use the drift-aware planner, without drift. Ratios are against the
current pilot.

| Pilot | Direction error | Bias | RMSE | MSE ratio |
|---|---:|---:|---:|---:|
| Current | 0.066 | +0.075 | 0.201 | 1.00 [1.00, 1.00] |
| New, old groups | 0.025 | +0.036 | 0.188 | 0.87 [0.80, 0.95] |
| New, new groups | 0.017 | +0.036 | 0.188 | 0.88 [0.75, 1.00] |
| New, new groups, half the shots | 0.029 | +0.039 | 0.173 | 0.74 [0.66, 0.81] |

The new planner and the half-size pilot together, against the current method,
give a ratio of 0.18 [0.12, 0.29] and are better in 16 of 16 families.

## Limits

- Sixteen families, no declared thresholds.
- The new pilot was not tested with drift.
- The planner here uses its own group library. One library for several
  geometries was not tested; only 24 groups are shared with stretched water's.
- Coherent ZZ has no effect on this reference, as for the other molecules.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.equilibrium_water --family 8201 --cache CACHE --output OUT
```
