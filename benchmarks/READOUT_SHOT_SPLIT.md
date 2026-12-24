# How many shots should readout calibration get?

**Exploratory screen, simulation only.** The best split depends on the
molecule. LiH and BeH2 gain from much more readout calibration. Water and H4
do not. With a fixed group library, 4 to 16 times the present calibration
lowered the average error on all four molecules.

Runner: [`readout_shot_split.py`](readout_shot_split.py).
Results: [`readout_shot_split.json`](readout_shot_split.json).
Background: [water](H2O_ADAPTIVE_GROUPS.md) and
[other molecules](ADAPTIVE_GROUPS_OTHER_MOLECULES.md).

## Results

Each run spends 16M shots. Readout calibration now takes 0.32M of them.
Extra calibration shots come out of the endpoint. Values are mean squared
error relative to the current planner with the current split, with 95% paired
bootstrap intervals. Below 1 is better.

| Molecule | Groups | 0.32M (now) | 0.64M | 1.28M | 2.56M | 5.12M |
|---|---|---:|---:|---:|---:|---:|
| Water | Current | 1 | 1.12 [1.00, 1.28] | 1.09 [0.93, 1.26] | 1.23 [1.04, 1.43] | 1.59 [1.35, 1.81] |
| Water | Library | 0.59 [0.54, 0.63] | 0.72 [0.61, 0.86] | 0.66 [0.55, 0.78] | 0.75 [0.61, 0.90] | 0.92 [0.77, 1.07] |
| H4 | Current | 1 | 0.95 [0.86, 1.04] | 1.08 [0.95, 1.27] | 1.14 [1.03, 1.25] | 1.45 [1.31, 1.61] |
| H4 | Library | 0.55 [0.51, 0.60] | 0.52 [0.46, 0.58] | 0.64 [0.53, 0.80] | 0.67 [0.60, 0.76] | 0.80 [0.71, 0.91] |
| LiH | Current | 1 | 0.72 [0.56, 0.97] | 0.52 [0.36, 0.81] | 0.40 [0.26, 0.65] | 0.35 [0.23, 0.57] |
| LiH | Library | 1.28 [1.06, 1.48] | 0.80 [0.46, 1.25] | 0.31 [0.21, 0.45] | 0.21 [0.13, 0.35] | 0.17 [0.11, 0.29] |
| BeH2 | Current | 1 | 0.88 [0.60, 1.26] | 0.73 [0.51, 1.06] | 0.62 [0.43, 0.92] | 0.43 [0.29, 0.68] |
| BeH2 | Library | 1.20 [0.98, 1.40] | 0.91 [0.62, 1.29] | 0.82 [0.57, 1.15] | 0.69 [0.48, 1.02] | 0.50 [0.33, 0.80] |

Families are new: 6101–6116 for water and 6101–6132 for the others.

## What this shows

- **Water and H4** are limited by endpoint shot noise. The library alone
  removes 41–45% of the error. Extra calibration does not clearly help, and
  the largest setting gives back much of the gain.
- **LiH** is limited by readout calibration. The library is worse than the
  current planner at the present split and better from 1.28M on. Together,
  5.12M and the library remove 83% of the error.
- **BeH2** needs calibration, not new groups. The library is no better than
  the current planner at any split.
- **One setting for all:** the library with 1.28M or 2.56M has a lower
  average error on every molecule. For BeH2 those intervals still include 1.

Choosing the split from planned shot and calibration variance could do better
than one setting. That has not been tested.

## Limits

- One geometry per molecule, and no thresholds were declared.
- Larger calibrations contain the smaller ones, but the pilot adapts to the
  calibration. Its direction then changes, so errors do not fall smoothly.
- Preparation loss leaves a bias that more shots cannot remove.
- Coherent ZZ has no effect on these Hartree–Fock references.
- Readout drift during a longer calibration is not modelled.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.readout_shot_split --system lih --family 6101 \
  --cache CACHE --output OUT
```
