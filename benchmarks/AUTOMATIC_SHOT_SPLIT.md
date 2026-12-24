# Letting the planner choose the calibration shots

**Exploratory screen, simulation only.** A corrected planner that also picks
its readout calibration shots cut mean squared error by 41–75% on four
molecules at 16M total shots. It was close to the best fixed split on each.

Runner: [`automatic_shot_split.py`](automatic_shot_split.py).
Results: [`automatic_shot_split.json`](automatic_shot_split.json).
Background: [fixed splits](READOUT_SHOT_SPLIT.md).

## What changed

The archived planner penalizes calibration error as if every qubit's readout
error were independent. The correction it plans for uses fitted correlated
blocks. The new penalty is the first-order error of those blocks.

A run spends 0.32M shots on calibration, then the pilot. The planner picks
weights, endpoint counts and extra calibration together from data available
at that point. Extra calibration and the endpoint follow.

## Results

Values are mean squared error relative to the current planner, with 95%
paired bootstrap intervals. Below 1 is better. All arms here use the fixed
group library.

| Molecule | Old penalty, 1.28M | New, 0.32M | New, 1.28M | New, 5.12M | New, automatic | Chosen on average |
|---|---:|---:|---:|---:|---:|---:|
| Water | 0.64 [0.61, 0.67] | 0.59 [0.54, 0.65] | 0.65 [0.60, 0.70] | 0.87 [0.78, 0.96] | 0.59 [0.53, 0.64] | 0.34M |
| H4 | 0.55 [0.52, 0.58] | 0.57 [0.55, 0.59] | 0.60 [0.58, 0.63] | 0.86 [0.82, 0.90] | 0.57 [0.55, 0.60] | 0.38M |
| LiH | 0.32 [0.16, 0.72] | 0.26 [0.14, 0.50] | 0.30 [0.16, 0.60] | 0.22 [0.12, 0.45] | 0.25 [0.14, 0.50] | 4.16M |
| BeH2 | 0.67 [0.47, 0.96] | 0.74 [0.56, 0.99] | 0.68 [0.50, 0.98] | 0.51 [0.38, 0.75] | 0.40 [0.29, 0.60] | 5.76M |

Families are 6201–6216 for water and 6201–6232 for the others. The method
was frozen before they ran.

- **LiH gains mostly from better weights.** With 0.32M calibration shots, RMS
  readout error fell from 0.54 to 0.12 mHa. Extra calibration added little.
- **BeH2 gains from both.** The planner always reaches its cap of half the
  available shots.
- **Water and H4** keep nearly all shots at the endpoint, as they should.
- With 0.32M shots, predicted RMS readout error was within 13% of the actual
  value on every molecule. With 5.12M it was 29–53% too low, probably because
  lost electrons bias the calibration itself.
- The library is not needed on BeH2. The automatic plan with the existing
  groups reached 0.38 there, and 0.27 on LiH.

## Limits

- One geometry per molecule, and no thresholds were declared.
- The planner here ignores electron loss in state preparation. That is now
  the main bias on LiH and BeH2, and the next screen addresses it.
- Coherent ZZ has no effect on these Hartree–Fock references. Readout drift
  is not modelled.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.automatic_shot_split --system lih --family 6201 \
  --cache CACHE --output OUT
```
