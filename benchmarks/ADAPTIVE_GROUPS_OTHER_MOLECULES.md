# Do better measurement groups help beyond water?

**Exploratory screen, simulation only.** The [water result](H2O_ADAPTIVE_GROUPS.md)
carries over to H4. It does not carry over to LiH or BeH2, where readout
calibration limits accuracy, not endpoint shots.

Runner: [`h2o_adaptive_groups.py`](h2o_adaptive_groups.py).
Results: [`adaptive_groups_other_molecules.json`](adaptive_groups_other_molecules.json).

## Results

Each molecule uses families 6001–6016 and a library chosen on family 6000.
The number of groups, shots, pilot and calibrations are equal within a
molecule. Settings were carried over from water unchanged. Shot variance is
in mHa². RMSE is in mHa and combines the error before endpoint shot noise
with the shot variance.

| Molecule (groups) | Arm | Shot variance | RMSE | CZs per shot |
|---|---|---:|---:|---:|
| H4 (433) | Current planner | 0.547 | 0.84 | 1.49 |
| | Existing groups, converged | 0.421 | 0.74 | 1.20 |
| | Library | 0.273 | 0.62 | 1.26 |
| LiH (213) | Current planner | 0.018 | 0.56 | 1.09 |
| | Existing groups, converged | 0.014 | 0.65 | 0.79 |
| | Library | 0.011 | 0.65 | 0.50 |
| BeH2 (32) | Current planner | 0.004 | 0.31 | 1.60 |
| | Existing groups, converged | 0.004 | 0.37 | 2.35 |
| | Library | 0.003 | 0.32 | 2.23 |

Mean squared error relative to the current planner, with 95% paired
bootstrap intervals over families:

| Molecule | Converged | Library | Library better in |
|---|---:|---:|---:|
| H4 | 0.77 [0.74, 0.81] | 0.56 [0.51, 0.60] | 16/16 |
| LiH | 1.34 [1.08, 1.99] | 1.34 [1.06, 2.06] | 6/16 |
| BeH2 | 1.43 [1.02, 2.02] | 1.07 [0.88, 1.23] | 7/16 |

Groups chosen for each family matched the library on every molecule. The
mean squared error differed by 0.1% or less.

## Why LiH and BeH2 do not gain (post hoc)

Replacing one fitted calibration at a time with its true value shows where
the current planner's error comes from.

| SD across families (mHa) | H4 | LiH | BeH2 |
|---|---:|---:|---:|
| Endpoint shot noise | 0.74 | 0.13 | 0.06 |
| Readout calibration | 0.15 | 0.53 | 0.15 |
| Gate calibration | 0.02 | 0.01 | 0.03 |

Preparation loss adds a nearly constant 0.13–0.28 mHa. Converged plans on LiH
and BeH2 save shot noise that hardly matters and raise the readout
calibration error, to 0.65 and 0.29 mHa.

The archived planner penalizes calibration error, but running it for 40
refits did not help. Its RMSE was 0.64 on LiH and 0.38 on BeH2. Its penalty
assumes independent readout errors, while the correction uses fitted
correlated blocks. That mismatch is a likely cause and has not been tested.

## Limits

- Coherent ZZ has no effect here. It acts on qubits that are still in
  definite states for this Hartree–Fock reference, so these screens say
  nothing about ZZ robustness.
- One geometry per molecule. No thresholds were declared.
- The candidate score uses planned shot variance only, not calibration error.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.h2o_adaptive_groups --sources --system h4 --family 6001 \
  --library benchmarks/adaptive_groups_library_h4.json --cache CACHE --output OUT
```
