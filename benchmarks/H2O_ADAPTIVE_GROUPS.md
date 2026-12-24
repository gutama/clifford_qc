# Better measurement groups for stretched water

**Exploratory screen, simulation only.** New measurement groups lowered
endpoint shot variance by 23% at equal shots, beyond a 33% gain from running
the existing planner to convergence. One fixed library of new groups did as
well as groups chosen for each run.

Runner: [`h2o_adaptive_groups.py`](h2o_adaptive_groups.py).
Results: [`h2o_adaptive_groups.json`](h2o_adaptive_groups.json).
Library: [`h2o_adaptive_groups_library.json`](h2o_adaptive_groups_library.json).

## Results

Averages over eight new noise and pilot families (6001–6008). Every arm uses
11.08M endpoint shots, 1,344 groups and the same pilot and calibrations.

| Arm | Shot variance (mHa²) | Bias (mHa) | Total RMSE (mHa) | CZs per shot |
|---|---:|---:|---:|---:|
| Current planner, three refits | 0.947 | 0.52 | 1.13 | 1.85 |
| Existing groups, converged | 0.638 | 0.49 | 0.98 | 1.55 |
| Library chosen for family 6000 | 0.494 | 0.44 | 0.88 | 2.05 |
| Groups chosen for each family | 0.494 | 0.44 | 0.88 | 2.05 |

The order current, converged, library held in all eight families, for shot
variance and for mean squared error. The library's mean squared error is 40%
below the current planner's. Per-family groups changed it by at most 0.3%
relative to the library.

RMSE combines the error before endpoint shot noise with the shot variance.
It includes calibration error and the pilot's direction error, which averages
0.33 mHa and is the same in every arm.

## How groups are chosen

Every existing group is a product of one commuting two-qubit measurement on
each of five fixed qubit pairs, with at most one CZ per pair. There are 15
such measurements per pair, so 15⁵ = 759,375 groups obey the same limit of
five CZs per circuit. Each round scores all of them, adds the best 1,000,
reoptimizes, and prunes back to 1,344 while keeping the estimator exact on
the fixed-spin sector.

A candidate is scored by the exact drop in planned variance if it received
1/300 of the shots. The usual price, for an infinitesimal share, favoured
words with almost no shots and found only a 3% gain in a trial on
family 6000.

## Limits

- The gain is not general. It holds for H4 but not LiH or BeH2, as the
  [follow-up](ADAPTIVE_GROUPS_OTHER_MOLECULES.md) shows.
- Coherent ZZ has no effect on this Hartree–Fock reference, so ZZ robustness
  is untested.
- One geometry and reference state. The target direction hardly
  changes between runs here, which is probably why one library is enough.
- New groups use 11% more CZs per shot than the current planner and 32% more
  than the converged one. The simulation includes that gate noise, but
  circuits on other hardware may cost more.
- The search heuristic has no optimality proof.
- The method was developed on family 6000. No thresholds were declared before
  the eight test families ran.
- Archived planners and records are unchanged.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.h2o_adaptive_groups --family 6001 --cache CACHE \
  --library benchmarks/h2o_adaptive_groups_library.json --output OUT
```
