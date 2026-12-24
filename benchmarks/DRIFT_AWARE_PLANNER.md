# Planning for readout drift

**Exploratory, simulation only. The planner narrowly missed its bar.** The
95% interval of its error ratio had to lie below 1 in every scenario. It did
in 34 of 35. The miss is BeH2 under the combined change: 0.49, with an
interval up to 1.10. The drift failures from the
[previous stress test](PLANNER_STRESS.md) are gone.

A later [confirmatory test](DRIFT_PLANNER_CONFIRMATORY.md) with more families
passed on all four molecules, including the case missed here.

Runner: [`drift_aware_planner.py`](drift_aware_planner.py).
Results: [`drift_aware_planner.json`](drift_aware_planner.json).

## Method

If readout rates move after calibration, the correction uses old rates. Each
corrected average then shifts in proportion to the change. The planner treats
the relative change of every rate as unknown, plus one change shared by all
rates, each with a standard deviation of 10%. It also keeps calibration and
endpoint loss as separate unknowns. It is never told the scenario.

The 10% was chosen on 5 to 12 families per molecule that had been used
before. There, 3% and 30% also removed the drift failures, and 1% was too
weak for BeH2. It is not based on device data.

## Results

Mean squared error relative to the current planner under the same change, with
95% paired bootstrap intervals. Below 1 is better. H4, LiH and BeH2 use
families 6501–6524. Water uses 6501–6508 and only the drift scenarios, for
cost. The method, prior, families and bar were committed before these ran.

| Change | Water | H4 | LiH | BeH2 |
|---|---:|---:|---:|---:|
| No change | 0.52 [0.46, 0.59] | 0.47 [0.45, 0.50] | 0.09 [0.05, 0.18] | 0.34 [0.21, 0.67] |
| Random drift 3% | 0.51 [0.42, 0.64] | 0.46 [0.44, 0.49] | 0.09 [0.05, 0.18] | 0.33 [0.20, 0.70] |
| Random drift 10% | 0.44 [0.33, 0.61] | 0.34 [0.29, 0.40] | 0.08 [0.04, 0.17] | 0.19 [0.10, 0.44] |
| Common drift 10% | 0.11 [0.09, 0.12] | 0.09 [0.09, 0.10] | 0.06 [0.04, 0.08] | 0.01 [0.01, 0.01] |
| One qubit doubles | 0.06 [0.03, 0.15] | 0.05 [0.04, 0.08] | 0.02 [0.01, 0.04] | 0.01 [0.01, 0.02] |
| No calibration loss | not run | 0.49 [0.45, 0.52] | 0.12 [0.08, 0.19] | 0.34 [0.20, 0.68] |
| Double calibration loss | not run | 0.57 [0.50, 0.65] | 0.09 [0.04, 0.28] | 0.53 [0.34, 0.91] |
| Uneven orbitals | not run | 0.49 [0.45, 0.53] | 0.05 [0.03, 0.11] | 0.37 [0.22, 0.69] |
| Five times the loss | not run | 0.23 [0.20, 0.25] | 0.04 [0.03, 0.08] | 0.04 [0.03, 0.05] |
| Combined | not run | 0.47 [0.42, 0.53] | 0.19 [0.11, 0.36] | 0.49 [0.27, 1.10] |

RMSE in mHa for the scenarios with drift, and with no change:

| Molecule | Change | Current | Separate loss rates | With drift penalty |
|---|---|---:|---:|---:|
| Water | No change | 1.13 | 0.81 | 0.81 |
| Water | Common drift 10% | 2.66 | 1.33 | 0.87 |
| Water | One qubit doubles | 3.55 | 1.23 | 0.86 |
| H4 | No change | 0.86 | 0.61 | 0.59 |
| H4 | Common drift 10% | 2.03 | 0.96 | 0.62 |
| H4 | One qubit doubles | 2.59 | 1.21 | 0.60 |
| LiH | No change | 0.67 | 0.21 | 0.20 |
| LiH | Common drift 10% | 1.42 | 1.75 | 0.34 |
| LiH | One qubit doubles | 1.57 | 2.14 | 0.23 |
| BeH2 | No change | 0.36 | 0.11 | 0.21 |
| BeH2 | Common drift 10% | 2.02 | 2.21 | 0.22 |
| BeH2 | One qubit doubles | 2.41 | 3.64 | 0.25 |

"Combined" has no calibration loss, uneven orbitals and 3% random drift. In
"one qubit doubles", both readout rates of a random qubit double after
calibration. The penalty is not built for that change.

## What this shows

- **Drift protection works.** Under 10% common drift, RMSE on BeH2 fell from
  2.02 to 0.22 mHa and on LiH from 1.42 to 0.34.
- **It costs accuracy on BeH2 when nothing drifts.** RMSE is 0.21 mHa,
  against 0.11 without the drift penalty. The current planner has 0.36. The
  other molecules lose nothing visible.
- **The miss.** On BeH2 the new error is about 0.2 mHa in every scenario. The
  current planner's error varies a lot between families, so its average, and
  the ratio, are uncertain with 24 families.

## Limits

- Drift is one step between calibration and endpoint. Drift during either
  stage is not simulated.
- The simulated loss and most drift scenarios have the form the planner
  assumes.
- One geometry per molecule. Water has eight families.
- Coherent ZZ has no effect on these Hartree–Fock references.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.drift_aware_planner --system beh2 --family 6501 \
  --cache CACHE --output OUT
```

Water used `--priors 0.1`, which runs only the drift scenarios. Its
`drift_0.1` arm is stored here as `drift`.
