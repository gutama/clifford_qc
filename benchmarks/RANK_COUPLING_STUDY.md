# Adaptive rank, coupling-targeted pilots and independent validation

**Status: declared, not yet run.** Simulation only.

## Question

At the same total number of shots, what does each of three ingredients buy when readout drifts after
calibration?

1. a subspace rank chosen from the data,
2. a pilot aimed at the off-diagonal couplings that set the direction error,
3. an energy estimated from shots, and a calibration, that had no part in choosing the direction.

## Design

| Cell | Reference | Generators | Words / settings | Overlap eigenvalues |
|---|---|---:|---:|---|
| `beh2_q20` (primary) | BeH2, 80/20 Hartree-Fock and leading double | 5 | 295 / 32 | 0.2 to 1.8 |
| `beh2_q45` | same, 55/45: nearly dependent generators | 5 | 295 / 32 | 0.005 to 1.995 |
| `h2o_hf` (secondary) | stretched H2O, registered packet bank | 7 | 16,811 / 1,344 | 3e-5 to 1 |
| `h2o_corr` | same, two-determinant CI reference | 7 | 16,811 / 1,344 | similar |

Budgets are 1M, 4M and 16M shots (`h2o_corr`: 16M only). Every arm spends exactly the budget: 5% readout calibration, 12.5%
pilot, the rest endpoint. Plug-in arms have no endpoint and put everything after calibration into the
pilot. Fresh arms split the same 5% calibration in two, half before the drift and half after it.

Readout follows the archived Guadalupe rates with correlated blocks. Drift is one step after the
first calibration: none, 10% random, 10% common, or one qubit doubled. Gate noise, preparation loss
and coherent ZZ are off, unlike in [CORRELATED_COMBINED.md](CORRELATED_COMBINED.md).

Arms are `uniform/full`, `targeted/full`, `targeted/overlap`, `targeted/coupling`, `fresh/full`,
`fresh/coupling`, `plugin/full` and `plugin/coupling`. The rules are defined in the docstring of
[`rank_coupling_study.py`](rank_coupling_study.py). Arms that pick the same direction share one
endpoint draw.

## Contrasts

Errors are against the exact root of the full bank. Each contrast is a ratio of family means, averaged
over the three drift scenarios, with a paired family bootstrap at 98.75% (Bonferroni over four).
An ingredient helps if the whole interval is below 1 and hurts if it is above 1.

| Contrast | Arms | Quantity |
|---|---|---|
| pilot | `targeted/full` / `uniform/full` | direction (selection) error |
| rank | `targeted/coupling` / `targeted/full` | squared error, averaged over endpoint shot noise |
| fresh | `fresh/coupling` / `targeted/coupling` | squared error, averaged over endpoint shot noise |
| validation | `fresh/coupling` / `plugin/coupling` | sampled squared error |

The primary cell is `beh2_q20` at 16M. The others are secondary and carry no further correction.

A family whose endpoint denominator is unusable in either arm is left out of that ratio and counted.
It counts as a miss for coverage.

Families are 1000-1199 for BeH2, 1000-1011 for `h2o_hf` and 1000-1007 for `h2o_corr`.

## What development runs showed

These used other seeds and changed the method before this page was written.

- A first version also required a direction's norm to stand 3 standard errors above zero. On
  `beh2_q45` that dropped a direction worth 316 mHa. The separate cutoff was removed.
- The pilot first fitted word means with weights from the same shots. Because calibration and drift
  errors scale the measured moments, this biased stretched-H2O pilot energies by +16 mHa on average at
  2M shots. The pilot now splits its shots and weights each half by the other.
- On `beh2_q20` and both H2O cells the rank rule changed nothing or almost nothing at 16M. We expect it
  to matter only at small budgets or for nearly dependent generators.
