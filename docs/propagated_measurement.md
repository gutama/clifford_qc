# Measurement decisions from approximate operator propagation

Use a preparation circuit to forecast the cost of measuring a **fixed real
linear Pauli target**. Choose a compiled partition and a shot schedule before
collecting calibration and endpoint records. Each nonidentity word belongs to
one setting. For a frozen ratio influence observable, this optimizes the
linearized target only.

## Minimal example

```python
import numpy as np
from clifford_qc.ir import Program
from clifford_qc.measurement import (
    AssignmentBlock, PropagatedCovariance, calibrated_scores,
    compile_block_measurement_plan, plan_propagated_measurement, varsi_partition,
)
from clifford_qc.propagation import TruncationPolicy

u = Program(2).rotor("YI", 0.7).clifford("CX", 0, 1)
target = {3: 0.7, 5: -0.4, 10: 0.2, 15: 0.5}  # ZI, XX, YY, ZZ
prior = PropagatedCovariance(u, initial=0, policy=TruncationPolicy(max_terms=8),
                             refinement_limit=32, tolerance=0.05)
blocks = [AssignmentBlock((q,), np.array([[.98, .04], [.02, .96]]))
          for q in range(2)]
codes = sorted(target)
groups = varsi_partition(2, codes, 2, target, prior).groups
settings = compile_block_measurement_plan(
    2, codes, 2, groups=groups, method="graph_state").settings
keep = [.99] * len(settings)
plan = plan_propagated_measurement(prior, settings, target, blocks, 40_000,
                                   min_calibration=2000, survival=keep)
assert sum(plan.counts) + plan.calibration_shots == 40_000
```

Compare candidate plans for the same target and budget by minimizing
`plan.objective`. Retain the ordered settings and survival factors with the
winning plan. Fit the blocks on fresh calibration data. For each setting,
evaluate `calibrated_scores(setting, target, fitted_blocks, strings, survival=p)`
on the observed strings in qubit order, qubit zero leftmost. Take the mean
per setting, sum and restore the identity offset once. For a histogram,
weight each unique string by its count. A singular fit raises an error.
By default a noisy channel gets enough calibration shots that a singular fit
has probability at most 1% if the prior matrices are right. An explicit
`min_calibration` replaces that floor. Setting it to zero opts out of the
singularity guarantee and can leave just one observation per input column.
Record any failed fits.

## Error accounting

| Source | Handling |
|---|---|
| Propagation | For each requested word the existing Heisenberg kernel reports the sum of discarded Pauli coefficient 1-norms. This bounds absolute expectation error for the empirical input, up to floating point. A retry doubles the support cap, retains the tightest bound and stops at tolerance or the specified limit. Check `above_tolerance`. |
| Input state sampling | An integer selects an exact basis input. A sequence contains independent classical draws from a diagonal input mixture before the fixed circuit. With M draws the simultaneous Hoeffding radius for exact output Pauli means is min(2, sqrt(2 log(2 × 4ⁿ / δ) / M)). Identity is exact. The bound permits reuse of the same draws across all queries. |
| Calibration | Invert independent assignment blocks, allowing arbitrary correlations within each block. Sum the signed derivatives across settings before applying each calibration column's multinomial covariance. Parallel balanced calibration uses Ncal/d samples per column of a d-outcome block. The resulting first-order variance is C/Ncal. |
| Endpoint noise | Report the ideal joint Born variance and the additional corrected-score variance due to gates and readout separately. Each setting variance divides by its own shot count. Use the shared bitstring for every reader and its cross-products. |
| Post-calibration drift | Each optional mode supplies one additive perturbation per block, with one shared zero-mean unit-variance coordinate across settings. Square each summed response and add over independent modes. This term can change the preferred partition and remains at large budgets. |

For a group with ideal score F, the known survival p mixes its output with
uniform bits with probability 1−p. The inverse score S divides nonconstant
readers by p. At the nominal channel, E[S | ideal bits] = F. Therefore
Var(S) = Var(F) + E[S²] − E[F²]. Both terms are nonnegative in the exact
model. Approximate moments can be inconsistent, so the planner clips the two
variance estimates separately at zero. It pulls same-shot products back
through local assignment matrices before propagation. Only blocks touched by
both readers branch, but each one can multiply the number of parities, so a
weight-w word can need 2^w of them. `max_products` (default 1,024) keeps the
largest terms of each product and adds the absolute sum of the rest to the
second moment's propagation radius. The number of pairs in a setting still
grows quadratically.

For the first and second corrected moments m and s, keep separate radii for
truncation and input sampling. Add their absolute radii within each moment to
obtain r and t. Each parity's combined radius is first capped at 1 + |value|,
because its exact mean lies in [−1, 1]. With protection enabled, the planning variance is the larger
of the clipped estimate and

```text
s + t − max(0, |m| − r)².
```

The two radii affect decisions only. They are never added as independent
variances to an energy estimate. The planner allocates to settings and calibration together in proportion to
the square roots of their variance coefficients. It fixes any allocation
below its floor at that floor, then redistributes the remaining budget among
the free coordinates. It repeats the constrained allocation for the settings
at the neighboring feasible calibration cycles and keeps the lower objective
after rounding. Compare the resulting
objective at the actual counts. This is a continuous allocation heuristic
with rounding. Calibration and drift sensitivities are plug-in linearizations.
The planning objective provides no confidence guarantee for the final energy
or the ordering of designs. In particular, the model assumes known gate
survival and omits uncertainty in that fit. The budget covers new calibration
and endpoint shots. Charge any hardware data used to construct the prior
separately.

## Hubbard dimer replay

Run `OPENBLAS_NUM_THREADS=1 python -m benchmarks.propagated_measurement`.
The [recorded output](propagated_measurement.json) used Python 3.12, NumPy
2.5.2 and SciPy 1.18.0. The [driver](../benchmarks/propagated_measurement.py)
uses seed 42710 for 4,096 classical input draws, then separate seeds for
calibration and endpoint outcomes. All trials share the same input sample.
The input flips the last bit with probability 0.025 before the correlated
preparation. The target is the energy of this prepared mixture in hopping
units. The constant cancels in all errors.

The simulation uses the first four archived [Guadalupe assignment
marginals](../benchmarks/configs/guadalupe_marginals.json), synthetic
0.3% simultaneous pair flips, and setting survival factors of 0.9995 per
one-qubit gate and 0.985 per CZ. A shared drift mode models 15% relative
readout-rate changes. The stress replay increases both error rates by 15%
after calibration. All arms spend 40,000 shots per trial, including at least
2,000 calibration shots. Each trial fits both four-outcome blocks concurrently.

The table averages over 500 simulated calibration fits per arm. Integrated
RMSE takes the square root of the average conditional squared bias plus
conditional endpoint variance using independent forward density evolution.
Sampled RMSE uses actual simulated multinomial endpoint records. Numbers
are rounded and depend on the random generator and numerical stack.

| Plan | Settings | Calibration | Integrated RMSE | Integrated with drift | Sampled RMSE | Sampled with drift |
|---|---:|---:|---:|---:|---:|---:|
| Uniform, selected grouping | 2 | 8,076 | .024157 | .033877 | .024174 | .034628 |
| Absolute coefficient weights, selected grouping | 2 | 8,076 | .024157 | .033877 | .024174 | .034628 |
| Exact propagation, selected grouping | 2 | 8,464 | .023803 | .033793 | .024400 | .033887 |
| Eight terms, protection off | 2 | 11,264 | .025571 | .035317 | .025639 | .035375 |
| Eight terms, protected | 2 | 8,076 | .024269 | .033955 | .024751 | .034267 |
| Eight terms, rejected grouping | 5 | 8,180 | .024858 | .035183 | .025374 | .035015 |
| Refined, uniform counts | 2 | 8,464 | .023855 | .033828 | .024399 | .034256 |
| Refined, optimized counts | 2 | 8,464 | .023803 | .033793 | .024400 | .033887 |

The eight-term model preferred the two-setting commuting partition over the
five-setting qubit-wise partition, by 0.0014761 to 0.0014983 in the planning
objective. The rejected partition also had the larger integrated error. The
two settings have equal coefficient weights, so the uniform and coefficient
arms coincide.

An earlier version added the radii without the cap at 1 + |value|. One
two-setting group then had a protected variance above the largest possible
squared score, and the planner chose five settings. The refinement check was
added after seeing that result, and the cap was added later in review.
Neither was fixed before seeing this problem.

Refinement used caps 8, 16 and 32 with per-word tolerance 0.05. It took 60
extra propagations and reached 24 retained terms at peak. The selected group
means then had zero reported truncation error. The refined plan kept two
settings and allocated 16,624 and 14,912 endpoint shots, the same schedule as
exact propagation. It forecast nominal shot and calibration variances of
.0004363 and .0001307. Replay gave .0004372 and .0001294. The drift stress
introduced a mean shift of about +.0241.

Differences between arms are small. Relative to the rejected grouping, the
protected eight-term plan lowered nominal integrated RMSE by 2.4% and the
refined plan by 4.2%. Uniform counts on the selected grouping (.024157)
slightly beat the protected eight-term counts (.024269). Adjusting counts
within the refined design gained only 0.22%. One small exploratory simulation
establishes neither a general measurement saving nor a computational speedup.
