# Unified finite-shot estimator framework

The sampled-only `sampled_precision` workflow has an opt-in `FiniteShotPolicy`.
The original rank-aware raw-Ritz defaults and the frozen acquisition results
are unchanged. This is implementation and exploratory validation, not a
general calibration, quantum-advantage, or ground-state certificate.

## Use

```python
from clifford_qc.subspace import (FiniteShotPolicy, PrecisionAcquisitionConfig,
                                  SectorAssumption)
from clifford_qc.workflows import run_workflow

# provider is an existing SampledProjectedProvider
policy = FiniteShotPolicy("repair_rotation", angle=0.1, energy_scale=100.0,
                          confidence_delta=0.05)
# Sector control variates are available with the raw estimator only:
# FiniteShotPolicy("raw", sector=SectorAssumption(n_electrons=4, sz=0), ...)
config = PrecisionAcquisitionConfig(
    200, (500 * len(provider.plan.settings), 1500 * len(provider.plan.settings)),
    target_std_error=0.0016, bootstrap_replicates=64,
    max_bootstrap_half_width=0.0016, estimation=policy)
result = run_workflow(provider, path="sampled_precision", problem="molecule",
                      unit="Ha", seed=20261129, precision_config=config)
```

`sector` applies to the `raw` estimator only. The shifts are fitted to the
raw Ritz linearization `c^H(H - E S)c`, which is not the fluctuation of a
repaired, rotated or ratio energy, so a fitted correction could add variance
there; any other estimator refuses a sector before the first shot, as
`bootstrap_ritz_samples` refuses control variates on a non-ordinary solve.
Omit `sector` if the preparation sector is not known. `SectorAssumption`
requires a caller-declared, fixed particle/spin sector and spin-orbital
ordering. All shift operators are checked for Hermiticity and commutation of
each charge with multipliers, H, and every bank generator; no density, exact
expectation or statevector is requested from the sampled preparation. The
assumption is bound to its reference identity in the receipt. It is **not**
experimental verification that a device stays in that sector. In-sector,
unbiased shot means give zero exact expectation for every shift; fitting those
means on the same data and using a selected Ritz vector can still introduce
statistical bias. Terms unreadable from the compiled plan are explicitly
reported and omitted; no new settings are silently inserted.

Choose one of `raw`, `repair`, `rotation`, `repair_rotation`, or `ratio`.
The first four accept fixed numerical overlap thresholds. Rotation angles,
energy scales and shifts must be fixed independently of evaluation data. The
ratio requires `ratio_error_budget`, SciPy and root zero, and rejects
nondefault thresholds. It is a bounded nonconvex search, not a global
minimum certificate. The old raw controller can be selected by omitting
`estimation` entirely.

The new controller requires at least two declared bootstrap replicas. It
reruns the full estimator and refits all readable control variates on the
joint per-setting resamples at every measured look, and uses the sample
standard deviation (not trimmed spread) for the SE and schedule-adjusted
width guards. It does not pretend the derivative of an unrepaired raw Ritz
value is the derivative of a nonlinear estimator. The fixed-vector Ritz
functional remains a shot-allocation proxy. The full measured raw overlap
rank/margin guard stays in force; as in the raw controller, an unresolved
rank receives half of each round, or all of it once the energy guards pass,
spent uniformly when no margin functional is available; a failed measured solve may buy another
round, and a failed bootstrap prevents a precision stop. The terminal
receipt never presents an interval computed by dropping failed draws. An
exhausted solve may have a diagnostic point but no interval. Bootstrap
intervals are empirical heuristics conditional on the observed budgets.
The reported energy list keeps the index contract of every other path:
`energies[root]` is the requested root. Without a sector correction it is
the chosen estimator's full spectrum; with one, only the corrected requested
root is reported and the other entries are null, so corrected and
uncorrected roots never mix. The uncorrected spectrum is separate metadata. All requested,
confirmed and unconfirmed shots and measured/replica solve attempts are
retained under the existing workflow contract.

## Conditional time-uniform bound

The optional `confidence_delta` builds a different interval, for the exact
root of the **full declared span**. For an assigned word with t positive
observations, its mean is in [-1,1]. The Hoeffding radius uses error spending
delta/[W t(t+1)] over W measured words and t=1,2,... . A union bound over
all such events is valid at any adaptive count (under stationary IID
unbiased bounded readouts, with settings chosen from prior outcomes). No
independence between words from the same shot is assumed.

Propagate these simultaneous radii through the measured linear entry
functionals. In measured diagonal-normalized coordinates, let eS/eH be the
resulting Frobenius bounds and b=smallest eigenvalue of measured S minus eS.
Abstain unless b>0. For every vector, the two Rayleigh quotients differ by at
most `(eH + max(abs(measured_full_roots))*eS)/b`. Min-max transfers that
uniform quotient bound to each ordered full-span root. The implementation
includes an ordinary roundoff guard, not rigorous interval arithmetic.
This is an analytic conditional time-uniform bound, not a calibrated
bootstrap interval, a bound under readout bias, or a full Hilbert-space
ground-energy guarantee. It is deliberately conservative for large banks.

Set `confidence_half_width` to require the *entire* bound to lie within that
distance of the reported point before `target_met`. This is not triggered by
a small plug-in SE on a truncated or biased result. If omitted, the interval
is only a diagnostic; the rank/bootstrap stop remains heuristic.
While a required bound is unresolved, half the next budget (all of it if
the other guards already pass) is assigned uniformly across settings so that
word radii do not freeze on directions the Ritz proxy neglects.

## Fixed-data exploratory comparators

`partitioned_pencil(session, cache, blocks)` solves predeclared principal
subpencils that cover the bank, without additional shots. It reports all
block failures; the best block is a different target from the full-span root.
`trimmed_gaussian_posterior(session, cache, draws=..., seed=...)` draws joint
Hermitian coordinates from a measured plug-in covariance and trims to
positive, full-retained-rank overlap. It reports attempted/accepted draws
and rejection reasons, and abstains below the declared minimum acceptance.
It is an approximate restricted Gaussian posterior, not an exact Bayesian
likelihood analysis or a reproduction of every published Bayesian or
partitioned-QSE method. Neither comparator drives adaptive stopping.

## Validation boundary

The source-bound `benchmarks/run_finite_shot_framework.py` prepares the
frozen PRD v3 basis and static shot design, then performs a **fresh** paired
estimation comparison over the 180 declared system/budget/seed cells with
new seeds. All five estimator arms consume the same histograms. Separate
partition/posterior diagnostics and each bootstrap draw are retained.
The 16-draw bootstrap is an exploratory screen; full calibration requires
a separate adequately powered preregistration. Subsets are development
smokes only. Original 180-cell matrix replay still requires the original
external seed records; those matrices cannot supply histogram covariance.

See [REPRODUCING](../../REPRODUCING.md#finite-shot-estimator-framework-and-paired-prd-regeneration).
The [development receipts](finite_shot_framework_smoke/README.md) retain
three new paired cells and a separate naturally near-dependent H2O stress
check; they are not a completed or preregistered validation campaign.
The [independent validation declaration](finite_shot_validation_declaration.json)
freezes compact 4-qubit molecular interval coverage and 10/12-qubit
naturally near-dependent stretched molecular-bank acquisition tests.
See the [validation report](FINITE_SHOT_VALIDATION.md) for the observed
limits of heuristic stopping, rank recovery, and the conservative bound.
The subsequent [joint-risk method and centered confidence bound](JOINT_SPAN.md)
address weak-mode Hamiltonian noise and explicitly distinguish reduced-span
diagnostics from full-bank precision.
The previous studies and negative decisions remain historical. No result
from this implementation authorizes a hardware accuracy or cost claim.
