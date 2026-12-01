# Joint Hamiltonian–overlap risk and reduced-span diagnostics

The natural-rank validation in [PR #198](FINITE_SHOT_VALIDATION.md) showed
that resolving a weak overlap eigenvalue does not by itself resolve the
Hamiltonian divided by that eigenvalue. A noisy full-rank Ritz solve can
be much worse than an explicitly unresolved, reduced-span diagnostic.
The following opt-in method does not replace the established raw default.

```python
from clifford_qc.subspace import (
    FiniteShotPolicy, JointRiskPolicy, PrecisionAcquisitionConfig,
    joint_span_diagnostic,
)

policy = FiniteShotPolicy(
    "joint",
    joint_risk=JointRiskPolicy(max_error=0.1, sigma_multiplier=3.0),
    confidence_delta=0.05,
    confidence_centered=True,
)
config = PrecisionAcquisitionConfig(
    100, (20_000, 70_000), 0.0016,
    bootstrap_replicates=16,
    estimation=policy,
)
# provider is an existing SampledProjectedProvider
run = provider.acquire_precision(config, seed=2026120102)
```

## Joint admission score

Use the measured normalized overlap eigensystem and its largest-to-smallest
prefixes. In each numerically live candidate span, let F be its
measured-whitened coefficient frame. The measured metric is approximately
identity; the measured Ritz spectrum gives the energy center a (midpoint
of its lowest and highest roots). Transform the full joint grouped
covariance of real Hermitian coordinates of S and H to the candidate
coordinates. The two RMS Frobenius spreads are

- `sigma_S = sqrt(E ||F† deltaS F||_F²)`;
- `sigma_Ha = sqrt(E ||F† (deltaH - a deltaS) F||_F²)`.

The second spread explicitly contains the cross-block covariance of H
and S, not the independent numerator/denominator approximation. Add
one-count floors to both spreads (the coefficient magnitude times
`min(2, 2/t)` for an assigned word with t shots, conservatively propagated
through the congruence). These floors discourage admitting rare
unobserved directions merely because sample variance happens to be zero.
Combine each floor with the declared multiplier of its RMS spread to
form eS and eHa; write b for the measured smallest metric eigenvalue
minus eS. The candidate is accepted only when b>0 and

```text
risk = (eHa + max_i |measured_root_i - a| * eS) / b
risk <= max_error
```

Choose the largest admitted prefix; report every attempted rank, risk,
reason, dead generator indices, and excluded normalized overlap-mode
coefficients. These coefficients are in the reported live-generator
coordinates, not normalized physical wavefunctions. If no candidate
passes, abstain. This diagnostic uses dense covariance over 2 M² real
coordinates (quadratic in the number of matrix entries); it is designed
for compact banks, not a scalable large-bank covariance algorithm.

**The score is a heuristic admission budget, not a confidence bound.**
The plug-in covariance is conditional on the observed budgets; data-driven
span selection and the one-count floor have no calibrated coverage claim.
The exact selected reduced-span Ritz root generally differs from the
full-bank root even with noiseless observations.

## Acquisition and reporting

For a joint-risk acquisition, a reduced-span point is diagnostic only:
the full-bank energy list is empty in the unified workflow, and the
diagnostic spectrum and root are in method details. The measured
`FiniteShotAcquisition` retains the diagnostic point, with its span
scope, for advanced inspection. No bootstrap interval or precision
stop is issued for a reduced span. At full span, replay the whole
screen on every bootstrap draw; one rejected or reduced draw invalidates
the interval. The usual consecutive full-rank margin and estimated
standard-error guards remain in force.

When the joint screen excludes directions, reserve half the next
non-confidence budget for all settings, with the remainder allocated by
the stable Ritz proxy (or uniformly if no point). Do not direct all
additional shots at overlap recovery alone. This is an allocation
heuristic, not an optimal allocation or an accuracy guarantee.

## Optional energy-centered anytime bound

`anytime_pencil_interval(..., centered=True)` propagates the original
simultaneous time-uniform assigned-word Hoeffding event through H-aS,
merging the shared Pauli coefficients before taking their absolute values.
The full-span perturbation radius is
`(eHa + max|measured_root_i-a|*eS)/b` with the original simultaneous
word radii. Because the word event holds simultaneously, the measured
midpoint and the zero shift can be compared without additional error
spending. Use the tighter radius; it never widens the old bound.
The overlap margin and abstention rule are unchanged. Assumes stationary
IID unbiased bounded assigned readouts; not a device or floating-point
certificate. A full-span confidence guard remains optional and separate
from the heuristic joint-risk screen.

The preregistered [paired engineering screen](joint_span_validation_declaration.json)
uses new random seeds on the original compact and natural molecular
preparations; no result from it constitutes held-out molecular validation.
