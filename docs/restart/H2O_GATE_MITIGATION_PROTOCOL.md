# Frozen-direction H₂O gate mitigation protocol

13 December 2026. Parent `2464c588a26529b1df59b4624dfa7830a03b49b4`.
The earlier +9.45 mHa gate shift is known. This is a prospective,
conditional simulation on the eight existing combined-noise families in
[the pooled study](H2O_POOLED_CONTRAST.md), phase 4 cell 1. Freeze their
pooled control directions, shifts, product readout calibrations and pilot
histograms (regenerate from stored seeds, verify hashes). Never reselect.
Use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and one numerical thread.

## Matched 4,000,000-shot designs

Both arms pay 80,000 assignment calibration and 1,960,000 pilot shots.
Readout-only uses 1,960,000 endpoint shots. The corrected arm spends 80,000
on gate calibration and 1,880,000 on the endpoint. Compare independent
endpoints with #213's one-fit protected allocation, pooled sample-size
ridge and covariance split. Apply inverse attenuation to each signed
reader before fitting. Propagate score covariance, ranges and joint
calibration derivatives through splitting, allocation and the Ritz ratio.
Use denominator minus 1.645 combined delta SE above 0.05. No clipping
of scores. Treat unavailable estimates as failures.

Keep #213's native Pauli simulation, routing and asymmetric assignment
rates. Calibrate homogeneous local and routed CZ decay from 128 H or
64 routed CZ gates on qubit zero (CZ partner one), each an identity
sequence without errors. Use ideal preparation of zero and one, with
qubit zero scored after noisy gates and readout. Charge 20,000 repetitions
per sequence and preparation. Infer log inverse decay per gate from
the observed contrast divided by the fitted qubit-zero assignment
contrast. Reject nonpositive contrasts. Reuse that readout calibration
with its covariance. No true error rates in the fitted plans.

## Decision and diagnostics

The primary quantity is absolute bias of the population quotient for
each frozen plan using its **fitted** calibration, relative to the exact
quotient of that direction. Compute it only after design freeze. Proceed
to a broader test if all eight pairs resolve, the median absolute bias
is at most 1.6 mHa with at least 75% reduction relative to readout-only,
and the median paired ratio of population delta shot variances is at
most 1.25 including displaced endpoint shots. This is an engineering
screen on known pilots. It cannot establish a general success rate.

Use SeedSequence([2026121317, family, stream]).generate_state(1, uint64)
and default_rng. Streams 0–3 are H then CZ, zero then one. Streams 100–115
and 200–215 are readout-only and corrected independent multinomial endpoint
draws. Draw zero represents the matched budget. The other 15 per plan
are conditional Monte Carlo diagnostics for error and variance, never
pooled to improve the estimate. Report costs separately. Count each
family once in the decision. No seed replacement or tuning.

Score the corrected endpoint again without gate correction on the same
bit strings. Compare population errors with log correction scaled to
80% and 120% at fixed coefficients and fitted readout. Also check the
nominal simulator against true readout and true gate attenuation after
freezing. Report frozen-quotient and bank errors separately. No device
claim, confidence guarantee or change of package defaults.
