# Stretched H₂O two-stage direction pilot

The [naïve baseline](H2O_NAIVE_BASELINE.md) measured 96.98 mHa median error
in the raw pilot direction and 16.53 mHa median error in the protected
endpoint on that fixed direction. The two-stage pilot tests whether a fixed
measurement budget can produce better Ritz directions on the same bank.

## Preregistered design

The [declaration](h2o_direction_pilot_declaration.json) fixes 32 fresh
paired families. Each draws a shared uniform batch of 249,984 ideal shots
across the existing 1,344 settings. Each of three arms draws 249,984 more
shots on those settings with independent streams. This costs 499,968
shots per arm and 31,997,952 distinct simulated shots in all.

The arms use uniform allocation, the existing protected endpoint target
family, and protected allocation to off-diagonal pilot Ritz residuals.
The last arm uses the real and imaginary parts of
$c_j^\dagger(H-\hat E_0 S)c_0$ for all retained excited modes. In
first-order perturbation theory, the contribution to excess energy is
proportional to the squared residual divided by the eigengap. The
allocation therefore weights target variances by the inverse of gaps
floored at 0.05 Ha. Each pencil estimate combines the two stage means
with fixed equal weights. Shot-count-dependent pooling would make the
first batch's weight depend on its own outcomes in the adaptive arms.

The primary comparison is the paired decrease in exact frozen-direction
error for direction-targeted allocation against uniform. Exact values
are used for scoring and simulator alignment. The two uniform halves
also supply candidates for an exact-oracle diagnostic. A fresh contrast
screen qualifies if the half-pilot portfolio improves the pooled
direction by at least 10 mHa in at least 8 of the 32 families. The
diagnostic consumes no extra shots. This experiment ends after the pilot
and does not evaluate a held-out energy endpoint.

Use the [producer](../../benchmarks/run_h2o_direction_pilot.py) at the
result-free execution commit and the
[auditor](../../benchmarks/check_h2o_direction_pilot.py) for the retained
record.

The initial declaration was published as `3143562`. A result-free follow-up
corrects the Pauli-word code conversion found during off-seed setup and adds
an optional off-seed plumbing check. The declaration and evaluation seeds
remain byte-identical.
