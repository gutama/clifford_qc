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

## Results

All 32 declared families completed at `7d4b68b` after the reduced-budget
off-seed check. Every arm retained rank seven and used its declared settings
without a fallback. The [compressed record](h2o_direction_pilot_results.json.gz)
has SHA-256 `fa43fce7a79d044b5eb8b1c8444797cbee6ddf35cbd5363dd915210ba6b13754`.

| Second-stage allocation | Median error (mHa) | 90th percentile (mHa) | Within 1.6 mHa |
| --- | ---: | ---: | ---: |
| Uniform | 92.38 | 198.73 | 0/32 |
| Endpoint-targeted | 71.67 | 168.28 | 0/32 |
| Direction-targeted | 69.87 | 159.45 | 0/32 |

The primary direction-targeted arm improved on uniform in 22 of 32
families, with an 18.32 mHa median paired gain (two-sided exact sign
test, $p=0.0501$). The endpoint-targeted arm improved on uniform in
21 of 32, with an 11.24 mHa median paired gain. Direction targeting beat
endpoint targeting in 19 of 32, with a 4.51 mHa median paired gain.
The single-bank screen leaves the incremental benefit of direction
targeting over endpoint allocation uncertain.

The best exact-scored member of the uniform half-pilot portfolio gained
at least 10 mHa over the pooled uniform direction in **12 of 32 families**,
passing the declared 8-family threshold. The median paired oracle gain
was zero. This qualifies the candidate portfolio for a fresh independent
contrast screen. The oracle only identifies available improvement. The
contrast screen would have to recover it from independent shot data at a
matched budget.

The structural audit independently rebuilds the exact bank from the frozen
determinants and verifies recorded seeds, counts, normalized directions,
exact-quotient errors, and summary results. Full shot replay uses the producer
at the execution commit.
