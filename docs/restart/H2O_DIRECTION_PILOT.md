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

## Limitation of the declared combination

The protected arms concentrate the second stage. In the median family,
647 (endpoint) and 639 (direction) of the 1,344 settings received the 2-shot
minimum in stage two, and about 1,000 received fewer than the 186 shots each
setting had in stage one. The busiest setting received 44,025 and 27,852
shots. With the declared fixed weights of ½ and ½, a word read only from a
2-shot setting has variance ¼(σ²/186 + σ²/2), about 46 times the pooled
uniform value, and no setting can do better than half the pooled uniform
variance. The preregistered comparison therefore measures each allocation
together with this combination rule, which discards most of what the
allocation gains.

The declaration chose equal weights so that stage one's weight would not
depend on its own outcomes. That property matters for an unbiased energy
estimate. This pilot's output is a direction scored by its exact quotient,
so any bias from outcome-dependent pooling would already appear in the
score.

## Exploratory re-analysis (not preregistered)

[`explore_h2o_direction_pilot_pooling.py`](../../benchmarks/explore_h2o_direction_pilot_pooling.py)
re-draws every family from its recorded seeds. It confirms that each stage's
entry vector and each second-stage allocation match the record exactly, then
rebuilds each arm's pilot pencil two further ways on the same draws. The
*shot-weighted* rule pools each word over both stages (total +1 counts over
total shots). The *stage-two-only* rule uses the second stage alone, so stage
one serves only for planning. Each pencil gets the same raw lowest-Ritz solve
and exact scoring. Per-family values are in
[`h2o_direction_pilot_pooling_exploratory.json`](h2o_direction_pilot_pooling_exploratory.json).

| Second-stage allocation | Combination | Median (mHa) | 90th percentile (mHa) | Better than pooled uniform | Sign-test p |
| --- | --- | ---: | ---: | ---: | ---: |
| Endpoint-targeted | equal ½/½ (declared) | 71.67 | 168.28 | 21/32 | 0.110 |
| Endpoint-targeted | shot-weighted | 15.28 | 21.39 | 32/32 | 4.7 × 10⁻¹⁰ |
| Endpoint-targeted | stage two only | 30.46 | 61.53 | 27/32 | 1.1 × 10⁻⁴ |
| Direction-targeted | equal ½/½ (declared) | 69.87 | 159.45 | 22/32 | 0.050 |
| Direction-targeted | shot-weighted | 12.68 | 47.28 | 32/32 | 4.7 × 10⁻¹⁰ |
| Direction-targeted | stage two only | 22.31 | 59.12 | 30/32 | 2.5 × 10⁻⁷ |

Pooled uniform is 92.38 mHa under every rule, because its two stages have
equal counts. No rebuilt direction reaches 1.6 mHa; the best is 4.93 mHa. Under
shot-weighting, direction targeting beats endpoint targeting in 17 of 32
families (p = 0.86), so the two remain unresolved. Stage two alone is
strictly unbiased and still beats the declared rule about threefold.

These numbers come after the fact, from the declared seeds. They motivate a
fresh preregistered screen with these combination rules and a held-out
endpoint. They are not evidence on their own. The fresh-seed test is the
[pooled pilot screen](H2O_POOLED_PILOT.md). It replicated the gain (13.43 mHa
median selection error against 92.65 mHa uniform, 32/32) and carried it
through to the held-out endpoint energy (23.34 against 92.46 mHa, 32/32).

## Contrast screen

The half-pilot portfolio meets the declared contrast criterion (12 of 32
families). Its exact-oracle median, the best of three candidates chosen with
the exact answer and no validation cost, is 67.77 mHa. That is no better than
direction targeting under the declared rule (69.87 mHa), and the oracle beats
that arm in only 13 of 32 families. It is far worse than either targeted
allocation with shot-weighted pooling. A contrast screen among uniform
half-pilots is therefore not the next priority.
