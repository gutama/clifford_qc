# Stretched H₂O after regularized splitting

[Protocol](H2O_POOLED_CONTRAST_PROTOCOL.md) · [#212 control](H2O_SPLIT_ENDPOINT.md) · [Machine-readable results](h2o_pooled_contrast_results.json.gz)

The target is the exact root of the frozen seven-direction bank,
−74.7642412548 Ha. Selection error measures how far the direction's exact
quotient lies above that root. Endpoint error compares a fresh measurement
with the exact quotient of the frozen direction. Bank error compares the
same measurement with the bank root. All errors below are medians of
absolute errors in mHa unless specified. Signed errors can cancel within
one trial, so adding the two medians would give the wrong bank error.

## Which change improves the variance prediction?

We re-used both joint histograms for each of the 32 families in #212. The
direction, shift and all 1,344 endpoint counts were held fixed within a
family. Each new split received 500,032 fresh independent joint shots. The
first row uses the original stage-one-only regularized endpoint observations.

| Planning covariance and ridge | Delta ratio | Residual ratio | Population ratio | Endpoint error | Bank error |
|---|---:|---:|---:|---:|---:|
| Stage 1, 0.10 | 2.674 | 2.733 | — | 5.97 | 12.96 |
| Stages 1+2, 0.10 | 1.469 | 1.494 | 1.488 | 5.33 | 12.38 |
| Stages 1+2, sample-size-aware | 1.429 | 1.435 | 1.434 | 5.30 | 13.17 |

Each ratio is a median of per-family ratios. All three divide by the
unregularized pilot prediction of residual variance for the fitted split.

- The **delta ratio** reproduces the #212 diagnostic using the observed
  quotient gradient.
- The **residual ratio** uses the same linear residual score in numerator
  and denominator, removing the effect of the random measured denominator.
- The **population ratio** replaces the observed numerator by its conditional
  variance computed from the simulator after freezing the design. The archived
  control lacks the full split coefficients for this calculation.

Pooling accounted for most of the reduction. The additional adaptive term
was $\lambda_g=\operatorname{clip}(0.25p_g/(N_g-1),0.025,0.35)$, with
$p_g$ readable words and $N_g$ pooled pilot shots. Both steps lowered the
delta ratio in all 32 pairs. The adaptive population ratio of 1.434 implies
a typical standard error about 20% above the prediction. This residual
discrepancy persists even with an exact conditional variance numerator.
The same observations fit and price the coefficients, and the size of the
second pilot depends on the first. The screen cannot separate these two
sources of optimism.

The adaptive split beat fixed-ridge pooling on absolute endpoint error in
16/32 pairs and beat the original control in 17/32. There is no convincing
endpoint accuracy advantage here. The comparison conditions on an allocation
already chosen using stage one. It cannot establish a shot-efficiency gain or
justify a global default change.

## Does independent validation improve the selected direction?

The only confirmatory comparison used 32 fresh pilot families at a nominal
1M budget. Each half built its own uniform first stage and direction-targeted
second stage. Pooling all four histograms gave the incumbent. The two
half-pilot directions were challengers. Each family spent 500,000 pilot and
100,000 validation shots. No endpoint was needed to score selection itself.

| Selection rule | Median selection error |
|---|---:|
| First independent half | 25.62 |
| Second independent half | 31.89 |
| All pilot data | 16.99 |
| Paired contrast rule | 16.99 |
| Best of three in hindsight | 16.46 |

**The selection test failed.** The rule produced zero wins, one loss and
31 ties against keeping the incumbent (two-sided exact sign test on the
one discordant pair, p = 1, median reduction 0%). The threshold required
both p < 0.05 and a 25% reduction. The many ties give little information
about the direction of an effect on families where the rule actually switches.

Only 9/32 families had a better candidate, and only five offered more than
1.6 mHa of potential improvement. Even perfect selection among these three
would have lowered the median by only 3.1%. Median contrast SE was 17.49 mHa.
In family 27 the estimated difference was −38.07 mHa (SE 15.78), but the
actual change was +6.38 mHa. The rule missed all nine opportunities.
The 1.96 multiplier is a screening heuristic with two challengers. It does
not certify a simultaneous confidence statement after selection.

## Matched end-to-end budgets

Each budget used eight fresh independent families. The **control** always
keeps the pooled incumbent and spends 50% on its endpoint. The **contrast**
arm spends 10% on independent validation and 40% on its endpoint. Both share
the same 50% pilot. Each fits the pooled adaptive split once at assigned
protected counts and reallocates once, without refitting. This prospective
policy differs from the fixed #212 counts above. Arms receive independent
endpoint draws even if they measure the same direction.

| Shots per arm | Policy | Selection | Endpoint | Bank | Bank ≤ 1.6 mHa | Switches |
|---|---|---:|---:|---:|---:|---:|
| 1M | Control | 12.53 | 9.39 | 19.73 | 0/8 | — |
| 1M | Contrast | 12.83 | 5.08 | 13.95 | 0/8 | 1 |
| 4M | Control | 4.38 | 1.58 | 4.49 | 1/8 | — |
| 4M | Contrast | 4.38 | 5.27 | 3.72 | 1/8 | 1 |
| 16M | Control | 0.59 | 0.67 | 0.78 | 8/8 | — |
| 16M | Contrast | 0.59 | 1.71 | 1.20 | 5/8 | 0 |

The 16M control had a promising run. Its worst bank error was 1.592 mHa.
All eight estimates also fell within 1.6 mHa of the exact sector ground
energy (−74.7642850611 Ha), 0.044 mHa below the bank root. That second
comparison is descriptive. Eight successes imply a two-sided 95% exact
binomial interval of approximately [0.63, 1.00] for the success probability
under independent repetitions of this setup. Median plug-in endpoint SE
was still 1.81 mHa. The 8/8 result does not certify reliable chemical accuracy.

Both switches in the ideal budget screen raised selection error. The
16M arms used the same direction in every family. Differences there reflect
endpoint shots and sampling variation. With only eight draws per arm, the
nonmonotone endpoint errors at smaller budgets cannot rank the policies
reliably. The median observed-to-predicted delta variance ratio for the
control was 1.08, 1.01 and 1.00 as the budget increased. Changes from the
retained-pilot screen also include a different allocation policy.

## Simulated device sensitivity at 4M

Each channel used eight more fresh families. Calibration costs 80,000 shots,
split equally between all-zero and all-one preparations. The remaining
3,920,000 shots follow the same budget fractions. The readout model cycles
1–2% false-one and 2.5–3.5% false-zero rates. The combined channel adds
independent Pauli errors after compiled native gates (0.1% local and
0.3% CZ with a routing multiplier of two). These are the repository's
illustrative [product-channel parameters](calibrated_readout_validation_declaration.json).
They exclude drift, correlated assignment errors and state preparation noise.

The raw and mitigated endpoints use exactly the same bit strings, plans
and directions. Only the score function changes. This isolates correction
at evaluation time. The full planning pipeline used fitted calibration,
including shared calibration covariance. The population diagnostics hold
the plan fixed and use the exact channel after measurement. **Calibration**
is the absolute change in population quotient when replacing fitted readout
rates by the true ones. **Gate** is the remaining absolute population error
with true readout correction, relative to the exact frozen-direction quotient.

| Channel | Policy | Raw endpoint | Mitigated endpoint | Calibration | Gate | Selection | Bank | Bank ≤ 1.6 mHa |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Readout | Control | 61.54 | 4.44 | 0.62 | <0.001 | 6.43 | 9.07 | 1/8 |
| Readout | Contrast | 57.61 | 6.44 | 0.62 | <0.001 | 6.43 | 4.85 | 0/8 |
| Readout + gates | Control | 66.55 | 7.65 | 0.65 | 9.45 | 4.64 | 11.49 | 0/8 |
| Readout + gates | Contrast | 70.06 | 10.18 | 0.65 | 9.28 | 4.64 | 15.24 | 1/8 |

No noisy family switched direction. Under combined noise, even exact
readout correction left the control's population quotient **9.29–9.51 mHa
above** the exact quotient in every family. This is a systematic effect
of the simulated gate channel on these plans. Its magnitude exceeds both
the calibration contribution and the 1.6 mHa target. A lower observed
endpoint error is possible when shot fluctuations cancel part of the bias.
More shots on the same plan cannot remove that shift. The two channel
cells have independent pilots, so the difference between their sample
medians does not by itself isolate gate bias.

## Decision and next test

Keep the pooled incumbent and spend the unused validation allowance on
its endpoint. Pool both stages for planning. The adaptive penalty slightly
improves variance calibration, with no demonstrated point-accuracy gain.
Use fixed ridge 0.10 as the simpler comparator in future work. No package
defaults changed.

For the next simulated device test, compare gate-aware mitigation with
readout-only correction on identical frozen directions. A useful first
diagnostic is whether a separately calibrated Pauli attenuation correction
reduces the roughly +9.45 mHa population shift without excessive variance
amplification. Then test its sensitivity to imperfect gate calibration.
An independent larger replication is needed before generalizing the ideal
16M result.

## Evidence and shot accounting

[Reproduction instructions](../../REPRODUCING.md#stretched-h2o-pooled-covariance-contrasts-and-noise)
and [audit](../../benchmarks/check_h2o_pooled_contrast.py).
The preregistration is commit `167ad44`, the retained-data producer
`3be2ae9`, and the fresh-trial producer `7df3f16`. All 144 new split
endpoints resolved. No family was replaced or dropped.

| Phase | New simulated shots |
|---|---:|
| Retained pilot comparison, 64 new endpoints | 32,002,048 |
| Independent candidate screening, 32 pilots and validations | 19,200,000 |
| Ideal end-to-end budgets, 24 paired families | 252,000,000 |
| Simulated device sensitivity, 16 paired families | 95,360,000 |
| **Total** | **398,562,048** |

Shared pilots and calibrations count once. The old #212 shots are excluded.
The audit verifies source history, seed separation, budgets, recorded
covariances, choices, exact directional errors and summary statistics.
The record contains the new histogram and weight hashes, not every raw
bit string. Full replay is required to independently regenerate those
histograms and coefficients. The compressed record SHA-256 is
`3d4f0975188ac9a3dc793015ec1015405732ea7731edfead969d64e665896bc8`.
