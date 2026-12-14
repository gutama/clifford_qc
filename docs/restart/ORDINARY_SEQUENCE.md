# Ordinary endpoint allocation and preparation errors

**Adopt the 3.92M pilot for the next water and H₄ simulations. Keep
7.84M for LiH.** Use the ordinary fixed-spin estimator. The diagonal
guard failed the corrected-estimator comparison in all three banks.
Package defaults are unchanged.

The [protocol](ORDINARY_SEQUENCE_PROTOCOL.md) was committed before
confirmation, and the [follow-up choices](ORDINARY_FOLLOWUP_DESIGN.md)
before their measurements. The three banks are stretched water, stretched
H₄ and LiH. Each uses a seven-vector space. A hit is an estimate within
1.6 mHa of the ideal **bank** root. This does not certify accuracy against
the full molecular ground state. These are simulations with a 16M budget
per method per drift channel. Columns separated by slashes are stable,
−20% and +20% measurement gate rates, in that order.

## 1. Independent split confirmation

Each row compares 3.92M against 7.84M on 32 paired families. Loss is
population endpoint variance plus squared population error conditional
on that family's direction and calibration, averaged over its three
channels. Bootstrap intervals resample families in pairs, 20,000 times.
The eight fixed toggle sites cycle four times. These are fresh random
draws on the same geometries and error model.

| Bank | Leakage | Small pilot wins | Mean loss ratio [95% interval] | Hits at 7.84M | Hits at 3.92M |
|---|---:|---:|---:|---:|---:|
| Water | 0 | 27 | 0.803 [0.749, 0.864] | 26/23/28 | 29/28/26 |
| Water | 0.1% | 31 | 0.813 [0.769, 0.873] | 28/27/27 | 28/24/29 |
| H₄ | 0 | 31 | 0.723 [0.665, 0.811] | 31/32/30 | 27/30/31 |
| H₄ | 0.1% | 32 | 0.707 [0.677, 0.741] | 30/29/29 | 31/30/29 |
| LiH | 0 | 21 | 0.906 [0.776, 1.062] | 32/32/32 | 32/32/32 |
| LiH | 0.1% | 27 | 0.767 [0.684, 0.865] | 32/32/32 | 32/32/32 |

Only clean LiH missed the required 24 wins and upper bound below 1.
All selected allocations met the separate 24-hit target in every
channel. H₄ illustrates the difference between conditional loss and
realized accuracy. Its clean hit count fell in two channels despite
lower conditional loss. The chosen endpoint budgets are 11.08M, 11.20M
and 7.28M respectively after the pilot, assignment and gate calibrations.

## 2. Does a guard improve a corrected estimate?

Eight disjoint families per bank at each level share the fitted
direction and setting prefixes across methods. For the ideal census
we spend 320k of the endpoint shots. We subtract the observed frequency
of each toggle times its fitted residual and denominator before division.
The remaining HF probability cancels. The guard preserves the original
operator on the leaked determinants, which can have very different
energies from the intended reference.

| Bank | Leakage | Ordinary RMS before → after | Guard RMS before → after | Guard wins after correction | Corrected hits, ordinary · guard |
|---|---:|---:|---:|---:|---|
| Water | 0.1% | 1.289 → 1.231 | 1.523 → 1.242 | 4/8 | 7/7/6 · 6/8/6 |
| Water | 1% | 3.188 → 1.336 | 5.965 → 1.486 | 2/8 | 8/6/5 · 8/5/6 |
| H₄ | 0.1% | 0.747 → 0.768 | 1.066 → 0.900 | 3/8 | 7/8/8 · 7/8/8 |
| H₄ | 1% | 2.146 → 0.944 | 6.306 → 0.989 | 5/8 | 8/7/6 · 8/7/6 |
| LiH | 0.1% | 0.258 → 0.141 | 1.367 → 0.675 | 0/8 | 8/8/8 · 8/8/8 |
| LiH | 1% | 2.107 → 0.171 | 11.836 → 0.658 | 0/8 | 8/8/8 · 8/8/7 |

RMS is in mHa across realized bank errors. At 1% the ideal census helped
the ordinary estimator in 8, 7 and 8 families. At 0.1% the corresponding
counts were 5, 4 and 7. Even an ideal census has a sampling cost.
At 1% the stable-channel median estimated total variance after correction
was 1.131 vs 1.332 mHa² on water, 0.580 vs 0.779 on H₄ and 0.036 vs
0.527 on LiH (ordinary vs guard). These totals include the census.
The archives separate pre-correction shot and calibration SE. This
screen addresses incoherent single toggles only.

## 3. Can calibration separate loss from readout?

Each intended one can fail with the same marginal probability in HF,
assignment calibration and gate probes. The HF loss probability is the
total across occupied sites, with at most one loss per register. Zero
preparation is trusted. The ordinary calibration absorbs the loss into
its apparent false negative probability. The HF census then sees the
same marginal as calibration, so its conventional subtraction has
expectation near zero even with substantial loss.

Write a for the probability of reporting zero on a true zero, b for
the probability on a true one and e for per-site loss. With two
conditionally independent reads of the same state, the marginal is
u = ea + (1−e)b and the joint zero probability is v = ea² + (1−e)b².
Thus b = (au−v)/(a−u). Combine the two marginals with an independent
HF census to estimate e on each occupied site. The repeated design
charges 160k second reads plus 160k HF reads in place of 320k noisy
HF reads. Raw uses all those shots for the endpoint. The additional
relaxation diagnostic allows a 0.2% transition between reads but fits
the unchanged model. Signed estimates expose bias near zero.

| Bank | True loss | Estimated loss %, conventional / repeated / relaxed | RMS mHa, raw / conventional / repeated / relaxed | Repeated wins vs raw / conventional | Repeated hits |
|---|---:|---:|---:|---:|---:|
| Water | 0.1% | 0.006 / 0.071 / −0.129 | 1.050 / 0.991 / 0.980 / 0.958 | 5 / 5 | 7/7/8 |
| Water | 1% | 0.042 / 0.995 / 0.794 | 2.017 / 1.991 / 1.198 / 1.179 | 8 / 8 | 7/6/7 |
| H₄ | 0.1% | −0.032 / 0.096 / −0.038 | 0.737 / 0.700 / 0.702 / 0.697 | 7 / 3 | 8/8/8 |
| H₄ | 1% | −0.035 / 0.994 / 0.860 | 1.373 / 1.420 / 0.969 / 0.958 | 6 / 6 | 7/7/8 |
| LiH | 0.1% | −0.066 / 0.095 / −0.040 | 0.229 / 0.330 / 0.221 / 0.221 | 5 / 7 | 8/8/8 |
| LiH | 1% | −0.013 / 1.017 / 0.884 | 1.007 / 1.026 / 0.184 / 0.172 | 8 / 8 | 8/8/8 |

At 1% all three banks cleared the six-win and lower mean squared error
criteria against both controls. At 0.1% none did. Between-read relaxation
pushed the mean inferred loss below zero on all three banks at 0.1%
even though energy RMS looked similar. Energy alone can conceal a bad
calibration. This test assumes equal per-site loss between calibration
and preparation, conditional independence and trusted zero preparation.
An independent transition measurement or an explicit transition model
would be needed before relying on repeated reads in a device study.

During the audit we found that a stage 3 early gate probe shared
random seeds with the paired calibration. We [froze a repair](ORDINARY_STREAM_CORRECTION.md)
and reran all 48 affected family-level records, preserving the pilot,
direction, census and family assignments. The table uses the repaired
run. The original draws also passed both comparisons at 1% and failed
the joint rule at 0.1% on each bank. The two runs are paired sensitivity
checks. We use realized errors for this comparison as the readout
correction and calibration estimates are correlated.

## 4. Can a fitted forward model improve water precision?

On eight new families, the pilot supplies the same direction for all
methods. Each setting uses either observed pilot frequencies, a 50/50
blend or the predicted frequencies for the intended determinant at the
early fitted noise rates. All three designs refit three times before
the spatial refresh. Only the planning distribution changes. Each
reported endpoint still comes from an independent measurement sample
with 11.08M shots. Ratios are medians of within-family population shot
variance ratios against empirical planning.

| Leakage | Planning | Shot variance ratio | Shot SE (mHa) | Calibration SE (mHa) | Mean loss (mHa²) | RMS (mHa) | Hits |
|---|---|---|---|---|---:|---:|---|
| 0 | Empirical | 1/1/1 | 1.027/1.022/1.033 | 0.138/0.138/0.139 | 1.224 | 1.175 | 7/7/6 |
| 0 | Blend | 0.896/0.896/0.896 | 0.971/0.967/0.977 | 0.128/0.128/0.129 | 1.110 | 1.082 | 6/7/5 |
| 0 | Model | 0.876/0.876/0.876 | 0.961/0.956/0.966 | 0.125/0.125/0.127 | 1.088 | 1.083 | 7/7/5 |
| 0.1% | Empirical | 1/1/1 | 1.028/1.023/1.033 | 0.137/0.138/0.139 | 1.394 | 1.036 | 7/7/7 |
| 0.1% | Blend | 0.896/0.896/0.896 | 0.972/0.967/0.977 | 0.128/0.128/0.129 | 1.266 | 0.991 | 6/7/7 |
| 0.1% | Model | 0.877/0.878/0.877 | 0.961/0.957/0.966 | 0.125/0.125/0.126 | 1.238 | 1.039 | 7/7/7 |

Both variants met the 0.90 variance ceiling in every channel and lowered
conditional loss for 8/8 families at each level. The full model lowered
mean loss by about 11% at both levels. Its observed RMS at 0.1% was
slightly higher than empirical and its clean +20% channel lost one hit.
This screen establishes a planning benefit under the simulated channel.
The experiment did not establish an improvement in hit probability or
test the model against the confounded calibration of stage 3.

## Decision and replay

The next confirmatory comparison should freeze the full model against
empirical planning on fresh water families, including asymmetric loss,
calibration mismatch and a separate hit-rate criterion. Keep the
ordinary estimator as control. Use repeated reads as a high-loss
diagnostic until the transition assumptions can be verified.

The [replay instructions](../../REPRODUCING.md#ordinary-allocation-estimator-and-calibration-sequence)
cover the three archives for [water](ordinary_sequence_water.json.gz),
[H₄](ordinary_sequence_h4.json.gz) and [LiH](ordinary_sequence_lih.json.gz).
All 304 primary family-by-level records resolved, plus the 48 original
stage 3 records retained for audit. Follow-ups are eight-family screens
with the same family at both levels. Shared endpoints, drift channels and
reruns do not increase the independent family count.
