# Water planning under correlated readout and gate crosstalk

**The variance reduction survived. The accuracy criterion failed under stress.**
Forward planning still reduced endpoint shot variance in all four cases.
With correlated readout its larger energy bias outweighed the variance
saving. Neither planner reached the 1.6 mHa target even once under
correlated readout, with or without the extra gate fault. With only CZ
crosstalk the model retained its conditional loss advantage but missed
the absolute accuracy threshold in the stable channel.

The practical priority is to estimate the joint assignment channel.
More endpoint shots alone would leave the population offset in place.
The existing all-zero assignment data already reveal the dependence
in this simulation. Package defaults are unchanged.

The model lowered mean conditional loss by 10.6% in the control and
9.6% with gate crosstalk alone. Correlated readout increased the
model's loss relative to empirical planning by 19.3% alone and 19.5%
with gate crosstalk. In the readout-only case, forward planning saved
0.127 mHa² of shot variance but added 4.782 mHa² of squared offset.

## What changed

The [registered protocol](WATER_CROSSTALK_PROTOCOL.md) crosses two
faults on 32 fresh stretched-water families. All cases retain the
[previous shared-loss setup](WATER_PLANNER.md). Each HF preparation
loses at most one electron with total probability 0.001, and every
intended one in calibration has loss probability 0.001/6. The control
includes this preparation loss, asymmetric assignment errors and
spatially varying gate depolarization. The extra faults apply during
both the pilot and the independent endpoint.

**Correlated readout.** Given the true bits, let p and q denote the
single-site flip probabilities on a disjoint pair. The chance of both
flips increases from pq to pq + 0.002. The chance of neither flip
also increases by 0.002, while each single-flip probability decreases
by 0.002. This preserves both marginals exactly for every input. It
increases the expected parity of the two flip indicators by 0.008.
A product assignment model misses that term even with perfect marginal
estimates. We apply this channel to all five pairs, including during
assignment calibration.

**Gate crosstalk.** After each routed CZ on sites 2k and 2k+1, the next
site around a ten-site ring suffers a stochastic X with probability
0.001 times the drift multiplier. Later Clifford gates can propagate
this fault or leave it invisible in the measured basis. The isolated
gate probes read an active site only, so a spectator fault cannot feed
back into the measured probe. The readout correlation preserves that
single-site marginal as well.

The stress rates are synthetic. Neither planner learns the extra
channels. The forward planner uses the intended HF state with early
fitted gate rates and product readout. The empirical planner uses pilot
histograms. Both use the same measured direction and calibration, three
fixed-spin refits and matched endpoint prefixes. Each policy spends 16M
shots per channel, comprising 320k assignment, 80k early probes, 3.92M
pilot, 600k refresh and 11.08M endpoint. The family is the independent
unit. The 128 family–case records and 768 endpoint estimates are paired.

## Registered comparisons

In each triple the gate rates are stable, 20% lower and 20% higher.
Ratios compare forward to empirical planning. Each channel's variance
ratio is the median of the 32 within-family ratios. Loss combines
population shot variance and the squared population energy offset from
the bank root. Each family contributes its mean over three channels.
Intervals use 20,000 paired family resamples.

| Case | Shot variance ratios | Loss wins | Mean loss ratio [95% interval] | Precision | Accuracy |
|---|---|---:|---:|---|---|
| Control | 0.8771/0.8772/0.8770 | 32/32 | 0.894 [0.887, 0.903] | Pass | Pass |
| Readout | 0.8841/0.8843/0.8838 | 0/32 | 1.193 [1.184, 1.202] | Fail | Fail |
| Gate | 0.8771/0.8773/0.8770 | 32/32 | 0.904 [0.895, 0.913] | Pass | Fail |
| Both | 0.8872/0.8873/0.8870 | 0/32 | 1.195 [1.187, 1.204] | Fail | Fail |

Precision requires all three ratios at or below 0.90, at least 24 strict
loss wins, lower mean loss and an upper interval endpoint below one.
Accuracy requires 24 or more measured model hits per channel. Each hit
is within 1.6 mHa of the ideal bank root. Both criteria must pass in
all four cases to claim robustness across these errors.

| Case | Planner | Hits out of 32 | RMS (mHa) | Bias (mHa) | Mean shot variance (mHa²) | Mean squared offset (mHa²) |
|---|---|---:|---:|---:|---:|---:|
| Control | Empirical | 31/28/25 | 1.135 | +0.422 | 1.067 | 0.266 |
| Control | Model | 29/28/28 | 1.062 | +0.457 | 0.936 | 0.256 |
| Readout | Empirical | 0/0/0 | 4.945 | +4.817 | 1.092 | 23.018 |
| Readout | Model | 0/0/0 | 5.336 | +5.246 | 0.965 | 27.800 |
| Gate | Empirical | 23/24/25 | 1.238 | +0.812 | 1.060 | 0.608 |
| Gate | Model | 23/27/27 | 1.177 | +0.738 | 0.929 | 0.579 |
| Both | Empirical | 0/0/0 | 5.170 | +5.056 | 1.088 | 25.797 |
| Both | Model | 0/0/0 | 5.703 | +5.610 | 0.964 | 31.172 |

RMS and signed bias summarize the realized estimates. The last two
columns decompose conditional loss and include calibration offsets
once. The archived first-order calibration SE uses the planners'
marginal independence approximation. It is not an uncertainty bound
under correlated readout.

## How much bias enters at the endpoint?

For each fitted plan, we recomputed the population ratio with only the
two added endpoint faults disabled. We held the direction, coefficients,
shot allocation and calibration fixed. The entries below give the
actual minus counterfactual population energy, averaged over families.
They do not include changes caused by refitting the pilot.

| Case | Empirical endpoint shift (mHa) | Model endpoint shift (mHa) |
|---|---:|---:|
| Control | +0.000/+0.000/+0.000 | +0.000/+0.000/+0.000 |
| Readout | +4.368/+4.368/+4.368 | +4.853/+4.853/+4.853 |
| Gate | +0.296/+0.237/+0.356 | +0.289/+0.231/+0.347 |
| Both | +4.618/+4.564/+4.673 | +5.135/+5.078/+5.191 |

## What to change next

The current calibrator retains one error rate per site and prepared
bit. To check what that discards, use the existing 160k all-zero
registers. For each disjoint pair, subtract the product of its observed
one frequencies from the observed double-one frequency, then average
over the five pairs. Across families this diagnostic ranged from
−0.0000334 to +0.0000283 in the control and +0.0018585 to +0.0021167
with correlated readout. This is an exploratory diagnostic with no
additional shots or change to the estimators.

Next, estimate and invert the pair assignment blocks, propagate their
shared calibration uncertainty and repeat the crossed comparison on
fresh families. Under the exact stress model a common excess covariance
is identifiable from zero preparation. A general conditional two-bit
channel would need mixed inputs as well. Test the spectator contribution
separately using probes that also read the idle site. Any added
calibration shots should come out of the fixed 16M budget.

## Verification and limits

The [replay guide](../../REPRODUCING.md#water-readout-correlation-and-gate-crosstalk)
covers the [control](water_crosstalk_control.json.gz),
[readout](water_crosstalk_readout.json.gz), [gate](water_crosstalk_gate.json.gz)
and [combined](water_crosstalk_both.json.gz) archives. The fast audit
reconstructs assignment and gate counts, direction energies, moment
arithmetic, allocation receipts and decisions. Pilot histograms,
endpoint histograms and fitted weights have replay digests. Full
regeneration requires the registered producer.

An independent enumeration of all 1,024 assignment inputs agreed with
the batched joint channel to within 7 × 10⁻¹⁶ in probability. Inserting
an explicit X at each of the 2,561 potential spectator events, one at a
time across 1,344 settings, agreed with the propagated output masks to
within 5 × 10⁻¹⁷ in probability. Of these events 2,134 have nonzero
output flip masks. The ideal operator identity is checked only against
the baseline channel. The stressed scores use the actual perturbed
population and realized samples.

These comparisons concern one geometry and a fixed seven-vector bank.
The hit target refers to the projected bank root. The experiment covers
one pair layout, one readout correlation strength and stochastic CZ
crosstalk at three gate rates. It cannot establish a general hardware
tolerance or predict sensitivity to coherent over-rotations.
