# Correcting correlated readout and gate crosstalk in stretched water

**All four cases passed the registered precision and accuracy criteria.**
On the same forward-planned endpoint samples with both faults, joint
assignment correction reduced RMS error from 5.87 to 1.28 mHa. One
channel still fell short with 23 hits out of 32. Adding spectator
calibration reduced RMS error to 1.08 mHa and brought the three hit
counts to 29, 25 and 30. Total spending stayed at 16M shots per
planner per channel.

Forward planning reduced median paired shot variance by 11.7–12.2%
relative to empirical planning after both corrections. It lowered
conditional loss in all 32 families in each case. This concerns a
specific synthetic noise law and a fixed seven-vector bank. The
corrections also helped the empirical planner. Package defaults are
unchanged.

## Four-way comparison

The [protocol](WATER_JOINT_PROTOCOL.md) fixed families 272–303 before
sampling. We repeated the [earlier simulation](WATER_CROSSTALK.md)
on ten qubits. The control retains asymmetric readout, spatial gate
depolarization and 0.1% single-electron loss in HF preparation. Each
intended one in calibration has a loss probability of 0.001/6.
Readout stress adds 0.002 to the double-flip probability on five
disjoint pairs while preserving single-bit marginals. Gate stress adds
a stochastic X on the next spectator after each routed CZ with base
probability 0.001. Both faults affect pilot and endpoint.

Both planners share the measured direction, shift, calibration and
matched endpoint prefixes. The empirical planner uses pilot histograms.
The forward planner uses the intended state, early gate fits and product
readout. We left planning and the three refits unchanged. We applied
both fitted corrections at the endpoint in every case, including control.

The 16M shots comprise 320k assignment, 80k early gate calibration,
3.92M pilot, 600k spatial refresh and 11.08M endpoint. Triples give
stable, −20% and +20% gate rates. Each hit lies within 1.6 mHa of
the ideal bank root. The accuracy rule requires at least 24 forward
hits in every channel. All 128 family–case records resolved.

| Case | Median variance ratios | Loss wins | Mean loss ratio [95% interval] | Empirical hits | Forward hits |
|---|---|---:|---:|---|---|
| Control | 0.8778/0.8779/0.8777 | 32/32 | 0.8898 [0.8859, 0.8938] | 27/28/27 | 27/28/25 |
| Readout | 0.8830/0.8831/0.8830 | 32/32 | 0.9042 [0.8974, 0.9107] | 26/29/27 | 26/30/28 |
| Gate | 0.8776/0.8776/0.8775 | 32/32 | 0.8948 [0.8856, 0.9068] | 26/27/20 | 30/25/25 |
| Both | 0.8828/0.8830/0.8826 | 32/32 | 0.9045 [0.8976, 0.9109] | 28/24/25 | 29/25/30 |

Ratios divide forward by empirical. The precision rule requires all
three median paired variance ratios at most 0.90, lower mean loss, at
least 24 strict family wins and an upper interval endpoint below one.
Loss averages conditional population shot variance plus squared
population energy offset over the three channels in a family. The
interval resamples 32 paired families 20,000 times with seed 22132.
Channels and cases share data. The family is the independent unit.

## What each correction contributed

Each entry gives **hits per channel · RMS error · mean signed error**.
Errors pool 96 estimates per row and are in mHa. The product and
pair-only columns rescore the same histograms with identical weights
and counts. All columns retain active gate correction. Only the last
column was used for the registered decisions.

| Case | Planner | Product | Joint pairs | Joint pairs and spectator |
|---|---|---|---|---|
| Control | Empirical | 27/27/27 · 1.113 · +0.424 | 27/28/27 · 1.124 · +0.429 | 27/28/27 · 1.124 · +0.428 |
| Control | Forward | 28/28/25 · 1.101 · +0.451 | 27/28/25 · 1.110 · +0.455 | 27/28/25 · 1.110 · +0.455 |
| Readout | Empirical | 0/0/0 · 4.833 · +4.740 | 26/29/27 · 1.064 · +0.388 | 26/29/27 · 1.064 · +0.387 |
| Readout | Forward | 0/0/0 · 5.357 · +5.283 | 26/30/28 · 1.034 · +0.441 | 26/30/28 · 1.034 · +0.440 |
| Gate | Empirical | 27/25/19 · 1.397 · +0.831 | 27/25/19 · 1.404 · +0.835 | 26/27/20 · 1.249 · +0.536 |
| Gate | Forward | 28/25/19 · 1.361 · +0.796 | 28/25/19 · 1.367 · +0.800 | 30/25/25 · 1.225 · +0.511 |
| Both | Empirical | 0/0/0 · 5.385 · +5.305 | 28/22/19 · 1.331 · +0.943 | 28/24/25 · 1.147 · +0.666 |
| Both | Forward | 0/0/0 · 5.867 · +5.808 | 26/23/25 · 1.280 · +0.955 | 29/25/30 · 1.084 · +0.666 |

In the readout-only case, pair inversion alone restored accuracy for
both planners. In the gate-only case, the forward planner gained six
hits in the higher-rate channel from the spectator correction. There
is a small cost under control. Forward RMS error rose from 1.101 to
1.110 mHa and one stable-channel hit was lost. Lower conditional loss
does not imply more observed hits in each channel.

## Existing calibration shots

We computed all [45 pair estimates](water_joint_prior.json) from the
earlier all-zero registers, one 160k-shot histogram per family in
each readout condition. The gate variants repeat those histograms
exactly and contribute no extra data. Covariance is the sample joint
frequency minus the product of sample marginal frequencies. The
table gives family means, with SE estimated across 32 families for
the stressed covariance.

| Sites | Control covariance | Control Pearson r | Stressed covariance | SE | Stressed Pearson r |
|---|---:|---:|---:|---:|---:|
| 0–1 | +0.0000039 | +0.00032 | 0.0019957 | 0.0000194 | 0.16545 |
| 2–3 | -0.0000042 | -0.00030 | 0.0019836 | 0.0000158 | 0.14245 |
| 4–5 | -0.0000100 | -0.00059 | 0.0020218 | 0.0000206 | 0.11852 |
| 6–7 | +0.0000040 | +0.00034 | 0.0020137 | 0.0000196 | 0.16616 |
| 8–9 | +0.0000029 | +0.00021 | 0.0019911 | 0.0000182 | 0.14337 |

The other 40 pairs had absolute mean Pearson correlations below 0.00121
in both conditions. The five designated pairs averaged 0.0020012
excess double flips in the earlier stressed data and 0.0020017 in
the fresh stressed data. Fresh control averaged −0.0000008. Each
fresh fit used its own register, with signed estimates and no pooling
across families or knowledge of the injected rates.

## Joint inverse and spectator probe

Write a and b for the false-positive and false-negative estimates
from the zero and one registers, and d = 1 − a − b. For each
pair the assumed 4×4 assignment matrix is the product matrix plus
ε uuᵀ, with u = (1, −1, −1, 1) and ε the fitted covariance. This
preserves both marginals. Applying the inverse to a two-site parity
multiplies its product-corrected score by

$$
\frac{d_i d_j}{d_i d_j + 4\epsilon_{ij}}.
$$

Single-site scores are unchanged. Factors multiply over disjoint
pairs. The two registers alone cannot identify an arbitrary 4×4
channel. The fit assumes the same excess flip covariance for all
four input strings, a trusted zero and known pair layout. Calibration
loss remains absorbed into b.

Each existing repeated-CZ refresh circuit also reads the initially
zero spectator at site (2k + 2) mod 10 for edge (2k, 2k + 1).
Pooling both active input branches gives 40k shots per edge at depth
64. If q is the observed spectator one frequency, the fitted log
inverse per CZ is

$$
-\frac{1}{64}\log\left(1 - 2\frac{q-a}{d}\right).
$$

Only events whose propagated X has odd overlap with the parity
contribute. Mean inferred spectator probabilities with both faults
were 0.0010004, 0.0008026 and 0.0012020 against 0.0010, 0.0008 and
0.0012 injected. Without the added gate fault, all channel means
were below 0.0000013 in magnitude. Simultaneous readout is essential
to the budget. Independent faults and distinct readout pairs make the
active and spectator reports independent here.

## Calibration uncertainty and scope

The 60 fitted coordinates comprise 20 assignment marginals, 30 active
probe frequencies, five pair covariances and five spectator frequencies.
Whole-register multinomial covariance includes cross-site dependence
and covariance between the pair fits and marginals. Active and idle
counts contribute binomial noise. The same marginals affect multiple
inverse factors. We sum derivatives over settings before projecting
the covariance into the residual and denominator with the joint
Jacobian. The ratio gradient (1/D, −R/D²) then gives the first-order
calibration variance conditional on the fitted direction and plan.

| Case | Forward median shot SE (mHa) | Forward median calibration SE (mHa) | Empirical loss (mHa²) | Forward loss (mHa²) |
|---|---|---|---:|---:|
| Control | 0.966/0.961/0.972 | 0.132/0.131/0.132 | 1.269 | 1.129 |
| Readout | 0.966/0.961/0.972 | 0.220/0.220/0.220 | 1.356 | 1.226 |
| Gate | 0.966/0.960/0.971 | 0.132/0.131/0.132 | 1.344 | 1.202 |
| Both | 0.974/0.968/0.979 | 0.222/0.222/0.222 | 1.390 | 1.258 |

Shot SE uses the conditional population law. The squared population
offset already includes the realized calibration error, so adding
calibration variance to this loss again would double count it. The
reported SEs do not establish interval coverage. Neither absolute
full-space accuracy nor hardware performance follows from this test.

The next test should vary the excess covariance by true bit string and
reserve part of the same assignment budget for mixed-input probes.
That would test the assumption that makes the present inversion
identifiable.

## Evidence

The [replay instructions](../../REPRODUCING.md#water-joint-assignment-and-spectator-probes)
cover the [control](water_joint_control.json.gz),
[readout](water_joint_readout.json.gz), [gate](water_joint_gate.json.gz)
and [combined](water_joint_both.json.gz) archives. The structural audit
reconstructs the assignment covariance from raw moments. Tests compare
the inverse with explicit pair matrices and both moment gradients with
finite differences in all 60 coordinates. The simulator also checks
the population inverse using true parameters after scoring. Those
parameters are unavailable to the fits.
