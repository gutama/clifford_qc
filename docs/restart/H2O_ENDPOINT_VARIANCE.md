# Reducing endpoint variance on stretched H₂O

**Three coefficient refits reduced conditional shot variance by 16.2–16.3%
at the same 16M-shot budget.** The [registered comparison](H2O_ENDPOINT_VARIANCE_PROTOCOL.md)
passed its criterion for replication. The bank accuracy criterion failed.
Only three of eight refit estimates in each channel landed within 1.6 mHa
of the seven-vector bank root. All 72 estimates resolved.

| Gate rates | Control SE | Counts only SE | Refit SE | Paired variance reduction | Refit bias | Bank hits, control → refit |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 2.891 | 2.815 | 2.642 | 16.26% | 0.133 | 4/8 → 3/8 |
| −20% | 2.880 | 2.803 | 2.631 | 16.28% | 0.137 | 5/8 → 3/8 |
| +20% | 2.903 | 2.826 | 2.653 | 16.25% | 0.128 | 3/8 → 3/8 |

Values are medians in mHa except percentages and counts. The percentage
uses one minus the median **paired variance ratio**. Standard error (SE)
fell about 8.6%. We compare to the control on these same new pilots and
spatial patterns. The earlier [spatial refresh study](H2O_SPATIAL_REFRESH.md)
used different families.

## Where the reduction came from

For residual and denominator means \((r,d)\), use the quotient gradient
\(g=(1/d,-r/d^2)\). In setting \(s\) let \(C_s\) be the two-score
covariance per shot. At fixed weights and calibration the linearized
variance is

\[
  V=\sum_s v_s/n_s,\qquad v_s=g^\top C_s g.
\]

The continuous minimum at endpoint budget \(B\) occurs when
\(n_s\propto\sqrt{v_s}\), giving \(V_{\min}=(\sum_s\sqrt{v_s})^2/B\).
We estimated the setting deviations from the early pilot, retained two
shots per setting and reserved 5% of the remaining shots in proportion
to prior counts. This reduced variance by 5.1–5.2% with unchanged
coefficients. Both scores share the same bit strings, so the allocation
includes their covariance.

The refit arm then solved the regularized overlapping coefficient split
at the new counts and recalculated the allocation three times. Moving
coefficients among settings changes the attainable minimum while
conserving each word's total coefficient. For stable rates the fixed-weight
SE bound fell from 2.814 to 2.641 mHa. The achieved 2.642 mHa leaves
little room for further count changes at those weights. The bound uses
population moments only after freezing and ignores integer constraints.
It does not bound alternative measurement bases or alternative splits.

## Full comparison

Each row summarizes the same eight families. Each family has a fresh
pilot and randomized spatial pattern. Drift channels reuse those inputs.
The 24 paired wins represent eight independent families. The median
selection error was 1.287 mHa in every arm. Exact direction energies and
the bank root enter evaluation only.

Bias is the absolute population shift relative to the selected direction.
Shot SE and the lower bound condition on calibration. Calibration SE
propagates shared readout and gate-fit errors. Endpoint and bank columns
are absolute finite-shot errors against the selected direction and the
bank root respectively. Wins count strict reductions of conditional shot
variance versus the paired control. Hits count bank errors up to 1.6 mHa.

| Rates | Arm | Variance ratio | Wins | Shot SE | SE bound | Cal SE | Bias | Endpoint | Bank | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | Control | 1.0000 | — | 2.891 | 2.814 | 0.364 | 0.099 | 1.551 | 1.629 | 4/8 |
| Stable | Counts | 0.9484 | 8/8 | 2.815 | 2.814 | 0.363 | 0.099 | 2.438 | 1.767 | 4/8 |
| Stable | Refit | 0.8374 | 8/8 | 2.642 | 2.641 | 0.373 | 0.133 | 3.018 | 1.817 | 3/8 |
| −20% | Control | 1.0000 | — | 2.880 | 2.802 | 0.363 | 0.125 | 0.473 | 1.258 | 5/8 |
| −20% | Counts | 0.9483 | 8/8 | 2.803 | 2.802 | 0.362 | 0.125 | 2.025 | 1.925 | 3/8 |
| −20% | Refit | 0.8372 | 8/8 | 2.631 | 2.630 | 0.372 | 0.137 | 1.518 | 1.781 | 3/8 |
| +20% | Control | 1.0000 | — | 2.903 | 2.825 | 0.364 | 0.101 | 1.050 | 1.991 | 3/8 |
| +20% | Counts | 0.9486 | 8/8 | 2.826 | 2.825 | 0.364 | 0.101 | 1.872 | 3.119 | 2/8 |
| +20% | Refit | 0.8375 | 8/8 | 2.653 | 2.651 | 0.373 | 0.128 | 1.970 | 3.536 | 3/8 |

The refit beat the 0.90 ratio ceiling and six-win minimum in every
channel. Median absolute bias increased by at most 0.034 mHa, within
the 0.20 mHa allowance and 1.6 mHa absolute limit. Calibration SE rose
slightly. The observed bank error was higher for the refit in each
channel. A lower conditional variance cannot guarantee a smaller error
on a single endpoint draw or correct pilot selection error.

## Measurement and replay

Each arm spends 320,000 shots on assignment calibration, 80,000 on the
initial two-location gate fit, 7,840,000 on the two half-pilots, 600,000
on a full calibration refresh and 7,160,000 on the held-out endpoint.
No endpoint data enter the refits. We draw a common prefix up to the
minimum count in each setting and independent increments to each larger
count. The sum of per-setting maxima gives the distinct endpoint cost.

| Registered simulation | Distinct shots |
|---|---:|
| Initial calibrations and pilots | 65,920,000 |
| Spatial refreshes | 14,400,000 |
| Paired endpoints | 204,973,470 |
| **Total** | **285,293,470** |

The protocol was published at `6f4e033e` and the [producer](../../benchmarks/run_h2o_endpoint_variance.py)
at `265028d0` before drawing these families. The [audit](../../benchmarks/check_h2o_endpoint_variance.py)
checks the allocation trace, fit certificates, calibrations, population
variance contributions, shared covariance, costs and decisions. The
[record](h2o_endpoint_variance_results.json.gz) retains sample hashes.
[Full replay](../../REPRODUCING.md#stretched-h2o-endpoint-variance)
regenerates the fits and histograms. Compressed SHA-256
`4a72a07417d1898956ac407c3367ab1c465a40105b981df7a75ac9156133713d`.

A second run with a new compiled-bank cache reproduced all eight family
files and the compressed archive byte for byte. It adds no new samples.

## Supplemental stable-rate draws

After observing the registered accuracy miss, we repeated just the stable
endpoints 64 times per family. Each pair shares per-setting prefixes.
The pilots, calibrations, weights and counts stay fixed. All 1,024 raw
quotient denominators exceeded 0.05. These descriptive repeats use raw
ratios without the primary uncertainty guard and leave the registered
decision unchanged.

| Measure | Control | Refit |
|---|---:|---:|
| Root mean within-family variance, mHa | 2.818 | 2.624 |
| Median absolute bank error, mHa | 2.177 | 2.084 |
| Bank hits | 198/512 | 186/512 |

The ratio of summed within-family sample variances was **0.867**,
a 13.3% empirical reduction. Seven of eight families had lower sample
variance. The corresponding ratio of summed population delta variances
was 0.838. For 20,000 paired bootstrap resamples within each fixed family
(seed 2026121403), the 95% percentile interval for the empirical ratio
was 0.781–0.961. The bank hit rate changed by −2.34 percentage points
(95% interval −7.03 to +2.34). This does not establish improved bank
accuracy. The intervals capture only endpoint sampling variation for
these eight designs. They exclude variability across new pilots,
calibrations or spatial patterns.

The [supplemental generator](../../benchmarks/h2o_endpoint_repeats.py)
refits and verifies each plan before sampling. For repeat j in family i
it takes three uint64 seeds from SeedSequence([2026121402, i, j]) for
the shared prefix, control excess and refit excess. These [additional draws](h2o_endpoint_repeats.json.gz)
cost 4,298,341,888 distinct simulated endpoint shots, separate from the
primary cost above. No extra shots enter the registered comparison.

**Next experiment.** Replicate on fresh families. To reduce error further,
test alternative measurement settings or different coefficient constraints.
At the current weights the allocation already approaches its continuous
lower bound. Keep the 1.6 mHa bank criterion and evaluate selection
and endpoint errors separately.
