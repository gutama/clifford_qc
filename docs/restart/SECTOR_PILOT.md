# Fixed-spin pilot selection and leakage protection

**Project the pilot when the preparation sector is justified.** Projection
improved the selected energy in **24 of 24** paired simulations against
the assigned reader and **23 of 24** against pooling alone. With eight
fresh pilots per molecule, all three molecules passed the
[registered selection test](SECTOR_PILOT_PROTOCOL.md). Water still
missed the final accuracy target. The broad leakage guard removed the
tested operator discrepancy but exceeded the variance limit everywhere.

## How much did selection improve?

Median exact energy above the seven-vector bank minimum, in mHa.
Each row uses the same pilot shots for all three selections. The last
column measures the separate error from restricting the variational space.

| System | Assigned | Pooled | Projected | Reduction vs assigned | Bank above sector ground |
|---|---:|---:|---:|---:|---:|
| Stretched H₂O | 0.837 | 0.568 | **0.142** | 83.1% | 0.0438 |
| Stretched H₄ | 0.301 | 0.246 | **0.068** | 77.4% | 0.0196 |
| LiH | 0.132 | 0.066 | **0.031** | 76.6% | 0.0322 |

The [pilot](../../benchmarks/sector_pilot.py) uses assignment-corrected
Pauli estimates. For word w, sum signed estimates weighted by setting
counts into t and sum their counts into diagonal D. Pooling gives
D⁻¹t. If A spans the rows of all real and imaginary Pauli matrix
elements within the spin block, the projected pilot uses

\[
\widehat q=A^\top(ADA^\top)^{-1}At.
\]

This is count-weighted least squares. Multiple readers from one shot
can be correlated. Counts are weights, with no claim of independent
readers or optimal precision. The same solver converts each estimate
to a direction. Exact projected energies enter scoring after plans
freeze. The covariance-aware endpoint uses three refits and starts from
uniform counts for all arms here. The earlier [basis study](H2O_BASIS_CONSTRAINTS.md)
used other families and a different start.

## Which policies reached the bank target?

The assigned and projected policies conserve both operators within the
reference sector. Adjacent uses the identical projected direction and
also conserves the residual and denominator separately inside each of
four blocks with one more or fewer alpha or beta electrons. This covers
coherent states inside each block and classical mixtures across blocks.
Cross-block coherences are outside the guarantee.

Each triple gives stable, −20% and +20% gate rates, in that order.
Shot SE is the conditional delta-method population standard error.
Calibration SE uses the shared gradient at the measured ratio. Bias is
the absolute population shift from the exact selected direction.
These columns report medians in mHa. Hits count independent families
within 1.6 mHa of the exact bank minimum, out of eight per channel.
A pass requires at least six in **every** channel.

| System | Policy | Shot SE | Calibration SE | Bias | Hits | Pass |
|---|---|---|---|---|---|---|
| H₂O | Assigned | 1.245 / 1.238 / 1.253 | 0.158 / 0.157 / 0.157 | 0.172 / 0.163 / 0.147 | 4 / 4 / 4 | No |
| H₂O | Projected | 1.239 / 1.232 / 1.247 | 0.158 / 0.157 / 0.158 | 0.171 / 0.162 / 0.147 | 5 / 7 / 6 | No |
| H₂O | Adjacent | 1.578 / 1.568 / 1.587 | 0.377 / 0.376 / 0.377 | 0.294 / 0.285 / 0.276 | 7 / 6 / 4 | No |
| H₄ | Assigned | 0.918 / 0.914 / 0.921 | 0.128 / 0.128 / 0.127 | 0.103 / 0.089 / 0.096 | 8 / 8 / 7 | Yes |
| H₄ | Projected | 0.919 / 0.916 / 0.923 | 0.127 / 0.127 / 0.127 | 0.103 / 0.086 / 0.094 | 8 / 8 / 7 | Yes |
| H₄ | Adjacent | 1.176 / 1.171 / 1.181 | 0.400 / 0.399 / 0.401 | 0.175 / 0.181 / 0.211 | 7 / 6 / 5 | No |
| LiH | Assigned | 0.156 / 0.155 / 0.157 | 0.082 / 0.081 / 0.082 | 0.027 / 0.051 / 0.046 | 8 / 8 / 8 | Yes |
| LiH | Projected | 0.153 / 0.152 / 0.154 | 0.080 / 0.080 / 0.081 | 0.026 / 0.051 / 0.045 | 8 / 8 / 8 | Yes |
| LiH | Adjacent | 0.263 / 0.261 / 0.266 | 0.672 / 0.670 / 0.674 | 0.304 / 0.386 / 0.315 | 8 / 8 / 8 | Yes |

Water missed by one stable-rate hit with the projected pilot. Its
1.239 mHa shot SE is now much larger than its 0.142 mHa selection
error. Adjacent reached seven stable hits but fell to four with upward
drift. On LiH the broad guard raised stable calibration SE to 0.672 mHa.
The sample is small and the three channels reuse the same selections.
Pooling alone was a selection control only.

## What happens outside the reference sector?

For each frozen projected direction we mixed HF with each determinant
differing in one occupation. We evaluated both ideal quotients on each
mixture by combining residuals and denominators before division. The
difference isolates operator mismatch. A leaked state may itself change
the target energy. No noisy preparation was used in acquisition.

| Ordinary sector | Median at 0.1% | Median at 0.5% | Median at 1% | Maximum at 1% |
|---|---:|---:|---:|---:|
| H₂O | 0.353 | 1.766 | 3.533 | 6.089 |
| H₄ | 0.368 | 1.842 | 3.683 | 6.949 |
| LiH | 0.208 | 1.038 | 2.076 | 21.772 |

All differences are in mHa. The adjacent guard brought every tested
difference below 1.3 × 10⁻⁷ mHa. It failed the 1.5× variance ceiling
on all three systems. The table gives median paired conditional shot
variance ratios against the same projected direction under ordinary
sector conservation. The three values again follow the channel order above.

| System | Adjacent, registered | HF toggles, exploratory | All diagonal, exploratory |
|---|---|---|---|
| H₂O | 1.619 / 1.619 / 1.618 | 1.023 / 1.022 / 1.023 | 1.044 / 1.044 / 1.044 |
| H₄ | 1.638 / 1.636 / 1.639 | 1.036 / 1.036 / 1.037 | 1.057 / 1.057 / 1.058 |
| LiH | 2.964 / 2.935 / 2.992 | 2.180 / 2.151 / 2.208 | 2.556 / 2.528 / 2.584 |

### Exploratory diagonal guards

After seeing the variance cost, we [refit](../../benchmarks/sector_diagonal.py)
the same projected directions with two narrower restrictions. Both keep
all within-sector constraints. One adds only diagonal rows for single
toggles of HF. The other conserves every Z-only word, covering every
computational-basis mixture. Neither guarantees arbitrary coherence
outside the original sector. Both reduced discrepancies below 10⁻⁷ mHa
on the tested mixtures. These are population calculations with replayed
pilots and fitted calibrations. No further endpoint shots were drawn.

On water, the all-diagonal variant added just 37 constraints and 4.4%
shot variance. Its stable population bias rose from 0.171 to 0.290 mHa.
On LiH even the toggle variant more than doubled shot variance. The
next test should compare all-diagonal and ordinary endpoints on fresh
water and H₄ preparations with explicit leakage, tracking shared
calibration uncertainty and bank accuracy. Retain the ordinary estimator
for justified in-sector states and leave package defaults unchanged.

## Scope and reproducibility

| System | Qubits | Graph settings | Words | Ordinary constraints | Adjacent constraints | Simulated shots |
|---|---:|---:|---:|---:|---:|---:|
| H₂O | 10 | 1,344 | 16,811 | 4,832 | 10,523 | 292,144,345 |
| H₄ | 8 | 433 | 2,719 | 608 | 1,269 | 297,246,787 |
| LiH | 8 | 213 | 1,411 | 494 | 873 | 332,999,815 |

Water and H₄ use the repository's stretched packet banks. LiH uses
the Phase 19 four-electron, four-orbital Hamiltonian and a new HF plus
six-determinant bank selected by direct coupling magnitude. This is
one geometry per molecule. All acquisitions simulate ideal HF preparation
with heterogeneous gate noise and asymmetric readout.

Each policy pays 16M shots per channel including 320k readout, 80k
early gate calibration, 7.84M pilot and 40k per refreshed location.
That leaves 7.16M endpoint shots for water and 7.28M for H₄ and LiH.
Sharing pilots and per-setting endpoint prefixes gives 922,390,947
distinct simulated shots across the primary screen. All 216 estimates
resolved. The largest independently reconstructed matrix defect was
below 6.9 × 10⁻¹⁰. True-channel recovery erred by less than
5.2 × 10⁻¹⁰ Ha.

Protocol commit `e5a30f71` preceded [producer](../../benchmarks/run_sector_pilot.py)
commit `5fe78a19`. The [audit](../../benchmarks/check_sector_pilot.py)
rechecks provenance, costs, calibrations, exact selections, covariance
propagation, fit certificates and decisions. Full [replay](../../REPRODUCING.md#fixed-spin-pilot-and-leakage)
regenerates the [water](sector_pilot_water.json.gz), [H₄](sector_pilot_h4.json.gz)
and [LiH](sector_pilot_lih.json.gz) records including the exploratory fits.
