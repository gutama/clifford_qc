# Which measurement basis and coefficient constraints help stretched H₂O?

**Keep the graph settings and test fixed-spin constraints on fresh
pilots.** At 16M shots this combination lowered median conditional
shot variance by about **81%** relative to the [three-refit control](H2O_ENDPOINT_VARIANCE.md).
The local product alternative was less precise even with the same
sector restriction. The [registered](H2O_BASIS_CONSTRAINTS_PROTOCOL.md)
variance and bias criteria passed only for graph-sector. All four
designs missed the separate bank accuracy criterion.

| Stable gate rates | Word conservation SE | Sector conservation SE | Within-basis variance reduction |
|---|---:|---:|---:|
| Two-qubit graph blocks | 2.642 | **1.160** | 80.8% |
| Local X/Y/Z products | 6.222 | 2.873 | 78.7% |

SE is in mHa. Reductions use the median of paired population variance
ratios. Eight known pilot families each supplied one direction and one
spatial pattern. The two drift tests reuse them. All 96 primary estimates
resolved, including 24 archived controls. The study is conditional on
those families and on ideal reference preparation.

## Why sector conservation works

A Pauli word flips a subset of occupation bits. Two different words can
have identical actions between the allowed input and output states.
For example, if the only flips exchange two same-spin occupations,
XX and YY have the same matrix elements within the fixed-count sector.
They have opposite signs on the transition from 00 to 11 outside it.

The sampled **reference** has three alpha and three beta electrons on ten
interleaved spin orbitals. Write \(P\) for the projector onto all
\(\binom{5}{3}^2=100\) such determinants. For the residual and denominator
operators separately, retain the original constant and require

\[
  P\left(\sum_{g,w} x_{gw} W_w\right)P
  = P\left(\sum_w t_w W_w\right)P .
\]

Here \(t_w\) is the target word coefficient and \(x_{gw}\) is its weight
in setting \(g\). Word conservation instead requires
\(\sum_g x_{gw}=t_w\) for each of 16,811 words. The new constraints
retain **4,832 independent real equations per operator**. They cover
coherent superpositions as well as diagonal states in the sector.
No individual reference amplitude is used to select coefficients.

The [solver](../../benchmarks/h2o_sector_split.py) separates matrix
elements by XOR mask and forms an orthonormal basis of each real and
imaginary row space. A constrained quadratic solve minimizes the same
regularized pilot variance with a shared calibration term. Block inverses
handle independent setting noise and a low-rank update accounts for
shared calibration. Three refits alternate with the same 95/5 allocation
as the control. Plans freeze before the spatial refresh.

A second implementation applied single-qubit Pauli factors directly to
all 100 input determinants. The largest absolute entrywise discrepancy
over both projected matrices, both sector designs and all families was
\(2.29\times10^{-10}\). Supplying true calibration values after freezing
recovered the exact selected energy to within \(4.19\times10^{-10}\) Ha
for every new design and channel.

## All primary results

Shot SE conditions on the fitted calibration. Cal SE uses the shared
gradient of the observed ratio. Bias is absolute population error against
the exact selected direction. Endpoint and bank errors use one finite-shot
estimate against the direction and the exact seven-vector bank root,
respectively. Continuous columns report medians in mHa except for the
dimensionless variance ratio relative to graph-word. Wins are strict
paired variance reductions versus graph-word. Bank hits require error
at most 1.6 mHa. The bank target excludes any bank-to-ground gap.

| Rates | Design | Variance ratio | Wins | Shot SE | Cal SE | Bias | Endpoint | Bank | Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stable | Graph word | 1.000 | — | 2.642 | 0.373 | 0.133 | 3.018 | 1.817 | 3/8 |
| Stable | Graph sector | 0.192 | 8/8 | 1.160 | 0.151 | 0.084 | 0.779 | 1.137 | 5/8 |
| Stable | Product word | 5.640 | 0/8 | 6.222 | 0.673 | 0.148 | 4.424 | 3.678 | 3/8 |
| Stable | Product sector | 1.206 | 0/8 | 2.873 | 0.297 | 0.153 | 1.548 | 2.240 | 3/8 |
| −20% | Graph word | 1.000 | — | 2.631 | 0.372 | 0.137 | 1.518 | 1.781 | 3/8 |
| −20% | Graph sector | 0.192 | 8/8 | 1.155 | 0.149 | 0.077 | 0.488 | 1.455 | 4/8 |
| −20% | Product word | 5.670 | 0/8 | 6.210 | 0.674 | 0.148 | 3.797 | 2.545 | 2/8 |
| −20% | Product sector | 1.212 | 0/8 | 2.868 | 0.294 | 0.153 | 2.723 | 3.680 | 2/8 |
| +20% | Graph word | 1.000 | — | 2.653 | 0.373 | 0.128 | 1.970 | 3.536 | 3/8 |
| +20% | Graph sector | 0.192 | 8/8 | 1.165 | 0.151 | 0.099 | 0.915 | 1.484 | 5/8 |
| +20% | Product word | 5.611 | 0/8 | 6.233 | 0.678 | 0.148 | 3.837 | 3.997 | 3/8 |
| +20% | Product sector | 1.200 | 0/8 | 2.878 | 0.296 | 0.153 | 1.509 | 1.913 | 4/8 |

The graph-sector plan improved variance in 8/8 families in each channel.
It met the 0.90 variance-ratio ceiling, six-win minimum and both bias
limits in every channel. Bank hits were 5/8, 4/8 and 5/8, below the
required 6/8 per channel. Product-sector improved all eight comparisons
against product-word in every channel, yet retained about 20–21% more
variance than graph-word. This compares complete designs. Differences
include reader overlap, grouping and the cost of learning a new plan.

## What limits accuracy?

In a supplemental stable-rate test, 64 fresh graph-sector endpoints per
family used the same frozen designs. The comparison uses #217's archived
refit repeats. Endpoint draws are independent between methods. The
square root of the mean within-family variance fell from 2.624 to
1.154 mHa. The ratio of summed sample variances was
0.1935, an **80.7% reduction**. All eight families improved. Median
absolute bank error fell from 2.084 to 1.692 mHa. These are raw ratios
with every denominator above 0.05, separate from the guarded primary test.

| Family | Exact selection error (mHa) | Word hits / 64 | Sector hits / 64 |
|---|---:|---:|---:|
| 0 | 1.323 | 21 | 38 |
| 1 | 2.321 | 25 | 16 |
| 2 | 1.250 | 26 | 28 |
| 3 | 1.028 | 22 | 37 |
| 4 | 1.371 | 26 | 32 |
| 5 | 1.068 | 26 | 41 |
| 6 | 2.727 | 12 | 6 |
| 7 | 1.184 | 28 | 41 |
| **Total** | | **186/512 (36.3%)** | **239/512 (46.7%)** |

The two pilots already more than 1.6 mHa above the bank root had fewer
hits under the lower-variance design. A noisy endpoint can cancel a
selection error by chance. Improving direction selection is the next
priority. Repeats measure conditional sampling variation and add no
independent pilots.

## Sensitivity to preparation leakage

We mixed the Hartree–Fock determinant with one determinant differing by
a single occupation bit. We tested all ten toggles for each of the eight
graph-sector fits. At each mixture fraction, we evaluated both ideal
quotients on that same mixture, combining numerator and denominator
before division. These discrepancies isolate loss of operator equivalence
outside the sector. This synthetic test leaves hardware leakage rates and the effect of
arbitrary coherent preparation errors unknown.

| Out-of-sector fraction | Median difference (mHa) | Maximum (mHa) | Above 1.6 mHa |
|---|---:|---:|---:|
| 0.1% | 0.361 | 0.620 | 0/80 |
| 0.5% | 1.803 | 3.101 | 48/80 |
| 1% | 3.607 | 6.203 | 59/80 |

**Keep this estimator experimental.** Require a justified fixed-count
reference or quantify the leakage error. A follow-up could impose
additional constraints on adjacent particle-number sectors, then test
whether the variance gain survives. Measurement gate and readout noise
in this study occur after ideal preparation.

## Costs and provenance

Each arm pays 320k readout, 80k early gate calibration, 7.84M pilot and
600k spatial refresh shots. Graph uses the remaining 7,160,000 shots in
1,344 settings. Product assigns each word to its X/Y pattern with Z on
the other sites. It pays 128 preliminary shots in each of 4,131 settings,
leaving 6,631,232 endpoint shots. Product measurement uses no CZ gates.
The two product arms share per-setting prefixes. Initial acquisition,
calibrations and graph-word endpoints come from #217.

| New simulated shots | Count |
|---|---:|
| Product planning | 4,230,144 |
| Graph-sector endpoints | 171,840,000 |
| Paired product endpoints | 207,798,375 |
| **Primary total** | **383,868,519** |
| Supplemental graph-sector repeats | 3,665,920,000 |

The protocol at `91523544` preceded the [producer](../../benchmarks/run_h2o_basis_constraints.py)
at `d31f3670`. The [structural audit](../../benchmarks/check_h2o_basis_constraints.py)
checks the parent and calibration bindings, reproduces product probe hashes,
checks fit certificates and ratio covariance, and recomputes costs and
decisions. The [supplement](../../benchmarks/h2o_basis_diagnostics.py)
reconstructs the final sector weights and checks their hashes before
drawing. [Replay instructions](../../REPRODUCING.md#stretched-h2o-basis-constraints)
cover the [primary record](h2o_basis_constraints_results.json.gz) and
[supplement](h2o_basis_diagnostics.json.gz). A full primary replay with
a fresh bank cache produced a byte-identical archive. Package defaults
remain unchanged.
