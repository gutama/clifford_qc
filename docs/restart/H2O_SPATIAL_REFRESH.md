# Spatial gate calibration immediately before the stretched H₂O endpoint

**The four-schedule comparison missed both registered criteria.** Refreshing
all locations reduced median absolute population bias from 4.13 to 0.50 mHa
when error rates rose 20%, and from 1.95 to 0.36 mHa at stable rates.
When rates fell 20%, the original calibration already had a median bias of
0.39 mHa. Spatial refresh reached 0.41 mHa and improved only four of eight
paired families. The [protocol](H2O_SPATIAL_REFRESH_PROTOCOL.md) required
at least six improvements in **each** channel to advance to replication.
Package defaults remain unchanged.

## What changed with calibration?

All four schedules use the same eight readout-corrected pilots from the
[16M gate transfer study](H2O_GATE_TRANSFER.md). We froze the selected
directions, shifts and split weights. The median exact selection error was
1.080 mHa above the seven-vector bank root. A single calibration measures
site 0 and edge 0–1. A spatial calibration measures ten sites and five
edges. Early measurements precede the change in rates. Refresh measurements
immediately precede endpoint acquisition. We simulated fresh, paired endpoint
samples, so even the baseline finite-shot errors can differ from the earlier
study. Its population means and covariances reproduced in all 24 comparisons.

| Gate rates | Baseline bias | Spatial refresh bias | Paired bias wins | Shot variance ratio | Bank hits |
|---|---:|---:|---:|---:|---:|
| Stable | 1.95 | 0.36 | 8/8 | 1.090 | 4/8 |
| −20% | 0.39 | 0.41 | 4/8 | 1.080 | 3/8 |
| +20% | 4.13 | 0.50 | 8/8 | 1.099 | 6/8 |

All 96 ratios resolved. Spatial refresh met the 1.6 mHa median bias
limit and the 1.25 median paired shot variance ratio limit in every
channel. Only the rising-rate channel reached six bank hits. Each hit
requires an observed energy within 1.6 mHa of the exact bank root.
This target excludes any gap between the bank and the sector ground state.

The falling-rate result is consistent with cancellation. An early spatial
map alone left 2.30 mHa of bias and refreshing the single location alone
left 1.71 mHa. With both changes the bias returned to roughly the original
level. The conditional shot standard error of 2.86–2.89 mHa still exceeds
the bank tolerance and is about eight times the estimated calibration
standard error. A useful next test would vary endpoint allocation and
budget on fresh pilots and independent spatial patterns, keeping the
accuracy criterion fixed. The present screen uses one synthetic pattern
and ideal preparation. It cannot establish hardware performance.

## All schedules

Values are medians across eight families in mHa. Bias measures absolute
population error against the exact selected direction. Shot SE uses the
population covariance conditional on calibration. Cal SE propagates
shared readout and gate uncertainties through the observed ratio. Endpoint
and bank errors are absolute finite-shot errors against the exact selected
direction and bank root respectively. The variance ratio is the median of
paired population shot variances relative to single early.

| Rates | Schedule | Bias | Shot SE | Cal SE | Endpoint | Bank | Hits | Variance ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | Single early | 1.95 | 2.76 | 0.38 | 1.06 | 2.03 | 3/8 | 1.000 |
| Stable | Single refresh | 1.99 | 2.77 | 0.38 | 0.89 | 1.92 | 3/8 | 1.010 |
| Stable | Spatial early | 0.42 | 2.86 | 0.37 | 1.70 | 1.90 | 4/8 | 1.078 |
| Stable | Spatial refresh | 0.36 | 2.88 | 0.37 | 1.96 | 1.72 | 4/8 | 1.090 |
| −20% | Single early | 0.39 | 2.75 | 0.38 | 1.52 | 2.07 | 4/8 | 1.000 |
| −20% | Single refresh | 1.71 | 2.76 | 0.37 | 2.27 | 2.52 | 0/8 | 1.003 |
| −20% | Spatial early | 2.30 | 2.86 | 0.37 | 2.30 | 2.08 | 4/8 | 1.078 |
| −20% | Spatial refresh | 0.41 | 2.86 | 0.36 | 1.71 | 2.23 | 3/8 | 1.080 |
| +20% | Single early | 4.13 | 2.76 | 0.38 | 3.11 | 4.02 | 1/8 | 1.000 |
| +20% | Single refresh | 2.34 | 2.78 | 0.38 | 1.39 | 2.25 | 1/8 | 1.018 |
| +20% | Spatial early | 2.08 | 2.86 | 0.37 | 1.70 | 2.34 | 3/8 | 1.078 |
| +20% | Spatial refresh | 0.50 | 2.89 | 0.37 | 1.08 | 1.13 | 6/8 | 1.099 |

## How much does each pair matter?

Each omission replaces both site fits and the connecting edge fit with
their respective remaining class averages. Only scoring changes. The last
two columns use true gate rates with fitted or true readout rates. Entries
are median absolute population biases in mHa.

| Rates | Omit 0–1 | Omit 2–3 | Omit 4–5 | Omit 6–7 | Omit 8–9 | True gates | Both true |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 0.308 | 0.398 | 0.365 | 0.341 | 0.338 | 0.444 | <0.000001 |
| −20% | 0.324 | 0.418 | 0.441 | 0.430 | 0.426 | 0.444 | <0.000001 |
| +20% | 0.326 | 0.339 | 0.354 | 0.373 | 0.323 | 0.444 | <0.000001 |

Even exact gate rates leave about 0.44 mHa with fitted assignment.
Supplying both true channels recovers the selected energy to within
0.0000003 mHa in every family. These are simulator diagnostics after
freezing the plan. No oracle information entered selection or allocation.

## Shot accounting and replay

Each arm pays 320,000 readout and 7,840,000 pilot shots. Additional
calibration displaces endpoint shots inside the same 16M budget.

| Schedule | Gate calibration | Endpoint |
|---|---:|---:|
| Single early | 80,000 | 7,760,000 |
| Single refresh | 160,000 | 7,680,000 |
| Spatial early | 600,000 | 7,240,000 |
| Spatial refresh | 680,000 | 7,160,000 |

The eight families reuse the original pilots and two early probes.
Expanding the early maps costs 4,160,000 new shots. Three refreshes per
family cost 14,400,000. The nested endpoints share samples within each
setting and channel, costing 186,240,000. This gives **204,800,000 distinct
new simulated shots**. A deterministic rerun from a fresh cache produced
byte-identical family files and the same compressed archive. It adds no
independent evidence.

The [producer](../../benchmarks/run_h2o_spatial_refresh.py) at
`8812364` follows protocol commit `8a8aaa9`. The
[audit](../../benchmarks/check_h2o_spatial_refresh.py) verifies the
calibration counts, parent bindings, shot budgets, uncertainty propagation,
baseline population results and decisions. [Full replay](../../REPRODUCING.md#stretched-h2o-spatial-refresh)
also regenerates the histograms and split weights.
[Compressed record](h2o_spatial_refresh_results.json.gz) SHA-256
`0e2552c083fc46dea8936ebaea6bcffd864d645c593050f8f9cd0003ea301d7f`.
