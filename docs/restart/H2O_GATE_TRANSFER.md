# Stretched H₂O with spatially varying gate errors and drift

**Keep gate correction at the endpoint for the next experiment.**
Applying the same calibration during direction selection failed the
[registered comparison](H2O_GATE_TRANSFER_PROTOCOL.md) at both budgets.
Neither policy met the robustness or bank accuracy criteria. No defaults
change. This test uses one synthetic spatial pattern, independent Pauli
errors and ideal preparation. It provides no hardware validation.

At 16M shots with stable rates, endpoint-only mitigation cut median
absolute population bias from **10.74 to 1.95 mHa** at **1.038×** shot
variance. The bank error fell from 11.96 to 3.39 mHa. Only 2 of 8
estimates were within 1.6 mHa of the exact seven-vector bank root.
This threshold does not include the gap from the bank to the full
sector ground state.

## Does correcting the pilot improve the selected direction?

Both policies use readout correction throughout. The **Readout** pilot
leaves gate correction to the endpoint. The **Both** pilot also corrects
gate attenuation in the pilot word estimates and in the covariance and
ranges used to allocate the second stage.

| Budget | Readout pilot selection error | Both pilot selection error | Paired wins for Both | Stable bank error, Readout → Both |
|---:|---:|---:|---:|---:|
| 4M | 8.445 | 8.201 | 4/8 | 8.92 → 9.61 |
| 16M | 1.080 | 1.134 | 2/8 | 3.39 → 3.47 |

Selection error is the exact energy of the selected direction above the
bank root in mHa, summarized by its median. Advancing correction to the
pilot required at least six wins, a 10% median reduction and no increase
in median stable bank error at each budget. Neither budget met any of
these three conditions. Families are paired within a budget. Different
budgets use independent families.

## What limits the endpoint?

The calibration covers one site and one CZ edge. Remaining sites and
edges run 30% above or below nominal rates of 0.1% and 0.3%, respectively.
Routing doubles the CZ exposures. The simulator propagates Pauli errors
through each compiled circuit. Inference applies one fitted decay per
gate class everywhere. The assignment channel stays fixed.

At 16M shots the endpoint-only policy's median selection error is
1.08 mHa, while the stationary population shift remains positive in
every family (1.16 to 2.60 mHa). The shot standard error is 2.76 mHa.
Increasing the shot count alone cannot correct a persistent mismatch
between the fitted channel and the measured circuit.

For the two stress channels, rates change after the pilot and before
endpoint acquisition. A 20% drop nearly cancels the stationary shift.
A 20% increase leaves a 4.13 mHa median shift and zero bank hits at 16M.
No cell exceeded the 1.25 variance ratio ceiling. The bias criterion of
1.6 mHa failed in every stable and higher-rate cell. Both policies missed
the required six bank hits in each 16M channel. All 192 ratios resolved.

**Next test.** At 16M, hold the readout-corrected pilot fixed and compare
single-location calibration with calibration across sites and CZ edges.
Cross each with a refresh immediately before the endpoint. Charge all
extra calibrations to the endpoint budget and evaluate on held-out
locations. That comparison can separate spatial mismatch from drift.

## Corrected endpoints

All errors, shifts and standard errors below are in mHa. Each cell
uses eight families. The signed shift is the population quotient minus
the exact quotient of the selected direction. Bias is the median of the
absolute shifts. Shot SE uses population covariance at fixed calibration.
Endpoint and bank columns are median absolute finite-shot errors relative
to the selected direction and the exact bank root, respectively. Hits
count all bank errors at most 1.6 mHa. The variance ratio compares gate
scoring on versus off on each fixed plan and reports the paired median.

| Budget | Gate rates | Pilot | Signed shift | Bias | Shot SE | Endpoint | Bank | Hits | Variance ratio |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4M | Stable | Readout | 2.48 | 2.48 | 5.81 | 3.20 | 8.92 | 0/8 | 1.038 |
| 4M | Stable | Both | 2.48 | 2.48 | 5.85 | 4.17 | 9.61 | 1/8 | 1.038 |
| 4M | −20% | Readout | 0.18 | 0.64 | 5.80 | 2.50 | 6.67 | 1/8 | 1.038 |
| 4M | −20% | Both | 0.18 | 0.64 | 5.84 | 2.92 | 6.69 | 1/8 | 1.038 |
| 4M | +20% | Readout | 4.76 | 4.76 | 5.81 | 2.99 | 11.83 | 1/8 | 1.038 |
| 4M | +20% | Both | 4.77 | 4.77 | 5.85 | 3.90 | 11.61 | 0/8 | 1.038 |
| 16M | Stable | Readout | 1.95 | 1.95 | 2.76 | 2.51 | 3.39 | 2/8 | 1.038 |
| 16M | Stable | Both | 1.95 | 1.95 | 2.76 | 2.47 | 3.47 | 2/8 | 1.038 |
| 16M | −20% | Readout | -0.24 | 0.39 | 2.75 | 2.36 | 1.71 | 3/8 | 1.038 |
| 16M | −20% | Both | -0.24 | 0.39 | 2.76 | 2.16 | 1.76 | 3/8 | 1.038 |
| 16M | +20% | Readout | 4.13 | 4.13 | 2.76 | 5.56 | 6.30 | 0/8 | 1.038 |
| 16M | +20% | Both | 4.13 | 4.13 | 2.76 | 5.75 | 6.60 | 0/8 | 1.038 |

## Same histograms with gate scoring disabled

These controls retain fitted readout correction and the same gate-aware
endpoint allocation, split coefficients and bit strings. They isolate the
scoring change. They do not measure the best readout-only allocation.

| Budget | Gate rates | Pilot | Signed shift | Bias | Shot SE | Endpoint | Bank | Hits |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 4M | Stable | Readout | 11.68 | 11.68 | 5.70 | 8.73 | 17.76 | 0/8 |
| 4M | Stable | Both | 11.70 | 11.70 | 5.74 | 9.28 | 18.81 | 0/8 |
| 4M | −20% | Readout | 9.42 | 9.42 | 5.70 | 9.83 | 15.87 | 0/8 |
| 4M | −20% | Both | 9.44 | 9.44 | 5.74 | 9.68 | 15.89 | 0/8 |
| 4M | +20% | Readout | 13.92 | 13.92 | 5.70 | 10.90 | 20.78 | 0/8 |
| 4M | +20% | Both | 13.95 | 13.95 | 5.74 | 11.09 | 20.67 | 0/8 |
| 16M | Stable | Readout | 10.74 | 10.74 | 2.71 | 11.07 | 11.96 | 0/8 |
| 16M | Stable | Both | 10.74 | 10.74 | 2.71 | 11.03 | 12.03 | 0/8 |
| 16M | −20% | Readout | 8.60 | 8.60 | 2.70 | 6.76 | 8.59 | 1/8 |
| 16M | −20% | Both | 8.60 | 8.60 | 2.71 | 6.94 | 8.70 | 0/8 |
| 16M | +20% | Readout | 12.86 | 12.86 | 2.71 | 14.19 | 15.03 | 0/8 |
| 16M | +20% | Both | 12.86 | 12.86 | 2.71 | 14.39 | 15.31 | 0/8 |

## Measurement and accounting

The [protocol](H2O_GATE_TRANSFER_PROTOCOL.md) fixed the comparison before
sampling. For each budget we generated eight new families. Each policy
used two independent half-pilots. Within each half, stage one allocated
uniformly. The direction and score covariance from that stage determined
the allocation for stage two. We pooled both stages and halves to freeze
one direction per policy. Both policies then used the gate-aware covariance
split, protected allocation and joint calibration derivatives from
[the frozen study](H2O_GATE_MITIGATION.md). The held-out endpoint played
no role in selection.

| Per policy and channel | Readout calibration | Gate calibration | Pilot | Endpoint |
|---:|---:|---:|---:|---:|
| 4M | 80,000 | 80,000 | 1,960,000 | 1,880,000 |
| 16M | 320,000 | 80,000 | 7,840,000 | 7,760,000 |

For each setting both policies share draws up to the smaller count.
Extra shots use separate streams. The two drift channels reuse the same
calibration, pilot and endpoint plans but have fresh endpoint samples.
Each on/off comparison uses one histogram. This preserves marginal
budgets and reduces paired variation. There are 16 independent families,
32 selected directions, 96 endpoint histograms and 192 scored ratios.

| Distinct simulated shots | Count |
|---|---:|
| Calibration and pilots | 83,045,322 |
| Stable endpoints | 77,464,044 |
| Two additional drift channels | 154,928,088 |
| **Total** | **315,437,454** |

The protocol was committed at `95720d5`, then the
[producer](../../benchmarks/run_h2o_gate_transfer.py) at `5bdffde`.
The [structural audit](../../benchmarks/check_h2o_gate_transfer.py)
replays calibration draws, reconstructs the exact directional errors,
checks observed covariances and shot costs, and recomputes all decisions.
The [record](h2o_gate_transfer_results.json.gz) retains histogram and
weight hashes. [Full replay](../../REPRODUCING.md#stretched-h2o-gate-transfer)
regenerates those quantities. Compressed SHA-256
`05f70531f943dc4f97ca4900edc06a4134f1ddb925ba2444d75b8d3ef522e48a`.
