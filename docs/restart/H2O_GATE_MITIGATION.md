# Calibrated gate mitigation on stretched H₂O

**Advance to a broader simulation.** The [registered screen](H2O_GATE_MITIGATION_PROTOCOL.md)
passed on all eight frozen pilot families from the [combined-noise study](H2O_POOLED_CONTRAST.md).
Gate calibration reduced median absolute population bias by **92.7%**
at a median **1.081×** paired shot variance. At 4M shots, **zero of eight**
corrected estimates reached 1.6 mHa of the bank root. Keep defaults unchanged.

## What passed

The target direction in each pair was selected once in the earlier study.
For that direction we recomputed the exact Rayleigh quotient and compared
it with the ratio of the population means under each fitted plan. This
measures systematic displacement conditional on the calibration and pilot.
A finite-shot ratio can have additional bias and sampling error. The
earlier +9.45 mHa diagnostic used true readout rates. Both operational arms
here use fitted readout rates and fresh endpoint shots.

| Registered condition | Observed | Required |
|---|---:|---:|
| Resolved pairs | 8/8 | 8/8 |
| Median absolute population bias | 0.678 mHa | ≤ 1.6 mHa |
| Reduction from 9.288 mHa, ratio of medians | 92.7% | ≥ 75% |
| Median paired ratio of population delta shot variances | 1.081 | ≤ 1.25 |

The worst corrected absolute population bias was 1.189 mHa. All eight
uncorrected biases were positive. The table below uses mHa and reports
medians except for counts and root mean square error (RMSE). The first
draw is the only endpoint used for the 4M comparison.

| Quantity | Readout only | Readout and gates |
|---|---:|---:|
| Absolute population bias against frozen direction | 9.29 | 0.68 |
| Population shot standard error | 5.65 | 5.87 |
| Propagated calibration standard error across draws | 0.71 | 0.73 |
| Absolute first-draw error against frozen direction | 12.06 | 3.51 |
| Absolute first-draw error against bank root | 18.56 | 4.07 |
| First draws within 1.6 mHa of bank root | 0/8 | 0/8 |
| Conditional RMSE against frozen direction across all draws | 11.35 | 6.02 |
| Draws within 1.6 mHa of bank root | 1/128 | 9/128 |

Each frozen direction was already **3.03–10.06 mHa** above the exact
seven-vector bank root (−74.7642412548 Ha), with median selection error
**4.64 mHa**. Endpoint fluctuations can cancel part of this error. The
4.07 mHa bank median is therefore a poor forecast of repeated performance.
All 256 ratios resolved. Across the eight families, the median ratio of
empirical variance over 16 draws to conditional population delta variance
was 0.95 for readout alone and 0.97 with gate correction. Repeats share
the same calibration and selected direction. They give no independent
replication of either step. The bank target itself excludes basis error
relative to the sector ground state.

## How much depends on the noise model?

The simulator applies independent local Pauli errors at 0.1% and CZ errors
at 0.3% with routing multiplier two, followed by asymmetric product readout
errors (1–2% false ones and 2.5–3.5% false zeros). The calibration assumes
ideal preparations and a common decay for each gate class. Repeated
identity sequences of 128 H or 64 routed CZ gates on a single calibration
site estimate these decays. The measured zero/one contrast is divided by
the fitted assignment contrast before taking the negative log per gate.

For each measured parity the [score implementation](../../benchmarks/h2o_gate_scores.py)
propagates its Pauli mask backwards through the compiled Clifford circuit.
Each gate contributes once if its output support intersects that mask.
The inverse attenuation multiplies the signed readout score. The same
factor changes the pilot covariance and score ranges used for coefficient
splitting and allocation. The calibration derivative includes reuse of
the qubit-zero readout fit in both decay fits. Summing derivatives before
forming the covariance retains correlations across settings. The
denominator guard uses both shot and shared calibration uncertainty.

Holding the corrected weights, counts and readout fit fixed gives these
median signed population shifts relative to the frozen directions.

| Fraction of fitted log correction | Shift (mHa) |
|---|---:|
| 0% | +8.98 |
| 80% | +1.76 |
| 100% | −0.06 |
| 120% | −1.89 |

Disabling gate correction on the **same first-draw bit strings** raises
median absolute endpoint error from 3.51 to 7.75 mHa. With true gate and
readout rates substituted only after freezing the design, the largest
population discrepancy is below 3.53 × 10⁻¹⁰ Ha. This checks consistency
with the simulator. Both 20% perturbations cross the accuracy threshold.
Neither perturbation directly simulates spatial heterogeneity or drift.

**Next experiment.** Test fresh pilots at 4M and 16M, crossing endpoint
correction with correction during direction selection. Include held-out
gate locations and drift between calibration and acquisition. Track
selection, frozen-direction bias, shot variance and unconditional bank
success separately. The present result is conditional simulation evidence
on known pilots, with no hardware or coverage claim.

## Accounting and replay

Each arm charges 80,000 assignment and 1,960,000 pilot shots per family.
We replayed these from the original seeds, checked each stage histogram
hash and matched the old control weights and counts. The control uses
1,960,000 endpoint shots. The corrected plan reserves 80,000 for gate
calibration (20,000 for each gate and preparation) and uses 1,880,000
endpoint shots.

| Across eight pairs | Simulated shots |
|---|---:|
| Shared pilot and readout replay from the earlier study | 16,320,000 |
| New gate calibrations and first endpoints | 31,360,000 |
| Additional 15 endpoints per plan, diagnostics only | 460,800,000 |
| **New total excluding replay** | **492,160,000** |

No families were replaced. Diagnostic draws never enter the matched
estimates. The protocol was committed at `1b98945` and the
[producer](../../benchmarks/run_h2o_gate_mitigation.py) at `f924f43`.
The [structural audit](../../benchmarks/check_h2o_gate_mitigation.py)
independently checks the sequence error counts using the analytic
decay law, checks budgets, recomputes exact targets and propagates
the archived gradients and covariances through the quotient. Full
[replay](../../REPRODUCING.md#stretched-h2o-gate-mitigation) regenerates
the histograms and split weights identified by hashes in the
[record](h2o_gate_mitigation_results.json.gz). Compressed SHA-256
`c2c485a7f8742a0adbd386af9b7caa2e74ece5364a9e6a7ed5b47de0944d2da8`.
