# Prospective confirmation of forward planning on stretched water

Freeze before sampling. Follow the [eight-family screen](ORDINARY_SEQUENCE.md)
with 32 new families, 208–239, on the same ten-qubit, seven-vector bank.
The comparison is the full forward planner against empirical planning.
Omit the blend and guard. No defaults change.

## Cases, costs and pairing

Use three cases per family. Report each separately.

| Case | Total HF loss | Loss per intended one in assignment and all gate probes |
|---|---:|---:|
| Clean | 0 | 0 |
| Shared | 0.001 | 0.001/6 |
| Mismatch | 0.001 | 0.003/6 |

The third case is a deliberately amplified sensitivity test. No device
rates are inferred. Draw at most one loss per preparation, uniformly
on intended ones. A trusted zero stays zero before readout. Include
the existing asymmetric readout errors. Use conventional assignment
calibration, which absorbs calibration preparation error. No census.
HF loss applies before every pilot and endpoint circuit. Use the
existing family spatial pattern, with gate rates stable, −20% and
+20% at the endpoint. Keep the three channels within family.

Charge each arm in each channel 320k assignment shots, 80k early gate
shots, 3.92M pilot shots, 600k spatial gate shots and 11.08M endpoint
shots, totaling 16M. Use two pilot halves, each uniform then adaptive.
Both arms use the same projected pilot direction, shift, calibration
and three fixed-spin fits. The model uses intended HF with early fitted
assignment and global gate rates, scaled to the pilot totals per setting.
Only planning sees that distribution. No true rates, refresh counts,
endpoint data or ideal target enter planning. Use matched prefixes per
setting for the two independent-of-pilot endpoint estimates. Reuse the
family seed convention across cases, with disjoint streams by purpose.
No replacements or tuning.

## Decisions

Use the ideal bank root. Loss is the conditional population delta-method
shot variance plus squared population error, averaged over the three
channels within family. This captures the realized calibration offset
once. For each case require all of the following for precision.

* Median paired population shot variance ratio at most 0.90 in every
  channel.
* Lower mean loss, at least 24 of 32 strict paired loss wins and the
  upper endpoint of a paired 95% percentile interval on the ratio of
  mean losses below one. Draw 20,000 family resamples with replacement
  using NumPy default_rng seed 22132. Use the same indices in each case.

For accuracy separately require at least 24 of 32 model estimates within
1.6 mHa in every channel of each case. Report both hit counts, paired
gains and losses, realized RMS error and bias. This is an absolute
threshold. It cannot establish superior hit probability. Report also
the channel medians of shot SE, the estimated calibration contribution
and the per-family loss decomposition. All three cases must pass both
criteria for a general recommendation within this simulation. Any
unresolved record is a miss and blocks confirmation. The screen does
not establish full-space accuracy, portability or hardware performance.
