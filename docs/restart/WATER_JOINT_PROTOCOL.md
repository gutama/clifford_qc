# Prospective joint assignment and spectator correction

Freeze before sampling. Reuse the [crossed stress design](WATER_CROSSTALK_PROTOCOL.md)
on 32 fresh water families 272–303. Use the same four cells, shared
0.1% HF preparation loss, disjoint pair layout, gate drifts, paired
prefixes and seeds by purpose. Each cell compares empirical and forward
planning. Keep the pilot, selected direction and three planning refits
unchanged from the prior study. Correct the endpoint so the same draws
isolate the effect of rescoring. The earlier data inform the design only.

## Estimation

* Summarize all five pair covariances and Pearson correlations in the
  earlier all-zero calibration registers, without double counting
  identical calibration shots across gate cases. Estimate each fresh
  pair covariance from that family's own 160k zero shots, using the
  centered sample product divided by N. Use the existing zero and one
  marginal fits. Assume conditional excess double-flip probability is
  constant across the four true inputs within each pair. Invert that
  joint assignment law for endpoint parity scores. Use signed fits,
  with no supplied rate, threshold or case-based switch.
* During each 64-CZ spatial probe also observe its initially zero
  spectator on both active-input branches. Pool 40k observations per
  edge. Its channel is independent of the active bit in this simulator
  because the two use distinct readout pairs and independent faults.
  Estimate signed log attenuation per CZ from its readout-corrected
  contrast. Count the events whose propagated X anticommutes with
  each measured parity. Apply the corresponding inverse attenuation.
* Propagate the full empirical covariance of assignment marginals and
  pair estimates, including cross-site and shared-parameter effects,
  and gate and spectator counting noise through both endpoint moments
  and their ratio to first order. Condition on the fitted direction and
  plan. Do not claim coverage. Retain the old product and pair-only
  endpoint estimates on the same samples as diagnostic ablations.

## Budget and decision

Charge one shot per circuit, including simultaneous active and spectator
readout. Per policy per channel spend 320k assignment, 80k early gate,
3.92M pilot, 600k spatial calibration and 11.08M endpoint shots, 16M
total. The full joint-plus-spectator estimator is primary, including
in the control. Apply the prior precision and accuracy criteria unchanged.

Within each cell average conditional population shot variance plus
squared population energy offset from the seven-vector root over the
three channels within each family. Require median paired variance ratio
(model over empirical) at most 0.90 per channel, lower mean loss,
at least 24 strict family loss wins and paired bootstrap upper endpoint
below 1 for the ratio of means (20,000 draws, seed 22132, two-sided 95%
percentile interval). Separately require model hits within 1.6 mHa of
the bank root in at least 24/32 families in every channel. All four
cells must pass both rules for a robustness claim. Unresolved estimates
are misses and block confirmation. No exclusions, replacements or tuning.
