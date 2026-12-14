# Follow-up implementation choices

Freeze with the second producer, before follow-up sampling. The
[registered sequence](ORDINARY_SEQUENCE_PROTOCOL.md) defines decisions.
The choice of pilot for each molecule depends only on its 32-family
confirmation, which is checked before drawing follow-up measurements.
The three follow-ups use disjoint families. No outcome of one follow-up
determines the other two designs.

* Compare both corrected policies to their own uncorrected controls.
  For each matched arm compare channel-averaged squared bank error.
  In the ideal census the per-shot cost is one register read. Retain
  two shots per setting and scale remaining allocations by largest
  remainder to fund the census.
* In stage 3 assume a common per-site failure rate on intended ones,
  with a categorical location and at most one loss per register. The
  calibration and HF marginals have identical per-site loss probabilities.
  Use 160k zero and 160k one assignment preparations. Keep conventional
  calibration for selection, planning, and gate contrast normalization
  in all methods. Gate probes have a single intended excited site in
  their excited branch. Attenuation therefore multiplies the same
  preparation-and-readout contrast as in conventional calibration.
* The conventional census uses 320k HF reads. The repeated method takes
  a second read of the 160k one calibrations and 160k HF reads. Combine
  their three marginal frequencies equally for occupied sites. Estimate
  each readout false negative from the two one-read moments, trusting
  zero preparation. Do not clip signed occupation estimates or use a
  site oracle. Use the fitted readout to rescore the independent endpoint.
  A separate diagnostic uses 0.2% relaxation between the calibration
  reads. Include the relaxation in data generation only. All three
  corrected policies share the same reduced endpoint histogram.
* For stage 4 form the intended HF distribution with the fitted early
  single-gate and routed-pair decays, bounded above by one, and fitted
  per-site assignment. Set model histogram row totals to the actual
  pilot totals. Blend weights are 50/50 by setting. Use the same ridge
  rule and three refits as the ordinary empirical method. Test each
  variant against the empirical control separately. Report both.
