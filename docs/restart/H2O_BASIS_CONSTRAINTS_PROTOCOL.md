# Basis and coefficient constraints for the stretched-water endpoint

Parent `337d9d5d51660e400a145a8526bfabab67a342de`. Conditional follow-up on the eight
known [endpoint-variance families](H2O_ENDPOINT_VARIANCE.md). Reuse their
directions, shifts, calibration, random gate patterns and drift channels.
Retain their graph-word refit as the control. No new pilot selection.
Use the same numerical environment and one numerical thread per worker.
This is an exploratory comparison on known designs, without new hardware
claims or package default changes.

## Two measurement designs and two equality constraints

* Graph uses the same 1,344 two-qubit block settings, overlapping readers
  and pooled pilot as #217. Start sector refits at that study's Counts
  allocation. Retain the control's archived endpoint observations.
* Product measures X or Y locally at each flipped site, Z elsewhere.
  Use H for X and SDG then H for Y. Group by complete axis tuple and
  assign each word once. Use ascending packed X/Y codes. The 4,131
  settings each spend 128 independent preliminary shots under stable
  rates for planning. Charge these to the 7,160,000 endpoint allowance.
  Start from an even allocation, then apply the #217 ratio allocation
  on unsplit weights for the word arm and to initialize sector refits.
  Keep the full calibration cost even though the product endpoint needs
  no CZ. The comparison includes grouping, overhead and available readers.
* Word conservation fixes the coefficient sum for each original Pauli
  word for both shifted numerator and denominator. Sector conservation
  fixes both entire projected operators within the interleaved sector
  of three alpha and three beta electrons. Leave constants untouched.
  Enforce real and imaginary matrix elements, grouped by flip mask.
  The sector contains 100 determinants. Check every matrix element
  independently to absolute error below 1e-8 before sampling. No use
  of exact reference amplitudes or exact energies in planning.
* For each sector arm alternate the regularized minimum-variance split
  and the protected 95/5 ratio allocation three times. Use #217's ridge,
  shared early calibration uncertainty and pilot covariance. Do not
  select among iterates. Freeze before applying the same spatial refresh
  as #217. Keep its denominator guard. Score using the actual per-location
  exposures. Verify the ideal-channel energy with exact noise parameters
  only as a post-freeze diagnostic.

## Sampling and evaluation

Every arm pays the same 16M total including the original 8.84M for
readout, gates, pilot and refresh. Use default_rng with one uint64 from
SeedSequence([2026121404, family, stream]). Use stream 0 for product
planning. For channel j=1,2,3 (stable, −20%, +20%) use 10j for a fresh
graph-sector endpoint, 10j+1 through 10j+3 for the common prefix and
two excess draws of the product arms in word then sector order. Count
distinct new draws separately. Pair comparisons by pilot family. Only
product endpoint samples share bit strings across arms.

Report median absolute bias, conditional delta shot SE, calibration SE,
absolute endpoint and bank errors, bank hits and paired shot variance
ratios. Compare sector versus word in each basis and each challenger
versus graph-word. Advance a challenger for independent testing only
if all its estimates resolve, and in each channel it has at least 6/8
variance wins versus graph-word, median paired variance ratio at most
0.90, median absolute bias at most 1.6 mHa and at most 0.2 mHa above
control. Separately require six bank hits within 1.6 mHa in each channel.
Retain failures as misses with no replacement. Conditional gains apply
only with valid spin populations. Disclosure of leakage sensitivity is
required for any sector-based recommendation.
