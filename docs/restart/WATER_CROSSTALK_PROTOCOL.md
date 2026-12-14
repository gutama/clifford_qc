# Prospective test of correlated readout and spectator errors

Freeze before sampling. Use 32 new stretched-water families 240–271 in
the [confirmed water design](WATER_PLANNER.md). Keep the shared loss
case throughout. HF loses one electron with total probability 0.001.
Assignment and gate calibrations have the same loss rate of 0.001/6
per intended one. Loss is categorical and zero preparation is trusted.
Keep the spatial rate pattern and stable, −20% and +20% gate channels.

## Crossed perturbations

Run control, readout only, gate only and both for every family. These
stress levels are experimental choices, with no hardware-rate claim.

* Readout pairs are (0,1), (2,3), (4,5), (6,7), (8,9). Conditional on
  each true bit pair, start from the independent asymmetric flip law.
  Move 0.002 probability from each single-flip event into the two other
  events, adding 0.002 each to no flips and both flips. Each marginal
  stays fixed. Pairs are independent given the register. Apply the law
  to assignment calibration, pilot and endpoint measurements.
* In addition to the existing gate channel, after each routed CZ on
  (2k,2k+1) flip spectator (2k+2) modulo 10 with probability 0.001
  times the gate drift multiplier. Events are independent. Propagate
  through the remaining Clifford circuit before readout. Include this
  fault in the pilot and endpoints. The isolated gate probes observe
  one active site. A spectator never feeds back into these probes, and
  readout marginals are fixed, so their measured law is unchanged.

Use common family seeds, with separate streams for assignment, early
gate probes, the pilot, spatial refresh and endpoint. Freeze both
ordinary planners from the earlier study. Both infer product readout
and local depolarizing gate error only. Neither learns the new channel
parameters. Each method and channel costs 16M shots, comprising 320k
assignment, 80k early probes, 3.92M pilot, 600k refresh and 11.08M
independent endpoint shots. Use the same measured direction, three
refits per method and matched endpoint prefixes within each case.
No reallocation, tuning, replacement or exclusions after sampling.

## Decisions

Apply the prior criteria separately to every cell. Compare model to
empirical planning. Conditional loss is the population delta-method
shot variance plus squared population ratio error against the ideal
seven-vector bank root. Average the three channels within each family.
Require median paired shot variance ratio at most 0.90 in every channel,
at least 24/32 strict family loss wins, lower mean loss and a paired 95%
percentile interval with upper endpoint below 1 for the ratio of means.
Reuse 20,000 family draws with seed 22132 across cases. Separately
require at least 24/32 measured model estimates within 1.6 mHa of the
bank root in every channel. Claim robustness across the tested errors
only if all four cells pass both rules. Unresolved estimates count as
misses and block confirmation. Report hits, RMS, signed bias, variance
and squared offset separately. For diagnosis score the same direction,
weights and calibration with the two added endpoint errors disabled.
This counterfactual never enters fitting or the primary decisions.
