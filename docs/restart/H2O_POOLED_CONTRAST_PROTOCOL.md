# Stretched water follow-up protocol, 13 December 2026

Frozen before new endpoint or pilot draws. Parent 4d489a5600935dca575d63b55b0e097ea44fcb0d.
Use the #212 ten-qubit, seven-direction, 16,811-word bank and 1,344 graph
settings. Use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, one numerical
thread. Each new stream uses NumPy default_rng with SeedSequence
[2026121309, phase (1..4), cell index starting at 0, replica starting at 0,
stream]. Use actual joint multinomial histograms in setting order. The
simulator and exact pencil are for sampling and scoring only. No seed
replacement or parameter search. All tests are exploratory except the
single fresh selection comparison in B. Report failures and keep them as
losses against available estimates. Preserve original files.

## A — conditional variance calibration, 32 retained families

Use both retained #212 pilot histograms. Freeze the recorded pooled direction,
shift and 500,032 regularized-arm endpoint counts to isolate covariance
fitting. Compare recorded stage-one-only ridge .10 with pooled ridge .10
and pooled sample-size-aware ridge. Fit the same constrained split using
sample covariance plus a diagonal ridge of
min(.35, max(.025, .25 p_g / (N_g - 1))) in score units, where p_g counts
active readable words, N_g counts both stages. This is diagonal shrinkage
in the planning objective only. The second stage is adaptive, so pooled
moments may be biased. Use one fresh independent endpoint per new plan
(streams 1, 2). Report medians of observed divided by unregularized
pilot-predicted variance, both for the identical residual score and the
#212 delta quotient diagnostic. Also score new plans against population
residual variance after freezing them. Record absolute errors in mHa.
The conditional comparison reuses pilots and counts and cannot validate
a new full allocation policy.

## B — independent half-pilot directions, 32 fresh families at 1M

Build two independent two-stage pilots (streams 1,2 and 3,4). Each spends
one eighth of the budget uniformly and another eighth on the #210 protected
direction allocation, using only its own first stage. Pool all four
histograms by counts for the incumbent. The two half-pilot Ritz directions
are challengers. Use 10% of budget on independent joint validation
(stream 5) of incumbent residual, denominator, both residual differences and
challenger denominators with assigned coefficients, protected allocation and
weights (.1,.1,1,.1,1,.1). Estimate paired differences of ratios, including
cross-covariance. Require denominators minus 1.96 SE above .05 and switch
only for an upper difference estimate (difference + 1.96 SE) below zero.
Choose the lowest such upper estimate. This is a screening heuristic.

Primary outcome is the change in exact selected-direction error relative to
the bank root versus keeping the incumbent. Require a two-sided exact paired
sign test p < .05 (ties dropped), more wins than losses and at least 25%
lower median error. Report switches, best-of-three hindsight opportunity
and misses. This phase evaluates selection only. Reserve the 40% endpoint
for the independent end-to-end trials in C and D.

## C — new end-to-end families, 8 per budget at 1M, 4M, 16M in order

Repeat B on fresh families. Compare the selected arm (40% fresh endpoint,
stream 6) with keeping the pooled incumbent and using the validation
allowance for measurement (50% fresh endpoint, stream 7). Use pooled
adaptive shrinkage from A regardless of the observed results. For a
tractable prospective policy, fit one full overlapping split at assigned
protected counts, then reallocate once using its fitted scores, without
refitting. Both arms use weights (1,.1), 25% range protection and two shots
minimum throughout. Report selection, endpoint and bank absolute errors,
bank hits within 1.6 mHa and variance calibration. No extrapolated hits.

## D — simulated device sensitivity, 8 families per channel at 4M

Repeat C with #212's reference and the repository product readout model.
Cycle alpha=(.010,.015,.020) and beta=(.025,.030,.035) by qubit.
Cell 0 uses assignment errors only. Cell 1 also uses independent Pauli
errors after native gates, p1=.001, pCZ=.003 and routing multiplier 2.
Spend 2% of each total budget on independent all-zero/all-one calibration
(equal halves, stream 0), applying the above fractions to the remainder.
Use fitted inverse-channel scores for all stages and include shared
calibration delta covariance in split fitting and contrasts. Score raw
and corrected final estimates on identical endpoint data, holding the
direction and plan fixed. Record the frozen plan's population quotient
with fitted and true calibration after selection to separate residual
gate bias from calibration error. No gate mitigation, model mismatch
correction or hardware claims. Small cells are descriptive.

For all fresh pilots use the #212 solver thresholds and normalize each
vector to unit sampled overlap in its own pencil. For endpoint estimates
require denominator minus 1.645 SE above .05. Use double precision with
PCG tolerance 1e-8 and 8000 iteration cap. Record plan and histogram hashes,
counts, diagnostics and stream identifiers for deterministic replay.
