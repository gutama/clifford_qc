# Stretched H₂O endpoint allocation and coefficient refits

The [spatial refresh study](H2O_SPATIAL_REFRESH.md) at `2c467efe` left
about 2.88 mHa conditional shot SE. An exploratory replay of its first
known stable family suggested limited gains from counts alone and larger
gains from alternating count and weight updates. That exploration used a
refreshed map for refits. Here, freeze **all** plans before refresh, using
only the original early gate fit. Do not reuse the exploratory pilot or
choose the number of steps on the evaluation families.

## Matched comparison

Use Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1 with one numerical
thread per family. Use the same 10-qubit bank, 1,344 settings, ideal
preparation, asymmetric readout and independent native Pauli channels
as in the [transfer protocol](H2O_GATE_TRANSFER_PROTOCOL.md). Use eight
fresh families 0–7. For each, independently multiply each location's
nominal rate by either 0.7 or 1.3 with equal probability, keeping site 0
and edge 0–1 nominal. Apply common post-pilot multipliers 1, 0.8 and 1.2
before routing. The three channels share one pilot and spatial pattern.

Each arm and channel pays exactly 16M shots. Pay 320k for readout,
80k for the early two-location calibration, 7.84M for two half-pilots
with the readout-only selection policy, 600k for the full pre-endpoint
refresh and 7.16M for an independent endpoint. Share the selected
direction and shift. Use the same spatially corrected ratios, joint
calibration derivatives and denominator guard in all arms. Use only
the measured pilot histogram and early fit to design the endpoints.

1. **Control.** Reproduce the spatial refresh plan from #216, including
   protected allocation at 7.76M and successive thinning to 7.16M.
2. **Counts.** Keep the control weights. On the pooled pilot, evaluate
   their early-corrected residual and denominator scores. For aggregate
   means (r,d) including constants, use gradient (1/d, −r/d²). Compute
   the sample standard deviation of this linear contrast within each
   setting, including covariance. Protect two shots per setting. Split
   the remaining shots 95% proportional to these standard deviations
   and 5% proportional to the previous counts (floor the 5% tranche).
   Use stable largest remainders in both tranches.
3. **Refit (primary).** Start with Counts. Three times, refit both
   coefficient columns at the new counts using the same pilot moments,
   shared calibration derivatives and adaptive ridge as the control,
   then update the counts as above. No selection among iterates.

Use default_rng with one uint64 from SeedSequence([2026121401, i, k]).
Stream 0 draws 15 multipliers in site then edge order, overriding the
two nominal entries. Streams 1–5 calibrate readout then gates in #215
order. For each half use 10/11 then 20/21 for uniform and targeted
draws. For channel j=1,2,3 use 100j+2l+b for refresh location l and
prepared bit b, then 100j+40 through 42 for endpoint increments.
For each setting sort the three counts and draw independent increments
to each order statistic. Give each arm its matching prefix. No endpoint
observations, exact energies or true rates enter the plans.

## Decisions

Compare refit with control on the population delta-method **shot**
variance of the frozen energy quotient conditional on calibration. Use
the median of paired ratios. Advance to replication only if all 72
estimates resolve and in **each** channel the median ratio is at most
0.90, at least six of eight paired variances fall, and median absolute
population bias against the selected direction is at most 1.6 mHa and
no more than 0.20 mHa above control. Separately require at least six
of eight refit estimates within 1.6 mHa of the exact bank root in every
channel for bank accuracy. Treat unresolved estimates as misses, retain
any failures and do not replace families. Counts is an attribution arm.

Report every cell's conditional shot SE, variance ratio and wins, shared
calibration SE, absolute bias, observed absolute endpoint and bank errors,
bank hits, selection error and distinct simulated shots. Use medians
over families for continuous summaries. Also report the fixed-weight
continuous Neyman lower bound using true per-setting delta variances
after freezing. It ignores integer minima and is diagnostic only. This
is a simulator screen with eight independent families. No hardware
claims follow. Leave package defaults unchanged.
