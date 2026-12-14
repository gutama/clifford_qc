# Ordinary estimator, calibration and precision protocol

Register the sequence before fresh outcomes. Freeze the confirmation
producer first and a follow-up producer before stages 2–4. Use separate
fresh families from the [diagonal budget](DIAGONAL_BUDGET.md) study.
All tests use the same three seven-vector banks, intended-sector projected
pilot, 16M physical budget per method per gate channel and independent
endpoint shots. Keep the package defaults fixed.

## 1. Confirm the split

Use 32 fresh families per molecule (water 56–87, H₄ 88–119, LiH 120–151)
with the #220 random stream convention. Cycle the same eight balanced
sites four times. At both zero and 0.1% single-toggle leakage compare the
ordinary endpoint at 7.84M and 3.92M pilot shots. Repeat the two halves
with uniform and adaptive stages, count-weighted projection, three
covariance refits, matched setting prefixes, early calibration and spatial
refresh at stable, −20% and +20% measurement gate rates. Charge 320k
readout, 80k early and 60k per qubit for spatial calibration.

Primary loss is conditional population shot variance plus squared fitted
population error against the ideal bank, averaged over the three channels
within each family. Do not count calibration bias twice. Confirm the
smaller pilot separately per molecule if both levels have lower mean
loss, at least 24/32 strict paired wins and a paired family bootstrap
95% upper percentile bound on the mean loss ratio below 1 (20,000
resamples, seed 22031). Report actual 1.6 mHa hits separately, with a
target of 24/32 per channel. Use 3.92M for confirmed systems and 7.84M
elsewhere for subsequent stages. No tuning on the confirmation families.

## 2. Ablate the diagonal guard

Use eight further families per system (152–175, in the same system
order). At 0.1% and 1% single toggles compare ordinary and all-diagonal
endpoints on the same direction. Compare each without a census and with
a 320k-shot ideal computational census charged to the endpoint. Share
setting prefixes and proportionally reduce final allocation for the
census. Subtract the estimated probabilities times each fitted operator's
single-toggle values from both measured residual and denominator, then
divide. No true site or rate may enter the correction. Report paired
finite-shot squared bank errors, calibration and shot variance, and hits.
Retain the guard as a candidate for corrected use only if it lowers mean
squared error with at least 6/8 family wins at each level.

## 3. Test identifiability

Use eight fresh families per molecule (176–199). Use loss-only errors on
occupied sites, with total HF probability 0.1% or 1%, shared with the
all-ones assignment calibration and excited inputs of gate probes. Each
intended one has the same failure probability. Draw at most one failure
per register. Zero preparation is trusted. Include asymmetric readout in
the census. Compare ordinary endpoints with conventional calibration
alone, conventional calibration plus a noisy census, and a separate
identification protocol with repeated non-destructive readout. Use
320k assignment and at most 320k additional readout events for each
corrected design, deducted from endpoint counts. Charge each repeated
read. Fit readout separately from preparation using the repeated-read
moments under conditionally independent errors and no transitions. Allow
loss on any occupied site, with no known rate supplied to inference.
Include a violation diagnostic with relaxation between repeated reads.
Report inferred total loss, finite bank error and hit rates. Require
6/8 family wins and lower mean squared error against both conventional
methods at each level to claim a robust improvement.

## 4. Improve precision on water

Use eight new water families (200–207) at zero and 0.1% leakage as in
stage 1. Compare ordinary pilot-only planning with regularized covariance
estimated from a forward noise model of the intended determinant, using
only early fitted readout and gate parameters. Also test a blend with the
empirical setting distributions. Freeze three refits before the spatial
refresh. The model can only affect planning. Use the same measured
direction and endpoint budget, with no model substitution in the final
ratio. Require a median paired population shot variance ratio at most
0.90 in every gate channel, at least six family wins in channel-averaged
loss and lower mean loss at both levels. Report calibration SE and bank
hits alongside shot SE.

All follow-up comparisons average over the same three gate channels
within family. Score unresolved outcomes as misses and fail affected
comparisons. No family replacement. Eight-family follow-ups are screens.
All simulations address occupation errors, with no hardware claim.
