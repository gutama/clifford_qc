# Stretched H₂O spatial gate calibration and refresh

13 December 2026. Parent `a1c3c7b3c3532fc5a14d59c95eaa6e166a58d19b`.
Conditional simulation following [the transfer screen](H2O_GATE_TRANSFER.md).
Use Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and one numerical thread.
The eight 16M endpoint-only pilots and their earlier results are known.

## Matched designs

Replay the assignment fit (320k), two half-pilots (7.84M total) and
initial site 0 and edge 0–1 fit (80k). Verify the pilot hashes, directions,
shifts, endpoint counts and split weights against #215. Freeze them.
Vary only the gate score calibration and the endpoint shots it displaces.
Use #215's heterogeneous rates, ideal preparation and fixed asymmetric
assignment. Test stable rates and factors 0.8 and 1.2 applied after
planning to every native gate probability before routing. No new pilot
selection, oracle planning or parameter tuning.

| Arm | Scoring calibration | Total gate shots | Endpoint shots |
|---|---|---:|---:|
| Single early | Original site and edge | 80,000 | 7,760,000 |
| Single refresh | Remeasure that pair just before endpoint | 160,000 | 7,680,000 |
| Spatial early | Expand original fit to all sites and compiled edges before drift | 600,000 | 7,240,000 |
| Spatial refresh | Keep original design fit, measure all locations after drift | 680,000 | 7,160,000 |

Charge 40k serial shots per location. Use 128 H gates at each of ten
sites or 64 routed CZ gates on each of the five disjoint compiled
edges (0–1 through 8–9). Measure the lower-index qubit of each edge.
Prepare zero and one on the measured site, other sites zero, 20k shots
each. Divide the observed contrast by that site's fitted assignment
contrast and take the negative log per gate. Reject nonpositive contrasts.
The refresh replaces the early gate fit for scoring. It never needs a
full early map. Use per-reader exposure to each location, share its
estimate across all settings and propagate joint derivatives including
the shared assignment errors at each site. Apply the #214 denominator
guard and population diagnostic at fixed design. No clipping.

## Pairing and tests

Order locations by site then edge, ascending. Use default_rng with
SeedSequence([2026121322, family, stream]).generate_state(1, uint64).
Family indices 0–7 follow #215. Use stream 100*t+2*location+bit, t=0
for the early expansion (reuse #215's two original fits), t=1,2,3 for
stable, lower and higher refreshes. Share the relevant subset of the
map with single-site scoring. Within each endpoint channel, thin the
original allocation successively to each smaller budget, protecting
two shots per setting and applying largest remainders to the rest.
Draw the smallest counts first then independent increments to the
larger counts, streams 100*t+40 through 100*t+43. Charge each arm its
full 16M and report distinct new shots separately.

Advance spatial refresh for replication if all four arms resolve in
every family, its median absolute population bias against the exact
frozen direction is at most 1.6 mHa in each channel, it improves this
bias in at least 6/8 pairs versus single early in **each** channel,
and each median paired population delta shot variance ratio versus
single early is at most 1.25. Report all cells, selection error,
absolute endpoint and bank errors, shot and calibration SEs. Require
at least 6/8 bank hits within 1.6 mHa in each channel for accuracy.
Unresolved estimates count as misses. No replacements.

For transfer diagnostics omit each site's pair and connecting edge
in turn from the refreshed scoring map. Substitute average fitted log
decays of the remaining sites and edges by class. Report population
bias for each omission, with the same frozen plan. This is a scoring
ablation only. Also score with true location rates and fitted assignment,
then both true, after freezing. No claim of independent replication,
hardware performance or a package default change.
