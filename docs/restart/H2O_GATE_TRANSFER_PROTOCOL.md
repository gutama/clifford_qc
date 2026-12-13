# Stretched H₂O gate correction from pilot through endpoint

13 December 2026. Parent `5835191cae2bddcaa739b91c23a7c763f8cb90e2`.
Follow [the homogeneous frozen-direction screen](H2O_GATE_MITIGATION.md)
with a paired simulation on fresh families. Python 3.12.16, NumPy 2.5.5,
SciPy 1.18.1, one numerical thread. No hardware or package default change.

## Design

Use the same 10-qubit bank, compiled settings and assignment channel.
For each of 4M and 16M shots run eight independent families, numbered
0 through 7. Calibrate readout with 1% of budget per preparation and
gate decay with the same four 20k circuits as #214. Fit one homogeneous
decay per gate class using only site 0 and edge (0,1). No true rates
enter planning. Use ideal preparation. At acquisition, nominal local
and CZ Pauli probabilities are 0.001 and 0.003 with routing factor two.
Site 0 and edge (0,1) have nominal rates. Other sites q multiply by 1.3
for odd q and 0.7 for even q. Other edges (i,j), i < j, multiply by
1.3 for odd i+j and 0.7 otherwise. Test spatial transfer without drift
as primary. Separately multiply every gate error probability by 0.8 or
1.2 after the pilot and before routing, leaving readout fixed. Keep
the fitted calibration, directions and plans fixed across these three
endpoint channels. They share one pilot family.

Compare two policies. Both charge the same calibration and use #214's
gate-aware split and protected allocation for each selected direction.
Endpoint-only uses readout correction during selection. Full also applies
fitted inverse attenuation to pilot word means in both stages and to
stage-one score covariance and ranges for stage-two allocation.
Keep #213's two independent halves. Each half spends 0.1225 times the
budget uniformly and the same amount targeting the direction with
the usual rank fallback. Pool all pilot counts for the direction and
endpoint plan. Spend the balance (0.49 times budget less 80k) on one
fresh endpoint per policy per channel. Score that same histogram
with gate correction on and off, including the respective joint
calibration derivatives, the denominator guard and the population
diagnostic of #214. Off is a score ablation with gate-aware design
and identical calibration cost. It is not a separately optimized policy.

Pair the two policies within each setting by drawing the minimum count
once plus independent excess counts. Do this separately at each stage
and endpoint, never reusing calibration, pilot or endpoint draws across
stages. Charge the full marginal budget to each comparison and report
unique simulated draws separately. Use default_rng with seeds from
SeedSequence([2026121321, budget, family, stream]).generate_state(1, uint64).
Stream 0 calibrates assignment, 1–4 calibrate gates in #214 order.
For half h use 10+10h for uniform and the next three for shared and
policy-specific excess draws. For stationary, lower and higher endpoints
start at 30, 40 and 50 respectively, again shared then excess in policy order.
No replacement or tuning. Count unresolved outcomes as misses.

## Decisions

Assess selection against the exact seven-vector bank root after design
freeze. Advance full pilot correction only if all pairs resolve, full
wins at least 6/8 selection comparisons and reduces median selection
error by at least 10% **at each budget**, without raising median absolute
stationary bank error with gate scoring. Otherwise retain endpoint-only
as the incumbent. For each policy separately call endpoint correction
robust only if all corrected endpoints resolve, median absolute population
bias against its own direction stays within 1.6 mHa and the median paired
population delta shot variance ratio (on/off) is at most 1.25 in every
budget and channel. Report absolute endpoint error against the direction,
shot SE, signed population shifts, absolute bank error and unconditional
bank hits within 1.6 mHa for every cell. Use medians among resolved
estimates. Require at least 6/8 corrected bank hits in every 16M channel
for an accuracy follow-up on that policy. These are descriptive screens
on a fixed synthetic spatial pattern. Do not count stress channels or
paired re-scores as independent families.
