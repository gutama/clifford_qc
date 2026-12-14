# Explicit preparation leakage and endpoint allocation

Freeze this protocol then the producer before sampling. Follow the
[fixed-spin pilot study](SECTOR_PILOT.md) on the same native graph banks.
These are simulations of occupation errors within the qubit space.

## Design

* Use eight fresh gate patterns and calibration families per molecule.
  Use indices 32–39 (stretched H₂O), 40–47 (stretched H₄) and 48–55
  (LiH) in the endpoint variance random stream. Pair the same early
  calibration and three spatial refreshes within each family.
* Before **every** pilot and endpoint circuit, independently flip one
  designated HF occupation with probability 0, 0.001 or 0.01. Cycle sites
  0,1,2,3,6,7,8,9 on water and 0 through 7 on H₄ and LiH to balance
  gains and losses. Apply gate noise and asymmetric readout after this
  mixture. Calibration circuits are unchanged. No postselection, leakage
  rate, site label or exact reference energy enters acquisition or fitting.
* Compare pilots of 7.84M, 3.92M and 1.96M, with equal first and adaptive
  second stages in each of two halves. Each policy pays 16M shots including
  320k assignment, 80k early gate calibration and 40k per refreshed
  location. Move every saved shot to the endpoint. Retain count-weighted
  sector projection for the final direction. Compare ordinary sector and
  all-diagonal protection on the same direction with uniform starts,
  three covariance-aware refits and 95/5 ratio allocation.
* Couple each pilot stage across budgets by per-setting prefixes. Couple
  all six endpoint plans similarly after they freeze. Use independent
  streams for the three preparation levels, four pilot stages and three
  endpoints (stable, −20%, +20% measurement gate rates). Retain the
  original seed scheme for calibrations. No replacement of failed families.

## Criteria

* Compare each frozen effective quotient to the original unsplit quotient
  on the **same mixed preparation**, mixing both operators before division.
  Also report the physical shift from ideal HF. Require maximum protected
  mismatch below 1e-5 mHa over every tested condition and independent
  true-channel recovery of each effective quotient within 1e-8 Ha.
  Check both sector matrices and protected Z coefficients within 1e-8.
  For practical protection also require median paired shot variance
  ratio to ordinary at most 1.5 at each budget, level and channel.
* At each molecule and preparation level compare protected budgets to
  protected 7.84M. Report conditional population shot SE, measured shared
  calibration SE, exact ideal selection error, fitted population bias and
  finite-shot errors. For the budget decision use the sum of conditional
  population delta variance and squared population error against the
  original ideal bank root. Average this loss across gate channels within
  family before comparing budgets. It includes realized calibration bias.
  Do not add calibration variance a second time.
* Call a smaller pilot supported for a molecule if its mean loss decreases
  with at least 6/8 strict family wins at each of the three levels.
  Among passing splits prefer the lowest equally weighted mean loss.
  Otherwise retain the baseline. Keep the independent accuracy criterion
  of at least 6/8 estimates within 1.6 mHa of the ideal bank in every
  channel. Separately score hits against the original mixed-direction
  quotient. Unresolved estimates count as misses and fail affected tests.
  Keep package defaults unchanged. No hardware or arbitrary coherence claim.
