# Fresh fixed-spin pilot and adjacent-sector screen

Freeze the protocol and implementation on successive commits before drawing
outcomes. This simulation screens methods. Keep package defaults unchanged.

* Use the current block-2 graph compiler on stretched water and stretched H4
  from the finite-shot packet banks. For the Phase 19 LiH JW Hamiltonian use
  HF plus the six other determinants in the same spin-count sector with largest
  absolute direct HF coupling, ties by increasing big-endian index. Report
  the exact bank-to-sector-ground gap separately. Use native qubit widths.
* Use eight fresh families per molecule. Use the endpoint variance seed function
  with family indices 8–15 (water), 16–23 (H4), 24–31 (LiH), in that order.
  Reuse the two-stage pilot design per half, spatial patterns, calibration
  model and prefix coupling of the endpoint variance study. Each policy pays
  16M shots including 320k assignment, 80k early gate calibration, 7.84M pilot,
  and 40k per site and disjoint CZ edge for a fresh spatial fit. Give the
  balance to the independent endpoint. Simulate stable and ±20% gate drift
  after the pilot, sharing each pilot across channels.
* Compare assigned pilot readers with count-weighted pooling of all compatible
  readers and its weighted least squares projection onto the fixed-spin moment
  space. Use assignment correction throughout pilot selection. Use the same
  rank rule and pencil solver. Score frozen directions against the exact
  seven-vector bank root. The projected pilot passes per molecule if it
  lowers median selection error, wins at least six pairs against assigned
  and lowers median error against pooling alone.
* Run three endpoints per channel. Compare assigned and projected pilots under
  ordinary sector conservation. For the identical projected direction add
  all four adjacent spin sectors to the endpoint constraints, conserving
  both operators separately within each block. Use three regularized refits
  and 95/5 ratio allocation starting from uniform endpoint counts throughout.
  Require independent matrix checks and true-channel recovery within 1e-8.
* Test ideal operator discrepancies at 0.1%, 0.5% and 1% mixtures with every
  single occupation toggle of HF. Mix residuals and denominators before
  division. The adjacent guard passes per molecule if the maximum discrepancy
  stays below 1e-5 mHa and the median paired conditional population variance
  ratio to projected/ordinary is at most 1.5 in every channel.
* Report conditional population shot SE, calibration SE, population bias and
  finite-shot bank hits. A policy passes bank accuracy per molecule at six
  of eight absolute errors at most 1.6 mHa in every channel. Count unresolved
  outcomes as misses and fail the affected comparisons. No seed replacement.
  No joint promotion claim from this small screen.
