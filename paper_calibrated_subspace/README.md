# Calibrated finite-shot energy estimation in molecular subspaces

**Ginanjar Utama and Hermawan Kresno Dipojono**

Department of Engineering Physics, Institut Teknologi Bandung, Bandung, Indonesia

This methods draft uses the [preregistered mixed-input study](../docs/restart/MIXED_CHANNEL_PROTOCOL.md)
and its [four-bank results](../docs/restart/MIXED_CHANNEL.md). The prior
screens provide design context. The claim is limited to the four bank
roots under a simulation with archived IBM readout marginals. The study
includes neither live execution nor measured multiqubit crosstalk. Only the two split
conformal intervals need known-root training families.

From the repository root with NumPy, SciPy, Matplotlib and TeX Live installed,
check the records and rebuild the generated tables, four figures and paper.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/check_mixed_channel.py
python paper_calibrated_subspace/check_diagnostics.py
cd paper_calibrated_subspace
python make_assets.py
python new_assets.py
pdflatex -halt-on-error manuscript.tex
pdflatex -halt-on-error manuscript.tex
```

The prebuilt PDF is a review copy.
See [reproduction instructions](../REPRODUCING.md#mixed-input-calibration-and-cost-curves)
for the full producer and calibration replay.

## Fixed-graph calibration covariance

The retrospective comparison holds the fitted graph, direction, weights
and counts fixed. It differentiates all block inverses and the gate
attenuations through the **same** assignment register before taking the
stratified multinomial variance. Independent refresh branches add
binomial variance. For the mask arm it differentiates the Walsh
attenuations instead. This comparison uses the existing shots only.
It requires no reference energy to construct an interval. The exact
root is used to check replay and score coverage. Only the two split
conformal variants use the same 39 labeled families to set their radii.

[intervals.csv](intervals.csv) includes all four methods at all seven
budgets. The hit columns count covered roots out of 40. Widths are
mean full widths in mHa. The bounds are exact 95% binomial intervals
for covariance coverage. The last three fields are square roots of
mean component variances in mHa. [heldout_covariance.json.gz](heldout_covariance.json.gz)
retains the family components in budget order and hashes the four
parent archives.

Run from the repository root. The lightweight check recomputes every
aggregate, compares shot variances with the original records and tests
the ratio derivatives of all four methods by central differences on a
small dense problem with unequal calibration stratum sizes.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python paper_calibrated_subspace/check_covariance.py
```

For an independent full replay use the [original numerical environment](../REPRODUCING.md#mixed-input-calibration-and-cost-curves)
and allow about 5 GiB for the temporary arrays. Use a fresh directory.
The replay verifies the mixed register, probes, pilot digests, allocation,
fitted coefficients, learned graph and both endpoint histogram hashes.
The analysis also checks every observed quotient, denominator and shot SE.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python paper_calibrated_subspace/replay.py "$work/cache"
python paper_calibrated_subspace/covariance.py "$work/cache" "$work/components"
python paper_calibrated_subspace/check_covariance.py --assemble "$work/components"
python paper_calibrated_subspace/check_covariance.py
```

Both computational passes accept disjoint `--part 0 --parts 8` through
`--part 7 --parts 8` after initializing the shared water cache. Complete
the first pass before the second. The assembly command regenerates the
two tracked analysis records. The manuscript labels this comparison as
post hoc because the original preregistration specified only the shot
and split conformal intervals.

## Selection, calibration and allocation

[Manuscript with S1–S3](manuscript.pdf) · [Study supplement](supplement.tex) · [Two-target coverage](targets.csv) · [Fresh-family validation](validation.csv)

Everything below is exploratory. The registered simulation and the four original family archives are unchanged. The primary coverage target is the frozen bank root. Conditional on the chosen vector, the corresponding noiseless quotient is a second, simulation-only target. Fresh endpoint shots remove direct reuse of pilot outcomes. The two stages still share the assignment fit.

| Record | Interpretation |
|---|---|
| [targets.csv](targets.csv) | Learned blocks on 343–382. Root and selected-energy coverage, signed error decomposition, denominator diagnostics, bootstrap RMSE and exact hit bounds, absolute and scaled split conformal widths and hits at all seven budgets. |
| [diagnostics.json.gz](diagnostics.json.gz) | Component variances in squared mHa for 304–382 in ascending budget order. Test rows also include relative denominator SE and linearized estimates of ratio curvature in mHa. |
| [validation.json.gz](validation.json.gz) | Paired policies on 500–539, with shot counts in pilot, endpoint, assignment and refresh order. Add 80,000 early probes. Each policy spends 16M per family. |
| [array.json.gz](array.json.gz) | Water 343–382 with new calibration and endpoints. Hidden conditions, initial pilot stream and probe outcomes match the original. Assignment inputs change from 1,024 to 32. Direction, weights and allocation are recomputed. |
| [oracle.csv](oracle.csv) | 72 BeH₂ interventions per family. Gate and assignment corrections vary independently. The stored fitted gate factors retain the original calibration register. The population assignment inverse includes loss in calibration, the physical inverse excludes it. |
| [stress.csv](stress.csv) | Controlled BeH₂ endpoint stresses, with the original pilot and plan. Graph and condition diagnostics refer to the learner even on comparator rows. Register budget changes are isolated, with no reallocation. |
| [robust.csv](robust.csv) | BeH₂ shared and method-specific covariance plans, with and without a penalty on lost-electron diagonal error. All rows use the same pilot and refresh within a family. The dense solve is for this small bank only. |

In the CSV summaries, errors and full widths are in mHa, squared errors and variances are in squared mHa. Coverage counts are out of 40. The width change is normalized minus absolute. The MSE change is alternative minus original. Percentile intervals resample entire paired families 10,000 times. Interval-width bounds hold the 39 training families fixed. The conformal target is marginal over calibration and a future exchangeable trial. The scale floor is 0.01 mHa on both sides of the split.

### Reproduction

The fast structural check runs inside the mixed-channel gate. It compares the two coverage tables, checks the new aggregate CSVs against the family data, cross-checks the original covariance archive, enumerates failed mask flips, checks the scale floor, tests the array and simulates the exported logical circuits. It does not rerun the expensive producer.

For full regeneration start at the repository root in the numerical environment above. Use the published diagnostics archive to fit the allocation, or rebuild it from the first two replay commands and the diagnostic pass as shown. Allow approximately 10 GiB of scratch space. The original pilot, histogram and solver digests require matching floating-point and BLAS behavior. A failed digest is not evidence of scientific disagreement. Do not overwrite original archives on another numerical stack.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
p=paper_calibrated_subspace
python "$p/replay.py" "$work/cache"
python "$p/replay.py" "$work/cache" --training
python "$p/diagnostics.py" "$work/cache" "$work/diag"
python "$p/allocation.py" "$work/cache" "$work/alloc" --training-dir "$work/diag"
python "$p/water_array.py" "$work/cache" "$work/oa"
python "$p/oracle.py" "$work/cache" "$p/oracle.csv"
python "$p/stress.py" "$work/cache" "$p/stress.csv"
python "$p/robust.py" "$work/cache" "$p/robust.csv"
python "$p/results.py" --assemble "$work"
python "$p/hardware.py" --write
python "$p/check_diagnostics.py"
```

The outer optimization uses labeled selection errors on 304–342. The 624M simulated training shots per bank at 16M are reused from the conformal study. They are separate from the 16M evaluation budget. In particular the empirical pilot law and coefficient estimates are not free on a new bank. The four fresh validation cohorts evaluate two 16M policies each. The water array simulation regenerates the common pilot with the new assignment fit and samples fresh endpoints. All simulated settings and seed schedules are in the scripts.

### Hardware transfer remains untested

[beh2_settings.json](beh2_settings.json) contains 32 eight-qubit logical settings, including HF preparation, the ordered Clifford operations and sign/parity readers for 295 distinct Pauli words. Read qubit zero as the most significant output bit. Each reader scores its sign times minus one raised to the parity of the masked outcome. The settings are checked against the ideal probability of every output, including the unrotated setting.

A first device test can repeat the original 16M policy across separate calibration epochs on a fixed eight-site mapping. Record physical mapping, transpiled gates, mask implementation, timestamps, job IDs, calibration counts and raw outcomes. Charge additional probe circuits explicitly. Fit the assignment register and estimate native gate attenuation anew in each epoch. Flag any routed interactions absent from the simulated exposure model. Retain denominators and failures. Report paired errors against both targets and treat the epoch as the independent unit. The export is a logical circuit specification. It contains no device execution evidence.
