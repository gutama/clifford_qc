# Calibrated finite-shot energy estimation in molecular subspaces

**Ginanjar Utama and Hermawan Kresno Dipojono**

Department of Engineering Physics, Institut Teknologi Bandung, Bandung, Indonesia

This methods draft uses the [preregistered mixed-input study](../docs/restart/MIXED_CHANNEL_PROTOCOL.md)
and its [four-bank results](../docs/restart/MIXED_CHANNEL.md). The prior
screens provide design context. The claim is limited to the four bank
roots under a simulation with archived IBM readout marginals. The study
includes neither live execution nor measured multiqubit crosstalk. Only the split
conformal intervals need known-root training families.

From the repository root with NumPy, SciPy, Matplotlib and TeX Live installed,
check the records and rebuild the three tables, two figures and paper.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/check_mixed_channel.py
PYTHONPATH=. python paper_calibrated_subspace/check_covariance.py
cd paper_calibrated_subspace
python make_assets.py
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
root is used to check replay and score coverage. Only the split
conformal arm uses 39 additional labeled families to set its radius.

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
