# Calibrated finite-shot energy estimation in molecular subspaces

This unsigned methods draft uses the [preregistered mixed-input study](../docs/restart/MIXED_CHANNEL_PROTOCOL.md)
and its [four-bank results](../docs/restart/MIXED_CHANNEL.md). The prior
screens provide design context. The claim is limited to the four bank
roots under a simulation with archived IBM readout marginals. The study
includes neither live execution nor measured multiqubit crosstalk. The
calibrated intervals need known-root training families.

From the repository root with NumPy, SciPy, Matplotlib and TeX Live installed,
check the records and rebuild the three tables, figure and paper.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/check_mixed_channel.py
cd paper_calibrated_subspace
python make_assets.py
pdflatex -halt-on-error manuscript.tex
pdflatex -halt-on-error manuscript.tex
```

The prebuilt PDF is a review copy. Authorship and venue remain open.
See [reproduction instructions](../REPRODUCING.md#mixed-input-calibration-and-cost-curves)
for the full producer and calibration replay.
