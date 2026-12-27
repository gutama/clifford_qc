# Adaptive, noise-aware measurement design for quantum subspace energies

The manuscript and its analysis use the corrected simulation records at
[gutama/clifford_qc, fde2d05](https://github.com/gutama/clifford_qc/tree/fde2d057424309e8a20e97c13657529449357388).
The budget and coverage records are v3. The joint-fault record is v2.
The primary analysis uses existing simulations. Table 4a adds a paired replay
of the two correlated subspace targets. No quantum device is needed.

## Build the paper

Run from this directory with a standard TeX Live installation and pdfLaTeX.
The generated tables and vector figures are included.

    pdflatex -halt-on-error adaptive_measurement.tex
    pdflatex -halt-on-error adaptive_measurement.tex

## Reproduce the analysis

The repository reads the three JSON records from `../benchmarks/`. A standalone
companion bundle can instead place them in `records/` beside `analyze.py`.
The additional paired replay is in `drift_ablation.csv` beside the script.
The scripts were tested with CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0
and Matplotlib 3.10.8. No network service, API key or accelerator is required
once those dependencies are installed.

    python -m pip install -r requirements.txt
    python analyze.py
    python check_bounds.py

Run the two TeX commands again after analysis. The script verifies the three
SHA-256 digests, versions, family IDs, pre-drift counts, budget conservation
where counts are recorded, and consistency of the errors. It reconstructs
all tables and figures from family observations. The random seed for the
20,000 paired resamples per comparison is 2402712. Small differences from
intervals in upstream summary fields can occur because we redraw resamples.
All numerical results are retrospective. The checks in check_bounds.py use
1,000 synthetic matrix pairs, each at zero and at a random center, and exercise
both branches of the selection bound.
They do not provide validated pilot error radii.

CI runs the two scripts through `tests/test_adaptive_measurement_paper.py` in
the research environment. It runs `analyze.py --tables-only` in a temporary
output directory and checks the TeX rows and CSV values. Vector figures
require Matplotlib and are built by the full command above. PDF font subsets
may differ across systems.

## Endpoint drift ablation

From the repository root, use the following command to regenerate the paired
errors for Table 4a. It replaces `paper_adaptive_measurement/drift_ablation.csv`
after both cases finish. Preserve the committed CSV for the exact printed results.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m paper_adaptive_measurement.ablate_drift

This uses the original simulator and families 9920–9959 under common drift.
All three arms use the archived AJ calibration shot count and share the same
locally simulated calibration, probes and pilot within each family. AJ uses the
0.10 penalty. The fixed-count arm sets just the endpoint drift penalty to zero,
refits the weights and reuses AJ's counts and endpoint histogram. The refit arm
also reoptimizes counts and resamples with AJ's endpoint seed. The state-loss
penalty remains active. This test cannot isolate the effect of changing the
earlier calibration policy. The selection error is common to the three arms.

The CSV records signed root errors and first-order risk estimates for each arm.
The register digest identifies the actual histogram used in the replay.
Numerical and sampling differences can change individual draws even with the
same seed. The analysis reports the number of matching register hashes and
AJ errors (absolute tolerance 1e-7 in reporting units) against the original
archive. Table 4a compares within-replay errors only. Tables 4 and 5 use
the original records. The bootstrap samples whole paired families.

## Output guide

- results/risk.csv gives equal-budget approximate RMSE in mHa and MSE ratios.
- results/half.csv compares adaptive 8M with reference 16M by family.
- results/coverage.csv gives sampled 16M root RMSE, mean full interval widths
  in mHa and empirical hits. The arm labels current/1, current, new correspond
  to R, P, A. The full_prior interval adds the loss term.
- results/combined.csv gives sampled RMSE by arm, MSE ratios, decomposition,
  hits and discordance counts for the joint-fault experiment. The labels
  archived/joint, drift/none, drift/joint correspond to UJ, A0, AJ. Units
  are mHa for BeH2 and 0.001 t for Hubbard. Squared terms use squared units.
- The .tex files and PDFs in results/ are read by the manuscript.

For full simulator regeneration use the source tree at the commit above
and the commands in benchmarks/MULTI_BUDGET_VALIDATION.md,
benchmarks/DRIFT_INTERVAL_COVERAGE.md and benchmarks/CORRELATED_COMBINED.md.
Full device simulation uses the original repository, its bank assets and dependencies.
