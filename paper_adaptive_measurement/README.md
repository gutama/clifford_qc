# Adaptive, noise-aware measurement design for quantum subspace energies

The manuscript and its analysis use the corrected simulation records at
[gutama/clifford_qc, fde2d05](https://github.com/gutama/clifford_qc/tree/fde2d057424309e8a20e97c13657529449357388).
The budget and coverage records are v3. The joint-fault record is v2.
The study reanalyzes existing simulations. It does not require a quantum device.

## Build the paper

Run from this directory with a standard TeX Live installation and pdfLaTeX.
The generated tables and vector figures are included.

    pdflatex -halt-on-error adaptive_measurement.tex
    pdflatex -halt-on-error adaptive_measurement.tex

## Reproduce the analysis

The ZIP contains the three JSON files under records/. In a repository checkout
the same files are read from ../benchmarks/ when records/ is absent.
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
synthetic matrix pairs and exercise both branches of the selection bound.
They do not provide validated pilot error radii.

## Output guide

- results/risk.csv gives equal-budget approximate RMSE in mHa and MSE ratios.
- results/half.csv compares adaptive 8M with reference 16M by family.
- results/coverage.csv gives sampled 16M root RMSE, mean full interval widths
  in mHa and empirical hits. The arm labels current/1, current, new correspond
  to R, P, A. The additional full_prior column category adds the loss term.
- results/combined.csv gives sampled RMSE by arm, MSE ratios, decomposition,
  hits and discordance counts for the joint-fault experiment. The labels
  archived/joint, drift/none, drift/joint correspond to UJ, A0, AJ. Units
  are mHa for BeH2 and 0.001 t for Hubbard. Squared terms use squared units.
- The .tex files and PDFs in results/ are read by the manuscript.

For full simulator regeneration use the source tree at the commit above
and the commands in benchmarks/MULTI_BUDGET_VALIDATION.md,
benchmarks/DRIFT_INTERVAL_COVERAGE.md and benchmarks/CORRELATED_COMBINED.md.
The compact source package contains the output records and reanalysis code.
Full device simulation uses the original repository, its bank assets and dependencies.
