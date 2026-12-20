# SCCG Study Summary (RP-01 through RP-09)

Reproducible execution summary for **Beyond Complete Pauli Readers: Leakage-Robust Column Generation for Calibrated Quantum Measurements** on branch `research/sccg-full-study` (branched from `main` at `af59a9e`).

## Frozen Confirmatory Declaration & Untouched Results (RP-08)

- Declaration file: `benchmarks/sccg_confirmatory_declaration.json`
- Committed prior to running any confirmatory family (`3000-3079`): commit `f6b44c6`, SHA-256 `09d3bac5ae3c4122e9c914b9be8afe632f538739cf856342392d2c0aba603f99`
- Primary cohort (`beh2`, Guadalupe, 16M, $N=80$, families `3000-3079`):
  - `E_both_full`: bank-root RMSE `0.2084 mHa`, width `0.831 mHa`, root coverage `79/80` (`98.8%`), `cal2 = 0.0371 mHa^2`, 2-loss stress `0.3304 mHa`
  - `G_sccg_frozen` (`+118.9` pure-$Z$ readers, split pilot 1.96M/1.96M, hard 2-loss, `1.97 s/fam`, `79.1%` prune): bank-root RMSE `0.0498 mHa` (**17.5x lower MSE**), endpoint RMSE `0.0481 mHa`, width `0.165 mHa` (**5.04x narrower**), root coverage `73/80` (`91.2%`, 95% CI `[82.8%, 96.4%]`), selected coverage `76/80` (`95.0%`), `0` denominator failures, `cal2 = 0.0009 mHa^2` (**41.2x lower**), 2-loss stress `0.0464 mHa` (**7.1x lower**).
  - Paired $\Delta\mathrm{MSE} = -0.04096\,\mathrm{mHa}^2$; one-sided 97.5% UCLs (BCa / studentized-$t$ / paired-$t$ / percentile) $= (-0.02981 / -0.02923 / -0.02748 / -0.02877) < -0.015\,\mathrm{mHa}^2$ ($p = 1.26 \times 10^{-4}$). **All 6 primary gates passed.**
- Holm-Bonferroni adjusted secondary claims ($\alpha = 0.025$ one-sided):
  - `S1_beh2_guadalupe_two_loss`: $p_{\mathrm{Holm}} = 2.11 \times 10^{-14}$ (significant)
  - `S2_beh2_boston_16M` ($N=80$, margin `-0.005 mHa^2`): RMSE `0.1258 -> 0.0276 mHa` (**20.8x lower MSE**), identical `72/80` (`90.0%`) coverage at `4.49x` narrower width, $p_{\mathrm{Holm}} = 5.06 \times 10^{-4}$ (significant)
  - `S2_beh2_boston_16M__two_loss`: 2-loss RMSE `0.3061 -> 0.0297 mHa`, $p_{\mathrm{Holm}} = 2.18 \times 10^{-16}$ (significant)
  - `S3_lih_guadalupe_16M` ($N=40$, margin `-0.010 mHa^2`): RMSE `0.2431 -> 0.1821 mHa` (**1.78x lower MSE**), width `0.851 -> 0.531 mHa`, identical `36/40` (`90.0%`) coverage, paired $\Delta\mathrm{MSE} = -0.02596\,\mathrm{mHa}^2$ (all 97.5% UCLs $< 0$, $p_0 = 0.0109$), **does not clear the `-0.010 mHa^2` practical margin at $N=40$** ($p_{\mathrm{Holm}} = 0.0749$).

## Artifacts & Reproduction Commands

- Core modules: `benchmarks/sccg_core.py`, `benchmarks/sccg_pricing.py`, `benchmarks/sccg_greedy.py`
- Stage runners & receipts:
  - RP-01/RP-02: `python -m benchmarks.sccg_rp01_rp02` -> `benchmarks/sccg_rp01_rp02.json`
  - RP-03/RP-04: `python -m benchmarks.sccg_rp03_rp04` -> `benchmarks/sccg_rp03_rp04.json`
  - Kingston offline diagnostic: `python -m benchmarks.sccg_kingston` -> `benchmarks/sccg_kingston.json`
  - RP-06 development: `python -m benchmarks.sccg_rp06_dev --cohort <beh2_guadalupe|beh2_boston|lih_guadalupe>` -> `benchmarks/sccg_rp06_*.json`
  - RP-07 & RP-09: `python -m benchmarks.sccg_rp07_rp09 --part <rp07|lih_guad|lih_bost|h4_guad|correlated|water>` -> `benchmarks/sccg_rp07.json`, `benchmarks/sccg_rp09_*.json`
  - RP-08 confirmatory: `python -m benchmarks.sccg_rp08_confirmatory --stage <primary|S2_beh2_boston_16M|S3_lih_guadalupe_16M|finalize>` -> `benchmarks/sccg_rp08_confirmatory.json`
  - Figures: `python -m benchmarks.sccg_make_figures --out-dir <dir>`
- Verification tests: `tests/test_sccg_offlist_readers.py`, `tests/test_sccg_pricing.py`, `tests/test_sccg_study.py`
