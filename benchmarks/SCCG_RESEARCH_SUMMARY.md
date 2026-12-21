# SCCG Study Summary (RP-01 through RP-09)

Reproducible execution summary for **Beyond Complete Pauli Readers: Leakage-Robust Column Generation for Calibrated Quantum Measurements** on branch `research/sccg-full-study` (branched from `main` at `af59a9e`).

## Frozen Confirmatory Declaration & Untouched Results (RP-08)

- Declaration file: `benchmarks/sccg_confirmatory_declaration.json`
- Committed prior to running any confirmatory family (`3000-3079`): commit `f6b44c6`, SHA-256 `09d3bac5ae3c4122e9c914b9be8afe632f538739cf856342392d2c0aba603f99`
- **Split-pilot scope:** The 50/50 split (`1.96M` fit / `1.96M` validation) applies to covariance fitting (half-1) and validation variance scoring (half-2). The subspace direction, target, and endpoint shot allocation use the combined pilot (matching the Arm E comparator), so half-2 is held out from covariance fitting and reader selection rather than from direction/allocation construction.
- Primary cohort (`beh2`, Guadalupe, 16M, $N=80$, families `3000-3079`, frozen receipt `benchmarks/sccg_rp08_confirmatory.json`):
  - `E_both_full`: bank-root RMSE `0.2084 mHa`, width `0.831 mHa`, root coverage `79/80` (`98.8%`), `cal2 = 0.037065 mHa^2`, 2-loss stress `0.3304 mHa`
  - `G_sccg_frozen` (`118.875` post-seed + `1.0` required hard-2-loss seed = `119.875` total added pure-$Z$ readers in the archived run, split pilot 1.96M/1.96M, hard 2-loss, `1.97 s/fam`, `79.1%` prune): bank-root RMSE `0.0498 mHa` (**17.54x lower MSE**), endpoint RMSE `0.0481 mHa`, width `0.165 mHa` (**5.04x narrower**), root coverage `73/80` (`91.2%`, 95% CI `[82.8%, 96.4%]`), selected coverage `76/80` (`95.0%`), `0` denominator failures, `cal2 = 0.000931 mHa^2` (**39.81x lower**, computed before rounding: `0.0370649411 / 0.0009311567`), 2-loss stress `0.0464 mHa` (**7.12x lower**).
  - Paired $\Delta\mathrm{MSE} = -0.04096\,\mathrm{mHa}^2$; one-sided 97.5% UCLs (BCa / studentized-$t$ / paired-$t$ / percentile) $= (-0.02981 / -0.02923 / -0.02748 / -0.02877) < -0.015\,\mathrm{mHa}^2$ ($p = 1.26 \times 10^{-4}$). **All 6 primary gates passed.**
- Holm-Bonferroni adjusted secondary claims ($\alpha = 0.025$ one-sided):
  - `S1_beh2_guadalupe_two_loss`: $p_{\mathrm{Holm}} = 2.11 \times 10^{-14}$ (significant)
  - `S2_beh2_boston_16M` ($N=80$, margin `-0.005 mHa^2`): RMSE `0.1258 -> 0.0276 mHa` (**20.80x lower MSE**), identical `72/80` (`90.0%`) coverage at **4.48x** narrower width (`0.4217 -> 0.0942 mHa`), $p_{\mathrm{Holm}} = 5.06 \times 10^{-4}$ (significant)
  - `S2_beh2_boston_16M__two_loss`: 2-loss RMSE `0.3061 -> 0.0297 mHa` (**10.31x lower**), $p_{\mathrm{Holm}} = 2.18 \times 10^{-16}$ (significant)
  - `S3_lih_guadalupe_16M` ($N=40$, margin `-0.010 mHa^2`): RMSE `0.2431 -> 0.1821 mHa` (**1.78x lower MSE**), width `0.851 -> 0.531 mHa` (**1.60x narrower**), identical `36/40` (`90.0%`) coverage, paired $\Delta\mathrm{MSE} = -0.02596\,\mathrm{mHa}^2$ (all 97.5% UCLs $< 0$, $p_0 = 0.0109$), **does not clear the `-0.010 mHa^2` practical margin at $N=40$** ($p_{\mathrm{Holm}} = 0.0749$).

## Post-Hoc Measurement-Only Sensitivity Analysis (`plan_omega = 0`)

The archived frozen run (`benchmarks/sccg_rp08_confirmatory.json`, kept intact) passed `exact_v - shift` into `run_sccg_path` and counted `max_added = 120` post-seed (allowing up to 121 total added readers). After separating measurement-only planning (`plan_omega_mode="zero"` default or `"pilot"`) strictly from evaluation truth, enforcing the seed-inclusive `max_added = 120` cap against `target_slots`, and fixing near-zero curvature safe screening, we ran a **post-hoc sensitivity analysis** on the same 80 BeH2 Guadalupe primary families (`3000-3079`, receipt `benchmarks/sccg_rp08_sensitivity_omega0.json`):

- `E_both_full` reproduces identically (`0.20842 mHa` RMSE, `0.8311 mHa` width, `79/80` root coverage).
- Measurement-only `G` (`plan_omega = 0.0`, mean `118.325` total added readers = `1.0` seed + `117.325` post-seed, strictly `<= 120` on every family): bank-root RMSE `0.04952 mHa` (**17.71x lower MSE**), mean width `0.1649 mHa` (**5.04x narrower**), root coverage `73/80` (`91.2%`), selected coverage `75/80` (`93.8%`), `0` denominator failures, `cal2 = 0.000932 mHa^2` (**39.75x lower**), paired $\Delta\mathrm{MSE} = -0.040985\,\mathrm{mHa}^2$, one-sided 97.5% UCLs (BCa / studentized-$t$ / paired-$t$ / percentile) $= (-0.02986 / -0.02926 / -0.02751 / -0.02880) < -0.015\,\mathrm{mHa}^2$. **All 6 primary gates still pass.**

## Artifacts & Reproduction Commands

- Core modules: `benchmarks/sccg_core.py`, `benchmarks/sccg_pricing.py`, `benchmarks/sccg_greedy.py`
- Stage runners & exact output paths read by `benchmarks/sccg_make_figures.py`:
  - RP-01/RP-02:
    - `python -m benchmarks.sccg_rp01_rp02 --output benchmarks/sccg_rp01_rp02.json`
  - RP-03/RP-04:
    - `python -m benchmarks.sccg_rp03_rp04 --output benchmarks/sccg_rp03_rp04.json`
  - Kingston offline diagnostic:
    - `python -m benchmarks.sccg_kingston --output benchmarks/sccg_kingston.json`
  - RP-06 development (per-cohort outputs matching figure inputs):
    - `python -m benchmarks.sccg_rp06_dev --cohort beh2_guadalupe --output benchmarks/sccg_rp06_beh2_guadalupe.json`
    - `python -m benchmarks.sccg_rp06_dev --cohort beh2_boston --output benchmarks/sccg_rp06_beh2_boston.json`
    - `python -m benchmarks.sccg_rp06_dev --cohort lih_guadalupe --output benchmarks/sccg_rp06_lih_guadalupe.json`
  - RP-07 & RP-09 (per-part outputs matching figure inputs, with `--n-water 3` for families `2100-2102`):
    - `python -m benchmarks.sccg_rp07_rp09 --part rp07 --output benchmarks/sccg_rp07.json`
    - `python -m benchmarks.sccg_rp07_rp09 --part lih_guad --output benchmarks/sccg_rp09_lih_guad.json`
    - `python -m benchmarks.sccg_rp07_rp09 --part lih_bost --output benchmarks/sccg_rp09_lih_bost.json`
    - `python -m benchmarks.sccg_rp07_rp09 --part h4_guad --output benchmarks/sccg_rp09_h4.json`
    - `python -m benchmarks.sccg_rp07_rp09 --part correlated --output benchmarks/sccg_rp09_correlated.json`
    - `python -m benchmarks.sccg_rp07_rp09 --part water --n-water 3 --output benchmarks/sccg_rp09_water.json`
  - RP-08 confirmatory (measurement-only default `--plan-omega-mode zero`, provenance-bound staging and finalization):
    - `python -m benchmarks.sccg_rp08_confirmatory --stage primary --plan-omega-mode zero`
    - `python -m benchmarks.sccg_rp08_confirmatory --stage S2_beh2_boston_16M --plan-omega-mode zero`
    - `python -m benchmarks.sccg_rp08_confirmatory --stage S3_lih_guadalupe_16M --plan-omega-mode zero`
    - `python -m benchmarks.sccg_rp08_confirmatory --stage finalize --plan-omega-mode zero --output benchmarks/sccg_rp08_confirmatory.json`
  - Figures:
    - `python -m benchmarks.sccg_make_figures --out-dir <dir>`
- Verification tests: `tests/test_sccg_offlist_readers.py`, `tests/test_sccg_pricing.py`, `tests/test_sccg_study.py`
