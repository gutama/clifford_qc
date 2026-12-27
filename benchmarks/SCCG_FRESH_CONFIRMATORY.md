# Fresh confirmatory test: measurement-only SCCG (`plan_omega = 0`)

**Status: complete. All 6 primary gates and 3 of 4 secondary claims passed.**
Simulation only. The declaration was frozen and committed in commit `dbebf4e`
before any declared family ran. Each cohort ran once on completely untouched
families `9600–9799`.

Runner: [`sccg_fresh_confirmatory.py`](sccg_fresh_confirmatory.py).
Declaration: [`sccg_fresh_confirmatory_declaration.json`](sccg_fresh_confirmatory_declaration.json).
Verdict: [`sccg_fresh_confirmatory.json`](sccg_fresh_confirmatory.json).
Prior archived RP-08 study: [`SCCG_RESEARCH_SUMMARY.md`](SCCG_RESEARCH_SUMMARY.md).

## Why a fresh confirmation was needed

The archived RP-08 confirmatory receipt ([`sccg_rp08_confirmatory.json`](sccg_rp08_confirmatory.json),
families `3000–3079`) passed `exact_v - shift` into `run_sccg_path` and counted
`max_added = 120` post-seed (allowing up to 121 total added readers). A later
post-hoc sensitivity run ([`sccg_rp08_sensitivity_omega0.json`](sccg_rp08_sensitivity_omega0.json))
verified strict measurement-only planning (`plan_omega_mode="zero"`) and the
seed-inclusive `max_added = 120` cap, but only on the already-inspected primary
families `3000–3079`.

This run confirms the full RP-08 protocol (primary BeH2 Guadalupe, secondary
BeH2 Boston, secondary LiH Guadalupe, and two-electron-loss stresses) on
**200 completely untouched families (`9600–9799`)**, disjoint from every prior
study (`[0, 9599]`), with `plan_omega = 0.0` and `added_selected <= 120`
asserted on every single family.

## Results

All cohorts use 16M total shots. RMSE and interval width are in mHa; MSE and
paired differences are in mHa². Upper limits are the four required one-sided
97.5% UCLs (BCa, studentized-$t$, paired-$t$, percentile) on
$\mathrm{MSE}(G) - \mathrm{MSE}(E)$, which must all lie below $-\text{margin}$.

| Cohort | Families | Arm | Root RMSE | Endpoint RMSE | Mean width | Root coverage [95% CI] | Sel. cov. | `cal2` (mHa²) | 2-loss RMSE |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **Primary: BeH2 Guadalupe** | 9600–9679 ($N=80$) | `E_both_full` | 0.2136 | 0.2129 | 0.825 | 76/80 (95.0%) | 76/80 | 0.03610 | 0.3268 |
| | | `G_sccg_frozen` | **0.0489** | 0.0469 | **0.163** | 74/80 (92.5% [84.4%, 97.2%]) | 74/80 | **0.00091** | **0.0492** |
| **S2: BeH2 Boston** | 9680–9759 ($N=80$) | `E_both_full` | 0.1144 | 0.1143 | 0.414 | 74/80 (92.5%) | 74/80 | 0.01041 | 0.3278 |
| | | `G_sccg_frozen` | **0.0301** | 0.0289 | **0.091** | 73/80 (91.2% [82.8%, 96.4%]) | 74/80 | **0.00047** | **0.0316** |
| **S3: LiH Guadalupe** | 9760–9799 ($N=40$) | `E_both_full` | 0.3631 | 0.3237 | 0.937 | 34/40 (85.0%) | 37/40 | 0.04462 | — |
| | | `G_sccg_frozen` | 0.2896 | 0.2386 | 0.586 | 27/40 (67.5% [50.9%, 81.4%]) | 36/40 | 0.01846 | — |

### Primary gates (`P_beh2_guadalupe_16M`)

| Gate | Observed | Requirement | Pass |
|---|---|---|---|
| Paired $\Delta\mathrm{MSE}$ all 4 UCLs | $-0.04326$; UCLs $(-0.03095 / -0.03097 / -0.02891 / -0.03015)$ | All $< -0.015\,\mathrm{mHa}^2$ | **Pass** |
| Denominator failures | 0 | $= 0$ | **Pass** |
| Narrower mean width | 0.1627 vs 0.8255 mHa (**5.07× narrower**) | $W_G < W_E$ | **Pass** |
| Root coverage floor | 74/80 (92.5%) | $\ge 85\%$ | **Pass** |
| 2-loss stress RMSE | 0.0492 vs 0.3268 mHa (**6.64× lower**) | $\mathrm{RMSE}_G < \mathrm{RMSE}_E$ | **Pass** |
| Coherent phase diff (`pair_coh_0` vs `pi`) | 0.000565 mHa | $< 0.01\,\mathrm{mHa}$ | **Pass** |

Primary MSE fell by **19.11×** (`0.04565 -> 0.00239 mHa²`, $p_{\text{margin}} = 9.33 \times 10^{-5}$,
$p_0 = 2.79 \times 10^{-8}$), and out-of-sample calibration variance `cal2` fell
by **39.77×**. Measurement-only invariants held on all 200 families:
`all_plan_omega_zero = True`, `max_added_selected = 120` (mean `117.89` on
primary, `116.95` on Boston, `105.80` on LiH, all including the 1 required
hard-2-loss seed).

### Holm–Bonferroni secondary claims ($\alpha = 0.025$ one-sided)

| Claim | Metric / Margin | Raw $p$ | Holm $p$ | All 4 UCLs | Claimed |
|---|---|---:|---:|---|---|
| `S1_beh2_guadalupe_two_loss` | 2-loss pred. MSE vs $E$ (margin 0) | $1.59 \times 10^{-14}$ | $4.78 \times 10^{-14}$ | Pass | **Yes** |
| `S2_beh2_boston_16M` | Bank-root $\Delta\mathrm{MSE} = -0.01218$ (margin 0.005) | $3.16 \times 10^{-3}$ | $6.32 \times 10^{-3}$ | Pass | **Yes** |
| `S2_beh2_boston_16M__two_loss` | 2-loss pred. MSE vs $E$ (margin 0) | $6.79 \times 10^{-18}$ | $2.72 \times 10^{-17}$ | Pass | **Yes** |
| `S3_lih_guadalupe_16M` | Bank-root $\Delta\mathrm{MSE} = -0.04798$ (margin 0.010) | $9.62 \times 10^{-2}$ | $9.62 \times 10^{-2}$ | Fail | **No** |

## What to keep in mind

- **BeH2 confirmation is completely clean.** Both Guadalupe (**19.1×** lower
  MSE, **5.1×** narrower width, `92.5%` root coverage) and Boston (**14.5×**
  lower MSE, **4.5×** narrower width, `91.2%` root coverage) pass all gates
  under strict `plan_omega = 0` and seed-inclusive `max_added <= 120` on
  untouched families.
- **LiH at $N=40$ still does not clear its practical margin.** As in the
  archived RP-08 cohort (`p_Holm = 0.0749`), LiH lowers average RMSE
  (`0.363 -> 0.290 mHa`, **1.57×** lower MSE) and `cal2` (**2.42×** lower),
  but large family-to-family pilot selection variance (`sel_cov = 36/40` vs
  `root_cov = 27/40`) keeps the one-sided UCLs above `-0.010 mHa²`
  (`p_Holm = 0.0962`).
- **Scope limits.** Simulated noise only, Hartree–Fock references without
  readout drift or coherent ZZ, 16M fixed budget.

## Reproduce

### Verify committed results at HEAD (read-only)

At this commit, the frozen declaration and all committed cohort/verdict JSON
files are already present. The runner intentionally refuses to overwrite an
existing cohort or verdict file (`run-once` guard), so verification at HEAD is
read-only:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_fresh_confirmatory --check
python -m pytest tests/test_sccg_fresh_confirmatory.py
```

### Clean replay from scratch at the frozen declaration commit

To replay the entire confirmatory run from scratch without weakening the
existing-output guard, check out the frozen declaration commit (`dbebf4e`,
before any cohort JSON existed) into a clean worktree and run each stage once:

```bash
git worktree add /tmp/sccg_fresh_replay dbebf4e
cd /tmp/sccg_fresh_replay
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_fresh_confirmatory --check
python -m benchmarks.sccg_fresh_confirmatory --cohort primary --jobs 4
python -m benchmarks.sccg_fresh_confirmatory --cohort S2_beh2_boston_16M --jobs 4
python -m benchmarks.sccg_fresh_confirmatory --cohort S3_lih_guadalupe_16M --jobs 4
python -m benchmarks.sccg_fresh_confirmatory --finalize
```

When finished, remove the temporary worktree with
`git worktree remove --force /tmp/sccg_fresh_replay`.

