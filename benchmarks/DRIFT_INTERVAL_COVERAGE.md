# Confidence Interval Coverage Under Readout Drift

- **Runner**: [`drift_interval_coverage.py`](drift_interval_coverage.py)
- **Record**: [`drift_interval_coverage.json`](drift_interval_coverage.json) (`schema_version = "drift_interval_coverage_v2"`, `calibration_timing = "pre_drift_locked"`)
- **Tests**: [`../tests/test_drift_interval_coverage.py`](../tests/test_drift_interval_coverage.py) (`4 passed`, including post-drift invariance causality test)
- **Families**: Fresh disjoint seeds `9840–9903` ($N = 64$) for `beh2`, `lih`, and `h4`; `9840–9855` ($N = 16$) for `equilibrium` and `water` (stretched H₂O). Total budget $B = 16\text{M}$ shots. Zero denominator failures (`0 / 2,688` arm-scenario evaluations). Simulation only. Archived code and records are untouched.

## Calibration Timing & Interval Definitions (Strictly Causal, Measurement-Only)

**Strictly causal Epoch-1 pre-drift calibration (`pre_drift_locked`)**: All drift scenarios apply readout drift **before the pilot**. Before drift begins (Epoch 1), `choose_pre_drift_calibration` sizes each arm's pre-drift calibration budget ($N_{\text{cal}} \ge 320{,}000$) using **only** Epoch-1 pre-drift register and early gate-probe data together with the classical Hartree–Fock direction $e_0 = [1, 0, \dots]$ (zero post-drift information), and immediately collects all $N_{\text{cal}}$ calibration shots from the pre-drift channel. In Epoch 2 (post-drift), $N_{\text{cal}}$ is locked while the endpoint planner optimizes setting weights and counts on the remaining `pool - N_cal` shots. Invariance of pre-drift calibration spending and register histograms to post-drift changes is verified by `test_pre_drift_calibration_invariant_to_post_drift_data`.

For every family, scenario (`base`, `before/drift_random_10`, `before/drift_common_10`, `before/drift_jump`), and arm (`current/1`, `current`, `new`), we draw a fresh multinomial endpoint histogram `h_obs` from the true drifted distribution and construct three nested 95% normal confidence intervals ($\pm 1.959964 \sqrt{V}$) using **only observed data** (locked Epoch-1 pre-drift calibration histogram, refreshed gate probes, observed endpoint histogram `h_obs`, and the planner's fixed priors $\sigma_{\text{drift}} = 0.10$ and $\sigma_{\text{loss}} = 10^{-3}$ — never true rates or true `exact_v`):

1. **`standard`**: $V_{\text{std}} = V_{\text{shot}} + V_{\text{reg}} + V_{\text{gate}}$ (matches [`sccg_core.interval_general`](sccg_core.py) to $10^{-10}$, verified by unit test).
2. **`drift_aware`**: $V_{\text{drift-CI}} = V_{\text{std}} + V_{\text{drift}}(0.10)$, where $V_{\text{drift}}$ evaluates the local readout-drift Jacobian (`2n + 1` independent + common fractional perturbations) at the observed endpoint distribution `p_obs` and locked pre-drift calibrated $(\hat\alpha, \hat\beta)$ (matches finite differences to $10^{-4}$, verified by unit test).
3. **`full_prior`**: $V_{\text{full}} = V_{\text{std}} + V_{\text{drift}}(0.10) + V_{\text{loss}}(10^{-3})$, adding the orbital-loss prior variance at `p_obs`.

Both **empirical single-draw coverage** (hits/$N$ against the true ground root $E_0$) and **analytical conditional coverage** (`Cond.`, exact Gaussian coverage over endpoint shot noise given each family's realized calibration/pilot/drift bias) are reported, alongside mean full interval width (`W = 2 × half-width`, mHa) and mean squared pull $\mathbb{E}[(\hat E - E_0)^2 / V]$ (target $\approx 1.0$).

## Summary Results

All tables below are generated directly from [`drift_interval_coverage.json`](drift_interval_coverage.json).

### BeH₂ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.354 | `54/64` 84.4% (86.3%) | 0.96 / 2.16 | `64/64` 100.0% (100.0%) | 7.17 / 0.04 | 100.0% / 7.57 | 3.2875 |
| `base` | `current` | 0.234 | `60/64` 93.8% (94.4%) | 0.83 / 1.21 | `60/64` 93.8% (95.7%) | 0.89 / 1.07 | 93.8% / 0.89 | 0.0059 |
| `base` | `new` | 0.201 | `61/64` 95.3% (94.4%) | 0.79 / 1.02 | `61/64` 95.3% (95.7%) | 0.84 / 0.91 | 95.3% / 0.85 | 0.0052 |
| `before/drift_random_10` | `current/1` | 0.652 | `31/64` 48.4% (52.1%) | 0.96 / 7.13 | `64/64` 100.0% (100.0%) | 7.16 / 0.13 | 100.0% / 7.57 | 3.2799 |
| `before/drift_random_10` | `current` | 0.222 | `62/64` 96.9% (93.3%) | 0.83 / 1.03 | `62/64` 96.9% (94.9%) | 0.89 / 0.91 | 96.9% / 0.90 | 0.0067 |
| `before/drift_random_10` | `new` | 0.236 | `60/64` 93.8% (94.0%) | 0.79 / 1.35 | `60/64` 93.8% (95.6%) | 0.85 / 1.19 | 93.8% / 0.85 | 0.0060 |
| `before/drift_common_10` | `current/1` | 1.968 | `0/64` **0.0%** (0.0%) | 0.96 / 68.51 | `64/64` 100.0% (100.0%) | 7.23 / 1.14 | 100.0% / 7.63 | 3.3431 |
| `before/drift_common_10` | `current` | 0.244 | `58/64` 90.6% (93.5%) | 0.85 / 1.24 | `59/64` 92.2% (95.6%) | 0.93 / 1.04 | 92.2% / 0.93 | 0.0088 |
| `before/drift_common_10` | `new` | 0.225 | `58/64` 90.6% (93.6%) | 0.81 / 1.20 | `61/64` **95.3%** (95.7%) | **0.88** / 1.01 | 95.3% / 0.89 | 0.0080 |
| `before/drift_jump` | `current/1` | 2.519 | `0/64` **0.0%** (0.0%) | 0.96 / 114.06 | `51/64` 79.7% (80.6%) | 7.26 / 1.85 | 84.4% / 7.66 | 3.3691 |
| `before/drift_jump` | `current` | 0.295 | `55/64` 85.9% (87.2%) | 0.85 / 1.81 | `59/64` 92.2% (91.9%) | 0.98 / 1.35 | 92.2% / 0.98 | 0.0158 |
| `before/drift_jump` | `new` | 0.234 | `61/64` 95.3% (88.4%) | 0.80 / 1.33 | `61/64` **95.3%** (92.9%) | **0.93** / 0.99 | 95.3% / 0.94 | 0.0151 |

### LiH ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.657 | `61/64` 95.3% (95.0%) | 2.36 / 1.17 | `64/64` 100.0% (100.0%) | 4.08 / 0.38 | 100.0% / 4.29 | 0.7066 |
| `base` | `current` | 0.159 | `60/64` 93.8% (91.1%) | 0.59 / 1.13 | `60/64` 93.8% (91.5%) | 0.60 / 1.09 | 93.8% / 0.60 | 0.0005 |
| `base` | `new` | 0.116 | `62/64` 96.9% (94.2%) | 0.54 / 0.81 | `63/64` 98.4% (94.5%) | 0.55 / 0.78 | 98.4% / 0.55 | 0.0003 |
| `before/drift_random_10` | `current/1` | 0.723 | `56/64` 87.5% (87.8%) | 2.36 / 1.52 | `64/64` 100.0% (100.0%) | 4.14 / 0.45 | 100.0% / 4.35 | 0.7504 |
| `before/drift_random_10` | `current` | 0.219 | `54/64` 84.4% (87.8%) | 0.59 / 1.98 | `61/64` 95.3% (97.3%) | 0.87 / 1.04 | 95.3% / 0.88 | 0.0293 |
| `before/drift_random_10` | `new` | 0.154 | `57/64` 89.1% (91.6%) | 0.55 / 1.37 | `62/64` 96.9% (98.7%) | 0.84 / 0.51 | 96.9% / 0.84 | 0.0294 |
| `before/drift_common_10` | `current/1` | 1.305 | `33/64` **51.6%** (46.6%) | 2.36 / 5.41 | `64/64` 100.0% (100.0%) | 4.97 / 1.06 | 100.0% / 5.15 | 1.2313 |
| `before/drift_common_10` | `current` | 0.314 | `38/64` 59.4% (58.0%) | 0.62 / 3.81 | `64/64` 100.0% (99.6%) | 1.50 / 0.67 | 100.0% / 1.51 | 0.1226 |
| `before/drift_common_10` | `new` | 0.260 | `40/64` **62.5%** (66.9%) | 0.57 / 3.16 | `64/64` **100.0%** (99.9%) | **1.47** / 0.48 | 100.0% / 1.48 | 0.1194 |
| `before/drift_jump` | `current/1` | 1.351 | `31/64` **48.4%** (48.4%) | 2.36 / 5.57 | `64/64` 100.0% (99.9%) | 5.04 / 1.02 | 100.0% / 5.22 | 1.3200 |
| `before/drift_jump` | `current` | 0.195 | `58/64` 90.6% (88.5%) | 0.63 / 1.50 | `62/64` 96.9% (97.8%) | 1.69 / 0.57 | 96.9% / 1.71 | 0.2535 |
| `before/drift_jump` | `new` | 0.154 | `62/64` 96.9% (92.4%) | 0.58 / 1.09 | `64/64` **100.0%** (98.7%) | **1.66** / 0.37 | 100.0% / 1.68 | 0.2510 |

### H₄ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.788 | `59/64` 92.2% (91.3%) | 2.95 / 1.09 | `64/64` 100.0% (100.0%) | 6.72 / 0.21 | 100.0% / 7.09 | 2.3763 |
| `base` | `current` | 0.496 | `62/64` 96.9% (92.0%) | 2.09 / 0.86 | `63/64` 98.4% (92.0%) | 2.09 / 0.86 | 98.4% / 2.09 | 0.0005 |
| `base` | `new` | 0.464 | `62/64` 96.9% (94.7%) | 1.92 / 0.90 | `62/64` 96.9% (94.7%) | 1.92 / 0.90 | 96.9% / 1.92 | 0.0004 |
| `before/drift_random_10` | `current/1` | 0.854 | `57/64` 89.1% (86.8%) | 2.95 / 1.27 | `64/64` 100.0% (99.9%) | 6.69 / 0.25 | 100.0% / 7.06 | 2.3512 |
| `before/drift_random_10` | `current` | 0.620 | `57/64` 89.1% (93.1%) | 2.09 / 1.34 | `57/64` 89.1% (93.1%) | 2.10 / 1.33 | 89.1% / 2.10 | 0.0020 |
| `before/drift_random_10` | `new` | 0.494 | `61/64` 95.3% (94.8%) | 1.92 / 1.02 | `61/64` 95.3% (94.8%) | 1.93 / 1.01 | 95.3% / 1.93 | 0.0020 |
| `before/drift_common_10` | `current/1` | 2.044 | `15/64` **23.4%** (32.8%) | 2.97 / 7.33 | `62/64` 96.9% (97.8%) | 6.81 / 1.41 | 98.4% / 7.16 | 2.4425 |
| `before/drift_common_10` | `current` | 0.636 | `58/64` 90.6% (91.2%) | 2.10 / 1.43 | `58/64` 90.6% (91.6%) | 2.13 / 1.39 | 90.6% / 2.13 | 0.0077 |
| `before/drift_common_10` | `new` | 0.556 | `60/64` 93.8% (94.1%) | 1.93 / 1.28 | `60/64` **93.8%** (94.5%) | **1.96** / 1.24 | 93.8% / 1.96 | 0.0079 |
| `before/drift_jump` | `current/1` | 2.368 | `22/64` **34.4%** (28.7%) | 2.98 / 9.69 | `56/64` 87.5% (85.9%) | 6.90 / 1.82 | 90.6% / 7.25 | 2.5193 |
| `before/drift_jump` | `current` | 0.658 | `56/64` 87.5% (91.7%) | 2.11 / 1.46 | `57/64` 89.1% (92.5%) | 2.18 / 1.37 | 89.1% / 2.18 | 0.0180 |
| `before/drift_jump` | `new` | 0.509 | `60/64` 93.8% (94.5%) | 1.94 / 1.07 | `61/64` **95.3%** (95.2%) | **2.01** / 0.99 | 95.3% / 2.01 | 0.0184 |

### Equilibrium H₂O ($n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.545 | `15/16` 93.8% (91.1%) | 1.49 / 1.81 | `16/16` 100.0% (100.0%) | 4.90 / 0.19 | 100.0% / 5.13 | 1.4146 |
| `base` | `current` | 0.200 | `16/16` 100.0% (92.4%) | 0.74 / 1.13 | `16/16` 100.0% (92.5%) | 0.74 / 1.12 | 100.0% / 0.74 | 0.0003 |
| `base` | `new` | 0.165 | `15/16` 93.8% (95.2%) | 0.68 / 0.91 | `15/16` 93.8% (95.3%) | 0.68 / 0.91 | 93.8% / 0.68 | 0.0002 |
| `before/drift_random_10` | `current/1` | 0.545 | `13/16` 81.2% (80.8%) | 1.48 / 2.03 | `16/16` 100.0% (100.0%) | 4.95 / 0.17 | 100.0% / 5.18 | 1.4578 |
| `before/drift_random_10` | `current` | 0.189 | `15/16` 93.8% (91.7%) | 0.73 / 1.01 | `16/16` 100.0% (95.8%) | 0.84 / 0.83 | 100.0% / 0.84 | 0.0119 |
| `before/drift_random_10` | `new` | 0.172 | `15/16` 93.8% (94.3%) | 0.67 / 0.96 | `15/16` 93.8% (97.3%) | 0.80 / 0.64 | 93.8% / 0.80 | 0.0128 |
| `before/drift_common_10` | `current/1` | 1.534 | `1/16` **6.2%** (7.4%) | 1.51 / 17.02 | `16/16` 100.0% (99.9%) | 5.71 / 1.12 | 100.0% / 5.92 | 1.9695 |
| `before/drift_common_10` | `current` | 0.280 | `13/16` 81.2% (79.5%) | 0.76 / 2.10 | `16/16` 100.0% (98.4%) | 1.27 / 0.77 | 100.0% / 1.27 | 0.0676 |
| `before/drift_common_10` | `new` | 0.224 | `15/16` 93.8% (84.9%) | 0.70 / 1.61 | `16/16` **100.0%** (99.4%) | **1.23** / 0.53 | 100.0% / 1.23 | 0.0667 |
| `before/drift_jump` | `current/1` | 1.329 | `3/16` **18.8%** (21.7%) | 1.51 / 13.37 | `16/16` 100.0% (100.0%) | 5.55 / 0.86 | 100.0% / 5.76 | 1.8700 |
| `before/drift_jump` | `current` | 0.152 | `16/16` 100.0% (89.7%) | 0.76 / 0.62 | `16/16` 100.0% (97.6%) | 1.25 / 0.29 | 100.0% / 1.26 | 0.0837 |
| `before/drift_jump` | `new` | 0.145 | `15/16` 93.8% (94.5%) | 0.70 / 0.63 | `16/16` **100.0%** (98.2%) | **1.20** / 0.19 | 100.0% / 1.21 | 0.0816 |

### Stretched H₂O (`water`, $n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.987 | `16/16` 100.0% (92.0%) | 3.89 / 1.01 | `16/16` 100.0% (100.0%) | 8.65 / 0.20 | 100.0% / 9.11 | 3.8843 |
| `base` | `current` | 0.861 | `14/16` 87.5% (91.8%) | 2.82 / 1.42 | `14/16` 87.5% (91.9%) | 2.82 / 1.42 | 87.5% / 2.82 | 0.0015 |
| `base` | `new` | 0.802 | `14/16` 87.5% (94.9%) | 2.57 / 1.51 | `14/16` 87.5% (94.9%) | 2.57 / 1.51 | 87.5% / 2.57 | 0.0011 |
| `before/drift_random_10` | `current/1` | 1.474 | `14/16` 87.5% (83.8%) | 3.91 / 2.20 | `16/16` 100.0% (99.9%) | 8.64 / 0.45 | 100.0% / 9.10 | 3.8631 |
| `before/drift_random_10` | `current` | 0.930 | `13/16` 81.2% (89.5%) | 2.83 / 1.72 | `13/16` 81.2% (89.7%) | 2.85 / 1.69 | 81.2% / 2.85 | 0.0064 |
| `before/drift_random_10` | `new` | 0.729 | `14/16` 87.5% (94.9%) | 2.56 / 1.25 | `14/16` 87.5% (95.0%) | 2.58 / 1.24 | 87.5% / 2.58 | 0.0053 |
| `before/drift_common_10` | `current/1` | 2.499 | `7/16` **43.8%** (35.0%) | 3.92 / 6.16 | `15/16` 93.8% (98.2%) | 8.89 / 1.23 | 93.8% / 9.34 | 4.1486 |
| `before/drift_common_10` | `current` | 0.598 | `16/16` 100.0% (92.2%) | 2.82 / 0.70 | `16/16` 100.0% (92.9%) | 2.90 / 0.67 | 100.0% / 2.91 | 0.0307 |
| `before/drift_common_10` | `new` | 0.665 | `15/16` 93.8% (94.1%) | 2.59 / 1.03 | `15/16` **93.8%** (94.9%) | **2.66** / 0.97 | 93.8% / 2.66 | 0.0258 |
| `before/drift_jump` | `current/1` | 2.839 | `8/16` **50.0%** (47.2%) | 3.92 / 7.98 | `14/16` 87.5% (97.2%) | 8.84 / 1.57 | 93.8% / 9.29 | 4.0942 |
| `before/drift_jump` | `current` | 0.632 | `16/16` 100.0% (90.4%) | 2.82 / 0.76 | `16/16` 100.0% (91.5%) | 2.93 / 0.71 | 100.0% / 2.93 | 0.0387 |
| `before/drift_jump` | `new` | 0.772 | `15/16` 93.8% (94.6%) | 2.59 / 1.38 | `15/16` **93.8%** (95.4%) | **2.70** / 1.34 | 93.8% / 2.70 | 0.0375 |

## Key Findings & Honest Limits

1. **Archived `current/1` `standard` CIs collapse under drift, and post-hoc inflation cannot fix width**: Under `common_10` and `jump`, `current/1` `standard` coverage collapses to `0.0%` on BeH₂ (mean squared pull `68.5–114.1`), `6.2%–18.8%` on equilibrium H₂O, `23.4%–34.4%` on H₄, `43.8%–50.0%` on stretched H₂O, and `48.4%–51.6%` on LiH. Adding $V_{\text{drift}}(0.10)$ post-hoc to `current/1` inflates interval widths 2×–7.6× (`0.96 -> 7.26` mHa on BeH₂, `3.92 -> 8.89` mHa on water) and still drops to `79.7%` (BeH₂) and `87.5%` (H₄ and water) under `drift_jump`.
2. **Both drift-aware planning AND the drift-aware CI are needed together**:
   - Drift-aware planning (`new`) drives baseline $V_{\text{drift}}$ down by **637×–8,001×** across all five systems, so `drift_aware` adds only **0.1%–6.0% width** under `base` while staying 1.14×–4.3× narrower than `current/1`'s `standard` CI.
   - However, because `new` shrinks standard widths aggressively (e.g., `0.57` mHa on LiH, `0.70` mHa on equilibrium H₂O), `standard` intervals on `new` still under-cover under correlated `common_10` drift (`62.5%` empirical / `66.9%` conditional on LiH, pull `3.16`; `84.9%` conditional on equilibrium H₂O, pull `1.61`).
   - Adding the measurement-only $V_{\text{drift}}(0.10)$ term (`new` + `drift_aware`) restores conditional coverage to **94.5%–99.9%** on `common_10` (empirical `93.8%–100.0%`) and **92.9%–98.7%** on `jump` (empirical `93.8%–100.0%`) across all five systems, with widths that remain **narrower than `current/1`'s uninflated `standard` interval in every single system and scenario**.
3. **Self-diagnosing adaptive width**: On `new`, $V_{\text{drift}}$ evaluated at the observed endpoint distribution `p_obs` stays near zero when there is no drift (`0.0002–0.0052` mHa²), and automatically activates when real drift moves the observed frequencies off the planner's drift-null manifold (`0.0003 -> 0.1194 -> 0.2510` mHa² on LiH).
4. **Honest limits**: Under the unmodeled 10σ single-qubit doubling jump (`before/drift_jump`) on BeH₂, `new` + `drift_aware` attains `92.9%` analytical conditional coverage (empirical `61/64 = 95.3%`, 95% Clopper-Pearson CI `[86.9%, 99.0%]`, pull `0.99`) — slightly below nominal 95% conditionally because the realized perturbation is 10× the 10% prior, though dramatically better than `current/1` `standard` (`0.0%`) or `current/1` `drift_aware` (`79.7%` at 7.8× larger width). On stretched H₂O (`water`, $N=16$) under `base` and `before/drift_random_10`, the empirical single-draw count is `14/16 = 87.5%` (Clopper-Pearson CI `[61.7%, 98.4%]`) while exact conditional coverage is `94.9%–95.0%`, reflecting finite-sample binomial variance at $N=16$.
5. **Loss prior (`full_prior`)**: Because the drift-aware planner already incorporates the orbital-loss prior ($\sigma_{\text{loss}} = 10^{-3}$), mean $V_{\text{loss}}$ on `new` is $\le 0.0066$ mHa² across all five systems, changing widths by $\le 1.2\%$ relative to `drift_aware`.

## Reproduce

The runner checks the schema, calibration timing, family IDs and calibration audit
before reusing individual or aggregate checkpoints. It recomputes missing or
incompatible rows and rebuilds summaries from validated rows. Use a new
`--part-dir` for a full replay. With `--families`, only individual checkpoints
are written and the published record stays unchanged.

CLI defaults match the committed record (`--start 9840 --n-mol 64 --n-water 16`). From a clean repository checkout:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.drift_interval_coverage \
  --systems beh2 lih h4 equilibrium water \
  --start 9840 --n-mol 64 --n-water 16 --jobs 4 \
  --part-dir /tmp/clifford_qc_coverage_parts_v2_fresh \
  --output benchmarks/drift_interval_coverage.json
python -m pytest tests/test_drift_interval_coverage.py
```
