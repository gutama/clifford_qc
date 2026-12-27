# Confidence Interval Coverage Under Readout Drift

- **Runner**: [`drift_interval_coverage.py`](drift_interval_coverage.py)
- **Record**: [`drift_interval_coverage.json`](drift_interval_coverage.json) (`schema_version = "drift_interval_coverage_v3"`, `calibration_timing = "pre_drift_locked"`)
- **Tests**: [`../tests/test_drift_interval_coverage.py`](../tests/test_drift_interval_coverage.py) (`5 passed`, including post-drift calibration invariance and drifted post-drift gate-probe readout)
- **Families**: Corrected rerun on families `9840–9903` ($N = 64$) for `beh2`, `lih`, and `h4`, and `9840–9855` ($N = 16$) for `equilibrium` and `water` (stretched H₂O). These family IDs are disjoint from earlier studies `[0, 9839]`, but were previously published before the calibration-timing (`3b085eb`) and post-drift gate-probe (`c33fff2`) fixes, so this record is a corrected rerun rather than a fresh confirmatory draw. Total budget $B = 16\text{M}$ shots. Zero denominator failures (`0 / 2,688` arm-scenario evaluations). Simulation only. Archived code and records are untouched.

## Calibration Timing & Interval Definitions (Strictly Causal, Measurement-Only)

**Strictly causal Epoch-1 calibration & Epoch-2 drifted readout (`pre_drift_locked`)**: All drift scenarios apply readout drift **before the pilot**. Before drift begins (Epoch 1), `choose_pre_drift_calibration` sizes each arm's pre-drift calibration budget ($N_{\text{cal}} \ge 320{,}000$) using **only** Epoch-1 pre-drift register and early gate-probe data together with the classical Hartree–Fock direction $e_0 = [1, 0, \dots]$ (zero post-drift information), and immediately collects all $N_{\text{cal}}$ calibration shots from the pre-drift channel. In Epoch 2 (post-drift), $N_{\text{cal}}$ is locked while the endpoint planner optimizes setting weights and counts on the remaining `pool - N_cal` shots; **every** Epoch-2 measurement — pilot, endpoint histogram `h_obs`, and final spatial gate refresh probe — is sampled through the drifted readout channel `(alpha_end, beta_end)` while inverting with the locked Epoch-1 pre-drift calibration (verified by `test_pre_drift_calibration_invariant_to_post_drift_data` and `test_post_drift_gate_probe_sees_drifted_readout`).

For every family, scenario (`base`, `before/drift_random_10`, `before/drift_common_10`, `before/drift_jump`), and arm (`current/1`, `current`, `new`), we draw a fresh multinomial endpoint histogram `h_obs` from the true drifted distribution and construct three nested 95% normal confidence intervals ($\pm 1.96 \sqrt{V}$) using **only observed data** (locked Epoch-1 pre-drift calibration histogram, post-drift refreshed gate probes, observed endpoint histogram `h_obs`, and the planner's fixed priors $\sigma_{\text{drift}} = 0.10$ and $\sigma_{\text{loss}} = 10^{-3}$ — never true rates or true `exact_v`):

1. **`standard`**: $V_{\text{std}} = V_{\text{shot}} + V_{\text{reg}} + V_{\text{gate}}$ (matches [`sccg_core.interval_general`](sccg_core.py) to $10^{-10}$, verified by unit test).
2. **`drift_aware`**: $V_{\text{drift-CI}} = V_{\text{std}} + V_{\text{drift}}(0.10)$, where $V_{\text{drift}}$ evaluates the local endpoint readout-drift Jacobian (`2n + 1` independent + common fractional perturbations) at the observed endpoint distribution `p_obs` and locked pre-drift calibrated $(\hat\alpha, \hat\beta)$ (matches finite differences to $10^{-4}$, verified by unit test).
3. **`full_prior`**: $V_{\text{full}} = V_{\text{std}} + V_{\text{drift}}(0.10) + V_{\text{loss}}(10^{-3})$, adding the orbital-loss prior variance at `p_obs`.

Both **empirical single-draw coverage** (hits/$N$ against the true ground root $E_0$) and **analytical conditional coverage** (`Cond.`, exact Gaussian coverage over endpoint shot noise given each family's realized calibration/pilot/probe/drift bias) are reported, alongside mean full interval width (`W = 2 × half-width`, mHa) and mean squared pull $\mathbb{E}[(\hat E - E_0)^2 / V]$ (target $\approx 1.0$).

## Summary Results

All tables below are generated directly from [`drift_interval_coverage.json`](drift_interval_coverage.json).

### BeH₂ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.354 | `54/64` 84.4% (86.3%) | 0.96 / 2.16 | `64/64` 100.0% (100.0%) | 7.17 / 0.04 | 100.0% / 7.57 | 3.2875 |
| `base` | `current` | 0.234 | `60/64` 93.8% (94.4%) | 0.83 / 1.21 | `60/64` 93.8% (95.7%) | 0.89 / 1.07 | 93.8% / 0.89 | 0.0059 |
| `base` | `new` | 0.201 | `61/64` 95.3% (94.4%) | 0.79 / 1.02 | `61/64` 95.3% (95.7%) | 0.84 / 0.91 | 95.3% / 0.85 | 0.0052 |
| `before/drift_random_10` | `current/1` | 0.640 | `31/64` 48.4% (52.6%) | 0.96 / 6.89 | `64/64` 100.0% (100.0%) | 7.16 / 0.12 | 100.0% / 7.57 | 3.2800 |
| `before/drift_random_10` | `current` | 0.233 | `61/64` 95.3% (91.5%) | 0.84 / 1.13 | `61/64` 95.3% (93.5%) | 0.89 / 0.99 | 95.3% / 0.90 | 0.0067 |
| `before/drift_random_10` | `new` | 0.266 | `59/64` 92.2% (91.2%) | 0.79 / 1.65 | `59/64` 92.2% (93.1%) | 0.85 / 1.44 | 93.8% / 0.85 | 0.0060 |
| `before/drift_common_10` | `current/1` | 1.866 | `0/64` **0.0%** (0.0%) | 0.96 / 61.50 | `64/64` 100.0% (100.0%) | 7.23 / 1.03 | 100.0% / 7.63 | 3.3444 |
| `before/drift_common_10` | `current` | 0.268 | `59/64` 92.2% (89.6%) | 0.85 / 1.46 | `62/64` 96.9% (92.6%) | 0.93 / 1.23 | 96.9% / 0.94 | 0.0089 |
| `before/drift_common_10` | `new` | 0.244 | `59/64` 92.2% (89.2%) | 0.81 / 1.42 | `59/64` **92.2%** (92.3%) | **0.88** / 1.19 | 92.2% / 0.89 | 0.0081 |
| `before/drift_jump` | `current/1` | 2.420 | `0/64` **0.0%** (0.0%) | 0.96 / 105.17 | `53/64` 82.8% (83.2%) | 7.26 / 1.70 | 84.4% / 7.66 | 3.3704 |
| `before/drift_jump` | `current` | 0.418 | `52/64` 81.2% (80.7%) | 0.85 / 3.69 | `55/64` 85.9% (84.1%) | 0.98 / 2.45 | 85.9% / 0.99 | 0.0160 |
| `before/drift_jump` | `new` | 0.342 | `55/64` 85.9% (81.7%) | 0.81 / 2.77 | `56/64` **87.5%** (85.2%) | **0.94** / 1.90 | 89.1% / 0.94 | 0.0152 |

### LiH ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.657 | `61/64` 95.3% (95.0%) | 2.36 / 1.17 | `64/64` 100.0% (100.0%) | 4.08 / 0.38 | 100.0% / 4.29 | 0.7066 |
| `base` | `current` | 0.159 | `60/64` 93.8% (91.1%) | 0.59 / 1.13 | `60/64` 93.8% (91.5%) | 0.60 / 1.09 | 93.8% / 0.60 | 0.0005 |
| `base` | `new` | 0.116 | `62/64` 96.9% (94.2%) | 0.54 / 0.81 | `63/64` 98.4% (94.5%) | 0.55 / 0.78 | 98.4% / 0.55 | 0.0003 |
| `before/drift_random_10` | `current/1` | 0.722 | `56/64` 87.5% (87.9%) | 2.36 / 1.51 | `64/64` 100.0% (100.0%) | 4.14 / 0.45 | 100.0% / 4.35 | 0.7504 |
| `before/drift_random_10` | `current` | 0.219 | `56/64` 87.5% (87.8%) | 0.59 / 1.98 | `61/64` 95.3% (97.3%) | 0.87 / 1.04 | 95.3% / 0.88 | 0.0293 |
| `before/drift_random_10` | `new` | 0.154 | `58/64` 90.6% (91.6%) | 0.55 / 1.35 | `62/64` 96.9% (98.7%) | 0.84 / 0.51 | 96.9% / 0.84 | 0.0293 |
| `before/drift_common_10` | `current/1` | 1.267 | `33/64` **51.6%** (48.7%) | 2.36 / 5.09 | `64/64` 100.0% (100.0%) | 4.97 / 1.00 | 100.0% / 5.15 | 1.2309 |
| `before/drift_common_10` | `current` | 0.300 | `42/64` 65.6% (61.7%) | 0.62 / 3.45 | `64/64` 100.0% (99.7%) | 1.50 / 0.60 | 100.0% / 1.51 | 0.1225 |
| `before/drift_common_10` | `new` | 0.247 | `45/64` **70.3%** (70.7%) | 0.57 / 2.86 | `64/64` **100.0%** (99.9%) | **1.47** / 0.43 | 100.0% / 1.48 | 0.1192 |
| `before/drift_jump` | `current/1` | 1.311 | `32/64` **50.0%** (50.7%) | 2.36 / 5.22 | `64/64` 100.0% (100.0%) | 5.04 / 0.96 | 100.0% / 5.22 | 1.3193 |
| `before/drift_jump` | `current` | 0.188 | `59/64` 92.2% (90.1%) | 0.63 / 1.37 | `63/64` 98.4% (98.3%) | 1.69 / 0.49 | 98.4% / 1.71 | 0.2533 |
| `before/drift_jump` | `new` | 0.148 | `63/64` 98.4% (93.5%) | 0.58 / 0.99 | `64/64` **100.0%** (99.0%) | **1.66** / 0.35 | 100.0% / 1.68 | 0.2508 |

### H₄ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.788 | `59/64` 92.2% (91.3%) | 2.95 / 1.09 | `64/64` 100.0% (100.0%) | 6.72 / 0.21 | 100.0% / 7.09 | 2.3763 |
| `base` | `current` | 0.496 | `62/64` 96.9% (92.0%) | 2.09 / 0.86 | `63/64` 98.4% (92.0%) | 2.09 / 0.86 | 98.4% / 2.09 | 0.0005 |
| `base` | `new` | 0.464 | `62/64` 96.9% (94.7%) | 1.92 / 0.90 | `62/64` 96.9% (94.7%) | 1.92 / 0.90 | 96.9% / 1.92 | 0.0004 |
| `before/drift_random_10` | `current/1` | 0.851 | `57/64` 89.1% (86.9%) | 2.95 / 1.26 | `64/64` 100.0% (99.9%) | 6.69 / 0.25 | 100.0% / 7.06 | 2.3515 |
| `before/drift_random_10` | `current` | 0.620 | `57/64` 89.1% (93.1%) | 2.09 / 1.34 | `57/64` 89.1% (93.1%) | 2.10 / 1.33 | 89.1% / 2.10 | 0.0020 |
| `before/drift_random_10` | `new` | 0.495 | `61/64` 95.3% (94.8%) | 1.92 / 1.02 | `61/64` 95.3% (94.8%) | 1.93 / 1.01 | 95.3% / 1.93 | 0.0020 |
| `before/drift_common_10` | `current/1` | 2.031 | `15/64` **23.4%** (33.6%) | 2.97 / 7.23 | `63/64` 98.4% (97.8%) | 6.80 / 1.39 | 98.4% / 7.16 | 2.4406 |
| `before/drift_common_10` | `current` | 0.635 | `58/64` 90.6% (91.3%) | 2.10 / 1.42 | `58/64` 90.6% (91.7%) | 2.13 / 1.39 | 90.6% / 2.13 | 0.0075 |
| `before/drift_common_10` | `new` | 0.556 | `60/64` 93.8% (94.2%) | 1.93 / 1.28 | `60/64` **93.8%** (94.6%) | **1.96** / 1.24 | 93.8% / 1.96 | 0.0077 |
| `before/drift_jump` | `current/1` | 2.344 | `23/64` **35.9%** (28.9%) | 2.98 / 9.48 | `56/64` 87.5% (86.2%) | 6.90 / 1.79 | 90.6% / 7.25 | 2.5167 |
| `before/drift_jump` | `current` | 0.656 | `56/64` 87.5% (91.8%) | 2.12 / 1.45 | `57/64` 89.1% (92.6%) | 2.18 / 1.36 | 89.1% / 2.18 | 0.0177 |
| `before/drift_jump` | `new` | 0.509 | `60/64` 93.8% (94.5%) | 1.94 / 1.06 | `61/64` **95.3%** (95.3%) | **2.01** / 0.99 | 95.3% / 2.01 | 0.0181 |

### Equilibrium H₂O ($n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.545 | `15/16` 93.8% (91.1%) | 1.49 / 1.81 | `16/16` 100.0% (100.0%) | 4.90 / 0.19 | 100.0% / 5.13 | 1.4146 |
| `base` | `current` | 0.200 | `16/16` 100.0% (92.4%) | 0.74 / 1.13 | `16/16` 100.0% (92.5%) | 0.74 / 1.12 | 100.0% / 0.74 | 0.0003 |
| `base` | `new` | 0.165 | `15/16` 93.8% (95.2%) | 0.68 / 0.91 | `15/16` 93.8% (95.3%) | 0.68 / 0.91 | 93.8% / 0.68 | 0.0002 |
| `before/drift_random_10` | `current/1` | 0.537 | `13/16` 81.2% (81.4%) | 1.48 / 1.97 | `16/16` 100.0% (100.0%) | 4.95 / 0.16 | 100.0% / 5.18 | 1.4576 |
| `before/drift_random_10` | `current` | 0.188 | `16/16` 100.0% (91.7%) | 0.73 / 1.00 | `16/16` 100.0% (95.8%) | 0.84 / 0.83 | 100.0% / 0.84 | 0.0119 |
| `before/drift_random_10` | `new` | 0.172 | `15/16` 93.8% (94.2%) | 0.67 / 0.96 | `15/16` 93.8% (97.2%) | 0.80 / 0.64 | 93.8% / 0.80 | 0.0127 |
| `before/drift_common_10` | `current/1` | 1.506 | `1/16` **6.2%** (8.2%) | 1.51 / 16.39 | `16/16` 100.0% (99.9%) | 5.70 / 1.08 | 100.0% / 5.91 | 1.9655 |
| `before/drift_common_10` | `current` | 0.276 | `13/16` 81.2% (80.5%) | 0.76 / 2.04 | `16/16` 100.0% (98.5%) | 1.27 / 0.76 | 100.0% / 1.27 | 0.0669 |
| `before/drift_common_10` | `new` | 0.219 | `15/16` 93.8% (85.7%) | 0.70 / 1.54 | `16/16` **100.0%** (99.5%) | **1.22** / 0.51 | 100.0% / 1.23 | 0.0661 |
| `before/drift_jump` | `current/1` | 1.304 | `3/16` **18.8%** (22.5%) | 1.51 / 12.87 | `16/16` 100.0% (100.0%) | 5.54 / 0.82 | 100.0% / 5.76 | 1.8661 |
| `before/drift_jump` | `current` | 0.149 | `16/16` 100.0% (90.0%) | 0.76 / 0.59 | `16/16` 100.0% (97.7%) | 1.25 / 0.27 | 100.0% / 1.25 | 0.0830 |
| `before/drift_jump` | `new` | 0.146 | `15/16` 93.8% (94.7%) | 0.70 / 0.64 | `16/16` **100.0%** (98.3%) | **1.20** / 0.20 | 100.0% / 1.20 | 0.0808 |

### Stretched H₂O (`water`, $n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.987 | `16/16` 100.0% (92.0%) | 3.89 / 1.01 | `16/16` 100.0% (100.0%) | 8.65 / 0.20 | 100.0% / 9.11 | 3.8843 |
| `base` | `current` | 0.861 | `14/16` 87.5% (91.8%) | 2.82 / 1.42 | `14/16` 87.5% (91.9%) | 2.82 / 1.42 | 87.5% / 2.82 | 0.0015 |
| `base` | `new` | 0.802 | `14/16` 87.5% (94.9%) | 2.57 / 1.51 | `14/16` 87.5% (94.9%) | 2.57 / 1.51 | 87.5% / 2.57 | 0.0011 |
| `before/drift_random_10` | `current/1` | 1.466 | `14/16` 87.5% (84.0%) | 3.91 / 2.18 | `16/16` 100.0% (99.9%) | 8.64 / 0.44 | 100.0% / 9.10 | 3.8630 |
| `before/drift_random_10` | `current` | 0.929 | `13/16` 81.2% (89.5%) | 2.83 / 1.72 | `13/16` 81.2% (89.7%) | 2.85 / 1.69 | 81.2% / 2.85 | 0.0064 |
| `before/drift_random_10` | `new` | 0.728 | `14/16` 87.5% (94.9%) | 2.56 / 1.25 | `14/16` 87.5% (95.0%) | 2.58 / 1.23 | 87.5% / 2.58 | 0.0052 |
| `before/drift_common_10` | `current/1` | 2.462 | `8/16` **50.0%** (36.6%) | 3.92 / 5.97 | `15/16` 93.8% (98.4%) | 8.89 / 1.20 | 93.8% / 9.34 | 4.1457 |
| `before/drift_common_10` | `current` | 0.591 | `16/16` 100.0% (92.4%) | 2.82 / 0.69 | `16/16` 100.0% (93.2%) | 2.90 / 0.65 | 100.0% / 2.91 | 0.0303 |
| `before/drift_common_10` | `new` | 0.656 | `15/16` 93.8% (94.3%) | 2.59 / 1.00 | `15/16` **93.8%** (95.0%) | **2.66** / 0.95 | 93.8% / 2.66 | 0.0254 |
| `before/drift_jump` | `current/1` | 2.801 | `8/16` **50.0%** (49.0%) | 3.92 / 7.75 | `14/16` 87.5% (97.5%) | 8.84 / 1.53 | 93.8% / 9.29 | 4.0914 |
| `before/drift_jump` | `current` | 0.630 | `16/16` 100.0% (90.7%) | 2.83 / 0.76 | `16/16` 100.0% (91.7%) | 2.93 / 0.70 | 100.0% / 2.93 | 0.0382 |
| `before/drift_jump` | `new` | 0.770 | `15/16` 93.8% (94.7%) | 2.59 / 1.38 | `15/16` **93.8%** (95.5%) | **2.70** / 1.33 | 93.8% / 2.70 | 0.0370 |

## Key Findings & Honest Limits

1. **Archived `current/1` `standard` CIs collapse under drift, and post-hoc inflation cannot fix width**: Under `common_10` and `jump`, `current/1` `standard` coverage collapses to `0.0%` on BeH₂ (mean squared pull `61.5–105.2`), `6.2%–18.8%` on equilibrium H₂O, `23.4%–35.9%` on H₄, `50.0%` on stretched H₂O, and `50.0%–51.6%` on LiH. Adding $V_{\text{drift}}(0.10)$ post-hoc to `current/1` inflates interval widths 2×–7.6× (`0.96 -> 7.26` mHa on BeH₂, `3.92 -> 8.89` mHa on water) and still drops to `82.8%` (BeH₂) and `87.5%` (H₄ and water) under `drift_jump`.
2. **Both drift-aware planning AND the drift-aware CI are needed together**:
   - Drift-aware planning (`new`) drives baseline $V_{\text{drift}}$ down by **637×–8,001×** across all five systems, so `drift_aware` adds only **0.1%–6.0% width** under `base` while staying 1.14×–4.3× narrower than `current/1`'s `standard` CI.
   - Because `new` shrinks standard widths aggressively (e.g., `0.57` mHa on LiH, `0.70` mHa on equilibrium H₂O), `standard` intervals on `new` still under-cover under correlated `common_10` drift (`70.3%` empirical / `70.7%` conditional on LiH, pull `2.86`; `85.7%` conditional on equilibrium H₂O, pull `1.54`).
   - Adding the measurement-only endpoint $V_{\text{drift}}(0.10)$ term (`new` + `drift_aware`) yields **92.3%–99.9%** conditional coverage across all five systems on `before/drift_common_10` (empirical `92.2%–100.0%`; `94.6%–99.9%` conditional on `lih`, `h4`, `equilibrium`, and `water`) and **85.2%–99.0%** conditional coverage on `before/drift_jump` (empirical `87.5%–100.0%`; `95.3%–99.0%` conditional on `lih`, `h4`, `equilibrium`, and `water`), while keeping interval widths **strictly narrower than `current/1`'s uninflated `standard` interval in every single system and scenario**.
3. **Unmodeled gate-probe drift bias on BeH₂ (honest limit)**: Once the Epoch-2 spatial gate refresh probe properly sees the drifted readout `(alpha_end, beta_end)` while inverting with pre-drift calibration, BeH₂ — which has the tightest shot-noise width (`0.81` mHa) — experiences measurable unmodeled gate-fit bias under large readout drift. As a result, `new` + `drift_aware` falls slightly below nominal 95% on BeH₂ under `before/drift_common_10` (conditional `92.3%`, empirical `59/64 = 92.2%`, 95% Clopper-Pearson CI `[82.7%, 97.4%]`, pull `1.19`) and drops more noticeably under the unmodeled 10σ single-qubit doubling jump `before/drift_jump` (conditional `85.2%`, empirical `56/64 = 87.5%`, 95% Clopper-Pearson CI `[76.8%, 94.4%]`, pull `1.90`). This is an honest limitation of the endpoint-only $V_{\text{drift}}$ Jacobian (which differentiates the endpoint readout inversion but not the Epoch-2 gate-probe readout inversion); extending the drift Jacobian to include the gate-probe readout dependence is the natural next step if nominal 95% coverage is required on shot-noise-tight systems under extreme readout jumps. Even without that extension, `new` + `drift_aware` dramatically improves on `current/1` `standard` (`0.0%`, pull `105.2`) and `current/1` `drift_aware` (`82.8%` at 7.7× larger width).
4. **Self-diagnosing adaptive width & finite-$N$ variance**: On `new`, $V_{\text{drift}}$ evaluated at `p_obs` stays near zero under `base` (`0.0002–0.0052` mHa²) and activates automatically under real drift (`0.0003 -> 0.1192 -> 0.2508` mHa² on LiH). On stretched H₂O (`water`, $N=16$) under `base` and `before/drift_random_10`, empirical single-draw coverage is `14/16 = 87.5%` (Clopper-Pearson CI `[61.7%, 98.4%]`) while exact conditional coverage is `94.9%–95.0%`, reflecting finite-sample binomial variance at $N=16$.
5. **Loss prior (`full_prior`)**: Because the drift-aware planner already incorporates the orbital-loss prior ($\sigma_{\text{loss}} = 10^{-3}$), mean $V_{\text{loss}}$ on `new` is $\le 0.0066$ mHa² across all five systems, changing widths by $\le 1.2\%$ relative to `drift_aware`.

## Reproduce

CLI defaults match the committed record (`--start 9840 --n-mol 64 --n-water 16`). From a clean repository checkout:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.drift_interval_coverage \
  --systems beh2 lih h4 equilibrium water \
  --start 9840 --n-mol 64 --n-water 16 --jobs 4 \
  --part-dir /tmp/clifford_qc_coverage_parts_v3 \
  --output benchmarks/drift_interval_coverage.json
python -m pytest tests/test_drift_interval_coverage.py
```
