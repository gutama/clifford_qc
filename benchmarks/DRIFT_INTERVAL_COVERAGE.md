# Confidence Interval Coverage Under Readout Drift

- **Runner**: [`benchmarks/drift_interval_coverage.py`](file:///home/antigravity/gutama/clifford_qc/benchmarks/drift_interval_coverage.py)
- **Record**: [`benchmarks/drift_interval_coverage.json`](file:///home/antigravity/gutama/clifford_qc/benchmarks/drift_interval_coverage.json)
- **Tests**: [`tests/test_drift_interval_coverage.py`](file:///home/antigravity/gutama/clifford_qc/tests/test_drift_interval_coverage.py) (`3 passed`)
- **Families**: Fresh disjoint seeds `9840–9903` ($N = 64$) for `beh2`, `lih`, and `h4`; `9840–9855` ($N = 16$) for `equilibrium` and `water` (stretched H₂O). Total budget $B = 16\text{M}$ shots. Zero denominator failures (`0 / 2,688` arm-scenario evaluations). Simulation only.

## Interval Definitions (Strictly Measurement-Only)

For every family, scenario (`base`, `before/drift_random_10`, `before/drift_common_10`, `before/drift_jump`), and arm (`current/1`, `current`, `new`), we draw a fresh multinomial endpoint histogram `h_obs` from the true drifted distribution and construct three nested 95% normal confidence intervals ($\pm 1.959964 \sqrt{V}$) using **only observed data** (pre-drift calibration histogram, refreshed gate probes, observed endpoint histogram `h_obs`, and the planner's fixed priors $\sigma_{\text{drift}} = 0.10$ and $\sigma_{\text{loss}} = 10^{-3}$ — never true rates or true `exact_v`):

1. **`standard`**: $V_{\text{std}} = V_{\text{shot}} + V_{\text{reg}} + V_{\text{gate}}$ (matches [`sccg_core.interval_general`](file:///home/antigravity/gutama/clifford_qc/benchmarks/sccg_core.py) to $10^{-10}$, verified by unit test).
2. **`drift_aware`**: $V_{\text{drift-CI}} = V_{\text{std}} + V_{\text{drift}}(0.10)$, where $V_{\text{drift}}$ evaluates the local readout-drift Jacobian (`2n + 1` independent + common fractional perturbations) at the observed endpoint distribution `p_obs` and pre-drift calibrated $(\hat\alpha, \hat\beta)$ (matches finite differences to $10^{-4}$, verified by unit test).
3. **`full_prior`**: $V_{\text{full}} = V_{\text{std}} + V_{\text{drift}}(0.10) + V_{\text{loss}}(10^{-3})$, adding the orbital-loss prior variance at `p_obs`.

Both **empirical single-draw coverage** (hits/$N$ against the true ground root $E_0$) and **analytical conditional coverage** (`Cond.`, exact Gaussian coverage over endpoint shot noise given each family's realized calibration/pilot/drift bias) are reported, alongside mean full interval width (`W = 2 × half-width`, mHa) and mean squared pull $\mathbb{E}[(\hat E - E_0)^2 / V]$ (target $\approx 1.0$).

## Summary Results

### BeH₂ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.326 | `56/64` 87.5% (86.3%) | 0.96 / 1.83 | `64/64` 100.0% (100.0%) | 7.17 / 0.03 | 100.0% / 7.58 | 3.2882 |
| `base` | `current` | 0.217 | `61/64` 95.3% (93.2%) | 0.83 / 1.03 | `61/64` 95.3% (94.6%) | 0.88 / 0.92 | 95.3% / 0.89 | 0.0057 |
| `base` | `new` | 0.171 | `61/64` 95.3% (94.9%) | 0.79 / 0.71 | `62/64` 96.9% (96.2%) | 0.83 / 0.63 | 96.9% / 0.84 | 0.0051 |
| `before/drift_random_10` | `current/1` | 0.653 | `33/64` 51.6% (52.1%) | 0.96 / 7.11 | `64/64` 100.0% (100.0%) | 7.16 / 0.13 | 100.0% / 7.57 | 3.2793 |
| `before/drift_random_10` | `current` | 0.205 | `63/64` 98.4% (93.8%) | 0.83 / 0.94 | `63/64` 98.4% (95.4%) | 0.89 / 0.82 | 98.4% / 0.89 | 0.0066 |
| `before/drift_random_10` | `new` | 0.239 | `59/64` 92.2% (94.6%) | 0.79 / 1.33 | `59/64` 92.2% (96.1%) | 0.84 / 1.16 | 92.2% / 0.85 | 0.0059 |
| `before/drift_common_10` | `current/1` | 1.977 | `0/64` **0.0%** (0.0%) | 0.96 / 69.23 | `64/64` 100.0% (100.0%) | 7.23 / 1.15 | 100.0% / 7.63 | 3.3428 |
| `before/drift_common_10` | `current` | 0.266 | `57/64` 89.1% (91.7%) | 0.85 / 1.51 | `58/64` 90.6% (94.0%) | 0.92 / 1.27 | 92.2% / 0.93 | 0.0087 |
| `before/drift_common_10` | `new` | 0.204 | `60/64` 93.8% (94.4%) | 0.80 / 1.06 | `62/64` **96.9%** (96.4%) | **0.88** / 0.88 | 96.9% / 0.88 | 0.0079 |
| `before/drift_jump` | `current/1` | 2.510 | `0/64` **0.0%** (0.0%) | 0.96 / 113.29 | `52/64` 81.2% (80.6%) | 7.26 / 1.84 | 84.4% / 7.66 | 3.3702 |
| `before/drift_jump` | `current` | 0.262 | `57/64` 89.1% (87.4%) | 0.84 / 1.58 | `59/64` 92.2% (91.8%) | 0.97 / 1.21 | 92.2% / 0.98 | 0.0156 |
| `before/drift_jump` | `new` | 0.251 | `57/64` 89.1% (88.5%) | 0.80 / 1.56 | `59/64` **92.2%** (93.1%) | **0.93** / 1.17 | 93.8% / 0.94 | 0.0151 |

### LiH ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.647 | `61/64` 95.3% (95.0%) | 2.36 / 1.11 | `64/64` 100.0% (100.0%) | 4.08 / 0.37 | 100.0% / 4.29 | 0.7077 |
| `base` | `current` | 0.176 | `60/64` 93.8% (91.4%) | 0.59 / 1.30 | `60/64` 93.8% (91.8%) | 0.60 / 1.26 | 93.8% / 0.60 | 0.0004 |
| `base` | `new` | 0.152 | `61/64` 95.3% (94.8%) | 0.54 / 1.14 | `61/64` 95.3% (95.2%) | 0.55 / 1.11 | 95.3% / 0.55 | 0.0004 |
| `before/drift_random_10` | `current/1` | 0.766 | `56/64` 87.5% (87.8%) | 2.36 / 1.70 | `64/64` 100.0% (100.0%) | 4.14 / 0.50 | 100.0% / 4.35 | 0.7502 |
| `before/drift_random_10` | `current` | 0.189 | `55/64` 85.9% (88.2%) | 0.59 / 1.65 | `61/64` 95.3% (97.8%) | 0.87 / 0.80 | 95.3% / 0.88 | 0.0295 |
| `before/drift_random_10` | `new` | 0.159 | `58/64` 90.6% (90.9%) | 0.55 / 1.34 | `63/64` 98.4% (98.5%) | 0.83 / 0.58 | 98.4% / 0.84 | 0.0288 |
| `before/drift_common_10` | `current/1` | 1.318 | `28/64` **43.8%** (46.6%) | 2.36 / 5.48 | `64/64` 100.0% (100.0%) | 4.97 / 1.08 | 100.0% / 5.15 | 1.2310 |
| `before/drift_common_10` | `current` | 0.322 | `34/64` 53.1% (59.6%) | 0.62 / 4.39 | `64/64` 100.0% (99.6%) | 1.49 / 0.73 | 100.0% / 1.50 | 0.1191 |
| `before/drift_common_10` | `new` | 0.265 | `48/64` **75.0%** (69.6%) | 0.57 / 3.12 | `64/64` **100.0%** (100.0%) | **1.47** / 0.50 | 100.0% / 1.48 | 0.1196 |
| `before/drift_jump` | `current/1` | 1.330 | `33/64` **51.6%** (48.4%) | 2.36 / 5.42 | `64/64` 100.0% (99.9%) | 5.04 / 1.00 | 100.0% / 5.22 | 1.3198 |
| `before/drift_jump` | `current` | 0.216 | `57/64` 89.1% (87.5%) | 0.63 / 1.63 | `62/64` 96.9% (97.7%) | 1.68 / 0.65 | 96.9% / 1.70 | 0.2506 |
| `before/drift_jump` | `new` | 0.153 | `61/64` 95.3% (94.4%) | 0.58 / 1.12 | `64/64` **100.0%** (99.5%) | **1.66** / 0.30 | 100.0% / 1.68 | 0.2505 |

### H₄ ($n=8$, $N=64$, families `9840–9903`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.742 | `61/64` 95.3% (91.3%) | 2.95 / 0.97 | `64/64` 100.0% (100.0%) | 6.72 / 0.19 | 100.0% / 7.08 | 2.3755 |
| `base` | `current` | 0.517 | `61/64` 95.3% (92.1%) | 2.09 / 0.95 | `61/64` 95.3% (92.1%) | 2.09 / 0.95 | 95.3% / 2.09 | 0.0004 |
| `base` | `new` | 0.554 | `59/64` 92.2% (94.7%) | 1.92 / 1.28 | `59/64` 92.2% (94.7%) | 1.92 / 1.27 | 92.2% / 1.92 | 0.0005 |
| `before/drift_random_10` | `current/1` | 1.088 | `53/64` 82.8% (86.8%) | 2.95 / 2.08 | `64/64` 100.0% (99.9%) | 6.69 / 0.41 | 100.0% / 7.06 | 2.3507 |
| `before/drift_random_10` | `current` | 0.626 | `57/64` 89.1% (92.9%) | 2.09 / 1.39 | `57/64` 89.1% (93.0%) | 2.10 / 1.38 | 89.1% / 2.10 | 0.0018 |
| `before/drift_random_10` | `new` | 0.443 | `62/64` 96.9% (94.8%) | 1.92 / 0.82 | `62/64` 96.9% (94.8%) | 1.92 / 0.81 | 96.9% / 1.92 | 0.0016 |
| `before/drift_common_10` | `current/1` | 1.934 | `25/64` **39.1%** (32.8%) | 2.97 / 6.57 | `63/64` 98.4% (97.8%) | 6.81 / 1.26 | 98.4% / 7.16 | 2.4465 |
| `before/drift_common_10` | `current` | 0.502 | `60/64` 93.8% (91.4%) | 2.10 / 0.88 | `60/64` 93.8% (91.8%) | 2.13 / 0.86 | 93.8% / 2.13 | 0.0086 |
| `before/drift_common_10` | `new` | 0.467 | `61/64` 95.3% (94.3%) | 1.93 / 0.90 | `61/64` **95.3%** (94.7%) | **1.96** / 0.88 | 95.3% / 1.96 | 0.0080 |
| `before/drift_jump` | `current/1` | 2.693 | `23/64` **35.9%** (28.7%) | 2.98 / 12.52 | `53/64` 82.8% (85.9%) | 6.87 / 2.38 | 84.4% / 7.23 | 2.4969 |
| `before/drift_jump` | `current` | 0.622 | `57/64` 89.1% (91.5%) | 2.11 / 1.31 | `57/64` 89.1% (92.3%) | 2.17 / 1.25 | 89.1% / 2.18 | 0.0174 |
| `before/drift_jump` | `new` | 0.489 | `60/64` 93.8% (94.5%) | 1.94 / 0.98 | `61/64` **95.3%** (95.2%) | **2.00** / 0.93 | 95.3% / 2.00 | 0.0174 |

### Equilibrium H₂O ($n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 0.439 | `14/16` 87.5% (91.1%) | 1.49 / 1.05 | `16/16` 100.0% (100.0%) | 4.91 / 0.12 | 100.0% / 5.15 | 1.4232 |
| `base` | `current` | 0.230 | `14/16` 87.5% (91.6%) | 0.73 / 1.49 | `14/16` 87.5% (91.7%) | 0.74 / 1.48 | 87.5% / 0.74 | 0.0003 |
| `base` | `new` | 0.219 | `13/16` 81.2% (94.0%) | 0.67 / 1.63 | `13/16` 81.2% (94.1%) | 0.68 / 1.63 | 81.2% / 0.68 | 0.0001 |
| `before/drift_random_10` | `current/1` | 0.608 | `13/16` 81.2% (80.8%) | 1.48 / 2.38 | `16/16` 100.0% (100.0%) | 4.96 / 0.21 | 100.0% / 5.19 | 1.4644 |
| `before/drift_random_10` | `current` | 0.231 | `14/16` 87.5% (89.8%) | 0.73 / 1.50 | `16/16` 100.0% (93.8%) | 0.85 / 1.12 | 100.0% / 0.85 | 0.0126 |
| `before/drift_random_10` | `new` | 0.207 | `14/16` 87.5% (92.4%) | 0.67 / 1.41 | `15/16` 93.8% (96.4%) | 0.80 / 1.06 | 93.8% / 0.80 | 0.0129 |
| `before/drift_common_10` | `current/1` | 1.387 | `2/16` **12.5%** (7.4%) | 1.51 / 13.81 | `16/16` 100.0% (99.9%) | 5.72 / 0.91 | 100.0% / 5.93 | 1.9779 |
| `before/drift_common_10` | `current` | 0.285 | `14/16` 87.5% (79.1%) | 0.76 / 2.19 | `15/16` 93.8% (98.2%) | 1.27 / 0.82 | 93.8% / 1.28 | 0.0686 |
| `before/drift_common_10` | `new` | 0.274 | `14/16` 87.5% (83.5%) | 0.70 / 2.36 | `15/16` **93.8%** (99.3%) | **1.22** / 0.77 | 93.8% / 1.23 | 0.0664 |
| `before/drift_jump` | `current/1` | 1.335 | `2/16` **12.5%** (21.7%) | 1.51 / 13.41 | `16/16` 100.0% (100.0%) | 5.54 / 0.88 | 100.0% / 5.76 | 1.8650 |
| `before/drift_jump` | `current` | 0.247 | `15/16` 93.8% (88.3%) | 0.76 / 1.63 | `15/16` 93.8% (97.0%) | 1.24 / 1.06 | 93.8% / 1.25 | 0.0817 |
| `before/drift_jump` | `new` | 0.152 | `16/16` 100.0% (93.3%) | 0.70 / 0.76 | `16/16` **100.0%** (98.2%) | **1.19** / 0.49 | 100.0% / 1.20 | 0.0806 |

### Stretched H₂O (`water`, $n=10$, $N=16$, families `9840–9855`)

| Scenario | Arm | RMSE | `standard` Cov (Cond) | `standard` W / Pull | `drift_aware` Cov (Cond) | `drift_aware` W / Pull | `full_prior` Cov / W | $V_{\text{drift}}$ (mHa²) |
|---|---|---:|---|---:|---|---:|---|---:|
| `base` | `current/1` | 1.230 | `15/16` 93.8% (92.0%) | 3.89 / 1.54 | `16/16` 100.0% (100.0%) | 8.59 / 0.32 | 100.0% / 9.05 | 3.8154 |
| `base` | `current` | 0.869 | `16/16` 100.0% (91.8%) | 2.81 / 1.47 | `16/16` 100.0% (91.8%) | 2.82 / 1.46 | 100.0% / 2.82 | 0.0012 |
| `base` | `new` | 0.674 | `15/16` 93.8% (94.8%) | 2.57 / 1.04 | `15/16` 93.8% (94.8%) | 2.57 / 1.03 | 93.8% / 2.57 | 0.0013 |
| `before/drift_random_10` | `current/1` | 1.546 | `13/16` 81.2% (83.8%) | 3.91 / 2.37 | `16/16` 100.0% (99.9%) | 8.63 / 0.49 | 100.0% / 9.09 | 3.8539 |
| `before/drift_random_10` | `current` | 0.618 | `16/16` 100.0% (89.7%) | 2.83 / 0.73 | `16/16` 100.0% (89.9%) | 2.84 / 0.72 | 100.0% / 2.84 | 0.0055 |
| `before/drift_random_10` | `new` | 0.654 | `15/16` 93.8% (94.7%) | 2.56 / 1.01 | `15/16` 93.8% (94.9%) | 2.57 / 1.01 | 93.8% / 2.58 | 0.0058 |
| `before/drift_common_10` | `current/1` | 2.517 | `5/16` **31.2%** (35.0%) | 3.92 / 6.25 | `15/16` 93.8% (98.2%) | 8.88 / 1.24 | 100.0% / 9.33 | 4.1389 |
| `before/drift_common_10` | `current` | 0.703 | `15/16` 93.8% (92.2%) | 2.82 / 0.95 | `15/16` 93.8% (93.0%) | 2.90 / 0.91 | 93.8% / 2.90 | 0.0286 |
| `before/drift_common_10` | `new` | 0.745 | `13/16` **81.2%** (93.7%) | 2.58 / 1.29 | `16/16` **100.0%** (94.5%) | **2.67** / 1.21 | 100.0% / 2.67 | 0.0306 |
| `before/drift_jump` | `current/1` | 2.426 | `7/16` **43.8%** (47.2%) | 3.92 / 5.85 | `16/16` 100.0% (97.2%) | 8.90 / 1.14 | 100.0% / 9.34 | 4.1608 |
| `before/drift_jump` | `current` | 0.930 | `15/16` 93.8% (90.5%) | 2.82 / 1.67 | `15/16` 93.8% (91.6%) | 2.92 / 1.55 | 93.8% / 2.92 | 0.0379 |
| `before/drift_jump` | `new` | 0.487 | `16/16` 100.0% (94.3%) | 2.59 / 0.53 | `16/16` **100.0%** (95.2%) | **2.70** / 0.48 | 100.0% / 2.71 | 0.0405 |

## Key Findings & Honest Limits

1. **Archived `current/1` `standard` CIs collapse under drift, and post-hoc inflation cannot fix width**: Under `common_10` and `jump`, `current/1` `standard` coverage collapses to `0.0%` on BeH₂ (mean squared pull `69–113`), `12.5%` on equilibrium H₂O, `31–44%` on stretched H₂O, `36–39%` on H₄, and `44–52%` on LiH. Adding $V_{\text{drift}}(0.10)$ post-hoc to `current/1` inflates interval widths 2×–7.5× (`0.96 -> 7.26 mHa` on BeH₂, `3.92 -> 8.90 mHa` on water) and still drops to `81.2%` (BeH₂) and `82.8%` (H₄) under `drift_jump`.
2. **Both drift-aware planning AND the drift-aware CI are needed together**:
   - Drift-aware planning (`new`) drives baseline $V_{\text{drift}}$ down by **200×–14,000×** across all five systems, so `drift_aware` adds only **0%–5% width** under `base` while staying 1.15×–4.3× narrower than `current/1`'s `standard` CI.
   - However, because `new` shrinks standard widths so aggressively (e.g., `0.57 mHa` on LiH, `0.70 mHa` on equilibrium H₂O), `standard` intervals on `new` still under-cover under correlated `common_10` drift (`75.0%` empirical / `69.6%` conditional on LiH, pull `3.12`; `83.5%` conditional on equilibrium H₂O, pull `2.36`).
   - Adding the measurement-only $V_{\text{drift}}(0.10)$ term (`new` + `drift_aware`) restores conditional coverage to **94.5%–100.0%** on `common_10` and **93.1%–99.5%** on `jump` across all five systems, with widths that remain **narrower than `current/1`'s uninflated `standard` interval in every single system and scenario**.
3. **Self-diagnosing adaptive width**: On `new`, $V_{\text{drift}}$ evaluated at the observed endpoint distribution `p_obs` stays near zero when there is no drift (`0.0001–0.0051 mHa²`), and automatically activates when real drift moves the observed frequencies off the planner's drift-null manifold (`0.0004 -> 0.1196 -> 0.2505 mHa²` on LiH).
4. **Honest limits**: Under a 10σ single-qubit doubling jump (`before/drift_jump`) on BeH₂, `new` + `drift_aware` attains `92.2%` empirical (`59/64`, 95% Clopper-Pearson CI `[82.7%, 97.4%]`, conditional `93.1%`, pull `1.17`) — slightly below nominal 95% because the realized perturbation is 10× the 10% prior, though still dramatically better than `current/1` `standard` (`0.0%`) or `current/1` `drift_aware` (`81.2%` at 7.8× larger width). On equilibrium H₂O `base` ($N=16$), the empirical single-draw count is `13/16 = 81.2%` (Clopper-Pearson CI `[54.4%, 96.0%]`) while the exact conditional coverage is `94.1%`, reflecting finite-sample binomial variance at $N=16$.
5. **Loss prior (`full_prior`)**: Because the drift-aware planner already incorporates the orbital-loss prior ($\sigma_{\text{loss}} = 10^{-3}$), $V_{\text{loss}}$ on `new` is $\le 0.0066\text{ mHa}^2$, changing widths by $< 1\%$ relative to `drift_aware`.
