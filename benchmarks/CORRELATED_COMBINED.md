# Unified Drift-Aware Planner, Correlated Efficient Pilot, and Joint ZZ Probe on Correlated States

- **Runner**: [`benchmarks/correlated_combined.py`](file:///home/antigravity/gutama/clifford_qc/benchmarks/correlated_combined.py)
- **Record**: [`benchmarks/correlated_combined.json`](file:///home/antigravity/gutama/clifford_qc/benchmarks/correlated_combined.json)
- **Tests**: [`tests/test_correlated_combined.py`](file:///home/antigravity/gutama/clifford_qc/tests/test_correlated_combined.py) (`4 passed`)
- **Families**: Fresh disjoint seeds `9920–9959` ($N = 40$ per cohort, `4,000` total arm-scenario evaluations). Zero denominator failures (`0/4000`), zero pilot fallbacks (`0/2400`). Simulation only. Archived code and declarations are untouched.

## Architecture & Testbed

This study unifies all three methodological upgrades on genuinely multi-determinant correlated reference states (zero Hartree–Fock assumptions) under simultaneous **combined coherent ZZ + Z-biased gate faults** (from [`sccg_zz_stress.py`](file:///home/antigravity/gutama/clifford_qc/benchmarks/sccg_zz_stress.py)) and **before-pilot readout drift** (`base`, `before/drift_random_10`, `before/drift_common_10`, `before/drift_jump`, with all calibration collected before drift):

1. **Full-covariance correlated efficient pilot** (`CorrelatedPilot`, half-size `1.96M` vs archived `3.92M`): Unlike Hartree–Fock determinants, correlated states have non-zero cross-flip-mask covariances within a setting. `CorrelatedPilot` solves the exact full-covariance constrained generalized least-squares normal equations on $\mu = A_{\text{sec}}^\top \theta$ without assuming flip-mask block diagonalization, and in `drift/joint` uses the epoch-2 joint ZZ probe attenuation factors to clean pilot expectations before subspace selection (exact noiseless recovery verified to $< 10^{-7}$ in tests).
2. **Correlated drift- and loss-aware planner** (`CorrelatedDriftPlanner`): Extends the measurement-only readout-drift Jacobian (`2n + 1` columns, prior $\sigma_{\text{drift}} = 0.10$) and dephased orbital-loss Jacobian ($\sigma_{\text{loss}} = 10^{-3}$) to correlated states using `jump_probabilities` and observed pilot distributions (verified against exact finite differences and `jump_probabilities` to $10^{-6}$–$10^{-10}$ in tests), and jointly optimizes endpoint setting counts and pre-drift calibration shot count (`>= 320k`) inside the exact $16\text{M}$ total budget.
3. **Epoch-2 joint ZZ probe** (`160k` shots on $n = 8$, exact budget parity): Both epoch-2 `z_probe` and `joint_probe` are physically sampled through the **drifted** readout channel `truth_end` while inverting with pre-drift calibration (zero oracle leakage).

### Correlated Cohorts ($n = 8$, $B = 16\text{M}$ total shots)

| Cohort | Profile | Reference State | Estimator Mode | Exact Energy |
|---|---|---|---|---|
| `beh2_corr_q20_subspace` | Guadalupe | BeH₂ 80/20 correlated ($\sqrt{0.8}|{\text{HF}}\rangle + \sqrt{0.2}|D\rangle$) | $M = 5$ subspace ($\kappa_S = 9.0$) | `-15.564837 Ha` (1.37 mHa above FCI) |
| `hubbard4_u2_subspace` | Guadalupe | 4-site Hubbard $U = 2$ ground state (36 determinants) | $U = 4$, $M = 7$ subspace ($\kappa_S = 4.41$) | `-9.216503 t` (units: m$t$) |
| `beh2_corr_q50` | Guadalupe | BeH₂ 50/50 correlated ($\frac{1}{\sqrt{2}}(|{\text{HF}}\rangle + |D\rangle)$) | Direct energy | `-15.400001 Ha` |
| `beh2_corr_q50` | Boston | BeH₂ 50/50 correlated | Direct energy | `-15.400001 Ha` |
| `hubbard4` | Guadalupe | 4-site Hubbard $U = 4$ Mott ground state | Direct energy | `-9.206370 t` (units: m$t$) |

### Five-Arm Ablation Ladder (All Exactly `16,000,000` Shots)

- **`archived/none`**: `3.92M` uniform pilot, fixed `320k` calibration, uniform endpoint, no ZZ probe.
- **`archived/joint`**: `3.92M` uniform pilot, fixed `320k` calibration, uniform endpoint, `160k` joint ZZ probe.
- **`drift/none`**: `1.96M` correlated efficient pilot, drift-aware planner + auto calibration split, no ZZ probe.
- **`drift/joint`**: `1.96M` correlated efficient pilot, drift-aware planner + auto calibration split, `160k` joint ZZ probe (**proposed unified pipeline**).
- **`drift/oracle`**: `1.96M` correlated efficient pilot, drift-aware planner + auto calibration split, exact oracle ZZ log-attenuation (ceiling reference).

## Summary Results ($N = 40$, Families `9920–9959`)

Errors and interval widths are in **mHa** for BeH₂ cohorts and **m$t$** for 4-site Hubbard cohorts. Paired ratios show sampled MSE ratio with 95% bootstrap CI and family win count out of 40.

### 1. `beh2_corr_q20_subspace` (Guadalupe, M=5 Correlated Subspace, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal / Sel |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 4.145 | 0.823 | 3.149 | **0.525** | 0.494 | `0.407` [0.222, 0.705] (25/40) | `0.028` [0.017, 0.042] (40/40) | `1.128` [0.613, 1.973] | 95.0% / 95.0% (93.6%) | 2.10 / 1.53M / 0.053 |
| `before/drift_random_10` | 3.972 | 1.492 | 3.313 | **0.673** | 0.575 | `0.204` [0.087, 0.421] (33/40) | `0.041` [0.019, 0.070] (40/40) | `1.372` [0.555, 2.978] | 92.5% / 92.5% (92.3%) | 2.09 / 1.54M / 0.092 |
| `before/drift_common_10` | 7.422 | 4.145 | 3.423 | **0.529** | 0.554 | `0.016` [0.010, 0.025] (40/40) | `0.024` [0.014, 0.037] (40/40) | `0.912` [0.578, 1.551] | 97.5% / 97.5% (92.0%) | 2.04 / 1.48M / 0.264 |
| `before/drift_jump` | 9.991 | 7.531 | 3.739 | **0.841** | 0.813 | `0.012` [0.008, 0.018] (39/40) | `0.051` [0.030, 0.074] (40/40) | `1.070` [0.592, 1.923] | 77.5% / 77.5% (77.2%) | 2.02 / 1.47M / 0.595 |

*(Archived selection RMSE `sel`: `0.430`, `0.566`, `1.616`, `2.115 mHa` across the four scenarios — reduced **3.6×–8.1×** by the ZZ-cleaned half-size correlated pilot!)*

### 2. `hubbard4_u2_subspace` (Guadalupe, $U=2 \to U=4$ M=7 Correlated Subspace, m$t$)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal / Sel |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 11.972 | 3.001 | 7.243 | **2.495** | 2.104 | `0.692` [0.362, 1.250] (22/40) | `0.119` [0.066, 0.192] (38/40) | `1.406` [0.847, 2.341] | 85.0% / 85.0% (94.0%) | 7.83 / 1.29M / 0.156 |
| `before/drift_random_10` | 13.723 | 9.029 | 7.417 | **2.123** | 2.014 | `0.055` [0.031, 0.099] (35/40) | `0.082` [0.049, 0.123] (40/40) | `1.112` [0.594, 2.166] | 92.5% / 95.0% (93.9%) | 7.84 / 1.30M / 0.185 |
| `before/drift_common_10` | 42.490 | 32.030 | 7.796 | **2.203** | 2.365 | `0.005` [0.003, 0.007] (40/40) | `0.080` [0.046, 0.125] (38/40) | `0.868` [0.491, 1.505] | 90.0% / 90.0% (92.5%) | 8.01 / 1.21M / 0.221 |
| `before/drift_jump` | 57.587 | 46.649 | 8.795 | **2.701** | 2.810 | `0.003` [0.002, 0.005] (40/40) | `0.094` [0.057, 0.140] (39/40) | `0.924` [0.552, 1.460] | 80.0% / 80.0% (92.1%) | 8.03 / 1.21M / 0.439 |

### 3. `beh2_corr_q50` (Guadalupe, Direct Correlated Energy, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 0.508 | 0.231 | 0.342 | **0.161** | 0.145 | `0.486` [0.253, 0.847] (30/40) | `0.221` [0.111, 0.418] (33/40) | `1.239` [0.565, 2.530] | 92.5% / 92.5% (95.0%) | 0.60 / 0.70M |
| `before/drift_random_10` | 0.534 | 0.263 | 0.354 | **0.154** | 0.136 | `0.343` [0.209, 0.594] (28/40) | `0.189` [0.107, 0.361] (29/40) | `1.277` [0.753, 2.242] | 97.5% / 97.5% (94.8%) | 0.60 / 0.71M |
| `before/drift_common_10` | 0.763 | 0.389 | 0.353 | **0.166** | 0.178 | `0.182` [0.101, 0.310] (33/40) | `0.221` [0.115, 0.413] (34/40) | `0.869` [0.448, 1.623] | 92.5% / 92.5% (94.0%) | 0.61 / 0.71M |
| `before/drift_jump` | 1.100 | 0.735 | 0.372 | **0.201** | 0.136 | `0.075` [0.039, 0.138] (33/40) | `0.292` [0.150, 0.537] (28/40) | `2.179` [1.180, 3.787] | 85.0% / 85.0% (93.9%) | 0.61 / 0.71M |

### 4. `beh2_corr_q50` (Boston, Direct Correlated Energy, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 0.519 | 0.162 | 0.332 | **0.135** | 0.153 | `0.693` [0.350, 1.252] (23/40) | `0.165` [0.085, 0.308] (31/40) | `0.777` [0.361, 1.610] | 95.0% / 95.0% (94.5%) | 0.54 / 0.44M |
| `before/drift_random_10` | 0.536 | 0.214 | 0.298 | **0.143** | 0.157 | `0.444` [0.234, 0.864] (24/40) | `0.230` [0.120, 0.436] (29/40) | `0.829` [0.468, 1.442] | 95.0% / 95.0% (94.0%) | 0.54 / 0.44M |
| `before/drift_common_10` | 0.648 | 0.223 | 0.299 | **0.120** | 0.139 | `0.290` [0.143, 0.530] (28/40) | `0.161` [0.076, 0.316] (31/40) | `0.745` [0.341, 1.490] | 97.5% / 97.5% (94.2%) | 0.55 / 0.44M |
| `before/drift_jump` | 0.683 | 0.260 | 0.338 | **0.116** | 0.116 | `0.199` [0.114, 0.338] (29/40) | `0.118` [0.067, 0.203] (34/40) | `0.996` [0.657, 1.473] | 97.5% / 97.5% (94.0%) | 0.55 / 0.44M |

### 5. `hubbard4` (Guadalupe, $U=4$ Mott Ground State Direct Energy, m$t$)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 10.829 | 3.065 | 4.513 | **2.202** | 2.345 | `0.516` [0.258, 1.027] (25/40) | `0.238` [0.131, 0.431] (30/40) | `0.882` [0.466, 1.657] | 92.5% / 92.5% (93.7%) | 8.18 / 1.53M |
| `before/drift_random_10` | 14.188 | 9.447 | 4.898 | **2.061** | 2.351 | `0.048` [0.028, 0.082] (34/40) | `0.177` [0.106, 0.296] (30/40) | `0.768` [0.449, 1.369] | 95.0% / 95.0% (94.1%) | 8.14 / 1.54M |
| `before/drift_common_10` | 45.223 | 34.486 | 5.388 | **2.077** | 2.192 | `0.004` [0.003, 0.005] (40/40) | `0.149` [0.095, 0.235] (33/40) | `0.898` [0.454, 1.940] | 100.0% / 100.0% (93.8%) | 8.22 / 1.48M |
| `before/drift_jump` | 62.475 | 54.068 | 3.824 | **2.511** | 2.837 | `0.002` [0.001, 0.003] (40/40) | `0.431` [0.236, 0.733] (29/40) | `0.783` [0.467, 1.217] | 90.0% / 92.5% (84.5%) | 8.21 / 1.47M |

## Joint ZZ Probe Diagnostics Under Readout Drift

Because depth-64/128 probe cycles divide readout inversion shifts by circuit depth, epoch-2 joint ZZ probes remain accurate under readout drift:

| Profile | Scenario | Probe RMS Error | Mean Squared Pull |
|---|---|---:|---:|
| Guadalupe | `base` | `0.00014` | `1.01` |
| Guadalupe | `before/drift_random_10` | `0.00015` | `1.16` |
| Guadalupe | `before/drift_common_10` | `0.00015` | `1.20` |
| Guadalupe | `before/drift_jump` | `0.00023` | `3.39` |
| Boston | `base` / `rand10` / `common10` / `jump` | `0.00014` (all) | `1.06` / `1.04` / `1.16` / `1.22` |

## Key Findings & Honest Limits

1. **Both upgrades are strictly necessary under combined ZZ + drift**: Neither component alone survives combined faults. Under `before/drift_common_10`, `archived/joint` still suffers `4.15 mHa` (`0.0%` std cov) on `beh2_corr_q20_subspace` and `32.0–34.5 m`t (`0.0%` std cov) on the two Hubbard cohorts, while `drift/none` suffers `3.42 mHa` (`0.0%` cov) on `beh2_corr_q20_subspace` and `5.39–7.80 m`t (`7.5%–35.0%` cov) on Hubbard. Unifying all three (`drift/joint`) cuts MSE by **61×–278×** vs `archived/joint`, **6.7×–42×** vs `drift/none`, and **196×–476×** vs `archived/none` across those cohorts while restoring `90.0%–100.0%` coverage with narrower intervals (`2.04 mHa` vs `2.35/11.90 mHa`; `8.0–8.2 m`t vs `11.8–12.7 / 133–144 m`t).
2. **Matches the oracle ZZ ceiling in 19 of 20 cells**: The 95% bootstrap CI for `drift/joint / drift/oracle` contains `1.0` in 19/20 cells. The sole separation occurs on `beh2_corr_q50` Guadalupe `before/drift_jump` (`ratio = 2.18`, `[1.18, 3.79]`, `RMSE 0.201 vs 0.136 mHa`), where the 10σ single-qubit jump raises Guadalupe `probe_pull` to `3.39` (though `drift/joint` still cuts MSE `13.4×` vs `archived/joint` and `30×` vs `archived/none`).
3. **Subspace selection under 10σ `drift_jump` (honest limit)**: On `beh2_corr_q20_subspace` and `hubbard4_u2_subspace` under `before/drift_jump`, root coverage of `drift/joint` drops to `77.5%` and `80.0%` (identical to `drift/oracle`'s `77.5%` and `80.0%`) because the 10σ jump creates uncalibrated pilot direction error (`sel = 0.595 mHa` on a `2.02 mHa` width) not captured by the endpoint-only drift variance. Under the modeled 10% drift regimes (`base`, `drift_random_10`, `drift_common_10`), `drift/joint` holds `92.5%–97.5%` coverage on all BeH₂ cohorts and `85.0%–100.0%` (`cond 92.5%–94.1%`) on Hubbard.
4. **Full-covariance correlated pilot works out of the box**: `CorrelatedPilot` incurred `0/2400` fallbacks and cut subspace selection error `sel` by **3.6×–8.1×** on `beh2_corr_q20_subspace` and **1.3×–1.7×** on `hubbard4_u2_subspace` at half the archived pilot shots (`1.96M` vs `3.92M`).
