# Unified Drift-Aware Planner, Correlated Efficient Pilot, and Joint ZZ Probe on Correlated States

- **Runner**: [`correlated_combined.py`](correlated_combined.py)
- **Record**: [`correlated_combined.json`](correlated_combined.json) (`schema_version = "correlated_combined_v2"`, `calibration_timing = "pre_drift_locked"`)
- **Tests**: [`../tests/test_correlated_combined.py`](../tests/test_correlated_combined.py) (`7 passed`, including post-drift invariance causality test, exact metadata check, and versioned checkpoint validation)
- **Families**: Corrected rerun on families `9920–9959` ($N = 40$ per cohort, `4,000` total arm-scenario evaluations; disjoint from earlier studies `[0, 9919]`, rerun on the same families after fixing pre-drift calibration timing and open-chain Hubbard boundary conditions from `3b085eb`, so these results are a corrected rerun rather than fresh confirmatory draws). Zero denominator failures (`0/4000`), zero pilot fallbacks (`0/2400`). Simulation only. Archived code and declarations are untouched.

## Architecture & Testbed

This study unifies all three methodological upgrades on genuinely multi-determinant correlated reference states (zero Hartree–Fock assumptions) under simultaneous **combined coherent ZZ + Z-biased gate faults** (from [`sccg_zz_stress.py`](sccg_zz_stress.py)) and **before-pilot readout drift** (`base`, `before/drift_random_10`, `before/drift_common_10`, `before/drift_jump`), enforcing **strictly causal Epoch-1 pre-drift calibration**:

1. **Strictly causal Epoch-1 pre-drift calibration lock (`pre_drift_locked`)**: Before any readout drift occurs, Epoch 1 collects the initial `320k` readout register and an `80k` early gate probe on the pre-drift channel `truth_cal`. `choose_pre_drift_calibration` sizes the pre-drift calibration budget ($N_{\text{cal}} \ge 320{,}000$) using **only** Epoch-1 data, a state-agnostic uniform spin-sector centroid, and a classical reference target (zero post-drift information and zero knowledge of the unknown state $\psi$), and immediately draws all $N_{\text{cal}}$ calibration shots from `truth_cal` before drift starts. In Epoch 2 (post-drift), $N_{\text{cal}}$ is locked so the planner never goes back in time; invariance of pre-drift spending and pre-drift register histograms to post-drift changes is verified by `test_pre_drift_calibration_invariant_to_post_drift_data`.
2. **Full-covariance correlated efficient pilot (`CorrelatedPilot`, half-size `1.96M` vs archived `3.92M`)**: Unlike Hartree–Fock determinants, correlated states have non-zero cross-flip-mask covariances within a setting. `CorrelatedPilot` solves the exact full-covariance constrained generalized least-squares normal equations on $\mu = A_{\text{sec}}^\top \theta$ without assuming flip-mask block diagonalization, and in `drift/joint` uses the Epoch-2 joint ZZ probe attenuation factors to clean pilot expectations before subspace selection (exact noiseless recovery verified to $< 10^{-7}$ in tests).
3. **Correlated drift- and loss-aware endpoint planner (`CorrelatedDriftPlanner`)**: Extends the measurement-only readout-drift Jacobian (`2n + 1` columns, prior $\sigma_{\text{drift}} = 0.10$) and dephased orbital-loss Jacobian ($\sigma_{\text{loss}} = 10^{-3}$) to correlated states using `jump_probabilities` and observed pilot distributions (verified against exact finite differences and `jump_probabilities` to $10^{-6}$–$10^{-10}$ in tests), and optimizes endpoint reader weights and Neyman counts over the remaining `pool - N_cal` shots inside the exact `16,000,000`-shot total budget.
4. **Epoch-2 joint ZZ probe (`160k` shots on $n = 8$, exact budget parity)**: Both Epoch-2 `z_probe` (`480k`) and `joint_probe` (`160k`) are physically sampled through the **drifted** readout channel `truth_end` while inverting with the locked Epoch-1 pre-drift calibration (zero oracle leakage).

### Correlated Cohorts ($n = 8$, $B = 16\text{M}$ total shots)

All cohort metadata below is generated directly from `benchmarks/correlated_combined.json` (verified against the Hamiltonian definitions by `test_case_metadata_matches_hamiltonians`). Both Hubbard cohorts (`hubbard4_u2_subspace` and `hubbard4`) use consistent **open-chain** boundary conditions (`periodic=False`) for both the $U=2$ reference state and the $U=4$ target Hamiltonian.

| Cohort | Profile | Reference State (# dets) | Boundary Conditions | Estimator Mode | Reference $\langle\psi|H|\psi\rangle$ | Exact Target Energy |
|---|---|---|---|---|---:|---:|
| `beh2_corr_q20_subspace` | Guadalupe | BeH₂ 80/20 ($\sqrt{0.8}|{\text{HF}}\rangle + \sqrt{0.2}|D\rangle$) (2) | `molecular` | $M = 5$ subspace ($\kappa_S = 9.00$) | `-15.437924` Ha | `-15.564837` Ha |
| `hubbard4_u2_subspace` | Guadalupe | 4-site open-chain Hubbard $U = 2$ ground state (36) | `open` | $M = 7$ subspace ($\kappa_S = 4.29$) | `-9.659281` $t$ | `-9.881509` $t$ |
| `beh2_corr_q50` | Guadalupe | BeH₂ 50/50 ($\frac{1}{\sqrt{2}}(|{\text{HF}}\rangle + |D\rangle)$) (2) | `molecular` | Direct energy | `-15.204861` Ha | `-15.204861` Ha |
| `beh2_corr_q50` | Boston | BeH₂ 50/50 ($\frac{1}{\sqrt{2}}(|{\text{HF}}\rangle + |D\rangle)$) (2) | `molecular` | Direct energy | `-15.204861` Ha | `-15.204861` Ha |
| `hubbard4` | Guadalupe | 4-site open-chain Hubbard $U = 4$ Mott ground state (36) | `open` | Direct energy | `-9.953145` $t$ | `-9.953145` $t$ |

### Five-Arm Ablation Ladder (All Exactly `16,000,000` Shots)

- **`archived/none`**: `3.92M` uniform pilot, fixed `320k` pre-drift calibration, uniform endpoint, no ZZ probe.
- **`archived/joint`**: `3.92M` uniform pilot, fixed `320k` pre-drift calibration, uniform endpoint, `160k` Epoch-2 joint ZZ probe.
- **`drift/none`**: `1.96M` correlated efficient pilot, strictly causal Epoch-1 pre-drift calibration + drift-aware endpoint planner, no ZZ probe.
- **`drift/joint`**: `1.96M` correlated efficient pilot, strictly causal Epoch-1 pre-drift calibration + drift-aware endpoint planner, `160k` Epoch-2 joint ZZ probe (**proposed unified pipeline**).
- **`drift/oracle`**: `1.96M` correlated efficient pilot, strictly causal Epoch-1 pre-drift calibration + drift-aware endpoint planner, exact oracle ZZ log-attenuation (simulation diagnostic).

## Summary Results ($N = 40$, Families `9920–9959`)

Errors and interval widths are in **mHa** for BeH₂ cohorts and **m$t$** for open-chain 4-site Hubbard cohorts. Paired ratios show sampled MSE ratio with 95% bootstrap CI and family win count out of 40. Notice that mean pre-drift calibration `Cal` is identical across all four drift scenarios within each cohort, confirming the strictly causal Epoch-1 calibration lock.

### 1. `beh2_corr_q20_subspace` (Guadalupe, $M=5$ Correlated Subspace, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal / Sel |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 3.815 | 0.777 | 3.178 | **0.642** | 0.594 | `0.681` [0.358, 1.273] (22/40) | `0.041` [0.025, 0.063] (39/40) | `1.167` [0.761, 1.811] | 87.5% / 87.5% (94.0%) | 2.14 / 1.12M / 0.052 |
| `before/drift_random_10` | 4.082 | 1.476 | 2.979 | **0.523** | 0.673 | `0.125` [0.071, 0.227] (33/40) | `0.031` [0.018, 0.049] (39/40) | `0.603` [0.341, 1.076] | 97.5% / 97.5% (93.4%) | 2.13 / 1.12M / 0.099 |
| `before/drift_common_10` | 7.343 | 4.325 | 3.321 | **0.563** | 0.547 | `0.017` [0.012, 0.023] (40/40) | `0.029` [0.019, 0.041] (40/40) | `1.061` [0.594, 2.045] | 95.0% / 95.0% (92.9%) | 2.08 / 1.12M / 0.254 |
| `before/drift_jump` | 10.024 | 7.690 | 3.755 | **0.821** | 0.936 | `0.011` [0.007, 0.018] (40/40) | `0.048` [0.028, 0.071] (40/40) | `0.769` [0.474, 1.153] | 77.5% / 77.5% (80.4%) | 2.05 / 1.12M / 0.584 |

*(Archived selection RMSE `sel`: `0.430`, `0.566`, `1.616`, `2.115 mHa` across the four scenarios — reduced **3.6×–8.3×** by the ZZ-cleaned half-size correlated pilot.)*

### 2. `hubbard4_u2_subspace` (Guadalupe, Open-Chain $U=2 \to U=4$ $M=7$ Correlated Subspace, m$t$)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal / Sel |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 14.710 | 3.893 | 9.158 | **1.992** | 2.107 | `0.262` [0.161, 0.424] (30/40) | `0.047` [0.028, 0.078] (39/40) | `0.893` [0.507, 1.546] | 97.5% / 97.5% (93.9%) | 8.68 / 0.57M / 0.179 |
| `before/drift_random_10` | 16.882 | 9.038 | 9.488 | **2.580** | 2.135 | `0.081` [0.044, 0.153] (30/40) | `0.074` [0.046, 0.113] (38/40) | `1.461` [0.915, 2.436] | 92.5% / 92.5% (92.5%) | 8.62 / 0.57M / 0.193 |
| `before/drift_common_10` | 50.154 | 36.875 | 8.836 | **2.655** | 2.259 | `0.005` [0.003, 0.008] (40/40) | `0.090` [0.045, 0.164] (35/40) | `1.382` [0.724, 2.445] | 95.0% / 95.0% (92.6%) | 8.82 / 0.57M / 0.199 |
| `before/drift_jump` | 67.009 | 51.722 | 10.562 | **2.752** | 2.661 | `0.003` [0.002, 0.004] (40/40) | `0.068` [0.046, 0.093] (39/40) | `1.070` [0.703, 1.698] | 90.0% / 92.5% (89.9%) | 8.82 / 0.57M / 0.577 |

*(Archived selection RMSE `sel`: `0.197`, `0.252`, `0.150`, `0.368` m$t$ across the four scenarios.)*

### 3. `beh2_corr_q50` (Guadalupe, Direct Correlated Energy, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 0.527 | 0.180 | 0.342 | **0.147** | 0.193 | `0.667` [0.361, 1.176] (23/40) | `0.185` [0.110, 0.290] (34/40) | `0.579` [0.314, 1.051] | 97.5% / 97.5% (94.8%) | 0.61 / 1.12M |
| `before/drift_random_10` | 0.542 | 0.215 | 0.352 | **0.166** | 0.167 | `0.595` [0.366, 0.974] (28/40) | `0.223` [0.135, 0.365] (29/40) | `0.991` [0.563, 1.855] | 95.0% / 95.0% (94.3%) | 0.61 / 1.12M |
| `before/drift_common_10` | 0.716 | 0.392 | 0.317 | **0.159** | 0.140 | `0.164` [0.099, 0.250] (37/40) | `0.250` [0.136, 0.472] (27/40) | `1.289` [0.697, 2.447] | 95.0% / 95.0% (94.0%) | 0.61 / 1.12M |
| `before/drift_jump` | 1.038 | 0.675 | 0.401 | **0.136** | 0.204 | `0.041` [0.025, 0.067] (36/40) | `0.116` [0.064, 0.204] (30/40) | `0.448` [0.249, 0.786] | 97.5% / 97.5% (93.2%) | 0.61 / 1.12M |

### 4. `beh2_corr_q50` (Boston, Direct Correlated Energy, mHa)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 0.518 | 0.184 | 0.308 | **0.153** | 0.144 | `0.693` [0.373, 1.335] (19/40) | `0.249` [0.160, 0.372] (33/40) | `1.134` [0.684, 1.982] | 87.5% / 87.5% (94.6%) | 0.55 / 0.69M |
| `before/drift_random_10` | 0.514 | 0.196 | 0.314 | **0.158** | 0.134 | `0.647` [0.363, 1.261] (17/40) | `0.252` [0.138, 0.449] (30/40) | `1.391` [0.689, 2.974] | 92.5% / 92.5% (94.1%) | 0.55 / 0.69M |
| `before/drift_common_10` | 0.612 | 0.207 | 0.323 | **0.140** | 0.138 | `0.459` [0.282, 0.711] (29/40) | `0.189` [0.109, 0.327] (31/40) | `1.030` [0.576, 1.784] | 92.5% / 92.5% (94.2%) | 0.55 / 0.69M |
| `before/drift_jump` | 0.625 | 0.281 | 0.308 | **0.160** | 0.163 | `0.325` [0.183, 0.568] (32/40) | `0.270` [0.144, 0.501] (27/40) | `0.959` [0.551, 1.596] | 85.0% / 85.0% (94.0%) | 0.55 / 0.69M |

### 5. `hubbard4` (Guadalupe, Open-Chain $U=4$ Mott Ground State Direct Energy, m$t$)

| Scenario | `arch/none` | `arch/joint` | `drift/none` | **`drift/joint`** | `drift/oracle` | `d/j ÷ arch/j` [95% CI] | `d/j ÷ drift/n` [95% CI] | `d/j ÷ oracle` [95% CI] | `d/j` Cov (`std`/`dr`, Cond) | `d/j` W / Cal |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| `base` | 11.945 | 3.779 | 4.337 | **1.987** | 2.163 | `0.277` [0.171, 0.448] (28/40) | `0.210` [0.132, 0.332] (30/40) | `0.844` [0.490, 1.512] | 100.0% / 100.0% (94.0%) | 8.44 / 0.57M |
| `before/drift_random_10` | 14.189 | 8.713 | 4.117 | **2.844** | 2.184 | `0.107` [0.057, 0.199] (31/40) | `0.477` [0.255, 0.865] (28/40) | `1.696` [0.951, 3.028] | 87.5% / 87.5% (92.9%) | 8.46 / 0.57M |
| `before/drift_common_10` | 44.695 | 35.916 | 3.991 | **1.811** | 2.442 | `0.003` [0.001, 0.004] (40/40) | `0.206` [0.110, 0.360] (26/40) | `0.550` [0.317, 0.999] | 95.0% / 95.0% (93.5%) | 8.50 / 0.57M |
| `before/drift_jump` | 62.332 | 53.221 | 3.778 | **2.197** | 2.363 | `0.002` [0.001, 0.003] (40/40) | `0.338` [0.177, 0.631] (28/40) | `0.864` [0.497, 1.530] | 95.0% / 97.5% (85.8%) | 8.52 / 0.57M |

## Joint ZZ Probe Diagnostics Under Readout Drift

Because depth-64/128 probe cycles divide readout inversion shifts by circuit depth, Epoch-2 joint ZZ probes remain accurate under modeled 10% readout drift, with elevated pull under the unmodeled 10σ single-qubit `drift_jump` on Guadalupe:

| Profile (Representative Cohort) | Scenario | Probe RMS Error | Mean Squared Pull |
|---|---|---:|---:|
| Guadalupe (`beh2_corr_q20_subspace`) | `base` | `0.00014` | `1.01` |
| Guadalupe (`beh2_corr_q20_subspace`) | `before/drift_random_10` | `0.00015` | `1.18` |
| Guadalupe (`beh2_corr_q20_subspace`) | `before/drift_common_10` | `0.00015` | `1.22` |
| Guadalupe (`beh2_corr_q20_subspace`) | `before/drift_jump` | `0.00024` | `3.62` |
| Guadalupe (`hubbard4`) | `base` | `0.00014` | `1.00` |
| Guadalupe (`hubbard4`) | `before/drift_random_10` | `0.00015` | `1.17` |
| Guadalupe (`hubbard4`) | `before/drift_common_10` | `0.00015` | `1.21` |
| Guadalupe (`hubbard4`) | `before/drift_jump` | `0.00023` | `3.48` |
| Boston (`beh2_corr_q50`) | `base` | `0.00014` | `1.06` |
| Boston (`beh2_corr_q50`) | `before/drift_random_10` | `0.00014` | `1.04` |
| Boston (`beh2_corr_q50`) | `before/drift_common_10` | `0.00014` | `1.16` |
| Boston (`beh2_corr_q50`) | `before/drift_jump` | `0.00014` | `1.22` |

## Key Findings & Honest Limits

1. **Both upgrades are strictly necessary under combined ZZ + drift**: Neither component alone survives combined faults. Under `before/drift_common_10`, `archived/joint` suffers `4.33` mHa (`0.0%` std cov) on `beh2_corr_q20_subspace` and `35.92–36.87` m$t$ (`0.0%` std cov) on the two open-chain Hubbard cohorts, while `drift/none` suffers `3.32` mHa (`0.0%` cov) on `beh2_corr_q20_subspace` and `3.99–8.84` m$t$ (`12.5%–57.5%` cov) on Hubbard. Unifying all three (`drift/joint`) cuts sampled MSE by **59×–393×** vs `archived/joint`, **4.9×–35×** vs `drift/none`, and **170×–609×** vs `archived/none` across those three cohorts while restoring `95.0%` empirical coverage with narrower intervals (`2.08` mHa vs `2.34/11.88` mHa; `8.50–8.82` m$t$ vs `12.18–12.72 / 144–154` m$t$).
2. **Oracle ZZ comparison is statistically unresolved at $N = 40$**: Across the 20 `(cohort, scenario)` cells, the 95% bootstrap CIs for the sampled MSE ratio `drift/joint / drift/oracle` are wide (e.g., `[0.951, 3.028]` on `hubbard4` `before/drift_random_10`, `[0.689, 2.974]` on `beh2_corr_q50` Boston `before/drift_random_10`, `[0.594, 2.045]` on `beh2_corr_q20_subspace` `before/drift_common_10`) and straddle `1.0` in 18 of 20 cells, with two cells (`beh2_corr_q50` Guadalupe `before/drift_jump`: `[0.249, 0.786]`; `hubbard4` `before/drift_common_10`: `[0.317, 0.999]`) dipping below `1.0` from finite-sample independent endpoint draws (their lower-variance predicted-MSE ratios are `0.964 [0.873, 1.061]` and `0.992 [0.818, 1.174]`). On `hubbard4` `before/drift_jump`, where the unmodeled 10σ jump raises Guadalupe `probe_pull` to `3.48`, the predicted-MSE ratio shows a clear oracle gap (`1.247 [1.038, 1.481]`) even though the sampled ratio is noisy (`0.864 [0.497, 1.530]`). **Intervals containing `1.0` do not establish equivalence**: the difference between `drift/joint` and `drift/oracle` should be read as unresolved at $N = 40$; proving equivalence or noninferiority would require a prespecified noninferiority margin in a fresh confirmatory study.
3. **Subspace selection under 10σ `drift_jump` (honest limit)**: On `beh2_corr_q20_subspace` under `before/drift_jump`, root coverage of `drift/joint` drops to `77.5%` (conditional `80.4%`, comparable to `drift/oracle`'s `70.0%`) because the 10σ single-qubit jump introduces unmodeled pilot direction error (`sel = 0.584` mHa on a `2.05` mHa width) not captured by the endpoint-only drift variance. On open-chain `hubbard4_u2_subspace` under `before/drift_jump`, `drift/joint` holds `92.5%` (`cond 89.9%`, `sel = 0.577` m$t$ on an `8.82` m$t$ width). Under the modeled 10% drift regimes (`base`, `drift_random_10`, `drift_common_10`), `drift/joint` attains conditional coverage `92.5%–94.8%` across all five cohorts.
4. **Full-covariance correlated pilot stability**: `CorrelatedPilot` incurred `0/2400` fallbacks at half the archived pilot shots (`1.96M` vs `3.92M`), reducing subspace selection error `sel` by **3.6×–8.3×** on `beh2_corr_q20_subspace`. On open-chain `hubbard4_u2_subspace`, `drift/joint` selection error stays small (`0.179–0.199` m$t$ under modeled regimes vs `0.150–0.252` m$t$ for the double-size archived pilot) while freeing `1.96M` shots for pre-drift calibration and endpoint estimation.

## Reproduce

From a clean repository checkout:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.correlated_combined \
  --start 9920 --count 40 --jobs 4 \
  --part-dir /tmp/clifford_qc_correlated_parts_fresh \
  --output benchmarks/correlated_combined.json
python -m pytest tests/test_correlated_combined.py
```
