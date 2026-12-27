# Multi-Budget Validation (2M, 4M, 8M, and 16M Shots)

- **Runner**: [`multi_budget_validation.py`](multi_budget_validation.py)
- **Record**: [`multi_budget_validation.json`](multi_budget_validation.json) (`schema_version = "multi_budget_validation_v2"`, `calibration_timing = "pre_drift_locked"`)
- **Tests**: [`../tests/test_multi_budget_validation.py`](../tests/test_multi_budget_validation.py) (`5 passed`, including post-drift invariance causality test and exact 16M `current/1` parity)
- **Families**: Fresh disjoint seeds `9800–9823` ($N = 24$) for `beh2`, `lih`, and `h4`; `9800–9807` ($N = 8$) for `equilibrium` and `water` (stretched H₂O). Simulation only. Archived code and records are untouched.

## Budget Scaling Law & Strictly Causal Calibration Timing

For total budget $B \in \{2\text{M}, 4\text{M}, 8\text{M}, 16\text{M}\}$ and scale $s = B / 16\text{M} \in \{1/8, 1/4, 1/2, 1\}$:

| Stage | Formula | 2M | 4M | 8M | 16M |
|---|---|---:|---:|---:|---:|
| Archived pilot (`current/1`, `current`) | $\lfloor 3.92\text{M} \cdot s \rceil$ | `490,000` | `980,000` | `1,960,000` | `3,920,000` |
| Efficient pilot (`new`, half-size) | `pilot_archived // 2` | `245,000` | `490,000` | `980,000` | `1,960,000` |
| Gate probe shots per branch | $\lfloor 20{,}000 \cdot s \rceil$ | `2,500` | `5,000` | `10,000` | `20,000` |
| Initial readout register `reg_0` | $\max(160{,}000,\; \lfloor 320{,}000 \cdot s \rceil)$ | `160,000` | `160,000` | `160,000` | `320,000` |

Why the `160,000`-shot initial register floor? Naive linear scaling to `40,000` shots at `2M` breaks the 6-SE `scaled_calibration` correlated-block detector (`89/100` missed detections on Guadalupe, `97/100` on Boston); `80,000` still misses `1/100` Guadalupe and `4/100` Boston, whereas `160,000` achieved `0/100` errors on 8-qubit Guadalupe/Boston and `0/50` on 10-qubit Guadalupe while preserving exact `16M` `current/1` parity with [`pilot_drift.py`](pilot_drift.py) (verified to $< 10^{-8}$ in `test_16m_archived_arm_matches_pilot_drift_record_exactly`).

All three arms spend **exactly** $B$ total shots at every budget:
- **`current/1`**: archived uniform pilot, archived planner on existing groups, fixed `reg_0` pre-drift calibration.
- **`current`**: archived uniform pilot, strictly causal Epoch-1 pre-drift calibration split + drift-aware endpoint planner (10% prior) on fixed library.
- **`new`**: half-size efficient pilot (`library/0.5`), strictly causal Epoch-1 pre-drift calibration split + drift-aware endpoint planner (10% prior) on fixed library (reinvesting the saved half-pilot into endpoint and pre-drift calibration).

**Strictly causal Epoch-1 pre-drift calibration (`pre_drift_locked`)**: All drift scenarios apply readout drift **before the pilot**. Before drift occurs (Epoch 1), `choose_pre_drift_calibration` sizes each arm's pre-drift calibration budget ($N_{\text{cal}} \ge \text{reg}_0$) using **only** Epoch-1 pre-drift register and early gate-probe data together with the classical Hartree–Fock reference direction $e_0 = [1, 0, \dots]$ (zero post-drift information), and immediately collects all $N_{\text{cal}}$ calibration shots from the pre-drift channel. In Epoch 2 (post-drift), $N_{\text{cal}}$ is locked while the planner optimizes endpoint setting weights and counts on the remaining `pool - N_cal` shots. Invariance of pre-drift calibration spending and register histograms to post-drift changes is verified by `test_pre_drift_calibration_invariant_to_post_drift_data`.

## Summary Results

All tables below are generated directly from [`multi_budget_validation.json`](multi_budget_validation.json). Values report root-mean-square error (`RMSE`, mHa) across families, paired MSE ratio `new / current/1` with 95% bootstrap CI and family win count, isolated pilot-alone MSE ratio `new / current` with 95% CI, mean locked pre-drift calibration allocation (`Cal`), and mean subspace direction error (`Dir`, mHa: `new` vs `current`). Across all `1,408` `(system, budget, family, scenario)` runs of `new`, **zero** pilot fallbacks occurred (`0/1408`). Notice that `new Cal` is identical across all four drift scenarios at each `(system, budget)`, directly confirming the causal Epoch-1 calibration lock.

### BeH₂ ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 0.548 | 0.530 | 0.506 | `0.851` [0.488, 1.674] (9/24) | `0.909` [0.728, 1.099] | 0.476M (23.8%) | 0.027 vs 0.030 |
| `base` | 4M | 0.480 | 0.420 | 0.405 | `0.711` [0.393, 1.414] (12/24) | `0.930` [0.771, 1.083] | 0.905M (22.6%) | 0.014 vs 0.019 |
| `base` | 8M | 0.426 | 0.333 | 0.319 | `0.561` [0.312, 1.055] (13/24) | `0.914` [0.750, 1.138] | 1.781M (22.3%) | 0.006 vs 0.009 |
| `base` | 16M | 0.362 | 0.260 | 0.211 | `0.341` [0.219, 0.584] (15/24) | `0.663` [0.523, 0.958] | 3.576M (22.4%) | 0.004 vs 0.005 |
| `before/drift_random_10` | 2M | 0.825 | 0.623 | 0.612 | `0.551` [0.300, 1.403] (11/24) | `0.964` [0.791, 1.190] | 0.476M (23.8%) | 0.027 vs 0.033 |
| `before/drift_random_10` | 4M | 0.720 | 0.466 | 0.437 | `0.369` [0.208, 0.900] (12/24) | `0.883` [0.723, 1.048] | 0.905M (22.6%) | 0.012 vs 0.017 |
| `before/drift_random_10` | 8M | 0.626 | 0.358 | 0.331 | `0.280` [0.147, 0.624] (13/24) | `0.856` [0.694, 1.071] | 1.781M (22.3%) | 0.008 vs 0.008 |
| `before/drift_random_10` | 16M | 0.603 | 0.275 | 0.216 | `0.129` [0.062, 0.335] (18/24) | `0.619` [0.494, 0.861] | 3.576M (22.4%) | 0.004 vs 0.005 |
| `before/drift_common_10` | 2M | 2.866 | 0.582 | 0.566 | `0.039` [0.028, 0.054] (24/24) | `0.945` [0.786, 1.141] | 0.476M (23.8%) | 0.027 vs 0.039 |
| `before/drift_common_10` | 4M | 2.487 | 0.454 | 0.434 | `0.030` [0.021, 0.042] (24/24) | `0.912` [0.761, 1.057] | 0.905M (22.6%) | 0.012 vs 0.019 |
| `before/drift_common_10` | 8M | 2.034 | 0.351 | 0.334 | `0.027` [0.018, 0.038] (24/24) | `0.903` [0.731, 1.124] | 1.781M (22.3%) | 0.007 vs 0.009 |
| `before/drift_common_10` | 16M | 1.995 | 0.269 | 0.226 | `0.013` [0.010, 0.017] (24/24) | `0.705` [0.553, 1.006] | 3.576M (22.4%) | 0.004 vs 0.004 |
| `before/drift_jump` | 2M | 3.728 | 0.990 | 0.953 | `0.065` [0.033, 0.116] (24/24) | `0.928` [0.862, 0.997] | 0.476M (23.8%) | 0.026 vs 0.033 |
| `before/drift_jump` | 4M | 3.236 | 0.725 | 0.662 | `0.042` [0.024, 0.071] (24/24) | `0.834` [0.712, 1.010] | 0.905M (22.6%) | 0.015 vs 0.014 |
| `before/drift_jump` | 8M | 2.647 | 0.450 | 0.398 | `0.023` [0.014, 0.036] (24/24) | `0.783` [0.661, 0.974] | 1.781M (22.3%) | 0.007 vs 0.009 |
| `before/drift_jump` | 16M | 2.622 | 0.325 | 0.265 | `0.010` [0.006, 0.017] (24/24) | `0.666` [0.543, 0.859] | 3.576M (22.4%) | 0.003 vs 0.005 |

### LiH ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 1.287 | 0.916 | 0.542 | `0.177` [0.101, 0.309] (22/24) | `0.350` [0.203, 0.584] | 0.563M (28.2%) | 0.181 vs 0.755 |
| `base` | 4M | 1.002 | 0.444 | 0.306 | `0.093` [0.060, 0.161] (24/24) | `0.475` [0.313, 0.774] | 1.107M (27.7%) | 0.089 vs 0.286 |
| `base` | 8M | 1.015 | 0.363 | 0.205 | `0.041` [0.030, 0.064] (24/24) | `0.318` [0.197, 0.586] | 2.196M (27.4%) | 0.046 vs 0.207 |
| `base` | 16M | 0.643 | 0.196 | 0.164 | `0.065` [0.036, 0.127] (23/24) | `0.698` [0.503, 0.988] | 4.381M (27.4%) | 0.022 vs 0.091 |
| `before/drift_random_10` | 2M | 1.555 | 0.914 | 0.565 | `0.132` [0.087, 0.208] (24/24) | `0.382` [0.221, 0.643] | 0.563M (28.2%) | 0.189 vs 0.745 |
| `before/drift_random_10` | 4M | 1.166 | 0.470 | 0.338 | `0.084` [0.056, 0.149] (21/24) | `0.517` [0.359, 0.761] | 1.107M (27.7%) | 0.102 vs 0.321 |
| `before/drift_random_10` | 8M | 1.044 | 0.303 | 0.208 | `0.040` [0.030, 0.059] (23/24) | `0.473` [0.329, 0.779] | 2.196M (27.4%) | 0.046 vs 0.153 |
| `before/drift_random_10` | 16M | 0.648 | 0.219 | 0.147 | `0.052` [0.032, 0.100] (23/24) | `0.453` [0.313, 0.685] | 4.381M (27.4%) | 0.023 vs 0.093 |
| `before/drift_common_10` | 2M | 4.180 | 1.128 | 0.631 | `0.023` [0.016, 0.032] (24/24) | `0.313` [0.197, 0.568] | 0.563M (28.2%) | 0.180 vs 0.697 |
| `before/drift_common_10` | 4M | 2.449 | 0.616 | 0.408 | `0.028` [0.021, 0.038] (24/24) | `0.438` [0.283, 0.703] | 1.107M (27.7%) | 0.088 vs 0.293 |
| `before/drift_common_10` | 8M | 1.595 | 0.403 | 0.319 | `0.040` [0.030, 0.058] (23/24) | `0.628` [0.482, 0.840] | 2.196M (27.4%) | 0.043 vs 0.144 |
| `before/drift_common_10` | 16M | 1.323 | 0.306 | 0.260 | `0.039` [0.025, 0.059] (23/24) | `0.721` [0.518, 0.982] | 4.381M (27.4%) | 0.022 vs 0.059 |
| `before/drift_jump` | 2M | 5.330 | 1.021 | 0.559 | `0.011` [0.006, 0.020] (24/24) | `0.300` [0.161, 0.638] | 0.563M (28.2%) | 0.168 vs 0.695 |
| `before/drift_jump` | 4M | 3.023 | 0.508 | 0.353 | `0.014` [0.009, 0.023] (24/24) | `0.483` [0.338, 0.709] | 1.107M (27.7%) | 0.101 vs 0.315 |
| `before/drift_jump` | 8M | 1.797 | 0.328 | 0.233 | `0.017` [0.012, 0.026] (23/24) | `0.505` [0.355, 0.745] | 2.196M (27.4%) | 0.039 vs 0.148 |
| `before/drift_jump` | 16M | 1.571 | 0.191 | 0.179 | `0.013` [0.007, 0.024] (23/24) | `0.880` [0.685, 1.175] | 4.381M (27.4%) | 0.021 vs 0.058 |

### H₄ ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 2.996 | 2.506 | 1.535 | `0.262` [0.216, 0.323] (24/24) | `0.375` [0.291, 0.499] | 0.160M (8.0%) | 0.400 vs 1.504 |
| `base` | 4M | 1.914 | 1.550 | 1.061 | `0.307` [0.261, 0.360] (24/24) | `0.469` [0.361, 0.620] | 0.160M (4.0%) | 0.250 vs 0.811 |
| `base` | 8M | 1.205 | 0.861 | 0.718 | `0.355` [0.302, 0.408] (24/24) | `0.696` [0.605, 0.793] | 0.197M (2.5%) | 0.131 vs 0.309 |
| `base` | 16M | 0.839 | 0.588 | 0.492 | `0.343` [0.315, 0.371] (24/24) | `0.699` [0.640, 0.758] | 0.396M (2.5%) | 0.050 vs 0.171 |
| `before/drift_random_10` | 2M | 3.328 | 2.782 | 1.556 | `0.219` [0.159, 0.310] (24/24) | `0.313` [0.223, 0.463] | 0.160M (8.0%) | 0.433 vs 1.787 |
| `before/drift_random_10` | 4M | 2.198 | 1.616 | 1.038 | `0.223` [0.142, 0.337] (24/24) | `0.413` [0.265, 0.659] | 0.160M (4.0%) | 0.215 vs 0.779 |
| `before/drift_random_10` | 8M | 1.334 | 0.878 | 0.710 | `0.284` [0.226, 0.357] (24/24) | `0.654` [0.584, 0.726] | 0.197M (2.5%) | 0.106 vs 0.349 |
| `before/drift_random_10` | 16M | 0.960 | 0.574 | 0.495 | `0.266` [0.214, 0.334] (24/24) | `0.743` [0.697, 0.791] | 0.396M (2.5%) | 0.058 vs 0.161 |
| `before/drift_common_10` | 2M | 5.409 | 2.741 | 1.563 | `0.084` [0.069, 0.102] (24/24) | `0.325` [0.244, 0.448] | 0.160M (8.0%) | 0.402 vs 1.701 |
| `before/drift_common_10` | 4M | 3.500 | 1.575 | 1.060 | `0.092` [0.078, 0.108] (24/24) | `0.453` [0.331, 0.632] | 0.160M (4.0%) | 0.238 vs 0.754 |
| `before/drift_common_10` | 8M | 2.288 | 0.913 | 0.725 | `0.100` [0.088, 0.115] (24/24) | `0.629` [0.538, 0.734] | 0.197M (2.5%) | 0.102 vs 0.343 |
| `before/drift_common_10` | 16M | 1.965 | 0.602 | 0.507 | `0.066` [0.062, 0.072] (24/24) | `0.709` [0.647, 0.776] | 0.396M (2.5%) | 0.050 vs 0.166 |
| `before/drift_jump` | 2M | 6.496 | 2.727 | 1.570 | `0.058` [0.046, 0.077] (24/24) | `0.332` [0.229, 0.514] | 0.160M (8.0%) | 0.370 vs 1.534 |
| `before/drift_jump` | 4M | 4.361 | 1.406 | 1.057 | `0.059` [0.045, 0.079] (24/24) | `0.564` [0.420, 0.724] | 0.160M (4.0%) | 0.203 vs 0.619 |
| `before/drift_jump` | 8M | 3.086 | 0.921 | 0.740 | `0.058` [0.044, 0.080] (24/24) | `0.646` [0.530, 0.787] | 0.197M (2.5%) | 0.131 vs 0.335 |
| `before/drift_jump` | 16M | 2.896 | 0.612 | 0.506 | `0.031` [0.022, 0.046] (24/24) | `0.684` [0.619, 0.756] | 0.396M (2.5%) | 0.059 vs 0.208 |

### Equilibrium H₂O ($n=10$, $N=8$, families `9800–9807`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 1.286 | 0.873 | 0.659 | `0.263` [0.196, 0.343] (8/8) | `0.570` [0.464, 0.705] | 0.208M (10.4%) | 0.286 vs 0.583 |
| `base` | 4M | 0.780 | 0.614 | 0.375 | `0.231` [0.178, 0.308] (8/8) | `0.374` [0.290, 0.504] | 0.296M (7.4%) | 0.129 vs 0.419 |
| `base` | 8M | 0.454 | 0.349 | 0.254 | `0.313` [0.220, 0.423] (8/8) | `0.531` [0.360, 0.801] | 0.485M (6.1%) | 0.071 vs 0.167 |
| `base` | 16M | 0.332 | 0.210 | 0.179 | `0.292` [0.214, 0.411] (8/8) | `0.728` [0.588, 0.913] | 0.957M (6.0%) | 0.030 vs 0.075 |
| `before/drift_random_10` | 2M | 2.792 | 0.811 | 0.619 | `0.049` [0.027, 0.170] (8/8) | `0.582` [0.508, 0.700] | 0.208M (10.4%) | 0.248 vs 0.544 |
| `before/drift_random_10` | 4M | 1.371 | 0.521 | 0.392 | `0.082` [0.049, 0.248] (8/8) | `0.566` [0.463, 0.731] | 0.296M (7.4%) | 0.119 vs 0.269 |
| `before/drift_random_10` | 8M | 0.750 | 0.370 | 0.260 | `0.120` [0.067, 0.263] (8/8) | `0.493` [0.385, 0.651] | 0.485M (6.1%) | 0.056 vs 0.164 |
| `before/drift_random_10` | 16M | 0.595 | 0.237 | 0.218 | `0.135` [0.103, 0.263] (8/8) | `0.846` [0.592, 1.090] | 0.957M (6.0%) | 0.033 vs 0.084 |
| `before/drift_common_10` | 2M | 5.644 | 1.079 | 0.754 | `0.018` [0.015, 0.020] (8/8) | `0.488` [0.305, 0.768] | 0.208M (10.4%) | 0.269 vs 0.654 |
| `before/drift_common_10` | 4M | 2.910 | 0.687 | 0.454 | `0.024` [0.020, 0.030] (8/8) | `0.437` [0.328, 0.595] | 0.296M (7.4%) | 0.131 vs 0.355 |
| `before/drift_common_10` | 8M | 1.586 | 0.497 | 0.317 | `0.040` [0.033, 0.048] (8/8) | `0.408` [0.332, 0.517] | 0.485M (6.1%) | 0.059 vs 0.225 |
| `before/drift_common_10` | 16M | 1.462 | 0.314 | 0.266 | `0.033` [0.024, 0.045] (8/8) | `0.719` [0.559, 0.937] | 0.957M (6.0%) | 0.037 vs 0.081 |
| `before/drift_jump` | 2M | 6.354 | 1.217 | 0.738 | `0.013` [0.007, 0.035] (8/8) | `0.367` [0.282, 0.545] | 0.208M (10.4%) | 0.286 vs 0.820 |
| `before/drift_jump` | 4M | 3.050 | 0.608 | 0.408 | `0.018` [0.010, 0.042] (8/8) | `0.450` [0.288, 0.682] | 0.296M (7.4%) | 0.134 vs 0.314 |
| `before/drift_jump` | 8M | 1.670 | 0.399 | 0.263 | `0.025` [0.014, 0.051] (8/8) | `0.437` [0.320, 0.600] | 0.485M (6.1%) | 0.057 vs 0.206 |
| `before/drift_jump` | 16M | 1.614 | 0.237 | 0.201 | `0.016` [0.008, 0.037] (8/8) | `0.721` [0.574, 0.931] | 0.957M (6.0%) | 0.041 vs 0.080 |

### Stretched H₂O (`water`, $n=10$, $N=8$, families `9800–9807`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 4.201 | 3.468 | 2.103 | `0.251` [0.189, 0.341] (8/8) | `0.368` [0.254, 0.574] | 0.160M (8.0%) | 0.446 vs 2.281 |
| `base` | 4M | 2.658 | 2.124 | 1.378 | `0.269` [0.227, 0.313] (8/8) | `0.421` [0.338, 0.535] | 0.162M (4.0%) | 0.269 vs 1.426 |
| `base` | 8M | 1.577 | 1.142 | 0.931 | `0.349` [0.309, 0.398] (8/8) | `0.665` [0.587, 0.758] | 0.179M (2.2%) | 0.112 vs 0.469 |
| `base` | 16M | 1.152 | 0.821 | 0.658 | `0.327` [0.290, 0.369] (8/8) | `0.643` [0.499, 0.779] | 0.361M (2.3%) | 0.064 vs 0.323 |
| `before/drift_random_10` | 2M | 5.811 | 4.009 | 2.106 | `0.131` [0.101, 0.191] (8/8) | `0.276` [0.175, 0.489] | 0.160M (8.0%) | 0.452 vs 2.861 |
| `before/drift_random_10` | 4M | 3.293 | 2.005 | 1.382 | `0.176` [0.121, 0.291] (8/8) | `0.475` [0.388, 0.621] | 0.162M (4.0%) | 0.396 vs 1.155 |
| `before/drift_random_10` | 8M | 2.087 | 1.234 | 0.945 | `0.205` [0.136, 0.334] (8/8) | `0.587` [0.497, 0.713] | 0.179M (2.2%) | 0.172 vs 0.613 |
| `before/drift_random_10` | 16M | 1.511 | 0.805 | 0.663 | `0.193` [0.131, 0.316] (8/8) | `0.679` [0.597, 0.784] | 0.361M (2.3%) | 0.091 vs 0.287 |
| `before/drift_common_10` | 2M | 8.697 | 4.067 | 2.225 | `0.065` [0.058, 0.074] (8/8) | `0.299` [0.237, 0.386] | 0.160M (8.0%) | 0.558 vs 3.016 |
| `before/drift_common_10` | 4M | 4.696 | 1.945 | 1.487 | `0.100` [0.087, 0.117] (8/8) | `0.585` [0.472, 0.737] | 0.162M (4.0%) | 0.462 vs 0.982 |
| `before/drift_common_10` | 8M | 3.329 | 1.456 | 0.972 | `0.085` [0.072, 0.101] (8/8) | `0.446` [0.339, 0.614] | 0.179M (2.2%) | 0.151 vs 0.797 |
| `before/drift_common_10` | 16M | 2.832 | 0.954 | 0.704 | `0.062` [0.053, 0.073] (8/8) | `0.544` [0.383, 0.732] | 0.361M (2.3%) | 0.100 vs 0.429 |
| `before/drift_jump` | 2M | 7.820 | 3.334 | 2.338 | `0.089` [0.043, 0.244] (8/8) | `0.492` [0.362, 0.693] | 0.160M (8.0%) | 0.589 vs 1.960 |
| `before/drift_jump` | 4M | 4.777 | 2.289 | 1.429 | `0.089` [0.062, 0.143] (8/8) | `0.390` [0.288, 0.585] | 0.162M (4.0%) | 0.284 vs 1.304 |
| `before/drift_jump` | 8M | 3.205 | 1.324 | 0.963 | `0.090` [0.057, 0.167] (8/8) | `0.530` [0.386, 0.717] | 0.179M (2.2%) | 0.159 vs 0.628 |
| `before/drift_jump` | 16M | 2.874 | 0.854 | 0.681 | `0.056` [0.033, 0.125] (8/8) | `0.635` [0.554, 0.745] | 0.361M (2.3%) | 0.092 vs 0.367 |

## Key Findings & Limits

1. **Consistent gains down to 2M shots**: `new` beats `current/1` in all 80 `(system, budget, scenario)` cells (`MSE` ratios `0.010–0.851`), and beats `current/1` with 95% bootstrap upper confidence limit `< 1.0` in **76 of 80 cells**. The 4 cells whose CI spans `1.0` are all on BeH₂ under zero or weak random drift at low/medium budget (`base` at `2M`, `4M`, `8M` and `before/drift_random_10` at `2M`), where BeH₂ is shot-noise limited and the 10% drift guard slightly trades zero-drift shot efficiency for a 15×–100× reduction in worst-case drift MSE (`common_10`: `0.039` at 2M, `0.013` at 16M; `jump`: `0.065` at 2M, `0.010` at 16M).
2. **Efficient half-size pilot advantage grows at smaller budgets**: On `lih`, `h4`, `equilibrium`, and `water`, the isolated pilot-alone MSE ratio (`new / current`) improves strongly as budget drops from `16M` to `2M` (e.g., LiH `base`: `0.698 -> 0.350`; H₄ `base`: `0.699 -> 0.375`; stretched H₂O `base`: `0.643 -> 0.368`; stretched H₂O `rand10`: `0.679 -> 0.276`). At `2M`, the uniform archived pilot (`490k` shots across 213–1,344 groups) leaves `0.58–3.0 mHa` of subspace selection error, whereas the adaptive `245k`-shot pilot cuts selection error 2×–6× while freeing `245k` shots (+12.25% of total budget) for the endpoint.
3. **Stable causal pre-drift calibration allocation across budgets**: Above the `160k` register floor, the Epoch-1 pre-drift calibration split converges to a budget-invariant fraction of $B$: `~22.3%–23.8%` on BeH₂, `~27.4%–28.2%` on LiH, `~6.0%–6.1%` on equilibrium H₂O (rising to `7.4%–10.4%` at `4M`/`2M`), and `~2.2%–2.5%` on H₄ and stretched H₂O (`160k`-floor-clamped at `2M`/`4M`).
4. **No fallback instability**: Across all `1,408` runs of `new` (including `245k`-shot pilots on 1,344-group stretched H₂O under a 2× single-qubit readout jump), `pilot_fallback` was `0`.

## Reproduce

The runner checks the schema, calibration timing, family IDs and calibration audit
before reusing individual or aggregate checkpoints. It recomputes missing or
incompatible rows and rebuilds summaries from validated rows. Use a new
`--part-dir` for a full replay. With `--families`, only individual checkpoints
are written and the published record stays unchanged.

CLI defaults match the committed record (`--start 9800 --n-mol 24 --n-water 8`). From a clean repository checkout:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.multi_budget_validation \
  --systems beh2 lih h4 equilibrium water \
  --budgets 2000000 4000000 8000000 16000000 \
  --start 9800 --n-mol 24 --n-water 8 --jobs 4 \
  --part-dir /tmp/clifford_qc_multibudget_parts_v2_fresh \
  --output benchmarks/multi_budget_validation.json
python -m pytest tests/test_multi_budget_validation.py
```
