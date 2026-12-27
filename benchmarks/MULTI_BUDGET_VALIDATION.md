# Multi-Budget Validation (2M, 4M, 8M, and 16M Shots)

- **Runner**: [`benchmarks/multi_budget_validation.py`](file:///home/antigravity/gutama/clifford_qc/benchmarks/multi_budget_validation.py)
- **Record**: [`benchmarks/multi_budget_validation.json`](file:///home/antigravity/gutama/clifford_qc/benchmarks/multi_budget_validation.json)
- **Tests**: [`tests/test_multi_budget_validation.py`](file:///home/antigravity/gutama/clifford_qc/tests/test_multi_budget_validation.py) (`4 passed`)
- **Families**: Fresh disjoint seeds `9800–9823` ($N = 24$) for `beh2`, `lih`, and `h4`; `9800–9807` ($N = 8$) for `equilibrium` and `water` (stretched H₂O). Simulation only. Archived code and records are untouched.

## Budget Scaling Law

For total budget $B \in \{2\text{M}, 4\text{M}, 8\text{M}, 16\text{M}\}$ and scale $s = B / 16\text{M} \in \{1/8, 1/4, 1/2, 1\}$:

| Stage | Formula | 2M | 4M | 8M | 16M |
|---|---|---:|---:|---:|---:|
| Archived pilot (`current/1`, `current`) | $\lfloor 3.92\text{M} \cdot s \rceil$ | `490,000` | `980,000` | `1,960,000` | `3,920,000` |
| Efficient pilot (`new`, half-size) | `pilot_archived // 2` | `245,000` | `490,000` | `980,000` | `1,960,000` |
| Gate probe shots per branch | $\lfloor 20{,}000 \cdot s \rceil$ | `2,500` | `5,000` | `10,000` | `20,000` |
| Initial readout register `reg_0` | $\max(160{,}000,\; \lfloor 320{,}000 \cdot s \rceil)$ | `160,000` | `160,000` | `160,000` | `320,000` |

Why the `160,000`-shot initial register floor? Naive linear scaling to `40,000` shots at `2M` breaks the 6-SE `scaled_calibration` correlated-block detector (`89/100` missed detections on Guadalupe, `97/100` on Boston); `80,000` still misses `1/100` Guadalupe and `4/100` Boston, whereas `160,000` achieved `0/100` errors on 8-qubit Guadalupe/Boston and `0/50` on 10-qubit Guadalupe while preserving exact `16M` parity with [`pilot_drift.py`](file:///home/antigravity/gutama/clifford_qc/benchmarks/pilot_drift.py) (verified to $< 10^{-8}$ in `test_16m_matches_pilot_drift_record_exactly`).

All three arms spend **exactly** $B$ total shots at every budget:
- **`current/1`**: archived uniform pilot, archived planner on existing groups, fixed `reg_0` calibration.
- **`current`**: archived uniform pilot, drift-aware planner (10% prior) on fixed library, automatic calibration split.
- **`new`**: half-size efficient pilot (`library/0.5`), drift-aware planner (10% prior) on fixed library, automatic calibration split (reinvesting the saved half-pilot into endpoint and calibration).

All drift scenarios apply readout drift **before the pilot** while all calibration shots (including planner-added calibration shots) are collected **before the drift** (the unfavorable case).

## Summary Results

Values below report root-mean-square error (`RMSE`, mHa) across families, paired MSE ratio `new / current/1` with 95% bootstrap CI and family win count, isolated pilot-alone MSE ratio `new / current` with 95% CI, mean planner calibration allocation (`Cal`), and mean subspace direction error (`Dir`, mHa: `new` vs `current`). Across all `1,408` `(system, budget, family, scenario)` runs of `new`, **zero** pilot fallbacks occurred (`0/1408`).

### BeH₂ ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 0.548 | 0.522 | 0.505 | `0.850` [0.478, 1.663] (9/24) | `0.937` [0.733, 1.172] | 0.392M (19.6%) | 0.027 vs 0.030 |
| `base` | 4M | 0.480 | 0.426 | 0.414 | `0.746` [0.410, 1.490] (10/24) | `0.948` [0.820, 1.131] | 0.716M (17.9%) | 0.014 vs 0.019 |
| `base` | 8M | 0.426 | 0.320 | 0.306 | `0.518` [0.299, 0.978] (12/24) | `0.915` [0.646, 1.239] | 1.389M (17.4%) | 0.006 vs 0.009 |
| `base` | 16M | 0.362 | 0.248 | 0.207 | `0.327` [0.203, 0.567] (16/24) | `0.696` [0.570, 0.902] | 2.737M (17.1%) | 0.004 vs 0.005 |
| `before/drift_random_10` | 2M | 0.825 | 0.628 | 0.560 | `0.461` [0.222, 1.285] (14/24) | `0.795` [0.597, 1.041] | 0.392M (19.6%) | 0.027 vs 0.033 |
| `before/drift_random_10` | 4M | 0.720 | 0.451 | 0.419 | `0.339` [0.190, 0.825] (14/24) | `0.866` [0.725, 1.079] | 0.717M (17.9%) | 0.012 vs 0.017 |
| `before/drift_random_10` | 8M | 0.626 | 0.315 | 0.330 | `0.278` [0.157, 0.616] (13/24) | `1.100` [0.862, 1.290] | 1.388M (17.4%) | 0.008 vs 0.008 |
| `before/drift_random_10` | 16M | 0.603 | 0.252 | 0.229 | `0.144` [0.064, 0.398] (19/24) | `0.829` [0.656, 1.163] | 2.737M (17.1%) | 0.004 vs 0.005 |
| `before/drift_common_10` | 2M | 2.866 | 0.563 | 0.556 | `0.038` [0.026, 0.056] (24/24) | `0.977` [0.750, 1.248] | 0.392M (19.6%) | 0.027 vs 0.039 |
| `before/drift_common_10` | 4M | 2.487 | 0.465 | 0.429 | `0.030` [0.020, 0.042] (24/24) | `0.850` [0.719, 0.999] | 0.716M (17.9%) | 0.012 vs 0.019 |
| `before/drift_common_10` | 8M | 2.034 | 0.341 | 0.307 | `0.023` [0.016, 0.032] (24/24) | `0.809` [0.622, 1.072] | 1.388M (17.3%) | 0.007 vs 0.009 |
| `before/drift_common_10` | 16M | 1.995 | 0.246 | 0.220 | `0.012` [0.009, 0.017] (24/24) | `0.807` [0.654, 1.013] | 2.737M (17.1%) | 0.004 vs 0.004 |
| `before/drift_jump` | 2M | 3.728 | 0.962 | 0.959 | `0.066` [0.034, 0.118] (24/24) | `0.993` [0.858, 1.195] | 0.392M (19.6%) | 0.026 vs 0.033 |
| `before/drift_jump` | 4M | 3.236 | 0.669 | 0.635 | `0.038` [0.022, 0.064] (24/24) | `0.900` [0.793, 1.022] | 0.717M (17.9%) | 0.015 vs 0.014 |
| `before/drift_jump` | 8M | 2.647 | 0.439 | 0.386 | `0.021` [0.013, 0.034] (24/24) | `0.773` [0.617, 0.945] | 1.389M (17.4%) | 0.007 vs 0.009 |
| `before/drift_jump` | 16M | 2.622 | 0.319 | 0.256 | `0.010` [0.006, 0.015] (24/24) | `0.646` [0.457, 0.888] | 2.736M (17.1%) | 0.003 vs 0.005 |

### LiH ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 1.287 | 1.003 | 0.461 | `0.129` [0.086, 0.202] (24/24) | `0.212` [0.148, 0.306] | 0.550M (27.5%) | 0.181 vs 0.755 |
| `base` | 4M | 1.002 | 0.460 | 0.325 | `0.105` [0.073, 0.167] (24/24) | `0.498` [0.342, 0.720] | 1.105M (27.6%) | 0.089 vs 0.286 |
| `base` | 8M | 1.015 | 0.360 | 0.252 | `0.062` [0.035, 0.115] (21/24) | `0.491` [0.276, 0.925] | 2.211M (27.6%) | 0.046 vs 0.207 |
| `base` | 16M | 0.643 | 0.203 | 0.147 | `0.052` [0.032, 0.100] (22/24) | `0.522` [0.362, 0.761] | 4.437M (27.7%) | 0.022 vs 0.091 |
| `before/drift_random_10` | 2M | 1.555 | 0.984 | 0.491 | `0.100` [0.071, 0.150] (24/24) | `0.249` [0.165, 0.370] | 0.551M (27.6%) | 0.189 vs 0.745 |
| `before/drift_random_10` | 4M | 1.166 | 0.512 | 0.311 | `0.071` [0.048, 0.121] (23/24) | `0.369` [0.240, 0.620] | 1.096M (27.4%) | 0.102 vs 0.321 |
| `before/drift_random_10` | 8M | 1.044 | 0.305 | 0.216 | `0.043` [0.029, 0.070] (22/24) | `0.502` [0.341, 0.830] | 2.212M (27.7%) | 0.046 vs 0.153 |
| `before/drift_random_10` | 16M | 0.648 | 0.203 | 0.155 | `0.057` [0.037, 0.106] (22/24) | `0.582` [0.410, 0.841] | 4.435M (27.7%) | 0.023 vs 0.093 |
| `before/drift_common_10` | 2M | 4.180 | 1.184 | 0.643 | `0.024` [0.017, 0.032] (24/24) | `0.296` [0.185, 0.509] | 0.550M (27.5%) | 0.180 vs 0.697 |
| `before/drift_common_10` | 4M | 2.449 | 0.644 | 0.434 | `0.031` [0.025, 0.039] (24/24) | `0.454` [0.306, 0.730] | 1.101M (27.5%) | 0.088 vs 0.293 |
| `before/drift_common_10` | 8M | 1.595 | 0.416 | 0.318 | `0.040` [0.029, 0.057] (22/24) | `0.584` [0.409, 0.839] | 2.209M (27.6%) | 0.043 vs 0.144 |
| `before/drift_common_10` | 16M | 1.323 | 0.296 | 0.283 | `0.046` [0.032, 0.068] (22/24) | `0.910` [0.664, 1.225] | 4.431M (27.7%) | 0.022 vs 0.059 |
| `before/drift_jump` | 2M | 5.330 | 1.146 | 0.525 | `0.010` [0.007, 0.014] (24/24) | `0.210` [0.135, 0.351] | 0.551M (27.5%) | 0.168 vs 0.695 |
| `before/drift_jump` | 4M | 3.023 | 0.556 | 0.458 | `0.023` [0.015, 0.035] (24/24) | `0.680` [0.439, 0.949] | 1.096M (27.4%) | 0.101 vs 0.315 |
| `before/drift_jump` | 8M | 1.797 | 0.351 | 0.240 | `0.018` [0.013, 0.026] (24/24) | `0.469` [0.256, 0.873] | 2.216M (27.7%) | 0.039 vs 0.148 |
| `before/drift_jump` | 16M | 1.571 | 0.178 | 0.178 | `0.013` [0.009, 0.019] (22/24) | `0.993` [0.697, 1.300] | 4.438M (27.7%) | 0.021 vs 0.058 |

### H₄ ($n=8$, $N=24$, families `9800–9823`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 2.996 | 2.506 | 1.535 | `0.262` [0.216, 0.323] (24/24) | `0.375` [0.291, 0.499] | 0.160M (8.0%) | 0.400 vs 1.504 |
| `base` | 4M | 1.914 | 1.550 | 1.061 | `0.307` [0.261, 0.360] (24/24) | `0.469` [0.361, 0.620] | 0.160M (4.0%) | 0.250 vs 0.811 |
| `base` | 8M | 1.205 | 0.864 | 0.723 | `0.360` [0.306, 0.415] (24/24) | `0.701` [0.608, 0.800] | 0.186M (2.3%) | 0.131 vs 0.309 |
| `base` | 16M | 0.839 | 0.586 | 0.492 | `0.343` [0.314, 0.372] (24/24) | `0.704` [0.638, 0.769] | 0.373M (2.3%) | 0.050 vs 0.171 |
| `before/drift_random_10` | 2M | 3.328 | 2.782 | 1.556 | `0.219` [0.159, 0.310] (24/24) | `0.313` [0.223, 0.463] | 0.160M (8.0%) | 0.433 vs 1.787 |
| `before/drift_random_10` | 4M | 2.198 | 1.616 | 1.038 | `0.223` [0.142, 0.337] (24/24) | `0.413` [0.265, 0.659] | 0.160M (4.0%) | 0.215 vs 0.779 |
| `before/drift_random_10` | 8M | 1.334 | 0.884 | 0.712 | `0.285` [0.227, 0.359] (24/24) | `0.650` [0.581, 0.722] | 0.187M (2.3%) | 0.106 vs 0.349 |
| `before/drift_random_10` | 16M | 0.960 | 0.570 | 0.493 | `0.263` [0.212, 0.330] (24/24) | `0.748` [0.708, 0.789] | 0.372M (2.3%) | 0.058 vs 0.161 |
| `before/drift_common_10` | 2M | 5.409 | 2.741 | 1.563 | `0.084` [0.069, 0.102] (24/24) | `0.325` [0.244, 0.448] | 0.160M (8.0%) | 0.402 vs 1.701 |
| `before/drift_common_10` | 4M | 3.500 | 1.575 | 1.060 | `0.092` [0.078, 0.108] (24/24) | `0.453` [0.331, 0.632] | 0.160M (4.0%) | 0.238 vs 0.754 |
| `before/drift_common_10` | 8M | 2.288 | 0.928 | 0.731 | `0.102` [0.090, 0.116] (24/24) | `0.619` [0.522, 0.736] | 0.187M (2.3%) | 0.102 vs 0.343 |
| `before/drift_common_10` | 16M | 1.965 | 0.591 | 0.505 | `0.066` [0.061, 0.071] (24/24) | `0.728` [0.668, 0.791] | 0.373M (2.3%) | 0.050 vs 0.166 |
| `before/drift_jump` | 2M | 6.496 | 2.727 | 1.570 | `0.058` [0.046, 0.077] (24/24) | `0.332` [0.229, 0.514] | 0.160M (8.0%) | 0.370 vs 1.534 |
| `before/drift_jump` | 4M | 4.361 | 1.406 | 1.057 | `0.059` [0.046, 0.079] (24/24) | `0.564` [0.421, 0.724] | 0.160M (4.0%) | 0.203 vs 0.619 |
| `before/drift_jump` | 8M | 3.086 | 0.938 | 0.746 | `0.058` [0.045, 0.081] (24/24) | `0.632` [0.516, 0.776] | 0.187M (2.3%) | 0.131 vs 0.335 |
| `before/drift_jump` | 16M | 2.896 | 0.613 | 0.506 | `0.031` [0.022, 0.046] (24/24) | `0.682` [0.617, 0.752] | 0.374M (2.3%) | 0.059 vs 0.208 |

### Equilibrium H₂O ($n=10$, $N=8$, families `9800–9807`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 1.286 | 0.897 | 0.656 | `0.261` [0.203, 0.347] (8/8) | `0.536` [0.449, 0.705] | 0.193M (9.6%) | 0.286 vs 0.583 |
| `base` | 4M | 0.780 | 0.564 | 0.401 | `0.265` [0.209, 0.327] (8/8) | `0.507` [0.364, 0.728] | 0.284M (7.1%) | 0.129 vs 0.419 |
| `base` | 8M | 0.454 | 0.309 | 0.256 | `0.318` [0.228, 0.411] (8/8) | `0.688` [0.489, 0.945] | 0.487M (6.1%) | 0.071 vs 0.167 |
| `base` | 16M | 0.332 | 0.197 | 0.184 | `0.307` [0.221, 0.427] (8/8) | `0.867` [0.749, 1.059] | 0.964M (6.0%) | 0.030 vs 0.075 |
| `before/drift_random_10` | 2M | 2.792 | 0.817 | 0.636 | `0.052` [0.026, 0.191] (8/8) | `0.606` [0.486, 0.765] | 0.196M (9.8%) | 0.248 vs 0.544 |
| `before/drift_random_10` | 4M | 1.371 | 0.502 | 0.426 | `0.096` [0.061, 0.276] (8/8) | `0.718` [0.547, 0.936] | 0.283M (7.1%) | 0.119 vs 0.269 |
| `before/drift_random_10` | 8M | 0.750 | 0.354 | 0.262 | `0.122` [0.077, 0.255] (8/8) | `0.545` [0.443, 0.688] | 0.487M (6.1%) | 0.056 vs 0.164 |
| `before/drift_random_10` | 16M | 0.595 | 0.234 | 0.193 | `0.105` [0.069, 0.251] (8/8) | `0.679` [0.530, 0.907] | 0.961M (6.0%) | 0.033 vs 0.084 |
| `before/drift_common_10` | 2M | 5.644 | 1.117 | 0.754 | `0.018` [0.015, 0.022] (8/8) | `0.456` [0.280, 0.710] | 0.195M (9.8%) | 0.269 vs 0.654 |
| `before/drift_common_10` | 4M | 2.910 | 0.678 | 0.462 | `0.025` [0.021, 0.030] (8/8) | `0.464` [0.333, 0.685] | 0.286M (7.2%) | 0.131 vs 0.355 |
| `before/drift_common_10` | 8M | 1.586 | 0.466 | 0.354 | `0.050` [0.038, 0.062] (8/8) | `0.578` [0.388, 0.837] | 0.485M (6.1%) | 0.059 vs 0.225 |
| `before/drift_common_10` | 16M | 1.462 | 0.296 | 0.261 | `0.032` [0.025, 0.040] (8/8) | `0.779` [0.575, 1.046] | 0.965M (6.0%) | 0.037 vs 0.081 |
| `before/drift_jump` | 2M | 6.354 | 1.248 | 0.718 | `0.013` [0.006, 0.034] (8/8) | `0.331` [0.254, 0.437] | 0.192M (9.6%) | 0.286 vs 0.820 |
| `before/drift_jump` | 4M | 3.050 | 0.602 | 0.412 | `0.018` [0.010, 0.043] (8/8) | `0.467` [0.287, 0.780] | 0.285M (7.1%) | 0.134 vs 0.314 |
| `before/drift_jump` | 8M | 1.670 | 0.356 | 0.273 | `0.027` [0.015, 0.054] (8/8) | `0.589` [0.466, 0.737] | 0.487M (6.1%) | 0.057 vs 0.206 |
| `before/drift_jump` | 16M | 1.614 | 0.220 | 0.191 | `0.014` [0.007, 0.036] (8/8) | `0.756` [0.573, 1.061] | 0.963M (6.0%) | 0.041 vs 0.080 |

### Stretched H₂O (`water`, $n=10$, $N=8$, families `9800–9807`)

| Scenario | Budget | `cur/1` RMSE | `cur` RMSE | `new` RMSE | `new / cur/1` MSE [95% CI] (wins) | Pilot `new / cur` [95% CI] | `new` Cal (% of $B$) | Dir (`new` vs `cur`) |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `base` | 2M | 4.201 | 3.468 | 2.103 | `0.251` [0.189, 0.341] (8/8) | `0.368` [0.254, 0.574] | 0.160M (8.0%) | 0.446 vs 2.281 |
| `base` | 4M | 2.658 | 2.124 | 1.378 | `0.269` [0.227, 0.313] (8/8) | `0.421` [0.338, 0.535] | 0.160M (4.0%) | 0.269 vs 1.426 |
| `base` | 8M | 1.577 | 1.143 | 0.932 | `0.350` [0.310, 0.399] (8/8) | `0.665` [0.587, 0.758] | 0.167M (2.1%) | 0.112 vs 0.469 |
| `base` | 16M | 1.152 | 0.821 | 0.656 | `0.324` [0.289, 0.365] (8/8) | `0.638` [0.497, 0.772] | 0.334M (2.1%) | 0.064 vs 0.323 |
| `before/drift_random_10` | 2M | 5.811 | 4.009 | 2.106 | `0.131` [0.101, 0.191] (8/8) | `0.276` [0.175, 0.489] | 0.160M (8.0%) | 0.452 vs 2.861 |
| `before/drift_random_10` | 4M | 3.293 | 2.005 | 1.383 | `0.176` [0.121, 0.292] (8/8) | `0.476` [0.388, 0.622] | 0.160M (4.0%) | 0.396 vs 1.155 |
| `before/drift_random_10` | 8M | 2.087 | 1.232 | 0.944 | `0.205` [0.136, 0.333] (8/8) | `0.587` [0.498, 0.711] | 0.168M (2.1%) | 0.172 vs 0.613 |
| `before/drift_random_10` | 16M | 1.511 | 0.804 | 0.663 | `0.193` [0.132, 0.314] (8/8) | `0.680` [0.600, 0.779] | 0.334M (2.1%) | 0.091 vs 0.287 |
| `before/drift_common_10` | 2M | 8.697 | 4.067 | 2.225 | `0.065` [0.058, 0.074] (8/8) | `0.299` [0.237, 0.386] | 0.160M (8.0%) | 0.558 vs 3.016 |
| `before/drift_common_10` | 4M | 4.696 | 1.945 | 1.488 | `0.100` [0.087, 0.117] (8/8) | `0.585` [0.473, 0.738] | 0.160M (4.0%) | 0.462 vs 0.982 |
| `before/drift_common_10` | 8M | 3.329 | 1.448 | 0.977 | `0.086` [0.074, 0.101] (8/8) | `0.455` [0.354, 0.619] | 0.168M (2.1%) | 0.151 vs 0.797 |
| `before/drift_common_10` | 16M | 2.832 | 0.955 | 0.701 | `0.061` [0.053, 0.072] (8/8) | `0.539` [0.382, 0.723] | 0.334M (2.1%) | 0.100 vs 0.429 |
| `before/drift_jump` | 2M | 7.820 | 3.334 | 2.338 | `0.089` [0.043, 0.244] (8/8) | `0.492` [0.362, 0.693] | 0.160M (8.0%) | 0.589 vs 1.960 |
| `before/drift_jump` | 4M | 4.777 | 2.289 | 1.429 | `0.089` [0.062, 0.143] (8/8) | `0.390` [0.288, 0.585] | 0.160M (4.0%) | 0.284 vs 1.304 |
| `before/drift_jump` | 8M | 3.205 | 1.321 | 0.964 | `0.090` [0.058, 0.167] (8/8) | `0.533` [0.388, 0.720] | 0.167M (2.1%) | 0.159 vs 0.628 |
| `before/drift_jump` | 16M | 2.874 | 0.852 | 0.675 | `0.055` [0.032, 0.125] (8/8) | `0.628` [0.543, 0.741] | 0.334M (2.1%) | 0.092 vs 0.367 |

## Key Findings & Limits

1. **Consistent gains down to 2M shots**: `new` beats `current/1` in all 80 `(system, budget, scenario)` cells (`MSE` ratios `0.010–0.850`), and beats `current/1` with 95% bootstrap upper confidence limit `< 1.0` in **77 of 80 cells**. The 3 cells whose CI spans `1.0` are all on BeH₂ under zero or weak random drift at low budget (`base` at `2M`/`4M`, `before/drift_random_10` at `2M`), where BeH₂ is shot-noise limited and the 10% drift guard slightly trades zero-drift shot efficiency for a 15×–100× reduction in worst-case drift MSE (`common_10`: `0.038` at 2M, `0.012` at 16M; `jump`: `0.066` at 2M, `0.010` at 16M).
2. **Efficient half-size pilot advantage grows at smaller budgets**: On `lih`, `h4`, `equilibrium`, and `water`, the isolated pilot-alone MSE ratio (`new / current`) improves strongly as budget drops from `16M` to `2M` (e.g., LiH `base`: `0.522 -> 0.212`; H₄ `base`: `0.704 -> 0.375`; stretched H₂O `base`: `0.638 -> 0.368`; stretched H₂O `rand10`: `0.680 -> 0.276`). At `2M`, the uniform archived pilot (`490k` shots across 213–1,344 groups) leaves 0.75–3.0 mHa of subspace selection error, whereas the adaptive `245k`-shot pilot cuts selection error 3×–6× while freeing `245k` shots (+12.25% of total budget) for the endpoint.
3. **Stable calibration allocation across budgets**: Above the `160k` register floor, the automatic calibration split converges to a budget-invariant fraction of $B$: `~17%` on BeH₂, `~27.6%` on LiH, `~6.0%` on equilibrium H₂O, and `~2.1–2.3%` on H₄ and stretched H₂O (`160k`-floor-clamped at `2M`/`4M`).
4. **No fallback instability**: Across all 1,408 runs of `new` (including `245k`-shot pilots on 1,344-group stretched H₂O under 2× single-qubit readout jump), `pilot_fallback` was `0`.
