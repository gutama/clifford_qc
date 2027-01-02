# Joint accuracy, fidelity, conditioning, measurement, and classical-cost benchmark

Generated from [`results.json.gz`](results.json.gz) under evidence contract `clifford_qc.evidence.v1`. Every quantum arm prices asymmetric single-qubit readout noise ($\alpha = 0.012$, $\beta = 0.018$, $d = 0.970$) with explicit two-circuit readout calibration shots, selection shots, and final estimation shots. Classical Selected CI (SCI) uses zero quantum shots.

## 1. Adaptive orbital selection preprocessing (Priority 1)

| System | Regime | Selected | Canonical E_p err / shots | Boys E_p err / shots | Natural E_p err / shots | Preproc (s) | Invariance (Ha) |
|---|---|---|---:|---:|---:|---:|---:|
| H₄ chain (0.90 Å, eq) | equilibrium | `natural` | 9.360 mHa / 3.34M | 12.008 mHa / 3.81M | 9.078 mHa / 3.35M | 2.56 | 7.5e-15 |
| H₄ chain (2.00 Å, stretched) | stretched | `canonical` | 51.469 mHa / 1.50M | 62.354 mHa / 218.7k | 65.582 mHa / 1.56M | 0.54 | 0.0e+00 |
| H₂···H₂ dimers (1.40 / 4.00 Å) | stretched | `boys` | 38.980 mHa / 1.71M | 12.420 mHa / 344.2k | 38.979 mHa / 1.71M | 0.59 | 3.6e-15 |
| LiH CAS(4e,4o) (1.595 Å, eq) | equilibrium | `canonical` | ≈0 mHa / 441.9k | 0.151 mHa / 590.4k | ≈0 mHa / 456.7k | 0.34 | 0.0e+00 |
| LiH CAS(4e,4o) (3.00 Å, stretched) | stretched | `natural` | ≈0 mHa / 716.3k | 9.144 mHa / 1.09M | ≈0 mHa / 643.9k | 0.36 | 1.1e-14 |
| BeH₂ CAS(4e,4o) (1.326 Å, eq) | equilibrium | `canonical` | 0.003 mHa / 282.6k | 1.240 mHa / 250.1k | 0.003 mHa / 282.6k | 0.37 | 0.0e+00 |
| BeH₂ CAS(4e,4o) (2.652 Å, stretched) | stretched | `natural` | 9.418 mHa / 450.6k | 71.395 mHa / 1.71M | 9.795 mHa / 394.8k | 0.64 | 1.2e-14 |
| H₂O CAS(6e,5o) (1.915 Å, stretched) | stretched | `natural` | 56.827 mHa / 7.80M | 56.758 mHa / 7.74M | 54.636 mHa / 7.91M | 3.68 | 2.8e-14 |

## 2. Joint accuracy (1.6 / 0.16 mHa), ground-state fidelity, rank, and conditioning

| System | Arm | Basis | M | Err (mHa) | M₁.₆ / M₀.₁₆ | Fidelity | Rank (ret/num) | κ(S̄) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| H4-eq-0.90A | SCI (canonical) | `canonical` | 12 | ≈0 | 7 / 8 | 1.000000 | 12/12 | 1.00 |
| H4-eq-0.90A | A-CASE (canonical) | `canonical` | 12 | ≈0 | 7 / 8 | 1.000000 | 12/12 | 1.00 |
| H4-eq-0.90A | A-CASE (adaptive orb) | `natural` | 12 | ≈0 | 7 / 8 | 1.000000 | 12/12 | 1.00 |
| H4-eq-0.90A | A-CASE (nonorth) | `natural` | 8 | 0.882 | 5 / — | 0.999644 | 8/8 | 592.71 |
| H4-eq-0.90A | ADAPT-GCIM | `canonical` | 12 | 7.695 | — / — | 0.994863 | 6/6 | 61.92 |
| H4-stretch-2.00A | SCI (canonical) | `canonical` | 12 | ≈0 | 12 / 12 | 1.000000 | 12/12 | 1.00 |
| H4-stretch-2.00A | A-CASE (canonical) | `canonical` | 12 | ≈0 | 12 / 12 | 1.000000 | 12/12 | 1.00 |
| H4-stretch-2.00A | A-CASE (adaptive orb) | `canonical` | 12 | ≈0 | 12 / 12 | 1.000000 | 12/12 | 1.00 |
| H4-stretch-2.00A | A-CASE (nonorth) | `canonical` | 8 | 41.726 | — / — | 0.459479 | 8/8 | 268.42 |
| H4-stretch-2.00A | ADAPT-GCIM | `canonical` | 12 | 4.057 | — / — | 0.949084 | 6/6 | 174.80 |
| H4-dimer-1.40_4.00A | SCI (canonical) | `canonical` | 12 | ≈0 | 7 / 7 | 1.000000 | 12/12 | 1.00 |
| H4-dimer-1.40_4.00A | A-CASE (canonical) | `canonical` | 12 | ≈0 | 7 / 7 | 1.000000 | 12/12 | 1.00 |
| H4-dimer-1.40_4.00A | A-CASE (adaptive orb) | `boys` | 12 | ≈0 | 4 / 4 | 1.000000 | 12/12 | 1.00 |
| H4-dimer-1.40_4.00A | A-CASE (nonorth) | `boys` | 8 | 12.419 | — / — | 0.989107 | 8/8 | 243418.78 |
| H4-dimer-1.40_4.00A | ADAPT-GCIM | `canonical` | 12 | 71.037 | — / — | 0.917597 | 5/5 | 343.92 |
| LiH-eq-1.595A-cas4e4o | SCI (canonical) | `canonical` | 10 | ≈0 | 2 / 4 | 1.000000 | 10/10 | 1.00 |
| LiH-eq-1.595A-cas4e4o | A-CASE (canonical) | `canonical` | 10 | ≈0 | 2 / 4 | 1.000000 | 10/10 | 1.00 |
| LiH-eq-1.595A-cas4e4o | A-CASE (adaptive orb) | `canonical` | 10 | ≈0 | 2 / 4 | 1.000000 | 10/10 | 1.00 |
| LiH-eq-1.595A-cas4e4o | A-CASE (nonorth) | `canonical` | 4 | ≈0 | 2 / 2 | 1.000000 | 4/4 | 224809.01 |
| LiH-eq-1.595A-cas4e4o | ADAPT-GCIM | `canonical` | 10 | 0.764 | 2 / — | 0.998822 | 6/6 | 205.97 |
| LiH-stretch-3.00A-cas4e4o | SCI (canonical) | `canonical` | 10 | ≈0 | 3 / 5 | 1.000000 | 10/10 | 1.00 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (canonical) | `canonical` | 10 | ≈0 | 3 / 5 | 1.000000 | 10/10 | 1.00 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (adaptive orb) | `natural` | 10 | ≈0 | 2 / 4 | 1.000000 | 10/10 | 1.00 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (nonorth) | `natural` | 5 | ≈0 | 2 / 4 | 1.000000 | 5/5 | 1.34 |
| LiH-stretch-3.00A-cas4e4o | ADAPT-GCIM | `canonical` | 10 | ≈0 | 3 / 9 | 1.000000 | 5/5 | 13.71 |
| BeH2-eq-1.326A-cas4e4o | SCI (canonical) | `canonical` | 12 | ≈0 | 3 / 3 | 1.000000 | 12/12 | 1.00 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (canonical) | `canonical` | 12 | ≈0 | 3 / 3 | 1.000000 | 12/12 | 1.00 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (adaptive orb) | `canonical` | 12 | ≈0 | 3 / 3 | 1.000000 | 12/12 | 1.00 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (nonorth) | `canonical` | 4 | 0.003 | 2 / 2 | 0.999998 | 4/4 | 197744.90 |
| BeH2-eq-1.326A-cas4e4o | ADAPT-GCIM | `canonical` | 12 | ≈0 | 7 / 7 | 1.000000 | 8/8 | 70.08 |
| BeH2-stretch-2.652A-cas4e4o | SCI (canonical) | `canonical` | 12 | ≈0 | 7 / 8 | 1.000000 | 12/12 | 1.00 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (canonical) | `canonical` | 12 | ≈0 | 7 / 8 | 1.000000 | 12/12 | 1.00 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (adaptive orb) | `natural` | 12 | ≈0 | 5 / 7 | 1.000000 | 12/12 | 1.00 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (nonorth) | `natural` | 7 | 7.197 | — / — | 0.986340 | 7/7 | 62.86 |
| BeH2-stretch-2.652A-cas4e4o | ADAPT-GCIM | `canonical` | 12 | ≈0 | 9 / 9 | 1.000000 | 8/8 | 88.15 |
| H2O-stretch-1.915A-cas6e5o | SCI (canonical) | `canonical` | 16 | 0.009 | 10 / 14 | 0.999981 | 16/16 | 1.00 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (canonical) | `canonical` | 16 | 0.009 | 10 / 14 | 0.999981 | 16/16 | 1.00 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (adaptive orb) | `natural` | 16 | 0.009 | 8 / 11 | 0.999989 | 16/16 | 1.00 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (nonorth) | `natural` | 8 | 90.198 | — / — | 0.723164 | 8/8 | 236545.50 |
| H2O-stretch-1.915A-cas6e5o | ADAPT-GCIM | `canonical` | 16 | 124.474 | — / — | 0.809980 | 12/12 | 274.74 |

## 3. Operator-space tail bound diagnostic (Priority 2)

Exact ground-state oracle diagnostic verifying $\Delta r_M \le E_{\mathrm{Ritz}} - E_0 \le \Lambda r_M$ with $r_M = 1 - g^\dagger S^+ g$ across orthogonal and non-orthogonal subspaces.

| System | Arm | r_M | Δ·r_M (mHa) | E_Ritz − E₀ (mHa) | Λ·r_M (mHa) | E_eff (Ha) | Trunc. loss | Bracket OK |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| H4-eq-0.90A | SCI (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-eq-0.90A | A-CASE (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-eq-0.90A | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-eq-0.90A | A-CASE (nonorth) | 3.254e-04 | 0.192 | 0.882 | 1.12 | 2.711 | 0.00e+00 | yes |
| H4-eq-0.90A | ADAPT-GCIM | 4.793e-03 | 2.825 | 7.695 | 16.44 | 1.606 | 0.00e+00 | yes |
| H4-stretch-2.00A | SCI (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-stretch-2.00A | A-CASE (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-stretch-2.00A | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-stretch-2.00A | A-CASE (nonorth) | 7.373e-02 | 3.037 | 41.726 | 113.81 | 0.566 | 0.00e+00 | yes |
| H4-stretch-2.00A | ADAPT-GCIM | 2.965e-02 | 1.221 | 4.057 | 45.77 | 0.137 | 0.00e+00 | yes |
| H4-dimer-1.40_4.00A | SCI (canonical) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-dimer-1.40_4.00A | A-CASE (canonical) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| H4-dimer-1.40_4.00A | A-CASE (adaptive orb) | 4.444e-07 | 0.000 | 0.000 | 0.00 | 0.804 | 0.00e+00 | yes |
| H4-dimer-1.40_4.00A | A-CASE (nonorth) | 9.832e-03 | 2.754 | 12.419 | 21.37 | 1.263 | 0.00e+00 | yes |
| H4-dimer-1.40_4.00A | ADAPT-GCIM | 6.682e-02 | 18.715 | 71.037 | 145.25 | 1.063 | 0.00e+00 | yes |
| LiH-eq-1.595A-cas4e4o | SCI (canonical) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-eq-1.595A-cas4e4o | A-CASE (canonical) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-eq-1.595A-cas4e4o | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | 0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-eq-1.595A-cas4e4o | A-CASE (nonorth) | 1.021e-14 | 0.000 | 0.000 | 0.00 | — | 1.01e-14 | yes |
| LiH-eq-1.595A-cas4e4o | ADAPT-GCIM | 1.154e-03 | 0.179 | 0.764 | 0.87 | 0.662 | 0.00e+00 | yes |
| LiH-stretch-3.00A-cas4e4o | SCI (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-stretch-3.00A-cas4e4o | A-CASE (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-stretch-3.00A-cas4e4o | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-stretch-3.00A-cas4e4o | A-CASE (nonorth) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| LiH-stretch-3.00A-cas4e4o | ADAPT-GCIM | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-eq-1.326A-cas4e4o | SCI (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-eq-1.326A-cas4e4o | A-CASE (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-eq-1.326A-cas4e4o | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-eq-1.326A-cas4e4o | A-CASE (nonorth) | 1.985e-06 | 0.001 | 0.003 | 0.00 | 1.664 | 0.00e+00 | yes |
| BeH2-eq-1.326A-cas4e4o | ADAPT-GCIM | 1.443e-15 | 0.000 | 0.000 | 0.00 | — | 1.44e-15 | yes |
| BeH2-stretch-2.652A-cas4e4o | SCI (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (canonical) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (adaptive orb) | 0.000e+00 | 0.000 | -0.000 | 0.00 | — | 0.00e+00 | yes |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (nonorth) | 1.105e-02 | 1.015 | 7.197 | 12.74 | 0.651 | 3.33e-16 | yes |
| BeH2-stretch-2.652A-cas4e4o | ADAPT-GCIM | 7.772e-16 | 0.000 | 0.000 | 0.00 | — | 7.77e-16 | yes |
| H2O-stretch-1.915A-cas6e5o | SCI (canonical) | 1.252e-05 | 0.000 | 0.009 | 0.02 | 0.695 | 0.00e+00 | yes |
| H2O-stretch-1.915A-cas6e5o | A-CASE (canonical) | 1.252e-05 | 0.000 | 0.009 | 0.02 | 0.695 | 0.00e+00 | yes |
| H2O-stretch-1.915A-cas6e5o | A-CASE (adaptive orb) | 9.002e-06 | 0.000 | 0.009 | 0.02 | 0.985 | 0.00e+00 | yes |
| H2O-stretch-1.915A-cas6e5o | A-CASE (nonorth) | 1.542e-01 | 3.957 | 90.198 | 269.51 | 0.585 | 8.06e-13 | yes |
| H2O-stretch-1.915A-cas6e5o | ADAPT-GCIM | 1.834e-01 | 4.705 | 124.474 | 320.49 | 0.679 | 3.33e-16 | yes |

## 4. Pauli words, measurement settings, total shots (selection + calibration + final), and classical cost

Asymptotic `Shots@1.6 mHa` and `Shots@0.16 mHa` budgets jointly allocate calibration and final estimation shots so that the achieved RMSE (including noiseless truncation bias) stays at or below target after rounding, plus explicit selection shots. The empirical finite-shot column (`Emp. med err / fid (fixed sel.)`) evaluates multi-seed readout-calibrated pencil estimation **conditional on the fixed preselected subspace** (`selection_shots = 0`; it does not resample noisy subspace-selection decisions).

| System | Arm | H words | Bank words | QWC / B2 settings | Shots@1.6 mHa (sel + cal + fin = tot) | Shots@0.16 mHa (tot) | Emp. med err / fid (fixed sel.) | Classical (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| H4-eq-0.90A | SCI (canonical) | 184 | 0 | 0 / 0 | 0 | 0 | — | 0.008 |
| H4-eq-0.90A | A-CASE (canonical) | 184 | 2720 | 332 / — | 996.24M + 889.8k + 14.81M = **1.01B** | 4.12B | 43.95 mHa / 0.9894 | 0.119 |
| H4-eq-0.90A | A-CASE (adaptive orb) | 184 | 2720 | 332 / — | 991.56M + 886.9k + 14.78M = **1.01B** | 4.10B | 60.56 mHa / 0.9850 | 2.649 |
| H4-eq-0.90A | A-CASE (nonorth) | 184 | 8192 | 510 / — | 866.19M + 787.4k + 93.01M = **959.99M** | — | 18.25 mHa / 0.9878 | 5.405 |
| H4-eq-0.90A | ADAPT-GCIM | 184 | 184 | 69 / — | — | — | 23.31 mHa / 0.9890 | 0.023 |
| H4-stretch-2.00A | SCI (canonical) | 184 | 0 | 0 / 0 | 0 | 0 | — | 0.010 |
| H4-stretch-2.00A | A-CASE (canonical) | 184 | 2720 | 318 / — | 424.33M + 1.17M + 34.11M = **459.61M** | 4.61B | 35.53 mHa / 0.8774 | 0.115 |
| H4-stretch-2.00A | A-CASE (adaptive orb) | 184 | 2720 | 318 / — | 424.33M + 1.17M + 34.11M = **459.61M** | 4.61B | 55.41 mHa / 0.7329 | 0.641 |
| H4-stretch-2.00A | A-CASE (nonorth) | 184 | 8192 | 494 / — | — | — | 115.98 mHa / 0.2823 | 2.209 |
| H4-stretch-2.00A | ADAPT-GCIM | 184 | 184 | 69 / — | — | — | 15.46 mHa / 0.9607 | 0.018 |
| H4-dimer-1.40_4.00A | SCI (canonical) | 200 | 0 | 0 / 0 | 0 | 0 | — | 0.009 |
| H4-dimer-1.40_4.00A | A-CASE (canonical) | 200 | 3040 | 344 / — | 385.70M + 767.4k + 17.15M = **403.62M** | 2.78B | 11.90 mHa / 0.9837 | 0.099 |
| H4-dimer-1.40_4.00A | A-CASE (adaptive orb) | 360 | 6184 | 642 / — | 162.93M + 326.4k + 5.43M = **168.69M** | 993.09M | 13.49 mHa / 0.9900 | 0.782 |
| H4-dimer-1.40_4.00A | A-CASE (nonorth) | 360 | 16327 | 946 / — | — | — | 15.08 mHa / 0.9879 | 6.174 |
| H4-dimer-1.40_4.00A | ADAPT-GCIM | 200 | 200 | 69 / — | — | — | 83.95 mHa / 0.9053 | 0.018 |
| LiH-eq-1.595A-cas4e4o | SCI (canonical) | 104 | 0 | 0 / 0 | 0 | 0 | — | 0.006 |
| LiH-eq-1.595A-cas4e4o | A-CASE (canonical) | 104 | 2876 | 90 / 51 | 95.09M + 55.4k + 790.7k = **95.94M** | 328.04M | 22.94 mHa / 0.9472 | 0.144 |
| LiH-eq-1.595A-cas4e4o | A-CASE (adaptive orb) | 104 | 2876 | 90 / 51 | 95.09M + 55.4k + 790.7k = **95.94M** | 328.04M | 19.17 mHa / 0.9485 | 0.473 |
| LiH-eq-1.595A-cas4e4o | A-CASE (nonorth) | 104 | 3539 | 313 / — | 110.65M + 335.8k + 159.88M = **270.87M** | 16.31B | 4.46 mHa / 0.9965 | 9.614 |
| LiH-eq-1.595A-cas4e4o | ADAPT-GCIM | 104 | 104 | 23 / — | 449.52M + 2.10M + 954.15M = **1.41B** | — | 12.15 mHa / 0.9693 | 0.012 |
| LiH-stretch-3.00A-cas4e4o | SCI (canonical) | 104 | 0 | 0 / 0 | 0 | 0 | — | 0.005 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (canonical) | 104 | 2876 | 90 / 54 | 102.61M + 84.4k + 2.70M = **105.40M** | 541.57M | 33.27 mHa / 0.8954 | 0.158 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (adaptive orb) | 104 | 2876 | 62 / 41 | 107.84M + 79.0k + 2.12M = **110.03M** | 495.55M | 16.05 mHa / 0.9069 | 0.468 |
| LiH-stretch-3.00A-cas4e4o | A-CASE (nonorth) | 104 | 4090 | 311 / — | 156.86M + 50.3k + 933.3k = **157.84M** | 499.92M | 7.39 mHa / 0.9678 | 12.242 |
| LiH-stretch-3.00A-cas4e4o | ADAPT-GCIM | 104 | 104 | 25 / — | 485.05M + 1.22M + 794.32M = **1.28B** | 80.80B | 7.58 mHa / 0.9789 | 0.012 |
| BeH2-eq-1.326A-cas4e4o | SCI (canonical) | 60 | 0 | 0 / 0 | 0 | 0 | — | 0.007 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (canonical) | 60 | 2346 | 42 / 17 | 231.54M + 98.9k + 628.2k = **232.27M** | 665.45M | 13.79 mHa / 0.9929 | 0.099 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (adaptive orb) | 60 | 2346 | 42 / 17 | 231.54M + 98.9k + 628.2k = **232.27M** | 665.45M | 17.23 mHa / 0.9927 | 0.446 |
| BeH2-eq-1.326A-cas4e4o | A-CASE (nonorth) | 60 | 1995 | 193 / 25 | 101.13M + 113.3k + 10.13M = **111.38M** | 1.28B | 5.14 mHa / 0.9933 | 3.805 |
| BeH2-eq-1.326A-cas4e4o | ADAPT-GCIM | 60 | 60 | 13 / — | 750.50M + 3.29M + 817.89M = **1.57B** | 84.04B | 20.72 mHa / 0.9494 | 0.015 |
| BeH2-stretch-2.652A-cas4e4o | SCI (canonical) | 104 | 0 | 0 / 0 | 0 | 0 | — | 0.006 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (canonical) | 104 | 3590 | 126 / 44 | 208.85M + 267.5k + 6.76M = **215.88M** | 1.24B | 10.78 mHa / 0.9667 | 0.192 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (adaptive orb) | 104 | 3590 | 126 / 46 | 198.91M + 201.0k + 4.63M = **203.73M** | 991.87M | 26.83 mHa / 0.9735 | 0.825 |
| BeH2-stretch-2.652A-cas4e4o | A-CASE (nonorth) | 104 | 4094 | 313 / — | — | — | 18.50 mHa / 0.9743 | 13.002 |
| BeH2-stretch-2.652A-cas4e4o | ADAPT-GCIM | 104 | 104 | 21 / — | 676.96M + 1.83M + 736.61M = **1.42B** | 75.58B | 8.44 mHa / 0.9885 | 0.012 |
| H2O-stretch-1.915A-cas6e5o | SCI (canonical) | 251 | 0 | 0 / 0 | 0 | 0 | — | 0.016 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (canonical) | 251 | 7168 | 716 / — | 13.06B + 1.68M + 76.08M = **13.14B** | 41.23B | 451.98 mHa / 0.4922 | 0.205 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (adaptive orb) | 251 | 7168 | 731 / — | 13.09B + 1.62M + 71.97M = **13.17B** | 40.90B | 365.48 mHa / 0.4949 | 3.885 |
| H2O-stretch-1.915A-cas6e5o | A-CASE (nonorth) | 251 | 56240 | 2633 / — | — | — | 125.10 mHa / 0.6468 | 12.394 |
| H2O-stretch-1.915A-cas6e5o | ADAPT-GCIM | 251 | 251 | 77 / — | — | — | 1337.39 mHa / 0.0115 | 0.033 |
