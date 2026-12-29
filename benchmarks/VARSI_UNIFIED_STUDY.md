# Unified Adaptive Measurement Study: Symplectic VarSI, Calibrated Basis Discovery, and Decoupled Pilot/Endpoint Composition

- **Runner**: [`varsi_unified_study.py`](varsi_unified_study.py)
- **Ledger**: [`varsi_unified_study.json`](varsi_unified_study.json) (`schema = "varsi_unified_study.v1"`, `evidence_role = "exploratory_unified_study"`, `total_shots = 16,000,000`)
- **Core Library Modules (NumPy-only compatible)**:
  - [`clifford_qc/measurement/varsi.py`](../clifford_qc/measurement/varsi.py) — symplectic $O(n)$ isotropic-basis `SI`, `VarSI-O`, `VarSI-R`, `VarSI-OR`, `VarSI-G`, ratio-influence $O_{\mathrm{eff}}$, Rowland post-hoc & ad-hoc repacking, lazy covariance providers, and multi-candidate portfolio selection
  - [`clifford_qc/measurement/sector_optimization.py`](../clifford_qc/measurement/sector_optimization.py) — factored block-diagonal + low-rank Woodbury sector-constrained QP (`APw = Ac`), exact Woodbury+Schur calibrated group pricing (`price_candidate_group`, `select_calibrated_groups`), and off-list SCCG (`run_sccg_expansion`)
  - [`clifford_qc/measurement/adaptive_planner.py`](../clifford_qc/measurement/adaptive_planner.py) — correlated readout/drift/electron-loss Jacobians (`local_decay` and `global_mixture`), closed-form calibration-shot splitting, drift/loss-aware endpoint QP, full-covariance `SubspaceGLSPilot`, and decoupled pilot/endpoint basis design (`design_decoupled_bases`)
- **Tests**: [`../tests/test_varsi.py`](../tests/test_varsi.py) (`17`), [`../tests/test_sector_optimization.py`](../tests/test_sector_optimization.py) (`7`), [`../tests/test_adaptive_planner.py`](../tests/test_adaptive_planner.py) (`8`), [`../tests/test_varsi_unified_study.py`](../tests/test_varsi_unified_study.py) (`6`, including NumPy-only fallback and committed ledger invariant checks)
- **Scope**: Exploratory simulation study on fresh exploratory families (`dev = 10000`, Experiment 2 evaluation `10100–10105`, Experiment 3 evaluation `10200–10203`). No archived benchmark records, frozen declarations, or hashed scripts were modified.

---

## Experiment 1 — Phase 1 Arms A–H, Rowland Repacking, Ratio-Aware $O_{\mathrm{eff}}$, and 16,811-Word H₂O Scaling

Compares the existing repository grouping against symplectic `SI`, `VarSI-O`, `VarSI-R`, and `VarSI-OR` at hardware pair-commutativity ($k = 2$, $\le 1$ CZ per pair) and full commutativity ($k = n$ on 8-qubit banks), using $O(1)$ lazy `DeterminantCovariance` on Hartree–Fock banks and lazy `StatevectorCovariance` on correlated multi-determinant states (zero dense $W \times W$ covariance allocation).

### 1A. Disjoint Continuous Measurement Cost $(\sum_g \sqrt{V_g})^2$ ($k = 2$ and Full Commutativity $k = n$)

| System ($n$, $W$) | Dense Pairs | Existing ($G$, $k=2$) | `SI` ($k=2$) | `VarSI-O` ($k=2$) | `VarSI-R` ($k=2$) | `VarSI-OR` ($k=2$) | `VarSI-OR` Lazy Queries (% of Dense) | Portfolio Winner ($k=2$) | `SI` $\to$ Best VarSI ($k=n$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `beh2` (8q, 295) | 43,660 | 0.426601 (32) | 0.283449 (33) | 0.283449 (32) | **0.088511** (32) | **0.088511** (32) | 15,487 (35.5%) | `varsi_or` | 0.223018 $\to$ 0.220699 (13) |
| `lih` (8q, 1,411) | 996,166 | 1.182569 (213) | 0.139031 (212) | 0.139031 (210) | **0.093073** (212) | **0.093073** (210) | 78,418 (7.9%) | `varsi_or` | 0.221534 $\to$ 0.195847 (66) |
| `h4` (8q, 2,719) | 3,697,840 | 56.299678 (433) | 41.955065 (382) | 41.955065 (381) | **31.251776** (382) | **31.251776** (381) | 161,768 (4.4%) | `varsi_or` | 21.601979 $\to$ **7.710408** (72, −64.3%) |
| `beh2_corr_q20` (8q, 295) | 43,660 | 14.667311 (32) | 4.416727 (31) | 4.416727 (31) | **3.570109** (31) | **3.570109** (31) | 12,154 (27.8%) | `varsi_or` | 2.143518 $\to$ **1.527584** (14, −28.7%) |
| `hubbard4_u2` (8q, 237) | 28,203 | 69.683193 (44) | **18.869391** (45) | 19.079410 (44) | **18.869391** (45) | 19.079410 (44) | 1,147 (4.1%) | `si` | **13.917357** (33) |
| `water` (10q, 16,811) | 141,313,266 | 174.863421 (1,344) | 62.108599 (1,209) | 62.108599 (1,208) | **32.474106** (1,209) | **32.474106** (1,208) | 1,379,260 (**0.98%**) | `varsi_or` | — |

- **16,811-word stretched H₂O scaling**: Symplectic `VarSI-OR` ($k = 2$, 4 sweeps over top 2,000 active words, 506 accepted relocations) reduces the disjoint shot cost from `62.108599` (`SI`) to **`32.474106`** (**−47.7%** vs `SI`, **−81.4%** vs existing `174.863421`, with `1,208` settings vs `1,344`) in **7.93 s** while issuing only `1.38M` lazy covariance queries (**0.98%** of the `141.3M`-pair dense matrix, avoiding the 2.11 GiB dense allocation).
- **Portfolio selection matters**: On `hubbard4_u2`, `SI` edges out `VarSI-O` (`18.869391` vs `19.079410`) and `select_grouping_candidate` automatically selects `si`, confirming the value of evaluating a candidate portfolio rather than hard-coding one heuristic.

### 1B. Overlapping Splitting Arms A–H: Wordwise ($Pw = c$) vs. Sector-Constrained ($APw = Ac$) vs. Rowland Ad-Hoc Repacking

| System | Base Grouping ($G$) | Post-Hoc Mean Mult. | Ad-Hoc Mean Mult. | Wordwise $Pw = c$ | Sector $APw = Ac$ | Ad-Hoc + Sector $APw = Ac$ | $J_{\mathrm{sector}}^* \le J_{\mathrm{wordwise}}^*$ |
|---|---|---:|---:|---:|---:|---:|:---:|
| `beh2` | `existing` (32) | 2.268 | 2.539 | 0.135525 | 0.000006 | 0.000006 | True |
| `beh2` | `si` (33) | 2.363 | 2.634 | 0.064652 | 0.000006 | 0.000006 | True |
| `beh2` | `varsi_r` (32) | 2.312 | 2.597 | **0.064362** | 0.000006 | 0.000006 | True |
| `beh2` | `varsi_or` (32) | 2.234 | 2.546 | 0.064363 | 0.000006 | 0.000006 | True |
| `lih` | `existing` (213) | 3.219 | 3.662 | 0.024253 | 0.000151 | 0.000149 | True |
| `lih` | `si` (212) | 3.215 | 3.578 | 0.020247 | 0.000085 | 0.000085 | True |
| `lih` | `varsi_o` (210) | 3.202 | 3.551 | 0.020340 | 0.000056 | 0.000056 | True |
| `lih` | `varsi_r` (212) | 3.234 | 3.577 | **0.019895** | 0.000054 | 0.000055 | True |
| `lih` | `varsi_or` (210) | 3.221 | 3.549 | 0.019936 | **0.000053** | **0.000053** | True |
| `beh2_corr_q20` | `existing` (32) | 2.268 | 2.539 | 3.770759 | 1.257919 | 1.257919 | True |
| `beh2_corr_q20` | `si` / `varsi_*` (31) | 2.275–2.302 | 2.546 | **3.452075** | **1.255658** | 1.258248 | True |
| `hubbard4_u2` | `existing` (44) | 2.198 | 2.338 | **14.841816** | **14.485884** | **14.211995** | True |
| `hubbard4_u2` | `si` / `varsi_r` (45) | 2.156 | 2.312 | 15.696439 | 15.448650 | 15.365487 | True |
| `hubbard4_u2` | `varsi_o` / `varsi_or` (44) | 2.059 | 2.160 | 15.637680 | 15.476607 | 15.092985 | True |

- **Exact theorem confirmed (`20/20` arms)**: $J_{\mathrm{sector}}^* \le J_{\mathrm{wordwise}}^*$ holds on every single arm across all tested systems, and ad-hoc repacking with GF(2)-span completion strictly increases mean reader multiplicity on `20/20` arms.
- **Complementary gains**: On `lih`, combining `VarSI-OR` with sector-constrained splitting ($APw = Ac$) reduces the overlapping variance by **64.9%** below existing + $APw = Ac$ (`0.000151` $\to$ `0.000053`) and **37.6%** below `SI` + $APw = Ac$ (`0.000085` $\to$ `0.000053`). On `hubbard4_u2`, ad-hoc repacking further lowers sector-constrained variance on every base partition (`14.486` $\to$ `14.212` on existing, `15.477` $\to$ `15.093` on `VarSI-OR`).

### 1C. Ratio-Aware $O_{\mathrm{eff}} = O_R / D - (R / D^2) O_D$ vs. Numerator-Only $O_R$ (Pilot Shift Offset `0.25`)

| System | Numerator-Only on $O_{\mathrm{eff}}$ | Ratio-Aware on $O_{\mathrm{eff}}$ | Relative Reduction |
|---|---:|---:|---:|
| `beh2` | 0.091028 | **0.088511** | **+2.76%** |
| `lih` | 0.087433 | 0.093073 | −6.45% |
| `h4` | 32.072634 | **31.251776** | **+2.56%** |
| `beh2_corr_q20` | 3.598744 | **3.570109** | **+0.80%** |
| `hubbard4_u2` | 19.079410 | 19.079410 | 0.00% |
| `water` | 32.889986 | **32.474106** | **+1.26%** |

Ratio-aware `VarSI-OR` directly reduces $O_{\mathrm{eff}}$ variance on 4 of 6 banks (`beh2`, `h4`, `beh2_corr_q20`, `water`), ties on `hubbard4_u2`, and encounters a worse local minimum on `lih` (−6.45%), reinforcing portfolio comparison of candidate partitions on the exact $O_{\mathrm{eff}}$ objective.

---

## Experiment 2 — Calibration-, Drift-, Loss-, and Gate-Aware Basis Discovery vs. Shot-Only Search

Evaluates libraries discovered on held-out dev family `10000` using `select_calibrated_groups` (exact Woodbury+Schur pricing `price_candidate_group` over correlated block readout + 10% drift + local-decay electron loss + gate sensitivity Jacobians) against `existing` settings and the archived `shot_only_lib` (`h2o_adaptive_groups.py`), all evaluated under the **same** `DriftPlanner` on fresh paired families `10100–10105` ($N = 6$) across all four readout-drift scenarios.

### 2A. Held-Out Discovery Diagnostics (`dev_family = 10000`)

| System ($G$) | Replaced Settings | Monotonic Calibrated Objective Trace ($\text{mHa}^2$) | Discovery Drop | Mean CZ / Shot (`existing` / `shot_only` / **`calibrated`**) | Mean Cal. Shots M (`existing` / `shot_only` / `calibrated`) |
|---|---:|---|---:|---|---|
| `beh2` (32) | 16 (2 rds) | `0.071184` $\to$ `0.057975` $\to$ **`0.055426`** | **−22.1%** | 2.236 / 2.015 / **1.703** (−23.8% vs exist.) | 3.623 / 3.471 / 3.521 |
| `lih` (213) | 17 (1 rd) | `0.062201` $\to$ **`0.051325`** | **−17.5%** | 0.792 / 0.550 / **0.674** (−14.9% vs exist.) | 3.012 / 3.112 / 3.042 |
| `h4` (433) | 48 (2 rds) | `0.671982` $\to$ `0.531795` $\to$ **`0.466334`** | **−30.6%** | 1.086 / 1.145 / 1.181 | 0.339 / 0.364 / 0.354 |

### 2B. Fresh Paired Test Evaluation (Families `10100–10105`, RMSE in mHa, All Under `DriftPlanner`)

| Molecule | Scenario | `existing` RMSE | `shot_only_lib` RMSE | **`calibrated_lib` RMSE** | Cal. $\div$ Existing MSE | Cal. $\div$ Shot-Only MSE |
|---|---|---:|---:|---:|---:|---:|
| `beh2` | `base` | 0.2200 | 0.2136 | **0.2130** | **0.9378** | **0.9947** |
| `beh2` | `drift_random_10` | 0.2491 | 0.2141 | 0.2277 | **0.8350** | 1.1312 |
| `beh2` | `drift_common_10` | 0.2349 | 0.2276 | **0.2260** | **0.9256** | **0.9861** |
| `beh2` | `drift_jump` | 0.2774 | 0.2286 | 0.2340 | **0.7117** | 1.0484 |
| `lih` | `base` | 0.1673 | 0.1327 | 0.1566 | **0.8764** | 1.3920 |
| `lih` | `drift_random_10` | 0.1959 | 0.1620 | 0.1881 | **0.9223** | 1.3482 |
| `lih` | `drift_common_10` | 0.3015 | 0.2628 | 0.2985 | **0.9801** | 1.2907 |
| `lih` | `drift_jump` | 0.1790 | 0.1441 | 0.1776 | **0.9846** | 1.5189 |
| `h4` | `base` | 0.7333 | 0.6245 | 0.6867 | **0.8770** | 1.2092 |
| `h4` | `drift_random_10` | 0.7396 | 0.6303 | 0.6942 | **0.8810** | 1.2132 |
| `h4` | `drift_common_10` | 0.7627 | 0.6527 | 0.7159 | **0.8811** | 1.2031 |
| `h4` | `drift_jump` | 0.7489 | 0.6359 | 0.6997 | **0.8731** | 1.2110 |

- **Strictly beats `existing` in 12/12 `(molecule, scenario)` cells** (`0.712×–0.985×` MSE), unlike the earlier archived-planner result in [`ADAPTIVE_GROUPS_OTHER_MOLECULES.md`](ADAPTIVE_GROUPS_OTHER_MOLECULES.md) where shot-only discovery degraded `lih` (`1.34×`) and `beh2` (`1.07×`).
- **BeH₂ gate + accuracy win**: `calibrated_lib` achieves the lowest RMSE on `base` (`0.2130` mHa) and `drift_common_10` (`0.2260` mHa) while reducing 2-qubit CZ gates per shot by **23.8%** vs `existing` (`1.703` vs `2.236`) and **15.5%** vs `shot_only_lib` (`2.015`).
- **Honest comparison with `shot_only_lib` under `DriftPlanner`**: When paired with the modern `DriftPlanner` (which dynamically shifts `3.0–3.5M` calibration shots to absorb readout error), `shot_only_lib` (built over deeper multi-round full-space searches replacing a much larger fraction of the 213 LiH and 433 H₄ settings) still attains lower RMSE on LiH and H₄ than 1–2 rounds of `calibrated_lib` (`17/213` and `48/433` replacements). Initializing calibrated Woodbury+Schur refinement from `shot_only_lib` or running deeper calibrated rounds is a clear next lever.

---

## Experiment 3 — Unified Composition of All Four Levers + Decoupled Pilot/Endpoint Bases ($\mathcal{G}_{\mathrm{pilot}} \ne \mathcal{G}_{\mathrm{endpoint}}$)

Composes all levers at strictly matched `16,000,000` total shots on `beh2` (HF, mHa), `beh2_corr_q20` (correlated 80/20 two-determinant subspace, mHa), and `hubbard4_u2` (open-chain 4-site Hubbard $U = 2 \to U = 4$ correlated subspace, m$t$) across fresh families `10200–10203` ($N = 4$) under correlated 3-qubit readout blocks, global-mixture electron loss (`0.001`), and `base` vs. `drift_common_10`.

**Oracle planning.** Every arm, including `baseline`, takes its endpoint covariances and Jacobians from the exact state's probabilities, not from the sampled pilot histograms. The pilot library and the correlated endpoint libraries are also designed from the exact state. Only the subspace direction, the shift and the readout calibration come from sampled data. These RMSE values are therefore not deployable performance estimates (`planning_inputs = "exact_state_oracle"` in the ledger). The arms are:

- **`baseline`**: `3.92M` uniform pilot on existing groups, fixed `320k` calibration, uniform endpoint counts, target readers only.
- **`cal_groups`**: `1.96M` full-covariance `SubspaceGLSPilot`, calibrated endpoint groups (`16/32` BeH₂, `14/32` BeH₂ 80/20, `7/44` Hubbard), adaptive calibration split + drift/loss-aware endpoint QP, target readers only.
- **`sccg_only`**: `1.96M` `SubspaceGLSPilot`, existing endpoint groups + adaptive drift/loss planner + off-list SCCG readers (`40` added on BeH₂/BeH₂-corr, `8` on Hubbard).
- **`unified_shared`**: Calibrated endpoint groups + off-list SCCG + adaptive drift/loss planner + `1.96M` GLS pilot on the shared endpoint basis.
- **`unified_decoupled`**: Full unified pipeline with a **dedicated multi-objective transition-functional pilot basis** $\mathcal{G}_{\mathrm{pilot}} \ne \mathcal{G}_{\mathrm{endpoint}}$ (`21`, `18`, and `33` distinct pilot settings respectively).

| Case (Units) | Scenario | `baseline` RMSE (Sel) | `cal_groups` RMSE (Sel) | `sccg_only` RMSE (Sel) | **`unified_shared` RMSE (Sel)** | **`unified_decoupled` RMSE (Sel)** | Best Unified $\div$ Baseline MSE |
|---|---|---:|---:|---:|---:|---:|---:|
| `beh2` (mHa) | `base` | 0.2822 (0.0621) | 0.1328 (0.0044) | 0.0441 (0.0044) | 0.0360 (0.0044) | **0.0346** (0.0051) | **0.0150** (**66.7×**) |
| `beh2` (mHa) | `drift_common_10` | 2.7428 (0.1038) | 0.1697 (0.0060) | 0.0631 (0.0060) | **0.0547** (0.0060) | 0.0604 (**0.0042**) | **0.0004** (**2,500×**) |
| `beh2_corr_q20` (mHa) | `base` | 1.0154 (0.1563) | 0.6360 (0.0373) | 0.5474 (0.0373) | 0.5460 (0.0373) | **0.5122** (**0.0159**) | **0.2545** (**3.9×**) |
| `beh2_corr_q20` (mHa) | `drift_common_10` | 14.0563 (0.3612) | 0.7264 (0.1949) | **0.5916** (0.1949) | 0.7037 (0.1949) | 0.6582 (**0.1939**) | 0.0022 (455×; `sccg`: **0.0018**) |
| `hubbard4_u2` (m$t$) | `base` | 5.4475 (0.0970) | 5.8255 (0.1480) | **4.2735** (0.1480) | 4.6517 (0.1480) | 4.9852 (0.2146) | 0.7292 (`sccg`: **0.6154**) |
| `hubbard4_u2` (m$t$) | `drift_common_10` | 77.4069 (0.1531) | 6.8123 (0.1786) | **4.8786** (0.1786) | 5.8330 (0.1786) | 5.6044 (**0.1471**) | **0.0052** (**192×**) |

### Key Composition Findings & Honest Limits

1. **Calibrated groups + SCCG compound on BeH₂ (HF), and only partly on correlated 80/20**: On `beh2` (`base`), composing calibrated endpoint groups (`0.1328` mHa) with off-list SCCG (`0.0441` mHa) lowers RMSE further to `0.0360` mHa (`unified_shared`) and **`0.0346` mHa** (`unified_decoupled`), a **66.7× MSE reduction** over baseline at matched 16M shots; under 10% drift, `unified_shared` reaches **`0.0547` mHa** (**2,500× MSE reduction**). On correlated `beh2_corr_q20` in `base`, `unified_shared` (`0.5460` mHa) beats `cal_groups` (`0.6360`) but only ties `sccg_only` (`0.5474`), and `unified_decoupled` leads (`0.5122` mHa). Under 10% drift, `sccg_only` on the existing groups leads (`0.5916` mHa) and both unified arms trail it (`0.6582` and `0.7037`).
2. **Decoupled pilot basis lowers selection error where transition functionals differ from endpoint targets**: `unified_decoupled` attains the lowest selection error on `beh2` drift (`0.0042` vs `0.0060` mHa), `beh2_corr_q20` base (`0.0159` vs `0.0373` mHa, **10× below** the double-size uniform baseline pilot), and `hubbard4_u2` drift (`0.1471` vs `0.1786` m$t$).
3. **Honest limit on `hubbard4_u2` under random crosstalk reshuffling**: Replacing `7/44` symmetric lattice groups using a single held-out dev family with a different random 3-qubit crosstalk partition slightly trails keeping the original lattice groups + SCCG (`4.65–4.99` vs `4.27` m$t$ in `base`; `5.60–5.83` vs `4.88` m$t$ under drift, still **175×–192×** lower MSE than baseline's `77.41` m$t$). This shows calibrated basis discovery should be refreshed against the device's actual crosstalk map (or gated via candidate validation against the existing library).
4. **Simulation scope**: Small exploratory family counts ($N = 6$ in Exp. 2, $N = 4$ in Exp. 3); Experiment 3 evaluates first-order population endpoint risk on sampled pilot directions and calibrations (without full finite-shot endpoint Monte Carlo resampling or coherent ZZ gate attenuation, which remain covered by `correlated_combined.py`). No hardware claim is made.

---

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.varsi_unified_study \
  --output benchmarks/varsi_unified_study.json
python3 -m pytest -v tests/test_varsi.py tests/test_sector_optimization.py \
  tests/test_adaptive_planner.py tests/test_varsi_unified_study.py
```
