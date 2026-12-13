# Stretched H2O: scalable covariance-optimal coefficient splitting

[Declaration](h2o_split_endpoint_declaration.json) ·
[record](h2o_split_endpoint_results.json.gz) ·
[pilot histograms](h2o_split_endpoint_pilot_histograms.json.gz) ·
[producer](../../benchmarks/run_h2o_split_endpoint.py) ·
[checker](../../benchmarks/check_h2o_split_endpoint.py)

The [pooled two-stage pilot](H2O_POOLED_PILOT.md) lowered stretched-H2O
direction selection error from 92.65 to 13.43 mHa, leaving held-out endpoint
measurement error at 14.32 mHa (projected ~40M endpoint shots for 1.6 mHa vs.
~4.2M pilot shots). Overlapping coefficient splitting could not run on that
bank because 16,811 active words and 91,208 alternate readers exceeded the
dense word-dual solver's 2,048-word and 16,384-variable caps.

We replace the dense word-dual bottleneck for variance-only splitting with an
exact degree-1-reduced sparse/matrix-free Jacobi-PCG solver
([`_scalable_split.py`](../../clifford_qc/measurement/_scalable_split.py)),
and preregister a three-arm matched-budget comparison on the full 16,811-word
bank.

## Design

- **Bank.** The frozen stretched-H2O bank (10 qubits, seven directions,
  16,811 measured Pauli words, 1,344 compiled `k=2` sorted-insertion
  graph-state settings, 91,208 alternate readers), with ideal joint shots from
  the Hartree–Fock determinant. No noise and no calibration.
- **Shared pilot.** Each of 32 fresh paired families runs the PR #210
  `direction_pooled` two-stage pilot: 249,984 uniform stage-one shots (186 per
  setting) plus 249,984 direction-targeted stage-two shots, combined by
  shot-weighted per-word pooling to freeze one raw lowest-Ritz direction scaled
  so its pilot denominator is one, shifted by its pilot ground Ritz value.
- **Pilot covariance source.** All three endpoint arms plan from stage-one
  uniform observations only (186 shots/setting, unbiased fixed-design sample
  covariance, strictly independent of the held-out endpoint draws):
  `include_overlaps=False` for `assigned` and `include_overlaps=True` on the
  exact same stage-one histograms for the split arms. Lossless joint histograms
  for both stage one and stage two are retained in the SHA-256-bound companion
  file for future pooled-covariance studies without regenerating pilots.
- **Three endpoint arms.** Each arm measures the identical frozen direction on
  500,032 fresh independent shots with protected allocation (`range_fraction =
  0.25`, `minimum = 2`, `iterations = 2`, `target_weights = [1.0, 0.1]`),
  Hoeffding fixed-direction intervals (`δ = 0.05`), and the existing quotient
  rule (`denominator_floor = 0.05`, `z = 1.645`):

  | Arm | Split | Ridge (single-shot variance units) | Role |
  | --- | --- | ---: | --- |
  | `assigned` | `False` | — | Control (PR #210 endpoint) |
  | `split_default` | `True` | `0.001` | Existing-default benchmark |
  | `split_regularized` | `True` | `0.10` | Primary |

  Each arm spends 1,000,000 shots; counting the shared two-stage pilot once per
  family gives 64,002,048 distinct simulated physical shots.
- **Primary decision rule.** Compare `split_regularized` against `assigned`
  family by family on absolute held-out endpoint error
  $| \hat E - E_{\text{exact}}(c) |$ by a two-sided exact sign test at
  $\alpha = 0.05$ (wins > losses, $p < 0.05$; any solver failure or unresolved
  endpoint counts as $+\infty$), **and** require at least a 25% reduction in
  median absolute endpoint error.

The declaration, scalable solver, producer, and checker landed in result-free
commits `6222f1f` and `1847821` (pure vectorization and deterministic shard
checkpointing, declaration bytes unchanged) before any declared record was
produced. The committed records come from `1847821` on Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, one numerical thread.

## Result

Shared two-stage pilot selection error had a median of **12.84 mHa** (p90
24.56 mHa, 0/32 within 1.6 mHa), closely replicating PR #210 (13.43 mHa). All
32 families kept full rank 7 and resolved every endpoint without fallback.
Every arm covered the exact frozen quotient in **32/32** families. Both split
arms converged within the CG iteration limit with a maximum coefficient
conservation error of $2.22 \times 10^{-16}$.

Across the 64 split plans the largest absolute duality gap was
$2.71 \times 10^{-20}$. The largest gap relative to the primal objective was
$8.55 \times 10^{-16}$. The registered v1 field `relative_duality_gap` used
$\max(1, |P|)$ as its denominator. All primal objectives $P$ here were below
one, so this historical field measures the absolute gap. The audit checks the
original convention and reports both quantities from the stored objectives.

| Arm | Median EP error (mHa) | p90 EP | EP RMSE | EP ≤ 1.6 mHa | Median bank error | Bank RMSE | Bank ≤ 1.6 mHa | Below exact ground | Covered | Median width (mHa) | Pred SE (mHa) | Obs SE (mHa) | Obs/Pred Var | Implied shot eff. | Max CG iters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `assigned` | 14.05 | 39.34 | 25.32 | 2/32 | 22.85 | 30.45 | 2/32 | 9 | 32/32 | 483.2 | 21.53 | 21.58 | 1.00× | 1.00× | — |
| `split_default` (`0.001`) | 14.44 | 33.37 | 22.42 | 0/32 | 23.07 | 27.49 | 3/32 | 8 | 32/32 | 5,445.9 | 4.62 | 27.21 | 34.79× | 0.95× | 1,201 |
| `split_regularized` (`0.10`) | **5.97** | **20.33** | **10.93** | **6/32** | **12.96** | **22.58** | 0/32 | **3** | 32/32 | 984.4 | 6.23 | **10.30** | **2.67×** | **5.53×** | **92** |

All errors are absolute medians in mHa except RMSE and counts. Endpoint error
is relative to the exact quotient of the family's frozen direction; bank error
is relative to the exact bank root.

**Both primary criteria pass; the declared outcome is `adopt_regularized`.**

- **Primary (`split_regularized` vs. `assigned`):** `split_regularized` won in
  **23 of 32** families on held-out endpoint error (two-sided exact sign test
  $p = 0.0201$, median paired gain 8.64 mHa) and cut median absolute endpoint
  error by **57.5%** (from 14.05 to 5.97 mHa), far exceeding the 25% practical
  threshold. Empirical endpoint RMSE dropped 2.32× (25.32 to 10.93 mHa) and
  median observed SE dropped 2.09× (21.58 to 10.30 mHa), implying a **5.53×**
  endpoint shot-efficiency gain (projected 1.6 mHa endpoint budget down from
  **38.6 M** to **7.0 M** shots).
- **Default ridge overfits rank-deficient stage-one covariance:** At the
  existing default `ridge = 0.001`, `split_default` showed no median endpoint
  improvement over `assigned` (14.44 vs. 14.05 mHa, −2.7%, 18/32 wins,
  $p = 0.597$). The discrepancy is consistent with covariance overfitting.
  Stage-one uniform sampling draws 186 shots per setting while readable
  blocks reach 255 words, so `split_default` predicts a 4.62 mHa SE while
  observing 27.21 mHa (**34.8×** observed-to-predicted variance inflation) and
  inflating Hoeffding interval width 11.3× to 5,446 mHa.
- **Regularization reduces variance underprediction.** In the descriptive
  `split_regularized` vs. `split_default` comparison, `ridge = 0.10` won in
  **23 of 32** families on endpoint error ($p = 0.0201$, 58.6% median
  reduction), cut the observed-to-predicted variance ratio from 34.8× to
  **2.67×**, narrowed median Hoeffding width 5.5× (5,446 to 984 mHa), and
  converged 13× faster (max 92 vs. 1,201 CG iterations).
- **Bank error is now pilot-selection-limited:** `split_regularized` reduced
  median held-out bank error from 22.85 to **12.96 mHa** (43.3% reduction,
  20/32 wins, $p = 0.215$ descriptive; bank RMSE 22.58 vs. 30.45 mHa;
  below-exact-ground overshoots reduced from 9/32 to 3/32). Because the shared
  pilot direction already sits a median 12.84 mHa above the bank root, 0/32
  `split_regularized` bank estimates fell within 1.6 mHa (versus 2/32 and 3/32
  for the noisier arms where occasional large negative endpoint fluctuations
  offset positive selection bias), while 6/32 `split_regularized` endpoints
  fell within 1.6 mHa of their own frozen quotient.
- **Remaining variance headroom:** Even at `ridge = 0.10`, the 2.67×
  observed-to-predicted variance ratio (6.23 mHa predicted vs. 10.30 mHa
  observed SE, compared to the ~7.04 mHa exact-HF population SE at
  `ridge = 0.10`) shows residual finite-sample covariance noise from 186-shot
  stage-one estimation. Combining pooled stage-1+2 pilot covariances (already
  retained in the companion histograms) with sample-size-aware regularization
  is the direct next lever.

## Limitations

- One geometry and one frozen 16,811-word bank; Hartree–Fock reference; ideal
  unbiased joint shots with no readout or gate noise.
- Fixed engineering choice `ridge = 0.10`; no claim that 0.10 is optimal.
- Hoeffding fixed-direction intervals remain conservative and widen from
  483 mHa (`assigned`) to 984 mHa (`split_regularized`) because signed
  overlapping splits increase the $\ell_1$ score range while lowering variance.
- End-to-end chemical accuracy (1.6 mHa bank error) remains unverified at one
  million shots; projected budgets are now balanced (~4.0M pilot shots vs.
  ~7.0M endpoint shots for separate 1.6 mHa components).

## Reproduce

Run the producer at registered commit `1847821a5fc687ff2ac063342ae08d45f9fd34bf`
(Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, one numerical thread):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_h2o_split_endpoint.py --execute \
    --registered-commit 1847821a5fc687ff2ac063342ae08d45f9fd34bf \
    --output work/h2o_split_endpoint_results.json.gz --jobs 2
```

The audit recompiles the frozen settings, checks both stages’ observation
digests and reconstructs all 1,075,904 signed word tallies from the joint
histograms before accepting the pilot directions. It checks each solver
receipt against the declared tolerance and iteration limit.

Audit the committed record (SHA-256
`6a0e9e68918d5c0893501657f9b42d22245c8a927d449cfc8451683995f1e804`, companion
pilot histograms SHA-256
`739016b07b6d8dba74f7142abcb21de8712db714e9a83fb2846d7eccbb1796bc`) or a replay:

```bash
python benchmarks/check_h2o_split_endpoint.py
python benchmarks/check_h2o_split_endpoint.py --result work/h2o_split_endpoint_results.json.gz
```
