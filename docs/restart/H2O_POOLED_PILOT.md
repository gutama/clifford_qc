# Stretched H2O: pooled two-stage pilot with a held-out endpoint

[Declaration](h2o_pooled_pilot_declaration.json) ·
[record](h2o_pooled_pilot_results.json.gz) ·
[producer](../../benchmarks/run_h2o_pooled_pilot.py) ·
[checker](../../benchmarks/check_h2o_pooled_pilot.py)

The [direction pilot](H2O_DIRECTION_PILOT.md) combined its two stages with
fixed equal weights. An exploratory re-analysis of its draws showed that
shot-weighted pooling cut the median exact direction error from 92 mHa to
about 13 mHa. This preregistered screen tests that on fresh seeds and adds
what the direction pilot left out: a held-out endpoint energy for every
pilot direction.

## Design

- **Bank.** The frozen stretched-H2O bank (10 qubits, seven directions,
  16,811 measured words), with ideal joint shots from the Hartree–Fock
  determinant. No noise and no calibration.
- **Stages.** In each of 32 families, a shared uniform first stage (249,984
  shots, 186 on each of the 1,344 settings) plans three second stages of the
  same size: uniform, endpoint-targeted and direction-targeted. The targeted
  stages use the same protected allocations as the direction pilot.
- **Arms.** Each arm freezes the raw lowest-Ritz direction of its own pilot
  pencil, scaled so its pilot denominator is one, and shifts by its pilot
  Ritz value:

  | Arm | Second stage | Pilot pencil |
  | --- | --- | --- |
  | `uniform` (control) | uniform | both stages pooled |
  | `endpoint_pooled` | endpoint-targeted | shot-weighted: each word's +1 counts and shots summed over both stages |
  | `direction_pooled` (primary) | direction-targeted | shot-weighted |
  | `direction_stage2` | direction-targeted | stage two alone: strictly unbiased, stage one only plans |

- **Endpoint.** Every direction is then measured by the current
  covariance-aware endpoint on 500,032 fresh shots: protected allocation from
  stage-one moments, assigned coefficients, and a Hoeffding rectangle with
  δ = 0.05. Each arm spends exactly 1,000,000 shots, and the record holds
  96,002,048 physical shots.
- **Primary tests.** `direction_pooled` against `uniform`, family by family,
  each by a two-sided exact sign test at α = 0.05:
  - P1, exact selection error;
  - P2, absolute held-out bank error.
- **Audit data.** The record keeps every pilot stage's per-word tallies and
  the word-to-entry map, so the checker rebuilds every pilot direction
  without a replay.

The declaration and producer were pushed at `4321f48d`, and the draft PR
opened at 09:53:39Z, before the declared seeds ran. The record comes from
that commit.

## Result

| Arm | Median selection error (mHa) | p90 | Median endpoint error | Median bank error | p90 bank error | Bank error within 1.6 mHa | Below exact ground | Covered | Median width | Median SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform` | 92.65 | 161.02 | 12.44 | 92.46 | 162.95 | 0 | 0 | 32/32 | 606.0 | 25.57 |
| `endpoint_pooled` | 13.84 | 25.59 | 14.32 | 22.25 | 40.13 | 0 | 9 | 32/32 | 502.0 | 21.74 |
| `direction_pooled` | **13.43** | 28.16 | 14.32 | **23.34** | 45.39 | 2 | 8 | 32/32 | 491.4 | 21.12 |
| `direction_stage2` | 17.79 | 29.71 | 19.76 | 30.08 | 50.61 | 1 | 9 | 32/32 | 499.2 | 21.59 |

All errors are absolute medians in mHa except where noted. Endpoint error is
measured against the exact quotient of the arm's own direction. Every arm
kept rank 7, resolved its denominator in all 32 families and needed no
fallback.

**Both primary tests pass.** `direction_pooled` beat `uniform` in 32 of 32
families on selection error (median gain 66.86 mHa) and in 32 of 32 on
held-out bank error (median gain 63.05 mHa). Each sign test has
p = 4.7 × 10⁻¹⁰. The declared outcome is **adopt**.

- **The exploratory result replicates on fresh seeds.** The uniform arm
  matches both earlier screens (92.65 mHa here, against 92.38 and 96.98 mHa).
  Shot-weighted targeting gives about 13–14 mHa, close to the exploratory
  12.68–15.28 mHa.
- **Direction targeting adds nothing over endpoint targeting.** Direction
  beat endpoint targeting in only 15 of 32 families on selection and 17 of 32
  on bank error (p = 0.86 for each).
- **Pooling beats stage two alone on selection, not on the held-out energy.**
  On selection, pooling won in 23 of 32 families (p = 0.020, median gain
  6.08 mHa). On held-out bank error the split was 17 to 15 (p = 0.86).
  Stage two alone, which is strictly unbiased, still beat uniform in 32/32
  on selection and 30/32 on bank error.
- **The endpoint is now the larger error.** For `direction_pooled`, the
  median endpoint error (14.32 mHa) roughly equals the selection error
  (13.43 mHa). Some estimates fall below the exact ground energy again: 8 of
  32, at most 24.5 mHa below and within 1.1 of their own standard errors.
  The endpoint's own error has a median of +5.1 mHa, signed.
- **No arm comes close to 1.6 mHa.** The best single selection error is
  3.09 mHa, and only 2 of 32 held-out energies fall within 1.6 mHa of the
  bank root.

## Scaling

The one-stage directions check the assumed 1/N law for selection error. With
249,984 shots, the stage-one and stage-two uniform directions have medians of
156.1 and 168.8 mHa; pooling them to 499,968 shots gives 92.7 mHa, about
1.7 times better rather than 2. The declared extrapolations assume selection
error falls as 1/N and endpoint error as 1/√N, so they are approximate:

| Arm | Pilot shots for a 1.6 mHa median selection error | Endpoint shots for a 1.6 mHa median endpoint error |
| --- | ---: | ---: |
| `uniform` | 29.0 M | 30.2 M |
| `endpoint_pooled` | 4.3 M | 40.1 M |
| `direction_pooled` | 4.2 M | 40.0 M |
| `direction_stage2` | 5.6 M | 76.3 M |

With the pooled targeted pilot, about 4 M pilot shots would bring direction
selection to the tolerance. The endpoint would then need about 40 M shots
under the current assigned-coefficient allocation.

## What follows

The declared next step is to use the direction-targeted, shot-weighted
two-stage pilot for H2O, scale toward the extrapolated budgets and add a
declared noise model. Two points from the record sharpen that:

- **Targeting choice.** Endpoint and direction targeting are
  indistinguishable here. Endpoint targeting is simpler: two targets and no
  eigengap weights.
- **Endpoint variance.** The endpoint is now the bottleneck. The overlap
  coefficient split cannot run on this bank, because 16,811 active words
  exceed its 2,048-word cap. A split that scales to the full bank, or another
  lower-variance endpoint, is the most direct lever before buying tens of
  millions of shots.

## Limitations

- One geometry and one frozen bank.
- A Hartree–Fock reference, which a classical computer evaluates exactly.
- Ideal unbiased shots.
- Endpoint intervals are conservative Hoeffding fixed-direction intervals,
  about 0.5 Ha wide, not ground-state certificates.
- The shot-weighted pilot pools stage one with a stage whose counts depend on
  stage one. That is harmless for a direction scored by its exact quotient,
  and the endpoint uses fresh shots.
- The extrapolations assume error-scaling laws; they are not measurements.

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_h2o_pooled_pilot.py --execute \
    --registered-commit 4321f48dca1f0e2ac3c8b3de02aa0013790e09ba \
    --output work/h2o-pooled-pilot.json.gz --jobs 2
python benchmarks/check_h2o_pooled_pilot.py
```

Run the producer at `4321f48d` (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
one thread). The checker:

- rebuilds the exact bank from the frozen record and checks the recorded
  word-to-entry map against exact Hartree–Fock word means;
- rebuilds every pilot pencil from the tallies, re-solves it, and checks each
  direction, its scaling and its exact selection error;
- checks the endpoint ledgers, interval centring, the quotient rule,
  coverage, the summary, and both primary sign tests independently.

Replaying the registered commit is what regenerates the second-stage
allocations and the endpoint histograms.
