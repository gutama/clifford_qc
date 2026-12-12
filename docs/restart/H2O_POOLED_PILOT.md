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
  | `direction_stage2` | direction-targeted | stage two alone, with allocation planned in stage one |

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
- **We detected no advantage for either targeting rule.** Direction targeting
  beat endpoint targeting in 15 of 32 families on selection and 17 of 32
  on bank error (p = 0.86 for each). These descriptive tests do not establish
  equivalence.
- **Pooling showed a selection gain in a descriptive comparison.**
  On selection, pooling won in 23 of 32 families (p = 0.020, median gain
  6.08 mHa). On held-out bank error the split was 17 to 15 (p = 0.86).
  Stage two alone beat uniform in 32/32
  on selection and 30/32 on bank error.
- **The two error components are comparable.** For `direction_pooled`, the
  median endpoint error (14.32 mHa) roughly equals the selection error
  (13.43 mHa). Some estimates fall below the exact ground energy again: 8 of
  32, at most 24.5 mHa below and within 1.1 of their own standard errors.
  The endpoint's own error has a median of +5.1 mHa, signed.
- **Every arm's median bank error exceeds 1.6 mHa.** The best single
  selection error is 3.09 mHa. For `direction_pooled`, 2 of 32 held-out
  energies fall within 1.6 mHa of the bank root.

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

These projections treat each error component separately. A budget of
4.2 M pilot shots and 40 M endpoint shots offers no guarantee that the
combined median bank error will reach 1.6 mHa.

## What follows

The declared next step is to use the direction-targeted, shot-weighted
two-stage pilot for H2O, scale toward the extrapolated budgets and add a
declared noise model. Two points from the record sharpen that:

- **Targeting choice.** The comparison leaves the relative benefit uncertain.
  Endpoint targeting uses just two targets and requires no eigengap weights.
- **Endpoint variance.** The projected endpoint budget dominates the
  pilot budget. The overlap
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
- The declaration's “strictly unbiased” description applies to the stage-two
  word means and the resulting linear pencil entries conditional on stage
  one. The nonlinear Ritz solve and endpoint ratio can still be biased.
  Shot-weighted pooling can also bias the entries because stage-two counts
  depend on stage one. We score each frozen direction by its exact quotient
  and use fresh shots to estimate that quotient.
- The extrapolations assume error-scaling laws; they are not measurements.

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/run_h2o_pooled_pilot.py --execute \
    --registered-commit 4321f48dca1f0e2ac3c8b3de02aa0013790e09ba \
    --output work/h2o-pooled-pilot.json.gz --jobs 2
```

Run the producer at `4321f48d` (Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
one thread). Return to the current checkout to audit the committed record
or the replay, respectively.

```bash
python benchmarks/check_h2o_pooled_pilot.py
python benchmarks/check_h2o_pooled_pilot.py --result work/h2o-pooled-pilot.json.gz
```

The checker verifies the declaration digest against the registered commit,
checks global seed and observation uniqueness and requires integer counts.
It rebuilds the exact bank and checks the recorded word-to-entry map against
exact Hartree–Fock word means. It then solves each pilot pencil from the
tallies and checks the direction, its scaling and its exact selection error.

The audit also checks the endpoint ledgers, interval centring, quotient rule,
coverage and summary. It independently recounts both primary sign tests and
checks the resulting decision.

Replaying the registered commit is what regenerates the second-stage
allocations and the endpoint histograms.
