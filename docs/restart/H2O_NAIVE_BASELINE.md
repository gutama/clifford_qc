# Stretched H2O: naive baseline and stage decomposition

[Declaration](h2o_naive_baseline_declaration.json) ·
[record](h2o_naive_baseline_results.json.gz) ·
[producer](../../benchmarks/run_h2o_naive_baseline.py) ·
[checker](../../benchmarks/check_h2o_naive_baseline.py)

The [complete PRD grid](FINITE_SHOT_VALIDATION.md) left one clean failure. On
the frozen stretched-H2O bank, the exact seven-direction span is 0.044 mHa
from the exact ground energy, yet the sampled Ritz solve at one million shots
had a 222.19 mHa median error and fell below the exact ground energy in 20 of
20 runs. This screen separates the two stages that could cause that: choosing
the direction from pilot shots, and measuring the chosen direction's quotient
on fresh shots. It also runs plain QWC with uniform shots as the first
control for the current covariance-aware endpoint.

## Design

- **Bank.** The frozen PRD packet-Davidson bank for `h2o_qsci_stretched`:
  10 qubits, seven directions (the Hartree–Fock reference and six packets),
  16,811 measured Pauli words, exact κ(S) = 1.23. The reference is the
  Hartree–Fock determinant, sampled by the ideal joint-shot simulator: no
  readout flips, no gate noise, no calibration stage.
- **Pilot (shared).** Each of 32 families draws 372 shots on each of the
  1,344 current settings (2-commuting blocks, sorted insertion, graph-state
  readout): 499,968 shots. `acquire_readout_ritz(direct="raw")` freezes the
  raw pilot Ritz direction and its pilot quotient, with `JointRiskPolicy(0.1, 3)`.
  No validation or rescue stage runs.
- **Two endpoints, same direction.** Each arm spends 500,032 fresh shots, so
  1,000,000 per arm with the pilot:
  - *Covariance-aware endpoint:* the current `acquire_readout_ritz` endpoint,
    with counts proportional to the pilot's within-setting covariance plus
    25% range protection, on assigned coefficients.
  - *Plain QWC:* 2,424 qubit-wise-commuting settings from unweighted
    largest-degree-first colouring, 206 or 207 shots each, every word read
    only from its assigned setting.

  Both use the same Hoeffding rectangle (δ = 0.05) and quotient rule.
- **Why no coefficient split.** The overlapping split refuses on this bank
  before sampling: 16,811 active words exceed its 2,048-word cap.
- **Errors.** Exact values are used for assessment only. Selection error is
  the exact quotient of the frozen direction minus the exact bank root.
  Endpoint error is the estimate minus that exact quotient. Bank error is the
  estimate minus the bank root.

The declaration and producer were pushed at `3bb4a70d` before any run at the
declared budget or seed root. The first execution there computed every family
but aborted while writing the record, because the status counts used `None`
as a key. Nothing was printed or written. Commit `f1e66af8` changes only that
key, and the record comes from a complete rerun at `f1e66af8`, with 48,001,024
physical shots in total.

## Result

**Selection fails.** None of the 32 raw pilot directions is within 1.6 mHa of
the exact bank root. The selection error has a median of 96.98 mHa and a 90th
percentile of 161.06 mHa, and it ranges from 41.76 to 214.37 mHa. Every pilot
kept the full rank-7 span, so this is error in the direction within the full
span, not span truncation. The pilot's own point estimate reproduces the PRD
failure at half the budget: its median absolute error is 202.47 mHa, and 30 of
32 estimates fall below the exact ground energy.

**The covariance-aware endpoint measures well; plain QWC does not.**

| Arm | Resolved | Median endpoint error (mHa) | p90 (mHa) | Within 1.6 mHa | Median signed (mHa) | Median bank error (mHa) | Below exact ground | Covered | Median width (mHa) | Median SE (mHa) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Covariance-aware endpoint | 32 | 16.53 | 44.55 | 5 | +11.46 | 103.53 | 1 | 32/32 | 566.3 | 24.67 |
| Plain QWC, uniform | 32 | 114.03 | 221.38 | 0 | −17.31 | 107.32 | 13 | 32/32 | 4,430.4 | 159.54 |

On the same direction, the covariance-aware endpoint had the smaller error in
30 of 32 families (exact two-sided sign test, p = 2.5 × 10⁻⁷). Per family,
its standard error was smaller by a median factor of 6.5 and its interval
narrower by a median factor of 7.7. Both arms' intervals covered the exact
quotient in every family, but they are conservative and far wider than
chemical precision. No arm brought any estimate within 1.6 mHa of the bank
root.

The bank error is mostly selection error. The covariance-aware endpoint adds
a median 16.5 mHa to a direction that already sits a median 97 mHa above the
root. Measuring the frozen direction independently also removes the
below-ground pattern: 1 of 32 endpoint estimates falls below the exact ground
energy, against 30 of 32 pilot point estimates. With plain QWC's larger noise,
13 of 32 still fall below it.

## Decision

The declared rule needs at least 24 of 32 directions within 1.6 mHa. With 0
of 32, the outcome is **direction**. The declared next step is a fresh H2O
screen of independent direction contrasts and rescue.

The record bounds what that next screen can do. Rescue chooses among a pilot's
frozen candidates: the raw, joint-screened and discarded directions. Here the
joint screen abstained in all 32 families and the full-rank pilot discarded
nothing. Every frozen family therefore held only the raw direction, so its
best candidate was the raw direction: 0 of 32 within 1.6 mHa. A contrast or
rescue screen run as currently implemented would have no alternative to
choose. A direction screen on this bank needs new candidate directions, or a
pilot that estimates the direction better. This observation comes from the
frozen record. It does not retune this screen.

The endpoint comparison is descriptive and does not enter the rule. It still
settles the first control. At equal direction and budget, plain QWC with
uniform shots is not a competitive baseline for the measurement stage on this
bank, and the current endpoint's remaining error is about a sixth of the
selection error.

## Limitations

- One geometry and one frozen bank.
- A Hartree–Fock reference, which a classical computer evaluates exactly.
- Ideal unbiased joint shots.
- The covariance-aware arm is the assigned-coefficient variant, because the
  split cannot run here.
- Hoeffding intervals are conservative fixed-direction intervals, not
  full-bank or ground-state certificates.
- No hardware, noise or advantage claim.

## Reproduce

From the results checkout, run the producer in a separate worktree at source
commit `f1e66af8`, using Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and one
thread. Run the checker from the results checkout with the replay file.

```bash
git worktree add --detach ../clifford-qc-h2o-replay f1e66af8
(
  cd ../clifford-qc-h2o-replay
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python benchmarks/run_h2o_naive_baseline.py \
      --output work/h2o-naive-baseline.json.gz --jobs 2 --execute
)
python benchmarks/check_h2o_naive_baseline.py \
  --result ../clifford-qc-h2o-replay/work/h2o-naive-baseline.json.gz
```

The checker rebuilds the exact bank from the frozen
record without the package's multivector algebra: it uses the packets'
determinant vectors and a dense Pauli Hamiltonian. It then recomputes every
frozen candidate's exact quotient and checks:

- the source binding, seeds, shot ledgers and raw pilot ranks;
- the uniform QWC counts;
- interval centring, the quotient rule and each endpoint's status;
- coverage, the summary and the declared decision.

It does not rebuild word functionals or resample histograms. Replaying the
source commit does that.
