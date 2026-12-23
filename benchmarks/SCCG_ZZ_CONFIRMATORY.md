# Declaration: joint ZZ probe without loss protection

**Status: frozen. Reviewed and approved before any declared family ran.** Simulation
only. The binding version is
[`sccg_zz_confirmatory_declaration.json`](sccg_zz_confirmatory_declaration.json).
The runner is [`sccg_zz_confirmatory.py`](sccg_zz_confirmatory.py). It
follows the [exploratory stress test](SCCG_ZZ_STRESS.md).

## Claim

At 16M total shots, the joint ZZ probe with no loss protection gives a lower
mean squared energy error than **both** uncorrected methods:

- no ZZ correction and no loss protection;
- no ZZ correction with Hartree–Fock one-loss protection, the earlier SCCG
  method.

The error is the sampled energy minus the exact energy. All arms pay 16M.

## Primary test

BeH2 50/50, Guadalupe readout, `combined` noise, families 5000–5079. All
three gates must pass.

| Gate | Requirement |
|---|---|
| Accuracy | MSE lower by more than 0.10 mHa² against each comparator |
| Coverage | Nominal 95% intervals contain the exact energy in at least 85% of families (68 of 80) |
| Probe calibration | Mean squared pull between 0.8 and 1.25 |

For accuracy, four one-sided 97.5% upper limits must all pass (BCa,
studentized, percentile and paired t). These are the RP-08 rules.

## Secondary tests

These count only if the primary passes. Holm–Bonferroni at one-sided 0.025.

| ID | Case | Families | Comparator | Margin |
|---|---|---|---|---:|
| S1 | BeH2 50/50, `combined` | 5100–5179 | Single-qubit probe | 0 |
| S2 | BeH2 50/50, `combined`, Boston | 5200–5279 | Both uncorrected | 0.10 mHa² |
| S3 | BeH2 80/20, `combined` | 5300–5379 | Both uncorrected | 0.05 mHa² |
| S4 | Hubbard, `combined` | 5400–5479 | Both uncorrected | 40 × 10⁻⁶ t² |
| S5 | BeH2 50/50, native ZZ only | 5500–5579 | Both uncorrected | 0.015 mHa² |

Coverage is reported for every cohort but gates only the primary.

## Known limits, reported without a test

- **X-type gate errors** (families 5600–5639). The probe does not model them.
- **Untwirled target circuits** (families 5700–5739).
- Intervals omit twirl variation in the pilot and endpoint circuits.
- Noise strengths are chosen, not measured. The probe is given the correct
  noise form except in the X-type cohort.
- The two BeH2 states have two determinants and are measured directly.

## How the numbers were chosen

Margins and sample sizes come from families 4200–4239, which were already
inspected. The table shows the harder comparator.

| Test | Exploratory change (n = 40) | Projected upper limit at n = 80 | Margin limit |
|---|---:|---:|---:|
| Primary | −0.267 | −0.168 | −0.100 |
| S1 | −0.059 | −0.014 | 0 |
| S2 | −0.278 | −0.179 | −0.100 |
| S3 | −0.149 | −0.082 | −0.050 |
| S4 | −100.0 | −74.0 | −40 |
| S5 | −0.067 | −0.028 | −0.015 |

The projected limit is the 95th percentile of the paired-t limit when the 40
families are resampled to 80. S1 has the least room. Exploratory coverage
was 39 of 40 for the primary case and 34 of 40 on Boston. Boston sits at the
85% line, so its coverage is reported and not used as a gate.

## Rules

1. The declaration is reviewed, then marked `frozen` and committed, before
   any declared family runs.
2. Each cohort runs once. The runner refuses a draft, a dirty tree, a
   changed source file or an existing output.
3. All results are published, including failures. A failed gate is not
   rerun on new families under this declaration.
4. If a bug makes a run invalid, keep its output, state the reason, and
   write a new declaration with new families.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_zz_confirmatory --check                         # runs nothing
python -m benchmarks.sccg_zz_confirmatory --rehearse P_beh2_q50_guadalupe # inspected families only
python -m benchmarks.sccg_zz_confirmatory --cohort P_beh2_q50_guadalupe   # after freezing
python -m benchmarks.sccg_zz_confirmatory --finalize
```
