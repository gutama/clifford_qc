# Why Boston coverage was low

**Post-hoc diagnostic.** It explains a result of the
[confirmatory test](SCCG_ZZ_CONFIRMATORY.md) and changes no verdict.
Simulation only. Runner: [`sccg_readout_groups.py`](sccg_readout_groups.py).
Record: [`sccg_readout_groups.json`](sccg_readout_groups.json).

## Two causes

Boston intervals covered 68 of 80 families.

1. **Missed readout correlations.** Calibration decides which qubits have
   correlated readout errors by a fixed covariance cutoff of 0.00052.
   Boston's weaker correlations sometimes fall below it. The method then
   treats those qubits as independent, and no interval includes that error.
   This happened in 4 of the 80 families. Each was off by 0.35–0.39 mHa,
   against a predicted calibration error of 0.03, and one of the four was
   covered.
2. **An unlucky endpoint draw.** With 100 fresh endpoint draws per family,
   the same method covers 92.6% on average. A result of 68 or fewer then has
   a probability of about 1.4%, treating families as equally likely to miss.

Twirl variation in the pilot and endpoint circuits, the first suspect, is not
the main cause. Boston without coherent noise showed the same excess error on
explored families.

## A cutoff scaled to the noise

`scaled` joins a pair when its covariance exceeds six standard errors.

| 300 fresh calibrations | Wrong groups, fixed | Wrong groups, scaled | Weakest real pair | Strongest unrelated pair |
|---|---:|---:|---:|---:|
| Boston | 24 | 0 | 11.8 SE | 2.5 SE |
| Guadalupe | 0 | 0 | 12.0 SE | 3.5 SE |

Joint probe, BeH2 50/50, `combined` noise. Errors are in mHa before endpoint
shot noise.

| Families | Rule | Wrong groups | Error SD | Predicted SD | Mean coverage |
|---|---|---:|---:|---:|---:|
| Boston 5200–5279 | Fixed | 4 | 0.085 | 0.031 | 92.6% |
| | Scaled | 0 | 0.039 | 0.031 | 94.7% |
| Boston 4200–4239 | Fixed | 2 | 0.074 | 0.031 | 93.4% |
| | Scaled | 0 | 0.038 | 0.031 | 95.2% |
| Guadalupe 4200–4239 | Both | 0 | 0.062 | 0.051 | 94.6% |

## Limits

- The cutoff of six was chosen after seeing these cases. It has not been
  tested on new families.
- The simulated correlations are either clearly present or absent. A device
  can have weak ones near any cutoff.
- A bias of 0.03 mHa and a small excess in calibration error remain.
- The archived calibration code still uses the fixed cutoff. Changing it
  would alter earlier records.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_readout_groups --detect boston
python -m benchmarks.sccg_readout_groups --rule scaled --start 5200 --count 20
```
