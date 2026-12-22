# ZZ calibration stress test: exploratory screen

**Exploratory, not preregistered.** Simulation only. Runner:
[`sccg_zz_stress.py`](sccg_zz_stress.py). Per-family rows:
[`sccg_zz_stress.json`](sccg_zz_stress.json). It tests the
[ZZ calibration](SCCG_ZZ_CALIBRATION.md) where it was expected to fail.

## A joint probe

The first probe (`edge`) puts one qubit in |+> and assumes which neighbour
the ZZ involves. The `joint` probe puts both CZ qubits and both ring
neighbours in |+>, or all in |->, applies 64 logical CZs and reads all four
in X. The 15 output parities resolve seven Z-type error generators per edge:
the four candidate ZZ pairs, a Z error on either CZ qubit, and Z on both.

**It uses the same 160,000 shots as `edge`,** taken from the endpoint.

## Results

Forty families per case (4200–4239), 16M shots, no loss protection.
Predicted RMSE is in mHa for BeH2 and 1e-3 t for Hubbard. BeH2 rows are the
50/50 state with Guadalupe readout unless stated.

| Condition | Uncorrected | Edge probe | Joint probe | Exact Z-type rates |
|---|---:|---:|---:|---:|
| Native ZZ | 0.332 | 0.217 | 0.217 | 0.214 |
| All four neighbour pairs | 0.368 | 0.280 | **0.217** | 0.214 |
| Extra Z-type gate errors | 0.528 | 0.262 | **0.217** | 0.215 |
| Coherent ZZ, 16 frames | 0.329 | 0.223 | 0.222 | 0.220 |
| Coherent ZZ, no twirling | 0.374 | 0.239 | 0.239 | 0.235 |
| Extra X-type gate errors | 0.243 | 0.229 | 0.224 | 0.248 |
| Combined | 0.554 | 0.330 | **0.218** | 0.214 |
| Combined, 80/20 | 0.422 | 0.269 | **0.185** | 0.182 |
| Combined, Boston | 0.558 | 0.349 | **0.214** | 0.213 |
| Combined, Hubbard | 11.930 | 10.805 | **3.627** | 3.541 |

`Combined` has all four pairs, Z-type errors, coherent ZZ and 16 frames.

- **The joint probe stays close to exact rates whenever the noise is
  Z-type.** It costs nothing measurable when the simpler probe suffices.
- **The edge probe does not hold up** once other pairs or Z errors appear.
- **Leaving coherent ZZ untwirled costs little in these shallow circuits,**
  though BeH2 bias grows from about 0.05 to 0.10 mHa. The deep probes were
  still twirled.
- **X-type errors are not corrected.** They violate the model. The joint
  probe leaves −0.055 mHa bias and does no harm, but its gain is small.
- **With `combined` noise on BeH2, HF-only protection without ZZ correction
  is about twice as bad as no protection** (50/50: 1.062 against 0.554).
- **Site rows still add no clear benefit** with the joint probe.

## Known gap: probe frame noise

With coherent ZZ and 100 random frames per probe branch, frame-to-frame
variation dominates the probe error. The mean squared pull is 5–6, where 1
is calibrated. **The intervals omit this term.** Coverage did not visibly
suffer (34–39 of 40 for the joint probe on every case) because shot noise
dominates the total. A preregistered or hardware version should estimate it
from the spread between frames, or use more frames. X-type errors raise the
pull to 30 through model error.

## Other limits

- Noise strengths are chosen, not measured on a device.
- Depolarizing errors are propagated as if the coherent rotation were
  absent. This drops terms of order gate error times angle.
- Calibration drift was not repeated here. The previous screen covers it.
- Only the two ring neighbours of each CZ are candidates.
- BeH2 states have two determinants and are measured directly, not through a
  subspace bank.

## Reproduce

Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. About 25–45 seconds per BeH2 case
and up to two minutes for combined Hubbard.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_zz_stress --replay   # native arms match sccg_zz_calibration.json
python -m benchmarks.sccg_zz_stress --case beh2_corr_q50 --condition combined
```
