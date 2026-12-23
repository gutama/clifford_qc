# ZZ calibration stress test: exploratory screen

The main result was later confirmed on new families in a
[preregistered test](SCCG_ZZ_CONFIRMATORY.md).

**Exploratory, not preregistered.** Simulation only. Runner:
[`sccg_zz_stress.py`](sccg_zz_stress.py). Per-family rows:
[`sccg_zz_stress.json`](sccg_zz_stress.json). It tests the
[ZZ calibration](SCCG_ZZ_CALIBRATION.md) where it was expected to fail.

**Revised after review.** The first version corrected joint readout with
products of single-qubit factors and left frame variance out of the probe
uncertainty. Both are fixed and every case was rerun on the same families.
The original rows are in [`sccg_zz_stress_v1.json`](sccg_zz_stress_v1.json).
Because these families were already inspected, the rerun is not a fresh test.

**Revised again before the confirmatory declaration.** One ZZ rate on Boston
was off by 12 standard errors. The fit weighted each parity with the same
histogram it was fitting. On an edge with almost no ZZ, those weights locked
onto rare counts and biased the fit. The weights now come from a smooth model
of the histogram. In 400 redraws of that edge, 36% missed by more than 5
standard errors before the fix and none missed by 4 after it. All cases were
rerun. No RMSE below changed by more than 0.3%.

## A joint probe

The first probe (`edge`) puts one qubit in |+> and assumes which neighbour
the ZZ involves. The `joint` probe puts both CZ qubits and both ring
neighbours in |+>, or all in |->, applies 64 logical CZs and reads all four
in X. The 15 output parities resolve seven Z-type error generators per edge:
the four candidate ZZ pairs, a Z error on either CZ qubit, and Z on both.
The fit inverts the four-qubit readout learned from the register and carries
its covariance, which the probe shares with the main estimate.

**It uses the same 160,000 shots as `edge`,** taken from the endpoint.

## Results

Forty families per case (4200–4239), 16M shots, no loss protection.
Predicted RMSE is in mHa for BeH2 and 1e-3 t for Hubbard. BeH2 rows are the
50/50 state with Guadalupe readout unless stated.

| Condition | Uncorrected | Edge probe | Joint probe | Exact Z-type rates |
|---|---:|---:|---:|---:|
| Native ZZ | 0.332 | 0.217 | 0.216 | 0.214 |
| All four neighbour pairs | 0.368 | 0.280 | **0.216** | 0.214 |
| Extra Z-type gate errors | 0.528 | 0.262 | **0.217** | 0.215 |
| Coherent ZZ, 16 frames | 0.329 | 0.220 | 0.220 | 0.220 |
| Coherent ZZ, no twirling | 0.374 | 0.249 | 0.246 | 0.235 |
| Extra X-type gate errors | 0.243 | 0.229 | 0.224 | 0.248 |
| Combined | 0.554 | 0.328 | **0.214** | 0.214 |
| Combined, 80/20 | 0.422 | 0.269 | **0.182** | 0.182 |
| Combined, Boston | 0.558 | 0.349 | **0.210** | 0.213 |
| Combined, Hubbard | 11.930 | 10.815 | **3.560** | 3.541 |

`Combined` has all four pairs, Z-type errors, coherent ZZ and 16 frames.

- **The joint probe stays close to exact rates whenever the noise is
  Z-type.** It costs nothing measurable when the simpler probe suffices.
- **The edge probe does not hold up** once other pairs or Z errors appear.
- **Leaving coherent ZZ untwirled costs little in these shallow circuits,**
  though BeH2 50/50 bias grows from about 0.04 to 0.12 mHa. The deep probes
  were still twirled.
- **X-type errors are not corrected.** They violate the model. The joint
  probe leaves −0.056 mHa bias. Its predicted-MSE change against no
  correction is −0.0089 [−0.0180, +0.0002], so no gain is established.
- **With `combined` noise on BeH2, HF-only protection without ZZ correction
  is about twice as bad as no protection** (50/50: 1.062 against 0.554).
- **Site rows give no consistent benefit** with the joint probe. They
  slightly lower predicted MSE with untwirled BeH2 circuits and raise it for
  50/50 `combined` and for Hubbard.

Joint-probe intervals cover 34–39 of 40 families in every case.

## Is the probe calibrated?

The mean squared pull compares the probe's actual error with its reported
variance. The target is 1.

| Condition | First version | Revised | Revised, frame variance ignored |
|---|---:|---:|---:|
| Sign-averaged (native, neighbours, Z-type) | 1.3–1.7 | 0.98–1.05 | 0.97–1.04 |
| Coherent ZZ | 5–6 | 0.98–1.04 | 3.8–5.1 |
| Extra X-type errors | 30 | 31 | 31 |

- **Readout.** With exact expected histograms and no Z or ZZ noise, the first
  fit still returned rates up to 1e-4. The revised fit recovers all seven
  generators to 2e-6, with and without noise.
- **Frames.** Each probe keeps one histogram per random frame. The spread
  between frames contains both frame and shot noise, so the two are not
  counted twice.
- **By generator.** Pulls range from 0.84 to 1.25 and no single error exceeds
  4.0 standard errors, except with X-type errors.
- **X-type errors are model error.** The failure sits in the generators
  Z_b and Z_aZ_b (pulls of 39 and 173).

## An approximation in the coherent model

Each random frame flips qubit signs, so the four pair signs around the ring
always multiply to +1. The fit treats the pairs as independent. The parities
X_aX_b and X_pX_c see all four pairs, and per CZ they shrink by
cos⁴θ + sin⁴θ instead of cos⁴θ (equal angles). At 0.08 rad and depth 64 this
is 0.441564 against 0.440398. A test enumerates all 16 sign choices and
confirms that no other parity is affected. **The "exact Z-type rates" column
is therefore approximate for `combined`.**

## Other limits

- Intervals include probe frame variance, but not frame variance in the pilot
  and endpoint circuits.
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
python -m benchmarks.sccg_zz_stress --replay   # native arms without the joint probe match sccg_zz_calibration.json
python -m benchmarks.sccg_zz_stress --case beh2_corr_q50 --condition combined
```
