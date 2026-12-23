# Calibrating spectator ZZ noise: exploratory screen

**Exploratory, not preregistered.** Simulation only. Runner:
[`sccg_zz_calibration.py`](sccg_zz_calibration.py). Per-family rows:
[`sccg_zz_calibration.json`](sccg_zz_calibration.json). This follows the
[loss-protection screen](SCCG_STATE_LOSS.md), which traced the largest
remaining BeH2 bias to ZZ noise.

## Why the existing calibration misses it

The simulator follows each logical CZ on (a, a+1) with a sign-averaged ZZ
rotation between a and the next pair. The archived refresh probes repeat the
CZ and track Z. **Z commutes with ZZ, so those probes cannot detect it.**

A reader's parity shrinks by cos(theta) for each CZ after which its
propagated Pauli anticommutes with that ZZ. This count is exact for the
simulated channel (tested on every output parity of both banks).

## The added probe

For each of the four CZ edges, prepare |+> and |-> on a, apply 128 logical
CZs and read X. Dividing by the Z-probe attenuation leaves cos(theta)^128.
This costs 160,000 shots, taken from the endpoint (1.4% of it). Uncertainty
in the new estimate, including its covariance with the readout register and
Z probes, enters the weight solve and the interval.

## Results

Forty families per case (4100–4139), 16M total shots. Predicted RMSE is in
mHa for BeH2 and 1e-3 t for Hubbard. "None" and "site" are the loss
constraints from the previous screen.

| Case | HF-only, uncorrected | None, uncorrected | None + probe | Site + probe | Site + exact angle |
|---|---:|---:|---:|---:|---:|
| BeH2 80/20, Guadalupe | 0.311 | 0.264 | 0.186 | 0.183 | 0.181 |
| BeH2 50/50, Guadalupe | 0.443 | 0.331 | 0.213 | 0.215 | 0.213 |
| BeH2 80/20, Boston | 0.294 | 0.253 | 0.176 | 0.167 | 0.166 |
| BeH2 50/50, Boston | 0.418 | 0.313 | 0.202 | 0.199 | 0.198 |
| BeH2 50/50, varied angles | 0.491 | 0.377 | 0.213 | 0.215 | 0.213 |
| BeH2 50/50, late drift | 0.491 | 0.377 | 0.228 | 0.223 | 0.213 |
| Hubbard, Guadalupe | 3.701 | 3.646 | **3.361** | 3.985 | 3.956 |

- **The probe removes most of the ZZ bias and is close to exact angles.**
  With site rows, BeH2 50/50 bias falls from +0.199 to −0.003 mHa. Interval
  hits rise from 30 to 37 of 40, or from 20 with HF-only protection.
- **It also helps Hubbard without loss protection.** Predicted MSE changes
  by −2.00 [−3.02, −0.99]. The sampled interval includes zero.
- **Site rows add little once ZZ is calibrated.** Against no loss
  protection, the predicted-MSE change on Guadalupe includes zero for both
  BeH2 states and on Boston 50/50. It slightly favors site rows for 80/20 on
  Boston and under late drift.
  They still remove the 0.05 mHa loss shift, which matters more at higher
  loss rates or shot counts.
- **HF-only protection remains the worst BeH2 choice** after correction.

`varied` draws each edge's angle from 0.04–0.12 rad with a ±20% change after
the pilot. `late` applies that change after the probes, so they are stale.

## Where it fails

If the ZZ acts from a+1 instead of a, the probe reads zero and corrects
nothing (`wrong_pair`). It costs slightly more error than no probe. A real
device needs probes on every candidate pair.

| BeH2 50/50, `wrong_pair` | Uncorrected | Probe | Exact angle |
|---|---:|---:|---:|
| No loss protection | 0.324 | 0.337 | 0.210 |
| HF-only | 0.831 | 0.844 | 0.268 |
| Site | 0.219 | 0.222 | 0.213 |

**Correction after review:** the first version gave the exact-angle arm zero
angles here, so it repeated the uncorrected arm. It now uses the pair that
the ZZ acts on. No other arm changed. The old rows are kept under
`superseded` in the record.

The [stress test](SCCG_ZZ_STRESS.md) replaces this probe with a joint one that
resolves all neighbouring pairs at the same shot cost.

## Limits

- The correction has the same form as the simulated noise. This shows that
  the missing parameter is measurable and worth its shots, not that ZZ noise
  on hardware has this form.
- The ZZ is sign-averaged. An untwirled coherent ZZ would make the probe
  contrast oscillate rather than decay, so hardware use needs twirling.
- Depolarizing noise attenuates X and Z equally here. Biased gate noise
  would be absorbed into the fitted ZZ value.
- BeH2 states have two determinants and are measured directly, not through a
  subspace bank.

## Reproduce

Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. About 20 seconds per case.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_zz_calibration --replay   # uncorrected arms match sccg_state_loss.json
python -m benchmarks.sccg_zz_calibration --case beh2_corr_q50 --condition late
python -m benchmarks.sccg_zz_calibration --case beh2_corr_q20 --profile boston
```
