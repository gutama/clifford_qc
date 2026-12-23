# State-following loss protection: exploratory screen

**Exploratory, not preregistered.** Simulation only. The runner is
[`sccg_state_loss.py`](sccg_state_loss.py) and the per-family rows are in
[`sccg_state_loss.json`](sccg_state_loss.json).

## Question

The RP-09 correlated runs protect against one-electron loss from the
Hartree–Fock (HF) determinant only. Can the pilot tell us which lost states
to protect against, and does that lower the energy error?

## Site rows

Let R_y be the estimator's diagonal value on lost state y. When electron
loss leaves no coherence, losing the electron on spin orbital q shifts the
result by an amount proportional to sum_x p(x) n_q(x) R(x with q emptied).
Setting that sum to zero is **one linear constraint per spin orbital**. It
cancels the mean shift for any site-dependent loss rates. The populations p
come from a nonnegative fit to the pure-Z parities already present in the
pilot, so there are no added shots or settings. The other arms put hard
zeros on, or penalize, individual lost states.

## Results

Forty families per case (4000–4039), 16M shots, 0.1% loss. All arms share
the same draws. Predicted RMSE is in mHa for BeH2 and 1e-3 t for Hubbard.
`hf1` is the RP-09 constraint. All arms shown use the pure-Z reader pool.

| Case | None | HF only (`hf1`) | Site rows | Whole sector | Site − HF, predicted MSE [95%] |
|---|---:|---:|---:|---:|---|
| BeH2 80/20, Guadalupe | 0.258 | 0.307 | **0.228** | 0.246 | −0.042 [−0.046, −0.039] |
| BeH2 50/50, Guadalupe | 0.333 | 0.440 | **0.284** | 0.302 | −0.113 [−0.123, −0.103] |
| BeH2 80/20, Boston | 0.298 | 0.337 | 0.270 | **0.237** | −0.041 [−0.044, −0.038] |
| BeH2 50/50, Boston | 0.359 | 0.449 | 0.327 | **0.298** | −0.095 [−0.102, −0.088] |
| Hubbard, Guadalupe | 3.622 | **3.581** | 3.936 | 4.274 | +2.67 [+0.85, +4.94] |

- **BeH2 improves.** Site rows remove the mean loss shift (0.11–0.19 mHa to
  below 0.001) with under 3% more shot variance than `hf1`. On Guadalupe the
  root interval hits rise from 30 to 36 and from 28 to 37 of 40.
- **HF-only protection is worse than none on these BeH2 states.** It
  roughly doubles to quadruples the loss shift left by the unprotected fit.
- **Hubbard gets worse.** Site rows remove a 1.7 loss shift, but shot
  variance rises from 8.5 to 10.6 and calibration variance from 2.3 to 3.2.
  Holding the weights fixed and scaling only endpoint shots, `hf1` stays
  ahead through 64 times the endpoint budget.
- **The state-level penalty adds little.** On BeH2 it matches the hard
  zeros on the heaviest determinants. On Hubbard any useful weight costs
  more variance than it saves.

The screen's stopping condition was to beat HF-only protection on both
BeH2 and Hubbard. **It fails on Hubbard.**

## What limits the error now

Removing the simulated twirled ZZ noise (`--no-zz`, 16 families) moves the
non-loss error on BeH2 50/50 from about +0.17 to −0.03 mHa. This gate noise
is outside the fitted calibration model and is now the largest BeH2 bias.
The same change does not remove the Hubbard error.
The [ZZ calibration screen](SCCG_ZZ_CALIBRATION.md) follows this up. With ZZ
calibrated, site rows add little at this loss rate.

## Limits

- The native loss model leaves lost states **without coherence**. In a
  separate stress the jump sigma^-_q acts on the prepared state. Site rows
  leave 0.004–0.010 mHa RMS on BeH2, but 1.66 on Hubbard against 0.10 for
  `hf1`. Populations alone cannot fix that.
- The BeH2 states have two determinants, and their energy is measured
  directly rather than through a subspace bank.
- Arms were compared on the same families that suggested the conclusions.
  Any claim needs a declaration and untouched families.
- The Hubbard pure-Z readers have rank 34 of 36 for the populations. The fit
  is still close (total variation 0.016), and exact populations give the
  same result.

## Reproduce

Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. Each case takes about 75 seconds.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.sccg_state_loss --replay   # reproduces nine archived RP-09 arms
python -m benchmarks.sccg_state_loss --case beh2_corr_q50 --output /tmp/q50.json
python -m benchmarks.sccg_state_loss --case beh2_corr_q50 --profile boston
python -m benchmarks.sccg_state_loss --case beh2_corr_q50 --count 16 --no-zz
```
